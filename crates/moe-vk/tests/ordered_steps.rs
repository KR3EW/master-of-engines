//! The draft step in two chains (`draft_order`) and the routed product in front of that of the
//! shared expert (`moe_up`): every number of passes and drafts is the one of the usual order,
//! bit for bit. Builds with debug assertions also refuse a recorded list that lacks a barrier.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;

/// Rows per pass: every row stage.
const PARTS: [usize; 14] = [8, 1, 2, 4, 3, 5, 1, 2, 7, 6, 1, 2, 3, 8];

struct Coupled(SamplerParams);

impl DraftPicker for Coupled {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), 17))
    }
}

fn tuning(switches: &[(&str, &str)]) -> KernelTuning {
    let mut tuning = serde_json::json!({"moe_kernel_tuning": 1, "fast": {
        "draft_rows": "one", "decode_order": "wide", "update_copy": "none"}});
    for (key, value) in switches {
        tuning["fast"][*key] = (*value).into();
    }
    KernelTuning::from_json(&tuning).unwrap()
}

/// `list`: drafts draw from a short list, several steps in one submission.
fn open(switches: &[(&str, &str)], list: bool) -> Option<VkBackend> {
    let options = VkOptions {
        max_context: 4096,
        draft_shortlist: list,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    let mut b = backend_support::backend(Checkpoint::TinyX32, "ordered_steps", options)?;
    b.set_kernel_tuning(tuning(switches)).unwrap();
    b.set_draft_chain(list);
    b.set_draft_shortlist_in_step(list);
    b.open(1).unwrap();
    if list {
        b.set_draft_shortlist(1, &(0..4096).collect::<Vec<_>>());
    }
    Some(b)
}

/// Everything a run shows, bit by bit.
fn run(b: &mut VkBackend, list: bool) -> Vec<Vec<u32>> {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut seen = Vec::new();
    for (step, size) in PARTS.iter().cycle().take(42).enumerate() {
        let at = b.committed_len(1).unwrap();
        let rows: Vec<RowRequest> = (0..*size)
            .map(|i| RowRequest {
                row: Row {
                    conversation: 1,
                    position: at + i as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token: 1000 + ((at + i as u64) * 7919 % 60_000) as u32,
                logits: true,
            })
            .collect();
        let out = b
            .forward(&rows, &PassOptions { mtp_context: true })
            .unwrap();
        for r in 0..out.rows() {
            seen.push(bits(out.hidden(r)));
            seen.push(bits(out.logits(r).unwrap()));
        }
        // Sometimes not all of them, as after a wrong draft.
        let keep = if step % 3 == 1 { 1 } else { *size };
        b.commit(&(0..keep as u32).collect::<Vec<_>>()).unwrap();
        let (first, depth) = (2000 + step as u32, 1 + step % 3);
        if list {
            let params = SamplerParams::default();
            let d = b
                .mtp_draft_with(1, first, depth, &mut Coupled(params))
                .unwrap();
            seen.extend([d.tokens.clone(), bits(&d.hidden), bits(&d.probabilities)]);
        } else {
            let d = b.mtp_draft(1, first, depth).unwrap();
            seen.extend([d.tokens.clone(), bits(&d.hidden)]);
        }
    }
    let state = b.export_state(1).unwrap();
    for a in &state.attn {
        seen.extend([bits(&a.k), bits(&a.v)]);
    }
    seen
}

fn check(switches: &[(&str, &str)], list: bool) {
    let Some(mut usual) = open(&[], list) else {
        return;
    };
    let want = run(&mut usual, list);
    assert_eq!(usual.reordered(), (0, 0));
    drop(usual);
    let mut b = open(switches, list).unwrap();
    let got = run(&mut b, list);
    assert_eq!(want.len(), got.len());
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(w == g, "{switches:?}, list {list}: entry {i} differs");
    }
    let (drafts, blocks) = b.reordered();
    let on = |key: &str| switches.iter().any(|s| s.0 == key);
    assert_eq!(drafts > 0, on("draft_order"), "{drafts} drafts");
    assert_eq!(blocks > 0, on("moe_up"), "{blocks} blocks");
    println!(
        "{} entries equal, {drafts} drafts and {blocks} blocks reordered",
        want.len()
    );
}

#[test]
fn a_draft_in_two_chains_has_the_bits_of_one() {
    for list in [false, true] {
        check(&[("draft_order", "chains")], list);
    }
}

#[test]
fn the_routed_product_may_come_first() {
    check(&[("moe_up", "first")], false);
}

#[test]
fn both_together() {
    check(&[("draft_order", "chains"), ("moe_up", "first")], true);
}

/// What `moe tune` does: other kernels in a running backend, and back. Every number stays the one
/// of a backend that never changed, and the order really is another one while it is on.
#[test]
fn switching_while_the_weights_stay_keeps_every_bit() {
    let Some(mut usual) = open(&[], false) else {
        return;
    };
    let want = run(&mut usual, false);
    drop(usual);
    let mut b = open(&[], false).unwrap();
    let on = [
        ("draft_order", "chains"),
        ("moe_up", "first"),
        ("head_scan", "copy"),
        ("attn_uniform", "cast"),
    ];
    let mut before = b.reordered();
    for (round, switches) in [&on[..], &[], &on[..], &[]].into_iter().enumerate() {
        let to = VkOptions {
            kernels: Some(tuning(switches)),
            ..VkOptions::default()
        };
        let refused = b.switch_to(&to).unwrap_err().to_string();
        assert!(refused.contains("close the conversations"), "{refused}");
        b.close(1).unwrap();
        assert!(!b.switch_to(&to).unwrap());
        b.open(1).unwrap();
        let got = run(&mut b, false);
        assert!(want == got, "round {round}: other numbers");
        let after = b.reordered();
        let more = (after.0 > before.0, after.1 > before.1);
        assert_eq!(more, (!switches.is_empty(), !switches.is_empty()));
        before = after;
    }
    println!("{} entries equal after every change", want.len());
}
