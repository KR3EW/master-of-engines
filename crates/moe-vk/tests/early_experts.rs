//! The routed experts beside the projections of a recurrent mixer (`expert_start`), computed.
//!
//! The order needs the experts in one kernel, which exists for the shape of the real model only.
//! So these tests derive a checkpoint from the tiny one whose experts have that shape: 768 latent
//! and 4096 inner values, everything else as small as before. It is packed with a recipe of
//! several formats, as the real one is, since a gate and a latent input of one format are one
//! product. And the last two products of a block are apart with `moe_up` only, or with kernels a
//! software device cannot run. Without both the order finds no block it knows.
//!
//! A software device runs one command after the other and would hide a missing barrier. The tests
//! therefore also run everything between two barriers in the reverse order: the same bits show that
//! nothing there needs what is beside it. Without one of the barriers they have to change.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::Turned;
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::model::{LoadOptions, Precision};

fn tuning(start: &str) -> KernelTuning {
    let e = "t64+dg2-live-mix-weave-wide";
    KernelTuning::from_json(&serde_json::json!({"moe_kernel_tuning": 1,
        "expert": {"1": "t64+dg2", "2": e, "4": e, "8": e},
        "fast": {"draft_rows": "one", "decode_order": "wide", "update_copy": "none",
            "moe_up": "first", "expert_start": start}}))
    .unwrap()
}

fn open(start: &str) -> Option<VkBackend> {
    const RECIPE: &str = "fast-v0";
    let options = VkOptions {
        max_context: 4096,
        load: LoadOptions {
            precision: Precision {
                name: RECIPE.into(),
                classes: Vec::new(),
            },
            recipe: Some(moe_pack::Recipe::builtin(RECIPE).unwrap()),
            ..LoadOptions::default()
        },
        kernels: Some(tuning(start)),
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    backend_support::backend(Checkpoint::RealExperts, "early_experts", options)
}

/// Passes of these sizes, each twice: a chain of one conversation, then a row for each of several.
/// Everything they give, bit by bit.
fn run(b: &mut VkBackend, sizes: &[u32]) -> Vec<Vec<u32>> {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut seen = Vec::new();
    for c in 1..=8 {
        b.open(c).unwrap();
    }
    for (step, size) in sizes.iter().enumerate() {
        for chain in [true, false] {
            let rows: Vec<RowRequest> = (0..*size)
                .map(|i| {
                    let conversation = if chain { 1 } else { 1 + u64::from(i) };
                    let at = b.committed_len(conversation).unwrap();
                    RowRequest {
                        row: Row {
                            conversation,
                            position: at + if chain { u64::from(i) } else { 0 },
                            parent: (chain && i > 0).then(|| i - 1),
                        },
                        token: 1000 + (step as u32 * 977 + i * 7919) % 60_000,
                        logits: true,
                    }
                })
                .collect();
            let options = PassOptions { mtp_context: false };
            let out = b.forward(&rows, &options).unwrap();
            for r in 0..out.rows() {
                let (hidden, logits) = (out.hidden(r), out.logits(r).unwrap());
                assert!(hidden.iter().chain(logits).all(|x| x.is_finite()));
                seen.extend([bits(hidden), bits(logits)]);
            }
            b.commit(&(0..*size).collect::<Vec<_>>()).unwrap();
        }
    }
    let state = b.export_state(1).unwrap();
    for a in &state.attn {
        seen.extend([bits(&a.k), bits(&a.v)]);
    }
    for c in 1..=8 {
        b.close(c).unwrap();
    }
    seen
}

fn differ(a: &[Vec<u32>], b: &[Vec<u32>]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
fn early_experts_have_the_bits_of_the_usual_order_and_need_their_barriers() {
    const SIZES: [u32; 6] = [8, 5, 6, 7, 3, 8];
    let Some(mut usual) = open("std") else {
        return;
    };
    let want = run(&mut usual, &SIZES);
    assert_eq!(usual.early_blocks(), 0);
    // Other tokens, other numbers: the comparison sees something.
    assert!(want[0] != want[2] && want[1] != want[3]);
    drop(usual);

    let mut b = open("early").unwrap();
    assert_eq!(differ(&want, &run(&mut b, &SIZES)), 0);
    let blocks = b.early_blocks();
    assert!(blocks > 0, "no block started its experts early");
    b.set_turned(Turned::Groups).unwrap();
    let again = run(&mut b, &SIZES);
    assert!(b.early_blocks() > 0);
    assert_eq!(
        differ(&want, &again),
        0,
        "something needs what is beside it"
    );

    // Every barrier around the group is needed: with the group behind it in front of the one
    // before it, the numbers change.
    let (front, barriers) = b
        .gpu()
        .around()
        .expect("a group with experts and projections");
    b.set_turned(Turned::Off).unwrap();
    let want = run(&mut b, &[8]);
    for (k, before) in [
        (front - 2, "gate and latent input"),
        (front - 1, "the router"),
        (front, "the experts and the projections"),
        (front + 1, "the state"),
        (front + 2, "the output of the mixer"),
        (front + 3, "the sum of the experts"),
    ] {
        b.set_turned(Turned::Without(k)).unwrap();
        let other = differ(&want, &run(&mut b, &[8]));
        println!("early_experts: without the barrier before {before}: {other} numbers differ");
        assert!(
            other > 0,
            "nothing needs the barrier before {before} ({k} of {barriers})"
        );
    }
    println!("early_experts: {blocks} blocks started their experts early");
}
