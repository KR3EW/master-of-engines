//! A draft of one step in one submission with the pass behind it: every number the caller
//! sees is the one of two submissions, whether it asks for that pass next or for another.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };
const SEED: u64 = 17;

struct Coupled(SamplerParams);

impl DraftPicker for Coupled {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), SEED))
    }
}

fn open(join: bool) -> Option<VkBackend> {
    let options = VkOptions {
        max_context: 4096,
        // Without the short list there is no chain, and nothing to join.
        draft_shortlist: true,
        // One submission per pass, as the folded plan of the write path has it.
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    let mut b = backend_support::backend(Checkpoint::TinyX32, "joined_draft", options)?;
    let one = serde_json::json!({"moe_kernel_tuning": 1, "fast": {"draft_rows": "one"}});
    b.set_kernel_tuning(KernelTuning::from_json(&one).unwrap())
        .unwrap();
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    b.set_join(join);
    // A real device keeps its limit and is fast enough for it.
    let _ = b.join_without_time_limit();
    b.open(1).unwrap();
    let list: Vec<u32> = (0..4096).collect();
    b.set_draft_shortlist(1, &list);
    Some(b)
}

fn rows(at: u64, tokens: &[u32]) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: at + i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: false,
        })
        .collect()
}

/// Everything a run shows, bit by bit.
fn run(b: &mut VkBackend, params: &SamplerParams) -> Vec<Vec<u32>> {
    let mut seen = Vec::new();
    let mut last = 1000;
    for step in 0..180u64 {
        let at = b.committed_len(1).unwrap();
        let mut tokens = vec![last];
        if at > 0 {
            // Now and then the caller did not expect the pair, or asks for something else.
            b.expect_pair(step % 7 != 3);
            let depth = 1 + usize::from(step % 11 == 5);
            let d = b
                .mtp_draft_with(1, last, depth, &mut Coupled(params.clone()))
                .unwrap();
            seen.push(d.tokens.clone());
            seen.push(
                d.hidden
                    .iter()
                    .chain(&d.probabilities)
                    .map(|x| x.to_bits())
                    .collect(),
            );
            tokens.extend(&d.tokens);
        }
        match step % 13 {
            4 => tokens.truncate(1),
            8 => tokens.push(77),
            9 if tokens.len() > 1 => tokens[1] = 78,
            _ => {}
        }
        let requests = rows(at, &tokens);
        let specs: Vec<_> = (0..tokens.len() as u64)
            .map(|i| {
                Some(PickSpec {
                    params,
                    seed: SEED,
                    position: at + i + 1,
                })
            })
            .collect();
        let pass = b.forward_picked(&requests, &specs, &OPTIONS).unwrap();
        let picks: Vec<u32> = pass
            .picks
            .iter()
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        for i in 0..tokens.len() {
            seen.push(pass.output.hidden(i).iter().map(|x| x.to_bits()).collect());
        }
        // As far as the rows were right, and every fifth time only the first.
        let mut keep = 1;
        while keep < tokens.len() && picks[keep - 1] == tokens[keep] && step % 5 != 0 {
            keep += 1;
        }
        b.commit(&(0..keep as u32).collect::<Vec<_>>()).unwrap();
        last = picks[keep - 1];
        seen.push(picks);
    }
    let state = b.export_state(1).unwrap();
    for a in &state.attn {
        for x in [&a.k, &a.v] {
            seen.push(x.iter().map(|x| x.to_bits()).collect());
        }
    }
    seen
}

#[test]
fn a_joined_pass_has_the_bits_of_two_submissions() {
    for params in [SamplerParams::greedy(), SamplerParams::default()] {
        let (Some(mut apart), Some(mut joined)) = (open(false), open(true)) else {
            return;
        };
        let (want, got) = (run(&mut apart, &params), run(&mut joined, &params));
        assert_eq!(want.len(), got.len());
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(w == g, "entry {i} differs");
        }
        assert_eq!(apart.joined_passes(), (0, 0));
        let (used, missed) = joined.joined_passes();
        println!("{used} joined passes used, {missed} dropped");
        assert!(used > 60 && missed > 10, "{used} used, {missed} dropped");
    }
}
