//! `draft_filter` = `free`: drafts of requests with a nucleus filter are drawn without it, by the
//! chain over the short list, and the pass joined to such a draft is the one the caller asks for.
//! On the driver that computes nothing: which way a draft takes and which passes are used is
//! decided by the host. The bits are compared in `joined_draft.rs`.
//!
//! Needs `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftAsk, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

/// Names its sampler, and counts how often it has to draw from logits itself.
struct Picker {
    params: SamplerParams,
    calls: usize,
}

impl DraftPicker for Picker {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        self.calls += 1;
        Some(DraftPick {
            token: 0,
            probability: 0.5,
        })
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.params.clone(), 17))
    }
}

fn nucleus(top_p: f32) -> SamplerParams {
    SamplerParams {
        top_p,
        ..SamplerParams::default()
    }
}

fn open(filter: &str) -> Option<VkBackend> {
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let mut fast = serde_json::json!({"draft_rows": "one", "draft_group": "together"});
    if filter != "std" {
        fast["draft_filter"] = filter.into();
    }
    let tuning = serde_json::json!({"moe_kernel_tuning": 1, "fast": fast});
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 4,
        draft_shortlist: true,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        kernels: Some(KernelTuning::from_json(&tuning).unwrap()),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut b = backend_support::backend(Checkpoint::TinyX32, "draft_filter", options)?;
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    for c in 1..=2 {
        b.open(c).unwrap();
        // This driver always draws the token 0.
        b.set_draft_shortlist(c, &(0..1500).collect::<Vec<_>>());
    }
    Some(b)
}

/// A pass of these tokens behind the conversation; the first row is accepted.
fn pass(b: &mut VkBackend, c: u64, tokens: &[u32], params: &SamplerParams) {
    let at = b.committed_len(c).unwrap();
    let rows: Vec<_> = (0u32..)
        .zip(tokens)
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: c,
                position: at + u64::from(i),
                parent: u32::checked_sub(i, 1),
            },
            token,
            logits: false,
        })
        .collect();
    let specs: Vec<_> = (1..=tokens.len() as u64)
        .map(|i| {
            Some(PickSpec {
                params,
                seed: 17,
                position: at + i,
            })
        })
        .collect();
    let out = b.forward_picked(&rows, &specs, &OPTIONS).unwrap();
    assert!(out.output.logits(0).is_none());
    b.commit(&[0]).unwrap();
}

/// A chain needs a row of the draft block, which the second token of a conversation makes.
fn begin(b: &mut VkBackend, c: u64) {
    for token in [1000, 1001] {
        pass(b, c, &[token], &SamplerParams::default());
    }
}

#[test]
fn a_draft_without_the_nucleus_goes_through_the_chain() {
    for (filter, chained) in [("std", false), ("free", true)] {
        let Some(mut b) = open(filter) else { return };
        for top_p in [0.95, 0.5] {
            let params = nucleus(top_p);
            begin(&mut b, 1);
            for depth in 1..=3 {
                let (before, mut picker) = (
                    b.chain_steps(),
                    Picker {
                        params: params.clone(),
                        calls: 0,
                    },
                );
                let d = b.mtp_draft_with(1, 7, depth, &mut picker).unwrap();
                assert_eq!(d.tokens.len(), depth);
                let steps = b.chain_steps() - before;
                let want = if chained {
                    (depth as u64, 0)
                } else {
                    (0, depth)
                };
                assert_eq!(
                    (steps, picker.calls),
                    want,
                    "{filter}, top_p {top_p}, depth {depth}"
                );
                let whole = b.desc().vocab as u64 * b.desc().dim as u64 * 2 * depth as u64;
                assert_eq!(b.last.draft_head_bytes == whole, !chained, "{filter}");
            }
        }
    }
}

const ROUNDS: u64 = 20;

/// Rounds of one draft and the pass of two rows that takes it. The passes that ran in one
/// submission with their draft, and those computed for nothing.
fn rounds(b: &mut VkBackend, params: &SamplerParams) -> (u64, u64) {
    let before = b.joined_passes();
    // Both by themselves first: only what has a time goes together.
    for round in 0..ROUNDS + 2 {
        b.expect_pair(round >= 2);
        let mut picker = Picker {
            params: params.clone(),
            calls: 0,
        };
        let d = b.mtp_draft_with(1, 7, 1, &mut picker).unwrap();
        pass(b, 1, &[7, d.tokens[0]], params);
    }
    let after = b.joined_passes();
    (after.0 - before.0, after.1 - before.1)
}

/// A pass joined to its draft would be drawn with the settings of the draft, and then computed
/// for nothing. So a draft that left out the nucleus runs by itself, and all others join as ever.
#[test]
fn a_draft_without_the_nucleus_is_not_joined() {
    let Some(mut b) = open("free") else { return };
    b.set_join(true);
    begin(&mut b, 1);
    let ranked = SamplerParams {
        top_k: 20,
        ..nucleus(0.9)
    };
    let greedy = SamplerParams {
        top_p: 0.9,
        ..SamplerParams::greedy()
    };
    for (params, joined) in [
        (SamplerParams::default(), ROUNDS),
        (nucleus(0.95), 0),
        (ranked, 0),
        (greedy, 0),
        (SamplerParams::default(), ROUNDS),
    ] {
        let steps = b.chain_steps();
        assert_eq!(rounds(&mut b, &params), (joined, 0), "{params:?}");
        assert_eq!(b.chain_steps() - steps, ROUNDS + 2, "{params:?}");
    }
}

#[test]
fn drafts_without_the_nucleus_go_together() {
    for (filter, steps) in [("std", 0), ("free", 1)] {
        let Some(mut b) = open(filter) else { return };
        let params = nucleus(0.95);
        let asks = [1, 2].map(|c| {
            begin(&mut b, c);
            DraftAsk {
                conversation: c,
                first_token: 7,
                steps: 1,
            }
        });
        let mut picker = Picker { params, calls: 0 };
        let all = b.mtp_draft_group(&asks, &mut picker).unwrap();
        assert!(all.iter().all(|d| d.tokens.len() == 1));
        assert_eq!(b.grouped_drafts().1, steps, "{filter}");
        assert_eq!(picker.calls, if steps == 0 { 2 } else { 0 });
    }
}
