//! Timestamps at every barrier of a chain of draft steps (`gpu_timestamps_fine`): each phase has
//! one interval, and the chain keeps its kernels, barriers and way. On the driver that computes
//! nothing, where all times are zero.
//!
//! Needs `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;

struct Greedy;

impl DraftPicker for Greedy {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((SamplerParams::greedy(), 17))
    }
}

fn open(order: &str, timestamps: bool) -> Option<VkBackend> {
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let tuning = serde_json::json!({
        "moe_kernel_tuning": 1,
        "fast": {"draft_rows": "one", "draft_order": order},
    });
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 1,
        draft_shortlist: true,
        gpu_timestamps: timestamps,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        kernels: Some(KernelTuning::from_json(&tuning).unwrap()),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut b = backend_support::backend(Checkpoint::TinyX32, "draft_stages", options)?;
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    b.open(1).unwrap();
    b.set_draft_shortlist(1, &(0..1500).collect::<Vec<_>>());
    let params = SamplerParams::greedy();
    // A chain needs a row of the draft block, which the second token makes.
    for at in 0..2u64 {
        let row = RowRequest {
            row: Row {
                conversation: 1,
                position: at,
                parent: None,
            },
            token: 1000 + at as u32,
            logits: false,
        };
        let spec = PickSpec {
            params: &params,
            seed: 17,
            position: at + 1,
        };
        let options = PassOptions { mtp_context: true };
        b.forward_picked(&[row], &[Some(spec)], &options).unwrap();
        b.commit(&[0]).unwrap();
    }
    Some(b)
}

/// The names of the intervals of a draft, and dispatches and barriers of a chain of one step.
fn draft(b: &mut VkBackend, depth: usize) -> (Vec<String>, (usize, usize)) {
    let before = b.chain_steps();
    b.mtp_draft_with(1, 7, depth, &mut Greedy).unwrap();
    assert_eq!(b.chain_steps() - before, depth as u64);
    let names = b.last.gpu_seconds.keys();
    let names = names.filter(|k| k.starts_with("draft_step/")).cloned();
    let names = names.collect();
    let plan = b.draft_plans();
    let plan = plan
        .first()
        .map_or((0, 0), |(_, p)| (p.dispatches, p.barriers));
    (names, plan)
}

#[test]
fn every_phase_of_a_chain_has_its_interval() {
    for order in ["std", "chains"] {
        let Some(mut plain) = open(order, false) else {
            return;
        };
        let Some(mut b) = open(order, true) else {
            return;
        };
        let (none, want) = draft(&mut plain, 1);
        assert!(none.is_empty() && !plain.last.gpu_seconds.contains_key("draft_step"));
        let (none, coarse) = draft(&mut b, 1);
        assert!(none.is_empty() && b.last.gpu_seconds.contains_key("draft_step"));
        b.set_gpu_timestamps_fine(true).unwrap();
        let (one, fine) = draft(&mut b, 1);
        assert_eq!((coarse, fine), (want, want), "{order}");
        // A phase begins at every barrier, and the first one has none in front.
        assert_eq!(one.len(), want.1 + 1, "{order}: {one:#?}");
        let (three, _) = draft(&mut b, 3);
        for (names, depth) in [(&one, 1), (&three, 3)] {
            let of = |k: usize, label: &str| {
                let step = format!(" step {k}: ");
                let hit = |n: &&String| n.contains(&step) && n.contains(label);
                names.iter().filter(hit).count()
            };
            for k in 1..=depth {
                for label in ["mtp-vec mode 1", "mtp-vec mode 5", "mtp router", "head-"] {
                    assert!(of(k, label) >= 1, "{order}, step {k}, {label}: {names:#?}");
                }
            }
            // The first kernel of the block: beside the copies of the pass before with `chains`.
            let beside = usize::from(order == "chains");
            assert_eq!(of(0, "mtp-vec mode 0"), beside, "{names:#?}");
            assert_eq!(of(1, "mtp-vec mode 0"), 1 - beside, "{names:#?}");
            assert_eq!(of(depth + 1, ""), 0);
            // What is drawn with, the draw and the hidden state; the token for the next step.
            let copies = names.iter().filter(|n| n.ends_with(": copy")).count();
            assert_eq!(copies, 4 * depth - 1, "{order}: {names:#?}");
        }
        // Nothing is left of the last chain in the counters of the next one.
        b.set_gpu_timestamps_fine(false).unwrap();
        assert!(draft(&mut b, 1).0.is_empty());
    }
}

/// Rounds of a drafted token and the pass of two rows that takes it: the intervals of the last
/// draft, the passes that ran in one submission with their draft, and the draft steps.
fn rounds(b: &mut VkBackend, n: usize) -> (Vec<String>, u64, u64) {
    let params = SamplerParams::greedy();
    let before = (b.joined_passes(), b.chain_steps());
    let mut names = Vec::new();
    for _ in 0..n {
        let at = b.committed_len(1).unwrap();
        b.expect_pair(true);
        let draft = b.mtp_draft_with(1, 7, 1, &mut Greedy).unwrap();
        let keys = b.last.gpu_seconds.keys();
        names = (keys.filter(|k| k.starts_with("draft_step/")).cloned()).collect();
        let rows: Vec<_> = [7, draft.tokens[0]]
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: 1,
                    position: at + i as u64,
                    parent: (i > 0).then_some(0),
                },
                token,
                logits: false,
            })
            .collect();
        let specs = [1, 2].map(|i| {
            Some(PickSpec {
                params: &params,
                seed: 17,
                position: at + i,
            })
        });
        let options = PassOptions { mtp_context: true };
        b.forward_picked(&rows, &specs, &options).unwrap();
        b.commit(&[0]).unwrap();
    }
    let joined = b.joined_passes();
    let joined = joined.0 + joined.1 - before.0.0 - before.0.1;
    (names, joined, b.chain_steps() - before.1)
}

/// With `join` a draft and its pass are one submission, whose times nobody could tell apart. So
/// timestamps keep them apart, and the chain has every interval it has without `join`.
#[test]
fn timestamps_keep_a_draft_and_its_pass_apart() {
    let Some(mut b) = open("std", false) else {
        return;
    };
    b.set_join(true);
    let (none, joined, _) = rounds(&mut b, 12);
    assert!(none.is_empty() && joined > 0, "{joined}");

    let mut seen = Vec::new();
    for join in [false, true] {
        let mut b = open("std", true).unwrap();
        b.set_gpu_timestamps_fine(true).unwrap();
        b.set_join(join);
        let (names, joined, steps) = rounds(&mut b, 12);
        assert_eq!((joined, steps), (0, 12), "{join}");
        seen.push(names);
    }
    assert!(seen[0].len() > 10, "{:#?}", seen[0]);
    assert_eq!(seen[0], seen[1]);
}
