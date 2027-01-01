//! Work done ahead of its call, and what a refusal is remembered for: a pass computed with its
//! draft survives only what leaves it valid, and a chain that did not fit is tried again once the
//! reason is gone. On the driver that computes nothing, so this needs no device.
//!
//! Needs `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::memory::{GrowOptions, Machine};
use moe_vk::backend::{LaterProof, VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::null_driver;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

struct Known;

impl DraftPicker for Known {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((SamplerParams::greedy(), 1))
    }
}

fn tuning(order: &str) -> KernelTuning {
    let fast = serde_json::json!({"draft_rows": "one", "draft_order": order});
    let v = serde_json::json!({"moe_kernel_tuning": 1, "fast": fast});
    KernelTuning::from_json(&v).unwrap()
}

/// `per_dispatch`: seconds a kernel is planned with.
fn open(grow: Option<Machine>, per_dispatch: f64) -> Option<VkBackend> {
    null_driver::enable(WALK_DEVICES[0]);
    null_driver::take_submissions(null_driver::Answer::Done);
    let mut options = VkOptions {
        max_context: 4096,
        draft_shortlist: true,
        mode: moe_vk::RunMode::Measured,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: per_dispatch,
        },
        kernels: Some(tuning("std")),
        ..VkOptions::default()
    };
    if let Some(machine) = grow {
        options.device.sparse_buffers = true;
        options.grow = Some(GrowOptions {
            tokens: 16_384,
            host_reserve: 0,
            host_floor: 0,
            classes: vec![1024, 4096],
            segment_pages: 4,
            idle_release: None,
            draft_window: None,
            machine: Some(machine),
        });
    }
    // Nobody writes the words the guard looks for.
    options.device.submission_guard = false;
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut b = backend_support::backend(Checkpoint::TinyX32, "work_ahead", options)?;
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    b.open(1).unwrap();
    // This driver always draws the token 0.
    b.set_draft_shortlist(1, &(0..1500).collect::<Vec<_>>());
    Some(b)
}

fn large() -> Option<Machine> {
    Some((64u64 << 30).into())
}

/// Whether accepted rows wait for their copies: closing any conversation submits them.
fn waits(b: &mut VkBackend) -> bool {
    b.open(9).unwrap();
    let before = b.gpu().counters.passes;
    b.close(9).unwrap();
    b.gpu().counters.passes > before
}

fn rows(b: &VkBackend, c: u64, tokens: &[u32]) -> Vec<RowRequest> {
    let at = b.committed_len(c).unwrap();
    (0u32..)
        .zip(tokens)
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: c,
                position: at + u64::from(i),
                parent: i.checked_sub(1),
            },
            token,
            logits: false,
        })
        .collect()
}

/// A pass over `tokens` whose rows are drawn on the device, and its commit.
fn write(b: &mut VkBackend, tokens: &[u32]) -> Result<(), moe_vk::Error> {
    let requests = rows(b, 1, tokens);
    let params = SamplerParams::greedy();
    let specs: Vec<_> = requests
        .iter()
        .map(|r| {
            Some(PickSpec {
                params: &params,
                seed: 1,
                position: r.row.position + 1,
            })
        })
        .collect();
    b.forward_picked(&requests, &specs, &OPTIONS)?;
    b.commit(&(0..tokens.len() as u32).collect::<Vec<_>>())
}

/// A backend whose next pass, over the tokens 0 and 0, has run with the draft before it.
fn joined(grow: Option<Machine>, per_dispatch: f64) -> Option<VkBackend> {
    let mut b = open(grow, per_dispatch)?;
    b.set_join(true);
    b.expect_pair(true);
    write(&mut b, &[7]).unwrap();
    // Each once by itself, for its time; then together.
    for _ in 0..2 {
        write(&mut b, &[0, 0]).unwrap();
        b.mtp_draft_with(1, 0, 1, &mut Known).unwrap();
    }
    Some(b)
}

/// The control: nothing comes between, and the pass is the one that ran ahead.
#[test]
fn a_pass_that_ran_ahead_is_used() {
    let Some(mut b) = joined(None, FAST) else {
        return;
    };
    let before = b.joined_passes();
    write(&mut b, &[0, 0]).unwrap();
    assert_eq!(b.joined_passes(), (before.0 + 1, before.1));
}

/// Memory goes back to the machine between a draft and its pass, and the pages move: the answer
/// goes on.
#[test]
fn memory_that_goes_back_does_not_end_the_answer() {
    let Some(mut b) = joined(large(), FAST) else {
        return;
    };
    // Another conversation came and went, and left free segments. Its passes dropped the pass
    // that ran ahead, so there is a new one.
    b.open(2).unwrap();
    for _ in 0..300 {
        let requests = rows(&b, 2, &[5; 8]);
        b.forward(&requests, &OPTIONS).unwrap();
        b.commit(&(0..8).collect::<Vec<_>>()).unwrap();
    }
    b.close(2).unwrap();
    b.mtp_draft_with(1, 0, 1, &mut Known).unwrap();
    let before = b.memory_state().unwrap().returned;
    b.give_back(0).unwrap();
    assert!(b.memory_state().unwrap().returned > before);
    write(&mut b, &[0, 0]).unwrap();
}

/// Other kernels may round in another way: what the old ones computed is not handed out.
#[test]
fn a_change_of_kernels_drops_the_pass_that_ran_ahead() {
    let Some(mut b) = joined(None, FAST) else {
        return;
    };
    let before = b.joined_passes();
    b.set_kernel_tuning(tuning("chains")).unwrap();
    write(&mut b, &[0, 0]).unwrap();
    assert_eq!(b.joined_passes(), (before.0, before.1 + 1));
}

/// A pass that is stopped has copied the rows that waited. Copying them once more would take
/// what the pass wrote into their slots.
#[test]
fn a_stopped_pass_copies_no_row_again() {
    let Some(mut b) = open(None, FAST) else {
        return;
    };
    write(&mut b, &[7, 8]).unwrap();
    let (budget, abort) = b.submission_limits();
    let before = b.gpu().counters.passes;
    b.set_submission_limits(budget, 0.0);
    let requests = rows(&b, 1, &[9, 10, 11]);
    assert!(b.forward(&requests, &OPTIONS).is_err());
    b.set_submission_limits(budget, abort);
    assert_eq!(
        b.gpu().counters.passes,
        before + 1,
        "one pass and nothing else"
    );
}

/// A draft of no steps submits nothing, so the rows that wait for their copies still do.
#[test]
fn a_draft_of_no_steps_keeps_the_copies_of_the_draft_block() {
    let Some(mut b) = open(None, FAST) else {
        return;
    };
    // The draft block has no row for the first token.
    write(&mut b, &[7]).unwrap();
    let mut kernels = Vec::new();
    for idle_draft in [false, true] {
        write(&mut b, &[7]).unwrap();
        if idle_draft {
            b.mtp_draft(1, 7, 0).unwrap();
        }
        let requests = rows(&b, 1, &[8]);
        b.forward(&requests, &OPTIONS).unwrap();
        kernels.push(b.last.dispatches);
        b.commit(&[0]).unwrap();
    }
    assert_eq!(kernels[0], kernels[1], "kernels of the pass that copies");
}

/// The pass behind a draft reaches into the next class of context, and recorded for that it needs
/// two submissions: the two cannot go together. The rows that wait are not lost with the attempt.
#[test]
fn a_pass_that_outgrows_one_submission_loses_no_row() {
    let Some(mut b) = joined(large(), SLOW) else {
        return;
    };
    while b.committed_len(1).unwrap() < 1016 {
        write(&mut b, &[0; 8]).unwrap();
    }
    while b.committed_len(1).unwrap() < 1023 {
        write(&mut b, &[0]).unwrap();
    }
    let (_, abort) = b.submission_limits();
    // What is recorded stays; what is recorded from now on is cut.
    b.set_submission_limits(SMALL, abort);
    let before = b.gpu().counters.passes;
    let draft = b.mtp_draft_with(1, 0, 1, &mut Known);
    let ran = b.gpu().counters.passes > before;
    assert!(ran || waits(&mut b), "no copy was made, and none waits");
    assert_eq!(draft.unwrap().tokens.len(), 1);
}

/// The states of a pass that ran ahead are those the next pass would take.
#[test]
fn a_pass_that_ran_ahead_takes_no_room_from_the_next() {
    let machine: Machine = (64u64 << 30).into();
    let Some(mut b) = joined(Some(machine.clone()), FAST) else {
        return;
    };
    write(&mut b, &[0, 0]).unwrap();
    // From now on nobody gets more memory.
    machine.set(0);
    let mut held = Vec::new();
    while b.make_room(16).unwrap() {
        held.push(b.checkpoint(1).unwrap());
    }
    held.pop();
    assert!(b.make_room(16).unwrap());
    b.mtp_draft_with(1, 0, 1, &mut Known).unwrap();
    assert!(b.make_room(16).unwrap(), "with a pass that ran ahead");
    let before = b.joined_passes().0;
    write(&mut b, &[0, 0]).unwrap();
    assert_eq!(b.joined_passes().0, before + 1);
}

struct Done;

impl LaterProof for Done {
    fn round(&mut self, _: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        Ok(true)
    }
    fn serve(&mut self, _: &mut VkBackend) -> Result<(), moe_vk::Error> {
        Ok(())
    }
}

/// At the end of what is proven a draft goes alone, and with its pass again once more is proven.
#[test]
fn drafts_go_with_their_pass_again_once_longer_contexts_are_proven() {
    let Some(mut b) = joined(None, FAST) else {
        return;
    };
    write(&mut b, &[0, 0]).unwrap();
    let len = b.committed_len(1).unwrap();
    b.prove_later(len + 1, 0, Box::new(Done));
    b.mtp_draft_with(1, 0, 1, &mut Known).unwrap();
    b.prove_longer().unwrap();
    let before = b.joined_passes().0;
    for _ in 0..3 {
        write(&mut b, &[0, 0]).unwrap();
        b.mtp_draft_with(1, 0, 1, &mut Known).unwrap();
    }
    assert!(b.joined_passes().0 > before);
}

/// Seconds per kernel with which a chain needs several submissions of [`SMALL`] and one of the
/// usual budget.
const SLOW: f64 = 1e-5;
const SMALL: f64 = 2e-4;
/// All in one submission, whatever the budget.
const FAST: f64 = 1e-12;

/// A chain is refused under a small budget and fits the usual one.
#[test]
fn a_chain_is_tried_again_with_a_larger_budget() {
    let Some(mut b) = open(large(), SLOW) else {
        return;
    };
    let (budget, abort) = b.submission_limits();
    b.set_submission_limits(SMALL, abort);
    write(&mut b, &[7]).unwrap();
    write(&mut b, &[7]).unwrap();
    b.mtp_draft_with(1, 7, 2, &mut Known).unwrap();
    assert_eq!(b.chain_steps(), 0, "refused");
    b.set_submission_limits(budget, abort);
    b.mtp_draft_with(1, 7, 2, &mut Known).unwrap();
    assert_eq!(b.chain_steps(), 2, "fits now");
}

/// Without growing memory too, a chain that does not fit is drafted step by step.
#[test]
fn a_chain_that_does_not_fit_is_drafted_step_by_step() {
    let Some(mut b) = open(None, SLOW) else {
        return;
    };
    let (_, abort) = b.submission_limits();
    b.set_submission_limits(SMALL, abort);
    write(&mut b, &[7]).unwrap();
    write(&mut b, &[7]).unwrap();
    let draft = b.mtp_draft_with(1, 7, 2, &mut Known).unwrap();
    assert_eq!(draft.tokens.len(), 2);
    assert_eq!(b.chain_steps(), 0);
}
