//! A pass or a draft that fails leaves every conversation as it was. The rows accepted last wait
//! in their slots until the next submission copies them to their pages, and that submission may
//! be the one that fails.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftAsk, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

fn open(test: &str) -> Option<VkBackend> {
    open_with(test, None)
}

fn open_with(test: &str, kernels: Option<KernelTuning>) -> Option<VkBackend> {
    let options = VkOptions {
        max_context: 4096,
        // Submissions of their own, so that the pass that fails has begun.
        mode: moe_vk::RunMode::Measured,
        draft_shortlist: true,
        kernels,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    let mut b = backend_support::backend(Checkpoint::TinyX32, test, options)?;
    b.open(1).unwrap();
    b.open(2).unwrap();
    Some(b)
}

/// The next rows of some conversations, given as (conversation, tokens).
fn rows(b: &VkBackend, chains: &[(u64, &[u32])]) -> Vec<RowRequest> {
    let mut out: Vec<RowRequest> = Vec::new();
    for (c, tokens) in chains {
        let at = b.committed_len(*c).unwrap();
        for (i, &token) in tokens.iter().enumerate() {
            out.push(RowRequest {
                row: Row {
                    conversation: *c,
                    position: at + i as u64,
                    parent: (i > 0).then(|| out.len() as u32 - 1),
                },
                token,
                logits: false,
            });
        }
    }
    out
}

fn write(b: &mut VkBackend, chains: &[(u64, &[u32])]) {
    let requests = rows(b, chains);
    b.forward(&requests, &OPTIONS).unwrap();
    b.commit(&(0..requests.len() as u32).collect::<Vec<_>>())
        .unwrap();
}

/// Every key and value of the trunk and of the draft block.
fn state(b: &VkBackend, c: u64) -> Vec<Vec<u32>> {
    let s = b.export_state(c).unwrap();
    s.attn
        .iter()
        .chain(&s.mtp)
        .flat_map(|a| [&a.k, &a.v, &a.ki])
        .map(|x| x.iter().map(|x| x.to_bits()).collect())
        .collect()
}

fn same(want: &[Vec<u32>], got: &[Vec<u32>], what: &str) {
    assert_eq!(want.len(), got.len());
    let wrong: Vec<usize> = (0..want.len()).filter(|&i| want[i] != got[i]).collect();
    assert!(wrong.is_empty(), "{what}: arrays {wrong:?} differ");
    let numbers = || want.iter().flatten().map(|x| f32::from_bits(*x));
    assert!(numbers().all(f32::is_finite) && numbers().any(|x| x != 0.0));
}

/// The pass of one conversation takes too long. It has copied the rows of the pass before and
/// written its own into their slots; the other conversation keeps what it had.
#[test]
fn a_pass_that_is_stopped_costs_no_other_conversation_a_row() {
    let Some(mut b) = open("a_pass_that_is_stopped") else {
        return;
    };
    let (budget, abort) = b.submission_limits();
    write(&mut b, &[(1, &[1000, 1001]), (2, &[2000, 2001])]);
    write(&mut b, &[(1, &[1002]), (2, &[2002])]);
    let want = state(&b, 2);
    b.set_submission_limits(budget, 0.0);
    let requests = rows(&b, &[(1, &[1003, 1004, 1005])]);
    assert!(b.forward(&requests, &OPTIONS).is_err());
    b.set_submission_limits(budget, abort);
    same(&want, &state(&b, 2), "after the pass");
    // What waits is copied now, if anything still does.
    b.checkpoint(2).unwrap();
    b.close(1).unwrap();
    same(&want, &state(&b, 2), "after the end of the other one");
    println!("ran: a stopped pass");
}

/// A draft of no steps, and one that fails before it runs, keep the rows that wait.
#[test]
fn a_draft_that_does_nothing_keeps_the_rows_that_wait() {
    let Some(mut b) = open("a_draft_that_does_nothing") else {
        return;
    };
    write(&mut b, &[(1, &[1000, 1001, 1002])]);
    write(&mut b, &[(1, &[1003, 1004])]);
    let want = state(&b, 1);
    assert!(b.mtp_draft(1, 7, 0).unwrap().tokens.is_empty());
    same(&want, &state(&b, 1), "after no step");
    println!("ran: a draft of no steps");
}

struct Greedy;

impl DraftPicker for Greedy {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((SamplerParams::greedy(), 1))
    }
}

struct Drawn;

impl DraftPicker for Drawn {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((SamplerParams::default(), 1))
    }
}

fn tuned(test: &str, fast: serde_json::Value, chain: bool) -> Option<VkBackend> {
    let tuning = serde_json::json!({"moe_kernel_tuning": 1, "fast": fast});
    let mut b = open_with(test, Some(KernelTuning::from_json(&tuning).unwrap()))?;
    b.set_draft_chain(chain);
    b.set_draft_shortlist_in_step(true);
    let _ = b.join_without_time_limit();
    let _ = b.draft_behind_without_time_limit();
    let list: Vec<u32> = (0..4096).collect();
    b.set_draft_shortlist(1, &list);
    b.set_draft_shortlist(2, &list);
    Some(b)
}

/// Drafts that are stopped: step by step, as a chain, for two conversations at once, and with the
/// pass behind them. None changes what either conversation has committed.
#[test]
fn a_draft_that_is_stopped_costs_no_row() {
    let ways = [
        ("steps", false, "std"),
        ("chain", true, "std"),
        ("group", true, "together"),
        ("joined", true, "std"),
    ];
    for (way, chain, group) in ways {
        let fast = serde_json::json!({"draft_rows": "one", "draft_group": group});
        let Some(mut b) = tuned("a_draft_that_is_stopped", fast, chain) else {
            return;
        };
        let (budget, abort) = b.submission_limits();
        write(&mut b, &[(1, &[1000, 1001]), (2, &[2000, 2001])]);
        if way == "joined" {
            // Each once by itself, for its time.
            b.set_join(true);
            b.expect_pair(true);
            b.mtp_draft_with(1, 7, 1, &mut Greedy).unwrap();
            write(&mut b, &[(1, &[1002, 1003])]);
            // Now together; the pass after it is another one.
            b.mtp_draft_with(1, 7, 1, &mut Greedy).unwrap();
        }
        write(&mut b, &[(1, &[1004]), (2, &[2002, 2003])]);
        assert_eq!(b.joined_passes().1, u64::from(way == "joined"));
        let want = (state(&b, 1), state(&b, 2));
        let chained = b.chain_steps();
        b.set_submission_limits(budget, 0.0);
        let failed = if way == "group" {
            let ask = |conversation| DraftAsk {
                conversation,
                first_token: 7,
                steps: 1,
            };
            b.mtp_draft_group(&[ask(2), ask(1)], &mut Greedy).is_err()
        } else {
            b.mtp_draft_with(1, 7, 1, &mut Greedy).is_err()
        };
        assert!(failed, "{way}");
        b.set_submission_limits(budget, abort);
        assert_eq!(b.chain_steps(), chained, "{way}");
        for (c, want) in [(1, &want.0), (2, &want.1)] {
            same(want, &state(&b, c), &format!("{way}, conversation {c}"));
        }
        // Whatever still waits is copied now.
        b.open(3).unwrap();
        b.close(3).unwrap();
        for (c, want) in [(1, &want.0), (2, &want.1)] {
            same(
                want,
                &state(&b, c),
                &format!("{way}, conversation {c}, later"),
            );
        }
        println!("ran: a stopped draft, {way}");
    }
}

/// A pass that is stopped together with the draft behind it, while rows of its own conversation
/// wait because the last draft was ready and nothing was submitted for it.
#[test]
fn a_pass_stopped_with_the_draft_behind_it_costs_no_row() {
    let fast = serde_json::json!({"draft_rows": "one", "ahead": "draft"});
    let Some(mut b) = tuned("a_pass_stopped_with_the_draft", fast, true) else {
        return;
    };
    let (budget, abort) = b.submission_limits();
    let params = SamplerParams::default();
    let pass = |b: &mut VkBackend, token: u32| {
        let requests = rows(b, &[(1, &[token])]);
        let spec = PickSpec {
            params: &params,
            seed: 1,
            position: requests[0].row.position + 1,
        };
        let pass = b.forward_picked(&requests, &[Some(spec)], &OPTIONS)?;
        Ok::<u32, moe_vk::Error>(pass.picks[0].as_ref().unwrap().as_ref().unwrap().token)
    };
    let mut token = 1000;
    for _ in 0..40 {
        token = pass(&mut b, token).unwrap();
        b.commit(&[0]).unwrap();
        let used = b.drafts_behind().0;
        if b.committed_len(1).unwrap() > 1 {
            b.mtp_draft_with(1, token, 1, &mut Drawn).unwrap();
        }
        if b.drafts_behind().0 > used {
            let want = state(&b, 1);
            b.set_submission_limits(budget, 0.0);
            assert!(pass(&mut b, token).is_err());
            b.set_submission_limits(budget, abort);
            same(&want, &state(&b, 1), "after the pass and its draft");
            b.checkpoint(1).unwrap();
            println!("ran: a stopped pass with the draft behind it");
            return;
        }
    }
    panic!(
        "no draft was ready: {:?}, {:?}",
        b.drafts_behind(),
        b.write_times()
    );
}
