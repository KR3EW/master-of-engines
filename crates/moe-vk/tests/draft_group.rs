//! Drafts of several conversations in one step: every number is the one of a draft alone, for
//! two, three and four conversations of different lengths with lists of their own, greedy and
//! with the noise of a sampler. Between the steps conversations leave, come and are stopped, and
//! what is written stays what each writes alone.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise. The packed panel exists
//! only at the width of the real model; here the draws read the lists themselves.

mod backend_support;

use std::collections::BTreeMap;

use backend_support::Checkpoint;
use moe_core::{
    Backend, DraftAsk, DraftPick, DraftPicker, PassOptions, PickSpec, PickedDraft, Row, RowRequest,
};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

/// Every conversation has a seed of its own.
struct Coupled(SamplerParams);

fn seed(conversation: u64) -> u64 {
    conversation * 31 + 5
}

impl DraftPicker for Coupled {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, c: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), seed(c)))
    }
}

fn open(checkpoint: Checkpoint, group: &str) -> Option<VkBackend> {
    let options = VkOptions {
        max_context: 4096,
        max_conversations: 6,
        draft_shortlist: true,
        // One submission for a step, as the folded plan of the write path has it.
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    let mut b = backend_support::backend(checkpoint, "draft_group", options)?;
    let tuning = serde_json::json!({
        "moe_kernel_tuning": 1,
        "fast": {"draft_rows": "one", "draft_group": group}
    });
    b.set_kernel_tuning(KernelTuning::from_json(&tuning).unwrap())
        .unwrap();
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    Some(b)
}

fn token(c: u64, at: u64) -> u32 {
    (c.wrapping_mul(7919)
        .wrapping_add(at)
        .wrapping_mul(2_654_435_761)
        >> 9) as u32
        % 60_000
}

/// Opens a conversation of `n` tokens with a list no other one has.
fn begin(b: &mut VkBackend, c: u64, n: u64) {
    b.open(c).unwrap();
    for at in 0..n {
        let row = RowRequest {
            row: Row {
                conversation: c,
                position: at,
                parent: None,
            },
            token: token(c, at),
            logits: false,
        };
        b.forward(&[row], &OPTIONS).unwrap();
        b.commit(&[0]).unwrap();
    }
    let first = c as u32 * 300;
    let list: Vec<u32> = (first..first + 1500 + first / 2).collect();
    b.set_draft_shortlist(c, &list);
}

fn bits(d: &PickedDraft) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect();
    (d.tokens.clone(), f(&d.probabilities), f(&d.hidden))
}

fn ask(c: u64, first_token: u32) -> DraftAsk {
    DraftAsk {
        conversation: c,
        first_token,
        steps: 1,
    }
}

#[test]
fn a_draft_beside_others_is_the_draft_alone() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(mut b) = open(checkpoint, "together") else {
            return;
        };
        for (c, n) in [(1, 9), (2, 40), (3, 1), (4, 23)] {
            begin(&mut b, c, n);
        }
        assert_eq!(b.drafts_together(), 4);
        let before: Vec<_> = (1..5).map(|c| b.export_state(c).unwrap()).collect();
        let mut compared = 0;
        for params in [SamplerParams::greedy(), SamplerParams::default()] {
            for order in [&[1u64, 2][..], &[2, 1], &[4, 1, 3], &[3, 2, 4, 1], &[2, 4]] {
                let asks: Vec<_> = order.iter().map(|&c| ask(c, token(c, 777))).collect();
                let steps = b.grouped_drafts().1;
                let all = b
                    .mtp_draft_group(&asks, &mut Coupled(params.clone()))
                    .unwrap();
                assert_eq!(b.grouped_drafts().1, steps + 1, "not in one step");
                assert_eq!(b.last.submissions, 1);
                for (a, got) in asks.iter().zip(&all) {
                    let alone = b
                        .mtp_draft_with(
                            a.conversation,
                            a.first_token,
                            1,
                            &mut Coupled(params.clone()),
                        )
                        .unwrap();
                    assert_eq!(alone.tokens.len(), 1);
                    assert_eq!(bits(got), bits(&alone), "{order:?}, {}", a.conversation);
                    compared += 1;
                }
            }
        }
        let after: Vec<_> = (1..5).map(|c| b.export_state(c).unwrap()).collect();
        assert!(before == after, "a draft changed a conversation");
        println!(
            "draft_group {}: {compared} drafts compared",
            checkpoint.name()
        );
    }
}

/// Writes for the conversations of `plan` until each has its tokens; `plan` says from which pass
/// on a conversation is there, and after how many tokens it leaves.
fn write(
    b: &mut VkBackend,
    params: &SamplerParams,
    plan: &[(u64, u64, u64, usize)],
) -> BTreeMap<u64, Vec<u32>> {
    let mut texts: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    let mut last: BTreeMap<u64, u32> = BTreeMap::new();
    let mut drafted: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for pass in 0.. {
        for &(c, from, len, _) in plan {
            if from == pass {
                begin(b, c, len);
                last.insert(c, token(c, len));
            }
        }
        let here: Vec<u64> = last.keys().copied().collect();
        if here.is_empty() {
            break;
        }
        // One row for everybody, then the drafts.
        let mut rows = Vec::new();
        for &c in &here {
            rows.push(RowRequest {
                row: Row {
                    conversation: c,
                    position: b.committed_len(c).unwrap(),
                    parent: None,
                },
                token: last[&c],
                logits: false,
            });
        }
        for (i, c) in here.iter().enumerate() {
            for &t in drafted.get(c).into_iter().flatten() {
                rows.push(RowRequest {
                    row: Row {
                        conversation: *c,
                        position: rows[i].row.position + 1,
                        parent: Some(i as u32),
                    },
                    token: t,
                    logits: false,
                });
            }
        }
        drafted.clear();
        let specs: Vec<_> = rows
            .iter()
            .map(|r| {
                Some(PickSpec {
                    params,
                    seed: seed(r.row.conversation),
                    position: r.row.position + 1,
                })
            })
            .collect();
        let picks: Vec<u32> = b
            .forward_picked(&rows, &specs, &OPTIONS)
            .unwrap()
            .picks
            .iter()
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        let mut keep: Vec<u32> = (0..here.len() as u32).collect();
        for (i, r) in rows.iter().enumerate().skip(here.len()) {
            if picks[r.row.parent.unwrap() as usize] == r.token {
                keep.push(i as u32);
            }
        }
        b.commit(&keep).unwrap();
        for &i in &keep {
            let c = rows[i as usize].row.conversation;
            texts.entry(c).or_default().push(picks[i as usize]);
            last.insert(c, picks[i as usize]);
        }
        let asks: Vec<_> = here.iter().map(|&c| ask(c, last[&c])).collect();
        let drafts = b
            .mtp_draft_group(&asks, &mut Coupled(params.clone()))
            .unwrap();
        for (c, d) in here.iter().zip(drafts) {
            drafted.insert(*c, d.tokens);
        }
        // Who has enough leaves here: its draft was just computed with those of the others.
        for &(c, _, _, want) in plan {
            if texts.get(&c).is_some_and(|t| t.len() >= want) && last.remove(&c).is_some() {
                texts.get_mut(&c).unwrap().truncate(want);
                drafted.remove(&c);
                b.close(c).unwrap();
            }
        }
    }
    texts
}

#[test]
fn users_come_and_go_and_write_what_they_write_alone() {
    // Conversation, first pass, tokens before, tokens to write. The second 2 has the number of
    // one that left, with another text.
    let plan = [(1, 0, 12, 40), (2, 0, 30, 7), (3, 4, 5, 25), (4, 6, 18, 11)];
    for params in [SamplerParams::greedy(), SamplerParams::default()] {
        let (Some(mut alone), Some(mut shared)) = (
            open(Checkpoint::TinyX32, "std"),
            open(Checkpoint::TinyX32, "together"),
        ) else {
            return;
        };
        let got = write(&mut shared, &params, &plan);
        for &(c, _, len, want) in &plan {
            let one = write(&mut alone, &params, &[(c, 0, len, want)]);
            assert_eq!(got[&c], one[&c], "conversation {c}");
        }
        let (drafts, steps) = shared.grouped_drafts();
        assert_eq!(alone.grouped_drafts(), (0, 0));
        println!("draft_group: {drafts} drafts in {steps} steps, same tokens as alone");
        assert!(steps > 10 && drafts > 2 * steps, "{drafts} in {steps}");
    }
}
