//! What the copy rule books for its blocks, against the rows the model was given: a block that was
//! planned and never computed must cost nothing, one that was computed its own rows.

use super::*;
use crate::toy::{NoisePicker, TestRng};
use std::collections::BTreeMap;

const LOST: Token = 999_999;
const TEXT: Token = 1000;

/// Writes a given text, whatever is proposed; behind a wrong token it says [`LOST`].
#[derive(Default)]
struct Script {
    texts: BTreeMap<ConversationId, Vec<Token>>,
    right: Vec<bool>,
    /// The conversation of each row it was given since this was cleared.
    ran: Vec<ConversationId>,
    fail: bool,
}

impl RowModel for Script {
    type Error = String;

    fn vocab_size(&self) -> u32 {
        1_000_000
    }

    fn prefill(&mut self, _: ConversationId, _: &[Token]) -> Result<(), String> {
        Ok(())
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        _: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), String> {
        self.ran.extend(rows.iter().map(|r| r.conversation));
        if std::mem::take(&mut self.fail) {
            return Err("the pass failed".into());
        }
        self.right.clear();
        for row in rows {
            let text = &self.texts[&row.conversation];
            let at = row.position as usize;
            let before = row.parent.is_none_or(|p| self.right[p as usize]);
            let right = before && text.get(at) == Some(&row.token);
            let next = text.get(at + 1).copied().filter(|_| right);
            picked.push(next.unwrap_or(LOST));
            self.right.push(right);
        }
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        _: &[DraftRequest],
        _: &mut Vec<ModelDraft>,
    ) -> Result<(), String> {
        assert!(accepted.iter().all(|&i| self.right[i as usize]));
        Ok(())
    }

    fn release(&mut self, _: ConversationId) {}
}

/// What one conversation did in a pass: rows computed for it, tokens it got.
type Did = BTreeMap<ConversationId, (usize, usize)>;

struct Bench {
    driver: Driver<Script, NoisePicker>,
    answers: BTreeMap<ConversationId, Vec<Token>>,
}

impl Bench {
    fn new() -> Self {
        let cfg = DriverConfig {
            policy: Policy::OneOrTwo,
            max_rows_per_pass: 8,
            copy: CopyConfig {
                blocks: 128,
                ..CopyConfig::up_to(8)
            },
            ..DriverConfig::default()
        };
        let picker = NoisePicker {
            seed: 1,
            temperature: 0.0,
        };
        Self {
            driver: Driver::new(Script::default(), picker, cfg),
            answers: BTreeMap::new(),
        }
    }

    /// Starts a copy of `len` tokens in which those at `wrong` are others.
    fn copy(&mut self, id: ConversationId, len: usize, wrong: &[usize]) {
        let source: Vec<Token> = (TEXT..).take(len).collect();
        let mut answer = source.clone();
        for &i in wrong {
            answer[i] = 7;
        }
        let text = [&source[..], &answer].concat();
        self.driver.model.texts.insert(id, text);
        self.answers.insert(id, answer);
        let stop = StopRules::max_new_tokens(len as u64);
        self.driver.start(id, &source, stop).unwrap();
    }

    /// Rows of the chain that is planned for the next pass.
    fn planned(&self, id: ConversationId) -> usize {
        let conv = self.driver.conversations.iter().find(|c| c.id == id);
        let copy = conv.and_then(|c| c.copy.as_ref());
        copy.map_or(0, |c| c.chain.len() + 1)
    }

    /// What is booked for every running conversation, and how many tokens it has written.
    fn books(&self) -> BTreeMap<ConversationId, (f64, f64, usize)> {
        let all = self.driver.conversations.iter();
        all.filter_map(|c| {
            let (won, passes) = c.copy.as_ref()?.booked();
            Some((c.id, (won, passes, c.tokens.len())))
        })
        .collect()
    }

    /// One pass, with its books held against the rows the model was given.
    fn pass(&mut self) -> Did {
        let before = self.books();
        self.driver.model.ran.clear();
        let failed = self.driver.step().is_err();
        let after = self.books();
        let mut did = Did::new();
        for (id, (won, passes, len)) in before {
            let rows = self.driver.model.ran.iter().filter(|&&r| r == id).count();
            let tokens = self.driver.tokens(id).unwrap().len() - len;
            did.insert(id, (rows, tokens));
            // A conversation that has ended has no books any more.
            let Some(&(won_now, passes_now, _)) = after.get(&id) else {
                assert!(self.driver.finish_reason(id).is_some());
                continue;
            };
            let what = format!("conversation {id}: {rows} rows, {tokens} tokens");
            if failed || rows < 32 {
                assert_eq!(won_now, won, "no block, but one is booked; {what}");
                let eighths = (passes_now - passes) * 8.0;
                let bounds = tokens as f64..=4.0 * tokens as f64;
                assert!(bounds.contains(&eighths), "{eighths} eighths; {what}");
            } else {
                let broken = if tokens < rows { 0.7 } else { 0.0 };
                let instead = tokens.div_ceil(8) as f64;
                let price = 3.0 + 0.0165 * rows as f64 + broken;
                let booked = won_now - won;
                assert!(
                    (booked - (instead - price)).abs() < 1e-9,
                    "booked {booked}, computed {}; {what}",
                    instead - price
                );
                assert_eq!(passes_now, passes + instead, "{what}");
            }
        }
        did
    }

    /// Passes until a block is planned for `id`; how many rows it has.
    fn until_block(&mut self, id: ConversationId) -> usize {
        while self.planned(id) < 32 {
            assert!(self.driver.finish_reason(id).is_none(), "no block");
            self.pass();
        }
        self.planned(id)
    }

    /// Writes all answers to their ends.
    fn finish(&mut self) {
        while self.driver.active() > 0 {
            self.pass();
        }
        for (&id, answer) in &self.answers {
            assert_eq!(self.driver.generated(id).unwrap(), answer);
        }
    }
}

#[test]
fn a_block_cut_to_the_write_path_costs_nothing() {
    let mut b = Bench::new();
    b.copy(1, 1200, &[]);
    b.until_block(1);
    // A prompt is read now, or memory has become short.
    b.driver.set_blocks(0);
    assert_eq!(b.pass()[&1], (8, 8));
    b.driver.set_blocks(128);
    b.finish();
}

/// Three copy at once with blocks left on: the row left over goes to one of them, and the
/// chains planned for the others are cut to nothing.
#[test]
fn a_block_planned_beside_others_costs_nothing() {
    let mut b = Bench::new();
    // Long enough for a block: a shorter text may not lose the price of one.
    for id in 1..=3 {
        b.copy(id, 1200, &[]);
    }
    b.finish();
}

/// A second conversation comes between the plan and its pass, and goes again before its end.
#[test]
fn a_block_that_another_one_displaces_costs_nothing() {
    let mut b = Bench::new();
    b.copy(1, 1200, &[]);
    b.until_block(1);
    b.driver.set_blocks(0);
    b.copy(2, 300, &[]);
    let did = b.pass();
    assert!(did[&1].0 <= 3 && did[&2].0 >= 1, "{did:?}");
    b.driver.remove(2);
    b.answers.remove(&2);
    b.driver.set_blocks(128);
    b.finish();
}

/// A pass that tries a width computes no copied rows: chains planned for it count neither as
/// copied nor as broken.
#[test]
fn a_pass_that_tries_a_width_books_no_copy() {
    let mut b = Bench::new();
    b.copy(1, 600, &[]);
    b.copy(2, 600, &[]);
    // Two share the rows of a pass: one copied row for each.
    while b.planned(1) < 2 || b.planned(2) < 2 {
        assert_eq!(b.driver.active(), 2, "both copy");
        b.pass();
    }
    let before = b.driver.stats().copy.clone();
    b.driver.probe_next();
    let did = b.pass();
    assert_eq!((did[&1], did[&2]), ((1, 1), (1, 1)));
    assert_eq!(b.driver.stats().copy, before);
    b.finish();
    assert!(b.driver.stats().copy.passes > before.passes);
}

/// Cut to a smaller block, it is booked by the rows that were computed, right or wrong.
#[test]
fn a_smaller_block_costs_its_own_rows() {
    let mut b = Bench::new();
    b.copy(1, 4000, &[]);
    while b.until_block(1) < 128 {
        b.pass();
    }
    b.driver.set_blocks(48);
    assert_eq!(b.pass()[&1], (48, 48));

    // The same place again, now with a token that is not the source's inside the block.
    let at = b.driver.generated(1).unwrap().len() - 48;
    let mut b = Bench::new();
    b.copy(1, 4000, &[at + 20]);
    while b.driver.generated(1).unwrap().len() < at {
        b.pass();
    }
    assert_eq!(b.planned(1), 128);
    b.driver.set_blocks(48);
    assert_eq!(b.pass()[&1], (48, 21));
    b.driver.set_blocks(128);
    b.finish();
}

/// A pass that fails books nothing, and the block is booked once when it is computed again; cut
/// in between, it is none.
#[test]
fn a_failed_pass_books_nothing() {
    for blocks in [128, 0] {
        let mut b = Bench::new();
        b.copy(1, 1200, &[]);
        let rows = b.until_block(1);
        b.driver.model.fail = true;
        assert_eq!(b.pass()[&1], (rows, 0));
        b.driver.set_blocks(blocks);
        let again = if blocks > 0 { rows } else { 8 };
        assert_eq!(b.pass()[&1], (again, again));
        b.driver.set_blocks(128);
        b.finish();
    }
}

/// An answer that is stopped inside its block leaves nothing behind for one that waited.
#[test]
fn an_answer_that_ends_in_its_block_books_nothing_elsewhere() {
    let mut b = Bench::new();
    b.copy(1, 1200, &[]);
    let rows = b.until_block(1);
    let at = b.driver.generated(1).unwrap().len();

    let mut b = Bench::new();
    b.copy(1, 1200, &[]);
    b.copy(2, 1200, &[]);
    b.driver.set_paused(2, true);
    b.driver.remove(1);
    let source: Vec<Token> = (TEXT..).take(1200).collect();
    let stop = StopRules {
        eos: vec![TEXT + at as Token + 9],
        ..StopRules::max_new_tokens(1200)
    };
    b.driver.start(1, &source, stop).unwrap();
    while b.driver.generated(1).unwrap().len() < at {
        b.pass();
    }
    let waiting = b.books()[&2];
    assert_eq!(b.pass()[&1], (rows, 10));
    assert!(b.driver.finish_reason(1).is_some());
    assert_eq!(b.books()[&2], waiting);
    b.answers.remove(&1);
    b.driver.set_paused(2, false);
    b.finish();
}

/// Everything at once, from many seeds: rows for blocks that come and go, wrong tokens, passes
/// that fail, others that write, wait and leave.
#[test]
fn every_pass_is_booked_as_computed() {
    let mut rng = TestRng(30);
    let (mut full, mut smaller, mut cut, mut wrong, mut failed) = (0, 0, 0, 0, 0);
    for _ in 0..150 {
        let mut b = Bench::new();
        let every = [40, 150, 100_000][rng.below(3) as usize];
        let len = 1200 + rng.below(1200) as usize;
        let changed: Vec<usize> = (0..len).filter(|_| rng.below(every) == 0).collect();
        b.copy(1, len, &changed);
        let mut others = 1;
        while b.driver.finish_reason(1).is_none() {
            // Mostly alone with all rows, so that blocks are planned at all.
            let event = rng.below(12);
            let blocks = match event {
                0 | 1 => 0,
                2 => [32, 48][rng.below(2) as usize],
                _ => 128,
            };
            b.driver.set_blocks(blocks);
            b.driver.model.fail = event == 3;
            if event == 4 && b.driver.active() < 3 {
                others += 1;
                b.copy(others, 200 + rng.below(1000) as usize, &[]);
            }
            for id in 2..=others {
                b.driver.set_paused(id, rng.below(4) > 0);
                if rng.below(12) == 0 {
                    b.driver.remove(id);
                    b.answers.remove(&id);
                }
            }
            let planned = b.planned(1);
            let (rows, tokens) = b.pass()[&1];
            if planned >= 32 && event == 3 {
                failed += 1;
            } else if rows >= 32 {
                full += usize::from(rows == planned);
                smaller += usize::from(rows < planned);
                wrong += usize::from(tokens < rows);
            } else if planned >= 32 {
                cut += 1;
            }
        }
        b.driver.set_blocks(128);
        for id in 2..=others {
            b.driver.set_paused(id, false);
        }
        b.finish();
    }
    let seen = [full, smaller, cut, wrong, failed];
    assert!(seen.iter().all(|&n| n > 50), "{seen:?}");
}

/// A pass without a draft step says nothing about whether a second one pays.
#[test]
fn a_pass_without_a_draft_is_no_second_step_that_failed() {
    use crate::toy::{ToyConfig, ToyModel};
    let toy = ToyConfig {
        mtp_depth: 2,
        mtp_step_cost_s: 0.001,
        ..ToyConfig::default()
    };
    let cfg = DriverConfig {
        policy: Policy::OneOrTwo,
        max_rows_per_pass: 8,
        ..DriverConfig::default()
    };
    let picker = NoisePicker {
        seed: 1,
        temperature: 0.0,
    };
    let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
    let stop = StopRules::max_new_tokens(1000);
    driver.start(1, &[1, 2, 3], stop).unwrap();
    while !driver.conversations[0].drafted_two {
        driver.step().unwrap();
    }
    let learned = driver.conversations[0].second;
    driver.set_draft(1, Some(false));
    for _ in 0..20 {
        assert_eq!(driver.step().unwrap().rows, 1);
    }
    assert_eq!(driver.conversations[0].second, learned);
}
