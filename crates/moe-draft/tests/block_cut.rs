//! A block that is planned and then cut, because a prompt is read or another conversation writes
//! before its pass ([`Driver::set_blocks`]), keeps no later block away.

use std::collections::HashMap;

use moe_draft::toy::NoisePicker;
use moe_draft::{
    ConversationId, CopyConfig, DraftRequest, Driver, DriverConfig, ModelDraft, Policy, Row,
    RowModel, StopRules, Token, TokenPicker,
};

/// Writes a given text; all that is proposed here is right.
#[derive(Default)]
struct Script(HashMap<ConversationId, Vec<Token>>);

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
        for row in rows {
            let text = &self.0[&row.conversation];
            assert_eq!(text[row.position as usize], row.token);
            picked.push(*text.get(row.position as usize + 1).unwrap_or(&0));
        }
        Ok(())
    }

    fn commit(
        &mut self,
        _: &[u32],
        _: &[DraftRequest],
        _: &mut Vec<ModelDraft>,
    ) -> Result<(), String> {
        Ok(())
    }

    fn release(&mut self, _: ConversationId) {}
}

/// Rows of each pass of an unchanged copy of `len` tokens. From pass `at` on a prompt is read
/// during `reading` passes, and then another conversation writes `beside` tokens. Before each
/// pass the driver is set as the engine does it. Also the first pass alone again.
fn write(len: usize, at: usize, reading: usize, beside: usize) -> (Vec<usize>, usize) {
    let source: Vec<Token> = (1000..1000 + len as Token).collect();
    let other: Vec<Token> = (500_000..500_100).collect();
    let mut model = Script::default();
    model.0.insert(1, [&source[..], &source].concat());
    model.0.insert(2, other.clone());
    let picker = NoisePicker {
        seed: 1,
        temperature: 0.0,
    };
    let cfg = DriverConfig {
        policy: Policy::OneOrTwo,
        max_rows_per_pass: 8,
        copy: CopyConfig {
            edits: true,
            blocks: 128,
            ..CopyConfig::up_to(8)
        },
        ..DriverConfig::default()
    };
    let mut driver = Driver::new(model, picker, cfg);
    let stop = |n: usize| StopRules::max_new_tokens(n as u64);
    driver.start(1, &source, stop(len)).unwrap();
    let (mut rows, mut again) = (Vec::new(), 0);
    while driver.finish_reason(1).is_none() {
        let now = rows.len();
        if beside > 0 && now == at + reading {
            driver.start(2, &other[..10], stop(beside)).unwrap();
        }
        let alone = driver.active() == 1 && !(at..at + reading).contains(&now);
        if !alone {
            again = now + 1;
        }
        driver.set_blocks(if alone { 128 } else { 0 });
        rows.push(driver.step().unwrap().rows);
        assert!(alone || rows[now] <= 8, "{} rows beside others", rows[now]);
    }
    assert_eq!(driver.generated(1).unwrap(), source);
    (rows, again)
}

/// Once the answer is written alone again, a block follows in the second pass at the latest: what
/// blocks may cost is as much as before.
#[test]
fn blocks_go_on_behind_one_that_was_cut() {
    for len in [1200, 1600, 2400, 4000] {
        let (alone, _) = write(len, usize::MAX, 0, 0);
        let first = alone.iter().position(|&rows| rows >= 32).unwrap();
        for (reading, beside) in [(1, 0), (5, 0), (0, 8), (3, 8)] {
            let (rows, again) = write(len, first, reading, beside);
            assert!(again > first);
            assert!(
                rows[again..again + 2].iter().any(|&rows| rows >= 32),
                "{len} tokens, {reading} passes beside a prompt, {beside} tokens beside another \
                 answer: {:?}",
                &rows[first..]
            );
        }
    }
}
