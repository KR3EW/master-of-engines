//! Users that come and go while others copy: no pass is wider than its limit, and every answer
//! has the tokens of a conversation written alone.

use moe_draft::TokenPicker;
use moe_draft::toy::{NoisePicker, TestRng, ToyConfig, ToyModel};
use moe_draft::{ConversationId, CopyConfig, Driver, DriverConfig, Policy, StopRules, Token};

/// Repeats a period, with a sampled token now and then.
#[derive(Clone, Copy)]
struct Copying(NoisePicker);
impl TokenPicker for Copying {
    fn pick(&self, c: ConversationId, position: u64, logits: &[f32]) -> Token {
        if (position * 7 + c).is_multiple_of(61) {
            self.0.pick(c, position, logits)
        } else {
            (position % 13) as Token
        }
    }
}

#[test]
fn a_pass_never_exceeds_its_rows_when_users_come_and_go() {
    let toy = ToyConfig {
        mtp_depth: 2,
        ..ToyConfig::default()
    };
    let picker = Copying(NoisePicker {
        seed: 3,
        temperature: 0.8,
    });
    let (mut wide, mut eight) = (Vec::new(), 0);
    for run in 0..400u64 {
        let mut rng = TestRng(run + 1);
        let places = [4, 8][rng.below(2) as usize];
        let rows = 4 + rng.below(5) as usize;
        let max = [4, 8][rng.below(2) as usize].max(places);
        let policy = [Policy::FixedDepth(1), Policy::OneOrTwo, Policy::Gate][rng.below(3) as usize];
        let cfg = DriverConfig {
            policy,
            max_rows_per_pass: max,
            conversations_per_pass: places,
            draft_conversations: 1 + rng.below(4) as usize,
            // Every other run with the chain that only grows for one conversation alone.
            copy: if run % 2 == 0 {
                CopyConfig::rows(rows)
            } else {
                CopyConfig::up_to(rows)
            },
            ..DriverConfig::default()
        };
        let limit = |users: usize| max.max(if run % 2 == 0 || users == 1 { rows } else { 4 });
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        let mut open: Vec<(u64, Vec<Token>)> = Vec::new();
        let mut next = 0;
        for step in 0..150 {
            if open.len() < 8 && rng.below(6) == 0 {
                let prompt: Vec<Token> = (0..13 * (1 + rng.below(4)) as u32)
                    .map(|i| i % 13)
                    .collect();
                let n = 20 + rng.below(120);
                driver
                    .start(next, &prompt, StopRules::max_new_tokens(n))
                    .unwrap();
                open.push((next, prompt));
                next += 1;
            }
            if !open.is_empty() && rng.below(25) == 0 {
                let i = rng.below(open.len() as u64) as usize;
                let (c, prompt) = open.remove(i);
                check(&driver, &toy, &picker, c, &prompt);
                driver.remove(c).unwrap();
            }
            let n = driver.active();
            let got = driver.step().unwrap().rows;
            eight += usize::from(run % 2 == 1 && n == 1 && got == 8);
            if got > limit(n) {
                wide.push((run, step, n, places, rows, max, got));
            }
        }
        for (c, prompt) in &open {
            check(&driver, &toy, &picker, *c, prompt);
        }
    }
    assert!(eight > 20, "the wide chain was hardly used: {eight}");
    assert!(
        wide.is_empty(),
        "{} passes too wide, first (run, step, users, places, copy rows, rows, got): {:?}",
        wide.len(),
        &wide[..wide.len().min(5)]
    );
}

fn check(
    driver: &Driver<ToyModel, Copying>,
    toy: &ToyConfig,
    picker: &Copying,
    c: u64,
    prompt: &[Token],
) {
    let got = driver.generated(c).unwrap();
    if got.is_empty() {
        return;
    }
    let mut left = got.len();
    let want = ToyModel::reference(toy, picker, c, prompt, |_| {
        left -= 1;
        left == 0
    });
    assert_eq!(got, want, "conversation {c}");
}
