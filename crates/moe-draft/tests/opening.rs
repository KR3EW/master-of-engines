//! A first token the caller expects ([`Driver::set_opening`]): checked in the first pass like any
//! draft. Right, it saves that pass; wrong, it costs a row. The tokens never change.

use moe_draft::toy::{NoisePicker, TestRng, ToyConfig, ToyModel};
use moe_draft::{CopyConfig, Driver, DriverConfig, Policy, StopRules, Token};

type Toy = Driver<ToyModel, NoisePicker>;

const PICKER: NoisePicker = NoisePicker {
    seed: 5,
    temperature: 0.8,
};

fn prompt(c: u64) -> Vec<Token> {
    (0..20 + c as u32 * 3)
        .map(|i| (i * 5 + c as u32) % 11)
        .collect()
}

fn driver(cfg: DriverConfig) -> Toy {
    let toy = ToyConfig {
        mtp_depth: 2,
        ..ToyConfig::default()
    };
    Driver::new(ToyModel::new(toy), PICKER, cfg)
}

fn start(d: &mut Toy, c: u64, max: u64) {
    d.start(c, &prompt(c), StopRules::max_new_tokens(max))
        .unwrap();
}

/// What the conversation writes without any draft.
fn plain(c: u64, max: u64) -> Vec<Token> {
    let mut d = driver(DriverConfig {
        policy: Policy::Off,
        ..DriverConfig::default()
    });
    start(&mut d, c, max);
    d.run().unwrap();
    d.generated(c).unwrap().to_vec()
}

fn one(policy: Policy) -> DriverConfig {
    DriverConfig {
        policy,
        max_rows_per_pass: 8,
        ..DriverConfig::default()
    }
}

#[test]
fn a_right_one_brings_the_second_token_in_the_first_pass() {
    let want = plain(0, 20);
    for policy in [Policy::OneOrTwo, Policy::Gate, Policy::All] {
        let mut d = driver(one(policy));
        start(&mut d, 0, 20);
        d.set_opening(0, Some(want[0]));
        let report = d.step().unwrap();
        assert_eq!(report.rows, 2, "{policy:?}");
        assert_eq!(report.tokens, [(0, want[0]), (0, want[1])], "{policy:?}");
        d.run().unwrap();
        assert_eq!(d.generated(0).unwrap(), want, "{policy:?}");
        let opening = d.stats().opening;
        assert_eq!((opening.rows, opening.accepted), (1, 1), "only once");
    }
}

#[test]
fn a_wrong_one_costs_a_row_and_no_token() {
    let want = plain(0, 20);
    let mut d = driver(one(Policy::OneOrTwo));
    start(&mut d, 0, 20);
    d.set_opening(0, Some(want[0] ^ 1));
    let report = d.step().unwrap();
    assert_eq!((report.rows, report.tokens.len()), (2, 1));
    d.run().unwrap();
    assert_eq!(d.generated(0).unwrap(), want);
    let opening = d.stats().opening;
    assert_eq!((opening.rows, opening.accepted), (1, 0));
}

#[test]
fn it_needs_drafts_and_room() {
    let first = plain(0, 20)[0];
    let rows = |policy, draft, max, token| {
        let mut d = driver(one(policy));
        start(&mut d, 0, max);
        d.set_draft(0, draft);
        d.set_opening(0, token);
        d.step().unwrap().rows
    };
    assert_eq!(rows(Policy::OneOrTwo, None, 2, Some(first)), 2);
    assert_eq!(rows(Policy::Off, None, 2, Some(first)), 1);
    assert_eq!(rows(Policy::OneOrTwo, Some(false), 2, Some(first)), 1);
    assert_eq!(rows(Policy::OneOrTwo, None, 1, Some(first)), 1, "no second");
    assert_eq!(rows(Policy::OneOrTwo, None, 2, Some(u32::MAX)), 1);
    assert_eq!(rows(Policy::OneOrTwo, None, 2, None), 1);
}

/// Also where so many write that nobody drafts: it takes the place of the row it saves. Never more
/// rows than a pass may have, and none in a pass that tries a width.
#[test]
fn several_begin_together_within_the_rows_of_a_pass() {
    let rows = |users: u64, probe: bool| {
        let mut d = driver(DriverConfig {
            draft_conversations: 1,
            ..one(Policy::OneOrTwo)
        });
        for c in 0..users {
            start(&mut d, c, 20);
            d.set_opening(c, Some(plain(c, 1)[0]));
        }
        if probe {
            d.probe_next();
        }
        let report = d.step().unwrap();
        let got = (report.rows, report.tokens.len());
        d.run().unwrap();
        for c in 0..users {
            assert_eq!(d.generated(c).unwrap(), plain(c, 20), "{users} {c}");
        }
        got
    };
    assert_eq!(rows(3, false), (6, 6));
    assert_eq!(rows(6, false), (8, 8));
    assert_eq!(rows(8, false), (8, 8));
    assert_eq!(rows(3, true), (3, 3));
}

#[test]
fn it_changes_no_token_beside_drafts_and_copies() {
    let mut accepted = 0;
    for run in 0..400u64 {
        let mut rng = TestRng(run + 1);
        let users = 1 + rng.below(5);
        let mut d = driver(DriverConfig {
            policy: [
                Policy::Gate,
                Policy::OneOrTwo,
                Policy::FixedDepth(1),
                Policy::All,
            ][rng.below(4) as usize],
            conversations_per_pass: 1 + rng.below(5) as usize,
            by_cost: rng.below(2) == 0,
            copy: CopyConfig::up_to(4),
            ..one(Policy::Gate)
        });
        for c in 0..users {
            start(&mut d, c, 40);
            let guess = plain(c, 1)[0] ^ u32::from(rng.below(3) == 0);
            d.set_opening(c, Some(guess));
            for _ in 0..rng.below(6) {
                assert!(d.step().unwrap().rows <= 8);
            }
        }
        d.run().unwrap();
        for c in 0..users {
            assert_eq!(d.generated(c).unwrap(), plain(c, 40), "run {run}, {c}");
        }
        accepted += d.stats().opening.accepted;
    }
    assert!(accepted > 300, "{accepted}");
}
