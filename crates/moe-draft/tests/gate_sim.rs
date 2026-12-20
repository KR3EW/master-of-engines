//! The gate against the cost model: close to the best fixed depth for every
//! acceptance rate and never noticeably slower than no drafts.

use moe_draft::sim::{SimSetup, analytic_best, analytic_rate, best_fixed_depth, simulate};
use moe_draft::{CostTable, Policy};

fn setup() -> SimSetup {
    SimSetup {
        cost: CostTable::planning_baseline(),
        step_cost_s: CostTable::PLANNING_MODEL_DRAFT_STEP_S,
        accuracy: 0.7,
        claimed: 0.7,
        tokens: 2500,
        conversations: 1,
        seed: 5,
    }
}

#[test]
fn baseline_matches_the_planning_numbers() {
    let s = setup();
    let off = simulate(&s, Policy::Off).tokens_per_s;
    assert!((off - 53.2).abs() < 0.1, "{off}");
    // Planning value for a = 0.5 at depth 1: 62.6 tokens per second.
    let d1 = simulate(&SimSetup { accuracy: 0.5, ..s }, Policy::FixedDepth(1)).tokens_per_s;
    assert!((d1 - 62.6).abs() < 1.5, "{d1}");
}

#[test]
fn simulation_agrees_with_the_formula() {
    for (a, d) in [(0.5, 1), (0.7, 2), (0.9, 5)] {
        let s = SimSetup {
            accuracy: a,
            tokens: 6000,
            ..setup()
        };
        let sim = simulate(&s, Policy::FixedDepth(d)).tokens_per_s;
        let formula = analytic_rate(&s, d);
        assert!(
            (sim / formula - 1.0).abs() < 0.03,
            "a {a} depth {d}: {sim} against {formula}"
        );
    }
    let s = SimSetup {
        accuracy: 0.7,
        tokens: 3000,
        ..setup()
    };
    let (depth, rate) = best_fixed_depth(&s, 6);
    assert!((1..=3).contains(&depth) && rate > 70.0, "{depth} {rate}");
}

#[test]
fn gate_is_near_the_best_depth_and_never_much_below_no_draft() {
    for a in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97] {
        // An honest source and one that claims 0.7 whatever its quality.
        for claimed in [a as f32, 0.7] {
            let s = SimSetup {
                accuracy: a,
                claimed,
                ..setup()
            };
            let off = simulate(&s, Policy::Off).tokens_per_s;
            let gate = simulate(&s, Policy::Gate).tokens_per_s;
            // The optimum by formula; a simulated maximum over depths would be
            // biased upwards by sampling noise.
            let (depth, best) = analytic_best(&s, 24);
            assert!(
                gate >= 0.985 * off,
                "a {a} claimed {claimed}: gate {gate}, off {off}"
            );
            assert!(
                gate >= 0.95 * best,
                "a {a} claimed {claimed}: gate {gate}, best {best} at {depth}"
            );
        }
    }
}

#[test]
fn gate_learns_cheaply_on_short_answers() {
    for a in [0.3, 0.5, 0.7, 0.9] {
        let (mut off, mut gate) = (0.0, 0.0);
        for seed in 0..12 {
            let s = SimSetup {
                accuracy: a,
                claimed: 0.7,
                tokens: 150,
                seed,
                ..setup()
            };
            off += simulate(&s, Policy::Off).tokens_per_s;
            gate += simulate(&s, Policy::Gate).tokens_per_s;
        }
        assert!(gate >= 0.98 * off, "a {a}: gate {gate}, off {off}");
    }
}

#[test]
fn gate_backs_off_with_many_conversations() {
    for conversations in [1, 2, 4, 8, 16] {
        let s = SimSetup {
            accuracy: 0.8,
            claimed: 0.8,
            tokens: 600,
            conversations,
            ..setup()
        };
        let off = simulate(&s, Policy::Off).tokens_per_s;
        let fixed = simulate(&s, Policy::FixedDepth(3)).tokens_per_s;
        let gate = simulate(&s, Policy::Gate);
        let rate = gate.tokens_per_s;
        assert!(
            rate >= 0.985 * off,
            "{conversations}: gate {rate}, off {off}"
        );
        // Depth 3 happens to be the best fixed depth for one conversation.
        assert!(
            rate >= 0.96 * fixed,
            "{conversations}: gate {rate}, fixed {fixed}"
        );
        if conversations == 16 {
            assert!(
                gate.stats.draft_rows * 4 < gate.stats.passes,
                "{:?}",
                gate.stats
            );
        }
    }
}
