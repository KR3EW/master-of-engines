//! The gate against the cost model: close to the best fixed depth for every
//! acceptance rate and never noticeably slower than no drafts.

use moe_draft::sim::{
    SimSetup, analytic_best, analytic_best_mixed, analytic_rate, best_fixed_depth, simulate,
    simulate_mixed,
};
use moe_draft::{CostTable, Gate, GateConfig, Policy};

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

#[test]
fn mixed_conversations_each_get_their_own_depth() {
    let accuracies = [0.4, 0.8];
    let s = SimSetup {
        claimed: 0.6,
        tokens: 3000,
        conversations: 2,
        ..setup()
    };
    let optimum = analytic_best_mixed(&s, &accuracies, 12);
    let own = simulate_mixed(&s, &accuracies, true, Policy::Gate);
    let shared = simulate_mixed(&s, &accuracies, false, Policy::Gate);
    let off = simulate_mixed(&s, &accuracies, true, Policy::Off);
    for result in [&own, &shared] {
        for c in &result.conversations {
            eprintln!(
                "a {}: mean depth {:.2}, {} tokens in {} passes",
                c.accuracy,
                c.mean_depth(),
                c.tokens,
                c.passes
            );
        }
    }
    eprintln!(
        "optimum {optimum:?}; tokens/s: own {:.1}, shared {:.1}, off {:.1}",
        own.tokens_per_s, shared.tokens_per_s, off.tokens_per_s
    );
    // With its own statistics every conversation lands near its optimal depth.
    for (c, &best) in own.conversations.iter().zip(&optimum) {
        assert!(
            (c.mean_depth() - best as f64).abs() <= 0.75,
            "a {}: depth {:.2}, optimum {best}",
            c.accuracy,
            c.mean_depth()
        );
    }
    assert!(own.conversations[1].mean_depth() > own.conversations[0].mean_depth() + 1.0);
    // With shared statistics only, both get about the same depth.
    let gap = shared.conversations[1].mean_depth() - shared.conversations[0].mean_depth();
    assert!(gap.abs() < 0.75, "shared statistics, depth gap {gap:.2}");
    assert!(
        own.tokens_per_s >= shared.tokens_per_s,
        "{own:?} {shared:?}"
    );
    assert!(own.tokens_per_s > off.tokens_per_s);
}

#[test]
fn conversation_statistics_start_from_the_shared_ones_and_can_be_turned_off() {
    let mut gate = Gate::new(CostTable::planning_baseline(), GateConfig::default());
    let source = gate.add_source(0.0);
    // Before any observation every conversation is the shared state.
    let fresh = gate.p_accept_in(9, source, 1, 0.7);
    assert_eq!(fresh, gate.p_accept(source, 1, 0.7));
    for _ in 0..40 {
        gate.record_in(1, source, 1, 0.7, true);
        gate.record_in(2, source, 1, 0.7, false);
    }
    let (good, bad, other) = (
        gate.p_accept_in(1, source, 1, 0.7),
        gate.p_accept_in(2, source, 1, 0.7),
        gate.p_accept_in(3, source, 1, 0.7),
    );
    assert!(good > 0.9 && bad < 0.2, "{good} {bad}");
    // A new conversation starts from the shared statistics (half hits).
    assert!((other - gate.p_accept(source, 1, 0.7)).abs() < 1e-12);
    assert!(other > bad && other < good);
    let estimate = gate.acceptance_in(1, source, 1).unwrap();
    assert!(estimate.rate > 0.8 && estimate.weight > 10.0);
    gate.forget(1);
    assert!((gate.p_accept_in(1, source, 1, 0.7) - other).abs() < 1e-12);
    gate.set_conversation_weight(0.0);
    assert_eq!(
        gate.p_accept_in(2, source, 1, 0.7),
        gate.p_accept(source, 1, 0.7)
    );
}

/// One or two rows: never far behind one row, and ahead of it where the chain holds.
#[test]
fn one_or_two_rows_follow_the_conversation() {
    for (accuracy, least) in [
        (0.2, 0.96),
        (0.4, 0.96),
        (0.6, 0.97),
        (0.8, 1.03),
        (0.95, 1.12),
    ] {
        let s = SimSetup {
            accuracy,
            tokens: 6000,
            ..setup()
        };
        let one = simulate(&s, Policy::FixedDepth(1)).tokens_per_s;
        let rule = simulate(&s, Policy::OneOrTwo).tokens_per_s;
        assert!(
            rule > least * one,
            "accuracy {accuracy}: {rule} against {one}"
        );
    }
}
