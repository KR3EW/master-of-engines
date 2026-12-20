//! Simulates the cost gate against the planning cost table and prints
//! tokens per second without drafts, with fixed depth 3, with the gate and
//! with the best fixed depth by the cost formula, for a range of acceptance
//! rates.
//!
//! Run with `cargo run --release -p moe-draft --example gate_sim`.

use moe_draft::sim::{SimSetup, analytic_best, simulate};
use moe_draft::{CostTable, Policy};

fn mean_depth(r: &moe_draft::sim::SimResult) -> f64 {
    r.stats.draft_rows as f64 / r.stats.passes as f64
}

fn main() {
    let base = SimSetup {
        cost: CostTable::planning_baseline(),
        step_cost_s: CostTable::PLANNING_MODEL_DRAFT_STEP_S,
        accuracy: 0.7,
        claimed: 0.7,
        tokens: 20_000,
        conversations: 1,
        seed: 11,
    };
    println!(
        "One conversation, {} tokens, base {:.2} ms, row {:.2} ms, draft step {:.2} ms",
        base.tokens,
        base.cost.pass_base_s * 1e3,
        base.cost.row_s * 1e3,
        base.step_cost_s * 1e3
    );
    println!(
        "| a | no draft | fixed 3 | gate (source claims a) | gate (source claims 0.7) | optimum by formula (depth) | gate / optimum | mean gate depth |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for a in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97] {
        let s = SimSetup {
            accuracy: a,
            claimed: a as f32,
            ..base
        };
        let off = simulate(&s, Policy::Off).tokens_per_s;
        let fixed = simulate(&s, Policy::FixedDepth(3)).tokens_per_s;
        let gate = simulate(&s, Policy::Gate);
        let flat = simulate(&SimSetup { claimed: 0.7, ..s }, Policy::Gate);
        let (depth, best) = analytic_best(&s, 24);
        println!(
            "| {a:.2} | {off:.1} | {fixed:.1} | {:.1} | {:.1} | {best:.1} ({depth}) | {:.3} | {:.2} |",
            gate.tokens_per_s,
            flat.tokens_per_s,
            gate.tokens_per_s / best,
            mean_depth(&gate),
        );
    }

    println!();
    println!("Short answers (150 tokens, mean of 200 seeds): the cost of learning");
    println!("| a | no draft | fixed 3 | gate (source claims 0.7) | optimum by formula (depth) |");
    println!("|---:|---:|---:|---:|---:|");
    for a in [0.3, 0.5, 0.7, 0.9] {
        let mut sums = [0.0f64; 3];
        for seed in 0..200 {
            let s = SimSetup {
                accuracy: a,
                claimed: 0.7,
                tokens: 150,
                seed,
                ..base
            };
            sums[0] += simulate(&s, Policy::Off).tokens_per_s;
            sums[1] += simulate(&s, Policy::FixedDepth(3)).tokens_per_s;
            sums[2] += simulate(&s, Policy::Gate).tokens_per_s;
        }
        let (depth, best) = analytic_best(
            &SimSetup {
                accuracy: a,
                ..base
            },
            24,
        );
        println!(
            "| {a:.2} | {:.1} | {:.1} | {:.1} | {:.1} ({depth}) |",
            sums[0] / 200.0,
            sums[1] / 200.0,
            sums[2] / 200.0,
            best
        );
    }

    println!();
    println!(
        "Several conversations, a = 0.8, until the first of them has 3000 tokens (tokens per second in total)"
    );
    println!("| conversations | no draft | fixed 3 | gate | draft rows per pass (gate) |");
    println!("|---:|---:|---:|---:|---:|");
    for g in [1, 2, 4, 8, 16] {
        let s = SimSetup {
            accuracy: 0.8,
            claimed: 0.8,
            tokens: 3000,
            conversations: g,
            ..base
        };
        let gate = simulate(&s, Policy::Gate);
        println!(
            "| {g} | {:.1} | {:.1} | {:.1} | {:.2} |",
            simulate(&s, Policy::Off).tokens_per_s,
            simulate(&s, Policy::FixedDepth(3)).tokens_per_s,
            gate.tokens_per_s,
            mean_depth(&gate),
        );
    }
}
