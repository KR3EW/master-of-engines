//! Simulation of the gate against the cost model: the real driver runs on
//! the toy model with a draft source of a chosen acceptance rate, and the
//! counted passes, rows and draft steps are converted to time with a cost
//! table. Used by a test and by `examples/gate_sim.rs`.

use std::collections::HashMap;

use crate::driver::{Driver, DriverConfig, Policy};
use crate::gate::CostTable;
use crate::stats::Stats;
use crate::stop::StopRules;
use crate::toy::{NoisePicker, OracleSource, ToyConfig, ToyModel};

/// What to simulate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimSetup {
    /// True cost of a pass; also given to the gate.
    pub cost: CostTable,
    /// Cost of one draft step in seconds.
    pub step_cost_s: f64,
    /// True acceptance rate per draft step.
    pub accuracy: f64,
    /// Probability the draft source claims for its tokens.
    pub claimed: f32,
    /// Tokens generated per conversation.
    pub tokens: u64,
    /// Number of conversations generated at the same time.
    pub conversations: usize,
    /// Seed of model, picker and draft errors.
    pub seed: u64,
}

/// Outcome of a simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct SimResult {
    /// Modelled time in seconds.
    pub seconds: f64,
    /// Tokens per second over all conversations.
    pub tokens_per_s: f64,
    /// Counters of the run.
    pub stats: Stats,
}

/// Runs the driver with `policy` and returns the modelled speed.
pub fn simulate(setup: &SimSetup, policy: Policy) -> SimResult {
    let toy = ToyConfig {
        vocab: 64,
        order: 2,
        seed: setup.seed,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: setup.seed ^ 0xABCD,
        temperature: 1.0,
    };
    let mut truths = HashMap::new();
    let mut prompts = Vec::new();
    for c in 0..setup.conversations.max(1) as u64 {
        let prompt = vec![(c % 60) as u32 + 1, 2, 3];
        let mut left = setup.tokens.max(1);
        let mut all = prompt.clone();
        all.extend(ToyModel::reference(&toy, &picker, c, &prompt, |_| {
            left -= 1;
            left == 0
        }));
        truths.insert(c, all);
        prompts.push(prompt);
    }
    let cfg = DriverConfig {
        policy,
        max_rows_per_pass: 64,
        max_draft_len: 24,
        cost: setup.cost,
        ..DriverConfig::default()
    };
    let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
    let oracle = OracleSource {
        truths,
        accuracy: setup.accuracy,
        claimed: setup.claimed,
        step_cost_s: setup.step_cost_s,
        vocab: toy.vocab,
        seed: setup.seed ^ 0x77,
    };
    // The toy model, picker and oracle cannot fail; a failure here is a bug.
    driver.add_source(Box::new(oracle)).expect("one source");
    for (c, prompt) in prompts.iter().enumerate() {
        driver
            .start(
                c as u64,
                prompt,
                StopRules::max_new_tokens(setup.tokens.max(1)),
            )
            .expect("fresh conversation");
    }
    // Measured until the first conversation ends, so that the tail with
    // fewer conversations does not blur the comparison.
    let all = driver.active();
    while driver.active() == all {
        driver.step().expect("toy model");
    }
    let stats = driver.stats().clone();
    let seconds = stats.modelled_seconds(&setup.cost);
    SimResult {
        seconds,
        tokens_per_s: stats.tokens as f64 / seconds,
        stats,
    }
}

/// The best fixed depth for `setup` among `0..=max_depth` and its speed.
pub fn best_fixed_depth(setup: &SimSetup, max_depth: usize) -> (usize, f64) {
    let mut best = (0, 0.0);
    for d in 0..=max_depth {
        let policy = if d == 0 {
            Policy::Off
        } else {
            Policy::FixedDepth(d)
        };
        let rate = simulate(setup, policy).tokens_per_s;
        if rate > best.1 {
            best = (d, rate);
        }
    }
    best
}

/// Expected tokens per second of one conversation at a fixed depth by the
/// formula of the cost model: `n(d, a) / (T(d + 1) + d * step)` with
/// `n(d, a) = 1 + a + ... + a^d`.
pub fn analytic_rate(setup: &SimSetup, depth: usize) -> f64 {
    let a = setup.accuracy;
    let tokens: f64 = (0..=depth).map(|k| a.powi(k as i32)).sum();
    tokens / (setup.cost.pass_seconds(depth + 1) + depth as f64 * setup.step_cost_s)
}

/// The depth in `0..=max_depth` with the highest [`analytic_rate`], and that
/// rate.
pub fn analytic_best(setup: &SimSetup, max_depth: usize) -> (usize, f64) {
    (0..=max_depth)
        .map(|d| (d, analytic_rate(setup, d)))
        .fold((0, 0.0), |m, x| if x.1 > m.1 { x } else { m })
}
