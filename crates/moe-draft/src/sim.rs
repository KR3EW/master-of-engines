//! Simulation of the gate against the cost model: the real driver runs on
//! the toy model with a draft source of a chosen acceptance rate, and the
//! counted passes, rows and draft steps are converted to time with a cost
//! table. Used by a test and by `examples/gate_sim.rs`.

use std::collections::HashMap;

use crate::driver::{Driver, DriverConfig, Policy};
use crate::gate::CostTable;
use crate::model::{
    ConversationId, DraftRequest, DraftSource, ModelDraft, Proposal, Row, RowModel, Token,
    TokenPicker,
};
use crate::stats::Stats;
use crate::stop::StopRules;
use crate::toy::{NoisePicker, OracleSource, ToyConfig, ToyModel, mix, mix3, unit};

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

/// Outcome of one conversation of [`simulate_mixed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConversationOutcome {
    /// True acceptance rate of the draft source in this conversation.
    pub accuracy: f64,
    /// Passes the conversation took part in.
    pub passes: u64,
    /// Draft rows computed for it.
    pub draft_rows: u64,
    /// Tokens it generated.
    pub tokens: u64,
}

impl ConversationOutcome {
    /// Draft rows per pass: the depth the gate gave this conversation on average.
    pub fn mean_depth(&self) -> f64 {
        self.draft_rows as f64 / self.passes.max(1) as f64
    }
}

/// Outcome of [`simulate_mixed`].
#[derive(Debug, Clone, PartialEq)]
pub struct MixedResult {
    /// Tokens per second over all conversations (modelled time).
    pub tokens_per_s: f64,
    /// Per conversation, in the order of the accuracies.
    pub conversations: Vec<ConversationOutcome>,
}

/// A draft source that is right with a different rate in every conversation.
struct MixedOracle {
    truths: HashMap<ConversationId, Vec<Token>>,
    accuracy: HashMap<ConversationId, f64>,
    claimed: f32,
    step_cost_s: f64,
    vocab: u32,
    seed: u64,
}

impl DraftSource for MixedOracle {
    fn name(&self) -> &str {
        "mixed-oracle"
    }

    fn step_cost_s(&self) -> f64 {
        self.step_cost_s
    }

    fn propose(
        &mut self,
        c: ConversationId,
        history: &[Token],
        max_len: usize,
        out: &mut Proposal,
    ) {
        let (Some(truth), Some(&accuracy)) = (self.truths.get(&c), self.accuracy.get(&c)) else {
            return;
        };
        let n = history.len();
        let vocab = self.vocab.max(2);
        for k in 0..max_len {
            let Some(&truth) = truth.get(n + k) else {
                break;
            };
            let h = mix3(self.seed ^ mix(c), n as u64, k as u64);
            let token = if unit(h) < accuracy {
                truth
            } else {
                (truth + 1 + (mix(h) % u64::from(vocab - 1)) as u32) % vocab
            };
            out.push_chain(token, self.claimed);
        }
        out.cost_s = self.step_cost_s * out.nodes.len() as f64;
    }
}

/// The toy model, counting passes and draft rows per conversation.
struct Counting {
    inner: ToyModel,
    passes: HashMap<ConversationId, u64>,
    draft_rows: HashMap<ConversationId, u64>,
}

impl RowModel for Counting {
    type Error = <ToyModel as RowModel>::Error;

    fn vocab_size(&self) -> u32 {
        self.inner.vocab_size()
    }

    fn prefill(&mut self, c: ConversationId, tokens: &[Token]) -> Result<(), Self::Error> {
        self.inner.prefill(c, tokens)
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), Self::Error> {
        for row in rows {
            let counter = if row.parent.is_none() {
                &mut self.passes
            } else {
                &mut self.draft_rows
            };
            *counter.entry(row.conversation).or_default() += 1;
        }
        self.inner.run_pass(rows, picker, picked)
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), Self::Error> {
        self.inner.commit(accepted, requests, drafts)
    }

    fn release(&mut self, c: ConversationId) {
        self.inner.release(c);
    }
}

/// Runs one conversation per entry of `accuracies` at the same time, with one draft source
/// whose acceptance differs per conversation (it claims `setup.claimed` everywhere). With
/// `per_conversation` the gate keeps acceptance statistics per conversation as well; without,
/// it only has the shared ones.
pub fn simulate_mixed(
    setup: &SimSetup,
    accuracies: &[f64],
    per_conversation: bool,
    policy: Policy,
) -> MixedResult {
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
    let mut accuracy = HashMap::new();
    let mut prompts = Vec::new();
    for (c, &a) in accuracies.iter().enumerate() {
        let c = c as u64;
        let prompt = vec![(c % 60) as u32 + 1, 2, 3];
        let mut left = setup.tokens.max(1);
        let mut all = prompt.clone();
        all.extend(ToyModel::reference(&toy, &picker, c, &prompt, |_| {
            left -= 1;
            left == 0
        }));
        truths.insert(c, all);
        accuracy.insert(c, a);
        prompts.push(prompt);
    }
    let cfg = DriverConfig {
        policy,
        max_rows_per_pass: 64,
        max_draft_len: 24,
        cost: setup.cost,
        ..DriverConfig::default()
    };
    let model = Counting {
        inner: ToyModel::new(toy),
        passes: HashMap::new(),
        draft_rows: HashMap::new(),
    };
    let mut driver = Driver::new(model, picker, cfg);
    if !per_conversation {
        driver.gate_mut().set_conversation_weight(0.0);
    }
    let oracle = MixedOracle {
        truths,
        accuracy,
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
    let all = driver.active();
    while driver.active() == all {
        driver.step().expect("toy model");
    }
    let stats = driver.stats().clone();
    let seconds = stats.modelled_seconds(&setup.cost);
    let model = driver.model();
    let conversations = accuracies
        .iter()
        .enumerate()
        .map(|(c, &a)| {
            let c = c as u64;
            ConversationOutcome {
                accuracy: a,
                passes: model.passes.get(&c).copied().unwrap_or(0),
                draft_rows: model.draft_rows.get(&c).copied().unwrap_or(0),
                tokens: driver.generated(c).map_or(0, |t| t.len() as u64),
            }
        })
        .collect();
    MixedResult {
        tokens_per_s: stats.tokens as f64 / seconds,
        conversations,
    }
}

/// The depths per conversation that maximise the tokens per second of passes that hold all
/// conversations, by the formula of the cost model (each conversation `c` with depth `d_c`
/// and acceptance `a_c` yields `1 + a_c + ... + a_c^d_c` tokens per pass), searched over
/// `0..=max_depth` for every conversation.
pub fn analytic_best_mixed(setup: &SimSetup, accuracies: &[f64], max_depth: usize) -> Vec<usize> {
    let n = accuracies.len();
    let mut depths = vec![0usize; n];
    let mut best = (vec![0usize; n], 0.0);
    loop {
        let tokens: f64 = depths
            .iter()
            .zip(accuracies)
            .map(|(&d, &a)| (0..=d).map(|k| a.powi(k as i32)).sum::<f64>())
            .sum();
        let drafts: usize = depths.iter().sum();
        let rate =
            tokens / (setup.cost.pass_seconds(n + drafts) + drafts as f64 * setup.step_cost_s);
        if rate > best.1 {
            best = (depths.clone(), rate);
        }
        // Next combination.
        let mut i = 0;
        while i < n {
            depths[i] += 1;
            if depths[i] <= max_depth {
                break;
            }
            depths[i] = 0;
            i += 1;
        }
        if i == n {
            return best.0;
        }
    }
}
