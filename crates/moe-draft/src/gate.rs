//! The cost gate: decides which proposed rows are worth computing.
//!
//! Model of a pass: `T(rows) = pass_base_s + rows * row_s`. A pass over the
//! mandatory rows alone yields one token per conversation. A further row `k`
//! yields a token with probability `P_k` (the probability that it is reached
//! and accepted) and costs `row_s` (plus the cost of drafting it, if that
//! cost is not spent yet). With `R` the tokens per second the pass is
//! expected to deliver so far, row `k` pays off exactly if
//!
//! ```text
//! P_k > cost_k * R
//! ```
//!
//! Rows are added in descending order of `P_k`; every added row raises `R`,
//! so the threshold tightens by itself with depth and with the number of
//! active conversations. "No drafting when the acceptance rate is poor",
//! "depth by confidence" and "no drafts above N conversations" are limit
//! cases of this one rule.
//!
//! The gate learns acceptance per source and depth from every proposal,
//! whether a row was spent on it or not: the next committed tokens show
//! whether a proposed token would have been accepted. Learning therefore
//! costs no rows and needs no probing phase.
//!
//! The statistics are kept for all conversations together and, starting from
//! those, for every conversation on its own (`*_in` methods), so that a
//! conversation in which drafts are often right (code, a copied text) gets
//! deeper drafts than one in which they are seldom right (free prose), even
//! when both run in the same passes.

use crate::beside::{Beside, Offers, Plan};
use std::collections::{BinaryHeap, HashMap};

/// Number of depth buckets of the acceptance statistics; deeper tokens share
/// the last bucket.
pub const DEPTH_BUCKETS: usize = 16;

/// Number of bins over the claimed probability of a source whose claims are
/// read through bins ([`ClaimReading::Binned`]).
pub const CLAIM_BINS: usize = 10;

/// Decay of the bin statistics per observation of a depth bucket (a window of
/// about 200 observations: bins need more data than one rate).
const BIN_DECAY: f64 = 0.995;

/// Weight, in observations, with which a bin starts from the rate of its depth.
const BIN_WEIGHT: f64 = 8.0;

/// How the gate turns the probability a source claims for a token into the
/// probability it plans with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ClaimReading {
    /// The claim times a correction factor learnt per source, depth and
    /// conversation (observed hits over the sum of the claims). Right for a
    /// source whose claim is a probability that is off by a factor.
    #[default]
    Scaled,
    /// The acceptance measured per depth in the conversation, times how much
    /// more or less often tokens with a claim in the same bin were right than
    /// the tokens of that depth on average (learnt over all conversations).
    /// The claim only has to order the tokens; a claim that says nothing
    /// leaves the measured acceptance. Right for drafts drawn with the same
    /// noise as the target, whose drawn probability says little about whether
    /// the target draws the same token.
    Binned,
}

/// Time model of a pass.
///
/// A gate without a device profile starts from such a table and refits it from the
/// passes it observes ([`Gate::observe_pass`]). What the starting table then stands for is
/// its shape, the share of a pass that one further row costs; its level follows the
/// observed passes from the first one on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostTable {
    /// Time of a pass that does not depend on the number of rows (dense
    /// trunk, head, kernel launches), in seconds.
    pub pass_base_s: f64,
    /// Time per row (expert reads, per-row state), in seconds.
    pub row_s: f64,
}

impl CostTable {
    /// Planning values for one conversation of the reference model at
    /// 240 GB/s: 53.2 tokens per second without drafts (18.8 ms per pass),
    /// 4.13 ms per further row. Modelled, not measured.
    pub const fn planning_baseline() -> Self {
        Self {
            pass_base_s: 0.014_667,
            row_s: 0.004_13,
        }
    }

    /// Planning value for one draft step of the model's own draft head.
    pub const PLANNING_MODEL_DRAFT_STEP_S: f64 = 0.000_94;

    /// Time of a pass over `rows` rows.
    pub fn pass_seconds(&self, rows: usize) -> f64 {
        self.pass_base_s + rows as f64 * self.row_s
    }
}

impl Default for CostTable {
    fn default() -> Self {
        Self::planning_baseline()
    }
}

/// Measured pass times of a device by row count: the time of a pass with
/// `r` rows is `pass_s[r - 1]`. Backends compute a pass in fixed row stages
/// (a pass of three rows can cost as much as one of four, a pass of five as
/// much as one of eight), so the time per further row is neither constant nor
/// growing smoothly; a gate with a profile chooses rows and draft depths by
/// the rate of the whole pass instead of a constant price per row.
#[derive(Debug, Clone, PartialEq)]
pub struct CostProfile {
    /// Seconds of a pass with 1, 2, ... rows (at least one entry; beyond the
    /// last entry the last step is continued linearly).
    pub pass_s: Vec<f64>,
}

impl CostProfile {
    /// A profile from pass times; `None` if empty or not finite and positive.
    pub fn new(pass_s: Vec<f64>) -> Option<Self> {
        (!pass_s.is_empty() && pass_s.iter().all(|t| t.is_finite() && *t > 0.0))
            .then_some(Self { pass_s })
    }

    /// Time of a pass with `rows` rows (at least one).
    pub fn pass_seconds(&self, rows: usize) -> f64 {
        let n = self.pass_s.len();
        let r = rows.max(1);
        if r <= n {
            return self.pass_s[r - 1];
        }
        let last = self.pass_s[n - 1];
        let step = if n >= 2 {
            (last - self.pass_s[n - 2]).max(0.0)
        } else {
            last
        };
        last + (r - n) as f64 * step
    }
}

/// Weight, in observations, of each of the two pseudo-observations the fit of the
/// cost table starts from (they reproduce the starting table and decay with every
/// observed pass).
const FIT_PRIOR_WEIGHT: f64 = 4.0;

/// Row counts of the two pseudo-observations.
const FIT_PRIOR_ROWS: (usize, usize) = (1, 9);

/// Least price of a further row the fit accepts, as a share of the mean observed
/// pass: a slope that the measurements put at zero or below still leaves a row a
/// price, so that hopeless candidates are not computed.
const MIN_ROW_SHARE: f64 = 0.01;

/// Observed drafts after which the step cost of a source with a planned cost
/// ([`Gate::plan_step_cost`]) follows a moving average.
const STEP_SETTLE: u32 = 4;

/// Decay of the measured pass time per row count (per observation of that
/// row count).
const PROFILE_DECAY: f64 = 0.9;

/// Weight, in observations, of the profile's own value for a row count.
const PROFILE_WEIGHT: f64 = 3.0;

/// A pass slower than this many times the profile's value is not learnt from.
const PROFILE_OUTLIER: f64 = 4.0;

/// Settings of the gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateConfig {
    /// Decay of the acceptance statistics per observation of a bucket
    /// (0.98 is a window of about 50 observations).
    pub decay: f64,
    /// Weight of the starting assumption "the source's own estimate is
    /// right", in observations.
    pub prior_weight: f64,
    /// A source with draft cost that the gate would not ask (or would ask
    /// less deep) is asked one step deeper about every this many passes, so
    /// that a source that got better is noticed. 0 turns this off. The only
    /// price is that one draft step.
    pub explore_every: u32,
    /// Decay of the pass-time fit per observed pass.
    pub cost_decay: f64,
    /// Acceptance assumed for a source that has not been observed yet when
    /// deciding how deep to ask it.
    pub prior_accept: f64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            decay: 0.98,
            prior_weight: 2.0,
            explore_every: 16,
            cost_decay: 0.98,
            prior_accept: 0.6,
        }
    }
}

/// Passes over which [`SecondStep`] averages what a second draft step brought.
const SECOND_WINDOW: f64 = 16.0;

/// While the second step does not pay, it is still drafted every this many passes.
const SECOND_PROBE: u32 = 32;

/// Whether the draft head takes a second step in a conversation
/// ([`crate::Policy::OneOrTwo`]). It does as long as the running mean of its surplus is
/// not negative: what the row behind it is expected to bring beyond its price (nothing
/// if the row is not computed), minus the price of the step itself. All in tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SecondStep {
    surplus: f64,
    asked: u32,
}

impl SecondStep {
    /// Draft two steps now?
    pub fn ask(&mut self) -> bool {
        self.asked = self.asked.wrapping_add(1);
        self.surplus >= 0.0 || self.asked.is_multiple_of(SECOND_PROBE)
    }

    /// Two steps were drafted: `gain` of the second row beyond its price, `step` the
    /// price of the second step.
    pub fn learn(&mut self, gain: f64, step: f64) {
        if gain.is_finite() && step.is_finite() {
            self.surplus += (gain.max(0.0) - step - self.surplus) / SECOND_WINDOW;
        }
    }
}

/// Weight of one pass in the running mean of [`DraftPays`].
const PAYS_WINDOW: f64 = 8.0;

/// Whether a draft step of one conversation pays while others write in the same pass
/// ([`crate::DriverConfig::by_cost`]): the running mean of what its row brought beyond the time
/// it took, minus the price of the step. All in tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftPays {
    surplus: f64,
}

impl DraftPays {
    /// Draft for the next pass?
    pub fn yes(&self) -> bool {
        self.surplus >= 0.0
    }

    /// A step was drafted: `gain` of its row beyond its price, 0 if it got none, and the
    /// price of the step. What was lost counts for no more than a part of a step, so that a
    /// few passes that pay bring the drafts back.
    pub fn learn(&mut self, gain: f64, step: f64) {
        if gain.is_finite() && step.is_finite() {
            self.surplus += (gain - step - self.surplus) / PAYS_WINDOW;
            self.surplus = self.surplus.max(-step / 4.0);
        }
    }
}

/// How much faster a narrower pass must be before conversations take turns.
const WIDTH_GAIN: f64 = 1.03;

/// At most one pass in so many tries a width ([`Gate::probe_width`]).
const PROBE_EVERY: u32 = 16;

/// After this many observations the median replaces the starting table.
/// A former winner may still need a second look after a transient slowdown.
const PROBE_ENOUGH: usize = 8;

/// Tries of one width, whether or not their times counted.
const PROBE_TRIES: u32 = 16;

/// The last times of passes with one row count.
#[derive(Debug, Clone, Copy, Default)]
struct WidthTimes {
    last: [f64; PROBE_ENOUGH],
    seen: u64,
    tries: u32,
    /// The full width won a regular decision, even if it still used the starting table.
    won: bool,
    skipped: u32,
}

impl WidthTimes {
    fn known(&self) -> bool {
        self.seen >= PROBE_ENOUGH as u64
    }

    /// The median, once there are enough: the first use of a program or a hiccup in a few of them
    /// would otherwise keep a width from getting a chance to win.
    fn usual(&self) -> Option<f64> {
        let mut sorted = self.last;
        sorted.sort_unstable_by(f64::total_cmp);
        let mid = PROBE_ENOUGH / 2;
        self.known().then(|| (sorted[mid - 1] + sorted[mid]) / 2.0)
    }
}

/// State of [`Gate::probe_width`].
#[derive(Debug, Clone, Default)]
struct WidthProbes {
    /// Passes asked about since the last try.
    since: u32,
    /// By row count.
    times: Vec<WidthTimes>,
}

impl WidthProbes {
    fn of(&mut self, rows: usize) -> &mut WidthTimes {
        if self.times.len() < rows {
            self.times.resize(rows, WidthTimes::default());
        }
        &mut self.times[rows - 1]
    }
}

/// A candidate row offered to [`Gate::select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateCandidate {
    /// Index of the candidate whose row precedes this one, or `None` if it
    /// follows a mandatory row.
    pub parent: Option<u32>,
    /// Probability that the row is reached and its token accepted.
    pub p_reach: f64,
    /// Candidates that are not eligible are never selected.
    pub eligible: bool,
}

#[derive(Debug, Clone)]
struct SourceState {
    step_cost_s: f64,
    /// The step cost is a planning value in the units of the starting cost
    /// table ([`Gate::plan_step_cost`]): until a draft of the source was
    /// observed it follows the level of the observed passes.
    step_planned: bool,
    /// Drafts of the source observed since its step cost was planned.
    step_seen: u32,
    trials: [f64; DEPTH_BUCKETS],
    hits: [f64; DEPTH_BUCKETS],
    claimed: [f64; DEPTH_BUCKETS],
    asks: u64,
    reading: ClaimReading,
    bin_trials: [[f64; CLAIM_BINS]; DEPTH_BUCKETS],
    bin_hits: [[f64; CLAIM_BINS]; DEPTH_BUCKETS],
}

pub(crate) fn claim_bin(claimed: f64) -> usize {
    if claimed.is_finite() {
        ((claimed.clamp(0.0, 1.0) * CLAIM_BINS as f64) as usize).min(CLAIM_BINS - 1)
    } else {
        0
    }
}

/// Acceptance statistics of one source within one conversation.
#[derive(Debug, Clone, Default)]
struct ConvSourceState {
    trials: [f64; DEPTH_BUCKETS],
    hits: [f64; DEPTH_BUCKETS],
    claimed: [f64; DEPTH_BUCKETS],
}

/// Default of [`Gate::set_conversation_weight`].
pub const DEFAULT_CONVERSATION_WEIGHT: f64 = 6.0;

/// Learned acceptance of one source at one depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcceptanceEstimate {
    /// Weight of the observations behind the estimate.
    pub weight: f64,
    /// Observed acceptance rate (hits / trials); `prior_accept` without
    /// observations.
    pub rate: f64,
    /// Factor applied to the probabilities the source claims.
    pub calibration: f64,
}

/// Decayed sums of the observed passes: weights, rows, rows squared, seconds,
/// rows times seconds.
#[derive(Debug, Clone, Copy, Default)]
struct Fit {
    s0: f64,
    s1: f64,
    s2: f64,
    t0: f64,
    t1: f64,
}

/// The cost gate. One gate serves all conversations of a driver.
#[derive(Debug, Clone)]
pub struct Gate {
    chain_factors: [f64; 3],
    cfg: GateConfig,
    cost: CostTable,
    /// The table the fit started from: the shape of a pass before any pass
    /// with drafts was observed.
    prior: CostTable,
    /// What is left of the weight of the starting table's pseudo-observations.
    prior_weight: f64,
    sources: Vec<SourceState>,
    fit: Fit,
    last_rate: f64,
    /// Statistics per conversation and source; start from the shared ones.
    conversations: HashMap<u64, Vec<ConvSourceState>>,
    conversation_weight: f64,
    /// Pass times by row count, if the gate plans with a device profile.
    profile: Option<CostProfile>,
    /// Observed pass times by row count: (decayed weight, decayed sum).
    observed: Vec<(f64, f64)>,
    /// Tries passes of all writing conversations now and then ([`Gate::set_width_probes`]).
    widths: Option<WidthProbes>,
    /// Tries drafts beside other conversations ([`Gate::set_draft_probes`]).
    beside: Option<Beside>,
}

#[derive(PartialEq)]
struct HeapItem {
    p: f64,
    index: u32,
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.p
            .total_cmp(&other.p)
            .then(other.index.cmp(&self.index))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn bucket(depth: u32) -> usize {
    (depth.max(1) as usize - 1).min(DEPTH_BUCKETS - 1)
}

impl Gate {
    /// A gate with the given cost table and settings.
    pub fn new(cost: CostTable, cfg: GateConfig) -> Self {
        let mut gate = Self {
            chain_factors: [1.; 3],
            cfg,
            cost,
            prior: cost,
            prior_weight: FIT_PRIOR_WEIGHT,
            sources: Vec::new(),
            fit: Fit::default(),
            last_rate: 0.0,
            conversations: HashMap::new(),
            conversation_weight: DEFAULT_CONVERSATION_WEIGHT,
            profile: None,
            observed: Vec::new(),
            widths: None,
            beside: None,
        };
        gate.set_cost_table(cost);
        gate
    }

    /// Current cost table.
    pub fn cost_table(&self) -> CostTable {
        self.cost
    }

    /// Replaces the cost table (e.g. after a calibration at start-up). The
    /// running fit restarts from the new values.
    pub fn set_cost_table(&mut self, cost: CostTable) {
        self.cost = cost;
        self.prior = cost;
        self.prior_weight = FIT_PRIOR_WEIGHT;
        self.fit = Fit::default();
    }

    /// Plans with pass times by row count from `profile` (measured on the
    /// device), corrected by the pass times observed since
    /// ([`observe_pass`](Self::observe_pass)), instead of the linear cost
    /// table. Rows and draft depths are then chosen by the rate of the whole
    /// pass. `None` returns to the linear table.
    pub fn set_cost_profile(&mut self, profile: Option<CostProfile>) {
        self.profile = profile;
        self.observed.clear();
        self.set_width_probes(self.widths.is_some());
        self.set_draft_probes(self.beside.is_some());
    }

    /// The device profile the gate plans with, if any.
    pub fn cost_profile(&self) -> Option<&CostProfile> {
        self.profile.as_ref()
    }

    /// Time of a pass with `rows` rows as the gate expects it: from the
    /// profile and the observed pass times if there is a profile, else from
    /// the linear cost table.
    pub fn expected_pass_seconds(&self, rows: usize) -> f64 {
        let Some(profile) = &self.profile else {
            return self.cost.pass_seconds(rows);
        };
        let r = rows.max(1);
        let prior = profile.pass_seconds(r);
        if let Some(beside) = &self.beside {
            return beside
                .pass_seconds(r)
                .unwrap_or_else(|| prior * beside.level(r, |n| profile.pass_seconds(n)));
        }
        // Row counts not observed yet scale with how far the observed ones
        // are from the profile.
        let (mut obs, mut prof) = (0.0, 0.0);
        for (i, &(w, sum)) in self.observed.iter().enumerate() {
            if w > 0.0 {
                obs += sum;
                prof += w * profile.pass_seconds(i + 1);
            }
        }
        let scale = if prof > 0.0 {
            (obs / prof).clamp(0.25, 4.0)
        } else {
            1.0
        };
        match self.observed.get(r - 1) {
            Some(&(w, sum)) if w > 0.0 => {
                (sum + PROFILE_WEIGHT * prior * scale) / (w + PROFILE_WEIGHT)
            }
            _ => prior * scale,
        }
    }

    /// Switches the draft probes on or off (the default) and forgets what they have measured.
    ///
    /// With them, while two to four conversations write by [`crate::DriverConfig::by_cost`], a
    /// pass with drafts is computed now and then although the times known so far speak against
    /// it, and measured times replace the starting table. The gate only learns the times of
    /// passes that are computed: a row count that its profile holds for too dear would never be
    /// corrected. Who drafts is then decided for all of them together, so that nobody is left
    /// behind for a few tokens more in sum. Nothing without a profile.
    pub fn set_draft_probes(&mut self, on: bool) {
        self.beside = on.then(Beside::default);
    }

    /// Whether the gate decides with draft probes: switched on, and there is a profile.
    pub(crate) fn probes_drafts(&self) -> bool {
        self.beside.is_some() && self.profile.is_some()
    }

    /// Records that one step of the model's draft head took `seconds` for `conversations` at
    /// once. Without [draft probes](Self::set_draft_probes) nothing is kept: the price of a
    /// draft is then the average of [`observe_draft`](Self::observe_draft).
    pub fn observe_draft_step(&mut self, conversations: usize, seconds: f64) {
        let valid = (1..=64).contains(&conversations) && seconds.is_finite() && seconds >= 0.0;
        if let Some(beside) = self.beside.as_mut().filter(|_| valid) {
            beside.learn_step(conversations, seconds);
        }
    }

    /// Who drafts for the next pass, which has a row for each of the `offers` anyway and `room`
    /// for more; `None` without draft probes.
    pub(crate) fn plan_drafts(
        &mut self,
        offers: &[&Offers],
        may: &[bool],
        room: usize,
        held: bool,
    ) -> Option<Plan> {
        self.profile.as_ref()?;
        let mut beside = self.beside.take()?;
        let n = offers.len() + room.min(offers.len());
        // What a pass takes by what was learned so far.
        self.beside = Some(beside.clone());
        let pass: Vec<f64> = (1..=n).map(|r| self.expected_pass_seconds(r)).collect();
        let plan = beside.plan(offers, may, room, held, &|r| pass[r - 1], self.step_cost(0));
        self.beside = Some(beside);
        Some(plan)
    }

    /// Registers a source and returns its index.
    pub fn add_source(&mut self, step_cost_s: f64) -> usize {
        self.sources.push(SourceState {
            step_cost_s: sanitize_cost(step_cost_s),
            step_planned: false,
            step_seen: 0,
            trials: [0.0; DEPTH_BUCKETS],
            hits: [0.0; DEPTH_BUCKETS],
            claimed: [0.0; DEPTH_BUCKETS],
            asks: 0,
            reading: ClaimReading::Scaled,
            bin_trials: [[0.0; CLAIM_BINS]; DEPTH_BUCKETS],
            bin_hits: [[0.0; CLAIM_BINS]; DEPTH_BUCKETS],
        });
        self.sources.len() - 1
    }

    /// How the claims of `source` are read ([`ClaimReading::Scaled`] unless
    /// set).
    pub fn set_claim_reading(&mut self, source: usize, reading: ClaimReading) {
        if let Some(s) = self.sources.get_mut(source) {
            s.reading = reading;
        }
    }

    /// How the claims of `source` are read.
    pub fn claim_reading(&self, source: usize) -> Option<ClaimReading> {
        self.sources.get(source).map(|s| s.reading)
    }

    /// Sets the cost of one draft step of `source`, in seconds on this backend
    /// (measured, or from a device profile).
    pub fn set_step_cost(&mut self, source: usize, step_cost_s: f64) {
        if let Some(s) = self.sources.get_mut(source) {
            s.step_cost_s = sanitize_cost(step_cost_s);
            s.step_planned = false;
            s.step_seen = 0;
        }
    }

    /// Marks the step cost of `source` as a planning value that belongs to the
    /// starting cost table: a share of a pass, not seconds on this backend. Until
    /// a draft of the source was observed, the gate plans with that cost scaled
    /// to the level of the observed passes; the first observed drafts then
    /// replace it ([`observe_draft`](Self::observe_draft)). For the model's own
    /// draft head on a backend without a device profile: with its planning
    /// value in seconds, a backend with passes shorter than that value would
    /// never ask the head and so never learn what a step really costs.
    pub fn plan_step_cost(&mut self, source: usize) {
        if let Some(s) = self.sources.get_mut(source) {
            s.step_planned = true;
            s.step_seen = 0;
        }
    }

    /// Initialize source zero with per-step times at each depth. Keep learning
    /// a common level from measured drafts while preserving the ratios.
    pub fn set_chain_times(&mut self, times: [f64; 3]) {
        if times.iter().all(|t| t.is_finite() && *t > 0.) {
            self.set_step_cost(0, times[0]);
            self.chain_factors = times.map(|t| t / times[0]);
        }
    }
    fn step_factor(&self, source: usize, depth: usize) -> f64 {
        if source == 0 && (1..=3).contains(&depth) {
            self.chain_factors[depth - 1]
        } else {
            1.
        }
    }
    fn depth_step(&self, source: usize, depth: usize) -> f64 {
        self.step_cost(source) * self.step_factor(source, depth)
    }

    /// Prices of a second draft row and of the second step of the model's draft head for
    /// `conversation`, in tokens: the time each adds, times the rate of passes with one
    /// draft row. `mandatory` rows are in the pass anyway.
    pub fn second_prices(&self, conversation: u64, mandatory: usize) -> (f64, f64) {
        let m = mandatory.max(1);
        let one = self.expected_pass_seconds(m + 1);
        let row = (self.expected_pass_seconds(m + 2) - one).max(0.0);
        let first = self.depth_step(0, 1);
        let step = (2.0 * self.depth_step(0, 2) - first).max(0.0);
        let rate = (m as f64 + self.typical_in(conversation, 0, 1)) / (one + first);
        (rate * row, rate * step)
    }

    /// Prices, in tokens, of each of `drafted` rows beside `mandatory` ones and of one step of
    /// the model's draft head: the time each adds, times the rate of a pass without drafts.
    pub fn shared_prices(&self, mandatory: usize, drafted: usize) -> (f64, f64) {
        let m = mandatory.max(1);
        let plain = self.expected_pass_seconds(m);
        let rate = m as f64 / plain;
        let more = (self.expected_pass_seconds(m + drafted) - plain).max(0.0);
        let step = rate * self.depth_step(0, 1);
        (rate * more / drafted.max(1) as f64, step)
    }

    /// How many of `running` conversations write together for the most tokens per second:
    /// all of them unless a narrower pass is clearly better, since with fewer they take turns.
    pub fn best_width(&self, running: usize, most: usize) -> usize {
        let all = running.min(most).max(1);
        let rate = |n: usize| n as f64 / self.width_seconds(n);
        let clear = (1..all).filter(|&n| rate(n) > rate(all) * WIDTH_GAIN);
        clear
            .max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
            .unwrap_or(all)
    }

    /// What a pass of `rows` conversations takes, for [`best_width`](Self::best_width): with
    /// width probes its own times alone as soon as there are enough of them.
    fn width_seconds(&self, rows: usize) -> f64 {
        let times = self.widths.as_ref().and_then(|w| w.times.get(rows - 1));
        times
            .and_then(WidthTimes::usual)
            .unwrap_or_else(|| self.expected_pass_seconds(rows))
    }

    /// Switches [`probe_width`](Self::probe_width) on or off (the default) and forgets what it
    /// has measured.
    pub fn set_width_probes(&mut self, on: bool) {
        self.widths = on.then(WidthProbes::default);
    }

    /// The width to try in the pass that comes, if one is due: all of the `running`
    /// conversations, at most `most`, where [`best_width`](Self::best_width) takes fewer by a
    /// guess. The gate only learns the times of passes that are computed, so a width that its
    /// profile holds for too dear would never be corrected.
    ///
    /// Ask once per eligible pass. At most one in 16 tries a width, up to 16 tries per width.
    /// After eight measurements retry only a width previously chosen as the full width,
    /// at most once in 64 missed opportunities at that width. Never probe a subset.
    /// `None` without a profile: the linear table always takes all of them.
    pub fn probe_width(&mut self, running: usize, most: usize) -> Option<usize> {
        self.profile.as_ref()?;
        let all = running.min(most).max(1);
        if all > 64 {
            return None;
        }
        let narrower = self.best_width(running, most) < all;
        let widths = self.widths.as_mut()?;
        widths.since = widths.since.saturating_add(1);
        let due = widths.since >= PROBE_EVERY;
        let times = widths.of(all);
        if !narrower {
            times.won = true;
            times.skipped = 0;
            return None;
        }
        if times.tries >= PROBE_TRIES {
            return None;
        }
        if times.known() {
            times.skipped = times.skipped.saturating_add(1);
            if !times.won || times.skipped < 64 {
                return None;
            }
        }
        if !due {
            return None;
        }
        times.skipped = 0;
        times.tries += 1;
        widths.since = 0;
        Some(all)
    }

    /// Passes of `rows` rows whose time counted since the width probes were switched on.
    pub fn width_measurements(&self, rows: usize) -> u64 {
        let times = self
            .widths
            .as_ref()
            .and_then(|w| w.times.get(rows.max(1) - 1));
        times.map_or(0, |t| t.seen)
    }

    /// Records that `source` reported `seconds` for a proposal of `steps`
    /// tokens; the cost per step follows as a moving average. For a source
    /// with a planned step cost ([`plan_step_cost`](Self::plan_step_cost)) the
    /// first four observations count differently: the cost is the
    /// smallest of them (the first use of a draft program can take many times
    /// its price), and the moving average starts from there.
    pub fn observe_draft(&mut self, source: usize, steps: usize, seconds: f64) {
        let seconds = seconds / self.step_factor(source, steps);
        let Some(s) = self.sources.get_mut(source) else {
            return;
        };
        if steps > 0 && seconds.is_finite() && seconds >= 0.0 {
            let step = seconds / steps as f64;
            if s.step_planned && s.step_seen < STEP_SETTLE {
                s.step_cost_s = if s.step_seen == 0 {
                    step
                } else {
                    s.step_cost_s.min(step)
                };
                s.step_seen += 1;
            } else {
                s.step_cost_s += 0.1 * (step - s.step_cost_s);
            }
        }
    }

    /// Cost of one draft step of `source` as the gate plans with it.
    pub fn step_cost(&self, source: usize) -> f64 {
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        if s.step_planned && s.step_seen == 0 {
            s.step_cost_s * self.level()
        } else {
            s.step_cost_s
        }
    }

    /// How long a pass with one row takes against what the starting cost table
    /// says (1 before any pass was observed, and with a device profile, whose
    /// costs are set in seconds).
    fn level(&self) -> f64 {
        if self.profile.is_some() {
            return 1.0;
        }
        let level = self.cost.pass_seconds(1) / self.prior.pass_seconds(1);
        if level.is_finite() && level > 0.0 {
            level
        } else {
            1.0
        }
    }

    /// Tokens per second the last planned pass was expected to deliver.
    pub fn expected_rate(&self) -> f64 {
        self.last_rate
    }

    /// Records the measured time of a pass over `rows` rows and refits the
    /// cost table (decayed least squares on `base + rows * row`).
    ///
    /// The fit starts from two pseudo-observations that reproduce the starting
    /// table. They say how the time of a pass grows with its rows, not how fast
    /// the backend is: they are scaled to the level of the observed passes. A
    /// backend whose passes are far shorter or longer than the starting table
    /// says therefore keeps the table's threshold for a first draft row until
    /// passes with different row counts show what a row really costs. (With
    /// pseudo-observations in seconds, a backend with passes shorter than the
    /// table's price of one row would never be given a draft row, and so
    /// would never show the gate a pass that corrects it.)
    pub fn observe_pass(&mut self, rows: usize, seconds: f64) {
        if rows == 0 || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        // A pass far slower than the profile expects is the first use of a row stage (its
        // program is recorded then) or a hiccup of the machine, not its price.
        let outlier = self
            .profile
            .as_ref()
            .is_some_and(|p| seconds > PROFILE_OUTLIER * p.pass_seconds(rows));
        if self.profile.is_some() && rows <= 64 && !outlier {
            if self.observed.len() < rows {
                self.observed.resize(rows, (0.0, 0.0));
            }
            let o = &mut self.observed[rows - 1];
            o.0 = o.0 * PROFILE_DECAY + 1.0;
            o.1 = o.1 * PROFILE_DECAY + seconds;
            if let Some(beside) = &mut self.beside {
                beside.learn_pass(rows, seconds);
            }
            if let Some(widths) = &mut self.widths {
                let times = widths.of(rows);
                times.last[times.seen as usize % PROBE_ENOUGH] = seconds;
                times.seen += 1;
                times.skipped = 0;
            }
        }
        let n = rows as f64;
        let d = self.cfg.cost_decay.clamp(0.0, 1.0);
        let f = &mut self.fit;
        f.s0 = f.s0 * d + 1.0;
        f.s1 = f.s1 * d + n;
        f.s2 = f.s2 * d + n * n;
        f.t0 = f.t0 * d + seconds;
        f.t1 = f.t1 * d + n * seconds;
        self.prior_weight *= d;
        let f = self.fit;
        // The level: the observed passes against what the starting table says for the
        // same row counts.
        let predicted = self.prior.pass_base_s * f.s0 + self.prior.row_s * f.s1;
        let level = if predicted > 0.0 && predicted.is_finite() {
            f.t0 / predicted
        } else {
            1.0
        };
        let w = self.prior_weight;
        let (a, b) = (FIT_PRIOR_ROWS.0 as f64, FIT_PRIOR_ROWS.1 as f64);
        let ta = level * self.prior.pass_seconds(FIT_PRIOR_ROWS.0);
        let tb = level * self.prior.pass_seconds(FIT_PRIOR_ROWS.1);
        let s0 = f.s0 + 2.0 * w;
        let s1 = f.s1 + w * (a + b);
        let s2 = f.s2 + w * (a * a + b * b);
        let t0 = f.t0 + w * (ta + tb);
        let t1 = f.t1 + w * (a * ta + b * tb);
        let det = s0 * s2 - s1 * s1;
        let fitted = if det > 1e-3 * s0 * s0 {
            Some((s0 * t1 - s1 * t0) / det).filter(|row| row.is_finite())
        } else {
            None
        };
        match fitted {
            Some(row) => {
                let row = row.max(MIN_ROW_SHARE * f.t0 / f.s0);
                let base = (t0 - row * s1) / s0;
                if base.is_finite() && base >= 0.0 {
                    self.cost = CostTable {
                        pass_base_s: base,
                        row_s: row,
                    };
                } else if s1 > 0.0 && (t0 / s1).is_finite() {
                    // The time grows at least in proportion to the rows.
                    self.cost = CostTable {
                        pass_base_s: 0.0,
                        row_s: t0 / s1,
                    };
                }
            }
            None => {
                // Without spread in the row counts only the level can be fitted: the
                // table keeps its shape.
                let now = self.cost.pass_base_s + self.cost.row_s * s1 / s0;
                let factor = t0 / s0 / now;
                if factor.is_finite() && factor > 0.0 {
                    self.cost.pass_base_s *= factor;
                    self.cost.row_s *= factor;
                }
            }
        }
    }

    /// Records whether a token proposed by `source` at `depth` with claimed
    /// probability `claimed` was right, given that its predecessor was.
    pub fn record(&mut self, source: usize, depth: u32, claimed: f64, hit: bool) {
        let decay = self.cfg.decay.clamp(0.0, 1.0);
        let Some(s) = self.sources.get_mut(source) else {
            return;
        };
        let b = bucket(depth);
        s.trials[b] = s.trials[b] * decay + 1.0;
        s.hits[b] = s.hits[b] * decay + if hit { 1.0 } else { 0.0 };
        s.claimed[b] = s.claimed[b] * decay + claimed.clamp(0.0, 1.0);
        for k in 0..CLAIM_BINS {
            s.bin_trials[b][k] *= BIN_DECAY;
            s.bin_hits[b][k] *= BIN_DECAY;
        }
        let k = claim_bin(claimed);
        s.bin_trials[b][k] += 1.0;
        s.bin_hits[b][k] += if hit { 1.0 } else { 0.0 };
    }

    /// Acceptance of `source` at bucket `b` over all conversations, starting
    /// from `prior` with the weight of `prior_weight` observations (pooled over
    /// the depths first). Like the scaled reading, a source is taken at its
    /// word until it has been observed.
    fn shared_rate(&self, s: &SourceState, b: usize, prior: f64) -> f64 {
        let w = self.cfg.prior_weight.max(1e-6);
        let (pool_h, pool_n): (f64, f64) = (s.hits.iter().sum(), s.trials.iter().sum());
        let pool = (pool_h + w * prior.clamp(0.0, 1.0)) / (pool_n + w);
        (s.hits[b] + w * pool) / (s.trials[b] + w)
    }

    /// The claim a source typically makes at bucket `b` (its observed mean,
    /// `prior_accept` before any observation).
    fn typical_claim(&self, s: &SourceState, b: usize) -> f64 {
        let (pool_n, pool_c): (f64, f64) = (s.trials.iter().sum(), s.claimed.iter().sum());
        if s.trials[b] > 0.5 {
            s.claimed[b] / s.trials[b]
        } else if pool_n > 0.5 {
            pool_c / pool_n
        } else {
            self.cfg.prior_accept
        }
    }

    /// Acceptance of `source` at bucket `b` in `conversation`, starting from
    /// the shared one.
    fn conv_rate(
        &self,
        conversation: Option<u64>,
        s: &SourceState,
        source: usize,
        b: usize,
        prior: f64,
    ) -> f64 {
        let shared = self.shared_rate(s, b, prior);
        let Some(c) = conversation.and_then(|c| self.conv_state(c, source)) else {
            return shared;
        };
        let w = self.conversation_weight;
        let (pool_h, pool_n): (f64, f64) = (c.hits.iter().sum(), c.trials.iter().sum());
        let pool = (pool_h + w * shared) / (pool_n + w);
        (c.hits[b] + w * pool) / (c.trials[b] + w)
    }

    /// [`ClaimReading::Binned`]: the conversation's acceptance at this depth
    /// times the relative acceptance of the claim's bin.
    fn binned(&self, conversation: Option<u64>, source: usize, depth: u32, claimed: f64) -> f64 {
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        let b = bucket(depth);
        let prior = if claimed.is_finite() {
            claimed.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rate = self.conv_rate(conversation, s, source, b, prior);
        let shared = self.shared_rate(s, b, prior);
        let k = claim_bin(claimed);
        let factor = if shared > 1e-9 {
            let bin = (s.bin_hits[b][k] + BIN_WEIGHT * shared) / (s.bin_trials[b][k] + BIN_WEIGHT);
            bin / shared
        } else {
            1.0
        };
        (rate * factor).clamp(0.0, 0.999)
    }

    /// How strongly a conversation's own acceptance statistics start from the
    /// shared ones, in observations (larger: a conversation needs more of its
    /// own evidence to differ). `0` turns statistics per conversation off; the
    /// `*_in` methods then answer like their shared counterparts.
    pub fn set_conversation_weight(&mut self, weight: f64) {
        self.conversation_weight = if weight.is_finite() {
            weight.max(0.0)
        } else {
            0.0
        };
        if self.conversation_weight == 0.0 {
            self.conversations.clear();
        }
    }

    /// Like [`record`](Self::record), and also into the statistics of
    /// `conversation`.
    pub fn record_in(
        &mut self,
        conversation: u64,
        source: usize,
        depth: u32,
        claimed: f64,
        hit: bool,
    ) {
        self.record(source, depth, claimed, hit);
        if self.conversation_weight == 0.0 || source >= self.sources.len() {
            return;
        }
        let decay = self.cfg.decay.clamp(0.0, 1.0);
        let states = self.conversations.entry(conversation).or_default();
        if states.len() <= source {
            states.resize(source + 1, ConvSourceState::default());
        }
        let s = &mut states[source];
        let b = bucket(depth);
        s.trials[b] = s.trials[b] * decay + 1.0;
        s.hits[b] = s.hits[b] * decay + if hit { 1.0 } else { 0.0 };
        s.claimed[b] = s.claimed[b] * decay + claimed.clamp(0.0, 1.0);
    }

    /// Forgets the statistics of a conversation.
    pub fn forget(&mut self, conversation: u64) {
        self.conversations.remove(&conversation);
    }

    fn conv_state(&self, conversation: u64, source: usize) -> Option<&ConvSourceState> {
        if self.conversation_weight == 0.0 {
            return None;
        }
        self.conversations.get(&conversation)?.get(source)
    }

    /// The correction factor for `source` at bucket `b` within a
    /// conversation: its own observations, starting from the shared factor
    /// (first for the conversation as a whole, then per depth).
    fn conv_calibration(&self, conversation: u64, source: usize, b: usize) -> f64 {
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        let shared = self.calibration(s, b);
        let Some(c) = self.conv_state(conversation, source) else {
            return shared;
        };
        let w = self.conversation_weight;
        let (pool_h, pool_c): (f64, f64) = (c.hits.iter().sum(), c.claimed.iter().sum());
        let pool = (pool_h + w * shared) / (pool_c + w);
        (c.hits[b] + w * pool) / (c.claimed[b] + w)
    }

    /// Like [`p_accept`](Self::p_accept), corrected by what was observed in
    /// `conversation` (starting from the shared statistics).
    pub fn p_accept_in(&self, conversation: u64, source: usize, depth: u32, claimed: f64) -> f64 {
        let claimed = if claimed.is_finite() {
            claimed.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        if s.reading == ClaimReading::Binned {
            return self.binned(Some(conversation), source, depth, claimed);
        }
        (claimed * self.conv_calibration(conversation, source, bucket(depth))).clamp(0.0, 0.999)
    }

    /// Learned acceptance of `source` at `depth` within `conversation`; the
    /// shared estimate if the conversation has no observations yet.
    pub fn acceptance_in(
        &self,
        conversation: u64,
        source: usize,
        depth: u32,
    ) -> Option<AcceptanceEstimate> {
        let shared = self.acceptance(source, depth)?;
        let Some(c) = self.conv_state(conversation, source) else {
            return Some(shared);
        };
        let b = bucket(depth);
        let w = self.conversation_weight;
        Some(AcceptanceEstimate {
            weight: c.trials[b],
            rate: (c.hits[b] + w * shared.rate) / (c.trials[b] + w),
            calibration: self.conv_calibration(conversation, source, b),
        })
    }

    /// Typical probability of a token of `source` at `depth` in
    /// `conversation`.
    fn typical_in(&self, conversation: u64, source: usize, depth: u32) -> f64 {
        if let Some(s) = self
            .sources
            .get(source)
            .filter(|s| s.reading == ClaimReading::Binned)
        {
            let b = bucket(depth);
            return self
                .conv_rate(Some(conversation), s, source, b, self.typical_claim(s, b))
                .clamp(0.0, 0.999);
        }
        let Some(c) = self.conv_state(conversation, source) else {
            return self.typical(source, depth);
        };
        let b = bucket(depth);
        let (pool_n, pool_c): (f64, f64) = (c.trials.iter().sum(), c.claimed.iter().sum());
        let claimed = if c.trials[b] > 0.5 {
            c.claimed[b] / c.trials[b]
        } else if pool_n > 0.5 {
            pool_c / pool_n
        } else {
            return self.typical(source, depth);
        };
        self.p_accept_in(conversation, source, depth, claimed)
    }

    /// Probability that a token of `source` at `depth` is accepted, given
    /// its predecessor was: the source's own claim, corrected by what was
    /// observed for this source and depth. Depths with few observations
    /// lean on the correction of the source as a whole.
    pub fn p_accept(&self, source: usize, depth: u32, claimed: f64) -> f64 {
        let claimed = if claimed.is_finite() {
            claimed.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        if s.reading == ClaimReading::Binned {
            return self.binned(None, source, depth, claimed);
        }
        (claimed * self.calibration(s, bucket(depth))).clamp(0.0, 0.999)
    }

    fn calibration(&self, s: &SourceState, b: usize) -> f64 {
        let w = self.cfg.prior_weight.max(1e-6);
        let pool_h: f64 = s.hits.iter().sum();
        let pool_c: f64 = s.claimed.iter().sum();
        let pool = (pool_h + w) / (pool_c + w);
        (s.hits[b] + w * pool) / (s.claimed[b] + w)
    }

    /// Learned acceptance of `source` at `depth`.
    pub fn acceptance(&self, source: usize, depth: u32) -> Option<AcceptanceEstimate> {
        let s = self.sources.get(source)?;
        let b = bucket(depth);
        let rate = if s.trials[b] > 0.0 {
            s.hits[b] / s.trials[b]
        } else {
            self.cfg.prior_accept
        };
        Some(AcceptanceEstimate {
            weight: s.trials[b],
            rate,
            calibration: self.calibration(s, b),
        })
    }

    /// Typical probability of a token of `source` at `depth`, for deciding
    /// how deep to ask before any proposal exists.
    fn typical(&self, source: usize, depth: u32) -> f64 {
        let Some(s) = self.sources.get(source) else {
            return 0.0;
        };
        if s.reading == ClaimReading::Binned {
            let b = bucket(depth);
            return self
                .shared_rate(s, b, self.typical_claim(s, b))
                .clamp(0.0, 0.999);
        }
        let b = bucket(depth);
        let (pool_n, pool_c): (f64, f64) = (s.trials.iter().sum(), s.claimed.iter().sum());
        let claimed = if s.trials[b] > 0.5 {
            s.claimed[b] / s.trials[b]
        } else if pool_n > 0.5 {
            pool_c / pool_n
        } else {
            self.cfg.prior_accept
        };
        self.p_accept(source, depth, claimed)
    }

    /// How many tokens to ask `source` for, at most `max_depth`, when
    /// `mandatory_rows` conversations are active. Free sources are always
    /// asked for `max_depth` (the rows are decided later by
    /// [`select`](Self::select)). For a source with draft cost, step `k` is
    /// asked for while `P_k > (row_s + step_cost) * R`.
    ///
    /// `covered[k - 1]` is the probability that proposals which are already
    /// there (from cheaper sources) reach depth `k`. If they reach every
    /// depth the source would be asked for at least as likely as the source
    /// itself, it is not asked: the cheaper stage has it covered.
    pub fn draft_depth(
        &mut self,
        source: usize,
        mandatory_rows: usize,
        max_depth: usize,
        covered: &[f64],
    ) -> usize {
        self.depth_for(None, source, mandatory_rows, max_depth, covered)
    }

    /// Like [`draft_depth`](Self::draft_depth), with the acceptance learned
    /// in `conversation`.
    pub fn draft_depth_in(
        &mut self,
        conversation: u64,
        source: usize,
        mandatory_rows: usize,
        max_depth: usize,
        covered: &[f64],
    ) -> usize {
        self.depth_for(
            Some(conversation),
            source,
            mandatory_rows,
            max_depth,
            covered,
        )
    }

    fn depth_for(
        &mut self,
        conversation: Option<u64>,
        source: usize,
        mandatory_rows: usize,
        max_depth: usize,
        covered: &[f64],
    ) -> usize {
        if source >= self.sources.len() {
            return 0;
        }
        let step = self.step_cost(source);
        if step <= 0.0 || max_depth == 0 {
            return max_depth;
        }
        let m = mandatory_rows.max(1);
        let mut tokens = m as f64;
        let mut time = self.expected_pass_seconds(m);
        let cost = self.cost.row_s + step;
        let mut p = 1.0;
        let mut depth = 0;
        let mut adds = false;
        if self.profile.is_some() {
            // The depth with the best rate of the whole pass: rows can be
            // cheap or dear depending on the row stage they fall into.
            let base_rate = tokens / time;
            let mut best = base_rate;
            let mut reach = Vec::with_capacity(max_depth);
            for k in 1..=max_depth {
                p *= match conversation {
                    Some(c) => self.typical_in(c, source, k as u32),
                    None => self.typical(source, k as u32),
                };
                reach.push(p);
                tokens += p;
                let t = self.expected_pass_seconds(m + k) + k as f64 * self.depth_step(source, k);
                if tokens / t > best * (1.0 + 1e-9) {
                    best = tokens / t;
                    depth = k;
                }
            }
            adds = reach
                .iter()
                .take(depth)
                .enumerate()
                .any(|(k, &p)| covered.get(k).is_none_or(|&c| c < p));
        } else {
            for k in 1..=max_depth {
                p *= match conversation {
                    Some(c) => self.typical_in(c, source, k as u32),
                    None => self.typical(source, k as u32),
                };
                if p > cost * tokens / time {
                    tokens += p;
                    time += cost;
                    depth = k;
                    adds |= covered.get(k - 1).is_none_or(|&c| c < p);
                } else {
                    break;
                }
            }
        }
        if !adds {
            depth = 0;
        }
        // One exploring ask per `explore_every` passes, not per conversation.
        let every = u64::from(self.cfg.explore_every) * mandatory_rows.max(1) as u64;
        let s = &mut self.sources[source];
        s.asks += 1;
        if every > 0 && s.asks.is_multiple_of(every) {
            depth = (depth + 1).min(max_depth);
        }
        depth
    }

    /// Chooses the candidates to compute in a pass that already contains
    /// `mandatory_rows` rows and may contain `max_rows` rows in total.
    /// Indices of the chosen candidates are appended to `out`, parents
    /// before children.
    pub fn select(
        &mut self,
        candidates: &[GateCandidate],
        mandatory_rows: usize,
        max_rows: usize,
        out: &mut Vec<u32>,
    ) {
        if self.profile.is_some() {
            self.select_by_profile(candidates, mandatory_rows, max_rows, out);
            return;
        }
        let mut tokens = mandatory_rows.max(1) as f64;
        let mut time = self.cost.pass_seconds(mandatory_rows.max(1));
        let mut rows = mandatory_rows;
        let mut heap = BinaryHeap::new();
        for (i, c) in candidates.iter().enumerate() {
            if c.parent.is_none() && c.eligible && c.p_reach.is_finite() {
                heap.push(HeapItem {
                    p: c.p_reach,
                    index: i as u32,
                });
            }
        }
        while let Some(top) = heap.pop() {
            if rows >= max_rows || top.p <= self.cost.row_s * tokens / time {
                break;
            }
            out.push(top.index);
            rows += 1;
            tokens += top.p;
            time += self.cost.row_s;
            for (i, c) in candidates.iter().enumerate() {
                if c.parent == Some(top.index) && c.eligible && c.p_reach.is_finite() {
                    // A child is never more likely than its parent.
                    heap.push(HeapItem {
                        p: c.p_reach.min(top.p),
                        index: i as u32,
                    });
                }
            }
        }
        self.last_rate = tokens / time;
    }

    /// [`select`](Self::select) with a device profile: the candidates in the
    /// order of their probability (parents first), then the prefix with the
    /// best rate of the whole pass.
    fn select_by_profile(
        &mut self,
        candidates: &[GateCandidate],
        mandatory_rows: usize,
        max_rows: usize,
        out: &mut Vec<u32>,
    ) {
        let m = mandatory_rows.max(1);
        let mut order: Vec<(u32, f64)> = Vec::new();
        let mut heap = BinaryHeap::new();
        for (i, c) in candidates.iter().enumerate() {
            if c.parent.is_none() && c.eligible && c.p_reach.is_finite() && c.p_reach > 0.0 {
                heap.push(HeapItem {
                    p: c.p_reach,
                    index: i as u32,
                });
            }
        }
        while let Some(top) = heap.pop() {
            if mandatory_rows + order.len() >= max_rows {
                break;
            }
            order.push((top.index, top.p));
            for (i, c) in candidates.iter().enumerate() {
                if c.parent == Some(top.index) && c.eligible && c.p_reach.is_finite() {
                    heap.push(HeapItem {
                        p: c.p_reach.min(top.p),
                        index: i as u32,
                    });
                }
            }
        }
        let mut tokens = m as f64;
        let mut best = (tokens / self.expected_pass_seconds(m), 0usize);
        for (n, &(_, p)) in order.iter().enumerate() {
            tokens += p;
            let rate = tokens / self.expected_pass_seconds(m + n + 1);
            if rate > best.0 * (1.0 + 1e-9) {
                best = (rate, n + 1);
            }
        }
        out.extend(order.iter().take(best.1).map(|(i, _)| *i));
        self.last_rate = best.0;
    }
}

fn sanitize_cost(c: f64) -> f64 {
    if c.is_finite() && c > 0.0 { c } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(ps: &[f64]) -> Vec<GateCandidate> {
        let mut reach = 1.0;
        ps.iter()
            .enumerate()
            .map(|(i, p)| {
                reach *= p;
                GateCandidate {
                    parent: i.checked_sub(1).map(|x| x as u32),
                    p_reach: reach,
                    eligible: true,
                }
            })
            .collect()
    }

    #[test]
    fn thresholds_match_planning_numbers() {
        // First row without draft cost pays off above about 0.22.
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let mut out = Vec::new();
        g.select(&chain(&[0.21]), 1, 16, &mut out);
        assert!(out.is_empty());
        g.select(&chain(&[0.23]), 1, 16, &mut out);
        assert_eq!(out, vec![0]);
        // With eight conversations the bar is at about 0.69.
        out.clear();
        g.select(&chain(&[0.65]), 8, 64, &mut out);
        assert!(out.is_empty());
        g.select(&chain(&[0.72]), 8, 64, &mut out);
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn depth_grows_with_acceptance_and_respects_cap() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let mut depths = Vec::new();
        for a in [0.3, 0.5, 0.7, 0.9, 0.97] {
            let mut out = Vec::new();
            g.select(&chain(&[a; 32]), 1, 64, &mut out);
            depths.push(out.len());
        }
        assert!(depths.windows(2).all(|w| w[0] <= w[1]), "{depths:?}");
        assert!(depths[0] <= 1 && depths[4] >= 8, "{depths:?}");
        let mut out = Vec::new();
        g.select(&chain(&[0.97; 32]), 1, 5, &mut out);
        assert_eq!(out, vec![0, 1, 2, 3]);
    }

    #[test]
    fn tree_takes_second_branch_only_if_it_pays() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let cands = [
            GateCandidate {
                parent: None,
                p_reach: 0.6,
                eligible: true,
            },
            GateCandidate {
                parent: None,
                p_reach: 0.35,
                eligible: true,
            },
            GateCandidate {
                parent: None,
                p_reach: 0.05,
                eligible: true,
            },
            GateCandidate {
                parent: Some(0),
                p_reach: 0.5,
                eligible: true,
            },
            GateCandidate {
                parent: Some(1),
                p_reach: 0.29,
                eligible: false,
            },
        ];
        let mut out = Vec::new();
        g.select(&cands, 1, 16, &mut out);
        assert_eq!(out, vec![0, 3, 1]);
    }

    #[test]
    fn bad_source_is_shut_off_quickly_and_recovers() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let s = g.add_source(0.0);
        assert!(g.p_accept(s, 1, 1.0) > 0.9);
        for _ in 0..8 {
            g.record(s, 1, 1.0, false);
        }
        assert!(g.p_accept(s, 1, 1.0) < 0.22);
        for _ in 0..30 {
            g.record(s, 1, 1.0, true);
        }
        assert!(g.p_accept(s, 1, 1.0) > 0.7);
    }

    #[test]
    fn underconfident_source_is_corrected_upwards() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let s = g.add_source(0.0);
        for i in 0..200 {
            g.record(s, 1, 0.5, i % 10 != 0);
        }
        let p = g.p_accept(s, 1, 0.5);
        assert!((0.8..0.97).contains(&p), "{p}");
        // Unseen depths inherit the correction.
        assert!(g.p_accept(s, 5, 0.5) > 0.8);
    }

    #[test]
    fn cost_fit_follows_measurements() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        g.observe_pass(3, CostTable::planning_baseline().pass_seconds(3));
        let c = g.cost_table();
        assert!((c.row_s - 0.004_13).abs() < 1e-9 && (c.pass_base_s - 0.014_667).abs() < 1e-9);
        for i in 0..600 {
            let rows = 1 + i % 7;
            g.observe_pass(rows, 0.020 + 0.005 * rows as f64);
        }
        let c = g.cost_table();
        assert!(
            (c.row_s - 0.005).abs() < 1e-4 && (c.pass_base_s - 0.020).abs() < 3e-4,
            "{c:?}"
        );
        // Constant row count: only the level moves, nothing blows up.
        for _ in 0..2000 {
            g.observe_pass(1, 0.030);
        }
        let c = g.cost_table();
        assert!(
            (c.pass_seconds(1) - 0.030).abs() < 1e-4 && c.row_s > 0.0,
            "{c:?}"
        );
    }

    /// The probability from which a first draft row is computed next to one
    /// mandatory row, found by bisection.
    fn first_row_threshold(g: &mut Gate) -> f64 {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..40 {
            let mid = 0.5 * (low + high);
            let mut out = Vec::new();
            g.select(&chain(&[mid]), 1, 16, &mut out);
            if out.is_empty() {
                low = mid;
            } else {
                high = mid;
            }
        }
        high
    }

    /// A backend without a profile, whatever its speed: passes of one row alone
    /// move the level of the table, not the share of a pass a further row costs.
    /// The gate keeps offering draft rows and so gets to see passes with more
    /// rows.
    #[test]
    fn the_level_of_the_passes_does_not_shut_off_drafts() {
        let planned = first_row_threshold(&mut Gate::new(
            CostTable::planning_baseline(),
            GateConfig::default(),
        ));
        assert!((0.21..0.23).contains(&planned), "{planned}");
        let unit = CostTable::planning_baseline().pass_seconds(1);
        // Passes far shorter than the table's price of one row, about as long,
        // and far longer than the table's pass.
        for factor in [0.01, 0.05, 0.2, 1.0, 5.0, 100.0] {
            let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
            for passes in 1..=1000 {
                g.observe_pass(1, factor * unit);
                if [1, 2, 10, 100, 1000].contains(&passes) {
                    let now = first_row_threshold(&mut g);
                    assert!(
                        (now - planned).abs() < 1e-6,
                        "level {factor}, {passes} passes: {now}"
                    );
                    let one = g.cost_table().pass_seconds(1);
                    assert!(
                        (one / (factor * unit) - 1.0).abs() < 1e-9,
                        "level {factor}, {passes} passes: {one}"
                    );
                }
            }
        }
    }

    /// Passes with different row counts show what a row costs on the backend:
    /// nearly nothing (a pass that costs the same whatever its rows), or as
    /// much as a pass (a backend that computes row after row).
    #[test]
    fn mixed_passes_teach_the_price_of_a_row() {
        let unit = 0.05 * CostTable::planning_baseline().pass_seconds(1);
        let mut flat = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let mut serial = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        for i in 0..300 {
            let rows = 1 + i % 4;
            flat.observe_pass(rows, unit);
            serial.observe_pass(rows, rows as f64 * unit);
        }
        let (flat_at, serial_at) = (
            first_row_threshold(&mut flat),
            first_row_threshold(&mut serial),
        );
        assert!(flat_at < 0.05, "{flat_at}");
        assert!(serial_at > 0.9, "{serial_at}");
        // Passes of one row alone from here on: the learnt shape stays, also when
        // the level moves.
        for i in 0..3100 {
            let level = if i < 3000 { 1.0 } else { 3.0 };
            flat.observe_pass(1, level * unit);
            serial.observe_pass(1, level * unit);
        }
        let (flat_then, serial_then) = (
            first_row_threshold(&mut flat),
            first_row_threshold(&mut serial),
        );
        assert!(flat_then < 0.05, "{flat_then}");
        assert!(serial_then > 0.9, "{serial_then}");
        for g in [&flat, &serial] {
            let one = g.cost_table().pass_seconds(1);
            assert!(one > 2.5 * unit && one < 3.0 * unit, "{one}");
        }
    }

    /// The planning value of a draft step belongs to the starting table: on a
    /// backend with far shorter passes the head is still asked, and its first
    /// observed drafts say what a step costs there.
    #[test]
    fn chain_costs_preserve_the_depth_discount() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let a = g.add_source(3.0);
        let b = g.add_source(4.0);
        assert_eq!(g.depth_step(a, 3), 3.0);
        g.set_chain_times([2.0, 1.5, 1.0]);
        assert_eq!(g.depth_step(a, 2), 1.5);
        assert_eq!(g.depth_step(b, 3), 4.0);
        g.observe_draft(a, 3, 3.0);
        assert_eq!(g.depth_step(a, 1), 2.0);
        g.observe_draft(a, 2, 6.0);
        assert!((g.depth_step(a, 3) - 1.1).abs() < 1e-10);
    }
    #[test]
    fn a_planned_step_cost_follows_the_level_until_it_is_observed() {
        let table = CostTable::planning_baseline();
        let cfg = GateConfig {
            explore_every: 0,
            ..GateConfig::default()
        };
        let pass = 0.01 * table.pass_seconds(1);
        // In seconds, the planning value of a step is several passes of this backend.
        assert!(CostTable::PLANNING_MODEL_DRAFT_STEP_S > 4.0 * pass);
        let mut fixed = Gate::new(table, cfg);
        let f = fixed.add_source(CostTable::PLANNING_MODEL_DRAFT_STEP_S);
        let mut planned = Gate::new(table, cfg);
        let p = planned.add_source(CostTable::PLANNING_MODEL_DRAFT_STEP_S);
        planned.plan_step_cost(p);
        assert_eq!(planned.step_cost(p), fixed.step_cost(f), "nothing observed");
        for g in [&mut fixed, &mut planned] {
            for _ in 0..50 {
                g.observe_pass(1, pass);
            }
        }
        assert_eq!(fixed.draft_depth(f, 1, 3, &[]), 0);
        assert!(planned.draft_depth(p, 1, 3, &[]) >= 1);
        let share = CostTable::PLANNING_MODEL_DRAFT_STEP_S / table.pass_seconds(1);
        assert!((planned.step_cost(p) / pass - share).abs() < 1e-9);
        // The first use takes long, the drafts after it show the price.
        planned.observe_draft(p, 2, 2.0 * 40.0 * pass);
        assert!((planned.step_cost(p) - 40.0 * pass).abs() < 1e-12);
        planned.observe_draft(p, 2, 2.0 * 0.02 * pass);
        assert!((planned.step_cost(p) - 0.02 * pass).abs() < 1e-12);
        for _ in 0..40 {
            planned.observe_draft(p, 1, 0.03 * pass);
        }
        let now = planned.step_cost(p);
        assert!((now / pass - 0.03).abs() < 0.002, "{}", now / pass);
        // A cost set in seconds stays as it is.
        planned.set_step_cost(p, 0.25);
        assert_eq!(planned.step_cost(p), 0.25);
        planned.observe_draft(p, 1, 0.35);
        assert!((planned.step_cost(p) - 0.26).abs() < 1e-12);
    }

    #[test]
    fn costly_source_is_asked_by_rate_and_explored() {
        let cfg = GateConfig {
            explore_every: 4,
            ..GateConfig::default()
        };
        let mut g = Gate::new(CostTable::planning_baseline(), cfg);
        let s = g.add_source(CostTable::PLANNING_MODEL_DRAFT_STEP_S);
        for _ in 0..50 {
            g.record(s, 1, 0.7, false);
        }
        let asked: Vec<usize> = (0..8).map(|_| g.draft_depth(s, 1, 8, &[])).collect();
        assert_eq!(asked, vec![0, 0, 0, 1, 0, 0, 0, 1]);
        for d in 1..=8 {
            for _ in 0..100 {
                g.record(s, d, 0.7, true);
            }
        }
        assert!(g.draft_depth(s, 1, 8, &[]) >= 6);
        assert!(
            g.draft_depth(s, 1, 8, &[1.0; 3]) >= 6,
            "covered only up to depth 3"
        );
        assert!(
            g.draft_depth(s, 1, 8, &[1.0; 8]) <= 1,
            "covered all the way"
        );
        assert!(g.draft_depth(s, 16, 8, &[]) <= 1);
    }

    /// A claim that says nothing about the outcome (here: always low, as the
    /// drawn probability of a coupled draft often is) is read as the measured
    /// acceptance, per depth and per conversation.
    #[test]
    fn binned_claims_follow_the_measured_acceptance() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let s = g.add_source(0.0);
        g.set_claim_reading(s, ClaimReading::Binned);
        assert_eq!(g.claim_reading(s), Some(ClaimReading::Binned));
        let mut rng = crate::toy::TestRng(3);
        for _ in 0..400 {
            let claim = 0.02 + 0.1 * (rng.below(100) as f64 / 100.0);
            g.record_in(1, s, 1, claim, rng.below(100) < 80);
            g.record_in(2, s, 1, claim, rng.below(100) < 30);
            g.record_in(1, s, 2, claim, rng.below(100) < 60);
        }
        let (a, b, a2) = (
            g.p_accept_in(1, s, 1, 0.05),
            g.p_accept_in(2, s, 1, 0.05),
            g.p_accept_in(1, s, 2, 0.05),
        );
        assert!((0.68..0.92).contains(&a), "{a}");
        assert!((0.18..0.42).contains(&b), "{b}");
        assert!((0.45..0.75).contains(&a2), "{a2}");
        // The scaled reading would plan with a tenth of that.
        let mut scaled = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let t = scaled.add_source(0.0);
        for _ in 0..400 {
            scaled.record_in(1, t, 1, 0.05, true);
        }
        assert!(scaled.p_accept_in(1, t, 1, 0.5) > 0.99 * 0.999);
        assert!(
            scaled.p_accept_in(1, t, 1, 0.005) < 0.2,
            "proportional to the claim"
        );
    }

    /// A claim that orders the tokens moves the planned probability with it.
    #[test]
    fn binned_claims_keep_the_order_of_an_informative_claim() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let s = g.add_source(0.0);
        g.set_claim_reading(s, ClaimReading::Binned);
        let mut rng = crate::toy::TestRng(5);
        for _ in 0..2000 {
            let claim = rng.below(1000) as f64 / 1000.0;
            // Right with probability 0.2 + 0.7 * claim.
            let hit = (rng.below(1000) as f64) < 1000.0 * (0.2 + 0.7 * claim);
            g.record_in(1, s, 1, claim, hit);
        }
        let low = g.p_accept_in(1, s, 1, 0.05);
        let high = g.p_accept_in(1, s, 1, 0.95);
        // Bins start from the mean of their depth, so the ends are pulled inwards a little.
        assert!(low < 0.42 && high > 0.7 && high - low > 0.3, "{low} {high}");
        // Typical depth decisions use the measured rate.
        assert!((0.4..0.7).contains(&g.typical_in(1, s, 1)));
    }

    /// A made-up device that computes passes in stages of 1, 2, 4 and 8 rows, as
    /// ratios to a pass with one row.
    const STAGED: [f64; 8] = [1.0, 1.3, 2.2, 2.2, 8.5, 8.5, 8.5, 8.5];

    /// The time of a pass with one row on that device.
    const STAGED_UNIT_S: f64 = 0.04;

    fn staged_profile() -> CostProfile {
        CostProfile::new(STAGED.iter().map(|r| r * STAGED_UNIT_S).collect()).unwrap()
    }

    /// With a profile, rows are chosen by the rate of the whole pass: a long
    /// chain of likely rows is cut where the next row stage gets dear.
    #[test]
    fn profile_cuts_rows_at_the_dear_row_stage() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        let cands = chain(&[0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92]);
        let mut out = Vec::new();
        g.select(&cands, 1, 16, &mut out);
        assert_eq!(out.len(), 7, "linear table: every likely row");
        g.set_cost_profile(Some(staged_profile()));
        out.clear();
        g.select(&cands, 1, 16, &mut out);
        assert_eq!(out, vec![0, 1, 2], "up to the end of the four-row stage");
        // Unlikely rows: none.
        out.clear();
        g.select(&chain(&[0.2, 0.1]), 1, 16, &mut out);
        assert!(out.is_empty());
        assert!(CostProfile::new(Vec::new()).is_none());
        assert!(CostProfile::new(vec![0.01, f64::NAN]).is_none());
        // Beyond the table: the last step continues.
        let p = CostProfile::new(vec![0.01, 0.02]).unwrap();
        assert!((p.pass_seconds(4) - 0.04).abs() < 1e-12);
    }

    #[test]
    fn profile_draft_depth_weighs_step_cost_and_stages() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        g.set_cost_profile(Some(staged_profile()));
        let dear = g.add_source(0.005);
        let cheap = g.add_source(0.0005);
        for _ in 0..200 {
            g.record(dear, 1, 0.6, true);
            g.record(dear, 2, 0.6, false);
            g.record(cheap, 1, 0.9, true);
            g.record(cheap, 2, 0.9, true);
            g.record(cheap, 3, 0.9, true);
        }
        let cfg = GateConfig {
            explore_every: 0,
            ..GateConfig::default()
        };
        g.cfg = cfg;
        assert_eq!(g.draft_depth(dear, 1, 4, &[]), 1);
        assert_eq!(g.draft_depth(cheap, 1, 4, &[]), 3);
    }

    #[test]
    fn observed_pass_times_correct_the_profile() {
        let mut g = Gate::new(CostTable::planning_baseline(), GateConfig::default());
        g.set_cost_profile(Some(staged_profile()));
        let profile = staged_profile();
        assert!((g.expected_pass_seconds(2) - profile.pass_seconds(2)).abs() < 1e-12);
        // Passes of two rows take nearly twice as long as the profile says.
        let slow = 1.9 * profile.pass_seconds(2);
        for _ in 0..30 {
            g.observe_pass(2, slow);
        }
        let two = g.expected_pass_seconds(2);
        assert!((two - slow).abs() < 1e-9, "{two}");
        // Unobserved row counts follow the observed ratio.
        let four = g.expected_pass_seconds(4);
        assert!(four > 1.8 * profile.pass_seconds(4), "{four}");
        // The first use of a row stage (many times the profile) is not its price.
        let one = g.expected_pass_seconds(1);
        g.observe_pass(1, 12.0 * profile.pass_seconds(1));
        assert!((g.expected_pass_seconds(1) - one).abs() < 1e-12);
        g.set_cost_profile(None);
        assert!((g.expected_pass_seconds(2) - g.cost_table().pass_seconds(2)).abs() < 1e-12);
    }
}
