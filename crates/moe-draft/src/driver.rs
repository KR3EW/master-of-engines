//! The driver loop: gather proposals, plan rows, run a pass, accept the
//! longest correct prefix, commit, repeat.
//!
//! # Why the output is exact
//!
//! With committed tokens `t[0..n]`, the mandatory row of a conversation
//! feeds `t[n - 1]` and yields the true `t[n]`. A draft row feeds a guess
//! `d` for `t[n]`; it is valid if and only if `d == t[n]`, and then its own
//! output is the true `t[n + 1]`, because the picker is a pure function of
//! logits and position and the logits only depend on the tokens fed. The
//! driver walks from the mandatory row along the one child whose token
//! equals the parent's output. Every output on that path is a true token;
//! the first wrong guess is simply not on the path, and the true token at
//! its position is the output of its parent. Stop conditions see the
//! accepted tokens one by one in order and cut the path where generation
//! without drafts would have stopped.

use crate::beside::{MOST, Offers};
use crate::clock::{MonotonicClock, SharedClock};
use crate::copy::{CopyConfig, CopyState};
use crate::gate::{CostTable, DraftPays, Gate, GateCandidate, GateConfig, SecondStep};
use crate::model::{
    ConversationId, DraftRequest, DraftSource, DraftToken, ModelDraft, Proposal, Row, RowModel,
    Token, TokenPicker,
};
use crate::stats::{SourceStats, Stats, bump, bump_claim, count_probe};
use crate::stop::{FinishReason, StopRules, StopState};

#[cfg(test)]
mod booking;

/// Largest number of nodes read from one proposal.
pub const MAX_PROPOSAL_NODES: usize = 64;
/// Largest number of candidate rows kept per conversation and pass.
pub const MAX_CANDIDATES: usize = 64;
/// Largest number of draft sources of a driver (besides the model).
pub const MAX_SOURCES: usize = 31;

/// While drafts beside other conversations do not pay, all of them draft once in this many
/// passes: together, because a wide pass can pay for several rows and not for one.
const SHARED_PROBE: u64 = 64;

const NONE: u32 = u32::MAX;
/// Source of a candidate that belongs to a copied chain.
const COPY: u32 = u32::MAX;
/// Source of the candidate for an expected first token ([`Driver::set_opening`]).
const OPENING: u32 = u32::MAX - 1;

/// How rows are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Policy {
    /// The cost gate decides (default).
    #[default]
    Gate,
    /// Always the best chain up to this depth, whatever it costs.
    FixedDepth(usize),
    /// One draft row, or two where the second is worth its time: the claims of the chain,
    /// read as the gate reads them, against the price of a pass with one row more. The
    /// draft head takes its second step only while that paid lately
    /// ([`crate::gate::SecondStep`]).
    OneOrTwo,
    /// Every proposed row, most likely first, up to the row limit.
    All,
    /// No drafts.
    Off,
}

/// Settings of a driver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverConfig {
    /// How rows are chosen.
    pub policy: Policy,
    /// Upper limit of rows per pass. Every active conversation always gets
    /// its mandatory row; the limit only caps draft rows.
    pub max_rows_per_pass: usize,
    /// Most conversations in one pass. With more running, those that waited longest go first,
    /// so that everyone gets a row at least every `ceil(running / limit)` passes. For a
    /// device on which one wide pass takes longer than two narrow ones.
    pub conversations_per_pass: usize,
    /// Most running conversations with which drafts are computed; with more, every pass holds
    /// the mandatory rows only. [`Driver::set_draft`] overrides it per conversation.
    pub draft_conversations: usize,
    /// Most conversations with a draft in one pass, among those the driver is set to draft
    /// for; with more, they take turns.
    pub drafts_per_pass: usize,
    /// With several running conversations: a draft step and a drafted row only where they are
    /// worth their time by the pass times measured so far ([`crate::gate::DraftPays`]), instead
    /// of the two limits above. The surest rows get the places; [`Policy::Off`] stays off.
    pub by_cost: bool,
    /// Upper limit of the depth asked from a source.
    pub max_draft_len: usize,
    /// Allow several alternatives for the same position (tree). Without it
    /// only the most likely chain is considered.
    pub tree: bool,
    /// Measure the time of every pass (on the driver's clock, see
    /// [`Driver::set_clock`]) and let the gate refit its cost table from it.
    pub measure_pass_time: bool,
    /// Initial cost table of the gate.
    pub cost: CostTable,
    /// Settings of the gate.
    pub gate: GateConfig,
    /// Long chains while the output repeats the conversation, with their own limit of rows.
    /// A conversation that is written alone may use all of them, under every policy but
    /// [`Policy::Off`]. Several in one pass get an equal share each (with a fixed depth or
    /// [`Policy::OneOrTwo`]), and a row left over goes to one that copies; where the shares
    /// have no row besides the mandatory one, nothing changes. Off by default.
    pub copy: CopyConfig,
    /// Leave out the draft step of the model where a source without draft cost knows the
    /// next token at least this surely (learned rate, not the claim of the source). The
    /// step costs about a twelfth of a pass, so a sure guess is worth more without it.
    /// 0: never.
    pub sure_source: f64,
}

impl Default for DriverConfig {
    fn default() -> Self {
        Self {
            policy: Policy::Gate,
            max_rows_per_pass: 16,
            conversations_per_pass: usize::MAX,
            draft_conversations: usize::MAX,
            drafts_per_pass: usize::MAX,
            by_cost: false,
            max_draft_len: 16,
            tree: true,
            measure_pass_time: false,
            cost: CostTable::planning_baseline(),
            gate: GateConfig::default(),
            copy: CopyConfig::default(),
            sure_source: 0.0,
        }
    }
}

/// Errors of the driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error<E> {
    /// The model failed.
    Model(E),
    /// A conversation needs at least one prompt token.
    EmptyPrompt,
    /// The conversation id is already in use.
    DuplicateConversation(ConversationId),
    /// The conversation id is unknown.
    UnknownConversation(ConversationId),
    /// More than [`MAX_SOURCES`] sources.
    TooManySources,
    /// The model returned a different number of tokens than rows.
    ModelOutput {
        /// Rows in the pass.
        expected: usize,
        /// Tokens returned.
        got: usize,
    },
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(e) => write!(f, "model error: {e}"),
            Self::EmptyPrompt => write!(f, "the prompt is empty"),
            Self::DuplicateConversation(c) => write!(f, "conversation {c} already exists"),
            Self::UnknownConversation(c) => write!(f, "conversation {c} is unknown"),
            Self::TooManySources => write!(f, "too many draft sources"),
            Self::ModelOutput { expected, got } => {
                write!(f, "model returned {got} tokens for {expected} rows")
            }
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

/// What one pass produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PassReport {
    /// Rows computed in the pass (0 if no conversation was active).
    pub rows: usize,
    /// New committed tokens, in order per conversation.
    pub tokens: Vec<(ConversationId, Token)>,
    /// Conversations that ended in this pass.
    pub finished: Vec<(ConversationId, FinishReason)>,
}

const UNKNOWN: u8 = 0;
const HIT: u8 = 1;
const MISS: u8 = 2;
const DEAD: u8 = 3;

struct PendingNode {
    token: Token,
    parent: u32,
    depth: u32,
    claimed: f32,
    state: u8,
}

/// A proposal waiting for the committed tokens that show how good it was.
struct Pending {
    source: usize,
    base: usize,
    nodes: Vec<PendingNode>,
}

struct Conversation {
    id: ConversationId,
    tokens: Vec<Token>,
    prompt_len: usize,
    stop: StopState,
    finish: Option<FinishReason>,
    /// Gets no rows for now ([`Driver::set_paused`]).
    paused: bool,
    /// Drafts for this conversation: always, never, or as the driver is set.
    draft: Option<bool>,
    /// What its answer is expected to begin with ([`Driver::set_opening`]).
    opening: Option<Token>,
    /// Its place in the queue for a row: the ticket of its last one; 0: none yet.
    served: u64,
    /// Whether it is its turn to draft ([`DriverConfig::drafts_per_pass`]), and its place in
    /// the queue for that.
    turn: bool,
    turn_at: u64,
    /// Copied rows it has in the current pass, and whether it gets one more than its share.
    copied: usize,
    copy_extra: bool,
    model_draft: Vec<DraftToken>,
    pending: Vec<Pending>,
    /// Whether a second draft step pays, and whether this pass had one.
    second: SecondStep,
    drafted_two: bool,
    /// Whether a draft beside other conversations pays, and whether this pass had one.
    pays: DraftPays,
    drafted: bool,
    /// Its last drafts, for the decision about all of them together.
    offers: Offers,
    copy: Option<CopyState>,
}

#[derive(Debug, Clone)]
struct Cand {
    slot: u32,
    token: Token,
    parent: Option<u32>,
    depth: u32,
    p_cond: f64,
    p_reach: f64,
    primary: u32,
    child_sum: f64,
    best_child: u32,
    chain: bool,
    row: u32,
}

#[derive(Default)]
struct Scratch {
    active: Vec<usize>,
    cands: Vec<Cand>,
    gcands: Vec<GateCandidate>,
    selected: Vec<u32>,
    rows: Vec<Row>,
    picked: Vec<Token>,
    accepted: Vec<u32>,
    requests: Vec<DraftRequest>,
    request_slots: Vec<usize>,
    copiers: Vec<usize>,
    drafts: Vec<ModelDraft>,
    proposal: Proposal,
    map: Vec<u32>,
    covered: Vec<f64>,
    row_cand: Vec<u32>,
}

/// Generates tokens for any number of conversations against a
/// [`RowModel`], with drafts from the model and from [`DraftSource`]s.
pub struct Driver<M: RowModel, P: TokenPicker> {
    model: M,
    picker: P,
    cfg: DriverConfig,
    gate: Gate,
    sources: Vec<Box<dyn DraftSource>>,
    conversations: Vec<Conversation>,
    /// Counts the places handed out in the queues for rows and drafts.
    tickets: u64,
    /// The conversation that is in every pass ([`Driver::set_first`]).
    first: Option<ConversationId>,
    /// The next pass tries a width ([`Driver::probe_next`]).
    probe: bool,
    /// The next pass computes the drafts at hand to learn what so many rows take.
    draft_probe: bool,
    /// No such pass now ([`Driver::hold_draft_probes`]).
    held: bool,
    stats: Stats,
    scratch: Scratch,
    report: PassReport,
    clock: SharedClock,
}

impl<M: RowModel, P: TokenPicker> Driver<M, P> {
    /// A driver without external draft sources. Source index 0 is the
    /// model's own draft head.
    pub fn new(model: M, picker: P, cfg: DriverConfig) -> Self {
        let mut gate = Gate::new(cfg.cost, cfg.gate);
        let head = gate.add_source(model.draft_step_cost_s());
        // The model states the cost of its draft head as a planning value of the
        // cost table; a caller that knows it in seconds on its backend sets it
        // (`Gate::set_step_cost`).
        gate.plan_step_cost(head);
        let stats = Stats {
            sources: vec![SourceStats {
                name: "model".to_owned(),
                ..SourceStats::default()
            }],
            ..Stats::default()
        };
        Self {
            model,
            picker,
            cfg,
            gate,
            sources: Vec::new(),
            conversations: Vec::new(),
            tickets: 0,
            first: None,
            probe: false,
            draft_probe: false,
            held: false,
            stats,
            scratch: Scratch::default(),
            report: PassReport::default(),
            clock: MonotonicClock::shared(),
        }
    }

    /// The clock passes are timed with ([`DriverConfig::measure_pass_time`]):
    /// the monotonic clock of the machine unless set. A test with given costs
    /// sets a [`crate::ManualClock`] that its model advances.
    pub fn set_clock(&mut self, clock: SharedClock) {
        self.clock = clock;
    }

    /// Adds a draft source and returns its index in the counters and in the
    /// gate. Add sources before starting conversations: a source only sees
    /// tokens committed after it was added.
    pub fn add_source(&mut self, source: Box<dyn DraftSource>) -> Result<usize, Error<M::Error>> {
        if self.sources.len() >= MAX_SOURCES {
            return Err(Error::TooManySources);
        }
        let index = self.gate.add_source(source.step_cost_s());
        self.stats.sources.push(SourceStats {
            name: source.name().to_owned(),
            ..SourceStats::default()
        });
        self.sources.push(source);
        Ok(index)
    }

    /// Starts a conversation: the prompt is ingested, generation begins with
    /// the next [`step`](Self::step).
    pub fn start(
        &mut self,
        conversation: ConversationId,
        prompt: &[Token],
        stop: StopRules,
    ) -> Result<(), Error<M::Error>> {
        self.start_with_texts(conversation, prompt, &[], stop)
    }

    /// Like [`Driver::start`], with texts that the output may copy besides the prompt, for
    /// example a file of the prompt without its line numbers ([`DriverConfig::copy`]). Copied
    /// chains alone look at them: they are no part of the conversation, the model never reads
    /// them, and no chain goes on from one text into another or into the prompt. At most
    /// [`crate::COPY_TEXT_TOKENS`] tokens are kept, the last texts first.
    pub fn start_with_texts(
        &mut self,
        conversation: ConversationId,
        prompt: &[Token],
        texts: &[Vec<Token>],
        stop: StopRules,
    ) -> Result<(), Error<M::Error>> {
        let Some((_, head)) = prompt.split_last() else {
            return Err(Error::EmptyPrompt);
        };
        if self.index_of(conversation).is_some() {
            return Err(Error::DuplicateConversation(conversation));
        }
        let stop = StopState::new(stop);
        let finish = (stop.remaining() == 0).then_some(FinishReason::Length);
        if finish.is_none() {
            self.model
                .prefill(conversation, head)
                .map_err(Error::Model)?;
            for s in &mut self.sources {
                s.observe(conversation, prompt);
            }
        }
        self.conversations.push(Conversation {
            id: conversation,
            tokens: prompt.to_vec(),
            prompt_len: prompt.len(),
            stop,
            finish,
            paused: false,
            draft: None,
            opening: None,
            served: 0,
            turn: false,
            turn_at: 0,
            copied: 0,
            copy_extra: false,
            model_draft: Vec::new(),
            pending: Vec::new(),
            second: SecondStep::default(),
            drafted_two: false,
            pays: DraftPays::default(),
            drafted: false,
            offers: Offers::default(),
            copy: (self.cfg.copy.on() && self.cfg.policy != Policy::Off && finish.is_none())
                .then(|| CopyState::new(&self.cfg.copy, texts, prompt)),
        });
        Ok(())
    }

    /// Drafts for one conversation: `Some(true)` also with more running conversations than
    /// [`DriverConfig::draft_conversations`], `Some(false)` never, `None` as the driver is set.
    /// `Some(false)` keeps copied chains out as well ([`DriverConfig::copy`]). The rows still
    /// have to fit the pass. The output is the same either way.
    pub fn set_draft(&mut self, conversation: ConversationId, draft: Option<bool>) {
        if let Some(i) = self.index_of(conversation) {
            self.conversations[i].draft = draft;
        }
    }

    /// The token the answer of a conversation most likely begins with, for example the marker a
    /// chat model opens its reasoning with. The first pass checks it in a row of its own: if it is
    /// right the pass gives the token behind it as well, if not the row was in vain. It has its
    /// place whatever limits the drafts of several conversations, before other drafts and
    /// behind copied rows, but not under [`Policy::Off`] or `Some(false)` in
    /// [`Driver::set_draft`]. Without effect once the first pass has run. The output is the same
    /// either way.
    pub fn set_opening(&mut self, conversation: ConversationId, token: Option<Token>) {
        if let Some(i) = self.index_of(conversation) {
            self.conversations[i].opening = token;
        }
    }

    /// Leaves a conversation out of the passes from the next one on, or takes it in again. Its
    /// state, its drafts and what was learned about it stay; its tokens are the same either way.
    pub fn set_paused(&mut self, conversation: ConversationId, paused: bool) {
        if let Some(i) = self.index_of(conversation) {
            self.conversations[i].paused = paused;
        }
    }

    /// Whether a conversation is left out of the passes ([`Driver::set_paused`]).
    pub fn is_paused(&self, conversation: ConversationId) -> bool {
        self.index_of(conversation)
            .is_some_and(|i| self.conversations[i].paused)
    }

    /// Changes how the rows of a pass are shared from the next pass on:
    /// [`DriverConfig::conversations_per_pass`], [`DriverConfig::draft_conversations`] and
    /// [`DriverConfig::drafts_per_pass`].
    pub fn set_shares(&mut self, conversations: usize, drafting: usize, drafts: usize) {
        self.cfg.conversations_per_pass = conversations;
        self.cfg.draft_conversations = drafting;
        self.cfg.drafts_per_pass = drafts;
    }

    /// Switches [`DriverConfig::by_cost`] from the next pass on, with its limit of rows
    /// ([`DriverConfig::max_rows_per_pass`]). The output is the same.
    pub fn set_by_cost(&mut self, on: bool, max_rows: usize) {
        self.cfg.by_cost = on;
        self.cfg.max_rows_per_pass = max_rows;
    }

    /// Most rows of a block ([`crate::CopyConfig::blocks`]) from the next pass on; 0: none.
    /// A chain that is planned already is cut to it.
    pub fn set_blocks(&mut self, rows: usize) {
        self.cfg.copy.blocks = rows;
    }

    /// Gives one conversation a row in every pass; the others share the places that are left.
    /// `None`: all take turns. The output is the same either way.
    pub fn set_first(&mut self, conversation: Option<ConversationId>) {
        self.first = conversation;
    }

    /// The next pass, and only that one, tries a width: it has the row of every conversation it
    /// takes ([`Driver::set_shares`]) and no other, so that its time is that of the width.
    /// Counted in [`Stats::width_probes`]. With copy blocks a different schedule can change tokens.
    pub fn probe_next(&mut self) {
        self.probe = true;
    }

    /// While on, no pass is computed only to learn what drafts take
    /// ([`Gate::set_draft_probes`]), e.g. because a prompt waits behind it.
    pub fn hold_draft_probes(&mut self, on: bool) {
        self.held = on;
    }

    fn index_of(&self, conversation: ConversationId) -> Option<usize> {
        self.conversations.iter().position(|c| c.id == conversation)
    }

    /// All tokens of a conversation, prompt included.
    pub fn tokens(&self, conversation: ConversationId) -> Option<&[Token]> {
        self.index_of(conversation)
            .map(|i| self.conversations[i].tokens.as_slice())
    }

    /// The generated tokens of a conversation.
    pub fn generated(&self, conversation: ConversationId) -> Option<&[Token]> {
        self.index_of(conversation).map(|i| {
            let c = &self.conversations[i];
            &c.tokens[c.prompt_len..]
        })
    }

    /// Why the conversation ended, or `None` while it is running.
    pub fn finish_reason(&self, conversation: ConversationId) -> Option<FinishReason> {
        self.index_of(conversation)
            .and_then(|i| self.conversations[i].finish)
    }

    /// Removes a conversation and returns its generated tokens. A running
    /// conversation is aborted.
    pub fn remove(&mut self, conversation: ConversationId) -> Option<Vec<Token>> {
        let i = self.index_of(conversation)?;
        let mut c = self.conversations.remove(i);
        if c.finish.is_none() {
            self.model.release(c.id);
            for s in &mut self.sources {
                s.forget(c.id);
            }
        }
        self.gate.forget(c.id);
        Some(c.tokens.split_off(c.prompt_len))
    }

    /// Number of running conversations, without those that are paused.
    pub fn active(&self) -> usize {
        self.conversations
            .iter()
            .filter(|c| c.finish.is_none() && !c.paused)
            .count()
    }

    /// Counters.
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The gate (cost table, learned acceptance).
    pub fn gate(&self) -> &Gate {
        &self.gate
    }

    /// The gate, e.g. to set a calibrated cost table.
    pub fn gate_mut(&mut self) -> &mut Gate {
        &mut self.gate
    }

    /// The model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Settings.
    pub fn config(&self) -> &DriverConfig {
        &self.cfg
    }

    /// Runs passes until no conversation is active.
    pub fn run(&mut self) -> Result<(), Error<M::Error>> {
        while self.active() > 0 {
            self.step()?;
        }
        Ok(())
    }

    /// Runs one pass over the active conversations, at most
    /// [`DriverConfig::conversations_per_pass`] of them.
    pub fn step(&mut self) -> Result<&PassReport, Error<M::Error>> {
        let Self {
            model,
            picker,
            cfg,
            gate,
            sources,
            conversations,
            tickets,
            first,
            probe: trying,
            draft_probe,
            held,
            stats,
            scratch: s,
            report,
            clock,
        } = self;
        let trying = std::mem::take(trying);
        let timing = std::mem::take(draft_probe) && !*held;
        report.rows = 0;
        report.tokens.clear();
        report.finished.clear();
        s.active.clear();
        s.active.extend(
            conversations
                .iter()
                .enumerate()
                .filter(|(_, c)| c.finish.is_none() && !c.paused)
                .map(|(i, _)| i),
        );
        if s.active.is_empty() {
            return Ok(report);
        }
        let running = s.active.len();
        // A queue: who got a row goes to its end, in the order of this pass. With one mark for
        // the whole pass the lowest index would win every tie and get twice the rows.
        s.active.sort_by_key(|&i| {
            let c = &conversations[i];
            (Some(c.id) != *first, c.served, i)
        });
        s.active.truncate(cfg.conversations_per_pass.max(1));
        for &i in &s.active {
            *tickets += 1;
            conversations[i].served = *tickets;
        }
        s.active.sort_unstable();
        let n_active = s.active.len();
        // What the widest copied chain costs in passes of the usual one, as measured so far.
        let wide_price = gate.expected_pass_seconds(cfg.copy.wide_rows)
            / gate.expected_pass_seconds(cfg.copy.max_rows);
        let vocab = model.vocab_size();
        // A fixed depth is the same for every conversation: what fits the pass if all that
        // may draft do. Nobody drafts at the expense of another conversation, and no step is
        // drafted for a row that has no place.
        let fits = cfg.max_rows_per_pass.saturating_sub(n_active)
            / n_active.min(cfg.drafts_per_pass.max(1));
        let by_cost = cfg.by_cost && running > 1 && cfg.policy != Policy::Off;
        let policy = match cfg.policy {
            _ if by_cost => Policy::FixedDepth(usize::from(n_active < cfg.max_rows_per_pass)),
            Policy::FixedDepth(d) => Policy::FixedDepth(d.min(fits)),
            Policy::OneOrTwo if fits < 2 => Policy::FixedDepth(fits),
            other => other,
        };
        // Copied chains stay within the share of their conversation, so that nobody writes
        // slower because another one copies; alone it is the whole pass.
        // A pass that tries a width has none, like the narrower ones it stands among.
        let copies = !trying
            && (running == 1
                || (running == n_active
                    && matches!(cfg.policy, Policy::FixedDepth(1..) | Policy::OneOrTwo)));
        let copy_room = |n: usize| cfg.copy.most_rows(running).saturating_sub(n);
        let drafts = |conv: &Conversation| {
            policy != Policy::Off
                && !conv.copy.as_ref().is_some_and(|c| c.single)
                && conv.draft.unwrap_or(
                    by_cost
                        || running <= cfg.draft_conversations.max(1)
                            && (running <= cfg.drafts_per_pass || conv.turn),
                )
        };

        // 1. Proposals of all sources, merged into one tree per conversation.
        s.cands.clear();
        let mut copying = false;
        // Rows beyond the equal shares. The number of conversations can have changed since the
        // chains were planned: no more of them than this pass has.
        let mut left_over = copy_room(n_active) % n_active;
        for (slot, &ci) in s.active.iter().enumerate() {
            let conv = &mut conversations[ci];
            conv.copied = 0;
            // What an earlier pass drafted is no evidence about this one.
            (conv.drafted, conv.drafted_two) = (false, false);
            if let Some(copy) = conv.copy.as_mut().filter(|c| !c.chain.is_empty()) {
                let valid = copy.chain.iter().take_while(|t| **t < vocab).count();
                let extra = conv.copy_extra && left_over > 0;
                left_over -= usize::from(extra);
                let share = copy_room(n_active) / n_active + usize::from(extra);
                copy.cut(&cfg.copy, if copies { valid.min(share) } else { 0 });
                if !copy.chain.is_empty() {
                    copying = true;
                    conv.copied = copy.chain.len();
                    let first = s.cands.len();
                    conv.model_draft.clear();
                    for (k, &token) in copy.chain.iter().enumerate() {
                        s.cands.push(Cand {
                            slot: slot as u32,
                            token,
                            parent: k.checked_sub(1).map(|p| (first + p) as u32),
                            depth: k as u32 + 1,
                            p_cond: 1.0,
                            p_reach: 1.0,
                            primary: COPY,
                            child_sum: 1.0,
                            best_child: NONE,
                            chain: true,
                            row: NONE,
                        });
                    }
                    continue;
                }
            }
            let budget = usize::try_from(conv.stop.remaining().saturating_sub(1))
                .unwrap_or(usize::MAX)
                .min(cfg.max_draft_len);
            let start = s.cands.len();
            let begins = conv.tokens.len() == conv.prompt_len
                && cfg.policy != Policy::Off
                && conv.draft != Some(false);
            if let Some(token) = conv.opening.filter(|t| begins && budget > 0 && *t < vocab) {
                // No source knows what comes behind it, and what they say of the first token
                // would only be a second guess.
                s.cands.push(Cand {
                    slot: slot as u32,
                    token,
                    parent: None,
                    depth: 1,
                    p_cond: 1.0,
                    p_reach: 1.0,
                    primary: OPENING,
                    child_sum: 1.0,
                    best_child: NONE,
                    // Chosen by a rule of its own, below.
                    chain: false,
                    row: NONE,
                });
                continue;
            }
            if !drafts(conv) || budget == 0 {
                conv.model_draft.clear();
                continue;
            }
            conv.drafted_two = conv.model_draft.len() == 2;
            conv.drafted = !conv.model_draft.is_empty();
            if !conv.model_draft.is_empty() {
                s.proposal.clear();
                for d in conv.model_draft.drain(..) {
                    s.proposal.push_chain(d.token, d.confidence);
                }
                absorb(
                    &mut s.cands,
                    start,
                    slot as u32,
                    0,
                    &s.proposal,
                    gate,
                    vocab,
                    budget,
                    conv,
                    &mut s.map,
                );
            }
            // Free sources first; a source with draft cost is only asked for
            // what the cheaper ones do not cover already.
            let count = sources.len();
            let order = [false, true]
                .into_iter()
                .flat_map(|c| (0..count).map(move |si| (si, c)));
            for (si, costly) in order {
                let id = si + 1;
                if (gate.step_cost(id) > 0.0) != costly {
                    continue;
                }
                let source = &mut sources[si];
                s.covered.clear();
                if costly {
                    best_chain(&s.cands, start, &mut s.covered);
                }
                let ask = match policy {
                    Policy::Gate => gate.draft_depth_in(conv.id, id, n_active, budget, &s.covered),
                    Policy::FixedDepth(d) => d.min(budget),
                    Policy::OneOrTwo => budget.min(2),
                    Policy::All => budget,
                    Policy::Off => 0,
                };
                if ask == 0 {
                    continue;
                }
                s.proposal.clear();
                source.propose(conv.id, &conv.tokens, ask, &mut s.proposal);
                if s.proposal.nodes.is_empty() {
                    continue;
                }
                let st = &mut stats.sources[id];
                st.proposals += 1;
                st.proposed_tokens += s.proposal.nodes.len() as u64;
                if s.proposal.cost_s.is_finite() && s.proposal.cost_s > 0.0 {
                    st.draft_cost_s += s.proposal.cost_s;
                }
                if gate.step_cost(id) > 0.0 {
                    gate.observe_draft(id, s.proposal.nodes.len(), s.proposal.cost_s);
                }
                absorb(
                    &mut s.cands,
                    start,
                    slot as u32,
                    id,
                    &s.proposal,
                    gate,
                    vocab,
                    budget,
                    conv,
                    &mut s.map,
                );
                if let Some(tree) = conv.pending.last() {
                    for node in &tree.nodes {
                        if node.depth > 0 {
                            bump(&mut st.proposed_by_depth, node.depth);
                        }
                    }
                }
            }
            finalize(&mut s.cands, start);
        }

        // 2. Choose the rows.
        s.selected.clear();
        match policy {
            // The rows of the conversations alone: the time of the pass is that of the width.
            // The drafts are not to blame, so nothing is learned about whether they pay.
            _ if trying => {}
            // Copied rows are sure; the others keep one drafted row each where there is room.
            _ if copying => {
                let copied = |c: &Cand| c.primary == COPY;
                let all = 0..s.cands.len() as u32;
                s.selected
                    .extend(all.clone().filter(|&i| copied(&s.cands[i as usize])));
                let room = cfg.max_rows_per_pass.saturating_sub(n_active);
                let left = room.saturating_sub(s.selected.len());
                s.selected.extend(
                    all.filter(|&i| {
                        let c = &s.cands[i as usize];
                        !copied(c) && c.chain && c.depth == 1
                    })
                    .take(left),
                );
            }
            Policy::Off => {}
            _ if by_cost => {
                s.gcands.clear();
                s.gcands.extend(s.cands.iter().map(|c| GateCandidate {
                    parent: c.parent,
                    p_reach: c.p_reach,
                    eligible: c.chain && c.depth == 1,
                }));
                gate.select(&s.gcands, n_active, cfg.max_rows_per_pass, &mut s.selected);
                let (row, step) = gate.shared_prices(n_active, s.selected.len());
                if gate.probes_drafts() {
                    for (slot, &ci) in s.active.iter().enumerate() {
                        let conv = &mut conversations[ci];
                        let own = |c: &&Cand| c.slot == slot as u32 && c.chain && c.depth == 1;
                        if let Some(c) = s.cands.iter().find(own).filter(|_| conv.drafted) {
                            conv.offers.add(c.p_reach);
                        }
                    }
                }
                for (slot, &ci) in s.active.iter().enumerate() {
                    let conv = &mut conversations[ci];
                    if !std::mem::take(&mut conv.drafted) {
                        continue;
                    }
                    let own = |i: &&u32| s.cands[**i as usize].slot == slot as u32;
                    let gain = s.selected.iter().find(own);
                    let gain = gain.map_or(0.0, |&i| s.cands[i as usize].p_reach - row);
                    conv.pays.learn(gain, step);
                }
                let room = cfg.max_rows_per_pass.saturating_sub(n_active);
                let all = 0..s.gcands.len() as u32;
                let mut all = all.filter(|&i| s.gcands[i as usize].eligible).take(room);
                if timing && let Some(first) = all.next() {
                    stats.draft_probes += 1;
                    s.selected.clear();
                    s.selected.push(first);
                    s.selected.extend(all);
                }
            }
            Policy::Gate => {
                s.gcands.clear();
                s.gcands.extend(s.cands.iter().map(|c| GateCandidate {
                    parent: c.parent,
                    p_reach: c.p_reach,
                    eligible: cfg.tree || c.chain,
                }));
                gate.select(&s.gcands, n_active, cfg.max_rows_per_pass, &mut s.selected);
            }
            Policy::FixedDepth(d) => {
                s.selected.extend((0..s.cands.len() as u32).filter(|&i| {
                    s.cands[i as usize].chain && s.cands[i as usize].depth as usize <= d
                }));
                s.selected.sort_by_key(|&i| (s.cands[i as usize].depth, i));
                s.selected
                    .truncate(cfg.max_rows_per_pass.saturating_sub(n_active));
            }
            Policy::OneOrTwo => {
                let chain = |c: &&Cand| c.chain && c.depth <= 2;
                for (slot, &ci) in s.active.iter().enumerate() {
                    let conv = &mut conversations[ci];
                    let (row, step) = gate.second_prices(conv.id, n_active);
                    let second = s
                        .cands
                        .iter()
                        .find(|c| c.slot == slot as u32 && chain(c) && c.depth == 2)
                        .map_or(0.0, |c| c.p_reach);
                    if conv.drafted_two {
                        conv.second.learn(second - row, step);
                    }
                    s.selected.extend((0..s.cands.len() as u32).filter(|&i| {
                        let c = &s.cands[i as usize];
                        c.slot == slot as u32 && chain(&c) && (c.depth == 1 || second > row)
                    }));
                }
                s.selected.sort_by_key(|&i| (s.cands[i as usize].depth, i));
                s.selected
                    .truncate(cfg.max_rows_per_pass.saturating_sub(n_active));
            }
            Policy::All => {
                s.selected.extend(
                    (0..s.cands.len() as u32).filter(|&i| cfg.tree || s.cands[i as usize].chain),
                );
                s.selected.sort_by(|&a, &b| {
                    let (ca, cb) = (&s.cands[a as usize], &s.cands[b as usize]);
                    cb.p_reach
                        .total_cmp(&ca.p_reach)
                        .then(ca.depth.cmp(&cb.depth))
                        .then(a.cmp(&b))
                });
                s.selected
                    .truncate(cfg.max_rows_per_pass.saturating_sub(n_active));
            }
        }

        // An expected beginning saves its conversation a pass: before what is only guessed, behind
        // what is copied, and never more rows than a pass may have.
        let opens = |c: u32| s.cands[c as usize].primary == OPENING;
        let copied = |c: u32| s.cands[c as usize].primary == COPY;
        if !trying && (0..s.cands.len() as u32).any(opens) {
            s.selected.retain(|&c| !opens(c));
            let sure = s.selected.iter().filter(|&&c| copied(c)).count();
            let room = cfg.max_rows_per_pass.saturating_sub(n_active + sure);
            let openings = (0..s.cands.len() as u32).filter(|&c| opens(c)).take(room);
            s.selected.extend(openings);
            // Stable: parents stay before their children.
            s.selected.sort_by_key(|&c| (!copied(c), !opens(c)));
            s.selected.truncate(sure + room);
        }

        // 3. Lay out the rows: mandatory rows first, then drafts.
        s.rows.clear();
        for &ci in &s.active {
            let conv = &conversations[ci];
            let last = conv.tokens.len() - 1;
            s.rows.push(Row {
                conversation: conv.id,
                position: last as u64,
                token: conv.tokens[last],
                parent: None,
            });
        }
        s.row_cand.clear();
        s.row_cand.resize(n_active, NONE);
        for &c in &s.selected {
            let cand = &s.cands[c as usize];
            let parent_row = match cand.parent {
                None => cand.slot,
                Some(p) => s.cands[p as usize].row,
            };
            if parent_row == NONE {
                // The parent was cut off by a limit; the row would be useless.
                continue;
            }
            let conv = &conversations[s.active[cand.slot as usize]];
            let row = s.rows.len() as u32;
            s.rows.push(Row {
                conversation: conv.id,
                position: (conv.tokens.len() - 1) as u64 + u64::from(cand.depth),
                token: cand.token,
                parent: Some(parent_row),
            });
            if cand.primary == OPENING {
                stats.opening.rows += 1;
            } else if cand.primary == COPY {
                stats.copy.rows += 1;
                stats.copy.text_rows += u64::from(conv.copy.as_ref().is_some_and(|c| c.from_text));
            } else {
                bump(
                    &mut stats.sources[cand.primary as usize].rows_by_depth,
                    cand.depth,
                );
            }
            s.cands[c as usize].row = row;
            s.row_cand.push(c);
        }

        // 4. The pass.
        s.picked.clear();
        let started = cfg.measure_pass_time.then(|| clock.seconds());
        model
            .run_pass(&s.rows, picker, &mut s.picked)
            .map_err(Error::Model)?;
        let measured = gate.width_measurements(s.rows.len());
        if let Some(t) = started {
            let seconds = clock.seconds() - t + model.ahead_seconds();
            // A block runs on the prompt path: its time is no price of rows on the write path.
            let block = |&i: &usize| conversations[i].copy.as_ref().is_some_and(|c| c.is_block());
            if !s.active.iter().any(block) {
                gate.observe_pass(s.rows.len(), seconds);
            }
        }
        if trying {
            let measured = gate.width_measurements(s.rows.len()) > measured;
            count_probe(&mut stats.width_probes, s.rows.len(), measured);
        }
        if s.picked.len() != s.rows.len() {
            return Err(Error::ModelOutput {
                expected: s.rows.len(),
                got: s.picked.len(),
            });
        }

        // Whose turn it is to draft for the next pass: those who waited longest for one.
        if running > cfg.drafts_per_pass {
            for &i in &s.active {
                conversations[i].turn = false;
            }
            for _ in 0..cfg.drafts_per_pass.min(n_active) {
                let waiting = s.active.iter().copied().filter(|&i| !conversations[i].turn);
                if let Some(i) = waiting.min_by_key(|&i| (conversations[i].turn_at, i)) {
                    *tickets += 1;
                    conversations[i].turn_at = *tickets;
                    conversations[i].turn = true;
                }
            }
        }

        // 5. Accept along the one correct path; stop rules cut it.
        s.accepted.clear();
        s.requests.clear();
        s.request_slots.clear();
        let probe = by_cost && stats.passes % SHARED_PROBE == SHARED_PROBE - 1;
        // With draft probes for all of them together.
        let plan = (by_cost && running <= MOST)
            .then(|| {
                let of = |&i: &usize| &conversations[i];
                let offers: Vec<_> = s.active.iter().map(|i| &of(i).offers).collect();
                let may: Vec<_> = s.active.iter().map(|i| drafts(of(i))).collect();
                let room = cfg.max_rows_per_pass.saturating_sub(n_active);
                gate.plan_drafts(&offers, &may, room, *held)
            })
            .flatten();
        *draft_probe = plan.as_ref().is_some_and(|p| p.probe);
        let active_after = n_active; // upper bound, good enough for the draft decision
        for (slot, &ci) in s.active.iter().enumerate() {
            let conv = &mut conversations[ci];
            let first_new = conv.tokens.len();
            let mut row = slot as u32;
            let mut free_rows = 0;
            loop {
                let token = s.picked[row as usize];
                s.accepted.push(row);
                conv.tokens.push(token);
                report.tokens.push((conv.id, token));
                if let Some(reason) = conv.stop.push(token) {
                    conv.finish = Some(reason);
                    report.finished.push((conv.id, reason));
                    break;
                }
                let Some(next) = next_accepted(&s.rows, &s.picked, row) else {
                    break;
                };
                let cand = &s.cands[s.row_cand[next as usize] as usize];
                if cand.primary == OPENING {
                    stats.opening.accepted += 1;
                } else if cand.primary == COPY {
                    stats.copy.accepted += 1;
                    let text = conv.copy.as_ref().is_some_and(|c| c.from_text);
                    stats.copy.text_accepted += u64::from(text);
                } else {
                    if gate.step_cost(cand.primary as usize) <= 0.0 {
                        free_rows += 1;
                    }
                    bump(
                        &mut stats.sources[cand.primary as usize].accepted_by_depth,
                        cand.depth,
                    );
                }
                stats.accepted_draft_rows += 1;
                row = next;
            }
            stats.tokens += (conv.tokens.len() - first_new) as u64;
            let drafted = s.rows[n_active..].iter().any(|r| r.conversation == conv.id);
            if drafted && conv.tokens.len() - first_new == 1 {
                stats.fruitless_passes += 1;
            }

            // Learn from every proposal, computed or not.
            score(conv, gate, stats);
            for source in sources.iter_mut() {
                source.observe(conv.id, &conv.tokens[first_new..]);
            }
            if conv.copied > 0 {
                stats.copy.passes += 1;
                if conv.finish.is_none() && conv.tokens.len() - first_new <= conv.copied {
                    stats.copy.broken += 1;
                }
            }
            if conv.finish.is_some() {
                conv.pending.clear();
                conv.copy = None;
                continue;
            }
            if let Some(copy) = &mut conv.copy {
                copy.observe(&cfg.copy, &conv.tokens[first_new..]);
                if running == 1 && conv.draft != Some(false) {
                    let left = conv.stop.remaining().saturating_sub(1);
                    copy.plan(
                        &cfg.copy,
                        usize::try_from(left).unwrap_or(usize::MAX),
                        wide_price,
                    );
                }
                // The next pass is known already: the draft head has nothing to add.
                if !copy.chain.is_empty() {
                    continue;
                }
            }
            let max = (model.max_draft_depth() as usize)
                .min(cfg.max_draft_len)
                .min(
                    usize::try_from(conv.stop.remaining().saturating_sub(1)).unwrap_or(usize::MAX),
                );
            // If free sources carried the pass to the end of their chain, they
            // will most likely carry the next one as far: the model's draft
            // head is only asked if it would go deeper than that.
            let used_up = !s.rows.iter().any(|r| r.parent == Some(row));
            s.covered.clear();
            if used_up {
                s.covered.resize(free_rows, 1.0);
            }
            let depth = match policy {
                _ if !drafts(conv) => 0,
                Policy::FixedDepth(d) if by_cost => {
                    let asked = conv.draft == Some(true)
                        || match &plan {
                            Some(plan) => plan.ask[slot],
                            None => conv.pays.yes() || probe,
                        };
                    d.min(max).min(usize::from(asked))
                }
                Policy::Gate => gate.draft_depth_in(conv.id, 0, active_after, max, &s.covered),
                Policy::FixedDepth(d) => d.min(max),
                Policy::OneOrTwo => max.min(1 + usize::from(conv.second.ask())),
                Policy::All => max,
                Policy::Off => 0,
            };
            // A free source that is nearly sure of the next token takes the pass alone.
            let sure = cfg.sure_source > 0.0
                && depth == 1
                && (1..=sources.len()).any(|id| {
                    if gate.step_cost(id) > 0.0 {
                        return false;
                    }
                    s.proposal.clear();
                    sources[id - 1].propose(conv.id, &conv.tokens, 1, &mut s.proposal);
                    s.proposal.nodes.iter().any(|n| {
                        n.parent.is_none()
                            && n.token < vocab
                            && gate.p_accept_in(
                                conv.id,
                                id,
                                1,
                                f64::from(n.p_accept.clamp(0.0, 1.0)),
                            ) >= cfg.sure_source
                    })
                });
            stats.sure_passes += u64::from(sure);
            if depth > 0 && !sure {
                // Nothing but the draft head has a proposal: then the rows are known already.
                let pair = depth == 1
                    && running == 1
                    && cfg.max_rows_per_pass > 1
                    && matches!(policy, Policy::FixedDepth(_) | Policy::OneOrTwo)
                    && sources.iter_mut().all(|source| {
                        s.proposal.clear();
                        source.propose(conv.id, &conv.tokens, 2, &mut s.proposal);
                        s.proposal.nodes.is_empty()
                    });
                s.requests.push(DraftRequest {
                    row,
                    depth: depth as u32,
                    pair,
                });
                s.request_slots.push(ci);
            }
        }

        // Copied chains of several conversations, planned once all of them are known.
        if running > 1 {
            let next = |c: &Conversation| c.finish.is_none();
            let n = s
                .active
                .iter()
                .filter(|&&i| next(&conversations[i]))
                .count();
            let (share, mut extra) = match copy_room(n) {
                room if copies && n > 0 => (room / n, room % n),
                _ => (0, 0),
            };
            s.copiers.clear();
            for &ci in &s.active {
                let conv = &mut conversations[ci];
                conv.copy_extra = false;
                let left = usize::try_from(conv.stop.remaining().saturating_sub(1));
                if share + extra > 0
                    && conv.finish.is_none()
                    && conv.draft != Some(false)
                    && let Some(copy) = &mut conv.copy
                {
                    copy.plan(&cfg.copy, left.unwrap_or(usize::MAX), wide_price);
                    if !copy.chain.is_empty() {
                        s.copiers.push(ci);
                    }
                }
            }
            // A row left over goes to a copy before it goes to a guess.
            s.copiers.sort_by_key(|&i| (conversations[i].turn_at, i));
            let mut copied = 0;
            for &ci in &s.copiers {
                let conv = &mut conversations[ci];
                conv.copy_extra = extra > 0;
                let own = share + usize::from(conv.copy_extra);
                extra -= usize::from(conv.copy_extra);
                if let Some(copy) = &mut conv.copy {
                    copy.cut(&cfg.copy, own);
                    copied += copy.chain.len();
                }
            }
            if copied > 0 {
                // The draft head is asked only for rows that still have a place.
                let mut left = cfg.max_rows_per_pass.saturating_sub(n + copied);
                let mut k = 0;
                while k < s.requests.len() {
                    let ci = s.request_slots[k];
                    let copy = conversations[ci].copy.as_ref();
                    if left == 0 || copy.is_some_and(|c| !c.chain.is_empty()) {
                        s.requests.remove(k);
                        s.request_slots.remove(k);
                    } else {
                        s.requests[k].depth = 1;
                        left -= 1;
                        k += 1;
                    }
                }
            }
        }

        // 6. Commit; the model drafts from the last accepted rows.
        s.accepted.sort_unstable();
        s.drafts.clear();
        model
            .commit(&s.accepted, &s.requests, &mut s.drafts)
            .map_err(Error::Model)?;
        for draft in s.drafts.drain(..) {
            let Some(i) = s.requests.iter().position(|r| r.row == draft.row) else {
                continue;
            };
            let conv = &mut conversations[s.request_slots[i]];
            if draft.tokens.is_empty() || !conv.model_draft.is_empty() {
                continue;
            }
            let st = &mut stats.sources[0];
            st.proposals += 1;
            st.proposed_tokens += draft.tokens.len() as u64;
            for k in 1..=draft.tokens.len() {
                bump(&mut st.proposed_by_depth, k as u32);
            }
            st.draft_cost_s += gate.step_cost(0) * draft.tokens.len() as f64;
            conv.model_draft = draft.tokens;
        }
        for &ci in &s.active {
            let conv = &conversations[ci];
            if conv.finish.is_some() {
                model.release(conv.id);
                gate.forget(conv.id);
                for source in sources.iter_mut() {
                    source.forget(conv.id);
                }
            }
        }

        stats.passes += 1;
        stats.rows += s.rows.len() as u64;
        stats.mandatory_rows += n_active as u64;
        stats.draft_rows += (s.rows.len() - n_active) as u64;
        stats.discarded_rows += (s.rows.len() - s.accepted.len()) as u64;
        report.rows = s.rows.len();
        Ok(report)
    }
}

/// The acceptance rule: the row that follows `row` on the accepted path of a
/// pass, or `None` if the path ends at `row`.
///
/// `row` must itself be accepted (a mandatory row, or a row returned by
/// this function). Its output `picked[row]` is then the true next token, and
/// a row that hangs off `row` is valid exactly if it fed that token. The
/// rule only needs the rows of the pass and the chosen tokens, so it can
/// run wherever the pass runs.
///
/// ```
/// use moe_draft::{Row, next_accepted};
/// let row = |position, token, parent| Row { conversation: 1, position, token, parent };
/// // Mandatory row, two guesses for the next token, one guess after the second.
/// let rows = [row(4, 10, None), row(5, 20, Some(0)), row(5, 21, Some(0)), row(6, 30, Some(2))];
/// let picked = [21, 99, 30, 31];
/// assert_eq!(next_accepted(&rows, &picked, 0), Some(2));
/// assert_eq!(next_accepted(&rows, &picked, 2), Some(3));
/// assert_eq!(next_accepted(&rows, &picked, 3), None);
/// ```
pub fn next_accepted(rows: &[Row], picked: &[Token], row: u32) -> Option<u32> {
    let token = *picked.get(row as usize)?;
    (row as usize + 1..rows.len())
        .find(|&i| rows[i].parent == Some(row) && rows[i].token == token)
        .map(|i| i as u32)
}

/// Merges one proposal into the candidate tree of a conversation and files
/// it for scoring.
#[allow(clippy::too_many_arguments)]
fn absorb(
    cands: &mut Vec<Cand>,
    start: usize,
    slot: u32,
    source: usize,
    proposal: &Proposal,
    gate: &Gate,
    vocab: u32,
    budget: usize,
    conv: &mut Conversation,
    map: &mut Vec<u32>,
) {
    map.clear();
    let mut nodes: Vec<PendingNode> =
        Vec::with_capacity(proposal.nodes.len().min(MAX_PROPOSAL_NODES));
    for (i, node) in proposal.nodes.iter().take(MAX_PROPOSAL_NODES).enumerate() {
        let claimed = if node.p_accept.is_finite() {
            node.p_accept.clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Parents must come first; anything else is ignored with its subtree.
        let place = match node.parent {
            None => Some((NONE, 1)),
            Some(p) if (p as usize) < i && nodes[p as usize].state != DEAD => {
                Some((p, nodes[p as usize].depth + 1))
            }
            Some(_) => None,
        };
        let Some((parent, depth)) = place else {
            nodes.push(PendingNode {
                token: node.token,
                parent: NONE,
                depth: 0,
                claimed,
                state: DEAD,
            });
            map.push(NONE);
            continue;
        };
        nodes.push(PendingNode {
            token: node.token,
            parent,
            depth,
            claimed,
            state: UNKNOWN,
        });
        let parent_cand = if parent == NONE {
            None
        } else {
            Some(map[parent as usize])
        };
        if parent_cand == Some(NONE) || node.token >= vocab || depth as usize > budget {
            map.push(NONE);
            continue;
        }
        let p = gate.p_accept_in(conv.id, source, depth, f64::from(claimed));
        let found = cands[start..]
            .iter()
            .position(|c| c.parent == parent_cand && c.token == node.token)
            .map(|k| start + k);
        match found {
            Some(k) => {
                // The same token from two sources is one row.
                if p > cands[k].p_cond {
                    cands[k].p_cond = p;
                    cands[k].primary = source as u32;
                }
                map.push(k as u32);
            }
            None if cands.len() - start < MAX_CANDIDATES => {
                map.push(cands.len() as u32);
                cands.push(Cand {
                    slot,
                    token: node.token,
                    parent: parent_cand,
                    depth,
                    p_cond: p,
                    p_reach: 0.0,
                    primary: source as u32,
                    child_sum: 0.0,
                    best_child: NONE,
                    chain: false,
                    row: NONE,
                });
            }
            None => map.push(NONE),
        }
    }
    if conv.pending.len() >= MAX_CANDIDATES {
        conv.pending.remove(0);
    }
    conv.pending.push(Pending {
        source,
        base: conv.tokens.len(),
        nodes,
    });
}

/// Reach probabilities along the most likely chain of `cands[start..]`,
/// by depth.
fn best_chain(cands: &[Cand], start: usize, out: &mut Vec<f64>) {
    let mut at: Option<u32> = None;
    let mut reach = 1.0;
    loop {
        let best = cands[start..]
            .iter()
            .enumerate()
            .filter(|(_, c)| c.parent == at)
            .max_by(|a, b| a.1.p_cond.total_cmp(&b.1.p_cond));
        let Some((i, c)) = best else { break };
        reach *= c.p_cond;
        out.push(reach);
        at = Some((start + i) as u32);
    }
}

/// Completes the candidates of one conversation (`cands[start..]`):
/// alternatives for the same position share at most probability 1, reach
/// probabilities are products along the path, and the most likely chain is
/// marked.
fn finalize(cands: &mut [Cand], start: usize) {
    let mut root_sum = 0.0;
    let mut root_best = NONE;
    for i in start..cands.len() {
        let p = cands[i].p_cond;
        match cands[i].parent {
            None => {
                root_sum += p;
                if root_best == NONE || p > cands[root_best as usize].p_cond {
                    root_best = i as u32;
                }
            }
            Some(parent) => {
                let parent = parent as usize;
                cands[parent].child_sum += p;
                let best = cands[parent].best_child;
                if best == NONE || p > cands[best as usize].p_cond {
                    cands[parent].best_child = i as u32;
                }
            }
        }
    }
    for i in start..cands.len() {
        let (sum, parent_reach, chain) = match cands[i].parent {
            None => (root_sum, 1.0, root_best == i as u32),
            Some(parent) => {
                let parent = &cands[parent as usize];
                (
                    parent.child_sum,
                    parent.p_reach,
                    parent.chain && parent.best_child == i as u32,
                )
            }
        };
        let p = if sum > 1.0 {
            cands[i].p_cond / sum
        } else {
            cands[i].p_cond
        };
        cands[i].p_reach = parent_reach * p;
        cands[i].chain = chain;
    }
}

/// Compares the filed proposals of a conversation with the tokens committed
/// since and reports every decided token to the gate.
fn score(conv: &mut Conversation, gate: &mut Gate, stats: &mut Stats) {
    let id = conv.id;
    let known = conv.tokens.len();
    let tokens = &conv.tokens;
    conv.pending.retain_mut(|pending| {
        let mut open = false;
        for i in 0..pending.nodes.len() {
            if pending.nodes[i].state != UNKNOWN {
                continue;
            }
            let parent = pending.nodes[i].parent;
            if parent != NONE {
                match pending.nodes[parent as usize].state {
                    HIT => {}
                    UNKNOWN => {
                        open = true;
                        continue;
                    }
                    _ => {
                        pending.nodes[i].state = DEAD;
                        continue;
                    }
                }
            }
            let node = &mut pending.nodes[i];
            let position = pending.base + node.depth as usize - 1;
            if position >= known {
                open = true;
                continue;
            }
            let hit = tokens[position] == node.token;
            node.state = if hit { HIT } else { MISS };
            gate.record_in(id, pending.source, node.depth, f64::from(node.claimed), hit);
            let st = &mut stats.sources[pending.source];
            bump(&mut st.scored_by_depth, node.depth);
            if hit {
                bump(&mut st.scored_hits_by_depth, node.depth);
            }
            let bin = crate::gate::claim_bin(f64::from(node.claimed));
            bump_claim(st, node.depth, bin, hit);
        }
        open
    });
}

/// Generates the continuation of one prompt and returns the new tokens, the
/// reason for the end and the counters.
pub fn generate<M: RowModel, P: TokenPicker>(
    model: M,
    picker: P,
    cfg: DriverConfig,
    sources: Vec<Box<dyn DraftSource>>,
    conversation: ConversationId,
    prompt: &[Token],
    stop: StopRules,
) -> Result<(Vec<Token>, FinishReason, Stats), Error<M::Error>> {
    let mut driver = Driver::new(model, picker, cfg);
    for s in sources {
        driver.add_source(s)?;
    }
    driver.start(conversation, prompt, stop)?;
    driver.run()?;
    let reason = driver
        .finish_reason(conversation)
        .unwrap_or(FinishReason::Length);
    let stats = driver.stats().clone();
    Ok((
        driver.remove(conversation).unwrap_or_default(),
        reason,
        stats,
    ))
}
