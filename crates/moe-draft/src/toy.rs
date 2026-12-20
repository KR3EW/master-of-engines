//! A toy model, a toy picker and toy draft sources for tests, examples and
//! simulations.
//!
//! [`ToyModel`] is a deterministic n-gram language model over a hash: the
//! logits of the next token depend only on the last `order` tokens. It
//! implements [`RowModel`] with strict checks of the row structure and
//! counts passes, rows and discarded rows.

use std::collections::HashMap;

use crate::model::{
    ConversationId, DraftRequest, DraftSource, DraftToken, ModelDraft, Proposal, Row, RowModel,
    Token, TokenPicker,
};

/// Mixes 64 bits (SplitMix64 finaliser).
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hash of three values.
pub fn mix3(a: u64, b: u64, c: u64) -> u64 {
    mix(a ^ mix(b ^ mix(c)))
}

/// Uniform number in the open interval (0, 1) from a hash.
pub fn unit(h: u64) -> f64 {
    ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// A small deterministic random generator for tests and simulations (never
/// used in the generation path).
#[derive(Debug, Clone)]
pub struct TestRng(pub u64);

impl TestRng {
    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// Uniform integer in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }

    /// Uniform number in (0, 1).
    pub fn unit(&mut self) -> f64 {
        unit(self.next_u64())
    }
}

/// Picker with keyed noise: `argmax(logits / temperature + gumbel(seed,
/// conversation, position, token))`; temperature 0 is plain argmax. Ties go
/// to the lowest token id. Stand-in for the sampler crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoisePicker {
    /// Seed of the noise.
    pub seed: u64,
    /// Sampling temperature; 0 or less means greedy.
    pub temperature: f32,
}

impl TokenPicker for NoisePicker {
    fn pick(&self, conversation: ConversationId, position: u64, logits: &[f32]) -> Token {
        let mut best = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        let key = mix3(self.seed, conversation, position);
        for (t, &l) in logits.iter().enumerate() {
            let v = if self.temperature > 0.0 {
                let u = unit(mix(key ^ (t as u64).wrapping_mul(0xA24B_AED4_963E_E407)));
                f64::from(l) / f64::from(self.temperature) - (-u.ln()).ln()
            } else {
                f64::from(l)
            };
            if v > best_v {
                best_v = v;
                best = t;
            }
        }
        best as Token
    }
}

/// Settings of the toy model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToyConfig {
    /// Vocabulary size (at least 2).
    pub vocab: u32,
    /// Number of preceding tokens the logits depend on (at least 1).
    pub order: usize,
    /// Seed of the "weights".
    pub seed: u64,
    /// Scale of the logits; larger is more peaked.
    pub sharpness: f32,
    /// Depth of the built-in draft head (0 = none).
    pub mtp_depth: u32,
    /// Probability that a step of the draft head repeats the greedy
    /// continuation instead of a wrong token.
    pub mtp_accuracy: f64,
    /// Confidence the draft head claims for its tokens.
    pub mtp_confidence: f32,
    /// Cost of one draft step in seconds, as reported to the gate.
    pub mtp_step_cost_s: f64,
}

impl Default for ToyConfig {
    fn default() -> Self {
        Self {
            vocab: 32,
            order: 2,
            seed: 1,
            sharpness: 6.0,
            mtp_depth: 0,
            mtp_accuracy: 0.8,
            mtp_confidence: 0.8,
            mtp_step_cost_s: 0.0,
        }
    }
}

/// Counters of the toy model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToyCounters {
    /// Passes run.
    pub passes: u64,
    /// Rows computed.
    pub rows: u64,
    /// Rows committed.
    pub committed_rows: u64,
    /// Rows discarded.
    pub discarded_rows: u64,
    /// Draft steps of the built-in draft head.
    pub draft_steps: u64,
}

/// Errors of the toy model: every misuse of the row interface is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToyError {
    /// The conversation was not opened with `prefill`, or opened twice.
    Conversation(ConversationId),
    /// The row with this index is malformed (parent, position or token).
    BadRow(u32),
    /// The commit entry with this row index is not allowed.
    BadCommit(u32),
}

impl std::fmt::Display for ToyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conversation(c) => write!(f, "conversation {c} is unknown or already open"),
            Self::BadRow(r) => write!(f, "row {r} is malformed"),
            Self::BadCommit(r) => write!(f, "row {r} cannot be committed"),
        }
    }
}

impl std::error::Error for ToyError {}

/// Deterministic n-gram model over a hash; see the module documentation.
#[derive(Debug, Clone)]
pub struct ToyModel {
    cfg: ToyConfig,
    conversations: HashMap<ConversationId, Vec<Token>>,
    rows: Vec<Row>,
    picked: Vec<Token>,
    counters: ToyCounters,
    logits: Vec<f32>,
}

impl ToyModel {
    /// A model with the given settings.
    pub fn new(cfg: ToyConfig) -> Self {
        let cfg = ToyConfig {
            vocab: cfg.vocab.max(2),
            order: cfg.order.max(1),
            ..cfg
        };
        Self {
            cfg,
            conversations: HashMap::new(),
            rows: Vec::new(),
            picked: Vec::new(),
            counters: ToyCounters::default(),
            logits: Vec::new(),
        }
    }

    /// Settings.
    pub fn config(&self) -> &ToyConfig {
        &self.cfg
    }

    /// Counters.
    pub fn counters(&self) -> ToyCounters {
        self.counters
    }

    /// Committed tokens of a conversation.
    pub fn committed(&self, conversation: ConversationId) -> Option<&[Token]> {
        self.conversations.get(&conversation).map(Vec::as_slice)
    }

    /// Logits of the token that follows `history`. A pure function of the
    /// settings and the last `order` tokens.
    pub fn logits_after(cfg: &ToyConfig, history: &[Token], out: &mut Vec<f32>) {
        let start = history.len().saturating_sub(cfg.order.max(1));
        let mut ctx = mix(cfg.seed);
        for &t in &history[start..] {
            ctx = mix(ctx ^ u64::from(t).wrapping_add(1));
        }
        out.clear();
        out.extend((0..cfg.vocab.max(2)).map(|t| {
            (unit(mix(ctx ^ u64::from(t).wrapping_mul(0xD6E8_FEB8_6659_FD93))) as f32)
                * cfg.sharpness
        }));
    }

    /// Generates without the row interface: the plain reference loop.
    /// Returns the new tokens only.
    pub fn reference(
        cfg: &ToyConfig,
        picker: &dyn TokenPicker,
        conversation: ConversationId,
        prompt: &[Token],
        mut stop: impl FnMut(Token) -> bool,
    ) -> Vec<Token> {
        let mut all = prompt.to_vec();
        let mut logits = Vec::new();
        loop {
            Self::logits_after(cfg, &all, &mut logits);
            let t = picker.pick(conversation, all.len() as u64, &logits);
            all.push(t);
            if stop(t) {
                break;
            }
        }
        all.split_off(prompt.len())
    }

    /// The last `order` tokens that precede the output of row `index`.
    fn context(&self, index: usize) -> Result<Vec<Token>, ToyError> {
        let bad = || ToyError::BadRow(index as u32);
        let mut rev = Vec::with_capacity(self.cfg.order);
        let mut at = index;
        loop {
            let row = &self.rows[at];
            rev.push(row.token);
            match row.parent {
                Some(p) => {
                    let p = p as usize;
                    let parent = self.rows.get(p).filter(|_| p < at).ok_or_else(bad)?;
                    if parent.conversation != row.conversation
                        || parent.position + 1 != row.position
                    {
                        return Err(bad());
                    }
                    at = p;
                }
                None => {
                    let committed = self
                        .conversations
                        .get(&row.conversation)
                        .ok_or(ToyError::Conversation(row.conversation))?;
                    if row.position != committed.len() as u64 {
                        return Err(bad());
                    }
                    let need = self.cfg.order.saturating_sub(rev.len());
                    rev.extend(committed.iter().rev().take(need));
                    break;
                }
            }
        }
        rev.reverse();
        Ok(rev)
    }
}

impl RowModel for ToyModel {
    type Error = ToyError;

    fn vocab_size(&self) -> u32 {
        self.cfg.vocab
    }

    fn prefill(&mut self, conversation: ConversationId, tokens: &[Token]) -> Result<(), ToyError> {
        if self.conversations.contains_key(&conversation) {
            return Err(ToyError::Conversation(conversation));
        }
        self.conversations.insert(conversation, tokens.to_vec());
        Ok(())
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), ToyError> {
        // Rows of a pass that was never committed count as discarded.
        self.counters.discarded_rows += self.rows.len() as u64;
        self.rows.clear();
        self.rows.extend_from_slice(rows);
        self.counters.passes += 1;
        self.counters.rows += rows.len() as u64;
        picked.clear();
        let mut logits = std::mem::take(&mut self.logits);
        for (i, row) in rows.iter().enumerate() {
            if row.token >= self.cfg.vocab {
                return Err(ToyError::BadRow(i as u32));
            }
            let context = self.context(i)?;
            Self::logits_after(&self.cfg, &context, &mut logits);
            picked.push(picker.pick(row.conversation, row.position + 1, &logits));
        }
        self.logits = logits;
        self.picked.clone_from(picked);
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), ToyError> {
        let mut is_accepted = vec![false; self.rows.len()];
        for &a in accepted {
            let bad = ToyError::BadCommit(a);
            let row = *self.rows.get(a as usize).ok_or(bad.clone())?;
            if row.parent.is_some_and(|p| !is_accepted[p as usize]) {
                return Err(bad);
            }
            let committed = self
                .conversations
                .get_mut(&row.conversation)
                .ok_or(ToyError::Conversation(row.conversation))?;
            // Also rejects two siblings and a second commit of the same row.
            if row.position != committed.len() as u64 {
                return Err(bad);
            }
            committed.push(row.token);
            is_accepted[a as usize] = true;
        }
        self.counters.committed_rows += accepted.len() as u64;
        self.counters.discarded_rows += (self.rows.len() - accepted.len()) as u64;
        for r in requests {
            let i = r.row as usize;
            if !is_accepted.get(i).copied().unwrap_or(false) {
                return Err(ToyError::BadCommit(r.row));
            }
            let row = self.rows[i];
            let mut history = self.conversations[&row.conversation].clone();
            if history.len() as u64 != row.position + 1 {
                return Err(ToyError::BadCommit(r.row));
            }
            history.push(self.picked[i]);
            let mut tokens = Vec::new();
            let mut logits = Vec::new();
            for _ in 0..r.depth.min(self.cfg.mtp_depth) {
                Self::logits_after(&self.cfg, &history, &mut logits);
                let greedy = NoisePicker {
                    seed: 0,
                    temperature: 0.0,
                }
                .pick(0, 0, &logits);
                let h = mix3(self.cfg.seed ^ 0x51, row.conversation, history.len() as u64);
                let token = if unit(h) < self.cfg.mtp_accuracy {
                    greedy
                } else {
                    (greedy + 1 + (mix(h) % u64::from(self.cfg.vocab - 1)) as u32) % self.cfg.vocab
                };
                tokens.push(DraftToken {
                    token,
                    confidence: self.cfg.mtp_confidence,
                });
                history.push(token);
                self.counters.draft_steps += 1;
            }
            drafts.push(ModelDraft { row: r.row, tokens });
        }
        self.rows.clear();
        self.picked.clear();
        Ok(())
    }

    fn max_draft_depth(&self) -> u32 {
        self.cfg.mtp_depth
    }

    fn draft_step_cost_s(&self) -> f64 {
        self.cfg.mtp_step_cost_s
    }

    fn release(&mut self, conversation: ConversationId) {
        self.conversations.remove(&conversation);
    }
}

/// A draft source that knows the true continuation and gets each step right
/// with a fixed probability. Models a draft head with a given acceptance
/// rate per step for simulations.
#[derive(Debug, Clone)]
pub struct OracleSource {
    /// The full true token sequence of every conversation (prompt and
    /// output).
    pub truths: HashMap<ConversationId, Vec<Token>>,
    /// Probability that a step is right, given the steps before were.
    pub accuracy: f64,
    /// Probability the source claims for every token.
    pub claimed: f32,
    /// Cost per proposed token in seconds.
    pub step_cost_s: f64,
    /// Vocabulary size (for producing wrong tokens).
    pub vocab: u32,
    /// Seed of the errors.
    pub seed: u64,
}

impl DraftSource for OracleSource {
    fn name(&self) -> &str {
        "oracle"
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
        let Some(truth) = self.truths.get(&c) else {
            return;
        };
        let n = history.len();
        let vocab = self.vocab.max(2);
        for k in 0..max_len {
            let Some(&truth) = truth.get(n + k) else {
                break;
            };
            let h = mix3(self.seed ^ mix(c), n as u64, k as u64);
            let token = if unit(h) < self.accuracy {
                truth
            } else {
                (truth + 1 + (mix(h) % u64::from(vocab - 1)) as u32) % vocab
            };
            out.push_chain(token, self.claimed);
        }
        out.cost_s = self.step_cost_s * out.nodes.len() as f64;
    }
}
