//! A backend without weights, for tests of everything around the forward pass.
//!
//! The logits of a row are a hash of the last three tokens on its path, so the "model" is a
//! deterministic function of the conversation like a real one, and greedy output soon runs
//! into a cycle (which gives the lookup source something to find). Its "MTP block" sees the
//! true logits of the continuation, optionally disturbed ([`ToyBackend::with_mtp_error`]), so
//! tests can give it any quality from perfect to useless.

use std::collections::HashMap;
use std::time::Duration;

use moe_core::backend::{
    DraftPicker, MtpDraft, PickSpec, PickedDraft, PickedPass, pick_from_logits,
};
use moe_core::desc::MtpDesc;
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PassOptions, PassOutput, Position, Row,
    RowRequest, TokenId,
};
use moe_format::params::ModelParams;

/// `params.json` of the public tiny checkpoint, used only to obtain a valid [`ModelDesc`].
const PARAMS: &str = r#"{"dim":32,"n_layers":9,"head_dim":256,"hidden_dim":64,"n_heads":2,
"n_kv_heads":1,"rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":262144,"tied_embeddings":false,
"max_position_embeddings":1048576,"nope":"nope","ssmax_scaling":false,"lerope":false,
"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,
"ssmax_scaling":false,"norm_eps":1e-06,"sharing":"off,off,off,full,off,off,off,off,off",
"fp8_indexer":true,"fp8_kv_cache":true},
"moe":{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,
"num_experts":16,"num_experts_per_tok":10,"num_expert_groups":1,"num_expert_groups_per_tok":1,
"routed_scale":3.16,"expert_hidden_dim":64,"num_shared_experts":1,"expert_latent_dim":32,
"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4",
"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},
"hybrid_layer_pattern":"M-M*EMEM-","layer_naming_convention":"megatron","ffn_type":"squared_relu",
"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
"gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,
"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},
"residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,
"write_init_scale":0.01,"retention":{"init":0.999,"max_forget":0.1}}},
"quantization":{"qscheme_act":"BLOCK","qformat_weight":"fp8_e4m3","qdynamic_act":true,
"qscheme_weight":"BLOCK","use_ue8m0_for_qscales":true,"block_size_out":1,"block_size_in":32,
"quantize_kv_a":false,"qformat_act":"fp8_e4m3","quantize_attn_projections":true,
"quantize_indexer_q_projection":true}}"#;

/// What the toy backend can fail with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToyError {
    /// The conversation does not exist.
    UnknownConversation(ConversationId),
    /// The conversation exists already.
    ConversationExists(ConversationId),
    /// A row or a commit breaks the rules of a pass.
    Rows(String),
    /// A token outside the vocabulary.
    Token(TokenId),
    /// Not part of the toy.
    Unsupported(&'static str),
    /// A failure injected by the test.
    Injected,
}

impl std::fmt::Display for ToyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToyError::UnknownConversation(id) => write!(f, "unknown conversation {id}"),
            ToyError::ConversationExists(id) => write!(f, "conversation {id} exists already"),
            ToyError::Rows(message) => write!(f, "rows: {message}"),
            ToyError::Token(token) => write!(f, "token {token} is outside the vocabulary"),
            ToyError::Unsupported(what) => write!(f, "the toy backend has no {what}"),
            ToyError::Injected => write!(f, "injected failure"),
        }
    }
}

impl std::error::Error for ToyError {}

/// Counters of a [`ToyBackend`], shared with the test that built it.
#[derive(Debug, Default)]
pub struct ToyCounters {
    /// Calls of `forward`.
    pub passes: std::sync::atomic::AtomicU64,
    /// Rows computed.
    pub rows: std::sync::atomic::AtomicU64,
    /// Rows computed without logits (prompt rows).
    pub rows_without_logits: std::sync::atomic::AtomicU64,
    /// Rows whose full logits were handed out (asked for with `RowRequest::logits`).
    pub logit_rows_returned: std::sync::atomic::AtomicU64,
    /// Rows whose token the backend drew itself (`forward_picked`).
    pub rows_drawn: std::sync::atomic::AtomicU64,
    /// Draft short lists received (`set_draft_shortlist`).
    pub shortlists: std::sync::atomic::AtomicU64,
    /// Length of the last short list received.
    pub shortlist_len: std::sync::atomic::AtomicU64,
    /// Calls of `rollback`.
    pub rollbacks: std::sync::atomic::AtomicU64,
    /// Calls of `fork`.
    pub forks: std::sync::atomic::AtomicU64,
    /// Calls of `mtp_draft_group`.
    pub draft_groups: std::sync::atomic::AtomicU64,
    /// Calls of `expect_pair` that announced a pass.
    pub pairs: std::sync::atomic::AtomicU64,
}

/// A backend whose logits are a hash of the last three tokens.
#[derive(Debug)]
pub struct ToyBackend {
    desc: ModelDesc,
    conversations: HashMap<ConversationId, Vec<TokenId>>,
    /// Rows of the most recent pass with their tokens.
    pending: Vec<(Row, TokenId)>,
    pass_delay: Duration,
    /// Given costs: the clock every pass and draft step advances, the cost of a pass
    /// whatever its rows, per row, and per draft step.
    given_cost: Option<GivenCost>,
    fail_after_passes: Option<u64>,
    mtp_error: f32,
    fork_fails: bool,
    state_bytes_per_token: Option<u64>,
    drafts_together: usize,
    halt: Option<(u64, std::sync::Arc<[std::sync::Barrier; 2]>)>,
    counters: std::sync::Arc<ToyCounters>,
}

/// What a pass and a draft step of the toy cost on a clock the test holds.
#[derive(Debug)]
struct GivenCost {
    clock: std::sync::Arc<moe_draft::ManualClock>,
    pass: Duration,
    row: Duration,
    draft_step: Duration,
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl ToyBackend {
    /// A toy model with `vocab` tokens and an "MTP block" of `mtp_depth` steps (0: none).
    ///
    /// # Panics
    /// If `vocab` is 0.
    pub fn new(vocab: usize, mtp_depth: usize) -> Self {
        assert!(vocab > 0, "the vocabulary must not be empty");
        // The constant above is a valid description; a failure here is a bug in this file.
        let params = ModelParams::from_json(PARAMS).expect("built-in params.json parses");
        let mut desc = ModelDesc::from_params(&params).expect("built-in params.json is supported");
        desc.vocab = vocab;
        desc.mtp = (mtp_depth > 0).then_some(MtpDesc {
            depth: mtp_depth,
            attn: desc.attn,
        });
        ToyBackend {
            desc,
            conversations: HashMap::new(),
            pending: Vec::new(),
            pass_delay: Duration::ZERO,
            given_cost: None,
            fail_after_passes: None,
            mtp_error: 0.0,
            fork_fails: false,
            state_bytes_per_token: None,
            drafts_together: 1,
            halt: None,
            counters: std::sync::Arc::default(),
        }
    }

    /// Sleeps this long in every pass (for tests that need a pass to take real time, for
    /// example to cancel one that is running). A test of what the draft gate does with the
    /// cost of a pass uses [`ToyBackend::with_given_cost`] instead: how long a sleep really
    /// takes differs between machines.
    #[must_use]
    pub fn with_pass_delay(mut self, delay: Duration) -> Self {
        self.pass_delay = delay;
        self
    }

    /// Gives the toy the costs of a device, on a clock the test holds: every pass advances
    /// `clock` by `pass` plus `row` for each of its rows, every step of the "MTP block" by
    /// `draft_step`. Nothing sleeps. An engine started on the same clock
    /// ([`crate::Engine::start_with_clock`]) then measures exactly these costs, on every
    /// machine.
    #[must_use]
    pub fn with_given_cost(
        mut self,
        clock: std::sync::Arc<moe_draft::ManualClock>,
        pass: Duration,
        row: Duration,
        draft_step: Duration,
    ) -> Self {
        self.given_cost = Some(GivenCost {
            clock,
            pass,
            row,
            draft_step,
        });
        self
    }

    /// Disturbs the logits the "MTP block" drafts from: every logit moves by a fixed
    /// pseudo-random amount in `[-error, error)`. `0` (the default) is a perfect draft head.
    #[must_use]
    pub fn with_mtp_error(mut self, error: f32) -> Self {
        self.mtp_error = error;
        self
    }

    /// Lets every `fork` fail, like a backend that cannot copy a conversation.
    #[must_use]
    pub fn with_failing_fork(mut self) -> Self {
        self.fork_fails = true;
        self
    }

    /// Reports the state of a conversation as `bytes` per committed token
    /// ([`Backend::state_size`]; checkpoints hold 8 bytes); without it the toy reports nothing.
    #[must_use]
    pub fn with_state_bytes(mut self, bytes: u64) -> Self {
        self.state_bytes_per_token = Some(bytes);
        self
    }

    /// Takes the drafts of up to `n` conversations in one call ([`Backend::mtp_draft_group`]).
    #[must_use]
    pub fn with_drafts_together(mut self, n: usize) -> Self {
        self.drafts_together = n;
        self
    }

    /// Stops once behind the first draft of a group, in the group number `group` (from 0): the
    /// first barrier says that it stands there, the second lets it go on. What a test does
    /// between the two happens in the middle of a draft.
    #[must_use]
    pub fn halting_in_group(
        mut self,
        group: u64,
        barriers: std::sync::Arc<[std::sync::Barrier; 2]>,
    ) -> Self {
        self.halt = Some((group, barriers));
        self
    }

    /// Lets every pass after the first `passes` fail.
    #[must_use]
    pub fn failing_after(mut self, passes: u64) -> Self {
        self.fail_after_passes = Some(passes);
        self
    }

    /// The counters; keep a clone before the backend moves into an engine.
    pub fn counters(&self) -> std::sync::Arc<ToyCounters> {
        std::sync::Arc::clone(&self.counters)
    }

    /// The logits after a context that ends with `context`.
    pub fn logits_after(vocab: usize, context: &[TokenId]) -> Vec<f32> {
        let start = context.len().saturating_sub(3);
        let key = context[start..]
            .iter()
            .fold(0x51_7c_c1_b7u64, |acc, &t| mix(acc ^ u64::from(t)));
        (0..vocab as u64)
            .map(|token| {
                let bits = mix(key ^ token.wrapping_mul(0x2545_f491_4f6c_dd1d));
                // Uniform in [-4, 4): a few tokens stand out, like in a real row.
                (bits >> 40) as f32 / (1u64 << 24) as f32 * 8.0 - 4.0
            })
            .collect()
    }

    /// The draft logits after `context`: the true ones, disturbed by `mtp_error`.
    fn draft_logits(&self, context: &[TokenId]) -> Vec<f32> {
        let mut logits = Self::logits_after(self.desc.vocab, context);
        if self.mtp_error != 0.0 {
            let start = context.len().saturating_sub(3);
            let key = context[start..]
                .iter()
                .fold(0x6d_74_70u64, |acc, &t| mix(acc ^ u64::from(t)));
            for (token, logit) in logits.iter_mut().enumerate() {
                let bits = mix(key ^ (token as u64).wrapping_mul(0x9e37_79b9));
                let unit = (bits >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                *logit += unit * self.mtp_error;
            }
        }
        logits
    }

    /// The draft loop: the context is the last committed tokens and `first_token`; `choose`
    /// picks the token of every step from the draft logits.
    fn draft(
        &self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        mut choose: impl FnMut(Position, &[f32]) -> Option<(TokenId, f32)>,
    ) -> Result<PickedDraft, ToyError> {
        let committed = self
            .conversations
            .get(&conversation)
            .ok_or(ToyError::UnknownConversation(conversation))?;
        let keep = committed.len().saturating_sub(3);
        let mut context = committed[keep..].to_vec();
        context.push(first_token);
        let mut draft = PickedDraft::default();
        for position in (committed.len() as Position + 1..).take(steps) {
            let logits = self.draft_logits(&context);
            let Some((token, probability)) = choose(position, &logits) else {
                break;
            };
            if token as usize >= self.desc.vocab {
                return Err(ToyError::Token(token));
            }
            draft.tokens.push(token);
            draft.probabilities.push(probability);
            draft.hidden.extend(std::iter::repeat_n(0.0, self.desc.dim));
            context.push(token);
        }
        if let Some(cost) = &self.given_cost {
            let steps = u32::try_from(draft.tokens.len()).unwrap_or(u32::MAX);
            cost.clock.advance(cost.draft_step.saturating_mul(steps));
        }
        Ok(draft)
    }

    /// One pass; with `specs`, also draws the tokens of the rows that have one.
    fn pass(
        &mut self,
        rows: &[RowRequest],
        specs: Option<&[Option<PickSpec<'_>>]>,
    ) -> Result<PickedPass, ToyError> {
        use std::sync::atomic::Ordering::Relaxed;
        self.pending.clear();
        let passes = self.counters.passes.fetch_add(1, Relaxed);
        if self.fail_after_passes.is_some_and(|limit| passes >= limit) {
            return Err(ToyError::Injected);
        }
        if !self.pass_delay.is_zero() {
            std::thread::sleep(self.pass_delay);
        }
        if let Some(cost) = &self.given_cost {
            let rows = u32::try_from(rows.len()).unwrap_or(u32::MAX);
            cost.clock
                .advance(cost.pass.saturating_add(cost.row.saturating_mul(rows)));
        }
        let mut output = PassOutput::new(self.desc.dim, self.desc.vocab);
        let hidden = vec![0.0f32; self.desc.dim];
        let mut picks = Vec::with_capacity(rows.len());
        for (index, request) in rows.iter().enumerate() {
            let row = request.row;
            if request.token as usize >= self.desc.vocab {
                return Err(ToyError::Token(request.token));
            }
            let committed = self
                .committed_len(row.conversation)
                .ok_or(ToyError::UnknownConversation(row.conversation))?;
            let expected = match row.parent {
                None => committed,
                Some(p) => {
                    let Some((parent, _)) = self.pending.get(p as usize) else {
                        return Err(ToyError::Rows(format!("row {index} has a later parent")));
                    };
                    if parent.conversation != row.conversation {
                        return Err(ToyError::Rows(format!(
                            "row {index} hangs on another conversation"
                        )));
                    }
                    parent.position + 1
                }
            };
            if row.position != expected {
                return Err(ToyError::Rows(format!(
                    "row {index} is at position {}, expected {expected}",
                    row.position
                )));
            }
            self.pending.push((row, request.token));
            self.counters.rows.fetch_add(1, Relaxed);
            let spec = specs.and_then(|specs| specs[index].as_ref());
            if request.logits || spec.is_some() {
                // Computed here; handed out only if asked for.
                let logits = Self::logits_after(self.desc.vocab, &self.path(index)?);
                picks.push(spec.map(|spec| pick_from_logits(&logits, spec)));
                if spec.is_some() {
                    self.counters.rows_drawn.fetch_add(1, Relaxed);
                }
                if request.logits {
                    self.counters.logit_rows_returned.fetch_add(1, Relaxed);
                    output.push_row(&hidden, Some(&logits), None);
                } else {
                    output.push_row(&hidden, None, None);
                }
            } else {
                self.counters.rows_without_logits.fetch_add(1, Relaxed);
                picks.push(None);
                output.push_row(&hidden, None, None);
            }
        }
        Ok(PickedPass { output, picks })
    }

    fn path(&self, index: usize) -> Result<Vec<TokenId>, ToyError> {
        let (row, token) = self.pending[index];
        let mut tail = vec![token];
        let mut parent = row.parent;
        while let Some(p) = parent {
            let (row, token) = self.pending[p as usize];
            tail.push(token);
            parent = row.parent;
        }
        let committed = self
            .conversations
            .get(&row.conversation)
            .ok_or(ToyError::UnknownConversation(row.conversation))?;
        let keep = committed.len().saturating_sub(3);
        let mut context = committed[keep..].to_vec();
        context.extend(tail.iter().rev());
        Ok(context)
    }
}

impl Backend for ToyBackend {
    type Error = ToyError;
    type Checkpoint = usize;

    fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    fn open(&mut self, conversation: ConversationId) -> Result<(), ToyError> {
        if self.conversations.contains_key(&conversation) {
            return Err(ToyError::ConversationExists(conversation));
        }
        self.conversations.insert(conversation, Vec::new());
        Ok(())
    }

    fn close(&mut self, conversation: ConversationId) -> Result<(), ToyError> {
        self.pending.clear();
        self.conversations
            .remove(&conversation)
            .map(|_| ())
            .ok_or(ToyError::UnknownConversation(conversation))
    }

    fn committed_len(&self, conversation: ConversationId) -> Option<Position> {
        self.conversations
            .get(&conversation)
            .map(|t| t.len() as u64)
    }

    fn state_size(&self, conversation: ConversationId) -> Option<moe_core::StateSize> {
        let per_token = self.state_bytes_per_token?;
        let tokens = self.conversations.get(&conversation)?;
        Some(moe_core::StateSize {
            exclusive: tokens.len() as u64 * per_token,
            shared: 0,
        })
    }

    fn checkpoint_bytes(&self, _checkpoint: &usize) -> Option<u64> {
        self.state_bytes_per_token.map(|_| 8)
    }

    fn forward(
        &mut self,
        rows: &[RowRequest],
        _options: &PassOptions,
    ) -> Result<PassOutput, ToyError> {
        Ok(self.pass(rows, None)?.output)
    }

    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        _options: &PassOptions,
    ) -> Result<PickedPass, ToyError> {
        assert_eq!(rows.len(), specs.len(), "one draw specification per row");
        self.pass(rows, Some(specs))
    }

    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        let pending = std::mem::take(&mut self.pending);
        for &index in rows {
            let Some(&(row, token)) = pending.get(index as usize) else {
                return Err(ToyError::Rows(format!("row {index} is not in the pass")));
            };
            let tokens = self
                .conversations
                .get_mut(&row.conversation)
                .ok_or(ToyError::UnknownConversation(row.conversation))?;
            if tokens.len() as u64 != row.position {
                return Err(ToyError::Rows(format!(
                    "commit of row {index} at position {} onto {} tokens",
                    row.position,
                    tokens.len()
                )));
            }
            tokens.push(token);
        }
        Ok(())
    }

    fn checkpoint(&mut self, conversation: ConversationId) -> Result<usize, ToyError> {
        self.conversations
            .get(&conversation)
            .map(Vec::len)
            .ok_or(ToyError::UnknownConversation(conversation))
    }

    fn rollback(
        &mut self,
        conversation: ConversationId,
        checkpoint: &usize,
    ) -> Result<(), ToyError> {
        self.pending.clear();
        let tokens = self
            .conversations
            .get_mut(&conversation)
            .ok_or(ToyError::UnknownConversation(conversation))?;
        if *checkpoint > tokens.len() {
            return Err(ToyError::Rows("rollback forwards".to_owned()));
        }
        tokens.truncate(*checkpoint);
        self.counters
            .rollbacks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn export_state(&self, _conversation: ConversationId) -> Result<ConversationState, ToyError> {
        Err(ToyError::Unsupported("state export"))
    }

    fn import_state(
        &mut self,
        _conversation: ConversationId,
        _state: ConversationState,
    ) -> Result<(), ToyError> {
        Err(ToyError::Unsupported("state import"))
    }

    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, ToyError> {
        let draft = self.draft(conversation, first_token, steps, |_, logits| {
            let mut best = 0;
            for (token, &value) in logits.iter().enumerate() {
                if value > logits[best] {
                    best = token;
                }
            }
            Some((best as TokenId, f32::NAN))
        })?;
        Ok(MtpDraft {
            hidden: draft.hidden,
            tokens: draft.tokens,
        })
    }

    fn mtp_draft_with(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, ToyError> {
        self.draft(conversation, first_token, steps, |position, logits| {
            picker
                .pick(conversation, position, logits)
                .map(|pick| (pick.token, pick.probability))
        })
    }

    fn expect_pair(&mut self, next: bool) {
        self.counters
            .pairs
            .fetch_add(u64::from(next), std::sync::atomic::Ordering::Relaxed);
    }

    fn drafts_together(&self) -> usize {
        self.drafts_together
    }

    fn mtp_draft_group(
        &mut self,
        asks: &[moe_core::DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>, ToyError> {
        use std::sync::atomic::Ordering::Relaxed;
        let group = self.counters.draft_groups.fetch_add(1, Relaxed);
        let mut out = Vec::with_capacity(asks.len());
        for (i, a) in asks.iter().enumerate() {
            if i == 1 && self.halt.as_ref().is_some_and(|(at, _)| *at == group) {
                let (_, barriers) = self.halt.take().expect("checked above");
                for b in barriers.iter() {
                    b.wait();
                }
            }
            out.push(self.mtp_draft_with(a.conversation, a.first_token, a.steps, picker)?);
        }
        Ok(out)
    }

    fn set_draft_shortlist(&mut self, _conversation: ConversationId, tokens: &[TokenId]) {
        use std::sync::atomic::Ordering::Relaxed;
        debug_assert!(tokens.windows(2).all(|w| w[0] < w[1]));
        self.counters.shortlists.fetch_add(1, Relaxed);
        self.counters
            .shortlist_len
            .store(tokens.len() as u64, Relaxed);
    }

    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        checkpoint: Option<&usize>,
    ) -> Result<(), ToyError> {
        if self.fork_fails {
            return Err(ToyError::Unsupported("fork"));
        }
        if self.conversations.contains_key(&to) {
            return Err(ToyError::ConversationExists(to));
        }
        let mut tokens = self
            .conversations
            .get(&from)
            .ok_or(ToyError::UnknownConversation(from))?
            .clone();
        if let Some(&length) = checkpoint {
            if length > tokens.len() {
                return Err(ToyError::Rows("fork forwards".to_owned()));
            }
            tokens.truncate(length);
        }
        self.conversations.insert(to, tokens);
        self.counters
            .forks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}
