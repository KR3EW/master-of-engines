//! Traits at the boundary of this crate: the row model, the token picker and
//! the draft source.
//!
//! The crate does not depend on a concrete engine. Everything it needs from
//! the forward pass is expressed by [`RowModel`]; everything it needs from the
//! sampler by [`TokenPicker`]; everything it needs from a draft generator by
//! [`DraftSource`].

/// Token id.
pub type Token = u32;

/// Conversation id.
pub type ConversationId = u64;

/// One row of a pass.
///
/// A row feeds `token`, which sits at `position` of `conversation`, into the
/// model and yields the token for `position + 1`. `parent` is the index of
/// the row in the same pass that fed the token at `position - 1`, or `None`
/// if the row hangs off the committed state of the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    /// Conversation the row belongs to.
    pub conversation: ConversationId,
    /// Position of the input token (0 = first token of the conversation).
    pub position: u64,
    /// Input token.
    pub token: Token,
    /// Preceding row in the same pass, or `None` for the committed state.
    pub parent: Option<u32>,
}

/// Chooses a token from logits.
///
/// Must be a pure function of its arguments: the same conversation, position
/// and logits always give the same token. All randomness is keyed noise
/// (seed, position, token id), never a running generator. This is what makes
/// drafting exact: a draft token at position `p` is accepted if and only if
/// it is the token the picker returns for the true logits at `p`.
pub trait TokenPicker {
    /// Returns the token for `position` (the position of the token being
    /// chosen, not of the row input).
    fn pick(&self, conversation: ConversationId, position: u64, logits: &[f32]) -> Token;
}

/// One token proposed by the model's own draft head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftToken {
    /// Proposed token.
    pub token: Token,
    /// Confidence in `0..=1` that the token is accepted, given that all
    /// tokens before it were accepted.
    pub confidence: f32,
}

/// Request for model drafts (multi-token prediction) after a committed row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftRequest {
    /// Row of the last pass; must be among the accepted rows.
    pub row: u32,
    /// Number of draft steps wanted.
    pub depth: u32,
    /// The next pass will have this row's token and the one drafted token, nothing else.
    pub pair: bool,
}

/// Draft tokens produced by the model for one [`DraftRequest`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDraft {
    /// Row the drafts continue from.
    pub row: u32,
    /// If the row fed position `p` and yielded the token for `p + 1`, these
    /// are guesses for `p + 2`, `p + 3`, ...
    pub tokens: Vec<DraftToken>,
}

/// A model that computes several rows per pass.
///
/// Life cycle per conversation: [`prefill`](RowModel::prefill) once, then any
/// number of [`run_pass`](RowModel::run_pass) / [`commit`](RowModel::commit)
/// pairs, then [`release`](RowModel::release).
pub trait RowModel {
    /// Error of the model.
    type Error;

    /// Size of the vocabulary; draft tokens at or above it are never fed.
    fn vocab_size(&self) -> u32;

    /// Opens `conversation` and ingests `tokens` as committed state without
    /// producing output. The driver passes the prompt without its last token;
    /// the last token is the input of the first row.
    fn prefill(
        &mut self,
        conversation: ConversationId,
        tokens: &[Token],
    ) -> Result<(), Self::Error>;

    /// Computes all `rows` in one pass and writes the chosen token of every
    /// row to `picked` (same order, same length). Rows only reference earlier
    /// rows as parents. Nothing is committed yet.
    fn run_pass(
        &mut self,
        rows: &[Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), Self::Error>;

    /// Commits the rows listed in `accepted` (ascending indices into the rows
    /// of the last pass, parents before children) and discards all others.
    /// For every entry of `requests` the model may append its own draft
    /// tokens to `drafts`.
    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), Self::Error>;

    /// Largest depth the model can draft by itself; 0 means it has no draft
    /// head.
    fn max_draft_depth(&self) -> u32 {
        0
    }

    /// Cost of one draft step of the model in seconds.
    fn draft_step_cost_s(&self) -> f64 {
        0.0
    }

    /// Seconds of the last pass that were spent with the draft before it.
    fn ahead_seconds(&mut self) -> f64 {
        0.0
    }

    /// Drops all state of `conversation`.
    fn release(&mut self, conversation: ConversationId);
}

/// One node of a proposal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftNode {
    /// Proposed token.
    pub token: Token,
    /// Index of the preceding node in the same proposal (must be smaller
    /// than the node's own index), or `None` if the node is a guess for the
    /// first unknown token of the conversation.
    pub parent: Option<u32>,
    /// Estimated probability in `0..=1` that the token is accepted, given
    /// that its parent was accepted.
    pub p_accept: f32,
}

/// A proposal of a draft source: a chain or a tree of tokens.
///
/// With committed history `t[0..n]`, root nodes are guesses for `t[n]`,
/// their children guesses for `t[n + 1]` and so on. A chain is a tree in
/// which every node is the parent of the next.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Proposal {
    /// Nodes, parents before children.
    pub nodes: Vec<DraftNode>,
    /// Time the source spent on this proposal, in seconds.
    pub cost_s: f64,
}

impl Proposal {
    /// Empties the proposal.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.cost_s = 0.0;
    }

    /// Appends a token to a chain: its parent is the node pushed before it.
    pub fn push_chain(&mut self, token: Token, p_accept: f32) {
        let parent = u32::try_from(self.nodes.len())
            .ok()
            .and_then(|n| n.checked_sub(1));
        self.nodes.push(DraftNode {
            token,
            parent,
            p_accept,
        });
    }

    /// Appends a node with an explicit parent and returns its index.
    pub fn push_node(&mut self, token: Token, parent: Option<u32>, p_accept: f32) -> u32 {
        let index = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.nodes.push(DraftNode {
            token,
            parent,
            p_accept,
        });
        index
    }
}

/// A generator of draft tokens for a conversation.
///
/// Sources never decide what is computed: they only propose. The gate picks
/// the rows; the driver verifies them. A source can therefore be arbitrarily
/// wrong without changing the generated tokens.
pub trait DraftSource {
    /// Short name for counters.
    fn name(&self) -> &str;

    /// Expected cost of one proposed token in seconds. Sources with a cost
    /// of zero are always asked; for others the gate decides the depth.
    fn step_cost_s(&self) -> f64 {
        0.0
    }

    /// Committed tokens were appended to `conversation` (first the prompt,
    /// then every accepted batch of output).
    fn observe(&mut self, conversation: ConversationId, tokens: &[Token]) {
        let _ = (conversation, tokens);
    }

    /// Writes a proposal of at most `max_len` tokens deep that continues
    /// `history` (all committed tokens of the conversation) to `out`. `out`
    /// arrives empty; leaving it empty means "nothing to propose".
    fn propose(
        &mut self,
        conversation: ConversationId,
        history: &[Token],
        max_len: usize,
        out: &mut Proposal,
    );

    /// The conversation ended; its state can be dropped.
    fn forget(&mut self, conversation: ConversationId) {
        let _ = conversation;
    }
}
