//! The interface every backend implements.
//!
//! # Shape of the interface
//!
//! A backend owns the weights and the state of any number of conversations. Work is done in
//! two separate steps:
//!
//! 1. **A pass computes R rows** ([`Backend::forward`]). A row is one token at one position of
//!    one conversation. It hangs either on the committed state of its conversation or on an
//!    earlier row of the same pass ([`crate::row::Row::parent`]), so a pass can hold a chain
//!    (prefill, a run of draft tokens), a tree (several candidates after the same prefix) and
//!    rows of several conversations at once. A pass returns the final hidden state of every
//!    row and the logits of the rows that asked for them. **A pass never changes committed
//!    state.**
//! 2. **Committing rows** ([`Backend::commit`]) makes a chain of rows of the most recent pass
//!    part of the conversation. Everything else that pass computed is dropped. Rows that were
//!    not committed leave no trace: computing them again gives the same bits.
//!
//! Going back further than "not committing" (prefix reuse, a rejected draft that was already
//! committed) uses [`Backend::checkpoint`] and [`Backend::rollback`]. Sharing a prefix between
//! two conversations uses [`Backend::fork`]. Moving a conversation between backends uses
//! [`Backend::export_state`] and [`Backend::import_state`] with the backend-neutral
//! [`ConversationState`].
//!
//! # Drafting with the MTP block
//!
//! [`Backend::mtp_draft`] runs the draft steps of the MTP block and picks every step's token
//! greedily. [`Backend::mtp_draft_with`] lets the caller pick instead, through a
//! [`DraftPicker`]: the engine passes the same pure function of (logits, conversation,
//! position) that later picks the verified token at that position. With keyed sampling noise
//! the draft then sees the same noise as the verification, so a draft head that matches the
//! model's distribution well is accepted often also at temperature 1, not only when the target
//! happens to draw its most likely token. The picker also reports how likely its choice was,
//! which the draft gate uses as the confidence of the token.
//!
//! # Drawing tokens in the backend
//!
//! [`Backend::forward_picked`] takes, per row, a draw specification ([`PickSpec`]: sampler
//! settings, seed, position; the pure function of `moe-sample`) and returns the chosen token, its
//! probability under the sampling distribution and the head method that produced it. A backend
//! can then draw inside its output head (from bounds and a few exact logits) and never hand a
//! full row of logits to the host; full logits are returned only for rows that ask for them
//! (log probabilities, or a fall-back). The default implementation computes the full row through
//! [`Backend::forward`] and draws on the host with [`pick_from_logits`], so every backend gives
//! the same tokens either way.
//!
//! # Reading prompts
//!
//! [`Backend::prefill_begin`], [`Backend::prefill_step`] and [`Backend::prefill_abort`] read a
//! prompt in steps, so that a caller can run passes of other conversations in between (see
//! [`crate::prefill`]). [`Backend::prefill_chunk`] names the chunk size the backend reads
//! prompts in best. The default implementations read in chunks through [`Backend::forward`]
//! and [`Backend::commit`].
//!
//! # Memory
//!
//! [`Backend::state_size`] and [`Backend::checkpoint_bytes`] report what a conversation and a
//! checkpoint hold, so that a caller can keep idle conversations within a memory limit.
//!
//! Nothing here says where the numbers live (host memory, a GPU), in which order rows are
//! computed or how wide a kernel is. The only promise about numbers is the definition of
//! "correct" in the model specification (agreement with the vendor's reference within stated
//! tolerances; discrete choices equal).

use crate::desc::ModelDesc;
use crate::image::StateImage;
use crate::prefill::{PrefillRequest, PrefillStep, PrefillTask};
use crate::row::{ConversationId, Position, Row, TokenId};
use crate::state::ConversationState;

/// One row of a pass together with its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRequest {
    /// Where the row sits.
    pub row: Row,
    /// The token at that position.
    pub token: TokenId,
    /// Whether the logits of this row are wanted. A row of logits is `V` values (1 MiB for
    /// Mistral 5 Nano), so prefill rows normally do not ask.
    pub logits: bool,
}

/// Options of a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassOptions {
    /// Also feed the MTP draft block its context rows: for every row at a position `p ≥ 1` the
    /// pair (embedding of the row's token, final hidden state of position `p − 1`). The MTP rows
    /// are committed together with the row.
    ///
    /// A conversation that wants MTP drafts must set this in every pass from its first token
    /// on; the MTP block has its own attention rows and they cannot be filled in later.
    pub mtp_context: bool,
}

/// The result of a pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassOutput {
    dim: usize,
    vocab: usize,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    logits_slot: Vec<Option<u32>>,
    mtp_hidden: Vec<f32>,
    mtp_slot: Vec<Option<u32>>,
}

impl PassOutput {
    /// An empty result for a model of width `dim` and vocabulary `vocab`.
    pub fn new(dim: usize, vocab: usize) -> Self {
        PassOutput {
            dim,
            vocab,
            ..Default::default()
        }
    }

    /// Appends the result of the next row. Backends call this once per row, in row order.
    ///
    /// # Panics
    /// If a slice does not have the width given to [`PassOutput::new`].
    pub fn push_row(&mut self, hidden: &[f32], logits: Option<&[f32]>, mtp_hidden: Option<&[f32]>) {
        assert_eq!(hidden.len(), self.dim);
        self.hidden.extend_from_slice(hidden);
        self.logits_slot.push(logits.map(|logits| {
            assert_eq!(logits.len(), self.vocab);
            self.logits.extend_from_slice(logits);
            (self.logits.len() / self.vocab - 1) as u32
        }));
        self.mtp_slot.push(mtp_hidden.map(|hidden| {
            assert_eq!(hidden.len(), self.dim);
            self.mtp_hidden.extend_from_slice(hidden);
            (self.mtp_hidden.len() / self.dim - 1) as u32
        }));
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.logits_slot.len()
    }

    /// Final hidden state `h` of a row (`d` values); logits are `output.weight · h`.
    pub fn hidden(&self, row: usize) -> &[f32] {
        &self.hidden[row * self.dim..(row + 1) * self.dim]
    }

    /// Logits of a row (`V` values), if the row asked for them.
    pub fn logits(&self, row: usize) -> Option<&[f32]> {
        let slot = (*self.logits_slot.get(row)?)? as usize;
        Some(&self.logits[slot * self.vocab..(slot + 1) * self.vocab])
    }

    /// Output of the MTP block for the context pair that ends at this row (`d` values): the
    /// pair (this row's token, hidden state of the position before). `None` for position 0 and
    /// when the pass ran without [`PassOptions::mtp_context`].
    pub fn mtp_hidden(&self, row: usize) -> Option<&[f32]> {
        let slot = (*self.mtp_slot.get(row)?)? as usize;
        Some(&self.mtp_hidden[slot * self.dim..(slot + 1) * self.dim])
    }
}

/// The result of [`Backend::mtp_draft`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MtpDraft {
    /// Output hidden state of every draft step, `[steps, d]`; draft logits are
    /// `output.weight · row`.
    pub hidden: Vec<f32>,
    /// The greedy token of every draft step (`steps` values).
    pub tokens: Vec<TokenId>,
}

/// How the token of one row is drawn: the pure function `moe_sample::sample(logits, params,
/// seed, position)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickSpec<'a> {
    /// Temperature, filters and bias.
    pub params: &'a moe_sample::SamplerParams,
    /// Seed of the keyed noise of the conversation.
    pub seed: u64,
    /// Position the chosen token will have (for a row at position `p`: `p + 1`).
    pub position: Position,
}

/// How the output head produced a row's token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeadMethod {
    /// The full row of logits, drawn from it (the default implementation does this on the host).
    FullLogits,
    /// Exact logits of a candidate set that bounds proved sufficient.
    Candidates {
        /// Tokens whose exact logit was computed.
        evaluated: u32,
    },
    /// A faster method could not decide; the full row was used.
    Fallback,
}

/// The token a backend drew for one row of [`Backend::forward_picked`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowPick {
    /// The chosen token; the same as `moe_sample::sample` on the row's logits.
    pub token: TokenId,
    /// Probability of `token` under the sampling distribution (temperature and filters
    /// applied; 1 for greedy decoding).
    pub probability: f32,
    /// How the head produced it.
    pub method: HeadMethod,
}

/// The result of [`Backend::forward_picked`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PickedPass {
    /// Hidden states of all rows; logits only of the rows that asked for them
    /// ([`RowRequest::logits`]).
    pub output: PassOutput,
    /// Per row: `None` without a [`PickSpec`], else the drawn token or why it could not be drawn
    /// (for example logits that are not finite).
    pub picks: Vec<Option<Result<RowPick, moe_sample::Error>>>,
}

/// Draws the token of a row from its full logits, as the default implementation of
/// [`Backend::forward_picked`] does. Backends that draw in their head must give the same token.
///
/// # Errors
/// As `moe_sample::sample` (invalid parameters, logits that leave no token).
pub fn pick_from_logits(logits: &[f32], spec: &PickSpec<'_>) -> Result<RowPick, moe_sample::Error> {
    let (choice, logprobs) = moe_sample::sample_with_logprobs(
        logits,
        spec.params,
        spec.seed,
        spec.position,
        0,
        moe_sample::LogprobSpace::Sampling,
    )?;
    let probability = logprobs.chosen.logprob.exp();
    Ok(RowPick {
        token: choice.token,
        probability: if probability.is_finite() {
            probability as f32
        } else {
            0.0
        },
        method: HeadMethod::FullLogits,
    })
}

/// What a [`DraftPicker`] chose for one draft step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftPick {
    /// The chosen token.
    pub token: TokenId,
    /// Probability of `token` under the distribution it was drawn from, in `0..=1`. The draft
    /// gate takes it as the confidence that the token is accepted.
    pub probability: f32,
}

/// Picks the token of every draft step of [`Backend::mtp_draft_with`].
///
/// It should be the same pure function of (logits, conversation, position) that picks the
/// verified token at that position, so that draft and verification see the same sampling
/// noise.
pub trait DraftPicker {
    /// Picks the token that would sit at `position` of `conversation`, given the draft logits
    /// for that position (`V` values). `None` ends the draft before this step.
    fn pick(
        &mut self,
        conversation: ConversationId,
        position: Position,
        logits: &[f32],
    ) -> Option<DraftPick>;

    /// The sampler and seed this picker draws with for `conversation`, if its choice is
    /// exactly `moe_sample::sample(logits, params, seed, position)`. A backend that can draw
    /// on its own device with the same keyed noise may then skip handing the logits to the
    /// host; the token is the same. Default: `None` (the backend calls [`DraftPicker::pick`]).
    fn sampling(&self, conversation: ConversationId) -> Option<(moe_sample::SamplerParams, u64)> {
        let _ = conversation;
        None
    }
}

/// What one conversation asks of [`Backend::mtp_draft_group`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftAsk {
    /// The conversation.
    pub conversation: ConversationId,
    /// The token at its committed length.
    pub first_token: TokenId,
    /// Draft steps.
    pub steps: usize,
}

/// The result of [`Backend::mtp_draft_with`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PickedDraft {
    /// Output hidden state of every draft step, `[steps, d]`.
    pub hidden: Vec<f32>,
    /// The token of every draft step; may be shorter than asked for if the picker ended the
    /// draft.
    pub tokens: Vec<TokenId>,
    /// For every token, the probability the picker reported. Empty if the backend did not use
    /// the picker: the default implementation of [`Backend::mtp_draft_with`] drafts greedily
    /// through [`Backend::mtp_draft`] and has no probabilities to report.
    pub probabilities: Vec<f32>,
}

impl PickedDraft {
    /// `true` if the tokens were chosen by the picker (and carry probabilities).
    pub fn picked(&self) -> bool {
        !self.tokens.is_empty() && self.probabilities.len() == self.tokens.len()
    }
}

/// Bytes a backend holds for the committed state of one conversation
/// ([`Backend::state_size`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateSize {
    /// Bytes only this conversation holds; closing it frees them.
    pub exclusive: u64,
    /// Its part of storage shared with other conversations (after [`Backend::fork`]): every
    /// shared block divided by the number of conversations holding it, so that the sizes of
    /// all conversations add up to what the backend holds.
    pub shared: u64,
}

impl StateSize {
    /// `exclusive + shared`.
    pub fn total(&self) -> u64 {
        self.exclusive + self.shared
    }
}

/// Where the time of writing went ([`Backend::write_times`]): one clock that runs from mark to
/// mark, so that the parts add up to the whole. While `device_s` does not run, the device has
/// nothing to do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WriteTimes {
    /// Calls that computed rows of answers.
    pub passes: u64,
    /// Calls that drafted.
    pub drafts: u64,
    /// Submissions of both.
    pub submissions: u64,
    /// From handing work over until the host knows that it is done.
    pub device_s: f64,
    /// From there until its results are read.
    pub read_s: f64,
    /// Between two calls: accepting rows, handing out tokens, choosing the next rows.
    pub engine_s: f64,
    /// From the call until its tables are written.
    pub tables_s: f64,
    /// Handing work over.
    pub submit_s: f64,
    /// Longer times without a call, which are waiting for requests and in none of the above.
    pub pauses: u64,
    /// Page tables that were made while the device computed, and those made in front of a pass.
    pub tables_ahead: u64,
    /// See `tables_ahead`.
    pub tables_late: u64,
    /// Drafts that were computed behind the pass before them, and those nobody asked for.
    pub drafts_ready: u64,
    /// See `drafts_ready`.
    pub drafts_unused: u64,
}

impl WriteTimes {
    /// Seconds in which the device waited for the host.
    pub fn waiting_s(&self) -> f64 {
        self.read_s + self.engine_s + self.tables_s + self.submit_s
    }

    /// What was added since `before`.
    #[must_use]
    pub fn since(&self, before: &WriteTimes) -> WriteTimes {
        WriteTimes {
            passes: self.passes - before.passes,
            drafts: self.drafts - before.drafts,
            submissions: self.submissions - before.submissions,
            device_s: self.device_s - before.device_s,
            read_s: self.read_s - before.read_s,
            engine_s: self.engine_s - before.engine_s,
            tables_s: self.tables_s - before.tables_s,
            submit_s: self.submit_s - before.submit_s,
            pauses: self.pauses - before.pauses,
            tables_ahead: self.tables_ahead - before.tables_ahead,
            tables_late: self.tables_late - before.tables_late,
            drafts_ready: self.drafts_ready - before.drafts_ready,
            drafts_unused: self.drafts_unused - before.drafts_unused,
        }
    }
}

/// A backend: weights plus the state of its conversations.
pub trait Backend {
    /// Error type of the backend.
    type Error: std::error::Error;
    /// What [`Backend::checkpoint`] hands out. Lives wherever the backend keeps state.
    type Checkpoint;

    /// The model this backend computes.
    fn desc(&self) -> &ModelDesc;

    /// The image encoder, if the backend has one and it is loaded.
    fn pictures(&mut self) -> Option<&mut dyn crate::picture::Pictures<Self::Error>> {
        None
    }

    /// Creates an empty conversation. Fails if the ID is in use.
    fn open(&mut self, conversation: ConversationId) -> Result<(), Self::Error>;

    /// Drops a conversation and everything kept for it.
    fn close(&mut self, conversation: ConversationId) -> Result<(), Self::Error>;

    /// Number of committed tokens, or `None` if the conversation does not exist.
    fn committed_len(&self, conversation: ConversationId) -> Option<Position>;

    /// Computes the rows of one pass. Does not change committed state.
    ///
    /// The rows must obey [`crate::row::validate_rows`]. The result of a row depends only on
    /// the committed state of its conversation, the tokens on its path of parents and its own
    /// token; never on other rows of the pass, on their order or on earlier passes.
    ///
    /// The rows stay available for [`Backend::commit`] until the next call of `forward`,
    /// `commit`, `rollback`, `import_state` or `close`.
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<PassOutput, Self::Error>;

    /// Makes rows of the most recent pass part of their conversations.
    ///
    /// `rows` are indices into that pass and must obey [`crate::row::validate_commit`]: per
    /// conversation a chain that starts at a row without parent. All other rows of the pass
    /// are dropped. An empty list just drops the pass.
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error>;

    /// Saves what is needed to return to the current committed position of a conversation.
    /// The cost must not grow with the length of the conversation.
    fn checkpoint(&mut self, conversation: ConversationId)
    -> Result<Self::Checkpoint, Self::Error>;

    /// Returns a conversation to a checkpoint taken from it earlier (at a length not greater
    /// than the current one). The checkpoint stays valid.
    fn rollback(
        &mut self,
        conversation: ConversationId,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(), Self::Error>;

    /// Copies the committed state of a conversation out in the backend-neutral layout.
    fn export_state(&self, conversation: ConversationId) -> Result<ConversationState, Self::Error>;

    /// Replaces (or creates) a conversation from a backend-neutral state.
    fn import_state(
        &mut self,
        conversation: ConversationId,
        state: ConversationState,
    ) -> Result<(), Self::Error>;

    /// Runs `steps` draft steps of the MTP block after the committed end of a conversation.
    /// The first step pairs `first_token` (the token just chosen from the logits of the last
    /// committed position) with the hidden state of that position; every further step pairs
    /// the greedy token of the previous step with its output. Does not change committed state.
    ///
    /// Provisional: which token the vendor pairs with which hidden state is not confirmed
    /// against the vendor's reference yet. Requires that the conversation was computed with
    /// [`PassOptions::mtp_context`] throughout.
    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, Self::Error>;

    /// Computes the rows of one pass like [`Backend::forward`] and draws the token of every row
    /// that has a [`PickSpec`] (`specs[i]` belongs to `rows[i]`). Logits are returned only for
    /// rows with [`RowRequest::logits`]; a row with a spec needs none.
    ///
    /// The default implementation asks [`Backend::forward`] for the logits of every row with a
    /// spec, draws with [`pick_from_logits`] and drops the logits nobody asked for. A backend
    /// that draws in its output head overrides it; the tokens must be the same.
    ///
    /// # Panics
    /// If `specs` and `rows` differ in length.
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass, Self::Error> {
        assert_eq!(rows.len(), specs.len(), "one draw specification per row");
        let wanted: Vec<RowRequest> = rows
            .iter()
            .zip(specs)
            .map(|(row, spec)| RowRequest {
                logits: row.logits || spec.is_some(),
                ..*row
            })
            .collect();
        let full = self.forward(&wanted, options)?;
        let desc = self.desc();
        let mut output = PassOutput::new(desc.dim, desc.vocab);
        let mut picks = Vec::with_capacity(rows.len());
        for (index, (row, spec)) in rows.iter().zip(specs).enumerate() {
            let logits = full.logits(index);
            picks.push(spec.as_ref().map(|spec| match logits {
                Some(logits) => pick_from_logits(logits, spec),
                None => Err(moe_sample::Error::InvalidVocabulary(0)),
            }));
            output.push_row(
                full.hidden(index),
                logits.filter(|_| row.logits),
                full.mtp_hidden(index),
            );
        }
        Ok(PickedPass { output, picks })
    }

    /// Tells the backend which tokens a cheap draft head of `conversation` should consider
    /// (sorted ascending: frequent tokens plus those of the conversation). A backend may ignore
    /// it; the default does. Draft tokens outside the list cost speed, never correctness, because
    /// every draft is verified.
    fn set_draft_shortlist(&mut self, conversation: ConversationId, tokens: &[TokenId]) {
        let _ = (conversation, tokens);
    }

    /// Whether the next pass will be exactly the last token of the conversation the next draft
    /// is for, and the one token of that draft: a backend may then compute it together with
    /// the draft. Only a hint: any other pass is answered as ever.
    fn expect_pair(&mut self, next: bool) {
        let _ = next;
    }

    /// How many conversations [`Backend::mtp_draft_group`] computes together; 1 (the default):
    /// it has no way of its own, and callers ask for one draft after the other.
    fn drafts_together(&self) -> usize {
        1
    }

    /// The drafts of several conversations in one call, one per ask and in their order. None
    /// sees another: each is a draft of its own conversation from its own list, and what is
    /// written stays the same, because every draft is verified. A backend that computes the rows
    /// of a step together overrides this; the default drafts for one after the other.
    ///
    /// # Errors
    /// As [`Backend::mtp_draft_with`]. A failed call leaves all conversations as they were.
    fn mtp_draft_group(
        &mut self,
        asks: &[DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>, Self::Error> {
        asks.iter()
            .map(|a| self.mtp_draft_with(a.conversation, a.first_token, a.steps, picker))
            .collect()
    }

    /// Where the time of the writing passes and drafts went since the backend was opened.
    fn write_times(&self) -> WriteTimes {
        WriteTimes::default()
    }

    /// Seconds of the last draft that went into the pass behind it ([`Backend::expect_pair`]).
    fn ahead_seconds(&self) -> f64 {
        0.0
    }

    /// Seconds of the last pass that went into the draft behind it, or of the last draft that
    /// went into the pass before it: the caller moves them from one to the other.
    fn behind_seconds(&self) -> f64 {
        0.0
    }

    /// Like [`Backend::mtp_draft`], but every step's token is chosen by `picker` instead of
    /// greedily, and the next step continues from that token. Step `k` (from 0) picks the token
    /// for position `L + 1 + k`, where `L` is the committed length (`first_token` sits at
    /// position `L`). Stops early if the picker returns `None`. Does not change committed
    /// state.
    ///
    /// The default implementation ignores the picker: it returns the greedy draft of
    /// [`Backend::mtp_draft`] with empty [`PickedDraft::probabilities`]. Backends that can
    /// compute draft logits should override it.
    fn mtp_draft_with(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, Self::Error> {
        let _ = picker;
        let draft = self.mtp_draft(conversation, first_token, steps)?;
        Ok(PickedDraft {
            hidden: draft.hidden,
            tokens: draft.tokens,
            probabilities: Vec::new(),
        })
    }

    /// Rows per chunk this backend reads prompts in best, if it has a preference. A backend
    /// whose cost per chunk is dominated by reading weights prefers large chunks; one whose
    /// rows hold much memory until they are committed prefers small ones. `None` (the
    /// default): the caller's choice.
    fn prefill_chunk(&self) -> Option<usize> {
        None
    }

    /// Begins reading `request.tokens` into a conversation after its committed end, step by
    /// step ([`Backend::prefill_step`]). Until the prefill is done or aborted the
    /// conversation must not be used otherwise; other conversations may.
    ///
    /// The default implementation prepares chunks of `request.chunk` rows (else
    /// [`Backend::prefill_chunk`], else [`crate::prefill::DEFAULT_PREFILL_CHUNK`]) that
    /// [`Backend::prefill_step`] computes and commits one by one through
    /// [`Backend::forward_picked`] and [`Backend::commit`].
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask, Self::Error> {
        Ok(crate::prefill::prefill_begin_default(self, request))
    }

    /// Runs the next step of a prefill. A step is short (one chunk in the default
    /// implementation; one device submission on backends with a prefill path of their own).
    /// Once it reports [`PrefillStep::done`], the whole prompt is committed. Checkpoints at
    /// the lengths the request names are handed out as soon as they exist.
    ///
    /// The tokens, hidden states and logits are the same as if the prompt were read with
    /// [`Backend::forward`] and [`Backend::commit`].
    fn prefill_step(
        &mut self,
        task: &mut PrefillTask,
    ) -> Result<PrefillStep<Self::Checkpoint>, Self::Error> {
        crate::prefill::prefill_step_default(self, task)
    }

    /// Begins reading several prompts, each into a conversation of its own, in one go: a
    /// backend whose cost per chunk is dominated by reading weights reads them once for all.
    /// The bits are those of reading each alone. `None`: it cannot or would not gain, nothing
    /// has begun and the caller reads one after the other. Then [`Backend::prefill_step_joint`]
    /// until all are done. None of them can be aborted alone: [`Backend::prefill_abort`] of one
    /// ends the reading of all, each at its start.
    ///
    /// # Errors
    /// As [`Backend::prefill_begin`]; nothing has begun then.
    fn prefill_begin_joint(
        &mut self,
        requests: &[PrefillRequest],
    ) -> Result<Option<Vec<PrefillTask>>, Self::Error> {
        let _ = requests;
        Ok(None)
    }

    /// The next step of prompts begun together, with what it did for each, in their order.
    /// Every step takes all of them that are not finished.
    ///
    /// # Errors
    /// As [`Backend::prefill_step`]; all of them are as before they began then.
    fn prefill_step_joint(
        &mut self,
        tasks: &mut [PrefillTask],
    ) -> Result<Vec<PrefillStep<Self::Checkpoint>>, Self::Error> {
        tasks.iter_mut().map(|t| self.prefill_step(t)).collect()
    }

    /// Ends a prefill before it is done (or releases one that is). The conversation keeps the
    /// state of the last checkpoint length of the request the prefill reached (the default
    /// implementation: the end of its last step), or of its start; returns that committed
    /// length. Reading the rest later gives the same state as reading it at once.
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<Position, Self::Error> {
        Ok(self.committed_len(task.conversation()).unwrap_or(0))
    }

    /// Bytes the backend holds for the committed state of a conversation (checkpoints not
    /// included), or `None` if it cannot tell or the conversation does not exist.
    fn state_size(&self, conversation: ConversationId) -> Option<StateSize> {
        let _ = conversation;
        None
    }

    /// How many checkpoints the backend can hold at once over all conversations, or `None`
    /// if it sets no limit. The engine keeps fewer: taking a checkpoint beyond the limit is an
    /// error.
    fn checkpoint_capacity(&self) -> Option<usize> {
        None
    }

    /// How many more tokens could be stored now if the machine gave what it can spare
    /// (`u64::MAX`: the backend sets no limit of its own). Takes nothing.
    fn tokens_left(&self) -> u64 {
        u64::MAX
    }

    /// Makes room for `tokens` more tokens, taking memory if needed. `false`: there is none;
    /// the caller closes an idle conversation and asks again, or ends a request. Never a
    /// fault of the device.
    fn make_room(&mut self, tokens: u64) -> Result<bool, Self::Error> {
        let _ = tokens;
        Ok(true)
    }

    /// Whether a pass may now verify a chain of `rows` rows of one conversation in one go, with
    /// the memory it needs. `false`: the caller keeps to short chains for this pass.
    fn takes_chain(&mut self, rows: usize) -> Result<bool, Self::Error> {
        let _ = rows;
        Ok(true)
    }

    /// Tokens up to which conversations may grow so far, while longer ones still have to be
    /// proven ([`Backend::prove_longer`]). `None`: nothing is left to prove.
    fn proven_len(&self) -> Option<u64> {
        None
    }

    /// Conversations the proof opens: the caller keeps as many places free until it is over.
    fn proof_places(&self) -> usize {
        0
    }

    /// Whether there is work of its own left that only uses the time in which nothing else is
    /// asked for ([`Backend::spare_step`]).
    fn has_spare_work(&self) -> bool {
        false
    }

    /// A short step of that work, about as long as a writing pass. The caller calls it while no
    /// request is there. An error means the device must not go on; work that merely cannot be
    /// done ends without one.
    fn spare_step(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Told when requests come (`false`) and when none is left (`true`): between the two the
    /// work of [`Backend::spare_step`] holds no conversation and no processor.
    fn rest(&mut self, _idle: bool) -> Result<(), Self::Error> {
        Ok(())
    }

    /// One round of the proof. The caller calls it between passes, with no prompt under way;
    /// conversations keep their state. An error means the device must not go on, except one that
    /// begins like those of a prompt without memory: then nothing was proven, and the round is
    /// due again when there is room.
    fn prove_longer(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Upkeep of the conversation memory between passes; `idle`: nothing is being read or
    /// written. `true`: the machine is short of memory and idle conversations should go.
    fn tend_memory(&mut self, idle: bool) -> Result<bool, Self::Error> {
        let _ = idle;
        Ok(false)
    }

    /// So little memory is left to the rest of the machine that the system may soon end
    /// programs: nothing waits for a disk any more, and answers give way too.
    fn memory_urgent(&self) -> bool {
        false
    }

    /// Memory of closed conversations cannot go back to the machine, which needs it, while a
    /// prompt is read.
    fn memory_stuck(&self) -> bool {
        false
    }

    /// Gives memory of closed conversations back to a machine that needs it, at once. Nothing
    /// happens while a prompt is read.
    fn return_memory(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Lets conversations use part of the memory that is kept free for the rest of the machine
    /// (`on`), or not any more. `true`: that changed something. The engine asks for it before
    /// it closes a long conversation that would take many minutes to read again.
    fn dip_into_reserve(&mut self, on: bool) -> bool {
        let _ = on;
        false
    }

    /// Whether conversations hold part of that memory now. The engine then closes what is
    /// cheap to read again until they do not.
    fn below_reserve(&self) -> bool {
        false
    }

    /// Gives memory back that no conversation needs now (work buffers for reading prompts).
    /// `true`: there was some. Asked before a conversation is closed for memory; never while
    /// a prompt is being read.
    fn spare_buffers(&mut self) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// [`Backend::tokens_left`] for a prompt that is still to be read: less by the buffers that
    /// were given back ([`Backend::spare_buffers`]) and are needed for it again.
    fn tokens_left_reading(&self) -> u64 {
        self.tokens_left()
    }

    /// [`Backend::tokens_left_reading`] for a prompt that ends at position `end`: less by what
    /// the buffers for reading grow by for one that long. A prompt of no more tokens than this
    /// can be read to its end, if nobody else takes the memory meanwhile.
    fn tokens_left_to_read(&self, end: u64) -> u64 {
        let _ = end;
        self.tokens_left_reading()
    }

    /// Whether the backend wants [`Backend::tend_memory`] called while nothing runs.
    fn tends_memory(&self) -> bool {
        false
    }

    /// Bytes a checkpoint holds, or `None` if the backend cannot tell.
    fn checkpoint_bytes(&self, checkpoint: &Self::Checkpoint) -> Option<u64> {
        let _ = checkpoint;
        None
    }

    /// Copies a conversation to host memory, up to the last of `points` (checkpoints of it,
    /// ascending). What an image of `known` holds for the same tokens is shared with it instead
    /// of copied, so equal tokens must have left equal bits. The conversation stays as it is.
    /// `None` (the default): the backend cannot.
    fn save_image(
        &mut self,
        conversation: ConversationId,
        points: &[&Self::Checkpoint],
        known: &[&StateImage],
    ) -> Result<Option<StateImage>, Self::Error> {
        let _ = (conversation, points, known);
        Ok(None)
    }

    /// Opens `conversation` with the state of `image` at its point `point`: the bits it was
    /// saved with. `false` (the default): the backend cannot, and nothing is open.
    fn load_image(
        &mut self,
        conversation: ConversationId,
        image: &StateImage,
        point: usize,
    ) -> Result<bool, Self::Error> {
        let _ = (conversation, image, point);
        Ok(false)
    }

    /// Tokens of the pages [`Backend::read_page`] hands out; `None` (the default): the backend
    /// cannot, and the methods below are not called.
    fn page_size(&self) -> Option<usize> {
        None
    }

    /// The rows of whole page `page` of a conversation as raw words. They depend on the tokens
    /// up to the end of the page and on nothing else.
    fn read_page(
        &mut self,
        conversation: ConversationId,
        page: usize,
    ) -> Result<Option<Vec<u32>>, Self::Error> {
        let _ = (conversation, page);
        Ok(None)
    }

    /// The state at `checkpoint` with the rows after the last whole page, as raw words.
    fn read_state(
        &mut self,
        conversation: ConversationId,
        checkpoint: &Self::Checkpoint,
    ) -> Result<Option<Vec<u32>>, Self::Error> {
        let _ = (conversation, checkpoint);
        Ok(None)
    }

    /// Opens a conversation that is about to be filled with what [`Backend::read_page`] and
    /// [`Backend::read_state`] gave for `tokens`. `false`: no room, nothing is open.
    fn fill_begin(
        &mut self,
        conversation: ConversationId,
        tokens: &[TokenId],
    ) -> Result<bool, Self::Error> {
        let _ = (conversation, tokens);
        Ok(false)
    }

    /// Whole page `page` of a conversation that is being filled. Other conversations may be
    /// read and written in between.
    fn fill_page(
        &mut self,
        conversation: ConversationId,
        page: usize,
        words: &[u32],
    ) -> Result<(), Self::Error> {
        let _ = (conversation, page, words);
        Ok(())
    }

    /// The state, after all pages: the conversation is what it was. Until then it can only be
    /// closed.
    fn fill_end(&mut self, conversation: ConversationId, words: &[u32]) -> Result<(), Self::Error> {
        let _ = (conversation, words);
        Ok(())
    }

    /// Creates conversation `to` as a copy of conversation `from`: at the position of
    /// `checkpoint` (taken from `from`), or at its committed end with `None`. `from` does not
    /// change. Used to share a common prefix (a system prompt) between conversations instead
    /// of taking one conversation away from another. Fails if `to` exists.
    ///
    /// The default implementation copies through [`Backend::export_state`] and
    /// [`Backend::import_state`] and then applies `checkpoint` to the copy with
    /// [`Backend::rollback`]. A backend whose checkpoints cannot be applied to an exact copy
    /// of their conversation, or that can share storage, should override it.
    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        checkpoint: Option<&Self::Checkpoint>,
    ) -> Result<(), Self::Error> {
        if self.committed_len(to).is_some() {
            // Let the backend report its own "exists" error.
            return self.open(to);
        }
        let state = self.export_state(from)?;
        self.import_state(to, state)?;
        if let Some(checkpoint) = checkpoint
            && let Err(error) = self.rollback(to, checkpoint)
        {
            let _ = self.close(to);
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_output_keeps_optional_parts_per_row() {
        let mut out = PassOutput::new(2, 3);
        out.push_row(&[1.0, 2.0], None, None);
        out.push_row(&[3.0, 4.0], Some(&[0.1, 0.2, 0.3]), Some(&[7.0, 8.0]));
        out.push_row(&[5.0, 6.0], Some(&[0.4, 0.5, 0.6]), None);
        assert_eq!(out.rows(), 3);
        assert_eq!(out.hidden(1), [3.0, 4.0]);
        assert_eq!(out.logits(0), None);
        assert_eq!(out.logits(1), Some(&[0.1, 0.2, 0.3][..]));
        assert_eq!(out.logits(2), Some(&[0.4, 0.5, 0.6][..]));
        assert_eq!(out.logits(3), None);
        assert_eq!(out.mtp_hidden(1), Some(&[7.0, 8.0][..]));
        assert_eq!(out.mtp_hidden(2), None);
    }
}
