//! [`moe_core::Backend`] on host memory.

use std::collections::HashMap;

use moe_core::backend::{
    DraftAsk, DraftPick, DraftPicker, MtpDraft, PickSpec, PickedDraft, PickedPass, pick_from_logits,
};
use moe_core::desc::SublayerKind;
use moe_core::row::{validate_commit, validate_rows};
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PICTURE_TOKENS, PassOptions, PassOutput,
    PictureShape, Pictures, Position, Row, RowError, RowRequest, StateCheckpoint, StateSize,
    TokenId,
};

use crate::error::{Error, Result};
use crate::forward::{
    ActivationStats, AttnRow, RowState, RowStats, RowsView, Sink, Trace, forward_row, mtp_step,
};
use crate::model::RefModel;

/// The rows of the most recent pass, kept until they are committed or dropped.
struct Pending {
    rows: Vec<Row>,
    tokens: Vec<TokenId>,
    states: Vec<RowState>,
}

/// The scalar reference backend.
///
/// Every row is computed on its own, in row order, from the committed state of its
/// conversation and the rows on its path of parents. A row keeps a private copy of the GDP
/// states after it, so rows never influence each other and discarding a row needs no undo.
pub struct RefBackend {
    model: RefModel,
    conversations: HashMap<ConversationId, ConversationState>,
    pending: Option<Pending>,
    trace: Option<Trace>,
    stats: ActivationStats,
    row_stats: Option<Vec<RowStats>>,
    max_pending_bytes: u64,
    /// The picture computed last, until it is taken.
    encoded: Option<Vec<f32>>,
    drafts_together: usize,
}

/// Default of [`RefBackend::set_max_pending_bytes`]: 4 GiB.
pub const DEFAULT_MAX_PENDING_BYTES: u64 = 4 << 30;

impl RefBackend {
    /// A backend without conversations.
    pub fn new(model: RefModel) -> Self {
        RefBackend {
            model,
            conversations: HashMap::new(),
            pending: None,
            trace: None,
            stats: ActivationStats::default(),
            row_stats: None,
            max_pending_bytes: DEFAULT_MAX_PENDING_BYTES,
            encoded: None,
            drafts_together: 1,
        }
    }

    /// Bytes one uncommitted row holds until its pass is committed or dropped: a private copy
    /// of every GDP state and convolution window, its attention rows, its hidden state, and
    /// its logits if it asks for them. About 32 MB on Mistral 5 Nano, plus 1 MiB of logits.
    pub fn pending_row_bytes(&self, logits: bool) -> u64 {
        let desc = self.model.desc();
        let gdp = desc.gdp.state_len() + desc.gdp.window_len();
        let attn = 2 * desc.attn.head_dim + desc.attn.indexer_dim;
        let mtp = desc.mtp.as_ref().map_or(0, |mtp| {
            2 * mtp.attn.head_dim + mtp.attn.indexer_dim + desc.dim
        });
        let values = gdp * desc.count(SublayerKind::Gdp)
            + attn * desc.count(SublayerKind::Attention)
            + mtp
            + desc.dim
            + if logits { desc.vocab } else { 0 };
        values as u64 * 4
    }

    /// Upper bound for the memory the rows of one pass may hold ([`RefBackend::pending_row_bytes`]
    /// summed over its rows). A pass above it is refused with [`Error::Limit`] before anything
    /// is computed; the caller splits it and commits in between.
    pub fn set_max_pending_bytes(&mut self, bytes: u64) {
        self.max_pending_bytes = bytes;
    }

    /// The bound set by [`RefBackend::set_max_pending_bytes`].
    pub fn max_pending_bytes(&self) -> u64 {
        self.max_pending_bytes
    }

    /// Starts recording, for every row computed by [`Backend::forward`] from now on, which
    /// experts it chose and which inner activations were exactly zero (dropping what was
    /// recorded before), or stops recording. Rows of [`Backend::mtp_draft`] are not recorded.
    pub fn set_row_stats(&mut self, on: bool) {
        self.row_stats = on.then(Vec::new);
    }

    /// Takes the recorded rows, in the order they were computed; recording continues.
    pub fn take_row_stats(&mut self) -> Vec<RowStats> {
        match &mut self.row_stats {
            Some(rows) => std::mem::take(rows),
            None => Vec::new(),
        }
    }

    /// The model.
    pub fn model(&self) -> &RefModel {
        &self.model
    }

    /// Sets how the matrix products of the rows computed from now on round their inputs
    /// ([`crate::math::ProductRounding`]): every product of the layers and of the MTP block,
    /// not the router and not the output head. [`crate::math::ProductRounding::F32`] is the
    /// definition of the model; the others recompute a prefill with FP16 matrix instructions.
    pub fn set_product_rounding(&mut self, rounding: crate::math::ProductRounding) {
        let par = self.model.par().with_rounding(rounding);
        self.model.set_par(par);
    }

    /// Starts recording intermediate values of every row computed from now on (dropping what
    /// was recorded before), or stops recording.
    pub fn set_trace(&mut self, on: bool) {
        self.trace = on.then(Trace::default);
    }

    /// Takes the recorded intermediate values; recording continues with an empty trace.
    pub fn take_trace(&mut self) -> Trace {
        match &mut self.trace {
            Some(trace) => std::mem::take(trace),
            None => Trace::default(),
        }
    }

    /// Zero counts of the feed-forward activations of every row computed so far.
    pub fn activation_stats(&self) -> &ActivationStats {
        &self.stats
    }

    /// Forgets the zero counts.
    pub fn reset_activation_stats(&mut self) {
        self.stats = ActivationStats::default();
    }

    fn state(&self, conversation: ConversationId) -> Result<&ConversationState> {
        self.conversations
            .get(&conversation)
            .ok_or(Error::UnknownConversation(conversation))
    }

    /// One pass; with `specs`, also draws the tokens of the rows that have one.
    fn pass(
        &mut self,
        requests: &[RowRequest],
        specs: Option<&[Option<PickSpec<'_>>]>,
        options: &PassOptions,
    ) -> Result<PickedPass> {
        self.pending = None;
        let rows: Vec<Row> = requests.iter().map(|r| r.row).collect();
        validate_rows(&rows, |c| self.committed_len(c))?;

        let needed: u64 = requests
            .iter()
            .map(|request| self.pending_row_bytes(request.logits))
            .sum();
        if needed > self.max_pending_bytes {
            return Err(Error::Limit(format!(
                "a pass of {} rows holds {needed} bytes until it is committed, the limit is {} \
                 bytes; split the pass",
                requests.len(),
                self.max_pending_bytes
            )));
        }

        let RefBackend {
            model,
            conversations,
            trace,
            stats,
            row_stats,
            ..
        } = self;
        let desc = model.desc();
        let mut output = PassOutput::new(desc.dim, desc.vocab);
        let mut states: Vec<RowState> = Vec::with_capacity(requests.len());
        let mut picks = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            let committed = conversations
                .get(&request.row.conversation)
                .ok_or(Error::UnknownConversation(request.row.conversation))?;
            // The path of parents, oldest first.
            let mut chain: Vec<&RowState> = Vec::new();
            let mut parent = request.row.parent;
            while let Some(index) = parent {
                chain.push(&states[index as usize]);
                parent = rows[index as usize].parent;
            }
            chain.reverse();

            let mut row_record = RowStats::default();
            let mut sink = Sink {
                trace: trace.as_mut(),
                stats: &mut *stats,
                row: row_stats.as_ref().map(|_| &mut row_record),
            };
            let gdp_before = chain.last().map_or(&committed.gdp, |parent| &parent.gdp);
            let mut state = forward_row(
                model,
                request.token,
                gdp_before,
                |slot| RowsView {
                    committed: &committed.attn[slot],
                    pending: chain.iter().map(|row| &row.attn[slot]).collect(),
                },
                &mut sink,
            )?;

            let mut mtp_hidden = None;
            if options.mtp_context && request.row.position > 0 {
                let Some(committed_mtp) = &committed.mtp else {
                    return Err(Error::Mtp("the model has no MTP block".into()));
                };
                if !mtp_context_complete(committed) {
                    return Err(Error::Mtp(
                        "the conversation was not computed with MTP context from its start".into(),
                    ));
                }
                let pending: Option<Vec<_>> = chain
                    .iter()
                    .enumerate()
                    // The first row of a chain that starts at position 0 has no MTP row.
                    .filter(|(i, _)| *i > 0 || !committed.is_empty())
                    .map(|(_, row)| row.mtp.as_ref())
                    .collect();
                let Some(pending) = pending else {
                    return Err(Error::Mtp("a parent row has no MTP row".into()));
                };
                let previous = chain
                    .last()
                    .map_or(&committed.last_hidden, |parent| &parent.hidden);
                let view = RowsView {
                    committed: committed_mtp,
                    pending,
                };
                let (h_out, row) =
                    mtp_step(model, request.token, previous, &view, &mut sink, false)?;
                state.mtp = Some(row);
                mtp_hidden = Some(h_out);
            }

            let spec = specs.and_then(|specs| specs[index].as_ref());
            // A drawn row needs its logits here, but they are handed out only if asked for.
            let logits = (request.logits || spec.is_some()).then(|| model.logits(&state.hidden));
            picks.push(spec.map(|spec| match &logits {
                Some(logits) => pick_from_logits(logits, spec),
                None => Err(moe_sample::Error::InvalidVocabulary(0)),
            }));
            output.push_row(
                &state.hidden,
                logits.as_deref().filter(|_| request.logits),
                mtp_hidden.as_deref(),
            );
            states.push(state);
            if let Some(rows) = row_stats {
                rows.push(row_record);
            }
        }
        self.pending = Some(Pending {
            rows,
            tokens: requests.iter().map(|r| r.token).collect(),
            states,
        });
        Ok(PickedPass { output, picks })
    }

    /// The draft logits of one MTP step after the committed end of a conversation for a pair
    /// the caller chooses: `token` with `hidden` (`None`: the hidden state of the last committed
    /// position, as a draft pairs them), and with `swap_inputs` the hidden state placed before
    /// the embedding. Keeps nothing. A probe of the pairing of the draft block: the model's own
    /// pairing is the one of [`Backend::mtp_draft`].
    pub fn mtp_probe(
        &mut self,
        conversation: ConversationId,
        token: TokenId,
        hidden: Option<&[f32]>,
        swap_inputs: bool,
    ) -> Result<Vec<f32>> {
        let RefBackend {
            model,
            conversations,
            stats,
            ..
        } = self;
        let state = conversations
            .get(&conversation)
            .ok_or(Error::UnknownConversation(conversation))?;
        let Some(committed) = &state.mtp else {
            return Err(Error::Mtp("the model has no MTP block".into()));
        };
        if state.is_empty() || !mtp_context_complete(state) {
            return Err(Error::Mtp(
                "a probe needs a conversation computed with MTP context from its start".into(),
            ));
        }
        let h = hidden.unwrap_or(&state.last_hidden);
        if h.len() != model.desc().dim {
            return Err(Error::Mtp(format!("a hidden state of {} values", h.len())));
        }
        let mut sink = Sink {
            trace: None,
            stats,
            row: None,
        };
        let view = RowsView {
            committed,
            pending: Vec::new(),
        };
        let (h_out, _) = mtp_step(model, token, h, &view, &mut sink, swap_inputs)?;
        Ok(model.logits(&h_out))
    }

    /// The draft loop behind [`Backend::mtp_draft`] and [`Backend::mtp_draft_with`]: every
    /// step computes the draft logits and lets `choose` pick the token of the next position.
    fn draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        mut choose: impl FnMut(Position, &[f32]) -> Option<DraftPick>,
    ) -> Result<PickedDraft> {
        let RefBackend {
            model,
            conversations,
            stats,
            ..
        } = self;
        let state = conversations
            .get(&conversation)
            .ok_or(Error::UnknownConversation(conversation))?;
        let Some(committed) = &state.mtp else {
            return Err(Error::Mtp("the model has no MTP block".into()));
        };
        if state.is_empty() || !mtp_context_complete(state) {
            return Err(Error::Mtp(
                "a draft needs a conversation computed with MTP context from its start".into(),
            ));
        }
        let mut sink = Sink {
            trace: None,
            stats,
            row: None,
        };
        let mut draft = PickedDraft::default();
        let mut rows = Vec::with_capacity(steps);
        let mut token = first_token;
        let mut hidden = state.last_hidden.clone();
        // `first_token` sits at the committed length; step k picks the token after it.
        for position in (state.len() + 1..).take(steps) {
            let view = RowsView {
                committed,
                pending: rows.iter().collect(),
            };
            let (h_out, row) = mtp_step(model, token, &hidden, &view, &mut sink, false)?;
            let Some(pick) = choose(position, &model.logits(&h_out)) else {
                break;
            };
            if pick.token as usize >= model.desc().vocab {
                return Err(Error::Mtp(format!(
                    "the draft picker chose token {} outside the vocabulary",
                    pick.token
                )));
            }
            token = pick.token;
            draft.hidden.extend_from_slice(&h_out);
            draft.tokens.push(token);
            draft.probabilities.push(pick.probability);
            rows.push(row);
            hidden = h_out;
        }
        Ok(draft)
    }

    /// Lets callers ask for the drafts of up to `n` conversations at once
    /// ([`Backend::drafts_together`]); 1, as after [`RefBackend::new`]: one after the other.
    pub fn set_drafts_together(&mut self, n: usize) {
        self.drafts_together = n.max(1);
    }

    /// The draft loop for several conversations: every step computes the rows of all, then draws
    /// for all. Each row reads the keys of its own conversation only.
    fn draft_group(
        &mut self,
        asks: &[DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>> {
        struct Lane {
            ask: DraftAsk,
            token: TokenId,
            hidden: Vec<f32>,
            rows: Vec<AttnRow>,
            draft: PickedDraft,
            ended: bool,
        }
        let RefBackend {
            model,
            conversations,
            stats,
            ..
        } = self;
        let mut lanes: Vec<Lane> = Vec::with_capacity(asks.len());
        for &ask in asks {
            if lanes.iter().any(|l| l.ask.conversation == ask.conversation) {
                return Err(Error::Mtp("a group has one draft per conversation".into()));
            }
            let state = conversations
                .get(&ask.conversation)
                .ok_or(Error::UnknownConversation(ask.conversation))?;
            if state.mtp.is_none() || state.is_empty() || !mtp_context_complete(state) {
                return Err(Error::Mtp(
                    "a draft needs a conversation computed with MTP context from its start".into(),
                ));
            }
            lanes.push(Lane {
                ask,
                token: ask.first_token,
                hidden: state.last_hidden.clone(),
                rows: Vec::with_capacity(ask.steps),
                draft: PickedDraft::default(),
                ended: ask.steps == 0,
            });
        }
        let mut sink = Sink {
            trace: None,
            stats,
            row: None,
        };
        while lanes.iter().any(|l| !l.ended) {
            // One step: a row for every conversation still drafting, ...
            let mut step = Vec::with_capacity(lanes.len());
            for (i, lane) in lanes.iter().enumerate().filter(|(_, l)| !l.ended) {
                let state = &conversations[&lane.ask.conversation];
                let committed = state
                    .mtp
                    .as_ref()
                    .ok_or_else(|| Error::Mtp("the model has no MTP block".into()))?;
                let view = RowsView {
                    committed,
                    pending: lane.rows.iter().collect(),
                };
                let (h, row) = mtp_step(model, lane.token, &lane.hidden, &view, &mut sink, false)?;
                step.push((i, state.len(), h, row));
            }
            // ... then the draws.
            for (i, len, h, row) in step {
                let lane = &mut lanes[i];
                let position = len + 1 + lane.draft.tokens.len() as u64;
                let logits = model.logits(&h);
                let Some(pick) = picker.pick(lane.ask.conversation, position, &logits) else {
                    lane.ended = true;
                    continue;
                };
                if pick.token as usize >= model.desc().vocab {
                    return Err(Error::Mtp(format!(
                        "the draft picker chose token {} outside the vocabulary",
                        pick.token
                    )));
                }
                lane.token = pick.token;
                lane.draft.hidden.extend_from_slice(&h);
                lane.draft.tokens.push(pick.token);
                lane.draft.probabilities.push(pick.probability);
                lane.rows.push(row);
                lane.hidden = h;
                lane.ended = lane.draft.tokens.len() == lane.ask.steps;
            }
        }
        Ok(lanes.into_iter().map(|l| l.draft).collect())
    }
}

/// MTP context rows exist for every committed position but the first.
fn mtp_context_complete(state: &ConversationState) -> bool {
    state.mtp_len() as u64 == state.len().saturating_sub(1)
}

impl Pictures<Error> for RefBackend {
    fn shape(&self) -> PictureShape {
        let v = self.model.checkpoint().params().vision_encoder.as_ref();
        PictureShape {
            patch: v.map_or(0, |v| v.patch_size as u32),
            merge: v.map_or(0, |v| v.spatial_merge_size as u32),
            max_side: v.map_or(0, |v| v.max_image_size as u32),
        }
    }

    /// The reference computes the whole picture here.
    fn begin_picture(&mut self, pixels: &[f32], width: usize, height: usize) -> Result<()> {
        self.encoded = None;
        let tower = crate::VisionTower::new(self.model.checkpoint())?;
        self.encoded = Some(tower.encode(pixels, width, height)?);
        Ok(())
    }

    fn picture_step(&mut self) -> Result<Option<Vec<f32>>> {
        let none = || Error::Limit("no picture was begun".to_owned());
        self.encoded.take().map(Some).ok_or_else(none)
    }

    fn hold_picture(&mut self, first: TokenId, vectors: Vec<f32>) -> Result<()> {
        let d = self.model.desc().dim;
        let end = u32::try_from(vectors.len() / d)
            .ok()
            .filter(|_| !vectors.is_empty() && vectors.len().is_multiple_of(d))
            .and_then(|n| first.checked_add(n))
            .filter(|_| first >= PICTURE_TOKENS)
            .ok_or_else(|| {
                Error::Limit(format!(
                    "a picture of {} values from {first}",
                    vectors.len()
                ))
            })?;
        let before = self.model.pictures.range(..end).next_back();
        if before.is_some_and(|(at, rows)| at + (rows.len() / d) as u32 > first) {
            return Err(Error::Limit(format!(
                "picture numbers from {first} are in use"
            )));
        }
        self.model.pictures.insert(first, vectors);
        Ok(())
    }

    fn release_picture(&mut self, first: TokenId) {
        self.model.pictures.remove(&first);
    }
}

impl Backend for RefBackend {
    type Error = Error;
    type Checkpoint = StateCheckpoint;

    fn pictures(&mut self) -> Option<&mut dyn Pictures<Error>> {
        self.model
            .checkpoint()
            .params()
            .vision_encoder
            .is_some()
            .then_some(self as &mut dyn Pictures<Error>)
    }

    fn desc(&self) -> &ModelDesc {
        self.model.desc()
    }

    fn open(&mut self, conversation: ConversationId) -> Result<()> {
        if self.conversations.contains_key(&conversation) {
            return Err(Error::ConversationExists(conversation));
        }
        let state = ConversationState::new(self.model.desc());
        self.conversations.insert(conversation, state);
        Ok(())
    }

    fn close(&mut self, conversation: ConversationId) -> Result<()> {
        self.pending = None;
        self.conversations
            .remove(&conversation)
            .map(|_| ())
            .ok_or(Error::UnknownConversation(conversation))
    }

    fn committed_len(&self, conversation: ConversationId) -> Option<Position> {
        self.conversations.get(&conversation).map(|s| s.len())
    }

    fn forward(&mut self, requests: &[RowRequest], options: &PassOptions) -> Result<PassOutput> {
        Ok(self.pass(requests, None, options)?.output)
    }

    fn forward_picked(
        &mut self,
        requests: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass> {
        assert_eq!(
            requests.len(),
            specs.len(),
            "one draw specification per row"
        );
        self.pass(requests, Some(specs), options)
    }

    fn commit(&mut self, selected: &[u32]) -> Result<()> {
        let pending = self.pending.take().ok_or(RowError::NoPendingPass)?;
        validate_commit(&pending.rows, selected)?;
        for (order, &index) in selected.iter().enumerate() {
            let index = index as usize;
            let row = &pending.rows[index];
            let computed = &pending.states[index];
            let state = self
                .conversations
                .get_mut(&row.conversation)
                .ok_or(Error::UnknownConversation(row.conversation))?;
            state.tokens.push(pending.tokens[index]);
            // The GDP state is overwritten by every row; only the last committed row of a
            // conversation needs to be copied.
            let last_of_conversation = !selected[order + 1..]
                .iter()
                .any(|&later| pending.rows[later as usize].conversation == row.conversation);
            if last_of_conversation {
                state.gdp.clone_from(&computed.gdp);
            }
            for (rows, new) in state.attn.iter_mut().zip(&computed.attn) {
                rows.push(&new.k, &new.v, &new.ki);
            }
            if let (Some(rows), Some(new)) = (&mut state.mtp, &computed.mtp) {
                rows.push(&new.k, &new.v, &new.ki);
            }
            state.last_hidden.clone_from(&computed.hidden);
        }
        Ok(())
    }

    fn checkpoint(&mut self, conversation: ConversationId) -> Result<StateCheckpoint> {
        Ok(self.state(conversation)?.checkpoint())
    }

    fn rollback(
        &mut self,
        conversation: ConversationId,
        checkpoint: &StateCheckpoint,
    ) -> Result<()> {
        self.pending = None;
        let state = self
            .conversations
            .get_mut(&conversation)
            .ok_or(Error::UnknownConversation(conversation))?;
        Ok(state.rollback(checkpoint)?)
    }

    fn export_state(&self, conversation: ConversationId) -> Result<ConversationState> {
        Ok(self.state(conversation)?.clone())
    }

    fn import_state(
        &mut self,
        conversation: ConversationId,
        state: ConversationState,
    ) -> Result<()> {
        state.check(self.model.desc())?;
        self.pending = None;
        self.conversations.insert(conversation, state);
        Ok(())
    }

    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft> {
        let draft = self.draft(conversation, first_token, steps, |_, logits| {
            Some(DraftPick {
                token: argmax(logits),
                probability: f32::NAN,
            })
        })?;
        Ok(MtpDraft {
            hidden: draft.hidden,
            tokens: draft.tokens,
        })
    }

    fn drafts_together(&self) -> usize {
        self.drafts_together
    }

    fn mtp_draft_group(
        &mut self,
        asks: &[DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>> {
        self.draft_group(asks, picker)
    }

    fn mtp_draft_with(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft> {
        self.draft(conversation, first_token, steps, |position, logits| {
            picker.pick(conversation, position, logits)
        })
    }

    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        checkpoint: Option<&StateCheckpoint>,
    ) -> Result<()> {
        if self.conversations.contains_key(&to) {
            return Err(Error::ConversationExists(to));
        }
        let mut state = self.state(from)?.clone();
        if let Some(checkpoint) = checkpoint {
            state.rollback(checkpoint)?;
        }
        self.conversations.insert(to, state);
        Ok(())
    }

    /// Small chunks: every row of a pass holds a private copy of the GDP state until it is
    /// committed ([`RefBackend::pending_row_bytes`]), and a chunk reads no weights more
    /// cheaply than single rows.
    fn prefill_chunk(&self) -> Option<usize> {
        Some(moe_core::DEFAULT_PREFILL_CHUNK)
    }

    fn state_size(&self, conversation: ConversationId) -> Option<StateSize> {
        // A fork is a full copy: nothing is shared.
        self.conversations.get(&conversation).map(|s| StateSize {
            exclusive: s.bytes(),
            shared: 0,
        })
    }

    fn checkpoint_bytes(&self, checkpoint: &StateCheckpoint) -> Option<u64> {
        Some(checkpoint.bytes())
    }
}

/// Index of the largest value; the lowest index wins a tie.
fn argmax(values: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as TokenId
}
