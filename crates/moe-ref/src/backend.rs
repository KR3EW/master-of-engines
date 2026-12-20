//! [`moe_core::Backend`] on host memory.

use std::collections::HashMap;

use moe_core::backend::MtpDraft;
use moe_core::desc::SublayerKind;
use moe_core::row::{validate_commit, validate_rows};
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PassOptions, PassOutput, Position, Row,
    RowError, RowRequest, StateCheckpoint, TokenId,
};

use crate::error::{Error, Result};
use crate::forward::{
    ActivationStats, RowState, RowStats, RowsView, Sink, Trace, forward_row, mtp_step,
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
}

/// MTP context rows exist for every committed position but the first.
fn mtp_context_complete(state: &ConversationState) -> bool {
    state.mtp_len() as u64 == state.len().saturating_sub(1)
}

impl Backend for RefBackend {
    type Error = Error;
    type Checkpoint = StateCheckpoint;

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
        for request in requests {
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
                let (h_out, row) = mtp_step(model, request.token, previous, &view, &mut sink)?;
                state.mtp = Some(row);
                mtp_hidden = Some(h_out);
            }

            let logits = request.logits.then(|| model.logits(&state.hidden));
            output.push_row(&state.hidden, logits.as_deref(), mtp_hidden.as_deref());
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
        Ok(output)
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
        let mut draft = MtpDraft::default();
        let mut rows = Vec::with_capacity(steps);
        let mut token = first_token;
        let mut hidden = state.last_hidden.clone();
        for _ in 0..steps {
            let view = RowsView {
                committed,
                pending: rows.iter().collect(),
            };
            let (h_out, row) = mtp_step(model, token, &hidden, &view, &mut sink)?;
            token = argmax(&model.logits(&h_out));
            draft.hidden.extend_from_slice(&h_out);
            draft.tokens.push(token);
            rows.push(row);
            hidden = h_out;
        }
        Ok(draft)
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
