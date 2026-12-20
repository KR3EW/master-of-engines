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
//! committed) uses [`Backend::checkpoint`] and [`Backend::rollback`]. Moving a conversation
//! between backends or forking it uses [`Backend::export_state`] and
//! [`Backend::import_state`] with the backend-neutral [`ConversationState`].
//!
//! Nothing here says where the numbers live (host memory, a GPU), in which order rows are
//! computed or how wide a kernel is. The only promise about numbers is the definition of
//! "correct" in section 10 of the model document.

use crate::desc::ModelDesc;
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
    /// Also feed the MTP block its context rows (section 8 of the model document): for every
    /// row at a position `p ≥ 1` the pair (embedding of the row's token, final hidden state of
    /// position `p − 1`). The MTP rows are committed together with the row.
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

/// A backend: weights plus the state of its conversations.
pub trait Backend {
    /// Error type of the backend.
    type Error: std::error::Error;
    /// What [`Backend::checkpoint`] hands out. Lives wherever the backend keeps state.
    type Checkpoint;

    /// The model this backend computes.
    fn desc(&self) -> &ModelDesc;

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

    /// Runs `steps` draft steps of the MTP block after the committed end of a conversation
    /// (section 8 of the model document). The first step pairs `first_token` (the token just
    /// chosen from the logits of the last committed position) with the hidden state of that
    /// position; every further step pairs the greedy token of the previous step with its
    /// output. Does not change committed state.
    ///
    /// Provisional: the pairing is an open point of the specification (O9). Requires that the
    /// conversation was computed with [`PassOptions::mtp_context`] throughout.
    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, Self::Error>;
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
