//! What a conversation carries between passes.
//!
//! | Item | Per | Growth |
//! |---|---|---|
//! | GDP matrix state `Z` and convolution window | GDP layer | fixed size |
//! | attention rows `K`, `V`, indexer key `Ki` | attention layer | one row per token |
//! | MTP rows `K`, `V`, `Ki` | MTP block | one row per pair fed to it |
//! | token IDs | conversation | one per token |
//! | final hidden state of the last token | conversation | fixed size |
//!
//! The last item is only needed for drafting: the MTP block pairs the *next* token with the
//! hidden state of the *previous* position, which may have been computed in an earlier pass.
//!
//! # Copying and going back
//!
//! The attention rows only ever grow at the end, the GDP state is overwritten by every token
//! and cannot be recomputed. Hence:
//!
//! - [`ConversationState::checkpoint`] copies the fixed-size part (GDP, last hidden state) and
//!   remembers the lengths. Its cost does not depend on the length of the conversation.
//! - [`ConversationState::rollback`] restores that part and truncates the growing parts. It
//!   allocates nothing.
//! - `Clone` copies everything (a fork that then diverges); its cost grows with the length.

use crate::desc::{AttnDesc, ModelDesc, SublayerKind};
use crate::error::{Error, Result};
use crate::row::{Position, TokenId};

/// State of one GDP layer.
#[derive(Clone, Debug, PartialEq)]
pub struct GdpLayerState {
    /// Matrix state `Z`, `[H, Dv, Dk]` in C order.
    pub z: Vec<f32>,
    /// The last `K−1` raw projection rows `[q0 | k0 | v0]`, oldest first, `[K−1, C]`.
    pub window: Vec<f32>,
}

/// The rows of one attention layer: key, value and indexer key of every token seen so far.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnRows {
    head_dim: usize,
    indexer_dim: usize,
    /// Keys, `[rows, Da]`.
    pub k: Vec<f32>,
    /// Values, `[rows, Da]`.
    pub v: Vec<f32>,
    /// Indexer keys, `[rows, Di]`.
    pub ki: Vec<f32>,
}

impl AttnRows {
    /// An empty set of rows for an attention of the given sizes.
    pub fn new(desc: &AttnDesc) -> Self {
        AttnRows {
            head_dim: desc.head_dim,
            indexer_dim: desc.indexer_dim,
            k: Vec::new(),
            v: Vec::new(),
            ki: Vec::new(),
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.k.len() / self.head_dim
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    /// Appends the row of one token.
    ///
    /// # Panics
    /// If a slice does not have the width of this layer.
    pub fn push(&mut self, k: &[f32], v: &[f32], ki: &[f32]) {
        assert_eq!(k.len(), self.head_dim);
        assert_eq!(v.len(), self.head_dim);
        assert_eq!(ki.len(), self.indexer_dim);
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        self.ki.extend_from_slice(ki);
    }

    /// Drops every row from `rows` on.
    pub fn truncate(&mut self, rows: usize) {
        self.k.truncate(rows * self.head_dim);
        self.v.truncate(rows * self.head_dim);
        self.ki.truncate(rows * self.indexer_dim);
    }

    /// Key of row `s`.
    pub fn key(&self, s: usize) -> &[f32] {
        &self.k[s * self.head_dim..(s + 1) * self.head_dim]
    }

    /// Value of row `s`.
    pub fn value(&self, s: usize) -> &[f32] {
        &self.v[s * self.head_dim..(s + 1) * self.head_dim]
    }

    /// Indexer key of row `s`.
    pub fn indexer_key(&self, s: usize) -> &[f32] {
        &self.ki[s * self.indexer_dim..(s + 1) * self.indexer_dim]
    }
}

/// The complete state of one conversation, in host memory and backend-neutral layout.
#[derive(Clone, Debug, PartialEq)]
pub struct ConversationState {
    /// The committed tokens.
    pub tokens: Vec<TokenId>,
    /// One entry per GDP layer, in pattern order.
    pub gdp: Vec<GdpLayerState>,
    /// One entry per attention layer, in pattern order.
    pub attn: Vec<AttnRows>,
    /// Rows of the MTP block (`None` if the model has no MTP block). Empty unless passes ran
    /// with MTP context enabled.
    pub mtp: Option<AttnRows>,
    /// Final hidden state `h` of the last committed token (`d` values), empty before the first
    /// token.
    pub last_hidden: Vec<f32>,
}

/// The part of a [`ConversationState`] that is needed to return to an earlier position.
#[derive(Clone, Debug, PartialEq)]
pub struct StateCheckpoint {
    len: usize,
    mtp_len: usize,
    gdp: Vec<GdpLayerState>,
    last_hidden: Vec<f32>,
}

impl StateCheckpoint {
    /// The number of committed tokens at the time of the checkpoint.
    pub fn len(&self) -> Position {
        self.len as Position
    }

    /// Whether the checkpoint was taken before the first token.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of the values it holds (GDP states, convolution windows, last hidden state).
    pub fn bytes(&self) -> u64 {
        let values: usize = self
            .gdp
            .iter()
            .map(|g| g.z.len() + g.window.len())
            .sum::<usize>()
            + self.last_hidden.len();
        values as u64 * 4
    }
}

impl ConversationState {
    /// Bytes of the values and tokens it holds (capacity not counted).
    pub fn bytes(&self) -> u64 {
        let rows = |r: &AttnRows| r.k.len() + r.v.len() + r.ki.len();
        let values: usize = self
            .gdp
            .iter()
            .map(|g| g.z.len() + g.window.len())
            .sum::<usize>()
            + self.attn.iter().map(rows).sum::<usize>()
            + self.mtp.as_ref().map_or(0, rows)
            + self.last_hidden.len()
            + self.tokens.len();
        values as u64 * 4
    }

    /// The state before the first token: zero GDP states, no rows.
    pub fn new(desc: &ModelDesc) -> Self {
        let gdp = GdpLayerState {
            z: vec![0.0; desc.gdp.state_len()],
            window: vec![0.0; desc.gdp.window_len()],
        };
        ConversationState {
            tokens: Vec::new(),
            gdp: vec![gdp; desc.count(SublayerKind::Gdp)],
            attn: vec![AttnRows::new(&desc.attn); desc.count(SublayerKind::Attention)],
            mtp: desc.mtp.as_ref().map(|mtp| AttnRows::new(&mtp.attn)),
            last_hidden: Vec::new(),
        }
    }

    /// Number of committed tokens.
    pub fn len(&self) -> Position {
        self.tokens.len() as Position
    }

    /// Whether no token has been committed.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of rows the MTP block has been fed.
    pub fn mtp_len(&self) -> usize {
        self.mtp.as_ref().map_or(0, AttnRows::len)
    }

    /// Checks that the state has the layout `desc` implies.
    pub fn check(&self, desc: &ModelDesc) -> Result<()> {
        let fresh = ConversationState::new(desc);
        if fresh.gdp.len() != self.gdp.len()
            || fresh.attn.len() != self.attn.len()
            || fresh.mtp.is_some() != self.mtp.is_some()
        {
            return Err(Error::State("layer counts differ from the model".into()));
        }
        for (a, b) in fresh.gdp.iter().zip(&self.gdp) {
            if a.z.len() != b.z.len() || a.window.len() != b.window.len() {
                return Err(Error::State("GDP state sizes differ from the model".into()));
            }
        }
        let rows_fit = |model: &AttnRows, mine: &AttnRows, rows: Option<usize>| {
            (model.head_dim, model.indexer_dim) == (mine.head_dim, mine.indexer_dim)
                && mine.k.len().is_multiple_of(mine.head_dim)
                && rows.is_none_or(|rows| mine.len() == rows)
                && mine.v.len() == mine.k.len()
                && mine.ki.len() == mine.len() * mine.indexer_dim
        };
        for (a, b) in fresh.attn.iter().zip(&self.attn) {
            if !rows_fit(a, b, Some(self.tokens.len())) {
                return Err(Error::State(
                    "attention rows do not fit the model or the token count".into(),
                ));
            }
        }
        if let (Some(a), Some(b)) = (&fresh.mtp, &self.mtp)
            && !rows_fit(a, b, None)
        {
            return Err(Error::State("MTP rows do not fit the model".into()));
        }
        if !(self.last_hidden.is_empty() || self.last_hidden.len() == desc.dim) {
            return Err(Error::State("last hidden state has the wrong width".into()));
        }
        Ok(())
    }

    /// Saves what is needed to come back to the current position.
    pub fn checkpoint(&self) -> StateCheckpoint {
        StateCheckpoint {
            len: self.tokens.len(),
            mtp_len: self.mtp_len(),
            gdp: self.gdp.clone(),
            last_hidden: self.last_hidden.clone(),
        }
    }

    /// Returns to the position of `checkpoint`, which must have been taken from this
    /// conversation at a length not greater than the current one.
    ///
    /// The check is on lengths only: a checkpoint of another conversation with the same model
    /// is not detected.
    pub fn rollback(&mut self, checkpoint: &StateCheckpoint) -> Result<()> {
        if checkpoint.len > self.tokens.len()
            || checkpoint.mtp_len > self.mtp_len()
            || checkpoint.gdp.len() != self.gdp.len()
        {
            return Err(Error::State(format!(
                "checkpoint at {} tokens does not precede the current state at {} tokens",
                checkpoint.len,
                self.tokens.len()
            )));
        }
        self.tokens.truncate(checkpoint.len);
        for rows in &mut self.attn {
            rows.truncate(checkpoint.len);
        }
        if let Some(rows) = &mut self.mtp {
            rows.truncate(checkpoint.mtp_len);
        }
        for (mine, saved) in self.gdp.iter_mut().zip(&checkpoint.gdp) {
            mine.z.copy_from_slice(&saved.z);
            mine.window.copy_from_slice(&saved.window);
        }
        self.last_hidden.clone_from(&checkpoint.last_hidden);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{GdpDesc, MoeDesc, MtpDesc, Sublayer};

    fn desc() -> ModelDesc {
        let attn = AttnDesc {
            heads: 2,
            head_dim: 4,
            indexer_heads: 2,
            indexer_dim: 3,
            topk: 8,
            indexer_eps: 1e-6,
        };
        let sub = |kind, position, slot| Sublayer {
            kind,
            position,
            tensor_index: position,
            block: position,
            slot,
        };
        ModelDesc {
            dim: 5,
            vocab: 11,
            streams: 3,
            norm_eps: 1e-5,
            act_clamp: 16.0,
            max_forget: 0.1,
            dense_hidden: 8,
            gdp: GdpDesc {
                heads: 2,
                key_dim: 4,
                value_dim: 2,
                householder: 3,
                kernel: 4,
            },
            attn,
            moe: MoeDesc {
                experts: 4,
                top_k: 2,
                latent: 32,
                hidden: 32,
                shared_hidden: 32,
                routed_scale: 3.16,
            },
            sublayers: vec![
                sub(SublayerKind::Gdp, 0, 0),
                sub(SublayerKind::Attention, 1, 0),
                sub(SublayerKind::Gdp, 2, 1),
            ],
            blocks: Vec::new(),
            mtp: Some(MtpDesc { depth: 3, attn }),
        }
    }

    /// Appends a token with recognisable values everywhere.
    fn feed(state: &mut ConversationState, token: TokenId) {
        let x = token as f32;
        state.tokens.push(token);
        for (i, gdp) in state.gdp.iter_mut().enumerate() {
            gdp.z.iter_mut().for_each(|v| *v += x + i as f32);
            gdp.window.rotate_left(1);
            gdp.window[0] = x;
        }
        for rows in &mut state.attn {
            rows.push(&[x; 4], &[-x; 4], &[x * 2.0; 3]);
        }
        if state.tokens.len() > 1 {
            state.mtp.as_mut().unwrap().push(&[x; 4], &[x; 4], &[x; 3]);
        }
        state.last_hidden = vec![x; 5];
    }

    #[test]
    fn fresh_state_has_the_sizes_of_the_model() {
        let desc = desc();
        let state = ConversationState::new(&desc);
        assert_eq!(state.gdp.len(), 2);
        assert_eq!(state.gdp[0].z.len(), 2 * 2 * 4);
        assert_eq!(state.gdp[0].window.len(), 3 * (8 + 24 + 12));
        assert_eq!(state.attn.len(), 1);
        assert_eq!(state.len(), 0);
        assert!(state.is_empty());
        state.check(&desc).unwrap();
    }

    #[test]
    fn rollback_restores_the_exact_earlier_state() {
        let desc = desc();
        let mut state = ConversationState::new(&desc);
        for token in 1..=5 {
            feed(&mut state, token);
        }
        state.check(&desc).unwrap();
        let earlier = state.clone();
        let checkpoint = state.checkpoint();
        assert_eq!(checkpoint.len(), 5);
        for token in 6..=9 {
            feed(&mut state, token);
        }
        assert_ne!(state, earlier);
        assert_eq!(state.attn[0].len(), 9);
        assert_eq!(state.mtp_len(), 8);
        state.rollback(&checkpoint).unwrap();
        assert_eq!(state, earlier);
        // Going on after a rollback behaves like going on from the copy.
        let mut copy = earlier.clone();
        feed(&mut state, 42);
        feed(&mut copy, 42);
        assert_eq!(state, copy);
        // Rolling back twice to the same point works, forwards does not.
        state.rollback(&checkpoint).unwrap();
        assert_eq!(state, earlier);
        let later = copy.checkpoint();
        assert!(state.rollback(&later).is_err());
        assert_eq!(state, earlier);
    }

    #[test]
    fn checkpoint_cost_is_independent_of_the_length() {
        let desc = desc();
        let mut state = ConversationState::new(&desc);
        feed(&mut state, 1);
        let short = state.checkpoint();
        for token in 2..200 {
            feed(&mut state, token);
        }
        let long = state.checkpoint();
        let floats = |c: &StateCheckpoint| {
            c.gdp
                .iter()
                .map(|g| g.z.len() + g.window.len())
                .sum::<usize>()
                + c.last_hidden.len()
        };
        assert_eq!(floats(&short), floats(&long));
    }

    #[test]
    fn check_rejects_foreign_layouts() {
        let desc = desc();
        let mut state = ConversationState::new(&desc);
        feed(&mut state, 3);
        state.check(&desc).unwrap();
        let mut broken = state.clone();
        broken.gdp.pop();
        assert!(broken.check(&desc).is_err());
        let mut broken = state.clone();
        broken.attn[0].truncate(0);
        assert!(broken.check(&desc).is_err());
        let mut broken = state.clone();
        broken.gdp[1].z.push(0.0);
        assert!(broken.check(&desc).is_err());
        let mut broken = state;
        broken.last_hidden.push(0.0);
        assert!(broken.check(&desc).is_err());
    }
}
