//! A deterministic toy model that implements the backend interface, and a deliberately
//! disturbed copy of it.
//!
//! The toy exists so that the measuring code can be tested and demonstrated without a real
//! model: its numbers are cheap, depend on the whole prefix, and the size of its disturbance
//! is known exactly.
//!
//! The model: a recurrent state `h_t = tanh(M · h_{t−1} + E[token_t])` of width `dim`
//! (`h_{−1} = 0`), logits `scale · O · h_t + prior`. All weights come from a seed.
//!
//! The disturbances ([`Perturbation`]) act on the logits and are pure functions of the
//! prefix, so a row gives the same bits whether it is computed alone, in a bundle or again:
//!
//! - `LogitNoise { sigma }` adds independent Gaussian noise of standard deviation `sigma` to
//!   every logit. For small `sigma` the expected KL divergence is
//!   `sigma² / 2 · (1 − Σ p_i²)`.
//! - `Quantize { step }` rounds every logit to a multiple of `step` (error variance
//!   `step² / 12`).
//! - `Shift(c)` adds a constant to every logit: another row of numbers, the same
//!   distribution.

use std::collections::HashMap;
use std::fmt;

use moe_core::desc::{AttnDesc, GdpDesc, MoeDesc};
use moe_core::row::{validate_commit, validate_rows};
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, MtpDraft, PassOptions, PassOutput,
    Position, Row, RowError, RowRequest, TokenId,
};

use crate::stats::SplitMix64;

/// How a toy backend deviates from the undisturbed model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Perturbation {
    /// No deviation.
    None,
    /// Independent Gaussian noise on every logit.
    LogitNoise {
        /// Standard deviation of the noise.
        sigma: f32,
        /// Seed of the noise.
        seed: u64,
    },
    /// Logits rounded to multiples of `step`.
    Quantize {
        /// The rounding step.
        step: f32,
    },
    /// A constant added to every logit.
    Shift(f32),
}

/// Errors of the toy backend.
#[derive(Clone, Debug, PartialEq)]
pub enum ToyError {
    /// The conversation does not exist.
    UnknownConversation(ConversationId),
    /// The conversation exists already.
    ConversationExists(ConversationId),
    /// The rows of a pass or commit break the row rules.
    Row(RowError),
    /// A token is outside the vocabulary.
    TokenOutOfRange(TokenId),
    /// The toy has no MTP block.
    NoMtp,
    /// A checkpoint or imported state does not fit.
    State(&'static str),
}

impl fmt::Display for ToyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToyError::UnknownConversation(id) => write!(f, "unknown conversation {id}"),
            ToyError::ConversationExists(id) => write!(f, "conversation {id} exists already"),
            ToyError::Row(error) => write!(f, "{error}"),
            ToyError::TokenOutOfRange(token) => {
                write!(f, "token {token} is outside the vocabulary")
            }
            ToyError::NoMtp => f.write_str("the toy model has no MTP block"),
            ToyError::State(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ToyError {}

#[derive(Clone, Debug)]
struct Conversation {
    tokens: Vec<TokenId>,
    hidden: Vec<f32>,
}

#[derive(Clone, Debug)]
struct Pending {
    row: Row,
    token: TokenId,
    hidden: Vec<f32>,
}

/// What [`Backend::checkpoint`] of the toy hands out.
#[derive(Clone, Debug, PartialEq)]
pub struct ToyCheckpoint {
    len: usize,
    hidden: Vec<f32>,
}

/// The toy model with the state of its conversations.
#[derive(Clone, Debug)]
pub struct ToyBackend {
    desc: ModelDesc,
    embed: Vec<f32>,
    mix: Vec<f32>,
    out: Vec<f32>,
    prior: Vec<f32>,
    scale: f32,
    perturbation: Perturbation,
    conversations: HashMap<ConversationId, Conversation>,
    pending: Vec<Pending>,
    /// Number of rows computed so far (for tests that check how much work was done).
    pub rows_computed: u64,
}

fn toy_desc(vocab: usize, dim: usize) -> ModelDesc {
    let attn = AttnDesc {
        heads: 1,
        head_dim: 1,
        indexer_heads: 1,
        indexer_dim: 1,
        topk: 1,
        indexer_eps: 0.0,
    };
    ModelDesc {
        dim,
        vocab,
        streams: 1,
        norm_eps: 0.0,
        act_clamp: 0.0,
        max_forget: 0.0,
        dense_hidden: 0,
        gdp: GdpDesc {
            heads: 1,
            key_dim: 1,
            value_dim: 1,
            householder: 1,
            kernel: 1,
        },
        attn,
        moe: MoeDesc {
            experts: 1,
            top_k: 1,
            latent: 1,
            hidden: 1,
            shared_hidden: 1,
            routed_scale: 1.0,
        },
        sublayers: Vec::new(),
        blocks: Vec::new(),
        mtp: None,
    }
}

/// A standard normal value that is a pure function of its key.
fn gaussian(key: u64) -> f64 {
    let mut rng = SplitMix64::new(key);
    let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

impl ToyBackend {
    /// A toy model with the given vocabulary, state width and weight seed.
    ///
    /// # Panics
    /// If `vocab` or `dim` is zero.
    pub fn new(vocab: usize, dim: usize, seed: u64) -> Self {
        assert!(
            vocab > 0 && dim > 0,
            "toy model needs a vocabulary and a width"
        );
        let mut rng = SplitMix64::new(seed);
        let mut uniform = |n: usize, amplitude: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amplitude
                })
                .collect()
        };
        let embed = uniform(vocab * dim, 1.0);
        let mix = uniform(dim * dim, 0.5);
        let out = uniform(vocab * dim, 1.0);
        // A few tokens are much more likely than the rest, as in real text.
        let prior = (0..vocab)
            .map(|i| -1.5 * ((i % 97 + 1) as f32).ln())
            .collect();
        ToyBackend {
            desc: toy_desc(vocab, dim),
            embed,
            mix,
            out,
            prior,
            scale: 2.0,
            perturbation: Perturbation::None,
            conversations: HashMap::new(),
            pending: Vec::new(),
            rows_computed: 0,
        }
    }

    /// The same model with a disturbance on its logits; conversations are not copied.
    pub fn perturbed(&self, perturbation: Perturbation) -> Self {
        let mut copy = self.clone();
        copy.perturbation = perturbation;
        copy.conversations.clear();
        copy.pending.clear();
        copy.rows_computed = 0;
        copy
    }

    fn step(&self, previous: &[f32], token: TokenId) -> Vec<f32> {
        let dim = self.desc.dim;
        let embed = &self.embed[token as usize * dim..(token as usize + 1) * dim];
        (0..dim)
            .map(|i| {
                let row = &self.mix[i * dim..(i + 1) * dim];
                let sum: f32 = row.iter().zip(previous).map(|(a, b)| a * b).sum();
                (sum + embed[i]).tanh()
            })
            .collect()
    }

    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let dim = self.desc.dim;
        let mut logits: Vec<f32> = (0..self.desc.vocab)
            .map(|i| {
                let row = &self.out[i * dim..(i + 1) * dim];
                let dot: f32 = row.iter().zip(hidden).map(|(a, b)| a * b).sum();
                self.scale * dot + self.prior[i]
            })
            .collect();
        match self.perturbation {
            Perturbation::None => {}
            Perturbation::LogitNoise { sigma, seed } => {
                // The noise is keyed by the prefix (through the state it produced) and the
                // token, so it does not depend on how rows are bundled.
                let mut context = SplitMix64::new(seed);
                let mut key = context.next_u64();
                for value in hidden {
                    key = SplitMix64::new(key ^ u64::from(value.to_bits())).next_u64();
                }
                for (i, logit) in logits.iter_mut().enumerate() {
                    let noise = gaussian(key ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    *logit += (f64::from(sigma) * noise) as f32;
                }
            }
            Perturbation::Quantize { step } => {
                for logit in &mut logits {
                    *logit = (*logit / step).round() * step;
                }
            }
            Perturbation::Shift(constant) => {
                for logit in &mut logits {
                    *logit += constant;
                }
            }
        }
        logits
    }

    fn conversation(&self, id: ConversationId) -> Result<&Conversation, ToyError> {
        self.conversations
            .get(&id)
            .ok_or(ToyError::UnknownConversation(id))
    }
}

impl Backend for ToyBackend {
    type Error = ToyError;
    type Checkpoint = ToyCheckpoint;

    fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    fn open(&mut self, conversation: ConversationId) -> Result<(), ToyError> {
        if self.conversations.contains_key(&conversation) {
            return Err(ToyError::ConversationExists(conversation));
        }
        self.conversations.insert(
            conversation,
            Conversation {
                tokens: Vec::new(),
                hidden: vec![0.0; self.desc.dim],
            },
        );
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
            .map(|c| c.tokens.len() as Position)
    }

    fn forward(
        &mut self,
        rows: &[RowRequest],
        _options: &PassOptions,
    ) -> Result<PassOutput, ToyError> {
        self.pending.clear();
        let plain: Vec<Row> = rows.iter().map(|r| r.row).collect();
        validate_rows(&plain, |id| self.committed_len(id)).map_err(ToyError::Row)?;
        let mut output = PassOutput::new(self.desc.dim, self.desc.vocab);
        let mut pending: Vec<Pending> = Vec::with_capacity(rows.len());
        for request in rows {
            if request.token as usize >= self.desc.vocab {
                return Err(ToyError::TokenOutOfRange(request.token));
            }
            let hidden = match request.row.parent {
                Some(parent) => self.step(&pending[parent as usize].hidden, request.token),
                None => {
                    let conversation = self.conversation(request.row.conversation)?;
                    self.step(&conversation.hidden, request.token)
                }
            };
            let logits = request.logits.then(|| self.logits(&hidden));
            output.push_row(&hidden, logits.as_deref(), None);
            pending.push(Pending {
                row: request.row,
                token: request.token,
                hidden,
            });
        }
        self.rows_computed += rows.len() as u64;
        self.pending = pending;
        Ok(output)
    }

    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        let pending = std::mem::take(&mut self.pending);
        let plain: Vec<Row> = pending.iter().map(|p| p.row).collect();
        validate_commit(&plain, rows).map_err(ToyError::Row)?;
        for &index in rows {
            let row = &pending[index as usize];
            let conversation = self
                .conversations
                .get_mut(&row.row.conversation)
                .ok_or(ToyError::UnknownConversation(row.row.conversation))?;
            conversation.tokens.push(row.token);
            conversation.hidden.clone_from(&row.hidden);
        }
        Ok(())
    }

    fn checkpoint(&mut self, conversation: ConversationId) -> Result<ToyCheckpoint, ToyError> {
        let conversation = self.conversation(conversation)?;
        Ok(ToyCheckpoint {
            len: conversation.tokens.len(),
            hidden: conversation.hidden.clone(),
        })
    }

    fn rollback(
        &mut self,
        conversation: ConversationId,
        checkpoint: &ToyCheckpoint,
    ) -> Result<(), ToyError> {
        self.pending.clear();
        let conversation = self
            .conversations
            .get_mut(&conversation)
            .ok_or(ToyError::UnknownConversation(conversation))?;
        if checkpoint.len > conversation.tokens.len() {
            return Err(ToyError::State("checkpoint lies after the committed end"));
        }
        conversation.tokens.truncate(checkpoint.len);
        conversation.hidden.clone_from(&checkpoint.hidden);
        Ok(())
    }

    fn export_state(&self, conversation: ConversationId) -> Result<ConversationState, ToyError> {
        let conversation = self.conversation(conversation)?;
        let mut state = ConversationState::new(&self.desc);
        state.tokens.clone_from(&conversation.tokens);
        state.last_hidden.clone_from(&conversation.hidden);
        Ok(state)
    }

    fn import_state(
        &mut self,
        conversation: ConversationId,
        state: ConversationState,
    ) -> Result<(), ToyError> {
        self.pending.clear();
        if state.tokens.iter().any(|&t| t as usize >= self.desc.vocab) {
            return Err(ToyError::State(
                "imported state holds a token outside the vocabulary",
            ));
        }
        // The toy state is a function of the tokens; recompute it rather than trust the copy.
        let mut hidden = vec![0.0; self.desc.dim];
        for &token in &state.tokens {
            hidden = self.step(&hidden, token);
        }
        self.conversations.insert(
            conversation,
            Conversation {
                tokens: state.tokens,
                hidden,
            },
        );
        Ok(())
    }

    fn mtp_draft(
        &mut self,
        _conversation: ConversationId,
        _first_token: TokenId,
        _steps: usize,
    ) -> Result<MtpDraft, ToyError> {
        Err(ToyError::NoMtp)
    }
}

/// Sampling as a maximum search with noise that is a function of seed, position and token:
/// the token with the largest `logit / temperature + gumbel(seed, position, token)` wins.
///
/// A stand-in with the same *form* as the production sampler of `moe-sample`, for tests and
/// the example. It is not that sampler: other noise function, no filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedGumbel {
    /// Seed of the noise.
    pub seed: u64,
    /// Temperature (above zero).
    pub temperature: f32,
}

impl crate::write::Chooser for KeyedGumbel {
    fn id(&self) -> String {
        format!(
            "toy-keyed-gumbel(T={},seed={})",
            self.temperature, self.seed
        )
    }

    fn choose(&self, logits: &[f32], position: u64) -> Result<u32, String> {
        if self.temperature.is_nan() || self.temperature <= 0.0 {
            return Err(String::from("temperature must be above zero"));
        }
        let key =
            SplitMix64::new(self.seed ^ position.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next_u64();
        let mut best: Option<(f64, u32)> = None;
        for (token, &logit) in logits.iter().enumerate() {
            let bits = SplitMix64::new(key ^ (token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .next_u64();
            let uniform = ((bits >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let score = f64::from(logit) / f64::from(self.temperature) - (-uniform.ln()).ln();
            if best.is_none_or(|(top, _)| score > top) {
                best = Some((score, token as u32));
            }
        }
        best.map(|(_, token)| token)
            .ok_or_else(|| String::from("empty row of logits"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(position: u64, parent: Option<u32>, token: u32) -> RowRequest {
        RowRequest {
            row: Row {
                conversation: 1,
                position,
                parent,
            },
            token,
            logits: true,
        }
    }

    #[test]
    fn bundled_and_single_rows_give_the_same_bits() {
        let tokens = [3u32, 17, 200, 5, 5, 90];
        for perturbation in [
            Perturbation::None,
            Perturbation::LogitNoise {
                sigma: 0.2,
                seed: 9,
            },
            Perturbation::Quantize { step: 0.25 },
        ] {
            let mut bundled = ToyBackend::new(256, 12, 1).perturbed(perturbation);
            bundled.open(1).unwrap();
            let rows: Vec<RowRequest> = tokens
                .iter()
                .enumerate()
                .map(|(i, &t)| request(i as u64, i.checked_sub(1).map(|p| p as u32), t))
                .collect();
            let all = bundled.forward(&rows, &PassOptions::default()).unwrap();

            let mut single = ToyBackend::new(256, 12, 1).perturbed(perturbation);
            single.open(1).unwrap();
            for (i, &token) in tokens.iter().enumerate() {
                let one = single
                    .forward(&[request(i as u64, None, token)], &PassOptions::default())
                    .unwrap();
                assert_eq!(one.logits(0), all.logits(i));
                single.commit(&[0]).unwrap();
            }
            assert_eq!(single.committed_len(1), Some(6));
        }
    }

    #[test]
    fn checkpoint_rollback_export_import() {
        let mut backend = ToyBackend::new(64, 8, 2);
        backend.open(1).unwrap();
        backend
            .forward(
                &[request(0, None, 1), request(1, Some(0), 2)],
                &PassOptions::default(),
            )
            .unwrap();
        backend.commit(&[0, 1]).unwrap();
        let checkpoint = backend.checkpoint(1).unwrap();
        let before = backend
            .forward(&[request(2, None, 3)], &PassOptions::default())
            .unwrap();
        backend.commit(&[0]).unwrap();
        assert_eq!(backend.committed_len(1), Some(3));
        backend.rollback(1, &checkpoint).unwrap();
        assert_eq!(backend.committed_len(1), Some(2));
        let again = backend
            .forward(&[request(2, None, 3)], &PassOptions::default())
            .unwrap();
        assert_eq!(before, again);

        let state = backend.export_state(1).unwrap();
        let mut other = ToyBackend::new(64, 8, 2);
        other.import_state(7, state).unwrap();
        let mut moved = request(2, None, 3);
        moved.row.conversation = 7;
        let imported = other.forward(&[moved], &PassOptions::default()).unwrap();
        assert_eq!(imported.logits(0), again.logits(0));
    }

    #[test]
    fn rejects_misuse() {
        let mut backend = ToyBackend::new(16, 4, 3);
        assert!(matches!(
            backend.close(1),
            Err(ToyError::UnknownConversation(1))
        ));
        backend.open(1).unwrap();
        assert!(matches!(
            backend.open(1),
            Err(ToyError::ConversationExists(1))
        ));
        assert!(matches!(
            backend.forward(&[request(0, None, 16)], &PassOptions::default()),
            Err(ToyError::TokenOutOfRange(16))
        ));
        assert!(matches!(
            backend.forward(&[request(1, None, 0)], &PassOptions::default()),
            Err(ToyError::Row(_))
        ));
        assert!(matches!(backend.commit(&[0]), Err(ToyError::Row(_))));
        assert!(matches!(backend.mtp_draft(1, 0, 1), Err(ToyError::NoMtp)));
    }
}
