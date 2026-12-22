//! A conversation kept in host memory, in the layout of the backend that wrote it.
//!
//! [`crate::ConversationState`] is the neutral form for moving a conversation between backends.
//! An image is for parking one and taking it back into the same backend: raw words, cut into
//! blocks that images with a common beginning share ([`crate::Backend::save_image`]).

use std::collections::HashSet;
use std::sync::Arc;

use crate::row::TokenId;

/// The state of fixed size at one committed length.
#[derive(Clone)]
pub struct ImagePoint {
    /// Committed tokens.
    pub len: usize,
    /// Rows of the MTP block at that length.
    pub mtp_len: usize,
    /// Final hidden state of the last token.
    pub hidden: Arc<[f32]>,
    /// The recurrent state of all layers.
    pub state: Arc<[u32]>,
}

/// A conversation in host memory. It holds what its user wrote: never log it.
#[derive(Clone, Default)]
pub struct StateImage {
    /// The committed tokens, up to the last point.
    pub tokens: Vec<TokenId>,
    /// Lengths the conversation can be taken back at, ascending.
    pub points: Vec<ImagePoint>,
    /// Per store its blocks of rows in order.
    pub blocks: Vec<Vec<Arc<[u32]>>>,
}

/// Sizes only; the content stays out of logs.
impl std::fmt::Debug for StateImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateImage")
            .field("tokens", &self.tokens.len())
            .field("points", &self.points.len())
            .finish_non_exhaustive()
    }
}

impl StateImage {
    /// Leading tokens this image has in common with `tokens`.
    pub fn common(&self, tokens: &[TokenId]) -> usize {
        self.tokens
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Host bytes of `images`; what several of them share counts once.
    pub fn bytes<'a>(images: impl IntoIterator<Item = &'a StateImage>) -> u64 {
        let mut seen = HashSet::new();
        let mut bytes = 0;
        for image in images {
            bytes += image.tokens.len() as u64 * 4;
            let states = image.points.iter().map(|p| &p.state);
            for part in states.chain(image.blocks.iter().flatten()) {
                if seen.insert(part.as_ptr()) {
                    bytes += part.len() as u64 * 4;
                }
            }
            bytes += image
                .points
                .iter()
                .map(|p| p.hidden.len() as u64 * 4)
                .sum::<u64>();
        }
        bytes
    }
}
