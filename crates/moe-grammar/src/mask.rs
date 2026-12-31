//! The interface between a grammar and the sampler.

use std::fmt;

/// Decides, token by token, what a generation may continue with.
///
/// One value follows one generation. The vocabulary size is fixed when the
/// mask is built. End tokens are not part of a grammar: [`fill`] never sets
/// their bits, the caller offers them itself wherever [`may_end`] is true.
///
/// [`fill`]: TokenMask::fill
/// [`may_end`]: TokenMask::may_end
pub trait TokenMask: Send {
    /// Overwrites `allowed` with one bit per token: bit `t % 64` of word
    /// `t / 64` is set if token `t` may come next, all others are cleared.
    /// The slice should have `vocabulary size / 64` words, rounded up; a
    /// shorter one receives the words that fit, the rest of a longer one is
    /// cleared.
    ///
    /// If no bit is set, [`may_end`](TokenMask::may_end) is true.
    fn fill(&mut self, allowed: &mut [u64]);

    /// Advances by one token. On an error the state is unchanged.
    fn accept(&mut self, token: u32) -> Result<(), MaskError>;

    /// Takes back the last `tokens` accepted tokens. On an error the state is
    /// unchanged.
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError>;

    /// Whether the output is complete if generation stops here.
    fn may_end(&self) -> bool;

    /// An independent copy with the same state and history.
    fn clone_box(&self) -> Box<dyn TokenMask>;
}

impl Clone for Box<dyn TokenMask> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

/// Why a [`TokenMask`] refused a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaskError {
    /// The token does not continue the output.
    Rejected {
        /// The refused token.
        token: u32,
    },
    /// The token is outside the vocabulary or has no text (a control token).
    NoText {
        /// The refused token.
        token: u32,
    },
    /// More tokens were to be taken back than are remembered.
    Rollback {
        /// Number of tokens to take back.
        asked: usize,
        /// Number of tokens that could be taken back.
        available: usize,
    },
}

impl fmt::Display for MaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rejected { token } => write!(f, "token {token} does not fit the grammar"),
            Self::NoText { token } => write!(f, "token {token} has no text"),
            Self::Rollback { asked, available } => write!(
                f,
                "cannot take back {asked} tokens, only {available} are remembered"
            ),
        }
    }
}

impl std::error::Error for MaskError {}
