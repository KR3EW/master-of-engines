//! Error type of the reference backend.

use std::fmt;

use moe_core::{ConversationId, TokenId};

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// What the reference backend can fail with.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Model description, weight binding, row rules or state handling.
    Core(moe_core::Error),
    /// The conversation does not exist.
    UnknownConversation(ConversationId),
    /// [`moe_core::Backend::open`] on an ID that is in use.
    ConversationExists(ConversationId),
    /// A token ID outside the vocabulary.
    TokenOutOfRange {
        /// The token.
        token: TokenId,
        /// Vocabulary size.
        vocab: usize,
    },
    /// The MTP block cannot run (no block, or its context rows are incomplete).
    Mtp(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Core(error) => write!(f, "{error}"),
            Error::UnknownConversation(id) => write!(f, "unknown conversation {id}"),
            Error::ConversationExists(id) => write!(f, "conversation {id} exists already"),
            Error::TokenOutOfRange { token, vocab } => {
                write!(f, "token {token} is outside the vocabulary of {vocab}")
            }
            Error::Mtp(message) => write!(f, "MTP: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Core(error) => Some(error),
            _ => None,
        }
    }
}

impl From<moe_core::Error> for Error {
    fn from(error: moe_core::Error) -> Self {
        Error::Core(error)
    }
}

impl From<moe_format::Error> for Error {
    fn from(error: moe_format::Error) -> Self {
        Error::Core(error.into())
    }
}

impl From<moe_core::RowError> for Error {
    fn from(error: moe_core::RowError) -> Self {
        Error::Core(error.into())
    }
}
