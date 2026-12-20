//! Error type of the crate.

use std::fmt;

/// Everything that can go wrong while loading a tokenizer, encoding, decoding
/// or building a prompt.
///
/// No function of this crate panics on outside input (files, text, token
/// ids); such problems are reported through this type instead.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The tokenizer file could not be read.
    Io(std::io::Error),
    /// The tokenizer file is not valid JSON or lacks a required field.
    Json(serde_json::Error),
    /// The tokenizer file is valid JSON but its content is inconsistent.
    InvalidTokenizer(String),
    /// The pre-tokenizer pattern is not built in and could not be compiled.
    UnsupportedPattern(String),
    /// The pre-tokenizer regex failed while matching (fallback patterns only).
    Pretokenize(String),
    /// A single input is larger than the encoder supports (4 GiB).
    InputTooLarge,
    /// A token id is outside of the vocabulary.
    UnknownToken(u32),
    /// A special token was found while decoding with
    /// [`SpecialTokenPolicy::Raise`](crate::SpecialTokenPolicy::Raise).
    UnexpectedSpecialToken(u32),
    /// The tokenizer lacks something the prompt format needs, for example a
    /// control token or the model settings.
    UnsupportedTokenizer(String),
    /// The chat request is not valid for the prompt format.
    InvalidRequest(String),
    /// The request uses a feature that is not implemented yet.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "cannot read tokenizer file: {e}"),
            Error::Json(e) => write!(f, "tokenizer file is not valid: {e}"),
            Error::InvalidTokenizer(m) => write!(f, "invalid tokenizer file: {m}"),
            Error::UnsupportedPattern(m) => write!(f, "unsupported pre-tokenizer pattern: {m}"),
            Error::Pretokenize(m) => write!(f, "pre-tokenizer failed: {m}"),
            Error::InputTooLarge => write!(f, "input is too large to encode"),
            Error::UnknownToken(id) => write!(f, "token id {id} is not in the vocabulary"),
            Error::UnexpectedSpecialToken(id) => write!(f, "unexpected special token id {id}"),
            Error::UnsupportedTokenizer(m) => {
                write!(f, "tokenizer not usable for this prompt format: {m}")
            }
            Error::InvalidRequest(m) => write!(f, "invalid chat request: {m}"),
            Error::Unsupported(m) => write!(f, "not supported yet: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
