//! The error type of the crate.

use std::fmt;

/// Which of the two compared sides an error belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The reference (tier `exact`).
    Reference,
    /// The candidate under test.
    Candidate,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Side::Reference => "reference",
            Side::Candidate => "candidate",
        })
    }
}

/// Everything that can go wrong in this crate.
#[derive(Debug)]
pub enum Error {
    /// The two rows of logits do not have the same, non-zero length.
    RowLength {
        /// Length of the reference row.
        reference: usize,
        /// Length of the candidate row.
        candidate: usize,
    },
    /// A logit is NaN or infinite. Distributions are only defined for finite logits.
    NonFinite {
        /// The side that produced it.
        side: Side,
        /// Index of the first offending logit.
        index: usize,
    },
    /// The target token is outside the vocabulary.
    TargetOutOfRange {
        /// The target token.
        target: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// A parameter is outside its valid range.
    Config(String),
    /// Nothing to summarise.
    Empty,
    /// Reading or writing a file failed.
    Io {
        /// What was being done.
        context: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A JSON document could not be read or written.
    Json {
        /// What was being done.
        context: String,
        /// The underlying error.
        source: serde_json::Error,
    },
    /// The corpus or its manifest is not what it claims to be.
    Corpus(String),
    /// A reference pack is damaged or does not fit the request.
    Pack(String),
    /// A backend or writer reported an error.
    Backend {
        /// The side that failed.
        side: Side,
        /// Its message.
        message: String,
    },
    /// A backend or writer broke a rule of the comparison (missing logits, wrong counts).
    Protocol(String),
    /// A request to a remote engine failed or its answer could not be used.
    Http(String),
}

impl Error {
    pub(crate) fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Error::Io {
            context: context.into(),
            source,
        }
    }

    pub(crate) fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Error::Json {
            context: context.into(),
            source,
        }
    }

    pub(crate) fn backend(side: Side, error: impl fmt::Display) -> Self {
        Error::Backend {
            side,
            message: error.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::RowLength {
                reference,
                candidate,
            } => write!(
                f,
                "rows of logits must have the same non-zero length (reference {reference}, candidate {candidate})"
            ),
            Error::NonFinite { side, index } => {
                write!(f, "{side} logit {index} is not finite")
            }
            Error::TargetOutOfRange { target, vocab } => {
                write!(
                    f,
                    "target token {target} is outside the vocabulary of {vocab}"
                )
            }
            Error::Config(message) => write!(f, "invalid setting: {message}"),
            Error::Empty => f.write_str("no positions to summarise"),
            Error::Io { context, source } => write!(f, "{context}: {source}"),
            Error::Json { context, source } => write!(f, "{context}: {source}"),
            Error::Corpus(message) => write!(f, "corpus: {message}"),
            Error::Pack(message) => write!(f, "reference pack: {message}"),
            Error::Backend { side, message } => write!(f, "{side} backend: {message}"),
            Error::Protocol(message) => write!(f, "comparison protocol: {message}"),
            Error::Http(message) => write!(f, "http: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Json { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Result type of the crate.
pub type Result<T> = std::result::Result<T, Error>;
