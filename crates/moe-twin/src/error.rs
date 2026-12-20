//! Error type of the crate.

use std::fmt;

/// What can go wrong when building or checking twin data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A shape or parameter set the kernels (and so the twins) do not support.
    Plan(String),
    /// An argument does not fit (sizes, indices).
    Range(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Plan(m) => write!(f, "plan: {m}"),
            Error::Range(m) => write!(f, "out of range: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, Error>;
