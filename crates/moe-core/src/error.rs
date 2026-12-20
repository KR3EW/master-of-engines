//! Error type of this crate.

use std::fmt;

use crate::row::RowError;

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while describing a model, binding weights or handling state.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The checkpoint could not be read.
    Format(moe_format::Error),
    /// `params.json` asks for something the forward pass specification does not cover.
    Unsupported {
        /// The field in `params.json`.
        field: String,
        /// Why the value is refused.
        message: String,
    },
    /// A tensor does not have the shape the model description implies.
    Shape {
        /// Tensor name.
        name: String,
        /// Shape derived from `params.json`.
        expected: Vec<usize>,
        /// Shape found in the checkpoint.
        found: Vec<usize>,
    },
    /// A tensor is stored in a number format its role does not allow.
    Storage {
        /// Tensor name.
        name: String,
        /// What was found and what was expected.
        message: String,
    },
    /// The rows of a pass or of a commit break the rules of [`crate::row`].
    Rows(RowError),
    /// A conversation state does not fit the model or the requested operation.
    State(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Format(error) => write!(f, "{error}"),
            Error::Unsupported { field, message } => {
                write!(f, "unsupported model: {field}: {message}")
            }
            Error::Shape {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor {name} has shape {found:?}, the model needs {expected:?}"
            ),
            Error::Storage { name, message } => write!(f, "tensor {name}: {message}"),
            Error::Rows(error) => write!(f, "{error}"),
            Error::State(message) => write!(f, "conversation state: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Format(error) => Some(error),
            Error::Rows(error) => Some(error),
            _ => None,
        }
    }
}

impl From<moe_format::Error> for Error {
    fn from(error: moe_format::Error) -> Self {
        Error::Format(error)
    }
}

impl From<RowError> for Error {
    fn from(error: RowError) -> Self {
        Error::Rows(error)
    }
}
