//! Token masks for structured output.
//!
//! [`TokenMask`] is the interface between a grammar and the sampler.

#![warn(missing_docs)]
#![forbid(unsafe_code)]

mod mask;

pub use mask::{MaskError, TokenMask};
