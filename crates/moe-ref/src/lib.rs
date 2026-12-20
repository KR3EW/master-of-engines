//! Scalar reference backend: the ground truth every other backend is checked against.
//!
//! This crate evaluates the forward pass of the model specification in plain `f32`,
//! one row at a time, one scalar operation after the other. It is written for clarity: when a
//! faster backend disagrees with it, this code is the one that is read next to the
//! specification.
//!
//! - [`RefModel`]: a checkpoint decoded to `f32` in one of the two weight readings
//!   ([`WeightMode`]; `Fp8` is normative).
//! - [`RefBackend`]: implements [`moe_core::Backend`] on host memory.
//! - [`Trace`]: every intermediate value, keyed like the golden files.
//! - [`ActivationStats`]: how many inner feed-forward activations are exactly zero.
//!
//! Precision: weights exact (section 3 of the model document), activations and state `f32`,
//! no quantised caches. This is the "exact" tier of section 10.3.

mod backend;
mod error;
mod forward;
pub mod math;
mod model;

pub use backend::RefBackend;
pub use error::{Error, Result};
pub use forward::{ActivationSite, ActivationStats, Trace, ZeroCount};
pub use model::{RefModel, WeightMode};
