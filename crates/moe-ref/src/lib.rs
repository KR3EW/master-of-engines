//! Scalar reference backend: the ground truth every other backend is checked against.
//!
//! This crate evaluates the forward pass of the model specification in plain `f32`,
//! one row at a time, one scalar operation after the other. It is written for clarity: when a
//! faster backend disagrees with it, this code is the one that is read next to the
//! specification.
//!
//! - [`RefModel`]: a checkpoint with its dense weights decoded to `f32`, in one of the two
//!   weight readings ([`WeightMode`]; `Fp8` is normative) or as a precision recipe or pack
//!   cache of `moe-pack` defines them ([`WeightSource`]).
//! - [`RefBackend`]: implements [`moe_core::Backend`] on host memory.
//! - [`VisionTower`]: the image branch.
//! - [`Trace`]: every intermediate value, keyed like the golden files.
//! - [`ActivationStats`], [`RowStats`]: how many inner feed-forward activations are exactly
//!   zero, in total and per row with the chosen experts.
//!
//! Precision: weights exact (as the vendor's reference reads them at load time), activations
//! and state `f32`, no quantised caches. This is the engine's "exact" tier. With a lossy recipe
//! only the weights change; the computation is the same, which makes the difference of the
//! logits the measured cost of that recipe.
//!
//! Memory: the dense weights are held as `f32` (15.9 GiB for Mistral 5 Nano). The routed
//! experts and the embedding table are never copied: products are computed from the packed
//! MXFP4 bytes of the file mapping ([`math::Mxfp4Mat`]). An uncommitted row holds a private
//! copy of the recurrent state (about 32 MB on that model); a pass may hold at most
//! [`RefBackend::set_max_pending_bytes`] of them.
//!
//! Threads: matrix products spread their rows over the `rayon` thread pool and compute eight
//! rows at once ([`math::Par`]). Every output value is still one row's sum in index order, so
//! the results do not depend on the number of threads, bit for bit.

mod backend;
pub mod blocks;
pub mod calibrate;
mod error;
mod forward;
pub mod math;
mod model;
mod vision;

pub use backend::{DEFAULT_MAX_PENDING_BYTES, RefBackend};
pub use error::{Error, Result};
pub use forward::{ActivationRecord, ActivationSite, ActivationStats, RowStats, Trace, ZeroCount};
pub use model::{RefModel, WeightMode, WeightSource};
pub use vision::VisionTower;
