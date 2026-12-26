//! Scalar twins of the device kernels of the MoE engine.
//!
//! Every kernel of the Vulkan backend has a twin here: the same operations
//! in the same order, in `f32`, with the deterministic elementary functions
//! of [`mathfn`]. On a device that computes additions and multiplications as
//! IEEE-754 binary32 without contraction, a kernel returns exactly the bits
//! of its twin, except for the sign of a zero and subnormal numbers (see
//! [`mathfn::same_bits`]).
//!
//! The crate depends on nothing but `std`, so a CPU reference can compute in
//! the device's order of operations without a GPU stack.
//!
//! * [`mathfn`]: `exp`, `tanh`, `sigmoid`, `softplus`, reciprocal and
//!   reciprocal square root from additions and multiplications, as Rust and
//!   as a GLSL building block generated from the same constants.
//! * [`numeric`], [`mod@format`]: element codes, the row-record storage scheme of
//!   the kernels, and the dense row product.
//! * [`trunk`]: stream read and write, GDP mixer, dense feed-forward.
//! * [`expert`]: routed experts and the expert block.
//! * [`moe`]: embedding rows, the router and the latent combination of a
//!   mixture-of-experts sublayer.
//! * [`attn`]: sparse attention with indexer.
//! * [`head`]: the logits of the output head.
//! * [`vision`]: the image encoder.

pub mod attn;
pub mod error;
pub mod expert;
pub mod format;
pub mod gdp_seq;
pub mod head;
pub mod index_sieve;
pub mod kvfp8;
pub mod mathfn;
pub mod moe;
pub mod numeric;
pub mod pvariant;
pub mod trunk;
pub mod variant;
pub mod variant2;
pub mod vision;

pub use error::{Error, Result};
