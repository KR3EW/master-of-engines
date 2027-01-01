//! Stateless sampling for MoE.
//!
//! Randomness in this engine is a pure function of `(seed, position, token id)`; the sampler has
//! no running generator. Drawing a token is a maximum search:
//!
//! ```text
//! token = argmax_i ( logit_i / T + noise(seed, position, i) )      over the tokens the filters keep
//! ```
//!
//! With Gumbel(0, 1) noise this is an exact draw from the softmax distribution (Gumbel-max
//! trick). Because the noise of a position is fixed before any logit is known, the output does
//! not depend on whether tokens are computed one by one, as a draft that is verified later, or in
//! a batch; a draft token is correct exactly when it equals the token the target distribution
//! picks under the same noise.
//!
//! # Parts
//!
//! - [`noise`](mod@noise): the keyed noise function, bit-identical on every platform.
//! - [`sample`](mod@sample): the definition of the filter order and the dense and sparse samplers.
//! - [`logprobs`](mod@logprobs): log-probabilities of the chosen token and the top alternatives.
//! - [`bound`]: candidate preselection from upper bounds on the logits, so that an output head
//!   can compute only a few rows exactly and still return the same token as the full computation.
//! - [`steps`]: the same with bounds in two steps, and `top_k` and `top_p` from the free draw.
//! - [`mask`](mod@mask): draws that may only choose the tokens of a mask, and the state of a masked
//!   output while drafts run ahead of it.
//! - [`detmath`]: deterministic `ln` and `exp`.
//!
//! # Example
//!
//! ```
//! use moe_sample::{SamplerParams, sample};
//!
//! let logits = [0.5f32, 2.0, -1.0, 1.5];
//! let params = SamplerParams::default(); // T = 1.0, top_p = 1.0, min_p = 0.005
//! let a = sample(&logits, &params, 42, 7)?;
//! let b = sample(&logits, &params, 42, 7)?;
//! assert_eq!(a, b); // same seed and position: same token, always
//! # Ok::<(), moe_sample::Error>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bound;
pub mod detmath;
pub mod logprobs;
pub mod mask;
pub mod noise;
mod params;
pub mod sample;
pub mod steps;

pub use logprobs::{
    LogprobSpace, Logprobs, TokenLogprob, log_sum_exp, logprobs, sample_with_logprobs,
};
pub use mask::{MaskedOutput, OutputMask, masked_logits, sample_masked};
pub use noise::{GUMBEL_MAX, GUMBEL_MIN, NoiseKey, noise, noise_bits};
pub use params::{Error, Result, SamplerParams};
pub use sample::{Choice, sample, sample_sparse};
