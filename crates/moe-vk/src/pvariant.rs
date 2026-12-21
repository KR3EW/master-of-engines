//! Kernel variants of the prefill path and their search on a device.
//!
//! * [`mod@f32`]: the first family (F32), bit-equal to the write kernels or
//!   with fused multiply-add, in tiles and launch orders the search varies.
//! * [`mod@f16`]: the second family (FP16 matrix instructions, FP32 sums):
//!   tiles, launch order, K depth, staging buffers, prefetching, weights and
//!   activations converted once per chunk, activations split in two FP16
//!   parts.
//! * [`dev`]: a device with cooperative matrices and pipeline statistics,
//!   persistent pipelines and the abort rule.
//! * [`rig`]: data in the real shapes, routes by expert, the checks
//!   against the twins and the timed passes of the search.
//! * [`attn`]: the attention of a prefill chunk stage by stage, and
//!   bit-equal variants of its stages.

#[path = "prefill4_attn.rs"]
pub mod attn;
#[path = "pvariant_dev.rs"]
pub mod dev;
#[path = "pvariant_f16.rs"]
pub mod f16;
#[path = "pvariant_f32.rs"]
pub mod f32;
#[path = "pvariant_rig.rs"]
pub mod rig;
