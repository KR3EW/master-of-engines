//! The prefill path: many tokens of one conversation per pass.
//!
//! The write path computes one to eight rows per pass and is bound by the
//! bytes it reads. A prefill chunk of `C` tokens reads the trunk and every
//! chosen expert once and computes `C` times; it is bound by arithmetic.
//! This module computes such a chunk with kernels built for many rows, with
//! **the order of operations of the write kernels**: every row of a chunk
//! yields the bits it would yield token by token on the write path (up to
//! the sign of a zero).
//!
//! * [`kern`]: kernels (tiled products, grouped experts, GDP over the rows of a
//!   chunk, router and sorting by expert).
//! * [`gdpseq`]: the GDP state over the rows of a chunk with one small
//!   workgroup per group of state rows (same bits as the per-head kernel).
//! * [`attn`]: attention of a chunk with the paged store.
//! * [`plan`]: cutting a chunk into submissions below the time budget, with
//!   room for other work between two submissions.
//! * [`run`]: the forward pass of a chunk over a loaded model.
//! * [`coop`]: a second kernel family with cooperative matrices (FP16 inputs,
//!   FP32 sums), translated and checked, behind a capability check.
//! * [`mod@bench`]: rate measurements for the self test.

#[path = "prefill_attn.rs"]
pub mod attn;
#[path = "prefill_bench.rs"]
pub mod bench;
#[path = "prefill_gdpconv.rs"]
pub mod gdpconv;
#[path = "prefill_gdplag.rs"]
pub mod gdplag;
#[path = "prefill_gdpseq.rs"]
pub mod gdpseq;
#[path = "prefill_half.rs"]
pub mod half;
#[path = "prefill_index_coop.rs"]
pub mod index_coop;
#[path = "prefill_index_pick.rs"]
pub mod index_pick;
#[path = "prefill_gen.rs"]
pub mod kern;
#[path = "prefill_ops.rs"]
pub mod ops;
#[path = "prefill_plan.rs"]
pub mod plan;
#[path = "prefill_pmix.rs"]
pub mod pmix;
pub use crate::kvstore::prefill_kv::PageRun;
#[path = "prefill_coop.rs"]
pub mod coop;
#[path = "prefill_f16.rs"]
pub mod f16;
#[path = "prefill_run.rs"]
pub mod run;
