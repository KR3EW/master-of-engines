//! Kernel variants for the search on the target device.
//!
//! The standard kernels of [`crate::kernelgen`] stay as they are. Every
//! variant here is a complete alternative for one kernel family (the routed
//! expert block, the dense row product), with
//!
//! * its GLSL source per measurement mode ([`rig::Mode`]: the full kernel,
//!   and the counter-probes "launch only", "load only", "compute only"),
//! * the order of summation it uses: either the one of the standard kernel
//!   (the variant is a drop-in replacement, bit for bit) or a new, fixed one
//!   with its own scalar twin in [`moe_twin::variant`],
//! * a host-side replay of every buffer index the kernel computes
//!   ([`rig::Span`]), checked against the buffer sizes before anything is
//!   submitted.
//!
//! [`rig`] runs such passes with the safety rules of the search (short
//! submissions, growth by at most a factor of two, an abort limit, a memory
//! ledger); [`stats`] asks the driver for the statistics of a pipeline
//! (instruction count, registers) where the driver offers them.

#[path = "variant_dense.rs"]
pub mod dense;
#[path = "variant_expert.rs"]
pub mod expert;
#[path = "variant_rig.rs"]
pub mod rig;
#[path = "variant_search.rs"]
pub mod search;
#[path = "variant_spirv.rs"]
pub mod spirv;
#[path = "variant_stats.rs"]
pub mod stats;
