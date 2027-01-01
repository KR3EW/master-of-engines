//! Vulkan compute foundation of the MoE engine.
//!
//! * [`device`]: device selection, capability check list, buffers, pipelines,
//!   replay of recorded command sequences with time measurement.
//! * [`arena`]: buffers below 4 GiB with a layout plan that can spread one
//!   logical tensor over several buffers; upload modes that keep the hot path
//!   away from pages last written by the CPU.
//! * [`seq`]: planning of pre-recorded sequences: one submission is a short
//!   list of dispatches, split automatically at the time budget; dispatches
//!   run against the live count through a control buffer.
//! * [`kernelgen`], [`compile`], [`kernels`]: kernels generated from building
//!   blocks (format decoders, product skeletons, plan parameters), translated
//!   at run time and cached by key.
//! * [`dense`], [`expert`]: the host side of the first kernels.
//! * [`pack`], [`expert_ref`]: storage schemes and scalar CPU references.
//! * [`tune`]: grid search over plan parameters with a persistent store.
//! * [`kernel_choice`], [`choice_expert`]: which kernel variant runs per
//!   kernel kind and row stage (a tuning file or a device profile), and the
//!   expert stages of a variant.
//! * [`selftest`], [`synth`]: self test against the references, short
//!   measurements, synthetic data.
//! * [`pictures`]: vectors of pictures on the way into the text model.
//! * [`vision`]: the image encoder.
//! * [`selfcheck`]: what only the device of the profile can run, for `moe tune`.
//! * [`counters`]: weight bytes, dispatches, submissions and durations.
//!
//! Building needs neither a Vulkan device nor a shader compiler. At run
//! time, kernels need `glslc` (or a filled cache directory) and a device.

pub mod acceptance;
mod ahead;
pub mod arena;
pub mod attn;
pub mod attn_selftest;
/// Strict server submission audit.
pub mod audit;
pub mod backend;
mod block_head;
pub mod cache_list;
pub mod choice_expert;
pub mod compile;
pub mod counters;
pub mod decode_order;
pub mod dense;
pub mod device;
pub mod drivers;
pub mod error;
pub mod even_rows;
pub mod expert;
pub mod ffn;
pub mod fuse;
pub mod gdp;
pub mod guard;
pub mod hazard;
pub mod hazard_ranges;
pub mod head;
pub mod headroom;
pub mod indexer;
pub mod kernel_choice;
pub mod kernelgen;
pub mod kernels;
pub mod kvstore;
pub mod mathfn_attn;
pub mod matrix_rows;
pub mod model;
pub mod moe_block;
pub mod mtp;
pub mod norm;
pub mod null_driver;
mod pace;
pub mod pack;
pub mod pictures;
#[path = "prefill_mod.rs"]
pub mod prefill;
pub mod prompt_weights;
pub mod pvariant;
pub mod requires;
mod router_free;
pub mod selfcheck;
pub mod selftest;
pub mod seq;
pub mod spare;
/// Keeps the processor from falling asleep while the device computes.
pub mod stir;
pub mod store_format;
mod stretch;
pub mod synth;
pub mod trunk;
pub mod trunk_run;
pub mod trunk_selftest;
pub mod trunkgen;
pub mod tune;
pub mod validation;
#[path = "variant_mod.rs"]
pub mod variant;
#[path = "variant2_mod.rs"]
pub mod variant2;
#[path = "variant3_mod.rs"]
pub mod variant3;
#[path = "variant4_mod.rs"]
pub mod variant4;
#[path = "variant5_mod.rs"]
pub mod variant5;
#[path = "variant7_mod.rs"]
pub mod variant7;
#[path = "variant8_mod.rs"]
pub mod variant8;
pub mod vision;
pub mod weight_loads;

/// Scalar twin of the expert block (see [`moe_twin::expert`]).
pub use moe_twin::expert as expert_ref;
/// Deterministic elementary functions (see [`moe_twin::mathfn`]).
pub use moe_twin::mathfn;
/// Scalar twin of the trunk kernels (see [`moe_twin::trunk`]).
pub use moe_twin::trunk as trunk_ref;

pub use arena::{Arena, ArenaPlan, UploadMode};
pub use counters::{Counters, PassStats};
pub use device::{BufferId, Capabilities, DeviceConfig, Gpu, RunMode};
pub use error::{Error, Result};
pub use kernelgen::{KernelKey, RowPlan, WeightFormat};
pub use kernels::{CostModel, Kernels};
