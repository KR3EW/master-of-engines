//! Checkpoint readers and weight number formats.
//!
//! This crate is the bottom layer of the engine: it opens an original model checkpoint without
//! converting it, validates it, and gives typed, zero-copy access to every weight.
//!
//! # Layers
//!
//! 1. [`safetensors`]: strict reader for one safetensors file (header validation, memory map).
//! 2. [`catalog`]: several files as one name-to-tensor table with constant-time lookup.
//! 3. [`params`]: typed `params.json` of the Mistral checkpoint format and the block structure
//!    derived from it.
//! 4. [`numeric`]: scalar reference decoders and encoders for BF16, F16, F32, MXFP4 (E2M1 with
//!    E8M0 block scales) and FP8 (E4M3 with block scales).
//! 5. [`weights`]: a logical weight with its scale tensor, as raw bytes or decoded `f32`.
//! 6. [`mistral`]: the tensor naming scheme by role, and a checkpoint directory as one object.
//! 7. [`summary`]: statistics computed from headers alone.
//!
//! [`testing`] holds helpers that write small safetensors files and header-only placeholders.
//!
//! # Example
//!
//! ```no_run
//! use moe_format::mistral::{ExpertProj, LayerPart, MistralCheckpoint, Stack, TensorKey};
//!
//! # fn main() -> moe_format::Result<()> {
//! let checkpoint = MistralCheckpoint::open("/path/to/model")?;
//! let params = checkpoint.params();
//! println!("{} sublayers, {} experts", params.n_layers, params.moe.num_experts);
//!
//! // One embedding row, decoded.
//! let embedding = checkpoint.weight(&TensorKey::TokenEmbedding)?;
//! let mut row = vec![0f32; params.dim];
//! embedding.decode_rows_into(42, 1, &mut row)?;
//!
//! // A routed expert: raw packed MXFP4 bytes plus its block scales, straight from the mapping.
//! let layer = checkpoint.plan().moe_layers().next().unwrap();
//! let w1 = checkpoint.expert(Stack::Main, layer, 0, ExpertProj::W1)?;
//! let (packed, scales) = (w1.raw(), w1.scales().unwrap().raw());
//! assert_eq!(packed.len(), 16 * scales.len());
//!
//! // A router matrix by role.
//! let gate = checkpoint.layer(layer, LayerPart::RouterGate)?;
//! assert_eq!(gate.shape(), [params.moe.num_experts, params.dim]);
//! # Ok(())
//! # }
//! ```

#![deny(missing_docs)]

pub mod catalog;
pub mod error;
pub mod mistral;
pub mod numeric;
pub mod params;
pub mod readahead;
pub mod safetensors;
pub mod summary;
pub mod testing;
pub mod weights;

pub use catalog::{Catalog, TensorView};
pub use error::{Error, FormatError, HeaderError, Result};
pub use mistral::{MistralCheckpoint, TensorKey};
pub use params::ModelParams;
pub use safetensors::{Dtype, SafetensorsFile, TensorInfo};
pub use summary::Summary;
pub use weights::{WeightFormat, WeightView};
