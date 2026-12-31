//! Precision recipes, repacking of the dense trunk and the local pack cache.
//!
//! The routed experts of Mistral 5 Nano ship in 4 bits and stay as they are. The dense trunk and
//! the output head ship in BF16; this crate repacks them **once, locally** into compact block
//! formats and stores the result in a cache file next to the model. What gets which format is a
//! [`Recipe`]: plain data with a stable hash. Recipes are distributed, weights never are.
//!
//! - [`recipe`]: recipes, tensor classes, the built-in recipes `exact`, `dense8-v0`,
//!   `close-v0`, `near-v0`, `fast-v1`, `fast-v0`;
//! - [`mod@format`]: the target formats and their exact byte layout;
//! - [`codec`]: encoders and decoders (vendor FP8 grid, block-scaled integers, MXFP4);
//! - [`key`]: the cache key (recipe hash, source fingerprints, format and codec revision);
//! - [`pack`]: planning from headers alone, parallel packing, atomic writing;
//! - [`cache`]: validated, memory-mapped reading;
//! - [`sources`]: whether a cache was made from the weights that are there now;
//! - [`report`]: error measures per tensor, class and recipe.
//!
//! The file format is described in `docs/formats/pack-cache.md`.
//!
//! ```no_run
//! use moe_format::MistralCheckpoint;
//! use moe_pack::{PackCache, PackOptions, Recipe, pack_checkpoint};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let checkpoint = MistralCheckpoint::open("/path/to/model")?;
//! let recipe = Recipe::exact();
//! let outcome = pack_checkpoint(&checkpoint, &recipe, "/path/to/model", &PackOptions::default())?;
//! let cache = PackCache::open("/path/to/model", &recipe, &outcome.key)?;
//! let weight = cache.tensor("layers.1.ffn.ffn.w1.weight").ok_or("not packed")?;
//! let values = weight.decode_f32()?;
//! # let _ = values;
//! # Ok(())
//! # }
//! ```

mod blocks;
pub mod cache;
pub mod check;
pub mod codec;
pub mod digest;
pub mod error;
pub mod feedback;
pub mod format;
pub mod key;
pub mod lanes;
pub mod pack;
pub mod recipe;
pub mod report;
pub mod sources;
pub mod tidy;

pub use cache::{PackCache, PackedTensor};
pub use codec::{CODEC_REVISION, ScaleSearch};
pub use digest::{Digest, FingerprintMode, SourceFingerprint};
pub use error::{CacheError, Error, Result};
pub use feedback::Feedback;
pub use format::{Layout, PackFormat};
pub use key::{CacheKey, FORMAT_VERSION};
pub use pack::{
    PackOptions, PackOutcome, PackPlan, Planes, PlanesFor, Ready, effective_weights,
    pack_checkpoint, pack_checkpoint_with, pack_tensor_planes, recipe_format,
};
pub use recipe::{Recipe, Rule, Selector, TensorClass};
pub use report::{ErrorStats, RecipeReport, TensorReport};
