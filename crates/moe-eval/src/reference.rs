//! The scalar reference backend of `moe-ref` as one side of a comparison (feature `reference`).
//!
//! A side is the model directory plus a weight source: the checkpoint read the way the model
//! vendor's reference reads it (tier `exact`), a precision recipe of `moe-pack` (the weights
//! are packed in memory and decoded again), or a pack cache file built from the checkpoint.
//! The computation is the same in every case; only the weights differ, so the deviation of a
//! recipe from `exact` is the measured cost of that recipe.

use std::path::{Path, PathBuf};

use moe_format::MistralCheckpoint;
use moe_pack::{CacheKey, PackCache, Recipe};
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};

use crate::describe::{Approximation, FileRef, ModelInfo, SideInfo};
use crate::error::{Error, Result};

/// Name of the engine in result files.
pub const ENGINE: &str = "moe";
/// Name of the backend in result files.
pub const BACKEND: &str = "ref-scalar";
/// Name of the approximation switch a lossy recipe sets.
pub const RECIPE_SWITCH: &str = "trunk-precision-recipe";

/// Where the weights of a side come from.
#[derive(Clone, Debug)]
pub enum WeightSpec {
    /// A precision recipe (built in, or read from a JSON file). Recipe `exact` is the checkpoint
    /// on the FP8 grid of the vendor, read directly without packing.
    Recipe(Recipe),
    /// A pack cache file (its first part) built from the checkpoint.
    Cache(PathBuf),
}

impl WeightSpec {
    /// `exact`, `dense8-v0`, `fast-v0` (the built-in recipes), a recipe file (`*.json`) or a
    /// pack cache file.
    pub fn parse(spec: &str) -> Result<Self> {
        if let Some(recipe) = Recipe::builtin(spec) {
            return Ok(WeightSpec::Recipe(recipe));
        }
        let path = Path::new(spec);
        if !path.is_file() {
            return Err(Error::Config(format!(
                "`{spec}` is neither a built-in recipe (exact, dense8-v0, fast-v0) nor a file"
            )));
        }
        if path.extension().is_some_and(|e| e == "json") {
            let json = std::fs::read_to_string(path).map_err(|e| Error::io("reading recipe", e))?;
            let recipe = Recipe::from_json(&json)
                .map_err(|e| Error::Config(format!("recipe {spec}: {e}")))?;
            return Ok(WeightSpec::Recipe(recipe));
        }
        Ok(WeightSpec::Cache(path.to_path_buf()))
    }

    /// Whether these are the weights of tier `exact`.
    pub fn is_exact(&self) -> bool {
        matches!(self, WeightSpec::Recipe(r) if r.hash() == Recipe::exact().hash())
    }
}

/// A loaded side: the backend and its description for the result file.
pub struct LoadedSide {
    /// The backend.
    pub backend: RefBackend,
    /// Engine, tier, recipe and approximation switches.
    pub info: SideInfo,
    /// Bytes of dense weights the model holds on the heap.
    pub heap_weight_bytes: u64,
}

/// `name hash` of a recipe, the value of its approximation switch.
pub fn recipe_label(recipe: &Recipe) -> String {
    format!("{} {}", recipe.name, recipe.hash().short())
}

/// The description of a side with the given recipe.
pub fn side_info(recipe: &Recipe, cache: bool) -> SideInfo {
    let exact = recipe.hash() == Recipe::exact().hash();
    let label = recipe_label(recipe);
    SideInfo {
        engine: ENGINE.to_string(),
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        backend: BACKEND.to_string(),
        tier: if exact { "exact" } else { "fast" }.to_string(),
        recipe: if cache {
            format!("{label} (pack cache)")
        } else {
            label.clone()
        },
        approximations: if exact {
            Vec::new()
        } else {
            vec![Approximation {
                name: RECIPE_SWITCH.to_string(),
                value: label,
            }]
        },
    }
}

/// Loads the model directory with the given weights.
pub fn load_side(model_dir: &Path, spec: &WeightSpec) -> Result<LoadedSide> {
    let fail = |e: moe_ref::Error| Error::Config(format!("loading {}: {e}", model_dir.display()));
    let (model, info) = match spec {
        WeightSpec::Recipe(recipe) if spec.is_exact() => (
            RefModel::load_from(model_dir, WeightSource::Checkpoint(WeightMode::Fp8))
                .map_err(fail)?,
            side_info(recipe, false),
        ),
        WeightSpec::Recipe(recipe) => (
            RefModel::load_from(model_dir, WeightSource::Recipe(recipe)).map_err(fail)?,
            side_info(recipe, false),
        ),
        WeightSpec::Cache(path) => {
            let cache = PackCache::open_path(path)
                .map_err(|e| Error::Config(format!("pack cache {}: {e}", path.display())))?;
            let checkpoint = MistralCheckpoint::open(model_dir)
                .map_err(|e| Error::Config(format!("{}: {e}", model_dir.display())))?;
            let key =
                CacheKey::for_checkpoint(&checkpoint, cache.recipe(), cache.key().fingerprint_mode)
                    .map_err(|e| Error::Config(format!("cache key: {e}")))?;
            cache.check_key(&key).map_err(|e| {
                Error::Config(format!(
                    "pack cache {} does not belong to this checkpoint: {e}",
                    path.display()
                ))
            })?;
            let info = side_info(cache.recipe(), true);
            let model =
                RefModel::load_from(model_dir, WeightSource::Cache(&cache)).map_err(fail)?;
            (model, info)
        }
    };
    let heap_weight_bytes = model.heap_weight_bytes();
    Ok(LoadedSide {
        backend: RefBackend::new(model),
        info,
        heap_weight_bytes,
    })
}

/// The files of a model directory with their hashes: `params.json`, `tekken.json` and every
/// `*.safetensors` file, by name. Hashing reads every byte (tens of gigabytes for a real
/// model).
pub fn model_info(dir: &Path, id: &str) -> Result<ModelInfo> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| Error::io(format!("listing {}", dir.display()), e))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().is_file())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            name == "params.json" || name == "tekken.json" || name.ends_with(".safetensors")
        })
        .collect();
    names.sort();
    if !names.iter().any(|n| n.ends_with(".safetensors")) {
        return Err(Error::Config(format!(
            "{} holds no .safetensors file",
            dir.display()
        )));
    }
    let files = names
        .iter()
        .map(|name| FileRef::of_file(&dir.join(name)))
        .collect::<Result<Vec<_>>>()?;
    Ok(ModelInfo {
        id: id.to_string(),
        files,
    })
}
