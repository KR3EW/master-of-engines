//! Loading a model directory for `generate` and `serve`.

use std::path::Path;

use moe_engine::{EngineConfig, Policy};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_tokenizer::Tekken;

/// Context length used when params.json names none.
const DEFAULT_CONTEXT: u32 = 32_768;

/// Everything `generate` and `serve` need from a model directory.
pub struct Loaded {
    pub backend: RefBackend,
    pub tokenizer: Tekken,
    pub context_length: u32,
    pub model_id: String,
}

/// Checks that `dir` holds every file a model needs before anything is loaded, and names all
/// that are missing: `params.json`, `tekken.json` and the weights (`consolidated*.safetensors`
/// or other `.safetensors` files; with shard names, every shard).
pub fn check_dir(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Err(format!(
            "model directory {} does not exist or is not a directory",
            dir.display()
        ));
    }
    let mut missing = Vec::new();
    for name in ["params.json", "tekken.json"] {
        if !dir.join(name).is_file() {
            missing.push(name.to_owned());
        }
    }
    if let Err(error) = moe_format::catalog::find_weight_files(dir) {
        missing.push(match error {
            moe_format::Error::Layout { message, .. } if message.contains("no .safetensors") => {
                "the weights (consolidated*.safetensors)".to_owned()
            }
            moe_format::Error::Layout { message, .. } => format!("weights: {message}"),
            other => format!("weights: {other}"),
        });
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "model directory {} is incomplete, missing: {}",
            dir.display(),
            missing.join(", ")
        ))
    }
}

/// Opens the checkpoint and the tokenizer in `dir`. Every failure names the path.
pub fn load(dir: &Path, model_id: Option<&str>) -> Result<Loaded, String> {
    check_dir(dir)?;
    let model = RefModel::load(dir, WeightMode::Fp8)
        .map_err(|e| format!("cannot load the model in {}: {e}", dir.display()))?;
    let tekken = dir.join("tekken.json");
    let tokenizer = Tekken::from_file(&tekken)
        .map_err(|e| format!("cannot load the tokenizer {}: {e}", tekken.display()))?;
    let context_length = std::fs::read(dir.join("params.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|params| params.get("max_position_embeddings")?.as_u64())
        .map_or(DEFAULT_CONTEXT, |n| u32::try_from(n).unwrap_or(u32::MAX));
    let model_id = match model_id {
        Some(id) => id.to_owned(),
        None => dir
            .canonicalize()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "moe".to_owned()),
    };
    Ok(Loaded {
        backend: RefBackend::new(model),
        tokenizer,
        context_length,
        model_id,
    })
}

/// Parses a draft setting: `gate`, `off`, `all` or a fixed depth.
pub fn parse_draft(value: &str) -> Result<Policy, String> {
    match value.trim() {
        "gate" => Ok(Policy::Gate),
        "off" | "0" => Ok(Policy::Off),
        "all" => Ok(Policy::All),
        other => other
            .parse::<usize>()
            .map(Policy::FixedDepth)
            .map_err(|_| format!("draft: expected gate, off, all or a depth, got {other:?}")),
    }
}

/// Engine settings for a loaded model.
pub fn engine_config(loaded: &Loaded, draft: Policy) -> EngineConfig {
    EngineConfig {
        model_id: loaded.model_id.clone(),
        context_length: loaded.context_length,
        eos: loaded.tokenizer.eos_id().into_iter().collect(),
        draft,
        backend_name: "moe-ref (scalar CPU reference)".to_owned(),
        // The engine takes the vendor's recommendation from the model description.
        recommended_sampling: None,
        ..EngineConfig::default()
    }
}
