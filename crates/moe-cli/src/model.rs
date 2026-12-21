//! Loading a model directory for `generate` and `serve`.

use std::path::{Path, PathBuf};

use moe_engine::{Engine, EngineConfig, Policy};
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};
use moe_tokenizer::Tekken;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::model::{LoadOptions, Precision};

/// Context length used when params.json names none.
const DEFAULT_CONTEXT: u32 = 32_768;

/// Context length of the Vulkan backend unless `--max-context` says
/// otherwise (the kernels of the attention are built for it).
pub const VULKAN_CONTEXT: u32 = 8192;

/// Which backend computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendKind {
    /// Vulkan when a suitable device (and a shader compiler or a kernel cache) is there,
    /// otherwise the reference, with a note on stderr.
    Auto,
    /// The scalar CPU reference: exact and slow.
    Reference,
    /// The Vulkan backend; fails if there is no suitable device.
    Vulkan,
}

/// Backend settings shared by `generate` and `serve`.
#[derive(clap::Args, Clone, Debug)]
pub struct BackendArgs {
    /// Backend: auto (Vulkan if a suitable device is present, else the reference), reference
    /// or vulkan.
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    /// Storage of the dense weights: exact (the vendor's reading), bf16 (as stored), fast-v0,
    /// dense8-v0, or a precision recipe file (.json). Both backends compute with the same
    /// weights for the same tier.
    #[arg(long, default_value = "exact")]
    pub tier: String,
    /// Largest context of a conversation on the Vulkan backend (tokens).
    #[arg(long, default_value_t = VULKAN_CONTEXT)]
    pub max_context: u32,
    /// Kernel cache directory of the Vulkan backend (default: MOE_VK_CACHE_DIR); with a filled
    /// cache no shader compiler is needed.
    #[arg(long)]
    pub kernel_cache: Option<PathBuf>,
    /// Prompt tokens read per chunk (default: what the backend prefers; 2048 on the Vulkan
    /// backend, 64 on the reference). Larger chunks read the experts fewer times per token; a
    /// prompt is read in short steps either way, so other conversations keep writing.
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    /// Vulkan backend: a device submission that runs longer than this many seconds stops the
    /// backend with a safety stop.
    #[arg(long, default_value_t = 1.0)]
    pub abort_after: f64,
    /// Vulkan backend: longest wait for a submission in seconds; a device that does not answer
    /// in this time is treated as lost.
    #[arg(long, default_value_t = 20.0)]
    pub fence_timeout: f64,
    /// Vulkan backend with a recipe tier (fast-v0, dense8-v0, a recipe file): take the packed
    /// weights from the `moe-pack` cache file of this checkpoint and recipe in this directory
    /// instead of packing them while loading; without one, pack the checkpoint into it first.
    #[arg(long)]
    pub pack_cache: Option<PathBuf>,
    /// Vulkan backend: kernel variants per kernel kind and row stage: `device` (the built-in
    /// choice for the device), `standard`, `radeon-8060s`, `radeon-8060s-g128`, or a tuning file (.json). The
    /// kernel generations in use are part of the backend name.
    #[arg(long, default_value = "device")]
    pub kernel_tuning: String,
    /// Vulkan backend: draw MTP draft tokens from the draft short list of a conversation (frequent
    /// tokens plus the tokens of the conversation) instead of the whole vocabulary: `on`, `off`
    /// or `auto` (on for the packed tiers, off for `exact` and `bf16`). The output is the same
    /// either way; the list only changes how often drafts are accepted.
    #[arg(long, default_value = "auto")]
    pub draft_shortlist: String,
    /// Vulkan backend: GPU timestamps between the parts of every pass (expert kernels, MoE rest,
    /// GDP, dense feed-forward, attention, head, MTP, draft step); the seconds per part, summed
    /// since the start, go to this JSON file after every pass.
    #[arg(long)]
    pub gpu_timestamps: Option<PathBuf>,
}

/// A loaded backend of either kind.
pub enum AnyBackend {
    /// The CPU reference.
    Reference(Box<RefBackend>),
    /// The Vulkan backend.
    Vulkan(Box<VkBackend>),
}

impl AnyBackend {
    /// Starts the engine on this backend.
    pub fn start(self, config: EngineConfig) -> std::io::Result<Engine> {
        match self {
            AnyBackend::Reference(b) => Engine::start(*b, config),
            AnyBackend::Vulkan(b) => Engine::start(*b, config),
        }
    }
}

/// Everything `generate` and `serve` need from a model directory.
pub struct Loaded {
    pub backend: AnyBackend,
    /// `--prefill-chunk`, if given.
    pub prefill_chunk: Option<usize>,
    pub backend_name: String,
    pub vulkan: bool,
    pub tokenizer: Tekken,
    pub context_length: u32,
    pub model_id: String,
}

/// The weights of a tier: `None` for the vendor's reading, a recipe otherwise; `bf16` is the
/// stored reading.
fn tier(name: &str) -> Result<(Option<moe_pack::Recipe>, bool), String> {
    match name {
        "exact" => Ok((None, false)),
        "bf16" | "as-stored" => Ok((None, true)),
        file if file.ends_with(".json") => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("--tier: {e}"))?;
            let r = moe_pack::Recipe::from_json(&text).map_err(|e| format!("--tier: {e}"))?;
            Ok((Some(r), false))
        }
        other => moe_pack::Recipe::builtin(other)
            .map(|r| (Some(r), false))
            .ok_or_else(|| {
                format!("unknown tier `{other}` (exact, bf16, fast-v0, dense8-v0 or a recipe file)")
            }),
    }
}

/// Why the Vulkan backend cannot run here, or `None` if a device and a way to the kernels
/// (shader compiler or kernel cache) are present.
fn vulkan_unusable(cache: &Option<PathBuf>) -> Option<String> {
    let devices = match moe_vk::device::probe() {
        Ok(d) => d,
        Err(e) => return Some(format!("no Vulkan device ({e})")),
    };
    let usable = devices
        .iter()
        .any(|c| c.device_type != "CPU" && c.missing_required().is_empty());
    if !usable {
        return Some("no suitable Vulkan device".into());
    }
    if cache.is_none() && !moe_vk::Kernels::new(None).compiler.glslc_available() {
        return Some("no shader compiler (glslc) and no kernel cache".into());
    }
    None
}

fn load_vulkan(dir: &Path, args: &BackendArgs, context: u32) -> Result<VkBackend, String> {
    if !(args.abort_after > 0.0 && args.abort_after <= 60.0) {
        return Err("--abort-after must be in (0, 60] seconds".into());
    }
    let (recipe, as_stored) = tier(&args.tier)?;
    let precision = if as_stored {
        Precision::as_stored()
    } else {
        Precision {
            name: args.tier.clone(),
            classes: Vec::new(),
        }
    };
    let cache = args.kernel_cache.clone().or_else(|| {
        std::env::var_os("MOE_VK_CACHE_DIR")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
    });
    let opts = VkOptions {
        load: LoadOptions {
            precision,
            recipe,
            pack_cache: args.pack_cache.clone(),
            write_pack_cache: args.pack_cache.is_some(),
            ..LoadOptions::default()
        },
        device: moe_vk::DeviceConfig {
            pipeline_cache_file: cache.as_ref().map(|d| d.join("pipelines.bin")),
            abort_s: args.abort_after,
            fence_timeout_s: args.fence_timeout,
            ..moe_vk::DeviceConfig::default()
        },
        cache_dir: cache,
        max_context: context,
        // Write passes of at most 64 rows; prompts go through the prefill path in chunks of
        // `prefill_chunk` rows, and the engine keeps a few conversations.
        max_pass_rows: 64,
        max_conversations: 8,
        max_checkpoints: 8,
        prefill_chunk: args
            .prefill_chunk
            .map_or(VkOptions::default().prefill_chunk, |n| {
                u32::try_from(n)
                    .unwrap_or(u32::MAX)
                    .clamp(1, context.max(1))
            }),
        draft_shortlist: shortlist_on(&args.draft_shortlist, &args.tier)?,
        gpu_timestamps: args.gpu_timestamps.is_some(),
        gpu_times_file: args.gpu_timestamps.clone(),
        kernels: moe_vk::kernel_choice::KernelTuning::from_arg(&args.kernel_tuning)
            .map_err(|e| format!("--kernel-tuning: {e}"))?,
        ..VkOptions::default()
    };
    VkBackend::open(dir, opts).map_err(|e| e.to_string())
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

/// Opens the checkpoint and the tokenizer in `dir` on the chosen backend. Every failure names
/// the path.
pub fn load(dir: &Path, model_id: Option<&str>, args: &BackendArgs) -> Result<Loaded, String> {
    check_dir(dir)?;
    let cache = args.kernel_cache.clone().or_else(|| {
        std::env::var_os("MOE_VK_CACHE_DIR")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
    });
    let use_vulkan = match args.backend {
        BackendKind::Reference => false,
        BackendKind::Vulkan => true,
        BackendKind::Auto => match vulkan_unusable(&cache) {
            None => true,
            Some(why) => {
                eprintln!("moe: {why}; using the CPU reference backend");
                false
            }
        },
    };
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
    let (backend, backend_name, context_length) = if use_vulkan {
        let context = context_length.min(args.max_context);
        let vk = load_vulkan(dir, args, context).map_err(|e| {
            format!(
                "cannot load the model in {} on the Vulkan backend: {e}",
                dir.display()
            )
        })?;
        let name = format!(
            "moe-vk (Vulkan, {}, tier {}, kernels {}: {})",
            vk.gpu().caps().device_name,
            args.tier,
            vk.kernel_tuning().name,
            vk.kernel_generations().summary()
        );
        (AnyBackend::Vulkan(Box::new(vk)), name, context)
    } else {
        let (recipe, as_stored) = tier(&args.tier)?;
        let source = match &recipe {
            Some(r) => WeightSource::Recipe(r),
            None if as_stored => WeightSource::Checkpoint(WeightMode::Bf16),
            None => WeightSource::Checkpoint(WeightMode::Fp8),
        };
        let model = RefModel::load_from(dir, source)
            .map_err(|e| format!("cannot load the model in {}: {e}", dir.display()))?;
        let name = if args.tier == "exact" {
            "moe-ref (scalar CPU reference)".to_owned()
        } else {
            format!("moe-ref (scalar CPU reference, tier {})", args.tier)
        };
        (
            AnyBackend::Reference(Box::new(RefBackend::new(model))),
            name,
            context_length,
        )
    };
    let tekken = dir.join("tekken.json");
    let tokenizer = Tekken::from_file(&tekken)
        .map_err(|e| format!("cannot load the tokenizer {}: {e}", tekken.display()))?;
    Ok(Loaded {
        backend,
        prefill_chunk: args.prefill_chunk,
        backend_name,
        vulkan: use_vulkan,
        tokenizer,
        context_length,
        model_id,
    })
}

/// Free memory where the backend keeps the state of conversations, in bytes, and where the
/// number comes from: the device's free memory after loading (Vulkan), else the memory the
/// operating system reports as available. `None` if it cannot be read.
pub fn free_state_memory(loaded: &Loaded) -> Option<(u64, &'static str)> {
    match &loaded.backend {
        AnyBackend::Vulkan(vk) => {
            let (room, _) = moe_vk::model::device_room(vk.gpu());
            Some((room, "free device memory after loading"))
        }
        AnyBackend::Reference(_) => host_available().map(|b| (b, "available host memory")),
    }
}

/// Memory the operating system reports as available: `MemAvailable` on Linux, free plus
/// inactive pages (`vm_stat`) on macOS.
fn host_available() -> Option<u64> {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let kib = meminfo
            .lines()
            .find(|l| l.starts_with("MemAvailable:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()?;
        return Some(kib * 1024);
    }
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("vm_stat").output().ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        let page = text
            .lines()
            .next()?
            .split("page size of ")
            .nth(1)?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?;
        let pages = |name: &str| -> Option<u64> {
            text.lines()
                .find(|l| l.starts_with(name))?
                .split(':')
                .nth(1)?
                .trim()
                .trim_end_matches('.')
                .parse::<u64>()
                .ok()
        };
        return Some((pages("Pages free")? + pages("Pages inactive").unwrap_or(0)) * page);
    }
    None
}

/// Parses a byte count: digits with an optional suffix K, M, G or T (powers of 1024).
pub fn parse_bytes(value: &str) -> Result<u64, String> {
    let v = value.trim();
    let (digits, shift) = match v.char_indices().last() {
        Some((i, 'K' | 'k')) => (&v[..i], 10),
        Some((i, 'M' | 'm')) => (&v[..i], 20),
        Some((i, 'G' | 'g')) => (&v[..i], 30),
        Some((i, 'T' | 't')) => (&v[..i], 40),
        _ => (v, 0),
    };
    digits
        .trim()
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1u64 << shift))
        .ok_or_else(|| format!("expected a byte count like 512M or 8G, got {value:?}"))
}

/// Whether MTP drafts come from the draft short list: `on`, `off`, or `auto` (on for the
/// packed tiers, where it was measured to raise the acceptance, off for `exact` and `bf16`).
pub fn shortlist_on(value: &str, tier: &str) -> Result<bool, String> {
    match value.trim() {
        "on" => Ok(true),
        "off" => Ok(false),
        "auto" => Ok(!matches!(tier, "exact" | "bf16" | "as-stored")),
        other => Err(format!(
            "draft short list: expected on, off or auto, got {other:?}"
        )),
    }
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
        backend_name: loaded.backend_name.clone(),
        // The Vulkan backend computes more than eight rows of a pass only as one chain per
        // conversation; the engine keeps its bundles within that.
        max_rows_per_pass: if loaded.vulkan {
            8
        } else {
            EngineConfig::default().max_rows_per_pass
        },
        // The engine takes the vendor's recommendation from the model description.
        recommended_sampling: None,
        // 0: the backend's preference.
        prefill_chunk: loaded.prefill_chunk.unwrap_or(0),
        ..EngineConfig::default()
    }
}
