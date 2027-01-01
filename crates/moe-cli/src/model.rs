//! Loading a model directory for `generate` and `serve`.

use std::path::{Path, PathBuf};

use moe_engine::{Engine, EngineConfig, Policy};
use moe_format::MistralCheckpoint;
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

/// Which weights read prompts.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptWeights {
    /// The packed ones, as for writing.
    #[default]
    Packed,
    /// Those of the checkpoint.
    Original,
}

/// Backend settings shared by `generate` and `serve`.
#[derive(clap::Args, Clone, Debug)]
pub struct BackendArgs {
    /// A measured preset (radeon-8060s) or a profile JSON file.
    #[arg(long)]
    pub device_profile: Option<String>,
    #[arg(skip)]
    pub profile: Option<crate::profile::Profile>,
    /// The profile with the switches of `moe serve --tuned` or `--ready-switches`, in place of the
    /// built-in one.
    #[arg(skip)]
    pub tuned: Option<String>,
    /// Conversations written at the same time: 1, 2, 4 or 8. Each may be `--max-context`
    /// tokens long; the memory plan counts all of them. Default: 1 with a device profile, else
    /// what the engine takes. More than one is for `moe serve` on the Vulkan backend.
    #[arg(long, value_parser = parse_users)]
    pub users: Option<u32>,
    /// Finished conversations to hold for exact reuse (`moe serve --hold`).
    #[arg(skip)]
    pub hold: Option<u32>,
    /// Backend: auto (Vulkan if a suitable device is present, else the reference), reference
    /// or vulkan.
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendKind,
    /// Storage of the dense weights: exact (the vendor's reading), bf16 (as stored), fast-v0,
    /// close-v0, dense8-v0, or a precision recipe file (.json). Both backends compute with the same
    /// weights for the same tier.
    #[arg(
        long,
        default_value = "exact",
        default_value_if("device_profile", clap::builder::ArgPredicate::IsPresent, "fast-v0")
    )]
    pub tier: String,
    /// Largest context of a conversation on the Vulkan backend (tokens).
    #[arg(long, default_value_t = VULKAN_CONTEXT, default_value_if("device_profile", clap::builder::ArgPredicate::IsPresent, "24576"))]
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
    /// Verify up to this many rows per pass while the output repeats the conversation (edited
    /// code, corrected or quoted text); 0: off. The output is the same either way. At most the
    /// widest writing pass of the backend: 8 on the Vulkan backend. Default: what the device
    /// profile says, else 0.
    #[arg(long, value_parser = parse_copy_rows)]
    pub copy_rows: Option<usize>,
    /// Verify long copies in blocks of up to 128 tokens on the prompt path, for one
    /// conversation that writes alone. Much faster for long unchanged passages. **Can change
    /// single tokens**: the prompt path rounds differently (see docs/device-profile.md).
    /// Needs copied rows.
    #[arg(long)]
    pub copy_blocks: bool,
    /// While copying, propose a change again where the conversation has the same tokens: a
    /// renamed word, a field added to every entry. The output is the same either way. Needs
    /// copied rows.
    #[arg(long)]
    pub copy_edits: bool,
    /// Leave out the step of the draft head where the text so far already names the next
    /// token with a learned rate of at least 75 percent. The output is the same either way.
    #[arg(long)]
    pub sure_source: bool,
    /// Keep drafting from the short list and the panel of frequent tokens whatever share of
    /// the text is missing from the list. For profiles with a draft panel. The output is the
    /// same either way.
    #[arg(long)]
    pub keep_shortlist: bool,
    /// Largest number of rows of a write pass (default 64). Prompts the prefill path does not
    /// take (for example with a kernel tuning whose expert kernels the prefill path lacks) are
    /// read through the write path in chunks of this many rows.
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub max_pass_rows: u32,
    /// Vulkan backend: a device submission that runs longer than this many seconds stops the
    /// backend with a safety stop.
    #[arg(long, default_value_t = 0.3)]
    pub abort_after: f64,
    #[arg(long, hide = true)]
    pub first_use_abort_after: Option<f64>,
    /// Vulkan backend: longest wait for a submission in seconds; a device that does not answer
    /// in this time is treated as lost.
    #[arg(long, default_value_t = 0.3)]
    pub fence_timeout: f64,
    /// Vulkan backend: the planning target per device submission in seconds; the planners cut
    /// passes and prefill chunks so that a submission is estimated to take at most about half
    /// of it. Keep it well below `--abort-after`: estimates can be off by more than half.
    #[arg(long, default_value_t = 0.3)]
    pub budget: f64,
    /// Vulkan backend with a recipe tier (fast-v0, dense8-v0, a recipe file): take the packed
    /// weights from the `moe-pack` cache file of this checkpoint and recipe in this directory
    /// instead of packing them while loading; without one, pack the checkpoint into it first.
    #[arg(long)]
    pub pack_cache: Option<PathBuf>,
    /// Notice damaged weight files: compare what is read of them with checksums before anything
    /// is computed. The first start also compares whole files with the checksums they were
    /// published with, if `SHA256SUMS` or the Hugging Face client left them beside the files.
    /// The sums are kept (about 300 KB) in the directory of `--pack-cache`, or in
    /// `$XDG_CACHE_HOME/moe` or `~/.cache/moe`. `moe check` does the same without a device.
    #[arg(long)]
    pub check_weights: bool,
    /// How close the answers are to the original model. `fast` (the default with
    /// `--device-profile`): rounded for the inputs they get, with more bits for the two matrices
    /// around the experts, 50 MB more per pass than `plain`. `near`: closer, with more bits in the
    /// recurrent layers, for about a tenth more bytes per token. `close`: closer still, for about
    /// an eighth more. `plain`: rounded without looking at inputs, the answers of 0.2.0 to 0.2.5;
    /// needs no file. The others need a file of 3 to 4 GB, made once on this machine: by
    /// `moe prepare`, or by `moe serve`, which starts at once with `plain`, makes it while it is
    /// idle and uses it from the next start on; other commands make it first if the option is
    /// named. It stays in the directory of `--pack-cache`, or in `$XDG_CACHE_HOME/moe` or
    /// `~/.cache/moe`.
    #[arg(long, value_enum)]
    pub accuracy: Option<crate::calibrate::Accuracy>,
    /// The rounding of `--accuracy` for the recipe of `--tier`, whatever it is.
    #[arg(long, hide = true, conflicts_with = "accuracy")]
    pub calibrate: bool,
    /// Weights that read prompts. `packed` (the default): those that write the answers. `original`:
    /// those of the published files, rounded once to FP16; answers get closer to the original model
    /// at the same speed and memory (docs/accuracy.md), the start reads about 7 GB more. Changes
    /// the answers. Needs `--device-profile`, not with `--grow-context`.
    #[arg(long, value_enum, default_value = "packed")]
    pub prompt_weights: PromptWeights,
    /// The weights chosen for `accuracy` or `calibrate`, in place of the recipe of the tier.
    #[arg(skip)]
    pub packed: Option<crate::calibrate::Packed>,
    /// Vulkan backend: kernel variants per kernel kind and row stage: `device` (the built-in
    /// choice for the device), `standard`, `radeon-8060s`, `radeon-8060s-g128`, or a tuning file (.json). The
    /// kernel generations in use are part of the backend name.
    #[arg(long, default_value = "device")]
    pub kernel_tuning: String,
    /// Vulkan backend: screen the output matrix. Tokens that provably cannot win are not computed
    /// exactly; the drawn tokens are the same. Needs a file made from this checkpoint and recipe
    /// (0.5 GB) in this directory; without a directory in `$XDG_CACHE_HOME/moe` or `~/.cache/moe`.
    /// If it is missing or damaged, `moe serve` starts without it, makes it while nobody asks for
    /// anything and uses it from the next start on. Needs subgroups of 64 lanes. `off`: not, also
    /// where the device profile has it on.
    #[arg(long, value_name = "DIR", num_args = 0..=1, default_missing_value = "auto")]
    pub head_screen: Option<PathBuf>,
    /// The checked file of `head_screen`.
    #[arg(skip)]
    pub screen: Option<std::sync::Arc<moe_vk::head::screen::ScreenData>>,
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
    /// Read pictures in user and tool messages. Loads the image encoder of the checkpoint beside
    /// the text model, which takes about 4 GB more; without this option it takes nothing.
    /// `exact` stays within about 0.03 % of 32-bit arithmetic, `fast` within about 0.3 % in
    /// less than two thirds of the time.
    #[arg(long, value_name = "FORM", num_args = 0..=1, default_missing_value = VISION_DEFAULT,
          value_parser = ["exact", "fast"])]
    pub vision: Option<String>,
    /// Vulkan backend: give conversations memory as they grow, up to `--max-context` tokens,
    /// instead of planning for the longest context at the start. Needs sparse buffers.
    #[arg(long)]
    pub grow_context: bool,
    /// With `--grow-context`: most tokens of all conversations together. Without it the free
    /// memory is the limit, and the start log says how many conversations fit.
    #[arg(long, value_name = "TOKENS", requires = "grow_context")]
    pub total_context: Option<u32>,
    /// With `--grow-context`: number format in which conversations are kept (default: that of
    /// the device profile). `f32` keeps what was computed; `f16` takes half the memory, `fp8`,
    /// the storage format of the vendor's reference, about a quarter. Both round, so tokens
    /// can differ from `f32`.
    #[arg(long, value_name = "FORMAT", value_parser = moe_vk::kvstore::StorePrecision::NAMES,
          requires = "grow_context")]
    pub conversation_format: Option<String>,
    /// With `--grow-context`: bytes of the machine that stay available to everything else.
    /// Idle conversations are closed when less is left.
    #[arg(long, value_parser = parse_bytes, default_value = "16G", requires = "grow_context")]
    pub keep_free: u64,
    /// With `--grow-context`: after this many seconds without a request the buffers for reading
    /// prompts go back; the next prompt builds them again. Conversations stay. 0: never.
    #[arg(long, value_name = "SECONDS", default_value_t = 45)]
    pub idle_release: u64,
    /// With `--grow-context`: the block that proposes drafts keeps only about this many of the
    /// last tokens of a conversation (at least 4096). A ninth less memory for a long one, and
    /// less to read per draft. Every draft is checked, so the tokens are the same; how often
    /// drafts are right may change. 0: all of them.
    #[arg(long, value_name = "TOKENS", default_value_t = 0, value_parser = parse_window, requires = "grow_context")]
    pub draft_window: u32,
    /// Vulkan backend: the most device memory the process may hold, weights plus the estimated
    /// state, stores and work buffers (bytes, or with a suffix K, M, G, T). The load stops
    /// before allocating anything when the memory plan is larger.
    #[arg(long, value_parser = parse_bytes)]
    pub max_gpu_bytes: Option<u64>,
    /// Vulkan backend: checkpoints (saved recurrent states) alive at the same time over all
    /// conversations. A held conversation keeps up to eight (a long prompt leaves one at every
    /// chunk end); another request on the same long system text forks from one of them. They
    /// share the device's pool of recurrent states with the rows of a writing pass, and a
    /// checkpoint is skipped when the pool runs low, so keep room here.
    #[arg(long, default_value_t = 32)]
    pub max_checkpoints: u32,
    /// Vulkan backend: append one JSON line per finished prefill chunk to this file (estimated
    /// and measured seconds of every submission, the calibration of the planner).
    #[arg(long)]
    pub prefill_trace: Option<PathBuf>,
    /// Vulkan backend: the rate of the tiled products the prefill planner starts from, in
    /// TFLOP/s (it cuts submissions with it and corrects it from measured times). Default: a
    /// cautious rate for an unmeasured device.
    #[arg(long)]
    pub prefill_tflops: Option<f64>,
    /// Vulkan backend: one stage per prefill submission; seconds per kind of work in the
    /// counters (`prefill.profile_s`). Slower; for measurements.
    #[arg(long)]
    pub prefill_profile: bool,
    /// Vulkan backend: the standard grouped expert kernels of the prefill path instead of the
    /// searched ones (same bits).
    #[arg(long)]
    pub prefill_standard_experts: bool,
    /// Vulkan backend: rounding class of the prefill products: exact (the write path's
    /// values bit for bit) or device-f16 (FP16 inputs on the device's matrix instructions,
    /// checked against a bound; needs cooperative matrices).
    #[arg(
        long,
        default_value = "exact",
        default_value_if("device_profile", clap::builder::ArgPredicate::IsPresent, "device-f16")
    )]
    pub prefill_rounding: String,
    /// Vulkan backend, without --device-profile: with --prefill-rounding device-f16, rows of the
    /// matrix operands in workgroup memory a multiple of 16 bytes apart, as Vulkan asks. Same
    /// bits; its speed is not measured. A profile has `prefill.even_rows` for it.
    #[arg(long)]
    pub prefill_even_rows: bool,
    /// Vulkan backend: GDP state kernel of the prefill path: auto (device profile), head,
    /// default, l4-g8-ahead, l4-g16-ahead. Same bits.
    #[arg(long, default_value = "auto")]
    pub prefill_gdp_plan: String,
    /// Vulkan backend: the rate of the memory-bound prefill kernels the planner starts from,
    /// in GB/s.
    #[arg(long)]
    pub prefill_gbps: Option<f64>,
    /// Vulkan backend: the time of one row of the GDP state step per head the prefill planner
    /// starts from, in microseconds.
    #[arg(long)]
    pub prefill_gdp_us: Option<f64>,
    /// Open the Vulkan backend for a walk over its kernel cache instead of for computing
    /// (`moe batch --kernel-cache-for`); not an option of the command line of its own.
    #[arg(skip)]
    pub cache_walk: Option<moe_vk::device::WalkDevice>,
    /// `moe kernels`: what the modules read and write.
    #[arg(skip)]
    pub kernel_access: std::sync::Arc<moe_vk::compile::AccessTable>,
    /// `moe kernels`: the kernels asked for become the list of the profile. Everything else with a
    /// profile asks only for what the list has.
    #[arg(skip)]
    pub writes_list: bool,
    /// A start with everything a server does before it opens, on the driver that computes nothing
    /// (`moe rehearse`).
    #[arg(skip)]
    pub rehearsal: bool,
    /// Host memory for conversations that leave the device (`moe serve --park-bytes`).
    #[arg(skip)]
    pub park_bytes: u64,
    /// Bytes the process may take for itself once the model is there. With it the load says the
    /// memory limit in any case, otherwise only if it may be too small.
    #[arg(skip)]
    pub process_bytes: Option<u64>,
    /// All rounds of the warm-up also where nothing computes (`moe kernels --rounds`).
    #[arg(skip)]
    pub all_rounds: bool,
    /// Open the device with what the switches of `half_gdp` and `half_streams` need, so that they
    /// can be set later (`moe tune`).
    #[arg(skip)]
    pub half_buffers: bool,
    /// Open the server once conversations of up to this many tokens are proven, and prove
    /// longer ones when it is idle or as soon as one is asked for (`moe serve --open-at`).
    #[arg(skip)]
    pub open_at: Option<u32>,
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
    /// The memory plan the Vulkan backend was loaded with (weights and estimated runtime
    /// buffers), for the log.
    pub memory_plan: Option<serde_json::Value>,
    /// `--prefill-chunk`, if given.
    pub prefill_chunk: Option<usize>,
    /// `--copy-rows`.
    pub copy_rows: usize,
    /// `--copy-edits`.
    pub copy_edits: bool,
    /// `--copy-blocks`.
    pub copy_blocks: bool,
    /// `--sure-source`.
    pub sure_source: bool,
    /// `--keep-shortlist`.
    pub keep_shortlist: bool,
    pub backend_name: String,
    pub vulkan: bool,
    pub tokenizer: Tekken,
    pub context_length: u32,
    pub model_id: String,
}

/// The weights of a tier: `None` for the vendor's reading, a recipe otherwise; `bf16` is the
/// stored reading.
impl BackendArgs {
    /// Number format of the conversation stores: the option, else the device profile.
    pub fn conversation_format(&self) -> &str {
        match (&self.conversation_format, &self.profile) {
            (Some(format), _) => format,
            (None, Some(p)) if self.grow_context => p.long_conversation_format(),
            (None, Some(p)) => p.conversation_format(),
            (None, None) => "f32",
        }
    }

    /// Names the weights in use: the tier, or the recipe packed for its inputs.
    pub fn weights(&self) -> String {
        match &self.packed {
            Some(p) => format!("{} {}", p.recipe.name, p.recipe.scale_search.label()),
            None => self.tier.clone(),
        }
    }

    /// The kernel cache of the command line, else the one of the environment.
    pub fn kernel_cache_dir(&self) -> Option<PathBuf> {
        self.kernel_cache.clone().or_else(|| {
            std::env::var_os("MOE_VK_CACHE_DIR")
                .filter(|d| !d.is_empty())
                .map(PathBuf::from)
        })
    }
}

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
                format!("unknown tier `{other}` (exact, bf16, fast-v0, close-v0, dense8-v0 or a recipe file)")
            }),
    }
}

/// The recipe of a tier; `None` for the stored weights.
pub fn recipe(name: &str) -> Result<Option<moe_pack::Recipe>, String> {
    Ok(tier(name)?.0)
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

/// The form of the image encoder with `--vision` alone.
const VISION_DEFAULT: &str = "exact";

/// The image encoder of a `--vision` form.
fn vision_options(form: &str) -> moe_vk::vision::VisionOptions {
    use moe_vk::vision::{Form, planned};
    planned(if form == "fast" {
        Form::Fast
    } else {
        Form::Exact
    })
}

/// Tokens the memory for reading prompts is made for first with `--grow-context`.
const FIRST_SIZE: u32 = 24_576;

/// Conversations open at once with `--grow-context`; what they take decides, not their number.
const GROW_OPEN: u32 = 1024;

/// What `--keep-free` may shrink to for a while instead of closing a long conversation: a
/// client that condenses one sends the summary as a request of its own.
const KEEP_FREE_FLOOR: u64 = 8 << 30;

/// `--draft-window`: nothing, or enough for the longest selection and a chunk of rows.
fn parse_window(text: &str) -> Result<u32, String> {
    match text.parse::<u32>() {
        Ok(n) if n == 0 || (4096..=1 << 20).contains(&n) => Ok(n),
        _ => Err("0, or 4096 to 1048576 tokens".into()),
    }
}

/// Growing conversation memory up to `context` tokens, shared by all conversations.
fn grow_options(
    context: u32,
    total: u32,
    keep_free: u64,
    idle_release: u64,
    draft_window: u32,
) -> moe_vk::backend::memory::GrowOptions {
    // Each class has prefill kernels of its own, which every start uses once.
    const CLASSES: [u32; 2] = [FIRST_SIZE, 131_072];
    let mut classes: Vec<u32> = CLASSES.into_iter().filter(|c| *c < context).collect();
    classes.push(context);
    moe_vk::backend::memory::GrowOptions {
        tokens: total.max(context),
        host_reserve: keep_free,
        host_floor: keep_free.min(KEEP_FREE_FLOOR),
        classes,
        segment_pages: 64,
        draft_window: (draft_window > 0).then_some(draft_window),
        idle_release: (idle_release > 0).then(|| std::time::Duration::from_secs(idle_release)),
        machine: None,
    }
}

/// System memory a load leaves: for the rest of the machine at least what growing conversations
/// leave it too, else the start would end at the first of them, after the load. What
/// `--park-bytes` allows is taken from the same memory.
fn host_margin(args: &BackendArgs) -> u64 {
    let rest = if args.grow_context { args.keep_free } else { 0 };
    rest.max(moe_vk::headroom::HOST_MARGIN)
        .saturating_add(args.park_bytes)
}

/// The options of the Vulkan backend for these arguments and context length.
pub fn vulkan_options(args: &BackendArgs, context: u32) -> Result<VkOptions, String> {
    if !(args.fence_timeout > 0. && args.fence_timeout <= 0.3) {
        return Err("invalid fence timeout".into());
    }
    if !(args.budget > 0.0 && args.budget <= args.abort_after) {
        return Err("--budget must be positive and at most --abort-after".into());
    }
    first_use_limit(args.abort_after, args.first_use_abort_after)?;
    let positive = |value: Option<f64>, name: &str| match value {
        Some(v) if !(v.is_finite() && v > 0.0) => Err(format!("{name} must be positive")),
        _ => Ok(()),
    };
    positive(args.prefill_tflops, "--prefill-tflops")?;
    positive(args.prefill_gbps, "--prefill-gbps")?;
    positive(args.prefill_gdp_us, "--prefill-gdp-us")?;
    let (recipe, as_stored) = tier(&args.tier)?;
    let packed = args.packed.as_ref();
    let recipe = packed.map(|p| p.recipe.clone()).or(recipe);
    let precision = if as_stored {
        Precision::as_stored()
    } else {
        Precision {
            name: args.tier.clone(),
            classes: Vec::new(),
        }
    };
    let cache = args.kernel_cache_dir();
    let defaults = moe_vk::prefill::ops::PfCost::default();
    let prefill_cost = moe_vk::prefill::ops::PfCost {
        flops_per_s: args
            .prefill_tflops
            .map_or(defaults.flops_per_s, |t| t * 1e12),
        bytes_per_s: args.prefill_gbps.map_or(defaults.bytes_per_s, |g| g * 1e9),
        gdp_row_s: args.prefill_gdp_us.map_or(defaults.gdp_row_s, |u| u * 1e-6),
        ..defaults
    };
    let mut options = VkOptions {
        load: LoadOptions {
            precision,
            recipe,
            pack_cache: args.pack_cache.clone(),
            pack: packed.and_then(|p| p.cache.clone()),
            router_apart: args.profile.is_some(),
            write_pack_cache: args.pack_cache.is_some(),
            check_weights: if args.check_weights {
                Some(match &args.pack_cache {
                    Some(dir) => dir.clone(),
                    None => own_cache_dir()?,
                })
            } else {
                None
            },
            max_device_bytes: args.max_gpu_bytes,
            host_margin: host_margin(args),
            ..LoadOptions::default()
        },
        device: moe_vk::DeviceConfig {
            pipeline_cache_file: cache.as_ref().map(|d| d.join("pipelines.bin")),
            abort_s: args.abort_after,
            max_abort_s: Some(args.abort_after),
            submission_guard: true,
            fence_timeout_s: args.fence_timeout,
            budget_s: args.budget,
            cooperative: args.prefill_rounding == "device-f16",
            integer_dot: args.screen.is_some(),
            cache_walk: args.cache_walk.clone(),
            ..moe_vk::DeviceConfig::default()
        },
        cache_dir: cache,
        head_screen: args.screen.clone(),
        max_context: context,
        // Write passes of at most `--max-pass-rows` rows; prompts go through the prefill path in chunks of
        // `prefill_chunk` rows, and the engine keeps a few conversations.
        max_pass_rows: args.max_pass_rows,
        prompt_original: args.prompt_weights == PromptWeights::Original,
        max_conversations: 8,
        max_checkpoints: args.max_checkpoints.max(1),
        prefill_trace: args.prefill_trace.clone(),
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
        prefill: {
            use moe_vk::prefill::gdpseq::{
                GdpKernel, GdpSeqPlan, PLAN_L4_G8_AHEAD, PLAN_L4_G16_AHEAD,
            };
            let mut p = moe_vk::prefill::run::PrefillOptions {
                cost: prefill_cost,
                profile: args.prefill_profile,
                ..moe_vk::prefill::run::PrefillOptions::default()
            };
            // A start rate given on the command line wins over the device profile.
            if args.prefill_tflops.is_some()
                || args.prefill_gbps.is_some()
                || args.prefill_gdp_us.is_some()
            {
                p.cost_from_device = false;
            }
            p.rounding = moe_vk::prefill::f16::PrefillRounding::from_name(&args.prefill_rounding)
                .ok_or(format!(
                "--prefill-rounding: unknown class {} (exact, device-f16)",
                args.prefill_rounding
            ))?;
            p.even_rows = args.prefill_even_rows;
            if p.even_rows && args.prefill_rounding != "device-f16" {
                return Err("--prefill-even-rows needs --prefill-rounding device-f16".into());
            }
            if args.prefill_standard_experts {
                p.expert_kernels = moe_vk::prefill::run::kern2::ExpertKernels::Standard;
            }
            p.gdp_kernel = match args.prefill_gdp_plan.as_str() {
                "head" => GdpKernel::Head,
                "default" => GdpKernel::Seq(GdpSeqPlan::DEFAULT),
                "l4-g8-ahead" => GdpKernel::Seq(PLAN_L4_G8_AHEAD),
                "l4-g16-ahead" => GdpKernel::Seq(PLAN_L4_G16_AHEAD),
                "auto" => GdpKernel::Auto,
                other => return Err(format!("--prefill-gdp-plan: unknown plan {other}")),
            };
            p
        },
        vision: args.vision.as_deref().map(vision_options),
        ..VkOptions::default()
    };
    if let Some(profile) = &args.profile {
        profile.configure(&mut options)?;
    }
    options.blocks = copy_blocks(args);
    let users = args.users.unwrap_or(1);
    match args.hold {
        Some(held) => options.hold(held, users),
        None => options.for_users(users),
    }
    if args.grow_context {
        options.device.sparse_buffers = true;
        options.store_precision =
            moe_vk::kvstore::StorePrecision::from_name(args.conversation_format())
                .ok_or("--conversation-format: f32, f16 or fp8")?;
        // As many as the format has addresses for: the free memory is the limit.
        let most = moe_vk::backend::memory::most_tokens(
            options.store_precision,
            moe_vk::attn::AttnShape::NANO.head_dim,
        );
        options.grow = Some(grow_options(
            context,
            args.total_context.unwrap_or(most),
            args.keep_free,
            args.idle_release,
            args.draft_window,
        ));
        if let (Some(grow), Some(_)) = (&mut options.grow, &args.cache_walk) {
            grow.machine = Some(moe_vk::backend::memory::UNLIMITED.into());
        }
        options.max_conversations = GROW_OPEN;
        options.users = users;
        // Follow-ups continue at a checkpoint, with the tokens of a cold read.
        options.reuse = true;
    }
    Ok(options)
}

/// The memory plan of the Vulkan backend from the headers alone (nothing is allocated): the
/// weights, the estimated runtime buffers for these options and the total. Sets
/// `opts.load.reserve_bytes` to the runtime estimate, so that the load checks the total
/// against `--max-gpu-bytes` and the room of the device before it allocates anything.
fn vulkan_plan(
    checkpoint: &MistralCheckpoint,
    opts: &mut VkOptions,
    held: Option<u32>,
) -> Result<serde_json::Value, String> {
    let desc = moe_core::ModelDesc::from_params(checkpoint.params())
        .map_err(|e| format!("model directory: {e}"))?;
    if opts.prefill.pair.is_some()
        && (desc.dim != 3072
            || desc.moe.hidden != 4096
            || desc.moe.latent != 768
            || desc.moe.top_k != 10
            || desc.mtp.is_none()
            || desc.attn.topk != 2048
            || desc.streams != 3)
    {
        return Err("device profile: unsupported model shape".into());
    }
    let mut runtime = moe_vk::backend::runtime_estimate(&desc, opts);
    if let Some(vision) = &opts.vision {
        let bytes = moe_vk::vision::planned_bytes(checkpoint.params(), vision)
            .map_err(|e| format!("--vision: {e}"))?;
        runtime.push(("image_encoder", bytes));
    }
    let reserve: u64 = runtime.iter().map(|(_, b)| b).sum();
    opts.load.reserve_bytes = reserve;
    if opts.prompt_original {
        // As the backend asks for them when it is opened.
        opts.load.prompt_copies = Some(opts.prefill.pdense_blocks);
    }
    let limit = moe_vk::device::BUFFER_LIMIT & !0xFFFF;
    let plan = moe_vk::model::DeviceModel::plan(checkpoint, &opts.load, limit)
        .map_err(|e| format!("memory plan: {e}"))?;
    let gib = |b: u64| (b as f64 / f64::from(1u32 << 30) * 1000.0).round() / 1000.0;
    let needed = plan.weight_bytes + reserve;
    let mut json = plan.to_json();
    json["runtime_estimate_bytes"] = serde_json::Value::Object(
        runtime
            .iter()
            .map(|(k, v)| ((*k).to_owned(), serde_json::json!(v)))
            .collect(),
    );
    json["device_bytes_needed"] = serde_json::json!(needed);
    json["device_gib_needed"] = serde_json::json!(gib(needed));
    json["max_device_bytes"] = serde_json::json!(opts.load.max_device_bytes);
    json["fits_max_device_bytes"] =
        serde_json::json!(opts.load.max_device_bytes.map(|max| needed <= max));
    json["prompt_weights"] = serde_json::json!(if opts.prompt_original {
        "original"
    } else {
        "packed"
    });
    json["max_context"] = serde_json::json!(opts.max_context);
    json["max_conversations"] = serde_json::json!(opts.max_conversations);
    json["held_conversations"] = serde_json::json!(held);
    json["prefill_chunk"] = serde_json::json!(opts.prefill_chunk);
    json["resident_bytes_in_prefill"] = serde_json::json!(if opts.prefill.pdense_resident {
        moe_vk::prefill::f16::resident::BYTES
    } else {
        0
    });
    json["heap_room_required"] = serde_json::json!(needed + 4_000_000_000);
    Ok(json)
}

/// The arguments for a memory plan. The sizes of the screen are known before its file is read or
/// made.
fn planned(dir: &Path, args: &BackendArgs) -> Result<BackendArgs, String> {
    let mut args = args.clone();
    if args.head_screen.is_some() && args.screen.is_none() {
        args.screen = Some(std::sync::Arc::new(
            moe_vk::head::screen::ScreenData::blank(crate::prepare::vocab(dir)?),
        ));
    }
    Ok(args)
}

/// Most finished conversations `moe serve` holds.
pub const MAX_HELD: u32 = 64;

/// Tokens of all conversations together that one buffer of a layer can take (4 GiB).
const MAX_HELD_TOKENS: u64 = 2_000_000;

/// How many finished conversations of full length fit next to the users: into the memory limit
/// of the plan and, with `free` bytes of system memory, so that enough stays for the rest of
/// the machine. At most `limit`, at least one: whether that fits is up to the plan.
pub fn held_that_fit(
    dir: &Path,
    args: &BackendArgs,
    limit: Option<u32>,
    free: Option<u64>,
) -> Result<u32, String> {
    let most = limit.unwrap_or(MAX_HELD).min(MAX_HELD);
    if !matches!(args.backend, BackendKind::Vulkan) || args.max_gpu_bytes.is_none() {
        // Nothing to count against; without a limit of its own the engine keeps a few.
        return Ok(limit.map_or(4, |n| n.min(MAX_HELD)));
    }
    check_dir(dir)?;
    let context = context_length(dir).min(args.max_context);
    let users = u64::from(args.users.unwrap_or(1));
    let args = &planned(dir, args)?;
    let checkpoint = open_headers(dir)?;
    let need = |held: u32| -> Result<(u64, u64, u64), String> {
        let sized = BackendArgs {
            hold: Some(held),
            ..args.clone()
        };
        let mut opts = vulkan_options(&sized, context)?;
        let plan = vulkan_plan(&checkpoint, &mut opts, sized.hold)?;
        let bytes = |key: &str| plan[key].as_u64().ok_or("memory plan: no size");
        let states = plan["runtime_estimate_bytes"]["gdp_state_pool"]
            .as_u64()
            .ok_or("memory plan: no states")?;
        Ok((
            bytes("device_bytes_needed")?,
            bytes("max_device_bytes")?,
            states,
        ))
    };
    // Every place takes the same.
    let ((one, max, states), (three, _, more)) = (need(3)?, need(5)?);
    let each = (three.saturating_sub(one) / 2).max(1);
    let max = free.map_or(max, |f| {
        max.min(f.saturating_sub(host_margin(args).saturating_add(SPARE)))
    });
    // The states of all of them lie in one buffer.
    let state = (more.saturating_sub(states) / 2).max(1);
    let pool = moe_vk::device::BUFFER_LIMIT.saturating_sub(states) / state;
    let fit = 3 + (max.saturating_sub(one) / each).min(pool);
    let fit = if one > max { 1 } else { fit };
    let tokens = MAX_HELD_TOKENS / u64::from(context.max(1));
    let fit = fit
        .min(tokens.saturating_sub(users))
        .clamp(1, u64::from(most));
    u32::try_from(fit).map_err(|e| e.to_string())
}

/// System memory a load counts on besides [`moe_vk::headroom::HOST_MARGIN`]: what is free
/// changes by a little until the buffers are made.
const SPARE: u64 = 1_000_000_000;

/// System memory that is available now, where the device takes its buffers from it.
pub fn free_for_a_load() -> Option<u64> {
    moe_vk::headroom::for_buffers(&moe_vk::headroom::meminfo()?)
}

/// The memory plan `moe serve --plan-only` prints: what the Vulkan backend would load for
/// these arguments, from the headers alone, without a device.
pub fn plan_only(dir: &Path, args: &BackendArgs) -> Result<serde_json::Value, String> {
    check_dir(dir)?;
    plan_with(dir, &open_headers(dir)?, args)
}

/// [`plan_only`] with the checkpoint of `dir` already open: its table of tensors is long, and
/// several plans need it only once.
pub fn plan_with(
    dir: &Path,
    checkpoint: &MistralCheckpoint,
    args: &BackendArgs,
) -> Result<serde_json::Value, String> {
    let context = context_length(dir).min(args.max_context);
    let mut opts = vulkan_options(&planned(dir, args)?, context)?;
    let mut plan = vulkan_plan(checkpoint, &mut opts, args.hold)?;
    plan["weights"] = args.weights().into();
    Ok(plan)
}

/// What tells the weights in `dir` from others with the same names and sizes: a fingerprint of the
/// parameters, and of each weight file its size, a fingerprint and its times. The fingerprint reads
/// the header and a few places, so it can miss a model of which only some layers were trained
/// further; a copy can keep the time of the last change, but on Unix nothing keeps the time of the
/// last change of the file itself (ctime). A file that was only moved or copied counts as another
/// one. Takes milliseconds.
pub fn identity(dir: &Path) -> Result<serde_json::Value, String> {
    use std::io::Read as _;
    let named = |e: std::io::Error| format!("{}: {e}", dir.display());
    let since = |t: std::time::SystemTime| t.duration_since(std::time::UNIX_EPOCH);
    let mut out = serde_json::Map::new();
    for entry in std::fs::read_dir(dir).map_err(named)? {
        let path = entry.map_err(named)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let weights = name.ends_with(".safetensors");
        if !weights && name != "params.json" {
            continue;
        }
        let source = if weights {
            // The header: its length in eight bytes, then the table.
            let mut length = [0; 8];
            std::fs::File::open(&path)
                .and_then(|mut f| f.read_exact(&mut length))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let header = u64::from_le_bytes(length).saturating_add(8);
            moe_pack::SourceFingerprint::quick(&path, header)
        } else {
            moe_pack::SourceFingerprint::full(&path)
        }
        .map_err(|e| e.to_string())?;
        let mut entry =
            serde_json::json!({"bytes": source.size, "fingerprint": source.digest.to_string()});
        if weights {
            let meta = std::fs::metadata(&path).map_err(named)?;
            let written = meta.modified().map_err(named)?;
            entry["written"] = format!("{:?}", since(written)).into();
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                entry["changed"] = format!("{}.{:09}", meta.ctime(), meta.ctime_nsec()).into();
            }
        }
        out.insert(name.into_owned(), entry);
    }
    Ok(out.into())
}

/// Opens the checkpoint in `dir`. No weight is read.
pub fn open_headers(dir: &Path) -> Result<MistralCheckpoint, String> {
    MistralCheckpoint::open(dir).map_err(|e| format!("model directory: {e}"))
}

/// Conversations the rounds of [`LaterRounds`] have open at the same time: the long one and a
/// copy, or one for every user.
pub fn proof_places(users: u32) -> usize {
    users as usize + 1
}

/// What `--open-at` needs that can be told before anything is loaded.
pub fn check_open_at(args: &BackendArgs) -> Result<(), String> {
    let Some(tokens) = args.open_at else {
        return Ok(());
    };
    if args.profile.is_none() {
        return Err("--open-at needs --device-profile".into());
    }
    if args.grow_context && (tokens != FIRST_SIZE || args.max_context <= FIRST_SIZE) {
        // Everything up to there is proven together, whatever comes later.
        return Err(format!(
            "--open-at: with --grow-context only {FIRST_SIZE} goes, and a longer --max-context"
        ));
    }
    if tokens < OPEN_AT_LEAST || tokens >= args.max_context {
        return Err(format!(
            "--open-at: expected at least {OPEN_AT_LEAST} tokens and fewer than --max-context"
        ));
    }
    Ok(())
}

/// Shortest `--open-at`: the attention has to select in the first proof too.
const OPEN_AT_LEAST: u32 = 4096;

/// In a walk: fails if round `used_in` used a kernel that no pair of rounds in `alone` proved.
pub fn proven_alone(vk: &VkBackend, what: &str, used_in: u8, alone: &[u8]) -> Result<(), String> {
    let (used, missing) = vk.gpu().unproven(used_in, alone);
    if used == 0 || !missing.is_empty() {
        return Err(format!(
            "{what}: {} of {used} kernels not proven alone in both rounds: {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    eprintln!("{what}: {used} kernels, each alone in both");
    Ok(())
}

/// Says before the load whether the memory limit of the container is enough for it: later the
/// system ends the process without a word. Nothing is refused.
fn say_limit(plan: &serde_json::Value, planned: Option<u64>) {
    let bytes = |name: &str| plan[name].as_u64().unwrap_or(0);
    let load = crate::limit::Load {
        least: bytes("host_least_bytes"),
        most: bytes("host_peak_bytes"),
        files: bytes("file_bytes"),
        later: planned.unwrap_or(0),
    };
    let line = crate::limit::before(
        &crate::limit::read(&crate::limit::root()),
        crate::limit::own_bytes(&crate::limit::root()),
        &load,
        crate::doctor::linux_here(),
    );
    if planned.is_some() || line["level"] == "warn" {
        eprintln!("{line}");
    }
}

pub fn load_vulkan(
    dir: &Path,
    args: &BackendArgs,
    context: u32,
) -> Result<(VkBackend, serde_json::Value), String> {
    if args.profile.is_some()
        && (context != args.max_context || !moe_vk::audit::enabled() && args.cache_walk.is_none())
    {
        return Err("device profile requires the configured context and active audit".into());
    }
    let mut opts = vulkan_options(args, context)?;
    opts.device.half_buffers |= args.half_buffers;
    let mut plan = vulkan_plan(&open_headers(dir)?, &mut opts, args.hold)?;
    plan["weights"] = args.weights().into();
    let first_use = first_use_limit(args.abort_after, args.first_use_abort_after)?;
    if args.profile.is_some() && plan["fits_max_device_bytes"] != true {
        return Err("device profile exceeds the memory limit".into());
    }
    if !args.rehearsal && !moe_vk::null_driver::enabled() {
        say_limit(&plan, args.process_bytes);
    }
    opts.record_sources = moe_vk::null_driver::enabled() && !args.rehearsal;
    opts.stand_ins = args.rehearsal.then_some(crate::profile::ACCESS);
    opts.record_access = args.kernel_access.clone();
    let known = args.profile.is_some() && !args.writes_list;
    opts.listed = known.then_some(crate::profile::KEYS);
    let shortlist = opts.draft_shortlist;
    let start = std::time::Instant::now();
    let mut backend = VkBackend::open_replay(
        dir,
        opts,
        (args.profile.is_some() && (args.cache_walk.is_none() || args.rehearsal))
            .then_some(crate::profile::KEYS),
    )
    .map_err(crate::profile::open_error)?;
    let rr = &backend.model().report;
    plan["startup"] = serde_json::json!({"open_s":start.elapsed().as_secs_f64(),"model_s":rr.seconds,"expert_reorder_s":rr.expert_reorder_seconds,"expert_wait_s":rr.expert_wait_seconds,"read_wait_s":rr.read_wait_seconds,"read_bytes":rr.read_bytes,"upload_s":rr.upload_seconds,"pack_s":rr.pack_cache_seconds,"kernels_ahead":rr.kernels_ahead.made,"kernels_wait_s":rr.kernels_ahead.wait_s});
    if let Some(checked) = &rr.checked {
        plan["startup"]["weights_checked"] = checked_json(checked);
    }
    let mut seconds = 0.;
    let mut rounds = Vec::new();
    if moe_vk::audit::enabled()
        && (moe_core::Backend::desc(&backend).mtp.is_none() || args.max_pass_rows < 8)
    {
        return Err("incomplete warmup configuration".into());
    }
    backend.set_draft_shortlist_enabled(true);
    if let Some(p) = &args.profile {
        backend.set_draft_chain(p.chain);
        backend.set_join(p.join);
        backend.set_draft_shortlist_in_step(true);
    }
    // The first two rounds prove every kernel by itself; to ask for the kernels one is enough.
    let first = if moe_vk::null_driver::enabled() && !args.all_rounds {
        2
    } else {
        0
    };
    let how = WarmUse {
        max_rows: args.max_pass_rows as usize,
        chain: args.profile.as_ref().is_some_and(|p| p.chain),
        one: args.profile.as_ref().is_some_and(|p| p.one),
        users: args.users.unwrap_or(1),
        wide: copy_rows(args) > 4,
        write: true,
    };
    let all = backend.warm_context() as usize;
    let mut handed_on = WarmRounds {
        long: None,
        keep: true,
        context: args.open_at.map_or(all, |n| n as usize),
        beside: false,
        prompts: match args.open_at {
            Some(_) => WarmPrompts::First,
            None => WarmPrompts::All,
        },
    };
    for (round, isolated) in [true, true, false].into_iter().enumerate().skip(first) {
        moe_vk::audit::advance();
        backend.note_walk_round(round as u8);
        backend.warm_mode(isolated);
        if !isolated {
            backend.set_submission_limits(args.budget * 0.5, args.abort_after);
            // The first bundles of the prompt path come before anything was learned about
            // their times, and a bundle of 99 ms ends the start.
            backend.set_prefill_budget(Some(args.budget * 0.2));
        }
        handed_on.keep = isolated;
        let (elapsed, two_rows) =
            warm_up(&mut backend, &mut handed_on, how).map_err(|e| format!("first use: {e}"))?;
        if !isolated {
            plan["startup"]["two_row_submissions"] = serde_json::json!(two_rows);
        }
        rounds.push(elapsed);
        seconds += elapsed;
        backend.reset_prefill_learning();
    }
    if args.all_rounds {
        proven_alone(&backend, "rounds", 2, &[0])?;
    }
    backend.set_submission_limits(args.budget, args.abort_after);
    backend.set_prefill_budget(None);
    // Folding changes the submissions, not the kernels, and needs measured rehearsals.
    if args.profile.as_ref().is_some_and(|p| p.one) && !moe_vk::null_driver::enabled() {
        backend.set_decode_one(true).map_err(|e| e.to_string())?;
    }
    backend.set_draft_shortlist_enabled(shortlist);
    moe_vk::audit::advance();
    if args.profile.is_some() {
        plan["startup"]["write_plans"] =
            serde_json::json!(backend.record_decode().map_err(|e| e.to_string())?);
    }
    plan["startup"]["round_seconds"] = serde_json::json!(rounds);
    plan["kernels"] = backend.kernel_report();
    if let Some(p) = &args.profile {
        plan["profile_startup"] = serde_json::json!({"draft_chain":p.chain,"shortlist":shortlist,"chained_steps":backend.chain_steps(),"direct":p.direct});
        if p.chain && backend.chain_steps() == 0 {
            return Err("draft chain not exercised in admission".into());
        }
    }
    plan["first_use_seconds"] = serde_json::json!(seconds);
    plan["first_use_abort_after_s"] = serde_json::json!(first_use);
    if let Some(open_at) = args.open_at {
        plan["open_at"] = serde_json::json!(open_at);
        // Longer sizes are proven with one conversation, which goes from prompt to prompt.
        let places = if args.grow_context {
            1
        } else {
            proof_places(how.users)
        };
        // Without it a start with everything proven first would end as well.
        backend
            .room_for_proof()
            .map_err(|e| format!("first use: {e}"))?;
        let later = LaterRounds {
            rounds: WarmRounds {
                long: None,
                keep: true,
                context: all,
                beside: true,
                prompts: if args.grow_context {
                    WarmPrompts::Longer
                } else {
                    WarmPrompts::First
                },
            },
            how: WarmUse {
                // As in a start that proves everything first: longer sizes are for prompts.
                write: !args.grow_context,
                ..how
            },
            next: 1,
            budget: args.budget,
            abort_after: args.abort_after,
            shortlist,
            fold: how.one && !moe_vk::null_driver::enabled(),
            seconds: 0.0,
        };
        backend.prove_later(u64::from(open_at), places, Box::new(later));
        eprintln!(
            "{}",
            serde_json::json!({"event":"ready","up_to_tokens":open_at,"complete":false})
        );
    }
    Ok((backend, plan))
}

/// For `moe kernels`: goes through the start of a server, prompts of every kind of length and
/// what an engine does with conversations, without computing anything, and returns the sources of
/// the kernels asked for.
pub fn record_kernels(
    dir: &Path,
    args: &BackendArgs,
    context: u32,
) -> Result<Vec<(moe_vk::compile::KernelSource, Vec<String>)>, String> {
    use moe_core::Backend as _;
    let (mut vk, _) = load_vulkan(dir, args, context)?;
    let chunk = args.prefill_chunk.unwrap_or(4096);
    if let Some(open_at) = args.open_at {
        open_early(&mut vk, open_at as usize, chunk)?;
        return Ok(vk.recorded_kernels());
    }
    let longest = context as usize - 32;
    let mut lengths = vec![1, 21, 31, 32, 33, 516, 1005, 1899, 2047, 2048, 2049, 3000];
    lengths.extend(
        [1, 2, 3]
            .iter()
            .flat_map(|n| [n * chunk - 1, n * chunk, n * chunk + 1]),
    );
    lengths.extend([4095, 4096, 4097, chunk + 516, chunk + 2049]);
    lengths.push(longest);
    // A second one of a million tokens takes a minute and asks for nothing new.
    if longest < 100_000 {
        lengths.push(longest - 7);
    }
    lengths.retain(|n| *n <= longest);
    for (i, n) in lengths.into_iter().enumerate() {
        let conversation = 1000 + i as u64;
        vk.open(conversation)
            .and_then(|()| read_prompt(&mut vk, conversation, n, chunk))
            .and_then(|()| vk.close(conversation))
            .map_err(|e| format!("prompt of {n} tokens: {e}"))?;
    }
    // Which kernels this needs does not depend on the context.
    if context == 24576 {
        use_conversations(&mut vk, chunk, args.max_pass_rows as usize)
            .map_err(|e| format!("conversations: {e}"))?;
    }
    Ok(vk.recorded_kernels())
}

/// What a server with `--open-at` does, in a walk: short prompts and answers before the later
/// rounds and between them, the rounds, and a long prompt. A kernel without its own two rounds
/// alone is an error at every step, and so is a long prompt that comes too early.
fn open_early(vk: &mut VkBackend, open_at: usize, chunk: usize) -> Result<(), String> {
    use moe_core::{Backend as _, PassOptions};
    let short = |vk: &mut VkBackend, conversation: u64| -> Result<(), moe_vk::Error> {
        vk.note_walk_round(WALK_BEFORE);
        for n in [1, 31, 33, 516, 1899, 2047, 2049, 3000, open_at - 136] {
            vk.open(conversation)?;
            read_prompt(vk, conversation, n, chunk)?;
            vk.close(conversation)?;
        }
        vk.open(conversation)?;
        for n in [2300, 70, 900] {
            read_prompt(vk, conversation, n, chunk)?;
        }
        for n in [1, 2, 3, 4, 8] {
            let at = vk.committed_len(conversation).unwrap_or(0) as usize;
            let rows = warm_chain(conversation, at, &warm_tokens(3, n, vk.desc().vocab), true);
            vk.forward(&rows, &PassOptions { mtp_context: true })?;
            vk.commit(&[0])?;
        }
        vk.mtp_draft(conversation, toks_first(vk.desc().vocab), 3)?;
        if read_prompt(vk, conversation, open_at, chunk).is_ok() {
            return Err(moe_vk::Error::Plan("a long prompt came too early".into()));
        }
        vk.close(conversation)
    };
    let mut conversation = 1;
    while vk.proven_len().is_some() {
        short(vk, conversation).map_err(|e| format!("before round {conversation}: {e}"))?;
        vk.prove_longer().map_err(|e| format!("later: {e}"))?;
        conversation += 1;
    }
    if conversation != 4 {
        return Err(format!("{} later rounds", conversation - 1));
    }
    proven_alone(vk, "requests before", WALK_BEFORE, &[0])?;
    proven_alone(vk, "later rounds", LATER_ROUND + 2, &[LATER_ROUND])?;
    vk.note_walk_round(WALK_BEFORE + 1);
    let longest = vk.max_context() as usize - 136;
    vk.open(conversation)
        .and_then(|()| read_prompt(vk, conversation, longest, chunk))
        .and_then(|()| vk.close(conversation))
        .map_err(|e| format!("long prompt: {e}"))?;
    // Longer sizes of growing memory add to the first proof, a longer context repeats it.
    let first_too: &[u8] = match vk.further_classes().is_empty() {
        true => &[LATER_ROUND],
        false => &[0, LATER_ROUND],
    };
    proven_alone(vk, "requests after", WALK_BEFORE + 1, first_too)
}

fn read_prompt(
    vk: &mut VkBackend,
    conversation: u64,
    n: usize,
    chunk: usize,
) -> Result<(), moe_vk::Error> {
    use moe_core::Backend as _;
    let tokens = warm_tokens(8, n, vk.desc().vocab);
    let end = vk.committed_len(conversation).unwrap_or(0) + n as u64;
    let mut task = vk.prefill_begin(moe_core::prefill::PrefillRequest {
        conversation,
        tokens,
        options: moe_core::PassOptions { mtp_context: true },
        checkpoints_at: vec![end],
        outputs: Vec::new(),
        chunk,
    })?;
    while !vk.prefill_step(&mut task)?.done {}
    Ok(())
}

/// Passes of few and of many rows from one and from two conversations, with every kind of draw,
/// at a short and at a long position; drafts, checkpoints, copies and a prompt in the middle.
fn use_conversations(
    vk: &mut VkBackend,
    chunk: usize,
    max_rows: usize,
) -> Result<(), moe_vk::Error> {
    use moe_core::{Backend as _, PassOptions};
    use moe_vk::head::SampleSpec;
    let vocab = vk.desc().vocab;
    let kinds = [
        None,
        Some((0.0, 0, 1.0, 0.0)),
        Some((1.0, 0, 1.0, 0.005)),
        Some((0.7, 40, 1.0, 0.0)),
        Some((0.7, 0, 0.9, 0.0)),
    ];
    let (a, b) = (1u64, 2u64);
    vk.open(a)?;
    vk.open(b)?;
    for (start, mtp_context) in [(5, true), (2300, true), (chunk + 3, true), (7, false)] {
        // Room for the passes and prompts of this round.
        let after = vk.committed_len(a).unwrap_or(0) as usize + start + 5 * max_rows + 3100;
        if after > vk.max_context() as usize {
            continue;
        }
        for c in [a, b] {
            read_prompt(vk, c, start, chunk)?;
        }
        let options = PassOptions { mtp_context };
        for n in [1, 2, 3, 4, 7, 8, 13, 32]
            .into_iter()
            .filter(|n| *n <= max_rows)
        {
            for (k, kind) in kinds.iter().enumerate() {
                let toks = warm_tokens(n as u64, n, vocab);
                // Even rounds share the pass between both conversations.
                let first = if n % 2 == 0 && k % 2 == 0 { n / 2 } else { n };
                let at = |c| vk.committed_len(c).unwrap_or(0) as usize;
                let mut rows = warm_chain(a, at(a), &toks[..first], k == 0);
                let mut second = warm_chain(b, at(b), &toks[first..], k == 0);
                for r in &mut second {
                    r.row.parent = r.row.parent.map(|p| p + first as u32);
                }
                rows.append(&mut second);
                let draws: Vec<_> = rows
                    .iter()
                    .map(|r| {
                        kind.map(|(temperature, top_k, top_p, min_p)| SampleSpec {
                            temperature,
                            top_k,
                            top_p,
                            min_p,
                            seed: 1,
                            position: r.row.position + 1,
                        })
                    })
                    .collect();
                if k == 0 {
                    vk.forward(&rows, &options)?;
                } else {
                    vk.forward_draw(&rows, &options, &draws)?;
                }
                vk.commit(&[0])?;
            }
        }
        if mtp_context {
            for steps in 1..=3 {
                vk.mtp_draft(a, toks_first(vocab), steps)?;
            }
            if vk.drafts_together() > 1 {
                // Three of them run the kernels for four rows.
                vk.fork(b, 3, None)?;
                warm_groups(vk, &[(a, 0), (b, 0), (3, 0)], toks_first(vocab))?;
                for c in [a, b] {
                    vk.set_draft_shortlist(c, &[]);
                }
                vk.close(3)?;
            }
            let checkpoint = vk.checkpoint(a)?;
            vk.fork(a, 3, Some(&checkpoint))?;
            read_prompt(vk, 3, 100, chunk)?;
            read_prompt(vk, a, 70, chunk)?;
            vk.rollback(a, &checkpoint)?;
            read_prompt(vk, a, 3001, chunk)?;
            vk.close(3)?;
        }
    }
    vk.close(a)?;
    vk.close(b)
}

fn toks_first(vocab: usize) -> u32 {
    warm_tokens(3, 1, vocab)[0]
}

/// One limit from upload to shutdown.
pub fn first_use_limit(abort_after: f64, first_use: Option<f64>) -> Result<f64, String> {
    if first_use.is_some() || !(abort_after > 0. && abort_after <= 0.3) {
        return Err("--first-use-abort-after disabled; --abort-after must be in (0,0.3]".into());
    }
    Ok(abort_after)
}

/// Runs every program the engine uses once: the write passes of one to eight rows (with the
/// head drawing), the same past the selection size of the indexer, the MTP draft and a chunk
/// of the prefill path. The first use of fresh pages and of new kernels can take long on some
/// drivers without long device work; done here, it does not fall into the first request. It
/// runs under the abort limit the backend has: this function changes no limit. Returns the
/// seconds it took. Changes no state the engine sees (its conversations are closed again).
/// With `wide` one user's passes of eight rows are folded like the smaller ones.
/// The long prompt of the warm-up between two rounds: read, with the state one chunk before
/// its end at hand.
struct WarmPrompt {
    before_last: <VkBackend as moe_core::Backend>::Checkpoint,
}

/// What the rounds of the warm-up hand on.
struct WarmRounds {
    long: Option<WarmPrompt>,
    /// Another round follows, which goes on from the long prompt.
    keep: bool,
    /// The context the long prompt nearly fills.
    context: usize,
    /// In conversations beside those of requests, without a short prompt.
    beside: bool,
    prompts: WarmPrompts,
}

/// Which prompts the rounds read.
#[derive(Clone, Copy, PartialEq)]
enum WarmPrompts {
    All,
    /// Those within [`WarmRounds::context`].
    First,
    /// Those for the longer sizes of memory that grows ([`VkBackend::further_classes`]).
    Longer,
}

/// How the rounds use the backend; the same in all of them.
#[derive(Clone, Copy)]
struct WarmUse {
    max_rows: usize,
    chain: bool,
    one: bool,
    users: u32,
    wide: bool,
    /// Write passes and drafts too, not only prompts.
    write: bool,
}

/// First conversation of the rounds that run beside requests; the engine counts from 1.
const BESIDE: u64 = 1 << 40;
/// First round of the further proof as a walk counts them, and the marks of the prompts that
/// a walk reads before and after it.
const LATER_ROUND: u8 = 3;
const WALK_BEFORE: u8 = 6;

/// The warm-up at the full context, after the server has opened (`--open-at`): the same three
/// rounds, limits and checks, one per call.
struct LaterRounds {
    rounds: WarmRounds,
    how: WarmUse,
    next: u8,
    budget: f64,
    abort_after: f64,
    shortlist: bool,
    fold: bool,
    seconds: f64,
}

impl moe_vk::backend::LaterProof for LaterRounds {
    fn round(&mut self, vk: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        let round = self.next;
        self.next += 1;
        let isolated = round < 3;
        eprintln!(
            "{}",
            serde_json::json!({"event":"proof","round":round,"of":3,"up_to_tokens":vk.max_context()})
        );
        if round == 1 {
            vk.begin_proof();
        }
        if self.fold {
            vk.set_decode_one(false)?;
        }
        vk.set_draft_shortlist_enabled(true);
        vk.note_walk_round(LATER_ROUND + round - 1);
        moe_vk::audit::enter_round(round);
        vk.warm_mode(isolated);
        if !isolated && self.how.write {
            vk.forget_folds();
        }
        let budget = if isolated { 1.0 } else { 0.5 } * self.budget;
        vk.set_submission_limits(budget, self.abort_after);
        vk.set_prefill_budget((!isolated).then_some(self.budget * 0.2));
        self.rounds.keep = isolated;
        let elapsed = match warm_up(vk, &mut self.rounds, self.how) {
            Ok((elapsed, _)) => elapsed,
            Err(e @ moe_vk::Error::NoRoom(_)) if self.rounds.prompts == WarmPrompts::Longer => {
                // Other programs took the memory: the round is due again as a whole.
                if moe_core::Backend::committed_len(vk, BESIDE + 1).is_some() {
                    moe_core::Backend::close(vk, BESIDE + 1)?;
                }
                vk.end_warm_classes()?;
                vk.reset_prefill_learning();
                moe_vk::audit::leave_round();
                self.next = round;
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        self.seconds += elapsed;
        vk.reset_prefill_learning();
        moe_vk::audit::leave_round();
        if !isolated {
            vk.end_proof();
            eprintln!(
                "{}",
                serde_json::json!({"event":"ready","up_to_tokens":vk.max_context(),"complete":true,"proof_s":self.seconds})
            );
        }
        Ok(!isolated)
    }

    fn serve(&mut self, vk: &mut VkBackend) -> Result<(), moe_vk::Error> {
        if self.next <= 3 {
            // The programs of a round alone are of no use to a request.
            vk.warm_mode(false);
        }
        vk.set_submission_limits(self.budget, self.abort_after);
        vk.set_prefill_budget(None);
        vk.set_draft_shortlist_enabled(self.shortlist);
        if self.fold {
            vk.set_decode_one(true)?;
        }
        vk.record_decode().map(|_| ())
    }
}

/// Which kernels a [`Reproof`] is about.
#[derive(Clone, Copy, PartialEq)]
pub enum Changed {
    /// Those of prompts; with `true` also those that copy the weights.
    Prompts(bool),
    /// Those of write passes, drafts and heads.
    Writing,
}

/// The rounds of the warm-up again, for a backend that got other kernels while its weights stay
/// ([`VkBackend::switch_to`]): alone, alone, bundled, with the same limits and checks.
pub struct Reproof {
    how: WarmUse,
    budget: f64,
    abort_after: f64,
    shortlist: bool,
    fold: bool,
    beside: bool,
}

/// First round of a [`Reproof`] as a walk counts them.
pub const REPROOF_ROUND: u8 = 3;

impl Reproof {
    pub fn new(args: &BackendArgs) -> Result<Reproof, String> {
        let one = args.profile.as_ref().is_some_and(|p| p.one);
        Ok(Reproof {
            how: WarmUse {
                max_rows: args.max_pass_rows as usize,
                chain: args.profile.as_ref().is_some_and(|p| p.chain),
                one,
                users: args.users.unwrap_or(1),
                wide: copy_rows(args) > 4,
                write: true,
            },
            budget: args.budget,
            abort_after: args.abort_after,
            shortlist: shortlist_on(&args.draft_shortlist, &args.tier)?,
            fold: one && !moe_vk::null_driver::enabled(),
            beside: false,
        })
    }

    /// While conversations of an engine are open.
    pub fn beside_others(self) -> Reproof {
        Reproof {
            beside: true,
            ..self
        }
    }

    /// Kernels that are `new` run alone twice first. Without, they did before, and only the
    /// bundled round follows: it learns the times and folds the write passes again. Afterwards
    /// conversations of up to `context` tokens may follow. Returns the seconds it took.
    pub fn run(
        &self,
        vk: &mut VkBackend,
        changed: Changed,
        new: bool,
        context: usize,
    ) -> Result<f64, String> {
        let started = std::time::Instant::now();
        let text = |e: moe_vk::Error| format!("first use: {e}");
        let topk = moe_core::Backend::desc(vk).attn.topk;
        let mut rounds = WarmRounds {
            long: None,
            keep: true,
            // Longer than the indexer takes without choosing, so that it chooses once.
            context: context.max(topk + 600).min(vk.max_context() as usize),
            beside: self.beside,
            prompts: if self.beside {
                WarmPrompts::First
            } else {
                WarmPrompts::All
            },
        };
        let how = WarmUse {
            write: changed == Changed::Writing,
            ..self.how
        };
        if self.fold {
            vk.set_decode_one(false).map_err(text)?;
        }
        vk.set_draft_shortlist_enabled(true);
        if new {
            vk.begin_proof();
        }
        for round in if new { 1 } else { 3 }..=3 {
            let alone = round < 3;
            moe_vk::audit::enter_round(round);
            vk.note_walk_round(REPROOF_ROUND + round - 1);
            vk.warm_mode(alone);
            if alone {
                vk.drop_prompt_path(changed == Changed::Prompts(true));
            } else if how.write {
                vk.forget_folds();
            }
            vk.set_submission_limits(
                self.budget * if alone { 1.0 } else { 0.5 },
                self.abort_after,
            );
            vk.set_prefill_budget((!alone).then_some(self.budget * 0.2));
            rounds.keep = alone;
            warm_up(vk, &mut rounds, how).map_err(text)?;
            vk.reset_prefill_learning();
            moe_vk::audit::leave_round();
        }
        if new {
            vk.end_proof();
        }
        vk.set_submission_limits(self.budget, self.abort_after);
        vk.set_prefill_budget(None);
        vk.set_draft_shortlist_enabled(self.shortlist);
        if self.fold {
            vk.set_decode_one(true).map_err(text)?;
        }
        vk.record_decode().map_err(text)?;
        Ok(started.elapsed().as_secs_f64())
    }
}

/// One round of the warm-up. The first reads a prompt near the longest context as a whole and
/// leaves it open; the others go back by one full chunk and read only that again, which is the
/// largest work of every prompt kernel.
fn warm_up(
    vk: &mut VkBackend,
    rounds: &mut WarmRounds,
    how: WarmUse,
) -> Result<(f64, Vec<u32>), moe_vk::Error> {
    let WarmUse {
        max_rows,
        chain,
        one,
        users,
        wide,
        write,
    } = how;
    use moe_core::{Backend as _, PassOptions};
    use moe_vk::head::SampleSpec;

    let started = std::time::Instant::now();
    let folds: &[usize] = if wide && max_rows >= 8 {
        &[1, 2, 3, 4, 8]
    } else {
        &[1, 2, 3, 4]
    };
    let desc = vk.desc().clone();
    let vocab = desc.vocab;
    let options = PassOptions {
        mtp_context: desc.mtp.is_some(),
    };
    // Kernels of the head that only a draw with `top_k` or `top_p` uses run alone first too.
    let ranks = vk.ranks();
    let draws = |at: usize, n: usize, vendor: bool| -> Vec<Option<SampleSpec>> {
        (0..n)
            .map(|i| {
                Some(SampleSpec {
                    top_k: if ranks && vendor && i == 0 { 40 } else { 0 },
                    position: (at + i + 1) as u64,
                    temperature: if vendor { 1.0 } else { 0.0 },
                    top_p: 1.0,
                    min_p: if vendor { 0.005 } else { 0.0 },
                    seed: 20261220,
                })
            })
            .collect()
    };
    // Write passes of every row stage up to `--max-pass-rows`, then one row alone.
    let mut two_rows = Vec::new();
    let mut write_passes =
        |vk: &mut VkBackend, conversation: u64, mut at: usize, seed: u64, vendor: bool| {
            let toks = warm_tokens(seed, 8 + 4 + 3 + 2 + 1 + 1, vocab);
            let mut next = 0;
            for size in [8usize, 4, 3, 2, 1].into_iter().filter(|&n| n <= max_rows) {
                let rows = warm_chain(conversation, at, &toks[next..next + size], true);
                vk.forward_draw(&rows, &options, &draws(at, size, vendor))?;
                if size == 2 {
                    two_rows.push(vk.last.submissions);
                }
                vk.commit(&(0..size as u32).collect::<Vec<_>>())?;
                at += size;
                next += size;
            }
            let rows = warm_chain(conversation, at, &toks[next..=next], false);
            vk.forward(&rows, &options)?;
            vk.commit(&[0])?;
            if desc.mtp.is_some() {
                vk.mtp_draft(conversation, toks[0], 3)?;
                // The same from a short list (nothing new where the backend drafts without lists).
                vk.set_draft_shortlist(
                    conversation,
                    &(0..vocab.min(4096) as u32).collect::<Vec<_>>(),
                );
                if chain {
                    vk.mtp_draft(conversation, toks[0], 1)?;
                    vk.mtp_draft(conversation, toks[0], 3)?;
                }
                vk.mtp_draft(conversation, toks[0], 2)?;
                if vk.last.draft_shortlist_steps != 2 {
                    return Err(moe_vk::Error::Plan("short list was not exercised".into()));
                }
                vk.set_draft_shortlist(conversation, &[]);
            }
            Ok::<(), moe_vk::Error>(())
        };
    let result = (|| {
        // The worker reads prompt.len()-1 with no outputs. The last prompt
        // token is the first row drawn by the writing driver.
        // A non-selecting short prefix and one near the configured context
        // limit cover both indexer paths. Fork to exercise both samplers and
        // the non-MTP path without rereading the prefix or changing weights.
        let spare = if vk.has_blocks() { BLOCK_ROWS + 8 } else { 32 };
        let longest = (rounds.context)
            .checked_sub(spare)
            .ok_or_else(|| moe_vk::Error::Plan("warmup needs 32 spare positions".into()))?;
        let short = desc.attn.topk.saturating_sub(24).clamp(32, 516);
        if longest <= desc.attn.topk || longest < short {
            return Err(moe_vk::Error::Plan(
                "warmup context too small for indexer".into(),
            ));
        }
        // A server that gives the buffers for reading back when idle builds them again between
        // requests: every round of the warm-up does so once, for the evidence of the kernels
        // that otherwise run during the load only.
        if vk.releases_prefill() {
            vk.release_prefill()?;
        }
        // The long conversation stays open next to the short one, a copy or all users.
        let stays = vk.max_conversations() as usize >= (users as usize + 2).max(3);
        let (skip, first) = match (rounds.prompts, rounds.beside) {
            (WarmPrompts::Longer, _) => (2, BESIDE),
            (_, true) => (1, BESIDE),
            (_, false) => (0, 0),
        };
        for (i, want) in [short, longest].into_iter().enumerate().skip(skip) {
            let conversation = first + i as u64 + 1;
            let chunk = vk.prefill_chunk().unwrap_or(2048).max(1);
            let tokens = warm_tokens(8, want, vocab);
            // Where the last full chunk begins, for a prompt that stays.
            let last = if i == 1 && stays {
                want.saturating_sub(chunk)
            } else {
                0
            };
            let mut from = 0;
            if let (1, Some(read)) = (i, &rounds.long) {
                vk.rollback(conversation, &read.before_last)?;
                from = last;
            } else {
                vk.open(conversation)?;
            }
            let ends = [last, want].into_iter().filter(|&end| end > from);
            for end in ends.collect::<Vec<_>>() {
                let mut task = vk.prefill_begin(moe_core::prefill::PrefillRequest {
                    conversation,
                    tokens: tokens[from..end].to_vec(),
                    options,
                    checkpoints_at: (from + chunk..end)
                        .step_by(chunk)
                        .chain(std::iter::once(end))
                        .map(|p| p as u64)
                        .collect(),
                    outputs: Vec::new(),
                    chunk,
                })?;
                if !task.is_native() && end - from >= vk.prefill_threshold() as usize {
                    return Err(moe_vk::Error::Plan("native prefill required".into()));
                }
                while !vk.prefill_step(&mut task)?.done {}
                if end == last {
                    let before_last = vk.checkpoint(conversation)?;
                    rounds.long = Some(WarmPrompt { before_last });
                }
                from = end;
            }
            if write {
                let copy = conversation + 100;
                for vendor in [false, true] {
                    vk.fork(conversation, copy, None)?;
                    // After both isolated rounds, at the longest prefix.
                    if one && users == 1 && i == 1 && vendor && moe_vk::audit::in_bundled_warmup() {
                        let toks = warm_tokens(9, 8, vocab);
                        for &n in folds {
                            vk.qualify_decode(
                                &warm_chain(copy, want, &toks[..n], true),
                                &options,
                                &draws(want, n, vendor),
                            )?;
                        }
                    }
                    write_passes(vk, copy, want, 9, vendor)?;
                    vk.close(copy)?;
                    if vk.has_head_screen() {
                        // The same row stages drawing without logits: the screened head.
                        vk.fork(conversation, copy, None)?;
                        let (mut at, mut next) = (want, 0);
                        let toks = warm_tokens(11, 8 + 4 + 3 + 2 + 1, vocab);
                        for size in [8usize, 4, 3, 2, 1].into_iter().filter(|&n| n <= max_rows) {
                            let rows = warm_chain(copy, at, &toks[next..next + size], false);
                            vk.forward_draw(&rows, &options, &draws(at, size, vendor))?;
                            if vk.last.head_screened_rows != size as u32 {
                                return Err(moe_vk::Error::Plan(
                                    "the screened head was not exercised".into(),
                                ));
                            }
                            vk.commit(&(0..size as u32).collect::<Vec<_>>())?;
                            at += size;
                            next += size;
                        }
                        vk.close(copy)?;
                    }
                    vk.fork(conversation, copy, None)?;
                    let rows = warm_chain(copy, want, &[1], true);
                    vk.forward_draw(
                        &rows,
                        &PassOptions { mtp_context: false },
                        &draws(want, 1, vendor),
                    )?;
                    vk.commit(&[0])?;
                    vk.close(copy)?;
                }
                if vk.has_blocks() {
                    // A block kept whole, and one that broke between two of its states.
                    for (vendor, keep) in [(false, 48), (true, 45)] {
                        vk.fork(conversation, copy, None)?;
                        let n = if vendor { BLOCK_ROWS } else { keep };
                        if want + n + 8 <= vk.max_context() as usize {
                            let rows = warm_chain(copy, want, &warm_tokens(12, n, vocab), false);
                            vk.forward_draw(&rows, &options, &draws(want, n, vendor))?;
                            vk.commit(&(0..keep as u32).collect::<Vec<_>>())?;
                        }
                        vk.close(copy)?;
                    }
                }
                // What only slow repeats kept from its fold gets one more round here: other work
                // lies between, the longest prefix is still there, and no request waits.
                if one && users == 1 && i == 1 && moe_vk::audit::in_bundled_warmup() {
                    vk.fork(conversation, copy, None)?;
                    let toks = warm_tokens(9, 8, vocab);
                    for &n in folds {
                        vk.requalify_decode(
                            &warm_chain(copy, want, &toks[..n], true),
                            &options,
                            &draws(want, n, true),
                        )?;
                    }
                    vk.close(copy)?;
                }
                if users > 1 {
                    let fold = one && i == 1 && moe_vk::audit::in_bundled_warmup();
                    warm_users(vk, conversation, want, users as usize, fold, chain, &draws)?;
                }
            }
            if i == 0 {
                vk.close(conversation)?;
                // Chunks up to a limit have expert kernels of their own. The short prompt ran them
                // too, but this is the largest work they get.
                let limit = (vk.small_experts_rows() as usize).min(longest);
                if limit > short {
                    warm_prompt(vk, conversation, limit, options)?;
                }
            } else if !rounds.keep || rounds.long.is_none() {
                rounds.long = None;
                vk.close(conversation)?;
            }
        }
        if rounds.prompts == WarmPrompts::First {
            return Ok(());
        }
        // The prompt kernels of longer contexts, on a prompt of two chunks.
        let conversation = first + 1;
        for class in vk.further_classes() {
            vk.warm_prefill_class(class)?;
            for n in [short, vk.prefill_chunk().unwrap_or(2048).max(1) + short] {
                warm_prompt(vk, conversation, n, options)?;
            }
        }
        vk.end_warm_classes()
    })();
    result.map(|()| (started.elapsed().as_secs_f64(), two_rows))
}

/// Reads a prompt of `n` tokens in a conversation that is closed again.
fn warm_prompt(
    vk: &mut VkBackend,
    conversation: u64,
    n: usize,
    options: moe_core::PassOptions,
) -> Result<(), moe_vk::Error> {
    use moe_core::Backend as _;
    let vocab = vk.desc().vocab;
    vk.open(conversation)?;
    let mut task = vk.prefill_begin(moe_core::prefill::PrefillRequest {
        conversation,
        tokens: warm_tokens(10, n, vocab),
        options,
        checkpoints_at: vec![n as u64],
        outputs: Vec::new(),
        chunk: vk.prefill_chunk().unwrap_or(2048).max(1),
    })?;
    while !vk.prefill_step(&mut task)?.done {}
    vk.close(conversation)
}

/// Rows of `n` in total over conversations that all stand at their entry of `at`, handed out
/// in turn: every conversation gets its first row before any gets a second one, as the
/// driver lays them out.
fn warm_spread(
    conversations: &[(u64, usize)],
    n: usize,
    tokens: &[u32],
) -> Vec<moe_core::RowRequest> {
    let users = conversations.len();
    (0..n)
        .map(|i| moe_core::RowRequest {
            row: moe_core::Row {
                conversation: conversations[i % users].0,
                position: (conversations[i % users].1 + i / users) as u64,
                parent: (i >= users).then(|| (i - users) as u32),
            },
            token: tokens[i],
            logits: true,
        })
        .collect()
}

/// The passes of several users: copies of `source` that share no page, so that a pass reads
/// as much context as with unrelated conversations. Every count of rows up to eight that
/// `users` conversations with at most one draft each can fill, and every count of users with
/// a draft each. With `fold` the plans of the row stages are proved on such rows first.
fn warm_users(
    vk: &mut VkBackend,
    source: u64,
    want: usize,
    users: usize,
    fold: bool,
    chain: bool,
    draws: &dyn Fn(usize, usize, bool) -> Vec<Option<moe_vk::head::SampleSpec>>,
) -> Result<(), moe_vk::Error> {
    use moe_core::{Backend as _, PassOptions};
    let desc = vk.desc();
    let (vocab, mtp) = (desc.vocab, desc.mtp.is_some());
    let options = PassOptions { mtp_context: mtp };
    let tokens = warm_tokens(10, 8, vocab);
    let mut convs: Vec<(u64, usize)> = Vec::new();
    for k in 0..users as u64 {
        vk.fork(source, 201 + k, None)?;
        vk.separate(201 + k)?;
        convs.push((201 + k, want));
    }
    if fold {
        for n in [1, 2, 3, 4, 8].into_iter().filter(|&n| n <= 2 * users) {
            let rows = warm_spread(&convs, n, &tokens);
            vk.qualify_decode(&rows, &options, &draws(want, n, false))?;
        }
    }
    let mut forms: Vec<(usize, usize)> = (2..=8.min(2 * users)).map(|n| (n, users)).collect();
    forms.extend((2..users.min(5)).map(|u| (2 * u, u)));
    if users > 3 {
        // Three users, one of them with a draft.
        forms.push((4, 3));
    }
    for (k, (n, u)) in forms.into_iter().enumerate() {
        let rows = warm_spread(&convs[..u], n, &tokens);
        vk.forward_draw(&rows, &options, &draws(want, n, k % 2 == 1))?;
        vk.commit(&(0..n as u32).collect::<Vec<_>>())?;
        for (i, c) in convs[..u].iter_mut().enumerate() {
            c.1 += (n - i.min(n)).div_ceil(u);
        }
    }
    if mtp {
        // Drafts of two conversations in turn, each from its own list.
        for (k, c) in convs[..2].iter().enumerate() {
            let first = (k * 1000).min(vocab / 4) as u32;
            let last = (first as usize + 2048).min(vocab) as u32;
            let list: Vec<u32> = std::iter::once(0).chain(first.max(1)..last).collect();
            vk.set_draft_shortlist(c.0, &list);
        }
        for c in [convs[0], convs[1], convs[0], convs[1]] {
            vk.mtp_draft(c.0, tokens[0], if chain { 1 } else { 2 })?;
        }
        warm_groups(vk, &convs, tokens[0])?;
    }
    for c in convs {
        vk.close(c.0)?;
    }
    if fold {
        // One more round, as with one user, on fresh copies at the same place.
        let mut convs: Vec<(u64, usize)> = Vec::new();
        for k in 0..users as u64 {
            vk.fork(source, 201 + k, None)?;
            vk.separate(201 + k)?;
            convs.push((201 + k, want));
        }
        for n in [1, 2, 3, 4, 8].into_iter().filter(|&n| n <= 2 * users) {
            let rows = warm_spread(&convs, n, &tokens);
            vk.requalify_decode(&rows, &options, &draws(want, n, false))?;
        }
        for c in convs {
            vk.close(c.0)?;
        }
    }
    Ok(())
}

/// Steps that draft for several of these conversations at once, where the backend has them:
/// two, three and four of them, greedy and with the noise of the sampler.
fn warm_groups(
    vk: &mut VkBackend,
    conversations: &[(u64, usize)],
    token: u32,
) -> Result<(), moe_vk::Error> {
    use moe_core::{Backend as _, DraftAsk, DraftPick, DraftPicker};
    struct Known(moe_engine::SamplerParams);
    impl DraftPicker for Known {
        fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
            None
        }
        fn sampling(&self, _: u64) -> Option<(moe_engine::SamplerParams, u64)> {
            Some((self.0.clone(), 1))
        }
    }
    let vocab = vk.desc().vocab;
    for (k, c) in conversations.iter().enumerate() {
        let first = (k * 1000).min(vocab / 4);
        let last = (first + 2048).min(vocab);
        // Rare tokens as well, for the rows a conversation has of its own.
        let own = (vocab - (k + 1) * 8 - 8..vocab - k * 8 - 8).map(|t| t as u32);
        // The first token, which a driver that computes nothing draws.
        let mut list = vec![0];
        list.extend((first as u32..last as u32).chain(own));
        list.sort_unstable();
        list.dedup();
        vk.set_draft_shortlist(c.0, &list);
    }
    for n in 2..=vk.drafts_together().min(conversations.len()) {
        for sampler in [
            moe_engine::SamplerParams::greedy(),
            moe_engine::SamplerParams::default(),
        ] {
            let asks: Vec<DraftAsk> = conversations[..n]
                .iter()
                .map(|c| DraftAsk {
                    conversation: c.0,
                    first_token: token,
                    steps: 1,
                })
                .collect();
            let steps = vk.grouped_drafts().1;
            vk.mtp_draft_group(&asks, &mut Known(sampler))?;
            if vk.grouped_drafts().1 != steps + 1 {
                return Err(moe_vk::Error::Plan(
                    "drafts for several conversations were not exercised".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Rehearsal: `users` conversations as long as the stores have addresses for, together in write
/// passes and drafts, as after hours of use. What the lists and tables of a pass are too small
/// for, or what one submission would take too long for, shows here and not in an answer.
pub fn rehearse_long(
    vk: &mut VkBackend,
    users: usize,
    format: moe_vk::kvstore::StorePrecision,
) -> Result<serde_json::Value, moe_vk::Error> {
    use moe_core::{Backend as _, PassOptions};
    let desc = vk.desc();
    let (vocab, mtp) = (desc.vocab, desc.mtp.is_some());
    let options = PassOptions { mtp_context: mtp };
    let most = moe_vk::backend::memory::most_tokens(format, moe_vk::attn::AttnShape::NANO.head_dim);
    let each = (vk.max_context() as usize).min(most as usize / users) - 2048;
    let chunk = vk.prefill_chunk().unwrap_or(2048);
    let mut convs: Vec<(u64, usize)> = (0..users as u64).map(|k| (301 + k, each)).collect();
    for c in &convs {
        vk.open(c.0)?;
        read_prompt(vk, c.0, each, chunk)?;
    }
    let draws = |n: usize| -> Vec<Option<moe_vk::head::SampleSpec>> {
        let one = |i| moe_vk::head::SampleSpec {
            top_k: 0,
            position: (each + i + 1) as u64,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: 1,
        };
        (0..n).map(|i| Some(one(i))).collect()
    };
    let tokens = warm_tokens(10, 8, vocab);
    let mut passes = Vec::new();
    for n in [users, 8.min(2 * users)] {
        let rows = warm_spread(&convs, n, &tokens);
        vk.forward_draw(&rows, &options, &draws(n))?;
        passes.push(serde_json::json!({"rows": n, "submissions": vk.last.submissions}));
        vk.commit(&(0..n as u32).collect::<Vec<_>>())?;
        for (i, c) in convs.iter_mut().enumerate() {
            c.1 += (n - i.min(n)).div_ceil(users);
        }
    }
    let mut together = 0;
    if mtp && vk.drafts_together() > 1 {
        let before = vk.grouped_drafts().0;
        // More context than one submission may score is drafted one after the other.
        let refused = warm_groups(vk, &convs, tokens[0]).is_err();
        together = vk.grouped_drafts().0 - before;
        if refused && together == 0 {
            for c in &convs {
                vk.mtp_draft(c.0, tokens[0], 1)?;
            }
        }
    }
    let plans = vk.write_plans();
    let longest = plans.iter().map(|p| p.2).fold(0.0, f64::max);
    for c in convs {
        vk.close(c.0)?;
    }
    Ok(
        serde_json::json!({"event": "rehearsed_long", "users": users, "tokens_each": each,
        "passes": passes, "longest_estimate_s": longest, "drafts_together": together}),
    )
}

/// A chain of rows of one conversation from position `start`.
fn warm_chain(
    conversation: u64,
    start: usize,
    tokens: &[u32],
    logits: bool,
) -> Vec<moe_core::RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| moe_core::RowRequest {
            row: moe_core::Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits,
        })
        .collect()
}

/// Deterministic tokens clear of the special tokens at the start of the vocabulary.
fn warm_tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let first = 1000.min(vocab as u64 / 2);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            u32::try_from(first + s % (vocab as u64 - first).max(1)).unwrap_or(0)
        })
        .collect()
}

/// The directory for files moe keeps for itself.
pub fn own_cache_dir() -> Result<PathBuf, String> {
    let env = |name| std::env::var_os(name).map(PathBuf::from);
    crate::prepare::default_dir(env("XDG_CACHE_HOME"), env("HOME"))
}

/// A check of the weight files for the log.
pub fn checked_json(c: &moe_pack::check::Checked) -> serde_json::Value {
    serde_json::json!({
        "compared_gb": c.compared_bytes as f64 / 1e9,
        "files": c.files,
        "as_published": c.published,
        "first_seen": c.new_files,
        "hash_s": c.hash_seconds,
        "rest_s": c.rest_seconds,
        "not_kept": c.not_kept,
    })
}

/// The context length `params.json` names, or [`DEFAULT_CONTEXT`].
fn context_length(dir: &Path) -> u32 {
    std::fs::read(dir.join("params.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|params| params.get("max_position_embeddings")?.as_u64())
        .map_or(DEFAULT_CONTEXT, |n| u32::try_from(n).unwrap_or(u32::MAX))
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

/// [`load`] for a server: afterwards the file of `head_screen` (half a GB) is on the device only.
pub fn load_once(
    dir: &Path,
    model_id: Option<&str>,
    args: &mut BackendArgs,
) -> Result<Loaded, String> {
    let loaded = load(dir, model_id, args)?;
    args.screen = None;
    Ok(loaded)
}

/// Opens the checkpoint and the tokenizer in `dir` on the chosen backend. Every failure names
/// the path.
pub fn load(dir: &Path, model_id: Option<&str>, args: &BackendArgs) -> Result<Loaded, String> {
    check_dir(dir)?;
    let model = dir;
    let mut args = args.clone();
    if args.head_screen.is_some() && args.screen.is_none() {
        match crate::prepare::Screen::of(dir, &args).and_then(|s| s.open()) {
            Ok(screen) => args.screen = Some(screen),
            // Nobody named a file: it only makes things faster.
            Err(e) if args.head_screen.as_deref() == Some(Path::new("auto")) => {
                eprintln!(
                    "{}",
                    serde_json::json!({"event": "head_screen", "used": false, "reason": e})
                );
                args.head_screen = None;
            }
            Err(e) => return Err(e),
        }
    }
    // On the processor and before the device is opened. A server has chosen already.
    if args.packed.is_none() {
        crate::calibrate::choose(model, &mut args, false)?;
    }
    let args = &args;
    let cache = args.kernel_cache_dir();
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
    let context_length = context_length(dir);
    let model_id = match model_id {
        Some(id) => id.to_owned(),
        None => dir
            .canonicalize()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "moe".to_owned()),
    };
    let (backend, backend_name, context_length, memory_plan) = if use_vulkan {
        let context = context_length.min(args.max_context);
        let (vk, plan) = load_vulkan(dir, args, context).map_err(|e| {
            if crate::profile::is_cache_error(&e) {
                return e;
            }
            format!(
                "cannot load the model in {} on the Vulkan backend: {e}",
                dir.display()
            )
        })?;
        let mut name = format!(
            "moe-vk (Vulkan, {}, tier {}, kernels {}: {})",
            vk.gpu().caps().device_name,
            args.weights(),
            vk.kernel_tuning().name,
            vk.kernel_generations().summary()
        );
        if let Some(walk) = vk.kernel_cache_walk() {
            name.push_str(&format!(
                " [walk over the kernel cache of `{}`: computes nothing]",
                walk.device
            ));
        }
        (AnyBackend::Vulkan(Box::new(vk)), name, context, Some(plan))
    } else {
        let (recipe, as_stored) = tier(&args.tier)?;
        let packed = args.packed.as_ref().and_then(|p| p.cache.as_deref());
        let source = match &recipe {
            _ if packed.is_some() => WeightSource::Cache(packed.ok_or("no packed weights")?),
            Some(r) => WeightSource::Recipe(r),
            None if as_stored => WeightSource::Checkpoint(WeightMode::Bf16),
            None => WeightSource::Checkpoint(WeightMode::Fp8),
        };
        let model = RefModel::load_from(dir, source)
            .map_err(|e| format!("cannot load the model in {}: {e}", dir.display()))?;
        let name = if args.tier == "exact" {
            "moe-ref (scalar CPU reference)".to_owned()
        } else {
            format!("moe-ref (scalar CPU reference, tier {})", args.weights())
        };
        (
            AnyBackend::Reference(Box::new(RefBackend::new(model))),
            name,
            context_length,
            None,
        )
    };
    let tekken = dir.join("tekken.json");
    let tokenizer = Tekken::from_file(&tekken)
        .map_err(|e| format!("cannot load the tokenizer {}: {e}", tekken.display()))?;
    Ok(Loaded {
        backend,
        memory_plan,
        prefill_chunk: args.prefill_chunk,
        copy_rows: copy_rows(args),
        copy_edits: args.copy_edits || args.profile.as_ref().is_some_and(|p| p.copy_edits),
        copy_blocks: copy_blocks(args),
        sure_source: args.sure_source,
        keep_shortlist: args.keep_shortlist
            || args.profile.as_ref().is_some_and(|p| p.keep_shortlist),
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
pub fn host_available() -> Option<u64> {
    if let Some(meminfo) = moe_vk::headroom::meminfo() {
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

/// Parses `--users`.
pub fn parse_users(value: &str) -> Result<u32, String> {
    match value {
        "1" => Ok(1),
        "2" => Ok(2),
        "4" => Ok(4),
        "8" => Ok(8),
        _ => Err("expected 1, 2, 4 or 8".into()),
    }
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
        "1-2" => Ok(Policy::OneOrTwo),
        other => other
            .parse::<usize>()
            .map(Policy::FixedDepth)
            .map_err(|_| format!("draft: expected gate, off, all, 1-2 or a depth, got {other:?}")),
    }
}

/// `--copy-rows`, else what the device profile says.
pub(crate) fn copy_rows(args: &BackendArgs) -> usize {
    args.copy_rows
        .or(args.profile.as_ref().map(|p| p.copy_rows))
        .unwrap_or(0)
}

/// `--copy-blocks` or the device profile, where chains are copied at all.
pub fn copy_blocks(args: &BackendArgs) -> bool {
    copy_rows(args) > 0
        && (args.copy_blocks || args.profile.as_ref().is_some_and(|p| p.copy_blocks))
}

/// Parses `--copy-rows`: 0 or 2 to 8, the widest pass every backend computes with the bits of
/// single rows. Longer chains would have to go through the prompt path, which rounds
/// differently on some devices.
pub fn parse_copy_rows(value: &str) -> Result<usize, String> {
    match value.trim().parse::<usize>() {
        Ok(n) if n == 0 || (2..=8).contains(&n) => Ok(n),
        _ => Err(format!("copy rows: expected 0 or 2 to 8, got {value:?}")),
    }
}

/// Rows of the longest block of `--copy-blocks`.
pub const BLOCK_ROWS: usize = 128;

/// Rate from which `--sure-source` leaves out the draft step. A pass is worth 1 + rate
/// tokens; without the step it is about 8 percent shorter, which pays from here on even
/// against a draft head that is right nine times in ten.
pub const SURE: f64 = 0.75;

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
        copy: moe_engine::CopyConfig {
            edits: loaded.copy_edits,
            blocks: if loaded.copy_blocks { BLOCK_ROWS } else { 0 },
            ..moe_engine::CopyConfig::up_to(loaded.copy_rows)
        },
        sure_source: if loaded.sure_source { SURE } else { 0.0 },
        shortlist_keep: loaded.keep_shortlist,
        // The engine takes the vendor's recommendation from the model description.
        recommended_sampling: None,
        // 0: the backend's preference.
        prefill_chunk: loaded.prefill_chunk.unwrap_or(0),
        ..EngineConfig::default()
    }
}

/// Exact reuse on the loaded backend: the attention of the prompt path rounds four rows
/// together, and it reads prompts from its threshold on.
pub fn exact_reuse(loaded: &Loaded) -> moe_engine::ExactReuse {
    let special = |name: &&str| loaded.tokenizer.special_id(name);
    moe_engine::ExactReuse {
        step: 4,
        min: VkOptions::default().prefill_threshold as usize,
        native: loaded.vulkan,
        parts: ["[INST]", "[AVAILABLE_TOOLS]", "[TOOL_RESULTS]"]
            .iter()
            .filter_map(special)
            .collect(),
        grid: 4096,
        slack: 8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_rows_stay_within_an_exact_pass() {
        assert_eq!(parse_copy_rows("0"), Ok(0));
        assert_eq!(parse_copy_rows("8"), Ok(8));
        for bad in ["1", "9", "32", "-1", "x"] {
            assert!(parse_copy_rows(bad).is_err(), "{bad}");
        }
    }

    /// Conversations are held as long as the plan and the free memory have room: more with a
    /// short context, fewer with many users, and never beyond a limit that was given.
    #[test]
    fn as_many_conversations_are_held_as_fit() {
        #[derive(clap::Parser)]
        struct Only {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let root = moe_format::testing::TempDir::new("held").unwrap();
        let dir = root.path().join("headers");
        crate::kernels::write_headers(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), "{}").unwrap();
        let sized = |users: &str, context: &str| {
            let mut args = <Only as clap::Parser>::try_parse_from([
                "x",
                "--device-profile",
                "radeon-8060s",
                "--users",
                users,
                "--max-context",
                context,
            ])
            .unwrap()
            .backend;
            args.resolve_profile().unwrap();
            args
        };
        // Into the memory limit, and all states into one buffer.
        let fits = |args: &BackendArgs, held: u32| {
            let args = BackendArgs {
                hold: Some(held),
                ..args.clone()
            };
            let plan = plan_only(&dir, &args).unwrap();
            let states = &plan["runtime_estimate_bytes"]["gdp_state_pool"];
            plan["fits_max_device_bytes"] == true
                && states.as_u64().unwrap() <= moe_vk::device::BUFFER_LIMIT
        };
        let mut last = u32::MAX;
        for (users, context) in [
            ("1", "8192"),
            ("1", "24576"),
            ("8", "24576"),
            ("8", "49152"),
        ] {
            let args = sized(users, context);
            let held = held_that_fit(&dir, &args, None, None).unwrap();
            assert!(held < last, "{users} users, {context}: {held}");
            assert!(fits(&args, held) && !fits(&args, held + 1), "{held}");
            assert_eq!(held_that_fit(&dir, &args, Some(3), None), Ok(3));
            last = held;
        }
        let args = sized("8", "24576");
        let all = held_that_fit(&dir, &args, None, None).unwrap();
        assert!(all > 10, "{all}");
        // Less free memory, fewer places; at least one is left to the plan to judge.
        let free = |gb: u64| held_that_fit(&dir, &args, None, Some(gb * 1_000_000_000)).unwrap();
        assert_eq!(free(200), all);
        assert!(free(97) < all && free(97) > 1);
        assert_eq!(free(20), 1);
        // Memory promised to parked conversations is not free for places on the device.
        let parked = |gb: u64| {
            let mut args = args.clone();
            args.park_bytes = gb * 1_000_000_000;
            held_that_fit(&dir, &args, None, Some(107_000_000_000)).unwrap()
        };
        assert_eq!((parked(0), parked(10)), (free(107), free(97)));
        assert!(parked(10) < parked(0));
    }

    /// A load leaves what `--keep-free` and `--park-bytes` ask for, not only its own distance.
    #[test]
    fn a_load_leaves_what_was_promised() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let margin = |words: &[&str], park: u64| {
            let line = [&["moe", "--backend", "vulkan"][..], words].concat();
            let mut args = Line::try_parse_from(line).unwrap().backend;
            args.park_bytes = park;
            vulkan_options(&args, 8192).unwrap().load.host_margin
        };
        let usual = moe_vk::headroom::HOST_MARGIN;
        assert_eq!(margin(&[], 0), usual);
        assert_eq!(margin(&[], 5 << 30), usual + (5 << 30));
        let grow = |free| margin(&["--grow-context", "--keep-free", free], 0);
        assert_eq!(grow("40G"), parse_bytes("40G").unwrap());
        assert_eq!(grow("1G"), usual);
    }

    /// The server keeps no copy of the screen in its own memory once it is on the device.
    #[test]
    fn the_screen_goes_after_the_load() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let line = ["moe", "--backend", "reference"];
        let mut args = Line::try_parse_from(line).unwrap().backend;
        let screen = std::sync::Arc::new(moe_vk::head::screen::ScreenData::blank(64));
        let held = std::sync::Arc::downgrade(&screen);
        args.screen = Some(screen);
        let loaded = load_once(Path::new(&dir), None, &mut args).unwrap();
        assert!(held.upgrade().is_none());
        drop(loaded);
    }

    #[test]
    fn strict_first_use() {
        assert_eq!(first_use_limit(0.07, None), Ok(0.07));
        assert!(first_use_limit(0.301, None).is_err());
        assert!(first_use_limit(0.07, Some(0.07)).is_err());
    }
}
