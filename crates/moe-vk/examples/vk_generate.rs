//! The one program for a run on the target device: plans the memory of a
//! model directory, loads it onto the device (streamed from the mapped
//! files, with progress), reads a prompt (text through the tokenizer, a file
//! of token ids, or random ids), writes tokens with the Vulkan backend (the
//! prompt through the prefill path in chunks, or with `--write-path` in
//! passes of eight rows; then one row per pass with the token drawn on the
//! device), optionally compares every position with the
//! reference backend, and prints counters and times as JSON without host
//! names or paths.
//!
//! ```text
//! vk_generate /path/to/model --tier exact --text "Hello" --gen 32 --out report.json
//! vk_generate /path/to/model --plan-only
//! ```
//!
//! Prompt: `--text T`, `--text-file F` (tokenized with the model's
//! `tekken.json`, a BOS in front unless `--no-bos`), `--tokens F` (token ids
//! separated by blanks, commas or new lines), otherwise `--prompt N` random
//! ids (seeded).
//!
//! Options: `--tier exact|bf16|fast|fast-v0|dense8-v0|<recipe.json>`
//! (storage of the dense tensors: a tier of the engine or a precision recipe
//! of `moe-pack`, packed in memory exactly as `moe-pack` packs it),
//! `--gen N`, `--chunk N` (rows per prompt pass; default the prefill chunk,
//! or 8 on the write path), `--write-path` (the prompt token by token through
//! the write kernels, for comparison), `--prefill-threshold N` (rows of one
//! conversation in a pass from which the prefill path reads them, default
//! 32), `--prefill-chunk N` (rows per prefill chunk, default 2048),
//! `--prefill-tflops X` (rate the prefill planner starts from; without it the
//! device profile, else 0.2; it follows the measured submissions),
//! `--prefill-profile` (one stage per submission: seconds per kind of work
//! in `run.prompt_path.profile_s`; slower), `--prefill-standard-experts`
//! (the standard grouped expert kernels instead of the searched ones; same
//! bits), `--prefill-gdp-plan auto|head|default|l4-g8-ahead|l4-g16-ahead`
//! (the GDP state kernel of the prefill path; `auto` is the device profile;
//! every plan gives the same bits), `--sampled` (vendor
//! sampling: temperature 1, `min_p` 0.005; default greedy), `--seed S`,
//! `--mtp` (feed the MTP block, draft three tokens at the end),
//! `--prefill-rounding exact|device-f16` (rounding class of the prefill
//! products; `device-f16` uses the device's FP16 matrix instructions and
//! needs cooperative matrices; default `exact`), `--prefill-check ROWS`
//! (with `device-f16`: copy the inputs and outputs of the products of the
//! first chunk, ROWS rows each, and check every copied output against the
//! bound of the class: `run.prompt_path.f16_check`; exit code 1 when an
//! output lies outside), `--f16-compile-only` (translate the kernels of the
//! class into the cache without running them: for `--warm-cache` on a
//! machine without cooperative matrices),
//! `--compare-ref` (after the timed run: the same tokens through the device
//! again with logits and trace, the device freed, then through the reference
//! backend; per position logit deviation, top-1, experts, drawn tokens),
//! `--measured` (time every submission), `--max-context N`, `--cache-dir D`
//! (kernel cache; default `MOE_VK_CACHE_DIR`), `--warm-cache` (build every
//! program of every row stage, draw and draft once, then stop: fills the
//! kernel cache), `--plan-only` (memory plan from the headers, no device),
//! `--out FILE`, `--quiet` (no progress on stderr), `--kv f32|fp8` (precision
//! of the key/value and indexer-key stores; `f32` is the exact tier's).
//! `--kernel-tuning device|standard|radeon-8060s|radeon-8060s-g128|radeon-8060s-standard-order|FILE.json` (kernel
//! variants per kernel kind and row stage, see `moe_vk::kernel_choice`;
//! default `device`: the built-in choice for the device), `--warm-kernels`
//! (with `--warm-cache`: also build the programs of every kernel variant the
//! model can choose, so that a cache filled this way serves every tuning
//! file), `--runs FILE` (one load, a list of runs: see `read_runs`; one JSON
//! line per run in `--out`), `--gpu-timestamps` (GPU timestamps between the parts of every
//! write-path pass: GPU seconds per part and per row stage under
//! `run.gpu_time`; without it the programs are unchanged),
//! `--kernel-cache-for this|DEVICE` (do not compute: walk the kernel cache
//! for the run or the runs. The model is loaded and every step goes through
//! its programs, so that each kernel is looked up in the cache and, with a
//! shader compiler, compiled into it; no kernel runs, no result is written,
//! the report lists the kernels. With a device name the backend reports the
//! identity of that device and so chooses its kernels; without a compiler
//! the walk is a check that fails if a kernel is missing).
//!
//! Limits: `--max-gpu-bytes N` (stop before allocating when the plan needs
//! more), `--time-limit S` (no new step after S seconds; a guard ends the
//! process S + 120 seconds after the start whatever it is doing),
//! `--fence-timeout S` (longest wait for one submission; default 20),
//! `--budget S` (planning target per submission, default 0.3),
//! `--abort-after S` (a submission that runs longer stops the run with a
//! safety stop; default max(1, 3 × budget), that is 1 s at the default
//! budget; at least the budget), `--first-use-abort-after S` (an abort limit
//! of its own for the submissions that use something for the first time: the
//! upload of the model, the first pass of every program, a first chunk of
//! the prefill path, `--warm-cache`; not below the abort limit. Without it
//! the abort limit holds from the first submission on; the report names
//! both under `settings`).
//! `--plan-gbps G` (bandwidth the planner assumes, default 10).
//!
//! Exit code: 0 done, 1 an error or a mismatch with the reference, 2 no
//! usable device or no shader compiler, 3 the device stopped answering (lost
//! or reset by the driver), 4 the time limit was reached.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions, runtime_estimate};
use moe_vk::head::SampleSpec;
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::model::{DeviceModel, LoadOptions, Precision};
use moe_vk::{DeviceConfig, Gpu, Kernels, RunMode};
use serde_json::{Value, json};

#[derive(Clone)]
struct Args {
    dir: PathBuf,
    tier: String,
    text: Option<String>,
    tokens_file: Option<PathBuf>,
    bos: bool,
    prompt: usize,
    generate: usize,
    chunk: usize,
    sampled: bool,
    seed: u64,
    mtp: bool,
    compare: bool,
    measured: bool,
    max_context: u32,
    cache_dir: Option<PathBuf>,
    out: Option<PathBuf>,
    plan_only: bool,
    warm: bool,
    max_gpu_bytes: Option<u64>,
    time_limit: Option<f64>,
    fence_timeout: f64,
    budget: f64,
    abort_after: Option<f64>,
    /// `--first-use-abort-after`: an abort limit of its own for first uses.
    first_use_abort_after: Option<f64>,
    plan_gbps: f64,
    quiet: bool,
    kv_fp8: bool,
    prefill_threshold: u32,
    prefill_chunk: u32,
    prefill_tflops: Option<f64>,
    prefill_profile: bool,
    prefill_standard_experts: bool,
    prefill_gdp: moe_vk::prefill::gdpseq::GdpKernel,
    prefill_rounding: moe_vk::prefill::f16::PrefillRounding,
    prefill_audit: Option<u32>,
    f16_compile_only: bool,
    chunk_given: bool,
    kernel_tuning: String,
    warm_kernels: bool,
    gpu_timestamps: bool,
    all_barriers: bool,
    runs: Option<PathBuf>,
    hash_logits: bool,
    probe_rows: Vec<usize>,
    probe_passes: usize,
    prefill_attn_plain: bool,
    /// `--kernel-cache-for`: walk the kernel cache instead of computing.
    kernel_cache_for: Option<moe_vk::device::WalkDevice>,
}

const USAGE: &str = "usage: vk_generate <model-dir> [--tier exact|bf16|fast|fast-v0|dense8-v0|FILE.json] [--text T | --text-file F | --tokens F | --prompt N] [--gen N] [--chunk N] [--sampled] [--seed S] [--mtp] [--compare-ref] [--measured] [--max-context N] [--cache-dir D] [--warm-cache] [--plan-only] [--max-gpu-bytes N] [--time-limit S] [--fence-timeout S] [--budget S] [--abort-after S] [--first-use-abort-after S] [--plan-gbps G] [--no-bos] [--kv f32|fp8] [--write-path] [--prefill-threshold N] [--prefill-chunk N] [--prefill-tflops X] [--prefill-profile] [--prefill-standard-experts] [--prefill-gdp-plan P] [--prefill-attn-plain] [--prefill-rounding exact|device-f16] [--prefill-check ROWS] [--f16-compile-only] [--kernel-tuning device|standard|radeon-8060s|radeon-8060s-g128|radeon-8060s-standard-order|FILE.json] [--warm-kernels] [--gpu-timestamps] [--all-barriers] [--runs FILE.json] [--kernel-cache-for this|radeon-8060s-radv] [--quiet] [--out FILE]";

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let dir = it.next().ok_or(USAGE)?;
    if dir == "--help" || dir == "-h" {
        return Err(USAGE.into());
    }
    let mut a = Args {
        dir: PathBuf::from(dir),
        tier: "exact".into(),
        text: None,
        tokens_file: None,
        bos: true,
        prompt: 32,
        generate: 16,
        chunk: 8,
        sampled: false,
        seed: 1,
        mtp: false,
        compare: false,
        measured: false,
        max_context: 8192,
        cache_dir: std::env::var_os("MOE_VK_CACHE_DIR")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from),
        out: None,
        plan_only: false,
        warm: false,
        max_gpu_bytes: None,
        time_limit: None,
        fence_timeout: 20.0,
        budget: 0.3,
        abort_after: None,
        first_use_abort_after: None,
        plan_gbps: 10.0,
        quiet: false,
        kv_fp8: false,
        prefill_threshold: 32,
        prefill_chunk: 2048,
        prefill_tflops: None,
        prefill_profile: false,
        prefill_standard_experts: false,
        prefill_gdp: moe_vk::prefill::gdpseq::GdpKernel::Auto,
        prefill_rounding: moe_vk::prefill::f16::PrefillRounding::Exact,
        prefill_audit: None,
        f16_compile_only: false,
        chunk_given: false,
        kernel_tuning: "device".into(),
        warm_kernels: false,
        gpu_timestamps: false,
        all_barriers: false,
        runs: None,
        hash_logits: false,
        probe_rows: Vec::new(),
        probe_passes: 8,
        prefill_attn_plain: false,
        kernel_cache_for: None,
    };
    fn val(it: &mut impl Iterator<Item = String>, name: &str) -> Result<String, String> {
        it.next().ok_or(format!("{name} needs a value"))
    }
    fn num<T: std::str::FromStr>(v: String, name: &str) -> Result<T, String>
    where
        T::Err: std::fmt::Display,
    {
        v.parse::<T>().map_err(|e| format!("{name}: {e}"))
    }
    while let Some(arg) = it.next() {
        let name = arg.clone();
        match arg.as_str() {
            "--tier" => a.tier = val(&mut it, &name)?,
            "--text" => a.text = Some(val(&mut it, &name)?),
            "--text-file" => {
                let p = val(&mut it, &name)?;
                a.text = Some(std::fs::read_to_string(&p).map_err(|e| format!("{name}: {e}"))?);
            }
            "--tokens" => a.tokens_file = Some(PathBuf::from(val(&mut it, &name)?)),
            "--prompt" => a.prompt = num(val(&mut it, &name)?, &name)?,
            "--gen" => a.generate = num(val(&mut it, &name)?, &name)?,
            "--chunk" => {
                a.chunk = num(val(&mut it, &name)?, &name)?;
                a.chunk_given = true;
            }
            "--write-path" => a.prefill_threshold = 0,
            "--prefill-threshold" => a.prefill_threshold = num(val(&mut it, &name)?, &name)?,
            "--prefill-chunk" => a.prefill_chunk = num(val(&mut it, &name)?, &name)?,
            "--prefill-tflops" => a.prefill_tflops = Some(num(val(&mut it, &name)?, &name)?),
            "--prefill-profile" => a.prefill_profile = true,
            "--prefill-standard-experts" => a.prefill_standard_experts = true,
            "--prefill-rounding" => {
                let v = val(&mut it, &name)?;
                a.prefill_rounding = moe_vk::prefill::f16::PrefillRounding::from_name(&v).ok_or(
                    format!("--prefill-rounding: unknown class {v} (exact, device-f16)"),
                )?;
            }
            "--prefill-check" => a.prefill_audit = Some(num(val(&mut it, &name)?, &name)?),
            "--f16-compile-only" => a.f16_compile_only = true,
            "--prefill-gdp-plan" => {
                use moe_vk::prefill::gdpseq::{
                    GdpKernel, GdpSeqPlan, PLAN_L4_G8_AHEAD, PLAN_L4_G16_AHEAD,
                };
                a.prefill_gdp = match val(&mut it, &name)?.as_str() {
                    "auto" => GdpKernel::Auto,
                    "head" => GdpKernel::Head,
                    "default" => GdpKernel::Seq(GdpSeqPlan::DEFAULT),
                    "l4-g8-ahead" => GdpKernel::Seq(PLAN_L4_G8_AHEAD),
                    "l4-g16-ahead" => GdpKernel::Seq(PLAN_L4_G16_AHEAD),
                    other => return Err(format!("--prefill-gdp-plan: unknown plan {other}")),
                };
            }
            "--seed" => a.seed = num(val(&mut it, &name)?, &name)?,
            "--max-context" => a.max_context = num(val(&mut it, &name)?, &name)?,
            "--cache-dir" => a.cache_dir = Some(PathBuf::from(val(&mut it, &name)?)),
            "--out" => a.out = Some(PathBuf::from(val(&mut it, &name)?)),
            "--max-gpu-bytes" => a.max_gpu_bytes = Some(num(val(&mut it, &name)?, &name)?),
            "--time-limit" => a.time_limit = Some(num(val(&mut it, &name)?, &name)?),
            "--fence-timeout" => a.fence_timeout = num(val(&mut it, &name)?, &name)?,
            "--budget" => a.budget = num(val(&mut it, &name)?, &name)?,
            "--abort-after" => a.abort_after = Some(num(val(&mut it, &name)?, &name)?),
            "--first-use-abort-after" => {
                a.first_use_abort_after = Some(num(val(&mut it, &name)?, &name)?);
            }
            "--plan-gbps" => a.plan_gbps = num(val(&mut it, &name)?, &name)?,
            "--sampled" => a.sampled = true,
            "--mtp" => a.mtp = true,
            "--compare-ref" => a.compare = true,
            "--measured" => a.measured = true,
            "--plan-only" => a.plan_only = true,
            "--warm-cache" => a.warm = true,
            "--warm-kernels" => a.warm_kernels = true,
            "--gpu-timestamps" => a.gpu_timestamps = true,
            "--all-barriers" => a.all_barriers = true,
            "--prefill-attn-plain" => a.prefill_attn_plain = true,
            "--runs" => a.runs = Some(PathBuf::from(val(&mut it, &name)?)),
            "--kernel-cache-for" => {
                a.kernel_cache_for = Some(
                    moe_vk::device::WalkDevice::from_name(&val(&mut it, &name)?)
                        .map_err(|e| e.to_string())?,
                );
            }
            "--kernel-tuning" => a.kernel_tuning = val(&mut it, &name)?,
            "--no-bos" => a.bos = false,
            "--quiet" => a.quiet = true,
            "--kv" => {
                a.kv_fp8 = match val(&mut it, &name)?.as_str() {
                    "f32" => false,
                    "fp8" => true,
                    other => return Err(format!("--kv: f32 or fp8, not `{other}`")),
                }
            }
            other => return Err(format!("unknown option {other}\n{USAGE}")),
        }
    }
    // The prompt goes in passes of `--chunk` rows: with the prefill path a
    // pass is one chunk of it, otherwise eight rows by default.
    if !a.chunk_given {
        a.chunk = if a.prefill_threshold > 0 && !a.kv_fp8 {
            a.prefill_chunk as usize
        } else {
            8
        };
    }
    if a.chunk == 0 || a.chunk as u64 > u64::from(a.max_context) {
        return Err("--chunk must be in 1..=max-context".into());
    }
    if a.prefill_chunk == 0 || a.prefill_tflops.is_some_and(|t| t.is_nan() || t <= 0.0) {
        return Err("--prefill-chunk and --prefill-tflops must be positive".into());
    }
    if !(0.01..=1.5).contains(&a.budget) {
        return Err("--budget must be in 0.01..=1.5 seconds".into());
    }
    if let Some(s) = a.abort_after
        && !(s >= a.budget && s <= 60.0)
    {
        return Err("--abort-after must be in budget..=60 seconds".into());
    }
    if let Some(f) = a.first_use_abort_after
        && !(f >= a.abort_s() && f <= 60.0)
    {
        return Err(format!(
            "--first-use-abort-after must be at least the abort limit ({}) and at most 60 seconds",
            a.abort_s()
        ));
    }
    if a.plan_gbps <= 0.0 {
        return Err("--plan-gbps must be positive".into());
    }
    Ok(a)
}

/// The storage of the dense tensors: a tier of the engine (`exact`, `bf16`,
/// `fast`) or a precision recipe of `moe-pack` (`fast-v0`, `dense8-v0`, or
/// a recipe file ending in `.json`).
fn precision(tier: &str) -> Result<(Precision, Option<moe_pack::Recipe>), String> {
    let named = |name: &str| Precision {
        name: name.to_string(),
        classes: Vec::new(),
    };
    match tier {
        "exact" => Ok((Precision::exact(), None)),
        "bf16" | "as-stored" => Ok((Precision::as_stored(), None)),
        "fast" => Ok((Precision::fast(), None)),
        file if file.ends_with(".json") => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("--tier: {e}"))?;
            let r = moe_pack::Recipe::from_json(&text).map_err(|e| format!("--tier: {e}"))?;
            Ok((named(&r.name), Some(r)))
        }
        name => match moe_pack::Recipe::builtin(name) {
            Some(r) => Ok((named(name), Some(r))),
            None => Err(format!(
                "unknown tier `{name}` (exact, bf16, fast, fast-v0, dense8-v0 or a recipe file)"
            )),
        },
    }
}

fn random_tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Stay clear of the special tokens at the start of the vocabulary.
            (1000 + s % (vocab as u64 - 1000).max(1)) as u32
        })
        .collect()
}

fn read_token_file(path: &Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("--tokens: {e}"))?;
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .map_err(|e| format!("--tokens: `{s}`: {e}"))
        })
        .collect()
}

fn chain(conversation: u64, start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits,
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Distance between the k-th and the (k+1)-th largest key of a row.
fn boundary_gap(keys: &[f32], k: usize) -> f32 {
    let mut s: Vec<f32> = keys.to_vec();
    s.sort_by(|a, b| b.total_cmp(a));
    if s.len() <= k {
        return f32::INFINITY;
    }
    s[k - 1] - s[k]
}

fn gib(b: u64) -> f64 {
    (b as f64 / (1u64 << 30) as f64 * 1000.0).round() / 1000.0
}

/// How a run ended early.
#[derive(Debug)]
enum Stop {
    /// An error; the message.
    Error(String),
    /// The device stopped answering.
    Lost(String),
    /// The time limit.
    Time,
}

impl From<moe_vk::Error> for Stop {
    fn from(e: moe_vk::Error) -> Stop {
        if e.is_device_lost() {
            Stop::Lost(e.to_string())
        } else {
            Stop::Error(e.to_string())
        }
    }
}

impl From<String> for Stop {
    fn from(e: String) -> Stop {
        Stop::Error(e)
    }
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let started = Instant::now();
    if let Some(limit) = args.time_limit {
        // The hard guard: whatever the process waits for, it ends.
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs_f64(limit + 120.0));
            eprintln!(
                "vk_generate: the time limit of {limit} s was exceeded by 120 s; stopping the process"
            );
            std::process::exit(4);
        });
    }
    let mut report = json!({ "tool": "moe-vk vk_generate", "tier": args.tier });
    let mut code = run(&args, &mut report, started);
    // The check of the rounding class device-f16: an output outside the
    // bound fails the run.
    if code == 0 && report["run"]["prompt_path"]["f16_check"]["ok"] == json!(false) {
        code = 1;
    }
    report["seconds_total"] = json!(started.elapsed().as_secs_f64());
    if args.kernel_cache_for.is_some() {
        // No results of a walk; a cache that lacks a kernel fails it.
        report = walk_only(&report);
        let missing = report["kernel_cache_walk"]["missing"]
            .as_array()
            .map_or(0, Vec::len);
        if code == 0 && (missing > 0 || report.get("kernel_cache_walk").is_none()) {
            code = 1;
        }
    }
    let text = format!("{report:#}");
    // With --runs the file holds one line per run; the summary goes to stdout
    // (and, if the list never started, the report as a line of its own).
    if let (Some(_), Some(p)) = (&args.runs, &args.out)
        && report.get("lines").is_none()
    {
        use std::io::Write as _;
        let line = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .and_then(|mut f| writeln!(f, "{report}"));
        if let Err(e) = line {
            eprintln!("cannot write the report: {e}");
        }
    }
    match args.out.as_ref().filter(|_| args.runs.is_none()) {
        Some(p) => {
            if let Err(e) = std::fs::write(p, &text) {
                eprintln!("cannot write the report: {e}");
            }
        }
        None => println!("{text}"),
    }
    if code == 3 {
        eprintln!(
            "vk_generate: the device stopped answering ({}); the process ends without touching it again",
            report["error"].as_str().unwrap_or("lost")
        );
        // Leave the device alone: no teardown of objects it may still use.
        std::process::exit(3);
    }
    ExitCode::from(code)
}

fn load_options(args: &Args) -> Result<LoadOptions, String> {
    let (precision, recipe) = precision(&args.tier)?;
    Ok(LoadOptions {
        precision,
        recipe,
        max_device_bytes: args.max_gpu_bytes,
        ..LoadOptions::default()
    })
}

fn vk_options(args: &Args, load: LoadOptions, device: DeviceConfig) -> VkOptions {
    VkOptions {
        load,
        device,
        cache_dir: args.cache_dir.clone(),
        max_context: args.max_context,
        // Rows of the write path per pass (each needs a GDP slot); longer
        // chains of one conversation take the prefill path.
        max_pass_rows: args.chunk.clamp(8, 64) as u32,
        prefill_threshold: if args.kv_fp8 {
            0
        } else {
            args.prefill_threshold
        },
        prefill_chunk: args.prefill_chunk.min(args.max_context),
        // An explicit start rate wins over the device profile.
        prefill: moe_vk::prefill::run::PrefillOptions {
            cost: moe_vk::prefill::ops::PfCost {
                flops_per_s: args.prefill_tflops.unwrap_or(0.2) * 1e12,
                ..moe_vk::prefill::ops::PfCost::default()
            },
            cost_from_device: args.prefill_tflops.is_none(),
            attn_fast: !args.prefill_attn_plain,
            profile: args.prefill_profile,
            gdp_kernel: args.prefill_gdp,
            rounding: args.prefill_rounding,
            audit: args
                .prefill_audit
                .map(|rows| moe_vk::prefill::f16::check::AuditPlan {
                    rows,
                    ..Default::default()
                }),
            expert_kernels: if args.prefill_standard_experts {
                moe_vk::prefill::run::kern2::ExpertKernels::Standard
            } else {
                moe_vk::prefill::run::kern2::ExpertKernels::Searched
            },
            ..moe_vk::prefill::run::PrefillOptions::default()
        },
        max_conversations: 3,
        max_checkpoints: 2,
        // The down-projection of the routed experts skips the columns whose
        // inner value is zero (same bits as the dense variant).
        skip_zero: true,
        store_precision: if args.kv_fp8 {
            moe_vk::kvstore::StorePrecision::Fp8
        } else {
            moe_vk::kvstore::StorePrecision::F32
        },
        mode: if args.measured {
            RunMode::Measured
        } else {
            RunMode::Batched
        },
        cost: moe_vk::kernels::CostModel {
            weight_bytes_per_s: args.plan_gbps * 1e9,
            ..moe_vk::kernels::CostModel::default()
        },
        ..VkOptions::default()
    }
}

/// The kernel tuning of `--kernel-tuning` (see
/// [`KernelTuning::from_arg`]).
fn kernel_tuning(arg: &str) -> Result<Option<KernelTuning>, String> {
    KernelTuning::from_arg(arg).map_err(|e| format!("--kernel-tuning: {e}"))
}

/// Every tuning the cache must serve: per expert variant the model can run
/// (standard order and the slices of 128), per dense variant of the
/// standard order, each on all row stages.
fn warm_choices() -> Vec<KernelTuning> {
    let mut out = Vec::new();
    for (name, _) in moe_vk::kernel_choice::expert_catalogue() {
        let t = KernelTuning::uniform(name, "std", "std");
        if t.check(None)
            .is_ok_and(|g| g.expert == "standard" || g.expert == "G-slice-128")
            && !name.starts_with("fused")
            && name != "std"
        {
            out.push(t);
        }
    }
    for (name, v) in moe_vk::variant::dense::DenseVariant::catalogue() {
        if name != "std" && v.same_bits_as_standard() {
            out.push(KernelTuning::uniform("std", name, name));
        }
    }
    out
}

impl Args {
    /// The abort limit per submission of the timed run.
    fn abort_s(&self) -> f64 {
        self.abort_after.unwrap_or((self.budget * 3.0).max(1.0))
    }

    /// The abort limit of the submissions that use something for the first
    /// time (the upload of the model, the first pass of a program, warming
    /// the kernel cache): the abort limit, unless the caller gave first uses
    /// a limit of their own with `--first-use-abort-after`. Some drivers
    /// translate kernels and map fresh pages on first use, which can take
    /// long without long device work; whether that may take longer than the
    /// abort limit is the caller's decision, never the tool's.
    fn first_use_abort_s(&self) -> f64 {
        self.first_use_abort_after
            .map_or(self.abort_s(), |f| f.max(self.abort_s()))
    }
}

/// Runs `f` under the abort limit of first uses ([`Args::first_use_abort_s`];
/// without `--first-use-abort-after` no limit changes) and sets the limits
/// back whatever `f` returns.
fn under_first_use<T>(
    a: &Args,
    vk: &mut VkBackend,
    f: impl FnOnce(&mut VkBackend) -> Result<T, Stop>,
) -> Result<T, Stop> {
    let (budget, abort) = vk.submission_limits();
    vk.set_submission_limits(budget, abort.max(a.first_use_abort_s()));
    let r = f(vk);
    vk.set_submission_limits(budget, abort);
    r
}

fn run(args: &Args, report: &mut Value, started: Instant) -> u8 {
    let mut load = match load_options(args) {
        Ok(l) => l,
        Err(e) => {
            report["error"] = json!(e);
            return 1;
        }
    };
    // The plan, from the headers alone.
    let desc = match moe_format::MistralCheckpoint::open(&args.dir)
        .map_err(|e| e.to_string())
        .and_then(|c| moe_core::ModelDesc::from_params(c.params()).map_err(|e| e.to_string()))
    {
        Ok(d) => d,
        Err(e) => {
            report["error"] = json!(format!("model directory: {e}"));
            return 1;
        }
    };
    let device = DeviceConfig {
        pipeline_cache_file: args.cache_dir.as_ref().map(|d| d.join("pipelines.bin")),
        budget_s: args.budget,
        // The device is opened with the limit of first uses, for the upload
        // of the model; the timed runs get the abort limit below. Warming the
        // cache runs every program for the first time and keeps it. Without
        // `--first-use-abort-after` both are the same limit.
        abort_s: args.first_use_abort_s(),
        fence_timeout_s: args.fence_timeout,
        all_barriers: args.all_barriers,
        // The rounding class device-f16 needs cooperative matrices (an
        // error on a device without them; not when only filling a cache).
        cooperative: args.prefill_rounding == moe_vk::prefill::f16::PrefillRounding::DeviceF16
            && !args.f16_compile_only,
        cache_walk: args.kernel_cache_for.clone(),
        ..DeviceConfig::default()
    };
    moe_vk::prefill::f16::set_compile_only(args.f16_compile_only);
    let mut opts = vk_options(args, load.clone(), device.clone());
    opts.gpu_timestamps = args.gpu_timestamps;
    opts.kernels = match kernel_tuning(&args.kernel_tuning) {
        Ok(k) => k,
        Err(e) => {
            report["error"] = json!(e);
            return 1;
        }
    };
    let runtime = runtime_estimate(&desc, &opts);
    let reserve: u64 = runtime.iter().map(|(_, b)| b).sum();
    load.reserve_bytes = reserve;
    let limit = moe_vk::device::BUFFER_LIMIT & !0xFFFF;
    let plan = match DeviceModel::plan(&args.dir, &load, limit) {
        Ok(p) => p,
        Err(e) => {
            report["error"] = json!(format!("memory plan: {e}"));
            return 1;
        }
    };
    let mut mem = plan.to_json();
    mem["runtime_estimate_bytes"] = json!(
        runtime
            .iter()
            .map(|(k, v)| (k.to_string(), json!(v)))
            .collect::<serde_json::Map<_, _>>()
    );
    mem["device_bytes_needed"] = json!(plan.weight_bytes + reserve);
    mem["device_gib_needed"] = json!(gib(plan.weight_bytes + reserve));
    mem["load_seconds_at_0_5_gbps"] = json!(plan.file_bytes as f64 / 0.5e9);
    mem["load_seconds_at_1_5_gbps"] = json!(plan.file_bytes as f64 / 1.5e9);
    report["memory_plan"] = mem;
    report["model"] = json!({
        "dim": desc.dim,
        "vocab": desc.vocab,
        "sublayers": desc.sublayers.len(),
        "experts": desc.moe.experts,
        "mtp": desc.mtp.is_some(),
    });
    if let Some(state) = moe_vk::device::host_memory_state() {
        report["host_memory"] = state;
    }
    if args.plan_only {
        return 0;
    }

    let mut gpu = match Gpu::new(device.clone()) {
        Ok(g) => g,
        Err(e) => {
            report["error"] = json!(format!("no usable device: {e}"));
            return 2;
        }
    };
    let mut kernels = Kernels::new(args.cache_dir.clone());
    if args.kernel_cache_for.is_some() {
        // The walk begins before the model is loaded: nothing runs from here on.
        if let Err(e) = gpu.begin_cache_walk() {
            report["error"] = json!(e.to_string());
            return 2;
        }
        kernels.compiler.set_walk(true);
    }
    report["kernel_compiler"] = json!(kernels.compiler.glslc_available());
    if !kernels.compiler.glslc_available() && args.cache_dir.is_none() {
        report["error"] = json!("no `glslc` and no kernel cache (--cache-dir or MOE_VK_CACHE_DIR)");
        return 2;
    }
    match generate(args, gpu, &mut kernels, opts, load, report, started) {
        Ok(ok) => {
            if ok {
                0
            } else {
                1
            }
        }
        Err(Stop::Error(e)) => {
            report["error"] = json!(e);
            1
        }
        Err(Stop::Lost(e)) => {
            report["error"] = json!(e);
            report["device_lost"] = json!(true);
            3
        }
        Err(Stop::Time) => {
            report["time_limit_reached"] = json!(true);
            4
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    args: &Args,
    mut gpu: Gpu,
    kernels: &mut Kernels,
    mut opts: VkOptions,
    mut load: LoadOptions,
    report: &mut Value,
    started: Instant,
) -> Result<bool, Stop> {
    report["device"] = gpu.caps().to_json();
    // The expert records are loaded in the layout the kernels of the tuning
    // read.
    let tuning = opts
        .kernels
        .clone()
        .unwrap_or_else(|| KernelTuning::for_device(&gpu.caps().device_name));
    load.expert_layout = tuning.expert_layout()?;
    let (room, heaps) = moe_vk::model::device_room(&gpu);
    report["device_memory"] = json!({ "room_bytes": room, "room_gib": gib(room), "heaps": heaps });
    let over = |started: &Instant| {
        args.time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
    };
    // Load with progress.
    let t = Instant::now();
    let quiet = args.quiet;
    let mut last_print = Instant::now();
    let mut progress = |p: &moe_vk::model::LoadProgress| {
        if !quiet && (last_print.elapsed().as_secs_f64() > 2.0 || p.done_bytes == p.total_bytes) {
            last_print = Instant::now();
            let rate = p.done_bytes as f64 / p.seconds.max(1e-9) / 1e9;
            eprintln!(
                "load: {:6.2} of {:6.2} GiB ({:5.1} %), {:6.1} s, {:5.2} GB/s, `{}`",
                gib(p.done_bytes),
                gib(p.total_bytes),
                100.0 * p.done_bytes as f64 / p.total_bytes.max(1) as f64,
                p.seconds,
                rate,
                p.name
            );
        }
    };
    let model = DeviceModel::load_with(&mut gpu, kernels, &args.dir, &load, &mut progress)?;
    let r = &model.report;
    report["load"] = json!({
        "seconds": t.elapsed().as_secs_f64(),
        "upload_seconds": r.upload_seconds,
        "expert_reorder_seconds": r.expert_reorder_seconds,
        "experts": r.experts,
        "ms_per_expert": if r.experts > 0 { r.expert_reorder_seconds * 1e3 / r.experts as f64 } else { 0.0 },
        "dense_bytes": r.dense_bytes,
        "expert_bytes": r.expert_bytes,
        "embedding_bytes": r.embedding_bytes,
        "streamed_bytes": r.streamed_bytes,
        "arena_buffers": r.arena_buffers,
        "fallback_allocations": gpu.fallback_allocations(),
    });
    if over(&started) {
        return Err(Stop::Time);
    }
    // The compiler goes on in the backend (with what a walk listed so far).
    let k2 = std::mem::replace(kernels, Kernels::new(args.cache_dir.clone()));
    opts.load = load;
    let mut vk = VkBackend::with_model(gpu, k2, model, opts)?;
    report["device_allocated_bytes_after_setup"] = json!(vk.gpu().allocated_bytes());
    report["kernels"] = vk.kernel_report();
    report["settings"] = json!({
        "zero_skipping_expert_down": true,
        "plan_bytes_per_s": args.plan_gbps * 1e9,
        "budget_s": args.budget,
        "abort_after_s": args.abort_s(),
        "abort_after_given": args.abort_after.is_some(),
        "first_use_abort_after_s": args.first_use_abort_s(),
        "first_use_abort_after_given": args.first_use_abort_after.is_some(),
        "first_use_note": "the upload, the first pass of every write program, a first chunk of the prefill path and --warm-cache run under first_use_abort_after_s, which is the abort limit unless --first-use-abort-after gave them one of their own",
        "max_context": args.max_context,
        "measured": args.measured,
        "kv_store": if args.kv_fp8 { "fp8" } else { "f32" },
        "prefill_threshold": vk.prefill_threshold(),
        "prefill_chunk": args.prefill_chunk,
        "prefill_tflops_start": args.prefill_tflops,
        "prefill_profile": args.prefill_profile,
        "prefill_standard_experts": args.prefill_standard_experts,
        "prefill_gdp_plan": args.prefill_gdp.name(),
        "prefill_rounding": args.prefill_rounding.name(),
        "prefill_check_rows": args.prefill_audit,
        "f16_compile_only": args.f16_compile_only,
        "prompt_pass_rows": args.chunk,
    });

    // Programs: dispatches and the planned submissions per row stage.
    let mut tables = serde_json::Map::new();
    let bw = [200e9, 100e9];
    for stage in [1u32, 8] {
        let table = vk.dispatch_table(stage)?;
        let total: usize = table.iter().map(|(_, n)| n).sum();
        let subs = vk.submission_plan(stage)?;
        let longest = |rate: f64| subs.iter().map(|s| s.seconds_at(rate)).fold(0.0, f64::max);
        tables.insert(
            format!("stage{stage}"),
            json!({
                "recorded_dispatches": total,
                "submissions": subs.len(),
                "submission_weight_bytes": subs.iter().map(|s| s.weight_bytes).collect::<Vec<_>>(),
                "submission_estimate_s": subs.iter().map(|s| s.seconds).collect::<Vec<_>>(),
                "longest_submission_s_at_200_gbps": longest(bw[0]),
                "longest_submission_s_at_100_gbps": longest(bw[1]),
                "steps": table.iter().map(|(l, n)| json!([l, n])).collect::<Vec<_>>(),
            }),
        );
    }
    report["programs"] = Value::Object(tables);
    report["device_allocated_bytes_after_programs"] = json!(vk.gpu().allocated_bytes());

    let desc = vk.desc().clone();
    let mtp = args.mtp && desc.mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    let params = moe_sample::SamplerParams::default();
    let spec_at = |position: u64| SampleSpec {
        temperature: if args.sampled {
            params.temperature
        } else {
            0.0
        },
        top_k: 0,
        top_p: 1.0,
        min_p: if args.sampled { params.min_p } else { 0.0 },
        seed: args.seed,
        position,
    };

    if args.warm {
        warm(&mut vk, &desc, report)?;
        if args.warm_kernels {
            let first = vk.kernel_tuning().clone();
            let mut done = Vec::new();
            let layout = vk.model().expert_layout;
            for t in warm_choices() {
                if over(&started) {
                    return Err(Stop::Time);
                }
                // Only the kernels of the layout the records were loaded in.
                if t.expert_layout()? != layout {
                    continue;
                }
                vk.set_kernel_tuning(t.clone())?;
                let t0 = Instant::now();
                warm_write(&mut vk, &desc)?;
                eprintln!(
                    "warmed the kernels of `{}` in {:.1} s",
                    t.name,
                    t0.elapsed().as_secs_f64()
                );
                done.push(json!(t.name));
            }
            vk.set_kernel_tuning(first)?;
            report["warm_cache"]["kernel_tunings"] = json!(done);
        }
        note_walk(&vk, report);
        return Ok(true);
    }
    // One untimed pass per program first: the first use of fresh pages and
    // of new kernels can take long on some drivers without long device work.
    // It runs under the limit of first uses the device was opened with; from
    // here on the abort limit holds, also when a first use failed.
    {
        let t = Instant::now();
        let first = (|| -> Result<(), Stop> {
            vk.open(9)?;
            let toks = random_tokens(3, 9, desc.vocab);
            vk.forward_draw(&chain(9, 0, &toks[..8], false), &options, &[])?;
            vk.commit(&(0..8).collect::<Vec<_>>())?;
            vk.forward_draw(
                &chain(9, 8, &toks[8..], false),
                &options,
                &[Some(spec_at(9))],
            )?;
            vk.commit(&[0])?;
            vk.close(9)?;
            // The program of the prompt passes of the write path, if their row
            // stage is neither of the two above.
            let pass_rows = args.chunk.min(8);
            if !(pass_rows == 8 || pass_rows == 1) {
                vk.open(9)?;
                let toks = random_tokens(5, pass_rows, desc.vocab);
                vk.forward_draw(&chain(9, 0, &toks, false), &options, &[])?;
                vk.commit(&(0..pass_rows as u32).collect::<Vec<_>>())?;
                vk.close(9)?;
            }
            // The kernels of the prefill path too (one short chunk).
            let rows = vk.prefill_threshold() as usize;
            if rows > 0 && !args.kv_fp8 && rows <= args.max_context as usize {
                vk.open(9)?;
                let toks = random_tokens(4, rows, desc.vocab);
                vk.forward_draw(&chain(9, 0, &toks, false), &options, &[])?;
                vk.commit(&[])?;
                vk.close(9)?;
            }
            Ok(())
        })();
        vk.set_submission_limits(args.budget, args.abort_s());
        first?;
        report["first_use_seconds"] = json!(t.elapsed().as_secs_f64());
    }

    match &args.runs {
        None => {
            let mut vk = vk;
            let timed = timed(args, &mut vk, report, started);
            note_walk(&vk, report);
            let (prompt, generated) = timed?;
            // A walk computed nothing that could be compared.
            if !args.compare || args.kernel_cache_for.is_some() {
                return Ok(true);
            }
            let recipe = precision(&args.tier).ok().and_then(|(_, r)| r);
            compare(args, recipe, vk, &prompt, &generated, report, &started)
        }
        Some(file) => batch(args, file, vk, report, started),
    }
}

/// With a walk over the kernel cache: what it found so far, into the report.
fn note_walk(vk: &VkBackend, report: &mut Value) {
    if let Some(walk) = vk.kernel_cache_walk() {
        report["kernel_cache_walk"] = walk.to_json();
    }
}

/// The runs of `--runs FILE`: per run the fields that differ from the
/// command line (`name`, `text_file`, `tokens_file`, `prompt`, `gen`, `chunk`,
/// `sampled`, `seed`, `mtp`, `compare_ref`, `gpu_timestamps`, `kernel_tuning`;
/// paths relative to the file). A run with `compare_ref` frees the device
/// for the reference and must be the last.
fn read_runs(args: &Args, file: &Path) -> Result<Vec<(String, Args)>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let base = file.parent().map(PathBuf::from).unwrap_or_default();
    let list = v["runs"]
        .as_array()
        .ok_or_else(|| "the run file needs a list `runs`".to_string())?;
    let mut out = Vec::new();
    for (i, r) in list.iter().enumerate() {
        let name = r["name"]
            .as_str()
            .ok_or_else(|| format!("run {i}: no name"))?
            .to_string();
        let mut a = args.clone();
        if let Some(f) = r["text_file"].as_str() {
            let p = base.join(f);
            a.text = Some(std::fs::read_to_string(&p).map_err(|e| format!("{name}: {e}"))?);
            a.tokens_file = None;
        }
        if let Some(f) = r["tokens_file"].as_str() {
            a.tokens_file = Some(base.join(f));
            a.text = None;
        }
        let num = |k: &str| r[k].as_u64().map(|n| n as usize);
        if let Some(n) = num("prompt") {
            a.prompt = n;
            a.text = None;
            a.tokens_file = None;
        }
        if let Some(n) = num("gen") {
            a.generate = n;
        }
        if let Some(n) = num("chunk") {
            a.chunk = n.max(1);
        }
        if let Some(s) = r["seed"].as_u64() {
            a.seed = s;
        }
        let flag = |k: &str, d: bool| r[k].as_bool().unwrap_or(d);
        a.sampled = flag("sampled", args.sampled);
        a.mtp = flag("mtp", args.mtp);
        a.compare = flag("compare_ref", false);
        a.gpu_timestamps = flag("gpu_timestamps", args.gpu_timestamps);
        a.hash_logits = flag("hash_logits", false);
        a.probe_rows = r["probe_rows"]
            .as_array()
            .map(|v| {
                v.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        if let Some(n) = num("probe_passes") {
            a.probe_passes = n.max(1);
        }
        if a.probe_rows.iter().any(|r| !(1..=8).contains(r)) {
            return Err(format!("run {name}: probe_rows in 1..=8"));
        }
        if !a.probe_rows.is_empty() && a.generate > 0 {
            return Err(format!(
                "run {name}: probes continue the prompt; set gen to 0"
            ));
        }
        a.all_barriers = flag("all_barriers", args.all_barriers);
        if let Some(t) = r["kernel_tuning"].as_str() {
            // A file relative to the run file (the names `device`,
            // `standard`, ... and absolute paths as they are).
            let rel = base.join(t);
            a.kernel_tuning = if t.ends_with(".json") && !Path::new(t).is_absolute() {
                rel.display().to_string()
            } else {
                t.to_string()
            };
        }
        if a.compare && i + 1 != list.len() {
            return Err(format!(
                "run {name}: a run with compare_ref must be the last (it frees the device)"
            ));
        }
        out.push((name, a));
    }
    Ok(out)
}

/// Runs the list of `--runs` on the loaded model: one JSON line per run in
/// `--out` (appended after each run), the load and settings in the first.
fn batch(
    args: &Args,
    file: &Path,
    vk: VkBackend,
    report: &mut Value,
    started: Instant,
) -> Result<bool, Stop> {
    let runs = read_runs(args, file)?;
    let out_path = args
        .out
        .clone()
        .ok_or_else(|| Stop::Error("--runs needs --out (one JSON line per run)".into()))?;
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
        .map_err(|e| format!("{}: {e}", out_path.display()))?;
    let walking = args.kernel_cache_for.is_some();
    let mut line = |v: &Value| -> Result<(), Stop> {
        use std::io::Write as _;
        // A walk over the kernel cache computed nothing: its lines carry no results.
        let v = if walking { walk_only(v) } else { v.clone() };
        writeln!(out, "{v}")
            .and_then(|()| out.flush())
            .map_err(|e| Stop::Error(format!("{}: {e}", out_path.display())))
    };
    let mut head = report.clone();
    head["batch"] = json!(file.display().to_string());
    head["runs"] = json!(runs.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>());
    line(&head)?;
    let first = vk.kernel_tuning().clone();
    let mut all_ok = true;
    let mut vk = Some(vk);
    for (name, a) in runs {
        let Some(mut b) = vk.take() else { break };
        let mut rep = json!({ "name": name, "tier": a.tier });
        let tuning = match kernel_tuning(&a.kernel_tuning) {
            Ok(t) => t.unwrap_or_else(|| first.clone()),
            Err(e) => {
                rep["error"] = json!(e);
                line(&rep)?;
                vk = Some(b);
                all_ok = false;
                continue;
            }
        };
        if let Err(e) = b.set_all_barriers(a.all_barriers) {
            rep["error"] = json!(e.to_string());
            line(&rep)?;
            vk = Some(b);
            all_ok = false;
            continue;
        }
        rep["all_barriers"] = json!(a.all_barriers);
        if *b.kernel_tuning() != tuning
            && let Err(e) = b.set_kernel_tuning(tuning)
        {
            rep["error"] = json!(e.to_string());
            line(&rep)?;
            vk = Some(b);
            all_ok = false;
            continue;
        }
        rep["kernels"] = b.kernel_report();
        let t = Instant::now();
        // The program of the run's prompt passes on first use, under the
        // generous limit.
        if let Err(e) = first_use(&a, &mut b) {
            rep["error"] = json!(format!("{e:?}"));
            line(&rep)?;
            return Err(e);
        }
        match timed(&a, &mut b, &mut rep, Instant::now()) {
            Ok((prompt, generated)) if a.compare && !walking => {
                // The last run: the reference needs the device's memory.
                let recipe = precision(&a.tier).ok().and_then(|(_, r)| r);
                match compare(&a, recipe, b, &prompt, &generated, &mut rep, &started) {
                    Ok(ok) => {
                        rep["ok"] = json!(ok);
                        all_ok &= ok;
                    }
                    Err(e) => {
                        rep["error"] = json!(format!("{e:?}"));
                        all_ok = false;
                    }
                }
            }
            Ok(_) => {
                rep["ok"] = json!(true);
                vk = Some(b);
            }
            Err(Stop::Error(e)) => {
                // A failed run (a safety stop, a plan error): its
                // conversation is dropped and the list goes on.
                rep["error"] = json!(e);
                all_ok = false;
                let _ = b.close(1);
                vk = Some(b);
            }
            Err(other) => {
                rep["error"] = json!(format!("{other:?}"));
                line(&rep)?;
                return Err(other);
            }
        }
        rep["seconds"] = json!(t.elapsed().as_secs_f64());
        if args
            .time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
        {
            line(&rep)?;
            return Err(Stop::Time);
        }
        line(&rep)?;
    }
    let walk = vk.as_ref().and_then(|b| b.kernel_cache_walk());
    *report = json!({ "batch": file.display().to_string(), "ok": all_ok, "lines": out_path.display().to_string() });
    if let Some(walk) = walk {
        report["kernel_cache_walk"] = walk.to_json();
        line(&json!({ "kernel_cache_walk": walk.to_json() }))?;
    }
    Ok(all_ok)
}

/// What a report or a line of a run may say after a walk over the kernel
/// cache: which run, what stopped it, and the walk. Everything else in it
/// (tokens, rates, times, comparisons) comes from a device that ran nothing.
fn walk_only(v: &Value) -> Value {
    let mut out = json!({
        "computed": "nothing: this was a walk over the kernel cache",
    });
    for key in [
        "tool",
        "tier",
        "name",
        "batch",
        "runs",
        "lines",
        "kernels",
        "kernel_compiler",
        "kernel_cache_walk",
        "error",
        "device_lost",
        "time_limit_reached",
    ] {
        if let Some(x) = v.get(key) {
            out[key] = x.clone();
        }
    }
    out
}

/// One untimed pass of the prompt-pass program of `a` (row stage of
/// `--chunk`) under the abort limit of first uses.
fn first_use(a: &Args, vk: &mut VkBackend) -> Result<(), Stop> {
    let desc = vk.desc().clone();
    let options = PassOptions {
        mtp_context: a.mtp && desc.mtp.is_some(),
    };
    under_first_use(a, vk, |vk| {
        let rows = a.chunk.min(8);
        vk.open(9)?;
        let toks = random_tokens(5, rows, desc.vocab);
        let r = vk
            .forward_draw(&chain(9, 0, &toks, false), &options, &[])
            .and_then(|_| vk.commit(&(0..rows as u32).collect::<Vec<_>>()));
        vk.close(9)?;
        r?;
        Ok(())
    })
}

/// The timed run of `args` on conversation 1 (closed after): the prompt and
/// the generated tokens, for the comparison with the reference.
fn timed(
    args: &Args,
    vk: &mut VkBackend,
    report: &mut Value,
    started: Instant,
) -> Result<(Vec<u32>, Vec<u32>), Stop> {
    let over = |started: &Instant| {
        args.time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
    };
    let desc = vk.desc().clone();
    let mtp = args.mtp && desc.mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    let params = moe_sample::SamplerParams::default();
    let spec_at = |position: u64| SampleSpec {
        temperature: if args.sampled {
            params.temperature
        } else {
            0.0
        },
        top_k: 0,
        top_p: 1.0,
        min_p: if args.sampled { params.min_p } else { 0.0 },
        seed: args.seed,
        position,
    };
    // The prompt.
    let prompt = match (&args.text, &args.tokens_file) {
        (Some(text), _) => {
            let tok = moe_tokenizer::Tekken::from_file(args.dir.join("tekken.json"))
                .map_err(|e| format!("tokenizer: {e}"))?;
            let mut ids = Vec::new();
            if args.bos {
                ids.extend(tok.bos_id());
            }
            ids.extend(tok.encode(text).map_err(|e| format!("tokenizer: {e}"))?);
            ids
        }
        (None, Some(f)) => read_token_file(f)?,
        (None, None) => random_tokens(args.seed, args.prompt.max(1), desc.vocab),
    };
    if prompt.is_empty() {
        return Err(Stop::Error("the prompt is empty".into()));
    }
    if let Some(bad) = prompt.iter().find(|t| **t as usize >= desc.vocab) {
        return Err(Stop::Error(format!(
            "token {bad} is outside the vocabulary"
        )));
    }
    // Run A: the timed run. Its first pass (a fresh conversation) runs like
    // a cold start, under the abort limit of first uses; the limits are set
    // back after it, and on every way out before it.
    let (budget_s, abort_s) = vk.submission_limits();
    vk.set_submission_limits(budget_s, abort_s.max(args.first_use_abort_s()));
    if let Err(e) = vk.open(1) {
        vk.set_submission_limits(budget_s, abort_s);
        return Err(e.into());
    }
    let t = Instant::now();
    let mut prompt_passes = Vec::new();
    let mut first = None;
    // FNV-1a over the bits of every logit of the prompt (`hash_logits`).
    let mut logits_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut logits_rows = 0usize;
    let n_chunks = prompt.len().div_ceil(args.chunk);
    for (i, part) in prompt.chunks(args.chunk).enumerate() {
        if over(&started) {
            vk.set_submission_limits(budget_s, abort_s);
            return Err(Stop::Time);
        }
        let start = i * args.chunk;
        let rows = chain(1, start, part, args.hash_logits);
        let last = i + 1 == n_chunks;
        let mut draws = vec![None; part.len()];
        if last && args.generate > 0 {
            draws[part.len() - 1] = Some(spec_at((start + part.len()) as u64));
        }
        let passed = vk.forward_draw(&rows, &options, &draws);
        if i == 0 {
            vk.set_submission_limits(budget_s, abort_s);
        }
        let (out, drawn) = passed?;
        if args.hash_logits {
            for r in 0..part.len() {
                for x in out.logits(r).unwrap_or_default() {
                    logits_hash =
                        (logits_hash ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3);
                }
                logits_rows += 1;
            }
        }
        prompt_passes.push(vk.last.to_json());
        if last && args.generate > 0 {
            first = drawn[part.len() - 1].and_then(|c| c.token);
            if first.is_none() {
                return Err(Stop::Error("the device handed the first draw back".into()));
            }
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())?;
    }
    let prompt_s = t.elapsed().as_secs_f64();
    // Probes after the prompt (`probe_rows`): passes of R rows that continue
    // the conversation, timed one by one (wall and GPU per part): the cost of
    // a pass of R rows at this context length.
    let mut probes = serde_json::Map::new();
    let mut at = prompt.len();
    for &rows in &args.probe_rows {
        let mut wall = Vec::new();
        let mut gpu: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        for p in 0..args.probe_passes {
            if over(&started) {
                return Err(Stop::Time);
            }
            if at + rows > args.max_context as usize {
                break;
            }
            let toks = random_tokens(args.seed + 1000 + p as u64, rows, desc.vocab);
            let t = Instant::now();
            vk.forward_draw(&chain(1, at, &toks, false), &options, &vec![None; rows])?;
            wall.push(t.elapsed().as_secs_f64());
            for (k, s) in &vk.last.gpu_seconds {
                if !k.contains('/') {
                    *gpu.entry(k.clone()).or_insert(0.0) += s;
                }
            }
            vk.commit(&(0..rows as u32).collect::<Vec<_>>())?;
            at += rows;
        }
        let n = wall.len().max(1) as f64;
        probes.insert(
            rows.to_string(),
            json!({
                "passes": wall.len(),
                "context_at_end": at,
                "wall_ms_median": median(wall.clone()) * 1e3,
                "gpu_ms_per_pass": gpu.iter().map(|(k, s)| (k.clone(), json!(s / n * 1e3))).collect::<serde_json::Map<_, _>>(),
                "gpu_ms_per_pass_total": gpu.values().sum::<f64>() / n * 1e3,
            }),
        );
    }
    let prefill_summary = {
        let get = |k: &str| -> f64 {
            prompt_passes
                .iter()
                .map(|p| p["prefill"][k].as_f64().unwrap_or(0.0))
                .sum()
        };
        let longest = prompt_passes
            .iter()
            .map(|p| p["prefill"]["longest_submission_s"].as_f64().unwrap_or(0.0))
            .fold(0.0, f64::max);
        let rows = get("rows");
        let mut profile = serde_json::Map::new();
        for p in &prompt_passes {
            if let Some(o) = p["prefill"]["profile_s"].as_object() {
                for (k, v) in o {
                    let cur = profile.get(k).and_then(Value::as_f64).unwrap_or(0.0);
                    profile.insert(k.clone(), json!(cur + v.as_f64().unwrap_or(0.0)));
                }
            }
        }
        let profile_s = Value::Object(profile);
        json!({
            "path": if rows > 0.0 { "prefill" } else { "write" },
            "rounding": args.prefill_rounding.name(),
            "f16_check": match vk.prefill_f16_check() {
                Ok(v) => v.unwrap_or(Value::Null),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            },
            "threshold": vk.prefill_threshold(),
            "chunk_rows": args.prefill_chunk,
            "pass_rows": args.chunk,
            "rows": rows,
            "chunks": get("chunks"),
            "submissions": get("submissions"),
            "submission_seconds_sum": get("seconds"),
            "longest_submission_s": longest,
            "tokens_per_s": prompt.len() as f64 / prompt_s.max(1e-9),
            "tokens_per_s_device": if get("seconds") > 0.0 { rows / get("seconds") } else { 0.0 },
            "profile_s": profile_s,
            "rates_after_calibration": vk.prefill_options().map(|o| json!({
                "tflops": o.cost.flops_per_s / 1e12,
                "gb_per_s": o.cost.bytes_per_s / 1e9,
                "gdp_row_us": o.cost.gdp_row_s * 1e6,
            })),
        })
    };
    let mut generated: Vec<u32> = first.into_iter().collect();
    let mut step_s = Vec::new();
    let mut steps = Vec::new();
    let mut sums = (0u64, 0u64, 0u64, 0u64, 0u32, 0u32);
    while generated.len() < args.generate {
        if over(&started) {
            report["run_partial"] = json!({ "generated": generated });
            return Err(Stop::Time);
        }
        let position = (prompt.len() + generated.len() - 1) as u64;
        let token = *generated.last().unwrap_or(&0);
        let rows = [RowRequest {
            row: Row {
                conversation: 1,
                position,
                parent: None,
            },
            token,
            logits: false,
        }];
        let t = Instant::now();
        let (_, drawn) = vk.forward_draw(&rows, &options, &[Some(spec_at(position + 1))])?;
        step_s.push(t.elapsed().as_secs_f64());
        let c = &vk.last;
        sums.0 += c.trunk_bytes;
        sums.1 += c.expert_bytes;
        sums.2 += c.head_bytes;
        sums.3 += c.indexer_bytes;
        sums.4 += c.dispatches;
        sums.5 += c.submissions;
        let mut step = json!({
            "seconds": step_s.last(),
            "dispatches": c.dispatches,
            "submissions": c.submissions,
            "submission_seconds": c.seconds,
        });
        if args.gpu_timestamps {
            step["gpu_seconds"] = json!(c.gpu_seconds);
        }
        steps.push(step);
        let next = drawn[0]
            .and_then(|c| c.token)
            .ok_or_else(|| Stop::Error("the device handed the draw back".into()))?;
        vk.commit(&[0])?;
        generated.push(next);
    }
    let mut draft = Value::Null;
    if mtp && !generated.is_empty() {
        let t = Instant::now();
        let d = vk.mtp_draft(1, *generated.last().unwrap_or(&0), 3)?;
        draft = json!({
            "tokens": d.tokens,
            "seconds": t.elapsed().as_secs_f64(),
            "counters": vk.last.to_json(),
        });
    }
    // Writing speed over a stable window: without the first steps.
    let warmup = (step_s.len() / 4).min(4);
    let window = &step_s[warmup..];
    let window_s: f64 = window.iter().sum();
    let n = step_s.len().max(1) as u64;
    let text = moe_tokenizer::Tekken::from_file(args.dir.join("tekken.json"))
        .ok()
        .and_then(|t| {
            t.decode(&generated, moe_tokenizer::SpecialTokenPolicy::Keep)
                .ok()
        });
    report["run"] = json!({
        "prompt_tokens": prompt.len(),
        "prompt_seconds": prompt_s,
        "prompt_tokens_per_s": prompt.len() as f64 / prompt_s.max(1e-9),
        "prompt_path": prefill_summary,
        "prompt_passes": prompt_passes,
        "probes": probes,
        "generated": generated,
        "generated_text": text,
        "sampler": if args.sampled { "vendor (temperature 1, min_p 0.005)" } else { "greedy" },
        "seed": args.seed,
        "write": {
            "steps": step_s.len(),
            "window_from_step": warmup,
            "tokens_per_s_window": if window_s > 0.0 { window.len() as f64 / window_s } else { 0.0 },
            "step_seconds_median": median(step_s.clone()),
            "per_step_mean": {
                "trunk_bytes": sums.0 / n,
                "expert_bytes": sums.1 / n,
                "head_bytes": sums.2 / n,
                "indexer_bytes": sums.3 / n,
                "dispatches": f64::from(sums.4) / n as f64,
                "submissions": f64::from(sums.5) / n as f64,
            },
            "step_details": steps,
        },
        "mtp_draft": draft,
    });
    if args.hash_logits {
        report["run"]["prompt_logits_fnv64"] = json!(format!("{logits_hash:016x}"));
        report["run"]["prompt_logits_rows"] = json!(logits_rows);
    }
    if args.gpu_timestamps {
        report["run"]["gpu_time"] = gpu_time(&report["run"]);
    }
    vk.close(1)?;
    Ok((prompt, generated))
}

/// GPU seconds per part, summed over the prompt passes and over the write
/// steps, with the share of every part and the mean per pass.
fn gpu_time(run: &Value) -> Value {
    let sum = |passes: Vec<&Value>| -> Value {
        let mut m: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        for p in &passes {
            if let Some(o) = p["gpu_seconds"].as_object() {
                for (k, x) in o {
                    *m.entry(k.clone()).or_insert(0.0) += x.as_f64().unwrap_or(0.0);
                }
            }
        }
        let total: f64 = m
            .iter()
            .filter(|(k, _)| !k.contains('/'))
            .map(|(_, x)| x)
            .sum();
        let n = passes.len().max(1) as f64;
        json!({
            "passes": passes.len(),
            "seconds": m,
            "total_s": total,
            "mean_per_pass_s": m.iter().filter(|(k, _)| !k.contains('/')).map(|(k, x)| (k.clone(), json!(x / n))).collect::<serde_json::Map<_, _>>(),
            "share": m.iter().filter(|(k, _)| !k.contains('/')).map(|(k, x)| (k.clone(), json!(x / total.max(1e-12)))).collect::<serde_json::Map<_, _>>(),
        })
    };
    let prompt: Vec<&Value> = run["prompt_passes"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let write: Vec<&Value> = run["write"]["step_details"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    json!({ "prompt": sum(prompt), "write": sum(write), "note": "GPU timestamps between parts of the write-path passes; the prefill path has none" })
}

/// Builds and runs every program once: row stages 8, 4, 2 and 1 with
/// logits and draws (greedy and sampled), the MTP block and a draft. Fills
/// the kernel cache.
/// The programs of the write path: every row stage, drawing, a draft.
fn warm_write(vk: &mut VkBackend, desc: &moe_core::ModelDesc) -> Result<(), Stop> {
    let mtp = desc.mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    vk.open(1)?;
    let toks = random_tokens(7, 24, desc.vocab);
    let mut at = 0usize;
    for size in [8usize, 4, 3, 2, 1] {
        let part = &toks[at..at + size];
        let rows = chain(1, at, part, true);
        let draws: Vec<Option<SampleSpec>> = (0..size)
            .map(|i| {
                Some(SampleSpec {
                    temperature: if i % 2 == 0 { 0.0 } else { 1.0 },
                    top_k: 0,
                    top_p: 1.0,
                    min_p: if i % 2 == 0 { 0.0 } else { 0.005 },
                    seed: 1,
                    position: (at + i + 1) as u64,
                })
            })
            .collect();
        vk.forward_draw(&rows, &options, &draws)?;
        vk.commit(&(0..size as u32).collect::<Vec<_>>())?;
        vk.forward(&rows_after(at + size, toks[at]), &options)?;
        vk.commit(&[0])?;
        at += size + 1;
    }
    if mtp {
        vk.mtp_draft(1, toks[0], 3)?;
    }
    vk.close(1)?;
    Ok(())
}

fn warm(vk: &mut VkBackend, desc: &moe_core::ModelDesc, report: &mut Value) -> Result<(), Stop> {
    warm_write(vk, desc)?;
    let options = PassOptions {
        mtp_context: desc.mtp.is_some(),
    };
    // The kernels of the prefill path (a chain of one conversation above the
    // threshold, the last row drawing).
    let threshold = vk.prefill_threshold();
    if threshold > 0 {
        vk.open(2)?;
        // Past the selection size of the indexer when the context allows,
        // so that its kernels are built too.
        let want = desc.attn.topk + 64;
        let n = if vk.max_context() as usize >= want {
            want
        } else {
            (threshold as usize).max(64)
        };
        let toks = random_tokens(8, n, desc.vocab);
        let rows: Vec<RowRequest> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| RowRequest {
                row: Row {
                    conversation: 2,
                    position: i as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token: *t,
                logits: i + 1 == n,
            })
            .collect();
        let mut draws = vec![None; n];
        draws[n - 1] = Some(SampleSpec {
            position: n as u64,
            ..SampleSpec::greedy()
        });
        vk.forward_draw(&rows, &options, &draws)?;
        vk.commit(&(0..n as u32).collect::<Vec<_>>())?;
        vk.close(2)?;
    }
    report["warm_cache"] = json!({ "programs_built": true, "prefill_kernels": threshold > 0 });
    Ok(())
}

fn rows_after(position: usize, token: u32) -> Vec<RowRequest> {
    vec![RowRequest {
        row: Row {
            conversation: 1,
            position: position as u64,
            parent: None,
        },
        token,
        logits: false,
    }]
}

/// The tokens of the timed run again through the device (logits, trace),
/// then the device freed, then through the reference.
fn compare(
    args: &Args,
    recipe: Option<moe_pack::Recipe>,
    mut vk: VkBackend,
    prompt: &[u32],
    generated: &[u32],
    report: &mut Value,
    started: &Instant,
) -> Result<bool, Stop> {
    let desc = vk.desc().clone();
    let mtp = args.mtp && desc.mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    // Every token whose successor is known: the prompt and all but the last
    // generated token.
    let mut seq: Vec<u32> = prompt.to_vec();
    seq.extend(generated.iter().take(generated.len().saturating_sub(1)));
    let k = desc.moe.top_k;
    let e = desc.moe.experts;
    let mut vk_logits: Vec<Vec<f32>> = Vec::with_capacity(seq.len());
    // Passes of the row stage of the timed prompt (`--chunk`, at most 8):
    // the comparison covers the kernels of that stage.
    let pass = args.chunk.clamp(1, 8);
    vk.open(2)?;
    vk.set_trace(true);
    for (i, part) in seq.chunks(pass).enumerate() {
        if args
            .time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
        {
            return Err(Stop::Time);
        }
        let out = vk.forward(&chain(2, i * pass, part, true), &options)?;
        for r in 0..part.len() {
            vk_logits.push(out.logits(r).unwrap_or_default().to_vec());
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())?;
    }
    let vk_trace = vk.take_trace();
    vk.set_trace(false);
    // The prompt once more through the prefill path (passes of `--chunk`
    // rows, logits of every row): the same bits as the write path above.
    let mut prefill_check = Value::Null;
    if vk.prefill_threshold() > 0 && args.chunk >= vk.prefill_threshold() as usize {
        vk.open(3)?;
        let mut differ = 0usize;
        let mut rows_prefill = 0u32;
        for (i, part) in prompt.chunks(args.chunk).enumerate() {
            let out = vk.forward(&chain(3, i * args.chunk, part, true), &options)?;
            rows_prefill += vk.last.prefill_rows;
            for r in 0..part.len() {
                let got = out.logits(r).unwrap_or_default();
                let want = &vk_logits[i * args.chunk + r];
                differ += got
                    .iter()
                    .zip(want)
                    .filter(|(a, b)| !(a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0)))
                    .count();
            }
            vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())?;
        }
        vk.close(3)?;
        prefill_check = json!({
            "rows_through_prefill": rows_prefill,
            "positions": prompt.len(),
            "logits_differing_from_write_path": differ,
        });
    }
    let vk_topk: Vec<(String, Vec<i32>)> = vk_trace
        .ints
        .iter()
        .filter(|(key, _)| key.starts_with("router_topk."))
        .map(|(key, v)| (key.clone(), v.clone()))
        .collect();
    drop(vk_trace);
    // Free the device before the reference loads.
    drop(vk);
    // The reference holds the dense weights as f32 (about 16 GiB for the
    // real model); refuse to start it into a machine without that room.
    // Checked where the host reports it (Linux).
    let groups = &report["memory_plan"]["groups_bytes"];
    let dense: u64 = ["trunk", "head", "mtp_dense"]
        .iter()
        .filter_map(|g| groups[*g].as_u64())
        .sum();
    let need_kib = (dense * 3 + (2u64 << 30)) >> 10;
    if let Some(avail) =
        moe_vk::device::host_memory_state().and_then(|m| m["mem_available_kib"].as_u64())
        && avail < need_kib
    {
        return Err(Stop::Error(format!(
            "the reference needs about {} GiB of free host memory, {} GiB are available",
            need_kib >> 20,
            avail >> 20
        )));
    }
    let t = Instant::now();
    // The reference reads the same weights: the same recipe, or the same
    // reading of the checkpoint.
    let source = match &recipe {
        Some(r) => moe_ref::WeightSource::Recipe(r),
        None if args.tier == "bf16" || args.tier == "as-stored" => {
            moe_ref::WeightSource::Checkpoint(moe_ref::WeightMode::Bf16)
        }
        None => moe_ref::WeightSource::Checkpoint(moe_ref::WeightMode::Fp8),
    };
    let reference_weights = source.label();
    let model =
        moe_ref::RefModel::load_from(&args.dir, source).map_err(|e| format!("reference: {e}"))?;
    let mut rf = moe_ref::RefBackend::new(model);
    rf.open(2).map_err(|e| e.to_string())?;
    rf.set_trace(true);
    let mut positions: Vec<moe_vk::acceptance::Position> = Vec::new();
    let sp = if args.sampled {
        moe_sample::SamplerParams::default()
    } else {
        moe_sample::SamplerParams::greedy()
    };
    let mut device_draw_differ = 0usize;
    for (i, part) in seq.chunks(8).enumerate() {
        if args
            .time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
        {
            return Err(Stop::Time);
        }
        let out = rf
            .forward(&chain(2, i * 8, part, true), &options)
            .map_err(|e| e.to_string())?;
        for r in 0..part.len() {
            let pos = i * 8 + r;
            let theirs = out.logits(r).unwrap_or_default();
            let mine = &vk_logits[pos];
            let mut p = moe_vk::acceptance::Position::of(pos, mine, theirs);
            // Positions whose next token was drawn in the timed run.
            if pos + 1 >= prompt.len() {
                let g = pos + 1 - prompt.len();
                let want = generated[g];
                let reference = moe_sample::sample(theirs, &sp, args.seed, (pos + 1) as u64)
                    .map_err(|e| e.to_string())?
                    .token;
                let host_on_device_logits =
                    moe_sample::sample(mine, &sp, args.seed, (pos + 1) as u64)
                        .map_err(|e| e.to_string())?
                        .token;
                device_draw_differ += usize::from(host_on_device_logits != want);
                p.drawn = Some((want, reference));
            }
            positions.push(p);
        }
        rf.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .map_err(|e| e.to_string())?;
    }
    let tr = rf.take_trace();
    // Experts per row and MoE sublayer.
    let (mut rows_checked, mut differ, mut near_tie, mut order_only) = (0usize, 0usize, 0, 0);
    let mut first_near_tie: Option<usize> = None;
    let mut expert_diffs = Vec::new();
    for (key, mine) in &vk_topk {
        let (Some(theirs), Some(keys)) = (
            tr.ints.get(key),
            tr.floats.get(&key.replace("topk", "keys")),
        ) else {
            continue;
        };
        for (row, (m, t)) in mine.chunks(k).zip(theirs.chunks(k)).enumerate() {
            rows_checked += 1;
            if m == t {
                continue;
            }
            let mut ms = m.to_vec();
            let mut ts = t.to_vec();
            ms.sort_unstable();
            ts.sort_unstable();
            if ms == ts {
                order_only += 1;
                continue;
            }
            differ += 1;
            let gap = keys
                .get(row * e..(row + 1) * e)
                .map_or(f32::INFINITY, |r| boundary_gap(r, k));
            if gap < 1e-5 {
                near_tie += 1;
                first_near_tie = Some(first_near_tie.map_or(row, |f: usize| f.min(row)));
            }
            if expert_diffs.len() < 20 {
                expert_diffs.push(json!({ "sublayer": key, "row": row, "device": m, "reference": t, "reference_boundary_gap": gap }));
            }
        }
    }
    let prefill_mismatches = prefill_check
        .get("logits_differing_from_write_path")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let verdict = moe_vk::acceptance::judge(
        &positions,
        &moe_vk::acceptance::Decisions {
            expert_rows: rows_checked,
            expert_rows_differ: differ,
            expert_rows_differ_on_near_tie: near_tie,
            prefill_mismatches,
            device_draw_mismatches: device_draw_differ,
        },
    );
    // The engine's own `fast` tier has no counterpart in the reference
    // (which then reads `exact`): only decisions and the hard limit count.
    let ok = if args.tier == "fast" {
        verdict
            .failures
            .iter()
            .all(|f| f.starts_with("median") || f.starts_with("99th"))
    } else {
        verdict.ok
    };
    let worst = positions.iter().map(|p| p.deviation).fold(0.0, f64::max);
    let worst_before_tie = positions
        .iter()
        .filter(|p| first_near_tie.is_none_or(|f| p.position < f))
        .map(|p| p.deviation)
        .fold(0.0, f64::max);
    let drawn: Vec<&moe_vk::acceptance::Position> =
        positions.iter().filter(|p| p.drawn.is_some()).collect();
    report["reference"] = json!({
        "positions": seq.len(),
        "compare_pass_rows": pass,
        "reference_weights": reference_weights,
        "reference_seconds": t.elapsed().as_secs_f64(),
        "rule": verdict.summary["rule"],
        "summary": verdict.summary,
        "failures": verdict.failures,
        "warnings": verdict.warnings,
        "max_logit_deviation_over_rms": worst,
        "max_logit_deviation_over_rms_before_first_near_tie": worst_before_tie,
        "first_near_tie_position": first_near_tie,
        "warning_threshold": moe_vk::acceptance::WARN_LIMIT,
        // The former fixed bound, now the warning threshold (kept for
        // readers of earlier reports).
        "tolerance": moe_vk::acceptance::WARN_LIMIT,
        "hard_limit": moe_vk::acceptance::HARD_LIMIT,
        "top1_equal": positions.iter().filter(|p| p.top1.0 == p.top1.1).count(),
        "drawn_checked": drawn.len(),
        "drawn_equal_reference": drawn.iter().filter(|p| p.drawn.is_some_and(|(a, b)| a == b)).count(),
        "drawn_equal_host_sampler_on_device_logits": drawn.len() - device_draw_differ,
        "expert_rows_checked": rows_checked,
        "expert_rows_differ": differ,
        "expert_rows_differ_on_near_tie": near_tie,
        "expert_rows_same_set_other_order": order_only,
        "expert_differences": expert_diffs,
        "indexer_selection": "not compared here (the indexer selects only past 2048 positions)",
        "per_position": positions.iter().map(|p| p.to_json()).collect::<Vec<_>>(),
        "prefill_path_against_write_path": prefill_check,
        "ok": ok,
    });
    Ok(ok)
}
