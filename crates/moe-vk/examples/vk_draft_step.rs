//! Measures one MTP draft step on the device: time and bytes with the whole output matrix and
//! with draft short lists of several lengths.
//!
//! ```text
//! cargo run --release -p moe-vk --example vk_draft_step -- <model-dir> [--tier exact|fast-v0|...] \
//!     [--prompt 64] [--steps 1] [--reps 20] [--lists 0,256,1024,2048,4096] [--chains 1,2,3] \
//!     [--rows 1,2,3,4,5,8] [--out FILE]
//! ```
//!
//! Besides the draft step: `--chains` measures one draft call of that many steps (with the
//! whole output matrix and with the longest list), `--rows` a writing pass of that many rows
//! (one chain, MTP context on, every row drawn on the device, the pass dropped afterwards),
//! which is what the draft gate pays per pass. Programs run batched as in the engine
//! (`--measured`: every submission waited for and timed on its own).
//!
//! The model directory can be a synthetic checkpoint in the real form (`nano_synth`): the
//! draft step does not depend on the values. A list length of `0` means no list (the whole
//! output matrix). Each list holds tokens spread evenly over the vocabulary. Drafts are drawn
//! on the device with the vendor's sampling and a fixed seed, as the engine draws them.
//! Per list length the program reports the median and the spread of the wall time of a draft
//! call, the summed device time of its submissions, and the bytes it read (output matrix, MTP
//! block, routed experts).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{DeviceConfig, RunMode};
use moe_vk::model::{LoadOptions, Precision};
use serde_json::{Value, json};

#[path = "common/tool_plan.rs"]
mod tool_plan;

struct Args {
    dir: PathBuf,
    tier: String,
    prompt: usize,
    steps: usize,
    reps: usize,
    lists: Vec<usize>,
    chains: Vec<usize>,
    rows: Vec<usize>,
    measured: bool,
    /// Only check the memory plan for the model (`--plan-only`) and stop.
    plan_only: bool,
    /// Compute the whole MTP block on context rows (`--context-output`); default: only the
    /// keys later drafts read.
    context_output: bool,
    out: Option<PathBuf>,
    /// Stop measuring after this many seconds (the results so far are written).
    time_limit: Option<f64>,
    /// Safety stop for one device submission, in seconds.
    abort_after: f64,
    /// Kernel cache directory (`--cache-dir`, else `MOE_VK_CACHE_DIR`).
    cache_dir: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let usage = "usage: vk_draft_step <model-dir> [--tier T] [--prompt N] [--steps N] [--reps N] [--lists A,B,..] [--out FILE]";
    let dir = PathBuf::from(it.next().ok_or(usage)?);
    let mut a = Args {
        dir,
        tier: "exact".into(),
        prompt: 64,
        steps: 1,
        reps: 20,
        lists: vec![0, 256, 1024, 2048, 4096],
        chains: vec![1, 2, 3],
        rows: vec![1, 2, 3, 4, 5, 8],
        measured: false,
        plan_only: false,
        context_output: false,
        out: None,
        time_limit: None,
        abort_after: 10.0,
        cache_dir: std::env::var_os("MOE_VK_CACHE_DIR").map(PathBuf::from),
    };
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or(format!("{arg} needs a value"));
        let num = |v: String| {
            v.parse::<usize>()
                .map_err(|_| format!("{arg}: not a number"))
        };
        match arg.as_str() {
            "--tier" => a.tier = val()?,
            "--prompt" => a.prompt = num(val()?)?.max(2),
            "--steps" => a.steps = num(val()?)?.clamp(1, 8),
            "--reps" => a.reps = num(val()?)?.max(1),
            "--lists" => {
                a.lists = val()?
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("--lists: {s}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--chains" => {
                a.chains = val()?
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("--chains: {s}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--rows" => {
                a.rows = val()?
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("--rows: {s}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--measured" => a.measured = true,
            "--plan-only" => a.plan_only = true,
            "--context-output" => a.context_output = true,
            "--out" => a.out = Some(PathBuf::from(val()?)),
            "--cache-dir" => a.cache_dir = Some(PathBuf::from(val()?)),
            "--abort-after" => {
                a.abort_after = val()?
                    .parse::<f64>()
                    .map_err(|_| "--abort-after needs seconds".to_string())?
            }
            "--time-limit" => {
                a.time_limit = Some(
                    val()?
                        .parse::<f64>()
                        .map_err(|_| "--time-limit needs seconds".to_string())?,
                )
            }
            _ => return Err(format!("unknown option {arg}\n{usage}")),
        }
    }
    Ok(a)
}

fn load_options(tier: &str) -> Result<LoadOptions, String> {
    let named = |name: &str| Precision {
        name: name.to_string(),
        classes: Vec::new(),
    };
    let (precision, recipe) = match tier {
        "exact" => (Precision::exact(), None),
        "bf16" => (Precision::as_stored(), None),
        "fast" => (Precision::fast(), None),
        name => match moe_pack::Recipe::builtin(name) {
            Some(r) => (named(name), Some(r)),
            None => return Err(format!("unknown tier {name}")),
        },
    };
    Ok(LoadOptions {
        precision,
        recipe,
        ..LoadOptions::default()
    })
}

/// Draws on the device with the vendor's sampling (the engine's coupled draft).
struct Vendor;

impl DraftPicker for Vendor {
    fn pick(&mut self, _conversation: u64, _position: u64, logits: &[f32]) -> Option<DraftPick> {
        // Only reached if the device hands a row back.
        let token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        Some(DraftPick {
            token,
            probability: 1.0,
        })
    }

    fn sampling(&self, _conversation: u64) -> Option<(moe_sample::SamplerParams, u64)> {
        Some((moe_sample::SamplerParams::default(), 7))
    }
}

/// The memory plan of the run, checked from `params.json` before any device work.
fn plan(dir: &Path, opts: &VkOptions) -> Result<Value, String> {
    let estimate = tool_plan::check_plan_of_dir(dir, opts)?;
    let total: u64 = estimate.iter().map(|e| e.1).sum();
    eprintln!(
        "memory plan: {} slots, {:.2} GiB runtime buffers ({})",
        opts.max_conversations + opts.max_pass_rows + opts.max_checkpoints,
        total as f64 / (1u64 << 30) as f64,
        estimate
            .iter()
            .map(|(n, b)| format!("{n} {:.2} GiB", *b as f64 / (1u64 << 30) as f64))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(json!({
        "slots": opts.max_conversations + opts.max_pass_rows + opts.max_checkpoints,
        "buffers": estimate.iter().map(|(n, b)| json!({"name": n, "bytes": b})).collect::<Vec<_>>(),
        "buffer_limit": tool_plan::BUFFER_LIMIT,
    }))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn run(a: &Args) -> Result<Value, Box<dyn std::error::Error>> {
    let mut opts = VkOptions {
        load: load_options(&a.tier)?,
        // The first use of a program compiles and uploads; on a busy machine that can take
        // seconds. The steps measured later are far below any limit.
        device: DeviceConfig {
            abort_s: a.abort_after,
            fence_timeout_s: (3.0 * a.abort_after).max(20.0),
            ..DeviceConfig::default()
        },
        // Batched as in the engine; `--measured` times every submission on its own.
        mode: if a.measured {
            RunMode::Measured
        } else {
            RunMode::Batched
        },
        draft_shortlist: true,
        mtp_context_output: a.context_output,
        max_context: 8192,
        cache_dir: a.cache_dir.clone(),
        ..VkOptions::default()
    };
    tool_plan::tool_sizes(&mut opts);
    let memory_plan = plan(&a.dir, &opts)?;
    if a.plan_only {
        return Ok(json!({"memory_plan": memory_plan}));
    }
    let started = Instant::now();
    let over = || {
        a.time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
    };
    let t = Instant::now();
    let mut vk = VkBackend::open(&a.dir, opts)?;
    let load_s = t.elapsed().as_secs_f64();
    let vocab = vk.desc().vocab;
    let options = PassOptions { mtp_context: true };
    let conv = 1;
    vk.open(conv)?;
    // The prompt: tokens spread over the vocabulary, read eight rows per pass.
    let prompt: Vec<u32> = (0..a.prompt)
        .map(|i| (1000 + (i * 7919) % (vocab - 1000)) as u32)
        .collect();
    let mut last = Vec::new();
    for (c, chunk) in prompt.chunks(8).enumerate() {
        let rows: Vec<RowRequest> = chunk
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: conv,
                    position: (c * 8 + i) as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token,
                logits: c * 8 + i + 1 == prompt.len(),
            })
            .collect();
        let out = vk.forward(&rows, &options)?;
        if let Some(l) = out.logits(rows.len() - 1) {
            last = l.to_vec();
        }
        vk.commit(&(0..rows.len() as u32).collect::<Vec<_>>())?;
    }
    let first = last
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .map_or(1000, |(i, _)| i as u32);
    let mut results = Vec::new();
    for &len in &a.lists {
        if over() {
            break;
        }
        let list: Vec<u32> = if len == 0 {
            Vec::new()
        } else {
            (0..len)
                .map(|i| (1000 + i * (vocab - 1000) / len) as u32)
                .collect()
        };
        vk.set_draft_shortlist(conv, &list);
        let (mut wall, mut device) = (Vec::new(), Vec::new());
        let mut counters = Value::Null;
        for rep in 0..a.reps + 3 {
            let t = Instant::now();
            let draft = vk.mtp_draft_with(conv, first, a.steps, &mut Vendor)?;
            let w = t.elapsed().as_secs_f64();
            if draft.tokens.len() != a.steps {
                return Err(format!("draft of {} tokens", draft.tokens.len()).into());
            }
            if rep >= 3 {
                wall.push(w / a.steps as f64);
                device.push(vk.last.seconds.iter().sum::<f64>() / a.steps as f64);
                counters = json!({
                    "draft_steps": vk.last.draft_steps,
                    "shortlist_steps": vk.last.draft_shortlist_steps,
                    "head_bytes_per_step": vk.last.draft_head_bytes / a.steps as u64,
                    "mtp_dense_bytes_per_step": vk.last.mtp_bytes / a.steps as u64,
                    "expert_bytes_per_step": vk.last.expert_bytes / a.steps as u64,
                    "submissions_per_step": vk.last.submissions as f64 / a.steps as f64,
                    "dispatches_per_step": vk.last.dispatches as f64 / a.steps as f64,
                    "submission_seconds": vk.last.seconds,
                });
            }
        }
        let spread = |v: &[f64]| {
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = v.iter().copied().fold(0.0, f64::max);
            json!([lo, hi])
        };
        let (sw, sd) = (spread(&wall), spread(&device));
        let row = json!({
            "list": len,
            "wall_ms_per_step_median": median(&mut wall) * 1e3,
            "wall_s_range": sw,
            "device_ms_per_step_median": median(&mut device) * 1e3,
            "device_s_range": sd,
            "counters_last_rep": counters,
        });
        eprintln!(
            "list {len:>6}: wall {:.3} ms, device {:.3} ms per step, head {} B",
            row["wall_ms_per_step_median"].as_f64().unwrap_or(0.0),
            row["device_ms_per_step_median"].as_f64().unwrap_or(0.0),
            row["counters_last_rep"]["head_bytes_per_step"]
        );
        results.push(row);
    }
    // Draft chains of several steps in one call.
    let longest = a.lists.iter().copied().max().unwrap_or(0);
    let mut chains = Vec::new();
    for &list_len in &[0usize, longest] {
        let list: Vec<u32> = if list_len == 0 {
            Vec::new()
        } else {
            (0..list_len)
                .map(|i| (1000 + i * (vocab - 1000) / list_len) as u32)
                .collect()
        };
        vk.set_draft_shortlist(conv, &list);
        for &d in &a.chains {
            if over() {
                break;
            }
            let (mut wall, mut device, mut subs) = (Vec::new(), Vec::new(), 0u32);
            for rep in 0..a.reps + 2 {
                let t = Instant::now();
                vk.mtp_draft_with(conv, first, d.max(1), &mut Vendor)?;
                let w = t.elapsed().as_secs_f64();
                if rep >= 2 {
                    wall.push(w);
                    device.push(vk.last.seconds.iter().sum::<f64>());
                    subs = vk.last.submissions;
                }
            }
            let row = json!({
                "list": list_len,
                "steps": d,
                "wall_ms_median": median(&mut wall) * 1e3,
                "device_ms_median": median(&mut device) * 1e3,
                "submissions": subs,
            });
            eprintln!(
                "chain of {d} (list {list_len}): wall {:.3} ms, device {:.3} ms, {subs} submissions",
                row["wall_ms_median"].as_f64().unwrap_or(0.0),
                row["device_ms_median"].as_f64().unwrap_or(0.0)
            );
            chains.push(row);
        }
    }
    // Writing passes of r rows, dropped afterwards.
    let greedy = moe_sample::SamplerParams::default();
    let mut passes = Vec::new();
    let committed = vk.committed_len(conv).unwrap_or(0) as usize;
    // Every row count with the MTP context (the block's rows of the pass) and without it.
    let variants: Vec<(usize, bool)> = a
        .rows
        .iter()
        .flat_map(|&r| [(r, true), (r, false)])
        .collect();
    for (r, context) in variants {
        if over() {
            break;
        }
        let options = PassOptions {
            mtp_context: context,
        };
        let r = r.clamp(1, 8);
        let tokens: Vec<u32> = (0..r).map(|i| (2000 + 37 * i) as u32).collect();
        let rows: Vec<RowRequest> = tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: conv,
                    position: (committed + i) as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token,
                logits: false,
            })
            .collect();
        let specs: Vec<Option<moe_core::PickSpec<'_>>> = rows
            .iter()
            .map(|row| {
                Some(moe_core::PickSpec {
                    params: &greedy,
                    seed: 7,
                    position: row.row.position + 1,
                })
            })
            .collect();
        let (mut wall, mut device, mut subs, mut experts) = (Vec::new(), Vec::new(), 0u32, 0u64);
        let mut dispatches = 0u32;
        for rep in 0..a.reps + 2 {
            let t = Instant::now();
            vk.forward_picked(&rows, &specs, &options)?;
            let w = t.elapsed().as_secs_f64();
            vk.commit(&[])?;
            if rep >= 2 {
                wall.push(w);
                device.push(vk.last.seconds.iter().sum::<f64>());
                subs = vk.last.submissions;
                dispatches = vk.last.dispatches;
                experts = vk.last.expert_bytes;
            }
        }
        let row = json!({
            "rows": r,
            "mtp_context": context,
            "wall_ms_median": median(&mut wall) * 1e3,
            "device_ms_median": median(&mut device) * 1e3,
            "submissions": subs,
            "dispatches": dispatches,
            "expert_bytes": experts,
        });
        eprintln!(
            "pass of {r} rows (MTP context {context}): wall {:.3} ms, device {:.3} ms, {subs} submissions",
            row["wall_ms_median"].as_f64().unwrap_or(0.0),
            row["device_ms_median"].as_f64().unwrap_or(0.0)
        );
        passes.push(row);
    }
    Ok(json!({
        "chains": chains,
        "passes": passes,
        "model": a.dir.file_name().and_then(|n| n.to_str()),
        "tier": a.tier,
        "memory_plan": memory_plan,
        "mtp_context_output": a.context_output,
        "mode": if a.measured { "measured" } else { "batched" },
        "load_seconds": load_s,
        "prompt": a.prompt,
        "steps": a.steps,
        "reps": a.reps,
        "results": results,
        "stopped_by_time_limit": over(),
    }))
}

fn main() -> ExitCode {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match run(&a) {
        Ok(v) => {
            let text = serde_json::to_string_pretty(&v).unwrap_or_default();
            match &a.out {
                Some(p) => {
                    if let Err(e) = std::fs::write(p, text + "\n") {
                        eprintln!("{}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                }
                None => println!("{text}"),
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("vk_draft_step: {e}");
            ExitCode::FAILURE
        }
    }
}
