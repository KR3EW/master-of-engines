//! Drafts of the MTP block on the device against the reference backend, in the order a
//! generation makes them: a prompt, then passes of one row plus the device's draft rows, of
//! which the prefix the reference accepts (greedy) is committed, then a new draft from the
//! committed end. Both backends see exactly the same calls.
//!
//! ```text
//! cargo run --release -p moe-vk --example vk_draft_check -- <model-dir> --tokens FILE \
//!     [--tier exact|fast-v0|dense8-v0] [--prompt 64] [--passes 40] [--depth 3] [--write-path] \
//!     [--out FILE]
//! ```
//!
//! The device reads the prompt through its prefill path, as the engine does (`--write-path`:
//! eight rows per pass through the write path, and the rows are compared as well).
//!
//! Reported per pass and in total: whether the device drafted the same tokens as the
//! reference (and how far apart the draft hidden states are), how often the device's and the
//! reference's drafts would be accepted, the deviation of the hidden states and MTP hidden
//! states of every row, and whether the tokens drawn by the device equal the reference's
//! greedy tokens. The reference reads the same weights as the device (the recipe of the tier,
//! or the checkpoint in its normative reading). It needs about 17 GiB of host memory on the
//! real model.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::DeviceConfig;
use moe_vk::model::{LoadOptions, Precision};
use serde_json::{Value, json};

#[path = "common/tool_plan.rs"]
mod tool_plan;

struct Args {
    dir: PathBuf,
    tokens: PathBuf,
    tier: String,
    prompt: usize,
    passes: usize,
    depth: usize,
    write_path: bool,
    /// Only check the memory plan for the model (`--plan-only`) and stop.
    plan_only: bool,
    out: Option<PathBuf>,
    /// Stop measuring after this many seconds (the results so far are written).
    time_limit: Option<f64>,
    /// Safety stop for one device submission, in seconds.
    abort_after: f64,
    /// Kernel cache directory (`--cache-dir`, else `MOE_VK_CACHE_DIR`).
    cache_dir: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let usage = "usage: vk_draft_check <model-dir> --tokens FILE [--tier T] [--prompt N] [--passes N] [--depth D] [--out FILE]";
    let mut it = std::env::args().skip(1);
    let dir = PathBuf::from(it.next().ok_or(usage)?);
    let mut a = Args {
        dir,
        tokens: PathBuf::new(),
        tier: "exact".into(),
        prompt: 64,
        passes: 40,
        depth: 3,
        write_path: false,
        plan_only: false,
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
            "--tokens" => a.tokens = PathBuf::from(val()?),
            "--tier" => a.tier = val()?,
            "--prompt" => a.prompt = num(val()?)?.max(2),
            "--passes" => a.passes = num(val()?)?.max(1),
            "--depth" => a.depth = num(val()?)?.clamp(1, 8),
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
            "--write-path" => a.write_path = true,
            "--plan-only" => a.plan_only = true,
            _ => return Err(format!("unknown option {arg}\n{usage}")),
        }
    }
    if a.tokens.as_os_str().is_empty() {
        return Err(format!("--tokens is required\n{usage}"));
    }
    Ok(a)
}

fn read_tokens(path: &Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .map_err(|_| format!("{}: bad token {s}", path.display()))
        })
        .collect()
}

/// Draws draft tokens like the engine's coupled picker (the device draws with the same key).
struct Coupled(SamplerParams, u64);

impl DraftPicker for Coupled {
    fn pick(&mut self, _conversation: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        let c = moe_sample::sample(logits, &self.0, self.1, position).ok()?;
        Some(DraftPick {
            token: c.token,
            probability: 0.5,
        })
    }

    fn sampling(&self, _conversation: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), self.1))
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

fn scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map_or(0, |(i, _)| i as u32)
}

fn chain(conv: u64, start: usize, tokens: &[u32], logits: bool) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: conv,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits,
        })
        .collect()
}

fn run(a: &Args) -> Result<Value, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let all = read_tokens(&a.tokens)?;
    if all.len() < a.prompt {
        return Err(format!("{}: only {} tokens", a.tokens.display(), all.len()).into());
    }
    let prompt = &all[..a.prompt];
    let recipe = moe_pack::Recipe::builtin(&a.tier).filter(|_| a.tier != "exact");
    let precision = match a.tier.as_str() {
        "exact" => Precision::exact(),
        name if recipe.is_some() => Precision {
            name: name.to_string(),
            classes: Vec::new(),
        },
        other => return Err(format!("unknown tier {other}").into()),
    };
    let mut opts = VkOptions {
        load: LoadOptions {
            precision,
            recipe: recipe.clone(),
            ..LoadOptions::default()
        },
        device: DeviceConfig {
            abort_s: a.abort_after,
            fence_timeout_s: (3.0 * a.abort_after).max(20.0),
            ..DeviceConfig::default()
        },
        max_context: 8192,
        cache_dir: a.cache_dir.clone(),
        ..VkOptions::default()
    };
    tool_plan::tool_sizes(&mut opts);
    let memory_plan = plan(&a.dir, &opts)?;
    if a.plan_only {
        return Ok(json!({"memory_plan": memory_plan}));
    }
    let t = Instant::now();
    let mut vk = VkBackend::open(&a.dir, opts)?;
    let device_load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let source = match &recipe {
        Some(r) => WeightSource::Recipe(r),
        None => WeightSource::Checkpoint(WeightMode::Fp8),
    };
    let mut rf = RefBackend::new(RefModel::load_from(&a.dir, source)?);
    let reference_load_s = t.elapsed().as_secs_f64();
    eprintln!("loaded: device {device_load_s:.1} s, reference {reference_load_s:.1} s");
    let mtp = PassOptions { mtp_context: true };
    let conv = 1;
    vk.open(conv)?;
    rf.open(conv)?;
    // The prompt without its last token: on the device through the prefill path (or eight
    // rows per pass through the write path), on the reference eight rows per pass.
    let head = &prompt[..prompt.len() - 1];
    if !a.write_path {
        let mut task = vk.prefill_begin(moe_core::PrefillRequest {
            conversation: conv,
            tokens: head.to_vec(),
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            options: mtp,
            chunk: 0,
        })?;
        while !vk.prefill_step(&mut task)?.done {}
    }
    let mut at = 0;
    let mut worst_prompt = 0f64;
    while at < head.len() {
        let end = (at + 8).min(head.len());
        let rows = chain(conv, at, &head[at..end], false);
        let r = rf.forward(&rows, &mtp)?;
        let keep: Vec<u32> = (0..rows.len() as u32).collect();
        if a.write_path {
            let d = vk.forward(&rows, &mtp)?;
            for i in 0..rows.len() {
                worst_prompt = worst_prompt.max(scaled(d.hidden(i), r.hidden(i)));
                if let (Some(x), Some(y)) = (d.mtp_hidden(i), r.mtp_hidden(i)) {
                    worst_prompt = worst_prompt.max(scaled(x, y));
                }
            }
            vk.commit(&keep)?;
        }
        rf.commit(&keep)?;
        at = end;
    }
    let greedy = SamplerParams::greedy();
    let mut coupled_same = 0usize;
    let mut first = prompt[prompt.len() - 1];
    let mut len = head.len();
    let mut records = Vec::new();
    let mut generated = Vec::new();
    let (mut same_drafts, mut drafts) = (0usize, 0usize);
    let (mut dev_accepted, mut ref_accepted, mut draft_tokens) = (0usize, 0usize, 0usize);
    let (mut worst_hidden, mut worst_mtp, mut worst_draft) = (0f64, 0f64, 0f64);
    let mut draws_differ = 0usize;
    let mut worst_logits = 0f64;
    // Per depth: device trials and hits, reference trials and hits. The greedy token after a
    // row is known only along the device's draft, so depth k is judged while the device's
    // draft was right before it (and for the reference also its own draft).
    let mut by_depth = vec![(0usize, 0usize, 0usize, 0usize); a.depth];
    let mut stopped = false;
    let mut traces = Vec::new();
    for pass in 0..a.passes {
        if a.time_limit
            .is_some_and(|l| started.elapsed().as_secs_f64() > l)
        {
            stopped = true;
            break;
        }
        // As the engine asks: through a picker with the conversation's sampler (greedy here),
        // which the device draws itself.
        let dd = vk.mtp_draft_with(conv, first, a.depth, &mut Coupled(greedy.clone(), 7))?;
        let rd = rf.mtp_draft_with(conv, first, a.depth, &mut Coupled(greedy.clone(), 7))?;
        // And drawn at temperature 1 with the same keyed noise on both sides.
        let vendor = SamplerParams::default();
        let dc = vk.mtp_draft_with(conv, first, a.depth, &mut Coupled(vendor.clone(), 7))?;
        let rc = rf.mtp_draft_with(conv, first, a.depth, &mut Coupled(vendor, 7))?;
        coupled_same += usize::from(dc.tokens == rc.tokens);
        drafts += 1;
        let same = dd.tokens == rd.tokens;
        same_drafts += usize::from(same);
        let dim = vk.desc().dim;
        let n = dd
            .tokens
            .iter()
            .zip(&rd.tokens)
            .take_while(|(x, y)| x == y)
            .count();
        let draft_dev = if n > 0 {
            scaled(&dd.hidden[..n * dim], &rd.hidden[..n * dim])
        } else {
            f64::NAN
        };
        // First step regardless of the tokens: both start from the same input.
        let first_step = scaled(&dd.hidden[..dim], &rd.hidden[..dim]);
        worst_draft = worst_draft.max(first_step);
        // Draft logits of the first step from both hidden states (the output matrix of the
        // reference): how far the device's draft distribution is from the reference's.
        let first_logits = scaled(
            &rf.model().logits(&dd.hidden[..dim]),
            &rf.model().logits(&rd.hidden[..dim]),
        );
        worst_logits = worst_logits.max(first_logits);
        let tokens: Vec<u32> = std::iter::once(first)
            .chain(dd.tokens.iter().copied())
            .collect();
        let rows = chain(conv, len, &tokens, false);
        let specs: Vec<Option<PickSpec<'_>>> = rows
            .iter()
            .map(|r| {
                Some(PickSpec {
                    params: &greedy,
                    seed: 1,
                    position: r.row.position + 1,
                })
            })
            .collect();
        // The first passes with every intermediate value of both backends (keys of the golden
        // files: `mtp.x0`, `mtp.after_attention`, `mtp.router_topk`, ...).
        let traced = pass < 2;
        if traced {
            vk.set_trace(true);
            rf.set_trace(true);
        }
        let d = vk.forward_picked(&rows, &specs, &mtp)?;
        let r = rf.forward(&chain(conv, len, &tokens, true), &mtp)?;
        if traced {
            let (tv, tr) = (vk.take_trace(), rf.take_trace());
            vk.set_trace(false);
            rf.set_trace(false);
            let mut rows_out = Vec::new();
            for (key, a) in &tv.floats {
                if let Some(b) = tr.floats.get(key) {
                    let n = a.len().min(b.len());
                    rows_out.push((scaled(&a[..n], &b[..n]), key.clone(), a.len(), b.len()));
                }
            }
            rows_out.sort_by(|x, y| y.0.total_cmp(&x.0));
            let ints: Vec<Value> = tv
                .ints
                .iter()
                .filter_map(|(key, a)| {
                    tr.ints
                        .get(key)
                        .map(|b| json!({"key": key, "equal": a == b, "device": a.len(), "reference": b.len()}))
                })
                .collect();
            for (dev, key, la, lb) in rows_out.iter().take(6) {
                eprintln!("  trace pass {pass}: {key} deviation {dev:.2e} ({la}/{lb} values)");
            }
            for i in &ints {
                if i["equal"] == json!(false) {
                    eprintln!("  trace pass {pass}: {} DIFFERS", i["key"]);
                }
            }
            traces.push(json!({
                "pass": pass,
                "floats": rows_out
                    .iter()
                    .map(|(dev, key, la, lb)| json!({"key": key, "deviation": dev, "device": la, "reference": lb}))
                    .collect::<Vec<_>>(),
                "ints": ints,
                "keys_only_on_device": tv.floats.keys().filter(|k| !tr.floats.contains_key(*k)).collect::<Vec<_>>(),
                "keys_only_on_reference": tr.floats.keys().filter(|k| !tv.floats.contains_key(*k)).collect::<Vec<_>>(),
            }));
        }
        let mut picks = Vec::new();
        for i in 0..rows.len() {
            worst_hidden = worst_hidden.max(scaled(d.output.hidden(i), r.hidden(i)));
            if let (Some(x), Some(y)) = (d.output.mtp_hidden(i), r.mtp_hidden(i)) {
                worst_mtp = worst_mtp.max(scaled(x, y));
            }
            let want = argmax(r.logits(i).ok_or("reference logits")?);
            let got = match d.picks.get(i) {
                Some(Some(Ok(p))) => p.token,
                _ => u32::MAX,
            };
            draws_differ += usize::from(got != want);
            picks.push(want);
        }
        // Accepted: the draft tokens that equal the greedy token of the row before.
        let accepted = dd
            .tokens
            .iter()
            .zip(&picks)
            .take_while(|(t, p)| t == p)
            .count();
        let ref_would = rd
            .tokens
            .iter()
            .zip(&picks)
            .take_while(|(t, p)| t == p)
            .count();
        for (k, slot) in by_depth.iter_mut().enumerate() {
            if k > accepted {
                break;
            }
            let Some(&want) = picks.get(k) else { break };
            slot.0 += 1;
            slot.1 += usize::from(dd.tokens.get(k) == Some(&want));
            if k <= ref_would {
                slot.2 += 1;
                slot.3 += usize::from(rd.tokens.get(k) == Some(&want));
            }
        }
        dev_accepted += accepted;
        ref_accepted += ref_would;
        draft_tokens += dd.tokens.len();
        let keep: Vec<u32> = (0..=accepted as u32).collect();
        vk.commit(&keep)?;
        rf.commit(&keep)?;
        generated.extend_from_slice(&tokens[..=accepted]);
        len += accepted + 1;
        first = picks[accepted];
        records.push(json!({
            "pass": pass,
            "position": len,
            "device_draft": dd.tokens,
            "reference_draft": rd.tokens,
            "device_coupled_draft": dc.tokens,
            "reference_coupled_draft": rc.tokens,
            "same_draft": same,
            "draft_hidden_deviation": if draft_dev.is_finite() { json!(draft_dev) } else { Value::Null },
            "first_step_hidden_deviation": first_step,
            "first_step_logit_deviation": first_logits,
            "greedy": picks,
            "device_accepted": accepted,
            "reference_would_accept": ref_would,
        }));
        eprintln!(
            "pass {pass}: drafts {} {:?} / {:?}, accepted {accepted} (reference {ref_would}), first-step deviation {first_step:.2e}",
            if same { "same" } else { "DIFFER" },
            dd.tokens,
            rd.tokens
        );
    }
    Ok(json!({
        "model": a.dir.file_name().and_then(|n| n.to_str()),
        "tier": a.tier,
        "tokens": a.tokens.display().to_string(),
        "prompt": a.prompt,
        "depth": a.depth,
        "memory_plan": memory_plan,
        "prompt_path": if a.write_path { "write" } else { "prefill" },
        "device_load_s": device_load_s,
        "reference_load_s": reference_load_s,
        "worst_prompt_deviation": worst_prompt,
        "worst_hidden_deviation": worst_hidden,
        "worst_mtp_hidden_deviation": worst_mtp,
        "worst_first_step_draft_deviation": worst_draft,
        "worst_first_step_logit_deviation": worst_logits,
        "acceptance_by_depth": by_depth
            .iter()
            .enumerate()
            .map(|(k, &(dn, dh, rn, rh))| {
                json!({"depth": k + 1, "device_trials": dn, "device_hits": dh,
                       "reference_trials": rn, "reference_hits": rh})
            })
            .collect::<Vec<_>>(),
        "drafts": drafts,
        "same_drafts": same_drafts,
        "same_coupled_drafts": coupled_same,
        "draft_tokens": draft_tokens,
        "device_drafts_accepted": dev_accepted,
        "reference_drafts_would_be_accepted": ref_accepted,
        "device_draws_differ_from_reference_greedy": draws_differ,
        "generated": generated,
        "traces": traces,
        "stopped_by_time_limit": stopped,
        "passes": records,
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
            eprintln!(
                "drafts the same: {}/{} (coupled {}), accepted device {} / reference {} of {} draft tokens; \
                 worst deviation hidden {:.2e}, MTP hidden {:.2e}, first draft step {:.2e}; by depth {}",
                v["same_drafts"],
                v["drafts"],
                v["same_coupled_drafts"],
                v["device_drafts_accepted"],
                v["reference_drafts_would_be_accepted"],
                v["draft_tokens"],
                v["worst_hidden_deviation"].as_f64().unwrap_or(0.0),
                v["worst_mtp_hidden_deviation"].as_f64().unwrap_or(0.0),
                v["worst_first_step_draft_deviation"]
                    .as_f64()
                    .unwrap_or(0.0),
                v["acceptance_by_depth"],
            );
            let text = serde_json::to_string_pretty(&v).unwrap_or_default() + "\n";
            match &a.out {
                Some(p) => {
                    if let Err(e) = std::fs::write(p, text) {
                        eprintln!("{}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                }
                None => print!("{text}"),
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("vk_draft_check: {e}");
            ExitCode::FAILURE
        }
    }
}
