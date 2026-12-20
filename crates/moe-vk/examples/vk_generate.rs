//! One command for the target device: loads a model directory onto the
//! device, computes a token sequence with the Vulkan backend (prompt in
//! passes of up to eight rows, then generation one row per pass with the
//! token drawn on the device), optionally the same with the reference
//! backend for comparison, and prints counters and times as JSON without
//! host names or paths.
//!
//! ```text
//! cargo run --release -p moe-vk --example vk_generate -- /path/to/model \
//!     --prompt 64 --gen 32 --compare-ref --out report.json
//! ```
//!
//! Options: `--prompt N` (random prompt tokens, seeded), `--ids A,B,..`
//! (prompt tokens given), `--gen N` (tokens to generate), `--chunk N` (rows
//! per prompt pass, 1..=128), `--sampled` (temperature 1, `min_p` 0.005,
//! instead of greedy), `--seed S`, `--mtp` (feed the MTP block and draft
//! three tokens at the end), `--fast` (the tier `fast` instead of `exact`),
//! `--compare-ref` (run the reference backend on the same tokens and compare
//! logits and drawn tokens), `--measured` (time every submission),
//! `--max-context N`, `--reorder-bench N` (reorder N synthetic experts of
//! the real shape on all cores and report milliseconds per expert),
//! `--cache-dir DIR`, `--out FILE`.
//!
//! Exit code: 0 done, 1 an error or a mismatch with the reference, 2 no
//! usable device or no shader compiler.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::head::SampleSpec;
use moe_vk::model::{LoadOptions, Precision};
use moe_vk::{DeviceConfig, Gpu, Kernels, RunMode};
use serde_json::{Value, json};

struct Args {
    dir: PathBuf,
    prompt: usize,
    ids: Option<Vec<u32>>,
    generate: usize,
    chunk: usize,
    sampled: bool,
    seed: u64,
    mtp: bool,
    fast: bool,
    compare: bool,
    measured: bool,
    max_context: u32,
    reorder: usize,
    cache_dir: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let dir = it
        .next()
        .ok_or("usage: vk_generate <model-dir> [options]")?;
    let mut a = Args {
        dir: PathBuf::from(dir),
        prompt: 32,
        ids: None,
        generate: 16,
        chunk: 8,
        sampled: false,
        seed: 1,
        mtp: false,
        fast: false,
        compare: false,
        measured: false,
        max_context: 8192,
        reorder: 0,
        cache_dir: None,
        out: None,
    };
    let num = |v: Option<String>, name: &str| -> Result<u64, String> {
        v.ok_or(format!("{name} needs a value"))?
            .parse::<u64>()
            .map_err(|e| format!("{name}: {e}"))
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--prompt" => a.prompt = num(it.next(), "--prompt")? as usize,
            "--gen" => a.generate = num(it.next(), "--gen")? as usize,
            "--chunk" => a.chunk = num(it.next(), "--chunk")? as usize,
            "--seed" => a.seed = num(it.next(), "--seed")?,
            "--max-context" => a.max_context = num(it.next(), "--max-context")? as u32,
            "--reorder-bench" => a.reorder = num(it.next(), "--reorder-bench")? as usize,
            "--ids" => {
                let v = it.next().ok_or("--ids needs a value")?;
                let ids: Result<Vec<u32>, _> = v.split(',').map(|s| s.trim().parse()).collect();
                a.ids = Some(ids.map_err(|e| format!("--ids: {e}"))?);
            }
            "--sampled" => a.sampled = true,
            "--mtp" => a.mtp = true,
            "--fast" => a.fast = true,
            "--compare-ref" => a.compare = true,
            "--measured" => a.measured = true,
            "--cache-dir" => a.cache_dir = Some(PathBuf::from(it.next().ok_or("--cache-dir")?)),
            "--out" => a.out = Some(PathBuf::from(it.next().ok_or("--out")?)),
            other => return Err(format!("unknown option {other}")),
        }
    }
    if !(1..=128).contains(&a.chunk) {
        return Err("--chunk must be in 1..=128".into());
    }
    Ok(a)
}

fn tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % vocab as u64) as u32
        })
        .collect()
}

fn chain(start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: 1,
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

fn max_scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

/// Reorders `n` synthetic experts of the real shape on all cores.
fn reorder_bench(n: usize) -> Value {
    let shape = moe_vk::kernelgen::ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let bytes = 768 * 4096 / 2;
    let mut s = 7u32;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 13) as u8
    };
    let w1: Vec<u8> = (0..bytes).map(|_| next()).collect();
    let w2: Vec<u8> = (0..bytes).map(|_| next()).collect();
    let sc: Vec<u8> = (0..bytes / 16).map(|_| 110 + next() % 20).collect();
    let words = shape.record_words() as usize;
    let mut out = vec![0u32; n * words];
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let per = n.div_ceil(threads).max(1);
    let t = Instant::now();
    std::thread::scope(|scope| {
        for chunk in out.chunks_mut(per * words) {
            let (w1, w2, sc) = (&w1, &w2, &sc);
            scope.spawn(move || {
                for rec in chunk.chunks_mut(words) {
                    let _ = moe_twin::expert::record_from_shipped(shape, w1, sc, w2, sc, rec);
                }
            });
        }
    });
    let all = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut one = vec![0u32; words];
    let _ = moe_twin::expert::record_from_shipped(shape, &w1, &sc, &w2, &sc, &mut one);
    let single = t.elapsed().as_secs_f64();
    json!({
        "experts": n,
        "threads": threads,
        "ms_per_expert_all_threads": all * 1e3 / n as f64,
        "ms_one_expert_one_thread": single * 1e3,
    })
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let mut report = json!({ "tool": "moe-vk vk_generate" });
    if args.reorder > 0 {
        report["reorder"] = reorder_bench(args.reorder);
    }
    let device = DeviceConfig {
        pipeline_cache_file: args.cache_dir.as_ref().map(|d| d.join("pipelines.bin")),
        ..DeviceConfig::default()
    };
    let gpu = match Gpu::new(device.clone()) {
        Ok(g) => g,
        Err(e) => {
            report["error"] = json!(format!("no usable device: {e}"));
            println!("{report:#}");
            return ExitCode::from(2);
        }
    };
    let mut kernels = Kernels::new(args.cache_dir.clone());
    if !kernels.compiler.glslc_available() && args.cache_dir.is_none() {
        report["error"] = json!("no `glslc` and no kernel cache");
        println!("{report:#}");
        return ExitCode::from(2);
    }
    match run(&args, gpu, &mut kernels, device, &mut report) {
        Ok(ok) => {
            emit(&report, &args.out);
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            report["error"] = json!(e);
            emit(&report, &args.out);
            ExitCode::from(1)
        }
    }
}

fn emit(report: &Value, out: &Option<PathBuf>) {
    let text = format!("{report:#}");
    match out {
        Some(p) => {
            if let Err(e) = std::fs::write(p, &text) {
                eprintln!("cannot write the report: {e}");
            }
        }
        None => println!("{text}"),
    }
}

fn run(
    args: &Args,
    mut gpu: Gpu,
    kernels: &mut Kernels,
    device: DeviceConfig,
    report: &mut Value,
) -> Result<bool, String> {
    report["device"] = gpu.caps().to_json();
    let load = LoadOptions {
        precision: if args.fast {
            Precision::fast()
        } else {
            Precision::exact()
        },
        ..LoadOptions::default()
    };
    let t = Instant::now();
    let model = moe_vk::model::DeviceModel::load(&mut gpu, kernels, &args.dir, &load)
        .map_err(|e| format!("load: {e}"))?;
    let k2 = std::mem::replace(kernels, Kernels::new(args.cache_dir.clone()));
    let opts = VkOptions {
        load,
        device,
        cache_dir: args.cache_dir.clone(),
        max_context: args.max_context,
        max_pass_rows: args.chunk.max(8) as u32,
        mode: if args.measured {
            RunMode::Measured
        } else {
            RunMode::Batched
        },
        ..VkOptions::default()
    };
    let mut vk = VkBackend::with_model(gpu, k2, model, opts).map_err(|e| e.to_string())?;
    let r = &vk.model().report;
    report["load"] = json!({
        "tier": vk.model().precision.name,
        "seconds": t.elapsed().as_secs_f64(),
        "expert_reorder_seconds": r.expert_reorder_seconds,
        "experts": r.experts,
        "ms_per_expert": if r.experts > 0 { r.expert_reorder_seconds * 1e3 / r.experts as f64 } else { 0.0 },
        "upload_seconds": r.upload_seconds,
        "dense_bytes": r.dense_bytes,
        "expert_bytes": r.expert_bytes,
        "embedding_bytes": r.embedding_bytes,
        "arena_buffers": r.arena_buffers,
    });
    let mut tables = serde_json::Map::new();
    for stage in [1u32, 8] {
        let table = vk.dispatch_table(stage).map_err(|e| e.to_string())?;
        let total: usize = table.iter().map(|(_, n)| n).sum();
        tables.insert(
            format!("stage{stage}"),
            json!({ "recorded": total, "steps": table.iter().map(|(l, n)| json!([l, n])).collect::<Vec<_>>() }),
        );
    }
    report["dispatch_tables"] = Value::Object(tables);

    let desc = vk.desc().clone();
    let prompt = args
        .ids
        .clone()
        .unwrap_or_else(|| tokens(args.seed, args.prompt.max(1), desc.vocab));
    let mtp = args.mtp && desc.mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    let mut reference = if args.compare {
        // The reference always reads the tier `exact`.
        let m = moe_ref::RefModel::load(&args.dir, moe_ref::WeightMode::Fp8)
            .map_err(|e| format!("reference: {e}"))?;
        let mut r = moe_ref::RefBackend::new(m);
        r.open(1).map_err(|e| e.to_string())?;
        Some(r)
    } else {
        None
    };
    vk.open(1).map_err(|e| e.to_string())?;
    // Prompt.
    let t = Instant::now();
    let mut prompt_passes = Vec::new();
    let mut ok = true;
    let mut worst = 0f64;
    for (i, part) in prompt.chunks(args.chunk).enumerate() {
        let last = (i + 1) * args.chunk >= prompt.len();
        let rows = chain(i * args.chunk, part, last);
        let out = vk.forward(&rows, &options).map_err(|e| e.to_string())?;
        prompt_passes.push(vk.last.to_json());
        if let Some(r) = &mut reference {
            let ro = r.forward(&rows, &options).map_err(|e| e.to_string())?;
            if last {
                let n = part.len() - 1;
                worst = worst.max(max_scaled(
                    out.logits(n).unwrap_or_default(),
                    ro.logits(n).unwrap_or_default(),
                ));
            }
            r.commit(&(0..part.len() as u32).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .map_err(|e| e.to_string())?;
    }
    let prompt_s = t.elapsed().as_secs_f64();
    // Generation: one row per pass, token drawn on the device.
    let mut generated = Vec::new();
    let mut step_s = Vec::new();
    let mut steps = Vec::new();
    let mut same = 0usize;
    let mut token = *prompt.last().unwrap_or(&0);
    let params = moe_sample::SamplerParams::default();
    for g in 0..args.generate {
        let position = (prompt.len() + g) as u64;
        let rows = [RowRequest {
            row: Row {
                conversation: 1,
                position,
                parent: None,
            },
            token,
            logits: reference.is_some(),
        }];
        let spec = SampleSpec {
            temperature: if args.sampled {
                params.temperature
            } else {
                0.0
            },
            top_k: 0,
            top_p: 1.0,
            min_p: if args.sampled { params.min_p } else { 0.0 },
            seed: args.seed,
            position: position + 1,
        };
        let t = Instant::now();
        let (out, drawn) = vk
            .forward_draw(&rows, &options, &[Some(spec)])
            .map_err(|e| e.to_string())?;
        step_s.push(t.elapsed().as_secs_f64());
        steps.push(vk.last.to_json());
        let next = drawn[0]
            .and_then(|c| c.token)
            .ok_or("the device handed the draw back")?;
        if let Some(r) = &mut reference {
            let ro = r.forward(&rows, &options).map_err(|e| e.to_string())?;
            let l = ro.logits(0).unwrap_or_default();
            worst = worst.max(max_scaled(out.logits(0).unwrap_or_default(), l));
            let sp = if args.sampled {
                params.clone()
            } else {
                moe_sample::SamplerParams::greedy()
            };
            let theirs = moe_sample::sample(l, &sp, args.seed, position + 1)
                .map_err(|e| e.to_string())?
                .token;
            same += usize::from(theirs == next);
            r.commit(&[0]).map_err(|e| e.to_string())?;
        }
        vk.commit(&[0]).map_err(|e| e.to_string())?;
        generated.push(next);
        token = next;
    }
    let mut draft = Value::Null;
    if mtp {
        let t = Instant::now();
        let d = vk.mtp_draft(1, token, 3).map_err(|e| e.to_string())?;
        draft = json!({
            "tokens": d.tokens,
            "seconds": t.elapsed().as_secs_f64(),
            "counters": vk.last.to_json(),
        });
    }
    report["run"] = json!({
        "prompt_tokens": prompt.len(),
        "prompt_seconds": prompt_s,
        "prompt_passes": prompt_passes,
        "generated": generated,
        "step_seconds_median": median(step_s.clone()),
        "step_seconds": step_s,
        "steps": steps,
        "mtp_draft": draft,
    });
    if reference.is_some() {
        let agree = same == args.generate;
        ok &= worst < 2e-4 && agree;
        report["reference"] = json!({
            "max_logit_deviation_over_rms": worst,
            "drawn_tokens_equal": same,
            "of": args.generate,
        });
    }
    Ok(ok)
}
