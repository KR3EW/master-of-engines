//! The attention of a prefill chunk, stage by stage, in the shape of
//! Mistral 5 Nano (one attention layer, a query batch of 256 rows at the end
//! of the context): indexer scores untiled and in tiles, the exact selection
//! (the prefill kernel and the variant with subgroup scans, checked equal),
//! the attention over the selected records and the combination.
//!
//! ```text
//! vk_prefillsuche4 [--contexts 8192,18432] [--rows 256] [--tiles 4,8,16]
//!     [--rounds 3] [--quick] [--out FILE] [--fill-cache]
//! ```
//!
//! `--quick` uses a context of 4,096 and 64 rows. Kernels come from the
//! kernel cache (`MOE_VK_CACHE_DIR`) when no shader compiler is available.
//! Exit status 0 when every check held, 1 when a check failed or the device
//! failed, 2 on bad arguments.

use std::process::ExitCode;

use moe_twin::attn::AttnShape;
use moe_vk::prefill::attn::{PfAttnKernel, PfAttnKey};
use moe_vk::pvariant::attn::{attention_stages, chunk_kloop_glsl, select_variant_glsl};
use moe_vk::{DeviceConfig, Gpu, Kernels};
use serde_json::{Value, json};

struct Args {
    contexts: Vec<u32>,
    rows: u32,
    tiles: Vec<u32>,
    rounds: usize,
    out: Option<String>,
    fill_cache: bool,
}

fn list(v: &str) -> Result<Vec<u32>, String> {
    v.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().map_err(|e| format!("{s}: {e}")))
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        contexts: vec![8192, 18432],
        rows: 256,
        tiles: vec![4, 8, 16],
        rounds: 3,
        out: None,
        fill_cache: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--contexts" => a.contexts = list(&val()?)?,
            "--rows" => a.rows = val()?.parse().map_err(|e| format!("--rows: {e}"))?,
            "--tiles" => a.tiles = list(&val()?)?,
            "--rounds" => a.rounds = val()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--out" => a.out = Some(val()?),
            "--quick" => {
                a.contexts = vec![4096];
                a.rows = 64;
                a.rounds = 1;
            }
            "--fill-cache" => a.fill_cache = true,
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(a)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_prefillsuche4: {e}");
            return ExitCode::from(2);
        }
    };
    let shape = AttnShape::NANO;
    let cache = std::env::var_os("MOE_VK_CACHE_DIR").map(std::path::PathBuf::from);
    let mut kernels = Kernels::new(cache);
    if args.fill_cache {
        // Every kernel of the runs: also the quick context.
        let mut n = 0;
        let mut failed = 0;
        let mut ctxs = args.contexts.clone();
        ctxs.push(4096);
        for &ctx in &ctxs {
            let mut srcs: Vec<String> = Vec::new();
            for k in [
                PfAttnKernel::Score,
                PfAttnKernel::Select,
                PfAttnKernel::Chunk,
                PfAttnKernel::Sum,
            ]
            .into_iter()
            .chain(args.tiles.iter().map(|&t| PfAttnKernel::ScoreTiled(t)))
            {
                match (PfAttnKey {
                    kernel: k,
                    shape,
                    context: ctx,
                    strict: true,
                })
                .glsl()
                {
                    Ok(g) => srcs.push(g),
                    Err(e) => eprintln!("{k:?}: {e}"),
                }
            }
            for sh in [false, true] {
                match select_variant_glsl(shape, ctx, sh) {
                    Ok(g) => srcs.push(g),
                    Err(e) => eprintln!("select variant: {e}"),
                }
            }
            match chunk_kloop_glsl(shape, ctx) {
                Ok(g) => srcs.push(g),
                Err(e) => eprintln!("attention-kloop: {e}"),
            }
            for g in srcs {
                n += 1;
                if let Err(e) = kernels.compiler.spirv(&g) {
                    failed += 1;
                    eprintln!("compile: {e}");
                }
            }
        }
        println!("{n} kernels, {failed} failed");
        return if failed == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }
    let cfg = DeviceConfig {
        budget_s: 0.1,
        abort_s: 0.3,
        fence_timeout_s: 3.0,
        ..DeviceConfig::default()
    };
    let mut gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("vk_prefillsuche4: no device: {e}");
            return ExitCode::from(2);
        }
    };
    let mut report = json!({
        "device": gpu.caps().device_name,
        "shape": format!("{shape:?}"),
        "rows": args.rows,
        "tiles": args.tiles,
        "runs": [],
    });
    let mut ok = true;
    for &ctx in &args.contexts {
        eprintln!("context {ctx}, {} rows", args.rows);
        match attention_stages(
            &mut gpu,
            &mut kernels,
            shape,
            ctx,
            args.rows,
            &args.tiles,
            args.rounds,
        ) {
            Ok(v) => {
                if v["select_scan_equal_select"] != Value::Bool(true)
                    || v["select_subhist_equal_select"] != Value::Bool(true)
                    || v["attention_kloop_equal_attention"] != Value::Bool(true)
                {
                    ok = false;
                }
                if let Some(t) = v["score_tiles_equal_untiled"].as_array()
                    && t.iter().any(|e| e["equal"] != Value::Bool(true))
                {
                    ok = false;
                }
                for st in v["stages"].as_array().into_iter().flatten() {
                    eprintln!(
                        "  {:14} {:9.3} ms  {:8.2} us/row",
                        st["stage"].as_str().unwrap_or("?"),
                        st["seconds"].as_f64().unwrap_or(0.0) * 1e3,
                        st["per_row_us"].as_f64().unwrap_or(0.0)
                    );
                }
                eprintln!(
                    "  equal: select-scan {}, select-subhist {}, attention-kloop {}, tiles {}",
                    v["select_scan_equal_select"],
                    v["select_subhist_equal_select"],
                    v["attention_kloop_equal_attention"],
                    v["score_tiles_equal_untiled"]
                );
                if let Some(a) = report["runs"].as_array_mut() {
                    a.push(v);
                }
            }
            Err(e) => {
                eprintln!("  failed: {e}");
                ok = false;
                if let Some(a) = report["runs"].as_array_mut() {
                    a.push(json!({"context": ctx, "error": e.to_string()}));
                }
            }
        }
        if let Some(path) = &args.out {
            let _ = std::fs::write(
                path,
                serde_json::to_string_pretty(&report).unwrap_or_default(),
            );
        }
    }
    let longest = report["runs"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|r| r["stages"].as_array().into_iter().flatten())
        .filter_map(|s| s["longest_submission_s"].as_f64())
        .fold(0.0, f64::max);
    report["longest_submission_s"] = json!(longest);
    if let Some(path) = &args.out {
        let _ = std::fs::write(
            path,
            serde_json::to_string_pretty(&report).unwrap_or_default(),
        );
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
