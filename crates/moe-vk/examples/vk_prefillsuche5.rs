//! The kernels of the prefill rounding class `device-f16` as the prefill path
//! runs them, on the target device: the self test of the matrix instruction
//! (same bits over repeats, places in memory and tile sizes), the dense
//! kernel on the trunk forms of Mistral 5 Nano and the grouped expert
//! kernels (route tiles of 32, 64 and 128 rows) on random routes, each with sampled outputs checked against the
//! bound of the class.
//!
//! ```text
//! vk_prefillsuche5 [--chunks 512,2048,4096,8192] [--expert-chunks 2048,4096,8192,16384]
//!     [--experts 512] [--rounds 3] [--quick] [--out FILE] [--fill-cache]
//! ```
//!
//! Kernels come from the kernel cache (`MOE_VK_CACHE_DIR`) when no shader
//! compiler is available; `--fill-cache` translates every kernel of the
//! runs into it without a device. Exit status 0 when every check held, 1
//! when a check failed or the device refused the class, 2 on bad arguments
//! or without a device with cooperative matrices.

use std::process::ExitCode;

use moe_twin::expert::ExpertShape;
use moe_vk::prefill::f16::{self as pf16, bench};
use moe_vk::{DeviceConfig, Gpu, Kernels};
use serde_json::{Value, json};

struct Args {
    chunks: Vec<u32>,
    expert_chunks: Vec<u32>,
    experts: u32,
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
        chunks: vec![512, 2048, 4096, 8192],
        expert_chunks: vec![2048, 4096, 8192, 16384],
        experts: 512,
        rounds: 3,
        out: None,
        fill_cache: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--chunks" => a.chunks = list(&val()?)?,
            "--expert-chunks" => a.expert_chunks = list(&val()?)?,
            "--experts" => a.experts = val()?.parse().map_err(|e| format!("--experts: {e}"))?,
            "--rounds" => a.rounds = val()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--out" => a.out = Some(val()?),
            "--quick" => {
                a.chunks = vec![512];
                a.expert_chunks = vec![512];
                a.experts = 64;
                a.rounds = 1;
            }
            "--fill-cache" => a.fill_cache = true,
            other => return Err(format!("unknown option {other}")),
        }
    }
    if a.chunks.is_empty() || a.chunks.iter().any(|c| *c == 0 || *c > 8192) {
        return Err("--chunks: sizes in 1..=8192".into());
    }
    Ok(a)
}

fn save(path: &Option<String>, report: &Value) {
    if let Some(p) = path {
        let _ = std::fs::write(p, serde_json::to_string_pretty(report).unwrap_or_default());
    }
}

fn ok_of(v: &Value) -> bool {
    match v {
        Value::Object(m) => {
            if m.get("ok") == Some(&Value::Bool(false)) {
                return false;
            }
            m.values().all(ok_of)
        }
        Value::Array(a) => a.iter().all(ok_of),
        _ => true,
    }
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_prefillsuche5: {e}");
            return ExitCode::from(2);
        }
    };
    let shape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR").map(std::path::PathBuf::from);
    let mut kernels = Kernels::new(cache);
    if args.fill_cache {
        let mut dense = Vec::new();
        for f in &bench::DENSE_FORMS {
            dense.push((f.format, f.cols, moe_vk::prefill::kern::PfEpilogue::Store));
            dense.push((
                f.format,
                f.cols,
                moe_vk::prefill::kern::PfEpilogue::Act {
                    clamp_bits: moe_twin::expert::EXPERT_CLAMP.to_bits(),
                },
            ));
        }
        let srcs = match pf16::sources(&dense, Some(&shape)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sources: {e}");
                return ExitCode::from(1);
            }
        };
        let mut failed = 0;
        for (id, g) in &srcs {
            if let Err(e) = pf16::spirv(&kernels, g) {
                failed += 1;
                eprintln!("{id}: {e}");
            }
        }
        // The F32 expert kernels of the prefill path for the generation
        // G-slice-128 on the T64 layout (`t64+dg2`), in the tiles the device
        // gets (64 KiB of workgroup memory).
        if let Some((u, d)) =
            moe_vk::prefill::run::kern2::fit(&shape, moe_twin::expert::EXPERT_CLAMP, 65536)
        {
            use moe_vk::pvariant::f32 as pf32;
            let kind = pf32::ProdKind::ExpertUp { shape };
            for g in [
                pf32::prod_glsl_t64(&u, &kind),
                pf32::down_glsl_ext(&d, &shape, Some(2), Some(128)),
            ] {
                match g.and_then(|g| kernels.compiler.spirv(&g)) {
                    Ok(_) => {}
                    Err(e) => {
                        failed += 1;
                        eprintln!("g128 expert kernel: {e}");
                    }
                }
            }
        }
        println!("{} kernels, {failed} failed", srcs.len());
        return if failed == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }
    let cfg = DeviceConfig {
        cooperative: true,
        budget_s: 0.1,
        abort_s: 0.3,
        fence_timeout_s: 5.0,
        ..DeviceConfig::default()
    };
    let mut gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("vk_prefillsuche5: no device with cooperative matrices: {e}");
            return ExitCode::from(2);
        }
    };
    let mut report = json!({
        "device": gpu.caps().device_name,
        "dense_kernel": pf16::DENSE.name,
        "expert_kernel": pf16::EXPERT.name,
    });
    let mut ok = true;
    eprintln!("self test of the matrix instruction");
    match pf16::determinism(&mut gpu, &mut kernels) {
        Ok(d) => {
            eprintln!("  deterministic: {}", d.deterministic);
            ok &= d.deterministic;
            report["determinism"] = d.report;
        }
        Err(e) => {
            eprintln!("  failed: {e}");
            ok = false;
            report["determinism"] = json!({"ok": false, "error": e.to_string()});
        }
    }
    save(&args.out, &report);
    let mut dense = Vec::new();
    for f in &bench::DENSE_FORMS {
        eprintln!("dense {}", f.name);
        match bench::dense(&mut gpu, &mut kernels, f, &args.chunks, args.rounds, 0.05) {
            Ok(v) => {
                for r in v.as_array().into_iter().flatten() {
                    let w = &r["weights_fp16_first"];
                    let t = |k: &str| w[k]["tflops"].as_f64().unwrap_or(0.0);
                    eprintln!(
                        "  {:>5} {:6} {:7.2} TFLOP/s  bound used {:.1} %  outside {}  | fp16 weights first: staged {:.2}, direct {:.2}, fp16 x {:.2} TFLOP/s, convert w {:.2} / x {:.2} ms, differing {} {} {}",
                        r["chunk"],
                        r["tail"].as_str().unwrap_or(""),
                        r["tflops"].as_f64().unwrap_or(0.0),
                        r["check"]["max_bound_used_percent"].as_f64().unwrap_or(0.0),
                        r["check"]["outside_bound"],
                        t("wh_staged"),
                        t("wh"),
                        t("whx"),
                        w["convert_s"].as_f64().unwrap_or(0.0) * 1e3,
                        w["convert_x_s"].as_f64().unwrap_or(0.0) * 1e3,
                        w["wh_staged"]["values_differing_from_decode_in_kernel"],
                        w["wh"]["values_differing_from_decode_in_kernel"],
                        w["whx"]["values_differing_from_decode_in_kernel"]
                    );
                }
                dense.push(v);
            }
            Err(e) => {
                eprintln!("  failed: {e}");
                ok = false;
                dense.push(json!({"form": f.name, "ok": false, "error": e.to_string()}));
            }
        }
        report["dense"] = json!(dense);
        save(&args.out, &report);
    }
    let mut ex = Vec::new();
    let pairs: Vec<(moe_vk::pvariant::f16::F16Variant, u32)> =
        [pf16::EXPERT, pf16::EXPERT64, pf16::EXPERT128]
            .iter()
            .flat_map(|v| args.expert_chunks.iter().map(move |c| (*v, *c)))
            .collect();
    for (v, c) in pairs {
        eprintln!("experts {}, chunk {c}", v.name);
        match bench::experts(
            &mut gpu,
            &mut kernels,
            &v,
            shape,
            args.experts,
            c,
            args.rounds,
            0.05,
        ) {
            Ok(r) => {
                for k in ["up", "down"] {
                    eprintln!(
                        "  {k:4} {:7.2} TFLOP/s  bound used {:.1} %  outside {}",
                        r[k]["tflops_needed"].as_f64().unwrap_or(0.0),
                        r[k]["check"]["max_bound_used_percent"]
                            .as_f64()
                            .unwrap_or(0.0),
                        r[k]["check"]["outside_bound"]
                    );
                }
                ex.push(r);
            }
            Err(e) => {
                eprintln!("  failed: {e}");
                ok = false;
                ex.push(
                    json!({"variant": v.name, "chunk": c, "ok": false, "error": e.to_string()}),
                );
            }
        }
        report["experts"] = json!(ex);
        save(&args.out, &report);
    }
    ok &= ok_of(&report);
    report["ok"] = json!(ok);
    save(&args.out, &report);
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
