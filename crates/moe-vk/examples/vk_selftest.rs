//! One command for the target device: capabilities, self test of every
//! kernel against the scalar CPU reference, short measurements per kernel and
//! row stage (weight gigabytes per second) under the 0.3 s rule, and an
//! optional functional tuning run. The report is JSON without host names,
//! paths or addresses.
//!
//! ```text
//! cargo run --release -p moe-vk --example vk_selftest -- --out report.json
//! cargo run --release -p moe-vk --example vk_selftest -- \
//!     --full --dense-rows 9216 --copies 16 --experts 512 --rounds 9 --tune
//! ```
//!
//! Options: `--full` (self test also in the real expert shape), `--no-measure`,
//! `--no-trunk` (skip the measurement of the dense trunk in the Nano shape),
//! `--no-attention` (skip the indexer and head measurement), `--contexts A,B,..`
//! (context lengths of the indexer measurement), `--head-dim N` (width of the
//! synthetic output matrix, 3072 for the real size),
//! `--dense-rows N`, `--copies N`, `--experts N`, `--rounds N`, `--zero-share F`
//! (extra expert measurement with that share of zero intermediate values),
//! `--tune` (grid search for the dense FP8 kernel and the expert block),
//! `--tune-store FILE`,
//! `--cache-dir DIR` (SPIR-V and pipeline cache), `--out FILE`, `--budget SECONDS`.
//!
//! Exit code: 0 all checks passed, 1 a check failed or a safety stop, 2 no
//! usable device or no shader compiler.

use moe_vk::kernelgen::WeightFormat;
use moe_vk::selftest::{
    NANO_EXPERTS, calibrate, measure_dense, measure_experts, measure_probes, self_test,
};
use moe_vk::tune::{
    DenseTune, ExpertTune, TuneStore, dense_form, dense_grid, expert_form, expert_grid, power_mode,
    tune_dense, tune_experts,
};
use moe_vk::{DeviceConfig, Gpu, Kernels};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::ExitCode;

struct Args {
    full: bool,
    measure: bool,
    trunk: bool,
    attention: bool,
    contexts: Vec<u32>,
    head_dim: u32,
    tune: bool,
    dense_rows: u32,
    copies: u32,
    experts: u32,
    rounds: usize,
    zero_share: Option<f64>,
    budget: f64,
    cache_dir: Option<PathBuf>,
    tune_store: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        full: false,
        measure: true,
        trunk: true,
        attention: true,
        contexts: vec![2048, 18_000, 100_000, 262_144],
        head_dim: 256,
        tune: false,
        dense_rows: 1024,
        copies: 4,
        experts: 24,
        rounds: 5,
        zero_share: None,
        budget: 0.3,
        cache_dir: None,
        tune_store: None,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse()
                .map_err(|_| format!("{name}: `{v}` is not a number"))
        }
        match arg.as_str() {
            "--full" => a.full = true,
            "--no-measure" => a.measure = false,
            "--no-trunk" => a.trunk = false,
            "--no-attention" => a.attention = false,
            "--contexts" => {
                a.contexts = value(&arg)?
                    .split(',')
                    .map(|v| {
                        v.parse()
                            .map_err(|_| format!("{arg}: `{v}` is not a number"))
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--head-dim" => a.head_dim = num(&arg, value(&arg)?)?,
            "--tune" => a.tune = true,
            "--dense-rows" => a.dense_rows = num(&arg, value(&arg)?)?,
            "--copies" => a.copies = num(&arg, value(&arg)?)?,
            "--experts" => a.experts = num(&arg, value(&arg)?)?,
            "--rounds" => a.rounds = num(&arg, value(&arg)?)?,
            "--zero-share" => a.zero_share = Some(num(&arg, value(&arg)?)?),
            "--budget" => a.budget = num(&arg, value(&arg)?)?,
            "--cache-dir" => a.cache_dir = Some(value(&arg)?.into()),
            "--tune-store" => a.tune_store = Some(value(&arg)?.into()),
            "--out" => a.out = Some(value(&arg)?.into()),
            other => return Err(format!("unknown option `{other}`")),
        }
    }
    if a.experts < NANO_EXPERTS.top_k || a.dense_rows == 0 || a.copies == 0 {
        return Err("need --experts >= 10, --dense-rows >= 1, --copies >= 1".into());
    }
    if !(0.01..=0.5).contains(&a.budget) {
        return Err("--budget must be between 0.01 and 0.5 seconds".into());
    }
    Ok(a)
}

fn emit(report: &Value, out: &Option<PathBuf>) {
    let text = serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into());
    match out {
        Some(path) => {
            if let Err(e) = std::fs::write(path, &text) {
                eprintln!("cannot write the report: {e}");
                println!("{text}");
            }
        }
        None => println!("{text}"),
    }
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_selftest: {e}");
            return ExitCode::from(2);
        }
    };
    let mut report = json!({ "tool": "moe-vk vk_selftest", "budget_s": args.budget });
    let cfg = DeviceConfig {
        budget_s: args.budget,
        abort_s: 1.0,
        // The driver's pipeline cache lives next to the SPIR-V cache.
        pipeline_cache_file: args.cache_dir.as_ref().map(|d| d.join("pipelines.bin")),
        ..DeviceConfig::default()
    };
    let mut gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            report["error"] = json!(e.to_string());
            if let Ok(list) = moe_vk::device::probe() {
                report["devices"] = list.iter().map(|c| c.to_json()).collect();
            }
            emit(&report, &args.out);
            eprintln!("vk_selftest: {e}");
            return ExitCode::from(2);
        }
    };
    report["capabilities"] = gpu.caps().to_json();
    report["power_mode"] = json!(power_mode());
    report["host_memory"] = json!(moe_vk::device::host_memory_state());
    let mut kernels = Kernels::new(args.cache_dir.clone());
    if !kernels.compiler.glslc_available() && args.cache_dir.is_none() {
        report["error"] = json!("no `glslc` and no --cache-dir with translated kernels");
        emit(&report, &args.out);
        eprintln!("vk_selftest: install shaderc (glslc) or pass --cache-dir");
        return ExitCode::from(2);
    }

    // 1. Self test: nothing is measured before every kernel is right.
    let mut checks = self_test(&mut gpu, &mut kernels, args.full);
    // Deterministic functions and the dense trunk (GDP mixer, feed-forward).
    checks.extend(moe_vk::trunk_selftest::self_test(
        &mut gpu,
        &mut kernels,
        args.full,
    ));
    // Sparse attention with indexer and store, output head, keyed noise.
    checks.extend(moe_vk::attn_selftest::self_test(
        &mut gpu,
        &mut kernels,
        args.full,
    ));
    let failed = checks.iter().filter(|c| !c.ok).count();
    for c in &checks {
        eprintln!(
            "{} {:<28} {:>6} values, {:>6} bit-equal to CPU, worst {:.2e} of tolerance {}",
            if c.ok { "ok  " } else { "FAIL" },
            c.name,
            c.values,
            c.bit_equal_cpu,
            c.worst,
            c.note
        );
    }
    report["selftest"] = json!({
        "passed": checks.len() - failed,
        "failed": failed,
        "checks": checks.iter().map(|c| c.to_json()).collect::<Vec<_>>(),
    });
    let mut code = if failed == 0 { 0 } else { 1 };

    // 2. Short measurements, planned from a calibration at a small size.
    if args.measure && failed == 0 {
        let mut rows = Vec::new();
        let result = (|| -> moe_vk::Result<()> {
            let cost = calibrate(&mut gpu, &mut kernels)?;
            report["calibration"] = json!({
                "planning_bytes_per_s": cost.weight_bytes_per_s,
                "seconds_per_dispatch": cost.seconds_per_dispatch,
            });
            // Counter-probes first: pure reading and the price of a dispatch.
            rows.extend(measure_probes(
                &mut gpu,
                &mut kernels,
                u64::from(args.dense_rows) * 3168,
                args.rounds,
                &cost,
            )?);
            for format in [WeightFormat::FP8, WeightFormat::int(4)] {
                rows.extend(measure_dense(
                    &mut gpu,
                    &mut kernels,
                    format,
                    args.dense_rows,
                    3072,
                    args.copies,
                    args.rounds,
                    &cost,
                )?);
            }
            // The expert kernels do twice the arithmetic per byte: plan with half the rate.
            let ecost = moe_vk::CostModel {
                weight_bytes_per_s: cost.weight_bytes_per_s * 0.5,
                ..cost
            };
            rows.extend(measure_experts(
                &mut gpu,
                &mut kernels,
                NANO_EXPERTS,
                args.experts,
                args.rounds,
                None,
                &ecost,
            )?);
            if let Some(z) = args.zero_share {
                rows.extend(measure_experts(
                    &mut gpu,
                    &mut kernels,
                    NANO_EXPERTS,
                    args.experts,
                    args.rounds,
                    Some(z),
                    &ecost,
                )?);
            }
            // The dense trunk in the shape of Mistral 5 Nano: a GDP mixer
            // alone, and a GDP mixer followed by a dense feed-forward.
            if args.trunk {
                for pattern in ["M", "M-"] {
                    rows.extend(moe_vk::trunk_selftest::measure_trunk(
                        &mut gpu,
                        &mut kernels,
                        &moe_vk::trunk_selftest::SynthTrunk::nano(pattern),
                        "nano",
                        args.rounds,
                        &cost,
                    )?);
                }
            }
            Ok(())
        })();
        for m in &rows {
            eprintln!(
                "{:<36} R={} {:>8.2} GB/s  {:>9.3} ms  {} subm, {} disp, longest {:.4} s {}",
                m.kernel,
                m.stage,
                m.gb_per_s,
                m.median_s * 1e3,
                m.submissions,
                m.dispatches,
                m.longest_submission_s,
                m.note
            );
        }
        report["measurements"] = rows.iter().map(|m| m.to_json()).collect();
        if let Err(e) = result {
            report["measurement_error"] = json!(e.to_string());
            eprintln!("vk_selftest: measurement stopped: {e}");
            code = 1;
        }
        // Indexer at long contexts (bytes of keys per token and layer,
        // dispatches) and the output head at the real vocabulary size.
        if args.attention && code == 0 {
            let cost = moe_vk::CostModel::default();
            let attention = moe_vk::attn_selftest::measure_indexer(
                &mut gpu,
                &mut kernels,
                &cost,
                &args.contexts,
                args.rounds as u32,
            )
            .and_then(|mut rows| {
                rows.extend(moe_vk::attn_selftest::measure_head(
                    &mut gpu,
                    &mut kernels,
                    &cost,
                    args.head_dim,
                    8,
                    args.rounds as u32,
                )?);
                Ok(rows)
            });
            match attention {
                Ok(rows) => {
                    for r in &rows {
                        eprintln!("{r}");
                    }
                    report["attention_and_head"] = json!(rows);
                }
                Err(e) => {
                    report["attention_error"] = json!(e.to_string());
                    eprintln!("vk_selftest: attention measurement stopped: {e}");
                    code = 1;
                }
            }
        }
    }

    // 3. Optional tuning run: correctness first, then alternating measurements.
    if args.tune && code == 0 {
        let form = dense_form(WeightFormat::FP8, 3072, 4);
        let key = TuneStore::key(gpu.caps(), &power_mode(), &form);
        let cfg = DenseTune {
            format: WeightFormat::FP8,
            rows: args.dense_rows,
            cols: 3072,
            stage: 4,
            copies: args.copies,
            rounds: args.rounds,
            grid: dense_grid(),
            cost: calibrate(&mut gpu, &mut kernels).unwrap_or_default(),
        };
        match tune_dense(&mut gpu, &mut kernels, &cfg) {
            Ok(outcome) => {
                let best = outcome.best.map(|i| (cfg.grid[i], &outcome.trials[i]));
                report["tuning"] = json!({
                    "form": form,
                    "best": best.map(|(_, t)| t.label.clone()),
                    "trials": outcome.trials.iter().map(|t| json!({
                        "plan": t.label, "correct": t.correct, "note": t.note,
                        "median_s": t.median_s, "gb_per_s": t.bytes_per_s / 1e9,
                        "longest_submission_s": t.longest_submission_s,
                    })).collect::<Vec<_>>(),
                });
                if let (Some(path), Some((plan, t))) = (&args.tune_store, best) {
                    let stored = TuneStore::load(path).and_then(|mut s| {
                        s.put_row_plan(&key, plan, t.bytes_per_s);
                        s.save()
                    });
                    if let Err(e) = stored {
                        report["tuning"]["store_error"] = json!(e.to_string());
                    }
                }
            }
            Err(e) => {
                report["tuning"] = json!({ "error": e.to_string() });
                code = 1;
            }
        }
    }

    if args.tune && code == 0 {
        let form = expert_form(NANO_EXPERTS, 1, true);
        let key = TuneStore::key(gpu.caps(), &power_mode(), &form);
        let cfg = ExpertTune {
            shape: NANO_EXPERTS,
            experts: args.experts,
            stage: 1,
            skip_zero: true,
            rounds: args.rounds,
            grid: expert_grid(),
            cost: calibrate(&mut gpu, &mut kernels)
                .map(|c| moe_vk::CostModel {
                    weight_bytes_per_s: c.weight_bytes_per_s * 0.5,
                    ..c
                })
                .unwrap_or_default(),
        };
        match tune_experts(&mut gpu, &mut kernels, &cfg) {
            Ok(outcome) => {
                let best = outcome.best.map(|i| (cfg.grid[i], &outcome.trials[i]));
                report["tuning_experts"] = json!({
                    "form": form,
                    "best": best.map(|(_, t)| t.label.clone()),
                    "trials": outcome.trials.iter().map(|t| json!({
                        "plan": t.label, "correct": t.correct, "note": t.note,
                        "median_s": t.median_s, "gb_per_s": t.bytes_per_s / 1e9,
                        "longest_submission_s": t.longest_submission_s,
                    })).collect::<Vec<_>>(),
                });
                if let (Some(path), Some((plan, t))) = (&args.tune_store, best) {
                    let stored = TuneStore::load(path).and_then(|mut s| {
                        s.put(&key, plan.to_json(), t.bytes_per_s);
                        s.save()
                    });
                    if let Err(e) = stored {
                        report["tuning_experts"]["store_error"] = json!(e.to_string());
                    }
                }
            }
            Err(e) => {
                report["tuning_experts"] = json!({ "error": e.to_string() });
                code = 1;
            }
        }
    }

    report["prefill"] = moe_vk::prefill::bench::selftest(&mut gpu, &mut kernels, args.measure);
    if let Err(e) = gpu.save_pipeline_cache() {
        report["pipeline_cache_error"] = json!(e.to_string());
    }
    let (weights_type, fallback_type, io_type) = gpu.memory_types_used();
    report["memory"] = json!({
        "type_weights": weights_type,
        "type_fallback": fallback_type,
        "type_host_io": io_type,
        "buffers_on_fallback_type": gpu.fallback_allocations(),
    });
    report["counters"] = gpu.counters.to_json();
    report["kernels_built"] = json!(kernels.len());
    report["compile"] = json!({
        "compiled": kernels.compiler.stats.compiled,
        "disk_hits": kernels.compiler.stats.disk_hits,
        "memory_hits": kernels.compiler.stats.memory_hits,
    });
    emit(&report, &args.out);
    ExitCode::from(code)
}
