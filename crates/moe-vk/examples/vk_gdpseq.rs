//! GDP recurrence of the prefill path on the target device: every plan of
//! the sequential GDP state kernel, first checked bit for bit against the
//! per-head kernel (which is checked against the scalar twin), then timed
//! for chunks up to 4,096 rows in the real shape, in turns with the per-head
//! kernel; and the convolution over the rows. Needs no model file.
//!
//! ```text
//! vk_gdpseq --out gdpseq.json --isa-dir isa      # the whole run
//! vk_gdpseq --fill-cache                         # translate every kernel into MOE_VK_CACHE_DIR
//! vk_gdpseq --quick --out quick.json             # short function test
//! ```
//!
//! Options: `--out FILE` (JSON report, rewritten after every result),
//! `--limit-min M` (no new measurement after M minutes; default 20),
//! `--chunks 512,2048,4096` (chunks reported; the series runs through every
//! power of two from 64 up to the largest), `--rounds N` (default 3),
//! `--only NAME,..` (plans by name; the per-head kernel always runs),
//! `--isa-dir DIR` (driver statistics and internal representations of every
//! kernel), `--device N`, `--quick` (chunks up to 256, one round),
//! `--min-bandwidth G` (quiet check: ends before the first kernel if the
//! read bandwidth measured at the start is below G GB/s), `--parts gdp,conv`
//! (the GDP state kernels, the convolution kernels), `--fill-cache`,
//! `--dump-glsl DIR`.
//!
//! Safety rules (fixed; they can be tightened, not loosened): a submission
//! above 0.3 s ends the variant at once (the device stops it), and a second
//! such stop ends the run; every series starts at 64 rows per submission
//! and at a chunk of 64 rows, and a size only doubles if twice the last
//! submission of the series stays below 0.1 s; all buffers together stay
//! below 8 GiB and every buffer below 4 GiB; every buffer range a dispatch
//! touches is computed on the host and checked against the buffer sizes
//! before it runs; no new measurement starts after the time limit.
//!
//! Exit code: 0 done (also when plans failed their check: that is a
//! result), 1 a safety stop or a lost device or a device that is not quiet,
//! 2 no device or no kernels.

use moe_vk::mathfn::same_bits;
use moe_vk::prefill::gdpconv::{self, ConvCase, ConvKernel, ConvParKey, ConvParPlan};
use moe_vk::prefill::gdpfuse::{ConvFuseKey, FusePlan};
use moe_vk::prefill::gdpseq::{
    self, GdpKernel, GdpPackKey, GdpSeqKey, GdpSeqPlan, LayerCase, LayerRun,
};
use moe_vk::prefill::kern::PfKey;
use moe_vk::trunk_ref::GdpShape;
use moe_vk::variant::rig::{Ledger, Pipelines, submit};
use moe_vk::variant::stats::StatsDevice;
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;
const FIRST_ROWS: u32 = 64;
const MAX_SEGMENT: u32 = 1024;
const GDP_LAYERS: f64 = 32.0;

struct Args {
    out: PathBuf,
    limit_min: f64,
    chunks: Vec<u32>,
    rounds: usize,
    only: Vec<String>,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    min_bandwidth: f64,
    parts: Vec<String>,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("gdpseq.json"),
        limit_min: 20.0,
        chunks: vec![512, 2048, 4096],
        rounds: 3,
        only: Vec::new(),
        isa_dir: None,
        device: std::env::var("MOE_VK_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok()),
        quick: false,
        fill_cache: false,
        dump_glsl: None,
        min_bandwidth: 0.0,
        parts: list("gdp,conv"),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        let num = |s: String, name: &str| -> Result<f64, String> {
            s.parse::<f64>()
                .map_err(|_| format!("{name}: not a number"))
        };
        match arg.as_str() {
            "--out" => a.out = PathBuf::from(value("--out")?),
            "--limit-min" => a.limit_min = num(value("--limit-min")?, "--limit-min")?,
            "--chunks" => {
                a.chunks = list(&value("--chunks")?)
                    .iter()
                    .map(|x| {
                        x.parse::<u32>()
                            .map_err(|_| "--chunks: not a number".to_string())
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--rounds" => a.rounds = num(value("--rounds")?, "--rounds")?.max(1.0) as usize,
            "--only" => a.only = list(&value("--only")?),
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--fill-cache" => a.fill_cache = true,
            "--parts" => a.parts = list(&value("--parts")?),
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--min-bandwidth" => {
                a.min_bandwidth = num(value("--min-bandwidth")?, "--min-bandwidth")?
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    if a.quick {
        a.chunks = vec![128, 256];
        a.rounds = 1;
    }
    if a.chunks.is_empty() || a.chunks.iter().any(|&c| c == 0 || c > 8192) {
        return Err("--chunks: 1 to 8192 rows".into());
    }
    Ok(a)
}

/// Every kernel the run may use, with its id and source.
fn all_sources(shape: GdpShape) -> Vec<(String, String)> {
    let mut keys = vec![
        PfKey::GdpState {
            heads: shape.heads,
            key_dim: shape.key_dim,
            value_dim: shape.value_dim,
            steps: shape.steps,
            eps_bits: 1e-5f32.to_bits(),
            zreg: true,
            split: false,
        },
        PfKey::GdpPrep {
            heads: shape.heads,
            key_dim: shape.key_dim,
            value_dim: shape.value_dim,
            steps: shape.steps,
        },
        PfKey::GdpPost {
            heads: shape.heads,
            value_dim: shape.value_dim,
            eps_bits: 1e-5f32.to_bits(),
        },
        PfKey::Conv {
            channels: shape.channels(),
            taps: shape.taps,
        },
    ];
    for lanes in [1, 2, 4] {
        for scalars in [false, true] {
            keys.push(PfKey::GdpPack(GdpPackKey {
                shape,
                lanes,
                scalars,
            }));
        }
    }
    // Every candidate and what it becomes without quad operations.
    let mut plans = GdpSeqPlan::candidates();
    plans.push(GdpSeqPlan::DEFAULT);
    for p in plans.clone() {
        let mut q = p;
        q.group_rows = (q.group_rows * q.lanes).min(64);
        q.lanes = 1;
        plans.push(q);
    }
    plans.extend(prepacked_plans(&plans));
    for plan in plans {
        if plan.check(&shape).is_ok() {
            keys.push(PfKey::GdpSeq(GdpSeqKey { shape, plan }));
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    for k in keys {
        if let Ok(glsl) = k.glsl()
            && !out.iter().any(|(id, _)| *id == k.id())
        {
            out.push((k.id(), glsl));
        }
    }
    for plan in ConvParPlan::candidates() {
        for edge in [true, false] {
            let k = ConvParKey {
                channels: shape.channels(),
                taps: shape.taps,
                plan,
                edge,
            };
            if let Ok(glsl) = k.glsl()
                && !out.iter().any(|(id, _)| *id == k.id())
            {
                out.push((k.id(), glsl));
            }
        }
    }
    for plan in FusePlan::candidates() {
        for lanes in [4, 1] {
            let k = ConvFuseKey {
                shape,
                plan: FusePlan { lanes, ..plan },
            };
            if let Ok(glsl) = k.glsl() {
                out.push((k.id(), glsl));
            }
        }
    }
    let bw = moe_vk::variant::search::bandwidth_kernel();
    out.push((bw.id, bw.glsl));
    out
}

/// The plans of `plans` (packed, unrolled, four lanes) that expect keys
/// and query packed by the fused convolution.
fn prepacked_plans(plans: &[GdpSeqPlan]) -> Vec<GdpSeqPlan> {
    let mut v: Vec<GdpSeqPlan> = Vec::new();
    for p in plans {
        if p.packed && p.unroll && p.lanes == 4 && !p.prepacked {
            let q = GdpSeqPlan {
                prepacked: true,
                ..*p
            };
            if !v.contains(&q) {
                v.push(q);
            }
        }
    }
    v
}

fn fill_cache(a: &Args) -> ExitCode {
    let Some(dir) = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty()) else {
        eprintln!("vk_gdpseq --fill-cache: set MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    };
    let mut kernels = Kernels::new(Some(PathBuf::from(dir)));
    let mut n = 0;
    for (id, glsl) in all_sources(GdpShape::NANO) {
        if let Err(e) = kernels.compiler.spirv(&glsl) {
            eprintln!("vk_gdpseq: {id}: {e}");
            return ExitCode::from(2);
        }
        n += 1;
    }
    let _ = a;
    println!(
        "{n} kernels in the cache ({} translated, {} already there)",
        kernels.compiler.stats.compiled, kernels.compiler.stats.disk_hits
    );
    ExitCode::SUCCESS
}

fn write_isa(dir: &PathBuf, id: &str, glsl: &str, reps: &[(String, String)]) {
    let _ = std::fs::create_dir_all(dir);
    let file = id.replace('/', "_");
    for (name, text) in reps {
        let n = name.replace([' ', '/'], "_");
        let _ = std::fs::write(dir.join(format!("{file}.{n}.txt")), text);
    }
    let _ = std::fs::write(dir.join(format!("{file}.glsl")), glsl);
}

struct Run {
    args: Args,
    gpu: Gpu,
    kernels: Kernels,
    ledger: Ledger,
    stats: Option<StatsDevice>,
    started: Instant,
    report: Value,
    kernel_info: BTreeMap<String, Value>,
    aborted: Vec<Value>,
    fatal: Option<String>,
}

impl Run {
    fn out_of_time(&self) -> bool {
        self.started.elapsed().as_secs_f64() > self.args.limit_min * 60.0
    }

    fn flush(&mut self) {
        self.report["kernels"] = json!(self.kernel_info);
        self.report["safety"] = json!({
            "abort_s": ABORT_S,
            "predict_s": PREDICT_S,
            "memory_limit_bytes": self.ledger.limit,
            "memory_peak_bytes": self.ledger.peak,
            "longest_submission_s": self.gpu.counters.longest_submission_s,
            "aborted": self.aborted,
            "fatal": self.fatal,
        });
        self.report["elapsed_s"] = json!(self.started.elapsed().as_secs_f64());
        if let Ok(text) = serde_json::to_string_pretty(&self.report) {
            let _ = std::fs::write(&self.args.out, text);
        }
    }

    fn push(&mut self, section: &str, r: Value) {
        if let Some(a) = self.report[section].as_array_mut() {
            a.push(r);
        } else {
            self.report[section] = json!([r]);
        }
        self.flush();
    }

    /// Records a failure; true if the run must end.
    fn failed(&mut self, what: &str, e: &Error) -> bool {
        let msg = e.to_string();
        eprintln!("{what}: {msg}");
        let stop = msg.contains("safety stop");
        self.aborted.push(json!({ "what": what, "error": msg }));
        if msg.contains("DEVICE_LOST") || msg.to_ascii_lowercase().contains("device lost") {
            self.fatal = Some(format!("device lost in {what}"));
        }
        let stops = self
            .aborted
            .iter()
            .filter(|a| {
                a["error"]
                    .as_str()
                    .is_some_and(|e| e.contains("safety stop"))
            })
            .count();
        if stop && stops >= 2 {
            self.fatal = Some("second safety stop".into());
        }
        self.flush();
        self.fatal.is_some()
    }

    /// Driver statistics (and representations) of every kernel the run
    /// uses, once per kernel.
    fn note_kernels(&mut self) {
        let Some(stats) = &self.stats else { return };
        for (id, glsl) in all_sources(GdpShape::NANO) {
            if self.kernel_info.contains_key(&id) {
                continue;
            }
            let spirv = match self.kernels.compiler.spirv(&glsl) {
                Ok(s) => s,
                Err(e) => {
                    self.kernel_info
                        .insert(id, json!({ "error": e.to_string() }));
                    continue;
                }
            };
            match stats.report(&spirv) {
                Ok(rep) => {
                    if let Some(dir) = &self.args.isa_dir {
                        write_isa(dir, &id, &glsl, &rep.representations);
                    }
                    self.kernel_info
                        .insert(id, json!({ "stats": rep.stats_json() }));
                }
                Err(e) => {
                    self.kernel_info
                        .insert(id, json!({ "error": e.to_string() }));
                }
            }
        }
    }
}

/// Read bandwidth (GB/s): a ladder from 1 MiB, doubling, to 256 MiB.
fn bandwidth(r: &mut Run) -> moe_vk::Result<f64> {
    use moe_vk::variant::search::{BANDWIDTH_UNIT_WORDS, bandwidth_kernel, bandwidth_steps};
    let words: u64 = if r.args.quick { 16 << 20 } else { 64 << 20 };
    let k = bandwidth_kernel();
    let mut pipes = Pipelines::default();
    let p = pipes.get(&mut r.gpu, &mut r.kernels, &k)?;
    let ctl = r.ledger.create(&mut r.gpu, 64, true)?;
    let buf = r.ledger.create(&mut r.gpu, words * 4, false)?;
    let out = r.ledger.create(&mut r.gpu, 4096, false)?;
    let res = (|| {
        let mut part = (1u64 << 18).max(BANDWIDTH_UNIT_WORDS).min(words);
        let mut best = 0f64;
        loop {
            let steps = bandwidth_steps(&r.gpu, ctl, buf, out, 0, part)?;
            let mut t = f64::MAX;
            for _ in 0..3 {
                t = t.min(submit(&mut r.gpu, &[p], 1, &mut |_| steps.clone())?);
            }
            best = best.max(part as f64 * 4.0 / t / 1e9);
            if part >= words || 2.0 * t >= PREDICT_S {
                return Ok(best);
            }
            part = (part * 2).min(words);
        }
    })();
    for b in [ctl, buf, out] {
        r.ledger.destroy(&mut r.gpu, b);
    }
    res
}

fn diff(a: &[f32], b: &[f32]) -> usize {
    if a.len() != b.len() {
        return a.len().max(b.len());
    }
    a.iter()
        .zip(b)
        .filter(|(x, y)| !same_bits(**x, **y))
        .count()
}

/// The twin over all rows of `case`: read-outs, final state.
fn twin(case: &LayerCase) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let p = case.params();
    let stride = LayerCase::proj_stride(&case.shape) as usize;
    let pr = case.shape.proj_rows() as usize;
    let mut z = case.z0.clone();
    let mut out = Vec::new();
    let mut snaps = Vec::new();
    for n in 0..case.rows as usize {
        out.extend(moe_twin::trunk::gdp_state_ref(
            &case.shape,
            1e-5,
            &p,
            &case.proj[n * stride..n * stride + pr],
            &mut z,
        ));
        if case.snapshots.contains(&(n as u32)) {
            snaps.push(z.clone());
        }
    }
    (out, z, snaps)
}

fn compare(got: &LayerRun, want: &(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)) -> Value {
    let snaps: usize = got
        .snaps
        .iter()
        .zip(&want.2)
        .map(|(a, b)| diff(a, b))
        .sum::<usize>()
        + got.snaps.len().abs_diff(want.2.len());
    let out = diff(&got.out, &want.0);
    let z = diff(&got.z, &want.1);
    json!({
        "same": out + z + snaps == 0,
        "readout_diff": out, "state_diff": z, "snapshot_diff": snaps,
        "values": got.out.len() + got.z.len() + got.snaps.iter().map(Vec::len).sum::<usize>(),
    })
}

/// Bit checks: the per-head kernel against the twin, every plan against
/// the per-head kernel (in 3 submissions and in one). Returns the plans
/// that passed.
fn bit_checks(r: &mut Run, plans: &[GdpSeqPlan]) -> Vec<GdpSeqPlan> {
    let shape = GdpShape::NANO;
    let rows = if r.args.quick { 40 } else { 64 };
    let case = LayerCase::random(shape, rows, 7, &[9, rows - 24]);
    let want_twin = twin(&case);
    let head = match gdpseq::run_layer_in(
        &mut r.gpu,
        &mut r.kernels,
        &case,
        GdpKernel::Head,
        rows.div_ceil(3),
        0,
        &mut r.ledger,
    ) {
        Ok(h) => h,
        Err(e) => {
            r.failed("bits head", &e);
            return Vec::new();
        }
    };
    let c = compare(&head, &want_twin);
    let head_ok = c["same"].as_bool().unwrap_or(false);
    r.push(
        "bits",
        json!({ "kernel": "head", "against": "twin", "result": c }),
    );
    if !head_ok {
        r.fatal = Some("the per-head kernel differs from the twin".into());
        return Vec::new();
    }
    let want = (head.out.clone(), head.z.clone(), head.snaps.clone());
    let mut ok = Vec::new();
    for &p in plans {
        if r.fatal.is_some() || r.out_of_time() {
            break;
        }
        let k = GdpKernel::Seq(p);
        let mut all = true;
        // Plans that expect packed keys get the input the fused
        // convolution leaves.
        let input = if p.prepacked {
            gdpseq::prepack_case(&case, p.lanes)
        } else {
            case.clone()
        };
        for seg in [rows.div_ceil(3), rows] {
            match gdpseq::run_layer_in(&mut r.gpu, &mut r.kernels, &input, k, seg, 0, &mut r.ledger)
            {
                Ok(got) => {
                    let c = compare(&got, &want);
                    all &= c["same"].as_bool().unwrap_or(false);
                    r.push(
                        "bits",
                        json!({ "kernel": k.name(), "against": "head", "segment_rows": seg, "result": c }),
                    );
                }
                Err(e) => {
                    all = false;
                    if r.failed(&format!("bits {}", k.name()), &e) {
                        return ok;
                    }
                }
            }
        }
        if all {
            ok.push(p);
        }
    }
    ok
}

/// One series of a kernel: its submission rows and whether it may grow.
struct Series {
    kernel: Option<GdpKernel>,
    conv: Option<ConvKernel>,
    seg: u32,
    stopped: Option<String>,
}

impl Series {
    fn name(&self) -> String {
        match (self.kernel, self.conv) {
            (Some(k), _) => k.name(),
            (_, Some(c)) => c.name(),
            _ => String::new(),
        }
    }
}

fn ladder(top: u32) -> Vec<u32> {
    let mut v = Vec::new();
    let mut c = FIRST_ROWS;
    while c < top {
        v.push(c);
        c *= 2;
    }
    v.push(top);
    v
}

/// Times every series over the chunk ladder, in turns per chunk.
fn timing(r: &mut Run, series: &mut [Series]) {
    let shape = GdpShape::NANO;
    let top = r.args.chunks.iter().copied().max().unwrap_or(512);
    for chunk in ladder(top) {
        for s in series.iter_mut() {
            if r.fatal.is_some() || r.out_of_time() {
                return;
            }
            if s.stopped.is_some() {
                continue;
            }
            let seg = s.seg.min(chunk);
            let res = if let Some(k) = s.kernel {
                let case = LayerCase::random(shape, chunk, 51, &[]);
                gdpseq::run_layer_in(
                    &mut r.gpu,
                    &mut r.kernels,
                    &case,
                    k,
                    seg,
                    r.args.rounds,
                    &mut r.ledger,
                )
                .map(|l| {
                    let total: f64 = l.stage_s.iter().sum();
                    let best: f64 = l.stage_min_s.iter().sum();
                    let row_stage = l.stage_s[0].max(l.stage_s[2]);
                    (
                        json!({
                            "us_per_row_and_layer": total / f64::from(chunk) * 1e6,
                            "best_us_per_row_and_layer": best / f64::from(chunk) * 1e6,
                            "state_us_per_row": l.stage_s[1] / f64::from(chunk) * 1e6,
                            "prep_ms": l.stage_s[0] * 1e3, "state_ms": l.stage_s[1] * 1e3,
                            "post_ms": l.stage_s[2] * 1e3,
                        }),
                        l.longest_s,
                        row_stage,
                    )
                })
            } else if let Some(c) = s.conv {
                let case = ConvCase::random(shape, chunk, 61, &[]);
                gdpconv::run_conv_in(
                    &mut r.gpu,
                    &mut r.kernels,
                    &case,
                    c,
                    seg,
                    r.args.rounds,
                    &mut r.ledger,
                )
                .map(|cv| {
                    (
                        json!({
                            "us_per_row_and_layer": cv.seconds / f64::from(chunk) * 1e6,
                            "best_us_per_row_and_layer": cv.best_s / f64::from(chunk) * 1e6,
                            "ms": cv.seconds * 1e3,
                        }),
                        cv.longest_s,
                        0.0,
                    )
                })
            } else {
                continue;
            };
            match res {
                Ok((mut v, longest, row_stage)) => {
                    v["kernel"] = json!(s.name());
                    v["chunk"] = json!(chunk);
                    v["segment_rows"] = json!(seg);
                    v["longest_submission_s"] = json!(longest);
                    v["reported"] = json!(r.args.chunks.contains(&chunk));
                    eprintln!(
                        "{:24} chunk {chunk:5} seg {seg:5}: {:8.3} us/row, longest {longest:.4} s",
                        s.name(),
                        v["us_per_row_and_layer"].as_f64().unwrap_or(0.0)
                    );
                    r.push("timing", v);
                    // Growth: double the submission only if twice the
                    // longest one stays below the prediction limit; the
                    // chunk (and with it the row stages, one submission
                    // each) only if twice their time stays below it too.
                    if 2.0 * longest < PREDICT_S && seg == s.seg {
                        s.seg = (s.seg * 2).min(MAX_SEGMENT);
                    }
                    if longest >= PREDICT_S || 2.0 * row_stage >= PREDICT_S {
                        s.stopped = Some(format!("prediction above {PREDICT_S} s after {chunk}"));
                    }
                }
                Err(e) => {
                    s.stopped = Some(e.to_string());
                    if r.failed(&format!("timing {} chunk {chunk}", s.name()), &e) {
                        return;
                    }
                }
            }
        }
    }
}

/// Best bit-equal plan per reported chunk, factor to the per-head kernel,
/// convolution, and the time of all GDP parts of a chunk of 32 layers.
fn summarize(report: &Value, ok: &[String], conv_ok: &[String]) -> Value {
    let rows: Vec<&Value> = report["timing"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let mut per_chunk = serde_json::Map::new();
    let chunks: Vec<u64> = report["settings"]["chunks"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    for c in chunks {
        let at: Vec<&&Value> = rows.iter().filter(|v| v["chunk"] == json!(c)).collect();
        let us = |v: &Value| v["us_per_row_and_layer"].as_f64().unwrap_or(f64::MAX);
        let head = at.iter().find(|v| v["kernel"] == "head").map(|v| us(v));
        let conv_rows = at
            .iter()
            .find(|v| v["kernel"] == "conv-rows")
            .map(|v| us(v));
        let conv_best = at
            .iter()
            .filter(|v| {
                v["kernel"]
                    .as_str()
                    .is_some_and(|k| k.starts_with("conv-") && conv_ok.iter().any(|o| o == k))
            })
            .min_by(|a, b| us(a).total_cmp(&us(b)));
        let conv = conv_best.map(|v| us(v));
        let best = at
            .iter()
            .filter(|v| {
                v["kernel"]
                    .as_str()
                    .and_then(|k| k.strip_prefix("seq-"))
                    .is_some_and(|k| ok.iter().any(|o| o == k))
            })
            .min_by(|a, b| us(a).total_cmp(&us(b)));
        let mut e = json!({
            "head_us": head, "conv_rows_us": conv_rows,
            "conv_best": conv_best.map(|v| v["kernel"].clone()), "conv_best_us": conv,
        });
        if let Some(b) = best {
            let bu = us(b);
            e["best"] = json!(b["kernel"]);
            e["best_us"] = json!(bu);
            e["best_state_us"] = b["state_us_per_row"].clone();
            e["speedup_over_head"] = json!(head.map(|h| h / bu));
            e["gdp_parts_s_per_chunk_32_layers"] =
                json!((bu + conv.unwrap_or(0.0)) * 1e-6 * c as f64 * GDP_LAYERS);
        }
        // The chain of the fused convolution and a plan that expects packed
        // keys, against the row convolution and the best other plan.
        let best_of = |pred: &dyn Fn(&str) -> bool| {
            at.iter()
                .filter(|v| v["kernel"].as_str().is_some_and(pred))
                .min_by(|a, b| us(a).total_cmp(&us(b)))
        };
        let fused = best_of(&|k| k.starts_with("conv-fused") && conv_ok.iter().any(|o| o == k));
        let pp = best_of(&|k| {
            k.strip_prefix("seq-")
                .is_some_and(|k| k.ends_with("-pp") && ok.iter().any(|o| o == k))
        });
        let plain = best_of(&|k| {
            k.strip_prefix("seq-")
                .is_some_and(|k| !k.ends_with("-pp") && ok.iter().any(|o| o == k))
        });
        if let (Some(f), Some(p)) = (fused, pp) {
            let chain = us(f) + us(p);
            e["chain_fused"] = json!({
                "conv": f["kernel"], "conv_us": us(f), "plan": p["kernel"], "plan_us": us(p),
                "us": chain, "s_per_chunk_32_layers": chain * 1e-6 * c as f64 * GDP_LAYERS,
            });
        }
        if let (Some(cr), Some(p)) = (conv_rows, plain) {
            e["chain_plain"] = json!({
                "plan": p["kernel"], "us": cr + us(p),
                "s_per_chunk_32_layers": (cr + us(p)) * 1e-6 * c as f64 * GDP_LAYERS,
            });
        }
        per_chunk.insert(c.to_string(), e);
    }
    json!({ "per_chunk": per_chunk, "bit_equal_plans": ok, "bit_equal_conv": conv_ok })
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_gdpseq: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(dir) = &args.dump_glsl {
        let _ = std::fs::create_dir_all(dir);
        let src = all_sources(GdpShape::NANO);
        for (id, glsl) in &src {
            let _ = std::fs::write(dir.join(format!("{}.comp", id.replace('/', "_"))), glsl);
        }
        println!("{} kernel sources written", src.len());
        return ExitCode::SUCCESS;
    }
    if args.fill_cache {
        return fill_cache(&args);
    }
    let cfg = DeviceConfig {
        device_index: args.device,
        budget_s: PREDICT_S,
        abort_s: ABORT_S,
        fence_timeout_s: 3.0,
        ..DeviceConfig::default()
    };
    let gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("vk_gdpseq: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_gdpseq: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = StatsDevice::open(args.device, args.isa_dir.is_some()).unwrap_or_else(|e| {
        eprintln!("pipeline statistics unavailable: {e}");
        None
    });
    let caps = gpu.caps().clone();
    let shape = GdpShape::NANO;
    let report = json!({
        "schema": "moe-gdpseq-1",
        "device": {
            "name": caps.device_name, "driver": caps.driver_name, "driver_info": caps.driver_info,
            "subgroup_size": caps.subgroup_size,
            "quad_operations": gdpseq::quad_support(),
            "pipeline_statistics": stats.is_some(),
        },
        "settings": {
            "quick": args.quick, "chunks": args.chunks, "rounds": args.rounds,
            "limit_min": args.limit_min, "min_bandwidth": args.min_bandwidth,
            "shape": { "heads": shape.heads, "key_dim": shape.key_dim, "value_dim": shape.value_dim,
                       "steps": shape.steps, "taps": shape.taps, "channels": shape.channels() },
            "default_plan": GdpSeqPlan::DEFAULT.name(),
            "parts": args.parts,
        },
    });
    let mut r = Run {
        args,
        gpu,
        kernels,
        ledger: Ledger::search(),
        stats,
        started: Instant::now(),
        report,
        kernel_info: BTreeMap::new(),
        aborted: Vec::new(),
        fatal: None,
    };
    match bandwidth(&mut r) {
        Ok(bw) => {
            eprintln!("bandwidth: {bw:.1} GB/s");
            r.report["bandwidth_gb_per_s"] = json!({ "start": bw });
            if bw < r.args.min_bandwidth {
                r.fatal = Some(format!(
                    "device not quiet: {bw:.1} GB/s below {} GB/s",
                    r.args.min_bandwidth
                ));
            }
        }
        Err(e) => {
            r.failed("bandwidth", &e);
        }
    }
    r.flush();
    let wave_range = r.gpu.subgroup_size_range();
    let mut all_plans = gdpseq::device_plans(&shape);
    let pp = prepacked_plans(&all_plans);
    all_plans.extend(pp);
    let plans: Vec<GdpSeqPlan> = all_plans
        .into_iter()
        .filter(|p| p.wave == 0 || wave_range.is_some_and(|(lo, hi)| (lo..=hi).contains(&p.wave)))
        .filter(|p| {
            r.args.only.is_empty()
                || r.args
                    .only
                    .iter()
                    .any(|o| *o == p.name() || *o == format!("seq-{}", p.name()))
        })
        .collect();
    r.report["settings"]["plans"] = json!(plans.iter().map(|p| p.name()).collect::<Vec<_>>());
    let mut ok = Vec::new();
    if r.fatal.is_none() && r.args.parts.iter().any(|p| p == "gdp") {
        ok = bit_checks(&mut r, &plans);
        r.report["bit_equal_plans"] = json!(ok.iter().map(|p| p.name()).collect::<Vec<_>>());
        r.flush();
    }
    // Convolution bit checks against the twin (40 rows, snapshots, cut
    // into submissions of 14 rows and whole).
    let mut conv_ok = Vec::new();
    if r.fatal.is_none() && r.args.parts.iter().any(|p| p == "conv") {
        let case = ConvCase::random(shape, 40, 9, &[5, 30]);
        let mut ks = vec![ConvKernel::Rows];
        ks.extend(ConvParPlan::candidates().into_iter().map(ConvKernel::Par));
        ks.extend(FusePlan::candidates().into_iter().map(ConvKernel::Fused));
        for k in ks {
            let want = gdpconv::twin_of(&case, k);
            let mut all = true;
            for seg in [14, 40] {
                match gdpconv::run_conv_in(
                    &mut r.gpu,
                    &mut r.kernels,
                    &case,
                    k,
                    seg,
                    0,
                    &mut r.ledger,
                ) {
                    Ok(run) => {
                        let (o, w, s) = gdpconv::differences(&run, &want);
                        all &= o + w + s == 0;
                        r.push(
                            "bits",
                            json!({ "kernel": k.name(), "against": "twin", "segment_rows": seg,
                                    "result": { "same": o + w + s == 0, "out_diff": o, "window_diff": w, "snapshot_diff": s } }),
                        );
                    }
                    Err(e) => {
                        all = false;
                        if r.failed(&format!("bits {}", k.name()), &e) {
                            break;
                        }
                    }
                }
            }
            if all {
                conv_ok.push(k);
            }
        }
        r.report["bit_equal_conv"] = json!(conv_ok.iter().map(|k| k.name()).collect::<Vec<_>>());
    }
    if r.fatal.is_none() {
        let mut series = Vec::new();
        if r.args.parts.iter().any(|p| p == "gdp") {
            series.push(Series {
                kernel: Some(GdpKernel::Head),
                conv: None,
                seg: FIRST_ROWS,
                stopped: None,
            });
            for &p in &ok {
                series.push(Series {
                    kernel: Some(GdpKernel::Seq(p)),
                    conv: None,
                    seg: FIRST_ROWS,
                    stopped: None,
                });
            }
        }
        for &k in &conv_ok {
            series.push(Series {
                kernel: None,
                conv: Some(k),
                seg: FIRST_ROWS,
                stopped: None,
            });
        }
        timing(&mut r, &mut series);
        r.report["series_stopped"] = json!(
            series
                .iter()
                .filter_map(|s| s
                    .stopped
                    .as_ref()
                    .map(|e| json!({ "kernel": s.name(), "why": e })))
                .collect::<Vec<_>>()
        );
    }
    if r.fatal.is_none() {
        r.note_kernels();
    }
    if r.fatal.is_none()
        && !r.out_of_time()
        && let Ok(bw) = bandwidth(&mut r)
    {
        r.report["bandwidth_gb_per_s"]["end"] = json!(bw);
    }
    let ok_names: Vec<String> = ok.iter().map(|p| p.name()).collect();
    r.report["stopped_by_time_limit"] = json!(r.out_of_time());
    let conv_names: Vec<String> = conv_ok.iter().map(|k| k.name()).collect();
    r.report["summary"] = summarize(&r.report, &ok_names, &conv_names);
    r.report["compile"] = json!({
        "translated": r.kernels.compiler.stats.compiled,
        "from_cache_dir": r.kernels.compiler.stats.disk_hits,
    });
    r.flush();
    eprintln!(
        "done in {:.0} s, longest submission {:.4} s, peak {} MiB",
        r.started.elapsed().as_secs_f64(),
        r.gpu.counters.longest_submission_s,
        r.ledger.peak >> 20
    );
    let safety_stop = r.aborted.iter().any(|a| {
        a["error"]
            .as_str()
            .is_some_and(|e| e.contains("safety stop"))
    });
    if r.fatal.is_some() || safety_stop {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
