//! Search of the fourth round on the target device: the rest of the trunk
//! at one row and the row stages of drafting. Measures, kernel by kernel and
//! needing no model file:
//!
//! * the small kernels of the trunk (paired read, expert mix with norm,
//!   router, embedding, read and GDP state step at 3 rows, and the cost of a
//!   dispatch with a barrier), standard against bit-identical variants;
//! * the attention sublayer without indexer selection (short context) and
//!   the output head, in the formats of `fast-v0` and `dense8-v0`, for 1-4
//!   rows (through the production modules);
//! * the dense products of the trunk with 64- and 32-lane waves (required
//!   subgroup size, if the device offers it) and further tilings, every
//!   variant first checked bit for bit against its twin.
//!
//! ```text
//! vk_rumpfsuche2 --out rumpfsuche2.json               # the whole search
//! vk_rumpfsuche2 --fill-cache                         # translate every kernel into MOE_VK_CACHE_DIR
//! vk_rumpfsuche2 --quick --out quick.json             # small shapes (function test)
//! ```
//!
//! Options: `--out FILE`, `--limit-min M` (default 40), `--families
//! small,attn,head,dense`, `--rounds N` (default 7), `--isa-dir DIR`,
//! `--device N`, `--quick`, `--fill-cache`, `--dump-glsl DIR`,
//! `--min-bandwidth GBPS`, `--no-wave32`, `--fill-modules` (needs a device
//! and glslc: records the attention and head programs in the model's shape
//! without running them, so that their kernels land in MOE_VK_CACHE_DIR).
//!
//! Safety rules as in `vk_rumpfsuche`: a submission is only sent if its
//! predicted duration is below 0.1 s; one above 0.3 s ends the measurement, a
//! second ends the run; sizes grow by at most a factor of two per step (row
//! counts 1, 2, 3, 4, 8; contexts and vocabulary prefixes doubling; dense
//! kernels from 1/16 of the rows); buffers below 8 GiB together and 4 GiB
//! each; every buffer index of the search's own kernels is replayed on the
//! host before the kernel runs; a fence that does not signal within 3 s ends
//! the run.
//!
//! Exit code: 0 done, 1 a safety stop with abort, two safety stops, a lost
//! device or a device that is not quiet, 2 no device or no kernels.

use moe_vk::device::PipelineId;
use moe_vk::head::HeadMethod;
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::variant::rig::{
    KernelSrc, Ledger, Limits, Mode, Pipelines, Step, Timing, calibrate, median, time_series,
};
use moe_vk::variant::search::{BANDWIDTH_UNIT_WORDS, bandwidth_kernel, bandwidth_steps};
use moe_vk::variant::spirv::histogram_json;
use moe_vk::variant::stats::StatsDevice;
use moe_vk::variant3::dense::{self as v3d, DenseV3, Form};
use moe_vk::variant3::gdp::{self as v3g, ReadV, StateV};
use moe_vk::variant3::search::{Check3, DenseRig3, EPS, ReadRig, STREAMS, StateRig, WO_PLAN};
use moe_vk::variant4::big::{AttnBench, AttnFormats, HeadBench, WavePipelines};
use moe_vk::variant4::small::{self as v4s, Small, SmallRig, SmallShape};
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;
/// Bytes a rotation of matrix copies spans at least (cold data).
const COLD_BYTES: u64 = 256 << 20;
/// Row counts of the small kernels and of attention and head.
const ROWS: [u32; 5] = [1, 2, 3, 4, 8];

struct Args {
    out: PathBuf,
    limit_min: f64,
    families: Vec<String>,
    rounds: usize,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    min_bandwidth: f64,
    wave32: bool,
    fill_modules: bool,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("rumpfsuche2.json"),
        limit_min: 40.0,
        families: list("small,attn,head,dense"),
        rounds: 7,
        isa_dir: None,
        device: std::env::var("MOE_VK_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok()),
        quick: false,
        fill_cache: false,
        dump_glsl: None,
        min_bandwidth: 0.0,
        wave32: true,
        fill_modules: false,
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
            "--families" => a.families = list(&value("--families")?),
            "--rounds" => a.rounds = num(value("--rounds")?, "--rounds")? as usize,
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--fill-cache" => a.fill_cache = true,
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--min-bandwidth" => {
                a.min_bandwidth = num(value("--min-bandwidth")?, "--min-bandwidth")?
            }
            "--no-wave32" => a.wave32 = false,
            "--fill-modules" => a.fill_modules = true,
            "--help" | "-h" => {
                return Err("see the module documentation at the top of vk_rumpfsuche2.rs".into());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    if a.rounds == 0 || a.rounds > 20 || a.limit_min <= 0.0 {
        return Err("--rounds 1..=20, --limit-min positive".into());
    }
    Ok(a)
}

fn has(a: &Args, family: &str) -> bool {
    a.families.iter().any(|f| f == family)
}

/// Dense forms of the fourth round: the forms of `fast-v0` that carry most
/// bytes, the 8-bit GDP projection of `dense8-v0`, one FP8 form.
fn forms(a: &Args) -> Vec<(&'static str, &'static str, Form)> {
    let w = RowPlan::WIDE;
    let f = |bits: u8| WeightFormat::int_e4m4(bits);
    let mk = |format, rows, cols, plan| Form {
        format,
        rows,
        cols,
        plan,
    };
    if a.quick {
        return vec![
            ("fast-v0", "proj", mk(f(4), 2048, 768, w)),
            ("fast-v0", "wo", mk(f(6), 768, 384, WO_PLAN)),
            ("dense8-v0", "w1", mk(WeightFormat::FP8, 1024, 768, w)),
        ];
    }
    vec![
        ("fast-v0", "gdp.proj", mk(f(4), 18528, 3072, w)),
        ("fast-v0", "moe.shared_w1", mk(f(5), 4096, 3072, w)),
        ("fast-v0", "moe.shared_w2", mk(f(5), 3072, 4096, w)),
        ("fast-v0", "ffn.w1", mk(f(5), 12288, 3072, w)),
        ("fast-v0", "ffn.w2", mk(f(5), 3072, 12288, w)),
        ("fast-v0", "attn.qkv", mk(f(6), 4608, 3072, w)),
        ("fast-v0", "attn.wo", mk(f(6), 3072, 4096, w)),
        ("fast-v0", "gdp.wo", mk(f(6), 3072, 1536, WO_PLAN)),
        ("fast-v0", "moe.gate", mk(f(8), 512, 3072, w)),
        ("fast-v0", "moe.down", mk(f(5), 768, 3072, w)),
        ("fast-v0", "moe.up", mk(f(5), 3072, 768, w)),
        ("dense8-v0", "gdp.proj", mk(f(8), 18528, 3072, w)),
        (
            "dense8-v0",
            "moe.shared_w1",
            mk(WeightFormat::FP8, 4096, 3072, w),
        ),
    ]
}

/// The dense variants of the fourth round (all with the standard's order).
const DENSE_VARIANTS: [&str; 12] = [
    "std",
    "bfe",
    "shfl",
    "pad64",
    "persist-xreg",
    "tile2",
    "tile4",
    "tile4-word",
    "tile4-bfe",
    "rowvec-word",
    "rowvec-bfe",
    "rowvec-g4-bfe",
];

fn dense_variant(name: &str) -> Option<DenseV3> {
    DenseV3::catalogue()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v)
}

/// Every kernel the search would build (for the cache and the sources).
fn all_kernels(a: &Args) -> Vec<KernelSrc> {
    let mut out = vec![bandwidth_kernel()];
    let mut seen = std::collections::HashSet::new();
    seen.insert(out[0].id.clone());
    let mut push = |k: KernelSrc, out: &mut Vec<KernelSrc>| {
        if seen.insert(k.id.clone()) {
            out.push(k);
        }
    };
    let shape = SmallShape::NANO;
    if has(a, "small") {
        for kind in Small::ALL {
            for (_, generated) in kind.variants() {
                if let Ok(k) = v4s::kernel(kind, generated, &shape) {
                    push(k, &mut out);
                }
            }
        }
        let gs = moe_twin::trunk::GdpShape::NANO;
        for (_, v) in ReadV::catalogue() {
            if let Ok(k) = v3g::read_kernel(v, shape.d, STREAMS, EPS) {
                push(k, &mut out);
            }
        }
        for (_, v) in StateV::catalogue() {
            if let Ok(k) = v3g::state_kernel(v, &gs, EPS, 4) {
                push(k, &mut out);
            }
        }
    }
    if has(a, "dense") {
        for (_, _, f) in forms(a) {
            for name in DENSE_VARIANTS {
                let Some(v) = dense_variant(name) else {
                    continue;
                };
                for r in [1u32, 2, 4, 8] {
                    if let Ok(k) = v3d::kernel(v, &f, r, Mode::Full) {
                        push(k, &mut out);
                    }
                }
            }
        }
    }
    out
}

fn fill_cache(a: &Args) -> ExitCode {
    let Some(dir) = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty()) else {
        eprintln!("--fill-cache needs MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    };
    let mut kernels = Kernels::new(Some(PathBuf::from(dir)));
    let all = all_kernels(a);
    let mut failed = 0;
    for k in &all {
        if let Err(e) = kernels.compiler.spirv(&k.glsl) {
            eprintln!("{}: {e}", k.id);
            failed += 1;
        }
    }
    let s = kernels.compiler.stats;
    println!(
        "{} kernels: {} translated, {} from the cache, {} failed",
        all.len(),
        s.compiled,
        s.disk_hits,
        failed
    );
    if failed > 0 {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}

/// Writes the report (whole file, every time).
fn save(path: &PathBuf, report: &Value) {
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(report).unwrap_or_default();
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

struct Search {
    args: Args,
    gpu: Gpu,
    kernels: Kernels,
    pipes: Pipelines,
    wpipes: WavePipelines,
    ledger: Ledger,
    stats: Option<StatsDevice>,
    started: Instant,
    report: Value,
    kernel_info: BTreeMap<String, Value>,
    bandwidth: f64,
    fatal: Option<String>,
    aborted: Vec<Value>,
    skipped: Vec<Value>,
    limits: Limits,
    longest_seen: f64,
    longest_at: String,
}

impl Search {
    fn out_of_time(&self) -> bool {
        self.started.elapsed().as_secs_f64() > self.args.limit_min * 60.0
    }

    fn stop(&self) -> bool {
        self.fatal.is_some() || self.out_of_time()
    }

    fn note_kernels(&mut self, srcs: &[KernelSrc]) {
        for k in srcs {
            if self.kernel_info.contains_key(&k.id) {
                continue;
            }
            let mut info = serde_json::Map::new();
            if let Ok(spirv) = self.kernels.compiler.spirv(&k.glsl) {
                info.insert("spirv_ops".into(), histogram_json(&spirv));
                if let Some(st) = &self.stats {
                    match st.report(&spirv) {
                        Ok(rep) => {
                            info.insert("driver".into(), rep.stats_json());
                            if let Some(dir) = &self.args.isa_dir {
                                let _ = std::fs::create_dir_all(dir);
                                let file = k.id.replace('/', "_");
                                for (name, text) in &rep.representations {
                                    let n = name.replace([' ', '/'], "_");
                                    let _ =
                                        std::fs::write(dir.join(format!("{file}.{n}.txt")), text);
                                }
                                let _ = std::fs::write(dir.join(format!("{file}.glsl")), &k.glsl);
                            }
                        }
                        Err(e) => {
                            info.insert("driver_error".into(), json!(e.to_string()));
                        }
                    }
                }
            }
            self.kernel_info.insert(k.id.clone(), Value::Object(info));
        }
    }

    fn pipes_of(&mut self, srcs: &[KernelSrc]) -> moe_vk::Result<Vec<PipelineId>> {
        let p = srcs
            .iter()
            .map(|k| self.pipes.get(&mut self.gpu, &mut self.kernels, k))
            .collect::<moe_vk::Result<Vec<_>>>()?;
        self.note_kernels(srcs);
        Ok(p)
    }

    fn flush(&mut self) {
        self.report["kernels"] = json!(self.kernel_info);
        self.report["skipped"] = json!(self.skipped);
        self.report["safety"] = json!({
            "abort_limit_s": ABORT_S,
            "predicted_limit_s": PREDICT_S,
            "growth_per_step": 2,
            "longest_submission_s": self.gpu.counters.longest_submission_s,
            "longest_submission_during": self.longest_at,
            "submissions": self.gpu.counters.submissions,
            "aborted": self.aborted,
            "memory_limit_bytes": self.ledger.limit,
            "buffer_limit_bytes": self.ledger.per_buffer,
            "memory_peak_bytes": self.ledger.peak,
            "fatal": self.fatal,
        });
        self.report["elapsed_s"] = json!(self.started.elapsed().as_secs_f64());
        save(&self.args.out, &self.report);
    }

    fn push_result(&mut self, mut r: Value) {
        let longest = self.gpu.counters.longest_submission_s;
        if longest > self.longest_seen {
            self.longest_seen = longest;
            self.longest_at = format!(
                "{}/{}/r{}/{}",
                r["family"].as_str().unwrap_or("?"),
                r["form"].as_str().unwrap_or("-"),
                r["rows"],
                r["variant"].as_str().unwrap_or("?")
            );
            r["set_longest_submission_s"] = json!(longest);
        }
        if let Some(a) = self.report["results"].as_array_mut() {
            a.push(r);
        }
        self.flush();
    }

    /// Records a failed step; returns whether the whole search must stop.
    fn failed(&mut self, what: &str, e: &Error) -> bool {
        eprintln!("{what}: {e}");
        let lost = e.is_device_lost() || self.gpu.is_lost();
        self.aborted
            .push(json!({"what": what, "error": e.to_string()}));
        if lost {
            self.fatal = Some(format!("device lost during {what}"));
        }
        // A second safety stop means the device is not quiet: stop everything.
        let stops = self
            .aborted
            .iter()
            .filter(|a| {
                a["error"]
                    .as_str()
                    .is_some_and(|e| e.contains("safety stop"))
            })
            .count();
        if stops >= 2 && self.fatal.is_none() {
            self.fatal = Some(format!(
                "second safety stop ({what}); the device is not quiet"
            ));
        }
        self.fatal.is_some()
    }

    fn skip(&mut self, what: String, why: String) {
        self.skipped.push(json!({"what": what, "why": why}));
    }
}

/// ABAB timing of the standard and a variant. Returns (standard, variant).
fn abab(
    s: &mut Search,
    rounds: usize,
    std_pipes: &[PipelineId],
    var_pipes: &[PipelineId],
    std_make: &mut dyn FnMut(usize) -> Vec<Step>,
    var_make: &mut dyn FnMut(usize) -> Vec<Step>,
) -> moe_vk::Result<(Timing, Timing)> {
    let (n_std, _) = calibrate(&mut s.gpu, std_pipes, s.limits, std_make)?;
    let (n_var, _) = calibrate(&mut s.gpu, var_pipes, s.limits, var_make)?;
    let mut ts = Timing {
        passes: n_std,
        per_pass_s: Vec::new(),
        longest_s: 0.0,
    };
    let mut tv = Timing {
        passes: n_var,
        per_pass_s: Vec::new(),
        longest_s: 0.0,
    };
    for _ in 0..rounds {
        let a = time_series(&mut s.gpu, std_pipes, n_std, 1, std_make)?;
        let b = time_series(&mut s.gpu, var_pipes, n_var, 1, var_make)?;
        ts.per_pass_s.extend(a.per_pass_s);
        tv.per_pass_s.extend(b.per_pass_s);
        ts.longest_s = ts.longest_s.max(a.longest_s);
        tv.longest_s = tv.longest_s.max(b.longest_s);
    }
    Ok((ts, tv))
}

fn timing_json(t: &Timing, bytes: u64, bw: f64) -> Value {
    let med = t.median();
    let gbs = if med > 0.0 {
        bytes as f64 / med / 1e9
    } else {
        0.0
    };
    json!({
        "passes_per_submission": t.passes,
        "seconds_per_pass": t.per_pass_s,
        "median_s": med,
        "best_s": t.best(),
        "gb_per_s": gbs,
        "share_of_bandwidth": if bw > 0.0 { gbs / bw } else { 0.0 },
        "longest_submission_s": t.longest_s,
    })
}

fn measure_bandwidth(s: &mut Search, words: u64) -> moe_vk::Result<f64> {
    let k = bandwidth_kernel();
    let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &k)?;
    s.note_kernels(std::slice::from_ref(&k));
    let ctl = s.ledger.create(&mut s.gpu, 64, true)?;
    let buf = s.ledger.create(&mut s.gpu, words * 4, false)?;
    let out = s.ledger.create(&mut s.gpu, 4096, false)?;
    let r = (|| {
        // Size ladder: 1 MiB, doubling.
        let mut part = (1u64 << 18).max(BANDWIDTH_UNIT_WORDS).min(words);
        loop {
            let steps = bandwidth_steps(&s.gpu, ctl, buf, out, 0, part)?;
            let t = moe_vk::variant::rig::submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone())?;
            if part >= words || 2.0 * t >= PREDICT_S {
                break;
            }
            part = (part * 2).min(words);
        }
        let steps = bandwidth_steps(&s.gpu, ctl, buf, out, 0, part)?;
        let mut make = |_| steps.clone();
        let (n, _) = calibrate(&mut s.gpu, &[p], s.limits, &mut make)?;
        let t = time_series(&mut s.gpu, &[p], n, 5, &mut make)?;
        Ok(part as f64 * 4.0 / t.best() / 1e9)
    })();
    for b in [ctl, buf, out] {
        s.ledger.destroy(&mut s.gpu, b);
    }
    r
}

/// Reads a freshly written buffer once from the device, in chunks that
/// grow by at most a factor of two.
fn touch(s: &mut Search, buf: moe_vk::BufferId) -> moe_vk::Result<()> {
    let k = bandwidth_kernel();
    let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &k)?;
    let words = s.gpu.buffer_bytes(buf)? / 4;
    let ctl = s.ledger.create(&mut s.gpu, 64, true)?;
    let out = s.ledger.create(&mut s.gpu, 4096, false)?;
    let mut chunk = 1u64 << 18;
    let mut first = 0u64;
    let mut r = Ok(());
    while first < words {
        let end = (first + chunk).min(words);
        let steps = match bandwidth_steps(&s.gpu, ctl, buf, out, first, end) {
            Ok(x) => x,
            Err(e) => {
                r = Err(e);
                break;
            }
        };
        match moe_vk::variant::rig::submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone()) {
            Ok(t) => {
                if 2.0 * t < PREDICT_S && chunk < (16 << 20) {
                    chunk *= 2;
                }
            }
            Err(e) => {
                r = Err(e);
                break;
            }
        }
        first = end;
    }
    for b in [ctl, out] {
        s.ledger.destroy(&mut s.gpu, b);
    }
    r
}

/// Size ladder of a dense kernel: 1/16 of the matrix rows, doubling.
fn dense_ladder(
    s: &mut Search,
    rig: &DenseRig3,
    v: DenseV3,
    r: u32,
    pipes: &[PipelineId],
) -> moe_vk::Result<()> {
    let rows = rig.form.rows;
    let mut part = rows.div_ceil(16).max(1);
    loop {
        let (st, _) = rig.steps(&s.gpu, v, r, 0, Some(part))?;
        let t = moe_vk::variant::rig::submit(&mut s.gpu, pipes, 1, &mut |_| st.clone())?;
        if part >= rows {
            return Ok(());
        }
        if 2.0 * t >= PREDICT_S {
            return Err(Error::Plan(format!(
                "size ladder: {part} rows took {t:.4} s; the next step could pass the limit"
            )));
        }
        part = (part * 2).min(rows);
    }
}

fn copies_for(bytes: u64) -> u32 {
    COLD_BYTES.div_ceil(bytes.max(1)).clamp(2, 256) as u32
}

/// Median of the passes of a single-submission measurement, `rounds` times
/// after one warm-up pass.
fn passes(
    rounds: usize,
    f: &mut dyn FnMut() -> moe_vk::Result<(f64, u32, u32)>,
) -> moe_vk::Result<(f64, u32, u32, Vec<f64>)> {
    f()?;
    let mut t = Vec::new();
    let mut last = (0, 0);
    for _ in 0..rounds {
        let (s, sub, disp) = f()?;
        t.push(s);
        last = (sub, disp);
    }
    Ok((median(&t), last.0, last.1, t))
}

fn run_small(s: &mut Search) {
    let shape = if s.args.quick {
        SmallShape {
            d: 768,
            streams: 3,
            latent: 256,
            experts: 128,
            top_k: 10,
            eps: 1e-5,
        }
    } else {
        SmallShape::NANO
    };
    for kind in Small::ALL {
        for &r in &ROWS {
            if s.stop() {
                return;
            }
            let rig = match SmallRig::new(
                &mut s.gpu,
                &mut s.ledger,
                kind,
                &shape,
                r,
                0x5A11 + u64::from(r),
            ) {
                Ok(x) => x,
                Err(e) => {
                    if s.failed(&format!("small rig {}", kind.name()), &e) {
                        return;
                    }
                    continue;
                }
            };
            let outcome = (|| -> moe_vk::Result<()> {
                let std_src = v4s::kernel(kind, false, &shape)?;
                let std_pipes = s.pipes_of(std::slice::from_ref(&std_src))?;
                let (steps, _) = rig.steps(&s.gpu)?;
                for (name, generated) in kind.variants() {
                    if s.stop() {
                        break;
                    }
                    let label = format!("small/{}/r{r}/{name}", kind.name());
                    eprintln!("{label}");
                    let mut res = json!({
                        "family": "small", "form": kind.name(), "rows": r, "variant": name,
                        "repeat": rig.repeat, "same_bits_as_standard": true,
                    });
                    let one = (|| -> moe_vk::Result<()> {
                        let src = v4s::kernel(kind, generated, &shape)?;
                        res["kernels"] = json!([src.id.clone()]);
                        let pipes = s.pipes_of(std::slice::from_ref(&src))?;
                        let c = rig.check(&mut s.gpu, &std_pipes, &pipes)?;
                        res["check"] = check_json(&c);
                        if !c.ok {
                            return Err(check_failed(&c));
                        }
                        let (ts, tv) = abab(
                            s,
                            s.args.rounds,
                            &std_pipes,
                            &pipes,
                            &mut |_| steps.clone(),
                            &mut |_| steps.clone(),
                        )?;
                        let per = f64::from(rig.repeat);
                        res["standard"] = timing_json(&ts, 0, s.bandwidth);
                        res["timing"] = timing_json(&tv, 0, s.bandwidth);
                        res["per_dispatch_s"] = json!(tv.median() / per);
                        res["standard_per_dispatch_s"] = json!(ts.median() / per);
                        res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                        Ok(())
                    })();
                    if let Err(e) = one {
                        res["error"] = json!(e.to_string());
                        let fatal = s.failed(&label, &e);
                        s.push_result(res);
                        if fatal {
                            return Ok(());
                        }
                        continue;
                    }
                    s.push_result(res);
                }
                Ok(())
            })();
            if let Err(e) = outcome {
                s.failed(&format!("small {}", kind.name()), &e);
            }
            rig.free(&mut s.gpu, &mut s.ledger);
        }
    }
    // Read and GDP state step at 3 rows (stage 4 with 3 live rows), the
    // values missing from round 3.
    if s.args.quick || s.stop() {
        return;
    }
    let d = moe_vk::variant3::search::D;
    let outcome = (|| -> moe_vk::Result<()> {
        let rig = ReadRig::new(&mut s.gpu, &mut s.ledger, 3, 0x4EAD3)?;
        let want = rig.twin();
        let (steps, _) = rig.steps(&s.gpu)?;
        let std_src = v3g::read_kernel(ReadV::Std, d, STREAMS, EPS)?;
        let std_pipes = s.pipes_of(std::slice::from_ref(&std_src))?;
        for (name, v) in ReadV::catalogue() {
            let src = v3g::read_kernel(v, d, STREAMS, EPS)?;
            let pipes = s.pipes_of(std::slice::from_ref(&src))?;
            let c = rig.check(&mut s.gpu, &pipes, &want)?;
            let mut res = json!({"family": "small", "form": "read", "rows": 3, "variant": name,
                "check": check_json(&c), "kernels": [src.id]});
            if c.ok {
                let (ts, tv) = abab(
                    s,
                    s.args.rounds,
                    &std_pipes,
                    &pipes,
                    &mut |_| steps.clone(),
                    &mut |_| steps.clone(),
                )?;
                res["standard"] = timing_json(&ts, 0, s.bandwidth);
                res["timing"] = timing_json(&tv, 0, s.bandwidth);
                res["per_dispatch_s"] = json!(tv.median());
                res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
            } else {
                res["error"] = json!("check failed");
            }
            s.push_result(res);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
        let shape = moe_twin::trunk::GdpShape::NANO;
        let rig = StateRig::new(&mut s.gpu, &mut s.ledger, 4, 32, 0x57A73)?;
        // 3 live rows on the kernels of stage 4.
        s.gpu
            .write_u32(rig.ctl, 0, &[0, 0, 0, 0, shape.heads, 3, 0, 0])?;
        let by_set: Vec<Vec<Step>> = (0..32)
            .map(|i| rig.steps(&s.gpu, i).map(|x| x.0))
            .collect::<moe_vk::Result<_>>()?;
        let std_src = v3g::state_kernel(StateV::Std, &shape, EPS, 4)?;
        let std_pipes = s.pipes_of(std::slice::from_ref(&std_src))?;
        for (name, v) in StateV::catalogue() {
            if v3g::state_shared_bytes(v, &shape) > s.gpu.caps().max_shared_memory_size {
                continue;
            }
            let src = v3g::state_kernel(v, &shape, EPS, 4)?;
            let pipes = s.pipes_of(std::slice::from_ref(&src))?;
            let (ts, tv) = abab(
                s,
                s.args.rounds,
                &std_pipes,
                &pipes,
                &mut |i| by_set[i % 32].clone(),
                &mut |i| by_set[i % 32].clone(),
            )?;
            s.push_result(json!({"family": "small", "form": "gdp-state", "rows": 3, "variant": name,
                "note": "kernels of stage 4 with 3 live rows; bits checked in round 3 at 1-8 rows",
                "kernels": [src.id],
                "standard": timing_json(&ts, 0, s.bandwidth), "timing": timing_json(&tv, 0, s.bandwidth),
                "per_dispatch_s": tv.median(), "speedup": ts.median() / tv.median().max(1e-12)}));
        }
        rig.free(&mut s.gpu, &mut s.ledger);
        Ok(())
    })();
    if let Err(e) = outcome {
        s.failed("read/state at 3 rows", &e);
    }
}

/// Duration of an empty submission (one empty dispatch): the host's share
/// of every pass measured through a module.
fn submission_overhead(s: &mut Search) -> moe_vk::Result<f64> {
    let mut rig = SmallRig::new(
        &mut s.gpu,
        &mut s.ledger,
        Small::Empty,
        &SmallShape::NANO,
        1,
        1,
    )?;
    rig.repeat = 1;
    let src = v4s::kernel(Small::Empty, false, &SmallShape::NANO)?;
    let p = s.pipes_of(std::slice::from_ref(&src))?;
    let (steps, _) = rig.steps(&s.gpu)?;
    let mut t = Vec::new();
    for _ in 0..15 {
        t.push(moe_vk::variant::rig::submit(
            &mut s.gpu,
            &p,
            1,
            &mut |_| steps.clone(),
        )?);
    }
    rig.free(&mut s.gpu, &mut s.ledger);
    Ok(median(&t))
}

fn run_attn(s: &mut Search, overhead: f64) {
    let contexts: &[u32] = if s.args.quick {
        &[256, 512]
    } else {
        &[256, 512, 1024, 2000]
    };
    for (tier, formats) in [
        (
            "fast-v0",
            AttnFormats {
                main: WeightFormat::int_e4m4(6),
                indexer: WeightFormat::int_e4m4(8),
            },
        ),
        (
            "dense8-v0",
            AttnFormats {
                main: WeightFormat::FP8,
                indexer: WeightFormat::int_e4m4(8),
            },
        ),
    ] {
        for &context in contexts {
            if s.stop() {
                return;
            }
            let cost = moe_vk::CostModel::default();
            let mut bench = match AttnBench::new(
                &mut s.gpu,
                &mut s.kernels,
                &cost,
                formats,
                context,
                &[1, 2, 4, 8],
            ) {
                Ok(b) => b,
                Err(e) => {
                    if s.failed(&format!("attention bench {tier} {context}"), &e) {
                        return;
                    }
                    continue;
                }
            };
            for &r in &ROWS {
                if s.stop() {
                    break;
                }
                let label = format!("attn/{tier}/c{context}/r{r}");
                eprintln!("{label}");
                let rounds = s.args.rounds;
                let gpu = &mut s.gpu;
                let kernels = &mut s.kernels;
                let m = passes(rounds, &mut || bench.run(gpu, kernels, r));
                match m {
                    Ok((med, sub, disp, all)) => {
                        let net = (med - f64::from(sub) * overhead).max(0.0);
                        s.push_result(json!({
                            "family": "attn", "tier": tier, "form": format!("attention-c{context}"),
                            "context": context, "rows": r, "variant": "std",
                            "seconds_per_pass": all, "median_s": med, "submissions": sub,
                            "dispatches": disp, "net_s": net, "overhead_per_submission_s": overhead,
                            "weight_bytes": bench.weight_bytes,
                            "gb_per_s_net": bench.weight_bytes as f64 / net.max(1e-9) / 1e9,
                        }));
                    }
                    Err(e) => {
                        let fatal = s.failed(&label, &e);
                        s.push_result(json!({"family": "attn", "tier": tier, "rows": r, "context": context, "error": e.to_string()}));
                        if fatal {
                            bench.free(&mut s.gpu);
                            return;
                        }
                    }
                }
            }
            bench.free(&mut s.gpu);
        }
    }
}

fn run_head(s: &mut Search, overhead: f64) {
    let (vocab, dim) = if s.args.quick {
        (32_768u32, 768u32)
    } else {
        (262_144, 3072)
    };
    let ladder: Vec<u32> = (0..5)
        .map(|i| vocab >> (4 - i))
        .filter(|v| *v >= 16_384 && *v < vocab)
        .collect();
    for (tier, format) in [
        ("fast-v0", WeightFormat::int_e4m4(6)),
        ("dense8-v0", WeightFormat::int_e4m4(8)),
    ] {
        if s.stop() {
            return;
        }
        let cost = moe_vk::CostModel::default();
        let mut bench = match HeadBench::new(
            &mut s.gpu,
            &mut s.kernels,
            &cost,
            format,
            vocab,
            dim,
            &[1, 2, 4, 8],
            &ladder,
            true,
        ) {
            Ok(b) => b,
            Err(e) => {
                if s.failed(&format!("head bench {tier}"), &e) {
                    return;
                }
                continue;
            }
        };
        // Read the freshly written matrices once (first reads of new pages
        // are slow), then the size ladder: vocabulary prefixes, doubling, at
        // one row.
        let mut ok = true;
        for b in bench.buffers() {
            if let Err(e) = touch(s, b) {
                s.failed(&format!("touch head {tier}"), &e);
                ok = false;
                break;
            }
        }
        for &v in ladder.iter().filter(|_| ok) {
            match bench.run(&mut s.gpu, v, 1, HeadMethod::Full) {
                Ok((t, ..)) if 2.0 * t < PREDICT_S => {}
                Ok((t, ..)) => {
                    s.failed(
                        &format!("head ladder {tier}"),
                        &Error::Plan(format!("{v} rows took {t:.4} s")),
                    );
                    ok = false;
                    break;
                }
                Err(e) => {
                    s.failed(&format!("head ladder {tier}"), &e);
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            for (mname, method) in [
                ("full", HeadMethod::Full),
                ("shortlist-2048", HeadMethod::Shortlist),
            ] {
                for &r in &ROWS {
                    if s.stop() {
                        break;
                    }
                    let label = format!("head/{tier}/{mname}/r{r}");
                    eprintln!("{label}");
                    let mut bytes = 0u64;
                    let rounds = s.args.rounds;
                    let gpu = &mut s.gpu;
                    let m = passes(rounds, &mut || {
                        let (t, sub, disp, b) = bench.run(gpu, vocab, r, method)?;
                        bytes = b;
                        Ok((t, sub, disp))
                    });
                    match m {
                        Ok((med, sub, disp, all)) => {
                            let net = (med - f64::from(sub) * overhead).max(0.0);
                            s.push_result(json!({
                                "family": "head", "tier": tier, "form": format!("head-{}", format.name()),
                                "method": mname, "rows": r, "variant": mname,
                                "seconds_per_pass": all, "median_s": med, "submissions": sub,
                                "dispatches": disp, "net_s": net, "overhead_per_submission_s": overhead,
                                "exact_bytes": bytes, "matrix_bytes": bench.matrix_bytes,
                                "gb_per_s_net": bytes as f64 / net.max(1e-9) / 1e9,
                            }));
                        }
                        Err(e) => {
                            let fatal = s.failed(&label, &e);
                            s.push_result(json!({"family": "head", "tier": tier, "rows": r, "method": mname, "error": e.to_string()}));
                            if fatal {
                                bench.free(&mut s.gpu);
                                return;
                            }
                        }
                    }
                }
            }
        }
        bench.free(&mut s.gpu);
    }
}

fn run_dense(s: &mut Search, waves: &[Option<u32>]) {
    let shared_limit = s.gpu.caps().max_shared_memory_size;
    for (tier, name, f) in forms(&s.args) {
        if s.stop() {
            return;
        }
        let label_form = format!("{tier}/{name}/{}", f.name());
        let one = u64::from(f.row_words()) * 4 * u64::from(f.rows);
        let copies = copies_for(one);
        eprintln!("dense {label_form}: {copies} copies");
        let mut rig = match DenseRig3::new(
            &mut s.gpu,
            &mut s.ledger,
            f,
            copies,
            0xD4 ^ u64::from(f.rows),
            false,
        ) {
            Ok(r) => r,
            Err(e) => {
                if s.failed(&format!("dense rig {label_form}"), &e) {
                    return;
                }
                continue;
            }
        };
        if let Err(e) = touch(s, rig.w)
            && s.failed("touch dense weights", &e)
        {
            return;
        }
        for r in [1u32, 2, 4, 8] {
            if s.stop() {
                break;
            }
            let want = rig.twin(r, false);
            let std_src = match v3d::kernel(DenseV3::Std, &f, r, Mode::Full) {
                Ok(k) => k,
                Err(e) => {
                    s.failed("standard kernel", &e);
                    break;
                }
            };
            let std_pipe = match s.wpipes.get(&mut s.gpu, &mut s.kernels, &std_src, None) {
                Ok(p) => vec![p],
                Err(e) => {
                    if s.failed("standard pipeline", &e) {
                        return;
                    }
                    break;
                }
            };
            s.note_kernels(std::slice::from_ref(&std_src));
            for vname in DENSE_VARIANTS {
                let Some(v) = dense_variant(vname) else {
                    continue;
                };
                for &wave in waves {
                    if s.stop() {
                        break;
                    }
                    let wname = match wave {
                        None => "default".to_string(),
                        Some(w) => format!("wave{w}"),
                    };
                    let label = format!("dense/{label_form}/r{r}/{vname}/{wname}");
                    let src = match v3d::kernel(v, &f, r, Mode::Full) {
                        Ok(k) => k,
                        Err(e) => {
                            s.skip(label, e.to_string());
                            continue;
                        }
                    };
                    if v3d::shared_bytes(v, &f, r) > shared_limit {
                        s.skip(label, "shared memory above the device's limit".into());
                        continue;
                    }
                    if wave.is_none() && vname == "std" {
                        // The reference itself is in every result.
                    }
                    eprintln!("{label}");
                    let mut res = json!({
                        "family": "dense", "tier": tier, "form": name, "format": f.format.name(),
                        "shape": f.name(), "rows": r, "variant": vname, "wave": wname,
                        "same_bits_as_standard": true, "weight_bytes_per_pass": rig.weight_bytes(),
                        "kernels": [src.id.clone()],
                    });
                    let outcome = (|| -> moe_vk::Result<()> {
                        rig.prepare(&mut s.gpu, &mut s.ledger, v)?;
                        if let Some(b) = rig.w_pad
                            && v.pad()
                        {
                            touch(s, b)?;
                        }
                        let p = s.wpipes.get(&mut s.gpu, &mut s.kernels, &src, wave)?;
                        s.note_kernels(std::slice::from_ref(&src));
                        let pipes = vec![p];
                        rig.set_rows(&mut s.gpu, r)?;
                        dense_ladder(s, &rig, v, r, &pipes)?;
                        let c = rig.check(&mut s.gpu, &pipes, v, r, &want)?;
                        res["check"] = check_json(&c);
                        if !c.ok {
                            return Err(check_failed(&c));
                        }
                        let nc = rig.copies as usize;
                        let std_steps: Vec<Vec<Step>> = (0..nc)
                            .map(|i| rig.steps(&s.gpu, DenseV3::Std, r, i, None).map(|x| x.0))
                            .collect::<moe_vk::Result<_>>()?;
                        let var_steps: Vec<Vec<Step>> = (0..nc)
                            .map(|i| rig.steps(&s.gpu, v, r, i, None).map(|x| x.0))
                            .collect::<moe_vk::Result<_>>()?;
                        let bytes = rig.weight_bytes();
                        let (ts, tv) = abab(
                            s,
                            s.args.rounds.min(5),
                            &std_pipe,
                            &pipes,
                            &mut |i| std_steps[i % nc].clone(),
                            &mut |i| var_steps[i % nc].clone(),
                        )?;
                        res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                        res["timing"] = timing_json(&tv, bytes, s.bandwidth);
                        res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                        Ok(())
                    })();
                    if let Err(e) = outcome {
                        res["error"] = json!(e.to_string());
                        let fatal = s.failed(&label, &e);
                        s.push_result(res);
                        if fatal {
                            rig.free(&mut s.gpu, &mut s.ledger);
                            return;
                        }
                        continue;
                    }
                    s.push_result(res);
                }
            }
        }
        if let Err(e) = rig.prepare(&mut s.gpu, &mut s.ledger, DenseV3::Std) {
            s.failed("dense rig release", &e);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

fn check_json(c: &Check3) -> Value {
    json!({
        "values": c.values,
        "bit_equal": c.bit_equal,
        "equal_up_to_zero_sign": c.equal_up_to_zero_sign,
        "worst_rel": c.worst_rel,
        "ok": c.ok,
        "spans_checked": c.spans_checked,
    })
}

fn check_failed(c: &Check3) -> Error {
    Error::Check(format!(
        "{} of {} values with the reference's bits",
        c.bit_equal, c.values
    ))
}

/// Records the attention and head programs of the search (kernels into the
/// cache) without running them.
fn fill_modules(mut gpu: Gpu, mut kernels: Kernels, a: &Args) -> ExitCode {
    let cost = moe_vk::CostModel::default();
    let (vocab, dim) = if a.quick {
        (32_768u32, 768u32)
    } else {
        (262_144, 3072)
    };
    let ladder: Vec<u32> = (0..5)
        .map(|i| vocab >> (4 - i))
        .filter(|v| *v >= 16_384 && *v < vocab)
        .collect();
    let contexts: &[u32] = if a.quick {
        &[256, 512]
    } else {
        &[256, 512, 1024, 2000]
    };
    let mut failed = 0;
    for formats in [
        AttnFormats {
            main: WeightFormat::int_e4m4(6),
            indexer: WeightFormat::int_e4m4(8),
        },
        AttnFormats {
            main: WeightFormat::FP8,
            indexer: WeightFormat::int_e4m4(8),
        },
    ] {
        for &c in contexts {
            match AttnBench::new(&mut gpu, &mut kernels, &cost, formats, c, &[1, 2, 4, 8]) {
                Ok(b) => b.free(&mut gpu),
                Err(e) => {
                    eprintln!("attention {formats:?} {c}: {e}");
                    failed += 1;
                }
            }
        }
    }
    for format in [WeightFormat::int_e4m4(6), WeightFormat::int_e4m4(8)] {
        match HeadBench::new(
            &mut gpu,
            &mut kernels,
            &cost,
            format,
            vocab,
            dim,
            &[1, 2, 4, 8],
            &ladder,
            false,
        ) {
            Ok(b) => b.free(&mut gpu),
            Err(e) => {
                eprintln!("head {}: {e}", format.name());
                failed += 1;
            }
        }
    }
    let s = kernels.compiler.stats;
    println!(
        "modules: {} translated, {} from the cache, {} failed",
        s.compiled, s.disk_hits, failed
    );
    if failed > 0 {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_rumpfsuche2: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(dir) = &args.dump_glsl {
        let _ = std::fs::create_dir_all(dir);
        let all = all_kernels(&args);
        for k in &all {
            let _ = std::fs::write(
                dir.join(format!("{}.comp", k.id.replace('/', "_"))),
                &k.glsl,
            );
        }
        println!("{} kernel sources written", all.len());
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
            eprintln!("vk_rumpfsuche2: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_rumpfsuche2: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = match StatsDevice::open(args.device, args.isa_dir.is_some()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("pipeline statistics unavailable: {e}");
            None
        }
    };
    if args.fill_modules {
        return fill_modules(gpu, kernels, &args);
    }
    let caps = gpu.caps().clone();
    let range = gpu.subgroup_size_range();
    let report = json!({
        "schema": "moe-rumpfsuche2-1",
        "device": {
            "name": caps.device_name,
            "driver": caps.driver_name,
            "driver_info": caps.driver_info,
            "api_version": format!("{}.{}.{}", caps.api_version.0, caps.api_version.1, caps.api_version.2),
            "subgroup_size": caps.subgroup_size,
            "subgroup_size_range": range,
            "max_shared_memory_size": caps.max_shared_memory_size,
            "pipeline_statistics": stats.is_some(),
        },
        "settings": {
            "quick": args.quick, "rounds": args.rounds, "families": args.families,
            "limit_min": args.limit_min, "wave32": args.wave32, "rows_small": ROWS,
            "dense_variants": DENSE_VARIANTS,
        },
        "results": [],
    });
    let bandwidth_words: u64 = if args.quick { 16 << 20 } else { 256 << 20 };
    let mut waves = vec![None];
    if args.wave32 && range.is_some_and(|(lo, hi)| (lo..=hi).contains(&32) && hi > 32) {
        waves.push(Some(32));
    }
    let mut s = Search {
        args,
        gpu,
        kernels,
        pipes: Pipelines::default(),
        wpipes: WavePipelines::default(),
        ledger: Ledger::search(),
        stats,
        started: Instant::now(),
        report,
        kernel_info: BTreeMap::new(),
        bandwidth: 0.0,
        fatal: None,
        aborted: Vec::new(),
        skipped: Vec::new(),
        limits: Limits {
            predicted_s: PREDICT_S,
            ..Limits::default()
        },
        longest_seen: 0.0,
        longest_at: String::new(),
    };
    match measure_bandwidth(&mut s, bandwidth_words) {
        Ok(bw) => {
            eprintln!("bandwidth: {bw:.1} GB/s");
            s.bandwidth = bw;
            s.report["bandwidth_gb_per_s"] = json!({"start": bw});
            if bw < s.args.min_bandwidth {
                s.fatal = Some(format!(
                    "device not quiet: {bw:.1} GB/s at the start, below {} GB/s",
                    s.args.min_bandwidth
                ));
            }
        }
        Err(e) => {
            s.failed("bandwidth", &e);
        }
    }
    s.flush();
    let overhead = if s.fatal.is_none() {
        match submission_overhead(&mut s) {
            Ok(o) => o,
            Err(e) => {
                s.failed("submission overhead", &e);
                0.0
            }
        }
    } else {
        0.0
    };
    s.report["submission_overhead_s"] = json!(overhead);
    if s.fatal.is_none() && has(&s.args, "small") {
        run_small(&mut s);
    }
    if s.fatal.is_none() && has(&s.args, "attn") {
        run_attn(&mut s, overhead);
    }
    if s.fatal.is_none() && has(&s.args, "head") {
        run_head(&mut s, overhead);
    }
    if s.fatal.is_none() && has(&s.args, "dense") {
        run_dense(&mut s, &waves);
    }
    if s.fatal.is_none()
        && !s.out_of_time()
        && let Ok(bw) = measure_bandwidth(&mut s, bandwidth_words)
    {
        s.report["bandwidth_gb_per_s"]["end"] = json!(bw);
    }
    s.report["stopped_by_time_limit"] = json!(s.out_of_time());
    s.report["compile"] = json!({
        "translated": s.kernels.compiler.stats.compiled,
        "from_cache_dir": s.kernels.compiler.stats.disk_hits,
    });
    s.flush();
    let safety_stop = s.aborted.iter().any(|a| {
        a["error"]
            .as_str()
            .is_some_and(|e| e.contains("safety stop"))
    });
    eprintln!(
        "done in {:.0} s, longest submission {:.4} s, {} results, peak {} MiB",
        s.started.elapsed().as_secs_f64(),
        s.gpu.counters.longest_submission_s,
        s.report["results"].as_array().map(|a| a.len()).unwrap_or(0),
        s.ledger.peak >> 20
    );
    if s.fatal.is_some() || safety_stop {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
