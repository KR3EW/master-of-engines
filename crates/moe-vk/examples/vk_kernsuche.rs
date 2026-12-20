//! Kernel search on the target device: every variant of the expert block
//! and of the dense row product, first checked against its CPU twin, then
//! timed in the real shapes with cold data, alternating with the standard
//! kernel (ABAB), for 1, 2, 4 and 8 rows, plus the counter-probes "launch
//! only", "load only" and "compute only". Needs no model file.
//!
//! ```text
//! vk_kernsuche --out kernsuche.json                  # the whole search
//! vk_kernsuche --fill-cache                          # translate every kernel into MOE_VK_CACHE_DIR
//! vk_kernsuche --quick --out quick.json              # small shapes (function test)
//! ```
//!
//! Options: `--out FILE` (JSON report, rewritten after every variant),
//! `--limit-min M` (no new measurement starts after M minutes; default 40),
//! `--families experts,dense,gdp`, `--rows 1,2,4,8`, `--rounds N` (ABAB pairs,
//! default 7), `--pool N` (experts in the cold pool, default 256),
//! `--data dense,skip88` (expert data sets), `--only NAME,..` (variants by
//! name; the standard always runs), `--no-probes`, `--isa-dir DIR` (driver's
//! internal representations of every kernel, if the driver offers them),
//! `--device N`, `--quick`, `--fill-cache`, `--dump-glsl DIR` (write every
//! kernel source and exit), `--experimental` (also the variants that use a
//! device feature the measuring device does not enable: `up-int8dot`).
//!
//! Safety rules (fixed; they can be tightened, not loosened): a submission
//! is only sent if its predicted duration is below 0.1 s, a submission above
//! 0.3 s ends the variant at once, sizes grow by at most a factor of two per
//! step (every variant starts on a fraction of the real size), all buffers
//! together stay below 8 GiB and every buffer below 4 GiB, and every buffer
//! index a kernel computes is replayed on the host and checked against the
//! buffer sizes before the kernel runs.
//!
//! Exit code: 0 done (also when variants failed their check: that is a
//! result), 1 a safety stop or a lost device, 2 no device or no kernels.

use moe_vk::device::PipelineId;
use moe_vk::expert_ref::ExpertShape;
use moe_vk::kernelgen::WeightFormat;
use moe_vk::synth::random_experts;
use moe_vk::variant::dense::{self as vd, DenseVariant};
use moe_vk::variant::expert::{self as ve, ExpertVariant};
use moe_vk::variant::rig::{
    KernelSrc, Ledger, Limits, Mode, Pipelines, Step, Timing, calibrate, median, time_series,
};
use moe_vk::variant::search::{
    self, BANDWIDTH_UNIT_WORDS, DenseRig, ExpertPool, ExpertRig, bandwidth_kernel, bandwidth_steps,
};
use moe_vk::variant::spirv::histogram_json;
use moe_vk::variant::stats::StatsDevice;
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;

struct Args {
    out: PathBuf,
    limit_min: f64,
    families: Vec<String>,
    rows: Vec<u32>,
    rounds: usize,
    pool: u32,
    data: Vec<String>,
    only: Vec<String>,
    probes: bool,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    experimental: bool,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("kernsuche.json"),
        limit_min: 40.0,
        families: list("experts,dense,gdp"),
        rows: vec![1, 2, 4, 8],
        rounds: 7,
        pool: 256,
        data: list("dense,skip88"),
        only: Vec::new(),
        probes: true,
        isa_dir: None,
        device: std::env::var("MOE_VK_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok()),
        quick: false,
        fill_cache: false,
        dump_glsl: None,
        experimental: false,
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
            "--rows" => {
                a.rows = list(&value("--rows")?)
                    .iter()
                    .map(|s| {
                        s.parse::<u32>()
                            .map_err(|_| "--rows: not a number".to_string())
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--rounds" => a.rounds = num(value("--rounds")?, "--rounds")? as usize,
            "--pool" => a.pool = num(value("--pool")?, "--pool")? as u32,
            "--data" => a.data = list(&value("--data")?),
            "--only" => a.only = list(&value("--only")?),
            "--no-probes" => a.probes = false,
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--fill-cache" => a.fill_cache = true,
            "--experimental" => a.experimental = true,
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--help" | "-h" => {
                return Err("see the module documentation at the top of vk_kernsuche.rs".into());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    a.rows.sort_unstable();
    a.rows.dedup();
    if a.rows.iter().any(|r| ![1, 2, 4, 8].contains(r)) {
        return Err("--rows: only 1, 2, 4, 8".into());
    }
    if a.rows.first() != Some(&1) {
        // Sizes grow by a factor of two per step, starting at one row.
        return Err("--rows must start at 1".into());
    }
    if a.rounds == 0 || a.rounds > 20 || a.pool < 16 || a.limit_min <= 0.0 {
        return Err("--rounds 1..=20, --pool at least 16, --limit-min positive".into());
    }
    Ok(a)
}

/// Shapes of the search.
struct Forms {
    expert: ExpertShape,
    pool: u32,
    dense: Vec<(&'static str, &'static str, u32, u32)>,
    bandwidth_words: u64,
}

fn forms(a: &Args) -> Forms {
    if a.quick {
        Forms {
            expert: ExpertShape {
                latent: 256,
                hidden: 1024,
                top_k: 10,
            },
            pool: 24,
            dense: vec![
                ("dense", "rumpf-klein", 1024, 768),
                ("gdp", "gdp-klein", 2048, 768),
            ],
            bandwidth_words: 16 << 20,
        }
    } else {
        let g = moe_twin::trunk::GdpShape::NANO;
        Forms {
            expert: ExpertShape {
                latent: 768,
                hidden: 4096,
                top_k: 10,
            },
            pool: a.pool,
            dense: vec![
                ("dense", "rumpf-9216x3072", 9216, 3072),
                ("gdp", "gdp-proj", g.proj_rows(), 3072),
            ],
            bandwidth_words: 256 << 20,
        }
    }
}

fn wanted(a: &Args, name: &str) -> bool {
    name == "std" || a.only.is_empty() || a.only.iter().any(|o| o == name)
}

/// Every kernel the search would build (for the cache and the statistics).
fn all_kernels(a: &Args, f: &Forms) -> Vec<KernelSrc> {
    let mut out = vec![bandwidth_kernel()];
    let mut seen = std::collections::HashSet::new();
    seen.insert(out[0].id.clone());
    let mut push = |k: KernelSrc, out: &mut Vec<KernelSrc>| {
        if seen.insert(k.id.clone()) {
            out.push(k);
        }
    };
    if a.families.iter().any(|x| x == "experts") {
        for (name, v) in ExpertVariant::catalogue() {
            if !wanted(a, name) || v.check(f.expert).is_err() {
                continue;
            }
            for &r in &a.rows {
                for skip in [false, true] {
                    for mode in Mode::ALL {
                        if let Ok(ks) = ve::kernels(v, f.expert, r, skip, mode) {
                            for k in ks {
                                push(k, &mut out);
                            }
                        }
                    }
                }
            }
        }
    }
    for (family, _, _, cols) in &f.dense {
        if !a.families.iter().any(|x| x == family) {
            continue;
        }
        for (name, v) in DenseVariant::catalogue() {
            if !wanted(a, name) {
                continue;
            }
            for &r in &a.rows {
                for mode in Mode::ALL {
                    if let Ok(k) = vd::kernel(v, WeightFormat::FP8, *cols, r, mode) {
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
    let f = forms(a);
    let all = all_kernels(a, &f);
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
    ledger: Ledger,
    stats: Option<StatsDevice>,
    started: Instant,
    report: Value,
    kernel_info: BTreeMap<String, Value>,
    bandwidth: f64,
    fatal: Option<String>,
    aborted: Vec<Value>,
    limits: Limits,
    longest_seen: f64,
    longest_at: String,
}

impl Search {
    fn out_of_time(&self) -> bool {
        self.started.elapsed().as_secs_f64() > self.args.limit_min * 60.0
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

    fn flush(&mut self) {
        self.report["kernels"] = json!(self.kernel_info);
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
        // Which step set a new longest submission.
        let longest = self.gpu.counters.longest_submission_s;
        if longest > self.longest_seen {
            self.longest_seen = longest;
            self.longest_at = format!(
                "{}/{}/r{}/{}",
                r["family"].as_str().unwrap_or("?"),
                r["data"].as_str().unwrap_or("-"),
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
        lost
    }
}

/// ABAB timing of the standard and a variant. Returns (standard, variant).
fn abab(
    s: &mut Search,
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
    for _ in 0..s.args.rounds {
        let a = time_series(&mut s.gpu, std_pipes, n_std, 1, std_make)?;
        let b = time_series(&mut s.gpu, var_pipes, n_var, 1, var_make)?;
        ts.per_pass_s.extend(a.per_pass_s);
        tv.per_pass_s.extend(b.per_pass_s);
        ts.longest_s = ts.longest_s.max(a.longest_s);
        tv.longest_s = tv.longest_s.max(b.longest_s);
    }
    Ok((ts, tv))
}

/// Workgroups and lanes of every dispatch of a pass.
fn dispatch_info(steps: &[Step], srcs: &[KernelSrc]) -> Value {
    let lanes = |k: &KernelSrc| -> u64 {
        k.glsl
            .lines()
            .find_map(|l| l.strip_prefix("#define LS "))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    };
    json!(
        steps
            .iter()
            .filter_map(|st| match st {
                Step::Dispatch(d) => srcs.get(d.kernel).map(|k| {
                    let groups = u64::from(d.grid[0]) * u64::from(d.grid[1]) * u64::from(d.grid[2]);
                    json!({
                        "kernel": k.id,
                        "workgroups": groups,
                        "lanes_per_group": lanes(k),
                        "lanes": groups * lanes(k),
                    })
                }),
                _ => None,
            })
            .collect::<Vec<_>>()
    )
}

/// The steps of a pass up to and including its `k`-th dispatch.
fn prefix(steps: &[Step], k: usize) -> Vec<Step> {
    let mut out = Vec::new();
    let mut seen = 0;
    for st in steps {
        out.push(st.clone());
        if matches!(st, Step::Dispatch(_)) {
            seen += 1;
            if seen == k {
                break;
            }
        }
    }
    out
}

/// Time of every kernel of a pass, from the times of its prefixes (pass up
/// to the first dispatch, up to the second, ...): differences of medians.
fn kernel_split(
    s: &mut Search,
    pipes: &[PipelineId],
    srcs: &[KernelSrc],
    by_set: &[Vec<Step>],
) -> moe_vk::Result<Value> {
    let n = by_set[0]
        .iter()
        .filter(|st| matches!(st, Step::Dispatch(_)))
        .count();
    let kernels_of: Vec<usize> = by_set[0]
        .iter()
        .filter_map(|st| match st {
            Step::Dispatch(d) => Some(d.kernel),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    let mut prev = 0f64;
    for k in 1..=n {
        let mut make = |i: usize| prefix(&by_set[i % by_set.len()], k);
        let (np, _) = calibrate(&mut s.gpu, pipes, s.limits, &mut make)?;
        let t = time_series(&mut s.gpu, pipes, np, 3, &mut make)?;
        let m = t.median();
        out.push(json!({
            "kernel": srcs.get(kernels_of[k - 1]).map(|x| x.id.clone()),
            "prefix_median_s": m,
            "kernel_s": m - prev,
        }));
        prev = m;
    }
    Ok(json!(out))
}

/// Full passes with the item dispatches limited to 1, 2, 4, 8 and all
/// items: how the time grows with the number of workgroups.
fn items_series(
    s: &mut Search,
    rig: &ExpertRig,
    v: ExpertVariant,
    pipes: &[PipelineId],
) -> moe_vk::Result<Value> {
    let all = rig.sets[0].items.len() as u32;
    let mut out = Vec::new();
    let mut items = 1u32;
    loop {
        let by_set: Vec<Vec<Step>> = (0..rig.sets.len())
            .map(|i| rig.steps(&s.gpu, v, i, Some(items)).map(|x| x.0))
            .collect::<moe_vk::Result<_>>()?;
        let mut make = |i: usize| by_set[i % by_set.len()].clone();
        let (np, _) = calibrate(&mut s.gpu, pipes, s.limits, &mut make)?;
        let t = time_series(&mut s.gpu, pipes, np, 3, &mut make)?;
        out.push(json!({"items": items, "median_s": t.median()}));
        if items >= all {
            break;
        }
        items = (items * 2).min(all);
    }
    Ok(json!(out))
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

/// Size ladder of an expert kernel set: one pass with 1, 2, 4, 8 and all
/// items, each only if twice the previous duration stays below the
/// prediction limit.
fn expert_ladder(
    s: &mut Search,
    rig: &ExpertRig,
    v: ExpertVariant,
    pipes: &[PipelineId],
) -> moe_vk::Result<()> {
    let all = rig.sets[0].items.len() as u32;
    let mut items = 1u32;
    loop {
        let (st, _) = rig.steps(&s.gpu, v, 0, Some(items))?;
        let t = moe_vk::variant::rig::submit(&mut s.gpu, pipes, 1, &mut |_| st.clone())?;
        if items >= all {
            return Ok(());
        }
        if 2.0 * t >= PREDICT_S {
            return Err(Error::Plan(format!(
                "size ladder: {items} items took {t:.4} s; the next step could pass the limit"
            )));
        }
        items = (items * 2).min(all);
    }
}

/// Size ladder of a dense kernel: 1/16 of the matrix rows, doubling.
fn dense_ladder(
    s: &mut Search,
    rig: &DenseRig,
    v: DenseVariant,
    r: u32,
    pipes: &[PipelineId],
) -> moe_vk::Result<()> {
    let rows = rig.matrix.rows;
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

/// Touches a freshly written buffer once from the device (first reads of
/// pages the CPU wrote are slow).
fn touch(s: &mut Search, buf: moe_vk::BufferId) -> moe_vk::Result<()> {
    let k = bandwidth_kernel();
    let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &k)?;
    let words = s.gpu.buffer_bytes(buf)? / 4;
    let ctl = s.ledger.create(&mut s.gpu, 64, true)?;
    let out = s.ledger.create(&mut s.gpu, 4096, false)?;
    // Chunks grow from 1 MiB to 64 MiB, doubling while a submission stays
    // below half the prediction limit.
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

fn run_experts(s: &mut Search, f: &Forms) {
    let shape = f.expert;
    let mut failed_variants: HashMap<(String, String), String> = HashMap::new();
    for data in s.args.data.clone() {
        let (skip, zero) = match data.as_str() {
            "dense" => (false, None),
            "skip88" => (true, Some(0.88)),
            other => {
                eprintln!("unknown expert data set {other}");
                continue;
            }
        };
        if s.out_of_time() || s.fatal.is_some() {
            return;
        }
        eprintln!("experts {data}: generating the pool");
        let distinct = random_experts(shape, 8, 0xE0 + u64::from(skip), zero);
        let pool = match ExpertPool::new(&mut s.gpu, &mut s.ledger, distinct, f.pool) {
            Ok(p) => p,
            Err(e) => {
                s.failed("expert pool", &e);
                return;
            }
        };
        if let Err(e) = touch(s, pool.buffer)
            && s.failed("touch expert pool", &e)
        {
            return;
        }
        for &r in &s.args.rows.clone() {
            if s.out_of_time() || s.fatal.is_some() {
                break;
            }
            let rig = match ExpertRig::new(
                &mut s.gpu,
                &mut s.ledger,
                &pool,
                r,
                32,
                0x1000 + u64::from(r),
                true,
                skip,
            ) {
                Ok(x) => x,
                Err(e) => {
                    s.failed("expert rig", &e);
                    break;
                }
            };
            let mut twins: HashMap<moe_twin::variant::ExpertOrder, (Vec<f32>, f64)> =
                HashMap::new();
            let std_srcs = ve::kernels(ExpertVariant::STD, shape, r, skip, Mode::Full);
            let std_pipes = std_srcs
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|k| search::pipelines(&mut s.gpu, &mut s.kernels, &mut s.pipes, k));
            let (std_srcs, std_pipes) = match (std_srcs, std_pipes) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) => {
                    s.failed("standard expert kernels", &e);
                    rig.free(&mut s.gpu, &mut s.ledger);
                    break;
                }
            };
            s.note_kernels(&std_srcs);
            for (name, v) in ExpertVariant::catalogue() {
                if !wanted(&s.args, name) || v.check_stage(shape, r).is_err() {
                    continue;
                }
                if matches!(
                    v,
                    ExpertVariant::Split {
                        up: ve::Up::Int8,
                        ..
                    }
                ) && !s.args.experimental
                {
                    continue;
                }
                let key = (data.clone(), name.to_string());
                if failed_variants.contains_key(&key) {
                    continue;
                }
                if s.out_of_time() || s.fatal.is_some() {
                    break;
                }
                eprintln!("experts {data} r{r} {name}");
                let label = format!("experts/{data}/r{r}/{name}");
                let exact = v.same_bits_as_standard(shape);
                let order = v.order(shape);
                let mut res = json!({
                    "family": "experts",
                    "shape": shape.name(),
                    "data": data,
                    "rows": r,
                    "variant": name,
                    "same_bits_as_standard": exact,
                    "order": {"up_lanes": order.up_lanes, "down_slice": order.down_slice},
                    "record_bytes_per_pass": rig.record_bytes(0),
                    "items_per_pass": rig.sets[0].items.len(),
                });
                let outcome = (|| -> moe_vk::Result<()> {
                    let srcs = ve::kernels(v, shape, r, skip, Mode::Full)?;
                    let pipes = search::pipelines(&mut s.gpu, &mut s.kernels, &mut s.pipes, &srcs)?;
                    s.note_kernels(&srcs);
                    res["kernels"] = json!(srcs.iter().map(|k| k.id.clone()).collect::<Vec<_>>());
                    // Size ladder at every row stage: 1, 2, 4, 8 items, then all.
                    expert_ladder(s, &rig, v, &pipes)?;
                    let (want, zero_share) = twins
                        .entry(order)
                        .or_insert_with(|| rig.twin(&pool, order))
                        .clone();
                    let c = rig.check(&mut s.gpu, &pipes, v, &want, true)?;
                    res["zero_share"] = json!(zero_share);
                    res["check"] = json!({
                        "values": c.values,
                        "bit_equal": c.bit_equal,
                        "worst_vs_tolerance": c.worst_vs_tol,
                        "ok": c.ok,
                        "spans_checked": c.spans_checked,
                    });
                    if !c.ok {
                        return Err(Error::Check(format!(
                            "{} of {} values with the twin's bits",
                            c.bit_equal, c.values
                        )));
                    }
                    let bytes = rig.record_bytes(0);
                    let rigr = &rig;
                    // The steps of every table set, with their spans checked
                    // here, once.
                    let std_steps: Vec<Vec<Step>> = (0..rigr.sets.len())
                        .map(|i| rigr.steps(&s.gpu, ExpertVariant::STD, i, None).map(|x| x.0))
                        .collect::<moe_vk::Result<_>>()?;
                    let var_steps: Vec<Vec<Step>> = (0..rigr.sets.len())
                        .map(|i| rigr.steps(&s.gpu, v, i, None).map(|x| x.0))
                        .collect::<moe_vk::Result<_>>()?;
                    let nsets = rigr.sets.len();
                    let (ts, tv) = abab(
                        s,
                        &std_pipes,
                        &pipes,
                        &mut |i| std_steps[i % nsets].clone(),
                        &mut |i| var_steps[i % nsets].clone(),
                    )?;
                    res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                    res["timing"] = timing_json(&tv, bytes, s.bandwidth);
                    res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                    res["dispatches"] = dispatch_info(&var_steps[0], &srcs);
                    res["standard_dispatches"] = dispatch_info(&std_steps[0], &std_srcs);
                    res["kernel_split"] = kernel_split(s, &pipes, &srcs, &var_steps)?;
                    if r == s.args.rows[0] {
                        res["items_series"] = items_series(s, &rig, v, &pipes)?;
                    }
                    if s.args.probes {
                        let mut probes = serde_json::Map::new();
                        for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                            let Ok(srcs) = ve::kernels(v, shape, r, skip, mode) else {
                                continue;
                            };
                            let p =
                                search::pipelines(&mut s.gpu, &mut s.kernels, &mut s.pipes, &srcs)?;
                            s.note_kernels(&srcs);
                            expert_ladder(s, &rig, v, &p)?;
                            let mut make = |i: usize| var_steps[i % nsets].clone();
                            let (n, _) = calibrate(&mut s.gpu, &p, s.limits, &mut make)?;
                            let t = time_series(&mut s.gpu, &p, n, 3, &mut make)?;
                            probes.insert(mode.name().into(), timing_json(&t, bytes, s.bandwidth));
                        }
                        res["probes"] = Value::Object(probes);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    res["error"] = json!(e.to_string());
                    failed_variants.insert(key, e.to_string());
                    let fatal = s.failed(&label, &e);
                    s.push_result(res);
                    if fatal {
                        break;
                    }
                    continue;
                }
                s.push_result(res);
            }
            rig.free(&mut s.gpu, &mut s.ledger);
        }
        pool.free(&mut s.gpu, &mut s.ledger);
    }
}

fn run_dense(s: &mut Search, f: &Forms) {
    let format = WeightFormat::FP8;
    let mut failed_variants: HashMap<(String, String), String> = HashMap::new();
    for (family, shape_name, rows, cols) in f.dense.clone() {
        if !s.args.families.iter().any(|x| x == family) {
            continue;
        }
        if s.out_of_time() || s.fatal.is_some() {
            return;
        }
        let one = u64::from(format.row_words(cols)) * 4 * u64::from(rows);
        let copies = (256u64 << 20).div_ceil(one).clamp(2, 16) as u32;
        eprintln!("{family} {shape_name}: {copies} copies of {one} bytes");
        let rig = match DenseRig::new(&mut s.gpu, &mut s.ledger, format, rows, cols, copies, 0xD0) {
            Ok(r) => r,
            Err(e) => {
                s.failed("dense rig", &e);
                return;
            }
        };
        if let Err(e) = touch(s, rig.w)
            && s.failed("touch dense weights", &e)
        {
            return;
        }
        for &r in &s.args.rows.clone() {
            if s.out_of_time() || s.fatal.is_some() {
                break;
            }
            let plain = rig.twin(r, false);
            let fused = rig.twin(r, true);
            let std_pipes =
                vd::kernel(DenseVariant::Std, format, cols, r, Mode::Full).and_then(|k| {
                    s.note_kernels(std::slice::from_ref(&k));
                    search::pipelines(&mut s.gpu, &mut s.kernels, &mut s.pipes, &[k])
                });
            let std_pipes = match std_pipes {
                Ok(p) => p,
                Err(e) => {
                    s.failed("standard dense kernel", &e);
                    break;
                }
            };
            for (name, v) in DenseVariant::catalogue() {
                if !wanted(&s.args, name) {
                    continue;
                }
                let key = (shape_name.to_string(), name.to_string());
                if failed_variants.contains_key(&key) {
                    continue;
                }
                if s.out_of_time() || s.fatal.is_some() {
                    break;
                }
                if v.needs_subgroup_32() && s.gpu.caps().subgroup_size < 32 {
                    continue;
                }
                eprintln!("{family} {shape_name} r{r} {name}");
                let label = format!("{family}/{shape_name}/r{r}/{name}");
                let mut res = json!({
                    "family": family,
                    "shape": format!("{shape_name}/{}", format.name()),
                    "rows": r,
                    "variant": name,
                    "same_bits_as_standard": v.same_bits_as_standard(),
                    "rows_per_group": v.rows_per_group(r),
                    "weight_bytes_per_pass": rig.weight_bytes(),
                });
                let outcome = (|| -> moe_vk::Result<()> {
                    let src = vd::kernel(v, format, cols, r, Mode::Full)?;
                    let pipes = search::pipelines(
                        &mut s.gpu,
                        &mut s.kernels,
                        &mut s.pipes,
                        std::slice::from_ref(&src),
                    )?;
                    s.note_kernels(std::slice::from_ref(&src));
                    res["kernels"] = json!([src.id]);
                    rig.set_rows(&mut s.gpu, r)?;
                    // Size ladder at every row stage: 1/16 of the rows, doubling.
                    dense_ladder(s, &rig, v, r, &pipes)?;
                    let want = if v.same_bits_as_standard() {
                        &plain
                    } else {
                        &fused
                    };
                    let c = rig.check(&mut s.gpu, &pipes, v, r, want)?;
                    res["check"] = json!({
                        "values": c.values,
                        "bit_equal": c.bit_equal,
                        "worst_vs_tolerance": c.worst_vs_tol,
                        "ok": c.ok,
                        "spans_checked": c.spans_checked,
                    });
                    if !c.ok {
                        return Err(Error::Check(format!(
                            "{} of {} values with the twin's bits",
                            c.bit_equal, c.values
                        )));
                    }
                    let nc = rig.copies as usize;
                    let std_steps: Vec<Vec<Step>> = (0..nc)
                        .map(|i| {
                            rig.steps(&s.gpu, DenseVariant::Std, r, i, None)
                                .map(|x| x.0)
                        })
                        .collect::<moe_vk::Result<_>>()?;
                    let var_steps: Vec<Vec<Step>> = (0..nc)
                        .map(|i| rig.steps(&s.gpu, v, r, i, None).map(|x| x.0))
                        .collect::<moe_vk::Result<_>>()?;
                    let bytes = rig.weight_bytes();
                    let (ts, tv) = abab(
                        s,
                        &std_pipes,
                        &pipes,
                        &mut |i| std_steps[i % nc].clone(),
                        &mut |i| var_steps[i % nc].clone(),
                    )?;
                    res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                    res["timing"] = timing_json(&tv, bytes, s.bandwidth);
                    res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                    res["dispatches"] = dispatch_info(&var_steps[0], std::slice::from_ref(&src));
                    if s.args.probes {
                        let mut probes = serde_json::Map::new();
                        for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                            let Ok(src) = vd::kernel(v, format, cols, r, mode) else {
                                continue;
                            };
                            let p = search::pipelines(
                                &mut s.gpu,
                                &mut s.kernels,
                                &mut s.pipes,
                                std::slice::from_ref(&src),
                            )?;
                            s.note_kernels(std::slice::from_ref(&src));
                            dense_ladder(s, &rig, v, r, &p)?;
                            let mut make = |i: usize| var_steps[i % nc].clone();
                            let (n, _) = calibrate(&mut s.gpu, &p, s.limits, &mut make)?;
                            let t = time_series(&mut s.gpu, &p, n, 3, &mut make)?;
                            probes.insert(mode.name().into(), timing_json(&t, bytes, s.bandwidth));
                        }
                        res["probes"] = Value::Object(probes);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    res["error"] = json!(e.to_string());
                    failed_variants.insert(key, e.to_string());
                    let fatal = s.failed(&label, &e);
                    s.push_result(res);
                    if fatal {
                        break;
                    }
                    continue;
                }
                s.push_result(res);
            }
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

/// Best variant per family, data set and row stage: overall, and among the
/// variants with the bits of the standard.
fn summarize(report: &Value) -> Value {
    let mut best: BTreeMap<String, Value> = BTreeMap::new();
    let Some(results) = report["results"].as_array() else {
        return json!({});
    };
    let mut groups: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in results {
        if r.get("error").is_some() || r["timing"].is_null() {
            continue;
        }
        let key = format!(
            "{}/{}/{}/r{}",
            r["family"].as_str().unwrap_or("?"),
            r["shape"].as_str().unwrap_or("?"),
            r["data"].as_str().unwrap_or("-"),
            r["rows"]
        );
        groups.entry(key).or_default().push(r);
    }
    for (key, rs) in groups {
        let pick = |exact_only: bool| {
            rs.iter()
                .filter(|r| !exact_only || r["same_bits_as_standard"].as_bool() == Some(true))
                .max_by(|a, b| {
                    a["speedup"]
                        .as_f64()
                        .unwrap_or(0.0)
                        .total_cmp(&b["speedup"].as_f64().unwrap_or(0.0))
                })
                .map(|r| {
                    json!({
                        "variant": r["variant"],
                        "speedup_vs_standard": r["speedup"],
                        "gb_per_s": r["timing"]["gb_per_s"],
                        "share_of_bandwidth": r["timing"]["share_of_bandwidth"],
                        "standard_gb_per_s": r["standard"]["gb_per_s"],
                    })
                })
        };
        let std_med: Vec<f64> = rs
            .iter()
            .filter_map(|r| r["standard"]["median_s"].as_f64())
            .collect();
        best.insert(
            key,
            json!({
                "best": pick(false),
                "best_same_bits": pick(true),
                "standard_median_s_over_runs": median(&std_med),
            }),
        );
    }
    json!(best)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_kernsuche: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(dir) = &args.dump_glsl {
        let f = forms(&args);
        let _ = std::fs::create_dir_all(dir);
        let all = all_kernels(&args, &f);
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
            eprintln!("vk_kernsuche: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_kernsuche: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = match StatsDevice::open(args.device, args.isa_dir.is_some()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("pipeline statistics unavailable: {e}");
            None
        }
    };
    let f = forms(&args);
    let caps = gpu.caps().clone();
    let report = json!({
        "schema": "moe-kernsuche-1",
        "device": {
            "name": caps.device_name,
            "driver": caps.driver_name,
            "driver_info": caps.driver_info,
            "api_version": format!("{}.{}.{}", caps.api_version.0, caps.api_version.1, caps.api_version.2),
            "subgroup_size": caps.subgroup_size,
            "pipeline_statistics": stats.is_some(),
        },
        "settings": {
            "quick": args.quick,
            "rows": args.rows,
            "rounds": args.rounds,
            "families": args.families,
            "expert_data": args.data,
            "expert_shape": f.expert.name(),
            "expert_pool": f.pool,
            "dense_shapes": f.dense.iter().map(|d| json!({"family": d.0, "name": d.1, "rows": d.2, "cols": d.3})).collect::<Vec<_>>(),
            "probes": args.probes,
            "limit_min": args.limit_min,
            "selection": "every row of a pass chooses the same experts; passes rotate through 32 selections of a pool",
        },
        "results": [],
    });
    let mut s = Search {
        args,
        gpu,
        kernels,
        pipes: Pipelines::default(),
        ledger: Ledger::search(),
        stats,
        started: Instant::now(),
        report,
        kernel_info: BTreeMap::new(),
        bandwidth: 0.0,
        fatal: None,
        aborted: Vec::new(),
        limits: Limits {
            predicted_s: PREDICT_S,
            ..Limits::default()
        },
        longest_seen: 0.0,
        longest_at: String::new(),
    };
    match measure_bandwidth(&mut s, f.bandwidth_words) {
        Ok(bw) => {
            eprintln!("bandwidth: {bw:.1} GB/s");
            s.bandwidth = bw;
            s.report["bandwidth_gb_per_s"] = json!({"start": bw});
        }
        Err(e) => {
            s.failed("bandwidth", &e);
        }
    }
    s.flush();
    if s.fatal.is_none() && s.args.families.iter().any(|x| x == "experts") {
        run_experts(&mut s, &f);
    }
    if s.fatal.is_none() {
        run_dense(&mut s, &f);
    }
    if s.fatal.is_none()
        && !s.out_of_time()
        && let Ok(bw) = measure_bandwidth(&mut s, f.bandwidth_words)
    {
        s.report["bandwidth_gb_per_s"]["end"] = json!(bw);
    }
    s.report["stopped_by_time_limit"] = json!(s.out_of_time());
    s.report["summary"] = summarize(&s.report);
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
