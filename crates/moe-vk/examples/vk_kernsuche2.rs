//! Kernel search, round two: expert-block variants with other record
//! layouts, wide up-projections and grouped down-projections, measured on
//! the target device against the standard block and against the winner of
//! round one, plus load-pattern probes (same bytes, different access, 1 to
//! 10240 waves). Needs no model file.
//!
//! ```text
//! vk_kernsuche2 --out kernsuche2.json                # the whole search
//! vk_kernsuche2 --fill-cache                         # translate every kernel into MOE_VK_CACHE_DIR
//! vk_kernsuche2 --quick --out quick.json             # small shapes (function test)
//! ```
//!
//! Options: `--out FILE` (rewritten after every result), `--limit-min M`
//! (no new measurement after M minutes; default 40), `--rows 1,2,4,8`,
//! `--rounds N` (rounds of the three-way alternation, default 5), `--pool N`
//! (experts per pool and layout, default 96), `--data dense,skip50,skip75,skip88`,
//! `--only NAME,..` (second-round variants by name), `--no-probes`,
//! `--no-patterns`, `--isa-dir DIR`, `--device N`, `--quick`,
//! `--fill-cache`, `--dump-glsl DIR`, `--min-bandwidth GBS` (quiet check:
//! stop before any kernel of the search if the read bandwidth measured at
//! the start is below this, or could not be measured; 0 = off).
//!
//! Safety rules as in round one (fixed): a submission is only sent if its
//! predicted duration is below 0.1 s, one above 0.3 s ends the variant,
//! sizes grow by at most a factor of two per step (size ladder before every
//! row stage, contender and probe), all buffers stay below 8 GiB together
//! and every buffer below 4 GiB, every buffer index of every dispatch is
//! replayed on the host and checked against the buffer sizes before the
//! kernel runs.
//!
//! Exit code: 0 done, 1 a safety stop or a lost device, 2 no device or no
//! kernels.

use moe_twin::variant2::Layout;
use moe_vk::device::PipelineId;
use moe_vk::expert_ref::{ExpertShape, ExpertWeights};
use moe_vk::synth::random_experts;
use moe_vk::variant::expert::{self as ve, ExpertVariant};
use moe_vk::variant::rig::{
    KernelSrc, Ledger, Limits, Mode, Pipelines, Step, Timing, calibrate, submit, time_series,
};
use moe_vk::variant::search::{BANDWIDTH_UNIT_WORDS, bandwidth_kernel, bandwidth_steps, pipelines};
use moe_vk::variant::spirv::histogram_json;
use moe_vk::variant::stats::StatsDevice;
use moe_vk::variant2::expert::{self as v2e, V2};
use moe_vk::variant2::probe::{self, Pattern};
use moe_vk::variant2::search::{Contender, Pool2, Rig2};
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;

struct Args {
    out: PathBuf,
    limit_min: f64,
    rows: Vec<u32>,
    rounds: usize,
    pool: u32,
    data: Vec<String>,
    only: Vec<String>,
    probes: bool,
    patterns: bool,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    min_bandwidth: f64,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("kernsuche2.json"),
        limit_min: 40.0,
        rows: vec![1, 2, 4, 8],
        rounds: 5,
        pool: 96,
        data: list("dense,skip50,skip75,skip88"),
        only: Vec::new(),
        probes: true,
        patterns: true,
        isa_dir: None,
        device: std::env::var("MOE_VK_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok()),
        quick: false,
        fill_cache: false,
        dump_glsl: None,
        min_bandwidth: 0.0,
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
            "--no-patterns" => a.patterns = false,
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--fill-cache" => a.fill_cache = true,
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--min-bandwidth" => {
                a.min_bandwidth = num(value("--min-bandwidth")?, "--min-bandwidth")?
            }
            "--help" | "-h" => {
                return Err("see the module documentation at the top of vk_kernsuche2.rs".into());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    a.rows.sort_unstable();
    a.rows.dedup();
    if a.rows.iter().any(|r| ![1, 2, 4, 8].contains(r)) || a.rows.first() != Some(&1) {
        return Err("--rows: from 1, only 1, 2, 4, 8".into());
    }
    if a.rounds == 0 || a.rounds > 20 || a.pool < 16 || a.limit_min <= 0.0 {
        return Err("--rounds 1..=20, --pool at least 16, --limit-min positive".into());
    }
    for d in &a.data {
        if zero_share(d).is_none() {
            return Err(format!("unknown data set {d}"));
        }
    }
    Ok(a)
}

/// Share of zero intermediate values of a data set (`Some(None)`: dense).
fn zero_share(name: &str) -> Option<Option<f64>> {
    match name {
        "dense" => Some(None),
        "skip50" => Some(Some(0.5)),
        "skip75" => Some(Some(0.75)),
        "skip88" => Some(Some(0.88)),
        _ => None,
    }
}

fn shape_of(a: &Args) -> ExpertShape {
    if a.quick {
        ExpertShape {
            latent: 256,
            hidden: 1024,
            top_k: 10,
        }
    } else {
        ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        }
    }
}

fn wanted(a: &Args, name: &str) -> bool {
    a.only.is_empty() || a.only.iter().any(|o| o == name)
}

/// The round-one variant with `name`.
fn old(name: &str) -> ExpertVariant {
    ExpertVariant::catalogue()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v)
        .unwrap_or(ExpertVariant::STD)
}

/// The winner of round one for a data set (the bar besides the standard).
fn previous_winner(data: &str) -> (&'static str, ExpertVariant) {
    if data == "dense" {
        ("r1:lds-word+slice64-word", old("lds-word+slice64-word"))
    } else {
        ("r1:down-slice128", old("down-slice128"))
    }
}

fn kernels_of(
    c: Contender,
    shape: ExpertShape,
    stage: u32,
    skip: bool,
    mode: Mode,
) -> moe_vk::Result<Vec<KernelSrc>> {
    match c {
        Contender::Old(v) => ve::kernels(v, shape, stage, skip, mode),
        Contender::New(v) => v2e::kernels(v, shape, stage, skip, mode),
    }
}

/// Every kernel the search would build.
fn all_kernels(a: &Args) -> Vec<KernelSrc> {
    let shape = shape_of(a);
    let mut out = vec![bandwidth_kernel()];
    let mut seen: HashSet<String> = out.iter().map(|k| k.id.clone()).collect();
    let mut push = |ks: Vec<KernelSrc>, out: &mut Vec<KernelSrc>| {
        for k in ks {
            if seen.insert(k.id.clone()) {
                out.push(k);
            }
        }
    };
    for p in probe::catalogue() {
        if let Ok(k) = probe::pattern_glsl(p) {
            push(vec![k], &mut out);
        }
    }
    let mut cs: Vec<Contender> = vec![Contender::Old(ExpertVariant::STD)];
    for d in &a.data {
        cs.push(Contender::Old(previous_winner(d).1));
    }
    for (name, v) in V2::catalogue() {
        if wanted(a, name) {
            cs.push(Contender::New(v));
        }
    }
    for c in cs {
        for &r in &a.rows {
            for skip in [false, true] {
                for mode in Mode::ALL {
                    if let Ok(ks) = kernels_of(c, shape, r, skip, mode) {
                        push(ks, &mut out);
                    }
                }
            }
        }
    }
    out
}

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

    fn push(&mut self, key: &str, mut r: Value) {
        let longest = self.gpu.counters.longest_submission_s;
        if longest > self.longest_seen {
            self.longest_seen = longest;
            self.longest_at = format!(
                "{key}/{}/r{}/{}",
                r["data"].as_str().unwrap_or("-"),
                r["rows"],
                r["variant"]
                    .as_str()
                    .or(r["pattern"].as_str())
                    .unwrap_or("?")
            );
            r["set_longest_submission_s"] = json!(longest);
        }
        if let Some(a) = self.report[key].as_array_mut() {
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

    fn pipes_of(&mut self, srcs: &[KernelSrc]) -> moe_vk::Result<Vec<PipelineId>> {
        let p = pipelines(&mut self.gpu, &mut self.kernels, &mut self.pipes, srcs)?;
        self.note_kernels(srcs);
        Ok(p)
    }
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

/// Builds the steps of pass `i`.
type MakeSteps<'a> = &'a mut dyn FnMut(usize) -> Vec<Step>;

/// Round-robin timing of several contenders (A B C A B C ...).
fn alternate(
    s: &mut Search,
    runs: &mut [(&[PipelineId], MakeSteps)],
) -> moe_vk::Result<Vec<Timing>> {
    let mut out = Vec::new();
    for (p, make) in runs.iter_mut() {
        let (n, _) = calibrate(&mut s.gpu, p, s.limits, *make)?;
        out.push(Timing {
            passes: n,
            per_pass_s: Vec::new(),
            longest_s: 0.0,
        });
    }
    for _ in 0..s.args.rounds {
        for (i, (p, make)) in runs.iter_mut().enumerate() {
            let t = time_series(&mut s.gpu, p, out[i].passes, 1, *make)?;
            out[i].per_pass_s.extend(t.per_pass_s);
            out[i].longest_s = out[i].longest_s.max(t.longest_s);
        }
    }
    Ok(out)
}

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
                    json!({"kernel": k.id, "workgroups": groups, "lanes_per_group": lanes(k), "lanes": groups * lanes(k)})
                }),
                _ => None,
            })
            .collect::<Vec<_>>()
    )
}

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

/// Time of every kernel of a pass, from the times of its prefixes.
fn kernel_split(
    s: &mut Search,
    pipes: &[PipelineId],
    srcs: &[KernelSrc],
    by_set: &[Vec<Step>],
) -> moe_vk::Result<Value> {
    let kinds: Vec<usize> = by_set[0]
        .iter()
        .filter_map(|st| match st {
            Step::Dispatch(d) => Some(d.kernel),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    let mut prev = 0f64;
    for k in 1..=kinds.len() {
        let mut make = |i: usize| prefix(&by_set[i % by_set.len()], k);
        let (np, _) = calibrate(&mut s.gpu, pipes, s.limits, &mut make)?;
        let t = time_series(&mut s.gpu, pipes, np, 3, &mut make)?;
        let m = t.median();
        out.push(json!({"kernel": srcs.get(kinds[k - 1]).map(|x| x.id.clone()), "prefix_median_s": m, "kernel_s": m - prev}));
        prev = m;
    }
    Ok(json!(out))
}

/// Size ladder of a contender: one pass with 1, 2, 4, 8, ... items, each
/// only if twice the previous duration stays below the prediction limit.
fn ladder(
    s: &mut Search,
    rig: &Rig2,
    c: Contender,
    pool: moe_vk::BufferId,
    pipes: &[PipelineId],
) -> moe_vk::Result<()> {
    let all = rig.sets[0].items.len() as u32;
    let mut items = 1u32;
    loop {
        let (st, _) = rig.steps(&s.gpu, c, pool, 0, Some(items))?;
        let t = submit(&mut s.gpu, pipes, 1, &mut |_| st.clone())?;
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

/// Whole passes with the item dispatches limited to 1, 2, 4, 8, all items.
fn items_series(
    s: &mut Search,
    rig: &Rig2,
    c: Contender,
    pool: moe_vk::BufferId,
    pipes: &[PipelineId],
) -> moe_vk::Result<Value> {
    let all = rig.sets[0].items.len() as u32;
    let mut out = Vec::new();
    let mut items = 1u32;
    loop {
        let by_set: Vec<Vec<Step>> = (0..rig.sets.len())
            .map(|i| rig.steps(&s.gpu, c, pool, i, Some(items)).map(|x| x.0))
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

fn measure_bandwidth(s: &mut Search, words: u64) -> moe_vk::Result<f64> {
    let k = bandwidth_kernel();
    let p = s.pipes_of(std::slice::from_ref(&k))?[0];
    let ctl = s.ledger.create(&mut s.gpu, 64, true)?;
    let buf = s.ledger.create(&mut s.gpu, words * 4, false)?;
    let out = s.ledger.create(&mut s.gpu, 4096, false)?;
    let r = (|| {
        let mut part = (1u64 << 18).max(BANDWIDTH_UNIT_WORDS).min(words);
        loop {
            let steps = bandwidth_steps(&s.gpu, ctl, buf, out, 0, part)?;
            let t = submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone())?;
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

/// Reads a freshly uploaded buffer once from the device (the first reads of
/// pages the host wrote are slow), in chunks that grow from 1 MiB by at most
/// a factor of two while a submission stays below half the prediction limit.
fn touch(s: &mut Search, buf: moe_vk::BufferId) -> moe_vk::Result<()> {
    let k = bandwidth_kernel();
    let p = s.pipes_of(std::slice::from_ref(&k))?[0];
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
        match submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone()) {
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

/// Load-pattern probes: same bytes (one expert block, 10 experts), different
/// access patterns and wave counts, cold data from a rotating offset.
fn run_patterns(s: &mut Search, shape: ExpertShape) {
    let block_words = u64::from(shape.record_words()) * u64::from(shape.top_k);
    let buf_words = (block_words * 8).next_multiple_of(4);
    let made = (|| -> moe_vk::Result<(moe_vk::BufferId, moe_vk::BufferId)> {
        let buf = s.ledger.create(&mut s.gpu, buf_words * 4, false)?;
        let out = s.ledger.create(&mut s.gpu, 1 << 20, false)?;
        Ok((buf, out))
    })();
    let (buf, out) = match made {
        Ok(x) => x,
        Err(e) => {
            s.failed("pattern buffers", &e);
            return;
        }
    };
    if let Err(e) = touch(s, buf)
        && s.failed("touch pattern buffer", &e)
    {
        return;
    }
    // Every pattern with as many waves as it takes (4 steps per wave), and
    // three patterns over the wave series.
    let mut jobs: Vec<(Pattern, Option<u32>)> =
        probe::catalogue().into_iter().map(|p| (p, None)).collect();
    for p in [
        Pattern::Coal128 { inflight: 4 },
        Pattern::Pair256 { inflight: 2 },
        Pattern::LaneRun {
            run: 96,
            inflight: 1,
        },
    ] {
        for w in probe::WAVES {
            jobs.push((p, Some(w)));
        }
    }
    for (p, waves) in jobs {
        if s.out_of_time() || s.fatal.is_some() {
            break;
        }
        let step = u64::from(p.step_words());
        let groups = waves.unwrap_or_else(|| (block_words / (4 * step)).max(1) as u32);
        let mut res = json!({"pattern": p.name(), "workgroups": groups, "series": waves.is_some()});
        if step * u64::from(groups) > block_words {
            res["skipped"] = json!("more workgroups than steps in one block");
            s.push("patterns", res);
            continue;
        }
        let outcome = (|| -> moe_vk::Result<()> {
            let k = probe::pattern_glsl(p)?;
            let pl = s.pipes_of(std::slice::from_ref(&k))?;
            // Size ladder: 1/16 of the block, doubling.
            let mut words = (block_words / 16).max(step * u64::from(groups));
            loop {
                let (st, _) = probe::pattern_steps(&s.gpu, p, buf, out, 0, words, groups)?;
                let t = submit(&mut s.gpu, &pl, 1, &mut |_| st.clone())?;
                if words >= block_words || 2.0 * t >= PREDICT_S {
                    break;
                }
                words = (words * 2).min(block_words);
            }
            let rot = (buf_words - words) / 4 * 4;
            let mut sets = Vec::new();
            let mut total = 0;
            for i in 0..8u64 {
                let first = if rot == 0 {
                    0
                } else {
                    (i * words) % rot / 4 * 4
                };
                let (st, t) = probe::pattern_steps(&s.gpu, p, buf, out, first, words, groups)?;
                total = t;
                sets.push(st);
            }
            let mut make = |i: usize| sets[i % sets.len()].clone();
            let (n, _) = calibrate(&mut s.gpu, &pl, s.limits, &mut make)?;
            let t = time_series(&mut s.gpu, &pl, n, 5, &mut make)?;
            res["bytes"] = json!(total * 4);
            res["timing"] = timing_json(&t, total * 4, s.bandwidth);
            Ok(())
        })();
        if let Err(e) = outcome {
            res["error"] = json!(e.to_string());
            if s.failed(&format!("pattern {}", p.name()), &e) {
                s.push("patterns", res);
                break;
            }
        }
        eprintln!(
            "pattern {} x{groups}: {}",
            p.name(),
            res["timing"]["gb_per_s"]
        );
        s.push("patterns", res);
    }
    s.ledger.destroy(&mut s.gpu, buf);
    s.ledger.destroy(&mut s.gpu, out);
}

struct Entry {
    name: String,
    c: Contender,
    pipes: Vec<PipelineId>,
    srcs: Vec<KernelSrc>,
    pool: moe_vk::BufferId,
    steps: Vec<Vec<Step>>,
}

/// Prepares a contender: pipelines, ladder, bit check against the twin,
/// steps of every table set. Returns the entry and the check as JSON.
#[allow(clippy::too_many_arguments)]
fn prepare(
    s: &mut Search,
    rig: &Rig2,
    name: &str,
    c: Contender,
    pool: moe_vk::BufferId,
    skip: bool,
    distinct: &[ExpertWeights],
    twins: &mut HashMap<moe_twin::variant2::Order2, (Vec<f32>, f64)>,
) -> moe_vk::Result<(Entry, Value)> {
    let shape = rig.shape;
    let srcs = kernels_of(c, shape, rig.stage, skip, Mode::Full)?;
    let pipes = s.pipes_of(&srcs)?;
    ladder(s, rig, c, pool, &pipes)?;
    let order = c.order(shape);
    let (want, zero) = twins
        .entry(order)
        .or_insert_with(|| rig.twin(distinct, order))
        .clone();
    let chk = rig.check(&mut s.gpu, &pipes, c, pool, &want)?;
    let cj = json!({
        "values": chk.values,
        "bit_equal": chk.bit_equal,
        "ok": chk.ok(),
        "spans_checked": chk.spans_checked,
        "zero_share": zero,
    });
    if !chk.ok() {
        return Err(Error::Check(format!(
            "{name}: {} of {} values with the twin's bits",
            chk.bit_equal, chk.values
        )));
    }
    let steps: Vec<Vec<Step>> = (0..rig.sets.len())
        .map(|i| rig.steps(&s.gpu, c, pool, i, None).map(|x| x.0))
        .collect::<moe_vk::Result<_>>()?;
    Ok((
        Entry {
            name: name.to_string(),
            c,
            pipes,
            srcs,
            pool,
            steps,
        },
        cj,
    ))
}

fn run_experts(s: &mut Search) {
    let shape = shape_of(&s.args);
    let n_pool = if s.args.quick { 24 } else { s.args.pool };
    for data in s.args.data.clone() {
        if s.out_of_time() || s.fatal.is_some() {
            return;
        }
        let zero = zero_share(&data).flatten();
        let skip = zero.is_some();
        eprintln!("experts {data}: pools");
        let distinct = random_experts(shape, 8, 0xE2 + (zero.unwrap_or(0.0) * 100.0) as u64, zero);
        // Layout groups: the standard pool stays, one pool of the group's
        // layout next to it (memory: two pools at a time).
        let mut layouts: Vec<Layout> = Vec::new();
        for (name, v) in V2::catalogue() {
            if wanted(&s.args, name)
                && !layouts.contains(&v.layout)
                && v.layout.check(shape).is_ok()
            {
                layouts.push(v.layout);
            }
        }
        let std_pool = match Pool2::new(&mut s.gpu, &mut s.ledger, &distinct, n_pool, Layout::STD) {
            Ok(p) => p,
            Err(e) => {
                s.failed("pool std", &e);
                return;
            }
        };
        if let Err(e) = touch(s, std_pool.buffer)
            && s.failed("touch pool std", &e)
        {
            return;
        }
        let (prev_name, prev) = previous_winner(&data);
        let mut twins: HashMap<u32, HashMap<moe_twin::variant2::Order2, (Vec<f32>, f64)>> =
            HashMap::new();
        let first_group = layouts.first().copied();
        for lay in layouts {
            if s.out_of_time() || s.fatal.is_some() {
                break;
            }
            let group_pool = if lay == Layout::STD {
                None
            } else {
                match Pool2::new(&mut s.gpu, &mut s.ledger, &distinct, n_pool, lay) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        if s.failed(&format!("pool {}", lay.name()), &e) {
                            break;
                        }
                        continue;
                    }
                }
            };
            if let Some(p) = &group_pool
                && let Err(e) = touch(s, p.buffer)
                && s.failed(&format!("touch pool {}", lay.name()), &e)
            {
                break;
            }
            let lay_buf = group_pool
                .as_ref()
                .map(|p| p.buffer)
                .unwrap_or(std_pool.buffer);
            for &r in &s.args.rows.clone() {
                if s.out_of_time() || s.fatal.is_some() {
                    break;
                }
                let rig = match Rig2::new(
                    &mut s.gpu,
                    &mut s.ledger,
                    shape,
                    n_pool,
                    r,
                    32,
                    0x2000 + u64::from(r),
                    true,
                    skip,
                ) {
                    Ok(x) => x,
                    Err(e) => {
                        s.failed("rig", &e);
                        break;
                    }
                };
                let bytes = rig.record_bytes(0);
                let std_buf = std_pool.buffer;
                // The two bars.
                let mut bars = Vec::new();
                for (name, c) in [
                    ("std", Contender::Old(ExpertVariant::STD)),
                    (prev_name, Contender::Old(prev)),
                ] {
                    match prepare(
                        s,
                        &rig,
                        name,
                        c,
                        std_buf,
                        skip,
                        &distinct,
                        twins.entry(r).or_default(),
                    ) {
                        Ok((e, _)) => bars.push(e),
                        Err(e) => {
                            s.failed(&format!("experts/{data}/r{r}/{name}"), &e);
                        }
                    }
                }
                if bars.len() < 2 || s.fatal.is_some() {
                    rig.free(&mut s.gpu, &mut s.ledger);
                    break;
                }
                for (name, v) in V2::catalogue() {
                    if !wanted(&s.args, name) || v.layout != lay || v.check(shape, r).is_err() {
                        continue;
                    }
                    if s.out_of_time() || s.fatal.is_some() {
                        break;
                    }
                    eprintln!("experts {data} r{r} {name}");
                    let order = v.order(shape);
                    let mut res = json!({
                        "family": "experts",
                        "shape": shape.name(),
                        "data": data,
                        "rows": r,
                        "variant": name,
                        "layout": v.layout.name(),
                        "generation": order.generation(shape.hidden),
                        "same_bits_as_standard": order == moe_twin::variant2::Order2::standard(shape.hidden),
                        "record_bytes_per_pass": bytes,
                        "items_per_pass": rig.sets[0].items.len(),
                        "bars": [bars[0].name.clone(), bars[1].name.clone()],
                    });
                    let c = Contender::New(v);
                    let outcome = (|| -> moe_vk::Result<()> {
                        let (e, cj) = prepare(
                            s,
                            &rig,
                            name,
                            c,
                            lay_buf,
                            skip,
                            &distinct,
                            twins.entry(r).or_default(),
                        )?;
                        res["check"] = cj;
                        res["kernels"] =
                            json!(e.srcs.iter().map(|k| k.id.clone()).collect::<Vec<_>>());
                        let n0 = bars[0].steps.len();
                        let (b0, b1) = (&bars[0], &bars[1]);
                        let ts = alternate(
                            s,
                            &mut [
                                (&b0.pipes, &mut |i: usize| b0.steps[i % n0].clone()),
                                (&b1.pipes, &mut |i: usize| b1.steps[i % n0].clone()),
                                (&e.pipes, &mut |i: usize| e.steps[i % n0].clone()),
                            ],
                        )?;
                        res["standard"] = timing_json(&ts[0], bytes, s.bandwidth);
                        res["previous"] = timing_json(&ts[1], bytes, s.bandwidth);
                        res["timing"] = timing_json(&ts[2], bytes, s.bandwidth);
                        res["speedup"] = json!(ts[0].median() / ts[2].median().max(1e-12));
                        res["speedup_vs_previous"] =
                            json!(ts[1].median() / ts[2].median().max(1e-12));
                        res["dispatches"] = dispatch_info(&e.steps[0], &e.srcs);
                        res["kernel_split"] = kernel_split(s, &e.pipes, &e.srcs, &e.steps)?;
                        if r == 1 {
                            res["items_series"] = items_series(s, &rig, c, e.pool, &e.pipes)?;
                        }
                        if s.args.probes {
                            let mut probes = serde_json::Map::new();
                            for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                                let Ok(srcs) = kernels_of(c, shape, r, skip, mode) else {
                                    continue;
                                };
                                let p = s.pipes_of(&srcs)?;
                                ladder(s, &rig, c, e.pool, &p)?;
                                let mut make = |i: usize| e.steps[i % n0].clone();
                                let (n, _) = calibrate(&mut s.gpu, &p, s.limits, &mut make)?;
                                let t = time_series(&mut s.gpu, &p, n, 3, &mut make)?;
                                probes.insert(
                                    mode.name().into(),
                                    timing_json(&t, bytes, s.bandwidth),
                                );
                            }
                            res["probes"] = Value::Object(probes);
                        }
                        Ok(())
                    })();
                    if let Err(e) = outcome {
                        res["error"] = json!(e.to_string());
                        let fatal = s.failed(&format!("experts/{data}/r{r}/{name}"), &e);
                        s.push("results", res);
                        if fatal {
                            break;
                        }
                        continue;
                    }
                    s.push("results", res);
                }
                // The split of the two bars, once per row stage (first group).
                for b in &bars {
                    if first_group != Some(lay) || s.out_of_time() || s.fatal.is_some() {
                        break;
                    }
                    let mut res = json!({"family": "experts-bar", "data": data, "rows": r, "variant": b.name});
                    match kernel_split(s, &b.pipes, &b.srcs, &b.steps) {
                        Ok(v) => res["kernel_split"] = v,
                        Err(e) => {
                            res["error"] = json!(e.to_string());
                            s.failed("bar split", &e);
                        }
                    }
                    let _ = b.c;
                    s.push("results", res);
                }
                rig.free(&mut s.gpu, &mut s.ledger);
            }
            if let Some(p) = group_pool {
                p.free(&mut s.gpu, &mut s.ledger);
            }
        }
        std_pool.free(&mut s.gpu, &mut s.ledger);
    }
}

/// Best variant per data set and row stage, overall and among those with
/// the order of round one's winner.
fn summarize(report: &Value) -> Value {
    let mut groups: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in report["results"].as_array().into_iter().flatten() {
        if r["family"] != "experts" || r.get("error").is_some() || r["timing"].is_null() {
            continue;
        }
        groups
            .entry(format!(
                "{}/r{}",
                r["data"].as_str().unwrap_or("?"),
                r["rows"]
            ))
            .or_default()
            .push(r);
    }
    let mut out = BTreeMap::new();
    for (k, rs) in groups {
        let best = rs.iter().min_by(|a, b| {
            a["timing"]["median_s"]
                .as_f64()
                .unwrap_or(f64::MAX)
                .total_cmp(&b["timing"]["median_s"].as_f64().unwrap_or(f64::MAX))
        });
        out.insert(
            k,
            best.map(|r| {
                json!({
                    "variant": r["variant"],
                    "generation": r["generation"],
                    "median_s": r["timing"]["median_s"],
                    "gb_per_s": r["timing"]["gb_per_s"],
                    "share_of_bandwidth": r["timing"]["share_of_bandwidth"],
                    "speedup": r["speedup"],
                    "speedup_vs_previous": r["speedup_vs_previous"],
                })
            }),
        );
    }
    json!(out)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_kernsuche2: {e}");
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
        let Some(dir) = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty()) else {
            eprintln!("--fill-cache needs MOE_VK_CACHE_DIR");
            return ExitCode::from(2);
        };
        let mut kernels = Kernels::new(Some(PathBuf::from(dir)));
        let all = all_kernels(&args);
        let mut failed = 0;
        for k in &all {
            if let Err(e) = kernels.compiler.spirv(&k.glsl) {
                eprintln!("{}: {e}", k.id);
                failed += 1;
            }
        }
        let st = kernels.compiler.stats;
        println!(
            "{} kernels: {} translated, {} from the cache, {} failed",
            all.len(),
            st.compiled,
            st.disk_hits,
            failed
        );
        return if failed > 0 {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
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
            eprintln!("vk_kernsuche2: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_kernsuche2: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = match StatsDevice::open(args.device, args.isa_dir.is_some()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("pipeline statistics unavailable: {e}");
            None
        }
    };
    let shape = shape_of(&args);
    let caps = gpu.caps().clone();
    let report = json!({
        "schema": "moe-kernsuche-2",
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
            "expert_data": args.data,
            "expert_shape": shape.name(),
            "pool_per_layout": if args.quick { 24 } else { args.pool },
            "probes": args.probes,
            "patterns": args.patterns,
            "limit_min": args.limit_min,
            "selection": "every row of a pass chooses the same experts; passes rotate through 32 selections of a pool",
            "bars": "every variant is timed in turn with the standard block and with the round-one winner of its data set",
        },
        "patterns": [],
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
            target_s: 0.012,
            ..Limits::default()
        },
        longest_seen: 0.0,
        longest_at: String::new(),
    };
    let bw_words = if s.args.quick {
        16u64 << 20
    } else {
        256u64 << 20
    };
    match measure_bandwidth(&mut s, bw_words) {
        Ok(bw) => {
            eprintln!("bandwidth: {bw:.1} GB/s");
            s.bandwidth = bw;
            s.report["bandwidth_gb_per_s"] = json!({"start": bw});
        }
        Err(e) => {
            s.failed("bandwidth", &e);
        }
    }
    if s.args.min_bandwidth > 0.0 && s.bandwidth < s.args.min_bandwidth {
        s.fatal = Some(format!(
            "device not quiet: read bandwidth {:.1} GB/s below {:.1} GB/s",
            s.bandwidth, s.args.min_bandwidth
        ));
        eprintln!("{}", s.fatal.as_deref().unwrap_or(""));
    }
    s.flush();
    if s.fatal.is_none() {
        run_experts(&mut s);
    }
    if s.fatal.is_none() && s.args.patterns {
        run_patterns(&mut s, shape);
    }
    if s.fatal.is_none()
        && !s.out_of_time()
        && let Ok(bw) = measure_bandwidth(&mut s, bw_words)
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
