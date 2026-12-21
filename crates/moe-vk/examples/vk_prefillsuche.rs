//! Kernel search of the prefill path on the target device: every variant of
//! the tiled products (dense rows, grouped experts up and down) of both
//! kernel families, first checked against its twin, then timed in the real
//! shapes for chunks of 512, 2,048 and 4,096 rows, in turns with the kernel
//! the prefill path uses today. Needs no model file.
//!
//! ```text
//! vk_prefillsuche --out prefillsuche.json             # the whole search
//! vk_prefillsuche --fill-cache                        # translate every kernel into MOE_VK_CACHE_DIR
//! vk_prefillsuche --quick --out quick.json            # small shapes (function test)
//! ```
//!
//! Options: `--out FILE` (JSON report, rewritten after every result),
//! `--limit-min M` (no new measurement after M minutes; default 30),
//! `--chunks 512,2048,4096`, `--experts N` (expert pool, default 512),
//! `--skew S` (uneven choice of experts, default 0.3), `--families f1,f2`,
//! `--kinds dense,up,down`, `--rounds N` (turns, default 3), `--only NAME,..`
//! (variants by name; today's kernel always runs), `--isa-dir DIR` (driver's
//! statistics and internal representations of every kernel), `--device N`,
//! `--quick`, `--fill-cache`, `--dump-glsl DIR`, `--round 2` (the second
//! family's round-2 variants: the round-1 winners as references),
//! `--round 3` (experts only: the bit decode of the weights), `--round 4`
//! (first family, dense: bit-equal variants around `c-64x64-4x4-g8`),
//! `--probe-only` (only the peak and the probe of the matrix instruction),
//! `--probe-bits` (only the peak and the bit-pattern probe: chosen products,
//! repeats, reverse order), `--min-bandwidth G` (quiet
//! check: the search ends before its first kernel if the read bandwidth
//! measured at the start is below G GB/s).
//!
//! Safety rules (fixed; they can be tightened, not loosened): a submission
//! above 0.3 s ends the variant at once (the device stops it), a submission
//! is only sent if twice the previous one of the same series stays below
//! 0.1 s, so sizes grow by at most a factor of two per step (every series
//! starts with one tile), all buffers together stay below 12 GiB (6 GiB per
//! family) and every buffer below 4 GiB, every buffer range a dispatch
//! touches is computed on the host and checked against the buffer sizes
//! before it runs, and no new measurement starts after the time limit.
//! Kernels of the second family start on the smallest sizes.
//!
//! Exit code: 0 done (also when variants failed their check: that is a
//! result), 1 a safety stop or a lost device, 2 no device or no kernels.

use moe_twin::pvariant::{ActSplit, WmmaModel};
use moe_vk::expert_ref::{ExpertShape, ExpertWeights};
use moe_vk::prefill::bench::HostRoutes;
use moe_vk::pvariant::dev::{F16Device, F16Dispatch};
use moe_vk::pvariant::f16::{self as pf16, ActSrc, F16Kind, F16Variant, WeightSrc};
use moe_vk::pvariant::f32::{self as pf32, Class, DownVariant, ProdVariant};
use moe_vk::pvariant::rig::{self as prig, DenseForm, DenseRig, ExpertRig};
use moe_vk::variant::rig::{KernelSrc, Ledger, Pipelines, Step, check_spans, median, submit};
use moe_vk::variant::spirv::histogram_json;
use moe_vk::variant::stats::StatsDevice;
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;
const TARGET_S: f64 = 0.02;
const FAMILY_BYTES: u64 = 6 << 30;
const SCRATCH_WORDS: u64 = 32 << 20;
/// Multiply-adds per token of Mistral 5 Nano: dense trunk, routed experts.
const NANO_DENSE_MAC: f64 = 3.39e9;
const NANO_EXPERT_MAC: f64 = 1.76e9;

struct Args {
    out: PathBuf,
    limit_min: f64,
    chunks: Vec<u32>,
    experts: u32,
    skew: f64,
    families: Vec<String>,
    kinds: Vec<String>,
    rounds: usize,
    only: Vec<String>,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    min_bandwidth: f64,
    round: u32,
    probe_only: bool,
    probe_bits: bool,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("prefillsuche.json"),
        limit_min: 30.0,
        chunks: vec![512, 2048, 4096],
        experts: 512,
        skew: 0.3,
        families: list("f1,f2"),
        kinds: list("dense,up,down"),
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
        round: 1,
        probe_only: false,
        probe_bits: false,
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
                    .map(|s| {
                        s.parse::<u32>()
                            .map_err(|_| "--chunks: not a number".to_string())
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--experts" => a.experts = num(value("--experts")?, "--experts")? as u32,
            "--skew" => a.skew = num(value("--skew")?, "--skew")?,
            "--families" => a.families = list(&value("--families")?),
            "--kinds" => a.kinds = list(&value("--kinds")?),
            "--rounds" => a.rounds = num(value("--rounds")?, "--rounds")? as usize,
            "--only" => a.only = list(&value("--only")?),
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--round" => a.round = num(value("--round")?, "--round")? as u32,
            "--probe-bits" => {
                a.probe_bits = true;
                a.probe_only = true;
                a.round = a.round.max(2);
                a.families = vec!["f2".into()];
            }
            "--probe-only" => {
                a.probe_only = true;
                a.round = a.round.max(2);
                a.families = vec!["f2".into()];
            }
            "--min-bandwidth" => {
                a.min_bandwidth = num(value("--min-bandwidth")?, "--min-bandwidth")?
            }
            "--fill-cache" => a.fill_cache = true,
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--help" | "-h" => {
                return Err("see the module documentation at the top of vk_prefillsuche.rs".into());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    a.chunks.sort_unstable();
    a.chunks.dedup();
    if a.chunks.is_empty() || a.chunks.iter().any(|c| *c < 16 || *c > 4096) {
        return Err("--chunks: 16..=4096".into());
    }
    if a.rounds == 0 || a.rounds > 20 || a.experts < 16 || a.experts > 512 || a.limit_min <= 0.0 {
        return Err("--rounds 1..=20, --experts 16..=512, --limit-min positive".into());
    }
    if !(0.0..=2.0).contains(&a.skew) {
        return Err("--skew 0..=2".into());
    }
    Ok(a)
}

/// Shapes of the search.
struct Forms {
    dense: Vec<DenseForm>,
    expert: ExpertShape,
}

fn forms(a: &Args) -> Forms {
    if a.quick {
        let d = prig::dense_forms();
        Forms {
            dense: vec![
                DenseForm {
                    name: "rumpf-klein",
                    rows: 1024,
                    cols: 768,
                    ..d[0]
                },
                DenseForm {
                    name: "gdp-klein",
                    rows: 1000,
                    cols: 768,
                    ..d[1]
                },
            ],
            expert: ExpertShape {
                latent: 256,
                hidden: 1024,
                top_k: 10,
            },
        }
    } else {
        Forms {
            dense: prig::dense_forms(),
            expert: ExpertShape {
                latent: 768,
                hidden: 4096,
                top_k: 10,
            },
        }
    }
}

fn wanted(a: &Args, name: &str) -> bool {
    name == "std" || a.only.is_empty() || a.only.iter().any(|o| o == name)
}

/// A kernel of the first family.
#[derive(Clone, Copy)]
enum K1 {
    Dense(Option<ProdVariant>),
    Up(Option<ProdVariant>),
    Down(Option<DownVariant>),
}

impl K1 {
    fn name(&self) -> &'static str {
        match self {
            K1::Dense(v) | K1::Up(v) => v.map_or("std", |v| v.name),
            K1::Down(v) => v.map_or("std", |v| v.name),
        }
    }
    fn class(&self) -> Class {
        match self {
            K1::Dense(v) | K1::Up(v) => v.map_or(Class::BitEqual, |v| v.class),
            K1::Down(v) => v.map_or(Class::BitEqual, |v| v.class),
        }
    }
    /// Matrix rows and activation rows per workgroup.
    fn tile(&self) -> (u32, u32) {
        match self {
            K1::Dense(v) => prig::dense_tile(v.as_ref()),
            K1::Up(v) => v.map_or((64, 16), |v| (v.tm, v.tn)),
            K1::Down(v) => v.map_or((prig::STD_DOWN.0, prig::STD_DOWN.1), |v| (v.tm, v.tn)),
        }
    }
}

/// Every first-family kernel of a kind, fitted to the device's workgroup
/// memory (columns per stage and staged blocks halved where needed; the
/// order of summation does not depend on them).
fn k1_list(a: &Args, kind: &str, lds: u32) -> Vec<K1> {
    let mut out = Vec::new();
    match kind {
        "dense" => {
            out.push(K1::Dense(None));
            let list = if a.round == 4 {
                pf32::dense_variants_r4()
            } else {
                pf32::dense_variants()
            };
            for v in list {
                if wanted(a, v.name) && v.shared_bytes() <= lds {
                    out.push(K1::Dense(Some(v)));
                }
            }
        }
        "up" => {
            out.push(K1::Up(None));
            for mut v in pf32::up_variants() {
                while v.shared_bytes() > lds && v.kb > 1 {
                    v.kb /= 2;
                }
                if wanted(a, v.name) && v.shared_bytes() <= lds {
                    out.push(K1::Up(Some(v)));
                }
            }
        }
        _ => {
            out.push(K1::Down(None));
            for mut v in pf32::down_variants() {
                while v.shared_bytes() > lds && v.cs > 16 {
                    v.cs /= 2;
                }
                if wanted(a, v.name) && v.shared_bytes() <= lds {
                    out.push(K1::Down(Some(v)));
                }
            }
        }
    }
    out
}

fn k1_src(k: &K1, f: &Forms, form: Option<&DenseForm>) -> moe_vk::Result<KernelSrc> {
    match k {
        K1::Dense(v) => prig::dense_kernel(
            form.ok_or_else(|| Error::Plan("dense kernel without a form".into()))?,
            v.as_ref(),
        ),
        K1::Up(v) => prig::up_kernel(&f.expert, v.as_ref()),
        K1::Down(v) => prig::down_kernel(&f.expert, v.as_ref()),
    }
}

/// Every second-family kernel of a kind.
fn k2_list(a: &Args, kind: &str) -> Vec<F16Variant> {
    let vs = match (kind == "dense", a.round) {
        (true, 2) => pf16::dense_variants_r2(),
        (false, 2) => pf16::expert_variants_r2(),
        (true, 3) => vec![pf16::START],
        (false, 3) => pf16::expert_variants_r3(),
        (true, _) => pf16::dense_variants(),
        (false, _) => pf16::expert_variants(),
    };
    vs.into_iter()
        .filter(|v| v.name == pf16::START.name || v.name == "e16" || wanted(a, v.name))
        .collect()
}

fn k2_kind(kind: &str, f: &Forms, form: Option<&DenseForm>) -> F16Kind {
    match (kind, form) {
        ("dense", Some(d)) => F16Kind::Dense {
            format: d.format,
            cols: d.cols,
        },
        ("up", _) => F16Kind::Up { shape: f.expert },
        _ => F16Kind::Down { shape: f.expert },
    }
}

/// Every kernel source of both families (cache, dump).
fn all_sources(a: &Args, f: &Forms) -> (Vec<KernelSrc>, Vec<KernelSrc>) {
    let mut one = vec![probe_src(), moe_vk::variant::search::bandwidth_kernel()];
    let mut two = Vec::new();
    for kind in &a.kinds {
        let forms: Vec<Option<&DenseForm>> = if kind == "dense" {
            f.dense.iter().map(Some).collect()
        } else {
            vec![None]
        };
        for form in forms {
            for k in k1_list(a, kind, 65536) {
                if let Ok(s) = k1_src(&k, f, form) {
                    one.push(s);
                }
            }
            // The device decides on smaller workgroup memory at run time.
            for k in k1_list(a, kind, 32768) {
                if let Ok(s) = k1_src(&k, f, form) {
                    one.push(s);
                }
            }
            let kk = k2_kind(kind, f, form);
            for v in k2_list(a, kind) {
                for w in [Some(v), v.rest16.then(|| v.rest())].into_iter().flatten() {
                    if let Ok(g) = pf16::glsl(&w, &kk) {
                        two.push(KernelSrc {
                            id: pf16::id(&w, &kk),
                            glsl: g,
                        });
                    }
                }
            }
            if let Some(d) = form
                && let Ok(g) = pf16::cvt_w_glsl(d.format, d.cols)
            {
                two.push(KernelSrc {
                    id: format!("pv-f16/cvt-w-{}-c{}", d.format.name(), d.cols),
                    glsl: g,
                });
            }
        }
    }
    two.push(KernelSrc {
        id: "pv-f16/cvt-x".into(),
        glsl: pf16::cvt_x_glsl(),
    });
    two.push(KernelSrc {
        id: "pv-f16/peak".into(),
        glsl: pf16::peak_glsl(&pf16::START),
    });
    two.push(KernelSrc {
        id: "pv-f16/probe-wmma".into(),
        glsl: pf16::probe_wmma_glsl(),
    });
    two.push(KernelSrc {
        id: "pv-f16/probe-bits".into(),
        glsl: pf16::probe_bits_glsl(),
    });
    let mut seen = std::collections::HashSet::new();
    one.retain(|k| seen.insert(k.id.clone()));
    let mut seen = std::collections::HashSet::new();
    two.retain(|k| seen.insert(k.id.clone()));
    (one, two)
}

/// The arithmetic probe of the first family.
fn probe_src_of(fused: bool) -> KernelSrc {
    let (id, glsl) = pf32::probe_glsl(fused);
    KernelSrc { id, glsl }
}

fn probe_src() -> KernelSrc {
    probe_src_of(false)
}

fn save(path: &PathBuf, report: &Value) {
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(report).unwrap_or_default();
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn fill_cache(a: &Args) -> ExitCode {
    let Some(dir) = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty()) else {
        eprintln!("--fill-cache needs MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    };
    let mut kernels = Kernels::new(Some(PathBuf::from(&dir)));
    let f = forms(a);
    let (one, two) = all_sources(a, &f);
    let mut failed = 0;
    for k in one.iter().chain([probe_src_of(true)].iter()) {
        if let Err(e) = kernels.compiler.spirv(&k.glsl) {
            eprintln!("{}: {e}", k.id);
            failed += 1;
        }
    }
    let before = std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0);
    for k in &two {
        if let Err(e) = pf16::spirv_cached(&k.glsl) {
            eprintln!("{}: {e}", k.id);
            failed += 1;
        }
    }
    let after = std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0);
    let s = kernels.compiler.stats;
    println!(
        "first family: {} kernels, {} translated, {} from the cache; second family: {} kernels, {} new in the cache; {} failed",
        one.len() + 1,
        s.compiled,
        s.disk_hits,
        two.len(),
        after.saturating_sub(before),
        failed
    );
    if failed > 0 {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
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
    aborted: Vec<Value>,
    fatal: Option<String>,
    limits: BTreeMap<String, f64>,
    models: Vec<WmmaModel>,
}

impl Search {
    fn out_of_time(&self) -> bool {
        self.started.elapsed().as_secs_f64() > self.args.limit_min * 60.0
    }

    fn note1(&mut self, k: &KernelSrc) {
        if self.kernel_info.contains_key(&k.id) {
            return;
        }
        let mut info = serde_json::Map::new();
        if let Ok(spirv) = self.kernels.compiler.spirv(&k.glsl) {
            info.insert("spirv_ops".into(), histogram_json(&spirv));
            if let Some(st) = &self.stats {
                match st.report(&spirv) {
                    Ok(rep) => {
                        info.insert("driver".into(), rep.stats_json());
                        if let Some(dir) = &self.args.isa_dir {
                            write_isa(dir, &k.id, &k.glsl, &rep.representations);
                        }
                    }
                    Err(e) => {
                        info.insert("driver_error".into(), json!(e.to_string()));
                    }
                }
            }
        }
        info.insert("lanes".into(), json!(lanes_of(&k.glsl)));
        self.kernel_info.insert(k.id.clone(), Value::Object(info));
    }

    fn flush(&mut self) {
        self.report["kernels"] = json!(self.kernel_info);
        self.report["limits_tflops"] = json!(self.limits);
        self.report["safety"] = json!({
            "abort_limit_s": ABORT_S,
            "predicted_limit_s": PREDICT_S,
            "growth_per_step": 2,
            "longest_submission_s": self.gpu.counters.longest_submission_s,
            "submissions": self.gpu.counters.submissions,
            "aborted": self.aborted,
            "memory_limit_bytes": 2 * FAMILY_BYTES,
            "buffer_limit_bytes": self.ledger.per_buffer,
            "memory_peak_first_family_bytes": self.ledger.peak,
            "fatal": self.fatal,
        });
        self.report["elapsed_s"] = json!(self.started.elapsed().as_secs_f64());
        save(&self.args.out, &self.report);
    }

    fn push(&mut self, r: Value) {
        if let Some(a) = self.report["results"].as_array_mut() {
            a.push(r);
        }
        self.flush();
    }

    /// Records a failed step; returns whether the search must stop.
    fn failed(&mut self, what: &str, e: &Error) -> bool {
        eprintln!("{what}: {e}");
        let lost = e.is_device_lost() || self.gpu.is_lost();
        let stop = e.to_string().contains("safety stop");
        self.aborted
            .push(json!({"what": what, "error": e.to_string()}));
        if lost {
            self.fatal = Some(format!("device lost during {what}"));
        }
        // A second safety stop ends the search.
        let stops = self
            .aborted
            .iter()
            .filter(|a| {
                a["error"]
                    .as_str()
                    .is_some_and(|e| e.contains("safety stop"))
            })
            .count();
        if stop && stops >= 2 && self.fatal.is_none() {
            self.fatal = Some("second safety stop".into());
        }
        self.fatal.is_some()
    }
}

fn lanes_of(glsl: &str) -> u64 {
    glsl.lines()
        .find_map(|l| l.strip_prefix("#define LS "))
        .and_then(|v| v.trim().trim_end_matches('u').parse().ok())
        .unwrap_or(0)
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

/// Times a whole product cut into parts of `per` units: a ladder from one
/// unit (doubling while twice the last submission stays below the target
/// and the prediction limit), then all parts in order. Returns the sum of
/// the parts and the longest submission.
fn time_parts(
    total: u32,
    max_per: u32,
    per: &mut u32,
    calibrated: &mut bool,
    run: &mut dyn FnMut(u32, u32) -> moe_vk::Result<f64>,
) -> moe_vk::Result<(f64, f64, u32)> {
    let total_cap = total.min(max_per.max(1));
    if total == 0 {
        return Ok((0.0, 0.0, 0));
    }
    let mut longest = 0f64;
    if !*calibrated {
        // Every step runs twice and counts the faster run (the first run of
        // a size may pay for first use).
        *per = 1;
        let mut twice = |per: u32, longest: &mut f64| -> moe_vk::Result<f64> {
            let a = run(0, per)?;
            *longest = longest.max(a);
            if 2.0 * a >= PREDICT_S {
                return Ok(a);
            }
            let b = run(0, per)?;
            *longest = longest.max(b);
            Ok(a.min(b))
        };
        let mut t = twice(1, &mut longest)?;
        while *per * 2 <= total_cap && 2.0 * t < TARGET_S && 2.0 * t < PREDICT_S {
            *per *= 2;
            t = twice(*per, &mut longest)?;
        }
        *calibrated = true;
    }
    let mut sum = 0.0;
    let mut first = 0;
    let mut parts = 0;
    while first < total {
        let n = (*per).min(total - first);
        let t = run(first, n)?;
        longest = longest.max(t);
        sum += t;
        first += n;
        parts += 1;
    }
    Ok((sum, longest, parts))
}

/// The arithmetic limit of the first family (FLOP per second), measured
/// with a ladder over the iteration count.
fn limit1(s: &mut Search, fused: bool) -> moe_vk::Result<f64> {
    use moe_vk::device::{BINDINGS, PC_WORDS};
    use moe_vk::variant::rig::Dispatch;
    let k = probe_src_of(fused);
    s.note1(&k);
    let pipe = s.pipes.get(&mut s.gpu, &mut s.kernels, &k)?;
    let groups = 1024u32;
    let ob = s
        .ledger
        .create(&mut s.gpu, u64::from(groups) * 256 * 4, false)?;
    let mut iters = 16u32;
    let mut best = 0f64;
    let r = (|| -> moe_vk::Result<()> {
        loop {
            let mut pc = [0u32; PC_WORDS];
            pc[1] = iters;
            pc[2] = 0.999_f32.to_bits();
            pc[3] = 1e-7_f32.to_bits();
            let d = Dispatch {
                kernel: 0,
                buffers: [ob; BINDINGS],
                pc,
                grid: [groups, 1, 1],
            };
            let mut t = f64::MAX;
            for _ in 0..3 {
                t = t.min(submit(&mut s.gpu, &[pipe], 1, &mut |_| {
                    vec![Step::Dispatch(d.clone())]
                })?);
            }
            best = best.max(2.0 * 8.0 * f64::from(iters) * f64::from(groups) * 256.0 / t);
            if 2.0 * t >= TARGET_S || 2.0 * t >= PREDICT_S || iters >= 1 << 20 {
                return Ok(());
            }
            iters *= 2;
        }
    })();
    s.ledger.destroy(&mut s.gpu, ob);
    r?;
    Ok(best)
}

/// Read bandwidth (GB/s): a ladder from 1 MiB, doubling, to 256 MiB.
fn bandwidth(s: &mut Search) -> moe_vk::Result<f64> {
    use moe_vk::variant::search::{BANDWIDTH_UNIT_WORDS, bandwidth_kernel, bandwidth_steps};
    let words: u64 = if s.args.quick { 16 << 20 } else { 64 << 20 };
    let k = bandwidth_kernel();
    s.note1(&k);
    let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &k)?;
    let ctl = s.ledger.create(&mut s.gpu, 64, true)?;
    let buf = s.ledger.create(&mut s.gpu, words * 4, false)?;
    let out = s.ledger.create(&mut s.gpu, 4096, false)?;
    let r = (|| {
        let mut part = (1u64 << 18).max(BANDWIDTH_UNIT_WORDS).min(words);
        let mut best = 0f64;
        loop {
            let steps = bandwidth_steps(&s.gpu, ctl, buf, out, 0, part)?;
            let mut t = f64::MAX;
            for _ in 0..3 {
                t = t.min(submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone())?);
            }
            best = best.max(part as f64 * 4.0 / t / 1e9);
            if part >= words || 2.0 * t >= PREDICT_S {
                return Ok(best);
            }
            part = (part * 2).min(words);
        }
    })();
    for b in [ctl, buf, out] {
        s.ledger.destroy(&mut s.gpu, b);
    }
    r
}

/// Rows of the check of a dense product.
const CHECK_LIVE: u32 = 77;
/// Tokens of the check of the expert products.
const CHECK_TOKENS: u32 = 48;

fn tflops(flop: f64, s: f64) -> f64 {
    flop / s.max(1e-12) / 1e12
}

/// The first family: dense products.
fn run_dense1(s: &mut Search, f: &Forms) {
    let lds = s.gpu.caps().max_shared_memory_size;
    let max_chunk = *s.args.chunks.last().unwrap_or(&512);
    for (fi, form) in f.dense.clone().iter().enumerate() {
        if s.fatal.is_some() || s.out_of_time() {
            return;
        }
        let rig = match DenseRig::new(
            &mut s.gpu,
            &mut s.ledger,
            *form,
            max_chunk.max(CHECK_LIVE),
            5 + fi as u64,
        ) {
            Ok(r) => r,
            Err(e) => {
                s.failed(&format!("f1 dense {} buffers", form.name), &e);
                continue;
            }
        };
        let kinds = k1_list(&s.args, "dense", lds);
        let mut passed: Vec<(K1, PipelineId1)> = Vec::new();
        for k in kinds {
            let K1::Dense(v) = k else { continue };
            let what = format!("f1/dense/{}/{}", form.name, k.name());
            let r = (|| -> moe_vk::Result<(usize, usize, f64, PipelineId1)> {
                let src = prig::dense_kernel(form, v.as_ref())?;
                s.note1(&src);
                let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &src)?;
                rig.clear(&mut s.gpu)?;
                rig.set_live(&mut s.gpu, CHECK_LIVE)?;
                let units = rig.units(v.as_ref());
                // The check runs in parts of one ladder as well.
                let mut per = 1;
                let mut cal = false;
                time_parts(units, u32::MAX, &mut per, &mut cal, &mut |first, n| {
                    let (steps, spans) = rig.steps(v.as_ref(), CHECK_LIVE, first, n);
                    if let Step::Dispatch(d) = &steps[0] {
                        check_spans(&s.gpu, d, &spans, &src.id)?;
                    }
                    submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone())
                })?;
                let (same, total, worst) = rig.check(&s.gpu, k.class(), &[0, CHECK_LIVE - 1])?;
                Ok((same, total, worst, PipelineId1(p, src.id)))
            })();
            match r {
                Ok((same, total, worst, p)) => {
                    let ok = same == total;
                    s.push(json!({
                        "family": "f1", "kind": "dense", "form": form.name, "variant": k.name(),
                        "class": k.class().name(), "stage": "check",
                        "check": {"bit_equal": same, "values": total, "max_rel_to_rms": worst, "ok": ok},
                    }));
                    if ok {
                        passed.push((k, p));
                    }
                }
                Err(e) => {
                    if s.failed(&what, &e) {
                        rig.free(&mut s.gpu, &mut s.ledger);
                        return;
                    }
                }
            }
        }
        for &chunk in &s.args.chunks.clone() {
            if s.fatal.is_some() || s.out_of_time() {
                break;
            }
            if let Err(e) = rig.set_live(&mut s.gpu, chunk) {
                s.failed("set live", &e);
                break;
            }
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); passed.len()];
            let mut longest = vec![0f64; passed.len()];
            let mut parts = vec![0u32; passed.len()];
            let mut per = vec![1u32; passed.len()];
            let mut cal = vec![false; passed.len()];
            let mut dead = vec![false; passed.len()];
            for _round in 0..s.args.rounds {
                for (i, (k, p)) in passed.iter().enumerate() {
                    if dead[i] || s.fatal.is_some() {
                        continue;
                    }
                    let K1::Dense(v) = k else { continue };
                    let units = rig.units(v.as_ref());
                    let r = time_parts(
                        units,
                        u32::MAX,
                        &mut per[i],
                        &mut cal[i],
                        &mut |first, n| {
                            let (steps, spans) = rig.steps(v.as_ref(), chunk, first, n);
                            if let Step::Dispatch(d) = &steps[0] {
                                check_spans(&s.gpu, d, &spans, &p.1)?;
                            }
                            submit(&mut s.gpu, &[p.0], 1, &mut |_| steps.clone())
                        },
                    );
                    match r {
                        Ok((t, l, n)) => {
                            times[i].push(t);
                            longest[i] = longest[i].max(l);
                            parts[i] = n;
                        }
                        Err(e) => {
                            dead[i] = true;
                            s.failed(&format!("f1/dense/{}/{}/c{chunk}", form.name, k.name()), &e);
                        }
                    }
                }
            }
            let std_t = median(&times[0]);
            for (i, (k, _)) in passed.iter().enumerate() {
                if times[i].is_empty() {
                    continue;
                }
                let t = median(&times[i]);
                let (tm, tn) = k.tile();
                let needed = 2.0 * f64::from(form.rows) * f64::from(form.cols) * f64::from(chunk);
                let computed = 2.0
                    * f64::from(form.rows.div_ceil(tm) * tm)
                    * f64::from(form.cols)
                    * f64::from(chunk.div_ceil(tn) * tn);
                let limit = s
                    .limits
                    .get(if k.class() == Class::Fma {
                        "f1_fma"
                    } else {
                        "f1_muladd"
                    })
                    .copied()
                    .unwrap_or(0.0);
                s.push(json!({
                    "family": "f1", "kind": "dense", "form": form.name, "chunk": chunk,
                    "variant": k.name(), "class": k.class().name(), "stage": "time",
                    "median_s": t, "times_s": times[i], "longest_submission_s": longest[i],
                    "parts": parts[i], "rows_per_part_units": per[i],
                    "tflops_needed": tflops(needed, t), "tflops_computed": tflops(computed, t),
                    "share_of_limit": if limit > 0.0 { tflops(computed, t) / limit } else { 0.0 },
                    "speedup_over_std": std_t / t.max(1e-12),
                    "tile": [tm, tn],
                }));
            }
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

/// A pipeline and its kernel's identifier.
#[derive(Clone)]
struct PipelineId1(moe_vk::device::PipelineId, String);

/// The first family: grouped experts, up and down.
fn run_experts1(s: &mut Search, f: &Forms) {
    let lds = s.gpu.caps().max_shared_memory_size;
    let max_chunk = *s.args.chunks.last().unwrap_or(&512);
    let shape = f.expert;
    let experts = s.args.experts;
    let rig = match ExpertRig::new(
        &mut s.gpu,
        &mut s.ledger,
        shape,
        experts,
        max_chunk.max(CHECK_TOKENS),
    ) {
        Ok(r) => r,
        Err(e) => {
            s.failed("f1 expert buffers", &e);
            return;
        }
    };
    let skew = s.args.skew;
    for kind in ["up", "down"] {
        if !s.args.kinds.iter().any(|k| k == kind) || s.fatal.is_some() || s.out_of_time() {
            continue;
        }
        let up = kind == "up";
        let mut passed: Vec<(K1, PipelineId1)> = Vec::new();
        for k in k1_list(&s.args, kind, lds) {
            let what = format!("f1/{kind}/{}", k.name());
            let r = (|| -> moe_vk::Result<(usize, usize, f64, PipelineId1)> {
                let src = k1_src(&k, f, None)?;
                s.note1(&src);
                let p = s.pipes.get(&mut s.gpu, &mut s.kernels, &src)?;
                let (tm, tn) = k.tile();
                let r = prig::routes(CHECK_TOKENS, experts, shape.top_k, tn, skew, 9);
                rig.set_routes(&mut s.gpu, &r)?;
                if !up {
                    rig.restore_h(&mut s.gpu)?;
                }
                rig.clear(&mut s.gpu, up)?;
                let mut per = 1;
                let mut cal = false;
                time_parts(
                    r.tile_count(),
                    u32::MAX,
                    &mut per,
                    &mut cal,
                    &mut |first, n| {
                        let (steps, spans) = if up {
                            rig.up_steps(&r, tm, first, n)
                        } else {
                            rig.down_steps(&r, tm, first, n)
                        };
                        if let Step::Dispatch(d) = &steps[0] {
                            check_spans(&s.gpu, d, &spans, &src.id)?;
                        }
                        submit(&mut s.gpu, &[p], 1, &mut |_| steps.clone())
                    },
                )?;
                let (same, total, worst) = if up {
                    rig.check_up(&s.gpu, &r, k.class(), 24)?
                } else {
                    rig.check_down(&s.gpu, &r, k.class(), 24)?
                };
                Ok((same, total, worst, PipelineId1(p, src.id)))
            })();
            match r {
                Ok((same, total, worst, p)) => {
                    let ok = same == total;
                    s.push(json!({
                        "family": "f1", "kind": kind, "variant": k.name(), "class": k.class().name(),
                        "stage": "check",
                        "check": {"bit_equal": same, "values": total, "max_rel_to_rms": worst, "ok": ok},
                    }));
                    if ok {
                        passed.push((k, p));
                    }
                }
                Err(e) => {
                    if s.failed(&what, &e) {
                        rig.free(&mut s.gpu, &mut s.ledger);
                        return;
                    }
                }
            }
        }
        for &chunk in &s.args.chunks.clone() {
            if s.fatal.is_some() || s.out_of_time() {
                break;
            }
            let n = passed.len();
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); n];
            let mut longest = vec![0f64; n];
            let mut per = vec![1u32; n];
            let mut cal = vec![false; n];
            let mut dead = vec![false; n];
            let mut tiles = vec![0u32; n];
            let routes: Vec<HostRoutes> = passed
                .iter()
                .map(|(k, _)| {
                    prig::routes(
                        chunk,
                        experts,
                        shape.top_k,
                        k.tile().1,
                        skew,
                        81 + u64::from(chunk),
                    )
                })
                .collect();
            for _round in 0..s.args.rounds {
                for (i, (k, p)) in passed.iter().enumerate() {
                    if dead[i] || s.fatal.is_some() {
                        continue;
                    }
                    let r = &routes[i];
                    tiles[i] = r.tile_count();
                    let tm = k.tile().0;
                    let res = rig.set_routes(&mut s.gpu, r).and_then(|()| {
                        time_parts(
                            r.tile_count(),
                            u32::MAX,
                            &mut per[i],
                            &mut cal[i],
                            &mut |first, n| {
                                let (steps, spans) = if up {
                                    rig.up_steps(r, tm, first, n)
                                } else {
                                    rig.down_steps(r, tm, first, n)
                                };
                                if let Step::Dispatch(d) = &steps[0] {
                                    check_spans(&s.gpu, d, &spans, &p.1)?;
                                }
                                submit(&mut s.gpu, &[p.0], 1, &mut |_| steps.clone())
                            },
                        )
                    });
                    match res {
                        Ok((t, l, _)) => {
                            times[i].push(t);
                            longest[i] = longest[i].max(l);
                        }
                        Err(e) => {
                            dead[i] = true;
                            s.failed(&format!("f1/{kind}/{}/c{chunk}", k.name()), &e);
                        }
                    }
                }
            }
            let std_t = median(&times[0]);
            for (i, (k, _)) in passed.iter().enumerate() {
                if times[i].is_empty() {
                    continue;
                }
                let t = median(&times[i]);
                let pairs = routes[i].pairs.len() as f64;
                let mk = f64::from(shape.hidden) * f64::from(shape.latent);
                let needed = 2.0 * pairs * mk;
                let computed = 2.0 * f64::from(tiles[i]) * f64::from(k.tile().1) * mk;
                let limit = s
                    .limits
                    .get(if k.class() == Class::Fma {
                        "f1_fma"
                    } else {
                        "f1_muladd"
                    })
                    .copied()
                    .unwrap_or(0.0);
                s.push(json!({
                    "family": "f1", "kind": kind, "chunk": chunk, "variant": k.name(),
                    "class": k.class().name(), "stage": "time",
                    "median_s": t, "times_s": times[i], "longest_submission_s": longest[i],
                    "tiles": tiles[i], "pairs": pairs, "experts_used": routes[i].experts_used,
                    "tflops_needed": tflops(needed, t), "tflops_computed": tflops(computed, t),
                    "padding": computed / needed.max(1.0),
                    "share_of_limit": if limit > 0.0 { tflops(computed, t) / limit } else { 0.0 },
                    "speedup_over_std": std_t / t.max(1e-12),
                    "tile": [k.tile().0, k.tile().1],
                }));
            }
        }
    }
    rig.free(&mut s.gpu, &mut s.ledger);
}

/// The second family's device, buffers and helpers.
struct Dev2 {
    dev: F16Device,
    pipes: BTreeMap<String, usize>,
    scratch: usize,
    isa: Option<PathBuf>,
    info: BTreeMap<String, Value>,
}

impl Dev2 {
    fn pipe(&mut self, id: &str, glsl: &str, subgroup: u32) -> moe_vk::Result<usize> {
        if let Some(p) = self.pipes.get(id) {
            return Ok(*p);
        }
        let spirv = pf16::spirv_cached(glsl)?;
        let p = self.dev.pipeline(id, &spirv, Some(subgroup))?;
        let mut info = serde_json::Map::new();
        info.insert("spirv_ops".into(), histogram_json(&spirv));
        info.insert("lanes".into(), json!(lanes_of(glsl)));
        if let Ok(rep) = self.dev.report(p) {
            let st: serde_json::Map<String, Value> = rep
                .stats
                .iter()
                .map(|(n, v)| (n.clone(), json!(v)))
                .collect();
            info.insert("driver".into(), Value::Object(st));
            if let Some(dir) = &self.isa {
                write_isa(dir, id, glsl, &rep.representations);
            }
        }
        self.info.insert(id.to_string(), Value::Object(info));
        self.pipes.insert(id.to_string(), p);
        Ok(p)
    }

    /// Checks the buffer ranges of a dispatch (`(binding, words)` needed)
    /// against the buffers, then runs it once.
    fn run(&mut self, d: &F16Dispatch, need: &[(usize, u64)], label: &str) -> moe_vk::Result<f64> {
        for (b, words) in need {
            let have = self.dev.words(d.buffers[*b])?;
            if *words > have {
                return Err(Error::Range(format!(
                    "{label}: binding {b} needs {words} words, the buffer has {have}"
                )));
            }
        }
        if u64::from(d.grid[0]) > 65535 || u64::from(d.grid[1]) > 65535 {
            return Err(Error::Range(format!(
                "{label}: grid {:?} too large",
                d.grid
            )));
        }
        self.dev.run(std::slice::from_ref(d), 1)
    }
}

/// Twin check of sampled outputs against the models; returns (bit-equal,
/// values, worst relative deviation, models that give every bit).
fn check_models(
    models: &[WmmaModel],
    split: ActSplit,
    got: &[f32],
    twin: &dyn Fn(WmmaModel, ActSplit, usize) -> f32,
) -> (usize, usize, f64, Vec<WmmaModel>) {
    let mut best = (0usize, f64::INFINITY);
    let mut ok = Vec::new();
    for m in models {
        let want: Vec<f32> = (0..got.len()).map(|i| twin(*m, split, i)).collect();
        let same = moe_twin::pvariant::bit_share(got, &want);
        let n = (same * got.len() as f64).round() as usize;
        let dev = moe_twin::pvariant::max_rel_to_rms(got, &want);
        if n == got.len() {
            ok.push(*m);
        }
        if n > best.0 || (n == best.0 && dev < best.1) {
            best = (n, dev);
        }
    }
    (best.0, got.len(), best.1, ok)
}

/// Picks `n` sample indices of `0..len` (first, last, spread).
fn samples(len: usize, n: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).map(|i| i * len / n.max(1)).collect();
    v.push(len - 1);
    v.sort_unstable();
    v.dedup();
    v
}

/// Row tiles per dense part so that the scratch of edge fragments fits.
fn dense_cap(v: &F16Variant, live: u32) -> u32 {
    let per_unit = u64::from(live.div_ceil(v.tn())) * u64::from(v.subgroups()) * 256;
    (SCRATCH_WORDS / per_unit.max(1)).max(1) as u32
}

/// Tiles per expert part so that the scratch of edge fragments fits.
fn expert_cap(v: &F16Variant, kind: &F16Kind) -> u32 {
    let per_tile = u64::from(kind.expert_rows().div_ceil(v.tm())) * u64::from(v.subgroups()) * 256;
    (SCRATCH_WORDS / per_tile.max(1)).max(1) as u32
}

/// The second family: dense products.
fn run_dense2(s: &mut Search, d2: &mut Dev2, f: &Forms) {
    let max_chunk = *s.args.chunks.last().unwrap_or(&512);
    for (fi, form) in f.dense.clone().iter().enumerate() {
        if s.fatal.is_some() || s.out_of_time() {
            return;
        }
        let kind = k2_kind("dense", f, Some(form));
        let m = moe_vk::synth::random_matrix(form.format, form.rows, form.cols, 5 + fi as u64);
        let tmax = max_chunk.max(CHECK_LIVE);
        let x = moe_vk::synth::random_vec((tmax * form.cols) as usize, 1.0, 5 + fi as u64 + 1);
        let (rows, cols) = (form.rows, form.cols);
        let made = (|| -> moe_vk::Result<[usize; 5]> {
            let bytes = m.bytes();
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let wp = d2.dev.buffer(words.len() as u64 * 4)?;
            d2.dev.write_u32(wp, 0, &words)?;
            let wh = d2.dev.buffer(u64::from(rows) * u64::from(cols) * 2)?;
            let xf = d2.dev.buffer(x.len() as u64 * 4)?;
            d2.dev.write_f32(xf, 0, &x)?;
            let xh = d2.dev.buffer(x.len() as u64 * 2)?;
            let y = d2.dev.buffer(u64::from(tmax) * u64::from(rows) * 4)?;
            Ok([wp, wh, xf, xh, y])
        })();
        let [wp, wh, xf, xh, y] = match made {
            Ok(b) => b,
            Err(e) => {
                s.failed(&format!("f2 dense {} buffers", form.name), &e);
                continue;
            }
        };
        let free = |d2: &mut Dev2| {
            for b in [wp, wh, xf, xh, y] {
                d2.dev.destroy(b);
            }
        };
        // Conversions: weights once, activations per chunk.
        let scratch = d2.scratch;
        let cvt = (|| -> moe_vk::Result<(f64, f64)> {
            let g = pf16::cvt_w_glsl(form.format, cols)?;
            let p = d2.pipe(
                &format!("pv-f16/cvt-w-{}-c{cols}", form.format.name()),
                &g,
                32,
            )?;
            let lanes = rows * (cols / 32);
            let mut pc = [0u32; 16];
            pc[1] = rows;
            pc[2] = 0;
            pc[6] = 0;
            let dsp = F16Dispatch {
                pipeline: p,
                buffers: [scratch, wp, xf, wh, scratch],
                pc,
                grid: [
                    lanes.div_ceil(256).min(65535),
                    lanes.div_ceil(256 * 65535).max(1),
                    1,
                ],
            };
            let tw = d2.run(
                &dsp,
                &[
                    (1, words_of(&m)),
                    (3, u64::from(rows) * u64::from(cols) / 2),
                ],
                "cvt-w",
            )?;
            let px = d2.pipe("pv-f16/cvt-x", &pf16::cvt_x_glsl(), 32)?;
            let n8 = tmax * cols / 8;
            let mut pc = [0u32; 16];
            pc[1] = n8;
            let dsp = F16Dispatch {
                pipeline: px,
                buffers: [scratch, wp, xf, xh, scratch],
                pc,
                grid: [
                    n8.div_ceil(256).min(65535),
                    n8.div_ceil(256 * 65535).max(1),
                    1,
                ],
            };
            let tx = d2.run(
                &dsp,
                &[
                    (2, u64::from(tmax) * u64::from(cols)),
                    (3, u64::from(tmax) * u64::from(cols) / 2),
                ],
                "cvt-x",
            )?;
            Ok((tw, tx))
        })();
        let (cvt_w_s, cvt_x_s) = match cvt {
            Ok(t) => t,
            Err(e) => {
                let stop = s.failed(&format!("f2 dense {} conversion", form.name), &e);
                free(d2);
                if stop {
                    return;
                }
                continue;
            }
        };
        s.push(
            json!({"family": "f2", "kind": "dense", "form": form.name, "stage": "convert",
            "weights_s": cvt_w_s, "activations_s_for_rows": [tmax, cvt_x_s]}),
        );
        let dispatch = |v: &F16Variant,
                        p: usize,
                        live: u32,
                        first: u32,
                        n: u32|
         -> (F16Dispatch, Vec<(usize, u64)>) {
            let mut pc = [0u32; 16];
            pc[1] = rows;
            pc[2] = 0;
            pc[4] = 0;
            pc[5] = cols;
            pc[6] = 0;
            pc[7] = rows;
            pc[11] = live;
            pc[13] = first;
            pc[14] = n;
            let groups = n * live.div_ceil(v.tn());
            let w = if v.wsrc == WeightSrc::Half { wh } else { wp };
            let xb = if v.asrc == ActSrc::Half { xh } else { xf };
            let wneed = if v.wsrc == WeightSrc::Half {
                u64::from(rows.min((first + n) * v.tm())) * u64::from(cols) / 2
            } else {
                u64::from(rows.min((first + n) * v.tm())) * u64::from(form.format.row_words(cols))
            };
            let xneed =
                u64::from(live) * u64::from(cols) / if v.asrc == ActSrc::Half { 2 } else { 1 };
            (
                F16Dispatch {
                    pipeline: p,
                    buffers: [scratch, w, xb, y, scratch],
                    pc,
                    grid: [groups, 1, 1],
                },
                vec![
                    (0, pf16::scratch_words(v, u64::from(groups))),
                    (1, wneed),
                    (2, xneed),
                    (3, u64::from(live) * u64::from(rows)),
                ],
            )
        };
        let mut passed: Vec<(F16Variant, usize)> = Vec::new();
        for v in k2_list(&s.args, "dense") {
            if v.check(&kind).is_err() {
                continue;
            }
            let what = format!("f2/dense/{}/{}", form.name, v.name);
            let r = (|| -> moe_vk::Result<Value> {
                let id = pf16::id(&v, &kind);
                let p = d2.pipe(&id, &pf16::glsl(&v, &kind)?, v.subgroup)?;
                d2.dev.fill(y, 0x7FC0_0000)?;
                // Smallest sizes first: one row tile, then doubling.
                let units = rows.div_ceil(v.tm());
                let mut per = 1;
                let mut cal = false;
                let cap = dense_cap(&v, CHECK_LIVE);
                time_parts(units, cap, &mut per, &mut cal, &mut |first, n| {
                    let (dsp, need) = dispatch(&v, p, CHECK_LIVE, first, n);
                    d2.run(&dsp, &need, &id)
                })?;
                let toks = [0usize, CHECK_LIVE as usize - 1];
                let outs = samples(rows as usize, 96);
                let mut got = Vec::new();
                let mut idx = Vec::new();
                for t in toks {
                    let row = d2
                        .dev
                        .read_f32(y, (t * rows as usize) as u64, rows as usize)?;
                    for r in &outs {
                        got.push(row[*r]);
                        idx.push((t, *r));
                    }
                }
                let cols_u = cols as usize;
                let twin = |mdl: WmmaModel, sp: ActSplit, i: usize| {
                    let (t, r) = idx[i];
                    pf16::dense_twin(mdl, sp, &m, &x[t * cols_u..(t + 1) * cols_u], r)
                };
                if s.models.is_empty() {
                    // The first check finds the models the device follows.
                    let all = WmmaModel::candidates();
                    let (_, _, _, ok) =
                        check_models(&all, ActSplit::Single, &got[..64.min(got.len())], &twin);
                    s.models = if ok.is_empty() { all } else { ok };
                    s.report["wmma_models"] =
                        json!(s.models.iter().map(|m| m.name()).collect::<Vec<_>>());
                }
                let (same, total, worst, ok) = check_models(&s.models, v.split, &got, &twin);
                Ok(
                    json!({"bit_equal": same, "values": total, "max_rel_to_rms": worst,
                    "models": ok.iter().map(|m| m.name()).collect::<Vec<_>>(), "ok": same == total,
                    "pipeline": p}),
                )
            })();
            match r {
                Ok(c) => {
                    let ok = c["ok"].as_bool().unwrap_or(false);
                    let p = c["pipeline"].as_u64().unwrap_or(0) as usize;
                    s.push(json!({"family": "f2", "kind": "dense", "form": form.name, "variant": v.name,
                        "class": v.split.name(), "stage": "check", "check": c}));
                    // Both classes are timed: the check tells which twin holds.
                    if ok || v.split == ActSplit::Split || s.models.len() > 1 {
                        passed.push((v, p));
                    }
                }
                Err(e) => {
                    if s.failed(&what, &e) {
                        free(d2);
                        return;
                    }
                }
            }
        }
        for &chunk in &s.args.chunks.clone() {
            if s.fatal.is_some() || s.out_of_time() {
                break;
            }
            let n = passed.len();
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); n];
            let mut longest = vec![0f64; n];
            let mut per = vec![1u32; n];
            let mut cal = vec![false; n];
            let mut dead = vec![false; n];
            for _round in 0..s.args.rounds {
                for (i, (v, p)) in passed.iter().enumerate() {
                    if dead[i] || s.fatal.is_some() {
                        continue;
                    }
                    let units = rows.div_ceil(v.tm());
                    let id = pf16::id(v, &kind);
                    let r = time_parts(
                        units,
                        dense_cap(v, chunk),
                        &mut per[i],
                        &mut cal[i],
                        &mut |first, n| {
                            let (dsp, need) = dispatch(v, *p, chunk, first, n);
                            d2.run(&dsp, &need, &id)
                        },
                    );
                    match r {
                        Ok((t, l, _)) => {
                            times[i].push(t);
                            longest[i] = longest[i].max(l);
                        }
                        Err(e) => {
                            dead[i] = true;
                            if s.failed(&format!("f2/dense/{}/{}/c{chunk}", form.name, v.name), &e)
                            {
                                free(d2);
                                return;
                            }
                        }
                    }
                }
            }
            let std_t = median(&times[0]);
            for (i, (v, _)) in passed.iter().enumerate() {
                if times[i].is_empty() {
                    continue;
                }
                let t = median(&times[i]);
                let conv = if v.asrc == ActSrc::Half {
                    cvt_x_s * f64::from(chunk) / f64::from(tmax)
                } else {
                    0.0
                } + if v.wsrc == WeightSrc::Half {
                    cvt_w_s
                } else {
                    0.0
                };
                let needed = 2.0 * f64::from(rows) * f64::from(cols) * f64::from(chunk);
                let mult = if v.split == ActSplit::Split { 2.0 } else { 1.0 };
                let computed = mult
                    * 2.0
                    * f64::from(rows.div_ceil(v.tm()) * v.tm())
                    * f64::from(cols)
                    * f64::from(chunk.div_ceil(v.tn()) * v.tn());
                let limit = s.limits.get("f2_peak").copied().unwrap_or(0.0);
                s.push(json!({
                    "family": "f2", "kind": "dense", "form": form.name, "chunk": chunk,
                    "variant": v.name, "class": v.split.name(), "stage": "time",
                    "median_s": t, "times_s": times[i], "longest_submission_s": longest[i],
                    "conversion_s": conv,
                    "tflops_needed": tflops(needed, t), "tflops_needed_with_conversion": tflops(needed, t + conv),
                    "tflops_computed": tflops(computed, t),
                    "share_of_limit": if limit > 0.0 { tflops(computed, t) / limit } else { 0.0 },
                    "speedup_over_start": std_t / t.max(1e-12),
                    "tile": [v.tm(), v.tn(), v.k_depth],
                    "shared_bytes": v.shared_bytes(&kind),
                }));
            }
        }
        free(d2);
    }
}

fn words_of(m: &moe_vk::pack::PackedMatrix) -> u64 {
    m.bytes().len() as u64 / 4
}

/// The second family: grouped experts, up and down.
fn run_experts2(s: &mut Search, d2: &mut Dev2, f: &Forms) {
    let shape = f.expert;
    let experts = s.args.experts;
    let max_chunk = *s.args.chunks.last().unwrap_or(&512);
    let tmax = max_chunk.max(CHECK_TOKENS);
    let rec = shape.record_words();
    let pairs_max = u64::from(tmax) * u64::from(shape.top_k);
    let x = moe_vk::synth::random_vec((tmax * shape.latent) as usize, 1.0, 77);
    let made = (|| -> moe_vk::Result<[usize; 7]> {
        let w = d2.dev.buffer(u64::from(experts) * u64::from(rec) * 4)?;
        for g in 0..experts.div_ceil(32) {
            let ex = prig::expert_group(shape, g);
            let n = 32.min(experts - g * 32) as usize;
            let words: Vec<u32> = ex[..n].iter().flat_map(ExpertWeights::record).collect();
            d2.dev
                .write_u32(w, u64::from(g * 32) * u64::from(rec), &words)?;
        }
        let xb = d2.dev.buffer(x.len() as u64 * 4)?;
        d2.dev.write_f32(xb, 0, &x)?;
        let h = d2.dev.buffer(pairs_max * u64::from(shape.hidden) * 4)?;
        let z = d2.dev.buffer(pairs_max * u64::from(shape.latent) * 4)?;
        let t = d2
            .dev
            .buffer((pairs_max * 3 + 4 * u64::from(experts) + 64) * 4)?;
        // The activations once as FP16 (variants `xh`).
        let xh = d2.dev.buffer(x.len() as u64 * 2)?;
        let px = d2.pipe("pv-f16/cvt-x", &pf16::cvt_x_glsl(), 32)?;
        let n8 = x.len() as u32 / 8;
        let mut pc = [0u32; 16];
        pc[1] = n8;
        let dsp = F16Dispatch {
            pipeline: px,
            buffers: [d2.scratch, w, xb, xh, d2.scratch],
            pc,
            grid: [
                n8.div_ceil(256).min(65535),
                n8.div_ceil(256 * 65535).max(1),
                1,
            ],
        };
        d2.run(
            &dsp,
            &[(2, x.len() as u64), (3, x.len() as u64 / 2)],
            "cvt-x experts",
        )?;
        // The inner values as FP16 for the down-projection variants with
        // FP16 activations (`xh`): they read binding 2 as halves.
        let h16 = d2.dev.buffer(pairs_max * u64::from(shape.hidden) * 2)?;
        Ok([w, xb, h, z, t, xh, h16])
    })();
    let [w, xb, h, z, tb, xhb, h16b] = match made {
        Ok(b) => b,
        Err(e) => {
            s.failed("f2 expert buffers", &e);
            return;
        }
    };
    let free = |d2: &mut Dev2| {
        for b in [w, xb, h, z, tb, xhb, h16b] {
            d2.dev.destroy(b);
        }
    };
    let scratch = d2.scratch;
    let skew = s.args.skew;
    // Uploads the tables of a variant; returns (main, rest, pairs base).
    let tables = |d2: &mut Dev2,
                  r: &HostRoutes,
                  v: &F16Variant|
     -> moe_vk::Result<(Vec<u32>, Vec<u32>, u32)> {
        let (main, rest) = pf16::split_routes(r, v.tn(), v.rest16);
        let mut words = main.clone();
        words.extend_from_slice(&rest);
        let base = words.len() as u32;
        words.extend_from_slice(&r.pairs);
        d2.dev.write_u32(tb, 0, &words)?;
        Ok((main, rest, base))
    };
    // Runs tiles `first..first + n` of one table (main or rest).
    let run_tiles = |d2: &mut Dev2,
                     up: bool,
                     v: &F16Variant,
                     p: usize,
                     table_at: u32,
                     table: &[u32],
                     pairs_at: u32,
                     tokens: u32,
                     first: u32,
                     n: u32,
                     id: &str|
     -> moe_vk::Result<f64> {
        let mut pc = [0u32; 16];
        pc[2] = 0;
        pc[3] = rec;
        pc[4] = 0;
        pc[5] = if up { shape.latent } else { shape.hidden };
        pc[6] = 0;
        pc[9] = table_at;
        pc[10] = pairs_at;
        pc[15] = first;
        let mrows = if up { shape.hidden } else { shape.latent };
        let rt = mrows.div_ceil(v.tm());
        let grid = if v.tiles_inner {
            [n, rt, 1]
        } else {
            [rt, n, 1]
        };
        let tiles = &table[(first * 4) as usize..((first + n) * 4) as usize];
        let max_e = tiles.chunks(4).map(|t| t[0]).max().unwrap_or(0);
        let pair_end = tiles.chunks(4).map(|t| t[1] + t[2]).max().unwrap_or(0);
        let need = vec![
            (
                0,
                pf16::scratch_words(v, u64::from(grid[0]) * u64::from(grid[1])),
            ),
            (1, (u64::from(max_e) + 1) * u64::from(rec)),
            (
                2,
                if up {
                    u64::from(tokens) * u64::from(shape.latent)
                        / if v.asrc == ActSrc::Half { 2 } else { 1 }
                } else {
                    u64::from(pair_end) * u64::from(shape.hidden)
                },
            ),
            (3, u64::from(pair_end) * u64::from(mrows)),
            (4, u64::from(pairs_at) + u64::from(pair_end)),
        ];
        let dsp = F16Dispatch {
            pipeline: p,
            buffers: [
                scratch,
                w,
                match (up, v.asrc) {
                    (true, ActSrc::Half) => xhb,
                    (true, ActSrc::F32) => xb,
                    (false, ActSrc::Half) => h16b,
                    (false, ActSrc::F32) => h,
                },
                if up { h } else { z },
                tb,
            ],
            pc,
            grid,
        };
        d2.run(&dsp, &need, id)
    };
    for kind_name in ["up", "down"] {
        if !s.args.kinds.iter().any(|k| k == kind_name) || s.fatal.is_some() || s.out_of_time() {
            continue;
        }
        let up = kind_name == "up";
        let kind = k2_kind(kind_name, f, None);
        let mut passed: Vec<(F16Variant, usize, Option<usize>)> = Vec::new();
        for v in k2_list(&s.args, kind_name) {
            if v.check(&kind).is_err() {
                continue;
            }
            let what = format!("f2/{kind_name}/{}", v.name);
            let r = (|| -> moe_vk::Result<(Value, usize, Option<usize>)> {
                let id = pf16::id(&v, &kind);
                let p = d2.pipe(&id, &pf16::glsl(&v, &kind)?, v.subgroup)?;
                let pr = if v.rest16 {
                    let rv = v.rest();
                    Some(d2.pipe(&pf16::id(&rv, &kind), &pf16::glsl(&rv, &kind)?, rv.subgroup)?)
                } else {
                    None
                };
                let r = prig::routes(CHECK_TOKENS, experts, shape.top_k, v.tn(), skew, 9);
                let (main, rest, base) = tables(d2, &r, &v)?;
                d2.dev.fill(if up { h } else { z }, 0x7FC0_0000)?;
                if !up {
                    // Inner values: the up-projection's outputs of the
                    // first family's rig are not here; random values.
                    let hv =
                        moe_vk::synth::random_vec(r.pairs.len() * shape.hidden as usize, 0.5, 78);
                    d2.dev.write_f32(h, 0, &hv)?;
                    if v.asrc == ActSrc::Half {
                        // The FP16 copy the kernel reads (before, it read
                        // the f32 values as halves: NaN and nonsense).
                        let px = d2.pipe("pv-f16/cvt-x", &pf16::cvt_x_glsl(), 32)?;
                        let words = pairs_max * u64::from(shape.hidden);
                        let n8 = (words / 8) as u32;
                        let mut pc = [0u32; 16];
                        pc[1] = n8;
                        let dsp = F16Dispatch {
                            pipeline: px,
                            buffers: [scratch, w, h, h16b, scratch],
                            pc,
                            grid: [
                                n8.div_ceil(256).min(65535),
                                n8.div_ceil(256 * 65535).max(1),
                                1,
                            ],
                        };
                        d2.run(&dsp, &[(2, words), (3, words / 2)], "cvt-h experts")?;
                    }
                }
                let mut per = 1;
                let mut cal = false;
                time_parts(
                    (main.len() / 4) as u32,
                    expert_cap(&v, &kind),
                    &mut per,
                    &mut cal,
                    &mut |first, n| {
                        run_tiles(d2, up, &v, p, 0, &main, base, CHECK_TOKENS, first, n, &id)
                    },
                )?;
                if let Some(pr) = pr {
                    let mut per = 1;
                    let mut cal = false;
                    let rv = v.rest();
                    time_parts(
                        (rest.len() / 4) as u32,
                        expert_cap(&rv, &kind),
                        &mut per,
                        &mut cal,
                        &mut |first, n| {
                            run_tiles(
                                d2,
                                up,
                                &rv,
                                pr,
                                main.len() as u32,
                                &rest,
                                base,
                                CHECK_TOKENS,
                                first,
                                n,
                                &id,
                            )
                        },
                    )?;
                }
                // Sampled pairs and outputs against the twin.
                let (mrows, k) = if up {
                    (shape.hidden as usize, shape.latent as usize)
                } else {
                    (shape.latent as usize, shape.hidden as usize)
                };
                let ps = prig::sample_pairs(&r, 12);
                let outs = samples(mrows, 32);
                let hv = d2
                    .dev
                    .read_f32(h, 0, r.pairs.len() * shape.hidden as usize)?;
                let out_buf = if up { h } else { z };
                let mut got = Vec::new();
                let mut idx = Vec::new();
                let mut rows16: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
                for &pp in &ps {
                    let e = prig::expert_of(&r, pp);
                    if let std::collections::btree_map::Entry::Vacant(slot) = rows16.entry(e) {
                        let ex = prig::expert_group(shape, e / 32);
                        slot.insert(pf16::expert_rows16(&ex[(e % 32) as usize], up));
                    }
                    let row = d2
                        .dev
                        .read_f32(out_buf, u64::from(pp) * mrows as u64, mrows)?;
                    for &o in &outs {
                        got.push(row[o]);
                        idx.push((pp, e, o));
                    }
                }
                let twin = |mdl: WmmaModel, sp: ActSplit, i: usize| {
                    let (pp, e, o) = idx[i];
                    let xin: &[f32] = if up {
                        let src = r.pairs[pp as usize] as usize;
                        &x[src * k..(src + 1) * k]
                    } else {
                        &hv[pp as usize * k..(pp as usize + 1) * k]
                    };
                    pf16::expert_twin(mdl, sp, &rows16[&e], k, xin, o, up)
                };
                if s.models.is_empty() {
                    let all = WmmaModel::candidates();
                    let (_, _, _, ok) =
                        check_models(&all, ActSplit::Single, &got[..64.min(got.len())], &twin);
                    s.models = if ok.is_empty() { all } else { ok };
                    s.report["wmma_models"] =
                        json!(s.models.iter().map(|m| m.name()).collect::<Vec<_>>());
                }
                let (same, total, worst, ok) = check_models(&s.models, v.split, &got, &twin);
                Ok((
                    json!({"bit_equal": same, "values": total, "max_rel_to_rms": worst,
                        "models": ok.iter().map(|m| m.name()).collect::<Vec<_>>(), "ok": same == total}),
                    p,
                    pr,
                ))
            })();
            match r {
                Ok((c, p, pr)) => {
                    let ok = c["ok"].as_bool().unwrap_or(false);
                    s.push(json!({"family": "f2", "kind": kind_name, "variant": v.name,
                        "class": v.split.name(), "stage": "check", "check": c}));
                    if ok || v.split == ActSplit::Split || s.models.len() > 1 {
                        passed.push((v, p, pr));
                    }
                }
                Err(e) => {
                    if s.failed(&what, &e) {
                        free(d2);
                        return;
                    }
                }
            }
        }
        for &chunk in &s.args.chunks.clone() {
            if s.fatal.is_some() || s.out_of_time() {
                break;
            }
            let n = passed.len();
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); n];
            let mut longest = vec![0f64; n];
            let mut per = vec![(1u32, 1u32); n];
            let mut cal = vec![(false, false); n];
            let mut dead = vec![false; n];
            let mut computed_rows = vec![0u64; n];
            let routes: Vec<HostRoutes> = passed
                .iter()
                .map(|(v, _, _)| {
                    prig::routes(
                        chunk,
                        experts,
                        shape.top_k,
                        v.tn(),
                        skew,
                        81 + u64::from(chunk),
                    )
                })
                .collect();
            for _round in 0..s.args.rounds {
                for (i, (v, p, pr)) in passed.iter().enumerate() {
                    if dead[i] || s.fatal.is_some() {
                        continue;
                    }
                    let r = &routes[i];
                    let id = pf16::id(v, &kind);
                    let res = (|| -> moe_vk::Result<(f64, f64)> {
                        let (main, rest, base) = tables(d2, r, v)?;
                        computed_rows[i] = pf16::computed_rows(&main, &rest, v.tn());
                        let (a, la, _) = time_parts(
                            (main.len() / 4) as u32,
                            expert_cap(v, &kind),
                            &mut per[i].0,
                            &mut cal[i].0,
                            &mut |first, n| {
                                run_tiles(d2, up, v, *p, 0, &main, base, chunk, first, n, &id)
                            },
                        )?;
                        let (b, lb) = if let Some(pr) = pr {
                            let rv = v.rest();
                            let (b, lb, _) = time_parts(
                                (rest.len() / 4) as u32,
                                expert_cap(&rv, &kind),
                                &mut per[i].1,
                                &mut cal[i].1,
                                &mut |first, n| {
                                    run_tiles(
                                        d2,
                                        up,
                                        &rv,
                                        *pr,
                                        main.len() as u32,
                                        &rest,
                                        base,
                                        chunk,
                                        first,
                                        n,
                                        &id,
                                    )
                                },
                            )?;
                            (b, lb)
                        } else {
                            (0.0, 0.0)
                        };
                        Ok((a + b, la.max(lb)))
                    })();
                    match res {
                        Ok((t, l)) => {
                            times[i].push(t);
                            longest[i] = longest[i].max(l);
                        }
                        Err(e) => {
                            dead[i] = true;
                            if s.failed(&format!("f2/{kind_name}/{}/c{chunk}", v.name), &e) {
                                free(d2);
                                return;
                            }
                        }
                    }
                }
            }
            let std_t = median(&times[0]);
            for (i, (v, _, _)) in passed.iter().enumerate() {
                if times[i].is_empty() {
                    continue;
                }
                let t = median(&times[i]);
                let mk = f64::from(shape.hidden) * f64::from(shape.latent);
                let needed = 2.0 * routes[i].pairs.len() as f64 * mk;
                let mult = if v.split == ActSplit::Split { 2.0 } else { 1.0 };
                let computed = mult * 2.0 * computed_rows[i] as f64 * mk;
                let limit = s.limits.get("f2_peak").copied().unwrap_or(0.0);
                s.push(json!({
                    "family": "f2", "kind": kind_name, "chunk": chunk, "variant": v.name,
                    "class": v.split.name(), "stage": "time",
                    "median_s": t, "times_s": times[i], "longest_submission_s": longest[i],
                    "pairs": routes[i].pairs.len(), "experts_used": routes[i].experts_used,
                    "computed_rows": computed_rows[i],
                    "tflops_needed": tflops(needed, t), "tflops_computed": tflops(computed, t),
                    "padding": computed / mult / needed.max(1.0),
                    "share_of_limit": if limit > 0.0 { tflops(computed, t) / limit } else { 0.0 },
                    "speedup_over_start": std_t / t.max(1e-12),
                    "tile": [v.tm(), v.tn(), v.k_depth],
                }));
            }
        }
    }
    free(d2);
}

/// Cases of the matrix-instruction probe: A and B as FP16 values, C and the
/// split activations as `f32`, in kinds that tell rounding models apart
/// (plain, wide exponent spread, cancellation, FP16 subnormals, large C,
/// one non-zero product position).
/// One probe case: A, B (FP16 values), C, activations to split.
type ProbeCase = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn probe_cases(n: usize) -> Vec<ProbeCase> {
    let mut rng = moe_vk::synth::Rng(0x9e37_79b9_7f4a_7c15);
    let mut u = move || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let h = moe_twin::pvariant::fp16;
    (0..n)
        .map(|c| {
            let kind = c % 12;
            let mut a = vec![0f32; 256];
            let mut b = vec![0f32; 256];
            let mut cc = vec![0f32; 256];
            let mut x = vec![0f32; 256];
            for i in 0..256 {
                let r = u() * 2.0 - 1.0;
                let e = match kind {
                    1 => (u() * 22.0 - 14.0) as i32,
                    3 => -(u() * 10.0) as i32 - 14,
                    _ => (u() * 4.0 - 2.0) as i32,
                };
                a[i] = h((r * 2f64.powi(e)) as f32);
                let r2 = u() * 2.0 - 1.0;
                let e2 = match kind {
                    1 => (u() * 22.0 - 14.0) as i32,
                    _ => (u() * 4.0 - 2.0) as i32,
                };
                b[i] = h((r2 * 2f64.powi(e2)) as f32);
                cc[i] = match kind {
                    4 => ((u() * 2.0 - 1.0) * 2f64.powi(14)) as f32,
                    _ => ((u() * 2.0 - 1.0) * 4.0) as f32,
                };
                let ex = (u() * 24.0 - 16.0) as i32;
                x[i] = ((u() * 2.0 - 1.0) * 2f64.powi(ex)) as f32;
            }
            if kind == 2 {
                // Cancellation: product k = 1 cancels product k = 0 of every row.
                for m in 0..16 {
                    a[m * 16 + 1] = -a[m * 16];
                }
                for n2 in 0..16 {
                    b[16 + n2] = b[n2];
                }
            }
            if kind >= 6 {
                // Sparse rows: one to three non-zero products per output
                // (positions and exponent gaps vary with the case), so that
                // the alignment and rounding of each step can be read off.
                let gap = ((c / 12) % 40) as i32 - 10;
                for m in 0..16 {
                    for k in 0..16 {
                        a[m * 16 + k] = 0.0;
                    }
                    let k1 = (c + m) % 16;
                    let k2 = (k1 + 1 + (c / 12) % 15) % 16;
                    let k3 = (k2 + 1 + (c / 7) % 14) % 16;
                    let v = |e: i32, r: f64| h((r * 2f64.powi(e)) as f32);
                    match kind {
                        6 => a[m * 16 + k1] = v(0, 1.0 + u()),
                        7 | 8 => {
                            a[m * 16 + k1] = v(0, 1.0 + u());
                            a[m * 16 + k2] = v(
                                -gap.clamp(-14, 14),
                                (u() * 2.0 - 1.0).signum() * (1.0 + u()),
                            );
                        }
                        9 => {
                            a[m * 16 + k1] = v(0, 1.0 + u());
                            a[m * 16 + k2] = v(-(gap.abs() % 12), -(1.0 + u()));
                            a[m * 16 + k3] = v(-(gap.abs() % 7) - 3, 1.0 + u());
                        }
                        10 => a[m * 16 + k1] = v(0, 1.0 + u()),
                        _ => {
                            for k in 0..16 {
                                a[m * 16 + k] =
                                    v(0, if k % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + u()));
                            }
                        }
                    }
                }
                for i in 0..256 {
                    b[i] = h((1.0 + u()) as f32 * if i % 3 == 0 { -1.0 } else { 1.0 });
                    cc[i] = match kind {
                        8 | 10 => ((u() * 2.0 - 1.0) * 2f64.powi(gap.clamp(-20, 20))) as f32,
                        _ => 0.0,
                    };
                }
            }
            if kind == 5 {
                // One large product position per row, the rest tiny.
                for m in 0..16 {
                    for k in 0..16 {
                        a[m * 16 + k] = if k == (c / 6) % 16 {
                            h(1024.0)
                        } else {
                            h(a[m * 16 + k] * 1e-3)
                        };
                    }
                }
            }
            (a, b, cc, x)
        })
        .collect()
}

fn pack16(v: &[f32]) -> Vec<u32> {
    v.chunks(2)
        .map(|p| {
            u32::from(half_bits(p[0]))
                | (u32::from(half_bits(p.get(1).copied().unwrap_or(0.0))) << 16)
        })
        .collect()
}

/// IEEE binary16 bits of an `f32` that holds an FP16 value.
fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7c00;
    }
    let e = (a.to_bits() >> 23) as i32 - 127;
    if e < -14 {
        // Subnormal: value / 2^-24.
        return sign | (a / 2f32.powi(-24)) as u16;
    }
    let mant = (a.to_bits() >> 13) & 0x3ff;
    sign | (((e + 15) as u16) << 10) | mant as u16
}

/// The matrix-instruction probe: runs the cases on the device, compares
/// every candidate rounding model, writes the raw data next to the report.
fn probe2(s: &mut Search, d2: &mut Dev2) -> moe_vk::Result<Value> {
    let cases = probe_cases(3072);
    let n = cases.len() as u32;
    let p = d2.pipe("pv-f16/probe-wmma", &pf16::probe_wmma_glsl(), 32)?;
    let inb = d2.dev.buffer(u64::from(n * pf16::PROBE_IN_WORDS) * 4)?;
    let outb = d2.dev.buffer(u64::from(n * pf16::PROBE_OUT_WORDS) * 4)?;
    let r = (|| -> moe_vk::Result<Value> {
        let mut words = Vec::with_capacity((n * pf16::PROBE_IN_WORDS) as usize);
        for (a, b, c, x) in &cases {
            words.extend(pack16(a));
            words.extend(pack16(b));
            words.extend(c.iter().map(|v| v.to_bits()));
            words.extend(x.iter().map(|v| v.to_bits()));
        }
        d2.dev.write_u32(inb, 0, &words)?;
        d2.dev.fill(outb, 0x7FC0_0000)?;
        // One case first, then all (growth: the cases are independent).
        for groups in [1u32, n] {
            let d = F16Dispatch {
                pipeline: p,
                buffers: [d2.scratch, inb, d2.scratch, outb, d2.scratch],
                pc: [0; 16],
                grid: [groups, 1, 1],
            };
            d2.run(
                &d,
                &[
                    (1, u64::from(groups * pf16::PROBE_IN_WORDS)),
                    (3, u64::from(groups * pf16::PROBE_OUT_WORDS)),
                ],
                "probe",
            )?;
        }
        let out = d2
            .dev
            .read_f32(outb, 0, (n * pf16::PROBE_OUT_WORDS) as usize)?;
        if let Some(dir) = &s.args.isa_dir {
            let _ = std::fs::create_dir_all(dir);
            let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            bytes.extend(out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            let _ = std::fs::write(dir.join("wmma-probe.bin"), bytes);
        }
        // Single step: D = A·B + C.
        let models = WmmaModel::candidates();
        let mut hits = vec![0usize; models.len()];
        let mut split_hits = vec![0usize; models.len()];
        let mut conv_hi = 0usize;
        let mut conv_lo = 0usize;
        let mut fin_from_parts = 0usize;
        let mut total = 0usize;
        let kinds = [
            "plain",
            "wide",
            "cancel",
            "subnormal",
            "large-c",
            "one-big",
            "sparse-1",
            "sparse-2",
            "sparse-2-c",
            "sparse-3",
            "sparse-1-c",
            "alternating",
        ];
        let mut by_kind: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (ci, (a, b, c, x)) in cases.iter().enumerate() {
            let o = &out[ci * pf16::PROBE_OUT_WORDS as usize..];
            let kind = kinds[ci % 12].to_string();
            let kh = by_kind
                .entry(kind)
                .or_insert_with(|| vec![0; models.len() + 1]);
            for m in 0..16 {
                let row = &a[m * 16..m * 16 + 16];
                let xr = &x[m * 16..m * 16 + 16];
                let hi: Vec<f32> = xr.iter().map(|v| moe_twin::pvariant::fp16(*v)).collect();
                let lo: Vec<f32> = xr
                    .iter()
                    .zip(&hi)
                    .map(|(v, h)| {
                        moe_twin::pvariant::fp16((v - h) * moe_twin::pvariant::SPLIT_SCALE)
                    })
                    .collect();
                for k in 0..16 {
                    let i = m * 16 + k;
                    let got_h = o[1024 + i / 2].to_bits() >> (16 * (i % 2)) & 0xffff;
                    let got_l = o[1152 + i / 2].to_bits() >> (16 * (i % 2)) & 0xffff;
                    conv_hi += usize::from(got_h as u16 == half_bits(hi[k]));
                    conv_lo += usize::from(got_l as u16 == half_bits(lo[k]));
                }
                for nn in 0..16 {
                    let col: Vec<f32> = (0..16).map(|k| b[k * 16 + nn]).collect();
                    let got = o[m * 16 + nn];
                    let fin = o[256 + m * 16 + nn];
                    let ghi = o[512 + m * 16 + nn];
                    let glo = o[768 + m * 16 + nn];
                    total += 1;
                    kh[models.len()] += 1;
                    let same =
                        |x: f32, y: f32| x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0);
                    fin_from_parts += usize::from(same(
                        fin,
                        ghi + glo * (1.0 / moe_twin::pvariant::SPLIT_SCALE),
                    ));
                    for (mi, mdl) in models.iter().enumerate() {
                        let want = moe_twin::pvariant::wmma_step(*mdl, row, &col, c[m * 16 + nn]);
                        if same(got, want) {
                            hits[mi] += 1;
                            kh[mi] += 1;
                        }
                        let wh = moe_twin::pvariant::wmma_step(*mdl, &hi, &col, 0.0);
                        let wl = moe_twin::pvariant::wmma_step(*mdl, &lo, &col, 0.0);
                        split_hits[mi] += usize::from(same(ghi, wh) && same(glo, wl));
                    }
                }
            }
        }
        let mut ranked: Vec<(usize, usize)> = hits.iter().copied().enumerate().collect();
        ranked.sort_by_key(|x| std::cmp::Reverse(x.1));
        let best: Vec<Value> = ranked
            .iter()
            .take(12)
            .map(|(mi, h)| {
                json!({
                    "model": models[*mi].name(), "single": h, "split_parts": split_hits[*mi],
                    "by_kind": by_kind.iter().map(|(k, v)| (k.clone(), json!([v[*mi], v[models.len()]]))).collect::<serde_json::Map<_, _>>(),
                })
            })
            .collect();
        Ok(json!({
            "cases": n, "values": total,
            "conversion_hi_equal": conv_hi, "conversion_lo_equal": conv_lo, "conversions": total,
            "split_final_equals_parts": fin_from_parts,
            "best_models": best,
            "raw": "wmma-probe.bin in the isa directory: cases kinds by index mod 12 (see by_kind); per case 768 input words (A, B as FP16 pairs, C, x as f32), then per case 1280 output words (D, split final, hi, lo, FP16 bits of hi and lo)",
        }))
    })();
    d2.dev.destroy(inb);
    d2.dev.destroy(outb);
    r
}

/// Cases of the bit-pattern probe with their family names: single
/// products over the exponent range (subnormal inputs included), halfway
/// cases of `C + product`, three products with cancellation at varied K
/// positions, order against `C`, the width of the accumulator, subnormal
/// outputs, and cases whose rows and columns are all equal (the same
/// products at every position of the tile).
fn bit_cases() -> (Vec<ProbeCase>, Vec<String>) {
    let h = moe_twin::pvariant::fp16;
    let p2 = |e: i32| 2f32.powi(e);
    let mants = [1.0f32, 1.0 + p2(-10), 1.5, 2.0 - p2(-10)];
    let mut cases = Vec::new();
    let mut names = Vec::new();
    let empty = || {
        (
            vec![0f32; 256],
            vec![0f32; 256],
            vec![0f32; 256],
            vec![0f32; 256],
        )
    };
    // Single products: row m uses k = m; a = mant * 2^ea, b = mant * 2^eb.
    let exps = [-24i32, -20, -15, -14, -1, 0, 7, 15];
    for &ea in &exps {
        for &eb in &[-24i32, -14, 0, 15] {
            let (mut a, mut b, c, x) = empty();
            for m in 0..16 {
                a[m * 16 + m] = h(mants[m % 4] * p2(ea) * if m >= 8 { -1.0 } else { 1.0 });
            }
            for k in 0..16 {
                for n in 0..16 {
                    b[k * 16 + n] = h(mants[n % 4] * p2(eb) * if n >= 8 { -1.0 } else { 1.0 });
                }
            }
            cases.push((a, b, c, x));
            names.push(format!("single ea{ea} eb{eb}"));
        }
    }
    // Halfway: C = 1 + j 2^-23 (j = column), one product p (row) at k = 5.
    let ps: [(f32, f32); 8] = [
        (p2(-12), p2(-12)),
        (-p2(-12), p2(-12)),
        (1.5 * p2(-13), p2(-12)),
        (p2(-13), p2(-12)),
        ((1.0 + p2(-10)) * p2(-12), p2(-12)),
        ((2.0 - p2(-10)) * p2(-13), p2(-12)),
        (p2(-12), -(1.0 + p2(-10)) * p2(-12)),
        (p2(-11), p2(-12)),
    ];
    for kpos in [0usize, 5, 15] {
        let (mut a, mut b, mut c, x) = empty();
        for m in 0..16 {
            let (pa, pb) = ps[m % 8];
            a[m * 16 + kpos] = h(pa * if m >= 8 { 4.0 } else { 1.0 });
            for n in 0..16 {
                b[kpos * 16 + n] = h(pb);
                c[m * 16 + n] = (1.0 + n as f32 * p2(-23)) * if m >= 8 { 4.0 } else { 1.0 };
            }
        }
        cases.push((a, b, c, x));
        names.push(format!("halfway k{kpos}"));
    }
    // Cancellation of three products: +X at k1, -X at k2, +s at k3, C = 0;
    // X = mant * 2^ex, s = 2^es; positions vary with row and column.
    for (exn, es) in [(12i32, 0i32), (12, -6), (8, -14), (0, -20)] {
        let (mut a, mut b, c, x) = empty();
        // b[k][n] = 1 for all; the values sit in a.
        for k in 0..16 {
            for n in 0..16 {
                b[k * 16 + n] = if n < 8 { 1.0 } else { -1.0 };
            }
        }
        for m in 0..16 {
            let k1 = m;
            let k2 = (m + 1 + (m * 7) % 15) % 16;
            let mut k3 = (m + 3 + (m * 5) % 13) % 16;
            if k3 == k1 || k3 == k2 {
                k3 = (k3 + 1) % 16;
                if k3 == k1 || k3 == k2 {
                    k3 = (k3 + 1) % 16;
                }
            }
            let big = h(mants[m % 4] * p2(exn.min(15)));
            a[m * 16 + k1] = big;
            a[m * 16 + k2] = -big;
            a[m * 16 + k3] = h(p2(es));
        }
        cases.push((a, b, c, x));
        names.push(format!("cancel3 X2^{exn} s2^{es}"));
    }
    // Order against C: C = 2^24 (rows < 8) or -2^24, product +1 at k1 and
    // -2^24 (as 2^12 * 2^12) at k2 with the sign of C undone; exact: 1.
    for k1 in [0usize, 7, 15] {
        let (mut a, mut b, mut c, x) = empty();
        for m in 0..16 {
            let k2 = (k1 + 1 + m) % 16;
            let k2 = if k2 == k1 { (k2 + 1) % 16 } else { k2 };
            let sgn = if m < 8 { 1.0 } else { -1.0 };
            a[m * 16 + k1] = 1.0;
            a[m * 16 + k2] = -sgn * p2(12);
            for n in 0..16 {
                b[k1 * 16 + n] = h(mants[n % 4]);
                b[k2 * 16 + n] = p2(12);
                c[m * 16 + n] = sgn * p2(24);
            }
        }
        cases.push((a, b, c, x));
        names.push(format!("order-c k1-{k1}"));
    }
    // Width of the accumulator: C = 1, 16 products of 2^-14 * mant (row m
    // uses m+1 of them).
    {
        let (mut a, mut b, mut c, x) = empty();
        for m in 0..16 {
            for k in 0..=m {
                a[m * 16 + k] = h(p2(-7));
            }
            for n in 0..16 {
                c[m * 16 + n] = 1.0;
            }
        }
        for k in 0..16 {
            for n in 0..16 {
                b[k * 16 + n] = h(mants[n % 4] * p2(-7));
            }
        }
        cases.push((a, b, c, x));
        names.push("width c1 sum-of-small".into());
    }
    // Subnormal outputs and C: products near 2^-48, C subnormal in f32.
    {
        let (mut a, mut b, mut c, x) = empty();
        for m in 0..16 {
            a[m * 16 + (m % 16)] = h(p2(-24) * (m % 4 + 1) as f32);
            for n in 0..16 {
                c[m * 16 + n] = if n % 2 == 0 {
                    0.0
                } else {
                    f32::from_bits(1 + n as u32)
                };
            }
        }
        for k in 0..16 {
            for n in 0..16 {
                b[k * 16 + n] =
                    h(p2(-24) * (n % 4 + 1) as f32 * if n >= 8 { 2f32.powi(20) } else { 1.0 });
            }
        }
        cases.push((a, b, c, x));
        names.push("subnormal".into());
    }
    // Same products at every position of the tile (all rows equal, all
    // columns equal): every output must have the same bits.
    let mut rng = moe_vk::synth::Rng(0x5eed_0001);
    for t in 0..4 {
        let (mut a, mut b, mut c, x) = empty();
        let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let row: Vec<f32> = (0..16)
            .map(|_| h(((u() * 2.0 - 1.0) * 2f64.powi((u() * 8.0) as i32 - 4)) as f32))
            .collect();
        let col: Vec<f32> = (0..16)
            .map(|_| h(((u() * 2.0 - 1.0) * 2f64.powi((u() * 8.0) as i32 - 4)) as f32))
            .collect();
        let cv = ((u() * 2.0 - 1.0) * 2f64.powi(t)) as f32;
        for m in 0..16 {
            for k in 0..16 {
                a[m * 16 + k] = row[k];
            }
        }
        for k in 0..16 {
            for n in 0..16 {
                b[k * 16 + n] = col[k];
            }
        }
        c.iter_mut().for_each(|v| *v = cv);
        cases.push((a, b, c, x));
        names.push(format!("same-everywhere {t}"));
    }
    (cases, names)
}

/// The bit-pattern probe: the cases of [`bit_cases`], eight times in the
/// same order and once in reverse order (other workgroups, other buffer
/// offsets); raw inputs and outputs of the first run in `wmma-bits.bin`.
fn probe_bits(s: &mut Search, d2: &mut Dev2) -> moe_vk::Result<Value> {
    let (cases, names) = bit_cases();
    let n = cases.len() as u32;
    let out_w = pf16::PROBE_BITS_OUT_WORDS as usize;
    let p = d2.pipe("pv-f16/probe-bits", &pf16::probe_bits_glsl(), 32)?;
    let inb = d2.dev.buffer(u64::from(n * pf16::PROBE_IN_WORDS) * 4)?;
    let outb = d2.dev.buffer(u64::from(n) * out_w as u64 * 4)?;
    let r = (|| -> moe_vk::Result<Value> {
        let words_of = |order: &[usize]| {
            let mut w = Vec::with_capacity(n as usize * pf16::PROBE_IN_WORDS as usize);
            for &i in order {
                let (a, b, c, x) = &cases[i];
                w.extend(pack16(a));
                w.extend(pack16(b));
                w.extend(c.iter().map(|v| v.to_bits()));
                w.extend(x.iter().map(|v| v.to_bits()));
            }
            w
        };
        let fwd: Vec<usize> = (0..n as usize).collect();
        let rev: Vec<usize> = (0..n as usize).rev().collect();
        let mut runs: Vec<Vec<f32>> = Vec::new();
        for (r, order) in (0..9).map(|r| (r, if r < 8 { &fwd } else { &rev })) {
            d2.dev.write_u32(inb, 0, &words_of(order))?;
            d2.dev.fill(outb, 0x7FC0_0000)?;
            let groups = if r == 0 { [1u32, n] } else { [n, n] };
            for (i, g) in groups.iter().enumerate() {
                if i == 1 && r != 0 {
                    break;
                }
                let d = F16Dispatch {
                    pipeline: p,
                    buffers: [d2.scratch, inb, d2.scratch, outb, d2.scratch],
                    pc: [0; 16],
                    grid: [*g, 1, 1],
                };
                d2.run(
                    &d,
                    &[
                        (1, u64::from(g * pf16::PROBE_IN_WORDS)),
                        (3, u64::from(*g) * out_w as u64),
                    ],
                    "probe-bits",
                )?;
            }
            let out = d2.dev.read_f32(outb, 0, n as usize * out_w)?;
            // Back to the forward order of the cases.
            let mut o = vec![0f32; out.len()];
            for (slot, &case) in order.iter().enumerate() {
                o[case * out_w..(case + 1) * out_w]
                    .copy_from_slice(&out[slot * out_w..(slot + 1) * out_w]);
            }
            runs.push(o);
            if r == 0
                && let Some(dir) = &s.args.isa_dir
            {
                let _ = std::fs::create_dir_all(dir);
                let mut bytes: Vec<u8> = words_of(&fwd)
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                bytes.extend(runs[0].iter().flat_map(|v| v.to_bits().to_le_bytes()));
                let _ = std::fs::write(dir.join("wmma-bits.bin"), bytes);
            }
        }
        let same = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let repeats_differing: Vec<usize> = runs[1..8].iter().map(|r| same(&runs[0], r)).collect();
        let reversed_differing = same(&runs[0], &runs[8]);
        // Error of D against the exact sum (f64; the products are exact) and
        // against the f32 twin (C, then the products in K order), relative
        // to C + sum |a b|.
        let mut fam: BTreeMap<String, (usize, usize, f64, f64, usize)> = BTreeMap::new();
        let mut within_tile_unequal = 0usize;
        for (ci, (a, b, c, _)) in cases.iter().enumerate() {
            let o = &runs[0][ci * out_w..];
            let family = names[ci].split(' ').next().unwrap_or("?").to_string();
            let e = fam.entry(family.clone()).or_insert((0, 0, 0.0, 0.0, 0));
            for m in 0..16 {
                for nn in 0..16 {
                    let got = o[m * 16 + nn];
                    let mut exact = f64::from(c[m * 16 + nn]);
                    let mut mag = f64::from(c[m * 16 + nn]).abs();
                    let mut twin = c[m * 16 + nn];
                    for k in 0..16 {
                        let pr = f64::from(a[m * 16 + k]) * f64::from(b[k * 16 + nn]);
                        exact += pr;
                        mag += pr.abs();
                        twin += a[m * 16 + k] * b[k * 16 + nn];
                    }
                    e.0 += 1;
                    e.1 += usize::from(got.to_bits() == (exact as f32).to_bits());
                    if mag > 0.0 && got.is_finite() {
                        e.2 = e.2.max((f64::from(got) - exact).abs() / mag);
                        e.3 = e.3.max((f64::from(got) - f64::from(twin)).abs() / mag);
                    }
                    e.4 += usize::from(got.to_bits() == twin.to_bits());
                }
            }
            if family == "same-everywhere" {
                within_tile_unequal += (0..256)
                    .filter(|&i| o[i].to_bits() != o[0].to_bits())
                    .count();
            }
        }
        Ok(json!({
            "cases": n,
            "names": names,
            "deterministic": repeats_differing.iter().all(|&d| d == 0) && reversed_differing == 0 && within_tile_unequal == 0,
            "repeats_values_differing": repeats_differing,
            "reverse_order_values_differing": reversed_differing,
            "same_products_other_tile_position_differing": within_tile_unequal,
            "families": fam.iter().map(|(k, v)| (k.clone(), json!({
                "values": v.0, "equal_correctly_rounded": v.1,
                "max_error_vs_exact_over_magnitude": v.2,
                "max_error_vs_f32_twin_over_magnitude": v.3, "equal_f32_twin": v.4,
            }))).collect::<serde_json::Map<_, _>>(),
            "raw": "wmma-bits.bin in the isa directory: per case 768 input words (A, B as FP16 pairs, C, x as f32), then per case 1536 output words (D, split, hi, lo, FP16 bits of hi and lo, D2 = A·B + D)",
        }))
    })();
    d2.dev.destroy(inb);
    d2.dev.destroy(outb);
    r
}

/// The peak of the matrix instruction (FLOP per second), ladder over the
/// iteration count.
fn peak2(d2: &mut Dev2) -> moe_vk::Result<f64> {
    let v = pf16::START;
    let p = d2.pipe("pv-f16/peak", &pf16::peak_glsl(&v), v.subgroup)?;
    let groups = 512u32;
    let y = d2
        .dev
        .buffer(u64::from(groups) * u64::from(v.subgroups()) * 256 * 4)?;
    let mut iters = 16u32;
    let mut best = 0f64;
    let r = (|| -> moe_vk::Result<()> {
        loop {
            let mut pc = [0u32; 16];
            pc[1] = iters;
            let d = F16Dispatch {
                pipeline: p,
                buffers: [d2.scratch, d2.scratch, d2.scratch, y, d2.scratch],
                pc,
                grid: [groups, 1, 1],
            };
            let mut t = f64::MAX;
            for _ in 0..3 {
                t = t.min(d2.run(
                    &d,
                    &[(3, u64::from(groups) * u64::from(v.subgroups()) * 256)],
                    "peak",
                )?);
            }
            best = best.max(pf16::peak_flop(&v, groups, iters) / t);
            if 2.0 * t >= TARGET_S || 2.0 * t >= PREDICT_S || iters >= 1 << 20 {
                return Ok(());
            }
            iters *= 2;
        }
    })();
    d2.dev.destroy(y);
    r?;
    Ok(best)
}

/// Best result per family, class, kind and chunk, and the model's tokens
/// per second from the best kernels (tiled products only: without the GDP
/// recurrence, attention, indexer and memory-bound kernels).
fn summarize(report: &Value) -> Value {
    let results = report["results"].as_array().cloned().unwrap_or_default();
    let mut best: BTreeMap<String, (f64, String, f64)> = BTreeMap::new();
    for r in &results {
        if r["stage"] != "time" {
            continue;
        }
        let t = r["median_s"].as_f64().unwrap_or(f64::INFINITY);
        let key = format!(
            "{}/{}/{}/{}/c{}",
            r["family"].as_str().unwrap_or("?"),
            r["class"].as_str().unwrap_or("?"),
            r["kind"].as_str().unwrap_or("?"),
            r["form"].as_str().unwrap_or("-"),
            r["chunk"]
        );
        let tf = r["tflops_needed"].as_f64().unwrap_or(0.0);
        if best.get(&key).is_none_or(|b| t < b.0) {
            best.insert(
                key,
                (t, r["variant"].as_str().unwrap_or("?").to_string(), tf),
            );
        }
    }
    // Rates per family/class and chunk: dense from all forms, experts up+down.
    let mut proj = BTreeMap::new();
    let classes: std::collections::BTreeSet<(String, String, String)> = best
        .keys()
        .filter_map(|k| {
            let p: Vec<&str> = k.split('/').collect();
            (p.len() == 5).then(|| (p[0].to_string(), p[1].to_string(), p[4].to_string()))
        })
        .collect();
    for (fam, class, chunk) in classes {
        let mut dense_flop = 0.0;
        let mut dense_s = 0.0;
        let mut exp_flop = 0.0;
        let mut exp_s = 0.0;
        for (k, (t, _, tf)) in &best {
            let p: Vec<&str> = k.split('/').collect();
            if p[0] != fam || p[1] != class || p[4] != chunk {
                continue;
            }
            if p[2] == "dense" {
                dense_flop += tf * 1e12 * t;
                dense_s += t;
            } else {
                exp_flop += tf * 1e12 * t;
                exp_s += t;
            }
        }
        if dense_s > 0.0 && exp_s > 0.0 {
            let dr = dense_flop / dense_s;
            let er = exp_flop / exp_s;
            let tok = 1.0 / (2.0 * NANO_DENSE_MAC / dr + 2.0 * NANO_EXPERT_MAC / er);
            proj.insert(
                format!("{fam}/{class}/{chunk}"),
                json!({"dense_tflops": dr / 1e12, "experts_tflops": er / 1e12, "tokens_per_s_products_only": tok}),
            );
        }
    }
    json!({
        "best": best.iter().map(|(k, (t, v, tf))| (k.clone(), json!({"variant": v, "median_s": t, "tflops_needed": tf}))).collect::<serde_json::Map<_, _>>(),
        "nano_projection": proj,
        "projection_basis": "Mistral 5 Nano per token: 3.39e9 dense and 1.76e9 expert multiply-adds; the best kernel of each kind; GDP recurrence, attention, indexer, norms and copies left out",
    })
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_prefillsuche: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(dir) = &args.dump_glsl {
        let f = forms(&args);
        let _ = std::fs::create_dir_all(dir);
        let (one, two) = all_sources(&args, &f);
        for k in one.iter().chain(&two) {
            let _ = std::fs::write(
                dir.join(format!("{}.comp", k.id.replace('/', "_"))),
                &k.glsl,
            );
        }
        println!("{} kernel sources written", one.len() + two.len());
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
            eprintln!("vk_prefillsuche: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_prefillsuche: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = StatsDevice::open(args.device, args.isa_dir.is_some()).unwrap_or_else(|e| {
        eprintln!("pipeline statistics unavailable: {e}");
        None
    });
    let f = forms(&args);
    let caps = gpu.caps().clone();
    let report = json!({
        "schema": "moe-prefillsuche-1",
        "device": {
            "name": caps.device_name, "driver": caps.driver_name, "driver_info": caps.driver_info,
            "subgroup_size": caps.subgroup_size, "shared_memory": caps.max_shared_memory_size,
            "pipeline_statistics": stats.is_some(),
        },
        "settings": {
            "quick": args.quick, "chunks": args.chunks, "experts": args.experts, "skew": args.skew,
            "families": args.families, "kinds": args.kinds, "rounds": args.rounds,
            "limit_min": args.limit_min, "expert_shape": f.expert.name(),
            "min_bandwidth": args.min_bandwidth,
            "round": args.round,
            "probe_only": args.probe_only,
            "probe_bits": args.probe_bits,
            "dense_forms": f.dense.iter().map(|d| json!({"name": d.name, "rows": d.rows, "cols": d.cols, "format": d.format.name()})).collect::<Vec<_>>(),
        },
        "results": [],
    });
    let mut s = Search {
        args,
        gpu,
        kernels,
        pipes: Pipelines::default(),
        ledger: Ledger {
            limit: FAMILY_BYTES,
            ..Ledger::search()
        },
        stats,
        started: Instant::now(),
        report,
        kernel_info: BTreeMap::new(),
        aborted: Vec::new(),
        fatal: None,
        limits: BTreeMap::new(),
        models: Vec::new(),
    };
    match bandwidth(&mut s) {
        Ok(bw) => {
            eprintln!("bandwidth: {bw:.1} GB/s");
            s.report["bandwidth_gb_per_s"] = json!({ "start": bw });
            if bw < s.args.min_bandwidth {
                s.fatal = Some(format!(
                    "device not quiet: {bw:.1} GB/s below {} GB/s",
                    s.args.min_bandwidth
                ));
            }
        }
        Err(e) => {
            s.failed("bandwidth", &e);
        }
    }
    let fam1 = s.args.families.iter().any(|x| x == "f1");
    let fam2 = s.args.families.iter().any(|x| x == "f2");
    if fam1 {
        for fused in [false, true] {
            match limit1(&mut s, fused) {
                Ok(r) => {
                    s.limits
                        .insert(if fused { "f1_fma" } else { "f1_muladd" }.into(), r / 1e12);
                }
                Err(e) => {
                    s.failed("f1 limit", &e);
                }
            }
        }
        s.flush();
        if s.fatal.is_none() && s.args.kinds.iter().any(|k| k == "dense") {
            run_dense1(&mut s, &f);
        }
        if s.fatal.is_none() {
            run_experts1(&mut s, &f);
        }
    }
    if fam2 && s.fatal.is_none() && !s.out_of_time() {
        let isa = s.args.isa_dir.is_some();
        match F16Device::open(s.args.device, true, isa) {
            Ok(Some(mut dev)) => {
                dev.limit = FAMILY_BYTES;
                dev.abort_s = ABORT_S;
                match dev.buffer(SCRATCH_WORDS * 4) {
                    Ok(scratch) => {
                        let mut d2 = Dev2 {
                            dev,
                            pipes: BTreeMap::new(),
                            scratch,
                            isa: s.args.isa_dir.clone(),
                            info: BTreeMap::new(),
                        };
                        match peak2(&mut d2) {
                            Ok(r) => {
                                s.limits.insert("f2_peak".into(), r / 1e12);
                            }
                            Err(e) => {
                                s.failed("f2 peak", &e);
                            }
                        }
                        s.flush();
                        if s.fatal.is_none()
                            && !s.args.probe_only
                            && s.args.kinds.iter().any(|k| k == "dense")
                        {
                            run_dense2(&mut s, &mut d2, &f);
                        }
                        if s.fatal.is_none() && !s.args.probe_only {
                            run_experts2(&mut s, &mut d2, &f);
                        }
                        // The probe of the matrix instruction last: new on the
                        // device, the timings are kept if it fails.
                        if s.fatal.is_none() && s.args.probe_bits {
                            match probe_bits(&mut s, &mut d2) {
                                Ok(v) => s.report["wmma_bits"] = v,
                                Err(e) => {
                                    s.failed("f2 probe bits", &e);
                                }
                            }
                            s.flush();
                        }
                        if s.fatal.is_none() && s.args.round == 2 && !s.args.probe_bits {
                            match probe2(&mut s, &mut d2) {
                                Ok(v) => s.report["wmma_probe"] = v,
                                Err(e) => {
                                    s.failed("f2 probe", &e);
                                }
                            }
                            s.flush();
                        }
                        for (k, v) in std::mem::take(&mut d2.info) {
                            s.kernel_info.insert(k, v);
                        }
                        s.report["f2_device"] = json!({
                            "name": d2.dev.name, "longest_submission_s": d2.dev.longest_s,
                            "submissions": d2.dev.submissions, "memory_peak_bytes": d2.dev.peak,
                            "pipeline_statistics": d2.dev.has_stats(),
                        });
                    }
                    Err(e) => {
                        s.failed("f2 scratch", &e);
                    }
                }
            }
            Ok(None) => {
                s.report["f2_device"] = json!("cooperative matrices not available on this device");
            }
            Err(e) => {
                s.failed("f2 device", &e);
            }
        }
    }
    if s.fatal.is_none()
        && !s.out_of_time()
        && let Ok(bw) = bandwidth(&mut s)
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
    let longest = s.gpu.counters.longest_submission_s.max(
        s.report["f2_device"]["longest_submission_s"]
            .as_f64()
            .unwrap_or(0.0),
    );
    eprintln!(
        "done in {:.0} s, longest submission {:.4} s, {} results, peak {} MiB",
        s.started.elapsed().as_secs_f64(),
        longest,
        s.report["results"].as_array().map(|a| a.len()).unwrap_or(0),
        s.ledger.peak >> 20
    );
    let safety_stop = s.aborted.iter().any(|a| {
        a["error"]
            .as_str()
            .is_some_and(|e| e.contains("safety stop"))
    });
    if s.fatal.is_some() || safety_stop {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
