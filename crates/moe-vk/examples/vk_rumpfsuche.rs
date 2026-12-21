//! Search of the third round on the target device: the dense trunk of the
//! packed tiers (`fast-v0`: 4/5/6/8-bit integers; `dense8-v0`: 8-bit
//! integers and FP8) in the real shapes and with the real plans, and the
//! fixed part of the GDP mixer (stream read, state step, the whole mixer as
//! a chain). Every variant is first checked bit for bit against its CPU
//! twin, then timed alternating with the standard kernel (ABAB) with cold
//! data, for 1, 2, 4 and 8 rows, with the counter-probes "launch only",
//! "load only" and "compute only" on the lead form of every format. At the
//! end: the best variant per form and row stage, and the time of the trunk
//! per token projected for both tiers. Needs no model file.
//!
//! ```text
//! vk_rumpfsuche --out rumpfsuche.json                # the whole search
//! vk_rumpfsuche --fill-cache                         # translate every kernel into MOE_VK_CACHE_DIR
//! vk_rumpfsuche --quick --out quick.json             # small dense shapes (function test)
//! ```
//!
//! Options: `--out FILE` (JSON report, rewritten after every result),
//! `--limit-min M` (no new measurement after M minutes; default 40),
//! `--families dense,gdp`, `--formats i4,i5,i6,i8,fp8`, `--forms lead|all`,
//! `--rows 1,2,4,8`, `--rounds N` (ABAB pairs, default 5; 3 on forms other
//! than the lead forms), `--only NAME,..` (variants by name; the standard
//! always runs), `--no-probes`, `--isa-dir DIR`, `--device N`, `--quick`,
//! `--fill-cache`, `--dump-glsl DIR`, `--min-bandwidth GBPS` (the run ends
//! before the first kernel if the read bandwidth measured at the start is
//! lower: the device is not quiet), `--chain-proj NAME`, `--chain-wo NAME`
//! (dense variants in the measured GDP chain, default `std`).
//!
//! Safety rules (fixed; they can be tightened, not loosened): a submission
//! is only sent if its predicted duration is below 0.1 s; a submission above
//! 0.3 s ends the variant, a second one ends the run; sizes grow by at most
//! a factor of two per step (every variant starts on a fraction of the real
//! size); all buffers together stay below 8 GiB and every buffer below
//! 4 GiB; every buffer index a kernel computes is replayed on the host and
//! checked against the buffer sizes before the kernel runs; a fence that
//! does not signal within 3 s ends the run.
//!
//! Exit code: 0 done (also when variants failed their check: that is a
//! result), 1 a safety stop with abort, two safety stops, a lost device or
//! a device that is not quiet, 2 no device or no kernels.

use moe_vk::device::PipelineId;
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::variant::rig::{
    KernelSrc, Ledger, Limits, Mode, Pipelines, Step, Timing, calibrate, median, time_series,
};
use moe_vk::variant::search::{BANDWIDTH_UNIT_WORDS, bandwidth_kernel, bandwidth_steps};
use moe_vk::variant::spirv::histogram_json;
use moe_vk::variant::stats::StatsDevice;
use moe_vk::variant3::dense::{self as v3d, DenseV3, Form};
use moe_vk::variant3::gdp::{self as v3g, ReadV, StateV};
use moe_vk::variant3::search::{
    ChainKinds, ChainRig, Check3, DenseRig3, EPS, ReadRig, STREAMS, StateRig, WO_PLAN,
};
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const ABORT_S: f64 = 0.3;
const PREDICT_S: f64 = 0.1;
/// Bytes a rotation of matrix copies spans at least (cold data).
const COLD_BYTES: u64 = 256 << 20;
/// State slot sets of the GDP rigs.
const STATE_SETS: u32 = 32;

struct Args {
    out: PathBuf,
    limit_min: f64,
    families: Vec<String>,
    formats: Vec<String>,
    all_forms: bool,
    rows: Vec<u32>,
    rounds: usize,
    only: Vec<String>,
    probes: bool,
    isa_dir: Option<PathBuf>,
    device: Option<usize>,
    quick: bool,
    fill_cache: bool,
    dump_glsl: Option<PathBuf>,
    min_bandwidth: f64,
    chain_proj: String,
    chain_wo: String,
}

fn list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("rumpfsuche.json"),
        limit_min: 40.0,
        families: list("dense,gdp"),
        formats: list("i4,i5,i6,i8,fp8"),
        all_forms: true,
        rows: vec![1, 2, 4, 8],
        rounds: 5,
        only: Vec::new(),
        probes: true,
        isa_dir: None,
        device: std::env::var("MOE_VK_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok()),
        quick: false,
        fill_cache: false,
        dump_glsl: None,
        min_bandwidth: 0.0,
        chain_proj: "std".into(),
        chain_wo: "std".into(),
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
            "--formats" => a.formats = list(&value("--formats")?),
            "--forms" => {
                a.all_forms = match value("--forms")?.as_str() {
                    "all" => true,
                    "lead" => false,
                    _ => return Err("--forms: lead or all".into()),
                }
            }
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
            "--only" => a.only = list(&value("--only")?),
            "--no-probes" => a.probes = false,
            "--isa-dir" => a.isa_dir = Some(PathBuf::from(value("--isa-dir")?)),
            "--device" => a.device = Some(num(value("--device")?, "--device")? as usize),
            "--quick" => a.quick = true,
            "--fill-cache" => a.fill_cache = true,
            "--dump-glsl" => a.dump_glsl = Some(PathBuf::from(value("--dump-glsl")?)),
            "--min-bandwidth" => {
                a.min_bandwidth = num(value("--min-bandwidth")?, "--min-bandwidth")?
            }
            "--chain-proj" => a.chain_proj = value("--chain-proj")?,
            "--chain-wo" => a.chain_wo = value("--chain-wo")?,
            "--help" | "-h" => {
                return Err("see the module documentation at the top of vk_rumpfsuche.rs".into());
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
    if a.rounds == 0 || a.rounds > 20 || a.limit_min <= 0.0 {
        return Err("--rounds 1..=20, --limit-min positive".into());
    }
    for name in [&a.chain_proj, &a.chain_wo] {
        if dense_variant(name).is_none() {
            return Err(format!("--chain-proj/--chain-wo: unknown variant {name}"));
        }
    }
    Ok(a)
}

fn dense_variant(name: &str) -> Option<DenseV3> {
    DenseV3::catalogue()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v)
}

/// A dense form of a tier with its counts per token.
#[derive(Debug, Clone)]
struct FormDef {
    tier_label: &'static str,
    name: &'static str,
    fmt: &'static str,
    form: Form,
    /// Matrices of this form per token in `fast-v0` and `dense8-v0`.
    fast: u32,
    dense8: u32,
    lead: bool,
}

fn format_of(fmt: &str) -> WeightFormat {
    match fmt {
        "i4" => WeightFormat::int_e4m4(4),
        "i5" => WeightFormat::int_e4m4(5),
        "i6" => WeightFormat::int_e4m4(6),
        "i8" => WeightFormat::int_e4m4(8),
        _ => WeightFormat::FP8,
    }
}

fn forms(a: &Args) -> Vec<FormDef> {
    let w = RowPlan::WIDE;
    let mk = |tier_label, name, fmt: &'static str, rows, cols, plan, fast, dense8, lead| FormDef {
        tier_label,
        name,
        fmt,
        form: Form {
            format: format_of(fmt),
            rows,
            cols,
            plan,
        },
        fast,
        dense8,
        lead,
    };
    let all = if a.quick {
        vec![
            mk("q", "proj", "i4", 2048, 768, w, 1, 0, true),
            mk("q", "wo", "i6", 768, 384, WO_PLAN, 1, 0, true),
            mk("q", "w1", "i5", 1024, 768, w, 1, 0, true),
            mk("q", "up", "i5", 768, 256, w, 1, 0, false),
            mk("q", "gate", "i8", 512, 768, w, 0, 1, true),
            mk("q", "w1", "fp8", 1024, 768, w, 0, 1, true),
            mk("q", "w2", "i5", 768, 3072, w, 1, 0, false),
        ]
    } else {
        vec![
            // Lead forms (all variants with counter-probes).
            mk("fast-v0", "gdp.proj", "i4", 18528, 3072, w, 32, 0, true),
            mk("fast-v0", "moe.shared_w1", "i5", 4096, 3072, w, 28, 0, true),
            mk("fast-v0", "gdp.wo", "i6", 3072, 1536, WO_PLAN, 32, 0, true),
            mk("dense8-v0", "gdp.proj", "i8", 18528, 3072, w, 0, 32, true),
            mk(
                "dense8-v0",
                "moe.shared_w1",
                "fp8",
                4096,
                3072,
                w,
                0,
                28,
                true,
            ),
            // The other forms of fast-v0.
            mk("fast-v0", "attn.qkv", "i6", 4608, 3072, w, 8, 0, false),
            mk("fast-v0", "attn.wo", "i6", 3072, 4096, w, 8, 0, false),
            mk("fast-v0", "moe.gate", "i8", 512, 3072, w, 28, 0, false),
            mk("fast-v0", "moe.down", "i5", 768, 3072, w, 28, 0, false),
            mk("fast-v0", "moe.up", "i5", 3072, 768, w, 28, 0, false),
            mk(
                "fast-v0",
                "moe.shared_w2",
                "i5",
                3072,
                4096,
                w,
                28,
                0,
                false,
            ),
            mk("fast-v0", "ffn.w1", "i5", 12288, 3072, w, 4, 0, false),
            mk("fast-v0", "ffn.w2", "i5", 3072, 12288, w, 4, 0, false),
            // The other forms of dense8-v0.
            mk(
                "dense8-v0",
                "gdp.wo",
                "i8",
                3072,
                1536,
                WO_PLAN,
                0,
                32,
                false,
            ),
            mk(
                "dense8-v0",
                "moe.gate_down",
                "i8",
                1280,
                3072,
                w,
                0,
                28,
                false,
            ),
            mk("dense8-v0", "moe.up", "i8", 3072, 768, w, 0, 28, false),
            mk("dense8-v0", "attn.qkv", "fp8", 4608, 3072, w, 0, 8, false),
            mk("dense8-v0", "attn.wo", "fp8", 3072, 4096, w, 0, 8, false),
            mk(
                "dense8-v0",
                "moe.shared_w2",
                "fp8",
                3072,
                4096,
                w,
                0,
                28,
                false,
            ),
            mk("dense8-v0", "ffn.w1", "fp8", 12288, 3072, w, 0, 4, false),
            mk("dense8-v0", "ffn.w2", "fp8", 3072, 12288, w, 0, 4, false),
        ]
    };
    all.into_iter()
        .filter(|f| a.formats.iter().any(|x| x == f.fmt))
        .filter(|f| a.all_forms || f.lead)
        .collect()
}

fn wanted(a: &Args, name: &str) -> bool {
    name == "std" || a.only.is_empty() || a.only.iter().any(|o| o == name)
}

fn chain_catalogue(a: &Args) -> Vec<(&'static str, ChainKinds)> {
    let std = ChainKinds {
        read: ReadV::Std,
        proj: DenseV3::Std,
        state: StateV::Std,
        wo: DenseV3::Std,
    };
    let reg = StateV::Gen {
        lds: false,
        shuffle: true,
    };
    let pre = ReadV::Pre { shuffle: true };
    let proj = dense_variant(&a.chain_proj).unwrap_or(DenseV3::Std);
    let wo = dense_variant(&a.chain_wo).unwrap_or(DenseV3::Std);
    let fused = dense_variant("fused-read").unwrap_or(DenseV3::Std);
    vec![
        ("std", std),
        ("chain-state", ChainKinds { state: reg, ..std }),
        (
            "chain-pre",
            ChainKinds {
                read: pre,
                state: reg,
                ..std
            },
        ),
        (
            "chain-lds",
            ChainKinds {
                read: pre,
                state: StateV::Gen {
                    lds: true,
                    shuffle: true,
                },
                ..std
            },
        ),
        (
            "chain-fused",
            ChainKinds {
                read: pre,
                proj: fused,
                state: reg,
                wo,
            },
        ),
        (
            "chain-best",
            ChainKinds {
                read: pre,
                proj,
                state: reg,
                wo,
            },
        ),
    ]
}

/// Kernel sources of a chain (read, projection, state, output projection).
fn chain_kernels(k: ChainKinds, stage: u32) -> moe_vk::Result<Vec<KernelSrc>> {
    let shape = moe_twin::trunk::GdpShape::NANO;
    let read = v3g::read_kernel(k.read, moe_vk::variant3::search::D, STREAMS, EPS)?;
    let proj = v3d::kernel(k.proj, &chain_proj_form(), stage, Mode::Full)?;
    let state = v3g::state_kernel(k.state, &shape, EPS, stage)?;
    let wo = v3d::kernel(k.wo, &chain_wo_form(), stage, Mode::Full)?;
    Ok(vec![read, proj, state, wo])
}

fn chain_proj_form() -> Form {
    Form {
        format: WeightFormat::int_e4m4(4),
        rows: moe_twin::trunk::GdpShape::NANO.proj_rows(),
        cols: moe_vk::variant3::search::D,
        plan: RowPlan::WIDE,
    }
}

fn chain_wo_form() -> Form {
    Form {
        format: WeightFormat::int_e4m4(6),
        rows: moe_vk::variant3::search::D,
        cols: moe_twin::trunk::GdpShape::NANO.gate_len(),
        plan: WO_PLAN,
    }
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
    if a.families.iter().any(|x| x == "dense") {
        for f in forms(a) {
            for (name, v) in DenseV3::catalogue() {
                if !wanted(a, name) {
                    continue;
                }
                for &r in &a.rows {
                    for mode in Mode::ALL {
                        if mode != Mode::Full && !f.lead {
                            continue;
                        }
                        if let Ok(k) = v3d::kernel(v, &f.form, r, mode) {
                            push(k, &mut out);
                        }
                    }
                }
            }
        }
    }
    if a.families.iter().any(|x| x == "gdp") {
        let shape = moe_twin::trunk::GdpShape::NANO;
        for &r in &a.rows {
            for (_, v) in ReadV::catalogue() {
                if let Ok(k) = v3g::read_kernel(v, moe_vk::variant3::search::D, STREAMS, EPS) {
                    push(k, &mut out);
                }
            }
            for (_, v) in StateV::catalogue() {
                if let Ok(k) = v3g::state_kernel(v, &shape, EPS, r) {
                    push(k, &mut out);
                }
            }
            for (_, k) in chain_catalogue(a) {
                if let Ok(ks) = chain_kernels(k, r) {
                    for k in ks {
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
    for (i, k) in all.iter().enumerate() {
        if let Err(e) = kernels.compiler.spirv(&k.glsl) {
            eprintln!("{}: {e}", k.id);
            failed += 1;
        }
        if i % 100 == 99 {
            eprintln!("{} of {} kernels", i + 1, all.len());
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
        "{} of {} values with the twin's bits",
        c.bit_equal, c.values
    ))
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

/// Time of every kernel of a pass from the times of its prefixes.
fn kernel_split(
    s: &mut Search,
    pipes: &[PipelineId],
    srcs: &[KernelSrc],
    by_pass: &[Vec<Step>],
) -> moe_vk::Result<Value> {
    let kernels_of: Vec<usize> = by_pass[0]
        .iter()
        .filter_map(|st| match st {
            Step::Dispatch(d) => Some(d.kernel),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    let mut prev = 0f64;
    for k in 1..=kernels_of.len() {
        let mut make = |i: usize| prefix(&by_pass[i % by_pass.len()], k);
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

/// Size ladder of a fixed-size pass (read, state step, chain): the steps
/// with their workgroup counts cut to 1/16 of the real ones, doubling.
fn grid_ladder(s: &mut Search, steps: &[Step], pipes: &[PipelineId]) -> moe_vk::Result<()> {
    for shift in (0..=4u32).rev() {
        let cut: Vec<Step> = steps
            .iter()
            .map(|st| match st {
                Step::Dispatch(d) => {
                    let mut d = d.clone();
                    for g in &mut d.grid {
                        *g = (*g >> shift).max(1);
                    }
                    Step::Dispatch(d)
                }
                other => other.clone(),
            })
            .collect();
        let t = moe_vk::variant::rig::submit(&mut s.gpu, pipes, 1, &mut |_| cut.clone())?;
        if shift > 0 && 2.0 * t >= PREDICT_S {
            return Err(Error::Plan(format!(
                "size ladder: 1/{} of the workgroups took {t:.4} s; the next step could pass the limit",
                1u32 << shift
            )));
        }
    }
    Ok(())
}

fn copies_for(bytes: u64) -> u32 {
    COLD_BYTES.div_ceil(bytes.max(1)).clamp(2, 256) as u32
}

fn run_dense(s: &mut Search) {
    let defs = forms(&s.args);
    let shared_limit = s.gpu.caps().max_shared_memory_size;
    for def in defs {
        if s.stop() {
            return;
        }
        let f = def.form;
        let label_form = format!("{}/{}/{}", def.tier_label, def.name, f.name());
        let one = u64::from(f.row_words()) * 4 * u64::from(f.rows);
        let copies = copies_for(one);
        eprintln!("dense {label_form}: {copies} copies of {one} bytes");
        let mut rig = match DenseRig3::new(
            &mut s.gpu,
            &mut s.ledger,
            f,
            copies,
            0xD3 ^ u64::from(f.rows) ^ (u64::from(f.cols) << 20),
            f.cols == moe_vk::variant3::search::D,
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
        let rounds = if def.lead {
            s.args.rounds
        } else {
            s.args.rounds.min(3)
        };
        let mut failed_variants: HashMap<String, String> = HashMap::new();
        for &r in &s.args.rows.clone() {
            if s.stop() {
                break;
            }
            let plain = rig.twin(r, false);
            let fused = if rig.has_streams() && r <= 4 {
                rig.twin(r, true)
            } else {
                Vec::new()
            };
            let std_src = match v3d::kernel(DenseV3::Std, &f, r, Mode::Full) {
                Ok(k) => k,
                Err(e) => {
                    s.failed("standard dense kernel", &e);
                    break;
                }
            };
            let std_pipes = match s.pipes_of(std::slice::from_ref(&std_src)) {
                Ok(p) => p,
                Err(e) => {
                    if s.failed("standard dense pipeline", &e) {
                        return;
                    }
                    break;
                }
            };
            for (name, v) in DenseV3::catalogue() {
                if !wanted(&s.args, name) || failed_variants.contains_key(name) {
                    continue;
                }
                if s.stop() {
                    break;
                }
                let label = format!("dense/{label_form}/r{r}/{name}");
                let src = match v3d::kernel(v, &f, r, Mode::Full) {
                    Ok(k) => k,
                    Err(e) => {
                        s.skip(label, e.to_string());
                        continue;
                    }
                };
                if v3d::shared_bytes(v, &f, r) > shared_limit {
                    s.skip(
                        label,
                        format!("shared memory above the device's {shared_limit} bytes"),
                    );
                    continue;
                }
                if v.fused_read() && fused.is_empty() {
                    s.skip(label, "no streams for the fused read".into());
                    continue;
                }
                eprintln!("{label}");
                let mut res = json!({
                    "family": "dense",
                    "tier": def.tier_label,
                    "form": def.name,
                    "format": def.fmt,
                    "shape": f.name(),
                    "matrix_rows": f.rows,
                    "cols": f.cols,
                    "lanes_per_row": f.lanes(),
                    "lane_use_standard": v3d::lane_use(&f),
                    "rows": r,
                    "variant": name,
                    "lead": def.lead,
                    "count_fast_v0": def.fast,
                    "count_dense8_v0": def.dense8,
                    "same_bits_as_standard": true,
                    "includes_read": v.fused_read(),
                    "weight_bytes_per_pass": rig.weight_bytes(),
                    "weight_bytes_in_layout": f.matrix_words(v) * 4,
                    "copies": copies,
                    "kernels": [src.id.clone()],
                });
                let outcome = (|| -> moe_vk::Result<()> {
                    rig.prepare(&mut s.gpu, &mut s.ledger, v)?;
                    if let Some(b) = rig.w_pad
                        && v.pad()
                    {
                        touch(s, b)?;
                    }
                    let pipes = s.pipes_of(std::slice::from_ref(&src))?;
                    rig.set_rows(&mut s.gpu, r)?;
                    dense_ladder(s, &rig, v, r, &pipes)?;
                    let want = if v.fused_read() { &fused } else { &plain };
                    let c = rig.check(&mut s.gpu, &pipes, v, r, want)?;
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
                        rounds,
                        &std_pipes,
                        &pipes,
                        &mut |i| std_steps[i % nc].clone(),
                        &mut |i| var_steps[i % nc].clone(),
                    )?;
                    res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                    res["timing"] = timing_json(&tv, bytes, s.bandwidth);
                    res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                    if let Step::Dispatch(d) = &var_steps[0][0] {
                        res["workgroups"] = json!(d.grid[0] * d.grid[1] * d.grid[2]);
                    }
                    if s.args.probes && def.lead && v.has_probes() {
                        let mut probes = serde_json::Map::new();
                        for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                            let Ok(psrc) = v3d::kernel(v, &f, r, mode) else {
                                continue;
                            };
                            let p = s.pipes_of(std::slice::from_ref(&psrc))?;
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
                    failed_variants.insert(name.to_string(), e.to_string());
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
        if let Err(e) = rig.prepare(&mut s.gpu, &mut s.ledger, DenseV3::Std) {
            s.failed("dense rig release", &e);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

fn run_read(s: &mut Search) {
    let d = moe_vk::variant3::search::D;
    for &r in &s.args.rows.clone() {
        if s.stop() {
            return;
        }
        let rig = match ReadRig::new(&mut s.gpu, &mut s.ledger, r, 0x4EAD + u64::from(r)) {
            Ok(x) => x,
            Err(e) => {
                s.failed("read rig", &e);
                return;
            }
        };
        let want = rig.twin();
        let outcome = (|| -> moe_vk::Result<()> {
            let std_src = v3g::read_kernel(ReadV::Std, d, STREAMS, EPS)?;
            let std_pipes = s.pipes_of(std::slice::from_ref(&std_src))?;
            let (steps, _) = rig.steps(&s.gpu)?;
            for (name, v) in ReadV::catalogue() {
                if s.stop() {
                    break;
                }
                let label = format!("gdp-read/r{r}/{name}");
                eprintln!("{label}");
                let mut res = json!({
                    "family": "gdp-read", "form": "read-d3072-s3", "rows": r, "variant": name,
                    "same_bits_as_standard": true,
                });
                let one = (|| -> moe_vk::Result<()> {
                    let src = v3g::read_kernel(v, d, STREAMS, EPS)?;
                    res["kernels"] = json!([src.id.clone()]);
                    let pipes = s.pipes_of(std::slice::from_ref(&src))?;
                    grid_ladder(s, &steps, &pipes)?;
                    let c = rig.check(&mut s.gpu, &pipes, &want)?;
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
                    res["standard"] = timing_json(&ts, 0, s.bandwidth);
                    res["timing"] = timing_json(&tv, 0, s.bandwidth);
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
            s.failed("read", &e);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

fn run_state(s: &mut Search) {
    let shape = moe_twin::trunk::GdpShape::NANO;
    for &r in &s.args.rows.clone() {
        if s.stop() {
            return;
        }
        let rig = match StateRig::new(
            &mut s.gpu,
            &mut s.ledger,
            r,
            STATE_SETS,
            0x57A7 + u64::from(r),
        ) {
            Ok(x) => x,
            Err(e) => {
                s.failed("state rig", &e);
                return;
            }
        };
        if let Err(e) = touch(s, rig.state)
            && s.failed("touch state", &e)
        {
            return;
        }
        let want = rig.twin_of(&rig.proj);
        let outcome = (|| -> moe_vk::Result<()> {
            let std_src = v3g::state_kernel(StateV::Std, &shape, EPS, r)?;
            let std_pipes = s.pipes_of(std::slice::from_ref(&std_src))?;
            let sets = rig.sets as usize;
            let by_set: Vec<Vec<Step>> = (0..sets)
                .map(|i| rig.steps(&s.gpu, i).map(|x| x.0))
                .collect::<moe_vk::Result<_>>()?;
            for (name, v) in StateV::catalogue() {
                if s.stop() {
                    break;
                }
                let label = format!("gdp-state/r{r}/{name}");
                if v3g::state_shared_bytes(v, &shape) > s.gpu.caps().max_shared_memory_size {
                    s.skip(label, "shared memory above the device's limit".into());
                    continue;
                }
                eprintln!("{label}");
                let mut res = json!({
                    "family": "gdp-state", "form": "state-nano", "rows": r, "variant": name,
                    "same_bits_as_standard": true,
                    "state_bytes_per_pass": u64::from(shape.z_len()) * 4 * 2,
                });
                let one = (|| -> moe_vk::Result<()> {
                    let src = v3g::state_kernel(v, &shape, EPS, r)?;
                    res["kernels"] = json!([src.id.clone()]);
                    let pipes = s.pipes_of(std::slice::from_ref(&src))?;
                    grid_ladder(s, &by_set[0], &pipes)?;
                    let (c, cz) = rig.check(&mut s.gpu, &pipes, &want)?;
                    res["check"] = check_json(&c);
                    res["check_state"] = check_json(&cz);
                    if !c.ok || !cz.ok {
                        return Err(check_failed(if c.ok { &cz } else { &c }));
                    }
                    let (ts, tv) = abab(
                        s,
                        s.args.rounds,
                        &std_pipes,
                        &pipes,
                        &mut |i| by_set[i % sets].clone(),
                        &mut |i| by_set[i % sets].clone(),
                    )?;
                    let bytes = u64::from(shape.z_len()) * 4 * (u64::from(r) + 1);
                    res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                    res["timing"] = timing_json(&tv, bytes, s.bandwidth);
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
            s.failed("state", &e);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

fn run_chain(s: &mut Search) {
    let shared_limit = s.gpu.caps().max_shared_memory_size;
    for &r in &s.args.rows.clone() {
        if s.stop() {
            return;
        }
        let proj_bytes =
            u64::from(chain_proj_form().row_words()) * 4 * u64::from(chain_proj_form().rows);
        let wo_bytes = u64::from(chain_wo_form().row_words()) * 4 * u64::from(chain_wo_form().rows);
        let mut rig = match ChainRig::new(
            &mut s.gpu,
            &mut s.ledger,
            r,
            copies_for(proj_bytes).min(8),
            copies_for(wo_bytes).min(64),
            STATE_SETS,
            0xC4A1 + u64::from(r),
        ) {
            Ok(x) => x,
            Err(e) => {
                s.failed("chain rig", &e);
                return;
            }
        };
        for b in [rig.proj.w, rig.wo.w, rig.state.state] {
            if let Err(e) = touch(s, b)
                && s.failed("touch chain", &e)
            {
                rig.free(&mut s.gpu, &mut s.ledger);
                return;
            }
        }
        let want = rig.twin();
        let std_k = chain_catalogue(&s.args)[0].1;
        let outcome = (|| -> moe_vk::Result<()> {
            let std_srcs = chain_kernels(std_k, r)?;
            let std_pipes = s.pipes_of(&std_srcs)?;
            let passes = 8usize;
            let std_steps: Vec<Vec<Step>> = (0..passes)
                .map(|i| rig.steps(&s.gpu, std_k, i).map(|x| x.0))
                .collect::<moe_vk::Result<_>>()?;
            for (name, k) in chain_catalogue(&s.args) {
                if s.stop() {
                    break;
                }
                let label = format!("gdp-chain/r{r}/{name}");
                let srcs = match chain_kernels(k, r) {
                    Ok(x) => x,
                    Err(e) => {
                        s.skip(label, e.to_string());
                        continue;
                    }
                };
                if v3d::shared_bytes(k.proj, &chain_proj_form(), r) > shared_limit
                    || v3d::shared_bytes(k.wo, &chain_wo_form(), r) > shared_limit
                    || v3g::state_shared_bytes(k.state, &moe_twin::trunk::GdpShape::NANO)
                        > shared_limit
                {
                    s.skip(label, "shared memory above the device's limit".into());
                    continue;
                }
                eprintln!("{label}");
                let mut res = json!({
                    "family": "gdp-chain", "form": "gdp-mixer-fast-v0", "rows": r, "variant": name,
                    "same_bits_as_standard": true,
                    "kernels": srcs.iter().map(|x| x.id.clone()).collect::<Vec<_>>(),
                    "weight_bytes_per_pass": rig.weight_bytes(),
                });
                let one = (|| -> moe_vk::Result<()> {
                    rig.proj.prepare(&mut s.gpu, &mut s.ledger, k.proj)?;
                    rig.wo.prepare(&mut s.gpu, &mut s.ledger, k.wo)?;
                    let pipes = s.pipes_of(&srcs)?;
                    let steps: Vec<Vec<Step>> = (0..passes)
                        .map(|i| rig.steps(&s.gpu, k, i).map(|x| x.0))
                        .collect::<moe_vk::Result<_>>()?;
                    grid_ladder(s, &steps[0], &pipes)?;
                    let c = rig.check(&mut s.gpu, &pipes, k, &want)?;
                    res["check"] = check_json(&c);
                    if !c.ok {
                        return Err(check_failed(&c));
                    }
                    let bytes = rig.weight_bytes();
                    let (ts, tv) = abab(
                        s,
                        s.args.rounds,
                        &std_pipes,
                        &pipes,
                        &mut |i| std_steps[i % passes].clone(),
                        &mut |i| steps[i % passes].clone(),
                    )?;
                    res["standard"] = timing_json(&ts, bytes, s.bandwidth);
                    res["timing"] = timing_json(&tv, bytes, s.bandwidth);
                    res["speedup"] = json!(ts.median() / tv.median().max(1e-12));
                    res["kernel_split"] = kernel_split(s, &pipes, &srcs, &steps)?;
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
            s.failed("chain", &e);
        }
        rig.free(&mut s.gpu, &mut s.ledger);
    }
}

/// Best variant per family, form and row stage.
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
            "{}/{}/{}/{}/r{}",
            r["family"].as_str().unwrap_or("?"),
            r["tier"].as_str().unwrap_or("-"),
            r["form"].as_str().unwrap_or("-"),
            r["format"].as_str().unwrap_or("-"),
            r["rows"]
        );
        groups.entry(key).or_default().push(r);
    }
    for (key, rs) in groups {
        let pick = |with_read: bool| {
            rs.iter()
                .filter(|r| with_read || r["includes_read"].as_bool() != Some(true))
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
                        "median_s": r["timing"]["median_s"],
                        "gb_per_s": r["timing"]["gb_per_s"],
                        "share_of_bandwidth": r["timing"]["share_of_bandwidth"],
                        "standard_median_s": r["standard"]["median_s"],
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
                "best_with_fused_read": pick(true),
                "standard_median_s_over_runs": median(&std_med),
            }),
        );
    }
    json!(best)
}

/// Time of the dense trunk per token for both tiers, per row stage: the
/// standard kernels against the best measured variant per form, plus the
/// read and state step of the 32 GDP mixers.
fn projection(report: &Value) -> Value {
    let Some(results) = report["results"].as_array() else {
        return json!({});
    };
    let ok = |r: &&Value| r.get("error").is_none() && !r["timing"].is_null();
    let mut out = serde_json::Map::new();
    for (tier, count_key) in [
        ("fast-v0", "count_fast_v0"),
        ("dense8-v0", "count_dense8_v0"),
    ] {
        let mut per_rows = serde_json::Map::new();
        for rows in [1u64, 2, 4, 8] {
            // Per form: standard median over its runs, best variant median.
            let mut forms: BTreeMap<String, (u64, Vec<f64>, f64, String, u64)> = BTreeMap::new();
            for r in results.iter().filter(ok) {
                if r["family"] != "dense" || r["rows"].as_u64() != Some(rows) {
                    continue;
                }
                if r["includes_read"].as_bool() == Some(true) {
                    continue;
                }
                let count = r[count_key].as_u64().unwrap_or(0);
                if count == 0 {
                    continue;
                }
                let key = format!(
                    "{}/{}",
                    r["form"].as_str().unwrap_or("?"),
                    r["format"].as_str().unwrap_or("?")
                );
                let e = forms.entry(key).or_insert((
                    count,
                    Vec::new(),
                    f64::INFINITY,
                    String::new(),
                    r["weight_bytes_per_pass"].as_u64().unwrap_or(0),
                ));
                if let Some(m) = r["standard"]["median_s"].as_f64() {
                    e.1.push(m);
                }
                let t = r["timing"]["median_s"].as_f64().unwrap_or(f64::INFINITY);
                if t < e.2 {
                    e.2 = t;
                    e.3 = r["variant"].as_str().unwrap_or("?").to_string();
                }
            }
            if forms.is_empty() {
                continue;
            }
            let mut std_s = 0f64;
            let mut best_s = 0f64;
            let mut bytes = 0u64;
            let mut per_form = serde_json::Map::new();
            for (k, (count, stds, best, name, b)) in &forms {
                let sm = median(stds);
                let best = best.min(sm);
                std_s += *count as f64 * sm;
                best_s += *count as f64 * best;
                bytes += count * b;
                per_form.insert(
                    k.clone(),
                    json!({"count": count, "standard_ms": sm * 1e3, "best_ms": best * 1e3, "best": name}),
                );
            }
            // GDP mixers: read and state step, 32 per token.
            let fixed = |family: &str| -> (f64, f64) {
                let rs: Vec<&Value> = results
                    .iter()
                    .filter(ok)
                    .filter(|r| r["family"] == family && r["rows"].as_u64() == Some(rows))
                    .collect();
                let stds: Vec<f64> = rs
                    .iter()
                    .filter_map(|r| r["standard"]["median_s"].as_f64())
                    .collect();
                let best = rs
                    .iter()
                    .filter_map(|r| r["timing"]["median_s"].as_f64())
                    .fold(f64::INFINITY, f64::min);
                let sm = median(&stds);
                (sm, best.min(sm))
            };
            let (rs, rb) = fixed("gdp-read");
            let (ss, sb) = fixed("gdp-state");
            let gdp_std = 32.0 * (rs + ss);
            let gdp_best = 32.0 * (rb + sb);
            per_rows.insert(
                format!("r{rows}"),
                json!({
                    "forms_measured": forms.len(),
                    "weight_bytes": bytes,
                    "matrices_standard_ms": std_s * 1e3,
                    "matrices_best_ms": best_s * 1e3,
                    "matrices_best_gb_per_s": if best_s > 0.0 { bytes as f64 / best_s / 1e9 } else { 0.0 },
                    "gdp_read_and_state_standard_ms": gdp_std * 1e3,
                    "gdp_read_and_state_best_ms": gdp_best * 1e3,
                    "trunk_standard_ms": (std_s + gdp_std) * 1e3,
                    "trunk_best_ms": (best_s + gdp_best) * 1e3,
                    "per_form": per_form,
                    "note": "trunk = dense matrices of the tier plus read and state step of the 32 GDP mixers; other small kernels (other reads, router, mixes, attention) not included",
                }),
            );
        }
        out.insert(tier.into(), Value::Object(per_rows));
    }
    Value::Object(out)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vk_rumpfsuche: {e}");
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
            eprintln!("vk_rumpfsuche: no usable device: {e}");
            return ExitCode::from(2);
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let kernels = Kernels::new(cache.clone());
    if cache.is_none() && !kernels.compiler.glslc_available() {
        eprintln!("vk_rumpfsuche: no glslc and no MOE_VK_CACHE_DIR");
        return ExitCode::from(2);
    }
    let stats = match StatsDevice::open(args.device, args.isa_dir.is_some()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("pipeline statistics unavailable: {e}");
            None
        }
    };
    let caps = gpu.caps().clone();
    let report = json!({
        "schema": "moe-rumpfsuche-1",
        "device": {
            "name": caps.device_name,
            "driver": caps.driver_name,
            "driver_info": caps.driver_info,
            "api_version": format!("{}.{}.{}", caps.api_version.0, caps.api_version.1, caps.api_version.2),
            "subgroup_size": caps.subgroup_size,
            "max_shared_memory_size": caps.max_shared_memory_size,
            "pipeline_statistics": stats.is_some(),
        },
        "settings": {
            "quick": args.quick,
            "rows": args.rows,
            "rounds": args.rounds,
            "families": args.families,
            "formats": args.formats,
            "all_forms": args.all_forms,
            "probes": args.probes,
            "limit_min": args.limit_min,
            "cold_bytes": COLD_BYTES,
            "chain_proj": args.chain_proj,
            "chain_wo": args.chain_wo,
            "forms": forms(&args).iter().map(|f| json!({
                "tier": f.tier_label, "name": f.name, "format": f.fmt, "rows": f.form.rows,
                "cols": f.form.cols, "lanes_per_row": f.form.lanes(), "count_fast_v0": f.fast,
                "count_dense8_v0": f.dense8, "lead": f.lead,
                "bytes": u64::from(f.form.row_words()) * 4 * u64::from(f.form.rows),
            })).collect::<Vec<_>>(),
        },
        "results": [],
    });
    let bandwidth_words: u64 = if args.quick { 16 << 20 } else { 256 << 20 };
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
    // The small kernels first (cheap, and the fixed part of the GDP mixer
    // is the larger lever), then the dense forms, the chain last (its
    // projections ran full-size in the dense part before).
    if s.fatal.is_none() && s.args.families.iter().any(|x| x == "gdp") {
        run_read(&mut s);
        run_state(&mut s);
    }
    if s.fatal.is_none() && s.args.families.iter().any(|x| x == "dense") {
        run_dense(&mut s);
    }
    if s.fatal.is_none() && s.args.families.iter().any(|x| x == "gdp") {
        run_chain(&mut s);
    }
    if s.fatal.is_none()
        && !s.out_of_time()
        && let Ok(bw) = measure_bandwidth(&mut s, bandwidth_words)
    {
        s.report["bandwidth_gb_per_s"]["end"] = json!(bw);
    }
    s.report["stopped_by_time_limit"] = json!(s.out_of_time());
    s.report["summary"] = summarize(&s.report);
    s.report["projection"] = projection(&s.report);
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
