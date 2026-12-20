//! Self test and short measurement of the trunk kernels, plus the synthetic
//! models both use: the deterministic functions against their Rust twins,
//! whole sublayers against the scalar reference, bundles against single
//! rows, chains against step-by-step passes, and gigabytes per second per
//! row stage under the time budget.

use crate::arena::UploadMode;
use crate::device::{BINDINGS, Cmd, Gpu, GridSrc, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::ffn::FfnParams;
use crate::gdp::{GdpLayerData, GdpParams, GdpShape, PassRow};
use crate::kernelgen::WeightFormat;
use crate::kernels::{CostModel, Kernels};
use crate::mathfn::{
    PROBE_DETERMINISTIC, PROBE_FUNCTIONS, probe_reference, same_bits, ulp_distance,
};
use crate::selftest::{Check, Measurement};
use crate::synth::{Rng, random_matrix};
use crate::trunk::pipeline;
use crate::trunk_ref::forward_ref;
use crate::trunk_run::{
    FfnHost, GdpHost, HostSublayer, Trunk, TrunkModel, TrunkOptions, TrunkPlans,
};
use crate::trunkgen::TrunkKey;

/// Description of a synthetic trunk.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthTrunk {
    /// Model width (multiple of 32).
    pub d: u32,
    /// Residual streams.
    pub streams: u32,
    /// GDP sizes.
    pub gdp: GdpShape,
    /// Inner width of the dense feed-forward (multiple of 32).
    pub hidden: u32,
    /// One character per sublayer: `M` GDP mixer, `-` dense feed-forward.
    pub pattern: String,
    /// Format of the GDP matrices.
    pub gdp_format: WeightFormat,
    /// Format of the feed-forward matrices.
    pub ffn_format: WeightFormat,
    /// Seed.
    pub seed: u64,
}

impl SynthTrunk {
    /// A small trunk that still has several blocks per matrix row, heads
    /// and Householder steps: `M-M`, width 256.
    pub fn small() -> SynthTrunk {
        SynthTrunk {
            d: 256,
            streams: 3,
            gdp: GdpShape {
                heads: 3,
                key_dim: 32,
                value_dim: 32,
                steps: 3,
                taps: 4,
            },
            hidden: 512,
            pattern: "M-M".into(),
            gdp_format: WeightFormat::BF16,
            ffn_format: WeightFormat::FP8,
            seed: 0x6D0E,
        }
    }

    /// One GDP mixer and one dense feed-forward in the shape of Mistral 5 Nano.
    pub fn nano(pattern: &str) -> SynthTrunk {
        SynthTrunk {
            d: 3072,
            streams: 3,
            gdp: GdpShape::NANO,
            hidden: 12288,
            pattern: pattern.into(),
            gdp_format: WeightFormat::BF16,
            ffn_format: WeightFormat::FP8,
            seed: 0x4E41,
        }
    }
}

fn values(rng: &mut Rng, n: usize, centre: f32, spread: f32) -> Vec<f32> {
    (0..n).map(|_| centre + spread * rng.unit()).collect()
}

/// Builds a synthetic trunk: random matrices in the given formats and small
/// tensors in the ranges a trained model has (gains around one, stream
/// factors inside their ranges).
pub fn synthetic_model(cfg: &SynthTrunk) -> Result<TrunkModel> {
    cfg.gdp.check()?;
    let mut rng = Rng(cfg.seed);
    let s = cfg.streams as usize;
    let d = cfg.d as usize;
    let g = &cfg.gdp;
    let mut sublayers = Vec::new();
    for (i, ch) in cfg.pattern.chars().enumerate() {
        let seed = cfg.seed.wrapping_mul(1000).wrapping_add(i as u64 * 10);
        let read_factors = values(&mut rng, s, 0.5, 0.25);
        let norm_gain = values(&mut rng, d, 1.0, 0.3);
        let keep = values(&mut rng, s, 0.95, 0.04);
        let write = values(&mut rng, s, 0.6, 0.4);
        match ch {
            'M' => sublayers.push(HostSublayer::Gdp(GdpHost {
                proj: random_matrix(cfg.gdp_format, g.proj_rows(), cfg.d, seed + 1),
                wo: random_matrix(cfg.gdp_format, cfg.d, g.gate_len(), seed + 2),
                params: GdpParams {
                    read_factors,
                    norm_gain,
                    taps: values(&mut rng, (g.channels() * g.taps) as usize, 0.0, 0.6),
                    neg_exp_a: values(&mut rng, g.heads as usize, -1.0, 0.6),
                    dt_bias: values(&mut rng, g.heads as usize, 0.0, 1.0),
                    out_gain: values(&mut rng, g.gate_len() as usize, 1.0, 0.3),
                    keep,
                    write,
                },
            })),
            '-' => sublayers.push(HostSublayer::Dense(FfnHost {
                w1: random_matrix(cfg.ffn_format, cfg.hidden, cfg.d, seed + 3),
                w2: random_matrix(cfg.ffn_format, cfg.d, cfg.hidden, seed + 4),
                params: FfnParams {
                    read_factors,
                    norm_gain,
                    keep,
                    write,
                },
            })),
            other => {
                return Err(Error::Plan(format!(
                    "synthetic trunk: unknown sublayer `{other}` (use `M` and `-`)"
                )));
            }
        }
    }
    Ok(TrunkModel {
        d: cfg.d,
        streams: cfg.streams,
        eps: 1e-5,
        clamp: 16.0,
        gdp: Some(cfg.gdp),
        sublayers,
        plans: TrunkPlans::default(),
    })
}

/// The initial streams of a synthetic token: `streams` copies of a random
/// vector, as the embedding fills them.
pub fn synthetic_streams(model: &TrunkModel, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let row: Vec<f32> = (0..model.d).map(|_| rng.unit()).collect();
    row.repeat(model.streams as usize)
}

/// Sample points for probe function `index`: a regular sweep of its domain
/// plus the edges.
pub fn probe_inputs(index: usize, count: usize) -> Vec<f32> {
    let (lo, hi): (f32, f32) = match PROBE_FUNCTIONS[index] {
        "exp" | "native-exp" => (-90.0, 89.0),
        "expm1" => (-20.0, 3.0),
        "recip" | "native-div" => (0.01, 100.0),
        "rsqrt" | "native-sqrt" => (1e-7, 1e7),
        "ln1p01" => (0.0, 1.0),
        "softplus" | "sigmoid" | "silu" => (-40.0, 40.0),
        _ => (-12.0, 12.0),
    };
    let mut rng = Rng(0x9000 + index as u64);
    let mut v: Vec<f32> = (0..count)
        .map(|i| {
            if i % 2 == 0 {
                lo + (hi - lo) * (i as f32 / count as f32)
            } else if PROBE_FUNCTIONS[index].contains("sqrt") {
                // Spread over the exponents as well.
                (rng.unit().abs() + 0.5) * 2f32.powi((rng.below(60) as i32) - 30)
            } else {
                lo + (hi - lo) * (0.5 + 0.5 * rng.unit())
            }
        })
        .collect();
    v[0] = lo;
    v[1] = hi;
    v
}

/// Evaluates probe function `index` on the device.
pub fn probe_mathfn(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    index: usize,
    inputs: &[f32],
) -> Result<Vec<f32>> {
    let pipe = pipeline(gpu, kernels, &TrunkKey::MathProbe)?;
    let n = inputs.len() as u32;
    let buf = gpu.create_buffer(u64::from(n) * 8)?;
    let run = (|| {
        gpu.write_f32(buf, 0, inputs)?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = index as u32;
        pc[2] = 0;
        pc[3] = n;
        pc[4] = n;
        gpu.run_once(&[vec![Cmd::Dispatch {
            pipeline: pipe,
            buffers: [buf; BINDINGS],
            pc,
            grid: GridSrc::Fixed([n.div_ceil(64), 1, 1]),
        }]])?;
        gpu.read_f32(buf, u64::from(n), n as usize)
    })();
    gpu.destroy_buffer(buf);
    run
}

/// How a probe function compares between device and CPU.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeResult {
    /// Function name.
    pub name: &'static str,
    /// Values compared.
    pub values: usize,
    /// Values with identical bits.
    pub bit_equal: usize,
    /// Largest distance in units of the last place.
    pub max_ulp: u64,
}

/// Runs every probe function on the device and compares with the CPU.
pub fn probe_all(gpu: &mut Gpu, kernels: &mut Kernels, count: usize) -> Result<Vec<ProbeResult>> {
    let mut out = Vec::new();
    for (index, name) in PROBE_FUNCTIONS.iter().enumerate() {
        let x = probe_inputs(index, count);
        let got = probe_mathfn(gpu, kernels, index, &x)?;
        let mut r = ProbeResult {
            name,
            values: x.len(),
            bit_equal: 0,
            max_ulp: 0,
        };
        for (xi, g) in x.iter().zip(&got) {
            let want = probe_reference(index, *xi);
            if same_bits(*g, want) {
                r.bit_equal += 1;
            } else if g.is_finite() && want.is_finite() {
                r.max_ulp = r.max_ulp.max(ulp_distance(*g, want));
            } else {
                r.max_ulp = u64::MAX;
            }
        }
        out.push(r);
    }
    Ok(out)
}

/// Whether two arrays agree bit for bit (the two zeros count as equal, see
/// [`same_bits`]).
pub fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(*x, *y))
}

/// `max |a - b| / rms(b)`, and the number of identical values.
pub fn deviation(a: &[f32], b: &[f32]) -> (f64, usize) {
    if a.len() != b.len() || a.is_empty() {
        return (f64::INFINITY, 0);
    }
    let mut max = 0f64;
    let mut square = 0f64;
    let mut same = 0;
    for (x, y) in a.iter().zip(b) {
        let diff = (f64::from(*x) - f64::from(*y)).abs();
        max = if diff.is_nan() {
            f64::INFINITY
        } else {
            max.max(diff)
        };
        square += f64::from(*y) * f64::from(*y);
        same += usize::from(same_bits(*x, *y));
    }
    let rms = (square / b.len() as f64).sqrt();
    (if rms > 0.0 { max / rms } else { max }, same)
}

/// Bound of the comparison between device and CPU twin, relative to the RMS
/// of the reference. The twin follows the kernels operation for operation,
/// so a conforming device differs by nothing; the bound leaves room for a
/// driver that contracts or reorders, and is still two orders of magnitude
/// below a wrong offset or factor.
pub const TWIN_TOLERANCE: f64 = 1e-4;

fn failed(name: String, e: &Error) -> Check {
    Check {
        name,
        ok: false,
        values: 0,
        bit_equal_cpu: 0,
        worst: f64::INFINITY,
        note: e.to_string(),
    }
}

fn check_mathfn(gpu: &mut Gpu, kernels: &mut Kernels) -> Vec<Check> {
    let results = match probe_all(gpu, kernels, 4096) {
        Ok(r) => r,
        Err(e) => return vec![failed("mathfn".into(), &e)],
    };
    results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let deterministic = i < PROBE_DETERMINISTIC;
            Check {
                name: format!("mathfn/{}", r.name),
                // Our own functions must agree bit for bit; the device's own
                // operations are only reported.
                ok: !deterministic || r.bit_equal == r.values,
                values: r.values,
                bit_equal_cpu: r.bit_equal,
                worst: r.max_ulp as f64,
                note: if deterministic {
                    "(worst in ulp)".into()
                } else {
                    "(driver operation, reported only; worst in ulp)".into()
                },
            }
        })
        .collect()
}

/// One synthetic trunk at one row stage: every row of a bundle against the
/// CPU twin, the bundle against single-row passes, a chain in one pass
/// against step-by-step passes with commits, and discard-and-recompute.
fn check_stage(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    model: &TrunkModel,
    stage: u32,
    label: &str,
) -> Result<Vec<Check>> {
    let mut out = Vec::new();
    let mut opts = TrunkOptions::new(stage);
    opts.slots = stage + 2;
    opts.upload = UploadMode::GpuCopy;
    let mut trunk = Trunk::build(gpu, kernels, model, &opts, &CostModel::default())?;
    let run = (|| -> Result<()> {
        // Independent conversations, one row each, after a common first token.
        let inputs: Vec<Vec<f32>> = (0..stage + 1)
            .map(|i| synthetic_streams(model, 0x5000 + u64::from(i)))
            .collect();
        let mut want = Vec::new();
        for c in 0..stage {
            trunk.open(gpu, u64::from(c))?;
            let mut state = model.zero_state();
            let mut x = inputs[c as usize].clone();
            forward_ref(model, &mut x, &mut state);
            want.push(x);
        }
        let rows: Vec<PassRow> = (0..stage)
            .map(|c| PassRow {
                conversation: u64::from(c),
                parent: None,
            })
            .collect();
        for c in 0..stage {
            trunk.write_streams(gpu, c, &inputs[c as usize])?;
        }
        trunk.forward(gpu, &rows, RunMode::Measured)?;
        let mut bundle = Vec::new();
        let (mut worst, mut same, mut count) = (0f64, 0, 0);
        for c in 0..stage {
            let got = trunk.read_streams(gpu, c)?;
            let (dev, eq) = deviation(&got, &want[c as usize]);
            worst = worst.max(dev);
            same += eq;
            count += got.len();
            bundle.push(got);
        }
        out.push(Check {
            name: format!("{label}/r{stage}/cpu"),
            ok: worst <= TWIN_TOLERANCE,
            values: count,
            bit_equal_cpu: same,
            worst: worst / TWIN_TOLERANCE,
            note: format!("{} dispatches", trunk.dispatches()),
        });
        trunk.discard();
        // The same rows one at a time.
        let mut single_ok = true;
        for c in 0..stage {
            trunk.write_streams(gpu, 0, &inputs[c as usize])?;
            trunk.forward(gpu, &rows[c as usize..=c as usize], RunMode::Batched)?;
            single_ok &= bits_equal(&trunk.read_streams(gpu, 0)?, &bundle[c as usize]);
            trunk.discard();
        }
        out.push(Check {
            name: format!("{label}/r{stage}/bundle=single"),
            ok: single_ok,
            values: count,
            bit_equal_cpu: 0,
            worst: 0.0,
            note: String::new(),
        });
        // A chain of `stage` tokens of conversation 0 in one pass ...
        let chain: Vec<PassRow> = (0..stage)
            .map(|i| PassRow {
                conversation: 0,
                parent: i.checked_sub(1),
            })
            .collect();
        for i in 0..stage {
            trunk.write_streams(gpu, i, &inputs[i as usize])?;
        }
        trunk.forward(gpu, &chain, RunMode::Batched)?;
        let in_one: Vec<Vec<f32>> = (0..stage)
            .map(|i| trunk.read_streams(gpu, i))
            .collect::<Result<_>>()?;
        let state_one: Option<Vec<GdpLayerData>> = match &trunk.rows {
            Some(r) => Some(r.export_row(gpu, stage - 1)?),
            None => None,
        };
        // ... is discarded, then computed token by token with a commit each.
        trunk.discard();
        let mut chain_ok = true;
        for i in 0..stage {
            trunk.write_streams(gpu, 0, &inputs[i as usize])?;
            trunk.forward(gpu, &rows[..1], RunMode::Batched)?;
            chain_ok &= bits_equal(&trunk.read_streams(gpu, 0)?, &in_one[i as usize]);
            trunk.commit(&[0])?;
        }
        if let (Some(r), Some(one)) = (&trunk.rows, &state_one) {
            let stepped = r.export(gpu, 0)?;
            for (a, b) in stepped.iter().zip(one) {
                chain_ok &= bits_equal(&a.z, &b.z) && bits_equal(&a.window, &b.window);
            }
        }
        out.push(Check {
            name: format!("{label}/r{stage}/chain=steps"),
            ok: chain_ok,
            values: count,
            bit_equal_cpu: 0,
            worst: 0.0,
            note: String::new(),
        });
        Ok(())
    })();
    trunk.free(gpu);
    run.map(|()| out)
}

/// One GDP mixer in the shape of Mistral 5 Nano: a chain of two rows against
/// the CPU twin (streams and state).
fn check_nano(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<Check> {
    let model = synthetic_model(&SynthTrunk::nano("M"))?;
    let mut opts = TrunkOptions::new(2);
    opts.upload = UploadMode::GpuCopy;
    let mut trunk = Trunk::build(gpu, kernels, &model, &opts, &CostModel::default())?;
    let run = (|| -> Result<Check> {
        trunk.open(gpu, 0)?;
        let mut state = model.zero_state();
        let chain: Vec<PassRow> = (0..2)
            .map(|i: u32| PassRow {
                conversation: 0,
                parent: i.checked_sub(1),
            })
            .collect();
        let xs: Vec<Vec<f32>> = (0..2)
            .map(|i| synthetic_streams(&model, 0x6000 + i))
            .collect();
        for (i, x) in xs.iter().enumerate() {
            trunk.write_streams(gpu, i as u32, x)?;
        }
        let stats = trunk.forward(gpu, &chain, RunMode::Measured)?;
        let (mut worst, mut same, mut count) = (0f64, 0, 0);
        for (i, x) in xs.iter().enumerate() {
            let mut want = x.clone();
            forward_ref(&model, &mut want, &mut state);
            let got = trunk.read_streams(gpu, i as u32)?;
            let (dev, eq) = deviation(&got, &want);
            worst = worst.max(dev);
            same += eq;
            count += got.len();
        }
        if let Some(rows) = &trunk.rows {
            for (a, b) in rows.export_row(gpu, 1)?.iter().zip(&state) {
                for (got, want) in [(&a.z, &b.z), (&a.window, &b.window)] {
                    let (dev, eq) = deviation(got, want);
                    worst = worst.max(dev);
                    same += eq;
                    count += got.len();
                }
            }
        }
        Ok(Check {
            name: "trunk-nano/gdp/r2/cpu".into(),
            ok: worst <= TWIN_TOLERANCE,
            values: count,
            bit_equal_cpu: same,
            worst: worst / TWIN_TOLERANCE,
            note: format!(
                "{} dispatches, {} bytes read, longest submission {:.4} s",
                stats.dispatches, stats.weight_bytes, stats.longest_s
            ),
        })
    })();
    trunk.free(gpu);
    run
}

/// Checks the deterministic functions and the trunk sublayers at every row
/// stage against the CPU twin. `full` adds a GDP mixer in the real shape of
/// Mistral 5 Nano (the twin takes a few seconds on an optimised build).
pub fn self_test(gpu: &mut Gpu, kernels: &mut Kernels, full: bool) -> Vec<Check> {
    let mut out = check_mathfn(gpu, kernels);
    if full {
        match check_nano(gpu, kernels) {
            Ok(c) => out.push(c),
            Err(e) => out.push(failed("trunk-nano/gdp".into(), &e)),
        }
    }
    let cases = [
        ("trunk-bf16-fp8", WeightFormat::BF16, WeightFormat::FP8),
        ("trunk-i8", WeightFormat::int(8), WeightFormat::int(8)),
    ];
    for (label, gdp_format, ffn_format) in cases {
        let cfg = SynthTrunk {
            gdp_format,
            ffn_format,
            ..SynthTrunk::small()
        };
        let model = match synthetic_model(&cfg) {
            Ok(m) => m,
            Err(e) => {
                out.push(failed(label.to_string(), &e));
                continue;
            }
        };
        let stages: &[u32] = if gdp_format == WeightFormat::BF16 {
            &[1, 2, 4, 8]
        } else {
            &[4]
        };
        for &stage in stages {
            match check_stage(gpu, kernels, &model, stage, label) {
                Ok(c) => out.extend(c),
                Err(e) => out.push(failed(format!("{label}/r{stage}"), &e)),
            }
        }
    }
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Measures passes over a synthetic trunk (for the target device:
/// [`SynthTrunk::nano`]) at every row stage: a chain of `stage` rows per
/// pass, committed after every pass. Every pass is planned against the time
/// budget; if a submission comes close to it, the rate is lowered and the
/// program planned again.
pub fn measure_trunk(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    cfg: &SynthTrunk,
    label: &str,
    rounds: usize,
    cost: &CostModel,
) -> Result<Vec<Measurement>> {
    let model = synthetic_model(cfg)?;
    let budget = gpu.config().budget_s;
    let mut out = Vec::new();
    for stage in [1u32, 2, 4, 8] {
        let mut cost = *cost;
        let mut note = String::new();
        for attempt in 0..4 {
            let mut opts = TrunkOptions::new(stage);
            opts.upload = UploadMode::GpuCopy;
            opts.store_update = false;
            let mut trunk = Trunk::build(gpu, kernels, &model, &opts, &cost)?;
            let mut times = Vec::new();
            let mut longest = 0f64;
            let mut over = 0u32;
            let run = (|| -> Result<()> {
                trunk.open(gpu, 0)?;
                let chain: Vec<PassRow> = (0..stage)
                    .map(|i| PassRow {
                        conversation: 0,
                        parent: i.checked_sub(1),
                    })
                    .collect();
                for i in 0..stage {
                    trunk.write_streams(
                        gpu,
                        i,
                        &synthetic_streams(&model, 0x7000 + u64::from(i)),
                    )?;
                }
                for round in 0..rounds.max(1) + 1 {
                    let stats = trunk.forward(gpu, &chain, RunMode::Measured)?;
                    trunk.commit(&(0..stage).collect::<Vec<_>>())?;
                    longest = longest.max(stats.longest_s);
                    over += stats.over_budget;
                    // The first pass pays for first touches.
                    if round > 0 {
                        times.push(stats.total_s);
                    }
                }
                Ok(())
            })();
            let (dispatches, submissions, bytes) = (
                trunk.dispatches() as u32,
                trunk.submissions() as u32,
                trunk.weight_bytes(),
            );
            trunk.free(gpu);
            run?;
            if attempt < 3 && longest > 0.5 * budget {
                cost.weight_bytes_per_s *= 0.25 * budget / longest;
                note = format!("replanned after a submission of {longest:.3} s");
                continue;
            }
            let median_s = median(times);
            out.push(Measurement {
                kernel: format!("trunk/{label}/{}", cfg.pattern),
                stage,
                weight_bytes: bytes,
                median_s,
                gb_per_s: bytes as f64 / median_s.max(1e-9) / 1e9,
                submissions,
                dispatches,
                longest_submission_s: longest,
                over_budget: over,
                note: note.clone(),
            });
            break;
        }
    }
    Ok(out)
}
