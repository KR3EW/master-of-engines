//! Self test of every kernel against the scalar CPU reference, and short
//! measurements (weight bytes per second per row stage) that keep to the
//! time budget per submission. Used by the `vk_selftest` example; meant to
//! run on the target device with one command.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::dense::{DenseOp, DenseSpec};
use crate::device::{Gpu, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::expert::{ExpertBlock, ExpertPass, ExpertPlan, ExpertSpec};
use crate::expert_ref::{ExpertWeights, block_reference};
use crate::kernelgen::{ExpertShape, KernelKey, RowPlan, TOUCH_UNIT_WORDS, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::pack::{PackedMatrix, compare, dense_reference, tolerance};
use crate::seq::{Program, Stage, Work};
use crate::synth::{expert_bytes, random_experts, random_matrix, random_selection, random_vec};
use serde_json::{Value, json};

/// Result of one check.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// What was checked.
    pub name: String,
    /// Whether it passed.
    pub ok: bool,
    /// Values compared.
    pub values: usize,
    /// Values bit-identical to the CPU reference.
    pub bit_equal_cpu: usize,
    /// Largest deviation in units of the allowed tolerance.
    pub worst: f64,
    /// Error text or remark.
    pub note: String,
}

impl Check {
    /// The check as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name, "ok": self.ok, "values": self.values,
            "bit_equal_cpu": self.bit_equal_cpu, "worst_of_tolerance": self.worst,
            "note": self.note,
        })
    }
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The formats the dense kernel is generated for.
pub const DENSE_FORMATS: [WeightFormat; 7] = [
    WeightFormat::FP8,
    WeightFormat::int(8),
    WeightFormat::int(6),
    WeightFormat::int(5),
    WeightFormat::int(4),
    WeightFormat::MXFP4,
    WeightFormat::BF16,
];

struct DenseRig {
    arena: Arena,
    placements: Vec<usize>,
    m: PackedMatrix,
}

fn dense_rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    m: PackedMatrix,
    copies: u32,
) -> Result<DenseRig> {
    let mut plan = ArenaPlan::new(gpu.caps().max_buffer_bytes(), 4096)?;
    let placements: Vec<usize> = (0..copies)
        .map(|i| plan.place(&format!("w{i}"), u64::from(m.rows), m.row_bytes()))
        .collect::<Result<_>>()?;
    let mut arena = Arena::create(gpu, plan)?;
    let bytes = m.bytes();
    for p in &placements {
        arena.upload(gpu, kernels, *p, &bytes, UploadMode::GpuCopy)?;
    }
    Ok(DenseRig {
        arena,
        placements,
        m,
    })
}

fn dense_once(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    rig: &DenseRig,
    stage: u32,
    x: &[f32],
    live: u32,
) -> Result<Vec<f32>> {
    let m = &rig.m;
    let xb = gpu.create_buffer(u64::from(stage * m.cols) * 4)?;
    let yb = gpu.create_buffer(u64::from(stage * m.rows) * 4)?;
    let run = (|| {
        gpu.write_f32(xb, 0, x)?;
        let op = DenseOp::new(
            gpu,
            kernels,
            &rig.arena,
            DenseSpec {
                format: m.format,
                rows: m.rows,
                cols: m.cols,
                placement: rig.placements[0],
                stage,
                plan: RowPlan::WIDE,
                strict: true,
                x: xb,
                x_base: 0,
                y: yb,
                y_base: 0,
            },
            &CostModel::default(),
        )?;
        let r = op.run(gpu, live, RunMode::Measured);
        op.free(gpu);
        r?;
        gpu.read_f32(yb, 0, (live * m.rows) as usize)
    })();
    gpu.destroy_buffer(xb);
    gpu.destroy_buffer(yb);
    run
}

fn check_dense(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    format: WeightFormat,
    rows: u32,
) -> Vec<Check> {
    let cols = 3072;
    let mut out = Vec::new();
    let m = random_matrix(format, rows, cols, 0xD0 + u64::from(format.bits()));
    let rig = match dense_rig(gpu, kernels, m, 1) {
        Ok(r) => r,
        Err(e) => {
            return vec![failed(format!("dense/{}", format.name()), &e)];
        }
    };
    let x = random_vec(8 * cols as usize, 1.5, 0xE0);
    for stage in [1u32, 2, 4, 8] {
        let name = format!("dense/{}/r{stage}", format.name());
        let xs = &x[..(stage * cols) as usize];
        let result = (|| -> Result<Check> {
            let got = dense_once(gpu, kernels, &rig, stage, xs, stage)?;
            let want = dense_reference(&rig.m, RowPlan::WIDE, xs, stage as usize);
            let c = compare(&got, &want, tolerance(cols as usize));
            let last = (stage - 1) as usize;
            let alone = dense_once(
                gpu,
                kernels,
                &rig,
                1,
                &x[last * cols as usize..(last + 1) * cols as usize],
                1,
            )?;
            let same = bits_equal(&alone, &got[last * rows as usize..]);
            Ok(Check {
                name: name.clone(),
                ok: c.failures == 0 && same,
                values: c.count,
                bit_equal_cpu: c.bit_equal,
                worst: c.max_rel / tolerance(cols as usize),
                note: if same {
                    String::new()
                } else {
                    "row differs between bundle and single".into()
                },
            })
        })();
        out.push(result.unwrap_or_else(|e| failed(name, &e)));
    }
    rig.arena.free(gpu);
    out
}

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

pub(crate) struct ExpertRig {
    pub(crate) arena: Arena,
    placement: usize,
    shape: ExpertShape,
    count: u32,
}

/// Uploads `count` expert records; the distinct records in `experts` repeat.
pub(crate) fn expert_rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    experts: &[ExpertWeights],
    count: u32,
) -> Result<ExpertRig> {
    let shape = experts[0].shape;
    let unit = u64::from(shape.record_words()) * 4;
    let mut plan = ArenaPlan::new(gpu.caps().max_buffer_bytes(), 4096)?;
    let placement = plan.place("experts", u64::from(count), unit)?;
    let mut arena = Arena::create(gpu, plan)?;
    let bytes = expert_bytes(experts);
    let mut first = 0u64;
    while first < u64::from(count) {
        let n = (u64::from(count) - first).min(experts.len() as u64);
        arena.upload_units(
            gpu,
            kernels,
            placement,
            first,
            &bytes[..(n * unit) as usize],
            UploadMode::GpuCopy,
        )?;
        first += n;
    }
    Ok(ExpertRig {
        arena,
        placement,
        shape,
        count,
    })
}

pub(crate) struct BlockRig {
    block: ExpertBlock,
    x: crate::device::BufferId,
    y: crate::device::BufferId,
}

pub(crate) fn block_rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    rig: &ExpertRig,
    stage: u32,
    skip_zero: bool,
    plan: ExpertPlan,
    cost: &CostModel,
) -> Result<BlockRig> {
    let x = gpu.create_buffer(u64::from(stage * rig.shape.latent) * 4)?;
    let y = gpu.create_buffer(u64::from(stage * rig.shape.latent) * 4)?;
    let block = ExpertBlock::new(
        gpu,
        kernels,
        &rig.arena,
        ExpertSpec {
            shape: rig.shape,
            experts: rig.count,
            placement: rig.placement,
            stage,
            skip_zero,
            strict: true,
            plan,
            x,
            x_base: 0,
            y,
            y_base: 0,
        },
        cost,
    );
    match block {
        Ok(block) => Ok(BlockRig { block, x, y }),
        Err(e) => {
            gpu.destroy_buffer(x);
            gpu.destroy_buffer(y);
            Err(e)
        }
    }
}

impl BlockRig {
    pub(crate) fn run(
        &self,
        gpu: &mut Gpu,
        latent: u32,
        xs: &[f32],
        sel: &[u32],
        weights: &[f32],
        live: u32,
    ) -> Result<(Vec<f32>, ExpertPass)> {
        gpu.write_f32(self.x, 0, xs)?;
        let pass = self.block.run(gpu, sel, weights, live, RunMode::Measured)?;
        Ok((gpu.read_f32(self.y, 0, (live * latent) as usize)?, pass))
    }

    pub(crate) fn free(self, gpu: &mut Gpu) {
        self.block.free(gpu);
        gpu.destroy_buffer(self.x);
        gpu.destroy_buffer(self.y);
    }
}

fn check_experts(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    count: u32,
    stages: &[u32],
) -> Vec<Check> {
    let ex = random_experts(shape, count, 0xE7, None);
    let label = format!("experts/l{}-h{}", shape.latent, shape.hidden);
    let rig = match expert_rig(gpu, kernels, &ex, count) {
        Ok(r) => r,
        Err(e) => return vec![failed(label, &e)],
    };
    let (l, k) = (shape.latent as usize, shape.top_k as usize);
    let cost = CostModel::default();
    let mut out = Vec::new();
    for stage in stages {
        let stage = *stage;
        let name = format!("{label}/r{stage}");
        let x = random_vec(stage as usize * l, 1.0, 0x51 + u64::from(stage));
        let (sel, weights) = random_selection(shape, count, stage, 0x61 + u64::from(stage));
        let result = (|| -> Result<Check> {
            let want = block_reference(&ex, &x, &sel, &weights, stage as usize);
            let dense = block_rig(gpu, kernels, &rig, stage, false, ExpertPlan::DEFAULT, &cost)?;
            let d = dense.run(gpu, shape.latent, &x, &sel, &weights, stage);
            dense.free(gpu);
            let (yd, pd) = d?;
            let skip = block_rig(gpu, kernels, &rig, stage, true, ExpertPlan::DEFAULT, &cost)?;
            let s = skip.run(gpu, shape.latent, &x, &sel, &weights, stage);
            skip.free(gpu);
            let (ys, ps) = s?;
            let single = block_rig(gpu, kernels, &rig, 1, true, ExpertPlan::DEFAULT, &cost)?;
            let n = (stage - 1) as usize;
            let a = single.run(
                gpu,
                shape.latent,
                &x[n * l..(n + 1) * l],
                &sel[n * k..(n + 1) * k],
                &weights[n * k..(n + 1) * k],
                1,
            );
            single.free(gpu);
            let (ya, _) = a?;
            let mut worst = 0f64;
            let mut same_cpu = 0usize;
            let mut bad = 0usize;
            for (i, (g, w)) in yd.iter().zip(&want.y).enumerate() {
                if g.to_bits() == w.to_bits() {
                    same_cpu += 1;
                }
                let diff = (f64::from(*g) - f64::from(*w)).abs();
                if diff.is_nan() || diff > want.tol[i] {
                    bad += 1;
                }
                worst = worst.max(diff / want.tol[i]);
            }
            let mut notes = Vec::new();
            if bad > 0 {
                notes.push(format!("{bad} values outside the tolerance"));
            }
            if !bits_equal(&yd, &ys) {
                notes.push("skipping differs from dense".to_string());
            }
            if !bits_equal(&ya, &ys[n * l..]) {
                notes.push("row differs between bundle and single".to_string());
            }
            if ps.columns_read != want.columns_read {
                notes.push(format!(
                    "kernel read {} columns, reference expects {}",
                    ps.columns_read, want.columns_read
                ));
            }
            if pd.stats.dispatches != 3 {
                notes.push(format!("{} dispatches instead of 3", pd.stats.dispatches));
            }
            Ok(Check {
                name: name.clone(),
                ok: notes.is_empty(),
                values: yd.len(),
                bit_equal_cpu: same_cpu,
                worst,
                note: notes.join("; "),
            })
        })();
        out.push(result.unwrap_or_else(|e| failed(name, &e)));
    }
    rig.arena.free(gpu);
    out
}

fn check_uploads(gpu: &mut Gpu, kernels: &mut Kernels) -> Vec<Check> {
    let unit = 100u64 << 10;
    let data: Vec<u8> = random_vec((10 * unit) as usize / 4, 1.0, 9)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    [
        UploadMode::Direct,
        UploadMode::GpuCopy,
        UploadMode::DirectThenTouch,
    ]
    .into_iter()
    .map(|mode| {
        let name = format!("upload/{mode:?}");
        let result = (|| -> Result<bool> {
            let mut plan = ArenaPlan::new(256 << 10, 4096)?;
            let t = plan.place("t", 10, unit)?;
            let mut arena = Arena::create(gpu, plan)?;
            let r = arena
                .upload(gpu, kernels, t, &data, mode)
                .and_then(|_| arena.read_back(gpu, t));
            arena.free(gpu);
            Ok(r? == data)
        })();
        match result {
            Ok(ok) => Check {
                name,
                ok,
                values: data.len(),
                bit_equal_cpu: if ok { data.len() } else { 0 },
                worst: 0.0,
                note: String::new(),
            },
            Err(e) => failed(name, &e),
        }
    })
    .collect()
}

/// The expert shape of Mistral 5 Nano.
pub const NANO_EXPERTS: ExpertShape = ExpertShape {
    latent: 768,
    hidden: 4096,
    top_k: 10,
};

/// Checks every kernel against the CPU reference. `full` adds the expert
/// block in the real shape of Mistral 5 Nano (slow on a debug build).
pub fn self_test(gpu: &mut Gpu, kernels: &mut Kernels, full: bool) -> Vec<Check> {
    let mut out = check_uploads(gpu, kernels);
    for f in DENSE_FORMATS {
        out.extend(check_dense(gpu, kernels, f, 48));
    }
    let small = ExpertShape {
        latent: 96,
        hidden: 512,
        top_k: 10,
    };
    out.extend(check_experts(gpu, kernels, small, 40, &[1, 2, 4, 8]));
    if full {
        out.extend(check_experts(gpu, kernels, NANO_EXPERTS, 12, &[1, 4]));
    }
    out
}

/// One measured kernel at one row stage.
#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    /// Kernel and variant.
    pub kernel: String,
    /// Row stage (live rows = stage).
    pub stage: u32,
    /// Weight bytes read per pass (median pass).
    pub weight_bytes: u64,
    /// Median seconds per pass.
    pub median_s: f64,
    /// Weight gigabytes per second.
    pub gb_per_s: f64,
    /// Submissions per pass.
    pub submissions: u32,
    /// Dispatches per pass.
    pub dispatches: u32,
    /// Longest single submission over all passes, in seconds.
    pub longest_submission_s: f64,
    /// Submissions above the budget.
    pub over_budget: u32,
    /// Remark (for example a replanning step).
    pub note: String,
}

impl Measurement {
    /// The measurement as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "kernel": self.kernel, "stage": self.stage, "weight_bytes": self.weight_bytes,
            "median_s": self.median_s, "gb_per_s": self.gb_per_s,
            "submissions": self.submissions, "dispatches": self.dispatches,
            "longest_submission_s": self.longest_submission_s,
            "over_budget": self.over_budget, "note": self.note,
        })
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Lowers the assumed rate when a submission came close to the budget.
/// Returns whether the plan has to be rebuilt.
fn adapt(cost: &mut CostModel, longest_s: f64, budget_s: f64) -> bool {
    if longest_s > 0.5 * budget_s {
        cost.weight_bytes_per_s *= 0.25 * budget_s / longest_s;
        true
    } else {
        false
    }
}

/// Measures a first, small dense product and derives a cautious rate: half
/// of what was seen at the largest row stage. Everything later is planned
/// from this, so an unknown device starts with short submissions.
pub fn calibrate(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<CostModel> {
    let m = random_matrix(WeightFormat::FP8, 256, 3072, 1);
    let rig = dense_rig(gpu, kernels, m, 1)?;
    let x = random_vec(8 * 3072, 1.0, 2);
    let mut best = f64::MAX;
    let r = (|| -> Result<()> {
        for _ in 0..3 {
            let before = gpu.counters.seconds;
            dense_once(gpu, kernels, &rig, 8, &x, 8)?;
            best = best.min(gpu.counters.seconds - before);
        }
        Ok(())
    })();
    let bytes = 256.0 * rig.m.row_bytes() as f64;
    rig.arena.free(gpu);
    r?;
    Ok(CostModel {
        weight_bytes_per_s: (0.5 * bytes / best.max(1e-6)).clamp(1e5, 400e9),
        seconds_per_dispatch: 20e-6,
    })
}

/// Two counter-probes that tell what a kernel is bound by:
///
/// * `probe/read-only`: the touch kernel reads `bytes` of cold data with
///   almost no arithmetic (the ceiling for any kernel's weight rate);
/// * `probe/dispatch-only`: 256 dispatches that each read one word, in one
///   submission (the price of a dispatch; `median_s` is the whole submission).
///
/// The third probe, compute without memory traffic, is any kernel measured
/// with a single copy of small weights (`copies = 1`).
pub fn measure_probes(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    bytes: u64,
    rounds: usize,
    cost: &CostModel,
) -> Result<Vec<Measurement>> {
    const LS: u32 = 64;
    const COPIES: u64 = 4;
    let unit_bytes = u64::from(TOUCH_UNIT_WORDS) * 4;
    let bytes = (bytes.max(unit_bytes) / unit_bytes * unit_bytes)
        .min(gpu.caps().max_buffer_bytes() / COPIES / unit_bytes * unit_bytes);
    let pipeline = kernels.pipeline(gpu, &KernelKey::Touch { local_size: LS })?;
    let data = gpu.create_buffer(bytes * COPIES)?;
    let sums = gpu.create_buffer(u64::from(LS) * 4)?;
    let budget = gpu.config().budget_s;
    let result = (|| -> Result<Vec<Measurement>> {
        // Let the device write the pages first (a fill is a device write).
        gpu.run_once(&[vec![crate::device::Cmd::Fill {
            buffer: data,
            offset: 0,
            bytes: bytes * COPIES,
            value: 0x5A5A_A5A5,
        }]])?;
        let units = (bytes / unit_bytes) as u32;
        let mut cost = *cost;
        let mut note = String::new();
        let build = |gpu: &mut Gpu, cost: &CostModel| -> Result<Vec<Program>> {
            (0..COPIES)
                .map(|c| {
                    let first = (c * bytes / 4) as u32;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = first;
                    pc[2] = first + (bytes / 4) as u32;
                    Program::build(
                        gpu,
                        &[Stage::Work(Work {
                            label: "probe/read-only".into(),
                            pipeline,
                            buffers: [data, sums, sums, sums, sums],
                            pc,
                            x_groups: 1,
                            max_units: units,
                            seconds_per_unit: cost.seconds(unit_bytes),
                            weight_bytes_per_unit: unit_bytes,
                            barrier_before: false,
                            count_source: 0,
                        })],
                        cost.seconds_per_dispatch,
                    )
                })
                .collect()
        };
        let mut programs = build(gpu, &cost)?;
        let warm = programs[0].run(gpu, &[units], 1, RunMode::Measured)?;
        if adapt(&mut cost, warm.longest_s, budget) {
            for p in programs.drain(..) {
                p.free(gpu);
            }
            programs = build(gpu, &cost)?;
            note = format!("replanned at {:.3e} bytes/s", cost.weight_bytes_per_s);
        }
        let mut secs = Vec::new();
        let (mut longest, mut over, mut subs, mut disp) = (0f64, 0u32, 0u32, 0u32);
        for i in 0..rounds.max(1) {
            let p = programs[(i + 1) % programs.len()].run(gpu, &[units], 1, RunMode::Measured)?;
            secs.push(p.total_s);
            longest = longest.max(p.longest_s);
            over += p.over_budget;
            subs = p.submissions;
            disp = p.dispatches;
        }
        for p in programs {
            p.free(gpu);
        }
        let med = median(secs);
        let mut out = vec![Measurement {
            kernel: "probe/read-only".into(),
            stage: 1,
            weight_bytes: bytes,
            median_s: med,
            gb_per_s: bytes as f64 / med.max(1e-12) / 1e9,
            submissions: subs,
            dispatches: disp,
            longest_submission_s: longest,
            over_budget: over,
            note,
        }];

        // 256 dispatches of one word each, one submission.
        const N: usize = 256;
        let stages: Vec<Stage> = (0..N)
            .map(|i| {
                let mut pc = [0u32; PC_WORDS];
                pc[1] = (i * 64) as u32;
                pc[2] = pc[1] + 1;
                Stage::Work(Work {
                    label: "probe/dispatch-only".into(),
                    pipeline,
                    buffers: [data, sums, sums, sums, sums],
                    pc,
                    x_groups: 1,
                    max_units: 1,
                    seconds_per_unit: 0.0,
                    weight_bytes_per_unit: 0,
                    barrier_before: true,
                    count_source: 0,
                })
            })
            .collect();
        let program = Program::build(gpu, &stages, 0.0)?;
        let mut secs = Vec::new();
        let run = (|| -> Result<()> {
            for _ in 0..rounds.max(1) + 1 {
                secs.push(program.run(gpu, &[1], 1, RunMode::Measured)?.total_s);
            }
            Ok(())
        })();
        program.free(gpu);
        run?;
        let med = median(secs.split_off(1));
        out.push(Measurement {
            kernel: "probe/dispatch-only".into(),
            stage: 1,
            weight_bytes: 0,
            median_s: med,
            gb_per_s: 0.0,
            submissions: 1,
            dispatches: N as u32,
            longest_submission_s: med,
            over_budget: 0,
            note: format!(
                "{:.2} microseconds per dispatch with barrier",
                med / N as f64 * 1e6
            ),
        });
        Ok(out)
    })();
    gpu.destroy_buffer(data);
    gpu.destroy_buffer(sums);
    result
}

/// Measures the dense kernel in `format` for the row stages 1, 2, 4, 8.
/// Each pass reads another of `copies` copies of the matrix (cold data).
#[allow(clippy::too_many_arguments)]
pub fn measure_dense(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    format: WeightFormat,
    rows: u32,
    cols: u32,
    copies: u32,
    rounds: usize,
    cost: &CostModel,
) -> Result<Vec<Measurement>> {
    let rig = dense_rig(
        gpu,
        kernels,
        random_matrix(format, rows, cols, 77),
        copies.max(1),
    )?;
    let x = random_vec(8 * cols as usize, 1.0, 78);
    let budget = gpu.config().budget_s;
    let mut out = Vec::new();
    let r = (|| -> Result<()> {
        for stage in [1u32, 2, 4, 8] {
            let xb = gpu.create_buffer(u64::from(stage * cols) * 4)?;
            let yb = gpu.create_buffer(u64::from(stage * rows) * 4)?;
            gpu.write_f32(xb, 0, &x[..(stage * cols) as usize])?;
            let mut cost = *cost;
            let mut note = String::new();
            let build = |gpu: &mut Gpu, kernels: &mut Kernels, cost: &CostModel| {
                rig.placements
                    .iter()
                    .map(|p| {
                        DenseOp::new(
                            gpu,
                            kernels,
                            &rig.arena,
                            DenseSpec {
                                format,
                                rows,
                                cols,
                                placement: *p,
                                stage,
                                plan: RowPlan::WIDE,
                                strict: true,
                                x: xb,
                                x_base: 0,
                                y: yb,
                                y_base: 0,
                            },
                            cost,
                        )
                    })
                    .collect::<Result<Vec<DenseOp>>>()
            };
            let mut ops = build(gpu, kernels, &cost)?;
            // Warm-up (also builds the pipeline); replan if it came close to the budget.
            let warm = ops[0].run(gpu, stage, RunMode::Measured)?;
            if adapt(&mut cost, warm.longest_s, budget) {
                for op in ops.drain(..) {
                    op.free(gpu);
                }
                ops = build(gpu, kernels, &cost)?;
                note = format!("replanned at {:.3e} bytes/s", cost.weight_bytes_per_s);
            }
            let mut secs = Vec::new();
            let (mut longest, mut over, mut subs, mut disp, mut bytes) =
                (0f64, 0u32, 0u32, 0u32, 0u64);
            for i in 0..rounds.max(1) {
                let p = ops[(i + 1) % ops.len()].run(gpu, stage, RunMode::Measured)?;
                secs.push(p.total_s);
                longest = longest.max(p.longest_s);
                over += p.over_budget;
                subs = p.submissions;
                disp = p.dispatches;
                bytes = p.weight_bytes;
            }
            for op in ops {
                op.free(gpu);
            }
            gpu.destroy_buffer(xb);
            gpu.destroy_buffer(yb);
            let med = median(secs);
            out.push(Measurement {
                kernel: format!("dense/{}/{rows}x{cols}", format.name()),
                stage,
                weight_bytes: bytes,
                median_s: med,
                gb_per_s: bytes as f64 / med.max(1e-12) / 1e9,
                submissions: subs,
                dispatches: disp,
                longest_submission_s: longest,
                over_budget: over,
                note,
            });
        }
        Ok(())
    })();
    rig.arena.free(gpu);
    r.map(|()| out)
}

/// Measures the expert block for the row stages 1, 2, 4, 8, dense and
/// skipping. Every pass selects other experts out of `count` (cold data).
/// With `zero_share`, the weights are built so that this share of the
/// intermediate values is exactly zero.
pub fn measure_experts(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    count: u32,
    rounds: usize,
    zero_share: Option<f64>,
    cost: &CostModel,
) -> Result<Vec<Measurement>> {
    // A few distinct experts repeat over the block: the addresses differ,
    // which is what keeps the reads cold.
    let distinct = count.min(shape.top_k.max(8));
    let ex = random_experts(shape, distinct, 0xB1, zero_share);
    let rig = expert_rig(gpu, kernels, &ex, count)?;
    let l = shape.latent as usize;
    let budget = gpu.config().budget_s;
    let mut out = Vec::new();
    let r = (|| -> Result<()> {
        for skip in [false, true] {
            for stage in [1u32, 2, 4, 8] {
                let x: Vec<f32> = random_vec(stage as usize * l, 1.0, 0xC1)
                    .iter()
                    .map(|v| {
                        if zero_share.is_some() {
                            0.05 + v.abs()
                        } else {
                            *v
                        }
                    })
                    .collect();
                let mut cost = *cost;
                let mut note = String::new();
                let mut block =
                    block_rig(gpu, kernels, &rig, stage, skip, ExpertPlan::DEFAULT, &cost)?;
                let (sel, weights) = random_selection(shape, count, stage, 1);
                let (_, warm) = block.run(gpu, shape.latent, &x, &sel, &weights, stage)?;
                if adapt(&mut cost, warm.stats.longest_s, budget) {
                    block.free(gpu);
                    block = block_rig(gpu, kernels, &rig, stage, skip, ExpertPlan::DEFAULT, &cost)?;
                    note = format!("replanned at {:.3e} bytes/s", cost.weight_bytes_per_s);
                }
                let mut secs = Vec::new();
                let mut bytes = Vec::new();
                let (mut longest, mut over, mut subs, mut disp) = (0f64, 0u32, 0u32, 0u32);
                for i in 0..rounds.max(1) {
                    let (sel, weights) = random_selection(shape, count, stage, 2 + i as u64);
                    let (_, p) = block.run(gpu, shape.latent, &x, &sel, &weights, stage)?;
                    secs.push(p.stats.total_s);
                    bytes.push((p.up_bytes + p.down_bytes) as f64);
                    longest = longest.max(p.stats.longest_s);
                    over += p.stats.over_budget;
                    subs = p.stats.submissions;
                    disp = p.stats.dispatches;
                }
                block.free(gpu);
                let med = median(secs);
                let b = median(bytes);
                out.push(Measurement {
                    kernel: format!(
                        "experts/l{}-h{}/{}{}",
                        shape.latent,
                        shape.hidden,
                        if skip { "skip" } else { "dense" },
                        zero_share
                            .map(|z| format!("/zero{:.0}", z * 100.0))
                            .unwrap_or_default()
                    ),
                    stage,
                    weight_bytes: b as u64,
                    median_s: med,
                    gb_per_s: b / med.max(1e-12) / 1e9,
                    submissions: subs,
                    dispatches: disp,
                    longest_submission_s: longest,
                    over_budget: over,
                    note,
                });
            }
        }
        Ok(())
    })();
    rig.arena.free(gpu);
    r.map(|()| out)
}
