//! Rigs of the search: synthetic operands in the real shapes, cold data
//! through rotating table sets and matrix copies, the check of a variant
//! against its twin, and the steps of a timed pass.

use crate::device::{BufferId, Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::expert_ref::{ExpertShape, ExpertWeights};
use crate::kernelgen::WeightFormat;
use crate::kernels::Kernels;
use crate::mathfn::same_bits;
use crate::pack::{PackedMatrix, dense_reference};
use crate::synth::{Rng, random_matrix};
use crate::variant::dense::{self as vd, DenseVariant};
use crate::variant::expert::{ExpertBuffers, ExpertVariant, Tables, WorkLimits};
use crate::variant::rig::{Dispatch, KernelSrc, Ledger, Mode, Pipelines, Span, Step, check_spans};
use moe_twin::variant::{ExpertOrder, expert_down, expert_hidden};

/// Words of the control slot of the standard kernels.
pub const CTL_WORDS: u64 = 8;

/// Outcome of checking a variant against its twin.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// Values compared.
    pub values: usize,
    /// Values with the twin's bits (the sign of a zero aside).
    pub bit_equal: usize,
    /// Largest deviation from the twin in units of the tolerance (0 when all
    /// bits agree).
    pub worst_vs_tol: f64,
    /// Whether the variant passed: all bits for a variant that claims an
    /// exact order, the tolerance otherwise.
    pub ok: bool,
    /// Word ranges replayed and checked before the run.
    pub spans_checked: usize,
}

/// Runs `f` over `0..n` on all cores and returns the results in order.
fn par_map<T: Send>(n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .min(n.max(1));
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|sc| {
        let chunks: Vec<&mut [Option<T>]> = out.chunks_mut(n.div_ceil(threads).max(1)).collect();
        let mut start = 0;
        for chunk in chunks {
            let s0 = start;
            start += chunk.len();
            sc.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(f(s0 + i));
                }
            });
        }
    });
    out.into_iter()
        .map(|v| v.expect("every index computed"))
        .collect()
}

/// Twin of the expert block (parallel over the chosen experts): the output
/// and, per item, the hidden units that are non-zero in any of its rows.
pub fn expert_twin(
    distinct: &[ExpertWeights],
    pool_sel: &[u32],
    weights: &[f32],
    x: &[f32],
    live: usize,
    order: ExpertOrder,
) -> (Vec<f32>, f64) {
    let shape = distinct[0].shape;
    let (l, k) = (shape.latent as usize, shape.top_k as usize);
    let d = distinct.len() as u32;
    let pairs = live * k;
    let res: Vec<(Vec<f32>, usize)> = par_map(pairs, &|p| {
        let (n, _) = (p / k, p % k);
        let ex = &distinct[(pool_sel[p] % d) as usize];
        let h = expert_hidden(ex, &x[n * l..(n + 1) * l], order);
        let zeros = h.iter().filter(|v| **v == 0.0).count();
        (expert_down(ex, &h, order), zeros)
    });
    let mut y = vec![0f32; live * l];
    let mut zeros = 0usize;
    for (p, (z, zc)) in res.iter().enumerate() {
        let n = p / k;
        zeros += zc;
        for o in 0..l {
            y[n * l + o] += weights[p] * z[o];
        }
    }
    let share = zeros as f64 / (pairs * shape.hidden as usize).max(1) as f64;
    (y, share)
}

/// Twin of the dense product (parallel over row chunks), in the standard
/// order or with fused multiply-adds.
pub fn dense_twin(m: &PackedMatrix, x: &[f32], live: usize, fma: bool) -> Vec<f32> {
    let rows = m.rows as usize;
    let rw = m.format.row_words(m.cols) as usize;
    let chunk = 256usize;
    let parts = rows.div_ceil(chunk);
    let res: Vec<Vec<f32>> = par_map(parts, &|c| {
        let r0 = c * chunk;
        let r1 = (r0 + chunk).min(rows);
        let sub = PackedMatrix {
            format: m.format,
            rows: (r1 - r0) as u32,
            cols: m.cols,
            words: m.words[r0 * rw..r1 * rw].to_vec(),
        };
        if fma {
            moe_twin::variant::dense_fma(&sub, crate::kernelgen::RowPlan::WIDE, x, live)
        } else {
            dense_reference(&sub, crate::kernelgen::RowPlan::WIDE, x, live).values
        }
    });
    let mut y = vec![0f32; live * rows];
    for (c, part) in res.iter().enumerate() {
        let r0 = c * chunk;
        let n_rows = part.len() / live;
        for n in 0..live {
            y[n * rows + r0..n * rows + r0 + n_rows]
                .copy_from_slice(&part[n * n_rows..(n + 1) * n_rows]);
        }
    }
    y
}

fn compare(got: &[f32], want: &[f32], exact: bool, tol: f64) -> (usize, f64, bool) {
    let mut equal = 0usize;
    let mut worst = 0f64;
    let mag = want
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(0f64, f64::max)
        .max(1e-30);
    for (g, w) in got.iter().zip(want) {
        if same_bits(*g, *w) {
            equal += 1;
        } else {
            let d = if g.is_finite() {
                (f64::from(*g) - f64::from(*w)).abs() / (tol * mag)
            } else {
                f64::INFINITY
            };
            worst = worst.max(d);
        }
    }
    let ok = got.len() == want.len()
        && if exact {
            equal == got.len()
        } else {
            worst <= 1.0
        };
    (equal, worst, ok)
}

/// Builds the pipelines of a kernel list.
pub fn pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    pipes: &mut Pipelines,
    srcs: &[KernelSrc],
) -> Result<Vec<PipelineId>> {
    srcs.iter().map(|k| pipes.get(gpu, kernels, k)).collect()
}

/// Operands of the expert block in one shape and row stage.
#[derive(Debug)]
pub struct ExpertRig {
    /// Block shape.
    pub shape: ExpertShape,
    /// Row stage (all rows live).
    pub stage: u32,
    /// Experts in the pool.
    pub pool: u32,
    /// Buffers.
    pub bufs: ExpertBuffers,
    /// Table sets, one per pass of a submission.
    pub sets: Vec<Tables>,
    /// Inputs.
    pub x: Vec<f32>,
    /// Whether the hidden units are made mostly zero (skipping kernels).
    pub skip: bool,
    own: Vec<BufferId>,
}

/// The expert pool of a rig (shared across row stages).
#[derive(Debug)]
pub struct ExpertPool {
    /// Distinct experts; pool slot `e` holds `distinct[e % len]`.
    pub distinct: Vec<ExpertWeights>,
    /// The record buffer.
    pub buffer: BufferId,
    /// Experts in the pool.
    pub experts: u32,
}

impl ExpertPool {
    /// Uploads `experts` records cycling through `distinct`.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        distinct: Vec<ExpertWeights>,
        experts: u32,
    ) -> Result<ExpertPool> {
        let shape = distinct[0].shape;
        let rw = u64::from(shape.record_words());
        let buffer = ledger.create(gpu, rw * 4 * u64::from(experts), false)?;
        let recs: Vec<Vec<u32>> = distinct.iter().map(|e| e.record()).collect();
        for e in 0..u64::from(experts) {
            gpu.write_u32(buffer, e * rw, &recs[(e as usize) % recs.len()])?;
        }
        Ok(ExpertPool {
            distinct,
            buffer,
            experts,
        })
    }

    /// Releases the buffer.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        ledger.destroy(gpu, self.buffer);
    }
}

impl ExpertRig {
    /// Allocates the work buffers and `sets` table sets. With
    /// `same_selection`, every row of a pass chooses the same experts (the
    /// best case of several rows: one item per expert carries all rows).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        pool: &ExpertPool,
        stage: u32,
        sets: usize,
        seed: u64,
        same_selection: bool,
        skip: bool,
    ) -> Result<ExpertRig> {
        let shape = pool.distinct[0].shape;
        let mut own = Vec::new();
        let mut mk =
            |gpu: &mut Gpu, ledger: &mut Ledger, words: u64, io: bool| -> Result<BufferId> {
                let b = ledger.create(gpu, words * 4, io)?;
                own.push(b);
                Ok(b)
            };
        let sizes = ExpertBuffers::sizes(shape, stage);
        let ctl = mk(gpu, ledger, CTL_WORDS, true)?;
        let x = mk(gpu, ledger, sizes[0].1, true)?;
        let hidden = mk(gpu, ledger, sizes[1].1, false)?;
        let part = mk(gpu, ledger, sizes[2].1, false)?;
        let mask = mk(gpu, ledger, sizes[3].1, false)?;
        let y = mk(gpu, ledger, sizes[4].1, true)?;
        let set_words = Tables::set_words(shape, stage);
        let tables = mk(gpu, ledger, u64::from(set_words) * sets as u64, true)?;
        let bufs = ExpertBuffers {
            ctl,
            pool: pool.buffer,
            x,
            hidden,
            part,
            mask,
            tables,
            y,
        };
        gpu.write_u32(ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        let mut rng = Rng(seed);
        // Positive inputs: the zero-share experts then give exact zeros.
        let xv: Vec<f32> = (0..stage * shape.latent)
            .map(|_| {
                let v = rng.unit();
                if skip { v.abs() * 0.5 } else { v * 0.5 }
            })
            .collect();
        gpu.write_f32(x, 0, &xv)?;
        let k = shape.top_k as usize;
        let mut tsets = Vec::new();
        for s in 0..sets {
            let pick = |rng: &mut Rng| -> Vec<u32> {
                let mut all: Vec<u32> = (0..pool.experts).collect();
                for i in 0..k.min(all.len()) {
                    let j = i + rng.below((all.len() - i) as u64) as usize;
                    all.swap(i, j);
                }
                all.truncate(k);
                all
            };
            let mut sel = Vec::new();
            let first = pick(&mut rng);
            for n in 0..stage {
                if same_selection || n == 0 {
                    sel.extend_from_slice(&first);
                } else {
                    sel.extend(pick(&mut rng));
                }
            }
            let weights: Vec<f32> = (0..sel.len())
                .map(|_| 0.02 + 0.2 * rng.unit().abs())
                .collect();
            let t = Tables::build(shape, stage, pool.experts, &sel, &weights, stage)?;
            gpu.write_u32(tables, s as u64 * u64::from(set_words), &t.words)?;
            tsets.push(t);
        }
        Ok(ExpertRig {
            shape,
            stage,
            pool: pool.experts,
            bufs,
            sets: tsets,
            x: xv,
            skip,
            own,
        })
    }

    /// Word offset of table set `s`.
    pub fn table_base(&self, s: usize) -> u32 {
        Tables::set_words(self.shape, self.stage) * s as u32
    }

    /// Bytes of expert records one pass of set `s` reads without skipping.
    pub fn record_bytes(&self, s: usize) -> u64 {
        self.sets[s].items.len() as u64 * u64::from(self.shape.record_words()) * 4
    }

    /// Steps of pass `i` (table set `i mod sets`), with every dispatch's
    /// word ranges checked against the buffers. `items` limits the items of
    /// the dispatches (the first rungs of the size ladder).
    pub fn steps(
        &self,
        gpu: &Gpu,
        v: ExpertVariant,
        i: usize,
        items: Option<u32>,
    ) -> Result<(Vec<Step>, usize)> {
        let s = i % self.sets.len();
        let t = &self.sets[s];
        let limits = WorkLimits::of(gpu, &self.bufs)?;
        let mut steps = v.steps(limits, self.shape, &self.bufs, t, self.table_base(s))?;
        let mut checked = 0;
        for st in &mut steps {
            if let Step::Dispatch(d) = st {
                let spans = v.spans(self.shape, d, t, CTL_WORDS);
                checked += check_spans(gpu, d, &spans, "expert variant")?;
                if let Some(lim) = items
                    && d.buffers[5] == self.bufs.tables
                {
                    d.grid[1] = d.grid[1].min(lim.max(1));
                }
            }
        }
        Ok((steps, checked))
    }

    /// Runs pass 0 once and compares the output with the twin of the
    /// variant's order (`want`: the twin's output for set 0).
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        v: ExpertVariant,
        want: &[f32],
        exact: bool,
    ) -> Result<Check> {
        let (steps, spans_checked) = self.steps(gpu, v, 0, None)?;
        gpu.write_u32(self.bufs.y, 0, &vec![0x7FC0_0000; want.len()])?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.bufs.y, 0, want.len())?;
        let (bit_equal, worst, ok) = compare(&got, want, exact, 1e-4);
        Ok(Check {
            values: got.len(),
            bit_equal,
            worst_vs_tol: worst,
            ok,
            spans_checked,
        })
    }

    /// Twin output of set 0 in `order`, and the share of zero hidden units.
    pub fn twin(&self, pool: &ExpertPool, order: ExpertOrder) -> (Vec<f32>, f64) {
        let t = &self.sets[0];
        expert_twin(
            &pool.distinct,
            &t.sel,
            &t.weights,
            &self.x,
            t.live as usize,
            order,
        )
    }

    /// Releases the work buffers (not the pool).
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

/// Operands of a dense product: `copies` identical copies of one matrix
/// (passes rotate through them), activations in both layouts.
#[derive(Debug)]
pub struct DenseRig {
    /// The matrix (one copy).
    pub matrix: PackedMatrix,
    /// Row stage (all rows live).
    pub stage: u32,
    /// Copies in the weight buffer.
    pub copies: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Weights: the copies one after the other.
    pub w: BufferId,
    /// Activations row-major.
    pub x: BufferId,
    /// Activations column-major (rows as vector components).
    pub xt: BufferId,
    /// Outputs.
    pub y: BufferId,
    /// Activation values, row-major.
    pub xv: Vec<f32>,
    own: Vec<BufferId>,
}

impl DenseRig {
    /// Uploads `copies` copies of a random matrix and the activations.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        format: WeightFormat,
        rows: u32,
        cols: u32,
        copies: u32,
        seed: u64,
    ) -> Result<DenseRig> {
        let matrix = random_matrix(format, rows, cols, seed);
        let mut own = Vec::new();
        let mut mk =
            |gpu: &mut Gpu, ledger: &mut Ledger, words: u64, io: bool| -> Result<BufferId> {
                let b = ledger.create(gpu, words * 4, io)?;
                own.push(b);
                Ok(b)
            };
        let n = matrix.words.len() as u64;
        let ctl = mk(gpu, ledger, CTL_WORDS, true)?;
        let w = mk(gpu, ledger, n * u64::from(copies), false)?;
        for c in 0..u64::from(copies) {
            gpu.write_u32(w, c * n, &matrix.words)?;
        }
        let stage = 8u32;
        let x = mk(gpu, ledger, u64::from(stage * cols), true)?;
        let xt = mk(
            gpu,
            ledger,
            u64::from(cols * 4 * vd::rowvec_width(stage)),
            true,
        )?;
        let y = mk(gpu, ledger, u64::from(stage * rows), true)?;
        let xv = crate::synth::random_vec((stage * cols) as usize, 1.0, seed ^ 0x55);
        gpu.write_f32(x, 0, &xv)?;
        Ok(DenseRig {
            matrix,
            stage,
            copies,
            ctl,
            w,
            x,
            xt,
            y,
            xv,
            own,
        })
    }

    /// Sets the live rows: the control slot and the column-major copy of
    /// the activations for `stage` rows.
    pub fn set_rows(&self, gpu: &mut Gpu, stage: u32) -> Result<()> {
        if stage > self.stage {
            return Err(Error::Range("dense rig: stage above 8".into()));
        }
        gpu.write_u32(self.ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        let cols = self.matrix.cols as usize;
        let nv = vd::rowvec_width(stage) as usize;
        let mut t = vec![0f32; cols * 4 * nv];
        for c in 0..cols {
            for n in 0..stage as usize {
                t[c * 4 * nv + n] = self.xv[n * cols + c];
            }
        }
        gpu.write_f32(self.xt, 0, &t)
    }

    /// Bytes of one copy.
    pub fn weight_bytes(&self) -> u64 {
        self.matrix.words.len() as u64 * 4
    }

    /// Steps of pass `i` (copy `i mod copies`), checked against the buffers.
    /// `rows` limits the matrix rows (the first rungs of the size ladder).
    pub fn steps(
        &self,
        gpu: &Gpu,
        v: DenseVariant,
        stage: u32,
        i: usize,
        rows: Option<u32>,
    ) -> Result<(Vec<Step>, usize)> {
        let m = &self.matrix;
        let nrows = rows.unwrap_or(m.rows).min(m.rows).max(1);
        let copy = (i as u64 % u64::from(self.copies)) * m.words.len() as u64;
        let w_base = u32::try_from(copy)
            .map_err(|_| Error::Range("dense rig: copy offset beyond 2^32 words".into()))?;
        let x = if v.rowvec() { self.xt } else { self.x };
        let y_limit = u32::try_from(gpu.buffer_bytes(self.y)? / 4)
            .map_err(|_| Error::Range("dense rig: output too large".into()))?;
        let d: Dispatch = vd::dispatch(
            v,
            stage,
            nrows,
            m.cols,
            stage,
            [self.ctl, self.w, x, self.y],
            w_base,
            y_limit,
        );
        // The y stride stays the full matrix height, so partial passes write
        // inside the same rows.
        let mut d = d;
        d.pc[7] = m.rows;
        let spans: Vec<Span> = vd::spans(v, m.format, stage, m.cols, stage, &d, CTL_WORDS);
        let checked = check_spans(gpu, &d, &spans, "dense variant")?;
        Ok((vec![Step::Dispatch(d)], checked))
    }

    /// Runs pass 0 once and compares the output with `want`.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        v: DenseVariant,
        stage: u32,
        want: &[f32],
    ) -> Result<Check> {
        self.set_rows(gpu, stage)?;
        let (steps, spans_checked) = self.steps(gpu, v, stage, 0, None)?;
        gpu.write_u32(self.y, 0, &vec![0x7FC0_0000; want.len()])?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.y, 0, want.len())?;
        let (bit_equal, worst, ok) = compare(&got, want, true, 1e-4);
        Ok(Check {
            values: got.len(),
            bit_equal,
            worst_vs_tol: worst,
            ok,
            spans_checked,
        })
    }

    /// Twin output for `stage` rows.
    pub fn twin(&self, stage: u32, fma: bool) -> Vec<f32> {
        let cols = self.matrix.cols as usize;
        dense_twin(
            &self.matrix,
            &self.xv[..stage as usize * cols],
            stage as usize,
            fma,
        )
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

/// The bandwidth probe: a workgroup of 256 lanes reads 64 Ki words with
/// consecutive lanes on consecutive words and folds them into one word.
///
/// p1 first word, p2 end word, p3 output base, p4 output limit. Grid
/// `(units, 1, 1)`.
pub fn bandwidth_kernel() -> KernelSrc {
    let id = "variant/bandwidth-read/ls256-u64".to_string();
    let mut s = crate::variant::rig::head(&id, 256, Mode::Full, &[]);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { uint o[]; } O;
void main() {
    uint base = pc.p[1] + gl_WorkGroupID.x * (LS * 64u);
    uint x = 0u;
    for (uint i = 0u; i < 64u; i++) {
        uint at = base + i * LS + gl_LocalInvocationID.x;
        if (at < pc.p[2]) x ^= W.w[at];
    }
    uint ob = pc.p[3] + gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    if (x == SINK_MARK && ob < pc.p[4]) O.o[ob] = x;
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Words one workgroup of the bandwidth probe reads.
pub const BANDWIDTH_UNIT_WORDS: u64 = 256 * 64;

/// Steps reading words `first..end` of `buf` with the bandwidth probe.
pub fn bandwidth_steps(
    gpu: &Gpu,
    ctl: BufferId,
    buf: BufferId,
    out: BufferId,
    first: u64,
    end: u64,
) -> Result<Vec<Step>> {
    let units = (end - first).div_ceil(BANDWIDTH_UNIT_WORDS);
    let words = gpu.buffer_bytes(buf)? / 4;
    if end > words || first > end {
        return Err(Error::Range(
            "bandwidth probe: range outside the buffer".into(),
        ));
    }
    let as32 = |v: u64| {
        u32::try_from(v)
            .map_err(|_| Error::Range("bandwidth probe: range beyond 2^32 words".into()))
    };
    let mut pc = [0u32; crate::device::PC_WORDS];
    pc[1] = as32(first)?;
    pc[2] = as32(end)?;
    pc[3] = 0;
    pc[4] = as32(gpu.buffer_bytes(out)? / 4)?;
    Ok(vec![Step::Dispatch(Dispatch {
        kernel: 0,
        buffers: [ctl, buf, out, out, out, out],
        pc,
        grid: [as32(units)?, 1, 1],
    })])
}
