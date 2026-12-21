//! Rigs of the third search round: synthetic operands in the real shapes
//! of the packed tiers, cold data through rotating copies, the check of a
//! variant against its twin (bit for bit), and the steps of a timed pass.
//!
//! * [`DenseRig3`]: one dense form ([`Form`]), `copies` copies of a random
//!   matrix (and, on demand, the same copies in the padded layout),
//!   activations row- and column-major, and for forms as wide as the model
//!   the residual streams with the read parameters (fused read).
//! * [`ReadRig`], [`StateRig`]: the read and the state step of the GDP
//!   mixer in the model's shape.
//! * [`ChainRig`]: the GDP mixer without convolution and stream write:
//!   read, input projection (4-bit), state step, output projection (6-bit),
//!   with a barrier between the kernels as in the model.

use crate::device::{BufferId, Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::pack::{PackedMatrix, dense_reference};
use crate::synth::{Rng, random_matrix, random_vec};
use crate::variant::rig::{Dispatch, Ledger, Span, Step, check_spans};
use crate::variant3::dense::{self as v3d, DenseV3, FUSED_EPS, FUSED_STREAMS, Form};
use crate::variant3::gdp::{ReadV, StateV};
use moe_twin::trunk::{GdpParams, GdpShape, gdp_state_ref, read_ref};

/// Words of the control slot.
pub const CTL_WORDS: u64 = 8;

/// Outcome of a check against the twin.
#[derive(Debug, Clone, PartialEq)]
pub struct Check3 {
    /// Values compared.
    pub values: usize,
    /// Values with exactly the twin's bits.
    pub bit_equal: usize,
    /// Values equal up to the sign of a zero.
    pub equal_up_to_zero_sign: usize,
    /// Largest difference relative to the largest twin magnitude.
    pub worst_rel: f64,
    /// All bits equal.
    pub ok: bool,
    /// Word ranges replayed and checked before the run.
    pub spans_checked: usize,
}

/// Compares device values with the twin, bit for bit.
pub fn compare_bits(got: &[f32], want: &[f32], spans_checked: usize) -> Check3 {
    let mut bit_equal = 0;
    let mut zs = 0;
    let mut worst = 0f64;
    let mag = want
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(0f64, f64::max)
        .max(1e-30);
    for (g, w) in got.iter().zip(want) {
        if g.to_bits() == w.to_bits() {
            bit_equal += 1;
            zs += 1;
        } else if *g == 0.0 && *w == 0.0 {
            zs += 1;
        } else {
            let d = (f64::from(*g) - f64::from(*w)).abs() / mag;
            worst = worst.max(if d.is_finite() { d } else { f64::INFINITY });
        }
    }
    Check3 {
        values: got.len(),
        bit_equal,
        equal_up_to_zero_sign: zs,
        worst_rel: worst,
        ok: got.len() == want.len() && bit_equal == got.len(),
        spans_checked,
    }
}

/// Runs `f` over `0..n` on all cores and returns the results in order.
pub fn par_map<T: Send>(n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .min(n.max(1));
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|sc| {
        let mut start = 0;
        for chunk in out.chunks_mut(n.div_ceil(threads).max(1)) {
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

/// Twin of the dense product with plan `plan` for `live` rows of `x`
/// (parallel over row chunks); the result row-major by activation row.
pub fn dense_twin3(m: &PackedMatrix, plan: RowPlan, x: &[f32], live: usize) -> Vec<f32> {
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
        dense_reference(&sub, plan, x, live).values
    });
    let mut y = vec![0f32; live * rows];
    for (c, part) in res.iter().enumerate() {
        let r0 = c * chunk;
        let n_rows = part.len() / live.max(1);
        for n in 0..live {
            y[n * rows + r0..n * rows + r0 + n_rows]
                .copy_from_slice(&part[n * n_rows..(n + 1) * n_rows]);
        }
    }
    y
}

fn as32(v: u64, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Range(format!("{what}: beyond 2^32 words")))
}

/// Operands of one dense form.
#[derive(Debug)]
pub struct DenseRig3 {
    /// The form.
    pub form: Form,
    /// The matrix (one copy, standard layout).
    pub matrix: PackedMatrix,
    /// Copies in the weight buffers.
    pub copies: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Weights, standard layout.
    pub w: BufferId,
    /// Weights, padded layout (made on demand).
    pub w_pad: Option<BufferId>,
    /// Activations row-major (8 rows).
    pub x: BufferId,
    /// Activations column-major.
    pub xt: BufferId,
    /// Outputs.
    pub y: BufferId,
    /// Streams and read parameters (fused read), if the form is model-wide.
    pub sp: BufferId,
    /// Activation values (8 rows).
    pub xv: Vec<f32>,
    /// Stream values (8 rows of `S * cols`), empty if the form is not model-wide.
    pub streams: Vec<f32>,
    /// Read factors.
    pub factors: Vec<f32>,
    /// Read gains.
    pub gains: Vec<f32>,
    own: Vec<BufferId>,
}

/// Rows of the rigs' activation buffers.
pub const MAX_STAGE: u32 = 8;

impl DenseRig3 {
    /// Uploads `copies` copies of a random matrix of the form, activations,
    /// and (with `with_streams`, for `cols` a multiple of 64) streams.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        form: Form,
        copies: u32,
        seed: u64,
        with_streams: bool,
    ) -> Result<DenseRig3> {
        let matrix = random_matrix(form.format, form.rows, form.cols, seed);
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
        let cols = form.cols;
        let x = mk(gpu, ledger, u64::from(MAX_STAGE * cols), true)?;
        let xt = mk(
            gpu,
            ledger,
            u64::from(cols * 4 * v3d::rowvec_width(MAX_STAGE)),
            true,
        )?;
        let y = mk(gpu, ledger, u64::from(MAX_STAGE * form.rows), true)?;
        let xv = random_vec((MAX_STAGE * cols) as usize, 1.0, seed ^ 0x55);
        gpu.write_f32(x, 0, &xv)?;
        let model_wide = with_streams && cols.is_multiple_of(64);
        let (streams, factors, gains) = if model_wide {
            let s = random_vec(
                (MAX_STAGE * FUSED_STREAMS * cols) as usize,
                2.0,
                seed ^ 0x77,
            );
            let mut rng = Rng(seed ^ 0x99);
            let f: Vec<f32> = (0..FUSED_STREAMS)
                .map(|_| 0.3 + 0.2 * rng.unit().abs())
                .collect();
            let g: Vec<f32> = (0..cols).map(|_| 0.5 + 0.5 * rng.unit().abs()).collect();
            (s, f, g)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let sp_words = (streams.len() + factors.len() + gains.len()).max(4) as u64;
        let sp = mk(gpu, ledger, sp_words, true)?;
        if model_wide {
            gpu.write_f32(sp, 0, &streams)?;
            let p0 = streams.len() as u64;
            gpu.write_f32(sp, p0, &factors)?;
            gpu.write_f32(sp, p0 + factors.len() as u64, &gains)?;
        }
        Ok(DenseRig3 {
            form,
            matrix,
            copies,
            ctl,
            w,
            w_pad: None,
            x,
            xt,
            y,
            sp,
            xv,
            streams,
            factors,
            gains,
            own,
        })
    }

    /// Whether the rig carries streams for the fused read.
    pub fn has_streams(&self) -> bool {
        !self.streams.is_empty()
    }

    /// Makes the weights of `v`'s layout available (uploads the padded
    /// copies the first time); releases the padded copies if `v` does not
    /// need them.
    pub fn prepare(&mut self, gpu: &mut Gpu, ledger: &mut Ledger, v: DenseV3) -> Result<()> {
        if v.pad() && self.w_pad.is_none() {
            let words = v3d::relayout(v, &self.form, &self.matrix.words);
            let n = words.len() as u64;
            let b = ledger.create(gpu, n * 4 * u64::from(self.copies), false)?;
            for c in 0..u64::from(self.copies) {
                gpu.write_u32(b, c * n, &words)?;
            }
            self.w_pad = Some(b);
        } else if !v.pad()
            && let Some(b) = self.w_pad.take()
        {
            ledger.destroy(gpu, b);
        }
        Ok(())
    }

    /// Sets the live rows: control slot and the column-major activations.
    pub fn set_rows(&self, gpu: &mut Gpu, stage: u32) -> Result<()> {
        if stage > MAX_STAGE {
            return Err(Error::Range("dense rig: stage above 8".into()));
        }
        gpu.write_u32(self.ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        let cols = self.form.cols as usize;
        let nv = v3d::rowvec_width(stage) as usize;
        let mut t = vec![0f32; cols * 4 * nv];
        for c in 0..cols {
            for n in 0..stage as usize {
                t[c * 4 * nv + n] = self.xv[n * cols + c];
            }
        }
        gpu.write_f32(self.xt, 0, &t)
    }

    /// Bytes of one copy (standard layout).
    pub fn weight_bytes(&self) -> u64 {
        self.matrix.words.len() as u64 * 4
    }

    /// Steps of pass `i` (copy `i mod copies`) for the first `rows` matrix
    /// rows (all by default), checked against the buffers.
    pub fn steps(
        &self,
        gpu: &Gpu,
        v: DenseV3,
        stage: u32,
        i: usize,
        rows: Option<u32>,
    ) -> Result<(Vec<Step>, usize)> {
        let f = &self.form;
        let nrows = rows.unwrap_or(f.rows).min(f.rows).max(1);
        let words = f.matrix_words(v);
        let copy = (i as u64 % u64::from(self.copies)) * words;
        let w = if v.pad() {
            self.w_pad
                .ok_or_else(|| Error::Plan("padded weights not prepared".into()))?
        } else {
            self.w
        };
        let x = if v.rowvec() { self.xt } else { self.x };
        let y_limit = as32(gpu.buffer_bytes(self.y)? / 4, "dense rig output")?;
        let mut d: Dispatch = v3d::dispatch(
            v,
            f,
            stage,
            nrows,
            stage,
            [self.ctl, w, x, self.y, self.sp],
            as32(copy, "dense rig copy offset")?,
            y_limit,
        )?;
        // The y stride stays the full matrix height.
        d.pc[7] = f.rows;
        if v.fused_read() {
            if !self.has_streams() {
                return Err(Error::Plan("the rig has no streams".into()));
            }
            let stride = FUSED_STREAMS * f.cols;
            v3d::set_streams(&mut d, 0, stride, MAX_STAGE * stride);
        }
        let spans: Vec<Span> = v3d::spans(v, f, stage, stage, &d, CTL_WORDS);
        let checked = check_spans(gpu, &d, &spans, "dense variant")?;
        Ok((vec![Step::Dispatch(d)], checked))
    }

    /// Runs pass 0 once and compares the output with `want` bit for bit.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        v: DenseV3,
        stage: u32,
        want: &[f32],
    ) -> Result<Check3> {
        self.set_rows(gpu, stage)?;
        let (steps, spans_checked) = self.steps(gpu, v, stage, 0, None)?;
        // Every output row of the stage, poisoned first.
        let n = (stage * self.form.rows) as usize;
        gpu.write_u32(self.y, 0, &vec![0x7FC0_0000; n])?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.y, 0, n)?;
        Ok(compare_bits(&got, want, spans_checked))
    }

    /// The activations a variant multiplies (the read of the streams for
    /// the fused read), `stage` rows.
    pub fn inputs(&self, stage: u32, fused: bool) -> Vec<f32> {
        let cols = self.form.cols as usize;
        if !fused {
            return self.xv[..stage as usize * cols].to_vec();
        }
        let s = FUSED_STREAMS as usize;
        let mut x = Vec::with_capacity(stage as usize * cols);
        for n in 0..stage as usize {
            let st = &self.streams[n * s * cols..(n + 1) * s * cols];
            x.extend(read_ref(st, cols, &self.factors, &self.gains, FUSED_EPS));
        }
        x
    }

    /// Twin output for `stage` rows (row-major by activation row).
    pub fn twin(&self, stage: u32, fused: bool) -> Vec<f32> {
        let x = self.inputs(stage, fused);
        dense_twin3(&self.matrix, self.form.plan, &x, stage as usize)
    }

    /// Releases the buffers.
    pub fn free(mut self, gpu: &mut Gpu, ledger: &mut Ledger) {
        if let Some(b) = self.w_pad.take() {
            ledger.destroy(gpu, b);
        }
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

/// Model width and streams of the GDP rigs (the model's).
pub const D: u32 = 3072;
/// Streams of the GDP rigs.
pub const STREAMS: u32 = 3;
/// RMSNorm epsilon of the GDP rigs.
pub const EPS: f32 = 1e-5;

fn ctl_words(gpu: &mut Gpu, ctl: BufferId, units: u32, live: u32) -> Result<()> {
    gpu.write_u32(ctl, 0, &[0, 0, 0, 0, units, live, 0, 0])
}

/// The read of the GDP mixer.
#[derive(Debug)]
pub struct ReadRig {
    /// Row stage.
    pub stage: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Work buffer: streams (`stage` rows of `S * d`), then outputs.
    pub work: BufferId,
    /// Parameters: factors, then gains.
    pub params: BufferId,
    /// Stream values.
    pub streams: Vec<f32>,
    /// Factors.
    pub factors: Vec<f32>,
    /// Gains.
    pub gains: Vec<f32>,
    own: Vec<BufferId>,
}

impl ReadRig {
    /// Allocates and fills the operands.
    pub fn new(gpu: &mut Gpu, ledger: &mut Ledger, stage: u32, seed: u64) -> Result<ReadRig> {
        let n = u64::from(stage * STREAMS * D);
        let mut own = Vec::new();
        let ctl = ledger.create(gpu, CTL_WORDS * 4, true)?;
        own.push(ctl);
        let work = ledger.create(gpu, (n + u64::from(stage * D)) * 4, true)?;
        own.push(work);
        let params = ledger.create(gpu, u64::from(STREAMS + D) * 4, true)?;
        own.push(params);
        ctl_words(gpu, ctl, stage, stage)?;
        let streams = random_vec(n as usize, 2.0, seed);
        let mut rng = Rng(seed ^ 0x33);
        let factors: Vec<f32> = (0..STREAMS).map(|_| 0.3 + 0.2 * rng.unit().abs()).collect();
        let gains: Vec<f32> = (0..D).map(|_| 0.5 + 0.5 * rng.unit().abs()).collect();
        gpu.write_f32(work, 0, &streams)?;
        gpu.write_f32(params, 0, &factors)?;
        gpu.write_f32(params, u64::from(STREAMS), &gains)?;
        Ok(ReadRig {
            stage,
            ctl,
            work,
            params,
            streams,
            factors,
            gains,
            own,
        })
    }

    /// The dispatch of the read (one workgroup per row).
    pub fn dispatch(&self) -> Dispatch {
        let mut pc = [0u32; crate::device::PC_WORDS];
        pc[1] = 0;
        pc[2] = STREAMS * D;
        pc[3] = self.stage * STREAMS * D;
        pc[4] = D;
        pc[5] = 0;
        Dispatch {
            kernel: 0,
            buffers: [
                self.ctl,
                self.work,
                self.work,
                self.work,
                self.params,
                self.params,
            ],
            pc,
            grid: [1, self.stage, 1],
        }
    }

    /// Word ranges of the read.
    pub fn spans(&self, d: &Dispatch) -> Vec<Span> {
        let s = u64::from(self.stage);
        vec![
            Span::read(0, 0, CTL_WORDS),
            Span::read(3, 0, s * u64::from(STREAMS * D)),
            Span::write(3, u64::from(d.pc[3]), u64::from(d.pc[3]) + s * u64::from(D)),
            Span::read(4, 0, u64::from(STREAMS + D)),
        ]
    }

    /// Steps of a pass, checked.
    pub fn steps(&self, gpu: &Gpu) -> Result<(Vec<Step>, usize)> {
        let d = self.dispatch();
        let n = check_spans(gpu, &d, &self.spans(&d), "read")?;
        Ok((vec![Step::Dispatch(d)], n))
    }

    /// Twin of all rows.
    pub fn twin(&self) -> Vec<f32> {
        let w = (STREAMS * D) as usize;
        (0..self.stage as usize)
            .flat_map(|n| {
                read_ref(
                    &self.streams[n * w..(n + 1) * w],
                    D as usize,
                    &self.factors,
                    &self.gains,
                    EPS,
                )
            })
            .collect()
    }

    /// Runs a pass and compares with the twin.
    pub fn check(&self, gpu: &mut Gpu, pipes: &[PipelineId], want: &[f32]) -> Result<Check3> {
        let (steps, n) = self.steps(gpu)?;
        let out = u64::from(self.stage * STREAMS * D);
        gpu.write_u32(self.work, out, &vec![0x7FC0_0000; want.len()])?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.work, out, want.len())?;
        Ok(compare_bits(&got, want, n))
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

/// Small tensors of a synthetic GDP mixer.
pub fn gdp_params(shape: &GdpShape, seed: u64) -> GdpParams {
    let mut rng = Rng(seed);
    let h = shape.heads as usize;
    GdpParams {
        read_factors: vec![0.5; STREAMS as usize],
        norm_gain: vec![1.0; D as usize],
        taps: vec![0.0; (shape.channels() * shape.taps) as usize],
        neg_exp_a: (0..h).map(|_| -(0.2 + 0.5 * rng.unit().abs())).collect(),
        dt_bias: (0..h).map(|_| 0.5 * rng.unit()).collect(),
        out_gain: (0..h * shape.value_dim as usize)
            .map(|_| 0.5 + 0.5 * rng.unit().abs())
            .collect(),
        keep: vec![0.9; STREAMS as usize],
        write: vec![1.0; STREAMS as usize],
    }
}

/// The state step of the GDP mixer: `sets` sets of `stage + 1` state slots
/// (passes rotate through them), the projection outputs of `stage` rows.
#[derive(Debug)]
pub struct StateRig {
    /// Shape.
    pub shape: GdpShape,
    /// Row stage.
    pub stage: u32,
    /// Slot sets.
    pub sets: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Work buffer: projection outputs, then the outputs of the step.
    pub work: BufferId,
    /// Parameters, then the row tables.
    pub params: BufferId,
    /// State slots.
    pub state: BufferId,
    /// Host copy of the parameters.
    pub p: GdpParams,
    /// Projection outputs (`stage` rows of `proj_rows`).
    pub proj: Vec<f32>,
    /// Initial state of every set (slot 0).
    pub z0: Vec<f32>,
    /// Word offset of the projection outputs (0) and their stride.
    pub proj_stride: u32,
    /// Word offset of the outputs.
    pub out_base: u32,
    /// Word offset of the row tables in the parameters.
    pub tables: u32,
    own: Vec<BufferId>,
}

impl StateRig {
    /// Allocates and fills the operands in the model's shape: random
    /// projection outputs at word 0 of an own work buffer.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        stage: u32,
        sets: u32,
        seed: u64,
    ) -> Result<StateRig> {
        Self::with_shape(gpu, ledger, GdpShape::NANO, stage, sets, seed)
    }

    /// As [`StateRig::new`] in another GDP shape (tests of small devices).
    pub fn with_shape(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        shape: GdpShape,
        stage: u32,
        sets: u32,
        seed: u64,
    ) -> Result<StateRig> {
        shape.check()?;
        let proj_stride = shape.proj_rows().next_multiple_of(4);
        let out_base = stage * proj_stride;
        let mut own = Vec::new();
        let ctl = ledger.create(gpu, CTL_WORDS * 4, true)?;
        own.push(ctl);
        let work = ledger.create(
            gpu,
            u64::from(out_base + stage * shape.gate_len()) * 4,
            true,
        )?;
        own.push(work);
        let h = shape.heads;
        let pwords = 2 * h + shape.gate_len();
        let tables = pwords.next_multiple_of(4);
        let params = ledger.create(
            gpu,
            u64::from(tables + sets * stage * crate::trunkgen::RT_WORDS) * 4,
            true,
        )?;
        own.push(params);
        let z = u64::from(shape.z_len());
        let state = ledger.create(gpu, z * 4 * u64::from(sets * (stage + 1)), false)?;
        own.push(state);
        ctl_words(gpu, ctl, h, stage)?;
        let p = gdp_params(&shape, seed);
        gpu.write_f32(params, 0, &p.neg_exp_a)?;
        gpu.write_f32(params, u64::from(h), &p.dt_bias)?;
        gpu.write_f32(params, u64::from(2 * h), &p.out_gain)?;
        // Row tables: in set s, row n reads slot n and writes slot n + 1.
        for s in 0..sets {
            let mut t = Vec::new();
            for n in 0..stage {
                let slot = |k: u32| -> Result<u32> {
                    as32((u64::from(s * (stage + 1) + k)) * z, "state slot offset")
                };
                t.extend_from_slice(&[
                    if n == 0 {
                        crate::trunkgen::RT_NONE
                    } else {
                        n - 1
                    },
                    slot(n)?,
                    slot(n + 1)?,
                    0,
                ]);
            }
            gpu.write_u32(
                params,
                u64::from(tables + s * stage * crate::trunkgen::RT_WORDS),
                &t,
            )?;
        }
        let proj = Self::random_proj(&shape, stage, proj_stride, seed);
        gpu.write_f32(work, 0, &proj)?;
        let z0 = random_vec(shape.z_len() as usize, 0.05, seed ^ 0x2D);
        for s in 0..sets {
            gpu.write_f32(state, u64::from(s * (stage + 1)) * z, &z0)?;
        }
        Ok(StateRig {
            shape,
            stage,
            sets,
            ctl,
            work,
            params,
            state,
            p,
            proj,
            z0,
            proj_stride,
            out_base,
            tables,
            own,
        })
    }

    /// Plausible projection outputs (keys, values, gate, decay, beta).
    pub fn random_proj(shape: &GdpShape, stage: u32, stride: u32, seed: u64) -> Vec<f32> {
        let mut v = random_vec((stage * stride) as usize, 1.0, seed ^ 0x11);
        let c = shape.channels() as usize;
        for n in 0..stage as usize {
            for x in &mut v[n * stride as usize + c..(n + 1) * stride as usize] {
                *x *= 2.0;
            }
        }
        v
    }

    /// The dispatch of pass `i` (set `i mod sets`) with projection outputs at
    /// `proj_base` (stride `proj_stride`) and outputs at `out_base` in `work`.
    pub fn dispatch_at(&self, i: usize, work: BufferId, proj_base: u32, out_base: u32) -> Dispatch {
        let s = (i as u32) % self.sets;
        let mut pc = [0u32; crate::device::PC_WORDS];
        pc[1] = proj_base;
        pc[2] = self.proj_stride;
        pc[3] = 0;
        pc[4] = self.tables + s * self.stage * crate::trunkgen::RT_WORDS;
        pc[5] = 0;
        pc[6] = out_base;
        pc[7] = self.shape.gate_len();
        Dispatch {
            kernel: 0,
            buffers: [self.ctl, self.state, work, work, self.params, self.params],
            pc,
            grid: [1, self.shape.heads, 1],
        }
    }

    /// Word ranges of a state dispatch, from the row table it names.
    pub fn spans(&self, d: &Dispatch) -> Vec<Span> {
        let z = u64::from(self.shape.z_len());
        let s = u64::from(self.stage);
        let set = u64::from((d.pc[4] - self.tables) / (self.stage * crate::trunkgen::RT_WORDS));
        let first = set * (s + 1) * z;
        let stride = u64::from(d.pc[2]);
        // In words; bindings 1 and 2 are vector views of the same words.
        vec![
            Span::read(0, 0, CTL_WORDS),
            Span::read(1, first, first + (s + 1) * z),
            Span::write(1, first + z, first + (s + 1) * z),
            Span::read(2, u64::from(d.pc[1]), u64::from(d.pc[1]) + s * stride),
            Span::read(3, u64::from(d.pc[1]), u64::from(d.pc[1]) + s * stride),
            Span::write(
                3,
                u64::from(d.pc[6]),
                u64::from(d.pc[6]) + s * u64::from(d.pc[7]),
            ),
            Span::read(
                4,
                0,
                u64::from(d.pc[4]) + s * u64::from(crate::trunkgen::RT_WORDS),
            ),
        ]
    }

    /// Steps of pass `i`, checked.
    pub fn steps(&self, gpu: &Gpu, i: usize) -> Result<(Vec<Step>, usize)> {
        let d = self.dispatch_at(i, self.work, 0, self.out_base);
        let n = check_spans(gpu, &d, &self.spans(&d), "state")?;
        Ok((vec![Step::Dispatch(d)], n))
    }

    /// Twin: outputs of all rows, then the state the last row wrote.
    pub fn twin_of(&self, proj: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut z = self.z0.clone();
        let mut out = Vec::new();
        let st = self.proj_stride as usize;
        for n in 0..self.stage as usize {
            out.extend(gdp_state_ref(
                &self.shape,
                EPS,
                &self.p,
                &proj[n * st..(n + 1) * st],
                &mut z,
            ));
        }
        (out, z)
    }

    /// Runs pass 0 and compares outputs and the last state with the twin.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        want: &(Vec<f32>, Vec<f32>),
    ) -> Result<(Check3, Check3)> {
        let (steps, n) = self.steps(gpu, 0)?;
        gpu.write_u32(
            self.work,
            u64::from(self.out_base),
            &vec![0x7FC0_0000; want.0.len()],
        )?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.work, u64::from(self.out_base), want.0.len())?;
        let z = u64::from(self.shape.z_len());
        let zgot = gpu.read_f32(self.state, u64::from(self.stage) * z, want.1.len())?;
        Ok((
            compare_bits(&got, &want.0, n),
            compare_bits(&zgot, &want.1, n),
        ))
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

/// The plan of the GDP output projection (two rows per workgroup of 64).
pub const WO_PLAN: RowPlan = RowPlan {
    local_size: 64,
    group_rows: 2,
    grid_width: 8,
    stagger: 0,
    ahead: 1,
};

/// The kernels of a chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainKinds {
    /// Read (ignored with a fused projection).
    pub read: ReadV,
    /// Input projection.
    pub proj: DenseV3,
    /// State step.
    pub state: StateV,
    /// Output projection.
    pub wo: DenseV3,
}

/// The GDP mixer without convolution and stream write.
#[derive(Debug)]
pub struct ChainRig {
    /// Row stage.
    pub stage: u32,
    /// Read operands (its work buffer is the chain's work buffer).
    pub read: ReadRig,
    /// State operands (slot sets, parameters, row tables).
    pub state: StateRig,
    /// Input projection.
    pub proj: DenseRig3,
    /// Output projection.
    pub wo: DenseRig3,
    /// Chain work buffer.
    pub work: BufferId,
    /// Word offsets in `work`: streams, read parameters, read output,
    /// projection output, state output, chain output.
    pub at: [u32; 6],
    own: Vec<BufferId>,
}

impl ChainRig {
    /// Allocates the chain for `stage` rows.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        stage: u32,
        proj_copies: u32,
        wo_copies: u32,
        sets: u32,
        seed: u64,
    ) -> Result<ChainRig> {
        let shape = GdpShape::NANO;
        let read = ReadRig::new(gpu, ledger, stage, seed)?;
        let state = StateRig::new(gpu, ledger, stage, sets, seed ^ 0x5151)?;
        let proj = DenseRig3::new(
            gpu,
            ledger,
            Form {
                format: WeightFormat::int_e4m4(4),
                rows: shape.proj_rows(),
                cols: D,
                plan: RowPlan::WIDE,
            },
            proj_copies,
            seed ^ 0xA1,
            false,
        )?;
        let wo = DenseRig3::new(
            gpu,
            ledger,
            Form {
                format: WeightFormat::int_e4m4(6),
                rows: D,
                cols: shape.gate_len(),
                plan: WO_PLAN,
            },
            wo_copies,
            seed ^ 0xB2,
            false,
        )?;
        let s = stage;
        let streams = 0u32;
        let rparams = streams + s * STREAMS * D;
        let read_out = (rparams + STREAMS + D).next_multiple_of(4);
        let proj_out = read_out + s * D;
        let gated = proj_out + s * state.proj_stride;
        let out = gated + s * shape.gate_len();
        let end = out + s * D;
        let work = ledger.create(gpu, u64::from(end) * 4, true)?;
        gpu.write_f32(work, u64::from(streams), &read.streams)?;
        gpu.write_f32(work, u64::from(rparams), &read.factors)?;
        gpu.write_f32(work, u64::from(rparams + STREAMS), &read.gains)?;
        gpu.write_u32(proj.ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        gpu.write_u32(wo.ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        Ok(ChainRig {
            stage,
            read,
            state,
            proj,
            wo,
            work,
            at: [streams, rparams, read_out, proj_out, gated, out],
            own: vec![work],
        })
    }

    /// Steps of pass `i`, every dispatch checked against its buffers.
    pub fn steps(&self, gpu: &Gpu, k: ChainKinds, i: usize) -> Result<(Vec<Step>, usize)> {
        let [streams, rparams, read_out, proj_out, gated, out] = self.at;
        let s = self.stage;
        let wlimit = as32(gpu.buffer_bytes(self.work)? / 4, "chain work")?;
        let mut steps = Vec::new();
        let mut checked = 0;
        let fused = k.proj.fused_read();
        if !fused {
            let mut d = self.read.dispatch();
            d.buffers = [
                self.read.ctl,
                self.work,
                self.work,
                self.work,
                self.read.params,
                self.read.params,
            ];
            d.pc[1] = streams;
            d.pc[3] = read_out;
            let sp = vec![
                Span::read(0, 0, CTL_WORDS),
                Span::read(3, 0, u64::from(s * STREAMS * D)),
                Span::write(3, u64::from(read_out), u64::from(read_out + s * D)),
                Span::read(4, 0, u64::from(STREAMS + D)),
            ];
            checked += check_spans(gpu, &d, &sp, "chain read")?;
            d.kernel = 0;
            steps.push(Step::Dispatch(d));
            steps.push(Step::Barrier);
        }
        // Input projection.
        let pf = &self.proj.form;
        let pw = if k.proj.pad() {
            self.proj
                .w_pad
                .ok_or_else(|| Error::Plan("padded weights not prepared".into()))?
        } else {
            self.proj.w
        };
        let copy = (i as u64 % u64::from(self.proj.copies)) * pf.matrix_words(k.proj);
        let mut d = v3d::dispatch(
            k.proj,
            pf,
            s,
            pf.rows,
            s,
            [self.proj.ctl, pw, self.work, self.work, self.work],
            as32(copy, "chain projection copy")?,
            wlimit,
        )?;
        d.pc[4] = read_out;
        d.pc[5] = D;
        d.pc[6] = proj_out;
        d.pc[7] = self.state.proj_stride;
        if fused {
            v3d::set_streams(&mut d, streams, STREAMS * D, rparams);
        }
        checked += check_spans(
            gpu,
            &d,
            &v3d::spans(k.proj, pf, s, s, &d, CTL_WORDS),
            "chain projection",
        )?;
        d.kernel = 1;
        steps.push(Step::Dispatch(d));
        steps.push(Step::Barrier);
        // State step.
        let mut d = self.state.dispatch_at(i, self.work, proj_out, gated);
        let sp: Vec<Span> = self.state.spans(&d);
        checked += check_spans(gpu, &d, &sp, "chain state")?;
        d.kernel = 2;
        steps.push(Step::Dispatch(d));
        steps.push(Step::Barrier);
        // Output projection.
        let wf = &self.wo.form;
        let ww = if k.wo.pad() {
            self.wo
                .w_pad
                .ok_or_else(|| Error::Plan("padded weights not prepared".into()))?
        } else {
            self.wo.w
        };
        let copy = (i as u64 % u64::from(self.wo.copies)) * wf.matrix_words(k.wo);
        let mut d = v3d::dispatch(
            k.wo,
            wf,
            s,
            wf.rows,
            s,
            [self.wo.ctl, ww, self.work, self.work, self.work],
            as32(copy, "chain output copy")?,
            wlimit,
        )?;
        d.pc[4] = gated;
        d.pc[5] = self.state.shape.gate_len();
        d.pc[6] = out;
        d.pc[7] = D;
        checked += check_spans(
            gpu,
            &d,
            &v3d::spans(k.wo, wf, s, s, &d, CTL_WORDS),
            "chain output",
        )?;
        d.kernel = 3;
        steps.push(Step::Dispatch(d));
        Ok((steps, checked))
    }

    /// Twin of the chain: read, projection, state step, output projection.
    pub fn twin(&self) -> Vec<f32> {
        let s = self.stage as usize;
        let x = self.read.twin();
        let p = dense_twin3(&self.proj.matrix, RowPlan::WIDE, &x, s);
        let rows = self.proj.form.rows as usize;
        let st = self.state.proj_stride as usize;
        let mut proj = vec![0f32; s * st];
        for n in 0..s {
            proj[n * st..n * st + rows].copy_from_slice(&p[n * rows..(n + 1) * rows]);
        }
        let (g, _) = self.state.twin_of(&proj);
        dense_twin3(&self.wo.matrix, WO_PLAN, &g, s)
    }

    /// Runs pass 0 and compares the chain's output with `want`.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        k: ChainKinds,
        want: &[f32],
    ) -> Result<Check3> {
        let (steps, n) = self.steps(gpu, k, 0)?;
        let out = self.at[5];
        gpu.write_u32(self.work, u64::from(out), &vec![0x7FC0_0000; want.len()])?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.work, u64::from(out), want.len())?;
        Ok(compare_bits(&got, want, n))
    }

    /// Bytes of weights one pass reads.
    pub fn weight_bytes(&self) -> u64 {
        self.proj.weight_bytes() + self.wo.weight_bytes()
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        self.read.free(gpu, ledger);
        self.state.free(gpu, ledger);
        self.proj.free(gpu, ledger);
        self.wo.free(gpu, ledger);
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}
