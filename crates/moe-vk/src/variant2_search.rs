//! Rig of the second round: expert pools in every layout, work buffers,
//! table sets, the twin of a variant and the check of a pass.

use crate::device::{BufferId, Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::expert_ref::{ExpertShape, ExpertWeights};
use crate::mathfn::same_bits;
use crate::synth::Rng;
use crate::variant::expert::{ExpertBuffers, ExpertVariant, Tables, WorkLimits};
use crate::variant::rig::{Ledger, Step, check_spans, submit};
use crate::variant2::expert::{Buffers2, Limits2, V2};
use moe_twin::variant2::{Layout, Order2, down2, hidden2, repack};

/// Words of the control slot of the standard kernels.
pub const CTL_WORDS: u64 = 8;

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

/// An expert pool in one layout: slot `e` holds `distinct[e % len]`.
#[derive(Debug)]
pub struct Pool2 {
    /// Layout of the records.
    pub layout: Layout,
    /// Record buffer.
    pub buffer: BufferId,
    /// Experts in the pool.
    pub experts: u32,
}

impl Pool2 {
    /// Repacks and uploads the pool.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        distinct: &[ExpertWeights],
        experts: u32,
        layout: Layout,
    ) -> Result<Pool2> {
        let shape = distinct[0].shape;
        layout.check(shape).map_err(Error::Plan)?;
        let rw = u64::from(shape.record_words());
        let buffer = ledger.create(gpu, rw * 4 * u64::from(experts), false)?;
        let recs: Vec<Vec<u32>> = distinct.iter().map(|e| repack(e, layout)).collect();
        for e in 0..u64::from(experts) {
            gpu.write_u32(buffer, e * rw, &recs[(e as usize) % recs.len()])?;
        }
        Ok(Pool2 {
            layout,
            buffer,
            experts,
        })
    }

    /// Releases the buffer.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        ledger.destroy(gpu, self.buffer);
    }
}

/// What runs in a pass: a variant of round one (standard layout) or of
/// round two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Contender {
    /// Round one.
    Old(ExpertVariant),
    /// Round two.
    New(V2),
}

impl Contender {
    /// Layout of the records the contender reads.
    pub fn layout(&self) -> Layout {
        match self {
            Contender::Old(_) => Layout::STD,
            Contender::New(v) => v.layout,
        }
    }

    /// Order of summation.
    pub fn order(&self, shape: ExpertShape) -> Order2 {
        match self {
            Contender::Old(v) => {
                let o = v.order(shape);
                Order2 {
                    up: moe_twin::variant2::UpOrder::Lanes(o.up_lanes),
                    down_slice: o.down_slice,
                }
            }
            Contender::New(v) => v.order(shape),
        }
    }
}

/// Outcome of checking a pass against its twin.
#[derive(Debug, Clone, PartialEq)]
pub struct Check2 {
    /// Values compared.
    pub values: usize,
    /// Values with the twin's bits (the sign of a zero aside).
    pub bit_equal: usize,
    /// Word ranges replayed and checked before the run.
    pub spans_checked: usize,
}

impl Check2 {
    /// All bits equal.
    pub fn ok(&self) -> bool {
        self.values > 0 && self.bit_equal == self.values
    }
}

/// Work buffers and table sets of one row stage.
#[derive(Debug)]
pub struct Rig2 {
    /// Block shape.
    pub shape: ExpertShape,
    /// Row stage (all rows live).
    pub stage: u32,
    /// Buffers (the pool field is set per pass).
    pub bufs: Buffers2,
    /// Table sets.
    pub sets: Vec<Tables>,
    /// Inputs.
    pub x: Vec<f32>,
    own: Vec<BufferId>,
}

impl Rig2 {
    /// Allocates the buffers and `sets` table sets over a pool of `pool`
    /// experts. With `same`, every row of a pass chooses the same experts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        shape: ExpertShape,
        pool: u32,
        stage: u32,
        sets: usize,
        seed: u64,
        same: bool,
        positive_inputs: bool,
    ) -> Result<Rig2> {
        let mut own = Vec::new();
        let mut mk =
            |gpu: &mut Gpu, ledger: &mut Ledger, words: u64, io: bool| -> Result<BufferId> {
                let b = ledger.create(gpu, words * 4, io)?;
                own.push(b);
                Ok(b)
            };
        let sizes = ExpertBuffers::sizes(shape, stage);
        let slots = u64::from(stage * shape.top_k);
        let nkq = u64::from(moe_twin::variant2::chunks(shape));
        let ctl = mk(gpu, ledger, CTL_WORDS, true)?;
        let x = mk(gpu, ledger, sizes[0].1, true)?;
        let hidden = mk(gpu, ledger, sizes[1].1, true)?;
        let part = mk(gpu, ledger, sizes[2].1, false)?;
        let mask = mk(gpu, ledger, sizes[3].1, false)?;
        let y = mk(gpu, ledger, sizes[4].1, true)?;
        let set_words = Tables::set_words(shape, stage);
        let tables = mk(gpu, ledger, u64::from(set_words) * sets as u64, true)?;
        let uppart = mk(gpu, ledger, slots * nkq * u64::from(shape.hidden), false)?;
        let b = ExpertBuffers {
            ctl,
            pool: ctl,
            x,
            hidden,
            part,
            mask,
            tables,
            y,
        };
        gpu.write_u32(ctl, 0, &[0, 0, 0, 0, 0, stage, 0, 0])?;
        let mut rng = Rng(seed);
        let xv: Vec<f32> = (0..stage * shape.latent)
            .map(|_| {
                let v = rng.unit();
                if positive_inputs {
                    v.abs() * 0.5
                } else {
                    v * 0.5
                }
            })
            .collect();
        gpu.write_f32(x, 0, &xv)?;
        let k = shape.top_k as usize;
        let mut tsets = Vec::new();
        for s in 0..sets {
            let pick = |rng: &mut Rng| -> Vec<u32> {
                let mut all: Vec<u32> = (0..pool).collect();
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
                if same || n == 0 {
                    sel.extend_from_slice(&first);
                } else {
                    sel.extend(pick(&mut rng));
                }
            }
            let weights: Vec<f32> = (0..sel.len())
                .map(|_| 0.02 + 0.2 * rng.unit().abs())
                .collect();
            let t = Tables::build(shape, stage, pool, &sel, &weights, stage)?;
            gpu.write_u32(tables, s as u64 * u64::from(set_words), &t.words)?;
            tsets.push(t);
        }
        Ok(Rig2 {
            shape,
            stage,
            bufs: Buffers2 { b, uppart },
            sets: tsets,
            x: xv,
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

    fn limits(&self, gpu: &Gpu) -> Result<Limits2> {
        let w = WorkLimits::of(gpu, &self.bufs.b)?;
        let up = u32::try_from(gpu.buffer_bytes(self.bufs.uppart)? / 4)
            .map_err(|_| Error::Range("partials beyond 2^32 words".into()))?;
        Ok(Limits2 {
            hidden: w.hidden,
            mask: w.mask,
            part: w.part,
            y: w.y,
            uppart: up,
        })
    }

    /// Steps of pass `i` (table set `i mod sets`) of `c` on `pool`, every
    /// dispatch's word ranges checked against the buffers first. `items`
    /// limits the item dispatches (size ladder, wave-count series).
    pub fn steps(
        &self,
        gpu: &Gpu,
        c: Contender,
        pool: BufferId,
        i: usize,
        items: Option<u32>,
    ) -> Result<(Vec<Step>, usize)> {
        let s = i % self.sets.len();
        let t = &self.sets[s];
        let mut bufs = self.bufs;
        bufs.b.pool = pool;
        let lim = self.limits(gpu)?;
        let mut steps = match c {
            Contender::Old(v) => {
                let wl = WorkLimits {
                    hidden: lim.hidden,
                    mask: lim.mask,
                    part: lim.part,
                    y: lim.y,
                };
                v.steps(wl, self.shape, &bufs.b, t, self.table_base(s))?
            }
            Contender::New(v) => v.steps(lim, self.shape, &bufs, t, self.table_base(s)),
        };
        let mut checked = 0;
        for st in &mut steps {
            if let Step::Dispatch(d) = st {
                let spans = match c {
                    Contender::Old(v) => v.spans(self.shape, d, t, CTL_WORDS),
                    Contender::New(v) => v.spans(self.shape, d, t, CTL_WORDS),
                };
                checked += check_spans(gpu, d, &spans, "expert variant (round two)")?;
                if let Some(lim) = items
                    && d.buffers[5] == self.bufs.b.tables
                {
                    d.grid[1] = d.grid[1].min(lim.max(1));
                }
            }
        }
        Ok((steps, checked))
    }

    /// Runs pass 0 once and compares the output with `want` bit for bit.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        pipes: &[PipelineId],
        c: Contender,
        pool: BufferId,
        want: &[f32],
    ) -> Result<Check2> {
        let (steps, spans_checked) = self.steps(gpu, c, pool, 0, None)?;
        gpu.write_u32(self.bufs.b.y, 0, &vec![0x7FC0_0000; want.len()])?;
        submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        let got = gpu.read_f32(self.bufs.b.y, 0, want.len())?;
        let bit_equal = got
            .iter()
            .zip(want)
            .filter(|(a, b)| same_bits(**a, **b))
            .count();
        Ok(Check2 {
            values: got.len(),
            bit_equal,
            spans_checked,
        })
    }

    /// Twin output of set 0 in `order`, and the share of zero intermediate
    /// values.
    pub fn twin(&self, distinct: &[ExpertWeights], order: Order2) -> (Vec<f32>, f64) {
        let t = &self.sets[0];
        let shape = self.shape;
        let (l, k) = (shape.latent as usize, shape.top_k as usize);
        let live = t.live as usize;
        let d = distinct.len() as u32;
        let res: Vec<(Vec<f32>, usize)> = par_map(live * k, &|p| {
            let n = p / k;
            let ex = &distinct[(t.sel[p] % d) as usize];
            let h = hidden2(ex, &self.x[n * l..(n + 1) * l], order.up);
            let zeros = h.iter().filter(|v| **v == 0.0).count();
            (down2(ex, &h, order), zeros)
        });
        let mut y = vec![0f32; live * l];
        let mut zeros = 0usize;
        for (p, (z, zc)) in res.iter().enumerate() {
            let n = p / k;
            zeros += zc;
            for o in 0..l {
                y[n * l + o] += t.weights[p] * z[o];
            }
        }
        (
            y,
            zeros as f64 / (live * k * shape.hidden as usize).max(1) as f64,
        )
    }

    /// Releases the buffers (not the pools).
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}
