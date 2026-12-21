//! Data in the real shapes and single passes of the F32 variants: the
//! dense product (trunk and GDP projections) and the grouped expert
//! up- and down-projection, with the buffer ranges every dispatch touches
//! (replayed on the host before it runs) and the checks against the twins.

use crate::device::{BINDINGS, BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::pack::PackedMatrix;
use crate::prefill::kern::{PfDownKey, PfEpilogue, PfKey, PfProdKey, RowSource, Tiling};
use crate::variant::rig::{Dispatch, KernelSrc, Ledger, Span, Step};
use moe_twin::expert::{ExpertShape, ExpertWeights};

use super::f32::{
    Class, DownVariant, ProdKind, ProdVariant, down_glsl, down_id, prod_glsl, prod_id,
};

/// A dense product in a real shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseForm {
    /// Name in the search.
    pub name: &'static str,
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns.
    pub cols: u32,
    /// Plan of the write kernel (order of summation).
    pub plan: RowPlan,
}

/// The dense forms of the search: the trunk product of the task, the GDP
/// input projections and the GDP output projection of Mistral 5 Nano.
pub fn dense_forms() -> Vec<DenseForm> {
    vec![
        DenseForm {
            name: "rumpf-9216x3072-fp8",
            format: WeightFormat::FP8,
            rows: 9216,
            cols: 3072,
            plan: RowPlan::WIDE,
        },
        DenseForm {
            name: "gdp-proj-18528x3072-bf16",
            format: WeightFormat::BF16,
            rows: 18528,
            cols: 3072,
            plan: RowPlan::WIDE,
        },
        DenseForm {
            name: "gdp-out-3072x1536-bf16",
            format: WeightFormat::BF16,
            rows: 3072,
            cols: 1536,
            plan: RowPlan {
                local_size: 64,
                group_rows: 2,
                grid_width: 8,
                stagger: 0,
                ahead: 1,
            },
        },
    ]
}

/// The tiling of the prefill path's dense products (its default).
pub const STD_DENSE: Tiling = Tiling {
    tm: 64,
    tn: 32,
    tmt: 4,
    tnt: 2,
    prefetch: true,
};

/// The kernel in the prefill path today (`None`) or a variant.
pub fn dense_kernel(form: &DenseForm, v: Option<&ProdVariant>) -> Result<KernelSrc> {
    match v {
        None => {
            let key = PfKey::Prod(PfProdKey {
                format: form.format,
                cols: form.cols,
                lpr: form.plan.lanes_per_row(),
                tiling: STD_DENSE,
                strict: true,
                epilogue: PfEpilogue::Store,
                source: RowSource::Dense,
            });
            Ok(KernelSrc {
                id: key.id(),
                glsl: key.glsl()?,
            })
        }
        Some(v) => {
            let kind = ProdKind::dense(form.format, form.cols, form.plan);
            Ok(KernelSrc {
                id: prod_id(v, &kind),
                glsl: prod_glsl(v, &kind)?,
            })
        }
    }
}

/// Matrix rows and activation rows per workgroup of a dense kernel.
pub fn dense_tile(v: Option<&ProdVariant>) -> (u32, u32) {
    v.map_or((STD_DENSE.tm, STD_DENSE.tn), |v| (v.tm, v.tn))
}

/// The control slot of the prefill kernels: first unit 0, `live` rows.
pub fn control_words(live: u32) -> [u32; 8] {
    [0, 0, 0, 0, 0, live, 0, 0]
}

/// Buffers of a dense form on the device.
#[derive(Debug)]
pub struct DenseRig {
    /// The form.
    pub form: DenseForm,
    /// The matrix (host copy, for the twins).
    pub matrix: PackedMatrix,
    /// Activation rows the buffers hold.
    pub tokens_max: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Weights.
    pub w: BufferId,
    /// Activations, `cols` per row.
    pub x: BufferId,
    /// Outputs, `rows` per activation row.
    pub y: BufferId,
    /// Host copy of the activations.
    pub x_host: Vec<f32>,
}

impl DenseRig {
    /// Makes the buffers of `form` for up to `tokens_max` activation rows.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        form: DenseForm,
        tokens_max: u32,
        seed: u64,
    ) -> Result<DenseRig> {
        let matrix = crate::synth::random_matrix(form.format, form.rows, form.cols, seed);
        let x_host = crate::synth::random_vec((tokens_max * form.cols) as usize, 1.0, seed + 1);
        let ctl = ledger.create(gpu, 64, true)?;
        let bytes = matrix.bytes();
        let made = (|| -> Result<(BufferId, BufferId, BufferId)> {
            let w = ledger.create(gpu, bytes.len() as u64, false)?;
            let x = ledger.create(gpu, x_host.len() as u64 * 4, false)?;
            let y = ledger.create(gpu, u64::from(tokens_max) * u64::from(form.rows) * 4, false)?;
            gpu.write_bytes(w, 0, &bytes)?;
            gpu.write_f32(x, 0, &x_host)?;
            Ok((w, x, y))
        })();
        let (w, x, y) = match made {
            Ok(b) => b,
            Err(e) => {
                ledger.destroy(gpu, ctl);
                return Err(e);
            }
        };
        Ok(DenseRig {
            form,
            matrix,
            tokens_max,
            ctl,
            w,
            x,
            y,
            x_host,
        })
    }

    /// Sets the live activation rows.
    pub fn set_live(&self, gpu: &mut Gpu, live: u32) -> Result<()> {
        gpu.write_u32(self.ctl, 0, &control_words(live))
    }

    /// Row tiles of the matrix for a kernel.
    pub fn units(&self, v: Option<&ProdVariant>) -> u32 {
        self.form.rows.div_ceil(dense_tile(v).0)
    }

    /// One pass over row tiles `first..first + units` for `live` rows, and
    /// the buffer ranges it touches.
    pub fn steps(
        &self,
        v: Option<&ProdVariant>,
        live: u32,
        first: u32,
        units: u32,
    ) -> (Vec<Step>, Vec<Span>) {
        let (tm, tn) = dense_tile(v);
        let f = &self.form;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = f.rows;
        pc[2] = 0;
        pc[4] = 0;
        pc[5] = f.cols;
        pc[6] = 0;
        pc[7] = f.rows;
        pc[8] = 0;
        pc[15] = first;
        let x_groups = match v {
            // The prefill path sizes the grid for the largest chunk; here
            // for the live rows (the kernel returns for empty tiles).
            None => live.div_ceil(tn),
            Some(_) => live.div_ceil(tn),
        };
        let mut buffers = [self.ctl; BINDINGS];
        buffers[1] = self.w;
        buffers[2] = self.x;
        buffers[3] = self.y;
        buffers[4] = self.ctl;
        buffers[5] = self.ctl;
        let row_words = u64::from(f.format.row_words(f.cols));
        let last_row = u64::from(((first + units) * tm).min(f.rows));
        let spans = vec![
            Span::read(0, 0, 8),
            Span::read(1, 0, last_row * row_words),
            Span::read(2, 0, u64::from(live) * u64::from(f.cols)),
            Span::write(3, 0, u64::from(live) * u64::from(f.rows)),
        ];
        (
            vec![Step::Dispatch(Dispatch {
                kernel: 0,
                buffers,
                pc,
                grid: [x_groups, units, 1],
            })],
            spans,
        )
    }

    /// Compares the outputs of rows `tokens` (after a full pass over all
    /// row tiles) with the twin of `class`: (bit-equal values, values,
    /// largest deviation relative to the RMS).
    pub fn check(&self, gpu: &Gpu, class: Class, tokens: &[u32]) -> Result<(usize, usize, f64)> {
        let f = &self.form;
        let (rows, cols) = (f.rows as usize, f.cols as usize);
        let mut same = 0usize;
        let mut total = 0usize;
        let mut worst = 0f64;
        for &n in tokens {
            let n = n as usize;
            let xr = &self.x_host[n * cols..(n + 1) * cols];
            let want = match class {
                Class::BitEqual => {
                    moe_twin::format::dense_reference(&self.matrix, f.plan, xr, 1).values
                }
                Class::Fma => moe_twin::variant::dense_fma(&self.matrix, f.plan, xr, 1),
            };
            let got = gpu.read_f32(self.y, (n * rows) as u64, rows)?;
            same += (moe_twin::pvariant::bit_share(&got, &want) * rows as f64).round() as usize;
            total += rows;
            worst = worst.max(moe_twin::pvariant::max_rel_to_rms(&got, &want));
        }
        Ok((same, total, worst))
    }

    /// Clears the outputs (so a check never sees an earlier kernel's values).
    pub fn clear(&self, gpu: &mut Gpu) -> Result<()> {
        let bytes = gpu.buffer_bytes(self.y)?;
        gpu.run_once(&[vec![crate::device::Cmd::Fill {
            buffer: self.y,
            offset: 0,
            bytes,
            value: 0x7FC0_0000,
        }]])?;
        Ok(())
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in [self.ctl, self.w, self.x, self.y] {
            ledger.destroy(gpu, b);
        }
    }
}

/// Routes of a chunk grouped by expert, with tiles of `tile_rows` pairs (see
/// [`crate::prefill::bench::HostRoutes`]). `skew` > 0 makes the choice of
/// experts uneven: expert `e` is drawn with weight `1 / (1 + e)^skew`
/// (rows of the real model are close to even under its balancing bias; a
/// mild skew covers busy and rare experts).
pub fn routes(
    rows: u32,
    experts: u32,
    top_k: u32,
    tile_rows: u32,
    skew: f64,
    seed: u64,
) -> crate::prefill::bench::HostRoutes {
    let mut rng = crate::synth::Rng(seed | 1);
    let weights: Vec<f64> = (0..experts)
        .map(|e| 1.0 / (1.0 + f64::from(e)).powf(skew))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for w in &weights {
        acc += w / total;
        cdf.push(acc);
    }
    let mut of: Vec<Vec<u32>> = vec![Vec::new(); experts as usize];
    for n in 0..rows {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < top_k.min(experts) as usize {
            let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let e = cdf.partition_point(|c| *c < u).min(experts as usize - 1) as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        for e in chosen {
            of[e as usize].push(n);
        }
    }
    let mut tiles = Vec::new();
    let mut pairs = Vec::new();
    let mut used = 0;
    for (e, rows_of) in of.iter().enumerate() {
        if rows_of.is_empty() {
            continue;
        }
        used += 1;
        for part in rows_of.chunks(tile_rows as usize) {
            tiles.extend_from_slice(&[e as u32, pairs.len() as u32, part.len() as u32, 0]);
            pairs.extend_from_slice(part);
        }
    }
    crate::prefill::bench::HostRoutes {
        tiles,
        pairs,
        experts_used: used,
    }
}

/// Experts generated per group (the host never holds all of them).
const EXPERT_GROUP: u32 = 32;

/// The experts of group `g` (deterministic).
pub fn expert_group(shape: ExpertShape, g: u32) -> Vec<ExpertWeights> {
    crate::synth::random_experts(shape, EXPERT_GROUP, 1000 + u64::from(g), None)
}

/// Kernel of the expert up-projection: the prefill path's (`None`) or a
/// variant.
pub fn up_kernel(shape: &ExpertShape, v: Option<&ProdVariant>) -> Result<KernelSrc> {
    match v {
        None => {
            let key = PfKey::Prod(PfProdKey {
                format: WeightFormat::MXFP4,
                cols: shape.latent,
                lpr: 1,
                tiling: Tiling::EXPERT,
                strict: true,
                epilogue: PfEpilogue::Act {
                    clamp_bits: moe_twin::expert::EXPERT_CLAMP.to_bits(),
                },
                source: RowSource::Expert { rows: shape.hidden },
            });
            Ok(KernelSrc {
                id: key.id(),
                glsl: key.glsl()?,
            })
        }
        Some(v) => {
            let kind = ProdKind::ExpertUp { shape: *shape };
            Ok(KernelSrc {
                id: prod_id(v, &kind),
                glsl: prod_glsl(v, &kind)?,
            })
        }
    }
}

/// The down-projection of the prefill path (its default plan).
pub const STD_DOWN: (u32, u32, u32, u32) = (128, 16, 2, 4);

/// Kernel of the expert down-projection: the prefill path's (`None`) or a
/// variant.
pub fn down_kernel(shape: &ExpertShape, v: Option<&DownVariant>) -> Result<KernelSrc> {
    match v {
        None => {
            let key = PfKey::Down(PfDownKey {
                shape: *shape,
                tm: STD_DOWN.0,
                tn: STD_DOWN.1,
                tqt: STD_DOWN.2,
                tnt: STD_DOWN.3,
                strict: true,
            });
            Ok(KernelSrc {
                id: key.id(),
                glsl: key.glsl()?,
            })
        }
        Some(v) => Ok(KernelSrc {
            id: down_id(v, shape),
            glsl: down_glsl(v, shape)?,
        }),
    }
}

/// Buffers of the grouped expert products on the device.
#[derive(Debug)]
pub struct ExpertRig {
    /// Expert shape.
    pub shape: ExpertShape,
    /// Experts in the pool.
    pub experts: u32,
    /// Activation rows (tokens) the buffers hold.
    pub tokens_max: u32,
    /// Control slot.
    pub ctl: BufferId,
    /// Expert records.
    pub w: BufferId,
    /// Latent inputs, `latent` per token.
    pub x: BufferId,
    /// Inner values, `hidden` per pair.
    pub h: BufferId,
    /// Outputs, `latent` per pair.
    pub z: BufferId,
    /// Tile table and pair list.
    pub t: BufferId,
    /// Host copy of the latent inputs.
    pub x_host: Vec<f32>,
    /// Host copy of the inner values the down-projection reads.
    pub h_host: Vec<f32>,
    /// Pairs the buffers hold.
    pub pairs_max: u32,
}

impl ExpertRig {
    /// Makes the buffers: `experts` experts, up to `tokens_max` tokens with
    /// `top_k` experts each. The inner values are filled with random values
    /// (half of them zero) for the down-projection on its own.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        shape: ExpertShape,
        experts: u32,
        tokens_max: u32,
    ) -> Result<ExpertRig> {
        let rec = u64::from(shape.record_words()) * 4;
        let pairs_max = tokens_max * shape.top_k;
        let x_host = crate::synth::random_vec((tokens_max * shape.latent) as usize, 1.0, 77);
        let mut h_host = crate::synth::random_vec((pairs_max * shape.hidden) as usize, 0.5, 78);
        for (i, v) in h_host.iter_mut().enumerate() {
            if (i * 2_654_435_761) % 7 < 3 {
                *v = 0.0;
            }
        }
        let mut made: Vec<BufferId> = Vec::new();
        let r = (|| -> Result<[BufferId; 6]> {
            let mut mk = |bytes: u64, io: bool| -> Result<BufferId> {
                let b = ledger.create(gpu, bytes, io)?;
                made.push(b);
                Ok(b)
            };
            let ctl = mk(64, true)?;
            let w = mk(u64::from(experts) * rec, false)?;
            let x = mk(x_host.len() as u64 * 4, false)?;
            let h = mk(h_host.len() as u64 * 4, false)?;
            let z = mk(u64::from(pairs_max) * u64::from(shape.latent) * 4, false)?;
            // Tile table (at most one partial tile per expert) and pairs.
            let t = mk(
                (u64::from(pairs_max) + 4 * u64::from(experts) + 4 * u64::from(pairs_max)) * 4,
                true,
            )?;
            Ok([ctl, w, x, h, z, t])
        })();
        let [ctl, w, x, h, z, t] = match r {
            Ok(b) => b,
            Err(e) => {
                for b in made {
                    ledger.destroy(gpu, b);
                }
                return Err(e);
            }
        };
        let rig = ExpertRig {
            shape,
            experts,
            tokens_max,
            ctl,
            w,
            x,
            h,
            z,
            t,
            x_host,
            h_host,
            pairs_max,
        };
        let filled = (|| -> Result<()> {
            for g in 0..experts.div_ceil(EXPERT_GROUP) {
                let ex = expert_group(shape, g);
                let n = EXPERT_GROUP.min(experts - g * EXPERT_GROUP) as usize;
                let bytes = crate::synth::expert_bytes(&ex[..n]);
                gpu.write_bytes(rig.w, u64::from(g * EXPERT_GROUP) * rec, &bytes)?;
            }
            gpu.write_f32(rig.x, 0, &rig.x_host)?;
            gpu.write_f32(rig.h, 0, &rig.h_host)?;
            Ok(())
        })();
        if let Err(e) = filled {
            rig.free(gpu, ledger);
            return Err(e);
        }
        Ok(rig)
    }

    /// Uploads the routes (tile table, then the pairs).
    pub fn set_routes(&self, gpu: &mut Gpu, r: &crate::prefill::bench::HostRoutes) -> Result<()> {
        if r.pairs.len() as u32 > self.pairs_max
            || r.tiles.iter().step_by(4).any(|e| *e >= self.experts)
            || r.pairs.iter().any(|p| *p >= self.tokens_max)
        {
            return Err(Error::Range("routes do not fit the expert buffers".into()));
        }
        let mut words = r.tiles.clone();
        words.extend_from_slice(&r.pairs);
        if words.len() as u64 * 4 > gpu.buffer_bytes(self.t)? {
            return Err(Error::Range("routes do not fit the tile buffer".into()));
        }
        gpu.write_u32(self.t, 0, &words)
    }

    fn buffers(&self, a: BufferId, b: BufferId, c: BufferId) -> [BufferId; BINDINGS] {
        let mut buffers = [self.ctl; BINDINGS];
        buffers[1] = a;
        buffers[2] = b;
        buffers[3] = c;
        buffers[4] = self.ctl;
        buffers[5] = self.t;
        buffers
    }

    /// One up-projection pass over tiles `first..first + count` of `r`.
    pub fn up_steps(
        &self,
        r: &crate::prefill::bench::HostRoutes,
        tm: u32,
        first: u32,
        count: u32,
    ) -> (Vec<Step>, Vec<Span>) {
        let s = &self.shape;
        let mut pc = [0u32; PC_WORDS];
        pc[2] = 0;
        pc[3] = s.record_words();
        pc[4] = 0;
        pc[5] = s.latent;
        pc[6] = 0;
        pc[9] = 0;
        pc[10] = r.tiles.len() as u32;
        pc[15] = first;
        let spans = self.spans(r, first, count, true);
        (
            vec![Step::Dispatch(Dispatch {
                kernel: 0,
                buffers: self.buffers(self.w, self.x, self.h),
                pc,
                grid: [s.hidden.div_ceil(tm), count, 1],
            })],
            spans,
        )
    }

    /// One down-projection pass over tiles `first..first + count` of `r`.
    pub fn down_steps(
        &self,
        r: &crate::prefill::bench::HostRoutes,
        tm: u32,
        first: u32,
        count: u32,
    ) -> (Vec<Step>, Vec<Span>) {
        let s = &self.shape;
        let mut pc = [0u32; PC_WORDS];
        pc[2] = 0;
        pc[3] = s.record_words();
        pc[4] = 0;
        pc[5] = 0;
        pc[9] = 0;
        pc[15] = first;
        let spans = self.spans(r, first, count, false);
        (
            vec![Step::Dispatch(Dispatch {
                kernel: 0,
                buffers: self.buffers(self.w, self.h, self.z),
                pc,
                grid: [s.latent.div_ceil(tm), count, 1],
            })],
            spans,
        )
    }

    /// Buffer ranges of tiles `first..first + count`, from the tile table.
    fn spans(
        &self,
        r: &crate::prefill::bench::HostRoutes,
        first: u32,
        count: u32,
        up: bool,
    ) -> Vec<Span> {
        let s = &self.shape;
        let rec = u64::from(s.record_words());
        let tiles = &r.tiles[(first * 4) as usize..((first + count) * 4) as usize];
        let max_e = tiles.iter().step_by(4).copied().max().unwrap_or(0);
        let pair_end = tiles
            .chunks(4)
            .map(|t| u64::from(t[1] + t[2]))
            .max()
            .unwrap_or(0);
        let pair_first = tiles.chunks(4).map(|t| u64::from(t[1])).min().unwrap_or(0);
        let mut out = vec![
            Span::read(0, 0, 8),
            Span::read(1, 0, (u64::from(max_e) + 1) * rec),
            Span::read(5, 0, r.tiles.len() as u64 + pair_end.max(pair_first)),
        ];
        if up {
            let max_src = r.pairs[pair_first as usize..pair_end as usize]
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
            out.push(Span::read(
                2,
                0,
                (u64::from(max_src) + 1) * u64::from(s.latent),
            ));
            out.push(Span::write(3, 0, pair_end * u64::from(s.hidden)));
        } else {
            out.push(Span::read(2, 0, pair_end * u64::from(s.hidden)));
            out.push(Span::write(3, 0, pair_end * u64::from(s.latent)));
        }
        out
    }

    /// Clears the outputs of both kernels.
    pub fn clear(&self, gpu: &mut Gpu, up: bool) -> Result<()> {
        let b = if up { self.h } else { self.z };
        let bytes = gpu.buffer_bytes(b)?;
        gpu.run_once(&[vec![crate::device::Cmd::Fill {
            buffer: b,
            offset: 0,
            bytes,
            value: 0x7FC0_0000,
        }]])?;
        Ok(())
    }

    /// Restores the inner values the down-projection reads.
    pub fn restore_h(&self, gpu: &mut Gpu) -> Result<()> {
        gpu.write_f32(self.h, 0, &self.h_host)
    }

    /// Compares sampled pairs of the up-projection (`h`) with the twin.
    pub fn check_up(
        &self,
        gpu: &Gpu,
        r: &crate::prefill::bench::HostRoutes,
        class: Class,
        samples: usize,
    ) -> Result<(usize, usize, f64)> {
        let s = &self.shape;
        let (l, hd) = (s.latent as usize, s.hidden as usize);
        let mut same = 0;
        let mut total = 0;
        let mut worst = 0f64;
        let mut cache: Option<(u32, Vec<ExpertWeights>)> = None;
        for p in sample_pairs(r, samples) {
            let e = expert_of(r, p);
            let g = e / EXPERT_GROUP;
            if cache.as_ref().is_none_or(|c| c.0 != g) {
                cache = Some((g, expert_group(*s, g)));
            }
            let ew = &cache
                .as_ref()
                .map(|c| &c.1)
                .ok_or_else(|| Error::Check("expert".into()))?[(e % EXPERT_GROUP) as usize];
            let src = r.pairs[p as usize] as usize;
            let xr = &self.x_host[src * l..(src + 1) * l];
            let want: Vec<f32> = (0..hd)
                .map(|row| match class {
                    Class::BitEqual => moe_twin::pvariant::expert_up(ew, xr, row),
                    Class::Fma => moe_twin::pvariant::expert_up_fma(ew, xr, row),
                })
                .collect();
            let got = gpu.read_f32(self.h, u64::from(p) * hd as u64, hd)?;
            same += (moe_twin::pvariant::bit_share(&got, &want) * hd as f64).round() as usize;
            total += hd;
            worst = worst.max(moe_twin::pvariant::max_rel_to_rms(&got, &want));
        }
        Ok((same, total, worst))
    }

    /// Compares sampled pairs of the down-projection (`z`) with the twin.
    pub fn check_down(
        &self,
        gpu: &Gpu,
        r: &crate::prefill::bench::HostRoutes,
        class: Class,
        samples: usize,
    ) -> Result<(usize, usize, f64)> {
        let s = &self.shape;
        let (l, hd) = (s.latent as usize, s.hidden as usize);
        let mut same = 0;
        let mut total = 0;
        let mut worst = 0f64;
        let mut cache: Option<(u32, u32, Vec<f32>)> = None;
        for p in sample_pairs(r, samples) {
            let e = expert_of(r, p);
            if cache.as_ref().is_none_or(|c| c.0 != e) {
                let ex = expert_group(*s, e / EXPERT_GROUP);
                let w2 = moe_twin::pvariant::expert_w2(&ex[(e % EXPERT_GROUP) as usize]);
                cache = Some((e, 0, w2));
            }
            let w2 = &cache
                .as_ref()
                .ok_or_else(|| Error::Check("expert".into()))?
                .2;
            let hr = &self.h_host[p as usize * hd..(p as usize + 1) * hd];
            let want: Vec<f32> = (0..l)
                .map(|o| match class {
                    Class::BitEqual => moe_twin::pvariant::expert_down(w2, hd, hr, o),
                    Class::Fma => moe_twin::pvariant::expert_down_fma(w2, hd, hr, o),
                })
                .collect();
            let got = gpu.read_f32(self.z, u64::from(p) * l as u64, l)?;
            same += (moe_twin::pvariant::bit_share(&got, &want) * l as f64).round() as usize;
            total += l;
            worst = worst.max(moe_twin::pvariant::max_rel_to_rms(&got, &want));
        }
        Ok((same, total, worst))
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in [self.ctl, self.w, self.x, self.h, self.z, self.t] {
            ledger.destroy(gpu, b);
        }
    }
}

/// The expert of pair `p`.
pub fn expert_of(r: &crate::prefill::bench::HostRoutes, p: u32) -> u32 {
    r.tiles
        .chunks(4)
        .find(|t| p >= t[1] && p < t[1] + t[2])
        .map_or(0, |t| t[0])
}

/// Pairs to check: first, last, the last pair of the first partial tile,
/// and evenly spread ones.
pub fn sample_pairs(r: &crate::prefill::bench::HostRoutes, samples: usize) -> Vec<u32> {
    let n = r.pairs.len() as u32;
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0, n - 1];
    if let Some(t) = r.tiles.chunks(4).find(|t| t[2] < 16) {
        out.push(t[1] + t[2] - 1);
    }
    let step = (n / samples.max(1) as u32).max(1);
    out.extend((0..n).step_by(step as usize).take(samples));
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_cover_every_row_top_k_times() {
        let r = routes(300, 64, 10, 16, 0.5, 3);
        assert_eq!(r.pairs.len(), 3000);
        let mut count = vec![0u32; 300];
        for p in &r.pairs {
            count[*p as usize] += 1;
        }
        assert!(count.iter().all(|c| *c == 10));
        // Rows of an expert ascending, tiles of at most 16 rows.
        for t in r.tiles.chunks(4) {
            assert!(t[2] >= 1 && t[2] <= 16);
            let rows = &r.pairs[t[1] as usize..(t[1] + t[2]) as usize];
            assert!(rows.windows(2).all(|w| w[0] < w[1]));
        }
        assert_eq!(expert_of(&r, 0), r.tiles[0]);
    }
}
