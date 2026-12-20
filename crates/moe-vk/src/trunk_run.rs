//! A run of consecutive trunk sublayers (GDP mixers and dense feed-forwards)
//! as one recorded program: host-side model data, upload, the pass over the
//! rows, and the state bookkeeping.
//!
//! This is what the tests and the self test drive, and the pattern for the
//! whole forward pass: every sublayer contributes its stages
//! ([`GdpMixer::stages`], [`DenseFfn::stages`]) to one list that is planned
//! and recorded once; other sublayer kinds add theirs in between.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::counters::PassStats;
use crate::device::{BufferId, Gpu, RunMode};
use crate::error::{Error, Result};
use crate::ffn::{DenseFfn, FfnParams};
use crate::gdp::{GdpLayerData, GdpMixer, GdpParams, GdpRows, GdpShape, GdpStatePool, PassRow};
use crate::kernelgen::RowPlan;
use crate::kernels::{CostModel, Kernels};
use crate::pack::PackedMatrix;
use crate::seq::Program;
use crate::trunk::{
    CountSources, MatrixRef, Params, ParamsBuilder, ROW_TABLE_BASE, SublayerBytes, TrunkCtx,
    WorkLayout,
};

/// Host data of a GDP mixer.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpHost {
    /// `[wq | wk | wv | wo_gate | w_decay | w_beta]` stacked along the rows.
    pub proj: PackedMatrix,
    /// `wo`.
    pub wo: PackedMatrix,
    /// The small tensors.
    pub params: GdpParams,
}

/// Host data of a dense feed-forward.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnHost {
    /// `w1`.
    pub w1: PackedMatrix,
    /// `w2`.
    pub w2: PackedMatrix,
    /// The small tensors.
    pub params: FfnParams,
}

/// Host data of one sublayer.
// A model holds a few dozen of these; boxing would only add an indirection.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum HostSublayer {
    /// GDP mixer.
    Gdp(GdpHost),
    /// Dense feed-forward.
    Dense(FfnHost),
}

/// Plan parameters per kind of matrix. `local_size` and `group_rows` are
/// part of the summation order and therefore fixed per kernel; grid width,
/// stagger and read-ahead change no bit and are what a tuner may vary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrunkPlans {
    /// Matrices with `d` columns: GDP input projections and `w1`.
    pub input: RowPlan,
    /// GDP output projection (`H * Dv` columns).
    pub wo: RowPlan,
    /// `w2` of the dense feed-forward (`F` columns).
    pub w2: RowPlan,
}

impl Default for TrunkPlans {
    fn default() -> Self {
        TrunkPlans {
            input: RowPlan::WIDE,
            wo: RowPlan {
                local_size: 64,
                group_rows: 2,
                grid_width: 8,
                stagger: 0,
                ahead: 1,
            },
            w2: RowPlan::WIDE,
        }
    }
}

/// Host data of a run of trunk sublayers.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkModel {
    /// Model width `d`.
    pub d: u32,
    /// Residual streams `S`.
    pub streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Activation clamp of the feed-forward.
    pub clamp: f32,
    /// Sizes of the GDP mixers, if there are any.
    pub gdp: Option<GdpShape>,
    /// The sublayers in order.
    pub sublayers: Vec<HostSublayer>,
    /// Plan parameters.
    pub plans: TrunkPlans,
}

impl TrunkModel {
    /// Number of GDP mixers.
    pub fn gdp_layers(&self) -> u32 {
        self.sublayers
            .iter()
            .filter(|s| matches!(s, HostSublayer::Gdp(_)))
            .count() as u32
    }

    /// Widest inner feed-forward width (0 without a feed-forward).
    pub fn max_hidden(&self) -> u32 {
        self.sublayers
            .iter()
            .map(|s| match s {
                HostSublayer::Dense(f) => f.w1.rows,
                HostSublayer::Gdp(_) => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// The state of a new conversation: zeros for every GDP mixer.
    pub fn zero_state(&self) -> Vec<GdpLayerData> {
        match &self.gdp {
            Some(shape) => (0..self.gdp_layers())
                .map(|_| GdpLayerData::zero(shape))
                .collect(),
            None => Vec::new(),
        }
    }
}

/// How a [`Trunk`] is built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrunkOptions {
    /// Row stage (1, 2, 4 or 8): the most rows a pass may carry.
    pub stage: u32,
    /// `precise` accumulation in the products.
    pub strict: bool,
    /// State slots besides the `stage` private ones: one per open
    /// conversation plus one per snapshot.
    pub slots: u32,
    /// Keep a copy of the last sublayer output of a pass in the work buffer.
    pub store_update: bool,
    /// How the weights reach the arena.
    pub upload: UploadMode,
    /// Buffer size limit of the arena (`None`: the device limit). A small
    /// value spreads matrices over several buffers.
    pub chunk_limit: Option<u64>,
}

impl TrunkOptions {
    /// Defaults for `stage` rows: strict, two extra slots, direct upload.
    pub fn new(stage: u32) -> TrunkOptions {
        TrunkOptions {
            stage,
            strict: true,
            slots: 2,
            store_update: true,
            upload: UploadMode::Direct,
            chunk_limit: None,
        }
    }
}

/// What a sublayer costs per pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SublayerInfo {
    /// Name.
    pub name: String,
    /// `gdp` or `dense`.
    pub kind: &'static str,
    /// Dispatches per pass.
    pub dispatches: u32,
    /// Bytes read per pass.
    pub bytes: SublayerBytes,
}

/// A recorded run of trunk sublayers with its buffers.
#[derive(Debug)]
pub struct Trunk {
    arena: Arena,
    program: Program,
    counts: CountSources,
    /// Layout of the work buffer.
    pub layout: WorkLayout,
    work: BufferId,
    params: Params,
    /// Conversations and state slots (`None` for a model without GDP mixers).
    pub rows: Option<GdpRows>,
    /// Dispatches and bytes per sublayer.
    pub info: Vec<SublayerInfo>,
    stage: u32,
    weight_bytes: u64,
}

fn place(plan: &mut ArenaPlan, name: &str, m: &PackedMatrix, rp: RowPlan) -> Result<MatrixRef> {
    Ok(MatrixRef {
        placement: plan.place(name, u64::from(m.rows), m.row_bytes())?,
        format: m.format,
        rows: m.rows,
        cols: m.cols,
        plan: rp,
    })
}

impl Trunk {
    /// Uploads the model and records the program for `opts.stage` rows.
    pub fn build(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &TrunkModel,
        opts: &TrunkOptions,
        cost: &CostModel,
    ) -> Result<Trunk> {
        let gdp_layers = model.gdp_layers();
        let shape = match (&model.gdp, gdp_layers) {
            (Some(s), _) => Some(*s),
            (None, 0) => None,
            (None, _) => {
                return Err(Error::Plan(
                    "a model with GDP mixers needs a GDP shape".into(),
                ));
            }
        };
        let layout = WorkLayout::new(
            opts.stage,
            model.d,
            model.streams,
            shape.map_or(0, |s| s.proj_rows()),
            shape.map_or(0, |s| s.gate_len()),
            model.max_hidden(),
        )?;

        // Layout of the arena and of the parameter buffer.
        let mut plan = match opts.chunk_limit {
            Some(limit) => ArenaPlan::new(limit, 4096)?,
            None => ArenaPlan::for_device(gpu.caps())?,
        };
        let mut params = ParamsBuilder::new();
        enum Built {
            Gdp(GdpMixer),
            Dense(DenseFfn),
        }
        let mut built = Vec::new();
        let mut uploads: Vec<(usize, &PackedMatrix)> = Vec::new();
        let mut layer = 0u32;
        for (i, sub) in model.sublayers.iter().enumerate() {
            match sub {
                HostSublayer::Gdp(h) => {
                    let shape = shape.ok_or_else(|| Error::Plan("missing GDP shape".into()))?;
                    let name = format!("sublayer{i}.gdp");
                    let proj = place(
                        &mut plan,
                        &format!("{name}.proj"),
                        &h.proj,
                        model.plans.input,
                    )?;
                    let wo = place(&mut plan, &format!("{name}.wo"), &h.wo, model.plans.wo)?;
                    uploads.push((proj.placement, &h.proj));
                    uploads.push((wo.placement, &h.wo));
                    built.push(Built::Gdp(GdpMixer::new(
                        &mut params,
                        &name,
                        shape,
                        model.d,
                        model.streams,
                        model.eps,
                        layer,
                        proj,
                        wo,
                        &h.params,
                        opts.store_update,
                    )?));
                    layer += 1;
                }
                HostSublayer::Dense(h) => {
                    let name = format!("sublayer{i}.dense");
                    let w1 = place(&mut plan, &format!("{name}.w1"), &h.w1, model.plans.input)?;
                    let w2 = place(&mut plan, &format!("{name}.w2"), &h.w2, model.plans.w2)?;
                    uploads.push((w1.placement, &h.w1));
                    uploads.push((w2.placement, &h.w2));
                    built.push(Built::Dense(DenseFfn::new(
                        &mut params,
                        &name,
                        model.d,
                        model.streams,
                        model.eps,
                        model.clamp,
                        w1,
                        w2,
                        &h.params,
                        opts.store_update,
                    )?));
                }
            }
        }

        // Buffers. Everything created so far is released if a later step fails.
        let mut arena = Arena::create(gpu, plan)?;
        let mut owned: Vec<BufferId> = Vec::new();
        let mut pool: Option<GdpStatePool> = None;
        let result =
            (|| -> Result<(Program, CountSources, Vec<SublayerInfo>, BufferId, Params)> {
                for (placement, m) in &uploads {
                    arena.upload(gpu, kernels, *placement, &m.bytes(), opts.upload)?;
                }
                let work = gpu.create_buffer(layout.bytes())?;
                owned.push(work);
                let params = params.create(gpu)?;
                owned.push(params.buffer);
                if let Some(shape) = shape {
                    pool = Some(GdpStatePool::new(
                        gpu,
                        shape,
                        gdp_layers,
                        opts.slots + opts.stage,
                    )?);
                }
                let ctx = TrunkCtx {
                    arena: &arena,
                    cost,
                    work,
                    params: params.buffer,
                    state: pool.as_ref().map_or(params.buffer, |p| p.buffer),
                    stage: opts.stage,
                    strict: opts.strict,
                };
                let mut counts = CountSources::new();
                let mut stages = Vec::new();
                let mut info = Vec::new();
                for b in &built {
                    let (name, kind, bytes, s) = match b {
                        Built::Gdp(g) => {
                            let pool = pool
                                .as_ref()
                                .ok_or_else(|| Error::Plan("missing state pool".into()))?;
                            (
                                g.name.clone(),
                                "gdp",
                                g.bytes(),
                                g.stages(gpu, kernels, &ctx, &layout, pool, &mut counts)?,
                            )
                        }
                        Built::Dense(f) => (
                            f.name.clone(),
                            "dense",
                            f.bytes(),
                            f.stages(gpu, kernels, &ctx, &layout, &mut counts)?,
                        ),
                    };
                    info.push(SublayerInfo {
                        name,
                        kind,
                        dispatches: s.len() as u32,
                        bytes,
                    });
                    stages.extend(s);
                }
                let program = Program::build(gpu, &stages, cost.seconds_per_dispatch)?;
                Ok((program, counts, info, work, params))
            })();
        match result {
            Ok((program, counts, info, work, params)) => {
                let weight_bytes = info.iter().map(|i| i.bytes.total()).sum();
                Ok(Trunk {
                    arena,
                    program,
                    counts,
                    layout,
                    work,
                    params,
                    rows: pool.map(GdpRows::new),
                    info,
                    stage: opts.stage,
                    weight_bytes,
                })
            }
            Err(e) => {
                for b in owned {
                    gpu.destroy_buffer(b);
                }
                if let Some(p) = pool {
                    p.free(gpu);
                }
                arena.free(gpu);
                Err(e)
            }
        }
    }

    /// Row stage of the recording.
    pub fn stage(&self) -> u32 {
        self.stage
    }

    /// Dispatches recorded for one pass.
    pub fn dispatches(&self) -> usize {
        self.program.plan.dispatches()
    }

    /// Submissions one pass makes.
    pub fn submissions(&self) -> usize {
        self.program.plan.submissions.len()
    }

    /// Bytes of weights and parameters one pass reads.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Opens a conversation (no-op for a model without GDP mixers).
    pub fn open(&mut self, gpu: &mut Gpu, conversation: u64) -> Result<()> {
        match &mut self.rows {
            Some(r) => r.open(gpu, conversation),
            None => Ok(()),
        }
    }

    fn row_ok(&self, row: u32) -> Result<u64> {
        if row < self.stage {
            Ok(u64::from(row))
        } else {
            Err(Error::Range(format!(
                "row {row} for row stage {}",
                self.stage
            )))
        }
    }

    /// Writes the residual streams of a row (`S * d` values).
    pub fn write_streams(&self, gpu: &mut Gpu, row: u32, x: &[f32]) -> Result<()> {
        let l = &self.layout;
        if x.len() != (l.streams * l.d) as usize {
            return Err(Error::Range("streams must hold S * d values".into()));
        }
        let at = u64::from(l.streams_base) + self.row_ok(row)? * u64::from(l.streams_stride);
        gpu.write_f32(self.work, at, x)
    }

    /// Reads the residual streams of a row.
    pub fn read_streams(&self, gpu: &Gpu, row: u32) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.streams_base) + self.row_ok(row)? * u64::from(l.streams_stride);
        gpu.read_f32(self.work, at, (l.streams * l.d) as usize)
    }

    /// Reads the normed stream read of the last sublayer of the pass.
    pub fn read_normed(&self, gpu: &Gpu, row: u32) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.read_base) + self.row_ok(row)? * u64::from(l.read_stride);
        gpu.read_f32(self.work, at, l.d as usize)
    }

    /// Reads the output of the last sublayer of the pass (needs `store_update`).
    pub fn read_update(&self, gpu: &Gpu, row: u32) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.update_base) + self.row_ok(row)? * u64::from(l.update_stride);
        gpu.read_f32(self.work, at, l.d as usize)
    }

    /// Reads the outputs of the GDP input projections of the last GDP mixer
    /// of the pass (`len` values: channels after convolution and SiLU, then
    /// the raw gate, decay and step projections).
    pub fn read_proj(&self, gpu: &Gpu, row: u32, len: usize) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.proj_base) + self.row_ok(row)? * u64::from(l.proj_stride);
        gpu.read_f32(self.work, at, len.min(l.proj_stride as usize))
    }

    /// Reads the gated, normed read-out of the last GDP mixer of the pass.
    pub fn read_gated(&self, gpu: &Gpu, row: u32, len: usize) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.gated_base) + self.row_ok(row)? * u64::from(l.gated_stride);
        gpu.read_f32(self.work, at, len.min(l.gated_stride as usize))
    }

    /// Reads the inner values of the last dense feed-forward of the pass.
    pub fn read_hidden(&self, gpu: &Gpu, row: u32, len: usize) -> Result<Vec<f32>> {
        let l = &self.layout;
        let at = u64::from(l.hidden_base) + self.row_ok(row)? * u64::from(l.hidden_stride);
        gpu.read_f32(self.work, at, len.min(l.hidden_stride as usize))
    }

    /// Runs one pass over `rows` (their streams must have been written).
    /// The rows stay private until [`Trunk::commit`]; the next pass or
    /// [`Trunk::discard`] drops them.
    pub fn forward(&mut self, gpu: &mut Gpu, rows: &[PassRow], mode: RunMode) -> Result<PassStats> {
        let live = rows.len() as u32;
        if live == 0 || live > self.stage {
            return Err(Error::Range(format!(
                "{live} rows for row stage {}",
                self.stage
            )));
        }
        if let Some(r) = &mut self.rows {
            let table = r.begin_pass(rows)?;
            gpu.write_u32(self.params.buffer, u64::from(ROW_TABLE_BASE), &table)?;
        }
        let counts = self.counts.resolve(live);
        let mut stats = self.program.run(gpu, &counts, live, mode)?;
        // Every matrix and every parameter block is read once per pass,
        // whatever the number of rows.
        gpu.counters.add_weight_bytes(self.weight_bytes);
        stats.weight_bytes = self.weight_bytes;
        Ok(stats)
    }

    /// Commits rows of the last pass (see [`GdpRows::commit`]).
    pub fn commit(&mut self, selected: &[u32]) -> Result<()> {
        match &mut self.rows {
            Some(r) => r.commit(selected),
            None => Ok(()),
        }
    }

    /// Discards the rows of the last pass.
    pub fn discard(&mut self) {
        if let Some(r) = &mut self.rows {
            r.discard();
        }
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        gpu.destroy_buffer(self.work);
        gpu.destroy_buffer(self.params.buffer);
        if let Some(r) = self.rows {
            r.free(gpu);
        }
        self.arena.free(gpu);
    }
}
