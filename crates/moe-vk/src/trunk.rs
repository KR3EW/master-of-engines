//! Host side shared by the sublayers of the dense trunk: the work buffer of
//! a pass, the parameter buffer with the row table, count sources of a
//! composed program, and the product stage with an epilogue.
//!
//! A sublayer is a short list of [`Stage`]s. The lists of several sublayers
//! are concatenated and planned as one [`crate::seq::Program`], so a pass
//! over many sublayers is a single recorded sequence.

use crate::arena::Arena;
use crate::device::{BINDINGS, BufferId, Gpu, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernel_choice::StageKernels;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::seq::{Stage, Work};
use crate::trunkgen::{Epilogue, ProdKey, RT_WORDS, TrunkKey};

/// Largest row stage.
pub const MAX_STAGE: u32 = 8;
/// Word offset of the row table in the parameter buffer.
pub const ROW_TABLE_BASE: u32 = 0;

/// Builds (or fetches) the pipeline of a trunk kernel.
///
/// The stream read, the paired read, the expert mix, the router and the GDP
/// state step run the kernels of the trunk searches ([`crate::variant3::gdp`],
/// [`crate::variant4::small`]): the same bindings, push constants and order
/// of operations as the kernels of their keys, with loops unrolled, values
/// held in registers and the router's selections as subgroup maxima under a
/// total order (the same bits). The state
/// step keeps the state in shared memory at 2, 3 and 8 rows where the device
/// has room for it. A shape those kernels do not take keeps the kernel of
/// the key, as does [`Kernels::plain_trunk`].
pub fn pipeline(gpu: &mut Gpu, kernels: &mut Kernels, key: &TrunkKey) -> Result<PipelineId> {
    if let TrunkKey::GdpState(k) = key
        && kernels.fast.gdp_quad
        && !kernels.plain_trunk
        && (k.heads, k.key_dim, k.value_dim, k.steps) == (24, 128, 64, 3)
        && (k.rows <= 4 || kernels.fast.gdp_quad_wide)
    {
        crate::variant3::quad_state::check(gpu.caps())?;
        let src = crate::variant3::quad_state::kernel(f32::from_bits(k.eps_bits), k.rows)?;
        let spirv = kernels.compiler.spirv(&src.glsl)?;
        return gpu.pipeline(&src.id, &spirv);
    }
    if let TrunkKey::GdpState(k) = key
        && !kernels.plain_trunk
        && matches!(k.rows, 2 | 3 | 8)
        && let Ok(src) = crate::variant3::gdp::state_kernel(
            crate::variant3::gdp::StateV::Gen {
                lds: true,
                shuffle: false,
            },
            &moe_twin::trunk::GdpShape {
                heads: k.heads,
                key_dim: k.key_dim,
                value_dim: k.value_dim,
                steps: k.steps,
                taps: 4,
            },
            f32::from_bits(k.eps_bits),
            k.rows,
        )
    {
        // The state in shared memory is chosen by the device's limit: its
        // SPIR-V goes into the cache on every device, so a cache filled on a
        // device with less shared memory serves one with more. Best effort.
        let _ = kernels.compiler.spirv(&src.glsl);
    }
    // The router with the grouping by all lanes, where a tuning chose it and
    // the device takes it (the same table, see `crate::variant8`).
    if let TrunkKey::Router(r) = key
        && kernels.fast.router_group
        && !kernels.plain_trunk
        && gpu.caps().max_work_group_invocations >= crate::variant8::ROUTER_GROUP_LANES
        && gpu.caps().max_work_group_size[0] >= crate::variant8::ROUTER_GROUP_LANES
        && crate::variant8::ROUTER_GROUP_REQUIRES
            .unmet(&gpu.caps().limits())
            .is_none()
        && let Some(src) = router_group_kernel(r)
    {
        let spirv = kernels.compiler.spirv(&src.glsl)?;
        return gpu.pipeline(&src.id, &spirv);
    }
    if let Some(src) = (!kernels.plain_trunk)
        .then(|| fast_trunk_kernel(gpu, key))
        .flatten()
        .filter(|_| {
            fast_trunk_requires(key)
                .unmet(&gpu.caps().limits())
                .is_none()
        })
    {
        let spirv = kernels.compiler.spirv(&src.glsl)?;
        return gpu.pipeline(&src.id, &spirv);
    }
    if let TrunkKey::Prod(p) = key
        && kernels.fast.wave_load
        && !kernels.fast.mul_add
        && !kernels.plain_trunk
        && let Some((id, glsl)) = crate::trunkgen::wave_tile::ahead(p, &key.id())?
    {
        let spirv = kernels.compiler.spirv(&glsl)?;
        return gpu.pipeline(&id, &spirv);
    }
    let glsl = key.glsl()?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    // Products of a variant with subgroups of 32 lanes, where the device
    // lets the pipeline choose (same bits; otherwise the driver's choice).
    if let TrunkKey::Prod(p) = key
        && matches!(
            p.variant,
            crate::variant::dense::DenseVariant::Tile { w32: true, .. }
        )
        && gpu
            .subgroup_size_range()
            .is_some_and(|(lo, hi)| lo <= 32 && 32 <= hi)
    {
        return gpu.pipeline_with_subgroup_size(&key.id(), &spirv, 32);
    }
    gpu.pipeline(&key.id(), &spirv)
}

/// Whether products of a pass of `rows` rows run by [`crate::trunkgen::quad_tile`]: where a
/// tuning chose it and the device takes its waves.
pub(crate) fn quads(gpu: &Gpu, kernels: &Kernels, rows: u32) -> bool {
    use crate::trunkgen::quad_tile::{NEEDS, ROWS, WAVE};
    rows == ROWS
        && kernels.fast.eight_quad != 0
        && !kernels.plain_trunk
        && NEEDS.unmet(&gpu.caps().limits()).is_none()
        && gpu
            .subgroup_size_range()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&WAVE))
}

/// What the faster kernel of a key needs (`fast_trunk_kernel`); on a
/// device without it the standard kernel of the same bits runs. The
/// subgroup steps of these kernels test `gl_SubgroupSize`, so they compute
/// correctly with any subgroup size.
pub fn fast_trunk_requires(key: &TrunkKey) -> crate::requires::Requires {
    use crate::requires::{Requires, ops};
    match key {
        TrunkKey::Router(_) => Requires {
            subgroup_ops: ops::BASIC | ops::SHUFFLE,
            ..Requires::NONE
        },
        TrunkKey::GdpState(_) => Requires {
            subgroup_ops: ops::BASIC | ops::SHUFFLE_RELATIVE,
            ..Requires::NONE
        },
        _ => Requires::NONE,
    }
}

/// The router with the grouping by all lanes for a router key, with the
/// slice count the standard router writes for that key.
pub fn router_group_kernel(
    r: &crate::trunkgen::RouterKey,
) -> Option<crate::variant::rig::KernelSrc> {
    let mut src = crate::variant7::attn::router_group(&crate::variant4::small::SmallShape {
        d: 0,
        streams: 0,
        latent: 0,
        experts: r.experts,
        top_k: r.top_k,
        eps: 0.0,
    })
    .ok()?;
    if r.down_z > 1 {
        let from = "T.t[tb + 6u] = 1u;";
        if src.glsl.matches(from).count() != 1 {
            return None;
        }
        src.glsl = src
            .glsl
            .replace(from, &format!("T.t[tb + 6u] = {}u;", r.down_z));
        src.id = format!("{}/z{}", src.id, r.down_z);
    }
    Some(src)
}

/// The faster kernel with the same bits for a key, if there is one.
fn fast_trunk_kernel(gpu: &Gpu, key: &TrunkKey) -> Option<crate::variant::rig::KernelSrc> {
    use crate::variant3::gdp::{ReadV, StateV, read_kernel, state_kernel, state_shared_bytes};
    use crate::variant4::small::{Small, SmallShape, kernel};
    let small = |kind, shape: SmallShape| kernel(kind, true, &shape).ok();
    let none = SmallShape {
        d: 0,
        streams: 0,
        latent: 0,
        experts: 0,
        top_k: 0,
        eps: 0.0,
    };
    match *key {
        TrunkKey::Read {
            d,
            streams,
            eps_bits,
        } => read_kernel(
            ReadV::Pre { shuffle: false },
            d,
            streams,
            f32::from_bits(eps_bits),
        )
        .ok(),
        TrunkKey::ReadPair {
            d,
            streams,
            eps_bits,
        } => small(
            Small::ReadPair,
            SmallShape {
                d,
                streams,
                eps: f32::from_bits(eps_bits),
                ..none
            },
        ),
        TrunkKey::MixNorm {
            latent,
            top_k,
            eps_bits,
        } => small(
            Small::MixNorm,
            SmallShape {
                latent,
                top_k,
                eps: f32::from_bits(eps_bits),
                ..none
            },
        ),
        TrunkKey::Router(r) => {
            let mut src = small(
                Small::Router,
                SmallShape {
                    experts: r.experts,
                    top_k: r.top_k,
                    ..none
                },
            )?;
            if r.down_z > 1 {
                // The slices of a kernel generation with partial sums: the
                // same count the standard router writes for that key.
                let from = "T.t[tb + 6u] = 1u;";
                if src.glsl.matches(from).count() != 1 {
                    return None;
                }
                src.glsl = src
                    .glsl
                    .replace(from, &format!("T.t[tb + 6u] = {}u;", r.down_z));
                src.id = format!("{}/z{}", src.id, r.down_z);
            }
            Some(src)
        }
        TrunkKey::GdpState(k) => {
            let shape = moe_twin::trunk::GdpShape {
                heads: k.heads,
                key_dim: k.key_dim,
                value_dim: k.value_dim,
                steps: k.steps,
                taps: 4,
            };
            let lds = StateV::Gen {
                lds: true,
                shuffle: false,
            };
            let v = if matches!(k.rows, 2 | 3 | 8)
                && state_shared_bytes(lds, &shape) <= gpu.caps().max_shared_memory_size
            {
                lds
            } else {
                StateV::Gen {
                    lds: false,
                    shuffle: true,
                }
            };
            state_kernel(v, &shape, f32::from_bits(k.eps_bits), k.rows).ok()
        }
        _ => None,
    }
}

/// Where the live unit count of a stage comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Count {
    /// The same number in every pass (matrix units, heads).
    Fixed(u32),
    /// The number of live rows of the pass.
    LiveRows,
}

/// The count sources of a composed program: every stage takes one, and
/// [`CountSources::resolve`] turns the live row count of a pass into the
/// list [`crate::seq::Program::run`] expects.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CountSources {
    kinds: Vec<Count>,
}

impl CountSources {
    /// An empty list.
    pub fn new() -> CountSources {
        CountSources::default()
    }

    /// A source with `units` live units in every pass.
    pub fn fixed(&mut self, units: u32) -> usize {
        self.kinds.push(Count::Fixed(units));
        self.kinds.len() - 1
    }

    /// The source that follows the live rows of the pass.
    pub fn live_rows(&mut self) -> usize {
        if let Some(i) = self.kinds.iter().position(|k| *k == Count::LiveRows) {
            return i;
        }
        self.kinds.push(Count::LiveRows);
        self.kinds.len() - 1
    }

    /// Reserves `n` sources whose counts the owner of the program sets per
    /// pass (they resolve to 0); returns the first index.
    pub fn reserve(&mut self, n: usize) -> usize {
        let base = self.kinds.len();
        self.kinds.extend(std::iter::repeat_n(Count::Fixed(0), n));
        base
    }

    /// Number of sources.
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Whether there is no source.
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// Whether a pass with `live` rows stays within what `stages` record for every source but the
    /// `idle` ones, which the owner sets to zero before a run. A program refuses more when it
    /// runs; this finds it when it is recorded, on a driver that computes nothing as well.
    pub(crate) fn check(
        &self,
        stages: &[crate::seq::Stage],
        live: u32,
        idle: &[usize],
    ) -> Result<()> {
        let capacity = crate::seq::capacity(stages);
        for (i, units) in self.resolve(live).into_iter().enumerate() {
            let most = capacity.get(i).copied().unwrap_or(0);
            if units > most && !idle.contains(&i) {
                return Err(Error::Plan(format!(
                    "count source {i} has {units} live units, but the stages take {most}"
                )));
            }
        }
        Ok(())
    }

    /// The counts of a pass with `live` rows.
    pub fn resolve(&self, live: u32) -> Vec<u32> {
        self.kinds
            .iter()
            .map(|k| match k {
                Count::Fixed(n) => *n,
                Count::LiveRows => live,
            })
            .collect()
    }
}

/// Collects the small tensors of all sublayers (norm gains, stream factors,
/// convolution taps, ...) as `f32` words behind the row table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsBuilder {
    words: Vec<u32>,
}

impl Default for ParamsBuilder {
    fn default() -> Self {
        ParamsBuilder::new()
    }
}

impl ParamsBuilder {
    /// A builder holding only the (empty) row table.
    pub fn new() -> ParamsBuilder {
        ParamsBuilder {
            words: vec![0; (ROW_TABLE_BASE + MAX_STAGE * RT_WORDS) as usize],
        }
    }

    /// Appends values and returns their word offset.
    pub fn push(&mut self, values: &[f32]) -> u32 {
        let base = self.words.len() as u32;
        self.words.extend(values.iter().map(|v| v.to_bits()));
        base
    }

    /// Words collected so far.
    pub fn words(&self) -> u32 {
        self.words.len() as u32
    }

    /// Creates the buffer and uploads the parameters.
    pub fn create(&self, gpu: &mut Gpu) -> Result<Params> {
        let buffer = gpu.create_io_buffer(u64::from(self.words()) * 4)?;
        if let Err(e) = gpu.write_u32(buffer, 0, &self.words) {
            gpu.destroy_buffer(buffer);
            return Err(e);
        }
        Ok(Params {
            buffer,
            words: self.words(),
        })
    }
}

/// The uploaded parameter buffer; the row table of the current pass sits at
/// [`ROW_TABLE_BASE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Params {
    /// The buffer (binding 4 of the trunk kernels).
    pub buffer: BufferId,
    /// Its size in words.
    pub words: u32,
}

fn up4(v: u32) -> u32 {
    v.next_multiple_of(4)
}

/// Regions of the work buffer of a pass, in words. One region per kind of
/// intermediate value; every row of the pass has its own stride inside a
/// region. Regions other than the streams are scratch: each sublayer
/// overwrites them. A layout for stage 8 also serves programs recorded for
/// the smaller stages, so one work buffer is enough for all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkLayout {
    /// Row stage the buffer is sized for.
    pub stage: u32,
    /// Model width.
    pub d: u32,
    /// Residual streams per row.
    pub streams: u32,
    /// The residual streams, `streams * d` per row.
    pub streams_base: u32,
    /// Stride of [`WorkLayout::streams_base`].
    pub streams_stride: u32,
    /// The normed stream read of the current sublayer, `d` per row.
    pub read_base: u32,
    /// Stride of [`WorkLayout::read_base`].
    pub read_stride: u32,
    /// Outputs of the GDP input projections.
    pub proj_base: u32,
    /// Stride of [`WorkLayout::proj_base`].
    pub proj_stride: u32,
    /// Gated, normed GDP read-out (input of the output projection).
    pub gated_base: u32,
    /// Stride of [`WorkLayout::gated_base`].
    pub gated_stride: u32,
    /// Inner values of the dense feed-forward.
    pub hidden_base: u32,
    /// Stride of [`WorkLayout::hidden_base`].
    pub hidden_stride: u32,
    /// Copy of the sublayer output before the write, `d` per row.
    pub update_base: u32,
    /// Stride of [`WorkLayout::update_base`].
    pub update_stride: u32,
    /// Total words.
    pub words: u32,
}

impl WorkLayout {
    /// Lays the regions out for `stage` rows. `proj`, `gated` and `hidden`
    /// are the widths of those regions per row (0 if unused).
    pub fn new(
        stage: u32,
        d: u32,
        streams: u32,
        proj: u32,
        gated: u32,
        hidden: u32,
    ) -> Result<WorkLayout> {
        if !matches!(stage, 1 | 2 | 4 | 8) || d == 0 || !d.is_multiple_of(4) || streams == 0 {
            return Err(Error::Plan(format!(
                "work layout: stage {stage}, width {d} (multiple of 4), {streams} streams"
            )));
        }
        let mut at = 0u64;
        let mut region = |width: u32| -> (u32, u32) {
            let stride = up4(width.max(4));
            let base = at as u32;
            at += u64::from(stride) * u64::from(stage);
            (base, stride)
        };
        let (streams_base, streams_stride) = region(streams * d);
        let (read_base, read_stride) = region(d);
        let (proj_base, proj_stride) = region(proj);
        let (gated_base, gated_stride) = region(gated);
        let (hidden_base, hidden_stride) = region(hidden);
        let (update_base, update_stride) = region(d);
        if at > u64::from(u32::MAX / 4) {
            return Err(Error::Plan("work layout exceeds one buffer".into()));
        }
        Ok(WorkLayout {
            stage,
            d,
            streams,
            streams_base,
            streams_stride,
            read_base,
            read_stride,
            proj_base,
            proj_stride,
            gated_base,
            gated_stride,
            hidden_base,
            hidden_stride,
            update_base,
            update_stride,
            words: at as u32,
        })
    }

    /// Bytes of the work buffer.
    pub fn bytes(&self) -> u64 {
        u64::from(self.words) * 4
    }
}

/// A matrix in the arena, in the row-record scheme of [`crate::pack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixRef {
    /// Arena placement (unit = one row record).
    pub placement: usize,
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns.
    pub cols: u32,
    /// Plan parameters. `local_size` and `group_rows` are fixed per kernel
    /// (they are part of the summation order); the others are free.
    pub plan: RowPlan,
}

impl MatrixRef {
    /// Bytes of the matrix as stored: what one pass reads of it.
    pub fn bytes(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.format.row_words(self.cols)) * 4
    }
}

/// What the stages of a sublayer are built against.
#[derive(Debug, Clone, Copy)]
pub struct TrunkCtx<'a> {
    /// The arena holding the matrices.
    pub arena: &'a Arena,
    /// Device values for the time estimates.
    pub cost: &'a CostModel,
    /// Work buffer of the pass ([`WorkLayout`]).
    pub work: BufferId,
    /// Parameter buffer ([`Params`]).
    pub params: BufferId,
    /// State pool buffer ([`crate::gdp::GdpStatePool`]); any buffer for
    /// programs without a GDP mixer.
    pub state: BufferId,
    /// Row stage.
    pub stage: u32,
    /// `precise` accumulation in the products.
    pub strict: bool,
    /// Kernel variants of the products at this row stage (see
    /// [`crate::kernel_choice`]); [`StageKernels::STANDARD`] keeps the
    /// standard kernels.
    pub kernels: StageKernels,
    /// Product variants by form at this row stage
    /// ([`crate::kernel_choice::KernelTuning::dense_by_form`]).
    pub forms: &'a [(String, crate::variant::dense::DenseVariant)],
}

/// A product with an epilogue, as one stage per arena segment.
#[derive(Debug, Clone, PartialEq)]
pub struct ProdSpec {
    /// Name for reports.
    pub label: String,
    /// The matrix.
    pub matrix: MatrixRef,
    /// Word offset of the inputs in the work buffer (multiple of 4).
    pub x_base: u32,
    /// Input stride per row (multiple of 4, at least `cols`).
    pub x_stride: u32,
    /// Word offset of the outputs in the work buffer.
    pub y_base: u32,
    /// Output stride per row.
    pub y_stride: u32,
    /// Tail per matrix row.
    pub epilogue: Epilogue,
    /// Push constants 9, 10 and 11 (see the kernel).
    pub epi_pc: [u32; 3],
    /// Push constants 12 and 13 (the addend of [`Epilogue::WriteAdd`]).
    pub epi_pc2: [u32; 2],
}

/// Builds the stages of a product: one dispatch per arena segment of the
/// matrix (one in all, unless the matrix crosses a buffer boundary).
pub fn prod_stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    ctx: &TrunkCtx<'_>,
    spec: &ProdSpec,
    counts: &mut CountSources,
) -> Result<Vec<Stage>> {
    prod_stages_from(gpu, kernels, ctx, spec, ctx.work, counts)
}

/// Like [`prod_stages`], with the inputs in `input` (binding 2) instead of
/// the work buffer; outputs and streams stay in the work buffer.
pub fn prod_stages_from(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    ctx: &TrunkCtx<'_>,
    spec: &ProdSpec,
    input: BufferId,
    counts: &mut CountSources,
) -> Result<Vec<Stage>> {
    let m = spec.matrix;
    let wanted = crate::kernel_choice::variant_for_form(
        ctx.forms,
        m.format,
        m.cols,
        m.rows,
        m.plan,
        match spec.epilogue {
            Epilogue::GdpConv { .. } => ctx.kernels.gdp,
            _ => ctx.kernels.dense,
        },
    );
    let pk = ProdKey {
        format: m.format,
        cols: m.cols,
        rows: ctx.stage,
        plan: m.plan,
        strict: ctx.strict,
        epilogue: spec.epilogue,
        variant: crate::kernel_choice::product_variant(wanted, m.format, m.plan),
    };
    let special = match crate::trunkgen::compact_up::select(pk, m.rows, ctx.forms)? {
        None => crate::trunkgen::narrow_out::select(pk, m.rows, ctx.forms)?,
        some => some,
    };
    let chosen = special.as_ref().map_or(pk.variant, |(k, ..)| k.variant);
    let (pk, pipeline) = if crate::trunkgen::wave_tile::is_wave(chosen)
        && ctx.strict
        && matches!(m.format.code, crate::kernelgen::Code::Int(_))
        && quads(gpu, kernels, ctx.stage)
    {
        use crate::trunkgen::quad_tile;
        // Eight matrix rows per wave share the activations it loads.
        let (mut k, lanes, suffix) = match special {
            Some((k, id, _)) => {
                let suffix = id.rsplit('/').next().unwrap_or_default().to_string();
                (k, 32, format!("/{suffix}"))
            }
            None => (pk, 64, String::new()),
        };
        k.variant = quad_tile::variant(kernels.fast.eight_quad);
        let id = format!("{}{suffix}/quad@w64", TrunkKey::Prod(k).id());
        let words = kernels
            .compiler
            .spirv(&quad_tile::source(&k, &id, lanes)?)?;
        let pipeline = gpu.pipeline_with_subgroup_size(&id, &words, quad_tile::WAVE)?;
        (k, pipeline)
    } else if let Some((compact, id, glsl)) = special {
        let words = kernels.compiler.spirv(&glsl)?;
        (compact, gpu.pipeline(&id, &words)?)
    } else {
        (pk, pipeline(gpu, kernels, &TrunkKey::Prod(pk))?)
    };
    let key = TrunkKey::Prod(pk);
    let p = ctx.arena.plan().placement(m.placement)?;
    let row_bytes = u64::from(m.format.row_words(m.cols)) * 4;
    if p.unit_bytes != row_bytes || p.units != u64::from(m.rows) {
        return Err(Error::Range(format!(
            "{}: placement `{}` holds {} units of {} bytes, the matrix needs {} rows of {row_bytes}",
            spec.label, p.name, p.units, p.unit_bytes, m.rows
        )));
    }
    if !spec.x_base.is_multiple_of(4) || !spec.x_stride.is_multiple_of(4) || spec.x_stride < m.cols
    {
        return Err(Error::Range(format!(
            "{}: input base and stride must be multiples of 4 words and the stride at least {}",
            spec.label, m.cols
        )));
    }
    let rows_per_unit = pk.rows_per_unit();
    let unit_bytes = u64::from(rows_per_unit) * row_bytes;
    let mut stages = Vec::new();
    for (i, seg) in p.segments.iter().enumerate() {
        let seg_rows = seg.units as u32;
        let n_units = seg_rows.div_ceil(rows_per_unit);
        let mut pc = [0u32; PC_WORDS];
        pc[1] = seg_rows;
        pc[2] = (seg.offset / 4) as u32;
        pc[4] = spec.x_base;
        pc[5] = spec.x_stride;
        pc[6] = spec.y_base;
        pc[7] = spec.y_stride;
        pc[8] = seg.first_unit as u32;
        pc[9..12].copy_from_slice(&spec.epi_pc);
        pc[12..14].copy_from_slice(&spec.epi_pc2);
        let buffers: [BufferId; BINDINGS - 1] = [
            ctx.arena.buffer(seg.chunk),
            input,
            ctx.work,
            ctx.params,
            ctx.state,
        ];
        stages.push(Stage::Work(Work {
            label: format!("{} rows {}..", spec.label, seg.first_unit),
            pipeline,
            buffers,
            pc,
            x_groups: key.x_groups(),
            max_units: n_units,
            seconds_per_unit: ctx.cost.seconds(unit_bytes),
            // Whole units would over-count the last, partial one; the owner
            // of the program adds the exact size of every matrix once.
            weight_bytes_per_unit: 0,
            // The segments of one matrix do not depend on each other.
            barrier_before: i == 0,
            count_source: counts.fixed(n_units),
        }));
    }
    Ok(stages)
}

/// Bytes one pass reads for a sublayer, split by kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SublayerBytes {
    /// Matrices in their storage format, each once.
    pub matrices: u64,
    /// Small tensors in the parameter buffer (`f32`).
    pub params: u64,
}

impl SublayerBytes {
    /// Sum of both kinds.
    pub fn total(&self) -> u64 {
        self.matrices + self.params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_and_disjoint() {
        let l = WorkLayout::new(8, 3072, 3, 18528, 1536, 12288).unwrap();
        let regions = [
            (l.streams_base, l.streams_stride),
            (l.read_base, l.read_stride),
            (l.proj_base, l.proj_stride),
            (l.gated_base, l.gated_stride),
            (l.hidden_base, l.hidden_stride),
            (l.update_base, l.update_stride),
        ];
        let mut end = 0;
        for (base, stride) in regions {
            assert_eq!(base % 4, 0);
            assert_eq!(stride % 4, 0);
            assert_eq!(base, end);
            end = base + stride * 8;
        }
        assert_eq!(l.words, end);
        assert_eq!(l.streams_stride, 9216);
        assert!(WorkLayout::new(3, 3072, 3, 0, 0, 0).is_err());
        assert!(WorkLayout::new(1, 30, 3, 0, 0, 0).is_err());
    }

    #[test]
    fn count_sources_resolve() {
        let mut c = CountSources::new();
        let a = c.fixed(7);
        let l = c.live_rows();
        let b = c.fixed(3);
        assert_eq!(c.live_rows(), l);
        assert_eq!((a, l, b), (0, 1, 2));
        assert_eq!(c.resolve(5), vec![7, 5, 3]);
        // Nothing is recorded for any of them.
        assert!(c.check(&[], 5, &[a, l]).is_err());
        assert!(c.check(&[], 5, &[a, l, b]).is_ok());
    }

    #[test]
    fn params_start_behind_the_row_table() {
        let mut p = ParamsBuilder::new();
        let base = p.push(&[1.0, 2.0]);
        assert_eq!(base, MAX_STAGE * RT_WORDS);
        assert_eq!(p.words(), base + 2);
    }
}
