//! Host side of the prefill kernels: pipelines, cost estimates and the
//! stages of every kernel, as pieces for the planner ([`super::plan`]).

use crate::arena::Arena;
use crate::device::{BINDINGS, BufferId, Gpu, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::seq::{Stage, Work};
use crate::trunk::MatrixRef;

use super::kern::{PC_UNIT_OFFSET, PfEpilogue, PfKey, PfProdKey, RowSource, Tiling};

/// Builds (or fetches) the pipeline of a prefill kernel.
pub fn pipeline(gpu: &mut Gpu, kernels: &mut Kernels, key: &PfKey) -> Result<PipelineId> {
    let id = key.id();
    if let Some(p) = gpu.known_pipeline(&id) {
        return Ok(p);
    }
    let spirv = kernels.compiler.spirv(&key.glsl()?)?;
    gpu.pipeline(&id, &spirv)
}

/// Device rates the planner estimates durations from. Measured values of a
/// device, never constants; the defaults are pessimistic so that an
/// unmeasured device gets short submissions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PfCost {
    /// Arithmetic rate of the tiled kernels (FLOP per second; one
    /// multiplication and one addition per weight and row).
    pub flops_per_s: f64,
    /// Bytes per second of memory-bound kernels.
    pub bytes_per_s: f64,
    /// Fixed cost of one dispatch.
    pub seconds_per_dispatch: f64,
    /// Seconds of one row of the GDP state kernel per head (sequential part).
    pub gdp_row_s: f64,
}

impl Default for PfCost {
    fn default() -> Self {
        PfCost {
            flops_per_s: 0.2e12,
            bytes_per_s: 10e9,
            seconds_per_dispatch: 20e-6,
            gdp_row_s: 40e-6,
        }
    }
}

impl PfCost {
    /// Seconds for `flops`.
    pub fn flops(&self, flops: f64) -> f64 {
        flops / self.flops_per_s
    }
    /// Seconds for `bytes`.
    pub fn bytes(&self, bytes: f64) -> f64 {
        bytes / self.bytes_per_s
    }
}

/// How a piece of work may be cut by the planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    /// Not at all (small work).
    Never,
    /// Along its units, through the unit offset of push constant 15.
    Units,
    /// Along the rows of the chunk (GDP state and convolution): push
    /// constants 10 (first row) and 11 (rows).
    Rows,
}

/// Where the live unit count of a piece comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Live {
    /// The same in every chunk (matrix tiles, heads).
    Fixed(u32),
    /// The rows of the chunk.
    Rows,
}

/// A stage of the prefill program with what the planner needs to know.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// The stage.
    pub stage: Stage,
    /// How it may be cut.
    pub cut: Cut,
    /// Live units.
    pub live: Live,
    /// Estimated seconds of the whole piece at capacity (for [`Cut::Rows`],
    /// per row of the chunk; otherwise per unit is `Work::seconds_per_unit`).
    pub row_seconds: f64,
    /// Weight bytes the piece reads once per chunk (accounting).
    pub weight_bytes: u64,
    /// Multiply-adds per chunk row (accounting of the arithmetic).
    pub macs_per_row: u64,
}

impl Piece {
    /// A piece that is never cut.
    pub fn plain(stage: Stage, live: Live) -> Piece {
        Piece {
            stage,
            cut: Cut::Never,
            live,
            row_seconds: 0.0,
            weight_bytes: 0,
            macs_per_row: 0,
        }
    }
}

/// Builds a work stage.
#[allow(clippy::too_many_arguments)]
pub fn work(
    label: String,
    pipeline: PipelineId,
    buffers: [BufferId; BINDINGS - 1],
    pc: [u32; PC_WORDS],
    x_groups: u32,
    max_units: u32,
    seconds_per_unit: f64,
    barrier_before: bool,
) -> Stage {
    Stage::Work(Work {
        label,
        pipeline,
        buffers,
        pc,
        x_groups,
        max_units,
        seconds_per_unit,
        weight_bytes_per_unit: 0,
        barrier_before,
        count_source: 0,
    })
}

/// A dense tiled product over the rows of a chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ProdSpec {
    /// Name for reports.
    pub label: String,
    /// The matrix (its plan's lanes per row fix the order of summation).
    pub matrix: MatrixRef,
    /// Tiling.
    pub tiling: Tiling,
    /// `precise`.
    pub strict: bool,
    /// Tail.
    pub epilogue: PfEpilogue,
    /// Buffer of the inputs (binding 2).
    pub x: BufferId,
    /// Word offset of the inputs (multiple of 4).
    pub x_base: u32,
    /// Input stride per row (multiple of 4).
    pub x_stride: u32,
    /// Buffer of the outputs and streams (binding 3).
    pub y: BufferId,
    /// Word offset of the outputs.
    pub y_base: u32,
    /// Output stride per row.
    pub y_stride: u32,
    /// Push constants 9 to 13 (epilogue).
    pub epi_pc: [u32; 5],
    /// Parameter buffer (binding 4).
    pub params: BufferId,
    /// Largest number of rows of a chunk.
    pub max_rows: u32,
}

/// Stages of a dense tiled product: one per arena segment of the matrix.
pub fn prod_pieces(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    arena: &Arena,
    cost: &PfCost,
    spec: &ProdSpec,
) -> Result<Vec<Piece>> {
    let m = spec.matrix;
    let key = PfKey::Prod(PfProdKey {
        format: m.format,
        cols: m.cols,
        lpr: m.plan.lanes_per_row(),
        tiling: spec.tiling,
        strict: spec.strict,
        epilogue: spec.epilogue,
        source: RowSource::Dense,
    });
    let pipe = pipeline(gpu, kernels, &key)?;
    let p = arena.plan().placement(m.placement)?;
    let row_bytes = u64::from(m.format.row_words(m.cols)) * 4;
    if p.unit_bytes != row_bytes || p.units != u64::from(m.rows) {
        return Err(Error::Range(format!(
            "{}: placement `{}` does not hold the matrix",
            spec.label, p.name
        )));
    }
    if !spec.x_base.is_multiple_of(4) || !spec.x_stride.is_multiple_of(4) || spec.x_stride < m.cols
    {
        return Err(Error::Range(format!(
            "{}: input base and stride must be multiples of 4",
            spec.label
        )));
    }
    let t = spec.tiling;
    let x_groups = spec.max_rows.div_ceil(t.tn);
    let mut out = Vec::new();
    for (i, seg) in p.segments.iter().enumerate() {
        let seg_rows = seg.units as u32;
        let units = seg_rows.div_ceil(t.tm);
        let mut pc = [0u32; PC_WORDS];
        pc[1] = seg_rows;
        pc[2] = (seg.offset / 4) as u32;
        pc[4] = spec.x_base;
        pc[5] = spec.x_stride;
        pc[6] = spec.y_base;
        pc[7] = spec.y_stride;
        pc[8] = seg.first_unit as u32;
        pc[9..14].copy_from_slice(&spec.epi_pc);
        pc[PC_UNIT_OFFSET] = 0;
        let flops_unit = 2.0 * f64::from(t.tm) * f64::from(m.cols) * f64::from(spec.max_rows);
        let stage = work(
            format!("{} rows {}..", spec.label, seg.first_unit),
            pipe,
            [
                arena.buffer(seg.chunk),
                spec.x,
                spec.y,
                spec.params,
                spec.params,
            ],
            pc,
            x_groups,
            units,
            cost.flops(flops_unit) + cost.bytes(t.tm as f64 * row_bytes as f64),
            i == 0,
        );
        out.push(Piece {
            stage,
            cut: Cut::Units,
            live: Live::Fixed(units),
            row_seconds: 0.0,
            weight_bytes: seg.units * row_bytes,
            macs_per_row: seg.units * u64::from(m.cols),
        });
    }
    Ok(out)
}
