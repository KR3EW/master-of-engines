//! Host side of the dense product kernel: `y = W x` for up to `R` rows.

use crate::arena::Arena;
use crate::counters::PassStats;
use crate::device::{BufferId, Gpu, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::kernelgen::{DenseKey, KernelKey, RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::seq::{Program, Stage, Work};

/// Where a dense matrix lives and where its operands are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseSpec {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows (output width).
    pub rows: u32,
    /// Matrix columns (input width).
    pub cols: u32,
    /// Arena placement of the row records (unit = one row record).
    pub placement: usize,
    /// Row stage `R` (1, 2, 4 or 8): the largest number of rows a pass may carry.
    pub stage: u32,
    /// Plan parameters.
    pub plan: RowPlan,
    /// `precise` arithmetic.
    pub strict: bool,
    /// Activation buffer; row `n` starts at word `x_base + n * cols`.
    pub x: BufferId,
    /// Word offset of the activations (multiple of 4).
    pub x_base: u32,
    /// Output buffer; row `n` starts at word `y_base + n * rows`.
    pub y: BufferId,
    /// Word offset of the outputs.
    pub y_base: u32,
}

/// A recorded dense product.
#[derive(Debug)]
pub struct DenseOp {
    program: Program,
    spec: DenseSpec,
    units: Vec<u32>,
    /// The kernel this operation runs.
    pub key: KernelKey,
}

impl DenseOp {
    /// Builds the kernel, plans against the time budget and records.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        spec: DenseSpec,
        cost: &CostModel,
    ) -> Result<DenseOp> {
        let key = KernelKey::Dense(DenseKey {
            format: spec.format,
            cols: spec.cols,
            rows: spec.stage,
            plan: spec.plan,
            strict: spec.strict,
        });
        let pipeline = kernels.pipeline(gpu, &key)?;
        let p = arena.plan().placement(spec.placement)?;
        let row_bytes = u64::from(spec.format.row_words(spec.cols)) * 4;
        if p.unit_bytes != row_bytes || p.units != u64::from(spec.rows) {
            return Err(Error::Range(format!(
                "dense: placement `{}` holds {} units of {} bytes, the matrix needs {} rows of {row_bytes}",
                p.name, p.units, p.unit_bytes, spec.rows
            )));
        }
        if !spec.x_base.is_multiple_of(4) {
            return Err(Error::Range(
                "dense: x_base must be a multiple of 4 words".into(),
            ));
        }
        let rows_per_unit = spec.plan.rows_per_unit();
        let mut stages = Vec::new();
        let mut units = Vec::new();
        for (i, seg) in p.segments.iter().enumerate() {
            let seg_rows = seg.units as u32;
            let n_units = seg_rows.div_ceil(rows_per_unit);
            let mut pc = [0u32; PC_WORDS];
            pc[1] = seg_rows;
            pc[2] = (seg.offset / 4) as u32;
            pc[4] = spec.x_base;
            pc[5] = spec.cols;
            pc[6] = spec.y_base;
            pc[7] = spec.rows;
            pc[8] = seg.first_unit as u32;
            let unit_bytes = u64::from(rows_per_unit) * row_bytes;
            stages.push(Stage::Work(Work {
                label: format!("{} rows {}..", key.id(), seg.first_unit),
                pipeline,
                buffers: [arena.buffer(seg.chunk), spec.x, spec.y, spec.y, spec.y],
                pc,
                x_groups: spec.plan.grid_width,
                max_units: n_units,
                seconds_per_unit: cost.seconds(unit_bytes),
                weight_bytes_per_unit: unit_bytes,
                barrier_before: false,
                count_source: i,
            }));
            units.push(n_units);
        }
        let program = Program::build(gpu, &stages, cost.seconds_per_dispatch)?;
        Ok(DenseOp {
            program,
            spec,
            units,
            key,
        })
    }

    /// Bytes of weights one pass reads.
    pub fn weight_bytes(&self) -> u64 {
        u64::from(self.spec.rows) * u64::from(self.spec.format.row_words(self.spec.cols)) * 4
    }

    /// Number of submissions one pass makes.
    pub fn submissions(&self) -> usize {
        self.program.plan.submissions.len()
    }

    /// Number of dispatches one pass makes.
    pub fn dispatches(&self) -> usize {
        self.program.plan.dispatches()
    }

    /// Runs the product for `live` rows (1..=stage).
    pub fn run(&self, gpu: &mut Gpu, live: u32, mode: RunMode) -> Result<PassStats> {
        if live == 0 || live > self.spec.stage {
            return Err(Error::Range(format!(
                "dense: {live} live rows for row stage {}",
                self.spec.stage
            )));
        }
        let before = gpu.counters.weight_bytes;
        let mut stats = self.program.run(gpu, &self.units, live, mode)?;
        // Whole units over-count the last, partial unit; report the exact size.
        gpu.counters.weight_bytes = before + self.weight_bytes();
        gpu.counters.last.weight_bytes = self.weight_bytes();
        stats.weight_bytes = self.weight_bytes();
        Ok(stats)
    }

    /// Releases the recording.
    pub fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
    }
}
