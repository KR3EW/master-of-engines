//! Host side of the routed-expert block: one merged, pre-recorded sequence
//!
//! ```text
//! clear mask -> up-projection + activation + mask   (1 dispatch per arena chunk)
//!            -> down-projection, dense or skipping  (1 dispatch per arena chunk)
//!            -> weighted sum per row                (1 dispatch)
//! ```
//!
//! An expert that several rows chose is one *item*: its weights are read
//! once and applied to all those rows. The selection of non-zero columns for
//! the skipping down-projection never leaves the device: the up-projection
//! sets one bit per hidden unit that is non-zero in any row of the item (an
//! atomic OR into a mask that a fill command cleared), and every lane of the
//! down-projection walks the set bits of that mask in ascending order. There
//! is no compaction pass, no indirect count and no read-back.

use crate::arena::Arena;
use crate::counters::PassStats;
use crate::device::{BufferId, Gpu, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::kernelgen::{ExpertShape, ITEM_WORDS, KernelKey};
use crate::kernels::{CostModel, Kernels};
use crate::seq::{Program, Stage, Work};

/// Plan parameters of the expert block. These are what the tuner varies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertPlan {
    /// Lanes per workgroup of the up-projection (power of two).
    pub up_local_size: u32,
    /// Matrix rows per workgroup of the up-projection (`up_local_size`: one
    /// lane per row; smaller: the lanes of a row interleave over its blocks,
    /// which also changes the order of summation).
    pub up_group_rows: u32,
    /// Stagger of the up-projection lanes within a row.
    pub up_stagger: u32,
    /// Blocks the up-projection loads ahead.
    pub up_ahead: u32,
    /// Lanes per workgroup of the down-projection (any size from 8 to 256).
    pub down_local_size: u32,
}

impl ExpertPlan {
    /// One lane per `w1` row in groups of 64; down-projection in groups of 32.
    pub const DEFAULT: ExpertPlan = ExpertPlan {
        up_local_size: 64,
        up_group_rows: 64,
        up_stagger: 0,
        up_ahead: 1,
        down_local_size: 32,
    };

    /// The plan as JSON.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "up_local_size": self.up_local_size,
            "up_group_rows": self.up_group_rows,
            "up_stagger": self.up_stagger,
            "up_ahead": self.up_ahead,
            "down_local_size": self.down_local_size,
        })
    }

    /// Reads a plan from JSON; `None` if a field is missing or malformed.
    pub fn from_json(v: &serde_json::Value) -> Option<ExpertPlan> {
        let field = |name: &str| v.get(name)?.as_u64().and_then(|x| u32::try_from(x).ok());
        Some(ExpertPlan {
            up_local_size: field("up_local_size")?,
            up_group_rows: field("up_group_rows")?,
            up_stagger: field("up_stagger")?,
            up_ahead: field("up_ahead")?,
            down_local_size: field("down_local_size")?,
        })
    }
}

/// Description of an expert block and its operands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertSpec {
    /// Shape of the block.
    pub shape: ExpertShape,
    /// Number of experts in the block.
    pub experts: u32,
    /// Arena placement of the expert records (unit = one record).
    pub placement: usize,
    /// Row stage `R` (1, 2, 4 or 8).
    pub stage: u32,
    /// Skip columns of the down-projection whose intermediate value is zero.
    pub skip_zero: bool,
    /// `precise` arithmetic.
    pub strict: bool,
    /// Plan parameters.
    pub plan: ExpertPlan,
    /// Latent inputs; row `n` starts at word `x_base + n * latent`.
    pub x: BufferId,
    /// Word offset of the inputs (multiple of 4).
    pub x_base: u32,
    /// Outputs; row `n` starts at word `y_base + n * latent`.
    pub y: BufferId,
    /// Word offset of the outputs.
    pub y_base: u32,
}

/// What one pass of the block did.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertPass {
    /// Submissions, dispatches and durations.
    pub stats: PassStats,
    /// Items (distinct experts) of this pass.
    pub items: u32,
    /// Columns of `w2` the down-projection read, as counted by the kernel.
    pub columns_read: u64,
    /// Scale blocks of `w2` the down-projection read, as counted by the kernel.
    pub blocks_read: u64,
    /// Bytes of `w1` read.
    pub up_bytes: u64,
    /// Bytes of `w2` read (codes of the columns plus scale blocks).
    pub down_bytes: u64,
    /// Bytes of `w2` a dense down-projection reads for the same items.
    pub down_bytes_dense: u64,
}

/// A recorded expert block.
#[derive(Debug)]
pub struct ExpertBlock {
    program: Program,
    spec: ExpertSpec,
    segments: Vec<(u64, u64, u64)>,
    unit_bytes: u64,
    max_items: u32,
    tables: BufferId,
    hidden: BufferId,
    z: BufferId,
    mask: BufferId,
    mix_base: u32,
    stats_base: u32,
    /// The three kernels of the block.
    pub keys: [KernelKey; 3],
}

impl ExpertBlock {
    /// Builds the kernels, plans against the time budget and records.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        spec: ExpertSpec,
        cost: &CostModel,
    ) -> Result<ExpertBlock> {
        let s = spec.shape;
        let p = arena.plan().placement(spec.placement)?;
        let unit_bytes = u64::from(s.record_words()) * 4;
        if p.unit_bytes != unit_bytes || p.units != u64::from(spec.experts) {
            return Err(Error::Range(format!(
                "experts: placement `{}` holds {} units of {} bytes, the block needs {} records of {unit_bytes}",
                p.name, p.units, p.unit_bytes, spec.experts
            )));
        }
        if !spec.x_base.is_multiple_of(4) {
            return Err(Error::Range(
                "experts: x_base must be a multiple of 4 words".into(),
            ));
        }
        let keys = [
            KernelKey::ExpertUp {
                shape: s,
                rows: spec.stage,
                local_size: spec.plan.up_local_size,
                group_rows: spec.plan.up_group_rows,
                stagger: spec.plan.up_stagger,
                ahead: spec.plan.up_ahead,
                strict: spec.strict,
            },
            KernelKey::ExpertDown {
                shape: s,
                rows: spec.stage,
                local_size: spec.plan.down_local_size,
                skip_zero: spec.skip_zero,
                strict: spec.strict,
            },
            KernelKey::ExpertMix {
                shape: s,
                local_size: 64,
                strict: spec.strict,
            },
        ];
        let up = kernels.pipeline(gpu, &keys[0])?;
        let down = kernels.pipeline(gpu, &keys[1])?;
        let mix = kernels.pipeline(gpu, &keys[2])?;

        let nseg = p.segments.len() as u32;
        let max_items = spec.stage * s.top_k;
        let slots = u64::from(max_items);
        let mix_words = 2 + 2 * s.top_k;
        let mix_base = nseg * max_items * ITEM_WORDS;
        let mask_words = nseg * max_items * s.mask_words();
        let stats_base = mask_words;
        let tables = gpu.create_io_buffer(u64::from(mix_base + spec.stage * mix_words) * 4)?;
        let hidden = gpu.create_buffer(slots * u64::from(s.hidden) * 4)?;
        let z = gpu.create_buffer(slots * u64::from(s.latent) * 4)?;
        let mask = gpu.create_buffer(u64::from(mask_words + nseg * max_items * 2) * 4)?;

        let up_bytes = u64::from(s.w2_code_offset()) * 4;
        let down_bytes = unit_bytes - up_bytes;
        let mut stages = vec![Stage::Fill {
            buffer: mask,
            offset: 0,
            bytes: u64::from(mask_words) * 4,
            value: 0,
        }];
        let segments: Vec<(u64, u64, u64)> = p
            .segments
            .iter()
            .map(|g| (g.first_unit, g.units, g.offset))
            .collect();
        for (i, seg) in p.segments.iter().enumerate() {
            let i = i as u32;
            let mut pc = [0u32; PC_WORDS];
            pc[1] = i * max_items * ITEM_WORDS;
            pc[4] = spec.x_base;
            pc[5] = s.latent;
            pc[6] = 0;
            pc[7] = i * max_items * s.mask_words();
            stages.push(Stage::Work(Work {
                label: format!("{} chunk {}", keys[0].id(), seg.chunk),
                pipeline: up,
                buffers: [arena.buffer(seg.chunk), spec.x, hidden, mask, tables],
                pc,
                x_groups: keys[0].x_groups(),
                max_units: max_items,
                seconds_per_unit: cost.seconds(up_bytes),
                weight_bytes_per_unit: up_bytes,
                barrier_before: true,
                count_source: i as usize,
            }));
        }
        for (i, seg) in p.segments.iter().enumerate() {
            let i = i as u32;
            let mut pc = [0u32; PC_WORDS];
            pc[1] = i * max_items * ITEM_WORDS;
            pc[2] = 0;
            pc[3] = 0;
            pc[4] = i * max_items * s.mask_words();
            pc[5] = stats_base + i * max_items * 2;
            stages.push(Stage::Work(Work {
                label: format!("{} chunk {}", keys[1].id(), seg.chunk),
                pipeline: down,
                buffers: [arena.buffer(seg.chunk), hidden, z, mask, tables],
                pc,
                x_groups: keys[1].x_groups(),
                max_units: max_items,
                // Planned as if nothing could be skipped.
                seconds_per_unit: cost.seconds(down_bytes),
                // Counted by the kernel, added after the pass.
                weight_bytes_per_unit: 0,
                barrier_before: true,
                count_source: i as usize,
            }));
        }
        let mut pc = [0u32; PC_WORDS];
        pc[1] = mix_base;
        pc[2] = 0;
        pc[3] = spec.y_base;
        stages.push(Stage::Work(Work {
            label: keys[2].id(),
            pipeline: mix,
            buffers: [tables, z, spec.y, spec.y, spec.y],
            pc,
            x_groups: keys[2].x_groups(),
            max_units: spec.stage,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: nseg as usize,
        }));
        let program = match Program::build(gpu, &stages, cost.seconds_per_dispatch) {
            Ok(p) => p,
            Err(e) => {
                for b in [tables, hidden, z, mask] {
                    gpu.destroy_buffer(b);
                }
                return Err(e);
            }
        };
        Ok(ExpertBlock {
            program,
            spec,
            segments,
            unit_bytes,
            max_items,
            tables,
            hidden,
            z,
            mask,
            mix_base,
            stats_base,
            keys,
        })
    }

    /// Dispatches recorded for one pass (at capacity).
    pub fn dispatches(&self) -> usize {
        self.program.plan.dispatches()
    }

    /// Submissions one pass makes.
    pub fn submissions(&self) -> usize {
        self.program.plan.submissions.len()
    }

    /// Runs the block for `live` rows. `sel` holds the chosen experts and
    /// `weights` their weights, `top_k` per row, in the order in which the
    /// weighted sum adds them.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        sel: &[u32],
        weights: &[f32],
        live: u32,
        mode: RunMode,
    ) -> Result<ExpertPass> {
        let s = self.spec.shape;
        let k = s.top_k as usize;
        if live == 0 || live > self.spec.stage {
            return Err(Error::Range(format!(
                "experts: {live} live rows for row stage {}",
                self.spec.stage
            )));
        }
        if sel.len() != live as usize * k || weights.len() != sel.len() {
            return Err(Error::Range(
                "experts: selection must hold top_k entries per live row".into(),
            ));
        }
        // Items: distinct experts in ascending order, each with its rows.
        let mut items: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        for (i, e) in sel.iter().enumerate() {
            if *e >= self.spec.experts {
                return Err(Error::Range(format!("experts: no expert {e}")));
            }
            let rows = items.entry(*e).or_default();
            let n = (i / k) as u32;
            if rows.last() == Some(&n) {
                return Err(Error::Range(format!(
                    "experts: row {n} selects expert {e} twice"
                )));
            }
            rows.push(n);
        }
        let nseg = self.segments.len();
        let mut counts = vec![0u32; nseg + 1];
        counts[nseg] = live;
        let mut table = vec![0u32; (self.mix_base + live * (2 + 2 * s.top_k)) as usize];
        let mut slot_of = std::collections::HashMap::new();
        let mut slot = 0u32;
        for (e, rows) in &items {
            let seg = self
                .segments
                .iter()
                .position(|(first, units, _)| {
                    u64::from(*e) >= *first && u64::from(*e) < first + units
                })
                .ok_or_else(|| Error::Range(format!("experts: expert {e} is not placed")))?;
            let (first, _, offset) = self.segments[seg];
            let at = ((seg as u32 * self.max_items + counts[seg]) * ITEM_WORDS) as usize;
            table[at] = ((offset + (u64::from(*e) - first) * self.unit_bytes) / 4) as u32;
            table[at + 1] = rows.len() as u32;
            table[at + 2] = slot;
            for i in 0..self.spec.stage as usize {
                table[at + 4 + i] = rows[i.min(rows.len() - 1)];
            }
            for (i, n) in rows.iter().enumerate() {
                slot_of.insert((*n, *e), slot + i as u32);
            }
            slot += rows.len() as u32;
            counts[seg] += 1;
        }
        for n in 0..live as usize {
            let at = self.mix_base as usize + n * (2 + 2 * k);
            table[at] = k as u32;
            for i in 0..k {
                table[at + 2 + 2 * i] = slot_of[&(n as u32, sel[n * k + i])];
                table[at + 3 + 2 * i] = weights[n * k + i].to_bits();
            }
        }
        gpu.write_u32(self.tables, 0, &table)?;
        let mut stats = self.program.run(gpu, &counts, live, mode)?;

        // What the down-projection actually read, as its lanes counted it.
        let (mut columns_read, mut blocks_read) = (0u64, 0u64);
        for (seg, count) in counts[..nseg].iter().enumerate() {
            let base = u64::from(self.stats_base + seg as u32 * self.max_items * 2);
            for pair in gpu
                .read_u32(self.mask, base, *count as usize * 2)?
                .chunks(2)
            {
                columns_read += u64::from(pair[0]);
                blocks_read += u64::from(pair[1]);
            }
        }
        let n_items = items.len() as u64;
        let col_bytes = u64::from(s.w2_col_words()) * 4;
        let blk_bytes = u64::from(s.w2_scale_block_words()) * 4;
        let up_bytes = n_items * u64::from(s.w2_code_offset()) * 4;
        let down_bytes = columns_read * col_bytes + blocks_read * blk_bytes;
        let down_bytes_dense =
            n_items * (u64::from(s.hidden) * col_bytes + u64::from(s.hidden / 32) * blk_bytes);
        gpu.counters.add_weight_bytes(down_bytes);
        stats.weight_bytes += down_bytes;
        Ok(ExpertPass {
            stats,
            items: items.len() as u32,
            columns_read,
            blocks_read,
            up_bytes,
            down_bytes,
            down_bytes_dense,
        })
    }

    /// Reads the intermediate values of slot `slot` (diagnostics and tests).
    pub fn read_hidden(&self, gpu: &Gpu, slot: u32) -> Result<Vec<f32>> {
        let h = self.spec.shape.hidden;
        gpu.read_f32(self.hidden, u64::from(slot) * u64::from(h), h as usize)
    }

    /// Releases the recording and the work buffers.
    pub fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        for b in [self.tables, self.hidden, self.z, self.mask] {
            gpu.destroy_buffer(b);
        }
    }
}
