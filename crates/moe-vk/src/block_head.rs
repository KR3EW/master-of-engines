//! The output head for a long verified chain: one matrix product for all its rows.
//!
//! The write path computes the logits of at most eight rows at a time, and every time reads
//! the whole output matrix. Here one cooperative-matrix product of the prompt path makes the
//! logits of up to [`ROWS`] rows, and the kernels of [`Head`] draw from them, eight rows after
//! the other in one program. The product belongs to the rounding class of the prompt path: a
//! logit can differ from that of the write path in its last bits. The draw itself is exact.

use std::collections::HashMap;

use crate::arena::Arena;
use crate::attn::MatRef;
use crate::device::{BufferId, Gpu};
use crate::error::{Error, Result};
use crate::head::{Head, HeadChoice, SampleSpec};
use crate::kernelgen::RowPlan;
use crate::kernels::{CostModel, Kernels};
use crate::prefill::kern::PfEpilogue;
use crate::prefill::ops::{PfCost, ProdSpec};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use crate::seq::{Program, Stage};
use crate::trunk::MatrixRef;

/// Most rows of a block.
pub const ROWS: u32 = 128;
/// Rows between two kept states of a block.
pub const STATE_STEP: u32 = 8;
/// Recurrent states a block keeps besides its last one.
pub const STATES: u32 = ROWS / STATE_STEP - 1;
/// Rows per draw.
const DRAW: u32 = 8;
/// Words of the draw parameters and of the result of a row.
const PARAM: u32 = 32;
const RESULT: u32 = 8;

/// Buffers and draw programs.
#[derive(Debug)]
pub(crate) struct BlockHead {
    x: BufferId,
    logits: BufferId,
    io: BufferId,
    params: BufferId,
    /// By the number of draws.
    programs: HashMap<u32, Program>,
}

/// Device bytes of the buffers.
pub(crate) fn bytes(vocab: u64, dim: u64) -> u64 {
    u64::from(ROWS) * 4 * (vocab + dim + u64::from(PARAM + RESULT)) + 256
}

impl BlockHead {
    pub(crate) fn new(gpu: &mut Gpu, vocab: u32, dim: u32) -> Result<BlockHead> {
        let rows = u64::from(ROWS) * 4;
        Ok(BlockHead {
            x: gpu.create_io_buffer(rows * u64::from(dim))?,
            logits: gpu.create_buffer(rows * u64::from(vocab))?,
            io: gpu.create_io_buffer(rows * u64::from(PARAM + RESULT))?,
            params: gpu.create_buffer(256)?,
            programs: HashMap::new(),
        })
    }

    /// One token per row of `hidden`; `None` where the device cannot draw for one of `specs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        matrix: MatRef,
        head: &Head,
        (prompt, write): (&PfCost, &CostModel),
        budget_s: f64,
        hidden: &[&[f32]],
        specs: &[SampleSpec],
    ) -> Result<Option<(Vec<HeadChoice>, u32)>> {
        let (n, vocab, dim) = (hidden.len() as u32, matrix.rows, matrix.cols);
        if n == 0 || n > ROWS || specs.len() != hidden.len() || head.layout().stage != DRAW {
            return Err(Error::Range(format!("block head: {n} rows")));
        }
        let draws = n.div_ceil(DRAW);
        // Rows past the end draw from what is there; nobody reads their tokens.
        let mut words = Vec::with_capacity((draws * DRAW * PARAM) as usize);
        let mut top_k = false;
        for r in 0..(draws * DRAW) as usize {
            let spec = specs.get(r).copied().unwrap_or_else(SampleSpec::greedy);
            let Ok(p) = head.chain_params(&spec, vocab) else {
                return Ok(None);
            };
            top_k |= p[0] & 2 != 0;
            words.extend(p);
        }
        gpu.write_u32(self.io, 0, &words)?;
        for (r, h) in hidden.iter().enumerate() {
            gpu.write_f32(self.x, r as u64 * u64::from(dim), h)?;
        }
        let pieces = crate::prefill::f16::prod_pieces(
            None,
            None,
            gpu,
            kernels,
            arena,
            prompt,
            &ProdSpec {
                label: "block head".into(),
                matrix: MatrixRef {
                    placement: matrix.placement,
                    format: matrix.format,
                    rows: vocab,
                    cols: dim,
                    plan: RowPlan::WIDE,
                },
                tiling: crate::prefill::kern::Tiling::DENSE,
                strict: true,
                epilogue: PfEpilogue::Store,
                x: self.x,
                x_base: 0,
                x_stride: dim,
                y: self.logits,
                y_base: 0,
                y_stride: vocab,
                epi_pc: [0; 5],
                params: self.params,
                max_rows: n,
            },
            None,
            None,
        )?;
        let group = Group {
            label: "block head".into(),
            pieces,
        };
        let dispatch_s = prompt.seconds_per_dispatch;
        let rec = Recorded::record(gpu, plan(&[group], n, budget_s, dispatch_s)?, dispatch_s)?;
        let product = rec.run(gpu, n, &mut no_hook);
        rec.free(gpu);
        let product = product?;
        if let std::collections::hash_map::Entry::Vacant(e) = self.programs.entry(draws) {
            let stages = Self::stages((self.logits, self.io), head, draws);
            e.insert(Program::build(gpu, &stages, write.seconds_per_dispatch)?);
        }
        let stats = self.programs[&draws].run(
            gpu,
            &head.draw_counts(top_k),
            DRAW,
            crate::device::RunMode::Measured,
        )?;
        let at = u64::from(draws * DRAW * PARAM);
        let raw = gpu.read_u32(self.io, at, (n * RESULT) as usize)?;
        Ok(Some((
            Head::choices(&raw),
            product.submissions + stats.submissions,
        )))
    }

    /// For every eight rows: their logits and parameters to the head, its draw, the results back.
    fn stages((logits, io): (BufferId, BufferId), head: &Head, draws: u32) -> Vec<Stage> {
        let (own, (tab, tab_at), (res, res_at)) = head.draw_buffers();
        let row = u64::from(head.layout().vocab) * 4;
        let (d, p, r) = (u64::from(DRAW), u64::from(PARAM) * 4, u64::from(RESULT) * 4);
        let mut out = Vec::new();
        for g in 0..u64::from(draws) {
            let copy = |src, src_offset, dst, dst_offset, bytes| Stage::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                bytes,
            };
            out.push(copy(logits, g * d * row, own, 0, d * row));
            out.push(copy(io, g * d * p, tab, tab_at, d * p));
            out.extend(head.draw_stages());
            let results = u64::from(draws) * d * p;
            out.push(copy(res, res_at, io, results + g * d * r, d * r));
        }
        out
    }

    pub(crate) fn free(self, gpu: &mut Gpu) {
        for (_, p) in self.programs {
            p.free(gpu);
        }
        for b in [self.x, self.logits, self.io, self.params] {
            gpu.destroy_buffer(b);
        }
    }
}
