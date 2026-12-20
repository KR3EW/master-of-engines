//! The forward pass of a prefill chunk over a loaded model.
//!
//! ```text
//! embedding                                  (rows of the chunk)
//! per block:
//!   MoE pre:   shortcut read, [gate; down] product, router per row (+ count
//!              per expert), scan (offsets, tile list), stable placement
//!   GDP mixer: read, input projections (tiled), convolution over the rows,
//!              state over the rows (sequential per head), output projection
//!              with stream write
//!   attention: read, [indexer LayerNorm], projections, keys and values into
//!              the mirror, [scores, selection] and attention per query
//!              batch, output projection with stream write, rows into pages
//!   dense FFN: read, w1 with activation, w2 with stream write
//!   MoE post:  read, shared w1, grouped up- and down-projection over the
//!              tile list (indirect), weighted sum per row, latent norm,
//!              shared w2, up-projection with addend and stream write
//! final read                                 (hidden state of every row)
//! ```
//!
//! State: the GDP state of every layer is read from one slot of a
//! [`GdpStatePool`] and written to another (they may be the same), with
//! snapshots after chosen rows; keys, values and indexer keys are appended
//! to the [`KvStore`] of every attention layer. Both are the structures the
//! write path reads.

use serde_json::{Value, json};

use crate::arena::Arena;
use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::expert::ExpertPlan;
use crate::gdp::GdpStatePool;
use crate::kernelgen::{KernelKey, RowPlan};
use crate::kernels::Kernels;
use crate::kvstore::KvStore;
use crate::model::{DeviceFfn, DeviceMixer, DeviceModel, attn_shape};
use crate::seq::{Stage, Work};
use crate::trunk::{MatrixRef, ParamsBuilder};
use crate::trunkgen::TrunkKey;

use super::PageRun;
use super::attn::{PfAttnKernel, PfAttnKey};
use super::kern::{
    PC_UNIT_OFFSET, PfDownKey, PfEpilogue, PfKey, PfProdKey, RouteLayout, RowSource, Tiling,
};
use super::ops::{Cut, Live, PfCost, Piece, ProdSpec, pipeline, prod_pieces, work};
use super::plan::{Group, Interruption, Recorded, RunStats, plan};

/// Largest number of snapshots per chunk.
pub const MAX_SNAPSHOTS: u32 = 16;

/// How a [`Prefill`] is set up.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillOptions {
    /// Largest number of rows of a chunk.
    pub max_rows: u32,
    /// Largest context of a conversation (the mirror and the score rows).
    pub max_context: u32,
    /// Rows per query batch of the attention.
    pub query_batch: u32,
    /// Tiling of the dense products.
    pub dense: Tiling,
    /// Tiling of the grouped expert up-projection (`tn` is the tile height
    /// of the routing).
    pub expert: Tiling,
    /// Outputs per workgroup of the grouped down-projection.
    pub down_tm: u32,
    /// Output quads per thread of the down-projection.
    pub down_tqt: u32,
    /// Rows per thread of the down-projection.
    pub down_tnt: u32,
    /// `precise` arithmetic (needed for the bit-equality).
    pub strict: bool,
    /// Keep the GDP state rows in registers over the rows of a chunk.
    pub gdp_registers: bool,
    /// Device rates for the time estimates.
    pub cost: PfCost,
    /// Time budget per submission (`None`: the device's).
    pub budget_s: Option<f64>,
    /// Submissions are planned at this share of the budget, so that an
    /// estimate that is somewhat optimistic still keeps the measured time
    /// below the budget. [`Prefill::calibrate`] corrects the rates.
    pub fill: f64,
    /// Copy the residual streams after every sublayer into a capture buffer
    /// (tests, traces).
    pub capture_streams: bool,
}

impl Default for PrefillOptions {
    fn default() -> Self {
        PrefillOptions {
            max_rows: 2048,
            max_context: 8192,
            query_batch: 256,
            dense: Tiling {
                tm: 64,
                tn: 32,
                tmt: 4,
                tnt: 2,
                prefetch: true,
            },
            expert: Tiling::EXPERT,
            down_tm: 128,
            down_tqt: 2,
            down_tnt: 4,
            strict: true,
            gdp_registers: true,
            cost: PfCost::default(),
            budget_s: None,
            fill: 0.5,
            capture_streams: false,
        }
    }
}

/// Where the state of a chunk comes from and goes to.
#[derive(Debug)]
pub struct ChunkState<'a> {
    /// GDP state pool (one slot holds every GDP layer).
    pub pool: &'a GdpStatePool,
    /// Slot read before the first row.
    pub src_slot: u32,
    /// Slot written (may equal `src_slot`).
    pub dst_slot: u32,
    /// Snapshots: after row `n` of the chunk (0-based), the state goes into
    /// the slot.
    pub snapshots: &'a [(u32, u32)],
    /// The page store of every attention layer, in pattern order.
    pub stores: &'a mut [KvStore],
    /// The conversation in the stores.
    pub conversation: u64,
}

/// Regions of the work buffer (word offsets and strides), sized for
/// `max_rows` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PfRegions {
    /// Residual streams (`S * d` per row).
    pub streams: (u32, u32),
    /// Normed read of the current sublayer.
    pub read: (u32, u32),
    /// Shortcut read of a MoE block.
    pub z: (u32, u32),
    /// GDP input projections.
    pub proj: (u32, u32),
    /// GDP read-out.
    pub gated: (u32, u32),
    /// Inner values of the dense feed-forward or the shared expert.
    pub hidden: (u32, u32),
    /// Sublayer output.
    pub update: (u32, u32),
    /// Router logits and latent input.
    pub rl: (u32, u32),
    /// Weighted sum of the experts (stride `L`).
    pub latent: u32,
    /// Normed latent sum.
    pub latent_normed: (u32, u32),
    /// Shared expert output.
    pub shared: (u32, u32),
    /// Final hidden state (stride `d`).
    pub hidden_out: u32,
    /// Total words.
    pub words: u64,
}

impl PfRegions {
    fn new(model: &DeviceModel, rows: u32) -> Result<PfRegions> {
        let desc = &model.desc;
        let d = desc.dim as u32;
        let s = desc.streams as u32;
        let g = &model.gdp;
        let m = &model.moe;
        let mut at = 0u64;
        let mut region = |width: u32| -> (u32, u32) {
            let stride = width.next_multiple_of(4).max(4);
            let base = at as u32;
            at += u64::from(stride) * u64::from(rows);
            (base, stride)
        };
        let streams = region(s * d);
        let read = region(d);
        let z = region(d);
        let proj = region(g.proj_rows());
        let gated = region(g.gate_len());
        let hidden = region((desc.dense_hidden as u32).max(m.shared_hidden));
        let update = region(d);
        let rl = region(m.experts + m.latent);
        let (latent, ls) = region(m.latent);
        let latent_normed = region(m.latent);
        let shared = region(d);
        let (hidden_out, hs) = region(d);
        if ls != m.latent || hs != d {
            return Err(Error::Plan(
                "prefill: latent width and model width must be multiples of 4".into(),
            ));
        }
        if at > u64::from(u32::MAX / 4) {
            return Err(Error::Plan(format!(
                "prefill: the work buffer of {rows} rows exceeds one buffer"
            )));
        }
        Ok(PfRegions {
            streams,
            read,
            z,
            proj,
            gated,
            hidden,
            update,
            rl,
            latent,
            latent_normed,
            shared,
            hidden_out,
            words: at,
        })
    }
}

/// Word offsets of the regions of the attention work buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AwRegions {
    qkv: u32,
    ikw: u32,
    xq: u32,
    qi: u32,
    om: u32,
    mixed: u32,
    sel: u32,
    part: u32,
    words: u64,
}

/// Parameter offsets of a block.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    Embed,
    MoePre {
        moe: usize,
        block: usize,
    },
    Gdp {
        layer: u32,
        block: usize,
        read: u32,
        taps: u32,
        state: u32,
        write: u32,
    },
    Attn {
        index: usize,
        block: usize,
        read: u32,
        write: u32,
        norms: u32,
    },
    Dense {
        block: usize,
        read: u32,
        write: u32,
    },
    MoePost {
        moe: usize,
        block: usize,
    },
    Final {
        read: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MoeBases {
    shortcut: u32,
    read: u32,
    write: u32,
    bias: u32,
    latent: u32,
}

/// What a chunk did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChunkReport {
    /// Rows of the chunk.
    pub rows: u32,
    /// Position of its first row.
    pub base: u64,
    /// Submissions, dispatches, durations.
    pub run: RunStats,
    /// Estimated seconds of the longest submission.
    pub longest_estimate_s: f64,
    /// Estimated seconds of every submission.
    pub estimates: Vec<f64>,
    /// Label of every submission (the sublayer it starts in) with its
    /// dispatch stages.
    pub labels: Vec<(String, usize)>,
    /// Bytes of dense matrices read (each once per chunk).
    pub trunk_bytes: u64,
    /// Experts used per MoE sublayer, and the bytes of their records (each
    /// expert once per chunk).
    pub experts_used: Vec<u32>,
    /// Bytes of the expert records used (each once).
    pub expert_bytes: u64,
    /// Tiles of the grouped expert products (all MoE sublayers).
    pub expert_tiles: u64,
    /// (row, expert) pairs.
    pub expert_pairs: u64,
    /// Pairs after padding every expert to whole tiles.
    pub expert_padded: u64,
    /// Multiply-adds of the dense products.
    pub dense_macs: u64,
    /// Multiply-adds of the expert products (needed, not padded).
    pub expert_macs: u64,
    /// Rows that selected positions in an attention layer.
    pub selecting_rows: u64,
    /// Indexer keys scored (all attention layers).
    pub keys_scored: u64,
    /// Seconds spent planning and recording.
    pub prepare_s: f64,
}

impl ChunkReport {
    /// As JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "rows": self.rows,
            "base": self.base,
            "submissions": self.run.submissions,
            "dispatches": self.run.dispatches,
            "longest_submission_s": self.run.longest_s,
            "longest_estimate_s": self.longest_estimate_s,
            "total_s": self.run.total_s,
            "interruptions": self.run.interruptions,
            "trunk_bytes": self.trunk_bytes,
            "experts_used": self.experts_used,
            "expert_bytes": self.expert_bytes,
            "expert_tiles": self.expert_tiles,
            "expert_pairs": self.expert_pairs,
            "expert_padded": self.expert_padded,
            "dense_macs": self.dense_macs,
            "expert_macs": self.expert_macs,
            "selecting_rows": self.selecting_rows,
            "keys_scored": self.keys_scored,
            "prepare_s": self.prepare_s,
        })
    }
}

/// The prefill path of one model: buffers, parameters and kernels.
#[derive(Debug)]
pub struct Prefill {
    opts: PrefillOptions,
    regions: PfRegions,
    aw: AwRegions,
    route: RouteLayout,
    work: BufferId,
    awb: BufferId,
    mirror: BufferId,
    scores: BufferId,
    eh: BufferId,
    ez: BufferId,
    routeb: BufferId,
    stats: BufferId,
    capture: Option<BufferId>,
    params: BufferId,
    tokens_base: u32,
    snap_base: u32,
    steps: Vec<Step>,
    moe: Vec<MoeBases>,
    /// Pattern positions of the sublayers in capture order.
    captures: Vec<usize>,
    d: u32,
}

fn region_err(what: &str) -> Error {
    Error::Plan(format!("prefill: {what}"))
}

impl Prefill {
    /// Prepares the buffers and parameters for `model`.
    pub fn new(gpu: &mut Gpu, model: &DeviceModel, opts: PrefillOptions) -> Result<Prefill> {
        let desc = &model.desc;
        let d = desc.dim as u32;
        let rows = opts.max_rows;
        if rows == 0 || opts.query_batch == 0 || opts.max_context < rows {
            return Err(region_err("rows, query batch and context must be positive"));
        }
        opts.dense.check()?;
        opts.expert.check()?;
        let regions = PfRegions::new(model, rows)?;
        let a = attn_shape(desc, &desc.attn);
        let ak = PfAttnKey {
            kernel: PfAttnKernel::Chunk,
            shape: a,
            context: opts.max_context,
            strict: opts.strict,
        };
        let qb = opts.query_batch.min(rows);
        let mut at = 0u64;
        let mut reg = |words: u64| -> u32 {
            let base = at as u32;
            at += words.next_multiple_of(4);
            base
        };
        let r = u64::from(rows);
        let aw = AwRegions {
            qkv: reg(r * u64::from(ak.qkv_stride())),
            ikw: reg(r * u64::from(ak.ikw_stride())),
            xq: reg(r * u64::from(d)),
            qi: reg(r * u64::from(a.idx_heads * a.idx_dim)),
            om: reg(r * 8),
            mixed: reg(r * u64::from(a.heads * a.head_dim)),
            sel: reg(u64::from(qb) * u64::from(a.topk)),
            part: reg(u64::from(qb) * u64::from(ak.chunks() * ak.part_words())),
            words: 0,
        };
        let aw = AwRegions { words: at, ..aw };
        let m = &model.moe;
        let es = m.experts_shape();
        let mut route = RouteLayout {
            experts: m.experts,
            top_k: m.top_k,
            max_rows: rows,
            tile_rows: opts.expert.tn,
            parts: 1,
        };
        // Cut the grouped expert kernels so that one part stays well inside
        // the budget at the assumed rate.
        let tile_s = opts
            .cost
            .flops(2.0 * f64::from(opts.expert.tn) * f64::from(es.hidden) * f64::from(es.latent))
            + opts.cost.seconds_per_dispatch / 64.0;
        let budget = opts.budget_s.unwrap_or(gpu.config().budget_s) * opts.fill.clamp(0.05, 1.0);
        let total = tile_s * f64::from(route.max_tiles());
        route.parts = ((total / (0.5 * budget)).ceil() as u32).clamp(1, 1024);
        let pairs = u64::from(rows) * u64::from(m.top_k);
        let ctx = u64::from(opts.max_context);
        let mirror_words = ctx * u64::from(a.idx_dim) + ctx * u64::from(2 * a.head_dim);
        let moe_layers = model
            .blocks
            .iter()
            .filter(|b| matches!(b.ffn, Some((_, DeviceFfn::Moe { .. }))))
            .count() as u64;
        let sizes = [
            regions.words * 4,
            aw.words.max(4) * 4,
            mirror_words.max(4) * 4,
            (u64::from(qb) * ctx).max(4) * 4,
            (pairs * u64::from(es.hidden)).max(4) * 4,
            (pairs * u64::from(es.latent)).max(4) * 4,
            u64::from(route.words()) * 4,
            (moe_layers.max(1) * 4) * 4,
        ];
        let limit = gpu.caps().max_buffer_bytes();
        if let Some(b) = sizes.iter().find(|b| **b > limit) {
            return Err(region_err(&format!(
                "a buffer of {b} bytes exceeds the limit of {limit}; fewer rows or less context"
            )));
        }
        let mut made: Vec<BufferId> = Vec::new();
        fn make(gpu: &mut Gpu, made: &mut Vec<BufferId>, bytes: u64) -> Result<BufferId> {
            let b = gpu.create_buffer(bytes)?;
            made.push(b);
            Ok(b)
        }
        let result = (|| -> Result<Prefill> {
            let work = make(gpu, &mut made, sizes[0])?;
            let awb = make(gpu, &mut made, sizes[1])?;
            let mirror = make(gpu, &mut made, sizes[2])?;
            let scores = make(gpu, &mut made, sizes[3])?;
            let eh = make(gpu, &mut made, sizes[4])?;
            let ez = make(gpu, &mut made, sizes[5])?;
            let routeb = make(gpu, &mut made, sizes[6])?;
            let stats = make(gpu, &mut made, sizes[7])?;
            // Parameters.
            let mut p = ParamsBuilder::new();
            let tokens_base = p.push(&vec![0.0; rows as usize]);
            let snap_base = p.push(&vec![0.0; (1 + 2 * MAX_SNAPSHOTS) as usize]);
            let mut steps = vec![Step::Embed];
            let mut moe = Vec::new();
            let mut captures = Vec::new();
            let mut gdp_layer = 0u32;
            let mut attn_index = 0usize;
            for (bi, block) in model.blocks.iter().enumerate() {
                if let Some((_, DeviceFfn::Moe { params: mp, .. })) = &block.ffn {
                    let shortcut = p.push(&mp.shortcut_factors);
                    p.push(&mp.shortcut_gain);
                    let read = p.push(&mp.read_factors);
                    p.push(&mp.norm_gain);
                    let write = p.push(&mp.keep);
                    p.push(&mp.write);
                    let bias = p.push(&mp.router_bias);
                    let latent = p.push(&[1.0]);
                    p.push(&mp.latent_gain);
                    moe.push(MoeBases {
                        shortcut,
                        read,
                        write,
                        bias,
                        latent,
                    });
                    steps.push(Step::MoePre {
                        moe: moe.len() - 1,
                        block: bi,
                    });
                }
                match &block.mixer {
                    DeviceMixer::Gdp { params: gp, .. } => {
                        let read = p.push(&gp.read_factors);
                        p.push(&gp.norm_gain);
                        let taps = p.push(&gp.taps);
                        let state = p.push(&gp.neg_exp_a);
                        p.push(&gp.dt_bias);
                        p.push(&gp.out_gain);
                        let write = p.push(&gp.keep);
                        p.push(&gp.write);
                        steps.push(Step::Gdp {
                            layer: gdp_layer,
                            block: bi,
                            read,
                            taps,
                            state,
                            write,
                        });
                        gdp_layer += 1;
                    }
                    DeviceMixer::Attention { norms, conn, .. } => {
                        let read = p.push(&conn.read);
                        p.push(&conn.gain);
                        let write = p.push(&conn.keep);
                        p.push(&conn.write);
                        let nb = p.push(norms);
                        steps.push(Step::Attn {
                            index: attn_index,
                            block: bi,
                            read,
                            write,
                            norms: nb,
                        });
                        attn_index += 1;
                    }
                }
                captures.push(block.mixer_position);
                match &block.ffn {
                    Some((q, DeviceFfn::Dense { params: fp, .. })) => {
                        let read = p.push(&fp.read_factors);
                        p.push(&fp.norm_gain);
                        let write = p.push(&fp.keep);
                        p.push(&fp.write);
                        steps.push(Step::Dense {
                            block: bi,
                            read,
                            write,
                        });
                        captures.push(*q);
                    }
                    Some((q, DeviceFfn::Moe { .. })) => {
                        steps.push(Step::MoePost {
                            moe: moe.len() - 1,
                            block: bi,
                        });
                        captures.push(*q);
                    }
                    None => {}
                }
            }
            let fr = p.push(&model.readout.0);
            p.push(&model.readout.1);
            steps.push(Step::Final { read: fr });
            let params = p.create(gpu)?.buffer;
            made.push(params);
            let capture = if opts.capture_streams {
                let words = u64::from(regions.streams.1) * r * captures.len() as u64;
                Some(make(gpu, &mut made, words.max(4) * 4)?)
            } else {
                None
            };
            Ok(Prefill {
                opts: opts.clone(),
                regions,
                aw,
                route,
                work,
                awb,
                mirror,
                scores,
                eh,
                ez,
                routeb,
                stats,
                capture,
                params,
                tokens_base,
                snap_base,
                steps,
                moe,
                captures,
                d,
            })
        })();
        if result.is_err() {
            for b in made {
                gpu.destroy_buffer(b);
            }
        }
        result
    }

    /// The options.
    pub fn options(&self) -> &PrefillOptions {
        &self.opts
    }

    /// The work regions.
    pub fn regions(&self) -> &PfRegions {
        &self.regions
    }

    /// The work buffer.
    pub fn work(&self) -> BufferId {
        self.work
    }

    /// Pattern positions of the captured sublayers, in capture order.
    pub fn capture_positions(&self) -> &[usize] {
        &self.captures
    }

    /// Releases every buffer.
    pub fn free(self, gpu: &mut Gpu) {
        for b in [
            self.work,
            self.awb,
            self.mirror,
            self.scores,
            self.eh,
            self.ez,
            self.routeb,
            self.stats,
            self.params,
        ]
        .into_iter()
        .chain(self.capture)
        {
            gpu.destroy_buffer(b);
        }
    }

    /// Final hidden states of rows `0..rows` of the last chunk (`d` each).
    pub fn hidden(&self, gpu: &Gpu, rows: u32) -> Result<Vec<f32>> {
        gpu.read_f32(
            self.work,
            u64::from(self.regions.hidden_out),
            (rows * self.d) as usize,
        )
    }

    /// Residual streams after the sublayer at capture index `i` for `rows`
    /// rows (needs [`PrefillOptions::capture_streams`]).
    pub fn captured_streams(&self, gpu: &Gpu, i: usize, rows: u32) -> Result<Vec<f32>> {
        let cap = self
            .capture
            .ok_or_else(|| region_err("streams were not captured"))?;
        let stride = u64::from(self.regions.streams.1);
        let base = stride * u64::from(self.opts.max_rows) * i as u64;
        gpu.read_f32(cap, base, (stride * u64::from(rows)) as usize)
    }
}

/// A piece of one of the prefill kernels (they honour the unit offset), so
/// the planner may cut it along its units.
fn units_piece(stage: Stage, live: Live) -> Piece {
    Piece {
        cut: Cut::Units,
        ..Piece::plain(stage, live)
    }
}

/// References the stage builders need.
struct Cx<'a> {
    model: &'a DeviceModel,
    arena: &'a Arena,
    rows: u32,
    base: u64,
}

impl Prefill {
    /// The tiling of the grouped down-projection: the configured one, or
    /// the nearest one the shape admits (outputs per workgroup dividing the
    /// latent width, 32 to 256 threads).
    fn down_key(&self, es: moe_twin::expert::ExpertShape) -> Result<PfDownKey> {
        let o = &self.opts;
        let tn = o.expert.tn;
        for tm in [o.down_tm, 256, 128, 64, 32, 16, 8] {
            if tm == 0 || !tm.is_multiple_of(8) || !es.latent.is_multiple_of(tm) {
                continue;
            }
            for tqt in [o.down_tqt, 4, 2, 1] {
                for tnt in [o.down_tnt, 4, 2, 1] {
                    if tqt == 0
                        || tnt == 0
                        || !(tm / 4).is_multiple_of(tqt)
                        || !tn.is_multiple_of(tnt)
                    {
                        continue;
                    }
                    let k = PfDownKey {
                        shape: es,
                        tm,
                        tn,
                        tqt,
                        tnt,
                        strict: o.strict,
                    };
                    let t = k.threads();
                    if (32..=256).contains(&t) && t.is_power_of_two() && tqt * tnt <= 32 {
                        return Ok(k);
                    }
                }
            }
        }
        Err(region_err(
            "no tiling of the expert down-projection fits the shape",
        ))
    }

    fn budget(&self, gpu: &Gpu) -> f64 {
        self.opts.budget_s.unwrap_or(gpu.config().budget_s) * self.opts.fill.clamp(0.05, 1.0)
    }

    /// Corrects the assumed rates from what a chunk measured: if the
    /// submissions took longer than estimated, every rate is lowered by
    /// that factor (never raised above the configured values by more than
    /// a factor of two per call). Returns the factor applied.
    pub fn calibrate(&mut self, report: &ChunkReport) -> f64 {
        let est: f64 = report.estimates.iter().sum();
        let got: f64 = report.run.seconds.iter().sum();
        if est <= 0.0 || got <= 0.0 || report.estimates.len() != report.run.seconds.len() {
            return 1.0;
        }
        // The worst submission decides, so that the longest one fits.
        let worst = report
            .estimates
            .iter()
            .zip(&report.run.seconds)
            .map(|(e, g)| g / e.max(1e-9))
            .fold(0.0, f64::max);
        let f = worst.clamp(0.5, 100.0);
        let c = &mut self.opts.cost;
        c.flops_per_s /= f;
        c.bytes_per_s /= f;
        c.gdp_row_s *= f;
        f
    }

    #[allow(clippy::too_many_arguments)]
    fn read_piece(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        d: u32,
        streams: u32,
        eps: f32,
        src: (u32, u32),
        out: (u32, u32),
        params_base: u32,
        label: &str,
    ) -> Result<Piece> {
        let key = TrunkKey::Read {
            d,
            streams,
            eps_bits: eps.to_bits(),
        };
        let pipe = crate::trunk::pipeline(gpu, kernels, &key)?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = src.0;
        pc[2] = src.1;
        pc[3] = out.0;
        pc[4] = out.1;
        pc[5] = params_base;
        let stage = work(
            label.to_string(),
            pipe,
            [self.params, self.work, self.work, self.params, self.params],
            pc,
            1,
            self.opts.max_rows,
            self.opts.cost.bytes(f64::from(streams * d + 2 * d) * 4.0),
            true,
        );
        Ok(Piece::plain(stage, Live::Rows))
    }

    #[allow(clippy::too_many_arguments)]
    fn prod(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cx: &Cx<'_>,
        label: String,
        matrix: MatrixRef,
        epilogue: PfEpilogue,
        x: (BufferId, u32, u32),
        y: (BufferId, u32, u32),
        epi_pc: [u32; 5],
    ) -> Result<Vec<Piece>> {
        prod_pieces(
            gpu,
            kernels,
            cx.arena,
            &self.opts.cost,
            &ProdSpec {
                label,
                matrix,
                tiling: self.opts.dense,
                strict: self.opts.strict,
                epilogue,
                x: x.0,
                x_base: x.1,
                x_stride: x.2,
                y: y.0,
                y_base: y.1,
                y_stride: y.2,
                epi_pc,
                params: self.params,
                max_rows: self.opts.max_rows,
            },
        )
    }

    fn capture_piece(&self, index: usize, rows: u32) -> Option<Piece> {
        let cap = self.capture?;
        let stride = u64::from(self.regions.streams.1);
        Some(Piece::plain(
            Stage::Copy {
                src: self.work,
                src_offset: u64::from(self.regions.streams.0) * 4,
                dst: cap,
                dst_offset: stride * u64::from(self.opts.max_rows) * index as u64 * 4,
                bytes: stride * u64::from(rows) * 4,
            },
            Live::Fixed(0),
        ))
    }

    /// Runs one chunk: `tokens` at positions `base..base + tokens.len()` of
    /// the conversation. `hook` runs between two submissions.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        state: &mut ChunkState<'_>,
        base: u64,
        tokens: &[u32],
        hook: &mut dyn FnMut(&mut Gpu, &Interruption) -> Result<()>,
    ) -> Result<ChunkReport> {
        let t0 = std::time::Instant::now();
        let rows = tokens.len() as u32;
        let o = &self.opts;
        if rows == 0 || rows > o.max_rows || base + u64::from(rows) > u64::from(o.max_context) {
            return Err(region_err(&format!(
                "{rows} rows at position {base}: at most {} rows and a context of {}",
                o.max_rows, o.max_context
            )));
        }
        let attn_layers = self
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Attn { .. }))
            .count();
        let gdp_layers = self
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Gdp { .. }))
            .count() as u32;
        if state.stores.len() != attn_layers
            || (gdp_layers > 0
                && (state.pool.shape() != &model.gdp || state.pool.layers() < gdp_layers))
            || state.snapshots.len() > MAX_SNAPSHOTS as usize
        {
            return Err(region_err(
                "state: stores, pool or snapshots do not match the model",
            ));
        }
        for st in state.stores.iter() {
            if st.len(state.conversation) != Some(base) {
                return Err(region_err(&format!(
                    "a store of conversation {} does not hold {base} tokens",
                    state.conversation
                )));
            }
        }
        if state
            .snapshots
            .iter()
            .any(|(n, slot)| *n >= rows || *slot >= state.pool.slots())
        {
            return Err(region_err("snapshot row or slot out of range"));
        }
        gpu.write_u32(self.params, u64::from(self.tokens_base), tokens)?;
        let mut table = vec![state.snapshots.len() as u32];
        for (n, slot) in state.snapshots {
            table.push(*n);
            table.push(state.pool.slot_base(*slot));
        }
        gpu.write_u32(self.params, u64::from(self.snap_base), &table)?;
        // Room in the stores; the old context for the mirror.
        let mut old_runs = Vec::new();
        let mut new_runs = Vec::new();
        for st in state.stores.iter_mut() {
            old_runs.push(st.page_runs(state.conversation, 0, base)?);
        }
        let mut appended = 0usize;
        let mut fail: Option<Error> = None;
        for st in state.stores.iter_mut() {
            match st.append_rows(gpu, state.conversation, u64::from(rows)) {
                Ok(r) => {
                    new_runs.push(r);
                    appended += 1;
                }
                Err(e) => {
                    fail = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = fail {
            for st in state.stores.iter_mut().take(appended) {
                let _ = st.truncate(state.conversation, base);
            }
            return Err(e);
        }
        let cx = Cx {
            model,
            arena: &model.arena,
            rows,
            base,
        };
        let result = (|| -> Result<ChunkReport> {
            let groups = self.groups(gpu, kernels, &cx, state, &old_runs, &new_runs)?;
            let mut report = ChunkReport {
                rows,
                base,
                ..ChunkReport::default()
            };
            for g in &groups {
                for p in &g.pieces {
                    report.trunk_bytes += p.weight_bytes;
                    report.dense_macs += p.macs_per_row * u64::from(rows);
                }
            }
            let budget = self.budget(gpu);
            let planned = plan(&groups, rows, budget, o.cost.seconds_per_dispatch)?;
            report.longest_estimate_s = planned.iter().map(|p| p.est_s).fold(0.0, f64::max);
            report.estimates = planned.iter().map(|p| p.est_s).collect();
            report.labels = planned
                .iter()
                .map(|p| {
                    let n = p
                        .stages
                        .iter()
                        .filter(|s| matches!(s, Stage::Work(_) | Stage::Indirect { .. }))
                        .count();
                    (p.label.clone(), n)
                })
                .collect();
            let rec = Recorded::record(gpu, planned, o.cost.seconds_per_dispatch)?;
            report.prepare_s = t0.elapsed().as_secs_f64();
            let run = rec.run(gpu, rows, hook);
            rec.free(gpu);
            report.run = run?;
            // Counters of the expert products, per MoE sublayer.
            let es = model.moe.experts_shape();
            if !self.moe.is_empty() {
                let st = gpu.read_u32(self.stats, 0, self.moe.len() * 4)?;
                for q in st.chunks(4) {
                    report.experts_used.push(q[0]);
                    report.expert_bytes += u64::from(q[0]) * u64::from(es.record_words()) * 4;
                    report.expert_tiles += u64::from(q[1]);
                    report.expert_pairs += u64::from(q[2]);
                    report.expert_padded += u64::from(q[3]);
                }
                report.expert_macs =
                    report.expert_pairs * 2 * u64::from(es.hidden) * u64::from(es.latent);
            }
            let topk = u64::from(model.desc.attn.topk as u32);
            for n in 0..u64::from(rows) {
                let ctx = base + n + 1;
                if ctx > topk {
                    report.selecting_rows += attn_layers as u64;
                    report.keys_scored += ctx * attn_layers as u64;
                }
            }
            Ok(report)
        })();
        if result.is_err() {
            for st in state.stores.iter_mut() {
                let _ = st.truncate(state.conversation, base);
            }
        }
        result
    }

    /// Runs a whole prompt in chunks of at most `chunk_rows` rows, starting
    /// at position `base`. Snapshots are given by absolute position (the
    /// state after the token at that position).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        pool: &GdpStatePool,
        src_slot: u32,
        dst_slot: u32,
        snapshots: &[(u64, u32)],
        stores: &mut [KvStore],
        conversation: u64,
        base: u64,
        tokens: &[u32],
        chunk_rows: u32,
        hook: &mut dyn FnMut(&mut Gpu, &Interruption) -> Result<()>,
    ) -> Result<Vec<ChunkReport>> {
        let step = chunk_rows.clamp(1, self.opts.max_rows) as usize;
        let mut out = Vec::new();
        let mut src = src_slot;
        for (i, chunk) in tokens.chunks(step).enumerate() {
            let first = base + (i * step) as u64;
            let snaps: Vec<(u32, u32)> = snapshots
                .iter()
                .filter(|(pos, _)| *pos >= first && *pos < first + chunk.len() as u64)
                .map(|(pos, slot)| ((*pos - first) as u32, *slot))
                .collect();
            let mut st = ChunkState {
                pool,
                src_slot: src,
                dst_slot,
                snapshots: &snaps,
                stores,
                conversation,
            };
            out.push(self.run_chunk(gpu, kernels, model, &mut st, first, chunk, hook)?);
            src = dst_slot;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_lines)]
    fn groups(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cx: &Cx<'_>,
        state: &ChunkState<'_>,
        old_runs: &[Vec<PageRun>],
        new_runs: &[Vec<PageRun>],
    ) -> Result<Vec<Group>> {
        let model = cx.model;
        let desc = &model.desc;
        let d = desc.dim as u32;
        let ns = desc.streams as u32;
        let eps = desc.norm_eps;
        let r = self.regions;
        let o = &self.opts;
        let rows = cx.rows;
        let work_ = self.work;
        let mut groups = Vec::new();
        let mut cap_index = 0usize;
        let a = attn_shape(desc, &desc.attn);
        let akey = |kernel| PfAttnKey {
            kernel,
            shape: a,
            context: o.max_context,
            strict: o.strict,
        };
        let kv_off = o.max_context * a.idx_dim;
        for step in &self.steps {
            let mut pieces: Vec<Piece> = Vec::new();
            let label;
            match step {
                Step::Embed => {
                    label = "embedding".to_string();
                    let p = cx.arena.plan().placement(model.embedding.placement)?;
                    let [seg] = p.segments.as_slice() else {
                        return Err(region_err(
                            "the embedding table must lie in one arena buffer",
                        ));
                    };
                    let pipe =
                        crate::trunk::pipeline(gpu, kernels, &TrunkKey::Embed { d, streams: ns })?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.streams.0;
                    pc[2] = r.streams.1;
                    pc[3] = self.tokens_base;
                    pc[4] = (seg.offset / 4) as u32;
                    pc[5] = d / 2;
                    pieces.push(Piece::plain(
                        work(
                            label.clone(),
                            pipe,
                            [
                                cx.arena.buffer(seg.chunk),
                                work_,
                                work_,
                                self.params,
                                self.params,
                            ],
                            pc,
                            1,
                            o.max_rows,
                            o.cost.bytes(f64::from(d * (2 + 4 * ns))),
                            true,
                        ),
                        Live::Rows,
                    ));
                }
                Step::MoePre { moe, block } => {
                    let Some((q, DeviceFfn::Moe { mats, .. })) = &model.blocks[*block].ffn else {
                        return Err(region_err("block without MoE"));
                    };
                    label = format!("layers.{q} router");
                    let mb = self.moe[*moe];
                    let ms = &model.moe;
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        r.z,
                        mb.shortcut,
                        &format!("{label} shortcut read"),
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} gate"),
                        mats.gate,
                        PfEpilogue::Store,
                        (work_, r.z.0, r.z.1),
                        (work_, r.rl.0, r.rl.1),
                        [0; 5],
                    )?);
                    if let Some(down) = mats.down {
                        pieces.extend(self.prod(
                            gpu,
                            kernels,
                            cx,
                            format!("{label} down"),
                            down,
                            PfEpilogue::Store,
                            (work_, r.z.0, r.z.1),
                            (work_, r.rl.0 + ms.experts, r.rl.1),
                            [0; 5],
                        )?);
                    }
                    let rt = self.route;
                    pieces.push(Piece::plain(
                        Stage::Fill {
                            buffer: self.routeb,
                            offset: u64::from(rt.counts()) * 4,
                            bytes: u64::from(ms.experts.next_multiple_of(4)) * 4,
                            value: 0,
                        },
                        Live::Fixed(0),
                    ));
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::Router {
                            experts: ms.experts,
                            top_k: ms.top_k,
                            counts_at: rt.counts(),
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.rl.0;
                    pc[2] = r.rl.1;
                    pc[3] = mb.bias;
                    pc[4] = 0;
                    pc[5] = o.max_rows;
                    pc[7] = ms.routed_scale.to_bits();
                    pieces.push(units_piece(
                        work(
                            format!("{label} route"),
                            pipe,
                            [work_, self.routeb, self.params, self.params, self.params],
                            pc,
                            1,
                            o.max_rows,
                            o.cost.bytes(f64::from(ms.experts) * 16.0),
                            true,
                        ),
                        Live::Rows,
                    ));
                    let up_x = ms.hidden.div_ceil(o.expert.tm);
                    let down_x = ms.latent.div_ceil(self.down_key(ms.experts_shape())?.tm);
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::RouteScan {
                            experts: ms.experts,
                            tile_rows: o.expert.tn,
                            up_x,
                            down_x,
                            parts: rt.parts,
                            part_tiles: rt.part_tiles(),
                            counts_at: rt.counts(),
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[4] = 0;
                    pc[5] = o.max_rows;
                    pc[6] = rt.mix_words();
                    pc[7] = ms.top_k;
                    pieces.push(Piece::plain(
                        work(
                            format!("{label} scan"),
                            pipe,
                            [self.routeb; 5],
                            pc,
                            1,
                            1,
                            1e-5,
                            true,
                        ),
                        Live::Fixed(1),
                    ));
                    pieces.push(Piece::plain(
                        Stage::Copy {
                            src: self.routeb,
                            src_offset: u64::from(rt.stats()) * 4,
                            dst: self.stats,
                            dst_offset: *moe as u64 * 16,
                            bytes: 16,
                        },
                        Live::Fixed(0),
                    ));
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::RoutePlace {
                            experts: ms.experts,
                            top_k: ms.top_k,
                            counts_at: rt.counts(),
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[4] = 0;
                    pc[5] = o.max_rows;
                    pieces.push(units_piece(
                        work(
                            format!("{label} place"),
                            pipe,
                            [self.routeb; 5],
                            pc,
                            1,
                            ms.experts,
                            o.cost
                                .bytes(f64::from(o.max_rows) * f64::from(ms.top_k) * 4.0),
                            true,
                        ),
                        Live::Fixed(ms.experts),
                    ));
                }
                Step::Gdp {
                    layer,
                    block,
                    read,
                    taps,
                    state: sbase,
                    write,
                } => {
                    let DeviceMixer::Gdp { proj, wo, .. } = &model.blocks[*block].mixer else {
                        return Err(region_err("block without GDP mixer"));
                    };
                    let pos = model.blocks[*block].mixer_position;
                    label = format!("layers.{pos}");
                    let g = model.gdp;
                    let pool = state.pool;
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        r.read,
                        *read,
                        &format!("{label} read"),
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} projections"),
                        *proj,
                        PfEpilogue::Store,
                        (work_, r.read.0, r.read.1),
                        (work_, r.proj.0, r.proj.1),
                        [0; 5],
                    )?);
                    let ch = g.channels();
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::Conv {
                            channels: ch,
                            taps: g.taps,
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.proj.0;
                    pc[2] = r.proj.1;
                    pc[3] = *taps;
                    pc[4] = pool.slot_base(state.src_slot);
                    pc[5] = pool.slot_base(state.dst_slot);
                    pc[6] = self.snap_base;
                    pc[7] = pool.window_offset(*layer);
                    pc[10] = 0;
                    pc[11] = rows;
                    let units = ch.div_ceil(64);
                    pieces.push(Piece {
                        stage: work(
                            format!("{label} convolution"),
                            pipe,
                            [pool.buffer, work_, work_, self.params, self.params],
                            pc,
                            1,
                            units,
                            0.0,
                            true,
                        ),
                        cut: Cut::Rows,
                        live: Live::Fixed(units),
                        row_seconds: o.cost.bytes(f64::from(ch) * 8.0) + 2e-7,
                        weight_bytes: 0,
                        macs_per_row: 0,
                    });
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::GdpState {
                            heads: g.heads,
                            key_dim: g.key_dim,
                            value_dim: g.value_dim,
                            steps: g.steps,
                            eps_bits: eps.to_bits(),
                            zreg: o.gdp_registers,
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.proj.0;
                    pc[2] = r.proj.1;
                    pc[3] = *sbase;
                    pc[4] = pool.slot_base(state.src_slot);
                    pc[5] = pool.z_offset(*layer);
                    pc[6] = r.gated.0;
                    pc[7] = r.gated.1;
                    pc[8] = pool.slot_base(state.dst_slot);
                    pc[9] = self.snap_base;
                    pc[10] = 0;
                    pc[11] = rows;
                    pieces.push(Piece {
                        stage: work(
                            format!("{label} state"),
                            pipe,
                            [pool.buffer, work_, work_, self.params, self.params],
                            pc,
                            1,
                            g.heads,
                            0.0,
                            true,
                        ),
                        cut: Cut::Rows,
                        live: Live::Fixed(g.heads),
                        row_seconds: o.cost.gdp_row_s,
                        weight_bytes: 0,
                        macs_per_row: 0,
                    });
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} output"),
                        *wo,
                        PfEpilogue::Write {
                            streams: ns,
                            d,
                            store_update: true,
                        },
                        (work_, r.gated.0, r.gated.1),
                        (work_, r.update.0, r.update.1),
                        [*write, r.streams.0, r.streams.1, 0, 0],
                    )?);
                    pieces.extend(self.capture_piece(cap_index, rows));
                    cap_index += 1;
                }
                Step::Attn {
                    index,
                    block,
                    read,
                    write,
                    norms,
                } => {
                    let DeviceMixer::Attention { at, .. } = &model.blocks[*block].mixer else {
                        return Err(region_err("block without attention"));
                    };
                    let pos = model.blocks[*block].mixer_position;
                    label = format!("layers.{pos}");
                    let ash = a;
                    let (di, kvw) = (ash.idx_dim, 2 * ash.head_dim);
                    for run in &old_runs[*index] {
                        pieces.push(Piece::plain(
                            Stage::Copy {
                                src: run.idx.0,
                                src_offset: run.idx.1 * 4,
                                dst: self.mirror,
                                dst_offset: run.first * u64::from(di) * 4,
                                bytes: run.count * u64::from(di) * 4,
                            },
                            Live::Fixed(0),
                        ));
                        pieces.push(Piece::plain(
                            Stage::Copy {
                                src: run.kv.0,
                                src_offset: run.kv.1 * 4,
                                dst: self.mirror,
                                dst_offset: (u64::from(kv_off) + run.first * u64::from(kvw)) * 4,
                                bytes: run.count * u64::from(kvw) * 4,
                            },
                            Live::Fixed(0),
                        ));
                    }
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        r.read,
                        *read,
                        &format!("{label} read"),
                    )?);
                    let topk = u64::from(ash.topk);
                    let selecting = cx.base + u64::from(rows) > topk;
                    let aw = self.aw;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.read.0;
                    pc[2] = r.read.1;
                    pc[3] = aw.qkv;
                    pc[4] = aw.qi;
                    pc[5] = cx.base as u32;
                    pc[6] = kv_off;
                    pc[7] = aw.om;
                    pc[8] = *norms;
                    pc[10] = aw.sel;
                    pc[11] = aw.part;
                    pc[12] = aw.mixed;
                    pc[13] = aw.ikw;
                    pc[14] = aw.xq;
                    let bufs = [work_, self.awb, self.mirror, self.params, self.scores];
                    let mref = |m: crate::attn::MatRef| MatrixRef {
                        placement: m.placement,
                        format: m.format,
                        rows: m.rows,
                        cols: m.cols,
                        plan: RowPlan::WIDE,
                    };
                    if selecting {
                        let pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Prep))?;
                        pieces.push(units_piece(
                            work(
                                format!("{label} indexer norm"),
                                pipe,
                                bufs,
                                pc,
                                1,
                                o.max_rows,
                                o.cost.bytes(f64::from(d) * 8.0),
                                true,
                            ),
                            Live::Rows,
                        ));
                    }
                    let k0 = akey(PfAttnKernel::Chunk);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} qkv"),
                        mref(at.qkv),
                        PfEpilogue::Store,
                        (work_, r.read.0, r.read.1),
                        (self.awb, aw.qkv, k0.qkv_stride()),
                        [0; 5],
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} indexer keys"),
                        mref(at.idx_kw),
                        PfEpilogue::Store,
                        (work_, r.read.0, r.read.1),
                        (self.awb, aw.ikw, k0.ikw_stride()),
                        [0; 5],
                    )?);
                    if selecting {
                        pieces.extend(self.prod(
                            gpu,
                            kernels,
                            cx,
                            format!("{label} indexer queries"),
                            mref(at.idx_q),
                            PfEpilogue::Store,
                            (self.awb, aw.xq, d),
                            (self.awb, aw.qi, ash.idx_heads * ash.idx_dim),
                            [0; 5],
                        )?);
                    }
                    let pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Post))?;
                    pieces.push(units_piece(
                        work(
                            format!("{label} keys"),
                            pipe,
                            bufs,
                            pc,
                            1,
                            o.max_rows,
                            o.cost.bytes(f64::from(kvw + di) * 8.0),
                            true,
                        ),
                        Live::Rows,
                    ));
                    let qb = o.query_batch.min(o.max_rows);
                    let score_pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Score))?;
                    let select_pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Select))?;
                    let chunk_pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Chunk))?;
                    let sum_pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Sum))?;
                    let mut q0 = 0u32;
                    while q0 < rows {
                        let nq = qb.min(rows - q0);
                        let end_ctx = cx.base + u64::from(q0 + nq);
                        let mut bpc = pc;
                        bpc[9] = q0;
                        if end_ctx > topk {
                            let x = end_ctx.div_ceil(64) as u32;
                            let keys = end_ctx as f64 * f64::from(nq);
                            pieces.push(units_piece(
                                work(
                                    format!("{label} scores {q0}"),
                                    score_pipe,
                                    bufs,
                                    bpc,
                                    x,
                                    nq,
                                    o.cost.flops(
                                        2.0 * keys / f64::from(nq) * f64::from(ash.idx_heads * di),
                                    ) + o.cost.bytes(keys / f64::from(nq) * f64::from(di) * 4.0),
                                    true,
                                ),
                                Live::Fixed(nq),
                            ));
                            pieces.push(units_piece(
                                work(
                                    format!("{label} select {q0}"),
                                    select_pipe,
                                    bufs,
                                    bpc,
                                    1,
                                    nq,
                                    o.cost.bytes(end_ctx as f64 * 24.0),
                                    true,
                                ),
                                Live::Fixed(nq),
                            ));
                        }
                        let j = end_ctx.min(topk) as f64;
                        pieces.push(units_piece(
                            work(
                                format!("{label} attention {q0}"),
                                chunk_pipe,
                                bufs,
                                bpc,
                                k0.chunks(),
                                nq,
                                o.cost.flops(4.0 * j * f64::from(ash.heads * ash.head_dim))
                                    + o.cost.bytes(j * f64::from(kvw) * 4.0),
                                true,
                            ),
                            Live::Fixed(nq),
                        ));
                        pieces.push(units_piece(
                            work(
                                format!("{label} combine {q0}"),
                                sum_pipe,
                                bufs,
                                bpc,
                                (ash.heads * ash.head_dim / 4).div_ceil(64),
                                nq,
                                o.cost.bytes(f64::from(k0.chunks() * k0.part_words()) * 4.0),
                                true,
                            ),
                            Live::Fixed(nq),
                        ));
                        q0 += nq;
                    }
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} output"),
                        mref(at.wo),
                        PfEpilogue::Write {
                            streams: ns,
                            d,
                            store_update: true,
                        },
                        (self.awb, aw.mixed, ash.heads * ash.head_dim),
                        (work_, r.update.0, r.update.1),
                        [*write, r.streams.0, r.streams.1, 0, 0],
                    )?);
                    for run in &new_runs[*index] {
                        pieces.push(Piece::plain(
                            Stage::Copy {
                                src: self.mirror,
                                src_offset: run.first * u64::from(di) * 4,
                                dst: run.idx.0,
                                dst_offset: run.idx.1 * 4,
                                bytes: run.count * u64::from(di) * 4,
                            },
                            Live::Fixed(0),
                        ));
                        pieces.push(Piece::plain(
                            Stage::Copy {
                                src: self.mirror,
                                src_offset: (u64::from(kv_off) + run.first * u64::from(kvw)) * 4,
                                dst: run.kv.0,
                                dst_offset: run.kv.1 * 4,
                                bytes: run.count * u64::from(kvw) * 4,
                            },
                            Live::Fixed(0),
                        ));
                    }
                    pieces.extend(self.capture_piece(cap_index, rows));
                    cap_index += 1;
                }
                Step::Dense { block, read, write } => {
                    let Some((q, DeviceFfn::Dense { w1, w2, .. })) = &model.blocks[*block].ffn
                    else {
                        return Err(region_err("block without dense feed-forward"));
                    };
                    label = format!("layers.{q}");
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        r.read,
                        *read,
                        &format!("{label} read"),
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} w1"),
                        *w1,
                        PfEpilogue::Act {
                            clamp_bits: desc.act_clamp.to_bits(),
                        },
                        (work_, r.read.0, r.read.1),
                        (work_, r.hidden.0, r.hidden.1),
                        [0; 5],
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} w2"),
                        *w2,
                        PfEpilogue::Write {
                            streams: ns,
                            d,
                            store_update: true,
                        },
                        (work_, r.hidden.0, r.hidden.1),
                        (work_, r.update.0, r.update.1),
                        [*write, r.streams.0, r.streams.1, 0, 0],
                    )?);
                    pieces.extend(self.capture_piece(cap_index, rows));
                    cap_index += 1;
                }
                Step::MoePost { moe, block } => {
                    let Some((q, DeviceFfn::Moe { mats, .. })) = &model.blocks[*block].ffn else {
                        return Err(region_err("block without MoE"));
                    };
                    label = format!("layers.{q}");
                    let mb = self.moe[*moe];
                    let ms = &model.moe;
                    let es = ms.experts_shape();
                    let rt = self.route;
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        r.read,
                        mb.read,
                        &format!("{label} read"),
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} shared w1"),
                        mats.shared_w1,
                        PfEpilogue::Act {
                            clamp_bits: ms.clamp.to_bits(),
                        },
                        (work_, r.read.0, r.read.1),
                        (work_, r.hidden.0, r.hidden.1),
                        [0; 5],
                    )?);
                    let p = cx.arena.plan().placement(mats.experts)?;
                    let [seg] = p.segments.as_slice() else {
                        return Err(region_err(
                            "the experts of a sublayer must lie in one arena buffer",
                        ));
                    };
                    let chunk = cx.arena.buffer(seg.chunk);
                    let ep = ExpertPlan::DEFAULT;
                    let up = pipeline(
                        gpu,
                        kernels,
                        &PfKey::Prod(PfProdKey {
                            format: crate::kernelgen::WeightFormat::MXFP4,
                            cols: es.latent,
                            lpr: ep.up_local_size / ep.up_group_rows,
                            tiling: o.expert,
                            strict: o.strict,
                            epilogue: PfEpilogue::Act {
                                clamp_bits: ms.clamp.to_bits(),
                            },
                            source: RowSource::Expert { rows: es.hidden },
                        }),
                    )?;
                    let part_tiles = rt.part_tiles();
                    let tile_flops =
                        2.0 * f64::from(o.expert.tn) * f64::from(es.hidden) * f64::from(es.latent);
                    let up_bytes = f64::from(es.w2_code_offset()) * 4.0;
                    let spu =
                        o.cost.flops(tile_flops) + o.cost.bytes(up_bytes) / f64::from(o.expert.tn);
                    let dk = self.down_key(es)?;
                    let down = pipeline(gpu, kernels, &PfKey::Down(dk))?;
                    let mut ups = Vec::new();
                    let mut downs = Vec::new();
                    for k in 0..rt.parts {
                        let mut pc = [0u32; PC_WORDS];
                        pc[2] = (seg.offset / 4) as u32;
                        pc[3] = es.record_words();
                        pc[4] = r.rl.0 + ms.experts;
                        pc[5] = r.rl.1;
                        pc[6] = 0;
                        pc[9] = rt.tiles();
                        pc[10] = rt.pairs();
                        pc[PC_UNIT_OFFSET] = k * part_tiles;
                        ups.push(Piece::plain(
                            Stage::Indirect {
                                work: Work {
                                    label: format!("{label} experts up part {k}"),
                                    pipeline: up,
                                    buffers: [chunk, work_, self.eh, self.params, self.routeb],
                                    pc,
                                    x_groups: es.hidden.div_ceil(o.expert.tm),
                                    max_units: part_tiles,
                                    seconds_per_unit: spu,
                                    weight_bytes_per_unit: 0,
                                    barrier_before: k == 0,
                                    count_source: 0,
                                },
                                args: self.routeb,
                                args_offset: u64::from(rt.args(k)) * 4,
                            },
                            Live::Fixed(part_tiles),
                        ));
                        let mut pc = [0u32; PC_WORDS];
                        pc[2] = (seg.offset / 4) as u32;
                        pc[3] = es.record_words();
                        pc[4] = 0;
                        pc[5] = 0;
                        pc[9] = rt.tiles();
                        pc[PC_UNIT_OFFSET] = k * part_tiles;
                        downs.push(Piece::plain(
                            Stage::Indirect {
                                work: Work {
                                    label: format!("{label} experts down part {k}"),
                                    pipeline: down,
                                    buffers: [chunk, self.eh, self.ez, self.params, self.routeb],
                                    pc,
                                    x_groups: es.latent.div_ceil(dk.tm),
                                    max_units: part_tiles,
                                    seconds_per_unit: spu,
                                    weight_bytes_per_unit: 0,
                                    barrier_before: k == 0,
                                    count_source: 0,
                                },
                                args: self.routeb,
                                args_offset: u64::from(rt.args(k) + 4) * 4,
                            },
                            Live::Fixed(part_tiles),
                        ));
                    }
                    pieces.extend(ups);
                    pieces.extend(downs);
                    let mix = kernels.pipeline(
                        gpu,
                        &KernelKey::ExpertMix {
                            shape: es,
                            local_size: 64,
                            strict: o.strict,
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = rt.mix();
                    pc[2] = 0;
                    pc[3] = r.latent;
                    pieces.push(Piece::plain(
                        work(
                            format!("{label} experts mix"),
                            mix,
                            [self.routeb, self.ez, work_, work_, work_],
                            pc,
                            es.latent.div_ceil(64),
                            o.max_rows,
                            o.cost.bytes(f64::from(es.latent * es.top_k) * 4.0),
                            true,
                        ),
                        Live::Rows,
                    ));
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        ms.latent,
                        1,
                        ms.eps,
                        (r.latent, ms.latent),
                        r.latent_normed,
                        mb.latent,
                        &format!("{label} latent norm"),
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} shared w2"),
                        mats.shared_w2,
                        PfEpilogue::Store,
                        (work_, r.hidden.0, r.hidden.1),
                        (work_, r.shared.0, r.shared.1),
                        [0; 5],
                    )?);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} up"),
                        mats.up,
                        PfEpilogue::WriteAdd {
                            streams: ns,
                            d,
                            store_update: true,
                        },
                        (work_, r.latent_normed.0, r.latent_normed.1),
                        (work_, r.update.0, r.update.1),
                        [mb.write, r.streams.0, r.streams.1, r.shared.0, r.shared.1],
                    )?);
                    pieces.extend(self.capture_piece(cap_index, rows));
                    cap_index += 1;
                }
                Step::Final { read } => {
                    label = "final read".to_string();
                    pieces.push(self.read_piece(
                        gpu,
                        kernels,
                        d,
                        ns,
                        eps,
                        r.streams,
                        (r.hidden_out, d),
                        *read,
                        &label,
                    )?);
                }
            }
            groups.push(Group { label, pieces });
        }
        Ok(groups)
    }
}

fn build_attn(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: &PfAttnKey,
) -> Result<crate::device::PipelineId> {
    let glsl = key.glsl()?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    gpu.pipeline(&key.id(), &spirv)
}
