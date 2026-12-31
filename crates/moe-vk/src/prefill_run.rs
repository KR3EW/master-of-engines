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
use super::f16::attn::direct_kv;
use super::gdpseq::GdpKernel;
use super::kern::{
    PC_UNIT_OFFSET, PfDownKey, PfEpilogue, PfKey, PfProdKey, RouteLayout, RowSource, Tiling,
};
use super::ops::{Cut, Live, PfCost, Piece, ProdSpec, pipeline, prod_pieces, work};
use super::plan::{Group, Interruption, Recorded, RunStats, plan};
#[path = "prefill2_plan.rs"]
pub mod adapt;
#[path = "prefill2_kern.rs"]
pub mod kern2;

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
    /// Query rows per tile of the indexer scores (each key is read once per
    /// tile; `0`: once per row). Changes no bit.
    pub indexer_tile: u32,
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
    /// Compute the norms of the GDP state step for all rows before the
    /// sequential loop and the output norm after it (no barrier in the
    /// loop; same bits). Off by default: no gain measured on the Mac; the
    /// self test measures both on a device.
    pub gdp_split: bool,
    /// Kernel of the GDP state: the per-head reference (with
    /// `gdp_registers` and `gdp_split`) or a sequential plan with small
    /// workgroups (same bits; see [`super::gdpseq`]).
    pub gdp_kernel: GdpKernel,
    /// Kernel of the convolution over the rows: the row kernel or a
    /// row-parallel plan (same bits; see [`super::gdpconv`]).
    pub gdp_conv: super::gdpconv::ConvKernel,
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
    /// Rates from the device profile ([`adapt::device_cost`]) instead of
    /// `cost` when the device is known.
    pub cost_from_device: bool,
    /// Upper limit of submissions per chunk (`0`: none); the hard limit per
    /// submission still holds.
    pub max_submissions: u32,
    /// Re-plan the rest of a chunk from its first measured submissions.
    pub adapt: bool,
    /// One stage per submission, labelled with the stage (time per kind of
    /// work; slower, for measurements).
    pub profile: bool,
    /// Kernels of the grouped expert products ([`kern2::ExpertKernels`]);
    /// the searched ones set the expert tiling and the down-projection
    /// fields themselves. No choice changes a bit.
    pub expert_kernels: kern2::ExpertKernels,
    /// Columns per slice of the expert down-projection of the write kernels'
    /// generation (`G-slice-<n>`; `None`: the standard order). With the
    /// record layout of the model it selects the expert kernels of the
    /// prefill path, which then give the bits of that generation.
    pub expert_slice: Option<u32>,
    /// Rounding class of the dense and grouped expert products
    /// ([`super::f16::PrefillRounding`]); `Exact` by default.
    pub rounding: super::f16::PrefillRounding,
    /// With the class `DeviceF16`: copy the inputs and outputs of the
    /// products of the first chunk for the check against the bound
    /// ([`super::f16::check`]); `None`: no copies.
    pub audit: Option<super::f16::check::AuditPlan>,
    /// Attention over the selected records with its work groups started per
    /// tile of this many consecutive rows (the same bits); 0 or 1: row by
    /// row.
    pub attn_tile_rows: u32,
    /// Attention over the selected records for tiles of consecutive rows
    /// over the union of their selections ([`super::f16::attn`]); its two
    /// products are of the class `DeviceF16` whatever `rounding` says.
    /// `None`: row by row.
    pub attn_union: Option<super::f16::attn::UnionOptions>,
    /// With the class `DeviceF16`: the grouped expert down-projection only
    /// over the hidden columns that are not zero in a route tile
    /// ([`super::f16::sparse`]; the same exact values, checked against the
    /// bound over those columns).
    pub expert_listed: bool,
    /// Indexer scores through the matrix instructions as a sieve, with the exact lists
    /// ([`super::index_coop`]).
    pub index_coop: bool,
    /// Rows the last chunk of a prompt may have beyond the chunk size, so that a short rest
    /// is read with the chunk before it. Part of `max_rows`.
    pub tail_rows: u32,
    /// Positions from which `index_coop` keeps bits instead of scores. The lists are the same
    /// on both sides; tests move it.
    pub index_long_from: u32,
    /// With the class `DeviceF16`: route tiles of this many rows for the
    /// grouped expert kernels (32, 64, 96, 128; 0: chosen by chunk size).
    pub expert_tile_rows: u32,
    /// With the class `DeviceF16`: the grouped expert kernels leave out the
    /// token fragments (16 rows) of a route tile that hold no route row
    /// ([`super::f16::sparse::skip_empty_units`]); the same values.
    pub expert_units: bool,
    /// Format of the stores: the rows of a chunk are rounded before anything reads them, and
    /// records converted on the way from and to the pages.
    pub store: crate::kvstore::StorePrecision,
    /// Keep a bounded cache of identical full-chunk recordings.
    pub reuse_full: bool,
    pub pair: Option<super::f16::pair::Choice>,
    pub pdense: Option<&'static str>,
    pub pdense_pair: bool,
    /// Use backend-owned FP16 strips for all trunk matrices.
    pub pdense_resident: bool,
    pub pdense_next: bool,
    pub pdense_x: bool,
    /// Taller tiles for the resident dense products.
    pub pdense_wide: bool,
    /// With `pdense_wide`: leave out the empty rows of the last token tile
    /// ([`super::f16::wide::live_source`]).
    pub pdense_live: bool,
    /// With `pdense_wide`: products straight from resident weights in blocks of 16 x 16
    /// ([`super::f16::wide::choose`]).
    pub pdense_blocks: bool,
    /// Convolution and state of a GDP layer beside its input product, some rows behind
    /// ([`super::gdplag`]). With `pdense_wide` and `pgdp_fold`.
    pub gdp_beside: bool,
    /// The shared expert beside the routed ones, without a barrier between them
    /// ([`super::ops::beside`]).
    pub moe_beside: bool,
    /// The first product of the routed experts beside convolution and state of the GDP layer in
    /// front of them. With `pdense_wide`, `pgdp_fold` and a packed pair. In these layers
    /// `gdp_beside` does nothing: the state can fill one gap only.
    pub experts_beside: bool,
    /// Expert tiles of at most [`super::f16::small::ROWS`] rows with the arithmetic of the write
    /// path. Needs a packed pair with a direct read. Rounds those tiles differently.
    pub small_experts: bool,
    /// `small_experts` in chunks of at most this many rows only; longer ones have the experts the
    /// other switches ask for. 0: as `small_experts` says. Not with it or `compact_experts`.
    pub small_experts_rows: u32,
    pub pgdp8: bool,
    /// Convolution and preparation of the GDP projections in one pass
    /// ([`super::gdpseq::fold`]), then the state kernel with eight state
    /// rows per workgroup for every chunk size. No choice changes a bit.
    pub pgdp_fold: bool,
    pub pstream: bool,
    pub pmix: bool,
    pub ppair: bool,
    /// Keep only the final hidden row when a committed prompt needs no other outputs.
    pub last_only: bool,
    /// With `pair` = `H128v` and the record of the profile: whole workgroups, weights by a product
    /// of FP16 numbers, activations four at a time ([`super::f16::pair::shape::lean`]).
    pub expert_lean: bool,
    /// With `pair` = `H128v` and the record of the profile: spare values between the packed inner
    /// rows of the experts ([`super::f16::record::spaced`]).
    pub expert_space: bool,
    /// With `pair` = `H128v` and the record of the profile: the buffer between the two expert
    /// products holds their packed rows only ([`super::f16::record::InnerRows`]). Not with
    /// `small_experts` or `audit`.
    pub compact_experts: bool,
    /// With `pair` = `H128v` and the record of the profile: the packed activations of the first
    /// product in blocks of 16 x 16 ([`super::f16::pair::blocks`]).
    pub expert_blocks: bool,
    /// Rows of the staged matrix operands a multiple of 16 bytes apart ([`crate::even_rows`]).
    pub even_rows: bool,
    /// Store the input projections of the GDP layers and what is prepared from them as FP16
    /// ([`super::half`]). With `pdense_wide` and `pgdp_fold`. Rounds differently.
    pub half_gdp: bool,
    /// Store the residual streams and the outputs of the sublayers as FP16 ([`super::half`]).
    /// With `pdense_x`. Rounds differently.
    pub half_streams: bool,
    /// Store the outputs of the routed experts as FP16 until they are added ([`super::half`]).
    /// With `pair` = `H128v` and the record of the profile. Rounds differently.
    pub half_experts: bool,
    /// Pack the keys and values of earlier positions straight from their pages instead of copying
    /// them into the mirror first ([`super::f16::attn::direct_kv`]). With the union attention on
    /// packed records. Chunks it does not fit take the copies and say why. The same bits.
    pub direct_kv: bool,
}

impl Default for PrefillOptions {
    fn default() -> Self {
        PrefillOptions {
            max_rows: 2048,
            max_context: 8192,
            query_batch: 256,
            indexer_tile: 8,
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
            gdp_split: false,
            gdp_kernel: GdpKernel::Auto,
            gdp_conv: super::gdpconv::ConvKernel::Auto,
            cost: PfCost::default(),
            budget_s: None,
            fill: 0.5,
            capture_streams: false,
            cost_from_device: true,
            max_submissions: 64,
            adapt: true,
            profile: false,
            expert_kernels: kern2::ExpertKernels::Searched,
            rounding: super::f16::PrefillRounding::Exact,
            audit: None,
            attn_tile_rows: 0,
            attn_union: None,
            expert_listed: false,
            index_coop: false,
            tail_rows: 0,
            index_long_from: super::index_coop::LONG,
            expert_tile_rows: 0,
            expert_units: false,
            store: crate::kvstore::StorePrecision::F32,
            reuse_full: false,
            pair: None,
            pdense: None,
            pdense_pair: false,
            pdense_resident: false,
            pdense_next: false,
            pdense_x: false,
            pdense_wide: false,
            pdense_live: false,
            pdense_blocks: false,
            moe_beside: false,
            experts_beside: false,
            small_experts: false,
            small_experts_rows: 0,
            gdp_beside: false,
            pgdp8: false,
            pgdp_fold: false,
            pstream: false,
            pmix: false,
            ppair: false,
            last_only: false,
            expert_space: false,
            compact_experts: false,
            expert_lean: false,
            expert_blocks: false,
            even_rows: false,
            half_gdp: false,
            half_streams: false,
            half_experts: false,
            direct_kv: false,
            expert_slice: None,
        }
    }
}

impl PrefillOptions {
    /// The experts of a chunk of `rows` rows: with small tiles, and with spare values between the
    /// packed inner rows. The kernels of the small tiles know the usual rows only.
    fn expert_form(&self, rows: u32) -> (bool, bool) {
        let short = rows <= self.small_experts_rows;
        (self.small_experts || short, self.expert_space && !short)
    }

    /// Words of the buffer between the two expert products, without the error flag: for the
    /// memory plan and for the allocation.
    pub(crate) fn inner_words(&self, pairs: u64, hidden: u64) -> u64 {
        if self.compact_experts {
            super::f16::record::InnerRows::compact_words(pairs, self.expert_space)
        } else {
            pairs * hidden
        }
    }

    /// Refuses `compact_experts` beside what uses the place it gives up: other pairs keep unpacked
    /// rows or read elsewhere, small tiles have addresses of their own, and a check looks at
    /// unpacked copies of the first rows.
    pub(crate) fn check_compact(&self) -> Result<()> {
        if self.compact_experts
            && (self.pair != Some(super::f16::pair::Choice::H128v)
                || self.small_experts
                || self.small_experts_rows > 0
                || self.audit.is_some())
        {
            return Err(compact_err());
        }
        Ok(())
    }
}

fn compact_err() -> Error {
    region_err(
        "compact_experts needs the pair h128v, its record and packed operands, without small \
         expert tiles and without copies for checks",
    )
}

/// Where the state of a chunk comes from and goes to.
#[derive(Debug)]
pub struct ChunkState<'a, 'b> {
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
    pub stores: &'a mut [&'b mut KvStore],
    /// The conversation in the stores.
    pub conversation: u64,
    /// The MTP block's store, filled with the rows of the chunk at
    /// positions above 0 (`None`: not filled).
    pub mtp: Option<MtpChunk<'a>>,
}

/// The rows of one conversation in a chunk ([`Prefill::begin_parts`]).
#[derive(Debug, Clone, Copy)]
pub struct ChunkPart<'a> {
    /// The conversation in the stores.
    pub conversation: u64,
    /// Position of the first token.
    pub base: u64,
    /// The tokens.
    pub tokens: &'a [u32],
    /// Slot read before the first row.
    pub src_slot: u32,
    /// Slot written (may equal `src_slot`).
    pub dst_slot: u32,
    /// Snapshots: after row `n` of the part (0-based), the state goes into the slot.
    pub snapshots: &'a [(u32, u32)],
    /// With a store for the MTP rows: final hidden state of the position before the part
    /// (ignored at position 0).
    pub hidden_before: &'a [f32],
}

/// Where a part lies in the buffers of a chunk.
#[derive(Debug)]
struct Seg {
    /// First row in the chunk, and rows.
    first: u32,
    rows: u32,
    /// Position of the first row.
    base: u64,
    /// Bases of the state slots read and written.
    src: u32,
    dst: u32,
    /// Snapshot table in the parameter buffer.
    snaps: u32,
    /// Pages of the rows before the part and of its own, per attention layer.
    old: Vec<Vec<PageRun>>,
    new: Vec<Vec<PageRun>>,
    /// Pages of its MTP rows.
    mtp: Option<Vec<PageRun>>,
    /// With `direct_kv`, where it fits: the stretches of `old`, per attention layer.
    direct: Option<Vec<Vec<direct_kv::Run>>>,
}

/// Words of the snapshot table of a chunk, and of the tables of all parts of a shared one.
const SNAPSHOT_WORDS: u32 = 1 + 2 * MAX_SNAPSHOTS;
const PART_SNAPSHOT_WORDS: u32 = 128;
/// Positions beyond the last row of a part that a kernel over a tile of rows may touch.
const PART_AHEAD: u64 = 32;

/// What the MTP rows of a chunk need.
#[derive(Debug)]
pub struct MtpChunk<'a> {
    /// The MTP block's store (holds `max(base, 1) - 1` rows of the
    /// conversation).
    pub store: &'a mut KvStore,
    /// Final hidden state of the position before the chunk (`d` values;
    /// ignored at position 0).
    pub hidden_before: &'a [f32],
}

/// A chunk in progress: its recorded submissions, run one after the other
/// ([`Prefill::step_chunk`]).
#[derive(Debug)]
pub struct ChunkRun {
    rec: Recorded,
    report: ChunkReport,
    next: usize,
    pending: Vec<super::plan::Planned>,
    scales: adapt::Scales,
    windows: u32,
    item_s: Vec<f64>,
    /// Where the rows before the chunk are read from, per attention layer (of the first part).
    before: Vec<Vec<PageRun>>,
    /// First position and rows of every part.
    spans: Vec<(u64, u32)>,
}

impl ChunkRun {
    /// Submissions of the chunk (as planned now).
    pub fn submissions(&self) -> usize {
        self.done() + self.rec.len() - self.next + self.pending.len()
    }
    /// Submissions run so far.
    pub fn done(&self) -> usize {
        self.item_s.len()
    }
}

/// A prompt in progress ([`Prefill::prompt_step`]).
#[derive(Debug)]
pub struct PromptRun {
    /// The conversation.
    pub conversation: u64,
    /// Position of the first token.
    pub base: u64,
    tokens: Vec<u32>,
    done: usize,
    chunk_rows: usize,
    tail_rows: usize,
    src: u32,
    dst: u32,
    snapshots: Vec<(u64, u32)>,
    current: Option<ChunkRun>,
    /// Reports of the finished chunks.
    pub reports: Vec<ChunkReport>,
    /// Final hidden states: of every row read so far (`keep_hidden`), or of
    /// the last row of the last finished chunk.
    pub hidden: Vec<f32>,
    keep_hidden: bool,
    /// Hidden state at every snapshot position.
    pub snapshot_hidden: Vec<(u64, Vec<f32>)>,
    /// Fill the MTP rows.
    mtp: bool,
    /// Final hidden state of the position before the next chunk.
    prev_hidden: Vec<f32>,
}

impl PromptRun {
    /// Tokens read so far.
    pub fn done(&self) -> usize {
        self.done
    }
    /// Tokens of the prompt.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    /// Whether the prompt is empty.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    /// The slot the state goes to.
    pub fn dst_slot(&self) -> u32 {
        self.dst
    }
    /// Whether a chunk is between two of its submissions.
    pub fn in_chunk(&self) -> bool {
        self.current.is_some()
    }
    /// Inside a chunk: submissions run, submissions in total, label of the
    /// next one.
    pub fn chunk_progress(&self) -> Option<(usize, usize, String)> {
        self.current
            .as_ref()
            .map(|c| (c.done(), c.submissions(), c.rec.label(c.next).to_string()))
    }
    /// Where the running chunk reads the rows before it, per attention layer.
    pub(crate) fn reads(&self) -> &[Vec<PageRun>] {
        self.current.as_ref().map_or(&[], |c| &c.before)
    }
    /// The chunk the next step begins (first position, rows), if no chunk
    /// runs and rows are left.
    pub fn next_chunk(&self) -> Option<(u64, usize)> {
        if self.current.is_some() || self.done >= self.tokens.len() {
            return None;
        }
        let n = chunk_len(
            self.tokens.len() - self.done,
            self.chunk_rows,
            self.tail_rows,
        );
        Some((self.base + self.done as u64, n))
    }
    /// Adds a snapshot of the state after absolute position `position`
    /// into `slot`; it is taken if the chunk that holds the position has
    /// not begun yet.
    pub fn add_snapshot(&mut self, position: u64, slot: u32) {
        self.snapshots.push((position, slot));
    }
}

/// Rows of the next chunk with `left` to read: all of them if they fit with the tail.
fn chunk_len(left: usize, chunk: usize, tail: usize) -> usize {
    if left <= chunk + tail { left } else { chunk }
}

#[test]
fn a_short_rest_joins_the_chunk_before_it() {
    let cut = |mut left: usize, tail| {
        let mut out = Vec::new();
        while left > 0 {
            out.push(chunk_len(left, 10240, tail));
            left -= out[out.len() - 1];
        }
        out
    };
    assert_eq!(cut(10500, 0), [10240, 260]);
    assert_eq!(cut(10500, 512), [10500]);
    assert_eq!(cut(10752, 512), [10752]);
    assert_eq!(cut(10753, 512), [10240, 513]);
    assert_eq!(cut(20600, 512), [10240, 10360]);
    assert_eq!(cut(8000, 512), [8000]);
}

/// The pieces of one part: work per row covers its rows, not those of the chunk.
fn of_part(mut pieces: Vec<Piece>, rows: u32) -> Vec<Piece> {
    for p in &mut pieces {
        if p.live == Live::Rows {
            p.live = Live::Fixed(rows);
        }
    }
    pieces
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
    /// Norms of keys and query of every row and head of a GDP layer.
    pub gdp_norms: (u32, u32),
    /// Hidden states of the positions before the rows (`rows + 1` rows of
    /// `d`): row 0 the position before the chunk, row `n` that of row
    /// `n - 1`. Input of the MTP block.
    pub hprev: u32,
    /// Total words.
    pub words: u64,
}

impl PfRegions {
    fn new(
        model: &DeviceModel,
        rows: u32,
        half_gdp: bool,
        half_streams: bool,
    ) -> Result<PfRegions> {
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
        let streams = region(if half_streams { s * d / 2 } else { s * d });
        let read = region(d);
        let z = region(d);
        let proj = region(if half_gdp {
            super::half::gdp_words(g)
        } else {
            g.proj_rows()
        });
        let gated = region(g.gate_len());
        let hidden = region((desc.dense_hidden as u32).max(m.shared_hidden));
        let update = region(d);
        let rl = region(m.experts + m.latent);
        let (latent, ls) = region(m.latent);
        let latent_normed = region(m.latent);
        let shared = region(d);
        let (hidden_out, hs) = region(d);
        let gdp_norms = region(g.heads * (g.steps + 1));
        let (hprev, _) = region(d);
        // One row more: the position before the chunk.
        at += u64::from(d);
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
            gdp_norms,
            hprev,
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
    /// Number of exact recording matches in the chunk.
    pub reused: u32,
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
    /// With `direct_kv`: what of it this chunk did.
    pub direct_kv: Option<direct_kv::Done>,
}

impl ChunkReport {
    /// As JSON.
    pub fn to_json(&self) -> Value {
        let mut out = json!({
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
        });
        if let Some(done) = &self.direct_kv {
            out["direct_kv"] = done.to_json();
        }
        out
    }
}

/// The prefill path of one model: buffers, parameters and kernels.
#[derive(Debug)]
pub struct Prefill {
    pub(crate) cache: super::plan::reuse::Cache,
    opts: PrefillOptions,
    regions: PfRegions,
    /// Shape of the attention layers.
    attention: moe_twin::attn::AttnShape,
    aw: AwRegions,
    route: RouteLayout,
    work: BufferId,
    awb: BufferId,
    mirror: BufferId,
    scores: BufferId,
    /// Packed indexer keys and their norms.
    index_keys: Option<BufferId>,
    /// Buffers for rows beyond [`PrefillOptions::index_long_from`], as in
    /// [`super::index_coop::long_bytes`].
    index_long: Option<[BufferId; 5]>,
    /// Every second batch takes the way of the long rows ([`Prefill::rehearse_long`]).
    rehearse_long: bool,
    eh: BufferId,
    ez: BufferId,
    routeb: BufferId,
    stats: BufferId,
    capture: Option<BufferId>,
    /// Vectors of the places in pictures among the rows of a chunk.
    pictures: Option<BufferId>,
    params: BufferId,
    tokens_base: u32,
    snap_base: u32,
    /// Snapshot tables of the parts of a shared chunk.
    part_snaps: u32,
    steps: Vec<Step>,
    moe: Vec<MoeBases>,
    /// Pattern positions of the sublayers in capture order.
    captures: Vec<usize>,
    d: u32,
    /// Latent and inner width of a routed expert.
    route_shape: (u32, u32),
    /// MTP block: gains (`norm_e`, `norm_h`, `attention_norm`) and the
    /// norms of its indexer in the parameters (`None`: no MTP block, or
    /// one whose attention differs in shape from the trunk's).
    mtp: Option<(u32, u32)>,
    /// What the device measured over the life of this prefill path
    /// ([`adapt::History`]).
    history: std::sync::Mutex<adapt::History>,
    /// The rates the path started with (before any calibration).
    start_cost: PfCost,
    /// Copies for the check of the class `DeviceF16`.
    audit: Option<super::f16::check::Audit>,
    /// FP16 weight scratch of the class `DeviceF16`.
    pub(crate) resident: Option<super::f16::resident::Cache>,
    f16_scratch: Option<BufferId>,
    /// FP16 activation scratch of the class `DeviceF16` (bytes).
    f16_xscratch: Option<(BufferId, u64)>,
    /// The lists of non-zero hidden columns per route tile.
    f16_lists: Option<BufferId>,
    pair: Option<bool>,
    /// The last pass of the union attention that was planned: position of
    /// the chunk's first row, first row and rows of the pass, word offset
    /// of its selections (for the check after a run).
    union_last: std::sync::Mutex<Option<(u32, u32, u32, u32)>>,
    /// Layout, work buffers and product kernels of the union attention.
    union: Option<(
        super::f16::attn::UnionKey,
        super::f16::attn::UnionBufs,
        super::f16::attn::Products,
    )>,
}

fn region_err(what: &str) -> Error {
    Error::Plan(format!("prefill: {what}"))
}

/// Rates and history of the prefill planner ([`Prefill::learned`]).
#[derive(Debug, Clone)]
pub struct Learned {
    cost: PfCost,
    start: PfCost,
    history: adapt::History,
}

/// Bytes of the copy of the context and of the scores of a query batch.
fn context_sizes(
    a: &moe_twin::attn::AttnShape,
    opts: &PrefillOptions,
    rows: u32,
    context: u32,
) -> [u64; 2] {
    let ctx = u64::from(context);
    let batch = opts.query_batch.min(rows);
    let scores = if opts.index_coop {
        super::index_coop::scores_bytes(batch, context, opts.index_long_from)
    } else {
        (u64::from(batch) * ctx).max(4) * 4
    };
    [
        (ctx * u64::from(a.idx_dim + 2 * a.head_dim)).max(4) * 4,
        scores,
    ]
}

/// Bytes of the packed indexer keys and of the buffers for long rows, with `index_coop`.
fn index_sizes(opts: &PrefillOptions, context: u32, layers: u32, topk: u32) -> (u64, Vec<u64>) {
    if !opts.index_coop {
        return (0, Vec::new());
    }
    let long = if context > opts.index_long_from {
        super::index_coop::long_bytes(context, layers, topk).to_vec()
    } else {
        Vec::new()
    };
    (super::index_coop::bytes(context), long)
}

/// Bytes of the buffers that depend on the context ([`Prefill::set_context`]).
pub fn context_bytes(model: &DeviceModel, opts: &PrefillOptions, context: u32) -> u64 {
    let a = attn_shape(&model.desc, &model.desc.attn);
    let batch = opts.query_batch;
    let union = opts.attn_union.map_or(0, |u| {
        super::f16::attn::UnionKey {
            pad: u.products.pad(),
            shape: a,
            tile: u.tile.max(1),
            batch: u.batch.clamp(1, batch.max(1)),
            context,
        }
        .bytes_for(&u.products)
    });
    let layers = model.desc.count(moe_core::desc::SublayerKind::Attention) as u32;
    let (keys, long) = index_sizes(opts, context, layers, a.topk);
    context_sizes(&a, opts, batch, context).iter().sum::<u64>()
        + union
        + keys
        + long.iter().sum::<u64>()
}

impl Prefill {
    /// Prepares the buffers and parameters for `model`.
    pub fn new(gpu: &mut Gpu, model: &DeviceModel, mut opts: PrefillOptions) -> Result<Prefill> {
        if opts.cost_from_device
            && let Some(c) = adapt::device_cost(gpu.caps())
        {
            opts.cost = c;
        }
        let desc = &model.desc;
        let d = desc.dim as u32;
        let rows = opts.max_rows;
        if rows == 0 || opts.query_batch == 0 || opts.max_context < rows {
            return Err(region_err("rows, query batch and context must be positive"));
        }
        let pair = opts.pair.map(super::f16::pair::Choice::packed);
        if let Some(packed) = pair {
            if opts.rounding != super::f16::PrefillRounding::DeviceF16
                || !(64..=super::f16::pair::MAX_ROWS).contains(&rows)
            {
                return Err(region_err(
                    "expert pair requires device-f16 and 64..16384 row capacity",
                ));
            }
            opts.expert_listed = false;
            opts.expert_tile_rows = if packed { 128 } else { 96 };
        }
        opts.dense.check()?;
        let caps = gpu.caps();
        if opts.pdense_wide
            && (caps.max_work_group_invocations < 512
                || caps.max_work_group_size[0] < 512
                || caps.max_shared_memory_size < 65536)
        {
            return Err(region_err("the wide dense products need larger workgroups"));
        }
        if opts
            .attn_union
            .is_some_and(|u| matches!(u.products, super::f16::attn::Products::Peaks(_)))
            && caps.subgroup_ops & crate::requires::ops::CLUSTERED == 0
        {
            return Err(region_err(
                "the merged attention needs clustered subgroup operations",
            ));
        }
        if opts.expert_kernels == kern2::ExpertKernels::Searched
            && let Some((u, d)) = kern2::fit(
                &model.moe.experts_shape(),
                model.moe.clamp,
                gpu.caps().max_shared_memory_size,
            )
        {
            opts.expert = Tiling {
                tm: u.tm,
                tn: u.tn,
                tmt: u.tmt,
                tnt: u.tnt,
                prefetch: true,
            };
            (opts.down_tm, opts.down_tqt, opts.down_tnt) = (d.tm, d.tqt, d.tnt);
        }
        if opts.rounding == super::f16::PrefillRounding::DeviceF16 {
            // The route tiles of the class' expert kernel for this chunk size
            // (the F32 expert kernels are not built in this class).
            opts.expert.tn =
                super::f16::expert_choice(rows, opts.expert_listed, opts.expert_tile_rows).tn();
        } else {
            opts.expert.check()?;
        }
        // One slice as wide as the experts is the standard order.
        opts.expert_slice = opts.expert_slice.filter(|s| *s < model.moe.hidden);
        let generation = kern2::ExpertGeneration {
            layout: model.expert_layout,
            slice: opts.expert_slice,
        };
        if !generation.is_standard() {
            generation.check()?;
            let fits = opts.expert_kernels == kern2::ExpertKernels::Searched
                && kern2::fit(
                    &model.moe.experts_shape(),
                    model.moe.clamp,
                    gpu.caps().max_shared_memory_size,
                )
                .is_some();
            let grouped =
                super::f16::record::accepts(&model.moe.experts_shape(), generation.layout)
                    && generation.slice == Some(128)
                    && !opts.expert_listed
                    && !opts.expert_units
                    && (opts.pair.is_some() || rows == 2048);
            if !fits || (opts.rounding == super::f16::PrefillRounding::DeviceF16 && !grouped) {
                return Err(region_err(&format!(
                    "expert layout {} with slices {:?}: only the searched F32 expert kernels read it",
                    generation.layout.name(),
                    generation.slice
                )));
            }
        }
        let watched = opts.capture_streams || opts.audit.is_some();
        opts.check_compact()?;
        // The size of the buffer is that of these records.
        if opts.compact_experts
            && !super::f16::record::accepts(&model.moe.experts_shape(), generation.layout)
        {
            return Err(compact_err());
        }
        if opts.half_gdp
            && (watched
                || !(opts.pdense_x && opts.pdense_wide && opts.pgdp_fold)
                || opts.pgdp8
                || model.gdp != moe_twin::trunk::GdpShape::NANO)
            || opts.half_streams
                && (watched || !(opts.pdense_x && opts.pstream && opts.pdense_next))
            || opts.half_experts
                && (watched
                    || generation.is_standard()
                    || !opts.pdense_x
                    || opts.pmix
                    || opts.expert_listed
                    || opts.pair != Some(super::f16::pair::Choice::H128v))
        {
            return Err(region_err(
                "halves between kernels need the packed operands of the profile, and no copies for checks",
            ));
        }
        if (opts.half_gdp || opts.half_streams || opts.half_experts) && !super::f16::compile_only()
        {
            gpu.check_half_buffers()?;
        }
        let packs = |u: super::f16::attn::UnionOptions| direct_kv::fits(&u.products);
        if opts.direct_kv && !opts.attn_union.is_some_and(packs) {
            return Err(region_err(
                "direct_kv needs the attention over packed records (p64 or p64m)",
            ));
        }
        let regions = PfRegions::new(model, rows, opts.half_gdp, opts.half_streams)?;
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
        route.parts =
            ((total / (0.5 * budget)).ceil() as u32).clamp(1, super::kern::ROUTE_MAX_PARTS);
        let pairs = u64::from(rows) * u64::from(m.top_k);
        let ctx = u64::from(opts.max_context);
        let mirror_words = ctx * u64::from(a.idx_dim) + ctx * u64::from(2 * a.head_dim);
        let moe_layers = model
            .blocks
            .iter()
            .filter(|b| matches!(b.ffn, Some((_, DeviceFfn::Moe { .. }))))
            .count() as u64;
        let flag = u64::from(pair.is_some()) * 4;
        let sizes = [
            regions.words * 4,
            aw.words.max(4) * 4,
            mirror_words.max(4) * 4,
            if opts.index_coop {
                super::index_coop::scores_bytes(qb, opts.max_context, opts.index_long_from)
            } else {
                (u64::from(qb) * ctx).max(4) * 4
            },
            opts.inner_words(pairs, u64::from(es.hidden)).max(4) * 4 + flag,
            (pairs * u64::from(es.latent)).max(4) * 4 + flag,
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
            let snap_base = p.push(&vec![0.0; SNAPSHOT_WORDS as usize]);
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
            let mtp = match (&model.mtp, &desc.mtp) {
                (Some(m), Some(md)) if attn_shape(desc, &md.attn) == a => {
                    let g = p.push(&m.gains[..(3 * d) as usize]);
                    let n = p.push(&m.attn_norms);
                    Some((g, n))
                }
                _ => None,
            };
            // Last, so that nothing before it moves.
            let part_snaps = p.push(&vec![0.0; PART_SNAPSHOT_WORDS as usize]);
            let params = p.create(gpu)?.buffer;
            made.push(params);
            let compact = opts.pdense_x && opts.pdense_resident;
            let f16_scratch = if opts.rounding == super::f16::PrefillRounding::DeviceF16 && !compact
            {
                Some(make(gpu, &mut made, super::f16::DENSE_SCRATCH_BYTES)?)
            } else {
                None
            };
            let f16_xscratch = if opts.rounding == super::f16::PrefillRounding::DeviceF16 {
                let bytes = u64::from(rows) * super::f16::activation_bytes(compact);
                Some((make(gpu, &mut made, bytes)?, bytes))
            } else {
                None
            };
            let f16_lists =
                if opts.expert_listed && opts.rounding == super::f16::PrefillRounding::DeviceF16 {
                    let bytes = u64::from(route.max_tiles())
                        * u64::from(super::f16::sparse::list_words(&es))
                        * 4;
                    if bytes > limit {
                        return Err(region_err(
                            "the lists of the expert columns exceed a buffer",
                        ));
                    }
                    Some(make(gpu, &mut made, bytes)?)
                } else {
                    None
                };
            // The union attention: an explicit choice, so a device that
            // does not meet its requirements is an error.
            let union = match opts.attn_union {
                Some(u) => {
                    let key = super::f16::attn::UnionKey {
                        pad: u.products.pad(),
                        shape: a,
                        tile: u.tile,
                        batch: u.batch.min(qb),
                        context: opts.max_context,
                    };
                    key.check()?;
                    if matches!(
                        u.products,
                        super::f16::attn::Products::Coop(_)
                            | super::f16::attn::Products::Packed(_)
                            | super::f16::attn::Products::Peaks(_)
                    ) && opts.rounding != super::f16::PrefillRounding::DeviceF16
                    {
                        return Err(region_err(
                            "the union attention on the matrix instructions belongs to the rounding class device-f16",
                        ));
                    }
                    key.supported(gpu, &u.products).map_err(Error::Missing)?;
                    let bufs = super::f16::attn::UnionBufs::new_for(gpu, &key, &u.products)?;
                    made.extend([bufs.tab, bufs.wh, bufs.xh, bufs.lg]);
                    Some((key, bufs, u.products))
                }
                None => None,
            };
            let index_keys = if opts.index_coop {
                if opts.rounding != super::f16::PrefillRounding::DeviceF16 {
                    return Err(region_err("the coarse indexer belongs to device-f16"));
                }
                Some(make(
                    gpu,
                    &mut made,
                    super::index_coop::bytes(opts.max_context),
                )?)
            } else {
                None
            };
            let index_long = if opts.index_coop && opts.max_context > opts.index_long_from {
                if qb > super::index_pick::GROUP {
                    return Err(region_err("the coarse indexer takes 256 rows at a time"));
                }
                let layers = steps
                    .iter()
                    .filter(|s| matches!(s, Step::Attn { .. }))
                    .count() as u32;
                let mut long = Vec::new();
                for bytes in super::index_coop::long_bytes(opts.max_context, layers, a.topk) {
                    long.push(make(gpu, &mut made, bytes)?);
                }
                long.try_into().ok()
            } else {
                None
            };
            let pictures = crate::pictures::buffer(gpu, model.pictures.as_ref(), rows)?;
            made.extend(pictures);
            let capture = if opts.capture_streams {
                let words = u64::from(regions.streams.1) * r * captures.len() as u64;
                Some(make(gpu, &mut made, words.max(4) * 4)?)
            } else {
                None
            };
            Ok(Prefill {
                cache: Default::default(),
                opts: opts.clone(),
                attention: a,
                regions,
                aw,
                route,
                work,
                awb,
                mirror,
                scores,
                index_keys,
                index_long,
                rehearse_long: false,
                eh,
                ez,
                routeb,
                stats,
                capture,
                pictures,
                params,
                tokens_base,
                snap_base,
                part_snaps,
                steps,
                moe,
                captures,
                d,
                mtp,
                route_shape: (es.latent, es.hidden),
                history: std::sync::Mutex::new(adapt::History::default()),
                start_cost: opts.cost,
                resident: None,
                f16_scratch,
                f16_xscratch,
                f16_lists,
                pair,
                union_last: std::sync::Mutex::new(None),
                union,
                // Copies for `--prefill-check`: the products of the class
                // device-f16 and, in every class, the attention selections.
                audit: match opts.audit {
                    Some(p) => Some(super::f16::check::Audit::new(gpu, p)?),
                    None => None,
                },
            })
        })();
        if result.is_err() {
            for b in made {
                gpu.destroy_buffer(b);
            }
        }
        result
    }

    /// Forgets everything learned: the start rates again and an empty
    /// [`adapt::History`]. For after the first use of the kernels, whose
    /// times (translation, fresh pages) say nothing about later runs.
    pub fn reset_learning(&mut self) {
        self.opts.cost = self.start_cost;
        *self.history.get_mut().unwrap_or_else(|e| e.into_inner()) = adapt::History::default();
    }

    /// What the planner learned, to be given to a path built later.
    pub fn learned(&self) -> Learned {
        Learned {
            cost: self.opts.cost,
            start: self.start_cost,
            history: self.history(),
        }
    }

    /// Goes on with what an earlier path on this device learned.
    pub fn set_learned(&mut self, l: Learned) {
        self.opts.cost = l.cost;
        self.start_cost = l.start;
        *self.history.get_mut().unwrap_or_else(|e| e.into_inner()) = l.history;
    }

    /// Sizes everything that depends on the context for `context` tokens
    /// (no chunk may be recorded). The other buffers and what was learned
    /// stay.
    pub fn set_context(&mut self, gpu: &mut Gpu, context: u32) -> Result<()> {
        let context = context.max(self.opts.max_rows);
        if context == self.opts.max_context {
            return Ok(());
        }
        let a = self.attention;
        let [mirror, scores] = context_sizes(&a, &self.opts, self.opts.max_rows, context);
        let layers = self
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Attn { .. }))
            .count() as u32;
        let (keys, long) = index_sizes(&self.opts, context, layers, a.topk);
        let limit = gpu.caps().max_buffer_bytes();
        if [mirror, scores, keys]
            .iter()
            .chain(&long)
            .any(|b| *b > limit)
        {
            return Err(region_err("the context needs a buffer above the limit"));
        }
        self.cache.clear(gpu);
        *self.union_last.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        // The old buffers go first: both would not always fit.
        gpu.destroy_buffer(self.mirror);
        gpu.destroy_buffer(self.scores);
        self.mirror = gpu.create_buffer_uninit(mirror)?;
        self.scores = gpu.create_buffer_uninit(scores)?;
        for b in
            (self.index_keys.take().into_iter()).chain(self.index_long.take().into_iter().flatten())
        {
            gpu.destroy_buffer(b);
        }
        if keys > 0 {
            self.index_keys = Some(gpu.create_buffer_uninit(keys)?);
        }
        if !long.is_empty() {
            // Zeroed: the first long rows start from lists that give no floor.
            let mut made: Vec<BufferId> = Vec::with_capacity(long.len());
            for bytes in long {
                match gpu.create_buffer(bytes) {
                    Ok(b) => made.push(b),
                    Err(e) => {
                        // Nobody else knows these yet.
                        for b in made {
                            gpu.destroy_buffer(b);
                        }
                        return Err(e);
                    }
                }
            }
            self.index_long = made.try_into().ok();
        }
        if let Some((key, bufs, products)) = &mut self.union {
            bufs.free(gpu);
            key.context = context;
            *bufs = super::f16::attn::UnionBufs::new_for(gpu, key, products)?;
        }
        self.opts.max_context = context;
        Ok(())
    }

    /// Sends every second batch of rows the way of the long ones, however short they are: a
    /// warm-up uses the kernels of both ways on a prompt of one chunk. The lists are the same.
    pub fn rehearse_long(&mut self, on: bool) {
        self.rehearse_long = on;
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
        self.cache.clear(gpu);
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
        .chain(self.pictures)
        .chain(self.f16_scratch)
        .chain(self.f16_xscratch.map(|x| x.0))
        .chain(self.f16_lists)
        .chain(self.index_keys)
        .chain(self.index_long.into_iter().flatten())
        {
            gpu.destroy_buffer(b);
        }
        if let Some((_, bufs, _)) = &self.union {
            bufs.free(gpu);
        }
        if let Some(a) = &self.audit {
            a.free(gpu);
        }
    }

    /// The check of the class `DeviceF16` over the copied products
    /// (`None` without copies).
    pub fn audit_report(&self, gpu: &Gpu) -> Result<Option<serde_json::Value>> {
        let Some(a) = &self.audit else {
            return Ok(None);
        };
        let mut v = a.check(gpu)?;
        if let Some(u) = self.union_check(gpu)? {
            if u["ok"] == json!(false) {
                v["ok"] = json!(false);
            }
            v["attention_union"] = u;
        }
        Ok(Some(v))
    }

    /// The check of the union attention on what its last pass left on the
    /// device (the last attention layer of the last chunk): the exact
    /// stages against the twin, sampled outputs of both products against
    /// the bound, all from the device's own records, queries and
    /// selections. `None` without the union attention or before a run.
    fn union_check(&self, gpu: &Gpu) -> Result<Option<Value>> {
        let last = *self.union_last.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((key, bufs, products)), Some((base, q0, nq, sel))) = (&self.union, last) else {
            return Ok(None);
        };
        let s = key.shape;
        let (ah, da, topk) = (s.heads, s.head_dim, s.topk);
        let qkvs = (ah + 2) * da;
        let ctx = base + q0 + nq;
        let kv_off = self.opts.max_context * s.idx_dim;
        let records = gpu.read_f32(self.mirror, u64::from(kv_off), (ctx * 2 * da) as usize)?;
        let proj = gpu.read_f32(
            self.awb,
            u64::from(self.aw.qkv) + u64::from(q0) * u64::from(qkvs),
            (nq * qkvs) as usize,
        )?;
        let mut sels = Vec::with_capacity(nq as usize);
        for u in 0..nq {
            let cnt = base + q0 + u + 1;
            sels.push(if cnt > topk {
                gpu.read_u32(
                    self.awb,
                    u64::from(sel) + u64::from(u) * u64::from(topk),
                    topk as usize,
                )?
            } else {
                (0..cnt).collect()
            });
        }
        let c = super::f16::attn::check_sums(
            gpu, key, bufs, products, &records, &proj, &sels, nq, false,
        )?;
        // The packed producers divide straight into FP16 pairs.
        let packed = self.direct_x();
        let (at, words) = super::f16::attn::mixed_words(self.aw.mixed, q0, nq, ah * da, packed);
        let wrong = if packed {
            let mixed = gpu.read_u32(self.awb, at, words)?;
            super::f16::attn::check_mixed(
                gpu,
                key,
                bufs,
                super::f16::attn::Mixed::Packed(&mixed),
                nq,
            )?
        } else {
            let mixed = gpu.read_f32(self.awb, at, words)?;
            super::f16::attn::check_division(gpu, key, bufs, &mixed, nq)?
        };
        let mut exact = c.exact;
        exact.insert("wrong_divisions".into(), json!(wrong));
        let exact_ok = exact.values().all(|v| v.as_u64() == Some(0));
        let bound = c.bound.report();
        let ok = exact_ok && bound["ok"] == json!(true);
        Ok(Some(json!({
            "pass": {"first_row_position": base + q0, "rows": nq, "tile_rows": key.tile},
            "products": products.name(),
            "mixed_format": if packed { "fp16-packed" } else { "f32" },
            "divisions_checked": nq * ah * da,
            "exact_stages": exact,
            "exact_stages_ok": exact_ok,
            "bound": bound,
            "union_per_topk": c.union_total as f64 / f64::from(c.tiles.max(1)) / f64::from(topk),
            "ok": ok,
        })))
    }

    /// The attention selections the path copied for its check (empty
    /// without copies).
    pub fn audit_selections(&self, gpu: &Gpu) -> Result<Vec<super::f16::check::SelectionCopy>> {
        match &self.audit {
            Some(a) => a.selection_copies(gpu),
            None => Ok(Vec::new()),
        }
    }

    fn audit_dense(
        &self,
        _gpu: &mut Gpu,
        cx: &Cx<'_>,
        spec: &ProdSpec,
        direct: bool,
    ) -> Result<Vec<Piece>> {
        match &self.audit {
            Some(a) => a.dense(cx.arena, &self.opts.cost, spec, {
                let second = self.opts.pdense_pair
                    && matches!(
                        super::f16::label_stem(&spec.label).as_str(),
                        "w2" | "shared w2"
                    );
                let cols = spec.matrix.cols;
                // Halves per packed row, as the producer laid them out.
                if second && self.wide() {
                    Some(super::f16::wide::hidden_stride(cols))
                } else {
                    (direct || second).then_some(cols)
                }
            }),
            None => Ok(Vec::new()),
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

/// A copy, estimated at `bytes_per_s` (read and written once).
fn copy_piece(stage: Stage, cost: &PfCost) -> Piece {
    let bytes = match &stage {
        Stage::Copy { bytes, .. } => *bytes,
        _ => 0,
    };
    Piece {
        row_seconds: cost.bytes(2.0 * bytes as f64),
        ..Piece::plain(stage, Live::Fixed(0))
    }
}

/// A piece of one of the prefill kernels (they honour the unit offset), so
/// the planner may cut it along its units.
/// Rows of a tile of the scores that replace a sieve that kept too much.
const REST_TILE: u32 = 8;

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
    /// The input product of this GDP layer runs as a whole, whatever `gdp_beside` says.
    whole_input: bool,
}

/// The kernels of the routed experts of a sublayer, in their order. Between the four lists, and
/// nowhere in one, is a barrier.
struct Experts {
    /// Buffer and offset of the weights.
    weights: (BufferId, u64),
    /// The second product reads lists of columns.
    listed: bool,
    packs: Vec<Piece>,
    ups: Vec<Piece>,
    actives: Vec<Piece>,
    downs: Vec<Piece>,
}

/// Edges, convolution, state and norm of a GDP layer, if these are its steps.
fn gdp_steps(steps: Vec<Piece>) -> Result<[Piece; 4]> {
    const ENDS: [&str; 4] = [
        " convolution edges",
        " convolution pack",
        " state",
        " read-out norm",
    ];
    let named =
        |(p, end): (&Piece, &str)| matches!(&p.stage, Stage::Work(w) if w.label.ends_with(end));
    match <[Piece; 4]>::try_from(steps) {
        Ok(steps) if steps.iter().zip(ENDS).all(named) => Ok(steps),
        _ => Err(region_err("steps of a GDP layer")),
    }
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

    /// See [`PrefillOptions::budget_s`].
    pub fn set_budget(&mut self, budget_s: Option<f64>) {
        self.opts.budget_s = budget_s;
    }

    /// The routing layout with the parts of the grouped expert kernels cut
    /// for the current rates: one part stays well inside the budget.
    fn route_now(&self, gpu: &Gpu) -> RouteLayout {
        let o = &self.opts;
        let es = moe_twin::expert::ExpertShape {
            latent: self.route_shape.0,
            hidden: self.route_shape.1,
            top_k: self.route.top_k,
        };
        let tile_s = o
            .cost
            .flops(2.0 * f64::from(o.expert.tn) * f64::from(es.hidden) * f64::from(es.latent))
            + o.cost.seconds_per_dispatch / 64.0;
        let total = tile_s * f64::from(self.route.max_tiles());
        // Enough to share out between the steps beside them.
        let least = if o.experts_beside { 8 } else { 1 };
        RouteLayout {
            parts: ((total / (0.5 * self.budget(gpu))).ceil() as u32)
                .clamp(least, super::kern::ROUTE_MAX_PARTS),
            ..self.route
        }
    }

    fn budget(&self, gpu: &Gpu) -> f64 {
        self.opts.budget_s.unwrap_or(gpu.config().budget_s) * self.opts.fill.clamp(0.05, 1.0)
    }

    /// Corrects the assumed rates from what a chunk measured. Only the
    /// submissions that carry weight count (estimated or measured at a
    /// quarter of the largest or more; small ones are dominated by fixed
    /// costs);
    /// among them the worst ratio of measured to estimated time decides, so
    /// that the longest submission fits next time. The factor is held to
    /// 0.5..8 per call (rates rise at most twofold per chunk). Returns it.
    pub fn calibrate(&mut self, report: &ChunkReport) -> f64 {
        if report.estimates.len() != report.run.seconds.len()
            || report.estimates.len() != report.labels.len()
            || report.estimates.is_empty()
        {
            return 1.0;
        }
        let top = report.estimates.iter().copied().fold(0.0, f64::max);
        if top <= 0.0 {
            return 1.0;
        }
        let top_s = report.run.seconds.iter().copied().fold(0.0, f64::max);
        let worst = report
            .estimates
            .iter()
            .zip(&report.run.seconds)
            .zip(&report.labels)
            // Copies and fills alone say nothing about the rates.
            .filter(|((e, g), (_, kernels))| {
                *kernels > 0 && (**e >= 0.25 * top || **g >= 0.25 * top_s)
            })
            .map(|((e, g), _)| g / e.max(1e-9))
            .fold(0.0, f64::max);
        if worst <= 0.0 {
            return 1.0;
        }
        let f = worst.clamp(0.5, 8.0);
        let c = &mut self.opts.cost;
        c.flops_per_s /= f;
        c.bytes_per_s /= f;
        c.gdp_row_s *= f;
        self.history
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .calibrated(f);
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

    fn wide(&self) -> bool {
        self.opts.pdense_wide && self.direct_x()
    }

    fn direct_x(&self) -> bool {
        self.opts.pdense_x && self.capture.is_none()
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
        self.prod_at(
            gpu, kernels, cx, label, matrix, epilogue, x, y, epi_pc, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prod_at(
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
        post: Option<u32>,
    ) -> Result<Vec<Piece>> {
        if self.opts.rounding == super::f16::PrefillRounding::DeviceF16 {
            let mut spec = ProdSpec {
                label: label.clone(),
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
                // Bound the dispatched tile grid, not the workspace capacity.
                max_rows: if self.direct_x() {
                    cx.rows.next_multiple_of(128).min(self.opts.max_rows)
                } else {
                    self.opts.max_rows
                },
            };
            let resident = self.resident.as_ref().and_then(|c| c.get(matrix.placement));
            let mut out = super::f16::prod_pieces(
                resident,
                self.opts.pdense,
                gpu,
                kernels,
                cx.arena,
                &self.opts.cost,
                &spec,
                self.f16_scratch
                    .map(|b| (b, super::f16::DENSE_SCRATCH_BYTES)),
                self.f16_xscratch,
            )?;
            let word = post.or_else(|| {
                if self.direct_x() {
                    super::f16::direct_x::address(
                        self.regions,
                        self.opts.max_rows,
                        &super::f16::label_stem(&label),
                    )
                } else {
                    None
                }
            });
            let mut original = None;
            if self.opts.pdense_pair {
                if self.audit.is_some()
                    && matches!(
                        super::f16::label_stem(&spec.label).as_str(),
                        "w1" | "shared w1"
                    )
                {
                    // Audit the F32 activation with the same packed input as the real W1.
                    let mut copy = out.clone();
                    if let Some(at) = word {
                        super::f16::direct_x::bind(&mut copy, x.0, at, matrix.cols)?;
                    }
                    original = copy.pop();
                }
                super::f16::pdense::pair(gpu, kernels, &spec, &mut out, resident.is_some())?;
            }
            if let Some(at) = word {
                super::f16::direct_x::bind(&mut out, x.0, at, matrix.cols)?;
                spec.x_base = at;
            }
            if self.wide() {
                let live = self.opts.pdense_live.then_some(cx.rows);
                let cut = self.opts.gdp_beside && !cx.whole_input;
                let form = (self.opts.pdense_blocks, cut);
                super::f16::wide::apply(
                    gpu,
                    kernels,
                    &self.opts.cost,
                    &spec,
                    live,
                    form,
                    &mut out,
                )?;
            } else if self.opts.pdense_blocks && resident.is_some() {
                return Err(Error::Plan(
                    "weights in blocks need the wide products of packed activations".into(),
                ));
            }
            if let Some(original) = original {
                let mut packed = out.pop().expect("validated packed product");
                if let Stage::Work(w) = &mut packed.stage {
                    w.barrier_before = true;
                }
                out.push(original);
                out.extend(self.audit_dense(gpu, cx, &spec, word.is_some())?);
                out.push(packed);
            } else {
                out.extend(self.audit_dense(gpu, cx, &spec, word.is_some())?);
            }
            return Ok(out);
        }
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

    /// The kernels of the routed experts of a sublayer, for the routes in the route buffer.
    fn experts(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cx: &Cx<'_>,
        mats: &crate::moe_block::MoeMatrices,
        label: &str,
    ) -> Result<Experts> {
        let o = &self.opts;
        let (r, work_) = (self.regions, self.work);
        let (model, rows) = (cx.model, cx.rows);
        let ms = &model.moe;
        let es = ms.experts_shape();
        let rt = self.route_now(gpu);
        let p = cx.arena.plan().placement(mats.experts)?;
        let [seg] = p.segments.as_slice() else {
            return Err(region_err(
                "the experts of a sublayer must lie in one arena buffer",
            ));
        };
        let chunk = cx.arena.buffer(seg.chunk);
        let ep = ExpertPlan::DEFAULT;
        let shared = gpu.caps().max_shared_memory_size;
        let searched = kern2::fit(&es, ms.clamp, shared).filter(|(u, d)| {
            o.expert_kernels == kern2::ExpertKernels::Searched
                && (u.tm, u.tn, d.tm) == (o.expert.tm, o.expert.tn, o.down_tm)
        });
        let generation = kern2::ExpertGeneration {
            layout: model.expert_layout,
            slice: o.expert_slice,
        };
        if !generation.is_standard()
            && searched.is_none()
            && o.rounding != super::f16::PrefillRounding::DeviceF16
        {
            return Err(region_err(
                "an expert generation other than the standard needs the searched kernels",
            ));
        }
        let part_tiles = rt.part_tiles();
        let tile_flops = 2.0 * f64::from(o.expert.tn) * f64::from(es.hidden) * f64::from(es.latent);
        let up_bytes = f64::from(es.w2_code_offset()) * 4.0;
        let spu = o.cost.flops(tile_flops) + o.cost.bytes(up_bytes) / f64::from(o.expert.tn);
        let f16 = o.rounding == super::f16::PrefillRounding::DeviceF16;
        // The F32 expert kernels only outside the class
        // device-f16 (its route tiles may be taller than they
        // support).
        let f32_pipes = if f16 {
            None
        } else {
            let up = if let Some((u, _)) = &searched {
                kern2::up_pipeline_gen(gpu, kernels, u, &es, &generation)?
            } else {
                pipeline(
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
                )?
            };
            let dk = self.down_key(es)?;
            let down = match &searched {
                Some((_, d)) if (d.tm, d.tn) == (dk.tm, dk.tn) => {
                    kern2::down_pipeline_gen(gpu, kernels, d, &es, &generation)?
                }
                _ if !generation.is_standard() => {
                    return Err(region_err(
                        "the searched down-projection does not fit this expert generation",
                    ));
                }
                _ => pipeline(gpu, kernels, &PfKey::Down(dk))?,
            };
            Some((up, down, dk.tm))
        };
        let direct = self.opts.pair.is_some_and(super::f16::pair::Choice::direct);
        // The checks compare every tile with the sums of the pair.
        let (small, space) = o.expert_form(rows);
        let small = if small && self.audit.is_none() {
            if generation.is_standard() || self.pair != Some(true) || !direct || !f16 {
                return Err(region_err("small expert tiles need the packed pair"));
            }
            super::f16::ensure_deterministic(gpu, kernels)?;
            let vector = o.pair == Some(super::f16::pair::Choice::H128v);
            Some(super::f16::small::pipelines(
                gpu,
                kernels,
                es,
                vector,
                o.expert_lean,
                o.half_experts,
                o.expert_blocks,
            )?)
        } else {
            None
        };
        if o.expert_lean
            && (generation.is_standard()
                || self.pair != Some(true)
                || o.pair != Some(super::f16::pair::Choice::H128v))
        {
            return Err(region_err(
                "the lean expert schedule needs the pair h128v, its record and packed operands",
            ));
        }
        if o.expert_blocks
            && (generation.is_standard()
                || self.pair != Some(true)
                || o.pair != Some(super::f16::pair::Choice::H128v))
        {
            return Err(region_err(
                "expert activations in blocks need the pair h128v, its record and packed operands",
            ));
        }
        if space
            && (generation.is_standard()
                || o.small_experts
                || self.pair != Some(true)
                || o.pair != Some(super::f16::pair::Choice::H128v)
                || o.max_rows * es.top_k < super::f16::record::SPACED_PAIRS)
        {
            return Err(region_err(
                "spaced inner rows need the pair h128v, its record and packed operands, \
                 without small expert tiles",
            ));
        }
        let (up, down, up_x, down_x, spu) = match f32_pipes {
            None => {
                let v = super::f16::expert_choice(o.max_rows, o.expert_listed, o.expert_tile_rows);
                let (u, d) = if let Some(packed) = self.pair {
                    super::f16::ensure_deterministic(gpu, kernels)?;
                    let vector = o.pair == Some(super::f16::pair::Choice::H128v);
                    if let Some([up, down, ..]) = small {
                        (up, down)
                    } else if generation.is_standard() && vector {
                        super::f16::pair::vector::products(gpu, kernels, es)?
                    } else if generation.is_standard() {
                        super::f16::pair::products_variant(gpu, kernels, es, packed, direct)?
                    } else {
                        super::f16::record::pair_pipelines(
                            gpu,
                            kernels,
                            es,
                            packed,
                            direct,
                            vector,
                            super::f16::record::Form {
                                space,
                                lean: o.expert_lean,
                                half: o.half_experts,
                                blocks: o.expert_blocks,
                                compact: o.compact_experts,
                            },
                        )?
                    }
                } else if !generation.is_standard() {
                    super::f16::record::pipelines(gpu, kernels, &es, &v)?
                } else if o.expert_units {
                    super::f16::expert_pipelines_units(gpu, kernels, &es, &v)?
                } else {
                    super::f16::expert_pipelines(gpu, kernels, &es, &v)?
                };
                let t = self.pair.map_or(v.tm(), |_| super::f16::pair::TM);
                (
                    u,
                    d,
                    es.hidden.div_ceil(if direct {
                        super::f16::pair::up_tm(true)
                    } else {
                        t
                    }),
                    es.latent.div_ceil(t),
                    spu / super::f16::EXPERT_SPEEDUP,
                )
            }
            Some((up, down, dtm)) => (
                up,
                down,
                es.hidden.div_ceil(o.expert.tm),
                es.latent.div_ceil(dtm),
                spu,
            ),
        };
        // The down-projection over the listed columns: the
        // lists per route tile, then the product over them.
        let listed = match (f32_pipes.is_none(), self.f16_lists) {
            (true, Some(lb)) => {
                let v = super::f16::expert_choice(o.max_rows, o.expert_listed, o.expert_tile_rows);
                let parts = format_args!("active columns {es:?}");
                let ap = kernels.made(gpu, parts, |gpu, kernels| {
                    let (id, glsl) = super::f16::sparse::active_glsl(&es)?;
                    let spirv = kernels.compiler.spirv(&glsl)?;
                    gpu.pipeline(&id, &spirv)
                })?;
                let units = o.expert_units;
                let parts = format_args!("listed {units} {v:?} {es:?}");
                let cp = super::f16::made(gpu, kernels, parts, v.subgroup, || {
                    let source = super::f16::sparse::down_compact_glsl(&v, &es)?;
                    if units {
                        super::f16::sparse::skip_empty_units(&source)
                    } else {
                        Ok(source)
                    }
                })?;
                Some((lb, ap, cp))
            }
            _ => None,
        };
        let pack = if self.pair == Some(true) {
            let (id, source) = if o.expert_blocks {
                super::f16::pair::blocks::PACK
            } else {
                super::f16::pair::pack_source(direct)
            };
            let code = kernels.compiler.spirv(source)?;
            Some(gpu.pipeline(id, &code)?)
        } else {
            None
        };
        let mut packs = Vec::new();
        let mut ups = Vec::new();
        let mut actives = Vec::new();
        let mut downs = Vec::new();
        // Packed pairs have 4096 inner values, all of them.
        let inner = pack.map(|_| {
            super::f16::record::InnerRows::of(o.max_rows * es.top_k, space, o.compact_experts)
        });
        // The kernels take their bounds from the number of pairs, not from the buffer. Behind the
        // rows is the error flag; buffers end at a multiple of 16 bytes.
        if let Some(i) = &inner
            && gpu.buffer_bytes(self.eh)? != (i.words * 4 + 4).next_multiple_of(16)
        {
            return Err(region_err(
                "the buffer between the expert products has another size than its rows",
            ));
        }
        // Preserve the full scan, offsets, part size and costs. Only
        // suppress work whose indirect Y count is provably zero.
        let parts = if matches!(
            o.pair,
            Some(super::f16::pair::Choice::H128r | super::f16::pair::Choice::H128v)
        ) && rows < o.max_rows
        {
            rt.parts.min(
                super::f16::pair::live_tiles(rows, ms.experts, ms.top_k, o.expert.tn)
                    .div_ceil(part_tiles),
            )
        } else {
            rt.parts
        };
        for k in 0..parts {
            let mut pc = [0u32; PC_WORDS];
            pc[2] = (seg.offset / 4) as u32;
            pc[3] = es.record_words();
            pc[4] = r.rl.0 + ms.experts;
            pc[5] = r.rl.1;
            pc[6] = 0;
            pc[9] = rt.tiles();
            pc[10] = rt.pairs();
            pc[PC_UNIT_OFFSET] = k * part_tiles;
            if self.pair.is_some() {
                pc[7] = o.max_rows * es.top_k;
                pc[8] = ms.experts;
            }
            if let Some(pipe) = pack {
                packs.push(Piece::plain(
                    Stage::Indirect {
                        work: Work {
                            label: format!("{label} experts pack part {k}"),
                            pipeline: pipe,
                            buffers: [chunk, work_, self.ez, self.params, self.routeb],
                            pc,
                            x_groups: up_x,
                            max_units: part_tiles,
                            seconds_per_unit: o
                                .cost
                                .bytes(f64::from(o.expert.tn * es.latent) * 6.0),
                            weight_bytes_per_unit: 0,
                            barrier_before: k == 0,
                            count_source: 0,
                        },
                        args: self.routeb,
                        args_offset: u64::from(rt.args(k)) * 4,
                    },
                    Live::Fixed(part_tiles),
                ));
                pc[4] = 0;
                pc[11] = if self.audit.is_some() { 256 } else { 0 };
            }
            if let Some(i) = &inner {
                i.write_at(&mut pc);
            }
            ups.push(Piece::plain(
                Stage::Indirect {
                    work: Work {
                        label: format!("{label} experts up part {k}"),
                        pipeline: up,
                        buffers: [
                            chunk,
                            if pack.is_some() { self.ez } else { work_ },
                            self.eh,
                            self.params,
                            self.routeb,
                        ],
                        pc,
                        x_groups: up_x,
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
            // The class' kernel reads `h` with an explicit stride.
            pc[5] = if f16 { es.hidden } else { 0 };
            pc[9] = rt.tiles();
            pc[PC_UNIT_OFFSET] = k * part_tiles;
            if self.pair.is_some() {
                pc[7] = o.max_rows * es.top_k;
                pc[8] = ms.experts;
            }
            if let Some(i) = &inner {
                i.read_at(&mut pc);
            }
            if let Some((lb, ap, _)) = listed {
                actives.push(Piece::plain(
                    Stage::Indirect {
                        work: Work {
                            label: format!("{label} experts active columns part {k}"),
                            pipeline: ap,
                            buffers: [chunk, self.eh, self.ez, lb, self.routeb],
                            pc,
                            x_groups: down_x,
                            max_units: part_tiles,
                            seconds_per_unit: o
                                .cost
                                .bytes(f64::from(o.expert.tn * es.hidden) * 4.0),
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
            downs.push(Piece::plain(
                Stage::Indirect {
                    work: Work {
                        label: format!("{label} experts down part {k}"),
                        pipeline: listed.map_or(down, |l| l.2),
                        buffers: [
                            chunk,
                            self.eh,
                            self.ez,
                            listed.map_or(self.params, |l| l.0),
                            self.routeb,
                        ],
                        pc,
                        x_groups: down_x,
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
        if let Some([.., up, down]) = small {
            // After the pair, over the same tiles and without a barrier: a tile
            // belongs to one of the two, and they write the rows of their tiles.
            for (pieces, pipe) in [(&mut ups, up), (&mut downs, down)] {
                for i in 0..pieces.len() {
                    let mut piece = pieces[i].clone();
                    if let Stage::Indirect { work: w, .. } = &mut piece.stage {
                        w.pipeline = pipe;
                        w.label = w.label.replace("experts ", "experts small ");
                        w.barrier_before = false;
                        // A bound: at most eight of 128 rows, every weight read.
                        w.seconds_per_unit *= 0.5;
                    }
                    pieces.push(piece);
                }
            }
        }
        Ok(Experts {
            weights: (chunk, seg.offset),
            listed: listed.is_some(),
            packs,
            ups,
            actives,
            downs,
        })
    }

    /// Copies the lists of a group of rows between the attention work buffer and the place
    /// layer `index` keeps them in from one chunk to the next.
    fn kept_lists(&self, kept: BufferId, index: usize, sel: u32, topk: u32, store: bool) -> Stage {
        let bytes = u64::from(self.opts.query_batch.min(self.opts.max_rows)) * u64::from(topk) * 4;
        let place = u64::from(super::index_pick::GROUP) * u64::from(topk) * 4 * index as u64;
        let (work, there) = ((self.awb, u64::from(sel) * 4), (kept, place));
        let ((src, src_offset), (dst, dst_offset)) =
            if store { (work, there) } else { (there, work) };
        Stage::Copy {
            src,
            src_offset,
            dst,
            dst_offset,
            bytes,
        }
    }

    /// The lists of `nq` rows from `q0` that see up to `end` positions, more than
    /// [`PrefillOptions::index_long_from`]: a floor per row from the lists of earlier rows, one bit
    /// per position that may reach it, the exact selection among these
    /// ([`super::index_pick`]).
    ///
    /// Rows with too many bits get a better floor, twice at most: each time about one bit in
    /// eight stays, so a million become fewer than the room of one window. These steps are
    /// estimated in full although they mostly end at once: the plan must hold for the rows
    /// that need them ([`super::plan::RARE`]).
    ///
    /// Where that does not help, the rows get their lists from all their scores, in groups that
    /// fit the buffer of the bits. The device decides which groups run.
    #[allow(clippy::too_many_arguments)]
    fn long_selection(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        key: &PfAttnKey,
        label: &str,
        index: usize,
        (sel, bufs, pc): (u32, [BufferId; 5], [u32; PC_WORDS]),
        (end, q0, nq): (u32, u32, u32),
    ) -> Result<Vec<Piece>> {
        use super::index_coop as coarse;
        use super::index_pick::{self as pick, Kind};
        let (Some(keys), Some([scratch, union, map, floors, kept])) =
            (self.index_keys, self.index_long)
        else {
            return Err(region_err("no buffers for long rows"));
        };
        let cost = &self.opts.cost;
        let (shape, context) = (key.shape, key.context);
        let mut out = Vec::new();
        if q0 == 0 {
            out.push(copy_piece(
                self.kept_lists(kept, index, sel, shape.topk, false),
                cost,
            ));
        }
        let [_, awb, mirror, params, scores] = bufs;
        let mut from = pc;
        from[11] = 0;
        let row = f64::from(shape.idx_heads * shape.idx_dim);
        let exact = |n: u32| {
            let n = f64::from(n);
            cost.flops(2.0 * n * row) + cost.bytes(n * f64::from(shape.idx_dim) * 4.0)
        };
        let tiles = nq.div_ceil(coarse::TILE);
        let bits = cost.bytes(f64::from(end) / 8.0);
        let tile = cost.flops(2.0 * f64::from(end) * f64::from(coarse::TILE) * row)
            + cost.bytes(f64::from(end) * f64::from(shape.idx_dim) * 2.0);
        let add = |gpu: &mut Gpu,
                   kernels: &mut Kernels,
                   out: &mut Vec<Piece>,
                   name: &str,
                   source: (String, String),
                   bufs: [BufferId; 5],
                   units: u32,
                   seconds: f64|
         -> Result<()> {
            let words = kernels.compiler.spirv(&source.1)?;
            let pipe = gpu.pipeline(&source.0, &words)?;
            out.push(units_piece(
                work(
                    if name.contains("again") || name.contains("thin") {
                        format!("{label} {name} {q0}{}", super::plan::RARE)
                    } else {
                        format!("{label} {name} {q0}")
                    },
                    pipe,
                    bufs,
                    from,
                    1,
                    units,
                    seconds,
                    true,
                ),
                Live::Fixed(units),
            ));
            Ok(())
        };
        let of = |kind| pick::source(kind, shape, context);
        let lists = Kind::Union {
            lists: coarse::LISTS,
            stride: coarse::STRIDE,
        };
        let most = coarse::LISTS * shape.topk;
        add(
            gpu,
            kernels,
            &mut out,
            "index union",
            of(lists)?,
            [map, awb, mirror, params, union],
            1,
            cost.bytes(f64::from(context) / 2.0 + f64::from(most) * 8.0),
        )?;
        add(
            gpu,
            kernels,
            &mut out,
            "index floor",
            of(Kind::Floor { most })?,
            [union, awb, mirror, scratch, floors],
            nq,
            exact(most) / 8.0,
        )?;
        for again in [false, true, true] {
            if again {
                add(
                    gpu,
                    kernels,
                    &mut out,
                    "index thin",
                    of(Kind::Thin { most: coarse::MOST })?,
                    [scratch, awb, mirror, floors, scores],
                    nq,
                    bits + exact(pick::CAP) / 8.0,
                )?;
            }
            add(
                gpu,
                kernels,
                &mut out,
                if again {
                    "index lower again"
                } else {
                    "index lower"
                },
                coarse::lower_source(key, again)?,
                [keys, awb, mirror, params, floors],
                nq,
                cost.bytes(row * 4.0),
            )?;
            let (id, g) = coarse::mask_source(key, again)?;
            let pipe = super::f16::pipeline(gpu, kernels, &id, &g, 32)?;
            let name = if again {
                format!("{label} index bits again {q0}{}", super::plan::RARE)
            } else {
                format!("{label} index bits {q0}")
            };
            let mask = units_piece(
                work(
                    name,
                    pipe,
                    [floors, awb, keys, params, scores],
                    pc,
                    end.div_ceil(coarse::KEYS),
                    tiles,
                    tile,
                    true,
                ),
                Live::Fixed(tiles),
            );
            out.push(mask);
        }
        add(
            gpu,
            kernels,
            &mut out,
            "index pick",
            of(Kind::Pick { most: coarse::MOST })?,
            [scratch, awb, mirror, floors, scores],
            nq,
            bits + exact(coarse::MOST) / 8.0,
        )?;
        // The rows that still have too many: the kernels without a sieve.
        let size = coarse::rest_rows(self.opts.query_batch, context, self.opts.index_long_from);
        if size == 0 {
            return Err(region_err("no room for the scores of long rows"));
        }
        let (id, g) = of(Kind::Rest)?;
        let words = kernels.compiler.spirv(&g)?;
        let pipe = gpu.pipeline(&id, &words)?;
        let tile = REST_TILE;
        let x = end.div_ceil(super::attn::LS_SCORE_TILED);
        let mut counts = from;
        [counts[11], counts[12], counts[13], counts[14]] = [nq, x, tile, size];
        out.push(units_piece(
            work(
                format!("{label} index rest {q0}"),
                pipe,
                [scratch, awb, mirror, floors, scores],
                counts,
                1,
                1,
                cost.bytes(8192.0),
                true,
            ),
            Live::Fixed(1),
        ));
        let with = |kernel| PfAttnKey { kernel, ..*key };
        let score = build_attn(gpu, kernels, &with(PfAttnKernel::ScoreTiled(tile)))?;
        let select = build_attn(gpu, kernels, &with(PfAttnKernel::SelectScan))?;
        // Half of what the rates say; measured was a sixth.
        let per_tile = 0.5
            * (cost.flops(2.0 * f64::from(end) * f64::from(tile) * row)
                + cost.bytes(f64::from(end) * f64::from(shape.idx_dim) * 4.0));
        for g in 0..nq.div_ceil(size) {
            let n = size.min(nq - g * size);
            let mut own = pc;
            own[9] = pc[9] + g * size;
            own[10] = sel + g * size * shape.topk;
            for (name, pipeline, max_units, seconds_per_unit, second) in [
                ("scores", score, n.div_ceil(tile), per_tile, false),
                ("select", select, n, cost.bytes(f64::from(end) * 24.0), true),
            ] {
                out.push(Piece::plain(
                    Stage::Indirect {
                        work: Work {
                            label: format!("{label} rest {name} {}{}", own[9], super::plan::RARE),
                            pipeline,
                            buffers: bufs,
                            pc: own,
                            x_groups: if second { 1 } else { x },
                            max_units,
                            seconds_per_unit,
                            weight_bytes_per_unit: 0,
                            barrier_before: true,
                            count_source: 0,
                        },
                        args: floors,
                        args_offset: pick::rest_offset(g, second),
                    },
                    Live::Fixed(max_units),
                ));
            }
        }
        Ok(out)
    }

    fn capture_piece(&self, index: usize, rows: u32) -> Option<Piece> {
        let cap = self.capture?;
        let stride = u64::from(self.regions.streams.1);
        Some(copy_piece(
            Stage::Copy {
                src: self.work,
                src_offset: u64::from(self.regions.streams.0) * 4,
                dst: cap,
                dst_offset: stride * u64::from(self.opts.max_rows) * index as u64 * 4,
                bytes: stride * u64::from(rows) * 4,
            },
            &self.opts.cost,
        ))
    }

    /// Prepares one chunk: `tokens` at positions `base..base + tokens.len()`
    /// of the conversation. Appends the rows to the stores (taken back on
    /// an error here), records the submissions; nothing of the chunk has
    /// run yet.
    pub fn begin_chunk(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        state: &mut ChunkState<'_, '_>,
        base: u64,
        tokens: &[u32],
    ) -> Result<ChunkRun> {
        let (store, hidden_before) = match state.mtp.as_mut() {
            Some(m) => (Some(&mut *m.store), m.hidden_before),
            None => (None, &[][..]),
        };
        let part = ChunkPart {
            conversation: state.conversation,
            base,
            tokens,
            src_slot: state.src_slot,
            dst_slot: state.dst_slot,
            snapshots: state.snapshots,
            hidden_before,
        };
        self.begin_parts(
            gpu,
            kernels,
            model,
            state.pool,
            state.stores,
            store,
            &[part],
        )
    }

    /// Whether several conversations that end at `end` or before can share a chunk
    /// ([`Prefill::begin_parts`]): not with the copies of an audit, and with the sieve of the
    /// indexer only as far as nothing is selected.
    pub fn takes_parts(&self, end: u64) -> bool {
        let sieve = self.index_keys.is_some() && end > u64::from(self.attention.topk);
        !sieve && self.audit.is_none() && self.capture.is_none()
    }

    /// Prepares one chunk with the rows of one or more conversations, one part after the
    /// other. What works row by row, above all the experts, runs once over all rows. What
    /// follows the rows of a conversation (the convolution and the state of the GDP layers,
    /// keys, values, selection and attention) runs per part, with the kernels and the constants
    /// of a chunk of that part alone; only the place of its rows in the work buffers differs.
    /// So every row has the bits it has in a chunk of its own.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_parts(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        pool: &GdpStatePool,
        stores: &mut [&mut KvStore],
        mut mtp_store: Option<&mut KvStore>,
        parts: &[ChunkPart<'_>],
    ) -> Result<ChunkRun> {
        let t0 = std::time::Instant::now();
        let o = &self.opts;
        let end = parts.iter().map(|p| p.base + p.tokens.len() as u64).max();
        if parts.is_empty() || (parts.len() > 1 && !self.takes_parts(end.unwrap_or(0))) {
            return Err(region_err("this path reads one conversation per chunk"));
        }
        let rows: usize = parts.iter().map(|p| p.tokens.len()).sum();
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
        // Kernels over a tile of rows look a few rows ahead where others follow.
        let ahead = if parts.len() > 1 { PART_AHEAD } else { 0 };
        for p in parts {
            let n = p.tokens.len() as u64;
            if n == 0 || rows > o.max_rows || p.base + n + ahead > u64::from(o.max_context) {
                return Err(region_err(&format!(
                    "{n} of {rows} rows at position {}: at most {} rows and a context of {}",
                    p.base, o.max_rows, o.max_context
                )));
            }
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
        let table_words: usize = parts.iter().map(|p| 1 + 2 * p.snapshots.len()).sum();
        let (table_base, table_room) = if parts.len() > 1 {
            (self.part_snaps, PART_SNAPSHOT_WORDS)
        } else {
            (self.snap_base, SNAPSHOT_WORDS)
        };
        if stores.len() != attn_layers
            || (gdp_layers > 0 && (pool.shape() != &model.gdp || pool.layers() < gdp_layers))
            || table_words > table_room as usize
        {
            return Err(region_err(
                "state: stores, pool or snapshots do not match the model",
            ));
        }
        for p in parts {
            for st in stores.iter() {
                if st.len(p.conversation) != Some(p.base) {
                    return Err(region_err(&format!(
                        "a store of conversation {} does not hold {} tokens",
                        p.conversation, p.base
                    )));
                }
                if st.shape().precision != self.opts.store {
                    return Err(region_err(
                        "the prefill path was built for stores of another format",
                    ));
                }
            }
            if p.snapshots
                .iter()
                .any(|(n, slot)| *n as usize >= p.tokens.len() || *slot >= pool.slots())
            {
                return Err(region_err("snapshot row or slot out of range"));
            }
        }
        let mut segs: Vec<Seg> = Vec::with_capacity(parts.len());
        let mut tokens = Vec::with_capacity(rows as usize);
        let mut table = Vec::with_capacity(table_words);
        for p in parts {
            segs.push(Seg {
                first: tokens.len() as u32,
                rows: p.tokens.len() as u32,
                base: p.base,
                src: pool.slot_base(p.src_slot),
                dst: pool.slot_base(p.dst_slot),
                snaps: table_base + table.len() as u32,
                old: Vec::new(),
                new: Vec::new(),
                mtp: None,
                direct: None,
            });
            tokens.extend_from_slice(p.tokens);
            table.push(p.snapshots.len() as u32);
            for (n, slot) in p.snapshots {
                table.push(*n);
                table.push(pool.slot_base(*slot));
            }
        }
        if let (Some(buffer), Some(held)) = (self.pictures, &model.pictures) {
            tokens = held.upload(gpu, buffer, &tokens)?;
        }
        gpu.write_u32(self.params, u64::from(self.tokens_base), &tokens)?;
        gpu.write_u32(self.params, u64::from(table_base), &table)?;
        let mut fail: Option<Error> = None;
        for (p, seg) in parts.iter().zip(&mut segs) {
            let r = self.append_part(gpu, model, stores, mtp_store.as_deref_mut(), p, seg);
            if let Err(e) = r {
                fail = Some(e);
                break;
            }
        }
        let mut truncate_all = |stores: &mut [&mut KvStore]| {
            for p in parts {
                for st in stores.iter_mut() {
                    if st.len(p.conversation).is_some_and(|l| l > p.base) {
                        let _ = st.truncate(p.conversation, p.base);
                    }
                }
                let before = p.base.saturating_sub(1);
                if let Some(m) = mtp_store.as_deref_mut()
                    && m.len(p.conversation).is_some_and(|l| l > before)
                {
                    let _ = m.truncate(p.conversation, before);
                }
            }
        };
        if let Some(e) = fail {
            truncate_all(stores);
            return Err(e);
        }
        let fallback = match self.opts.direct_kv.then(|| self.stretches(gpu, &segs)) {
            Some(Ok(runs)) => {
                segs[0].direct = Some(runs);
                None
            }
            Some(Err(why)) => Some(why),
            None => None,
        };
        let cx = Cx {
            model,
            arena: &model.arena,
            rows,
            whole_input: false,
        };
        let result = (|| -> Result<ChunkRun> {
            let groups = self.groups(gpu, kernels, &cx, pool, &segs)?;
            gpu.note_commands(groups.iter().flat_map(|g| &g.pieces).map(|p| &p.stage));
            let mut report = ChunkReport {
                rows,
                base: parts[0].base,
                ..ChunkReport::default()
            };
            for g in &groups {
                for p in &g.pieces {
                    report.trunk_bytes += p.weight_bytes;
                    report.dense_macs += p.macs_per_row * u64::from(rows);
                }
            }
            if self.opts.direct_kv {
                let a = &self.attention;
                let kv = u64::from(self.opts.max_context) * u64::from(a.idx_dim) * 4;
                let pieces = groups.iter().flat_map(|g| &g.pieces);
                let mirror = (self.mirror, kv);
                let done = direct_kv::count(pieces, mirror, 2 * a.head_dim, fallback);
                report.direct_kv = Some(done);
            }
            // With re-planning, the first plan cuts at a quarter of the budget:
            // its first submissions run before any measurement of this chunk.
            // No more than fits the hard cap at the slowest measured rates
            // ([`Prefill::first_cut`]).
            let budget = if o.adapt {
                self.first_cut(gpu)
            } else {
                self.budget(gpu)
            };
            let planned = plan(&groups, rows, budget, o.cost.seconds_per_dispatch)?;
            report.longest_estimate_s = planned.iter().map(|p| p.est_s).fold(0.0, f64::max);
            let (planned, pending) = self.first_window(gpu, planned)?;
            report.estimates = planned.iter().chain(&pending).map(|p| p.est_s).collect();
            report.labels = adapt::labels(planned.iter().chain(&pending));
            let rec = self.record_window(gpu, planned, rows, &mut report.reused)?;
            report.prepare_s = t0.elapsed().as_secs_f64();
            report.run.record_s = rec.record_s;
            Ok(ChunkRun {
                rec,
                report,
                next: 0,
                pending,
                scales: adapt::Scales::default(),
                windows: 1,
                item_s: Vec::new(),
                before: segs[0].old.clone(),
                spans: segs.iter().map(|s| (s.base, s.rows)).collect(),
            })
        })();
        if result.is_err() {
            truncate_all(stores);
        }
        result
    }

    /// With `direct_kv`: whether the whole path takes the copies, whatever the chunk.
    fn never_direct(&self) -> Option<direct_kv::Fallback> {
        direct_kv::never(self.opts.store, self.audit.is_some())
    }

    /// Where the packing kernel finds the rows before the chunk, per attention layer; or why
    /// all layers of the chunk take the copies.
    fn stretches(
        &self,
        gpu: &Gpu,
        segs: &[Seg],
    ) -> std::result::Result<Vec<Vec<direct_kv::Run>>, direct_kv::Fallback> {
        if let Some(why) = self.never_direct() {
            return Err(why);
        }
        let [seg] = segs else {
            return Err(direct_kv::Fallback::Parts);
        };
        let words = 2 * self.attention.head_dim;
        let bytes = |b| gpu.buffer_bytes(b).ok();
        let layers = seg.old.iter();
        layers
            .map(|pages| direct_kv::stretches(pages, seg.base, words, bytes))
            .collect()
    }

    /// Room in the stores for the rows of one part, and where its earlier rows are.
    fn append_part(
        &self,
        gpu: &mut Gpu,
        model: &DeviceModel,
        stores: &mut [&mut KvStore],
        mtp_store: Option<&mut KvStore>,
        p: &ChunkPart<'_>,
        seg: &mut Seg,
    ) -> Result<()> {
        for st in stores.iter_mut() {
            seg.new
                .push(st.append_rows(gpu, p.conversation, u64::from(seg.rows))?);
            // Only now: a page shared with another conversation was replaced by a copy. The
            // other one can end while this chunk runs, and its page goes to somebody else.
            seg.old.push(st.page_runs(p.conversation, 0, p.base)?);
        }
        // The MTP rows: positions above 0, at index `position - 1` of the
        // block's store.
        let Some(m) = mtp_store else {
            return Ok(());
        };
        let d = model.desc.dim;
        if self.mtp.is_none() {
            return Err(region_err(
                "the model has no MTP block the prefill path can fill",
            ));
        }
        if m.len(p.conversation) != Some(p.base.saturating_sub(1)) {
            return Err(region_err(
                "the MTP store does not hold the rows before the chunk",
            ));
        }
        if p.base > 0 && p.hidden_before.len() != d {
            return Err(region_err("the hidden state before the chunk is missing"));
        }
        if m.shape().precision != self.opts.store {
            return Err(region_err(
                "the prefill path was built for stores of another format",
            ));
        }
        if p.base > 0 {
            let at = u64::from(self.regions.hprev) + u64::from(seg.first) * d as u64;
            gpu.write_f32(self.work, at, p.hidden_before)?;
        }
        let n = u64::from(seg.rows) - u64::from(p.base == 0);
        seg.mtp = Some(m.append_rows(gpu, p.conversation, n)?);
        Ok(())
    }

    /// Runs the next submission of a chunk; `true` once all have run.
    pub fn step_chunk(&self, gpu: &mut Gpu, run: &mut ChunkRun) -> Result<bool> {
        if run.next < run.rec.len() {
            let s = run.rec.run_one(gpu, run.next, run.report.rows)?;
            run.next += 1;
            let r = &mut run.report.run;
            r.submissions += s.submissions;
            r.dispatches += s.dispatches;
            r.seconds.extend_from_slice(&s.seconds);
            r.total_s += s.total_s;
            run.item_s.push(s.seconds.iter().sum());
        }
        if run.next >= run.rec.len() && !run.pending.is_empty() {
            self.next_window(gpu, run)?;
        }
        Ok(run.next >= run.rec.len() && run.pending.is_empty())
    }

    /// Ends a chunk whose submissions have all run: frees its programs and
    /// reads the counters of the expert kernels.
    pub fn finish_chunk(
        &self,
        gpu: &mut Gpu,
        model: &DeviceModel,
        run: ChunkRun,
    ) -> Result<ChunkReport> {
        self.learn_ran(&run);
        let ChunkRun {
            rec,
            mut report,
            next,
            pending,
            spans,
            ..
        } = run;
        let all = next >= rec.len() && pending.is_empty();
        if all {
            self.recycle_window(gpu, rec, report.rows);
        } else {
            rec.free(gpu);
        }
        if !all {
            return Err(region_err(
                "a chunk was finished before all its submissions ran",
            ));
        }
        report.run.longest_s = report.run.seconds.iter().copied().fold(0.0, f64::max);
        report.run.interruptions = report.run.submissions.saturating_sub(1);
        let es = model.moe.experts_shape();
        if self.pair.is_some() {
            for b in [self.eh, self.ez] {
                if gpu.read_u32(b, gpu.buffer_bytes(b)? / 4 - 1, 1)?[0] != 0 {
                    return Err(region_err("invalid expert tile"));
                }
            }
        }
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
        let attn_layers = self
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Attn { .. }))
            .count() as u64;
        let topk = u64::from(model.desc.attn.topk as u32);
        for (base, rows) in spans {
            for n in 0..u64::from(rows) {
                let ctx = base + n + 1;
                if ctx > topk {
                    report.selecting_rows += attn_layers;
                    report.keys_scored += ctx * attn_layers;
                }
            }
        }
        Ok(report)
    }

    /// Drops a chunk that will not be finished (its programs); the caller
    /// takes its rows back from the stores.
    pub fn abort_chunk(&self, gpu: &mut Gpu, run: ChunkRun) {
        // What ran of the aborted chunk counts as much as a finished one.
        self.learn_ran(&run);
        if let Ok(mut h) = self.history.lock() {
            h.aborts += 1;
        }
        run.rec.free(gpu);
    }

    /// Runs one chunk start to end; `hook` runs between two submissions.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        state: &mut ChunkState<'_, '_>,
        base: u64,
        tokens: &[u32],
        hook: &mut dyn FnMut(&mut Gpu, &Interruption) -> Result<()>,
    ) -> Result<ChunkReport> {
        let started = std::time::Instant::now();
        let mut run = self.begin_chunk(gpu, kernels, model, state, base, tokens)?;
        let mut hook_s = 0.0;
        let result = (|| -> Result<()> {
            loop {
                if self.step_chunk(gpu, &mut run)? {
                    return Ok(());
                }
                let h = std::time::Instant::now();
                hook(
                    gpu,
                    &Interruption {
                        done: run.done(),
                        total: run.submissions(),
                        next: run.rec.label(run.next).to_string(),
                        elapsed_s: started.elapsed().as_secs_f64() - hook_s,
                    },
                )?;
                hook_s += h.elapsed().as_secs_f64();
            }
        })();
        if let Err(e) = result {
            self.abort_chunk(gpu, run);
            for st in state.stores.iter_mut() {
                let _ = st.truncate(state.conversation, base);
            }
            return Err(e);
        }
        let mut report = self.finish_chunk(gpu, model, run)?;
        report.run.hook_s = hook_s;
        Ok(report)
    }

    /// Starts reading a prompt: `tokens` at positions `base..` of
    /// `conversation`, GDP state from `src_slot` into `dst_slot`, snapshots
    /// after the given absolute positions into the given slots. With
    /// `keep_hidden` the final hidden state of every row is kept, otherwise
    /// only that of the last row (and of the snapshot rows).
    #[allow(clippy::too_many_arguments)]
    pub fn start_prompt(
        &self,
        conversation: u64,
        base: u64,
        tokens: &[u32],
        src_slot: u32,
        dst_slot: u32,
        snapshots: &[(u64, u32)],
        chunk_rows: u32,
        keep_hidden: bool,
    ) -> PromptRun {
        self.start_prompt_mtp(
            conversation,
            base,
            tokens,
            src_slot,
            dst_slot,
            snapshots,
            chunk_rows,
            keep_hidden,
            None,
        )
    }

    /// As [`Prefill::start_prompt`]; with `mtp_before` (the final hidden
    /// state of the position before the prompt, empty at position 0) the
    /// rows of the MTP block are filled too ([`Prefill::prompt_step`] then
    /// needs the block's store).
    #[allow(clippy::too_many_arguments)]
    pub fn start_prompt_mtp(
        &self,
        conversation: u64,
        base: u64,
        tokens: &[u32],
        src_slot: u32,
        dst_slot: u32,
        snapshots: &[(u64, u32)],
        chunk_rows: u32,
        keep_hidden: bool,
        mtp_before: Option<&[f32]>,
    ) -> PromptRun {
        PromptRun {
            conversation,
            base,
            tokens: tokens.to_vec(),
            done: 0,
            chunk_rows: chunk_rows.clamp(1, self.opts.max_rows) as usize,
            tail_rows: self
                .opts
                .tail_rows
                .min(self.opts.max_rows.saturating_sub(chunk_rows)) as usize,
            src: src_slot,
            dst: dst_slot,
            snapshots: snapshots.to_vec(),
            current: None,
            reports: Vec::new(),
            hidden: Vec::new(),
            keep_hidden,
            snapshot_hidden: Vec::new(),
            mtp: mtp_before.is_some(),
            prev_hidden: mtp_before.map(<[f32]>::to_vec).unwrap_or_default(),
        }
    }

    /// Begins the next chunk of a prompt if none runs and rows are left
    /// (records its submissions; runs none of them). `true` if it began one.
    /// [`Prefill::prompt_step`] does this itself; calling it first makes the
    /// recording a step of its own.
    #[allow(clippy::too_many_arguments)]
    pub fn prompt_begin(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        pool: &GdpStatePool,
        stores: &mut [&mut KvStore],
        mtp_store: Option<&mut KvStore>,
        run: &mut PromptRun,
    ) -> Result<bool> {
        if run.current.is_some() || run.done >= run.tokens.len() {
            return Ok(false);
        }
        if run.mtp && mtp_store.is_none() {
            return Err(region_err("the MTP rows need the block's store"));
        }
        let first = run.base + run.done as u64;
        let n = chunk_len(run.tokens.len() - run.done, run.chunk_rows, run.tail_rows);
        let snaps: Vec<(u32, u32)> = run
            .snapshots
            .iter()
            .filter(|(pos, _)| *pos >= first && *pos < first + n as u64)
            .map(|(pos, slot)| ((*pos - first) as u32, *slot))
            .collect();
        let mut st = ChunkState {
            pool,
            src_slot: run.src,
            dst_slot: run.dst,
            snapshots: &snaps,
            stores,
            conversation: run.conversation,
            mtp: match (run.mtp, mtp_store) {
                (true, Some(store)) => Some(MtpChunk {
                    store,
                    hidden_before: &run.prev_hidden,
                }),
                _ => None,
            },
        };
        let chunk = &run.tokens[run.done..run.done + n];
        run.current = Some(self.begin_chunk(gpu, kernels, model, &mut st, first, chunk)?);
        Ok(true)
    }

    /// One step of a prompt: starts the next chunk if none runs, runs one
    /// submission, ends the chunk after its last one. `true` once the whole
    /// prompt is in. Between two steps the device is free for other work,
    /// as long as it leaves this conversation, the slots and the work
    /// buffers of this [`Prefill`] alone.
    #[allow(clippy::too_many_arguments)]
    pub fn prompt_step(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &DeviceModel,
        pool: &GdpStatePool,
        stores: &mut [&mut KvStore],
        mtp_store: Option<&mut KvStore>,
        run: &mut PromptRun,
    ) -> Result<bool> {
        if run.done >= run.tokens.len() {
            return Ok(true);
        }
        let d = model.desc.dim;
        self.prompt_begin(gpu, kernels, model, pool, stores, mtp_store, run)?;

        let Some(cur) = run.current.as_mut() else {
            return Err(region_err("prompt: no chunk"));
        };
        if !self.step_chunk(gpu, cur)? {
            return Ok(false);
        }
        let Some(cur) = run.current.take() else {
            return Err(region_err("prompt: no chunk"));
        };
        let rows = cur.report.rows as usize;
        let first = cur.report.base;
        let report = self.finish_chunk(gpu, model, cur)?;
        if run.keep_hidden {
            run.hidden.extend(self.hidden(gpu, rows as u32)?);
        } else {
            run.hidden = gpu.read_f32(
                self.work,
                u64::from(self.regions.hidden_out) + ((rows - 1) * d) as u64,
                d,
            )?;
        }
        for (pos, _) in &run.snapshots {
            if *pos >= first && *pos < first + rows as u64 {
                let n = (*pos - first) as usize;
                let h = gpu.read_f32(
                    self.work,
                    u64::from(self.regions.hidden_out) + (n * d) as u64,
                    d,
                )?;
                run.snapshot_hidden.push((*pos, h));
            }
        }
        run.prev_hidden = run.hidden[run.hidden.len() - d..].to_vec();
        run.reports.push(report);
        run.done += rows;
        run.src = run.dst;
        Ok(run.done >= run.tokens.len())
    }

    /// Ends a prompt that will not be finished: drops the running chunk and
    /// takes every row of the prompt back from the stores.
    pub fn abort_prompt(
        &self,
        gpu: &mut Gpu,
        stores: &mut [&mut KvStore],
        mtp_store: Option<&mut KvStore>,
        run: &mut PromptRun,
    ) {
        if let Some(c) = run.current.take() {
            self.abort_chunk(gpu, c);
        }
        for st in stores.iter_mut() {
            if st.len(run.conversation).is_some_and(|l| l > run.base) {
                let _ = st.truncate(run.conversation, run.base);
            }
        }
        let before = run.base.saturating_sub(1);
        if run.mtp
            && let Some(m) = mtp_store
            && m.len(run.conversation).is_some_and(|l| l > before)
        {
            let _ = m.truncate(run.conversation, before);
        }
    }

    /// Drops the running chunk of a prompt (its programs), if one runs; the
    /// stores are left as they are.
    pub fn drop_chunk(&self, gpu: &mut Gpu, run: &mut PromptRun) {
        if let Some(c) = run.current.take() {
            self.abort_chunk(gpu, c);
        }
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
        let mut refs: Vec<&mut KvStore> = stores.iter_mut().collect();
        let mut run = self.start_prompt(
            conversation,
            base,
            tokens,
            src_slot,
            dst_slot,
            snapshots,
            chunk_rows,
            false,
        );
        let started = std::time::Instant::now();
        let mut hook_s = 0.0;
        loop {
            match self.prompt_step(gpu, kernels, model, pool, &mut refs, None, &mut run) {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => {
                    self.abort_prompt(gpu, &mut refs, None, &mut run);
                    return Err(e);
                }
            }
            // Between two submissions of a chunk (as one chunk alone would).
            let Some((done, total, next)) = run.chunk_progress() else {
                continue;
            };
            let h = std::time::Instant::now();
            let r = hook(
                gpu,
                &Interruption {
                    done,
                    total,
                    next,
                    elapsed_s: started.elapsed().as_secs_f64() - hook_s,
                },
            );
            hook_s += h.elapsed().as_secs_f64();
            if let Err(e) = r {
                self.abort_prompt(gpu, &mut refs, None, &mut run);
                return Err(e);
            }
        }
        Ok(run.reports)
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn groups(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cx: &Cx<'_>,
        pool: &GdpStatePool,
        segs: &[Seg],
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
        let direct = self.direct_x();
        if direct
            && !(o.pdense_next
                && o.pstream
                && o.ppair
                && o.pdense_pair
                && o.pdense_resident
                && o.pdense == Some("mixed")
                && !o.pmix
                && d == 3072
                && ns == 3
                && o.rounding == super::f16::PrefillRounding::DeviceF16)
        {
            return Err(region_err("pdense_x incompatible configuration"));
        }
        if o.pdense_wide && !o.pdense_x {
            return Err(region_err("pdense_wide requires pdense_x"));
        }
        let pair_read = self.capture.is_none() && d == 3072 && ns == 3 && o.ppair;
        let mix_norm = self.capture.is_none() && o.strict && o.pmix;
        let fuse_stream = self.capture.is_none() && d == 3072 && ns == 3 && o.pstream;
        let next_up = fuse_stream && o.pdense_next && (direct || self.audit.is_none());
        // A pending write must update the streams before either consumer reads.
        // The router and mixer must agree on who owns the second read.
        let pending_at = |index: usize| {
            next_up
                && matches!(
                    index.checked_sub(1).and_then(|j| self.steps.get(j)),
                    Some(Step::MoePost { .. })
                )
        };
        let paired_at = |index: usize| {
            pair_read
                && (direct || !pending_at(index))
                && matches!(self.steps.get(index), Some(Step::MoePre { .. }))
                && matches!(
                    self.steps.get(index + 1),
                    Some(Step::Gdp { .. } | Step::Attn { .. })
                )
        };
        let halves = o.half_streams;
        if (halves || o.half_gdp) && !direct {
            return Err(region_err("halves between kernels need packed operands"));
        }
        // The output of a sublayer for the kernel that adds it to the streams.
        // Not that of a dense layer, see [`super::half::Update`].
        let (store, ustride) = if halves {
            (PfEpilogue::StoreHalf { rows: d }, d / 2)
        } else {
            (PfEpilogue::Store, r.update.1)
        };
        // Experts whose first product runs beside the mixer in front of them.
        let mut early: Option<Experts> = None;
        for (i, step) in self.steps.iter().enumerate() {
            let pending = halves.then(|| match i.checked_sub(1).and_then(|j| self.steps.get(j)) {
                Some(Step::MoePost { .. }) => super::half::Update::Two,
                Some(Step::Dense { .. }) => super::half::Update::Whole,
                _ => super::half::Update::One,
            });
            // Exactly the first trunk read following an eligible up projection.
            let after_up = |gpu: &mut Gpu, kernels: &mut Kernels, dest, read, label: &str| {
                if direct {
                    let write = match i.checked_sub(1).and_then(|j| self.steps.get(j)) {
                        Some(Step::MoePost { moe, .. }) => Some((self.moe[*moe].write, true)),
                        // With halves no product writes the streams, so its reader does.
                        Some(
                            Step::Gdp { write, .. }
                            | Step::Attn { write, .. }
                            | Step::Dense { write, .. },
                        ) if halves => Some((*write, false)),
                        _ => None,
                    };
                    let (second, attn) = match step {
                        Step::MoePre { .. } => match self.steps.get(i + 1) {
                            Some(Step::Gdp { read, .. }) => (Some(*read), false),
                            Some(Step::Attn { read, .. }) => (Some(*read), true),
                            _ => return Err(region_err("packed router missing next mixer")),
                        },
                        Step::Gdp { .. } => (None, false),
                        Step::Attn { .. } => (None, true),
                        _ => return Err(region_err("unexpected packed reader")),
                    };
                    return super::f16::direct_x::read(
                        gpu,
                        kernels,
                        r,
                        work_,
                        self.params,
                        o.max_rows,
                        &o.cost,
                        label,
                        eps,
                        read,
                        second,
                        write,
                        attn,
                        false,
                        pending,
                    );
                }
                if next_up
                    && let Some(Step::MoePost { moe, .. }) =
                        i.checked_sub(1).and_then(|j| self.steps.get(j))
                {
                    return super::gdpseq::eight::stream::piece(
                        gpu,
                        kernels,
                        label,
                        eps,
                        work_,
                        self.params,
                        r.streams,
                        dest,
                        r.update,
                        read,
                        self.moe[*moe].write,
                        o.max_rows,
                        &o.cost,
                        Some(r.shared),
                        true,
                    );
                }
                self.read_piece(gpu, kernels, d, ns, eps, r.streams, dest, read, label)
            };
            let mixer_tail = || {
                fuse_stream
                    && matches!(
                        self.steps.get(i + 1),
                        Some(Step::Dense { .. } | Step::MoePost { .. })
                    )
            };
            let ff_read = |gpu: &mut Gpu, kernels: &mut Kernels, read: u32, label: &str| {
                if direct {
                    let write = match i.checked_sub(1).and_then(|j| self.steps.get(j)) {
                        Some(Step::Gdp { write, .. } | Step::Attn { write, .. }) => {
                            Some((*write, false))
                        }
                        _ => None,
                    };
                    return super::f16::direct_x::read(
                        gpu,
                        kernels,
                        r,
                        work_,
                        self.params,
                        o.max_rows,
                        &o.cost,
                        label,
                        eps,
                        read,
                        None,
                        write,
                        false,
                        false,
                        pending,
                    );
                }
                if fuse_stream
                    && let Some(Step::Gdp { write, .. } | Step::Attn { write, .. }) =
                        i.checked_sub(1).and_then(|j| self.steps.get(j))
                {
                    return super::gdpseq::eight::stream::piece(
                        gpu,
                        kernels,
                        label,
                        eps,
                        work_,
                        self.params,
                        r.streams,
                        r.read,
                        r.update,
                        read,
                        *write,
                        o.max_rows,
                        &o.cost,
                        None,
                        false,
                    );
                }
                self.read_piece(
                    gpu,
                    kernels,
                    d,
                    ns,
                    eps,
                    r.streams,
                    r.read,
                    read,
                    &format!("{label} read"),
                )
            };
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
                    let key = TrunkKey::Embed {
                        d,
                        streams: ns,
                        pictures: self.pictures.is_some(),
                    };
                    let pipe = if halves {
                        super::half::pipeline(gpu, kernels, format_args!("{key:?}"), || {
                            super::half::embed((key.id(), key.glsl()?))
                        })?
                    } else {
                        crate::trunk::pipeline(gpu, kernels, &key)?
                    };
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
                                self.pictures.unwrap_or(self.params),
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
                    // The router uses z, not read. No stream changes until the mixer.
                    if !direct
                        && paired_at(i)
                        && let Some(Step::Gdp { read, .. } | Step::Attn { read, .. }) =
                            self.steps.get(i + 1)
                    {
                        let pipe = crate::trunk::pipeline(
                            gpu,
                            kernels,
                            &TrunkKey::ReadPair {
                                d,
                                streams: ns,
                                eps_bits: eps.to_bits(),
                            },
                        )?;
                        let pc = [
                            0,
                            r.streams.0,
                            r.streams.1,
                            r.z.0,
                            r.z.1,
                            mb.shortcut,
                            r.read.0,
                            r.read.1,
                            *read,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        pieces.push(Piece::plain(
                            work(
                                format!("{label} paired read"),
                                pipe,
                                [self.params, work_, work_, self.params, self.params],
                                pc,
                                1,
                                o.max_rows,
                                o.cost.bytes(f64::from((ns + 4) * d) * 4.),
                                true,
                            ),
                            Live::Rows,
                        ));
                    } else {
                        pieces.push(after_up(
                            gpu,
                            kernels,
                            r.z,
                            mb.shortcut,
                            &format!("{label} shortcut read"),
                        )?);
                    }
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
                    let rt = self.route_now(gpu);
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
                    let f16 = o.rounding == super::f16::PrefillRounding::DeviceF16;
                    let up_x = if self.pair.is_some() {
                        ms.hidden
                            / super::f16::pair::up_tm(
                                self.opts.pair.is_some_and(super::f16::pair::Choice::direct),
                            )
                    } else if f16 {
                        ms.hidden.div_ceil(
                            super::f16::expert_choice(
                                o.max_rows,
                                o.expert_listed,
                                o.expert_tile_rows,
                            )
                            .tm(),
                        )
                    } else {
                        ms.hidden.div_ceil(o.expert.tm)
                    };
                    let down_x = if self.pair.is_some() {
                        ms.latent / super::f16::pair::TM
                    } else if f16 {
                        ms.latent.div_ceil(
                            super::f16::expert_choice(
                                o.max_rows,
                                o.expert_listed,
                                o.expert_tile_rows,
                            )
                            .tm(),
                        )
                    } else {
                        ms.latent.div_ceil(self.down_key(ms.experts_shape())?.tm)
                    };
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::RouteScan {
                            experts: ms.experts,
                            tile_rows: o.expert.tn,
                            up_x,
                            down_x,
                        },
                    )?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[4] = 0;
                    pc[5] = o.max_rows;
                    pc[6] = rt.mix_words();
                    pc[7] = ms.top_k;
                    pc[8] = rt.parts;
                    pc[9] = rt.part_tiles();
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
                    pieces.push(copy_piece(
                        Stage::Copy {
                            src: self.routeb,
                            src_offset: u64::from(rt.stats()) * 4,
                            dst: self.stats,
                            dst_offset: *moe as u64 * 16,
                            bytes: 16,
                        },
                        &self.opts.cost,
                    ));
                    let pipe = pipeline(
                        gpu,
                        kernels,
                        &PfKey::RoutePlace {
                            experts: ms.experts,
                            top_k: ms.top_k,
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
                    if !i.checked_sub(1).is_some_and(paired_at) {
                        pieces.push(after_up(
                            gpu,
                            kernels,
                            r.read,
                            *read,
                            &format!("{label} read"),
                        )?);
                    }
                    // The routed experts read the streams before this layer writes them.
                    if o.experts_beside
                        && segs.len() == 1
                        && self.wide()
                        && o.pgdp_fold
                        && !o.pgdp8
                        && self.audit.is_none()
                        && let Some(Step::MoePost { block, .. }) = self.steps.get(i + 1)
                        && let Some((q, DeviceFfn::Moe { mats, .. })) = &model.blocks[*block].ffn
                    {
                        let mut e = self.experts(gpu, kernels, cx, mats, &format!("layers.{q}"))?;
                        if !e.packs.is_empty() && e.actives.is_empty() {
                            // Before the input product: that one writes the buffer they read.
                            pieces.append(&mut e.packs);
                            early = Some(e);
                            kernels.early_prompt_layers += 1;
                        }
                    }
                    let cx = &Cx {
                        whole_input: early.is_some(),
                        ..*cx
                    };
                    let raw = if o.half_gdp {
                        PfEpilogue::StoreHalf {
                            rows: super::half::gdp_halves(&g),
                        }
                    } else {
                        PfEpilogue::Store
                    };
                    let input = self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} projections"),
                        *proj,
                        raw,
                        (work_, r.read.0, r.read.1),
                        (work_, r.proj.0, r.proj.1),
                        [0; 5],
                    )?;
                    // Steps a stretch of rows apart, if the chunk is long enough.
                    let lag = (o.gdp_beside
                        && early.is_none()
                        && segs.len() == 1
                        && self.wide()
                        && o.pgdp_fold
                        && !o.pgdp8
                        && self.audit.is_none()
                        && g == moe_twin::trunk::GdpShape::NANO
                        && input.len() == 1)
                        .then(|| super::gdplag::stretches(rows))
                        .flatten();
                    let input = if lag.is_some() {
                        input
                    } else {
                        pieces.extend(input);
                        Vec::new()
                    };
                    let tall = super::f16::wide::choose(
                        "projections",
                        proj.rows,
                        proj.cols,
                        o.pdense_blocks,
                        o.gdp_beside && early.is_none(),
                    )
                    .map(|form| (form, proj.format, proj.cols));
                    // The convolution over the rows; a row-parallel plan
                    // keeps its edges in the read-out and inner-value
                    // regions (adjacent), which nothing reads before the
                    // GDP state writes the read-out.
                    let edge_end =
                        u64::from(r.hidden.0) + u64::from(r.hidden.1) * u64::from(o.max_rows);
                    let gated_end =
                        u64::from(r.gated.0) + u64::from(r.gated.1) * u64::from(o.max_rows);
                    // Parts before the last have their read-out in `gated` already.
                    let edge =
                        if gated_end == u64::from(r.hidden.0) && segs.len() == 1 && lag.is_none() {
                            (r.gated.0, edge_end - u64::from(r.gated.0))
                        } else {
                            (r.hidden.0, edge_end - u64::from(r.hidden.0))
                        };
                    let mut packed_post = false;
                    // The rows of a conversation follow each other; those of two do not.
                    for seg in segs {
                        let rows = seg.rows;
                        let at = |(base, stride): (u32, u32)| (base + seg.first * stride, stride);
                        let (proj, gated, norms) = (at(r.proj), at(r.gated), at(r.gdp_norms));
                        let mut own: Vec<Piece> = Vec::new();
                        {
                            let pieces = &mut own;
                            let cat = super::gdpconv::ConvStages {
                                pool: pool.buffer,
                                work: work_,
                                params: self.params,
                                proj,
                                taps: *taps,
                                src_slot: seg.src,
                                dst_slot: seg.dst,
                                snap_base: seg.snaps,
                                window: pool.window_offset(*layer),
                                edge,
                                rows,
                            };
                            let eight = o.pgdp8;
                            let fold = o.pgdp_fold && !eight;
                            if fold {
                                pieces.extend(super::gdpseq::fold::pieces(
                                    gpu,
                                    kernels,
                                    &label,
                                    g,
                                    super::gdpseq::fold::FoldPlan::DEFAULT,
                                    &cat,
                                    *sbase,
                                    &o.cost,
                                    o.half_gdp,
                                )?);
                            } else if !eight {
                                pieces.extend(super::gdpconv::conv_pieces(
                                    gpu, kernels, &label, g, o.gdp_conv, &cat, &o.cost,
                                )?);
                            }
                            let seq_plan = match o.gdp_kernel.resolve(gpu.caps(), rows) {
                                _ if fold => {
                                    let p = super::gdpseq::PLAN_L4_G8_AHEAD;
                                    if super::gdpseq::usable(p, &g) != p {
                                        return Err(Error::Missing(
                                            "folded GDP preparation needs subgroup quads".into(),
                                        ));
                                    }
                                    Some(p)
                                }
                                GdpKernel::Seq(p) => Some(super::gdpseq::usable(p, &g)),
                                GdpKernel::Head | GdpKernel::Auto => None,
                            };
                            // The profile's rate holds for the profile's plans only.
                            let speedup = match o.gdp_kernel {
                                GdpKernel::Auto => {
                                    super::gdpseq::profile(gpu.caps()).map(|p| p.state_speedup)
                                }
                                _ => None,
                            };
                            if eight {
                                pieces.push(super::gdpseq::eight::piece(
                                    gpu,
                                    kernels,
                                    &label,
                                    g,
                                    eps,
                                    &cat,
                                    *sbase,
                                    pool.z_offset(*layer),
                                    gated,
                                    &o.cost,
                                )?);
                            } else if let Some(plan) = seq_plan {
                                let at = super::gdpseq::SeqStages {
                                    pool: pool.buffer,
                                    work: work_,
                                    params: self.params,
                                    proj,
                                    norms,
                                    gated,
                                    params_base: *sbase,
                                    src_slot: seg.src,
                                    dst_slot: seg.dst,
                                    z_offset: pool.z_offset(*layer),
                                    snap_base: seg.snaps,
                                    rows,
                                    max_rows: o.max_rows,
                                    speedup,
                                    half: o.half_gdp,
                                };
                                let mut stages = super::gdpseq::seq_pieces(
                                    gpu, kernels, &label, g, eps, plan, &at, &o.cost,
                                )?;
                                if fold {
                                    // The projections are prepared already.
                                    match &stages[0].stage {
                                        Stage::Work(w) if w.label.ends_with(" pack") => {
                                            stages.remove(0)
                                        }
                                        _ => return Err(region_err("missing GDP preparation")),
                                    };
                                }
                                pieces.extend(stages);
                            } else {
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
                                        split: o.gdp_split,
                                    },
                                )?;
                                if o.gdp_split {
                                    let prep = pipeline(
                                        gpu,
                                        kernels,
                                        &PfKey::GdpPrep {
                                            heads: g.heads,
                                            key_dim: g.key_dim,
                                            value_dim: g.value_dim,
                                            steps: g.steps,
                                        },
                                    )?;
                                    let mut pc = [0u32; PC_WORDS];
                                    pc[1] = proj.0;
                                    pc[2] = proj.1;
                                    pc[12] = norms.0;
                                    pc[13] = norms.1;
                                    pieces.push(units_piece(
                                        work(
                                            format!("{label} norms"),
                                            prep,
                                            [work_, work_, work_, self.params, self.params],
                                            pc,
                                            g.heads,
                                            o.max_rows,
                                            o.cost.bytes(f64::from(g.proj_rows()) * 4.0),
                                            true,
                                        ),
                                        Live::Rows,
                                    ));
                                }
                                let mut pc = [0u32; PC_WORDS];
                                pc[1] = proj.0;
                                pc[2] = proj.1;
                                pc[3] = *sbase;
                                pc[4] = seg.src;
                                pc[5] = pool.z_offset(*layer);
                                pc[6] = gated.0;
                                pc[7] = gated.1;
                                pc[8] = seg.dst;
                                pc[9] = seg.snaps;
                                pc[10] = 0;
                                pc[11] = rows;
                                pc[12] = norms.0;
                                pc[13] = norms.1;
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
                                if o.gdp_split {
                                    let post = pipeline(
                                        gpu,
                                        kernels,
                                        &PfKey::GdpPost {
                                            heads: g.heads,
                                            value_dim: g.value_dim,
                                            eps_bits: eps.to_bits(),
                                        },
                                    )?;
                                    let mut pc = [0u32; PC_WORDS];
                                    pc[3] = *sbase;
                                    pc[6] = gated.0;
                                    pc[7] = gated.1;
                                    pieces.push(units_piece(
                                        work(
                                            format!("{label} read-out norm"),
                                            post,
                                            [work_, work_, work_, self.params, self.params],
                                            pc,
                                            g.heads,
                                            o.max_rows,
                                            o.cost.bytes(f64::from(g.gate_len()) * 8.0),
                                            true,
                                        ),
                                        Live::Rows,
                                    ));
                                }
                            }
                            if let (Some(cut), [whole]) = (&lag, &input[..]) {
                                let [edges, fold, state, post] = gdp_steps(std::mem::take(pieces))?;
                                let spec =
                                    tall.ok_or_else(|| region_err("no tall input product"))?;
                                let live = o.pdense_live;
                                pieces.extend(super::gdplag::pieces(
                                    rows,
                                    cut,
                                    |at| {
                                        super::f16::wide::stretch(
                                            gpu, kernels, spec, &raw, live, whole, at,
                                        )
                                    },
                                    [&edges, &fold, &state],
                                )?);
                                pieces.push(post);
                            } else if let Some(e) = &mut early {
                                // The state leaves most of the device idle, and the first product
                                // of the experts takes much longer. State first: a device starts
                                // groups in order.
                                let [edges, fold, state, post] = gdp_steps(std::mem::take(pieces))?;
                                let mut ups = std::mem::take(&mut e.ups);
                                let rest = ups.split_off(ups.len() / 3);
                                pieces.push(edges);
                                pieces.extend(super::ops::beside(vec![fold], ups));
                                pieces.extend(super::ops::beside(vec![state], rest));
                                pieces.push(post);
                            }
                            // The input of projections is dead. Keep GDP norm output
                            // there so no writer can race an unconsumed raw value.
                            packed_post = direct && !eight && (seq_plan.is_some() || o.gdp_split);
                            if packed_post {
                                let key = PfKey::GdpPost {
                                    heads: g.heads,
                                    value_dim: g.value_dim,
                                    eps_bits: eps.to_bits(),
                                };
                                let Some(Stage::Work(post)) =
                                    pieces.last_mut().map(|p| &mut p.stage)
                                else {
                                    return Err(region_err("missing GDP post"));
                                };
                                if !post.label.ends_with(" read-out norm")
                                    || g.value_dim != 64
                                    || g.heads != 24
                                {
                                    return Err(region_err("invalid GDP post"));
                                }
                                post.pipeline = super::f16::direct_x::post_pipe(
                                    gpu,
                                    kernels,
                                    format_args!("{key:?}"),
                                    || Ok((key.id(), key.glsl()?)),
                                )?;
                                // Two halves per word.
                                post.pc[12] = r.read.0 + seg.first * gated.1 / 2;
                            }
                        }
                        pieces.extend(of_part(own, rows));
                    }
                    pieces.extend(self.prod_at(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} output"),
                        *wo,
                        if halves || mixer_tail() {
                            store
                        } else {
                            PfEpilogue::Write {
                                streams: ns,
                                d,
                                store_update: true,
                            }
                        },
                        (work_, r.gated.0, r.gated.1),
                        (work_, r.update.0, ustride),
                        [*write, r.streams.0, r.streams.1, 0, 0],
                        packed_post.then_some(r.read.0),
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
                    // With several parts the mirror holds one after the other.
                    let single = segs.len() == 1;
                    if single {
                        pieces.extend(self.move_runs(
                            gpu,
                            kernels,
                            &ash,
                            &segs[0].old[*index],
                            0,
                            false,
                            segs[0].direct.is_none(),
                        )?);
                    }
                    if !i.checked_sub(1).is_some_and(paired_at) {
                        pieces.push(after_up(
                            gpu,
                            kernels,
                            r.read,
                            *read,
                            &format!("{label} read"),
                        )?);
                    }
                    let topk = u64::from(ash.topk);
                    let ends = |s: &Seg| s.base + u64::from(s.rows);
                    let selecting = segs.iter().any(|s| ends(s) > topk);
                    let aw = self.aw;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = r.read.0;
                    pc[2] = r.read.1;
                    pc[3] = aw.qkv;
                    pc[4] = aw.qi;
                    pc[5] = segs[0].base as u32;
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
                        let prep = akey(PfAttnKernel::Prep);
                        let pipe = if direct {
                            super::f16::direct_x::post_pipe(
                                gpu,
                                kernels,
                                format_args!("{prep:?}"),
                                || Ok((prep.id(), prep.glsl()?)),
                            )?
                        } else {
                            build_attn(gpu, kernels, &prep)?
                        };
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
                        pieces.extend(self.prod_at(
                            gpu,
                            kernels,
                            cx,
                            format!("{label} indexer queries"),
                            mref(at.idx_q),
                            PfEpilogue::Store,
                            (self.awb, aw.xq, d),
                            (self.awb, aw.qi, ash.idx_heads * ash.idx_dim),
                            [0; 5],
                            direct.then_some(aw.xq),
                        )?);
                    }
                    let packed_divide = if direct && let Some((key, _, _)) = &self.union {
                        Some(super::f16::direct_x::post_pipe(
                            gpu,
                            kernels,
                            format_args!("{key:?}"),
                            || key.norm_glsl(),
                        )?)
                    } else {
                        None
                    };
                    let shift = [
                        (1, r.read.1),
                        (3, k0.qkv_stride()),
                        (4, ash.idx_heads * di),
                        (7, 8),
                        (12, ash.heads * ash.head_dim),
                        (13, k0.ikw_stride()),
                        (14, d),
                    ];
                    let front = pc;
                    for seg in segs {
                        if !single {
                            pieces.extend(self.move_runs(
                                gpu,
                                kernels,
                                &ash,
                                &seg.old[*index],
                                0,
                                false,
                                true,
                            )?);
                        }
                        let (rows, selecting) = (seg.rows, ends(seg) > topk);
                        let mut pc = front;
                        pc[5] = seg.base as u32;
                        for (word, stride) in shift {
                            pc[word] += seg.first * stride;
                        }
                        let mut own: Vec<Piece> = Vec::new();
                        {
                            let pieces = &mut own;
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
                            if o.store.packed() {
                                let mut pc = pc;
                                pc[1] = u32::from(selecting);
                                let key = PfAttnKey {
                                    context: 1,
                                    ..akey(PfAttnKernel::Round(o.store))
                                };
                                let pipe = build_attn(gpu, kernels, &key)?;
                                pieces.push(units_piece(
                                    work(
                                        format!("{label} round"),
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
                            }
                            let qb = o.query_batch.min(o.max_rows);
                            let tile = o.indexer_tile;
                            let score_pipe = build_attn(
                                gpu,
                                kernels,
                                &akey(if tile > 0 {
                                    PfAttnKernel::ScoreTiled(tile)
                                } else {
                                    PfAttnKernel::Score
                                }),
                            )?;
                            // The round-4 kernels: same positions and bits as
                            // `Select` and `Chunk`, faster on the target device.
                            let select_pipe =
                                build_attn(gpu, kernels, &akey(PfAttnKernel::SelectScan))?;
                            let chunk_pipe = build_attn(
                                gpu,
                                kernels,
                                &akey(if self.opts.attn_tile_rows > 1 {
                                    PfAttnKernel::ChunkKloopTiled(self.opts.attn_tile_rows)
                                } else {
                                    PfAttnKernel::ChunkKloop
                                }),
                            )?;
                            let sum_pipe = build_attn(gpu, kernels, &akey(PfAttnKernel::Sum))?;
                            let union_pipes = match &self.union {
                                Some((key, _, products)) => {
                                    Some(super::f16::attn::pipelines(gpu, kernels, key, products)?)
                                }
                                None => None,
                            };
                            let mut score_bufs = bufs;
                            let mut score_pipe = score_pipe;
                            if selecting
                                && tile > 0
                                && let Some((key, buffers, products)) = &self.union
                                && super::f16::attn::packed_index::enabled(*products)
                            {
                                let (pack, score) = super::f16::attn::packed_index::prepare(
                                    gpu,
                                    kernels,
                                    key,
                                    &akey(PfAttnKernel::ScoreTiled(tile)),
                                    buffers,
                                    bufs,
                                    pc,
                                    rows,
                                    &o.cost,
                                )?;
                                pieces.push(pack);
                                score_bufs[2] = buffers.wh;
                                score_pipe = score;
                            }
                            let mut tile = tile;
                            let mut select_pipe = select_pipe;
                            let mut select_bufs = bufs;
                            let mut score_keys = super::attn::LS_SCORE_TILED;
                            if selecting && let Some(keys) = self.index_keys {
                                use super::index_coop as coarse;
                                let k = akey(PfAttnKernel::Select);
                                let (id, g) = coarse::pack_source(&k)?;
                                let words = kernels.compiler.spirv(&g)?;
                                let pack = gpu.pipeline(&id, &words)?;
                                let units = (seg.base as u32 + rows).div_ceil(coarse::BLOCK);
                                let mut from = bufs;
                                from[0] = keys;
                                pieces.push(units_piece(
                                    work(
                                        format!("{label} index pack"),
                                        pack,
                                        from,
                                        pc,
                                        1,
                                        units,
                                        o.cost.bytes(f64::from(di) * 96.0),
                                        true,
                                    ),
                                    Live::Fixed(units),
                                ));
                                let (id, g) = coarse::largest_source(&k)?;
                                let words = kernels.compiler.spirv(&g)?;
                                let largest = gpu.pipeline(&id, &words)?;
                                pieces.push(units_piece(
                                    work(
                                        format!("{label} index largest"),
                                        largest,
                                        from,
                                        pc,
                                        1,
                                        1,
                                        o.cost.bytes(f64::from(units) * 8.0),
                                        true,
                                    ),
                                    Live::Fixed(1),
                                ));
                                let (id, g) = coarse::score_source(&k, o.index_long_from)?;
                                score_pipe = super::f16::pipeline(gpu, kernels, &id, &g, 32)?;
                                score_bufs = bufs;
                                score_bufs[2] = keys;
                                let (id, g) = coarse::select_source(&k, None, o.index_long_from)?;
                                let words = kernels.compiler.spirv(&g)?;
                                select_pipe = gpu.pipeline(&id, &words)?;
                                select_bufs = from;
                                tile = coarse::TILE;
                                score_keys = coarse::KEYS;
                            }
                            let mut q0 = 0u32;
                            while q0 < rows {
                                let nq = qb.min(rows - q0);
                                let end_ctx = seg.base + u64::from(q0 + nq);
                                let mut bpc = pc;
                                bpc[9] = q0;
                                let long = self.index_long.is_some()
                                    && end_ctx > topk
                                    && (end_ctx > u64::from(o.index_long_from)
                                        || self.rehearse_long && (q0 / qb) % 2 == 1);
                                if long {
                                    pieces.extend(self.long_selection(
                                        gpu,
                                        kernels,
                                        &akey(PfAttnKernel::Select),
                                        &label,
                                        *index,
                                        (aw.sel, bufs, bpc),
                                        (end_ctx as u32, q0, nq),
                                    )?);
                                } else if end_ctx > topk {
                                    // Per unit (a row, or a tile of rows): the keys
                                    // it reads once and the scores it computes.
                                    let (x, units, per_unit) = if tile > 0 {
                                        (
                                            end_ctx.div_ceil(u64::from(score_keys)) as u32,
                                            nq.div_ceil(tile),
                                            f64::from(tile),
                                        )
                                    } else {
                                        (end_ctx.div_ceil(64) as u32, nq, 1.0)
                                    };
                                    let ctx = end_ctx as f64;
                                    pieces.push(units_piece(
                                        work(
                                            format!("{label} scores {q0}"),
                                            score_pipe,
                                            score_bufs,
                                            bpc,
                                            x,
                                            units,
                                            o.cost.flops(
                                                2.0 * ctx
                                                    * per_unit
                                                    * f64::from(ash.idx_heads * di),
                                            ) + o.cost.bytes(ctx * f64::from(di) * 4.0),
                                            true,
                                        ),
                                        Live::Fixed(units),
                                    ));
                                    pieces.push(units_piece(
                                        work(
                                            format!("{label} select {q0}"),
                                            select_pipe,
                                            select_bufs,
                                            bpc,
                                            1,
                                            nq,
                                            o.cost.bytes(end_ctx as f64 * 24.0),
                                            true,
                                        ),
                                        Live::Fixed(nq),
                                    ));
                                    // First selecting batch: in a long first chunk this
                                    // can be strictly after query zero.
                                    if (q0 == 0 || seg.base + u64::from(q0) <= topk)
                                        && let Some(a) = &self.audit
                                    {
                                        pieces.extend(a.selection(
                                            &format!("{label} select"),
                                            &o.cost,
                                            self.awb,
                                            aw.sel,
                                            nq,
                                            ash.topk,
                                            end_ctx,
                                        ));
                                    }
                                }
                                if let (Some((key, ubufs, _)), Some(up)) =
                                    (&self.union, &union_pipes)
                                {
                                    // Tiles of consecutive rows over the union of
                                    // their selections, `key.batch` rows per pass.
                                    let mut sub = 0u32;
                                    while sub < nq {
                                        let n = key.batch.min(nq - sub);
                                        *self
                                            .union_last
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner()) = Some((
                                            seg.base as u32,
                                            q0 + sub,
                                            n,
                                            aw.sel + sub * ash.topk,
                                        ));
                                        pieces.extend(super::f16::attn::pieces(
                                            key,
                                            up,
                                            ubufs,
                                            &super::f16::attn::UnionIo {
                                                awb: self.awb,
                                                mirror: self.mirror,
                                                params: self.params,
                                                qkv: pc[3],
                                                sel: aw.sel + sub * ash.topk,
                                                mixed: if packed_divide.is_some() {
                                                    // Two halves per word.
                                                    aw.mixed
                                                        + seg.first * (ash.heads * ash.head_dim / 2)
                                                } else {
                                                    pc[12]
                                                },
                                                kv_off,
                                            },
                                            seg.base as u32,
                                            q0 + sub,
                                            n,
                                            &o.cost,
                                            &label,
                                            super::f16::attn::Part::All,
                                        )?);
                                        if q0 + sub == 0
                                            && o.direct_kv
                                            && self.never_direct().is_none()
                                        {
                                            let with = self.pack_runs(
                                                gpu, kernels, seg, *index, ubufs.wh, &label,
                                            )?;
                                            direct_kv::replace(pieces, with)?;
                                        }
                                        if let Some(pipe) = packed_divide {
                                            let Some(Stage::Work(divide)) =
                                                pieces.last_mut().map(|p| &mut p.stage)
                                            else {
                                                return Err(region_err("missing divide"));
                                            };
                                            if !divide.label.contains(" divide ") {
                                                return Err(region_err("invalid divide"));
                                            }
                                            divide.pipeline = pipe;
                                        }
                                        sub += n;
                                    }
                                    q0 += nq;
                                    continue;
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
                                        o.cost
                                            .bytes(f64::from(k0.chunks() * k0.part_words()) * 4.0),
                                        true,
                                    ),
                                    Live::Fixed(nq),
                                ));
                                q0 += nq;
                            }
                            if selecting && let Some([.., kept]) = self.index_long {
                                // The next chunk of this layer starts from these lists.
                                pieces.push(copy_piece(
                                    self.kept_lists(kept, *index, aw.sel, ash.topk, true),
                                    &self.opts.cost,
                                ));
                            }
                        }
                        pieces.extend(of_part(own, rows));
                        if !single {
                            pieces.extend(self.move_runs(
                                gpu,
                                kernels,
                                &ash,
                                &seg.new[*index],
                                0,
                                true,
                                true,
                            )?);
                        }
                    }
                    pieces.extend(self.prod_at(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} output"),
                        mref(at.wo),
                        if halves || mixer_tail() {
                            store
                        } else {
                            PfEpilogue::Write {
                                streams: ns,
                                d,
                                store_update: true,
                            }
                        },
                        (self.awb, aw.mixed, ash.heads * ash.head_dim),
                        (work_, r.update.0, ustride),
                        [*write, r.streams.0, r.streams.1, 0, 0],
                        packed_divide.as_ref().map(|_| aw.mixed),
                    )?);
                    if single {
                        pieces.extend(self.move_runs(
                            gpu,
                            kernels,
                            &ash,
                            &segs[0].new[*index],
                            0,
                            true,
                            true,
                        )?);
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
                    pieces.push(ff_read(gpu, kernels, *read, &label)?);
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
                        if halves {
                            PfEpilogue::Store
                        } else {
                            PfEpilogue::Write {
                                streams: ns,
                                d,
                                store_update: true,
                            }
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
                    let rt = self.route_now(gpu);
                    let read = ff_read(gpu, kernels, mb.read, &label)?;
                    let shared_w1 = self.prod(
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
                    )?;
                    let shared_w2 = self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} shared w2"),
                        mats.shared_w2,
                        store,
                        (work_, r.hidden.0, r.hidden.1),
                        (work_, r.shared.0, if halves { d / 2 } else { r.shared.1 }),
                        [0; 5],
                    )?;
                    // The first product may have run beside the mixer.
                    let started = early.is_some();
                    let Experts {
                        weights,
                        listed,
                        packs,
                        ups,
                        actives,
                        mut downs,
                    } = match early.take() {
                        Some(e) => e,
                        None => self.experts(gpu, kernels, cx, mats, &label)?,
                    };
                    let f16 = o.rounding == super::f16::PrefillRounding::DeviceF16;
                    // The routed experts wait for memory, the shared one computes; they touch
                    // no buffer of each other but the weights. The audit reads in between.
                    let together = o.moe_beside && self.audit.is_none() && actives.is_empty();
                    let after = if together && started {
                        // Only the second product is left; the shared expert has two, the
                        // first of them larger.
                        let rest = downs.split_off((downs.len() * 5).div_ceil(8));
                        pieces.push(read);
                        pieces.extend(super::ops::beside(shared_w1, downs));
                        pieces.extend(super::ops::beside(shared_w2, rest));
                        Vec::new()
                    } else if together && !packs.is_empty() {
                        // Both use the work buffer, in regions of their own. A barrier costs
                        // less than a rule for it in the check.
                        pieces.push(read);
                        pieces.extend(packs);
                        pieces.extend(super::ops::beside(shared_w1, ups));
                        pieces.extend(super::ops::beside(shared_w2, downs));
                        Vec::new()
                    } else {
                        pieces.push(read);
                        pieces.extend(shared_w1);
                        pieces.extend(packs);
                        pieces.extend(ups);
                        pieces.extend(actives);
                        pieces.extend(downs);
                        shared_w2
                    };
                    if f16 && let Some(a) = &self.audit {
                        pieces.extend(a.experts(
                            &label,
                            &o.cost,
                            &super::f16::check::ExpertIo {
                                shape: es,
                                clamp: ms.clamp,
                                w: weights,
                                experts: ms.experts,
                                x: (work_, r.rl.0 + ms.experts, r.rl.1, o.max_rows),
                                route: (self.routeb, rt.counts(), rt.pairs()),
                                h: self.eh,
                                z: self.ez,
                                listed_tile_rows: listed.then_some(o.expert.tn),
                            },
                        ));
                    }
                    if mix_norm && es.latent == 768 && es.top_k == 10 {
                        let pipe = super::pmix::pipe(gpu, kernels, ms.eps)?;
                        let pc = [
                            0,
                            rt.mix(),
                            0,
                            r.latent_normed.0,
                            r.latent_normed.1,
                            mb.latent,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        pieces.push(Piece::plain(
                            work(
                                format!("{label} experts mix norm"),
                                pipe,
                                [self.routeb, self.ez, work_, self.params, self.params],
                                pc,
                                1,
                                o.max_rows,
                                o.cost.bytes(f64::from(es.latent * (es.top_k + 3)) * 4.),
                                true,
                            ),
                            Live::Rows,
                        ));
                    } else {
                        let key = KernelKey::ExpertMix {
                            shape: es,
                            local_size: 64,
                            strict: o.strict,
                        };
                        let mix = if o.half_experts {
                            super::half::pipeline(gpu, kernels, format_args!("{key:?}"), || {
                                super::half::expert_mix((key.id(), key.glsl()?))
                            })?
                        } else {
                            kernels.pipeline(gpu, &key)?
                        };
                        let mut pc = [0u32; PC_WORDS];
                        pc[1] = rt.mix();
                        pc[2] = 0;
                        pc[3] = r.latent;
                        // Not read by the kernel: the rows, for the check of the barriers.
                        pc[7] = o.max_rows;
                        pieces.push(Piece::plain(
                            work(
                                format!("{label} experts mix"),
                                mix,
                                [self.routeb, self.ez, work_, work_, work_],
                                pc,
                                es.latent.div_ceil(64),
                                o.max_rows,
                                o.cost.bytes(
                                    f64::from(es.latent * es.top_k)
                                        * if o.half_experts { 2.0 } else { 4.0 },
                                ),
                                true,
                            ),
                            Live::Rows,
                        ));
                        if self.direct_x() {
                            pieces.push(super::f16::direct_x::read(
                                gpu,
                                kernels,
                                r,
                                work_,
                                self.params,
                                o.max_rows,
                                &o.cost,
                                &format!("{label} latent norm"),
                                ms.eps,
                                mb.latent,
                                None,
                                None,
                                false,
                                true,
                                pending,
                            )?);
                        } else {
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
                        }
                    }
                    pieces.extend(after);
                    pieces.extend(self.prod(
                        gpu,
                        kernels,
                        cx,
                        format!("{label} up"),
                        mats.up,
                        if halves
                            || next_up
                                && matches!(
                                    self.steps.get(i + 1),
                                    Some(
                                        Step::MoePre { .. } | Step::Gdp { .. } | Step::Attn { .. }
                                    )
                                )
                        {
                            store
                        } else {
                            PfEpilogue::WriteAdd {
                                streams: ns,
                                d,
                                store_update: true,
                            }
                        },
                        (work_, r.latent_normed.0, r.latent_normed.1),
                        (work_, r.update.0, ustride),
                        [mb.write, r.streams.0, r.streams.1, r.shared.0, r.shared.1],
                    )?);
                    pieces.extend(self.capture_piece(cap_index, rows));
                    cap_index += 1;
                }
                Step::Final { read } => {
                    label = "final read".to_string();
                    if let Some(update) = pending {
                        let (write, shared) = match i.checked_sub(1).and_then(|j| self.steps.get(j))
                        {
                            Some(Step::MoePost { moe, .. }) => (self.moe[*moe].write, true),
                            Some(
                                Step::Gdp { write, .. }
                                | Step::Attn { write, .. }
                                | Step::Dense { write, .. },
                            ) => (*write, false),
                            _ => return Err(region_err("no sublayer before the final read")),
                        };
                        let parts = format_args!("last {:08x} {update:?}", eps.to_bits());
                        let pipe = super::half::pipeline(gpu, kernels, parts, || {
                            super::half::last(eps, update)
                        })?;
                        let mut pc = [0u32; PC_WORDS];
                        (pc[1], pc[2]) = r.streams;
                        (pc[3], pc[4], pc[5]) = (r.hidden_out, d, *read);
                        (pc[6], pc[7], pc[8]) = (r.update.0, ustride, write);
                        if update == super::half::Update::Whole {
                            pc[7] = r.update.1;
                        }
                        if shared {
                            (pc[9], pc[10]) = (r.shared.0, ustride);
                        }
                        pieces.push(Piece::plain(
                            work(
                                label.clone(),
                                pipe,
                                [self.params, work_, work_, self.params, self.params],
                                pc,
                                1,
                                o.max_rows,
                                o.cost.bytes(f64::from((ns + 4) * d) * 2.0),
                                true,
                            ),
                            Live::Rows,
                        ));
                        groups.push(Group { label, pieces });
                        continue;
                    }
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
        if segs.iter().all(|s| s.mtp.is_some()) {
            groups.push(self.mtp_group(gpu, kernels, cx, segs)?);
        }
        Ok(groups)
    }

    /// The MTP rows of a chunk: per row the pair of norms (embedding of its
    /// token, hidden state of the position before), `mtp_linear`, the
    /// attention norm, the key/value and indexer-key products of the
    /// block's attention and its `attn-post` step into the mirror; then the
    /// rows at positions above 0 into the block's store.
    fn mtp_group(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cx: &Cx<'_>,
        segs: &[Seg],
    ) -> Result<Group> {
        let model = cx.model;
        let desc = &model.desc;
        let (Some((gains, norms)), Some(m)) = (self.mtp, model.mtp.as_ref()) else {
            return Err(region_err("no MTP block"));
        };
        let d = desc.dim as u32;
        let r = self.regions;
        let o = &self.opts;
        let work_ = self.work;
        let aw = self.aw;
        let a = attn_shape(desc, &desc.attn);
        let (di, kvw) = (a.idx_dim, 2 * a.head_dim);
        let kv_off = o.max_context * a.idx_dim;
        let label = "mtp rows".to_string();
        let mut pieces = Vec::new();
        // Hidden states of the positions before: row n + 1 = row n.
        for seg in segs.iter().filter(|s| s.rows > 1) {
            pieces.push(copy_piece(
                Stage::Copy {
                    src: work_,
                    src_offset: u64::from(r.hidden_out + seg.first * d) * 4,
                    dst: work_,
                    dst_offset: u64::from(r.hprev + (seg.first + 1) * d) * 4,
                    bytes: u64::from((seg.rows - 1) * d) * 4,
                },
                &self.opts.cost,
            ));
        }
        let emb = cx.arena.plan().placement(model.embedding.placement)?;
        let [seg] = emb.segments.as_slice() else {
            return Err(region_err(
                "the embedding table must lie in one arena buffer",
            ));
        };
        let vec = pipeline(
            gpu,
            kernels,
            &PfKey::MtpVec {
                dim: d,
                eps_bits: desc.norm_eps.to_bits(),
                pictures: self.pictures.is_some(),
            },
        )?;
        let pair = r.proj.0;
        let x0 = r.update.0;
        let ain = r.read.0;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = 0;
        pc[2] = (seg.offset / 4) as u32;
        pc[3] = r.hprev;
        pc[4] = pair;
        pc[5] = x0;
        pc[6] = ain;
        pc[7] = gains;
        pc[8] = self.tokens_base;
        let bufs = [
            work_,
            self.params,
            cx.arena.buffer(seg.chunk),
            self.params,
            self.pictures.unwrap_or(self.params),
        ];
        let row_s = o.cost.bytes(f64::from(4 * d) * 4.0);
        pieces.push(units_piece(
            work(
                format!("{label} pair"),
                vec,
                bufs,
                pc,
                1,
                o.max_rows,
                row_s,
                true,
            ),
            Live::Rows,
        ));
        let wide = |mr: crate::attn::MatRef| MatrixRef {
            placement: mr.placement,
            format: mr.format,
            rows: mr.rows,
            cols: mr.cols,
            plan: RowPlan::WIDE,
        };
        pieces.extend(self.prod(
            gpu,
            kernels,
            cx,
            format!("{label} linear"),
            wide(m.at.linear),
            PfEpilogue::Store,
            (work_, pair, 2 * d),
            (work_, x0, d),
            [0; 5],
        )?);
        let mut pc1 = pc;
        pc1[1] = 1;
        pieces.push(units_piece(
            work(
                format!("{label} attention norm"),
                vec,
                bufs,
                pc1,
                1,
                o.max_rows,
                row_s,
                true,
            ),
            Live::Rows,
        ));
        let k0 = PfAttnKey {
            kernel: PfAttnKernel::Post,
            shape: a,
            context: o.max_context,
            strict: o.strict,
        };
        pieces.extend(self.prod(
            gpu,
            kernels,
            cx,
            format!("{label} qkv"),
            wide(m.at.attn.qkv),
            PfEpilogue::Store,
            (work_, ain, d),
            (self.awb, aw.qkv, k0.qkv_stride()),
            [0; 5],
        )?);
        pieces.extend(self.prod(
            gpu,
            kernels,
            cx,
            format!("{label} indexer keys"),
            wide(m.at.attn.idx_kw),
            PfEpilogue::Store,
            (work_, ain, d),
            (self.awb, aw.ikw, k0.ikw_stride()),
            [0; 5],
        )?);
        let post = build_attn(gpu, kernels, &k0)?;
        for seg in segs {
            let mut pc = [0u32; PC_WORDS];
            pc[3] = aw.qkv + seg.first * k0.qkv_stride();
            // Mirror index = position of the row.
            pc[5] = seg.base as u32;
            pc[6] = kv_off;
            pc[7] = aw.om;
            pc[8] = norms;
            pc[13] = aw.ikw + seg.first * k0.ikw_stride();
            pieces.push(units_piece(
                work(
                    format!("{label} keys"),
                    post,
                    [work_, self.awb, self.mirror, self.params, self.scores],
                    pc,
                    1,
                    o.max_rows,
                    o.cost.bytes(f64::from(kvw + di) * 8.0),
                    true,
                ),
                Live::Fixed(seg.rows),
            ));
            // Store index q holds position q + 1.
            if let Some(runs) = &seg.mtp {
                pieces.extend(self.move_runs(gpu, kernels, &a, runs, 1, true, true)?);
            }
        }
        Ok(Group { label, pieces })
    }

    /// Packs the records of a part for the attention: the earlier ones from their pages, those of
    /// the chunk from the mirror. All of them from there if the chunk took the copies, by the
    /// same kernel, so that a path only ever uses one.
    fn pack_runs(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        seg: &Seg,
        index: usize,
        packed: BufferId,
        label: &str,
    ) -> Result<Vec<Piece>> {
        let words = 2 * self.attention.head_dim;
        let kv_off = self.opts.max_context * self.attention.idx_dim;
        let base = seg.base as u32;
        let (pages, first) = match &seg.direct {
            Some(layers) => (&layers[index][..], base),
            None => (&[][..], 0),
        };
        let new = direct_kv::Run {
            buffer: self.mirror,
            word: kv_off + first * words,
            first,
            rows: base + seg.rows - first,
        };
        let (id, glsl) = direct_kv::source(words)?;
        let pipe = match gpu.known_pipeline(&id) {
            Some(p) => p,
            None => gpu.pipeline(&id, &kernels.compiler.spirv(&glsl)?)?,
        };
        let cost = &self.opts.cost;
        Ok(direct_kv::pieces(
            pipe,
            words,
            pages,
            new,
            packed,
            self.params,
            cost,
            label,
        ))
    }

    /// The rows of runs from their pages to the mirror, or back (`save`); a row lies there at
    /// its position in the run plus `shift`. Copies for `F32` stores, otherwise kernels that
    /// convert the records. Without `kv` only the keys of the indexer.
    #[allow(clippy::too_many_arguments)]
    fn move_runs(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        shape: &crate::attn::AttnShape,
        runs: &[PageRun],
        shift: u64,
        save: bool,
        kv: bool,
    ) -> Result<Vec<Piece>> {
        let format = self.opts.store;
        let kv_off = self.opts.max_context * shape.idx_dim;
        let mut out = Vec::with_capacity(2 * runs.len());
        for (n, run) in runs.iter().enumerate() {
            let row = run.first + shift;
            let both = [
                (false, run.idx, shape.idx_dim, 0),
                (true, run.kv, 2 * shape.head_dim, u64::from(kv_off)),
            ];
            for (kv, (buffer, word), values, base) in both.into_iter().filter(|b| kv || !b.0) {
                if !format.packed() {
                    let mirror = (self.mirror, (base + row * u64::from(values)) * 4);
                    let page = (buffer, word * 4);
                    let (src, dst) = if save { (mirror, page) } else { (page, mirror) };
                    out.push(copy_piece(
                        Stage::Copy {
                            src: src.0,
                            src_offset: src.1,
                            dst: dst.0,
                            dst_offset: dst.1,
                            bytes: run.count * u64::from(values) * 4,
                        },
                        &self.opts.cost,
                    ));
                    continue;
                }
                let kernel = if save {
                    PfAttnKernel::Save(format)
                } else {
                    PfAttnKernel::Load(format)
                };
                let key = PfAttnKey {
                    kernel,
                    shape: *shape,
                    context: 1,
                    strict: self.opts.strict,
                };
                let pipe = build_attn(gpu, kernels, &key)?;
                let mut pc = [0u32; PC_WORDS];
                [pc[1], pc[2], pc[5], pc[6]] = [word as u32, u32::from(kv), row as u32, kv_off];
                let count = run.count as u32;
                // No kernel reads this word: the check for barriers does.
                pc[7] = count;
                let words = values + crate::store_format::record_words(format, values);
                out.push(units_piece(
                    work(
                        format!("{} records", if save { "save" } else { "load" }),
                        pipe,
                        [buffer, self.awb, self.mirror, self.params, self.scores],
                        pc,
                        1,
                        count,
                        self.opts.cost.bytes(f64::from(words) * 4.0),
                        n == 0 && !kv,
                    ),
                    Live::Fixed(count),
                ));
            }
        }
        Ok(out)
    }

    /// Whether the prefill path can fill the rows of the model's MTP block.
    pub fn fills_mtp(&self) -> bool {
        self.mtp.is_some()
    }
}

fn build_attn(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: &PfAttnKey,
) -> Result<crate::device::PipelineId> {
    let id = key.id();
    if let Some(p) = gpu.known_pipeline(&id) {
        return Ok(p);
    }
    let spirv = kernels.compiler.spirv(&key.glsl()?)?;
    gpu.pipeline(&id, &spirv)
}
