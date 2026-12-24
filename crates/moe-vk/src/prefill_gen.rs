//! Kernels of the prefill path (many rows per pass), generated from the same
//! building blocks as the write kernels: the format decoders and storage
//! scheme of [`crate::kernelgen`] and the deterministic functions of
//! [`crate::mathfn`].
//!
//! # The numerical contract
//!
//! Every output of a prefill kernel is computed with **the order of
//! operations of the write kernel** that computes the same value for one row
//! (rounding rule "one rule for prefill and write"):
//!
//! * The row product of the write path splits a matrix row among `LPR` lanes
//!   (lane `q` takes the blocks `q, q + LPR, ...`, a block being 32 columns),
//!   sums inside a block as a `vec4` over its eight quads, `(x + y) + (z + w)`,
//!   multiplies by the block scale, accumulates per lane, and reduces the
//!   lanes by a pairwise tree (`lane l += lane l + s`, `s = LPR/2 .. 1`).
//!   The tiled product here keeps a whole tile of outputs per thread and
//!   walks the lanes ("slots") one after the other in **bit-reversed order**;
//!   the leaves of the tree then arrive in exactly the order a binary
//!   counter combines them (`level l` holds the finished left subtree), so
//!   the tree is evaluated with `log2(LPR)` registers per output and the
//!   same additions as on the write path.
//! * Column products (expert down-projection) and the weighted sum of the
//!   experts are plain sequential sums; the grouped kernels keep the order.
//! * The GDP state, the convolution and the router run the write kernels'
//!   operations per row, the rows of a chunk one after the other.
//!
//! Tile sizes, thread tiles and the staging through workgroup memory are
//! free parameters: they change no bit.
//!
//! # Bindings (binding 0 is the control buffer)
//!
//! | Kernel | 1 | 2 | 3 | 4 | 5 |
//! |---|---|---|---|---|---|
//! | product | weights `uint` | inputs `vec4` | work `float` | parameters | tile table, row list |
//! | expert down | weights | inner values | outputs | parameters | tile table |
//! | conv | state pool `float` | - | work | parameters | - |
//! | GDP state | state pool `vec4` | work `vec4` | work `float` | parameters | - |
//! | router | work `float` | route tables | parameters | - | - |
//! | scan, place | route tables | - | - | - | - |

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, RowPlan, WeightFormat, decoder, def, header};
use crate::mathfn;
use moe_twin::expert::ExpertShape;
use std::fmt::Write as _;

/// Push-constant word that offsets the unit index of a kernel (`FIRST +
/// gl_WorkGroupID.y + offset`); the prefill planner splits stages with it.
pub const PC_UNIT_OFFSET: usize = 15;

/// Words of a tile record of the grouped expert kernels: expert, first pair,
/// rows, spare.
pub const TILE_WORDS: u32 = 4;

/// Largest number of parts the grouped expert kernels are cut into.
pub const ROUTE_MAX_PARTS: u32 = 256;

/// Tiling of a product kernel. Changes no bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tiling {
    /// Matrix rows per workgroup.
    pub tm: u32,
    /// Activation rows (tokens) per workgroup.
    pub tn: u32,
    /// Matrix rows per thread.
    pub tmt: u32,
    /// Activation rows per thread.
    pub tnt: u32,
    /// Load the next block into registers while the current one is
    /// multiplied (software pipelining).
    pub prefetch: bool,
}

impl Tiling {
    /// Default for the dense products.
    pub const DENSE: Tiling = Tiling {
        tm: 64,
        tn: 64,
        tmt: 4,
        tnt: 4,
        prefetch: true,
    };
    /// Default for the grouped expert products: 16 rows of an expert per
    /// tile (a small rest tile; see the padding count).
    pub const EXPERT: Tiling = Tiling {
        tm: 64,
        tn: 16,
        tmt: 2,
        tnt: 2,
        prefetch: true,
    };

    /// Threads per workgroup.
    pub fn threads(&self) -> u32 {
        (self.tm / self.tmt.max(1)) * (self.tn / self.tnt.max(1))
    }

    /// Checks the parameters.
    pub fn check(&self) -> Result<()> {
        let ok = self.tmt > 0
            && self.tnt > 0
            && self.tm.is_multiple_of(self.tmt)
            && self.tn.is_multiple_of(self.tnt)
            && self.tmt * self.tnt <= 32
            && self.tm * 2 <= self.threads()
            && (32..=256).contains(&self.threads())
            && self.threads().is_power_of_two();
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "prefill tiling {self:?} is not supported"
            )))
        }
    }

    /// Short name for kernel keys.
    pub fn name(&self) -> String {
        format!(
            "t{}x{}-{}x{}{}",
            self.tm,
            self.tn,
            self.tmt,
            self.tnt,
            if self.prefetch { "-pf" } else { "" }
        )
    }
}

/// Tail of the tiled product per output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PfEpilogue {
    /// Store the product.
    Store,
    /// Store the first `rows` outputs as FP16 ([`super::half::product`]), the others as FP32 behind
    /// them. Only the products of the class `DeviceF16`.
    StoreHalf {
        /// Outputs stored as halves.
        rows: u32,
    },
    /// `(max(0, c tanh(x / c)))^2`.
    Act {
        /// The clamp `c` as `f32` bits.
        clamp_bits: u32,
    },
    /// `X[s] <- keep_s X[s] + gain_s y` for every stream (optionally also store `y`).
    Write {
        /// Streams.
        streams: u32,
        /// Model width.
        d: u32,
        /// Also store the product.
        store_update: bool,
    },
    /// `u = y + addend`, then the stream write with `u` (and store `u`).
    WriteAdd {
        /// Streams.
        streams: u32,
        /// Model width.
        d: u32,
        /// Also store `u`.
        store_update: bool,
    },
}

impl PfEpilogue {
    fn name(&self) -> String {
        match self {
            PfEpilogue::Store => "store".into(),
            PfEpilogue::StoreHalf { rows } => format!("store-half{rows}"),
            PfEpilogue::Act { clamp_bits } => format!("act-{clamp_bits:08x}"),
            PfEpilogue::Write {
                streams,
                d,
                store_update,
            } => format!(
                "write-s{streams}-d{d}{}",
                if *store_update { "-upd" } else { "" }
            ),
            PfEpilogue::WriteAdd {
                streams,
                d,
                store_update,
            } => format!(
                "write-add-s{streams}-d{d}{}",
                if *store_update { "-upd" } else { "" }
            ),
        }
    }
}

/// Where the activation rows of a product come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowSource {
    /// Consecutive rows `0..live` of a region (dense layers).
    Dense,
    /// Grouped by expert: the tile table names expert, first pair and row
    /// count; the pair list names the activation row of every pair; outputs
    /// are stored per pair (`rows` wide). Weights start at the record of the
    /// expert.
    Expert {
        /// Matrix rows (the inner width of an expert).
        rows: u32,
    },
}

/// Tiled product `y = W x` for many activation rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfProdKey {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix columns (multiple of 32).
    pub cols: u32,
    /// Lanes per matrix row of the write kernel (its `local_size /
    /// group_rows`): fixes the order of summation.
    pub lpr: u32,
    /// Tiling.
    pub tiling: Tiling,
    /// `precise` accumulation.
    pub strict: bool,
    /// Tail.
    pub epilogue: PfEpilogue,
    /// Row source.
    pub source: RowSource,
}

/// Grouped expert down-projection (column-major `w2`, all columns).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfDownKey {
    /// Expert shape.
    pub shape: ExpertShape,
    /// Outputs per workgroup (multiple of 8).
    pub tm: u32,
    /// Rows per tile (the tile height of the routing).
    pub tn: u32,
    /// Output quads per thread.
    pub tqt: u32,
    /// Rows per thread.
    pub tnt: u32,
    /// `precise`.
    pub strict: bool,
}

impl PfDownKey {
    /// Threads per workgroup.
    pub fn threads(&self) -> u32 {
        (self.tm / 4 / self.tqt.max(1)) * (self.tn / self.tnt.max(1))
    }
}

/// Kernels of the prefill path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PfKey {
    /// Tiled product.
    Prod(PfProdKey),
    /// Grouped expert down-projection.
    Down(PfDownKey),
    /// Causal convolution over the rows of a chunk, per channel.
    Conv {
        /// Channels `C`.
        channels: u32,
        /// Kernel size `K`.
        taps: u32,
    },
    /// GDP state over the rows of a chunk, per head.
    GdpState {
        /// Heads.
        heads: u32,
        /// Key width.
        key_dim: u32,
        /// Value width.
        value_dim: u32,
        /// Householder steps.
        steps: u32,
        /// RMSNorm epsilon bits.
        eps_bits: u32,
        /// Keep each lane's row of the state in registers over the rows
        /// of the chunk (no bit changes; fewer memory accesses).
        zreg: bool,
        /// The norms of keys and query come from [`PfKey::GdpPrep`] and the
        /// output norm is left to [`PfKey::GdpPost`]: the loop over the rows
        /// has no barrier (same operations, same bits).
        split: bool,
    },
    /// Norms of the keys and the query of every row and head of a chunk
    /// (unit = row, x = head), the operations of the GDP state kernel.
    GdpPrep {
        /// Heads.
        heads: u32,
        /// Key width.
        key_dim: u32,
        /// Value width.
        value_dim: u32,
        /// Householder steps.
        steps: u32,
    },
    /// RMSNorm and gain of the read-out of every row and head (unit = row,
    /// x = head), the operations of the GDP state kernel.
    GdpPost {
        /// Heads.
        heads: u32,
        /// Value width.
        value_dim: u32,
        /// RMSNorm epsilon bits.
        eps_bits: u32,
    },
    /// GDP state over the rows of a chunk, one small workgroup per group
    /// of state rows (see [`super::gdpseq`]).
    GdpSeq(super::gdpseq::GdpSeqKey),
    /// In-place preparation of the GDP projections for [`PfKey::GdpSeq`].
    GdpPack(super::gdpseq::GdpPackKey),
    /// Fused Nano GDP; RMS epsilon bits.
    GdpEight(u32),
    /// One kernel of the row-parallel convolution (see [`super::gdpconv`]).
    ConvPar(super::gdpconv::ConvParKey),
    /// Router of one row per workgroup, plus the count per expert.
    Router {
        /// Experts.
        experts: u32,
        /// Experts per row.
        top_k: u32,
    },
    /// Exclusive scan over the counts and the tile list (one workgroup).
    RouteScan {
        /// Experts.
        experts: u32,
        /// Rows per tile.
        tile_rows: u32,
        /// Workgroups along x of the up-projection.
        up_x: u32,
        /// Workgroups along x of the down-projection.
        down_x: u32,
    },
    /// Inputs of the MTP block's attention over the rows of a chunk: the
    /// pair of norms, and the attention norm of `x0` (the operations of the
    /// write path's MTP kernel).
    MtpVec {
        /// Model width.
        dim: u32,
        /// RMSNorm epsilon bits.
        eps_bits: u32,
        /// Rows may be places in a picture ([`crate::trunkgen::TrunkKey::Embed`]).
        pictures: bool,
    },
    /// Stable placement of the rows per expert (one workgroup per expert).
    RoutePlace {
        /// Experts.
        experts: u32,
        /// Experts per row.
        top_k: u32,
    },
}

/// Words of the routing tables of one chunk, offsets in words from the start
/// of the route buffer region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteLayout {
    /// Experts.
    pub experts: u32,
    /// Experts per row.
    pub top_k: u32,
    /// Largest number of rows.
    pub max_rows: u32,
    /// Rows per tile.
    pub tile_rows: u32,
    /// Parts the grouped expert kernels are cut into (each its own
    /// indirect dispatch over at most [`RouteLayout::part_tiles`] tiles).
    pub parts: u32,
}

impl RouteLayout {
    /// Tiles per part.
    pub fn part_tiles(&self) -> u32 {
        self.max_tiles().div_ceil(self.parts.max(1))
    }
    /// Words per row of the mix table (as the write path's mix kernel reads it).
    pub fn mix_words(&self) -> u32 {
        2 + 2 * self.top_k
    }
    /// Indirect arguments of part `k`: up-projection at `8k`, down-projection
    /// at `8k + 4`.
    pub fn args(&self, part: u32) -> u32 {
        8 * part
    }
    /// Statistics: experts used, tiles, pairs, padded pairs (after the
    /// arguments of [`ROUTE_MAX_PARTS`] parts, so that the layout does not
    /// depend on the number of parts).
    pub fn stats(&self) -> u32 {
        8 * ROUTE_MAX_PARTS
    }
    /// Word offset of the counts (fixed, see [`RouteLayout::stats`]).
    pub const COUNTS: u32 = 8 * ROUTE_MAX_PARTS + 16;

    /// Counts per expert.
    pub fn counts(&self) -> u32 {
        Self::COUNTS
    }
    /// Exclusive offsets per expert.
    pub fn offsets(&self) -> u32 {
        self.counts() + self.experts.next_multiple_of(4)
    }
    /// Chosen experts, `top_k` per row, best first.
    pub fn chosen(&self) -> u32 {
        self.offsets() + self.experts.next_multiple_of(4)
    }
    /// Mix table.
    pub fn mix(&self) -> u32 {
        self.chosen() + self.max_rows * self.top_k
    }
    /// Pair list: activation row of every (expert, row) pair, grouped by expert.
    pub fn pairs(&self) -> u32 {
        self.mix() + self.max_rows * self.mix_words()
    }
    /// Largest number of tiles.
    pub fn max_tiles(&self) -> u32 {
        // Every expert with at least one row adds at most one partial tile.
        (self.max_rows * self.top_k).div_ceil(self.tile_rows) + self.experts
    }
    /// Tile table.
    pub fn tiles(&self) -> u32 {
        self.pairs() + self.max_rows * self.top_k
    }
    /// Total words.
    pub fn words(&self) -> u32 {
        (self.tiles() + self.max_tiles() * TILE_WORDS).next_multiple_of(4)
    }
}

fn hexdef(s: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        s,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

impl PfKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        let st = |b: bool| if b { "strict" } else { "fast" };
        match self {
            PfKey::Prod(p) => format!(
                "pf-prod/{}/c{}/lpr{}/{}/{}/{}/{}",
                p.format.name(),
                p.cols,
                p.lpr,
                p.tiling.name(),
                st(p.strict),
                p.epilogue.name(),
                match p.source {
                    RowSource::Dense => "dense".to_string(),
                    RowSource::Expert { rows } => format!("expert-r{rows}"),
                }
            ),
            PfKey::Down(d) => format!(
                "pf-down/{}/t{}x{}-{}x{}/{}",
                d.shape.name(),
                d.tm,
                d.tn,
                d.tqt,
                d.tnt,
                st(d.strict)
            ),
            PfKey::Conv { channels, taps } => format!("pf-conv/c{channels}-k{taps}"),
            PfKey::GdpState {
                heads,
                key_dim,
                value_dim,
                steps,
                eps_bits,
                zreg,
                split,
            } => format!(
                "pf-gdp/h{heads}-k{key_dim}-v{value_dim}-j{steps}-e{eps_bits:08x}{}{}",
                if *zreg { "-zreg" } else { "" },
                if *split { "-split" } else { "" }
            ),
            PfKey::GdpPrep {
                heads,
                key_dim,
                value_dim,
                steps,
            } => format!("pf-gdp-prep/h{heads}-k{key_dim}-v{value_dim}-j{steps}"),
            PfKey::GdpPost {
                heads,
                value_dim,
                eps_bits,
            } => format!("pf-gdp-post/h{heads}-v{value_dim}-e{eps_bits:08x}"),
            PfKey::GdpSeq(k) => k.id(),
            PfKey::GdpPack(k) => k.id(),
            PfKey::GdpEight(e) => format!("gdp-eight-{e:08x}"),
            PfKey::ConvPar(k) => k.id(),
            PfKey::Router { experts, top_k } => format!("pf-router/e{experts}-k{top_k}"),
            PfKey::RouteScan {
                experts,
                tile_rows,
                up_x,
                down_x,
            } => format!("pf-route-scan/e{experts}-t{tile_rows}-x{up_x}-{down_x}"),
            PfKey::RoutePlace { experts, top_k } => format!("pf-route-place/e{experts}-k{top_k}"),
            PfKey::MtpVec {
                dim,
                eps_bits,
                pictures,
            } => {
                let pictures = if *pictures { "-pictures" } else { "" };
                format!("pf-mtp-vec/d{dim}-e{eps_bits:08x}{pictures}")
            }
        }
    }

    /// Lanes per workgroup.
    pub fn local_size(&self) -> u32 {
        match self {
            PfKey::Prod(p) => p.tiling.threads(),
            PfKey::Down(d) => d.threads(),
            PfKey::Conv { .. } => 64,
            PfKey::GdpState { value_dim, .. }
            | PfKey::GdpPrep { value_dim, .. }
            | PfKey::GdpPost { value_dim, .. } => moe_twin::trunk::gdp_state_local_size(*value_dim),
            PfKey::GdpSeq(k) => k.plan.local_size(),
            PfKey::GdpPack(k) => k.local_size(),
            PfKey::GdpEight(_) => 256,
            PfKey::ConvPar(k) => k.local_size(),
            PfKey::Router { .. } => crate::trunkgen::ROUTER_LS,
            PfKey::RouteScan { .. } => 64,
            PfKey::RoutePlace { .. } => 64,
            PfKey::MtpVec { .. } => 64,
        }
    }

    /// Generates the GLSL source.
    pub fn glsl(&self) -> Result<String> {
        let ls = self.local_size();
        match self {
            PfKey::Prod(p) => prod_glsl(&self.id(), p),
            PfKey::Down(d) => down_glsl(&self.id(), d),
            PfKey::Conv { channels, taps } => {
                if *channels == 0 || !(2..=8).contains(taps) {
                    return Err(Error::Plan(format!(
                        "prefill convolution: {channels} channels, {taps} taps"
                    )));
                }
                let mut s = header(ls, true, &self.id());
                def(&mut s, "CONV_CH", *channels);
                def(&mut s, "KTAPS", *taps);
                s.push_str(&mathfn::glsl());
                s.push_str(CONV_BODY);
                Ok(s)
            }
            PfKey::GdpState {
                heads,
                key_dim,
                value_dim,
                steps,
                eps_bits,
                zreg,
                split,
            } => {
                let shape = moe_twin::trunk::GdpShape {
                    heads: *heads,
                    key_dim: *key_dim,
                    value_dim: *value_dim,
                    steps: *steps,
                    taps: 2,
                };
                shape.check().map_err(|e| Error::Plan(e.to_string()))?;
                let channels = shape.channels();
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NHEADS", *heads);
                def(&mut s, "DK", *key_dim);
                def(&mut s, "DV", *value_dim);
                def(&mut s, "NJ", *steps);
                def(&mut s, "ZREG", u32::from(*zreg));
                def(&mut s, "SPLIT", u32::from(*split));
                def(&mut s, "OFF_K", heads * key_dim);
                def(&mut s, "OFF_V", heads * key_dim * (1 + steps));
                def(&mut s, "OFF_GATE", channels);
                def(&mut s, "OFF_DECAY", channels + heads * value_dim);
                def(&mut s, "OFF_BETA", channels + heads * value_dim + heads);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_KEY_EPS", moe_twin::trunk::GDP_KEY_EPS);
                hexdef(&mut s, "M_INV_DV", 1.0 / *value_dim as f32);
                hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / (*key_dim as f32).sqrt());
                s.push_str(&mathfn::glsl());
                s.push_str(GDP_BODY);
                Ok(s)
            }
            PfKey::GdpSeq(k) => k.glsl(),
            PfKey::GdpPack(k) => k.glsl(),
            PfKey::GdpEight(e) => Ok(super::gdpseq::eight::source(&self.id(), *e)),
            PfKey::ConvPar(k) => k.glsl(),
            PfKey::Router { experts, top_k } => {
                if !(1..=4096).contains(experts) || !(1..=32).contains(top_k) || top_k > experts {
                    return Err(Error::Plan(format!(
                        "prefill router: {experts} experts, top {top_k}"
                    )));
                }
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NE", *experts);
                def(&mut s, "TOPK", *top_k);
                def(&mut s, "MIXW", 2 + 2 * top_k);
                def(&mut s, "T_COUNTS", RouteLayout::COUNTS);
                s.push_str(&mathfn::glsl());
                s.push_str(ROUTER_BODY);
                Ok(s)
            }
            PfKey::RouteScan {
                experts,
                tile_rows,
                up_x,
                down_x,
            } => {
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NE", *experts);
                def(&mut s, "TROWS", *tile_rows);
                def(&mut s, "UPX", *up_x);
                def(&mut s, "DOWNX", *down_x);
                def(&mut s, "MAX_PARTS", ROUTE_MAX_PARTS);
                def(&mut s, "T_COUNTS", RouteLayout::COUNTS);
                def(&mut s, "TILE_WORDS", TILE_WORDS);
                s.push_str(SCAN_BODY);
                Ok(s)
            }
            PfKey::GdpPrep {
                heads,
                key_dim,
                value_dim,
                steps,
            } => {
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NHEADS", *heads);
                def(&mut s, "DK", *key_dim);
                def(&mut s, "DV", *value_dim);
                def(&mut s, "NJ", *steps);
                def(&mut s, "OFF_K", heads * key_dim);
                hexdef(&mut s, "M_KEY_EPS", moe_twin::trunk::GDP_KEY_EPS);
                hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / (*key_dim as f32).sqrt());
                s.push_str(&mathfn::glsl());
                s.push_str(GDP_PREP_BODY);
                Ok(s)
            }
            PfKey::GdpPost {
                heads,
                value_dim,
                eps_bits,
            } => {
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NHEADS", *heads);
                def(&mut s, "DV", *value_dim);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_INV_DV", 1.0 / *value_dim as f32);
                s.push_str(&mathfn::glsl());
                s.push_str(GDP_POST_BODY);
                Ok(s)
            }
            PfKey::MtpVec {
                dim,
                eps_bits,
                pictures,
            } => {
                if *dim == 0 || !dim.is_multiple_of(2) {
                    return Err(Error::Plan(format!("prefill MTP: width {dim}")));
                }
                let mut s = header(ls, true, &self.id());
                def(&mut s, "D", *dim);
                hexdef(&mut s, "EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "INV_D", 1.0 / *dim as f32);
                s.push_str(&mathfn::glsl());
                if *pictures {
                    s.push_str(crate::trunkgen::PICTURES);
                    s.push_str(&mtp_vec_with_pictures());
                } else {
                    s.push_str(MTP_VEC_BODY);
                }
                Ok(s)
            }
            PfKey::RoutePlace { experts, top_k } => {
                let mut s = header(ls, true, &self.id());
                def(&mut s, "NE", *experts);
                def(&mut s, "TOPK", *top_k);
                def(&mut s, "T_COUNTS", RouteLayout::COUNTS);
                def(&mut s, "MIXW", 2 + 2 * top_k);
                s.push_str(PLACE_BODY);
                Ok(s)
            }
        }
    }
}

/// The combination of a finished slot (`m` in bit-reversed order) into the
/// registers of the pairwise tree, for output `o`. Leaves 0, 1, 2, ... in
/// bit-reversed order are exactly the left-to-right leaves of the write
/// kernel's tree (lane `l` pairs with lane `l + LPR/2` first), so a binary
/// counter evaluates the same additions.
fn combine_code(levels: u32) -> String {
    if levels == 0 {
        // One lane per row: the slot's sum is the result (kept in `acc`).
        return String::new();
    }
    let mut s = String::from("                {\n                PREC float v = acc[o];\n");
    let mut indent = String::from("                ");
    for l in 0..levels {
        let _ = writeln!(
            s,
            "{indent}if ((m & {}u) == 0u) {{ s{l}[o] = v; }} else {{",
            1u32 << l
        );
        indent.push_str("    ");
        let _ = writeln!(s, "{indent}PREC float w{l} = s{l}[o] + v;");
        let _ = writeln!(s, "{indent}v = w{l};");
    }
    // The last slot completes the tree; its register is free from here on
    // and holds the result.
    let _ = writeln!(s, "{indent}s{}[o] = v;", levels - 1);
    for _ in 0..levels {
        indent.truncate(indent.len() - 4);
        let _ = writeln!(s, "{indent}}}");
    }
    s.push_str("                }\n                acc[o] = 0.0;\n");
    s
}

fn prod_glsl(id: &str, p: &PfProdKey) -> Result<String> {
    p.format.check()?;
    p.tiling.check()?;
    if p.cols == 0 || !p.cols.is_multiple_of(32) {
        return Err(Error::Plan(format!(
            "columns {} must be a positive multiple of 32",
            p.cols
        )));
    }
    if !p.lpr.is_power_of_two() || p.lpr > 256 {
        return Err(Error::Plan(format!(
            "lanes per row {} must be a power of two up to 256",
            p.lpr
        )));
    }
    let t = p.tiling;
    let mut s = header(t.threads(), p.strict, id);
    def(&mut s, "NBLK", p.cols / 32);
    def(&mut s, "BITS", p.format.bits());
    def(&mut s, "CODE_WORDS", p.format.code_words(p.cols));
    def(&mut s, "ROW_WORDS", p.format.row_words(p.cols));
    def(&mut s, "LPR", p.lpr);
    def(&mut s, "LOGLPR", p.lpr.trailing_zeros());
    def(&mut s, "TM", t.tm);
    def(&mut s, "TN", t.tn);
    def(&mut s, "TMT", t.tmt);
    def(&mut s, "TNT", t.tnt);
    def(&mut s, "NO", t.tmt * t.tnt);
    def(&mut s, "TGM", t.tm / t.tmt);
    def(&mut s, "TGN", t.tn / t.tnt);
    def(&mut s, "AHEAD", 1);
    def(&mut s, "PREFETCH", u32::from(t.prefetch));
    def(&mut s, "WSTR", 9);
    match p.source {
        RowSource::Dense => def(&mut s, "MODE", 0),
        RowSource::Expert { rows } => {
            def(&mut s, "MODE", 1);
            def(&mut s, "MROWS", rows);
            def(&mut s, "TILE_WORDS", TILE_WORDS);
        }
    }
    match p.epilogue {
        PfEpilogue::Store => def(&mut s, "EPI", 0),
        PfEpilogue::StoreHalf { .. } => {
            return Err(Error::Plan(
                "halves are stored by products with matrix instructions only".into(),
            ));
        }
        PfEpilogue::Act { clamp_bits } => {
            let c = f32::from_bits(clamp_bits);
            if !(c.is_finite() && c > 0.0) {
                return Err(Error::Plan("activation clamp must be positive".into()));
            }
            def(&mut s, "EPI", 2);
            hexdef(&mut s, "M_CLAMP", c);
            hexdef(&mut s, "M_INV_CLAMP", 1.0 / c);
        }
        PfEpilogue::Write {
            streams,
            d,
            store_update,
        }
        | PfEpilogue::WriteAdd {
            streams,
            d,
            store_update,
        } => {
            if !(1..=8).contains(&streams) || d == 0 {
                return Err(Error::Plan("write: streams in 1..=8".into()));
            }
            let add = matches!(p.epilogue, PfEpilogue::WriteAdd { .. });
            def(&mut s, "EPI", if add { 4 } else { 3 });
            def(&mut s, "NSTREAMS", streams);
            def(&mut s, "DMODEL", d);
            def(&mut s, "STORE_UPDATE", u32::from(store_update));
        }
    }
    if matches!(p.source, RowSource::Expert { .. }) && !matches!(p.epilogue, PfEpilogue::Act { .. })
    {
        return Err(Error::Plan(
            "grouped expert products end in the activation".into(),
        ));
    }
    let levels = p.lpr.trailing_zeros();
    let mut decl = String::new();
    for l in 0..levels {
        let _ = writeln!(decl, "    PREC float s{l}[NO];");
    }
    if levels == 0 {
        decl.push_str("#define RESULT(o) acc[o]\n");
    } else {
        let _ = writeln!(decl, "#define RESULT(o) s{}[o]", levels - 1);
    }
    s.push_str(PROD_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(p.format));
    s.push_str(&mathfn::glsl());
    s.push_str(&order_tables(p.cols / 32, p.lpr));
    s.push_str(LOAD_MACRO);
    let body = PROD_BODY
        .replace("__LEVELS__", &decl)
        .replace("__COMBINE__", &combine_code(levels));
    s.push_str(&body);
    Ok(s)
}

/// Loads block `k` of this thread's staging tasks into registers.
const LOAD_MACRO: &str = r#"
#define LOAD(kk) { \
    uint k_ = (kk); \
    if (wlive) { \
        for (uint b_ = 0u; b_ < BITS; b_++) blk[b_] = W.w[wcb + k_ * BITS + b_]; \
        scv = BLOCK_SCALE(wcb + CODE_WORDS, k_); \
    } else { scv = 0.0; } \
    for (uint i_ = 0u; i_ < XT; i_++) xv[i_] = xlive[i_] ? XV.x[xrow[i_] + k_ * 8u] : vec4(0.0); \
}
"#;

/// The block order (`ORD`) and, per step, the slots that end with it
/// (`CM0`, `CMN`): slot `m` in bit-reversed order owns the blocks `q, q +
/// LPR, ...` with `q = bitrev(m)`; slots without blocks are combined as
/// zero leaves right after the slot before them.
fn order_tables(nblk: u32, lpr: u32) -> String {
    let levels = lpr.trailing_zeros();
    let bitrev = |m: u32| {
        if levels == 0 {
            0
        } else {
            m.reverse_bits() >> (32 - levels)
        }
    };
    let mut ord = Vec::new();
    let mut cm0 = Vec::new();
    let mut cmn = Vec::new();
    let mut m = 0u32;
    while m < lpr {
        let q = bitrev(m);
        let mut k = q;
        while k < nblk {
            ord.push(k);
            cm0.push(u32::MAX);
            cmn.push(0u32);
            k += lpr;
        }
        // Slot m ends here, plus every following empty slot.
        let mut n = 1u32;
        while m + n < lpr && bitrev(m + n) >= nblk {
            n += 1;
        }
        let last = cm0.len() - 1;
        cm0[last] = m;
        cmn[last] = n;
        m += n;
    }
    let list = |v: &[u32]| {
        v.iter()
            .map(|x| format!("{x}u"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "const uint ORD[NBLK] = uint[]({});\nconst uint CM0[NBLK] = uint[]({});\nconst uint CMN[NBLK] = uint[]({});\n",
        list(&ord),
        list(&cm0),
        list(&cmn)
    )
}

const PROD_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#define PF(i) uintBitsToFloat(P.p[i])
"#;

/// Tiled product.
///
/// Dense source: unit = `TM` matrix rows (y, plus the unit offset of push
/// constant 15), x = `TN` activation rows; p1 matrix rows in this segment,
/// p2 weight base, p4 input base, p5 input stride, p6 output base, p7 output
/// stride, p8 first matrix row of the segment, p9..p13 as the write
/// kernels' epilogue (factor base, stream base, stream stride, addend base,
/// addend stride).
///
/// Expert source: unit (y) = one tile of the tile table, x = `TM` rows of the
/// expert's matrix; p2 base of expert 0's record, p3 words per record, p4
/// input base, p5 input stride, p6 output base (`MROWS` per pair), p9 tile
/// table base in binding 5, p10 pair list base in binding 5.
const PROD_BODY: &str = r#"
shared vec4 ws[TM * WSTR];
shared vec4 xs[TN * WSTR];
shared float wsc[TM];
#define XT ((TN * 8u + LS - 1u) / LS)

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tr = tid % TGM;
    uint tc = tid / TGM;
    uint unit = FIRST + gl_WorkGroupID.y + pc.p[15];
#if MODE == 0
    uint r0 = unit * TM;
    uint n0 = gl_WorkGroupID.x * TN;
    uint live = LIVE;
    if (n0 >= live) return;
    uint nrows = min(TN, live - n0);
    uint wbase = pc.p[2];
    uint mrows = pc.p[1];
#else
    uint tb = pc.p[9] + unit * TILE_WORDS;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint r0 = gl_WorkGroupID.x * TM;
    uint wbase = pc.p[2] + e * pc.p[3];
    uint mrows = MROWS;
#endif
    // Staging tasks of this thread: at most one half row of weights (four
    // quads of one block) and XT activation quads.
    bool wtask = tid < TM * 2u;
    uint wr = tid >> 1u;
    uint whalf = tid & 1u;
    bool wlive = wtask && r0 + wr < mrows;
    uint wcb = wbase + (r0 + wr) * ROW_WORDS;
    uint xrow[XT];
    bool xlive[XT];
    for (uint i = 0u; i < XT; i++) {
        uint idx = tid + i * LS;
        uint n = idx >> 3u;
        uint src = 0u;
        xlive[i] = idx < TN * 8u && n < nrows;
#if MODE == 0
        src = n0 + n;
#else
        if (xlive[i]) src = T.t[pc.p[10] + p0 + n];
#endif
        xrow[i] = ((pc.p[4] + src * pc.p[5]) >> 2u) + (idx & 7u);
    }
    float scv = 0.0;
    vec4 xv[XT];
    PREC float acc[NO];
__LEVELS__
    PREC vec4 t[NO];
    for (uint o = 0u; o < NO; o++) acc[o] = 0.0;
#if PREFETCH == 1
    LOAD(ORD[0]);
#endif
    for (uint s = 0u; s < NBLK; s++) {
        uint k = ORD[s];
        barrier();
#if PREFETCH == 0
        LOAD(k);
#endif
        // Registers to workgroup memory: decoded weights (unscaled), scales,
        // activation quads.
        if (wtask) {
            for (uint jj = 0u; jj < 4u; jj++) {
                uint j = whalf * 4u + jj;
                ws[wr * WSTR + j] = wlive ? DEC4(0u, j) : vec4(0.0);
            }
            if (whalf == 0u) wsc[wr] = scv;
        }
        for (uint i = 0u; i < XT; i++) {
            uint idx = tid + i * LS;
            if (idx < TN * 8u) xs[(idx >> 3u) * WSTR + (idx & 7u)] = xv[i];
        }
        barrier();
#if PREFETCH == 1
        if (s + 1u < NBLK) LOAD(ORD[s + 1u]);
#endif
        for (uint o = 0u; o < NO; o++) t[o] = vec4(0.0);
        for (uint j = 0u; j < 8u; j++) {
            vec4 a[TMT];
            vec4 b[TNT];
            for (uint i = 0u; i < TMT; i++) a[i] = ws[(tr + i * TGM) * WSTR + j];
            for (uint l = 0u; l < TNT; l++) b[l] = xs[(tc + l * TGN) * WSTR + j];
            for (uint i = 0u; i < TMT; i++) {
                for (uint l = 0u; l < TNT; l++) {
                    PREC vec4 prod = a[i] * b[l];
                    t[i * TNT + l] += prod;
                }
            }
        }
        for (uint i = 0u; i < TMT; i++) {
            float sc = wsc[tr + i * TGM];
            for (uint l = 0u; l < TNT; l++) {
                uint o = i * TNT + l;
                PREC float s01 = t[o].x + t[o].y;
                PREC float s23 = t[o].z + t[o].w;
                PREC float bs = s01 + s23;
                PREC float scaled = sc * bs;
                acc[o] += scaled;
            }
        }
        // Slots that end with this block (and empty slots after them) go
        // into the tree.
        for (uint c = 0u; c < CMN[s]; c++) {
            uint m = CM0[s] + c;
            for (uint o = 0u; o < NO; o++) {
__COMBINE__
            }
        }
    }
    // Epilogue.
    for (uint i = 0u; i < TMT; i++) {
        uint r = tr + i * TGM;
        uint grow = r0 + r;
        if (grow >= mrows) continue;
        for (uint l = 0u; l < TNT; l++) {
            uint n = tc + l * TGN;
            if (n >= nrows) continue;
            float v = RESULT(i * TNT + l);
#if MODE == 1
            F.f[pc.p[6] + (p0 + n) * MROWS + grow] = det_act(v);
#else
            uint row = n0 + n;
            uint gr = pc.p[8] + grow;
#if EPI == 0
            F.f[pc.p[6] + row * pc.p[7] + gr] = v;
#elif EPI == 2
            F.f[pc.p[6] + row * pc.p[7] + gr] = det_act(v);
#elif EPI == 3 || EPI == 4
#if EPI == 4
            PREC float u = v + F.f[pc.p[12] + row * pc.p[13] + gr];
#else
            float u = v;
#endif
            uint xs0 = pc.p[10] + row * pc.p[11] + gr;
            for (uint s = 0u; s < NSTREAMS; s++) {
                PREC float kx = PF(pc.p[9] + s) * F.f[xs0 + s * DMODEL];
                PREC float gu = PF(pc.p[9] + NSTREAMS + s) * u;
                PREC float nx = kx + gu;
                F.f[xs0 + s * DMODEL] = nx;
            }
#if STORE_UPDATE == 1
            F.f[pc.p[6] + row * pc.p[7] + gr] = u;
#endif
#endif
#endif
        }
    }
}
"#;

fn down_glsl(id: &str, d: &PfDownKey) -> Result<String> {
    d.shape.check().map_err(|e| Error::Plan(e.to_string()))?;
    let threads = d.threads();
    let ok = d.tm.is_multiple_of(8)
        && d.shape.latent.is_multiple_of(d.tm)
        && d.tqt > 0
        && d.tnt > 0
        && (d.tm / 4).is_multiple_of(d.tqt)
        && d.tn.is_multiple_of(d.tnt)
        && d.tqt * d.tnt <= 32
        && (32..=256).contains(&threads)
        && threads.is_power_of_two();
    if !ok {
        return Err(Error::Plan(format!(
            "prefill down tiling {d:?} is not supported"
        )));
    }
    let s0 = &d.shape;
    let mut s = header(threads, d.strict, id);
    def(&mut s, "LATENT", s0.latent);
    def(&mut s, "HIDDEN", s0.hidden);
    def(&mut s, "W2_CODES", s0.w2_code_offset());
    def(&mut s, "W2_SCALES", s0.w2_scale_offset());
    def(&mut s, "COL_WORDS", s0.w2_col_words());
    def(&mut s, "SBLK_WORDS", s0.w2_scale_block_words());
    def(&mut s, "TM", d.tm);
    def(&mut s, "TQ", d.tm / 4);
    def(&mut s, "TN", d.tn);
    def(&mut s, "TQT", d.tqt);
    def(&mut s, "TNT", d.tnt);
    def(&mut s, "TGQ", d.tm / 4 / d.tqt);
    def(&mut s, "TGN", d.tn / d.tnt);
    def(&mut s, "TILE_WORDS", TILE_WORDS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(DOWN_BODY);
    Ok(s)
}

/// Grouped down-projection. Unit (y) = one tile, x = `TM` outputs.
/// p2 base of expert 0's record, p3 words per record, p4 inner-value base
/// (`HIDDEN` per pair), p5 output base (`LATENT` per pair), p9 tile table base
/// (binding 5).
///
/// Per output and pair: `z = sum_c h_c * (code * scale)` over all columns in
/// ascending order, the order of the write kernel (which may skip columns
/// whose inner value is zero in all its rows: the same sum up to the sign
/// of a zero).
const DOWN_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float h[]; } H;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } Z;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#define QSTR (TQ + 1u)
shared vec4 wd[32u * QSTR];
shared float hs[TN * 33u];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tq = tid % TGQ;
    uint tc = tid / TGQ;
    uint unit = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint tb = pc.p[9] + unit * TILE_WORDS;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint o0 = gl_WorkGroupID.x * TM;
    uint base = pc.p[2] + e * pc.p[3];
    PREC vec4 acc[TQT * TNT];
    for (uint i = 0u; i < TQT * TNT; i++) acc[i] = vec4(0.0);
    for (uint cblk = 0u; cblk < HIDDEN / 32u; cblk++) {
        barrier();
        for (uint idx = tid; idx < 32u * (TM / 8u); idx += LS) {
            uint c = idx / (TM / 8u);
            uint wj = idx % (TM / 8u);
            uint j = o0 / 8u + wj;
            uint sw = base + W2_SCALES + cblk * SBLK_WORDS + 2u * j;
            vec4 sclo = e8m0_x4(W.w[sw]);
            vec4 schi = e8m0_x4(W.w[sw + 1u]);
            uint w = W.w[base + W2_CODES + (cblk * 32u + c) * COL_WORDS + j];
            PREC vec4 vlo = mxfp4_x4(w) * sclo;
            PREC vec4 vhi = mxfp4_x4(w >> 16u) * schi;
            wd[c * QSTR + 2u * wj] = vlo;
            wd[c * QSTR + 2u * wj + 1u] = vhi;
        }
        for (uint idx = tid; idx < TN * 32u; idx += LS) {
            uint n = idx >> 5u;
            uint c = idx & 31u;
            float v = 0.0;
            if (n < nrows) v = H.h[pc.p[4] + (p0 + n) * HIDDEN + cblk * 32u + c];
            hs[n * 33u + c] = v;
        }
        barrier();
        for (uint c = 0u; c < 32u; c++) {
            vec4 wv[TQT];
            for (uint g = 0u; g < TQT; g++) wv[g] = wd[c * QSTR + tq + g * TGQ];
            for (uint l = 0u; l < TNT; l++) {
                // The scalar is widened before it multiplies a vector.
                vec4 hv = vec4(hs[(tc + l * TGN) * 33u + c]);
                for (uint g = 0u; g < TQT; g++) {
                    PREC vec4 pr = hv * wv[g];
                    acc[g * TNT + l] += pr;
                }
            }
        }
    }
    for (uint l = 0u; l < TNT; l++) {
        uint n = tc + l * TGN;
        if (n >= nrows) continue;
        for (uint g = 0u; g < TQT; g++) {
            uint o = o0 + (tq + g * TGQ) * 4u;
            uint zb = pc.p[5] + (p0 + n) * LATENT + o;
            vec4 v = acc[g * TNT + l];
            Z.z[zb] = v.x; Z.z[zb + 1u] = v.y; Z.z[zb + 2u] = v.z; Z.z[zb + 3u] = v.w;
        }
    }
}
"#;

/// Convolution over the rows of a chunk. Unit = 64 channels, one lane each.
///
/// p1 projection base, p2 projection stride (binding 3), p3 tap base
/// (binding 4, `K` per channel, oldest first), p4 base of the slot read
/// before the first row, p5 base of the slot written (binding 1, words), p6
/// snapshot table base in binding 4 (count, then pairs of row and slot
/// base), p7 offset of the layer's window inside a slot, p10 first row, p11
/// rows.
///
/// Per row and channel the operations of the write kernel's epilogue:
/// `sum = ((0 + t_0 h_0) + t_1 h_1) + ... + t_{K-1} raw`, `silu(sum)`
/// replaces the raw product, the window moves on by one.
const CONV_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

void main() {
    uint ch = (FIRST + gl_WorkGroupID.y + pc.p[15]) * LS + gl_LocalInvocationID.x;
    if (ch >= CONV_CH) return;
    uint first = pc.p[10];
    uint end = first + pc.p[11];
    float tap[KTAPS];
    for (uint j = 0u; j < KTAPS; j++) tap[j] = PF(pc.p[3] + ch * KTAPS + j);
    float hist[KTAPS - 1];
    uint wsrc = (first == 0u ? pc.p[4] : pc.p[5]) + pc.p[7] + ch * (KTAPS - 1u);
    for (uint j = 0u; j + 1u < KTAPS; j++) hist[j] = S.s[wsrc + j];
    uint snaps = P.p[pc.p[6]];
    for (uint n = first; n < end; n++) {
        uint idx = pc.p[1] + n * pc.p[2] + ch;
        float raw = F.f[idx];
        PREC float sum = 0.0;
        for (uint j = 0u; j + 1u < KTAPS; j++) {
            PREC float t = tap[j] * hist[j];
            sum += t;
        }
        PREC float tl = tap[KTAPS - 1u] * raw;
        sum += tl;
        F.f[idx] = det_silu(sum);
        for (uint j = 0u; j + 2u < KTAPS; j++) hist[j] = hist[j + 1u];
        hist[KTAPS - 2u] = raw;
        for (uint q = 0u; q < snaps; q++) {
            if (P.p[pc.p[6] + 1u + 2u * q] == n) {
                uint sb = P.p[pc.p[6] + 2u + 2u * q] + pc.p[7] + ch * (KTAPS - 1u);
                for (uint j = 0u; j + 1u < KTAPS; j++) S.s[sb + j] = hist[j];
            }
        }
    }
    uint wdst = pc.p[5] + pc.p[7] + ch * (KTAPS - 1u);
    for (uint j = 0u; j + 1u < KTAPS; j++) S.s[wdst + j] = hist[j];
}
"#;

/// GDP state over the rows of a chunk. Unit = one head; lane `r` owns row
/// `r` of the head's state matrix. The rows run one after the other; the
/// first reads the slot at p4, every row writes (in place) the slot at p8.
///
/// p1 projection base, p2 stride, p3 parameter base, p4 source slot base,
/// p5 word offset of the layer's state matrices inside a slot, p6 output
/// base, p7 output stride, p8 destination slot base, p9 snapshot table base
/// (count, then pairs of row and slot base), p10 first row, p11 rows.
///
/// Per row the operations of the write kernel, in the same order.
const GDP_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { vec4 z[]; } SV;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sa[LS * (NJ + 1)];
shared float sc[LS];
#if ZREG == 1
// The lane's row of the state matrix stays in registers over the rows of
// the chunk (the same values the write kernel reads and writes in memory).
vec4 zr[DK / 4u];
#define ZGET(c) zr[c]
#define ZPUT(c, v) zr[c] = (v)
#else
#define ZGET(c) SV.z[zs + (c)]
#define ZPUT(c, v) SV.z[zd + (c)] = (v)
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint first = pc.p[10];
    uint end = first + pc.p[11];
    uint zo = pc.p[5] + (h * DV + min(lane, DV - 1u)) * DK;
    uint snaps = P.p[pc.p[9]];
#if ZREG == 1
    {
        uint z0 = ((first == 0u ? pc.p[4] : pc.p[8]) + zo) >> 2u;
        for (uint c = 0u; c < DK / 4u; c++) zr[c] = SV.z[z0 + c];
    }
#endif
    for (uint n = first; n < end; n++) {
        bool on = lane < DV;
        uint yb = pc.p[1] + n * pc.p[2];
        uint qb = yb + h * DK;
        uint kb = yb + OFF_K + h * NJ * DK;
#if SPLIT == 1
        float nk[NJ];
        uint nb = pc.p[12] + n * pc.p[13] + h * (NJ + 1u);
        for (uint j = 0u; j < NJ; j++) nk[j] = F.f[nb + j];
        float nq = F.f[nb + NJ];
#else
        for (uint j = 0u; j <= NJ; j++) {
            uint b = j < NJ ? kb + j * DK : qb;
            precise float a = 0.0;
            for (uint i = lane; i < DK; i += LS) {
                float v = F.f[b + i];
                precise float sq = v * v;
                a += sq;
            }
            sa[j * LS + lane] = a;
        }
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) {
                for (uint j = 0u; j <= NJ; j++) sa[j * LS + lane] += sa[j * LS + lane + s];
            }
            barrier();
        }
        float nk[NJ];
        for (uint j = 0u; j < NJ; j++) {
            precise float t = sa[j * LS] + M_KEY_EPS;
            nk[j] = det_rsqrt(t);
        }
        precise float tq = sa[NJ * LS] + M_KEY_EPS;
        precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
#endif
        float gated = 0.0;
        uint zs = ((n == 0u ? pc.p[4] : pc.p[8]) + zo) >> 2u;
        uint zd = (pc.p[8] + zo) >> 2u;
        if (on) {
            precise float da = F.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
            precise float ga = PF(pc.p[3] + h) * det_softplus(da);
            float gamma = det_exp(ga);
            float coef[NJ];
            for (uint p = 0u; p <= NJ; p++) {
                precise vec4 a4 = vec4(0.0);
                for (uint c = 0u; c < DK / 4u; c++) {
                    precise vec4 zv = vec4(gamma) * ZGET(c);
                    for (uint j = 0u; j < p; j++) {
                        precise vec4 kh = XV.x[(kb >> 2u) + j * (DK / 4u) + c] * vec4(nk[j]);
                        precise vec4 up = vec4(coef[j]) * kh;
                        zv += up;
                    }
                    if (p < NJ) {
                        precise vec4 kh = XV.x[(kb >> 2u) + p * (DK / 4u) + c] * vec4(nk[p]);
                        precise vec4 t = zv * kh;
                        a4 += t;
                    } else {
                        ZPUT(c, zv);
                        precise vec4 qh = XV.x[(qb >> 2u) + c] * vec4(nq);
                        precise vec4 t = zv * qh;
                        a4 += t;
                    }
                }
                precise float s01 = a4.x + a4.y;
                precise float s23 = a4.z + a4.w;
                precise float dt = s01 + s23;
                if (p < NJ) {
                    float beta = det_sigmoid(F.f[yb + OFF_BETA + h * NJ + p]);
                    precise float e = F.f[yb + OFF_V + (h * NJ + p) * DV + lane] - dt;
                    precise float cf = beta * e;
                    coef[p] = cf;
                } else {
                    precise float g = dt * det_silu(F.f[yb + OFF_GATE + h * DV + lane]);
                    gated = g;
                }
            }
        }
#if SPLIT == 1
        if (on) {
            // The read-out before its norm (see the post kernel).
            F.f[pc.p[6] + n * pc.p[7] + h * DV + lane] = gated;
#else
        precise float gsq = gated * gated;
        sc[lane] = gsq;
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) sc[lane] += sc[lane + s];
            barrier();
        }
        precise float mean = sc[0] * M_INV_DV;
        precise float ms = mean + M_EPS;
        float scale = det_rsqrt(ms);
        if (on) {
            precise float o1 = gated * scale;
            precise float o2 = o1 * PF(pc.p[3] + 2u * NHEADS + h * DV + lane);
            F.f[pc.p[6] + n * pc.p[7] + h * DV + lane] = o2;
#endif
            for (uint q = 0u; q < snaps; q++) {
                if (P.p[pc.p[9] + 1u + 2u * q] == n) {
                    uint sb = (P.p[pc.p[9] + 2u + 2u * q] + zo) >> 2u;
#if ZREG == 1
                    for (uint c = 0u; c < DK / 4u; c++) SV.z[sb + c] = zr[c];
#else
                    for (uint c = 0u; c < DK / 4u; c++) SV.z[sb + c] = SV.z[zd + c];
#endif
                }
            }
        }
#if SPLIT == 0
        barrier();
#endif
    }
#if ZREG == 1
    if (lane < DV) {
        uint zd = (pc.p[8] + zo) >> 2u;
        for (uint c = 0u; c < DK / 4u; c++) SV.z[zd + c] = zr[c];
    }
#endif
}
"#;

/// Norms of the keys and the query per row and head (unit = row, x =
/// head): p1 projection base, p2 stride, p12 norm base, p13 norm stride
/// (`heads * (steps + 1)` used: `steps` key norms, then the query norm).
const GDP_PREP_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
shared float sa[LS * (NJ + 1)];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint n = FIRST + gl_WorkGroupID.y + pc.p[15];
    if (n >= LIVE) return;
    uint h = gl_WorkGroupID.x;
    uint yb = pc.p[1] + n * pc.p[2];
    uint qb = yb + h * DK;
    uint kb = yb + OFF_K + h * NJ * DK;
    for (uint j = 0u; j <= NJ; j++) {
        uint b = j < NJ ? kb + j * DK : qb;
        precise float a = 0.0;
        for (uint i = lane; i < DK; i += LS) {
            float v = F.f[b + i];
            precise float sq = v * v;
            a += sq;
        }
        sa[j * LS + lane] = a;
    }
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (uint j = 0u; j <= NJ; j++) sa[j * LS + lane] += sa[j * LS + lane + s];
        }
        barrier();
    }
    if (lane == 0u) {
        uint nb = pc.p[12] + n * pc.p[13] + h * (NJ + 1u);
        for (uint j = 0u; j < NJ; j++) {
            precise float t = sa[j * LS] + M_KEY_EPS;
            F.f[nb + j] = det_rsqrt(t);
        }
        precise float tq = sa[NJ * LS] + M_KEY_EPS;
        precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
        F.f[nb + NJ] = nq;
    }
}
"#;

/// The norm of the read-out per row and head (unit = row, x = head): p3
/// parameter base (gains after `2 * heads` values), p6 read-out base, p7
/// stride.
const GDP_POST_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float sc[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint n = FIRST + gl_WorkGroupID.y + pc.p[15];
    if (n >= LIVE) return;
    uint h = gl_WorkGroupID.x;
    bool on = lane < DV;
    uint o = pc.p[6] + n * pc.p[7] + h * DV + lane;
    float gated = on ? F.f[o] : 0.0;
    precise float gsq = gated * gated;
    sc[lane] = gsq;
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) sc[lane] += sc[lane + s];
        barrier();
    }
    precise float mean = sc[0] * M_INV_DV;
    precise float ms = mean + M_EPS;
    float scale = det_rsqrt(ms);
    if (on) {
        precise float o1 = gated * scale;
        precise float o2 = o1 * PF(pc.p[3] + 2u * NHEADS + h * DV + lane);
        F.f[o] = o2;
    }
}
"#;

/// Router, one workgroup per row (the per-row part of the write path's
/// router, operation for operation), plus the count of rows per expert.
///
/// p1 logit base, p2 logit stride (binding 1), p3 bias base (binding 3),
/// p4 route region base (binding 2, [`RouteLayout`]), p5 rows of the route
/// layout, p7 routed scale bits. Writes the chosen experts (best first), the
/// mix table row (count, spare, weights; the slots are written by the
/// placement) and adds one to the count of every chosen expert.
const ROUTER_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float f[]; } F;
layout(std430, set = 0, binding = 2) buffer B2 { uint t[]; } T;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define NONE 0xFFFFFFFFu

shared float sp[NE];
shared float sk[NE];
shared uint taken[(NE + 31u) >> 5u];
shared float bk[LS];
shared uint bi[LS];
shared uint sel[TOPK];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint n = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint rb = pc.p[4];
    uint ne4 = (NE + 3u) & ~3u;
    uint t_counts = rb + T_COUNTS;
    uint t_chosen = t_counts + 2u * ne4;
    uint t_mix = t_chosen + pc.p[5] * TOPK;
    uint lb = pc.p[1] + n * pc.p[2];
    for (uint e = lane; e < NE; e += LS) {
        float pv = det_sigmoid(F.f[lb + e]);
        precise float k = pv + PF(pc.p[3] + e);
        sp[e] = pv;
        sk[e] = k;
    }
    for (uint w = lane; w < ((NE + 31u) >> 5u); w += LS) taken[w] = 0u;
    barrier();
    for (uint i = 0u; i < TOPK; i++) {
        float best = 0.0;
        uint bidx = NONE;
        for (uint e = lane; e < NE; e += LS) {
            if ((taken[e >> 5u] & (1u << (e & 31u))) != 0u) continue;
            float k = sk[e];
            precise float r = isnan(k) ? uintBitsToFloat(0x7f800000u) : k + 0.0;
            if (bidx == NONE || r > best) { best = r; bidx = e; }
        }
        bk[lane] = best;
        bi[lane] = bidx;
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) {
                uint o = lane + s;
                bool better = bi[o] != NONE && (bi[lane] == NONE || bk[o] > bk[lane]
                    || (bk[o] == bk[lane] && bi[o] < bi[lane]));
                if (better) { bk[lane] = bk[o]; bi[lane] = bi[o]; }
            }
            barrier();
        }
        if (lane == 0u) {
            uint e = bi[0];
            sel[i] = e;
            taken[e >> 5u] |= 1u << (e & 31u);
            T.t[t_chosen + n * TOPK + i] = e;
        }
        barrier();
    }
    if (lane == 0u) {
        precise float total = 0.0;
        for (uint i = 0u; i < TOPK; i++) total += sp[sel[i]];
        float inv = det_recip(total);
        uint mb = t_mix + n * MIXW;
        T.t[mb] = TOPK;
        T.t[mb + 1u] = 0u;
        for (uint i = 0u; i < TOPK; i++) {
            precise float sw = uintBitsToFloat(pc.p[7]) * sp[sel[i]];
            precise float w = sw * inv;
            T.t[mb + 3u + 2u * i] = floatBitsToUint(w);
            atomicAdd(T.t[t_counts + sel[i]], 1u);
        }
    }
}
"#;

/// Exclusive scan of the counts and the tile list, one workgroup (lane 0
/// walks the experts in ascending order, so everything is a function of the
/// counts). p4 route region base, p5 rows of the route layout.
///
/// Writes the indirect arguments of every part (p8 parts, p9 tiles per
/// part), `(UPX, n, 1)` and `(DOWNX, n, 1)` with `n` the tiles of the part
/// (the last one partial, zero workgroups for empty parts), the statistics (experts used, tiles, pairs, padded pairs), the offsets and
/// the tile table: per expert in ascending order, tiles of `TROWS` rows in
/// ascending pair order, the last one partial.
const SCAN_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint t[]; } T;

void main() {
    if (gl_LocalInvocationID.x != 0u) return;
    uint rb = pc.p[4];
    uint ne4 = (NE + 3u) & ~3u;
    uint t_counts = rb + T_COUNTS;
    uint t_off = t_counts + ne4;
    uint t_chosen = t_off + ne4;
    uint rows = pc.p[5];
    uint mixw = pc.p[6];
    uint topk = pc.p[7];
    uint t_mix = t_chosen + rows * topk;
    uint t_pairs = t_mix + rows * mixw;
    uint t_tiles = t_pairs + rows * topk;
    uint off = 0u;
    uint tiles = 0u;
    uint items = 0u;
    for (uint e = 0u; e < NE; e++) {
        uint c = T.t[t_counts + e];
        T.t[t_off + e] = off;
        if (c > 0u) items++;
        for (uint r = 0u; r < c; r += TROWS) {
            uint tb = t_tiles + tiles * TILE_WORDS;
            T.t[tb] = e;
            T.t[tb + 1u] = off + r;
            T.t[tb + 2u] = min(TROWS, c - r);
            T.t[tb + 3u] = 0u;
            tiles++;
        }
        off += c;
    }
    uint nparts = min(pc.p[8], MAX_PARTS);
    uint part_tiles = pc.p[9];
    for (uint k = 0u; k < nparts; k++) {
        uint first = k * part_tiles;
        uint n = tiles > first ? min(part_tiles, tiles - first) : 0u;
        T.t[rb + 8u * k] = n > 0u ? UPX : 0u;
        T.t[rb + 8u * k + 1u] = n;
        T.t[rb + 8u * k + 2u] = 1u;
        T.t[rb + 8u * k + 4u] = n > 0u ? DOWNX : 0u;
        T.t[rb + 8u * k + 5u] = n;
        T.t[rb + 8u * k + 6u] = 1u;
    }
    T.t[rb + 8u * MAX_PARTS] = items;
    T.t[rb + 8u * MAX_PARTS + 1u] = tiles;
    T.t[rb + 8u * MAX_PARTS + 2u] = off;
    T.t[rb + 8u * MAX_PARTS + 3u] = tiles * TROWS;
}
"#;

/// The inputs of the MTP block's attention, per row of a chunk (unit = one
/// row, 64 lanes), with the RMSNorm of the write path's MTP kernel: lanes
/// take every 64th value, the partial sums of squares go through a pairwise
/// tree. p1 mode; p2 word offset of the embedding table (binding 3,
/// bfloat16 pairs); p3 base of the hidden states of the positions before
/// (row `n` = position `base + n - 1`); p4 pair base (`2 d` per row); p5
/// `x0` base; p6 attention-input base; p7 gain base (binding 2: `norm_e`,
/// `norm_h`, `attention_norm`, `d` each); p8 token base (binding 4).
///
/// Mode 0: pair = [RMSNorm(embedding[token]) ; RMSNorm(h_before)].
/// Mode 1: attention input = RMSNorm(x0) with `attention_norm`.
const MTP_VEC_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float a[]; } A;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float w[]; } NW;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint w[]; } EMB;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } TOK;
shared float sh1[LS];
float val(uint kind, uint b1, uint i) {
    if (kind == 0u) return A.a[b1 + i];
    uint w = EMB.w[b1 + (i >> 1u)];
    return uintBitsToFloat(((w >> ((i & 1u) * 16u)) & 0xFFFFu) << 16u);
}
#define RMS(kind, b1, n, inv_n, gb, ob) { \
    PREC float acc_ = 0.0; \
    for (uint i = lane; i < (n); i += LS) { float v_ = val(kind, b1, i); PREC float sq_ = v_ * v_; acc_ += sq_; } \
    sh1[lane] = acc_; \
    barrier(); \
    for (uint st_ = LS >> 1u; st_ > 0u; st_ >>= 1u) { if (lane < st_) sh1[lane] += sh1[lane + st_]; barrier(); } \
    PREC float mean_ = sh1[0] * (inv_n); \
    PREC float me_ = mean_ + EPS; \
    float scale_ = det_rsqrt(me_); \
    barrier(); \
    for (uint i = lane; i < (n); i += LS) { \
        float v_ = val(kind, b1, i); \
        PREC float t0_ = v_ * scale_; \
        PREC float t1_ = t0_ * NW.w[(gb) + i]; \
        A.a[(ob) + i] = t1_; \
    } }
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint mode = pc.p[1];
    uint o = row * D;
    if (mode == 0u) {
        uint eb = pc.p[2] + TOK.t[pc.p[8] + row] * (D / 2u);
        RMS(3u, eb, D, INV_D, pc.p[7], pc.p[4] + row * 2u * D)
        RMS(0u, pc.p[3] + o, D, INV_D, pc.p[7] + D, pc.p[4] + row * 2u * D + D)
    } else {
        RMS(0u, pc.p[5] + o, D, INV_D, pc.p[7] + 2u * D, pc.p[6] + o)
    }
}
"#;

/// [`MTP_VEC_BODY`] with places in pictures: kind 4 reads their vectors.
fn mtp_vec_with_pictures() -> String {
    let val = "    uint w = EMB.w[b1 + (i >> 1u)];\n";
    let either = "    if (kind == 4u) return PIC.v[b1 + i];\n    uint w = EMB.w[b1 + (i >> 1u)];\n";
    let row = "        uint eb = pc.p[2] + TOK.t[pc.p[8] + row] * (D / 2u);\n        RMS(3u, eb,";
    let picked = "        uint tok = TOK.t[pc.p[8] + row];\n        \
        uint from = tok >= 0x80000000u ? 4u : 3u;\n        \
        uint eb = from == 4u ? (tok & 0x7fffffffu) * D : pc.p[2] + tok * (D / 2u);\n        \
        RMS(from, eb,";
    MTP_VEC_BODY
        .replacen(val, either, 1)
        .replacen(row, picked, 1)
}

/// Stable placement: one workgroup per expert walks the rows in ascending
/// order and gives each row that chose the expert the next pair index, so
/// the rows of an expert are in ascending row order (the documented order).
/// Writes the row into the pair list and the pair index into the mix table
/// at the row's selection rank. p4 route region base, p5 rows of the route
/// layout; LIVE rows.
const PLACE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint t[]; } T;
shared uint sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint e = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint rb = pc.p[4];
    uint ne4 = (NE + 3u) & ~3u;
    uint t_counts = rb + T_COUNTS;
    uint t_off = t_counts + ne4;
    uint t_chosen = t_off + ne4;
    uint rows = pc.p[5];
    uint t_mix = t_chosen + rows * TOPK;
    uint t_pairs = t_mix + rows * MIXW;
    if (T.t[t_counts + e] == 0u) return;
    uint base = T.t[t_off + e];
    uint run = 0u;
    uint live = LIVE;
    for (uint n0 = 0u; n0 < live; n0 += LS) {
        uint n = n0 + lane;
        uint flag = 0u;
        uint rank = 0u;
        if (n < live) {
            for (uint i = 0u; i < TOPK; i++) {
                if (T.t[t_chosen + n * TOPK + i] == e) { flag = 1u; rank = i; }
            }
        }
        sh[lane] = flag;
        barrier();
        // Inclusive scan (Hillis-Steele) over the flags.
        for (uint s = 1u; s < LS; s <<= 1u) {
            uint v = lane >= s ? sh[lane - s] : 0u;
            barrier();
            sh[lane] += v;
            barrier();
        }
        uint incl = sh[lane];
        uint total = sh[LS - 1u];
        if (flag == 1u) {
            uint pos = base + run + incl - 1u;
            T.t[t_pairs + pos] = n;
            T.t[t_mix + n * MIXW + 2u + 2u * rank] = pos;
        }
        run += total;
        barrier();
    }
}
"#;

/// The order in which the tiled product visits the blocks of a row: slots
/// in bit-reversed order, each slot's blocks ascending (for tests and
/// documentation).
pub fn block_order(nblk: u32, lpr: u32) -> Vec<u32> {
    let levels = lpr.trailing_zeros();
    let mut out = Vec::new();
    for m in 0..lpr {
        let q = if levels == 0 {
            0
        } else {
            m.reverse_bits() >> (32 - levels)
        };
        let mut k = q;
        while k < nblk {
            out.push(k);
            k += lpr;
        }
    }
    out
}

/// The write kernel's tree over `parts` (power of two) evaluated as the
/// tiled kernel does: leaves in bit-reversed order through a binary counter.
pub fn counter_tree(parts: &[f32]) -> f32 {
    let n = parts.len();
    let levels = n.trailing_zeros();
    let mut stack = vec![0f32; levels as usize];
    let mut tot = 0f32;
    for m in 0..n {
        let q = if levels == 0 {
            0
        } else {
            (m as u32).reverse_bits() >> (32 - levels)
        } as usize;
        let mut v = parts[q];
        let mut done = true;
        for (l, slot) in stack.iter_mut().enumerate() {
            if m & (1 << l) == 0 {
                *slot = v;
                done = false;
                break;
            }
            v += *slot;
        }
        if done {
            tot = v;
        }
    }
    if levels == 0 { parts[0] } else { tot }
}

/// Checks a dense plan of the write path against the prefill kernels: the
/// tiled product needs the lanes per row only.
pub fn lanes_per_row(plan: &RowPlan) -> u32 {
    plan.lanes_per_row()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mtp_block_reads_pictures_where_it_should() {
        let s = mtp_vec_with_pictures();
        assert!(s.contains("return PIC.v[b1 + i]") && s.contains("RMS(from, eb,"));
    }

    #[test]
    fn counter_tree_is_the_pairwise_tree() {
        for n in [1usize, 2, 4, 8, 32, 64] {
            let parts: Vec<f32> = (0..n)
                .map(|i| ((i * 7919 % 97) as f32 - 48.0) * 1.37e-3 + (i as f32) * 1e4)
                .collect();
            let mut tree = parts.clone();
            let want = moe_twin::trunk::tree_sum(&mut tree);
            assert_eq!(counter_tree(&parts).to_bits(), want.to_bits(), "n {n}");
        }
    }

    #[test]
    fn block_order_covers_every_block_once() {
        for (nblk, lpr) in [(96, 64), (24, 64), (48, 32), (24, 1), (128, 64)] {
            let mut o = block_order(nblk, lpr);
            o.sort_unstable();
            assert_eq!(o, (0..nblk).collect::<Vec<_>>());
        }
    }

    fn keys() -> Vec<PfKey> {
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let mut v = Vec::new();
        for f in [
            WeightFormat::FP8,
            WeightFormat::BF16,
            WeightFormat::int(8),
            WeightFormat::int(6),
            WeightFormat::int(5),
            WeightFormat::int(4),
            WeightFormat::MXFP4,
        ] {
            for (lpr, epi) in [
                (64, PfEpilogue::Store),
                (
                    32,
                    PfEpilogue::Write {
                        streams: 3,
                        d: 3072,
                        store_update: true,
                    },
                ),
                (
                    64,
                    PfEpilogue::WriteAdd {
                        streams: 3,
                        d: 3072,
                        store_update: true,
                    },
                ),
                (
                    64,
                    PfEpilogue::Act {
                        clamp_bits: 16f32.to_bits(),
                    },
                ),
            ] {
                v.push(PfKey::Prod(PfProdKey {
                    format: f,
                    cols: 3072,
                    lpr,
                    tiling: Tiling::DENSE,
                    strict: true,
                    epilogue: epi,
                    source: RowSource::Dense,
                }));
            }
        }
        v.push(PfKey::Prod(PfProdKey {
            format: WeightFormat::MXFP4,
            cols: 768,
            lpr: 1,
            tiling: Tiling::EXPERT,
            strict: true,
            epilogue: PfEpilogue::Act {
                clamp_bits: 16f32.to_bits(),
            },
            source: RowSource::Expert { rows: 4096 },
        }));
        v.push(PfKey::Down(PfDownKey {
            shape,
            tm: 128,
            tn: 16,
            tqt: 2,
            tnt: 4,
            strict: true,
        }));
        v.push(PfKey::Conv {
            channels: 16896,
            taps: 4,
        });
        v.push(PfKey::GdpState {
            heads: 24,
            key_dim: 128,
            value_dim: 64,
            steps: 3,
            eps_bits: 1e-5f32.to_bits(),
            zreg: true,
            split: true,
        });
        v.push(PfKey::GdpPrep {
            heads: 24,
            key_dim: 128,
            value_dim: 64,
            steps: 3,
        });
        v.push(PfKey::GdpPost {
            heads: 24,
            value_dim: 64,
            eps_bits: 1e-5f32.to_bits(),
        });
        v.push(PfKey::GdpState {
            heads: 24,
            key_dim: 128,
            value_dim: 64,
            steps: 3,
            eps_bits: 1e-5f32.to_bits(),
            zreg: false,
            split: false,
        });
        v.push(PfKey::Router {
            experts: 512,
            top_k: 10,
        });
        v.push(PfKey::RouteScan {
            experts: 512,
            tile_rows: 16,
            up_x: 64,
            down_x: 6,
        });
        v.push(PfKey::RoutePlace {
            experts: 512,
            top_k: 10,
        });
        for pictures in [false, true] {
            v.push(PfKey::MtpVec {
                dim: 3072,
                eps_bits: 1e-5f32.to_bits(),
                pictures,
            });
        }
        v
    }

    #[test]
    fn keys_are_unique_and_generate() {
        let mut ids = std::collections::HashSet::new();
        for k in keys() {
            assert!(ids.insert(k.id()), "duplicate {}", k.id());
            let src = k.glsl().unwrap();
            assert!(src.contains(&k.id()));
        }
    }

    #[test]
    fn no_driver_functions() {
        for k in keys() {
            let src = k.glsl().unwrap();
            for line in src.lines() {
                let code = line.split("//").next().unwrap_or("");
                for banned in ["sqrt(", " exp(", "tanh(", "log(", "pow(", "inversesqrt("] {
                    let hit = code.match_indices(banned).any(|(at, _)| {
                        !code[..at].ends_with("det_") && !code[..at].ends_with("det_r")
                    });
                    assert!(!hit, "{}: `{banned}` in `{line}`", k.id());
                }
            }
        }
    }

    #[test]
    fn sources_translate_when_a_compiler_is_present() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP sources_translate_when_a_compiler_is_present: no `glslc`");
            return;
        }
        for k in keys() {
            let src = k.glsl().unwrap();
            if let Err(e) = c.spirv(&src) {
                panic!("{}: {e}", k.id());
            }
        }
    }

    #[test]
    fn route_layout_is_disjoint() {
        let l = RouteLayout {
            experts: 512,
            top_k: 10,
            max_rows: 4096,
            tile_rows: 16,
            parts: 3,
        };
        assert!(l.counts() >= l.stats() + 4);
        assert!(l.part_tiles() * 3 >= l.max_tiles());
        assert!(l.offsets() >= l.counts() + 512);
        assert!(l.chosen() >= l.offsets() + 512);
        assert_eq!(l.mix(), l.chosen() + 4096 * 10);
        assert!(l.words() > l.tiles());
    }
}
