//! Kernels of the dense trunk (GDP mixer, stream read and write, dense
//! feed-forward), generated from the same building blocks as the kernels of
//! [`crate::kernelgen`]: its format decoders, its storage scheme and the
//! summation of its row product, plus the deterministic functions of
//! [`crate::mathfn`].
//!
//! Three kernel shapes cover a whole sublayer:
//!
//! * **read**: `RMSNorm(sum_s factor_s * X[s]; gain, eps)` for every row of
//!   the pass, one workgroup per row (the norm needs the whole vector);
//! * **product with epilogue**: matrix times the rows of the pass, and per
//!   matrix row a small tail that would otherwise be its own dispatch:
//!   the causal convolution with the private window plus SiLU (GDP input
//!   projections), the feed-forward activation, or the write into the
//!   residual streams;
//! * **GDP state**: per head the key and query norms, decay, the Householder
//!   steps on the recurrent matrix, the read-out, the output gate and the
//!   per-head norm; the rows of a pass run one after the other inside the
//!   dispatch, each reading the state its parent left.
//!
//! Buffer bindings shared by all of them (binding 0 is the control buffer):
//!
//! | Binding | Product kernels | Read | GDP state |
//! |---|---|---|---|
//! | 1 | weights (`uint`) | unused | state pool as `vec4` |
//! | 2 | work buffer as `vec4` (inputs) | unused | work buffer as `vec4` |
//! | 3 | work buffer as `float` | same | same |
//! | 4 | parameters and row table (`uint`) | same | same |
//! | 5 | state pool as `float` | unused | unused |
//!
//! Numerical contract: as in `kernelgen`, the summation depends on format,
//! shape, `local_size` and `group_rows` only; in the read and state kernels
//! it depends on the shape only. Row stage, stagger, read-ahead, grid width
//! and the composition of a pass change no bit.

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, RowPlan, WeightFormat, decoder, def, header, stage_ok};
use crate::mathfn;
use crate::variant::dense::{DenseVariant, FP8_WORD, rowvec_width};
use std::fmt::Write as _;

/// Words of one entry of the row table: parent row (or [`RT_NONE`]), word
/// offset of the state slot the row reads, word offset of the slot it
/// writes, one spare word.
pub const RT_WORDS: u32 = 4;
/// Parent entry of a row that hangs on the committed state.
pub const RT_NONE: u32 = u32::MAX;
pub use moe_twin::trunk::{GDP_KEY_EPS, READ_LS};

/// What a product kernel does with each finished matrix row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Epilogue {
    /// Store the product.
    Store,
    /// Matrix rows below `channels`: causal convolution over the last
    /// `taps - 1` raw products of the row's window plus the current one,
    /// SiLU, and the new window into the row's private slot. Other rows:
    /// store the product.
    GdpConv {
        /// Convolution channels `C`.
        channels: u32,
        /// Kernel size `K` (2..=8).
        taps: u32,
    },
    /// `(max(0, c * tanh(x / c)))^2`.
    Act {
        /// The clamp `c` as `f32` bits.
        clamp_bits: u32,
    },
    /// `X[s] <- keep_s * X[s] + gain_s * product` for every stream.
    Write {
        /// Number of streams `S`.
        streams: u32,
        /// Model width `d` (the product has `d` rows).
        d: u32,
        /// Also store the product itself (diagnostics, golden tests).
        store_update: bool,
    },
    /// `u = product + addend`, then `X[s] <- keep_s * X[s] + gain_s * u`
    /// for every stream (the up-projection of a mixture-of-experts sublayer
    /// adds the shared expert's output this way).
    WriteAdd {
        /// Number of streams `S`.
        streams: u32,
        /// Model width `d` (the product has `d` rows).
        d: u32,
        /// Also store `u` (diagnostics, golden tests).
        store_update: bool,
    },
}

impl Epilogue {
    fn name(&self) -> String {
        match self {
            Epilogue::Store => "store".into(),
            Epilogue::GdpConv { channels, taps } => format!("conv-c{channels}-k{taps}"),
            Epilogue::Act { clamp_bits } => format!("act-{clamp_bits:08x}"),
            Epilogue::Write {
                streams,
                d,
                store_update,
            } => format!(
                "write-s{streams}-d{d}{}",
                if *store_update { "-upd" } else { "" }
            ),
            Epilogue::WriteAdd {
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

/// Product kernel: `W x` for up to `rows` rows with an epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProdKey {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix columns (multiple of 32).
    pub cols: u32,
    /// Row stage (1, 2, 4 or 8).
    pub rows: u32,
    /// Plan parameters; `local_size` and `group_rows` fix the summation.
    pub plan: RowPlan,
    /// `precise` accumulation.
    pub strict: bool,
    /// Tail per matrix row.
    pub epilogue: Epilogue,
    /// Kernel variant of the product part ([`DenseVariant::Std`]: the row
    /// product of `kernelgen` with `plan`; a tile variant keeps the lane
    /// split of [`RowPlan::WIDE`] and computes several matrix rows per
    /// workgroup, see [`crate::variant::dense`]).
    pub variant: DenseVariant,
}

impl ProdKey {
    /// Matrix rows one unit (workgroup row of the grid) computes.
    pub fn rows_per_unit(&self) -> u32 {
        match self.variant {
            DenseVariant::Std => self.plan.rows_per_unit(),
            v => v.rows_per_group(self.rows),
        }
    }
}

/// GDP state kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpStateKey {
    /// Heads `H`.
    pub heads: u32,
    /// Key width `Dk` (multiple of 4).
    pub key_dim: u32,
    /// Value width `Dv` (multiple of 4, at most 256).
    pub value_dim: u32,
    /// Householder steps `J` (1..=8).
    pub steps: u32,
    /// RMSNorm epsilon as `f32` bits.
    pub eps_bits: u32,
    /// Row stage.
    pub rows: u32,
}

impl GdpStateKey {
    /// Lanes per workgroup: one per row of a head's state matrix.
    pub fn local_size(&self) -> u32 {
        moe_twin::trunk::gdp_state_local_size(self.value_dim)
    }
}

/// Identity of a trunk kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrunkKey {
    /// Stream read with RMSNorm.
    Read {
        /// Model width.
        d: u32,
        /// Streams.
        streams: u32,
        /// RMSNorm epsilon as `f32` bits.
        eps_bits: u32,
    },
    /// Product with epilogue.
    Prod(ProdKey),
    /// GDP state update.
    GdpState(GdpStateKey),
    /// Embedding rows of the tokens of a pass, widened into the residual
    /// streams.
    Embed {
        /// Model width.
        d: u32,
        /// Streams.
        streams: u32,
        /// Rows may be places in a picture: a token with the top bit set takes row `token -
        /// 2^31` of the vectors in binding 5 (`f32`) instead of a row of the table.
        pictures: bool,
    },
    /// Router of a mixture-of-experts sublayer: keys, the best experts of
    /// every row, their weights, and the item table and dispatch counts of
    /// the expert block, all on the device.
    Router(RouterKey),
    /// Two stream reads of the same streams with their own factors and
    /// gains (mixer read and shortcut read of a block), each with the order
    /// of operations of [`TrunkKey::Read`].
    ReadPair {
        /// Model width.
        d: u32,
        /// Streams.
        streams: u32,
        /// RMSNorm epsilon as `f32` bits.
        eps_bits: u32,
    },
    /// Weighted sum of the expert outputs of a row followed by its RMSNorm
    /// (the order of the expert mix, then of [`TrunkKey::Read`] with one
    /// stream and factor 1).
    MixNorm {
        /// Latent width `L`.
        latent: u32,
        /// Experts per row.
        top_k: u32,
        /// RMSNorm epsilon as `f32` bits.
        eps_bits: u32,
    },
    /// Two products into one output, `u = A a + B b`, with the stream write
    /// of [`Epilogue::Write`] (latent up-projection plus shared expert).
    Dual(DualKey),
    /// Copies committed rows of an attention store from their pending slots
    /// into their pages (the commit of the previous pass, run as the first
    /// stage of the next one).
    KvCommit {
        /// Words of a key/value record.
        kvw: u32,
        /// Words of an indexer key.
        di: u32,
    },
    /// Like `KvCommit` for stores whose pending slots hold more than the
    /// record (FP8: the rounded values, then the encoded record): copies
    /// `kvw` and `di` words from `slot * stride + offset`.
    KvCommitAt {
        /// Words of a key/value record.
        kvw: u32,
        /// Words of an indexer-key record.
        di: u32,
        /// Words of a pending KV slot and offset of the record in it.
        kv_slot: (u32, u32),
        /// Words of a pending indexer slot and offset of the record in it.
        idx_slot: (u32, u32),
    },
    /// Copies rows of width `d` between buffers by a table (the hidden
    /// states the MTP block pairs with its tokens).
    RowGather {
        /// Row width.
        d: u32,
    },
    /// Evaluates the functions of [`crate::mathfn`] (self test).
    MathProbe,
}

/// Two products into one output with the stream write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualKey {
    /// Format and columns of `A`.
    pub a: (WeightFormat, u32),
    /// Format and columns of `B`.
    pub b: (WeightFormat, u32),
    /// Row stage.
    pub rows: u32,
    /// Plan of both products (`local_size`, `group_rows` fix the summation).
    pub plan: RowPlan,
    /// `precise` accumulation.
    pub strict: bool,
    /// Streams.
    pub streams: u32,
    /// Model width (rows of both matrices).
    pub d: u32,
    /// Also store `u`.
    pub store_update: bool,
}

/// Router kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RouterKey {
    /// Routed experts `E` (at most 4096).
    pub experts: u32,
    /// Experts per row (at most 32).
    pub top_k: u32,
    /// Workgroups along z of the down-projection it writes into the
    /// dispatch counts (0 or 1: one; more: the slices of a kernel
    /// generation with partial sums).
    pub down_z: u32,
}

/// Lanes of the router kernel (fixed: part of the reduction order).
pub const ROUTER_LS: u32 = 64;

/// Layout of the router's region in the table buffer of a mixture-of-experts
/// sublayer, in words from the region's start. Sized for the largest row
/// stage, so every recording of a pass uses the same offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterTables {
    /// Routed experts `E`.
    pub experts: u32,
    /// Experts per row.
    pub top_k: u32,
}

impl RouterTables {
    /// Largest number of items (distinct experts) of a pass.
    pub fn max_items(&self) -> u32 {
        crate::trunk::MAX_STAGE * self.top_k
    }
    /// Words per row of the mix table: count, spare, `(slot, weight)` pairs.
    pub fn mix_words(&self) -> u32 {
        2 + 2 * self.top_k
    }
    /// Dispatch counts of the up-projection (`x, items, 1`).
    pub fn up_args(&self) -> u32 {
        0
    }
    /// Dispatch counts of the down-projection.
    pub fn down_args(&self) -> u32 {
        4
    }
    /// The item table ([`crate::kernelgen::ITEM_WORDS`] words per item).
    pub fn items(&self) -> u32 {
        8
    }
    /// The mix table, one entry per row.
    pub fn mix(&self) -> u32 {
        self.items() + self.max_items() * crate::kernelgen::ITEM_WORDS
    }
    /// The keys `sigmoid(logit) + bias`, `E` per row.
    pub fn keys(&self) -> u32 {
        self.mix() + crate::trunk::MAX_STAGE * self.mix_words()
    }
    /// The chosen experts, best first, `top_k` per row.
    pub fn chosen(&self) -> u32 {
        self.keys() + crate::trunk::MAX_STAGE * self.experts
    }
    /// Words of the region (a multiple of 4).
    pub fn words(&self) -> u32 {
        (self.chosen() + crate::trunk::MAX_STAGE * self.top_k).next_multiple_of(4)
    }
}

fn hexdef(s: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        s,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

impl TrunkKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        match self {
            TrunkKey::Read {
                d,
                streams,
                eps_bits,
            } => format!("trunk-read/d{d}-s{streams}-e{eps_bits:08x}/ls{READ_LS}"),
            TrunkKey::Prod(p) => format!(
                "trunk-prod/{}/c{}/r{}/{}/{}/{}{}",
                p.format.name(),
                p.cols,
                p.rows,
                p.plan.name(),
                if p.strict { "strict" } else { "fast" },
                p.epilogue.name(),
                tile_tag(p.variant, p.rows)
            ),
            TrunkKey::GdpState(g) => format!(
                "gdp-state/h{}-k{}-v{}-j{}-e{:08x}/r{}",
                g.heads, g.key_dim, g.value_dim, g.steps, g.eps_bits, g.rows
            ),
            TrunkKey::Embed {
                d,
                streams,
                pictures,
            } => {
                let pictures = if *pictures { "-pictures" } else { "" };
                format!("embed/d{d}-s{streams}{pictures}")
            }
            TrunkKey::Router(r) => format!(
                "router/e{}-k{}/ls{ROUTER_LS}{}",
                r.experts,
                r.top_k,
                if r.down_z > 1 {
                    format!("/z{}", r.down_z)
                } else {
                    String::new()
                }
            ),
            TrunkKey::ReadPair {
                d,
                streams,
                eps_bits,
            } => format!("trunk-read2/d{d}-s{streams}-e{eps_bits:08x}/ls{READ_LS}"),
            TrunkKey::MixNorm {
                latent,
                top_k,
                eps_bits,
            } => format!("mix-norm/l{latent}-k{top_k}-e{eps_bits:08x}/ls{READ_LS}"),
            TrunkKey::Dual(k) => format!(
                "trunk-dual/{}-c{}+{}-c{}/r{}/{}/{}/write-s{}-d{}{}",
                k.a.0.name(),
                k.a.1,
                k.b.0.name(),
                k.b.1,
                k.rows,
                k.plan.name(),
                if k.strict { "strict" } else { "fast" },
                k.streams,
                k.d,
                if k.store_update { "-upd" } else { "" }
            ),
            TrunkKey::KvCommit { kvw, di } => format!("kv-commit/kv{kvw}-i{di}"),
            TrunkKey::KvCommitAt {
                kvw,
                di,
                kv_slot,
                idx_slot,
            } => format!(
                "kv-commit/kv{kvw}-i{di}-s{}+{}-{}+{}",
                kv_slot.0, kv_slot.1, idx_slot.0, idx_slot.1
            ),
            TrunkKey::RowGather { d } => format!("row-gather/d{d}"),
            TrunkKey::MathProbe => "mathfn-probe/ls64".into(),
        }
    }

    /// Workgroups along x of one unit.
    pub fn x_groups(&self) -> u32 {
        match self {
            TrunkKey::Prod(p) => match p.variant {
                DenseVariant::Std => p.plan.grid_width,
                _ => 1,
            },
            TrunkKey::Dual(k) => k.plan.grid_width,
            _ => 1,
        }
    }

    /// Generates the GLSL source of the kernel.
    pub fn glsl(&self) -> Result<String> {
        match self {
            TrunkKey::Read {
                d,
                streams,
                eps_bits,
            } => {
                if *d == 0 || !d.is_multiple_of(4) || !(1..=8).contains(streams) {
                    return Err(Error::Plan(format!(
                        "read: width {d} must be a positive multiple of 4 and streams {streams} in 1..=8"
                    )));
                }
                let mut s = header(READ_LS, true, &self.id());
                def(&mut s, "DMODEL", *d);
                def(&mut s, "NSTREAMS", *streams);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_INV_D", 1.0 / *d as f32);
                s.push_str(&mathfn::glsl());
                s.push_str(READ_BODY);
                Ok(s)
            }
            TrunkKey::Prod(p) => {
                p.format.check()?;
                p.plan.check()?;
                stage_ok(p.rows)?;
                if p.cols == 0 || !p.cols.is_multiple_of(32) {
                    return Err(Error::Plan(format!(
                        "columns {} must be a positive multiple of 32",
                        p.cols
                    )));
                }
                if p.variant != DenseVariant::Std {
                    return prod_tile_glsl(p, &self.id());
                }
                let mut s = header(p.plan.local_size, p.strict, &self.id());
                def(&mut s, "R", p.rows);
                def(&mut s, "NBLK", p.cols / 32);
                def(&mut s, "BITS", p.format.bits());
                def(&mut s, "CODE_WORDS", p.format.code_words(p.cols));
                def(&mut s, "ROW_WORDS", p.format.row_words(p.cols));
                def(&mut s, "LPR", p.plan.lanes_per_row());
                def(&mut s, "GROUP_ROWS", p.plan.group_rows);
                def(&mut s, "GW", p.plan.grid_width);
                def(&mut s, "STAGGER", p.plan.stagger);
                def(&mut s, "AHEAD", p.plan.ahead);
                def(&mut s, "RT_WORDS", RT_WORDS);
                epilogue_defs(&mut s, p.epilogue)?;
                s.push_str(PROD_BUFFERS);
                s.push_str(DECODE_FUNCTIONS);
                s.push_str(&decoder(p.format));
                s.push_str(&mathfn::glsl());
                s.push_str(PROD_BODY);
                s.push_str(PROD_EPILOGUE);
                s.push_str("}\n");
                Ok(s)
            }
            TrunkKey::GdpState(g) => {
                stage_ok(g.rows)?;
                let ok = g.heads > 0
                    && g.key_dim > 0
                    && g.key_dim.is_multiple_of(4)
                    && g.value_dim > 0
                    && g.value_dim.is_multiple_of(4)
                    && g.value_dim <= 256
                    && (1..=8).contains(&g.steps);
                if !ok {
                    return Err(Error::Plan(format!(
                        "gdp state: heads {}, key width {} and value width {} (multiples of 4, value width up to 256), steps {} (1..=8)",
                        g.heads, g.key_dim, g.value_dim, g.steps
                    )));
                }
                let channels =
                    g.heads * g.key_dim * (1 + g.steps) + g.heads * g.steps * g.value_dim;
                let mut s = header(g.local_size(), true, &self.id());
                def(&mut s, "R", g.rows);
                def(&mut s, "NHEADS", g.heads);
                def(&mut s, "DK", g.key_dim);
                def(&mut s, "DV", g.value_dim);
                def(&mut s, "NJ", g.steps);
                def(&mut s, "RT_WORDS", RT_WORDS);
                def(&mut s, "OFF_K", g.heads * g.key_dim);
                def(&mut s, "OFF_V", g.heads * g.key_dim * (1 + g.steps));
                def(&mut s, "OFF_GATE", channels);
                def(&mut s, "OFF_DECAY", channels + g.heads * g.value_dim);
                def(
                    &mut s,
                    "OFF_BETA",
                    channels + g.heads * g.value_dim + g.heads,
                );
                hexdef(&mut s, "M_EPS", f32::from_bits(g.eps_bits));
                hexdef(&mut s, "M_KEY_EPS", GDP_KEY_EPS);
                hexdef(&mut s, "M_INV_DV", 1.0 / g.value_dim as f32);
                hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / (g.key_dim as f32).sqrt());
                s.push_str(&mathfn::glsl());
                s.push_str(GDP_STATE_BODY);
                Ok(s)
            }
            TrunkKey::Embed {
                d,
                streams,
                pictures,
            } => {
                if *d == 0 || !d.is_multiple_of(2) || !(1..=8).contains(streams) {
                    return Err(Error::Plan(format!(
                        "embed: width {d} must be even and streams {streams} in 1..=8"
                    )));
                }
                let mut s = header(64, true, &self.id());
                def(&mut s, "DMODEL", *d);
                def(&mut s, "NSTREAMS", *streams);
                if *pictures {
                    s.push_str(PICTURES);
                    s.push_str(&embed_with_pictures());
                } else {
                    s.push_str(EMBED_BODY);
                }
                Ok(s)
            }
            TrunkKey::Router(r) => {
                if !(1..=4096).contains(&r.experts)
                    || !(1..=32).contains(&r.top_k)
                    || r.top_k > r.experts
                {
                    return Err(Error::Plan(format!(
                        "router: {} experts (1..=4096), top {} (1..=32)",
                        r.experts, r.top_k
                    )));
                }
                let t = RouterTables {
                    experts: r.experts,
                    top_k: r.top_k,
                };
                let mut s = header(ROUTER_LS, true, &self.id());
                def(&mut s, "NE", r.experts);
                def(&mut s, "TOPK", r.top_k);
                def(&mut s, "RMAX", crate::trunk::MAX_STAGE);
                def(&mut s, "ITEM_WORDS", crate::kernelgen::ITEM_WORDS);
                def(&mut s, "MIXW", t.mix_words());
                def(&mut s, "T_ITEMS", t.items());
                def(&mut s, "T_MIX", t.mix());
                def(&mut s, "T_KEYS", t.keys());
                def(&mut s, "T_CHOSEN", t.chosen());
                s.push_str(&mathfn::glsl());
                if r.down_z > 1 {
                    s.push_str(&ROUTER_BODY.replace(
                        "T.t[tb + 6u] = 1u;",
                        &format!("T.t[tb + 6u] = {}u;", r.down_z),
                    ));
                } else {
                    s.push_str(ROUTER_BODY);
                }
                Ok(s)
            }
            TrunkKey::ReadPair {
                d,
                streams,
                eps_bits,
            } => {
                if *d == 0 || !d.is_multiple_of(4) || !(1..=8).contains(streams) {
                    return Err(Error::Plan(format!(
                        "read: width {d} must be a positive multiple of 4 and streams {streams} in 1..=8"
                    )));
                }
                let mut s = header(READ_LS, true, &self.id());
                def(&mut s, "DMODEL", *d);
                def(&mut s, "NSTREAMS", *streams);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_INV_D", 1.0 / *d as f32);
                s.push_str(&mathfn::glsl());
                s.push_str(READ_PAIR_BODY);
                Ok(s)
            }
            TrunkKey::MixNorm {
                latent,
                top_k,
                eps_bits,
            } => {
                if *latent == 0 || !latent.is_multiple_of(4) || !(1..=32).contains(top_k) {
                    return Err(Error::Plan(format!(
                        "mix-norm: latent {latent} (multiple of 4), top {top_k} (1..=32)"
                    )));
                }
                let mut s = header(READ_LS, true, &self.id());
                def(&mut s, "LATENT", *latent);
                def(&mut s, "TOPK", *top_k);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_INV_D", 1.0 / *latent as f32);
                s.push_str(&mathfn::glsl());
                s.push_str(MIX_NORM_BODY);
                Ok(s)
            }
            TrunkKey::Dual(k) => dual_glsl(k, &self.id()),
            TrunkKey::RowGather { d } => {
                let mut s = header(64, true, &self.id());
                def(&mut s, "DMODEL", *d);
                s.push_str(ROW_GATHER_BODY);
                Ok(s)
            }
            TrunkKey::KvCommit { kvw, di } => {
                let mut s = header(64, true, &self.id());
                def(&mut s, "KVW", *kvw);
                def(&mut s, "DI", *di);
                s.push_str(KV_COMMIT_BODY);
                Ok(s)
            }
            TrunkKey::KvCommitAt {
                kvw,
                di,
                kv_slot,
                idx_slot,
            } => {
                let mut s = header(64, true, &self.id());
                def(&mut s, "KVW", *kvw);
                def(&mut s, "DI", *di);
                s.push_str(
                    &KV_COMMIT_BODY
                        .replace(
                            "PK.v[slot * KVW + i]",
                            &format!("PK.v[slot * {}u + {}u + i]", kv_slot.0, kv_slot.1),
                        )
                        .replace(
                            "PI.v[slot * DI + i]",
                            &format!("PI.v[slot * {}u + {}u + i]", idx_slot.0, idx_slot.1),
                        ),
                );
                Ok(s)
            }
            TrunkKey::MathProbe => {
                let mut s = header(64, true, &self.id());
                s.push_str(&mathfn::glsl());
                s.push_str(mathfn::PROBE_BODY);
                Ok(s)
            }
        }
    }
}

/// Defines of the epilogue of a product kernel.
fn epilogue_defs(s: &mut String, epilogue: Epilogue) -> Result<()> {
    match epilogue {
        Epilogue::Store => def(s, "EPI", 0),
        Epilogue::GdpConv { channels, taps } => {
            if channels == 0 || !(2..=8).contains(&taps) {
                return Err(Error::Plan(format!(
                    "convolution: {channels} channels, kernel size {taps} (2..=8)"
                )));
            }
            def(s, "EPI", 1);
            def(s, "CONV_CH", channels);
            def(s, "KTAPS", taps);
        }
        Epilogue::Act { clamp_bits } => {
            let clamp = f32::from_bits(clamp_bits);
            if !(clamp.is_finite() && clamp > 0.0) {
                return Err(Error::Plan("activation clamp must be positive".into()));
            }
            def(s, "EPI", 2);
            hexdef(s, "M_CLAMP", clamp);
            hexdef(s, "M_INV_CLAMP", 1.0 / clamp);
        }
        Epilogue::Write {
            streams,
            d,
            store_update,
        } => {
            if !(1..=8).contains(&streams) || d == 0 {
                return Err(Error::Plan(format!(
                    "write: streams {streams} must be in 1..=8, width {d} positive"
                )));
            }
            def(s, "EPI", 3);
            def(s, "NSTREAMS", streams);
            def(s, "DMODEL", d);
            def(s, "STORE_UPDATE", u32::from(store_update));
        }
        Epilogue::WriteAdd {
            streams,
            d,
            store_update,
        } => {
            if !(1..=8).contains(&streams) || d == 0 {
                return Err(Error::Plan(format!(
                    "write: streams {streams} must be in 1..=8, width {d} positive"
                )));
            }
            def(s, "EPI", 4);
            def(s, "NSTREAMS", streams);
            def(s, "DMODEL", d);
            def(s, "STORE_UPDATE", u32::from(store_update));
        }
    }
    Ok(())
}

/// The part of a product key's identifier that names a tile variant (empty
/// for the standard kernel, so its identifier and text stay as they were).
fn tile_tag(v: DenseVariant, rows: u32) -> String {
    match v {
        DenseVariant::Std => String::new(),
        DenseVariant::Tile {
            shuffle,
            rowvec,
            fma,
            word,
            bfe,
            w32,
            ..
        } => format!(
            "/tile-g{}{}{}{}{}{}{}{}",
            v.rows_per_group(rows),
            if shuffle { "-shuffle" } else { "" },
            if rowvec { "-rowvec" } else { "" },
            if fma { "-fma" } else { "" },
            if word { "-word" } else { "" },
            if bfe { "-bfe" } else { "" },
            if w32 { "-w32" } else { "" },
            if halves(v, rows) { "-half4" } else { "" }
        ),
    }
}

#[path = "compact_up.rs"]
pub mod compact_up;
#[path = "narrow_out.rs"]
pub mod narrow_out;
#[path = "quad_tile.rs"]
pub mod quad_tile;
#[path = "wave_tile.rs"]
pub mod wave_tile;

/// Product with epilogue in a tile variant: 64 lanes per matrix row (the
/// lane split and tree of [`RowPlan::WIDE`]), `G` matrix rows per workgroup,
/// unit = one workgroup. The product part is that of
/// [`crate::variant::dense::kernel`], operation for operation; the epilogue
/// is the one of the standard product kernel, run per matrix row of the
/// workgroup.
fn prod_tile_glsl(p: &ProdKey, id: &str) -> Result<String> {
    tile_source(p, id, 64, PROD_TILE_BODY)
}

/// Whether eight rows of the pass share one read of the codes in two halves
/// of four: twice the inputs of four rows would cost registers, and with them
/// waves in flight.
fn halves(v: DenseVariant, rows: u32) -> bool {
    rows == 8
        && matches!(
            v,
            DenseVariant::Tile {
                shuffle: false,
                bfe: true,
                rowvec: false,
                fma: false,
                ..
            }
        )
}

/// The tile text with the block sums of four rows at a time. Every sum keeps
/// its terms and their order.
fn halved(body: &str) -> Result<String> {
    let changed = || Error::Plan("product: the tile text changed".into());
    let from = "        PREC vec4 t[GR];\n";
    let to = "#else\n        // tv[";
    let (head, rest) = body.split_once(from).ok_or_else(changed)?;
    let (_, tail) = rest.split_once(to).ok_or_else(changed)?;
    Ok(format!("{head}{HALVES}{to}{tail}"))
}

const HALVES: &str = r#"        for (uint h = 0u; h < R; h += 4u) {
            PREC vec4 t[G * 4];
            for (uint e = 0u; e < G * 4u; e++) t[e] = vec4(0.0);
            for (uint j = 0u; j < 8u; j++) {
                vec4 xv[4];
                for (uint n = 0u; n < 4u; n++) xv[n] = XV.x[xb[h + n] + k * 8u + j];
                for (uint g = 0u; g < G; g++) {
                    vec4 v = DEC4(g * BITS, j);
                    for (uint n = 0u; n < 4u; n++) {
                        PREC vec4 prod = v * xv[n];
                        t[g * 4u + n] += prod;
                    }
                }
            }
            for (uint g = 0u; g < G; g++) {
                float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS + CODE_WORDS, k);
                for (uint n = 0u; n < 4u; n++) {
                    PREC float s01 = t[g * 4u + n].x + t[g * 4u + n].y;
                    PREC float s23 = t[g * 4u + n].z + t[g * 4u + n].w;
                    PREC float blocksum = s01 + s23;
                    PREC float scaled = sc * blocksum;
                    acc[g * R + h + n] += scaled;
                }
            }
        }
"#;

fn tile_source(p: &ProdKey, id: &str, lanes: u32, body: &str) -> Result<String> {
    let DenseVariant::Tile {
        shuffle,
        rowvec,
        fma,
        word,
        bfe,
        w32,
        ..
    } = p.variant
    else {
        return Err(Error::Plan("product: not a tile variant".into()));
    };
    if word && p.format != WeightFormat::FP8 {
        return Err(Error::Plan(
            "product: the word decoder is for FP8 weights".into(),
        ));
    }
    if bfe
        && !matches!(p.format.code, crate::kernelgen::Code::Int(_))
        && !wave_tile::is_wave(p.variant)
    {
        return Err(Error::Plan(
            "product: the bitfield decoder is for integer codes".into(),
        ));
    }
    if w32 && shuffle {
        return Err(Error::Plan(
            "product: subgroups of 32 lanes do not take the shuffle trees".into(),
        ));
    }
    if p.plan.lanes_per_row() != 64 {
        return Err(Error::Plan(
            "product: tile variants keep the lane split of the wide plan (64 lanes per row)".into(),
        ));
    }
    if wave_tile::is_wave(p.variant) {
        return wave_tile::source(p, id, lanes);
    }
    let g = p.variant.rows_per_group(p.rows);
    if !(1..=8).contains(&g) {
        return Err(Error::Plan(format!(
            "product: {g} matrix rows per workgroup (1..=8)"
        )));
    }
    let mut s = header(lanes, p.strict, id);
    if shuffle {
        // The extension line must follow the version line.
        s = s.replacen(
            "#version 450\n",
            "#version 450\n#extension GL_KHR_shader_subgroup_shuffle_relative : require\n",
            1,
        );
    }
    def(&mut s, "R", p.rows);
    def(&mut s, "G", g);
    def(&mut s, "GR", g * p.rows);
    def(&mut s, "NBLK", p.cols / 32);
    def(&mut s, "BITS", p.format.bits());
    def(&mut s, "CODE_WORDS", p.format.code_words(p.cols));
    def(&mut s, "ROW_WORDS", p.format.row_words(p.cols));
    def(&mut s, "AHEAD", g);
    def(&mut s, "SHUFFLE", u32::from(shuffle));
    def(&mut s, "ROWVEC", u32::from(rowvec));
    def(&mut s, "NV", rowvec_width(p.rows));
    def(&mut s, "FMA", u32::from(fma));
    def(&mut s, "RT_WORDS", RT_WORDS);
    epilogue_defs(&mut s, p.epilogue)?;
    s.push_str(PROD_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(p.format));
    if word {
        s.push_str(FP8_WORD);
    }
    if bfe {
        s.push_str(crate::variant3::dense::BFE_DECODER);
    }
    s.push_str(&mathfn::glsl());
    if halves(p.variant, p.rows) {
        s.push_str(&halved(body)?);
    } else {
        s.push_str(body);
    }
    s.push_str(PROD_EPILOGUE);
    s.push_str("    }\n}\n");
    Ok(s)
}

/// Product part of [`prod_tile_glsl`]. Unit = `G` matrix rows. p1 rows in
/// this segment, p2 weight base, p4 input base, p5 input stride per row,
/// p6 output base, p7 output stride, p8 first matrix row of the segment;
/// the epilogue parameters as in the standard product kernel.
///
/// With `ROWVEC` the rows of a column are the components of a vector, as
/// in the variant of the search; the vectors are assembled from the
/// row-major inputs of the work buffer (same products, same order).
const PROD_TILE_BODY: &str = r#"
shared float sh[LS * GR];

void main() {
    uint q = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint r0 = unit * G;
    uint nrows = pc.p[1];
    uint m = max(LIVE, 1u);
    PREC float acc[GR];
    for (uint e = 0u; e < GR; e++) acc[e] = 0.0;
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
    for (uint k = q; k < NBLK; k += LS) {
        for (uint g = 0u; g < G; g++) {
            // Rows past the end of the matrix recompute its last row; their
            // results are never stored.
            uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
            for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = W.w[cb + k * BITS + i];
        }
#if ROWVEC == 0
        PREC vec4 t[GR];
        for (uint e = 0u; e < GR; e++) t[e] = vec4(0.0);
        for (uint j = 0u; j < 8u; j++) {
            vec4 xv[R];
            for (uint n = 0u; n < R; n++) xv[n] = XV.x[xb[n] + k * 8u + j];
            for (uint g = 0u; g < G; g++) {
                vec4 v = DEC4(g * BITS, j);
                for (uint n = 0u; n < R; n++) {
#if FMA == 1
                    t[g * R + n] = fma(v, xv[n], t[g * R + n]);
#else
                    PREC vec4 prod = v * xv[n];
                    t[g * R + n] += prod;
#endif
                }
            }
        }
        for (uint g = 0u; g < G; g++) {
            float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS + CODE_WORDS, k);
            for (uint n = 0u; n < R; n++) {
                PREC float s01 = t[g * R + n].x + t[g * R + n].y;
                PREC float s23 = t[g * R + n].z + t[g * R + n].w;
                PREC float blocksum = s01 + s23;
#if FMA == 1
                acc[g * R + n] = fma(sc, blocksum, acc[g * R + n]);
#else
                PREC float scaled = sc * blocksum;
                acc[g * R + n] += scaled;
#endif
            }
        }
#else
        // tv[(g * 4 + i) * NV + v] holds rows 4v .. 4v + 3 and sums the
        // columns c = i mod 4 of the block.
        PREC vec4 tv[G * 4 * NV];
        for (uint e = 0u; e < G * 4u * NV; e++) tv[e] = vec4(0.0);
        for (uint j = 0u; j < 8u; j++) {
            vec4 xv[4 * NV];
            for (uint n = 0u; n < 4u * NV; n++) xv[n] = (n < R) ? XV.x[xb[min(n, R - 1u)] + k * 8u + j] : vec4(0.0);
            for (uint g = 0u; g < G; g++) {
                vec4 v = DEC4(g * BITS, j);
                for (uint i = 0u; i < 4u; i++) {
                    for (uint vv = 0u; vv < NV; vv++) {
                        vec4 xc = vec4(xv[4u * vv][i], xv[4u * vv + 1u][i], xv[4u * vv + 2u][i], xv[4u * vv + 3u][i]);
                        // The scalar is widened before it multiplies a vector.
                        PREC vec4 prod = vec4(v[i]) * xc;
                        tv[(g * 4u + i) * NV + vv] += prod;
                    }
                }
            }
        }
        for (uint g = 0u; g < G; g++) {
            float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS + CODE_WORDS, k);
            for (uint vv = 0u; vv < NV; vv++) {
                PREC vec4 s01 = tv[(g * 4u) * NV + vv] + tv[(g * 4u + 1u) * NV + vv];
                PREC vec4 s23 = tv[(g * 4u + 2u) * NV + vv] + tv[(g * 4u + 3u) * NV + vv];
                PREC vec4 blocksum = s01 + s23;
                PREC vec4 scaled = sc * blocksum;
                for (uint cmp = 0u; cmp < 4u; cmp++) {
                    uint n = 4u * vv + cmp;
                    if (n < R) acc[g * R + n] += scaled[cmp];
                }
            }
        }
#endif
    }
    for (uint e = 0u; e < GR; e++) sh[q * GR + e] = acc[e];
    barrier();
#if SHUFFLE == 1
    // Step 32 through shared memory, then 16 .. 1 by shuffles: lane li < s
    // adds lane li + s, exactly as the tree below.
    PREC float v[GR];
    for (uint e = 0u; e < GR; e++) v[e] = (q < 32u) ? sh[q * GR + e] + sh[(q + 32u) * GR + e] : 0.0;
    for (uint s = 16u; s > 0u; s >>= 1u) {
        for (uint e = 0u; e < GR; e++) {
            float o = subgroupShuffleDown(v[e], s);
            if (q < s) v[e] = v[e] + o;
        }
    }
    if (q != 0u) return;
    for (uint e = 0u; e < GR; e++) sh[e] = v[e];
#else
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (q < s) {
            for (uint e = 0u; e < GR; e++) sh[q * GR + e] += sh[(q + s) * GR + e];
        }
        barrier();
    }
    if (q != 0u) return;
#endif
    for (uint g = 0u; g < G; g++) {
        uint row = r0 + g;
        if (row >= nrows) break;
        for (uint n = 0u; n < R; n++) acc[n] = sh[g * R + n];
"#;

/// The decoder of one matrix of a dual product, with its own names.
pub(crate) fn named_decoder(format: WeightFormat, tag: &str) -> String {
    decoder(format)
        .replace("blk", &format!("blk{tag}"))
        .replace("DEC4", &format!("DEC4{tag}"))
        .replace("BLOCK_SCALE", &format!("BLOCK_SCALE{tag}"))
        .replace("SCALE_BYTE", &format!("SCALE_BYTE{tag}"))
        .replace("int_at", &format!("int_at{tag}"))
        .replace("BITS", &format!("BITS{tag}"))
        .replace("W.w[", &format!("W{tag}.w["))
        // `blk{tag}` holds `BITS{tag} * AHEAD` words.
        .replace(&format!("AHEAD{tag}"), "AHEAD")
}

/// The product loop of one matrix of a dual product: partial sums by slot,
/// exactly the loop of the product kernel.
pub(crate) fn dual_loop(tag: &str) -> String {
    format!(
        r#"
    for (uint n = 0u; n < R; n++) acc{tag}[n] = 0.0;
    if (live) {{
        uint cb = WB_{tag} + row * ROW_WORDS_{tag};
        uint sb = cb + CODE_WORDS_{tag};
        for (uint k0 = q; k0 < NBLK_{tag}; k0 += LPR * AHEAD) {{
            for (uint a = 0u; a < AHEAD; a++) {{
                uint k = k0 + a * LPR;
                if (k < NBLK_{tag}) {{
                    for (uint i = 0u; i < BITS{tag}; i++) blk{tag}[a * BITS{tag} + i] = W{tag}.w[cb + k * BITS{tag} + i];
                }}
            }}
            for (uint a = 0u; a < AHEAD; a++) {{
                uint k = k0 + a * LPR;
                if (k >= NBLK_{tag}) break;
                float sc = BLOCK_SCALE{tag}(sb, k);
                PREC vec4 t[R];
                for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {{
                    vec4 v = DEC4{tag}(a * BITS{tag}, j);
                    for (uint n = 0u; n < R; n++) {{
                        PREC vec4 prod = v * XV.x[xb{tag}[n] + k * 8u + j];
                        t[n] += prod;
                    }}
                }}
                for (uint n = 0u; n < R; n++) {{
                    PREC float s01 = t[n].x + t[n].y;
                    PREC float s23 = t[n].z + t[n].w;
                    PREC float blocksum = s01 + s23;
                    PREC float scaled = sc * blocksum;
                    acc{tag}[n] += scaled;
                }}
            }}
        }}
    }}
#if LPR > 1
    barrier();
    for (uint n = 0u; n < R; n++) sh[(so + q) * R + n] = acc{tag}[n];
    barrier();
    for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {{
        if (li < s) {{
            for (uint n = 0u; n < R; n++) sh[(so + li) * R + n] += sh[(so + li + s) * R + n];
        }}
        barrier();
    }}
    for (uint n = 0u; n < R; n++) acc{tag}[n] = sh[so * R + n];
#endif
"#
    )
}

fn dual_glsl(k: &DualKey, id: &str) -> Result<String> {
    k.a.0.check()?;
    k.b.0.check()?;
    k.plan.check()?;
    stage_ok(k.rows)?;
    for (_, cols) in [k.a, k.b] {
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(Error::Plan(format!(
                "columns {cols} must be a positive multiple of 32"
            )));
        }
    }
    if !(1..=8).contains(&k.streams) || k.d == 0 {
        return Err(Error::Plan("dual: streams in 1..=8, width positive".into()));
    }
    let mut s = header(k.plan.local_size, k.strict, id);
    def(&mut s, "R", k.rows);
    def(&mut s, "LPR", k.plan.lanes_per_row());
    def(&mut s, "GROUP_ROWS", k.plan.group_rows);
    def(&mut s, "GW", k.plan.grid_width);
    def(&mut s, "STAGGER", k.plan.stagger);
    def(&mut s, "AHEAD", k.plan.ahead);
    def(&mut s, "NSTREAMS", k.streams);
    def(&mut s, "DMODEL", k.d);
    def(&mut s, "STORE_UPDATE", u32::from(k.store_update));
    for (tag, (format, cols)) in [("A", k.a), ("B", k.b)] {
        def(&mut s, &format!("NBLK_{tag}"), cols / 32);
        def(&mut s, &format!("BITS{tag}"), format.bits());
        def(
            &mut s,
            &format!("CODE_WORDS_{tag}"),
            format.code_words(cols),
        );
        def(&mut s, &format!("ROW_WORDS_{tag}"), format.row_words(cols));
    }
    s.push_str(DUAL_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&named_decoder(k.a.0, "A"));
    s.push_str(&named_decoder(k.b.0, "B"));
    s.push_str(&mathfn::glsl());
    s.push_str(
        &DUAL_BODY
            .replace("__LOOP_A__", &dual_loop("A"))
            .replace("__LOOP_B__", &dual_loop("B")),
    );
    Ok(s)
}

const DUAL_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } WA;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint w[]; } WB;
#define PF(i) uintBitsToFloat(P.p[i])
"#;

/// Dual product. Unit = `GW * GROUP_ROWS` rows of both matrices. p1 rows,
/// p2 word offset of `A` in binding 1, p3 word offset of `B` in binding 5,
/// p4 input base of `A`, p5 its stride, p12 input base of `B`, p13 its
/// stride (binding 2), p6/p7 copy of `u`, p8 first row of the segment, p9
/// factor base, p10 stream base, p11 stream stride.
///
/// `u = acc_A + acc_B`, each product summed exactly as the product kernel
/// sums it; then the stream write of [`Epilogue::Write`].
const DUAL_BODY: &str = r#"
#if LPR > 1
shared float sh[LS * R];
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint row = (unit * GW + gl_WorkGroupID.x) * GROUP_ROWS + lane / LPR;
    uint m = max(LIVE, 1u);
    bool live = row < pc.p[1];
    uint xbA[R];
    uint xbB[R];
    for (uint n = 0u; n < R; n++) {
        xbA[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
        xbB[n] = (pc.p[12] + min(n, m - 1u) * pc.p[13]) >> 2u;
    }
    uint q = (lane + row * STAGGER) & (LPR - 1u);
#if LPR > 1
    uint so = (lane / LPR) * LPR;
    uint li = lane & (LPR - 1u);
#endif
    uint WB_A = pc.p[2];
    uint WB_B = pc.p[3];
    PREC float accA[R];
    PREC float accB[R];
__LOOP_A__
__LOOP_B__
#if LPR > 1
    if (li != 0u || !live) return;
#else
    if (!live) return;
#endif
    uint grow = pc.p[8] + row;
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            precise float u = accA[n] + accB[n];
            uint xs = pc.p[10] + n * pc.p[11] + grow;
            for (uint s = 0u; s < NSTREAMS; s++) {
                precise float kx = PF(pc.p[9] + s) * F.f[xs + s * DMODEL];
                precise float gu = PF(pc.p[9] + NSTREAMS + s) * u;
                precise float nx = kx + gu;
                F.f[xs + s * DMODEL] = nx;
            }
#if STORE_UPDATE == 1
            F.f[pc.p[6] + n * pc.p[7] + grow] = u;
#endif
        }
    }
}
"#;

/// Row gather. Unit = one destination row `k`; the table (binding 4, from
/// word p3) names its source row, or `0xFFFFFFFF` to keep what the host
/// wrote. p1 source base (binding 1, stride `d`), p2 destination base
/// (binding 3, stride `d`).
const ROW_GATHER_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float f[]; } SRC;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } DST;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint k = FIRST + gl_WorkGroupID.y;
    uint src = P.p[pc.p[3] + k];
    if (src == 0xFFFFFFFFu) return;
    for (uint i = lane; i < DMODEL; i += LS) DST.f[pc.p[2] + k * DMODEL + i] = SRC.f[pc.p[1] + src * DMODEL + i];
}
"#;

/// Commit copies. Unit = one entry of the table (binding 5, from word p1):
/// pending slot, word offset of the indexer key in binding 4, word offset
/// of the record in binding 3. Bindings 1 and 2 are the pending records and
/// indexer keys.
const KV_COMMIT_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint v[]; } PK;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint v[]; } PI;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { uint v[]; } KV;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { uint v[]; } IX;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint e = FIRST + gl_WorkGroupID.y;
    uint tb = pc.p[1] + e * 4u;
    uint slot = T.t[tb];
    uint iw = T.t[tb + 1u];
    uint kw = T.t[tb + 2u];
    for (uint i = lane; i < KVW; i += LS) KV.v[kw + i] = PK.v[slot * KVW + i];
    for (uint i = lane; i < DI; i += LS) IX.v[iw + i] = PI.v[slot * DI + i];
}
"#;

/// Two stream reads. Unit = one row. p1 stream base, p2 stream stride, then
/// per read: output base, output stride, parameter base (p3-p5 and p6-p8).
const READ_PAIR_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint xb = pc.p[1] + row * pc.p[2];
    for (uint o = 0u; o < 2u; o++) {
        uint ob = pc.p[3 + 3u * o] + row * pc.p[4 + 3u * o];
        uint pb = pc.p[5 + 3u * o];
        float fac[NSTREAMS];
        for (uint s = 0u; s < NSTREAMS; s++) fac[s] = PF(pb + s);
        precise float acc = 0.0;
        for (uint i = lane; i < DMODEL; i += LS) {
            precise float mixv = 0.0;
            for (uint s = 0u; s < NSTREAMS; s++) {
                precise float t = fac[s] * F.f[xb + s * DMODEL + i];
                mixv += t;
            }
            F.f[ob + i] = mixv;
            precise float sq = mixv * mixv;
            acc += sq;
        }
        barrier();
        sh[lane] = acc;
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) sh[lane] += sh[lane + s];
            barrier();
        }
        precise float mean = sh[0] * M_INV_D;
        precise float ms = mean + M_EPS;
        float scale = det_rsqrt(ms);
        for (uint i = lane; i < DMODEL; i += LS) {
            precise float v = F.f[ob + i] * scale;
            precise float out1 = v * PF(pb + NSTREAMS + i);
            F.f[ob + i] = out1;
        }
    }
}
"#;

/// Expert mix and latent norm. Unit = one row. Binding 1 the table buffer,
/// 2 the expert outputs, 3 the work buffer, 4 the parameters. p1 mix table
/// base, p2 expert output base, p3 sum base (stride `L`), p4 output base,
/// p5 output stride, p6 parameter base (factor 1, then `L` gains).
pub(crate) const MIX_NORM_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint t[]; } T;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float z[]; } Z;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint mb = pc.p[1] + row * (2u + 2u * TOPK);
    uint count = min(T.t[mb], TOPK);
    uint lb = pc.p[3] + row * LATENT;
    float fac = PF(pc.p[6]);
    precise float acc2 = 0.0;
    for (uint i = lane; i < LATENT; i += LS) {
        precise float acc = 0.0;
        for (uint k = 0u; k < count; k++) {
            precise float term = uintBitsToFloat(T.t[mb + 3u + 2u * k]) * Z.z[pc.p[2] + T.t[mb + 2u + 2u * k] * LATENT + i];
            acc += term;
        }
        // The read of one stream with factor 1, as the read kernel does it.
        precise float mixv = 0.0;
        precise float tt = fac * acc;
        mixv += tt;
        F.f[lb + i] = mixv;
        precise float sq = mixv * mixv;
        acc2 += sq;
    }
    sh[lane] = acc2;
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) sh[lane] += sh[lane + s];
        barrier();
    }
    precise float mean = sh[0] * M_INV_D;
    precise float ms = mean + M_EPS;
    float scale = det_rsqrt(ms);
    uint ob = pc.p[4] + row * pc.p[5];
    for (uint i = lane; i < LATENT; i += LS) {
        precise float v = F.f[lb + i] * scale;
        precise float o = v * PF(pc.p[6] + 1u + i);
        F.f[ob + i] = o;
    }
}
"#;

/// Embedding. Unit = one row of the pass; lane `l` takes the values `l, l +
/// 64, ...`. Binding 1 the table (bfloat16, two values per word, element 0
/// in the low half), 3 the work buffer, 4 the parameters.
///
/// p1 stream base, p2 stream stride per row (binding 3), p3 word offset of
/// the token ids in binding 4 (one per row), p4 word offset of the table in
/// binding 1, p5 words per table row.
const EMBED_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint tok = P.p[pc.p[3] + row];
    uint wb = pc.p[4] + tok * pc.p[5];
    uint xb = pc.p[1] + row * pc.p[2];
    for (uint i = lane; i < DMODEL; i += LS) {
        uint w = W.w[wb + (i >> 1u)];
        float v = uintBitsToFloat(((w >> ((i & 1u) * 16u)) & 0xFFFFu) << 16u);
        for (uint s = 0u; s < NSTREAMS; s++) F.f[xb + s * DMODEL + i] = v;
    }
}
"#;

/// The vectors of pictures, one row of the model's width per place.
pub(crate) const PICTURES: &str =
    "layout(std430, set = 0, binding = 5) readonly buffer B5 { float v[]; } PIC;\n";

/// [`EMBED_BODY`] with places in pictures.
fn embed_with_pictures() -> String {
    let table = "    uint wb = pc.p[4] + tok * pc.p[5];\n";
    let row = "    bool pic = tok >= 0x80000000u;\n    \
        uint pb = (tok & 0x7fffffffu) * DMODEL;\n    \
        uint wb = pc.p[4] + (pic ? 0u : tok) * pc.p[5];\n";
    let value = "& 0xFFFFu) << 16u);\n";
    let either = "& 0xFFFFu) << 16u);\n        if (pic) v = PIC.v[pb + i];\n";
    EMBED_BODY
        .replacen(table, row, 1)
        .replacen(value, either, 1)
}

/// Router. One workgroup for the whole pass (unit count 1).
///
/// Binding 1 the work buffer (logits), 2 the table buffer, 3 the parameters.
/// p1 logit base, p2 logit stride per row, p3 word offset of the router
/// biases in binding 3, p4 word offset of the region in binding 2
/// ([`RouterTables`]), p5 word offset of the record of expert 0 in its arena
/// buffer, p6 words per expert record, p7 routed scale (`f32` bits), p8 and
/// p9 the workgroups along x of the up- and down-projection, p10 the word
/// in binding 3 holding the row count (0: the live rows of the pass).
///
/// Per live row: `p = sigmoid(logit)`, `key = p + bias` (stored), then
/// `TOPK` rounds, each a reduction of the best untaken key over the lanes
/// (NaN counts as `+inf`, `-0` as `+0`, the lower index wins a tie);
/// `total = ((0 + p_0) + p_1) + ...` in selection order,
/// `w_i = (scale * p_i) * recip(total)`. Then lane 0 sorts the (expert, row) pairs and writes the
/// items (experts ascending, rows ascending, consecutive slots), the slots of
/// the mix table and the dispatch counts.
const ROUTER_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float f[]; } F;
layout(std430, set = 0, binding = 2) buffer B2 { uint t[]; } T;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define NONE 0xFFFFFFFFu

shared float sp[NE];
shared uint taken[(NE + 31u) >> 5u];
shared float bk[LS];
shared uint bi[LS];
shared uint sel[RMAX * TOPK];
shared uint ord[RMAX * TOPK];

void main() {
    uint lane = gl_LocalInvocationID.x;
    // Rows: the live rows of the pass, or a count the owner wrote (p10 is
    // its word offset in binding 3; 0 means the live rows).
    uint m = min(pc.p[10] == 0u ? LIVE : P.p[pc.p[10]], RMAX);
    uint tb = pc.p[4];
    for (uint n = 0u; n < m; n++) {
        uint lb = pc.p[1] + n * pc.p[2];
        for (uint e = lane; e < NE; e += LS) {
            float pv = det_sigmoid(F.f[lb + e]);
            precise float k = pv + PF(pc.p[3] + e);
            sp[e] = pv;
            T.t[tb + T_KEYS + n * NE + e] = floatBitsToUint(k);
        }
        for (uint w = lane; w < ((NE + 31u) >> 5u); w += LS) taken[w] = 0u;
        barrier();
        for (uint i = 0u; i < TOPK; i++) {
            float best = 0.0;
            uint bidx = NONE;
            for (uint e = lane; e < NE; e += LS) {
                if ((taken[e >> 5u] & (1u << (e & 31u))) != 0u) continue;
                float k = uintBitsToFloat(T.t[tb + T_KEYS + n * NE + e]);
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
                sel[n * TOPK + i] = e;
                taken[e >> 5u] |= 1u << (e & 31u);
                T.t[tb + T_CHOSEN + n * TOPK + i] = e;
            }
            barrier();
        }
        if (lane == 0u) {
            precise float total = 0.0;
            for (uint i = 0u; i < TOPK; i++) total += sp[sel[n * TOPK + i]];
            float inv = det_recip(total);
            uint mb = tb + T_MIX + n * MIXW;
            T.t[mb] = TOPK;
            T.t[mb + 1u] = 0u;
            for (uint i = 0u; i < TOPK; i++) {
                precise float sw = uintBitsToFloat(pc.p[7]) * sp[sel[n * TOPK + i]];
                precise float w = sw * inv;
                T.t[mb + 3u + 2u * i] = floatBitsToUint(w);
            }
        }
        barrier();
    }
    if (lane != 0u) return;
    // (expert, row) pairs in ascending order; a row chooses an expert once.
    uint cnt = 0u;
    for (uint n = 0u; n < m; n++) {
        for (uint i = 0u; i < TOPK; i++) {
            uint key = (sel[n * TOPK + i] << 3u) | n;
            uint j = cnt;
            while (j > 0u && ord[j - 1u] > key) { ord[j] = ord[j - 1u]; j--; }
            ord[j] = key;
            cnt++;
        }
    }
    uint items = 0u;
    uint prev = NONE;
    uint ib = 0u;
    for (uint k = 0u; k < cnt; k++) {
        uint e = ord[k] >> 3u;
        uint n = ord[k] & 7u;
        if (e != prev) {
            ib = tb + T_ITEMS + items * ITEM_WORDS;
            T.t[ib] = pc.p[5] + e * pc.p[6];
            T.t[ib + 1u] = 0u;
            T.t[ib + 2u] = k;
            T.t[ib + 3u] = 0u;
            items++;
            prev = e;
        }
        uint c = T.t[ib + 1u];
        for (uint j = c; j < RMAX; j++) T.t[ib + 4u + j] = n;
        T.t[ib + 1u] = c + 1u;
        for (uint i = 0u; i < TOPK; i++) {
            if (sel[n * TOPK + i] == e) T.t[tb + T_MIX + n * MIXW + 2u + 2u * i] = k;
        }
    }
    T.t[tb + 0u] = pc.p[8];
    T.t[tb + 1u] = items;
    T.t[tb + 2u] = 1u;
    T.t[tb + 4u] = pc.p[9];
    T.t[tb + 5u] = items;
    T.t[tb + 6u] = 1u;
}
"#;

/// Stream read. Unit = one row of the pass, one workgroup per row.
///
/// p1 stream base, p2 stream stride per row (`S * d` or more), p3 output
/// base, p4 output stride per row (all words of binding 3), p5 parameter
/// base in binding 4: `S` read factors, then `d` gains.
///
/// Order of operations: `mix_i = ((0 + f_0 x_0i) + f_1 x_1i) + ...`; lane `l`
/// sums `mix_i^2` over `i = l, l + LS, ...`; the lanes are reduced as a
/// tree; `scale = rsqrt(total * (1/d) + eps)`; `out_i = (mix_i * scale) * g_i`.
const READ_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint xb = pc.p[1] + row * pc.p[2];
    uint ob = pc.p[3] + row * pc.p[4];
    float fac[NSTREAMS];
    for (uint s = 0u; s < NSTREAMS; s++) fac[s] = PF(pc.p[5] + s);
    precise float acc = 0.0;
    for (uint i = lane; i < DMODEL; i += LS) {
        precise float mixv = 0.0;
        for (uint s = 0u; s < NSTREAMS; s++) {
            precise float t = fac[s] * F.f[xb + s * DMODEL + i];
            mixv += t;
        }
        F.f[ob + i] = mixv;
        precise float sq = mixv * mixv;
        acc += sq;
    }
    sh[lane] = acc;
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) sh[lane] += sh[lane + s];
        barrier();
    }
    precise float mean = sh[0] * M_INV_D;
    precise float ms = mean + M_EPS;
    float scale = det_rsqrt(ms);
    for (uint i = lane; i < DMODEL; i += LS) {
        precise float v = F.f[ob + i] * scale;
        precise float o = v * PF(pc.p[5] + NSTREAMS + i);
        F.f[ob + i] = o;
    }
}
"#;

const PROD_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) buffer B5 { float s[]; } S;
#define PF(i) uintBitsToFloat(P.p[i])
"#;

/// Product with epilogue. The product part is the row product of
/// `kernelgen` for a matrix source, operation for operation.
///
/// Unit = `GW` workgroups = `GW * GROUP_ROWS` matrix rows. p1 rows in this
/// segment, p2 weight base, p4 input base, p5 input stride per row, p6
/// output base, p7 output stride per row, p8 first matrix row of the
/// segment (all in words; inputs in binding 2/3, outputs in binding 3).
///
/// Epilogue parameters:
/// * convolution: p9 taps base in binding 4 (`K` per channel, oldest tap
///   first), p10 row table base in binding 4, p11 word offset of the window
///   inside a state slot (`K - 1` values per channel, oldest first);
/// * write: p9 factor base in binding 4 (`S` keep factors, `S` write gains),
///   p10 stream base, p11 stream stride per row; p6/p7 the copy of the
///   product if it is stored;
/// * write with addend: as write, with `u = product + addend`, the addend at
///   p12 plus p13 per row (binding 3), and `u` stored at p6/p7.
const PROD_BODY: &str = r#"
#if LPR > 1
shared float sh[LS * R];
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint xb[R];
    uint row = (unit * GW + gl_WorkGroupID.x) * GROUP_ROWS + lane / LPR;
    uint wbase = pc.p[2];
    uint m = max(LIVE, 1u);
    bool live = row < pc.p[1];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
    // Canonical slot of this lane within its matrix row; partial sums are
    // kept by slot, so the stagger does not move the summation.
    uint q = (lane + row * STAGGER) & (LPR - 1u);
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    if (live) {
        uint cb = wbase + row * ROW_WORDS;
        uint sb = cb + CODE_WORDS;
        for (uint k0 = q; k0 < NBLK; k0 += LPR * AHEAD) {
            for (uint a = 0u; a < AHEAD; a++) {
                uint k = k0 + a * LPR;
                if (k < NBLK) {
                    for (uint i = 0u; i < BITS; i++) blk[a * BITS + i] = W.w[cb + k * BITS + i];
                }
            }
            for (uint a = 0u; a < AHEAD; a++) {
                uint k = k0 + a * LPR;
                if (k >= NBLK) break;
                float sc = BLOCK_SCALE(sb, k);
                PREC vec4 t[R];
                for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {
                    vec4 v = DEC4(a * BITS, j);
                    for (uint n = 0u; n < R; n++) {
                        PREC vec4 prod = v * XV.x[xb[n] + k * 8u + j];
                        t[n] += prod;
                    }
                }
                for (uint n = 0u; n < R; n++) {
                    PREC float s01 = t[n].x + t[n].y;
                    PREC float s23 = t[n].z + t[n].w;
                    PREC float blocksum = s01 + s23;
                    PREC float scaled = sc * blocksum;
                    acc[n] += scaled;
                }
            }
        }
    }
#if LPR > 1
    uint so = (lane / LPR) * LPR;
    for (uint n = 0u; n < R; n++) sh[(so + q) * R + n] = acc[n];
    barrier();
    uint li = lane & (LPR - 1u);
    for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
        if (li < s) {
            for (uint n = 0u; n < R; n++) sh[(so + li) * R + n] += sh[(so + li + s) * R + n];
        }
        barrier();
    }
    if (li != 0u || !live) return;
    for (uint n = 0u; n < R; n++) acc[n] = sh[so * R + n];
#else
    if (!live) return;
#endif
"#;

/// The epilogue of a product kernel: `acc[n]` of matrix row `row` (of the
/// segment) for the rows `n < m` of the pass.
pub(crate) const PROD_EPILOGUE: &str = r#"
    uint grow = pc.p[8] + row;
#if EPI == 1
    if (grow < CONV_CH) {
        uint tb = pc.p[9] + grow * KTAPS;
        uint wo = pc.p[11] + grow * (KTAPS - 1u);
        for (uint n = 0u; n < R; n++) {
            if (n < m) {
                // The rows of a pass are in dependency order and the slot a
                // row reads is the one its parent wrote earlier in this loop.
                uint rb = pc.p[10] + n * RT_WORDS;
                uint sbase = P.p[rb + 1u] + wo;
                uint dbase = P.p[rb + 2u] + wo;
                float hist[KTAPS - 1];
                for (uint j = 0u; j + 1u < KTAPS; j++) hist[j] = S.s[sbase + j];
                precise float sum = 0.0;
                for (uint j = 0u; j + 1u < KTAPS; j++) {
                    precise float t = PF(tb + j) * hist[j];
                    sum += t;
                }
                precise float tl = PF(tb + KTAPS - 1u) * acc[n];
                sum += tl;
                F.f[pc.p[6] + n * pc.p[7] + grow] = det_silu(sum);
                for (uint j = 0u; j + 2u < KTAPS; j++) S.s[dbase + j] = hist[j + 1u];
                S.s[dbase + KTAPS - 2u] = acc[n];
            }
        }
    } else {
        for (uint n = 0u; n < R; n++) {
            if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
        }
    }
#elif EPI == 2
    for (uint n = 0u; n < R; n++) {
        if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = det_act(acc[n]);
    }
#elif EPI == 3
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint xs = pc.p[10] + n * pc.p[11] + grow;
            for (uint s = 0u; s < NSTREAMS; s++) {
                precise float kx = PF(pc.p[9] + s) * F.f[xs + s * DMODEL];
                precise float gu = PF(pc.p[9] + NSTREAMS + s) * acc[n];
                precise float nx = kx + gu;
                F.f[xs + s * DMODEL] = nx;
            }
#if STORE_UPDATE == 1
            F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
#endif
        }
    }
#elif EPI == 4
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            precise float u = acc[n] + F.f[pc.p[12] + n * pc.p[13] + grow];
            uint xs = pc.p[10] + n * pc.p[11] + grow;
            for (uint s = 0u; s < NSTREAMS; s++) {
                precise float kx = PF(pc.p[9] + s) * F.f[xs + s * DMODEL];
                precise float gu = PF(pc.p[9] + NSTREAMS + s) * u;
                precise float nx = kx + gu;
                F.f[xs + s * DMODEL] = nx;
            }
#if STORE_UPDATE == 1
            F.f[pc.p[6] + n * pc.p[7] + grow] = u;
#endif
        }
    }
#else
    for (uint n = 0u; n < R; n++) {
        if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
    }
#endif
"#;

/// GDP state update. Unit = one head; lane `r` owns row `r` of the head's
/// state matrix (`Dk` values), for every row of the pass in turn.
///
/// p1 base of the projection outputs, p2 their stride per row (binding 2/3,
/// multiples of 4 words: `q | k | v | gate | decay | beta`), p3 parameter
/// base in binding 4 (`H` values `-exp(A_log)`, `H` values `dt_bias`,
/// `H * Dv` output gains), p4 row table base in binding 4, p5 word offset of
/// the state matrices inside a slot (multiple of 4), p6 output base, p7
/// output stride per row.
///
/// Order of operations per row of the pass and head:
/// 1. sums of squares of the `J` keys and of the query: lane `l` adds the
///    elements `l, l + LS, ...`, the lanes are reduced as a tree;
///    `nk_j = rsqrt(sum + 1e-6)`, `nq = rsqrt(sum + 1e-6) * (1/sqrt(Dk))`;
/// 2. `gamma = exp(-exp(A_log) * softplus(decay + dt_bias))`,
///    `beta_j = sigmoid(b_j)`;
/// 3. per state row, `J + 1` sweeps over its `Dk / 4` vectors: sweep `p`
///    rebuilds `z_p = gamma * Z + sum_{j<p} c_j * (k_j * nk_j)` (terms added
///    in ascending `j`) and accumulates `z_p * (k_p * nk_p)` (sweep `J`:
///    stores `z_J` and accumulates `z_J * (q * nq)`) in a `vec4`, reduced
///    as `(x + y) + (z + w)`; `c_p = beta_p * (v_p - dot_p)`;
/// 4. `y = dot_J * silu(gate)`; sum of `y^2` over the head as a tree over
///    the lanes; `out = (y * rsqrt(sum * (1/Dv) + eps)) * gain`.
///
/// Scalars are widened with `vec4(s)` before they multiply a vector: a
/// vector-times-scalar operation is not covered by `precise` on every
/// translation path (on MoltenVK the results then differed from the scalar
/// twin by a few units in the last place).
const GDP_STATE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { vec4 z[]; } SV;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sa[LS * (NJ + 1)];
shared float sc[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = FIRST + gl_WorkGroupID.y;
    uint m = max(LIVE, 1u);
    for (uint n = 0u; n < R; n++) {
        bool on = n < m && lane < DV;
        uint yb = pc.p[1] + min(n, m - 1u) * pc.p[2];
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
        float nk[NJ];
        for (uint j = 0u; j < NJ; j++) {
            precise float t = sa[j * LS] + M_KEY_EPS;
            nk[j] = det_rsqrt(t);
        }
        precise float tq = sa[NJ * LS] + M_KEY_EPS;
        precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
        float gated = 0.0;
        if (on) {
            uint rb = pc.p[4] + n * RT_WORDS;
            uint zo = pc.p[5] + (h * DV + lane) * DK;
            uint zs = (P.p[rb + 1u] + zo) >> 2u;
            uint zd = (P.p[rb + 2u] + zo) >> 2u;
            precise float da = F.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
            precise float ga = PF(pc.p[3] + h) * det_softplus(da);
            float gamma = det_exp(ga);
            float coef[NJ];
            for (uint p = 0u; p <= NJ; p++) {
                precise vec4 a4 = vec4(0.0);
                for (uint c = 0u; c < DK / 4u; c++) {
                    precise vec4 zv = vec4(gamma) * SV.z[zs + c];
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
                        SV.z[zd + c] = zv;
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
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn prod(epilogue: Epilogue, rows: u32) -> TrunkKey {
        TrunkKey::Prod(ProdKey {
            format: WeightFormat::BF16,
            cols: 3072,
            rows,
            plan: RowPlan::WIDE,
            strict: true,
            epilogue,
            variant: DenseVariant::Std,
        })
    }

    fn all_keys() -> Vec<TrunkKey> {
        let mut keys = vec![
            TrunkKey::Read {
                d: 3072,
                streams: 3,
                eps_bits: 1e-5f32.to_bits(),
            },
            TrunkKey::MathProbe,
            TrunkKey::Embed {
                d: 3072,
                streams: 3,
                pictures: false,
            },
            TrunkKey::Embed {
                d: 3072,
                streams: 3,
                pictures: true,
            },
            TrunkKey::Router(RouterKey {
                experts: 512,
                top_k: 10,
                down_z: 0,
            }),
            TrunkKey::Router(RouterKey {
                experts: 512,
                top_k: 10,
                down_z: 32,
            }),
            TrunkKey::ReadPair {
                d: 3072,
                streams: 3,
                eps_bits: 1e-5f32.to_bits(),
            },
            TrunkKey::KvCommit { kvw: 512, di: 128 },
            TrunkKey::RowGather { d: 3072 },
            TrunkKey::MixNorm {
                latent: 768,
                top_k: 10,
                eps_bits: 1e-5f32.to_bits(),
            },
            TrunkKey::Dual(DualKey {
                a: (WeightFormat::BF16, 768),
                b: (WeightFormat::FP8, 4096),
                rows: 4,
                plan: RowPlan::WIDE,
                strict: true,
                streams: 3,
                d: 3072,
                store_update: true,
            }),
            TrunkKey::Dual(DualKey {
                a: (WeightFormat::int(5), 768),
                b: (WeightFormat::int(6), 4096),
                rows: 1,
                plan: RowPlan::WIDE,
                strict: true,
                streams: 3,
                d: 3072,
                store_update: false,
            }),
        ];
        for rows in [1, 2, 4, 8] {
            for e in [
                Epilogue::Store,
                Epilogue::GdpConv {
                    channels: 16896,
                    taps: 4,
                },
                Epilogue::Act {
                    clamp_bits: 16f32.to_bits(),
                },
                Epilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: false,
                },
                Epilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: true,
                },
                Epilogue::WriteAdd {
                    streams: 3,
                    d: 3072,
                    store_update: true,
                },
            ] {
                keys.push(prod(e, rows));
                for (_, v) in DenseVariant::catalogue() {
                    if v == DenseVariant::Std {
                        continue;
                    }
                    let mut k = ProdKey {
                        format: WeightFormat::FP8,
                        cols: 3072,
                        rows,
                        plan: RowPlan::WIDE,
                        strict: true,
                        epilogue: e,
                        variant: v,
                    };
                    if !matches!(v, DenseVariant::Tile { bfe: true, .. }) {
                        keys.push(TrunkKey::Prod(k));
                    }
                    if !matches!(v, DenseVariant::Tile { word: true, .. }) {
                        k.format = WeightFormat::int(5);
                        keys.push(TrunkKey::Prod(k));
                        if let Ok(w) = crate::kernel_choice::dense_variant(&format!(
                            "{}@w32",
                            DenseVariant::catalogue()
                                .into_iter()
                                .find(|(_, x)| *x == v)
                                .map_or("", |(n, _)| n)
                        )) {
                            k.variant = w;
                            keys.push(TrunkKey::Prod(k));
                        }
                    }
                }
            }
            keys.push(TrunkKey::GdpState(GdpStateKey {
                heads: 24,
                key_dim: 128,
                value_dim: 64,
                steps: 3,
                eps_bits: 1e-5f32.to_bits(),
                rows,
            }));
        }
        keys
    }

    #[test]
    fn the_embedding_reads_pictures_where_it_should() {
        let s = embed_with_pictures();
        assert!(s.contains("(pic ? 0u : tok) * pc.p[5]") && s.contains("if (pic) v = PIC.v"));
    }

    #[test]
    fn every_product_declares_what_its_source_needs() {
        for k in all_keys() {
            let found = crate::requires::scan_glsl(&k.glsl().unwrap());
            let declared = match &k {
                TrunkKey::Prod(p) => p.variant.requires(),
                _ => crate::requires::Requires::NONE,
            };
            // Basic subgroup built-ins are core in every Vulkan 1.1 device.
            let found = crate::requires::Requires {
                subgroup_ops: found.subgroup_ops & !crate::requires::ops::BASIC,
                ..found
            };
            assert!(
                found.within(declared),
                "{}: the source needs {found:?}, the variant declares {declared:?}",
                k.id()
            );
        }
    }

    #[test]
    fn keys_are_unique_and_generate() {
        let mut ids = std::collections::HashMap::new();
        for k in all_keys() {
            let src = k.glsl().unwrap();
            // Two names of the same tile (`tile` at the stage where it has
            // four rows and `tile4`) are one kernel.
            if let Some(prev) = ids.insert(k.id(), src.clone()) {
                assert_eq!(prev, src, "duplicate key {}", k.id());
                assert!(matches!(k, TrunkKey::Prod(p) if p.variant != DenseVariant::Std));
            }
            assert!(src.starts_with("#version 450"));
            assert!(src.contains(&k.id()));
        }
    }

    #[test]
    fn no_kernel_uses_a_driver_function() {
        // Division and the built-in elementary functions differ per driver.
        for k in all_keys() {
            if k == TrunkKey::MathProbe {
                continue;
            }
            let src = k.glsl().unwrap();
            for line in src.lines() {
                let code = line.split("//").next().unwrap_or("");
                for banned in [
                    " / ",
                    "sqrt(",
                    "exp(",
                    "tanh(",
                    "log(",
                    "pow(",
                    "inversesqrt(",
                ] {
                    let hit = code.match_indices(banned).any(|(at, _)| {
                        // `det_exp(` and friends are ours; `DK / 4u` is integer.
                        let own = code[..at].ends_with("det_")
                            || code[..at].ends_with("det_r")
                            || banned == " / "
                                && (code[at..].starts_with(" / 4u")
                                    || code[at..].starts_with(" / LPR"));
                        !own
                    });
                    assert!(!hit, "{}: `{banned}` in `{line}`", k.id());
                }
            }
        }
    }

    #[test]
    fn sources_translate_when_a_compiler_is_present() {
        let mut compiler = crate::compile::Compiler::new(None);
        if !compiler.glslc_available() {
            eprintln!("SKIP sources_translate_when_a_compiler_is_present: no `glslc`");
            return;
        }
        for k in all_keys() {
            let src = k.glsl().unwrap();
            if let Err(e) = compiler.spirv(&src) {
                panic!("{}: {e}", k.id());
            }
        }
    }

    #[test]
    fn bad_parameters_are_refused() {
        assert!(
            prod(
                Epilogue::GdpConv {
                    channels: 8,
                    taps: 1
                },
                1
            )
            .glsl()
            .is_err()
        );
        assert!(prod(Epilogue::Store, 5).glsl().is_err());
        assert!(
            TrunkKey::Read {
                d: 30,
                streams: 3,
                eps_bits: 0
            }
            .glsl()
            .is_err()
        );
        assert!(
            TrunkKey::GdpState(GdpStateKey {
                heads: 2,
                key_dim: 126,
                value_dim: 64,
                steps: 3,
                eps_bits: 0,
                rows: 1
            })
            .glsl()
            .is_err()
        );
    }
}
