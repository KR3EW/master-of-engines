//! Attention of a prefill chunk: keys, values and indexer keys of all rows
//! of the chunk go into a contiguous copy of the context (the *mirror*),
//! every row attends over its predecessors (in the chunk and before it),
//! with the indexer choosing the best positions once the context exceeds
//! the selection size; finally the chunk's rows move into the page store
//! with copy commands.
//!
//! Untiled over the context in this first stage: every query reads its own
//! keys (the indexer scores every earlier position, the attention reads its
//! selected records). The operations per row are those of the write path's
//! kernels in the same order: LayerNorms with 64 lanes and a pairwise tree,
//! dot products with four interleaved partial sums, chunks of 64 selected
//! records in ascending position, chunks combined in order; the selection is
//! the exact best `k` (lower position first among equal scores, `-0` as
//! `+0`), whatever algorithm finds it.
//!
//! Bindings: 1 work buffer (`float`), 2 attention work (`float`, `uint`,
//! `vec4` views), 3 mirror (`float`, `vec4`), 4 parameters (`uint`), 5
//! scores (`float`).
//!
//! Push constants: p1 read base, p2 read stride (binding 1); p3 base of the
//! `[q; k; v]` projections, p4 indexer queries, p7 head weights, p10
//! selections, p11 chunk partials, p12 mixed output, p13 `[indexer.wk;
//! weights_proj]` projections, p14 normed input of the indexer query (all
//! binding 2); p5 position of the chunk's first row; p6 word offset of the
//! key/value records in the mirror (indexer keys start at 0); p8 norm
//! parameters (binding 4: `q_input_norm` gain and bias, `k_norm` gain and
//! bias); p9 first row of the query batch; p15 unit offset.

use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::kvstore::StorePrecision;
use crate::mathfn;
use crate::store_format::{read_glsl, record_words, rounds_queries, write_glsl};
use moe_twin::attn::AttnShape;
use std::fmt::Write as _;

/// Lanes of the attention kernels whose reductions are part of the order
/// of operations (LayerNorms, chunks of selected records).
pub const LS_ATTN: u32 = 64;
/// Lanes of the selection kernel (free).
pub const LS_SELECT: u32 = 256;
/// Lanes (positions) per workgroup of the tiled indexer scores.
pub const LS_SCORE_TILED: u32 = 128;

/// The prefill attention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PfAttnKernel {
    /// LayerNorm of the input for the indexer query.
    Prep,
    /// Indexer key (LayerNorm), key and value into the mirror, head weights.
    Post,
    /// Indexer scores of every earlier position (rows that select).
    Score,
    /// The same scores, a tile of this many query rows per workgroup: every
    /// key is read once per tile instead of once per row (same operations
    /// per score, so the same bits).
    ScoreTiled(u32),
    /// Exact best `k` positions in ascending order.
    Select,
    /// Logits, weights and weighted sums per chunk of 64 selected records.
    Chunk,
    /// Combination of the chunks.
    Sum,
    /// [`PfAttnKernel::Select`] with the compaction by subgroup scans (the
    /// same positions in the same order).
    SelectScan,
    /// [`PfAttnKernel::Chunk`] with each key read once per lane (the same
    /// bits).
    ChunkKloop,
    /// [`PfAttnKernel::ChunkKloop`] with its work groups started per tile
    /// of this many consecutive rows, block by block (the same bits).
    ChunkKloopTiled(u32),
    /// Rounds the rows [`PfAttnKernel::Post`] wrote, in place, to what a store of this format
    /// gives back.
    Round(StorePrecision),
    /// Records of a packed store to rows of the mirror. Unit = one token; p1 word of the first
    /// record in binding 1, p5 its row, p2 whether they are key/value records.
    Load(StorePrecision),
    /// Rows of the mirror to records, as [`PfAttnKernel::Load`].
    Save(StorePrecision),
}

/// A kernel with its shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PfAttnKey {
    /// Which kernel.
    pub kernel: PfAttnKernel,
    /// Layer shape.
    pub shape: AttnShape,
    /// Context capacity (stride of the score rows).
    pub context: u32,
    /// `precise`.
    pub strict: bool,
}

fn fbits(name: &str, v: f32) -> String {
    format!("#define {name} uintBitsToFloat(0x{:08x}u)\n", v.to_bits())
}

impl PfAttnKey {
    /// Words of one chunk partial: `A * Da` sums, then `A` peaks and `A` sums.
    pub fn part_words(&self) -> u32 {
        let s = &self.shape;
        (s.heads * s.head_dim + 2 * s.heads).next_multiple_of(4)
    }

    /// Chunks of the selection.
    pub fn chunks(&self) -> u32 {
        self.shape.topk / LS_ATTN
    }

    /// Words per row of the `[indexer.wk; weights_proj]` projections.
    pub fn ikw_stride(&self) -> u32 {
        (self.shape.idx_dim + self.shape.idx_heads).next_multiple_of(4)
    }

    /// Words per row of the `[q; k; v]` projections.
    pub fn qkv_stride(&self) -> u32 {
        (self.shape.heads + 2) * self.shape.head_dim
    }

    /// Cache key.
    pub fn id(&self) -> String {
        let s = &self.shape;
        let name = match self.kernel {
            PfAttnKernel::Prep => "prep",
            PfAttnKernel::Post => "post",
            PfAttnKernel::Score => "score",
            PfAttnKernel::ScoreTiled(_) => "score-tiled",
            PfAttnKernel::Select => "select",
            PfAttnKernel::Chunk => "chunk",
            PfAttnKernel::Sum => "sum",
            PfAttnKernel::SelectScan => "select-scan",
            PfAttnKernel::ChunkKloop => "chunk-kloop",
            PfAttnKernel::ChunkKloopTiled(_) => "chunk-kloop-t",
            PfAttnKernel::Round(_) => "round",
            PfAttnKernel::Load(_) => "load",
            PfAttnKernel::Save(_) => "save",
        };
        let name = match self.kernel {
            PfAttnKernel::ScoreTiled(q) | PfAttnKernel::ChunkKloopTiled(q) => format!("{name}{q}"),
            PfAttnKernel::Round(p) | PfAttnKernel::Load(p) | PfAttnKernel::Save(p) => {
                format!("{name}-{p:?}")
            }
            _ => name.to_string(),
        };
        format!(
            "pf-attn-{name}/d{}-a{}x{}-i{}x{}-k{}-e{:08x}-l{}/{}",
            s.dim,
            s.heads,
            s.head_dim,
            s.idx_heads,
            s.idx_dim,
            s.topk,
            s.idx_eps.to_bits(),
            self.context,
            if self.strict { "strict" } else { "fast" }
        )
    }

    /// Lanes per workgroup.
    pub fn local_size(&self) -> u32 {
        match self.kernel {
            PfAttnKernel::Select | PfAttnKernel::SelectScan => LS_SELECT,
            PfAttnKernel::ScoreTiled(_) => LS_SCORE_TILED,
            _ => LS_ATTN,
        }
    }

    /// GLSL source.
    pub fn glsl(&self) -> Result<String> {
        // The variants of round 4: the text of their base kernel, changed.
        let variant: Option<(PfAttnKernel, TextChange)> = match self.kernel {
            PfAttnKernel::SelectScan => Some((PfAttnKernel::Select, k4::select_scan)),
            PfAttnKernel::ChunkKloop => Some((PfAttnKernel::Chunk, k4::chunk_kloop)),
            PfAttnKernel::ChunkKloopTiled(t) => {
                let base_key = PfAttnKey {
                    kernel: PfAttnKernel::ChunkKloop,
                    ..*self
                };
                let base = base_key.glsl()?;
                return Ok(k4::chunk_tiled(&base, t.max(1))?.replacen(
                    &base_key.id(),
                    &self.id(),
                    1,
                ));
            }
            _ => None,
        };
        if let Some((base_kernel, change)) = variant {
            let base_key = PfAttnKey {
                kernel: base_kernel,
                ..*self
            };
            let base = base_key.glsl()?;
            return Ok(change(&base)?.replacen(&base_key.id(), &self.id(), 1));
        }
        let s = &self.shape;
        let ok = s.dim.is_multiple_of(32)
            && (1..=16).contains(&s.heads)
            && s.head_dim.is_multiple_of(4 * LS_ATTN)
            && (4..=8).contains(&s.idx_heads)
            && s.idx_heads.is_multiple_of(4)
            && s.idx_dim.is_multiple_of(32)
            && s.topk.is_multiple_of(LS_ATTN)
            && s.topk > 0
            && self.context > 0;
        if !ok {
            return Err(Error::Plan(format!(
                "prefill attention shape not supported: {s:?}"
            )));
        }
        let mut o = header(self.local_size(), self.strict, &self.id());
        for (name, v) in [
            ("D", s.dim),
            ("AH", s.heads),
            ("DA", s.head_dim),
            ("IH", s.idx_heads),
            ("DI", s.idx_dim),
            ("TOPK", s.topk),
            ("KVW", 2 * s.head_dim),
            ("NB", self.chunks()),
            ("PS", self.part_words()),
            ("IKWS", self.ikw_stride()),
            ("QKVS", self.qkv_stride()),
            ("LCAP", self.context),
        ] {
            def(&mut o, name, v);
        }
        o.push_str(&fbits("INV_ROOT", s.inv_root()));
        o.push_str(&fbits("OMEGA_SCALE", s.omega_scale()));
        o.push_str(&fbits("LN_EPS", s.idx_eps));
        o.push_str(&fbits("INV_D", 1.0 / s.dim as f32));
        o.push_str(&fbits("INV_DI", 1.0 / s.idx_dim as f32));
        o.push_str("#define NEG_BIG (-3.0e38)\n");
        o.push_str(BUFFERS);
        match self.kernel {
            PfAttnKernel::Prep => {
                o.push_str(&mathfn::glsl());
                o.push_str(LN_SHARED);
                o.push_str(&PREP.replace("__LN__", LN_BODY));
            }
            PfAttnKernel::Post => {
                o.push_str(&mathfn::glsl());
                o.push_str(LN_SHARED);
                o.push_str(&POST.replace("__LN__", LN_BODY));
            }
            PfAttnKernel::Round(p) | PfAttnKernel::Load(p) | PfAttnKernel::Save(p) => {
                def(&mut o, "KREC", record_words(p, 2 * s.head_dim));
                def(&mut o, "IREC", record_words(p, s.idx_dim));
                if p == StorePrecision::Fp8 {
                    o.push_str(crate::attn::KV8_FUNCS);
                }
                o.push_str(read_glsl(p));
                o.push_str(write_glsl(p));
                o.push_str(match self.kernel {
                    PfAttnKernel::Round(p) if rounds_queries(p) => ROUND_WITH_QUERIES,
                    PfAttnKernel::Round(_) => ROUND,
                    PfAttnKernel::Load(_) => LOAD,
                    _ => SAVE,
                });
            }
            PfAttnKernel::Score => o.push_str(SCORE),
            PfAttnKernel::ScoreTiled(q) => {
                if !(1..=32).contains(&q) || q * s.idx_heads * (s.idx_dim + 1) * 4 > 64 * 1024 {
                    return Err(Error::Plan(format!(
                        "tiled indexer scores: {q} rows do not fit 64 KiB of workgroup memory"
                    )));
                }
                def(&mut o, "QT", q);
                o.push_str(SCORE_TILED);
            }
            PfAttnKernel::Select => o.push_str(SELECT),
            PfAttnKernel::Chunk => {
                o.push_str(&mathfn::glsl());
                o.push_str(CHUNK);
            }
            PfAttnKernel::Sum => {
                o.push_str(&mathfn::glsl());
                o.push_str(SUM);
            }
            PfAttnKernel::SelectScan
            | PfAttnKernel::ChunkKloop
            | PfAttnKernel::ChunkKloopTiled(_) => {
                return Err(Error::Plan("attention variant without its base".into()));
            }
        }
        let _ = writeln!(o);
        Ok(o)
    }
}

const BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float f[]; } F;
layout(std430, set = 0, binding = 2) buffer B2 { float a[]; } AW;
layout(std430, set = 0, binding = 2) buffer B2u { uint u[]; } AWU;
layout(std430, set = 0, binding = 2) buffer B2v { vec4 v[]; } AWV;
layout(std430, set = 0, binding = 3) buffer B3 { float m[]; } MR;
layout(std430, set = 0, binding = 3) buffer B3v { vec4 v[]; } MRV;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) buffer B5 { float s[]; } SC;
#define PF(i) uintBitsToFloat(P.p[i])
#define UNIT (FIRST + gl_WorkGroupID.y + pc.p[15])
"#;

const LN_SHARED: &str = r#"
shared float sh1[LS];
shared float sh2[LS];
#define TREE(sh) for (uint st_ = LS >> 1u; st_ > 0u; st_ >>= 1u) { if (lane < st_) sh[lane] += sh[lane + st_]; barrier(); }
"#;

/// LayerNorm over `LN_N` values, the operations of the write path's
/// attention kernels: every lane takes each `LS`-th value, the partial sums
/// are reduced by a pairwise tree.
const LN_BODY: &str = r#"
    {
        PREC float acc = 0.0;
        for (uint i = lane; i < LN_N; i += LS) acc += LN_IN(i);
        sh1[lane] = acc;
        barrier();
        TREE(sh1)
        PREC float mean = sh1[0] * LN_INV_N;
        PREC float acc2 = 0.0;
        for (uint i = lane; i < LN_N; i += LS) {
            PREC float dv = LN_IN(i) - mean;
            PREC float sq = dv * dv;
            acc2 += sq;
        }
        sh2[lane] = acc2;
        barrier();
        TREE(sh2)
        PREC float var = sh2[0] * LN_INV_N;
        PREC float ve = var + LN_EPS;
        float scale = det_rsqrt(ve);
        for (uint i = lane; i < LN_N; i += LS) {
            PREC float dv = LN_IN(i) - mean;
            PREC float t0 = dv * scale;
            PREC float t1 = t0 * LN_GAIN(i);
            PREC float t2 = t1 + LN_BIAS(i);
            LN_OUT(i) = t2;
        }
    }
"#;

/// Unit = one row of the chunk.
const PREP: &str = r#"
#define LN_N D
#define LN_INV_N INV_D
#define LN_IN(i) F.f[ib + (i)]
#define LN_OUT(i) AW.a[pc.p[14] + row * D + (i)]
#define LN_GAIN(i) PF(pc.p[8] + (i))
#define LN_BIAS(i) PF(pc.p[8] + D + (i))
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = UNIT;
    uint ib = pc.p[1] + row * pc.p[2];
__LN__
}
"#;

/// Unit = one row of the chunk: indexer key into the mirror, key and value
/// into the mirror, scaled head weights.
const POST: &str = r#"
#define LN_N DI
#define LN_INV_N INV_DI
#define LN_IN(i) AW.a[kb + (i)]
#define LN_OUT(i) MR.m[(pc.p[5] + row) * DI + (i)]
#define LN_GAIN(i) PF(pc.p[8] + 2u * D + (i))
#define LN_BIAS(i) PF(pc.p[8] + 2u * D + DI + (i))
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = UNIT;
    uint kb = pc.p[13] + row * IKWS;
__LN__
    uint qb = pc.p[3] + row * QKVS + AH * DA;
    uint mb = pc.p[6] + (pc.p[5] + row) * KVW;
    for (uint i = lane; i < KVW; i += LS) MR.m[mb + i] = AW.a[qb + i];
    if (lane < IH) {
        PREC float om = AW.a[kb + DI + lane] * OMEGA_SCALE;
        AWU.u[pc.p[7] + row * 8u + lane] = floatBitsToUint(om);
    }
}
"#;

/// Unit = one row of the chunk.
const ROUND: &str = r#"
#define NOTHING(w, x)
#define IDX_AT(i) MR.m[ib + (i)]
#define IDX_BACK(i, x) MR.m[ib + (i)] = (x)
#define KV_AT(i) MR.m[kb + (i)]
#define KV_BACK(i, x) MR.m[kb + (i)] = (x)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = pc.p[5] + UNIT;
    uint ib = row * DI;
    uint kb = pc.p[6] + row * KVW;
    PACK(DI, IDX_AT, NOTHING, IDX_BACK)
    PACK(KVW, KV_AT, NOTHING, KV_BACK)
}
"#;

/// `ROUND`, and the queries of the row if p1 says that there are some.
const ROUND_WITH_QUERIES: &str = r#"
#define NOTHING(w, x)
#define IDX_AT(i) MR.m[ib + (i)]
#define IDX_BACK(i, x) MR.m[ib + (i)] = (x)
#define KV_AT(i) MR.m[kb + (i)]
#define KV_BACK(i, x) MR.m[kb + (i)] = (x)
#define Q_AT(i) AW.a[qr + (i)]
#define Q_BACK(i, x) AW.a[qr + (i)] = (x)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = pc.p[5] + UNIT;
    uint ib = row * DI;
    uint kb = pc.p[6] + row * KVW;
    PACK(DI, IDX_AT, NOTHING, IDX_BACK)
    PACK(KVW, KV_AT, NOTHING, KV_BACK)
    if (pc.p[1] != 0u) {
        uint qr = pc.p[4] + UNIT * IH * DI;
        PACK(IH * DI, Q_AT, NOTHING, Q_BACK)
    }
}
"#;

const LOAD: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1u { uint u[]; } REC;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = pc.p[5] + UNIT;
    if (pc.p[2] == 0u) {
        uint at = pc.p[1] + UNIT * IREC;
        for (uint c = lane; c < DI / 4u; c += LS) MRV.v[((row * DI) >> 2u) + c] = REC4(REC.u, at, c, DI);
    } else {
        uint at = pc.p[1] + UNIT * KREC;
        uint to = (pc.p[6] + row * KVW) >> 2u;
        for (uint c = lane; c < KVW / 4u; c += LS) MRV.v[to + c] = REC4(REC.u, at, c, KVW);
    }
}
"#;

const SAVE: &str = r#"
layout(std430, set = 0, binding = 1) writeonly buffer B1u { uint u[]; } REC;
#define NOTHING(i, x)
#define ROW_AT(i) MR.m[from + (i)]
#define WORD(w, x) REC.u[at + (w)] = (x)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = pc.p[5] + UNIT;
    if (pc.p[2] == 0u) {
        uint from = row * DI;
        uint at = pc.p[1] + UNIT * IREC;
        PACK(DI, ROW_AT, WORD, NOTHING)
    } else {
        uint from = pc.p[6] + row * KVW;
        uint at = pc.p[1] + UNIT * KREC;
        PACK(KVW, ROW_AT, WORD, NOTHING)
    }
}
"#;

/// Unit = one row of the query batch, x = 64 positions. Rows that do not
/// select (context up to `TOPK`) do nothing.
const SCORE: &str = r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    uint cnt = pc.p[5] + row + 1u;
    if (row >= LIVE || cnt <= TOPK) return;
    uint s = gl_WorkGroupID.x * LS + lane;
    if (s >= cnt) return;
    vec4 key[DI / 4u];
    for (uint j = 0u; j < DI / 4u; j++) key[j] = MRV.v[(s * DI >> 2u) + j];
    PREC float score = 0.0;
    for (uint h = 0u; h < IH; h++) {
        uint qb = ((pc.p[4] + row * IH * DI) >> 2u) + h * (DI / 4u);
        PREC vec4 t = vec4(0.0);
        for (uint j = 0u; j < DI / 4u; j++) {
            PREC vec4 p = AWV.v[qb + j] * key[j];
            t += p;
        }
        PREC float s01 = t.x + t.y;
        PREC float s23 = t.z + t.w;
        PREC float d = s01 + s23;
        float relu = max(d, 0.0);
        PREC float term = uintBitsToFloat(AWU.u[pc.p[7] + row * 8u + h]) * relu;
        score += term;
    }
    if (floatBitsToUint(score) == 0x80000000u) score = 0.0;
    SC.s[u * LCAP + s] = score;
}
"#;

/// Unit = a tile of `QT` rows of the query batch, x = `LS` positions. The
/// query vectors and head weights of the tile go to workgroup memory; each
/// lane loads its key once and scores it for every row of the tile, with the
/// operations of the untiled kernel per score.
const SCORE_TILED: &str = r#"
shared vec4 qs[QT * IH * (DI / 4u)];
shared float oms[QT * IH];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u0 = UNIT * QT;
    uint s = gl_WorkGroupID.x * LS + lane;
    for (uint i = lane; i < QT * IH * (DI / 4u); i += LS) {
        uint t = i / (IH * (DI / 4u));
        uint row = pc.p[9] + u0 + t;
        vec4 v = vec4(0.0);
        if (row < LIVE) v = AWV.v[((pc.p[4] + row * IH * DI) >> 2u) + i % (IH * (DI / 4u))];
        qs[i] = v;
    }
    for (uint i = lane; i < QT * IH; i += LS) {
        uint row = pc.p[9] + u0 + i / IH;
        oms[i] = row < LIVE ? uintBitsToFloat(AWU.u[pc.p[7] + row * 8u + i % IH]) : 0.0;
    }
    barrier();
    // The longest context in the tile: its last row.
    uint last = min(pc.p[9] + u0 + QT, LIVE);
    if (last <= pc.p[9] + u0) return;
    uint cmax = pc.p[5] + last;
    if (s >= cmax) return;
    vec4 key[DI / 4u];
    for (uint j = 0u; j < DI / 4u; j++) key[j] = MRV.v[(s * DI >> 2u) + j];
    for (uint t = 0u; t < QT; t++) {
        uint u = u0 + t;
        uint row = pc.p[9] + u;
        if (row >= LIVE) break;
        uint cnt = pc.p[5] + row + 1u;
        if (cnt <= TOPK || s >= cnt) continue;
        PREC float score = 0.0;
        for (uint h = 0u; h < IH; h++) {
            uint qb = (t * IH + h) * (DI / 4u);
            PREC vec4 acc = vec4(0.0);
            for (uint j = 0u; j < DI / 4u; j++) {
                PREC vec4 p = qs[qb + j] * key[j];
                acc += p;
            }
            PREC float s01 = acc.x + acc.y;
            PREC float s23 = acc.z + acc.w;
            PREC float d = s01 + s23;
            float relu = max(d, 0.0);
            PREC float term = oms[t * IH + h] * relu;
            score += term;
        }
        if (floatBitsToUint(score) == 0x80000000u) score = 0.0;
        SC.s[u * LCAP + s] = score;
    }
}
"#;

/// Unit = one row of the query batch. Exact selection of the `TOPK` best
/// positions: radix selection of the `TOPK`-th largest order-preserving key
/// (four rounds of eight bits), then the positions above it and the lowest
/// positions equal to it, written in ascending order.
const SELECT: &str = r#"
shared uint hist[256];
shared uint scan_a[LS];
shared uint scan_b[LS];
shared uint pick[2];

uint skey(float score) {
    uint b = floatBitsToUint(score);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    uint cnt = pc.p[5] + row + 1u;
    if (row >= LIVE || cnt <= TOPK) return;
    uint sb = u * LCAP;
    uint prefix = 0u;
    uint want = TOPK;
    for (int round = 3; round >= 0; round--) {
        uint shift = uint(round) * 8u;
        uint hmask = round == 3 ? 0u : (0xFFFFFFFFu << (shift + 8u));
        for (uint i = lane; i < 256u; i += LS) hist[i] = 0u;
        barrier();
        for (uint s = lane; s < cnt; s += LS) {
            uint k = skey(SC.s[sb + s]);
            if ((k & hmask) == (prefix & hmask)) atomicAdd(hist[(k >> shift) & 255u], 1u);
        }
        barrier();
        if (lane == 0u) {
            uint above = 0u;
            uint d = 255u;
            for (;;) {
                uint c = hist[d];
                if (above + c >= want) break;
                above += c;
                d--;
            }
            pick[0] = d;
            pick[1] = above;
        }
        barrier();
        prefix |= pick[0] << shift;
        want -= pick[1];
        barrier();
    }
    // prefix is the threshold key; `want` ties at the threshold are taken,
    // the lowest positions first.
    uint tie_run = 0u;
    uint sel_run = 0u;
    for (uint s0 = 0u; s0 < cnt; s0 += LS) {
        uint s = s0 + lane;
        uint k = s < cnt ? skey(SC.s[sb + s]) : 0u;
        uint gt = (s < cnt && k > prefix) ? 1u : 0u;
        uint eq = (s < cnt && k == prefix) ? 1u : 0u;
        scan_a[lane] = eq;
        barrier();
        for (uint st = 1u; st < LS; st <<= 1u) {
            uint v = lane >= st ? scan_a[lane - st] : 0u;
            barrier();
            scan_a[lane] += v;
            barrier();
        }
        uint eq_before = scan_a[lane] - eq;
        uint eq_total = scan_a[LS - 1u];
        uint take = gt | ((eq == 1u && tie_run + eq_before < want) ? 1u : 0u);
        scan_b[lane] = take;
        barrier();
        for (uint st = 1u; st < LS; st <<= 1u) {
            uint v = lane >= st ? scan_b[lane - st] : 0u;
            barrier();
            scan_b[lane] += v;
            barrier();
        }
        if (take == 1u) AWU.u[pc.p[10] + u * TOPK + sel_run + scan_b[lane] - 1u] = s;
        sel_run += scan_b[LS - 1u];
        tie_run += eq_total;
        barrier();
    }
}
"#;

/// Workgroup = (chunk of 64 selected records, row of the query batch): the
/// write path's chunk kernel, reading the records from the mirror.
const CHUNK: &str = r#"
shared float wsh[AH * LS];
shared float psh[AH * LS];
shared float ssh[AH * LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    if (row >= LIVE) return;
    uint cnt = pc.p[5] + row + 1u;
    bool selecting = cnt > TOPK;
    uint J = min(cnt, TOPK);
    uint b = gl_WorkGroupID.x;
    if (b * LS >= J) return;
    uint j = b * LS + lane;
    bool valid = j < J;
    uint cntb = min(LS, J - b * LS);
    uint sj = valid ? (selecting ? AWU.u[pc.p[10] + u * TOPK + j] : j) : 0u;
    float lg[AH];
    uint kb = (pc.p[6] + sj * KVW) >> 2u;
    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            uint qb = (pc.p[3] + row * QKVS + h * DA) >> 2u;
            PREC vec4 t = vec4(0.0);
            for (uint c = 0u; c < DA / 4u; c++) {
                PREC vec4 p = AWV.v[qb + c] * MRV.v[kb + c];
                t += p;
            }
            PREC float s01 = t.x + t.y;
            PREC float s23 = t.z + t.w;
            PREC float d = s01 + s23;
            PREC float sc = d * INV_ROOT;
            l = sc;
        }
        lg[h] = l;
        psh[h * LS + lane] = l;
    }
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            for (uint h = 0u; h < AH; h++)
                psh[h * LS + lane] = max(psh[h * LS + lane], psh[h * LS + lane + st]);
        }
        barrier();
    }
    for (uint h = 0u; h < AH; h++) {
        float w = 0.0;
        if (valid) {
            PREC float df = lg[h] - psh[h * LS];
            w = det_exp(df);
        }
        wsh[h * LS + lane] = w;
        ssh[h * LS + lane] = w;
    }
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            for (uint h = 0u; h < AH; h++) ssh[h * LS + lane] += ssh[h * LS + lane + st];
        }
        barrier();
    }
    uint ob = pc.p[11] + (u * NB + b) * PS;
    for (uint c = lane; c < DA / 4u; c += LS) {
        PREC vec4 acc[AH];
        for (uint h = 0u; h < AH; h++) acc[h] = vec4(0.0);
        for (uint q = 0u; q < cntb; q++) {
            uint jq = b * LS + q;
            uint sq = selecting ? AWU.u[pc.p[10] + u * TOPK + jq] : jq;
            vec4 v = MRV.v[((pc.p[6] + sq * KVW + DA) >> 2u) + c];
            for (uint h = 0u; h < AH; h++) {
                PREC vec4 p = wsh[h * LS + q] * v;
                acc[h] += p;
            }
        }
        for (uint h = 0u; h < AH; h++) {
            uint o = ob + h * DA + c * 4u;
            AW.a[o] = acc[h].x;
            AW.a[o + 1u] = acc[h].y;
            AW.a[o + 2u] = acc[h].z;
            AW.a[o + 3u] = acc[h].w;
        }
    }
    if (lane < AH) {
        AW.a[ob + AH * DA + lane] = psh[lane * LS];
        AW.a[ob + AH * DA + AH + lane] = ssh[lane * LS];
    }
}
"#;

/// Unit = one row of the query batch, one lane per four output values: the
/// write path's combination of the chunks.
const SUM: &str = r#"
void main() {
    uint u = UNIT;
    uint row = pc.p[9] + u;
    if (row >= LIVE) return;
    uint e = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    if (e >= AH * DA / 4u) return;
    uint h = e / (DA / 4u);
    uint c = e % (DA / 4u);
    uint cnt = pc.p[5] + row + 1u;
    uint J = min(cnt, TOPK);
    uint nb = (J + LS - 1u) / LS;
    float peak = NEG_BIG;
    for (uint b = 0u; b < nb; b++) peak = max(peak, AW.a[pc.p[11] + (u * NB + b) * PS + AH * DA + h]);
    PREC vec4 num = vec4(0.0);
    PREC float den = 0.0;
    for (uint b = 0u; b < nb; b++) {
        uint ob = pc.p[11] + (u * NB + b) * PS;
        PREC float df = AW.a[ob + AH * DA + h] - peak;
        float f = det_exp(df);
        uint o = ob + h * DA + c * 4u;
        vec4 v = vec4(AW.a[o], AW.a[o + 1u], AW.a[o + 2u], AW.a[o + 3u]);
        PREC vec4 pv = f * v;
        num += pv;
        PREC float pd = f * AW.a[ob + AH * DA + AH + h];
        den += pd;
    }
    float rc = det_recip(den);
    PREC vec4 res = num * rc;
    uint o = pc.p[12] + row * (AH * DA) + h * DA + c * 4u;
    AW.a[o] = res.x;
    AW.a[o + 1u] = res.y;
    AW.a[o + 2u] = res.z;
    AW.a[o + 3u] = res.w;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_kernels_generate_and_translate() {
        let mut c = crate::compile::Compiler::new(None);
        let have = c.glslc_available();
        for kernel in [
            PfAttnKernel::Prep,
            PfAttnKernel::Post,
            PfAttnKernel::Score,
            PfAttnKernel::ScoreTiled(8),
            PfAttnKernel::ScoreTiled(4),
            PfAttnKernel::Select,
            PfAttnKernel::Chunk,
            PfAttnKernel::Sum,
        ] {
            let k = PfAttnKey {
                kernel,
                shape: AttnShape::NANO,
                context: 262_144,
                strict: true,
            };
            let src = k.glsl().unwrap();
            assert!(src.contains(&k.id()));
            if have && let Err(e) = c.spirv(&src) {
                panic!("{}: {e}", k.id());
            }
        }
    }
}

/// A change of a kernel's text.
type TextChange = fn(&str) -> Result<String>;

#[path = "prefill_attn_k4.rs"]
mod k4;
