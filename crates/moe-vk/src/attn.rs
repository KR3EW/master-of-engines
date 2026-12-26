//! Sparse multi-query attention sublayer on the device: projections,
//! indexer, selection, attention over the selected rows and output
//! projection as one pre-recorded program.
//!
//! ```text
//! attn-prep     LayerNorm of the input for the indexer query
//! dense         [wq; wk; wv] . a          (generated row product)
//! dense         [indexer.wk; weights_proj] . a
//! dense         indexer.wq_b . LayerNorm(a)            only if a row selects
//! attn-post     indexer key (LayerNorm), key and value into the pending
//!               slot of the row, scaled head weights
//! idx-score ... idx-compact                           only if a row selects; [`sieve`] in
//!                                                     between for long contexts
//! attn-gather   copies the selected key/value records into a compact
//!               block (one dispatch per pool buffer plus one for the
//!               pending slots)
//! attn-chunk    per 64 selected records: logits of all heads, weights
//!               relative to the chunk peak, weighted value sums
//! attn-sum      combines the chunks and normalises
//! dense         wo . mixed
//! ```
//!
//! Rows of a pass are independent of each other except through the pending
//! slots: a row sees the key, value and indexer key of its ancestors in the
//! same pass, which `attn-post` wrote before anything reads them.
//!
//! Numerical contract: every sum has one fixed order that depends on the
//! shape only (64 lanes with a pairwise tree for the norms, four
//! interleaved partial sums for dot products, chunks of 64 selected records
//! added in order). It does not depend on the number of rows in a pass, on
//! which rows share it, or on the page layout. [`reference()`] computes the
//! same sequence on the host. `exp`, reciprocal and reciprocal square root
//! are those of [`crate::mathfn`].

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::counters::PassStats;
use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::indexer::{IDX_LS, IdxKernel};
use crate::kernelgen::{DenseKey, KernelKey, RowPlan, WeightFormat, def, header};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, PassLayout, StorePrecision, StoreRow};
use crate::mathfn;
use crate::pack::{PackedMatrix, ScaleData};
use crate::seq::{Program, Stage, Work};
use crate::store_format::{read_glsl, record_words, rounds_queries, write_glsl};
use std::collections::BTreeMap;

#[path = "attn_direct.rs"]
pub mod direct;
#[path = "attn_sieve.rs"]
pub mod sieve;
#[path = "attn_tile.rs"]
pub mod tile;

/// Largest number of rows in a pass.
pub const RMAX: u32 = 8;
/// Largest number of conversations in a pass.
pub const GMAX: u32 = 8;
/// Lanes per workgroup of the attention kernels.
pub const ATTN_LS: u32 = 64;
/// Words per histogram level.
const LEVEL: u32 = 2048;

/// Builds (or fetches) the pipeline of a kernel given by id and source.
pub(crate) fn build(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    id: &str,
    glsl: &str,
) -> Result<PipelineId> {
    let spirv = kernels.compiler.spirv(glsl)?;
    gpu.pipeline(id, &spirv)
}

fn fbits(name: &str, v: f32) -> String {
    format!("#define {name} uintBitsToFloat(0x{:08x}u)\n", v.to_bits())
}

pub use moe_twin::attn::{AttnShape, RefRow, dot4, layer_norm_ref, mix_ref, score_ref};

/// Checks that the kernels support a shape.
fn check_shape(s: &AttnShape) -> Result<()> {
    let ok = s.dim.is_multiple_of(32)
        && s.dim > 0
        && (1..=16).contains(&s.heads)
        && s.head_dim > 0
        && s.head_dim.is_multiple_of(4 * ATTN_LS)
        && (4..=8).contains(&s.idx_heads)
        && s.idx_heads.is_multiple_of(4)
        && s.idx_dim > 0
        && s.idx_dim.is_multiple_of(32)
        && s.topk > 0
        && s.topk.is_multiple_of(ATTN_LS)
        && (s.heads * s.head_dim).is_multiple_of(32);
    if ok {
        Ok(())
    } else {
        Err(Error::Plan(format!("attention shape not supported: {s:?}")))
    }
}

/// Offsets of every table and work region; the constants of the kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnLayout {
    /// The shape.
    pub shape: AttnShape,
    /// Tokens per page (and per chunk of the selection).
    pub page: u32,
    /// Pages a conversation may have (capacity in context).
    pub max_pages: u32,
    /// Rows the large work buffers are sized for.
    pub stage: u32,
    /// Format of the records of the store.
    pub store: StorePrecision,
}

impl AttnLayout {
    fn p1s(&self) -> u32 {
        (self.shape.heads + 2) * self.shape.head_dim
    }
    fn p1(&self) -> u32 {
        RMAX * self.shape.dim
    }
    fn p2s(&self) -> u32 {
        self.shape.idx_dim + self.shape.idx_heads
    }
    fn p2(&self) -> u32 {
        self.p1() + RMAX * self.p1s()
    }
    fn qi(&self) -> u32 {
        (self.p2() + RMAX * self.p2s()).next_multiple_of(4)
    }
    fn mx(&self) -> u32 {
        self.qi() + RMAX * self.shape.idx_heads * self.shape.idx_dim
    }
    fn act_words(&self) -> u32 {
        self.mx() + RMAX * self.shape.heads * self.shape.head_dim
    }
    fn pg(&self) -> u32 {
        RMAX * 16
    }
    /// First word of the tile tables in the table buffer.
    fn tl(&self) -> u32 {
        self.pg() + GMAX * self.max_pages * 2
    }
    fn hs(&self) -> u32 {
        3 * LEVEL
    }
    fn th(&self) -> u32 {
        RMAX * self.hs()
    }
    fn omh(&self) -> u32 {
        self.th() + RMAX * 8
    }
    fn stat(&self) -> u32 {
        self.omh() + RMAX * 8
    }
    fn cc(&self) -> u32 {
        self.stat() + 4
    }
    fn hist_words(&self) -> u32 {
        self.cc() + RMAX * self.max_pages * 2
    }
    fn scs(&self) -> u32 {
        self.max_pages * self.page
    }
    fn nb(&self) -> u32 {
        self.shape.topk / ATTN_LS
    }
    fn ps(&self) -> u32 {
        (self.shape.heads * self.shape.head_dim + 2 * self.shape.heads).next_multiple_of(4)
    }
    fn kvw(&self) -> u32 {
        2 * self.shape.head_dim
    }
    /// Words of a KV record in a page.
    fn krec(&self) -> u32 {
        record_words(self.store, self.kvw())
    }
    /// Words of an indexer-key record in a page.
    fn irec(&self) -> u32 {
        record_words(self.store, self.shape.idx_dim)
    }

    /// Short name for kernel keys.
    pub fn name(&self) -> String {
        let s = &self.shape;
        format!(
            "d{}-a{}x{}-i{}x{}-k{}-e{:08x}-p{}x{}{}",
            s.dim,
            s.heads,
            s.head_dim,
            s.idx_heads,
            s.idx_dim,
            s.topk,
            s.idx_eps.to_bits(),
            self.page,
            self.max_pages,
            match self.store {
                StorePrecision::F32 => "",
                StorePrecision::F16 => "-kv16",
                StorePrecision::Fp8 => "-kv8g",
            }
        )
    }

    /// The constants as GLSL defines.
    pub fn defines(&self) -> String {
        let s = &self.shape;
        let mut o = String::new();
        for (name, v) in [
            ("D", s.dim),
            ("AH", s.heads),
            ("DA", s.head_dim),
            ("IH", s.idx_heads),
            ("DI", s.idx_dim),
            ("TOPK", s.topk),
            ("PAGE", self.page),
            ("PSHIFT", self.page.trailing_zeros()),
            ("RMAX", RMAX),
            ("MAXP", self.max_pages),
            ("MAXC", self.max_pages),
            ("RT", 0),
            ("PG", self.pg()),
            ("KVW", self.kvw()),
            ("P1", self.p1()),
            ("P1S", self.p1s()),
            ("P2", self.p2()),
            ("P2S", self.p2s()),
            ("QI", self.qi()),
            ("MX", self.mx()),
            ("SCS", self.scs()),
            ("HS", self.hs()),
            ("TH", self.th()),
            ("OMH", self.omh()),
            ("STAT", self.stat()),
            ("CC", self.cc()),
            ("NB", self.nb()),
            ("PS", self.ps()),
        ] {
            def(&mut o, name, v);
        }
        o.push_str(&fbits("INV_ROOT", s.inv_root()));
        o.push_str(&fbits("OMEGA_SCALE", s.omega_scale()));
        o.push_str(&fbits("LN_EPS", s.idx_eps));
        o.push_str(&fbits("INV_D", 1.0 / s.dim as f32));
        o.push_str(&fbits("INV_DI", 1.0 / s.idx_dim as f32));
        o.push_str("#define NEG_BIG (-3.0e38)\n");
        if self.store.packed() {
            let (da, di) = (s.head_dim, s.idx_dim);
            for (name, v) in [
                ("KREC", self.krec()),
                ("IREC", self.irec()),
                ("PKS", 2 * da + self.krec()),
                ("PIS", di + self.irec()),
            ] {
                def(&mut o, name, v);
            }
            if self.store == StorePrecision::Fp8 {
                o.push_str(KV8_FUNCS);
            }
            o.push_str(read_glsl(self.store));
        }
        o
    }
}

/// The attention kernels other than the indexer's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttnKernel {
    /// LayerNorm of the input.
    Prep,
    /// Indexer key, pending slot, head weights.
    Post,
    /// Copy of the selected records.
    Gather,
    /// Logits, weights and weighted sums per chunk.
    Chunk,
    /// Combination of the chunks.
    Sum,
}

impl AttnKernel {
    /// Cache key.
    pub fn id(&self, l: &AttnLayout, strict: bool) -> String {
        let name = match self {
            AttnKernel::Prep => "attn-prep",
            AttnKernel::Post => "attn-post",
            AttnKernel::Gather => "attn-gather",
            AttnKernel::Chunk => "attn-chunk",
            AttnKernel::Sum => "attn-sum",
        };
        format!(
            "{name}/{}/{}",
            l.name(),
            if strict { "strict" } else { "fast" }
        )
    }

    /// GLSL source.
    pub fn glsl(&self, l: &AttnLayout, strict: bool) -> String {
        let mut s = header(ATTN_LS, strict, &self.id(l, strict));
        s.push_str(&l.defines());
        match self {
            AttnKernel::Prep => {
                s.push_str(&mathfn::glsl());
                s.push_str(LN_SHARED);
                s.push_str(&PREP.replace("__LN__", LN_BODY));
            }
            AttnKernel::Post if l.store.packed() => {
                s.push_str(&mathfn::glsl());
                s.push_str(LN_SHARED);
                s.push_str(write_glsl(l.store));
                let (access, queries) = if rounds_queries(l.store) {
                    ("", ROUND_QUERIES)
                } else {
                    ("readonly", "")
                };
                s.push_str(
                    &POST_PACKED
                        .replace("__ACCESS__", access)
                        .replace("__QUERIES__", queries)
                        .replace("__LN__", LN_BODY),
                );
            }
            AttnKernel::Post => {
                s.push_str(&mathfn::glsl());
                s.push_str(LN_SHARED);
                s.push_str(&POST.replace("__LN__", LN_BODY));
            }
            AttnKernel::Gather if l.store.packed() => s.push_str(GATHER_PACKED),
            AttnKernel::Gather => s.push_str(GATHER),
            AttnKernel::Chunk => {
                s.push_str(&mathfn::glsl());
                s.push_str(CHUNK);
            }
            AttnKernel::Sum => {
                s.push_str(&mathfn::glsl());
                s.push_str(SUM);
            }
        }
        s
    }
}

const LN_SHARED: &str = r#"
shared float sh1[LS];
shared float sh2[LS];
#define TREE(sh) for (uint st_ = LS >> 1u; st_ > 0u; st_ >>= 1u) { if (lane < st_) sh[lane] += sh[lane + st_]; barrier(); }
"#;

/// LayerNorm over `LN_N` values: every lane takes each `LS`-th value, the
/// partial sums are reduced by a pairwise tree. Uses the macros `LN_IN`,
/// `LN_OUT`, `LN_GAIN`, `LN_BIAS`, `LN_N`, `LN_INV_N`.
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

/// Unit = one row. p1 input base, p2 input row stride (words).
const PREP: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float x[]; } X;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { float a[]; } A;
layout(std430, set = 0, binding = 3) readonly buffer B3 { float w[]; } NW;
#define LN_N D
#define LN_INV_N INV_D
#define LN_IN(i) X.x[ib + (i)]
#define LN_OUT(i) A.a[row * D + (i)]
#define LN_GAIN(i) NW.w[(i)]
#define LN_BIAS(i) NW.w[D + (i)]
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint ib = pc.p[1] + row * pc.p[2];
__LN__
}
"#;

/// Unit = one row; its pending slot has the row's index.
const POST: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float a[]; } A;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { float v[]; } PK;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float v[]; } PI;
layout(std430, set = 0, binding = 4) readonly buffer B4 { float w[]; } NW;
layout(std430, set = 0, binding = 5) buffer B5 { uint h[]; } H;
#define LN_N DI
#define LN_INV_N INV_DI
#define LN_IN(i) A.a[kb + (i)]
#define LN_OUT(i) PI.v[row * DI + (i)]
#define LN_GAIN(i) NW.w[2u * D + (i)]
#define LN_BIAS(i) NW.w[2u * D + DI + (i)]
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint kb = P2 + row * P2S;
__LN__
    uint qb = P1 + row * P1S + AH * DA;
    for (uint i = lane; i < KVW; i += LS) PK.v[row * KVW + i] = A.a[qb + i];
    if (lane < IH) {
        PREC float om = A.a[kb + DI + lane] * OMEGA_SCALE;
        H.h[OMH + row * 8u + lane] = floatBitsToUint(om);
    }
}
"#;

/// FP8 records of the stores: E4M3 codes with a power-of-two scale per
/// vector; the same operations as `moe_twin::kvfp8`.
pub(crate) const KV8_FUNCS: &str = r#"
uint kv8_enc(float x) {
    uint b = floatBitsToUint(x);
    uint sign = (b >> 24u) & 0x80u;
    uint a = b & 0x7FFFFFFFu;
    uint mag;
    if (a < 0x3C800000u) {
        float y = uintBitsToFloat(a) * 512.0;
        uint m = uint(y);
        float frac = y - float(m);
        mag = m + ((frac > 0.5 || (frac == 0.5 && (m & 1u) == 1u)) ? 1u : 0u);
    } else {
        uint r = a + 0x7FFFFu + ((a >> 20u) & 1u);
        mag = (((r >> 23u) - 120u) << 3u) | ((r >> 20u) & 7u);
    }
    return sign | mag;
}
float kv8_dec(uint c) {
    uint e = (c >> 3u) & 15u;
    uint m = c & 7u;
    float mag = e == 0u ? float(m) * 0.001953125 : uintBitsToFloat(((e + 120u) << 23u) | (m << 20u));
    return (c & 128u) != 0u ? -mag : mag;
}
vec4 kv8_dec4(uint w) {
    return vec4(kv8_dec(w & 255u), kv8_dec((w >> 8u) & 255u), kv8_dec((w >> 16u) & 255u), kv8_dec(w >> 24u));
}
int kv8_k(float m) {
    uint b = floatBitsToUint(m) & 0x7FFFFFFFu;
    if (b < 0x0D800000u) return 0;
    int e = int(b >> 23u) - 127;
    int k = e - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
    return clamp(k, -100, 100);
}
float kv8_pow2(int k) { return uintBitsToFloat(uint(k + 127) << 23u); }
"#;

/// `POST` for packed stores: a pending slot gets the rounded values and the record.
const POST_PACKED: &str = r#"
layout(std430, set = 0, binding = 1) __ACCESS__ buffer B1 { float a[]; } A;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { uint v[]; } PK;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { uint v[]; } PI;
layout(std430, set = 0, binding = 4) readonly buffer B4 { float w[]; } NW;
layout(std430, set = 0, binding = 5) buffer B5 { uint h[]; } H;
shared float kish[DI];
#define LN_N DI
#define LN_INV_N INV_DI
#define LN_IN(i) A.a[kb + (i)]
#define LN_OUT(i) kish[(i)]
#define LN_GAIN(i) NW.w[2u * D + (i)]
#define LN_BIAS(i) NW.w[2u * D + DI + (i)]
#define KI_AT(i) kish[(i)]
#define KV_AT(i) A.a[qb + (i)]
#define PI_WORD(w, x) PI.v[pi + DI + (w)] = (x)
#define PI_BACK(i, x) PI.v[pi + (i)] = floatBitsToUint(x)
#define PK_WORD(w, x) PK.v[pk + KVW + (w)] = (x)
#define PK_BACK(i, x) PK.v[pk + (i)] = floatBitsToUint(x)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint kb = P2 + row * P2S;
__LN__
    barrier();
    uint qb = P1 + row * P1S + AH * DA;
    uint pk = row * PKS;
    uint pi = row * PIS;
    PACK(DI, KI_AT, PI_WORD, PI_BACK)
    PACK(KVW, KV_AT, PK_WORD, PK_BACK)
__QUERIES__    if (lane < IH) {
        PREC float om = A.a[kb + DI + lane] * OMEGA_SCALE;
        H.h[OMH + row * 8u + lane] = floatBitsToUint(om);
    }
}
"#;

/// The queries of a row, rounded in place ([`rounds_queries`]). Without a selection nothing
/// reads them.
const ROUND_QUERIES: &str = r#"
#define NOTHING(w, x)
#define Q_AT(i) A.a[qr + (i)]
#define Q_BACK(i, x) A.a[qr + (i)] = (x)
    uint qr = QI + row * IH * DI;
    PACK(IH * DI, Q_AT, NOTHING, Q_BACK)
"#;

/// Like `GATHER` for packed stores: the records of the pages and of the pending slots.
const GATHER_PACKED: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } SRC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint s[]; } SEL;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { vec4 v[]; } KVC;
void main() {
    uint r = FIRST + gl_WorkGroupID.y;
    uint j = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    uint rt = RT + r * 16u;
    if (j >= T.t[rt + 4u]) return;
    uint s = T.t[rt + 3u] != 0u ? SEL.s[r * TOPK + j] : j;
    uint n0 = T.t[rt + 1u];
    uint src;
    if (s < n0) {
        uint pe = PG + (T.t[rt] * MAXP + (s >> PSHIFT)) * 2u;
        if (T.t[pe] != pc.p[1]) return;
        src = T.t[pe + 1u] + (s & (PAGE - 1u)) * KREC;
    } else {
        if (pc.p[1] != 0xFFFFFFFFu) return;
        src = T.t[rt + 8u + (s - n0)] * PKS + KVW;
    }
    uint dst = ((r * TOPK + j) * KVW) >> 2u;
    for (uint i = 0u; i < KVW / 4u; i++) KVC.v[dst + i] = REC4(SRC.u, src, i, KVW);
}
"#;

/// Unit = one row, one lane per selected record. p1 = index of the pool
/// buffer bound as source, or 0xFFFFFFFF for the pending slots.
const GATHER: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 v[]; } SRC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint s[]; } SEL;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { vec4 v[]; } KVC;
void main() {
    uint r = FIRST + gl_WorkGroupID.y;
    uint j = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    uint rt = RT + r * 16u;
    if (j >= T.t[rt + 4u]) return;
    uint s = T.t[rt + 3u] != 0u ? SEL.s[r * TOPK + j] : j;
    uint n0 = T.t[rt + 1u];
    uint src;
    if (s < n0) {
        uint pe = PG + (T.t[rt] * MAXP + (s >> PSHIFT)) * 2u;
        if (T.t[pe] != pc.p[1]) return;
        src = T.t[pe + 1u] + (s & (PAGE - 1u)) * KVW;
    } else {
        if (pc.p[1] != 0xFFFFFFFFu) return;
        src = T.t[rt + 8u + (s - n0)] * KVW;
    }
    uint dst = (r * TOPK + j) * KVW;
    for (uint i = 0u; i < KVW / 4u; i++) KVC.v[(dst >> 2u) + i] = SRC.v[(src >> 2u) + i];
}
"#;

/// Workgroup = (chunk of 64 selected records, row).
const CHUNK: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 v[]; } KVC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 a[]; } A;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float p[]; } PART;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;
shared float wsh[AH * LS];
shared float psh[AH * LS];
shared float ssh[AH * LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    uint b = gl_WorkGroupID.x;
    uint J = T.t[RT + r * 16u + 4u];
    if (b * LS >= J) return;
    uint j = b * LS + lane;
    bool valid = j < J;
    uint cnt = min(LS, J - b * LS);
    float lg[AH];
    uint kb = ((r * TOPK + j) * KVW) >> 2u;
    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            uint qb = (P1 + r * P1S + h * DA) >> 2u;
            PREC vec4 t = vec4(0.0);
            for (uint c = 0u; c < DA / 4u; c++) {
                PREC vec4 p = A.a[qb + c] * KVC.v[kb + c];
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
    uint ob = (r * NB + b) * PS;
    for (uint c = lane; c < DA / 4u; c += LS) {
        PREC vec4 acc[AH];
        for (uint h = 0u; h < AH; h++) acc[h] = vec4(0.0);
        for (uint q = 0u; q < cnt; q++) {
            vec4 v = KVC.v[(((r * TOPK + b * LS + q) * KVW + DA) >> 2u) + c];
            for (uint h = 0u; h < AH; h++) {
                PREC vec4 p = wsh[h * LS + q] * v;
                acc[h] += p;
            }
        }
        for (uint h = 0u; h < AH; h++) {
            uint o = ob + h * DA + c * 4u;
            PART.p[o] = acc[h].x;
            PART.p[o + 1u] = acc[h].y;
            PART.p[o + 2u] = acc[h].z;
            PART.p[o + 3u] = acc[h].w;
        }
    }
    if (lane < AH) {
        PART.p[ob + AH * DA + lane] = psh[lane * LS];
        PART.p[ob + AH * DA + AH + lane] = ssh[lane * LS];
    }
}
"#;

/// Unit = one row, one lane per four output values.
const SUM: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float p[]; } PART;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { float a[]; } A;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
void main() {
    uint r = FIRST + gl_WorkGroupID.y;
    uint e = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    if (e >= AH * DA / 4u) return;
    uint h = e / (DA / 4u);
    uint c = e % (DA / 4u);
    uint J = T.t[RT + r * 16u + 4u];
    uint nb = (J + LS - 1u) / LS;
    float peak = NEG_BIG;
    for (uint b = 0u; b < nb; b++) peak = max(peak, PART.p[(r * NB + b) * PS + AH * DA + h]);
    PREC vec4 num = vec4(0.0);
    PREC float den = 0.0;
    for (uint b = 0u; b < nb; b++) {
        uint ob = (r * NB + b) * PS;
        PREC float df = PART.p[ob + AH * DA + h] - peak;
        float f = det_exp(df);
        uint o = ob + h * DA + c * 4u;
        vec4 v = vec4(PART.p[o], PART.p[o + 1u], PART.p[o + 2u], PART.p[o + 3u]);
        PREC vec4 pv = f * v;
        num += pv;
        PREC float pd = f * PART.p[ob + AH * DA + AH + h];
        den += pd;
    }
    float rc = det_recip(den);
    PREC vec4 res = num * rc;
    uint o = MX + r * (AH * DA) + h * DA + c * 4u;
    A.a[o] = res.x;
    A.a[o + 1u] = res.y;
    A.a[o + 2u] = res.z;
    A.a[o + 3u] = res.w;
}
"#;

/// The weights of one attention layer in the storage scheme of the kernels.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnWeights {
    /// `[wq; wk; wv]`, `(A + 2) * Da` rows of `d`.
    pub qkv: PackedMatrix,
    /// `[indexer.wk; indexer.weights_proj]`, `Di + I` rows of `d`.
    pub idx_kw: PackedMatrix,
    /// `indexer.wq_b`, `I * Di` rows of `d`.
    pub idx_q: PackedMatrix,
    /// `wo`, `d` rows of `A * Da`.
    pub wo: PackedMatrix,
    /// `q_input_norm` gain and bias (`d` each), then `k_norm` gain and bias
    /// (`Di` each).
    pub norms: Vec<f32>,
}

/// A matrix in an arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatRef {
    /// Weight format.
    pub format: WeightFormat,
    /// Rows.
    pub rows: u32,
    /// Columns.
    pub cols: u32,
    /// Arena placement (unit = one row record).
    pub placement: usize,
}

impl MatRef {
    /// Reserves room for `m` in an arena plan.
    pub fn place(plan: &mut ArenaPlan, name: &str, m: &PackedMatrix) -> Result<MatRef> {
        let placement = plan.place(name, u64::from(m.rows), m.row_bytes())?;
        Ok(MatRef {
            format: m.format,
            rows: m.rows,
            cols: m.cols,
            placement,
        })
    }
}

/// Where the matrices of a layer were placed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnPlacement {
    /// `[wq; wk; wv]`.
    pub qkv: MatRef,
    /// `[indexer.wk; weights_proj]`.
    pub idx_kw: MatRef,
    /// `indexer.wq_b`.
    pub idx_q: MatRef,
    /// `wo`.
    pub wo: MatRef,
}

/// The tensors of one attention layer as a checkpoint names them.
#[derive(Debug, Clone)]
pub struct AttnViews<'a> {
    /// `wq`.
    pub wq: moe_format::WeightView<'a>,
    /// `wk`.
    pub wk: moe_format::WeightView<'a>,
    /// `wv`.
    pub wv: moe_format::WeightView<'a>,
    /// `wo`.
    pub wo: moe_format::WeightView<'a>,
    /// `indexer.wq_b`.
    pub indexer_wq: moe_format::WeightView<'a>,
    /// `indexer.wk`.
    pub indexer_wk: moe_format::WeightView<'a>,
    /// `indexer.weights_proj`.
    pub weights_proj: moe_format::WeightView<'a>,
    /// `indexer.q_input_norm` gain and bias, `indexer.k_norm` gain and bias.
    pub norms: [moe_format::WeightView<'a>; 4],
}

impl AttnWeights {
    /// Packs the tensors of a checkpoint (see [`matrix_from_view`]).
    pub fn from_views(v: &AttnViews<'_>, as_stored: bool) -> Result<AttnWeights> {
        let m = |view| matrix_from_view(view, as_stored);
        let mut norms = Vec::new();
        for n in &v.norms {
            norms.extend(
                n.decode_f32()
                    .map_err(|e| Error::Range(format!("`{}`: {e}", n.name())))?,
            );
        }
        Ok(AttnWeights {
            qkv: stack(&[&m(&v.wq)?, &m(&v.wk)?, &m(&v.wv)?])?,
            idx_kw: stack(&[&m(&v.indexer_wk)?, &m(&v.weights_proj)?])?,
            idx_q: m(&v.indexer_wq)?,
            wo: m(&v.wo)?,
            norms,
        })
    }

    /// The matrices as the twin reads them.
    pub fn matrices(&self) -> moe_twin::attn::AttnMatrices<'_> {
        moe_twin::attn::AttnMatrices {
            qkv: &self.qkv,
            idx_kw: &self.idx_kw,
            idx_q: &self.idx_q,
            wo: &self.wo,
            norms: &self.norms,
        }
    }

    /// Checks the matrices against a shape.
    pub fn check(&self, s: &AttnShape) -> Result<()> {
        let ok = self.qkv.rows == (s.heads + 2) * s.head_dim
            && self.qkv.cols == s.dim
            && self.idx_kw.rows == s.idx_dim + s.idx_heads
            && self.idx_kw.cols == s.dim
            && self.idx_q.rows == s.idx_heads * s.idx_dim
            && self.idx_q.cols == s.dim
            && self.wo.rows == s.dim
            && self.wo.cols == s.heads * s.head_dim
            && self.norms.len() == (2 * s.dim + 2 * s.idx_dim) as usize;
        if ok {
            Ok(())
        } else {
            Err(Error::Range(
                "attention weights do not match the shape".into(),
            ))
        }
    }

    /// Reserves room in an arena plan.
    pub fn place(&self, plan: &mut ArenaPlan, name: &str) -> Result<AttnPlacement> {
        Ok(AttnPlacement {
            qkv: MatRef::place(plan, &format!("{name}.qkv"), &self.qkv)?,
            idx_kw: MatRef::place(plan, &format!("{name}.idx_kw"), &self.idx_kw)?,
            idx_q: MatRef::place(plan, &format!("{name}.idx_q"), &self.idx_q)?,
            wo: MatRef::place(plan, &format!("{name}.wo"), &self.wo)?,
        })
    }

    /// Uploads the matrices.
    pub fn upload(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &mut Arena,
        at: &AttnPlacement,
        mode: UploadMode,
    ) -> Result<()> {
        for (m, r) in [
            (&self.qkv, at.qkv),
            (&self.idx_kw, at.idx_kw),
            (&self.idx_q, at.idx_q),
            (&self.wo, at.wo),
        ] {
            arena.upload(gpu, kernels, r.placement, &m.bytes(), mode)?;
        }
        Ok(())
    }
}

/// Packs FP8-E4M3 codes with one E8M0 scale per 32 columns (row-major).
pub fn pack_fp8(rows: u32, cols: u32, codes: &[u8], scales: &[u8]) -> Result<PackedMatrix> {
    let wide: Vec<u16> = codes.iter().map(|c| u16::from(*c)).collect();
    Ok(PackedMatrix::pack(
        WeightFormat::FP8,
        rows,
        cols,
        &wide,
        &ScaleData::E8m0(scales.to_vec()),
    )?)
}

/// Packs values that are exactly representable in bfloat16 (row-major).
pub fn pack_bf16(rows: u32, cols: u32, values: &[f32]) -> Result<PackedMatrix> {
    if values.iter().any(|v| v.to_bits() & 0xffff != 0) {
        return Err(Error::Range(
            "pack_bf16: a value is not a bfloat16 number".into(),
        ));
    }
    let codes: Vec<u16> = values.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    Ok(PackedMatrix::pack(
        WeightFormat::BF16,
        rows,
        cols,
        &codes,
        &ScaleData::None,
    )?)
}

/// Packs a dense tensor of a checkpoint in the normative reading: rounded to
/// its FP8 grid if it ships block scales, bfloat16 as stored otherwise.
/// With `as_stored` the scales are ignored (the second reading of the model
/// specification).
pub fn matrix_from_view(
    view: &moe_format::WeightView<'_>,
    as_stored: bool,
) -> Result<PackedMatrix> {
    let shape = view.shape();
    let [rows, cols] = shape else {
        return Err(Error::Range(format!("`{}` is not a matrix", view.name())));
    };
    let (rows, cols) = (*rows as u32, *cols as u32);
    let bad = |e: moe_format::Error| Error::Range(format!("`{}`: {e}", view.name()));
    if view.scales().is_some() && !as_stored {
        let f = view.to_fp8().map_err(bad)?;
        if f.block != 32 {
            return Err(Error::Range(format!(
                "`{}`: scale blocks of {} columns",
                view.name(),
                f.block
            )));
        }
        pack_fp8(rows, cols, &f.codes, &f.scales)
    } else {
        pack_bf16(rows, cols, &view.decode_f32().map_err(bad)?)
    }
}

/// Stacks matrices of the same format and width on top of each other.
pub fn stack(parts: &[&PackedMatrix]) -> Result<PackedMatrix> {
    let first = parts
        .first()
        .ok_or_else(|| Error::Range("stack: no matrix".into()))?;
    let mut out = PackedMatrix {
        format: first.format,
        rows: 0,
        cols: first.cols,
        words: Vec::new(),
    };
    for p in parts {
        if p.format != first.format || p.cols != first.cols {
            return Err(Error::Range("stack: formats or widths differ".into()));
        }
        out.rows += p.rows;
        out.words.extend_from_slice(&p.words);
    }
    Ok(out)
}

/// Appends the stages of a dense product (as [`crate::dense::DenseOp`]
/// builds them) to a program under construction. Returns the count sources
/// and their full unit counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    arena: &Arena,
    m: MatRef,
    stage: u32,
    plan: RowPlan,
    strict: bool,
    x: (BufferId, u32),
    y: (BufferId, u32),
    cost: &CostModel,
    barrier: bool,
    sources: &mut u32,
    stages: &mut Vec<Stage>,
) -> Result<Vec<(usize, u32)>> {
    let d = DenseKey {
        format: m.format,
        cols: m.cols,
        rows: stage,
        plan,
        strict,
    };
    let (pipeline, id, rows_per_unit, x_groups) = if let Some(tile) = tile::key(
        d,
        m.rows,
        kernels.fast.dattn_wide,
        kernels.fast.dattn_tile_wave,
    ) && m.rows == 4608
        && kernels.fast.dattn_tile
    {
        let key = crate::trunkgen::TrunkKey::Prod(tile);
        (
            crate::trunk::pipeline(gpu, kernels, &key)?,
            key.id(),
            tile.rows_per_unit(),
            key.x_groups(),
        )
    } else {
        let key = KernelKey::Dense(d);
        (
            kernels.pipeline(gpu, &key)?,
            key.id(),
            plan.rows_per_unit(),
            plan.grid_width,
        )
    };
    let p = arena.plan().placement(m.placement)?;
    let row_bytes = u64::from(m.format.row_words(m.cols)) * 4;
    if p.unit_bytes != row_bytes || p.units != u64::from(m.rows) {
        return Err(Error::Range(format!(
            "placement `{}` does not hold {} rows of {row_bytes} bytes",
            p.name, m.rows
        )));
    }
    if !x.1.is_multiple_of(4) {
        return Err(Error::Range(
            "dense input base must be a multiple of 4 words".into(),
        ));
    }
    let mut out = Vec::new();
    for seg in &p.segments {
        let seg_rows = seg.units as u32;
        let n_units = seg_rows.div_ceil(rows_per_unit);
        let mut pc = [0u32; PC_WORDS];
        pc[1] = seg_rows;
        pc[2] = (seg.offset / 4) as u32;
        pc[4] = x.1;
        pc[5] = m.cols;
        pc[6] = y.1;
        pc[7] = m.rows;
        pc[8] = seg.first_unit as u32;
        let unit_bytes = u64::from(rows_per_unit) * row_bytes;
        let source = *sources as usize;
        *sources += 1;
        stages.push(Stage::Work(Work {
            label: format!("{id} rows {}..", seg.first_unit),
            pipeline,
            buffers: [arena.buffer(seg.chunk), x.0, y.0, y.0, y.0],
            pc,
            x_groups,
            max_units: n_units,
            seconds_per_unit: cost.seconds(unit_bytes),
            weight_bytes_per_unit: unit_bytes,
            barrier_before: barrier,
            count_source: source,
        }));
        out.push((source, n_units));
    }
    Ok(out)
}

/// Description of an attention sublayer and its operands.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnSpec {
    /// Shape.
    pub shape: AttnShape,
    /// Where the matrices are.
    pub weights: AttnPlacement,
    /// Norm gains and biases ([`AttnWeights::norms`]).
    pub norms: Vec<f32>,
    /// Row stage (1, 2, 4 or 8).
    pub stage: u32,
    /// Largest context (tokens) the work buffers are sized for.
    pub max_context: u32,
    /// Plan of the dense products.
    pub plan: RowPlan,
    /// `precise` arithmetic.
    pub strict: bool,
    /// Inputs: row `n` starts at word `x_base + n * dim` (multiple of 4).
    pub x: BufferId,
    /// Word offset of the inputs.
    pub x_base: u32,
    /// Outputs: row `n` starts at word `y_base + n * dim`.
    pub y: BufferId,
    /// Word offset of the outputs.
    pub y_base: u32,
}

/// What one pass of the sublayer did.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnPass {
    /// Submissions, dispatches (those with work) and durations.
    pub stats: PassStats,
    /// Rows whose context exceeded `topk`.
    pub selecting: u32,
    /// Indexer keys read, as counted by the kernel.
    pub keys_scored: u64,
    /// Bytes of indexer keys read (`keys_scored` times key size).
    pub indexer_bytes: u64,
    /// Bytes of indexer keys the page tables say had to be read.
    pub indexer_bytes_expected: u64,
    /// Bytes of key/value records gathered.
    pub gather_bytes: u64,
}

/// The count sources of the stages of an attention sublayer (indices local
/// to its stage list, `0..sources`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttnSources {
    /// Pool buffers the stages were built for.
    pub buffers: usize,
    /// (source, full units) of the dense stages that always run.
    pub dense: Vec<(usize, u32)>,
    /// The same for the indexer query product.
    pub dense_qi: Vec<(usize, u32)>,
    src_rows: usize,
    src_pending: usize,
    src_chunks: usize,
    block_pages: u32,
    tile_cap: u32,
    chunk_cap: u32,
    src_tiles: Vec<usize>,
    /// The sieve in front of the exact scores, if the store keeps coarse copies.
    sieve: Option<sieve::SieveSources>,
    /// Number of sources.
    pub sources: usize,
}

/// What the host prepared for one pass (see [`AttnOp::prepare`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AttnPrepared {
    /// Live units per local count source.
    pub counts: Vec<u32>,
    /// Rows whose context exceeded `topk`.
    pub selecting: u32,
    /// Bytes of indexer keys the page tables say have to be read.
    pub indexer_bytes_expected: u64,
    /// Keys of them read as coarse copies ([`sieve`]).
    pub coarse_keys: u64,
    /// Bytes of key/value records gathered.
    pub gather_bytes: u64,
}

#[derive(Debug)]
struct Built {
    program: Program,
    tab: BufferId,
    src: AttnSources,
}

/// A recorded attention sublayer.
#[derive(Debug)]
pub struct AttnOp {
    spec: AttnSpec,
    layout: AttnLayout,
    cost: CostModel,
    act: BufferId,
    nw: BufferId,
    sc: BufferId,
    hist: BufferId,
    sel: BufferId,
    kvc: BufferId,
    part: BufferId,
    built: Option<Built>,
    /// Pages of context the programs are recorded for (`None`: all the
    /// store and the layout have room for).
    reach: Option<u32>,
}

impl AttnOp {
    /// Records later stages for passes over at most `pages` pages of all
    /// conversations together. The offsets and the kernels stay those of
    /// the full capacity; only what the planner must allow for shrinks, so
    /// a short conversation does not pay for the longest one.
    pub fn set_reach(&mut self, pages: Option<u32>) {
        self.reach = pages;
    }

    fn capped(&self, pages: u32) -> u32 {
        self.reach.map_or(pages, |r| r.clamp(1, pages))
    }

    /// Creates the work buffers and records the program for the current
    /// pool buffers of `store`.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        spec: AttnSpec,
        cost: &CostModel,
    ) -> Result<AttnOp> {
        let s = spec.shape;
        check_shape(&s)?;
        let st = store.shape();
        if st.key_dim != s.head_dim || st.idx_dim != s.idx_dim || st.max_rows < spec.stage {
            return Err(Error::Range("attention: store shape does not match".into()));
        }
        if !matches!(spec.stage, 1 | 2 | 3 | 4 | 8) {
            return Err(Error::Plan(format!(
                "row stage {} is not 1, 2, 3, 4 or 8",
                spec.stage
            )));
        }
        if spec.norms.len() != (2 * s.dim + 2 * s.idx_dim) as usize
            || !st.page_tokens.is_multiple_of(IDX_LS)
        {
            return Err(Error::Range(
                "attention: norms or page size do not match".into(),
            ));
        }
        let layout = AttnLayout {
            shape: s,
            page: st.page_tokens,
            max_pages: spec.max_context.div_ceil(st.page_tokens).max(1),
            stage: spec.stage,
            store: st.precision,
        };
        let rows = u64::from(spec.stage);
        let sizes = [
            u64::from(layout.act_words()),
            spec.norms.len() as u64,
            rows * u64::from(layout.scs()),
            u64::from(layout.hist_words()),
            rows * u64::from(s.topk),
            rows * u64::from(s.topk) * u64::from(layout.kvw()),
            rows * u64::from(layout.nb()) * u64::from(layout.ps()),
        ];
        let mut ids: Vec<BufferId> = Vec::new();
        for words in sizes {
            match gpu.create_buffer(words * 4) {
                Ok(b) => ids.push(b),
                Err(e) => {
                    for b in ids {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        gpu.write_f32(ids[1], 0, &spec.norms)?;
        let mut op = AttnOp {
            spec,
            layout,
            cost: *cost,
            act: ids[0],
            nw: ids[1],
            sc: ids[2],
            hist: ids[3],
            sel: ids[4],
            kvc: ids[5],
            part: ids[6],
            built: None,
            reach: None,
        };
        if let Err(e) = op.rebuild(gpu, kernels, arena, store) {
            op.free(gpu);
            return Err(e);
        }
        Ok(op)
    }

    /// Words of the table buffer for the current pool buffers of `store`.
    pub fn table_words(&self, store: &KvStore) -> u32 {
        self.layout.tl()
            + (store.buffers() as u32 * self.capped(store.shape().pages_per_buffer) + RMAX) * 4
            + if self.sieves(store) {
                let tiles = self.capped(store.shape().pages_per_buffer);
                sieve::table_words(store.buffers() as u32, tiles)
            } else {
                0
            }
    }

    /// Whether long rows go through the sieve ([`sieve`]).
    fn sieves(&self, store: &KvStore) -> bool {
        store.has_coarse() && sieve::fits(&self.layout)
    }

    /// Builds the stages of the sublayer up to the combination of the
    /// attention chunks (everything but the output projection) for a pass of
    /// at most `stage` rows, with `tab` as table buffer
    /// ([`AttnOp::table_words`]). Count sources are local (`0..sources`).
    /// The attention output (`A * Da` per row) is in [`AttnOp::mixed`].
    pub fn build_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        stage: u32,
        tab: BufferId,
    ) -> Result<(Vec<Stage>, AttnSources)> {
        let l = self.layout;
        let s = l.shape;
        let spec = &self.spec;
        let strict = spec.strict;
        let cost = self.cost;
        let nbuf = store.buffers();
        // Tiles per pool buffer and chunks per row of one pass.
        let ppb = self.capped(store.shape().pages_per_buffer);
        let chunks = self.capped(l.max_pages);
        if stage > spec.stage || !matches!(stage, 1 | 2 | 3 | 4 | 8) {
            return Err(Error::Plan(format!(
                "attention: row stage {stage} above the stage {} of the buffers",
                spec.stage
            )));
        }
        // The gather and the attention kernel a tuning chose by name (the same
        // bits, see `crate::variant8`).
        let fast = kernels.fast;

        let wide = fast.dattn_wide;
        let direct = (stage <= 4 || wide)
            && (1..=2).contains(&nbuf)
            // Packed: the second pool binding is that of the pending slots.
            && (!l.store.packed() || nbuf == 1)
            && s == AttnShape::NANO
            && l.page == 256
            && fast.dattn_direct;
        let quad = direct
            && (stage <= 2 || fast.dattn_wide_quad)
            && gpu.caps().max_shared_memory_size >= 29696
            && gpu.caps().max_work_group_invocations >= 256
            && gpu.caps().max_work_group_size[0] >= 256;

        let (gather_groups, gather_src, chunk_src) = if direct {
            let (map, chunk) = direct::sources(&l, strict)?;
            {
                let chunk = if quad && fast.attn_cast && direct::cast_fits(gpu.caps()) {
                    direct::cast(chunk)?
                } else if quad {
                    direct::quad(chunk)?
                } else {
                    chunk
                };
                let chunk = if quad && fast.attn_together {
                    direct::together(chunk)?
                } else {
                    chunk
                };
                (l.nb(), map, chunk)
            }
        } else {
            let (n, g) = crate::variant8::attn::gather_source(&l, strict, fast);
            (n, g, crate::variant8::attn::chunk_source(&l, strict, fast))
        };
        {
            let mut pipe = |gpu: &mut Gpu, id: String, src: String| build(gpu, kernels, &id, &src);
            let p_prep = pipe(
                gpu,
                AttnKernel::Prep.id(&l, strict),
                AttnKernel::Prep.glsl(&l, strict),
            )?;
            let p_post = pipe(
                gpu,
                AttnKernel::Post.id(&l, strict),
                AttnKernel::Post.glsl(&l, strict),
            )?;
            let p_gather = pipe(gpu, gather_src.id, gather_src.glsl)?;
            let p_chunk = pipe(gpu, chunk_src.id, chunk_src.glsl)?;
            let p_sum = pipe(
                gpu,
                AttnKernel::Sum.id(&l, strict),
                AttnKernel::Sum.glsl(&l, strict),
            )?;
            let (sid, score) =
                crate::indexer::stream::source(&AttnLayout { stage, ..l }, strict, false);
            let p_score = pipe(gpu, sid, score)?;
            let blocked = l.page == 256 && stage >= 2 && (stage <= 4 || wide) && fast.dattn_block;
            let block_pages = if blocked { 4 } else { 1 };
            let grid_rows = if blocked { stage } else { 1 };
            let mut select_pipe = |k| {
                let (id, glsl) = crate::indexer::block::source(k, &l, strict, blocked)?;
                pipe(gpu, id, glsl)
            };
            let p_hist = select_pipe(IdxKernel::Hist)?;
            let p_count = select_pipe(IdxKernel::Count)?;
            let p_compact = select_pipe(IdxKernel::Compact)?;

            let (act, nw, sc, hist, sel, kvc, part) = (
                self.act, self.nw, self.sc, self.hist, self.sel, self.kvc, self.part,
            );
            let mut stages: Vec<Stage> = Vec::new();
            let mut sources = 3u32; // 0 rows, 1 pending tiles, 2 chunks
            let (src_rows, src_pending, src_chunks) = (0usize, 1usize, 2usize);
            let work = |label: &str,
                        pipeline: PipelineId,
                        buffers: [BufferId; 5],
                        pc: [u32; PC_WORDS],
                        x_groups: u32,
                        max_units: u32,
                        spu: f64,
                        source: usize| {
                Stage::Work(Work {
                    label: label.to_string(),
                    pipeline,
                    buffers,
                    pc,
                    x_groups,
                    max_units,
                    seconds_per_unit: spu,
                    weight_bytes_per_unit: 0,
                    barrier_before: true,
                    count_source: source,
                })
            };
            let pcs = |vals: &[(usize, u32)]| {
                let mut pc = [0u32; PC_WORDS];
                for (i, v) in vals {
                    pc[*i] = *v;
                }
                pc
            };
            // 1. LayerNorm of the input.
            stages.push(work(
                "attn-prep",
                p_prep,
                [spec.x, act, nw, nw, nw],
                pcs(&[(1, spec.x_base), (2, s.dim)]),
                1,
                stage,
                0.0,
                src_rows,
            ));
            // 2. Projections.
            let w = spec.weights;
            let mut dense = dense_stages(
                gpu,
                kernels,
                arena,
                w.qkv,
                stage,
                spec.plan,
                strict,
                (spec.x, spec.x_base),
                (act, l.p1()),
                &cost,
                false,
                &mut sources,
                &mut stages,
            )?;
            dense.extend(dense_stages(
                gpu,
                kernels,
                arena,
                w.idx_kw,
                stage,
                spec.plan,
                strict,
                (spec.x, spec.x_base),
                (act, l.p2()),
                &cost,
                false,
                &mut sources,
                &mut stages,
            )?);
            let dense_qi = dense_stages(
                gpu,
                kernels,
                arena,
                w.idx_q,
                stage,
                spec.plan,
                strict,
                (act, 0),
                (act, l.qi()),
                &cost,
                true,
                &mut sources,
                &mut stages,
            )?;
            // 3. Pending slot, indexer key, head weights.
            stages.push(work(
                "attn-post",
                p_post,
                [act, store.pending_kv(), store.pending_idx(), nw, hist],
                pcs(&[]),
                1,
                stage,
                0.0,
                src_rows,
            ));
            // 4. Indexer.
            stages.push(Stage::Fill {
                buffer: hist,
                offset: 0,
                bytes: u64::from(l.th()) * 4,
                value: 0,
            });
            stages.push(Stage::Fill {
                buffer: hist,
                offset: u64::from(l.stat()) * 4,
                bytes: 16,
                value: 0,
            });
            let page_bytes = u64::from(l.page) * u64::from(l.irec()) * 4;
            let mut src_tiles = Vec::new();
            for b in 0..nbuf {
                let source = sources as usize;
                sources += 1;
                src_tiles.push(source);
                stages.push(work(
                    "idx-score",
                    p_score,
                    [store.idx_buffer(b), act, sc, hist, tab],
                    pcs(&[(1, l.tl() + b as u32 * ppb * 4), (2, 0)]),
                    l.page / IDX_LS,
                    ppb,
                    cost.seconds(page_bytes),
                    source,
                ));
            }
            stages.push(work(
                "idx-score pending",
                p_score,
                [store.pending_idx(), act, sc, hist, tab],
                pcs(&[(1, l.tl() + nbuf as u32 * ppb * 4), (2, 1)]),
                1,
                stage,
                0.0,
                src_pending,
            ));
            let on = self.sieves(store) && sieve::same_bits(gpu, kernels, &l, stage, strict)?;
            let sieve = if on {
                let first = sources;
                sources += 1 + 2 * nbuf as u32;
                let at = |i: usize| first as usize + 1 + i;
                Some(sieve::SieveSources {
                    table: l.tl() + (nbuf as u32 * ppb + RMAX) * 4,
                    src_rows: first as usize,
                    src_pack: (0..nbuf).map(at).collect(),
                    src_tiles: (nbuf..2 * nbuf).map(at).collect(),
                })
            } else {
                None
            };
            if let Some(v) = &sieve {
                use sieve::SieveKernel::{Coarse, Fine, Pack, Range, Threshold};
                let missing = || Error::Plan("attention: the store has no coarse copies".into());
                let most = store.coarse_state().ok_or_else(missing)?;
                let groups = l.page / IDX_LS;
                let mut add = |gpu: &mut Gpu,
                               kernel: sieve::SieveKernel,
                               buffers: [BufferId; 5],
                               p1: u32,
                               (x_groups, units, spu): (u32, u32, f64),
                               source: usize|
                 -> Result<()> {
                    let (id, glsl) = kernel.source(&l, stage, strict);
                    let p = build(gpu, kernels, &id, &glsl)?;
                    let pc = pcs(&[(1, p1)]);
                    stages.push(work(
                        "idx-sieve",
                        p,
                        buffers,
                        pc,
                        x_groups,
                        units,
                        spu,
                        source,
                    ));
                    Ok(())
                };
                let lists = v.table + nbuf as u32 * ppb * 4;
                let copies: Vec<BufferId> = (0..nbuf)
                    .map(|b| store.coarse_buffer(b).ok_or_else(missing))
                    .collect::<Result<_>>()?;
                for (b, copy) in copies.iter().enumerate() {
                    add(
                        gpu,
                        Pack,
                        [store.idx_buffer(b), *copy, most, tab, tab],
                        lists + b as u32 * sieve::PACK_CAP,
                        (groups, sieve::PACK_CAP.min(ppb), cost.seconds(page_bytes)),
                        v.src_pack[b],
                    )?;
                }
                let row = (1, stage, 0.0);
                add(gpu, Range, [act, hist, most, tab, tab], 0, row, v.src_rows)?;
                for (b, copy) in copies.iter().enumerate() {
                    add(
                        gpu,
                        Coarse,
                        [*copy, act, sc, hist, tab],
                        v.table + b as u32 * ppb * 4,
                        (groups, ppb, cost.seconds(sieve::copy_bytes(&l))),
                        v.src_tiles[b],
                    )?;
                }
                add(
                    gpu,
                    Threshold,
                    [hist, tab, tab, tab, tab],
                    0,
                    row,
                    v.src_rows,
                )?;
                // A page is read exactly here or by `idx-score`, never by both: its time is
                // allowed for there.
                for b in 0..nbuf {
                    add(
                        gpu,
                        Fine,
                        [store.idx_buffer(b), act, sc, hist, tab],
                        v.table + b as u32 * ppb * 4,
                        (1, ppb, 0.0),
                        v.src_tiles[b],
                    )?;
                }
            }
            let chunk_s = cost.seconds(u64::from(l.page * block_pages) * 4 * u64::from(stage));
            for level in [2u32, 3] {
                stages.push(work(
                    "idx-hist",
                    p_hist,
                    [sc, hist, tab, tab, tab],
                    pcs(&[(1, level)]),
                    grid_rows,
                    chunks.div_ceil(block_pages),
                    chunk_s,
                    src_chunks,
                ));
            }
            stages.push(work(
                "idx-count",
                p_count,
                [sc, hist, tab, tab, tab],
                pcs(&[]),
                grid_rows,
                chunks.div_ceil(block_pages),
                chunk_s,
                src_chunks,
            ));
            stages.push(work(
                "idx-compact",
                p_compact,
                [sc, hist, tab, sel, sel],
                pcs(&[]),
                grid_rows,
                chunks.div_ceil(block_pages),
                chunk_s,
                src_chunks,
            ));
            // 5. Gather, attention.
            let row_bytes = u64::from(s.topk) * u64::from(l.krec()) * 4;
            for b in 0..if direct { 0 } else { nbuf } {
                stages.push(work(
                    "attn-gather",
                    p_gather,
                    [store.kv_buffer(b), sel, tab, kvc, kvc],
                    pcs(&[(1, b as u32)]),
                    gather_groups,
                    stage,
                    cost.seconds(row_bytes),
                    src_rows,
                ));
            }
            stages.push(work(
                if direct {
                    "attn-address"
                } else {
                    "attn-gather pending"
                },
                p_gather,
                [store.pending_kv(), sel, tab, kvc, kvc],
                pcs(&[(1, u32::MAX)]),
                gather_groups,
                stage,
                0.0,
                src_rows,
            ));
            stages.push(work(
                "attn-chunk",
                p_chunk,
                if direct {
                    [
                        store.kv_buffer(0),
                        act,
                        part,
                        kvc,
                        if l.store.packed() {
                            store.pending_kv()
                        } else {
                            store.kv_buffer(nbuf - 1)
                        },
                    ]
                } else {
                    [kvc, act, part, tab, tab]
                },
                pcs(&[]),
                l.nb(),
                stage,
                cost.seconds(row_bytes),
                src_rows,
            ));
            stages.push(work(
                "attn-sum",
                p_sum,
                [part, act, tab, tab, tab],
                pcs(&[]),
                (s.heads * s.head_dim / 4).div_ceil(ATTN_LS),
                stage,
                0.0,
                src_rows,
            ));
            Ok((
                stages,
                AttnSources {
                    buffers: nbuf,
                    dense,
                    dense_qi,
                    src_rows,
                    src_pending,
                    src_chunks,
                    block_pages,
                    tile_cap: ppb,
                    chunk_cap: chunks,
                    src_tiles,
                    sieve,
                    sources: sources as usize,
                },
            ))
        }
    }

    fn rebuild(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
    ) -> Result<()> {
        if let Some(b) = self.built.take() {
            b.program.free(gpu);
            gpu.destroy_buffer(b.tab);
        }
        let l = self.layout;
        let spec = &self.spec;
        let tab = gpu.create_io_buffer(u64::from(self.table_words(store)) * 4)?;
        let result = (|| -> Result<Built> {
            let (mut stages, mut src) =
                self.build_stages(gpu, kernels, arena, store, spec.stage, tab)?;
            let mut sources = src.sources as u32;
            // 6. Output projection.
            src.dense.extend(dense_stages(
                gpu,
                kernels,
                arena,
                spec.weights.wo,
                spec.stage,
                spec.plan,
                spec.strict,
                (self.act, l.mx()),
                (spec.y, spec.y_base),
                &self.cost,
                true,
                &mut sources,
                &mut stages,
            )?);
            src.sources = sources as usize;
            let program = Program::build(gpu, &stages, self.cost.seconds_per_dispatch)?;
            Ok(Built { program, tab, src })
        })();
        match result {
            Ok(b) => {
                self.built = Some(b);
                Ok(())
            }
            Err(e) => {
                gpu.destroy_buffer(tab);
                Err(e)
            }
        }
    }

    /// The layout (offsets and constants) of this operation.
    pub fn layout(&self) -> &AttnLayout {
        &self.layout
    }

    /// Dispatches recorded for one pass (at capacity).
    pub fn dispatches(&self) -> usize {
        self.built
            .as_ref()
            .map_or(0, |b| b.program.plan.dispatches())
    }

    /// Submissions one pass makes.
    pub fn submissions(&self) -> usize {
        self.built
            .as_ref()
            .map_or(0, |b| b.program.plan.submissions.len())
    }

    /// Runs the sublayer for the rows of a pass. Afterwards the pending
    /// slot of every row holds its key, value and indexer key;
    /// [`KvStore::commit`] appends the accepted ones.
    pub fn run(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &mut KvStore,
        rows: &[StoreRow],
        mode: RunMode,
    ) -> Result<AttnPass> {
        if rows.len() > self.spec.stage as usize {
            return Err(Error::Range(format!(
                "attention: {} rows for row stage {}",
                rows.len(),
                self.spec.stage
            )));
        }
        if self
            .built
            .as_ref()
            .is_none_or(|b| b.src.buffers != store.buffers())
        {
            self.rebuild(gpu, kernels, arena, store)?;
        }
        let built = self
            .built
            .as_ref()
            .ok_or_else(|| Error::Plan("attention: not built".into()))?;
        let prep = self.prepare(gpu, store, rows, &built.src, built.tab)?;
        let live = rows.len() as u32;
        let stats = built.program.run(gpu, &prep.counts, live, mode)?;
        let keys_scored = self.keys_scored(gpu)?;
        let key_bytes = u64::from(self.layout.irec()) * 4;
        let sieved = self.sieved(gpu, store, prep.coarse_keys)?;
        Ok(AttnPass {
            stats,
            selecting: prep.selecting,
            keys_scored,
            indexer_bytes: keys_scored * key_bytes + sieved,
            indexer_bytes_expected: prep.indexer_bytes_expected + sieved,
            gather_bytes: prep.gather_bytes,
        })
    }

    /// Indexer keys the kernels of the last pass read (their own count).
    pub fn keys_scored(&self, gpu: &Gpu) -> Result<u64> {
        Ok(u64::from(
            gpu.read_u32(self.hist, u64::from(self.layout.stat()), 1)?[0],
        ))
    }

    /// Tells the store that the last pass has succeeded, with `coarse_keys` of
    /// [`AttnPrepared`]. Returns the bytes the sieve read: the copies, and the keys whose exact
    /// score was needed.
    pub fn sieved(&self, gpu: &Gpu, store: &mut KvStore, coarse_keys: u64) -> Result<u64> {
        let fine = if coarse_keys > 0 {
            gpu.read_u32(self.hist, u64::from(self.layout.stat()) + 1, 1)?[0]
        } else {
            0
        };
        store.coarse_ran(gpu, coarse_keys, fine.into())?;
        let l = &self.layout;
        Ok(coarse_keys * sieve::copy_bytes(l) / u64::from(l.page)
            + u64::from(fine) * u64::from(l.irec()) * 4)
    }

    /// The attention output (`A * Da` words per row, before the output
    /// projection): buffer and word offset.
    pub fn mixed(&self) -> (BufferId, u32) {
        (self.act, self.layout.mx())
    }

    /// Plans a pass in `store` and writes the table buffer `tab` of stages
    /// built by [`AttnOp::build_stages`] for the current pool buffers.
    /// Returns the live units per local count source.
    pub fn prepare(
        &self,
        gpu: &mut Gpu,
        store: &mut KvStore,
        rows: &[StoreRow],
        src: &AttnSources,
        tab: BufferId,
    ) -> Result<AttnPrepared> {
        if src.buffers != store.buffers() {
            return Err(Error::Plan(
                "attention: the stages were built for other pool buffers".into(),
            ));
        }
        let pass: PassLayout = store.plan_pass(rows)?.clone();
        let l = self.layout;
        let s = l.shape;
        let ppb = src.tile_cap;
        let live = rows.len() as u32;
        if pass.groups.len() > GMAX as usize {
            return Err(Error::Range(
                "attention: too many conversations in a pass".into(),
            ));
        }
        // Row records, page tables and tiles; only what this pass uses is
        // written (the capacity of a long context is far larger).
        let mut table = vec![0u32; l.pg() as usize];
        let mut parts: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut selecting = 0u32;
        let mut chunks = 0u32;
        let mut gather_bytes = 0u64;
        let mut select_mask = vec![0u32; pass.groups.len()];
        for (r, row) in pass.rows.iter().enumerate() {
            let n = row.context();
            if n > l.scs() {
                return Err(Error::Range(format!(
                    "attention: context of {n} tokens exceeds the capacity {}",
                    l.scs()
                )));
            }
            if row.path.len() > RMAX as usize {
                return Err(Error::Range(format!(
                    "attention: row {r} has {} pending ancestors, at most {RMAX}",
                    row.path.len()
                )));
            }
            let select = n > s.topk;
            let at = r * 16;
            table[at] = row.group;
            table[at + 1] = row.committed;
            table[at + 2] = row.path.len() as u32;
            table[at + 3] = u32::from(select);
            table[at + 4] = n.min(s.topk);
            table[at + 5] = n;
            table[at + 6] = r as u32;
            for (i, slot) in row.path.iter().enumerate() {
                table[at + 8 + i] = *slot;
            }
            if select {
                selecting += 1;
                chunks = chunks.max(n.div_ceil(l.page));
                select_mask[row.group as usize] |= 1 << r;
            }
            gather_bytes += u64::from(n.min(s.topk)) * u64::from(l.krec()) * 4;
        }
        // Page tables and tiles. A page that several conversations share at
        // the same place becomes one tile for all their rows.
        let mut tiles: Vec<BTreeMap<(u32, u32, u32), u32>> = vec![BTreeMap::new(); src.buffers];
        let mut sieved = sieve::Sieved::new(src.sieve.is_some(), store, src.buffers);
        for (g, group) in pass.groups.iter().enumerate() {
            let mut list = Vec::with_capacity(group.pages.len() * 2);
            let through =
                select_mask[g] != 0 && sieved.takes(store, &group.pages, group.committed, s.topk);
            for (p, page) in group.pages.iter().enumerate() {
                let first = p as u32 * l.page;
                if first >= group.committed {
                    break;
                }
                let (buf, slot) = store.locate(*page);
                list.extend([buf, slot * store.shape().kv_page_words()]);
                if select_mask[g] != 0 {
                    let count = l.page.min(group.committed - first);
                    if count == l.page {
                        if through && sieved.tile(store, *page, first, select_mask[g]) {
                            store.check_copied(gpu, *page)?;
                            continue;
                        }
                        sieved.want(store, *page, group.committed);
                    }
                    *tiles[buf as usize].entry((slot, first, count)).or_insert(0) |= select_mask[g];
                }
            }
            parts.push((l.pg() + g as u32 * l.max_pages * 2, list));
        }
        let mut counts = vec![0u32; src.sources];
        counts[src.src_rows] = live;
        counts[src.src_chunks] = chunks.div_ceil(src.block_pages);
        counts[src.src_pending] = if selecting > 0 { live } else { 0 };
        for (source, units) in &src.dense {
            counts[*source] = *units;
        }
        for (source, units) in &src.dense_qi {
            counts[*source] = if selecting > 0 { *units } else { 0 };
        }
        let most = tiles.iter().map(BTreeMap::len).max().unwrap_or(0);
        if chunks > src.chunk_cap || most.max(sieved.most_tiles()) > src.tile_cap as usize {
            return Err(Error::Plan(
                "attention: the stages were built for a shorter context".into(),
            ));
        }
        let mut expected = 0u64;
        for (b, list) in tiles.iter().enumerate() {
            let mut out = Vec::with_capacity(list.len() * 4);
            for ((slot, first, count), mask) in list {
                out.extend([slot * store.shape().idx_page_words(), *count, *first, *mask]);
                expected += u64::from(*count);
            }
            parts.push((l.tl() + b as u32 * ppb * 4, out));
            counts[src.src_tiles[b]] = list.len() as u32;
        }
        let mut pending = vec![0u32; (RMAX * 4) as usize];
        for (r, row) in pass.rows.iter().enumerate() {
            if row.context() > s.topk {
                pending[r * 4 + 1] = row.path.len() as u32;
                pending[r * 4 + 2] = row.committed;
                pending[r * 4 + 3] = 1 << r;
                expected += row.path.len() as u64;
            }
        }
        parts.push((l.tl() + src.buffers as u32 * ppb * 4, pending));
        let coarse_keys = sieved.keys;
        if let Some(v) = &src.sieve {
            parts.extend(sieved.finish(v, ppb, live, &mut counts));
        }
        gpu.write_u32(tab, 0, &table)?;
        for (at, words) in &parts {
            gpu.write_u32(tab, u64::from(*at), words)?;
        }
        let key_bytes = u64::from(l.irec()) * 4;
        Ok(AttnPrepared {
            counts,
            selecting,
            indexer_bytes_expected: expected * key_bytes,
            coarse_keys,
            gather_bytes,
        })
    }

    /// The positions row `row` of the last pass attended over (`n` is its
    /// context length).
    pub fn read_selection(&self, gpu: &Gpu, row: u32, n: u32) -> Result<Vec<u32>> {
        let k = self.layout.shape.topk;
        if n <= k {
            return Ok((0..n).collect());
        }
        gpu.read_u32(self.sel, u64::from(row) * u64::from(k), k as usize)
    }

    /// The indexer scores of row `row` of the last pass (valid if the row
    /// selected).
    pub fn read_scores(&self, gpu: &Gpu, row: u32, n: u32) -> Result<Vec<f32>> {
        gpu.read_f32(
            self.sc,
            u64::from(row) * u64::from(self.layout.scs()),
            n as usize,
        )
    }

    /// The attention output of row `row` before the output projection.
    pub fn read_mixed(&self, gpu: &Gpu, row: u32) -> Result<Vec<f32>> {
        let s = self.layout.shape;
        let n = s.heads * s.head_dim;
        gpu.read_f32(self.act, u64::from(self.layout.mx() + row * n), n as usize)
    }

    /// Releases the recording and the work buffers.
    pub fn free(mut self, gpu: &mut Gpu) {
        if let Some(b) = self.built.take() {
            b.program.free(gpu);
            gpu.destroy_buffer(b.tab);
        }
        for b in [
            self.act, self.nw, self.sc, self.hist, self.sel, self.kvc, self.part,
        ] {
            gpu.destroy_buffer(b);
        }
    }
}

/// The sublayer for one row on the host, in the order of the kernels (the
/// twin [`moe_twin::attn::reference`] applied to packed weights).
/// `ctx_k`, `ctx_v`, `ctx_ki` hold the rows of the earlier positions.
pub fn reference(
    w: &AttnWeights,
    shape: &AttnShape,
    plan: RowPlan,
    a: &[f32],
    ctx_k: &[f32],
    ctx_v: &[f32],
    ctx_ki: &[f32],
) -> RefRow {
    moe_twin::attn::reference(&w.matrices(), shape, plan, a, ctx_k, ctx_v, ctx_ki)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_are_generated_and_layout_is_aligned() {
        let l = AttnLayout {
            shape: AttnShape::NANO,
            page: 256,
            max_pages: 1024,
            stage: 4,
            store: StorePrecision::F32,
        };
        check_shape(&AttnShape::NANO).unwrap();
        assert_eq!(l.p1() % 4, 0);
        assert_eq!(l.qi() % 4, 0);
        assert_eq!(l.mx() % 4, 0);
        for k in [
            AttnKernel::Prep,
            AttnKernel::Post,
            AttnKernel::Gather,
            AttnKernel::Chunk,
            AttnKernel::Sum,
        ] {
            let src = k.glsl(&l, true);
            assert!(src.starts_with("#version 450") && src.contains(&k.id(&l, true)));
            assert!(!src.contains("__LN__"));
        }
        for k in [
            IdxKernel::Score,
            IdxKernel::Hist,
            IdxKernel::Count,
            IdxKernel::Compact,
        ] {
            assert!(!k.glsl(&l, true).contains("__SCAN__"));
        }
    }
}
