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
//! idx-score ... idx-compact                           only if a row selects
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
use crate::indexer::{IDX_LS, IdxKernel, select_reference};
use crate::kernelgen::{DenseKey, KernelKey, RowPlan, WeightFormat, def, header};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, PassLayout, StoreRow};
use crate::mathfn;
use crate::pack::{PackedMatrix, ScaleData, dense_reference};
use crate::seq::{Program, Stage, Work};
use std::collections::BTreeMap;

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

/// Sizes of a sparse-attention layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape {
    /// Model width `d`.
    pub dim: u32,
    /// Query heads `A` (at most 16).
    pub heads: u32,
    /// Head width `Da` (a multiple of 256).
    pub head_dim: u32,
    /// Indexer heads `I` (a multiple of 4, at most 8).
    pub idx_heads: u32,
    /// Indexer head width `Di` (a multiple of 4).
    pub idx_dim: u32,
    /// Positions the indexer keeps (a multiple of 64).
    pub topk: u32,
    /// Epsilon of the indexer LayerNorms.
    pub idx_eps: f32,
}

impl AttnShape {
    /// The shape of Mistral 5 Nano.
    pub const NANO: AttnShape = AttnShape {
        dim: 3072,
        heads: 16,
        head_dim: 256,
        idx_heads: 4,
        idx_dim: 128,
        topk: 2048,
        idx_eps: 1e-6,
    };

    fn check(&self) -> Result<()> {
        let ok = self.dim.is_multiple_of(32)
            && self.dim > 0
            && (1..=16).contains(&self.heads)
            && self.head_dim > 0
            && self.head_dim.is_multiple_of(4 * ATTN_LS)
            && (4..=8).contains(&self.idx_heads)
            && self.idx_heads.is_multiple_of(4)
            && self.idx_dim > 0
            && self.idx_dim.is_multiple_of(32)
            && self.topk > 0
            && self.topk.is_multiple_of(ATTN_LS)
            && (self.heads * self.head_dim).is_multiple_of(32);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "attention shape not supported: {self:?}"
            )))
        }
    }

    /// `1 / sqrt(Da)`.
    pub fn inv_root(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// `(I * Di)^(-1/2)`.
    pub fn omega_scale(&self) -> f32 {
        1.0 / ((self.idx_heads * self.idx_dim) as f32).sqrt()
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

    /// Short name for kernel keys.
    pub fn name(&self) -> String {
        let s = &self.shape;
        format!(
            "d{}-a{}x{}-i{}x{}-k{}-e{:08x}-p{}x{}",
            s.dim,
            s.heads,
            s.head_dim,
            s.idx_heads,
            s.idx_dim,
            s.topk,
            s.idx_eps.to_bits(),
            self.page,
            self.max_pages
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
            AttnKernel::Post => {
                s.push_str(&mathfn::glsl());
                s.push_str(LN_SHARED);
                s.push_str(&POST.replace("__LN__", LN_BODY));
            }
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
    PackedMatrix::pack(
        WeightFormat::FP8,
        rows,
        cols,
        &wide,
        &ScaleData::E8m0(scales.to_vec()),
    )
}

/// Packs values that are exactly representable in bfloat16 (row-major).
pub fn pack_bf16(rows: u32, cols: u32, values: &[f32]) -> Result<PackedMatrix> {
    if values.iter().any(|v| v.to_bits() & 0xffff != 0) {
        return Err(Error::Range(
            "pack_bf16: a value is not a bfloat16 number".into(),
        ));
    }
    let codes: Vec<u16> = values.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    PackedMatrix::pack(WeightFormat::BF16, rows, cols, &codes, &ScaleData::None)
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
    let key = KernelKey::Dense(DenseKey {
        format: m.format,
        cols: m.cols,
        rows: stage,
        plan,
        strict,
    });
    let pipeline = kernels.pipeline(gpu, &key)?;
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
    let rows_per_unit = plan.rows_per_unit();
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
            label: format!("{} rows {}..", key.id(), seg.first_unit),
            pipeline,
            buffers: [arena.buffer(seg.chunk), x.0, y.0, y.0, y.0],
            pc,
            x_groups: plan.grid_width,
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

#[derive(Debug)]
struct Built {
    program: Program,
    tab: BufferId,
    buffers: usize,
    /// (source, full units) of the dense stages that always run.
    dense: Vec<(usize, u32)>,
    /// The same for the indexer query product.
    dense_qi: Vec<(usize, u32)>,
    src_rows: usize,
    src_pending: usize,
    src_chunks: usize,
    src_tiles: Vec<usize>,
    sources: usize,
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
}

impl AttnOp {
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
        s.check()?;
        let st = store.shape();
        if st.key_dim != s.head_dim || st.idx_dim != s.idx_dim || st.max_rows < spec.stage {
            return Err(Error::Range("attention: store shape does not match".into()));
        }
        if !matches!(spec.stage, 1 | 2 | 4 | 8) {
            return Err(Error::Plan(format!(
                "row stage {} is not 1, 2, 4 or 8",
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
        };
        if let Err(e) = op.rebuild(gpu, kernels, arena, store) {
            op.free(gpu);
            return Err(e);
        }
        Ok(op)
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
        let s = l.shape;
        let spec = &self.spec;
        let strict = spec.strict;
        let cost = self.cost;
        let nbuf = store.buffers();
        let ppb = store.shape().pages_per_buffer;
        let tab_words = l.tl() + (nbuf as u32 * ppb + RMAX) * 4;
        let tab = gpu.create_io_buffer(u64::from(tab_words) * 4)?;
        let result = (|| -> Result<Built> {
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
            let p_gather = pipe(
                gpu,
                AttnKernel::Gather.id(&l, strict),
                AttnKernel::Gather.glsl(&l, strict),
            )?;
            let p_chunk = pipe(
                gpu,
                AttnKernel::Chunk.id(&l, strict),
                AttnKernel::Chunk.glsl(&l, strict),
            )?;
            let p_sum = pipe(
                gpu,
                AttnKernel::Sum.id(&l, strict),
                AttnKernel::Sum.glsl(&l, strict),
            )?;
            let p_score = pipe(
                gpu,
                IdxKernel::Score.id(&l, strict),
                IdxKernel::Score.glsl(&l, strict),
            )?;
            let p_hist = pipe(
                gpu,
                IdxKernel::Hist.id(&l, strict),
                IdxKernel::Hist.glsl(&l, strict),
            )?;
            let p_count = pipe(
                gpu,
                IdxKernel::Count.id(&l, strict),
                IdxKernel::Count.glsl(&l, strict),
            )?;
            let p_compact = pipe(
                gpu,
                IdxKernel::Compact.id(&l, strict),
                IdxKernel::Compact.glsl(&l, strict),
            )?;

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
                spec.stage,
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
                spec.stage,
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
                spec.stage,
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
                spec.stage,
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
                spec.stage,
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
            let page_bytes = u64::from(l.page) * u64::from(s.idx_dim) * 4;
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
                spec.stage,
                0.0,
                src_pending,
            ));
            let chunk_s = cost.seconds(u64::from(l.page) * 4 * u64::from(spec.stage));
            for level in [2u32, 3] {
                stages.push(work(
                    "idx-hist",
                    p_hist,
                    [sc, hist, tab, tab, tab],
                    pcs(&[(1, level)]),
                    1,
                    l.max_pages,
                    chunk_s,
                    src_chunks,
                ));
            }
            stages.push(work(
                "idx-count",
                p_count,
                [sc, hist, tab, tab, tab],
                pcs(&[]),
                1,
                l.max_pages,
                chunk_s,
                src_chunks,
            ));
            stages.push(work(
                "idx-compact",
                p_compact,
                [sc, hist, tab, sel, sel],
                pcs(&[]),
                1,
                l.max_pages,
                chunk_s,
                src_chunks,
            ));
            // 5. Gather, attention.
            let row_bytes = u64::from(s.topk) * u64::from(l.kvw()) * 4;
            for b in 0..nbuf {
                stages.push(work(
                    "attn-gather",
                    p_gather,
                    [store.kv_buffer(b), sel, tab, kvc, kvc],
                    pcs(&[(1, b as u32)]),
                    l.nb(),
                    spec.stage,
                    cost.seconds(row_bytes),
                    src_rows,
                ));
            }
            stages.push(work(
                "attn-gather pending",
                p_gather,
                [store.pending_kv(), sel, tab, kvc, kvc],
                pcs(&[(1, u32::MAX)]),
                l.nb(),
                spec.stage,
                0.0,
                src_rows,
            ));
            stages.push(work(
                "attn-chunk",
                p_chunk,
                [kvc, act, part, tab, tab],
                pcs(&[]),
                l.nb(),
                spec.stage,
                cost.seconds(row_bytes),
                src_rows,
            ));
            stages.push(work(
                "attn-sum",
                p_sum,
                [part, act, tab, tab, tab],
                pcs(&[]),
                (s.heads * s.head_dim / 4).div_ceil(ATTN_LS),
                spec.stage,
                0.0,
                src_rows,
            ));
            // 6. Output projection.
            dense.extend(dense_stages(
                gpu,
                kernels,
                arena,
                w.wo,
                spec.stage,
                spec.plan,
                strict,
                (act, l.mx()),
                (spec.y, spec.y_base),
                &cost,
                true,
                &mut sources,
                &mut stages,
            )?);
            let program = Program::build(gpu, &stages, cost.seconds_per_dispatch)?;
            Ok(Built {
                program,
                tab,
                buffers: nbuf,
                dense,
                dense_qi,
                src_rows,
                src_pending,
                src_chunks,
                src_tiles,
                sources: sources as usize,
            })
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
            .is_none_or(|b| b.buffers != store.buffers())
        {
            self.rebuild(gpu, kernels, arena, store)?;
        }
        let pass: PassLayout = store.plan_pass(rows)?.clone();
        let l = self.layout;
        let s = l.shape;
        let built = self
            .built
            .as_ref()
            .ok_or_else(|| Error::Plan("attention: not built".into()))?;
        let ppb = store.shape().pages_per_buffer;
        let live = rows.len() as u32;
        if pass.groups.len() > GMAX as usize {
            return Err(Error::Range(
                "attention: too many conversations in a pass".into(),
            ));
        }
        let mut table = vec![0u32; (l.tl() + (built.buffers as u32 * ppb + RMAX) * 4) as usize];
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
            gather_bytes += u64::from(n.min(s.topk)) * u64::from(l.kvw()) * 4;
        }
        // Page tables and tiles. A page that several conversations share at
        // the same place becomes one tile for all their rows.
        let mut tiles: Vec<BTreeMap<(u32, u32, u32), u32>> = vec![BTreeMap::new(); built.buffers];
        for (g, group) in pass.groups.iter().enumerate() {
            for (p, page) in group.pages.iter().enumerate() {
                let first = p as u32 * l.page;
                if first >= group.committed {
                    break;
                }
                let (buf, slot) = store.locate(*page);
                let at = (l.pg() + (g as u32 * l.max_pages + p as u32) * 2) as usize;
                table[at] = buf;
                table[at + 1] = slot * store.shape().kv_page_words();
                if select_mask[g] != 0 {
                    let count = l.page.min(group.committed - first);
                    *tiles[buf as usize].entry((slot, first, count)).or_insert(0) |= select_mask[g];
                }
            }
        }
        let mut counts = vec![0u32; built.sources];
        counts[built.src_rows] = live;
        counts[built.src_chunks] = chunks;
        counts[built.src_pending] = if selecting > 0 { live } else { 0 };
        for (source, units) in &built.dense {
            counts[*source] = *units;
        }
        for (source, units) in &built.dense_qi {
            counts[*source] = if selecting > 0 { *units } else { 0 };
        }
        let mut expected = 0u64;
        for (b, list) in tiles.iter().enumerate() {
            let base = (l.tl() + b as u32 * ppb * 4) as usize;
            for (i, ((slot, first, count), mask)) in list.iter().enumerate() {
                let at = base + i * 4;
                table[at] = slot * store.shape().idx_page_words();
                table[at + 1] = *count;
                table[at + 2] = *first;
                table[at + 3] = *mask;
                expected += u64::from(*count);
            }
            counts[built.src_tiles[b]] = list.len() as u32;
        }
        let pend = (l.tl() + built.buffers as u32 * ppb * 4) as usize;
        for (r, row) in pass.rows.iter().enumerate() {
            if row.context() > s.topk {
                table[pend + r * 4 + 1] = row.path.len() as u32;
                table[pend + r * 4 + 2] = row.committed;
                table[pend + r * 4 + 3] = 1 << r;
                expected += row.path.len() as u64;
            }
        }
        gpu.write_u32(built.tab, 0, &table)?;
        let stats = built.program.run(gpu, &counts, live, mode)?;
        let keys_scored = u64::from(gpu.read_u32(self.hist, u64::from(l.stat()), 1)?[0]);
        let key_bytes = u64::from(s.idx_dim) * 4;
        Ok(AttnPass {
            stats,
            selecting,
            keys_scored,
            indexer_bytes: keys_scored * key_bytes,
            indexer_bytes_expected: expected * key_bytes,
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

/// Sum of 64 partial sums by the pairwise tree of the kernels.
fn tree64(p: &mut [f32; 64]) -> f32 {
    let mut st = 32;
    while st > 0 {
        for l in 0..st {
            p[l] += p[l + st];
        }
        st /= 2;
    }
    p[0]
}

/// LayerNorm in the order of the kernels.
pub fn layer_norm_ref(x: &[f32], gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let inv_n = 1.0 / x.len() as f32;
    let mut p = [0f32; 64];
    for (i, v) in x.iter().enumerate() {
        p[i % 64] += v;
    }
    let mean = tree64(&mut p) * inv_n;
    let mut p = [0f32; 64];
    for (i, v) in x.iter().enumerate() {
        let d = v - mean;
        p[i % 64] += d * d;
    }
    let var = tree64(&mut p) * inv_n;
    let scale = mathfn::rsqrt(var + eps);
    x.iter()
        .zip(gain.iter().zip(bias))
        .map(|(v, (g, b))| (v - mean) * scale * g + b)
        .collect()
}

/// Dot product with four interleaved partial sums, `(s0 + s1) + (s2 + s3)`.
pub fn dot4(a: &[f32], b: &[f32]) -> f32 {
    let mut t = [0f32; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for i in 0..4 {
            t[i] += x[i] * y[i];
        }
    }
    (t[0] + t[1]) + (t[2] + t[3])
}

/// Indexer score of one key in the order of the kernel.
pub fn score_ref(qi: &[f32], omega: &[f32], key: &[f32]) -> f32 {
    let di = key.len();
    let mut score = 0f32;
    for (h, w) in omega.iter().enumerate() {
        score += w * dot4(&qi[h * di..(h + 1) * di], key).max(0.0);
    }
    if score == 0.0 { 0.0 } else { score }
}

/// Attention over the selected records in the order of the kernels:
/// `keys` and `values` hold the selected rows in ascending position.
pub fn mix_ref(shape: &AttnShape, q: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let (ah, da) = (shape.heads as usize, shape.head_dim as usize);
    let j = keys.len() / da;
    let inv_root = shape.inv_root();
    let nb = j.div_ceil(64);
    let mut out = vec![0f32; ah * da];
    for h in 0..ah {
        let qh = &q[h * da..(h + 1) * da];
        let mut peaks = Vec::with_capacity(nb);
        let mut sums = Vec::with_capacity(nb);
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(nb);
        for b in 0..nb {
            let cnt = 64.min(j - b * 64);
            let logits: Vec<f32> = (0..cnt)
                .map(|i| dot4(qh, &keys[(b * 64 + i) * da..][..da]) * inv_root)
                .collect();
            let peak = logits.iter().copied().fold(-3.0e38f32, f32::max);
            let mut w = [0f32; 64];
            for (i, l) in logits.iter().enumerate() {
                w[i] = mathfn::exp(l - peak);
            }
            let mut tree = w;
            let sum = tree64(&mut tree);
            let mut part = vec![0f32; da];
            for (i, wi) in w.iter().enumerate().take(cnt) {
                let v = &values[(b * 64 + i) * da..][..da];
                for (p, x) in part.iter_mut().zip(v) {
                    *p += wi * x;
                }
            }
            peaks.push(peak);
            sums.push(sum);
            parts.push(part);
        }
        let peak = peaks.iter().copied().fold(-3.0e38f32, f32::max);
        let mut num = vec![0f32; da];
        let mut den = 0f32;
        for b in 0..nb {
            let f = mathfn::exp(peaks[b] - peak);
            for (n, p) in num.iter_mut().zip(&parts[b]) {
                *n += f * p;
            }
            den += f * sums[b];
        }
        let rc = mathfn::recip(den);
        for (o, n) in out[h * da..(h + 1) * da].iter_mut().zip(&num) {
            *o = n * rc;
        }
    }
    out
}

/// What the reference computes for one row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RefRow {
    /// Sublayer output (`d`).
    pub m: Vec<f32>,
    /// Attention output before the output projection (`A * Da`).
    pub mixed: Vec<f32>,
    /// Key of this token.
    pub k: Vec<f32>,
    /// Value of this token.
    pub v: Vec<f32>,
    /// Indexer key of this token.
    pub ki: Vec<f32>,
    /// Positions attended over, ascending.
    pub selection: Vec<u32>,
    /// Indexer scores of all positions (empty if nothing had to be selected).
    pub scores: Vec<f32>,
}

/// The sublayer for one row on the host, in the order of the kernels.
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
    let (d, ah, da) = (
        shape.dim as usize,
        shape.heads as usize,
        shape.head_dim as usize,
    );
    let (ih, di) = (shape.idx_heads as usize, shape.idx_dim as usize);
    let topk = shape.topk as usize;
    let p1 = dense_reference(&w.qkv, plan, a, 1).values;
    let q = &p1[..ah * da];
    let k = p1[ah * da..(ah + 1) * da].to_vec();
    let v = p1[(ah + 1) * da..].to_vec();
    let p2 = dense_reference(&w.idx_kw, plan, a, 1).values;
    let nw = &w.norms;
    let ki = layer_norm_ref(
        &p2[..di],
        &nw[2 * d..2 * d + di],
        &nw[2 * d + di..],
        shape.idx_eps,
    );
    let before = ctx_k.len() / da;
    let n = before + 1;
    let key_of = |s: usize| {
        if s < before {
            &ctx_ki[s * di..(s + 1) * di]
        } else {
            &ki[..]
        }
    };
    let mut scores = Vec::new();
    let selection: Vec<u32> = if n <= topk {
        (0..n as u32).collect()
    } else {
        let xq = layer_norm_ref(a, &nw[..d], &nw[d..2 * d], shape.idx_eps);
        let qi = dense_reference(&w.idx_q, plan, &xq, 1).values;
        let scale = shape.omega_scale();
        let omega: Vec<f32> = p2[di..di + ih].iter().map(|x| x * scale).collect();
        scores = (0..n).map(|s| score_ref(&qi, &omega, key_of(s))).collect();
        select_reference(&scores, topk)
    };
    let mut keys = Vec::with_capacity(selection.len() * da);
    let mut values = Vec::with_capacity(selection.len() * da);
    for s in &selection {
        let s = *s as usize;
        if s < before {
            keys.extend_from_slice(&ctx_k[s * da..(s + 1) * da]);
            values.extend_from_slice(&ctx_v[s * da..(s + 1) * da]);
        } else {
            keys.extend_from_slice(&k);
            values.extend_from_slice(&v);
        }
    }
    let mixed = mix_ref(shape, q, &keys, &values);
    let m = dense_reference(&w.wo, plan, &mixed, 1).values;
    RefRow {
        m,
        mixed,
        k,
        v,
        ki,
        selection,
        scores,
    }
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
        };
        AttnShape::NANO.check().unwrap();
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

    #[test]
    fn reference_blocks_agree_with_plain_formulas() {
        let x: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.25)
            .collect();
        let g = vec![1.5f32; 128];
        let b = vec![0.25f32; 128];
        let y = layer_norm_ref(&x, &g, &b, 1e-6);
        let mean = x.iter().sum::<f32>() / 128.0;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 128.0;
        for (yi, xi) in y.iter().zip(&x) {
            let want = (xi - mean) / (var + 1e-6).sqrt() * 1.5 + 0.25;
            assert!((yi - want).abs() < 1e-5, "{yi} {want}");
        }
        // One head, three records: softmax-weighted mean of the values.
        let shape = AttnShape {
            heads: 1,
            ..AttnShape::NANO
        };
        let q: Vec<f32> = (0..256).map(|i| (i % 7) as f32 * 0.1).collect();
        let keys: Vec<f32> = (0..768)
            .map(|i| ((i * 13) % 11) as f32 * 0.05 - 0.2)
            .collect();
        let values: Vec<f32> = (0..768).map(|i| (i % 5) as f32).collect();
        let out = mix_ref(&shape, &q, &keys, &values);
        let logits: Vec<f32> = (0..3)
            .map(|j| {
                q.iter()
                    .zip(&keys[j * 256..])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / 16.0
            })
            .collect();
        let z: f32 = logits.iter().map(|l| l.exp()).sum();
        for e in 0..256 {
            let want: f32 = (0..3)
                .map(|j| logits[j].exp() / z * values[j * 256 + e])
                .sum();
            assert!((out[e] - want).abs() < 1e-4, "{} {want}", out[e]);
        }
        assert_eq!(score_ref(&[1.0; 8], &[-1.0, 1.0], &[0.0; 4]).to_bits(), 0);
    }
}
