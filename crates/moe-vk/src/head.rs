//! Output head as a stage of its own, with exchangeable methods behind one
//! interface ([`Head::sample`]):
//!
//! * [`HeadMethod::Full`]: logits of the whole vocabulary from the output
//!   matrix as stored. The caller takes whole logit rows ([`Head::logits`],
//!   [`Head::read_logits`]) or lets the device draw the token.
//! * Drawing on the device: `argmax(logit / T + noise)` with the keyed noise
//!   of `moe-sample`, bit for bit, for greedy decoding, temperature, `top_k`
//!   and `min_p`. Only the chosen token (and a few status words) return to
//!   the host. Log-probabilities and unscreened non-greedy nucleus draws need host logits
//!   ([`Fallback::LogitsToCpu`]).
//! * [`HeadMethod::Presorted`]: a lower-resolution copy of the matrix gives
//!   proven bounds per token; only the tokens that can still win are
//!   computed exactly. The result is the token of the full method in every
//!   case; if the candidates do not fit, the stage falls back to it.
//! * [`HeadMethod::Shortlist`]: exact logits of a given list of tokens only.
//!   This is the cheap **draft** head: an approximation by construction
//!   (the best token may be outside the list), to be used for drafts that
//!   are verified afterwards. [`DraftHead`] keeps the list and the fall-back
//!   rule.
//!
//! How the draw stays exact: all methods end in the same resolver kernel,
//! which applies the definition of the sampler to a candidate list with
//! exact logits (rank for `top_k`, threshold for `min_p`, noisy maximum, in
//! emulated binary64). The preceding kernels only have to guarantee that
//! the list is a superset of what the bound rules of `moe-sample::bound`
//! require; they work with conservative `f32` bounds of the scores.
//!
//! Summation of a logit: eight lanes per matrix row over its blocks of 32
//! columns, pairwise tree. The same code computes whole rows and listed
//! rows, so a logit has the same bits whichever method produced it.

use crate::arena::Arena;
use crate::attn::{MatRef, build, dense_stages};
use crate::counters::PassStats;
use crate::device::{BufferId, Cmd, Gpu, GridSrc, PC_WORDS, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::kernelgen::{
    Code, DECODE_FUNCTIONS, RowPlan, Scale, WeightFormat, decoder, def, header, stage_ok,
};
use crate::kernels::{CostModel, Kernels};
use crate::mathfn;
use crate::mathfn_attn::{KEY_COUNT, NoiseKeys, det_ln, glsl_noise, gumbel_tables};
use crate::pack::{PackedMatrix, ScaleData};
use crate::seq::{Program, Stage, Work};
use std::collections::BTreeSet;

#[path = "dlist.rs"]
mod dlist;
pub use dlist::DraftGroup;
pub(crate) use dlist::{PANEL_SIZES, panel_bytes, shared_panel_bytes};
#[path = "draft_draw.rs"]
mod draft_draw;
#[path = "head_keep.rs"]
pub mod keep;
#[path = "head_screen.rs"]
pub mod screen;

/// Lanes per workgroup of the head kernels.
pub const HEAD_LS: u32 = 64;
/// Lanes that share one matrix row (fixed: part of the summation order).
pub const HEAD_LPR: u32 = moe_twin::head::LANES_PER_ROW;
/// Workgroups per unit of the full product.
const HEAD_GW: u32 = 16;
/// Tokens per group of the scan kernels (64 lanes of 64 tokens).
const GROUP_TOKENS: u32 = 4096;
/// Words of the row parameters.
const RP_WORDS: u32 = 32;
/// Relative slack of the `f32` score bounds (`2^-19`).
const SLACK: f32 = 1.907_348_6e-6;
/// Marker for "no token".
pub const NO_TOKEN: u32 = u32::MAX;

/// Constants and offsets of the head kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeadLayout {
    /// Vocabulary size.
    pub vocab: u32,
    /// Model width.
    pub dim: u32,
    /// Candidate capacity per row (a multiple of 64).
    pub cap: u32,
    /// Rows the buffers are sized for.
    pub stage: u32,
}

impl HeadLayout {
    fn groups(&self) -> u32 {
        self.vocab.div_ceil(GROUP_TOKENS)
    }
    fn chunks(&self) -> u32 {
        self.groups() * HEAD_LS
    }
    fn gf(&self) -> u32 {
        0
    }
    fn lm(&self) -> u32 {
        self.stage * self.groups() * 8
    }
    fn fk(&self) -> u32 {
        self.lm() + self.stage * self.chunks()
    }
    fn cnt(&self) -> u32 {
        self.fk() + self.stage * 2
    }
    fn cl(&self) -> u32 {
        self.cnt() + self.stage * 2
    }
    fn ex(&self) -> u32 {
        self.cl() + self.stage * self.cap
    }
    fn res(&self) -> u32 {
        self.ex() + self.stage * self.cap
    }
    fn fl_words(&self) -> u32 {
        self.res() + self.stage * 8
    }
    fn rp(&self) -> u32 {
        2 * KEY_COUNT as u32
    }
    fn name(&self) -> String {
        format!(
            "v{}-d{}-c{}-r{}",
            self.vocab, self.dim, self.cap, self.stage
        )
    }
    fn defines(&self) -> String {
        let mut o = String::new();
        for (name, v) in [
            ("VOCAB", self.vocab),
            ("DIM", self.dim),
            ("CAP", self.cap),
            ("GROUPS", self.groups()),
            ("CHUNKS", self.chunks()),
            ("GF", self.gf()),
            ("LM", self.lm()),
            ("FK", self.fk()),
            ("CNT", self.cnt()),
            ("CL", self.cl()),
            ("EX", self.ex()),
            ("RES", self.res()),
            ("RP", self.rp()),
            ("KEYS", KEY_COUNT as u32),
        ] {
            def(&mut o, name, v);
        }
        o.push_str(&format!(
            "#define SLACK uintBitsToFloat(0x{:08x}u)\n#define NEG_INF uintBitsToFloat(0xff800000u)\n#define NONE 0xFFFFFFFFu\n",
            SLACK.to_bits()
        ));
        o
    }
}

/// The kernels of the head stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadKernel {
    /// Exact logits: all rows of the matrix (`list == false`) or the rows
    /// named in the candidate list.
    Logits {
        /// Format of the matrix.
        format: WeightFormat,
        /// Row stage (ignored for listed rows).
        rows: u32,
        /// Listed rows instead of all.
        list: bool,
    },
    /// Floors from lower bounds, per group of tokens.
    Floor,
    /// Floor of the `k`-th largest logit.
    Kth,
    /// Candidates and the sum of the weights.
    Cand,
    /// The sampler on the candidate list.
    Resolve,
    /// Test probe of the emulated arithmetic.
    Probe,
}

impl HeadKernel {
    /// Cache key.
    pub fn id(&self, l: &HeadLayout, strict: bool) -> String {
        let s = if strict { "strict" } else { "fast" };
        match self {
            HeadKernel::Logits { format, rows, list } => format!(
                "head-logits/{}/{}/r{}/{}/{s}",
                format.name(),
                l.name(),
                if *list { 1 } else { *rows },
                if *list { "list" } else { "all" }
            ),
            HeadKernel::Floor => format!("head-floor/{}/{s}", l.name()),
            HeadKernel::Kth => format!("head-kth/{}/{s}", l.name()),
            HeadKernel::Cand => format!("head-cand/{}/{s}", l.name()),
            HeadKernel::Resolve => format!("head-resolve/{}/{s}", l.name()),
            HeadKernel::Probe => "head-probe".to_string(),
        }
    }

    /// The two scans with their logits copied into shared memory first; the
    /// other kernels have no such form.
    pub fn copied_source(&self, l: &HeadLayout, strict: bool) -> Result<(String, String)> {
        let body = match self {
            HeadKernel::Floor => FLOOR_BODY,
            HeadKernel::Cand => CAND_BODY,
            _ => return Err(Error::Plan("head: only a scan has a copied form".into())),
        };
        let id = format!("{}/copy", self.id(l, strict));
        let mut s = header(HEAD_LS, strict, &id);
        s.push_str(&l.defines());
        s.push_str(&mathfn::glsl());
        s.push_str(&glsl_noise());
        s.push_str(&copied(SCAN_COMMON, body)?);
        Ok((id, s))
    }

    /// GLSL source.
    pub fn glsl(&self, l: &HeadLayout, strict: bool) -> Result<String> {
        let mut s = header(HEAD_LS, strict, &self.id(l, strict));
        s.push_str(&l.defines());
        match self {
            HeadKernel::Logits { format, rows, list } => {
                if !*list {
                    stage_ok(*rows)?;
                }
                if l.dim == 0 || !l.dim.is_multiple_of(32) {
                    return Err(Error::Plan("head: width must be a multiple of 32".into()));
                }
                def(&mut s, "R", if *list { 1 } else { *rows });
                def(&mut s, "LIST", u32::from(*list));
                def(&mut s, "NBLK", l.dim / 32);
                def(&mut s, "BITS", format.bits());
                def(&mut s, "CODE_WORDS", format.code_words(l.dim));
                def(&mut s, "ROW_WORDS", format.row_words(l.dim));
                def(&mut s, "LPR", HEAD_LPR);
                def(&mut s, "GW", HEAD_GW);
                def(&mut s, "AHEAD", 1);
                s.push_str(LOGITS_BUFFERS);
                s.push_str(DECODE_FUNCTIONS);
                s.push_str(&decoder(*format));
                s.push_str(LOGITS_BODY);
            }
            HeadKernel::Floor => {
                s.push_str(&mathfn::glsl());
                s.push_str(&glsl_noise());
                s.push_str(SCAN_COMMON);
                s.push_str(&FLOOR_BODY.replace("__HNORM__", HNORM));
            }
            HeadKernel::Kth => s.push_str(KTH_BODY),
            HeadKernel::Cand => {
                s.push_str(&mathfn::glsl());
                s.push_str(&glsl_noise());
                s.push_str(SCAN_COMMON);
                s.push_str(&CAND_BODY.replace("__HNORM__", HNORM));
            }
            HeadKernel::Resolve => {
                def(&mut s, "CAPL", l.cap / HEAD_LS);
                s.push_str(&mathfn::glsl());
                s.push_str(&glsl_noise());
                s.push_str(RESOLVE_BODY);
            }
            HeadKernel::Probe => {
                s.push_str(&glsl_noise());
                s.push_str(PROBE_BODY);
            }
        }
        Ok(s)
    }
}

const LOGITS_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) buffer B3 { uint y[]; } Y;
"#;

/// All rows (`LIST == 0`): unit = `GW` workgroups of `LS / LPR` matrix rows;
/// p1 rows of the segment, p2 weight base, p4 x base, p5 x row stride, p6
/// output base, p7 output row stride, p8 first row of the segment.
///
/// Listed rows (`LIST == 1`): unit = one row of the pass, x = position in
/// its candidate list; binding 3 is the scan buffer with list and results.
const LOGITS_BODY: &str = r#"
#if LPR > 1
shared float sh[LS * R];
#endif
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint q = lane & (LPR - 1u);
    uint sub = lane / LPR;
    uint xb[R];
#if LIST == 0
    uint unit = FIRST + gl_WorkGroupID.y;
    uint row = (unit * GW + gl_WorkGroupID.x) * (LS / LPR) + sub;
    bool live = row < pc.p[1];
    uint m = max(LIVE, 1u);
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
#else
    uint r = FIRST + gl_WorkGroupID.y;
    uint idx = gl_WorkGroupID.x * (LS / LPR) + sub;
    bool live = idx < min(Y.y[CNT + r * 2u], CAP);
    uint tok = live ? Y.y[CL + r * CAP + idx] : 0u;
    live = live && tok >= pc.p[8] && tok - pc.p[8] < pc.p[1];
    uint row = tok - pc.p[8];
    xb[0] = (pc.p[4] + r * pc.p[5]) >> 2u;
#endif
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    if (live) {
        uint cb = pc.p[2] + row * ROW_WORDS;
        uint sb = cb + CODE_WORDS;
        for (uint k = q; k < NBLK; k += LPR) {
            for (uint i = 0u; i < BITS; i++) blk[i] = W.w[cb + k * BITS + i];
            float sc = BLOCK_SCALE(sb, k);
            PREC vec4 t[R];
            for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
            for (uint j = 0u; j < 8u; j++) {
                vec4 v = DEC4(0u, j);
                for (uint n = 0u; n < R; n++) {
                    PREC vec4 prod = v * X.x[xb[n] + k * 8u + j];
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
#if LPR > 1
    uint so = sub * LPR;
    for (uint n = 0u; n < R; n++) sh[(so + q) * R + n] = acc[n];
    barrier();
    for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
        if (q < s) {
            for (uint n = 0u; n < R; n++) sh[(so + q) * R + n] += sh[(so + q + s) * R + n];
        }
        barrier();
    }
    if (q != 0u || !live) return;
    for (uint n = 0u; n < R; n++) acc[n] = sh[so * R + n];
#else
    if (!live) return;
#endif
#if LIST == 0
    for (uint n = 0u; n < R; n++) {
        if (n < m) Y.y[pc.p[6] + n * pc.p[7] + pc.p[8] + row] = floatBitsToUint(acc[n]);
    }
#else
    Y.y[EX + r * CAP + idx] = floatBitsToUint(acc[0]);
#endif
}
"#;

/// Buffers of the scan kernels and the bounds of a token.
///
/// p1 = 1: the logits are exact (bounds equal them); 0: the logits are the
/// product with the low-resolution copy, binding 2 holds the error term per
/// token and binding 3 the hidden rows. p2 hidden base, p3 hidden row stride.
const SCAN_COMMON: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float l[]; } LOG;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float e[]; } EPS;
layout(std430, set = 0, binding = 3) readonly buffer B3 { float x[]; } X;
layout(std430, set = 0, binding = 4) buffer B4 { uint f[]; } FL;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } TAB;
shared float shf[LS];
shared float sha[LS];
shared float shb[LS];
shared float shc[LS];
shared float shd[LS];
shared uint shn[LS];
// Lower and upper bound of the logit of token t in row r. hm bounds the
// norm of the hidden state from above.
void bounds(uint r, uint t, float hm, out float lo, out float up) {
    float l = LOG.l[r * VOCAB + t];
    if (pc.p[1] != 0u) { lo = l; up = l; return; }
    PREC float er = EPS.e[t] * hm;
    PREC float sl = (abs(l) + er) * SLACK;
    PREC float u0 = l + er;
    PREC float u1 = u0 + sl;
    PREC float d0 = l - er;
    PREC float d1 = d0 - sl;
    lo = d1;
    up = u1;
}
"#;

/// Upper bound of the Euclidean norm of the hidden state of row `r`.
const HNORM: &str = r#"
    float hm = 0.0;
    if (pc.p[1] == 0u) {
        PREC float a2 = 0.0;
        uint xb = pc.p[2] + r * pc.p[3];
        for (uint i = lane; i < DIM; i += LS) {
            PREC float sq = X.x[xb + i] * X.x[xb + i];
            a2 += sq;
        }
        shf[lane] = a2;
        barrier();
        for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
            if (lane < st) shf[lane] += shf[lane + st];
            barrier();
        }
        float ss = shf[0];
        barrier();
        PREC float root = ss * det_rsqrt(max(ss, 1.0e-30));
        PREC float grown = root * 1.001;
        hm = ss < 1.0e-30 ? 1.0e-15 : grown;
    }
"#;

/// Unit = (row, group of 4096 tokens). Per group: largest lower bound,
/// largest upper bound, the best lower score with the lower bound of its
/// token, the number of infinite bounds; per lane (64 tokens) the largest
/// lower bound.
/// Copies the logits of the group into shared memory, so that a load
/// instruction covers neighbouring words; the 65-word stride spreads the lanes
/// over the banks when each reads its own 64 tokens in the old order.
const SCAN_COPY: &str = r#"
    for (uint i = 0u; i < 64u; i += 8u) {
        float got[8];
        for (uint j = 0u; j < 8u; j++) {
            uint t = g * 4096u + (i + j) * 64u + lane;
            got[j] = t < VOCAB ? LOG.l[r * VOCAB + t] : 0.0;
        }
        for (uint j = 0u; j < 8u; j++) near[(i + j) * 65u + lane] = got[j];
    }
    barrier();
"#;

/// A scan reading its logits from [`SCAN_COPY`].
fn copied(common: &str, body: &str) -> Result<String> {
    let edit = |s: &str, old: &str, new: &str| -> Result<String> {
        if s.matches(old).count() != 1 {
            return Err(Error::Plan(format!("head scan: missing anchor {old}")));
        }
        Ok(s.replacen(old, new, 1))
    };
    let common = edit(
        common,
        "shared float shf[LS];",
        "shared float near[65 * 64];\nshared float shf[LS];",
    )?;
    let common = edit(
        &common,
        "float l = LOG.l[r * VOCAB + t];",
        "float l = near[((t >> 6u) & 63u) * 65u + (t & 63u)];",
    )?;
    let mut body = edit(
        body,
        "\n__HNORM__\n",
        &format!("\n{SCAN_COPY}\n__HNORM__\n"),
    )?;
    let again = "LOG.l[r * VOCAB + t] - F";
    if body.contains(again) {
        body = edit(&body, again, "near[lane * 65u + i] - F")?;
    }
    Ok(common + &body.replace("__HNORM__", HNORM))
}

const FLOOR_BODY: &str = r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint r = unit / GROUPS;
    uint g = unit % GROUPS;
    uint rp = RP + r * 32u;
    uint flags = TAB.t[rp];
__HNORM__
    float inv_t = uintBitsToFloat(TAB.t[rp + 2u]);
    uvec2 ck = uvec2(TAB.t[rp + 8u], TAB.t[rp + 9u]);
    uvec2 fk = uvec2(TAB.t[rp + 10u], TAB.t[rp + 11u]);
    bool noisy = (flags & 3u) == 0u;
    float fmax = NEG_INF;
    float umax = NEG_INF;
    float best = NEG_INF;
    float bestl = NEG_INF;
    uint infc = 0u;
    if ((flags & 8u) == 0u) {
        for (uint i = 0u; i < 64u; i++) {
            uint t = g * 4096u + lane * 64u + i;
            if (t >= VOCAB) break;
            float lo, up;
            bounds(r, t, hm, lo, up);
            if (up > 3.0e38) infc++;
            if (lo > fmax) fmax = lo;
            if (up > umax) umax = up;
            if (noisy && lo > -3.0e38) {
                PREC float zf = lo * inv_t;
                float gl = uintBitsToFloat(TAB.t[gumbel_key(noise_bits_hi(ck, fk, t))]);
                PREC float s0 = zf + gl;
                PREC float s1 = s0 - (abs(zf) + abs(gl)) * SLACK;
                if (s1 > best) { best = s1; bestl = lo; }
            }
        }
    }
    FL.f[LM + r * CHUNKS + g * 64u + lane] = floatBitsToUint(fmax);
    sha[lane] = fmax;
    shb[lane] = umax;
    shc[lane] = best;
    shd[lane] = bestl;
    shn[lane] = infc;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            if (sha[lane + st] > sha[lane]) sha[lane] = sha[lane + st];
            if (shb[lane + st] > shb[lane]) shb[lane] = shb[lane + st];
            if (shc[lane + st] > shc[lane]) { shc[lane] = shc[lane + st]; shd[lane] = shd[lane + st]; }
            shn[lane] += shn[lane + st];
        }
        barrier();
    }
    if (lane == 0u) {
        uint o = GF + (r * GROUPS + g) * 8u;
        FL.f[o] = floatBitsToUint(sha[0]);
        FL.f[o + 1u] = floatBitsToUint(shb[0]);
        FL.f[o + 2u] = floatBitsToUint(shc[0]);
        FL.f[o + 3u] = floatBitsToUint(shd[0]);
        FL.f[o + 4u] = shn[0];
    }
}
"#;

/// Unit = (row, group); one lane per chunk of 64 tokens. The chunk whose
/// largest lower bound has rank `k` among all chunks gives the floor of the
/// `k`-th largest logit: `k` different tokens are at least that large.
const KTH_BODY: &str = r#"
layout(std430, set = 0, binding = 4) buffer B4 { uint f[]; } FL;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } TAB;
void main() {
    uint unit = FIRST + gl_WorkGroupID.y;
    uint r = unit / GROUPS;
    uint c = (unit % GROUPS) * 64u + gl_LocalInvocationID.x;
    uint rp = RP + r * 32u;
    if ((TAB.t[rp] & 10u) != 2u) return;
    uint k = TAB.t[rp + 1u];
    float v = uintBitsToFloat(FL.f[LM + r * CHUNKS + c]);
    if (!(v > -3.0e38)) return;
    uint rank = 0u;
    for (uint o = 0u; o < CHUNKS; o++) {
        float w = uintBitsToFloat(FL.f[LM + r * CHUNKS + o]);
        if (w > v || (w == v && o < c)) rank++;
    }
    if (rank + 1u == k) {
        FL.f[FK + r * 2u] = floatBitsToUint(v);
        FL.f[FK + r * 2u + 1u] = 1u;
    }
}
"#;

/// Unit = (row, group). Appends every token that can still be the result
/// to the candidate list of its row and sums `exp(logit - floor)`.
const CAND_BODY: &str = r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint r = unit / GROUPS;
    uint g = unit % GROUPS;
    uint rp = RP + r * 32u;
    uint flags = TAB.t[rp];
    if ((flags & 8u) != 0u) return;
__HNORM__
    float f = NEG_INF;
    float u = NEG_INF;
    for (uint q = lane; q < GROUPS; q += LS) {
        uint o = GF + (r * GROUPS + q) * 8u;
        f = max(f, uintBitsToFloat(FL.f[o]));
        u = max(u, uintBitsToFloat(FL.f[o + 1u]));
    }
    sha[lane] = f;
    shb[lane] = u;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            sha[lane] = max(sha[lane], sha[lane + st]);
            shb[lane] = max(shb[lane], shb[lane + st]);
        }
        barrier();
    }
    float F = sha[0];
    float U = shb[0];
    barrier();
    bool greedy = (flags & 1u) != 0u;
    bool topk = (flags & 2u) != 0u;
    bool minp = (flags & 4u) != 0u;
    float inv_t = uintBitsToFloat(TAB.t[rp + 2u]);
    float lnm = uintBitsToFloat(TAB.t[rp + 3u]);
    uvec2 ck = uvec2(TAB.t[rp + 8u], TAB.t[rp + 9u]);
    uvec2 fk = uvec2(TAB.t[rp + 10u], TAB.t[rp + 11u]);
    // Highest and lowest value the min_p threshold can still have.
    PREC float tu0 = U * inv_t;
    PREC float tu1 = tu0 + lnm;
    PREC float theta_hi = tu1 + (abs(tu0) + abs(lnm)) * SLACK;
    PREC float tl0 = F * inv_t;
    PREC float tl1 = tl0 + lnm;
    PREC float theta_lo = tl1 - (abs(tl0) + abs(lnm)) * SLACK;
    // Score floor: best lower score of a token that is certain to be kept.
    float s = NEG_INF;
    for (uint q = lane; q < GROUPS; q += LS) {
        uint o = GF + (r * GROUPS + q) * 8u;
        float b = uintBitsToFloat(FL.f[o + 2u]);
        bool certain = true;
        if (minp) {
            PREC float z = uintBitsToFloat(FL.f[o + 3u]) * inv_t;
            PREC float zz = z - abs(z) * SLACK;
            certain = zz >= theta_hi;
        }
        if (certain && b > s) s = b;
    }
    shc[lane] = s;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) shc[lane] = max(shc[lane], shc[lane + st]);
        barrier();
    }
    float S = shc[0];
    barrier();
    float kth = FL.f[FK + r * 2u + 1u] != 0u ? uintBitsToFloat(FL.f[FK + r * 2u]) : NEG_INF;
    PREC float acc = 0.0;
    for (uint i = 0u; i < 64u; i++) {
        uint t = g * 4096u + lane * 64u + i;
        if (t >= VOCAB) break;
        float lo, up;
        bounds(r, t, hm, lo, up);
        if (!(up > -3.0e38)) continue;
        bool cand;
        if (greedy) cand = up >= F;
        else if (topk) cand = up >= kth;
        else {
            cand = minp && up >= F;
            if (!cand) {
                PREC float zu = up * inv_t;
                PREC float zm = zu + abs(zu) * SLACK;
                if (!minp || zm >= theta_lo) {
                    float gh = uintBitsToFloat(TAB.t[KEYS + gumbel_key(noise_bits_hi(ck, fk, t))]);
                    PREC float s0 = zu + gh;
                    PREC float s1 = s0 + (abs(zu) + abs(gh)) * SLACK;
                    cand = s1 >= S;
                }
            }
        }
        if (cand) {
            uint idx = atomicAdd(FL.f[CNT + r * 2u], 1u);
            if (idx < CAP) FL.f[CL + r * CAP + idx] = t;
        }
        PREC float df = LOG.l[r * VOCAB + t] - F;
        if (df < 80.0) acc += det_exp(df);
    }
    shf[lane] = acc;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) shf[lane] += shf[lane + st];
        barrier();
    }
    if (lane == 0u) FL.f[GF + (r * GROUPS + g) * 8u + 5u] = floatBitsToUint(shf[0]);
}
"#;

/// Unit = one row, one workgroup. The definition of the sampler on the
/// candidate list. p1 = 0: exact logits are read from the logit rows by
/// token id; 1: from the list results. p2 = 0: weight sum from the scan; 1:
/// over the candidates. p3 = 1: the scan counted infinite bounds.
///
/// Result per row (8 words): token, status (1 list overflow, 2 infinite
/// logit, 4 nothing to draw from, 8 row skipped), candidates, exact
/// scores evaluated, confidence, score (binary64, low and high word),
/// largest logit.
const RESOLVE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float l[]; } LOG;
layout(std430, set = 0, binding = 4) buffer B4 { uint f[]; } FL;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } TAB;
shared float she[LS];
shared uint shi[LS];
shared uint shn[LS];
shared float shs[LS];
shared uint sx[LS];
shared uint sy[LS];
shared uint sw[LS];
shared float swe[LS];
shared float shf[LS];
shared float shg[LS];
float cand_e(uint r, uint j) {
    if (pc.p[1] == 0u) return LOG.l[r * VOCAB + FL.f[CL + r * CAP + j]];
    return uintBitsToFloat(FL.f[EX + r * CAP + j]);
}
bool usable(float e) { return e > -3.0e38 && e < 3.0e38; }
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    uint rp = RP + r * 32u;
    uint flags = TAB.t[rp];
    uint total = FL.f[CNT + r * 2u];
    uint n = min(total, CAP);
    uint status = total > CAP ? 1u : 0u;
    uint ro = RES + r * 8u;
    if ((flags & 8u) != 0u) {
        if (lane == 0u) { FL.f[ro] = NONE; FL.f[ro + 1u] = 8u; FL.f[ro + 2u] = 0u; FL.f[ro + 3u] = 0u; }
        return;
    }
    // 1. Largest logit, lowest id among equals.
    float be = NEG_INF;
    uint bi = NONE;
    uint inf = 0u;
    for (uint j = lane; j < n; j += LS) {
        float e = cand_e(r, j);
        if (e > 3.0e38) inf++;
        if (!usable(e)) continue;
        uint id = FL.f[CL + r * CAP + j];
        if (e > be || (e == be && id < bi)) { be = e; bi = id; }
    }
    if (pc.p[3] != 0u) {
        for (uint q = lane; q < GROUPS; q += LS) inf += FL.f[GF + (r * GROUPS + q) * 8u + 4u];
    }
    she[lane] = be;
    shi[lane] = bi;
    shn[lane] = inf;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            if (she[lane + st] > she[lane] || (she[lane + st] == she[lane] && shi[lane + st] < shi[lane])) {
                she[lane] = she[lane + st];
                shi[lane] = shi[lane + st];
            }
            shn[lane] += shn[lane + st];
        }
        barrier();
    }
    float emax = she[0];
    uint amax = shi[0];
    if (shn[0] != 0u) status |= 2u;
    if (amax == NONE) status |= 4u;
    barrier();
    bool greedy = (flags & 1u) != 0u;
    bool topk = (flags & 2u) != 0u;
    bool minp = (flags & 4u) != 0u;
    bool draw = !greedy && status == 0u;
    uint k = TAB.t[rp + 1u];
    float invf = uintBitsToFloat(TAB.t[rp + 2u]);
    uvec2 inv_t = uvec2(TAB.t[rp + 4u], TAB.t[rp + 5u]);
    uvec2 lnm = uvec2(TAB.t[rp + 6u], TAB.t[rp + 7u]);
    uvec2 ck = uvec2(TAB.t[rp + 8u], TAB.t[rp + 9u]);
    uvec2 fk = uvec2(TAB.t[rp + 10u], TAB.t[rp + 11u]);
    // 2. to 4. Rank filter, threshold filter, conservative score bounds.
    bool keep[CAPL];
    float hi[CAPL];
    uvec2 zz[CAPL];
    float lo_best = NEG_INF;
    if (draw) {
        uvec2 theta = sf_add(sf_mul(sf_from_f32(emax), inv_t), lnm);
        for (uint q = 0u; q * LS + lane < n; q++) {
            uint j = q * LS + lane;
            keep[q] = false;
            float e = cand_e(r, j);
            if (!usable(e)) continue;
            uint id = FL.f[CL + r * CAP + j];
            if (topk) {
                uint rank = 0u;
                for (uint i = 0u; i < n && rank < k; i++) {
                    float ei = cand_e(r, i);
                    if (!usable(ei)) continue;
                    if (ei > e || (ei == e && FL.f[CL + r * CAP + i] < id)) rank++;
                }
                if (rank >= k) continue;
            }
            uvec2 z = sf_mul(sf_from_f32(e), inv_t);
            if (minp && sf_cmp(z, theta) < 0) continue;
            keep[q] = true;
            zz[q] = z;
            uint key = gumbel_key(noise_bits_hi(ck, fk, id));
            PREC float zf = e * invf;
            float gl = uintBitsToFloat(TAB.t[key]);
            float gh = uintBitsToFloat(TAB.t[KEYS + key]);
            PREC float l0 = zf + gl;
            PREC float l1 = l0 - (abs(zf) + abs(gl)) * SLACK;
            PREC float h0 = zf + gh;
            PREC float h1 = h0 + (abs(zf) + abs(gh)) * SLACK;
            hi[q] = h1;
            if (l1 > lo_best) lo_best = l1;
        }
    }
    shs[lane] = lo_best;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) shs[lane] = max(shs[lane], shs[lane + st]);
        barrier();
    }
    float L = shs[0];
    barrier();
    // 5. Exact noisy maximum over what is left.
    uvec2 bs = uvec2(0u);
    uint bw = NONE;
    float bwe = 0.0;
    uint evaluated = 0u;
    if (draw) {
        for (uint q = 0u; q * LS + lane < n; q++) {
            if (!keep[q] || !(hi[q] >= L)) continue;
            uint j = q * LS + lane;
            uint id = FL.f[CL + r * CAP + j];
            uvec2 sc = sf_add(zz[q], gumbel_from_bits(noise_bits(ck, fk, id)));
            evaluated++;
            int c = bw == NONE ? 1 : sf_cmp(sc, bs);
            if (c > 0 || (c == 0 && id < bw)) { bs = sc; bw = id; bwe = cand_e(r, j); }
        }
    }
    sx[lane] = bs.x;
    sy[lane] = bs.y;
    sw[lane] = bw;
    swe[lane] = bwe;
    shn[lane] = evaluated;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) {
            uint ow = sw[lane + st];
            if (ow != NONE) {
                int c = sw[lane] == NONE ? 1 : sf_cmp(uvec2(sx[lane + st], sy[lane + st]), uvec2(sx[lane], sy[lane]));
                if (c > 0 || (c == 0 && ow < sw[lane])) {
                    sx[lane] = sx[lane + st];
                    sy[lane] = sy[lane + st];
                    sw[lane] = ow;
                    swe[lane] = swe[lane + st];
                }
            }
            shn[lane] += shn[lane + st];
        }
        barrier();
    }
    // Confidence: weight of the token over the weight of everything seen.
    PREC float wsum = 0.0;
    float refv = NEG_INF;
    if (pc.p[2] == 0u) {
        for (uint q = lane; q < GROUPS; q += LS) {
            uint o = GF + (r * GROUPS + q) * 8u;
            wsum += uintBitsToFloat(FL.f[o + 5u]);
            refv = max(refv, uintBitsToFloat(FL.f[o]));
        }
    } else {
        refv = emax;
        for (uint j = lane; j < n; j += LS) {
            float e = cand_e(r, j);
            if (usable(e)) { PREC float df = e - emax; wsum += det_exp(df); }
        }
    }
    shf[lane] = wsum;
    shg[lane] = refv;
    barrier();
    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
        if (lane < st) { shf[lane] += shf[lane + st]; shg[lane] = max(shg[lane], shg[lane + st]); }
        barrier();
    }
    if (lane == 0u) {
        uint tok = greedy ? amax : sw[0];
        float te = greedy ? emax : swe[0];
        uvec2 score = greedy ? sf_from_f32(emax) : uvec2(sx[0], sy[0]);
        if (status != 0u) tok = NONE;
        float conf = 0.0;
        if (tok != NONE && shf[0] > 1.0e-30) {
            PREC float df = te - shg[0];
            PREC float cf = det_exp(min(df, 80.0)) * det_recip(shf[0]);
            conf = cf;
        }
        FL.f[ro] = tok;
        FL.f[ro + 1u] = status;
        FL.f[ro + 2u] = total;
        FL.f[ro + 3u] = shn[0];
        FL.f[ro + 4u] = floatBitsToUint(conf);
        FL.f[ro + 5u] = score.x;
        FL.f[ro + 6u] = score.y;
        FL.f[ro + 7u] = floatBitsToUint(emax);
    }
}
"#;

/// Probe of the emulated arithmetic. Records of 8 words in, 8 words out.
/// Kind 0: noise bits and Gumbel variate of a token (in: kind, token,
/// coarse key, fine key). Kind 1: sum, product, quotient and comparison of
/// two binary64 values (in: kind, 0, a, b). Kind 2: widening of a float
/// and conversion of a 64-bit integer (in: kind, float bits, integer).
const PROBE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint i[]; } IN;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { uint o[]; } OUT;
void main() {
    uint n = gl_GlobalInvocationID.x;
    if (n >= pc.p[1]) return;
    uint b = n * 8u;
    uint kind = IN.i[b];
    uvec2 a = uvec2(IN.i[b + 2u], IN.i[b + 3u]);
    uvec2 c = uvec2(IN.i[b + 4u], IN.i[b + 5u]);
    uvec2 r0 = uvec2(0u), r1 = uvec2(0u), r2 = uvec2(0u), r3 = uvec2(0u);
    if (kind == 0u) {
        r0 = noise_bits(a, c, IN.i[b + 1u]);
        r1 = gumbel_from_bits(r0);
        r2 = uvec2(gumbel_key(r0.y), noise_bits_hi(a, c, IN.i[b + 1u]));
    } else if (kind == 1u) {
        r0 = sf_add(a, c);
        r1 = sf_mul(a, c);
        r2 = sf_div(a, c);
        r3 = uvec2(uint(sf_cmp(a, c) + 1), 0u);
    } else {
        r0 = sf_from_f32(uintBitsToFloat(IN.i[b + 1u]));
        r1 = sf_from_u64(a);
    }
    OUT.o[b] = r0.x; OUT.o[b + 1u] = r0.y;
    OUT.o[b + 2u] = r1.x; OUT.o[b + 3u] = r1.y;
    OUT.o[b + 4u] = r2.x; OUT.o[b + 5u] = r2.y;
    OUT.o[b + 6u] = r3.x; OUT.o[b + 7u] = r3.y;
}
"#;

/// Runs the probe kernel over records of eight words (see the kernel).
pub fn probe(gpu: &mut Gpu, kernels: &mut Kernels, records: &[u32]) -> Result<Vec<u32>> {
    let l = HeadLayout {
        vocab: 64,
        dim: 32,
        cap: 64,
        stage: 1,
    };
    let n = (records.len() / 8) as u32;
    let pipeline = build(
        gpu,
        kernels,
        &HeadKernel::Probe.id(&l, true),
        &HeadKernel::Probe.glsl(&l, true)?,
    )?;
    let input = gpu.create_io_buffer(records.len() as u64 * 4)?;
    let output = gpu.create_io_buffer(records.len() as u64 * 4)?;
    gpu.write_u32(input, 0, records)?;
    let mut pc = [0u32; PC_WORDS];
    pc[1] = n;
    let r = gpu.run_once(&[vec![Cmd::Dispatch {
        pipeline,
        buffers: [input, input, output, output, output, output],
        pc,
        grid: GridSrc::Fixed([n.div_ceil(HEAD_LS).max(1), 1, 1]),
    }]]);
    let out = r.and_then(|_| gpu.read_u32(output, 0, records.len()));
    gpu.destroy_buffer(input);
    gpu.destroy_buffer(output);
    out
}

pub use moe_twin::head::{HeadRef, decode_bf16};

/// The low-resolution copy of the output matrix with its error terms.
#[derive(Debug, Clone, PartialEq)]
pub struct Presort {
    /// Integer codes with one `f32` scale per 32 columns.
    pub lowres: PackedMatrix,
    /// Per token: `|exact logit - low-resolution logit| <= eps * |h|`, where
    /// both logits are the values the kernels compute in `f32`.
    pub eps: Vec<f32>,
}

impl Presort {
    /// Builds the copy with `bits` bits per weight (4 to 8).
    ///
    /// Error term of a row with exact weights `w`, copy `c` and width `d`:
    ///
    /// ```text
    /// eps = |w - c|_2 + (d + d/32 + 8) * 2^-24 * (|w|_2 + |c|_2)
    /// ```
    ///
    /// The first part bounds the difference of the two exact dot products
    /// (Cauchy-Schwarz), the second the rounding of both computed sums:
    /// a sum of `n` products in any order is off by at most
    /// `n * 2^-24 / (1 - n * 2^-24)` times the sum of the magnitudes of its
    /// terms, which is at most the product of the norms. Everything is
    /// evaluated in binary64 and rounded up.
    pub fn build(exact: &PackedMatrix, bits: u8) -> Result<Presort> {
        if !(4..=8).contains(&bits) {
            return Err(Error::Plan("presort: 4 to 8 bits".into()));
        }
        let w = decode_bf16(exact)?;
        let (rows, cols) = (exact.rows as usize, exact.cols as usize);
        let nblk = cols / 32;
        let qmax = f64::from((1i32 << (bits - 1)) - 1);
        let mask = (1u32 << bits) - 1;
        let mut codes = vec![0u16; rows * cols];
        let mut scales = vec![0f32; rows * nblk];
        let mut eps = Vec::with_capacity(rows);
        let n_ops = (cols + nblk + 8) as f64;
        let gamma = n_ops * 2f64.powi(-24) / (1.0 - n_ops * 2f64.powi(-24));
        for r in 0..rows {
            let (mut d2, mut w2, mut c2) = (0f64, 0f64, 0f64);
            for k in 0..nblk {
                let block = &w[r * cols + k * 32..r * cols + (k + 1) * 32];
                let top = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if top > 0.0 {
                    (f64::from(top) / qmax) as f32
                } else {
                    1e-30
                };
                scales[r * nblk + k] = scale;
                for (i, v) in block.iter().enumerate() {
                    let q = (f64::from(*v) / f64::from(scale))
                        .round()
                        .clamp(-qmax, qmax);
                    codes[r * cols + k * 32 + i] = ((q as i32) as u32 & mask) as u16;
                    let c = q * f64::from(scale);
                    d2 += (f64::from(*v) - c).powi(2);
                    w2 += f64::from(*v).powi(2);
                    c2 += c * c;
                }
            }
            let e = (d2.sqrt() + gamma * (w2.sqrt() + c2.sqrt())) * (1.0 + 1e-6);
            let mut f = e as f32;
            if f64::from(f) < e {
                f = f32::from_bits(f.to_bits() + 1);
            }
            eps.push(f);
        }
        let format = WeightFormat {
            code: Code::Int(bits),
            scale: Scale::F32,
        };
        let lowres = PackedMatrix::pack(
            format,
            exact.rows,
            exact.cols,
            &codes,
            &ScaleData::F32(scales),
        )?;
        Ok(Presort { lowres, eps })
    }
}

/// How the head finds the token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMethod {
    /// All logits, then the draw. Exact.
    Full,
    /// Bounds from the low-resolution copy, exact logits of the candidates
    /// only. Exact (falls back to `Full` when the candidates do not fit).
    Presorted,
    /// Exact logits of the short list only. **Draft approximation.**
    Shortlist,
    /// Two proven bounds from the rotated copy, exact logits of what is left. Exact (falls
    /// back to `Full`); see [`screen`].
    Screened,
}

/// Sampling parameters of one row (the fields of `moe-sample`'s parameters
/// without the bias list) plus the coordinates of the noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleSpec {
    /// Temperature; 0 is greedy decoding.
    pub temperature: f32,
    /// Keep the `top_k` best tokens; 0 turns the filter off.
    pub top_k: u32,
    /// Nucleus mass; ignored for greedy draws.
    pub top_p: f32,
    /// Keep tokens with at least `min_p` times the largest probability.
    pub min_p: f32,
    /// Seed of the noise.
    pub seed: u64,
    /// Position in the conversation.
    pub position: u64,
}

impl SampleSpec {
    /// Greedy decoding.
    pub fn greedy() -> SampleSpec {
        SampleSpec {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            position: 0,
        }
    }
}

/// Why a row has no token from the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// The parameters need the whole logit row on the host (a nucleus filter in sampling, or
    /// parameters the device does not take). The row is in the logit buffer.
    LogitsToCpu,
    /// More tied candidates than the list holds; the logit row is in the
    /// logit buffer.
    CandidateOverflow,
    /// A logit is positive infinity (an error of the sampler).
    InfiniteLogit,
    /// Every token is banned or NaN.
    NoCandidates,
}

/// What the head returns for one row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadChoice {
    /// The token, if the device could decide.
    pub token: Option<u32>,
    /// Why not, otherwise.
    pub fallback: Option<Fallback>,
    /// The method that produced the token (`Full` after a fall-back).
    pub method: HeadMethod,
    /// Winning score `logit / T + noise` (greedy: the logit).
    pub score: f64,
    /// Probability of the token under the softmax of the logits the method
    /// saw (exact for `Full`; from the bound stage for `Presorted`; over the
    /// short list for `Shortlist`).
    pub confidence: f32,
    /// Candidates the bound stage left (for `Full`: after the scan of the
    /// exact logits; for `Shortlist`: the list length).
    pub candidates: u32,
    /// Exact noisy scores evaluated in emulated binary64.
    pub scores_evaluated: u32,
    /// Largest exact logit among the candidates.
    pub max_logit: f32,
}

/// Counters of one call of [`Head::sample`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HeadPass {
    /// Submissions, dispatches and durations (summed over a fall-back run).
    pub stats: PassStats,
    /// Rows of the exact matrix computed (all rows of the pass together).
    pub exact_rows: u64,
    /// Bytes of the exact matrix read.
    pub exact_bytes: u64,
    /// Bytes of the low-resolution copy and its error terms read.
    pub bound_bytes: u64,
    /// Rows that fell back from `Presorted` to `Full`.
    pub fallbacks: u32,
}

/// Description of a head stage.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadSpec {
    /// The output matrix (BF16 as stored), one row per token.
    pub exact: MatRef,
    /// The low-resolution copy, if the presorted method is wanted.
    pub lowres: Option<MatRef>,
    /// Error terms of the copy ([`Presort::eps`]).
    pub eps: Vec<f32>,
    /// Row stage (1, 2, 4 or 8).
    pub stage: u32,
    /// Candidate capacity per row (a multiple of 64, at most 4096).
    pub cap: u32,
    /// `precise` arithmetic.
    pub strict: bool,
    /// Hidden states: row `n` starts at word `x_base + n * dim`.
    pub x: BufferId,
    /// Word offset of the hidden states (multiple of 4).
    pub x_base: u32,
    /// The rotated copy, if the screened method is wanted.
    pub screen: Option<screen::ScreenBuffers>,
    /// The screened method draws with `top_k` and `top_p` too ([`RANKED_ROWS`]).
    pub rank: bool,
}

/// Rows with `top_k` or `top_p` a screened pass takes. Each reads more, and one without a proof
/// makes the pass read the whole matrix after all; from four on that costs more than it saves.
pub const RANKED_ROWS: usize = 3;

/// A recorded head stage.
#[derive(Debug)]
pub struct Head {
    pub(crate) panel: Option<dlist::Panel>,
    spec: HeadSpec,
    layout: HeadLayout,
    log: BufferId,
    loga: BufferId,
    epsb: BufferId,
    fl: BufferId,
    tab: BufferId,
    p_logits: Program,
    p_full: Program,
    full_stages: Vec<Stage>,
    p_pre: Option<Program>,
    p_short: Program,
    short_stages: Vec<Stage>,
    screened: Option<Screened>,
    dense: Vec<(usize, u32)>,
    dense_pre: Vec<(usize, u32)>,
    sources: usize,
    row_bytes: u64,
    bound_bytes: u64,
}

/// Program and stages of the screened method with its own buffers.
#[derive(Debug)]
struct Screened {
    program: Program,
    stages: Vec<Stage>,
    sources: screen::Sources,
    buffers: [BufferId; 4],
}

const SRC_ROWS: usize = 0;
const SRC_SCAN: usize = 1;
const SRC_KTH: usize = 2;

impl Head {
    /// Creates buffers and records the programs of all methods.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        spec: HeadSpec,
        cost: &CostModel,
    ) -> Result<Head> {
        stage_ok(spec.stage)?;
        if spec.cap == 0 || !spec.cap.is_multiple_of(HEAD_LS) || spec.cap > 4096 {
            return Err(Error::Plan(
                "head: capacity must be a multiple of 64 up to 4096".into(),
            ));
        }
        let layout = HeadLayout {
            vocab: spec.exact.rows,
            dim: spec.exact.cols,
            cap: spec.cap,
            stage: spec.stage,
        };
        if let Some(low) = spec.lowres
            && (low.rows != layout.vocab
                || low.cols != layout.dim
                || spec.eps.len() != layout.vocab as usize)
        {
            return Err(Error::Range(
                "head: low-resolution copy does not match".into(),
            ));
        }
        let rows = u64::from(spec.stage);
        let v = u64::from(layout.vocab);
        let mut made: Vec<BufferId> = Vec::new();
        let result = (|| -> Result<Head> {
            let mut mk = |gpu: &mut Gpu, words: u64, io: bool| -> Result<BufferId> {
                let b = if io {
                    gpu.create_io_buffer(words * 4)?
                } else {
                    gpu.create_buffer(words * 4)?
                };
                made.push(b);
                Ok(b)
            };
            let log = mk(gpu, rows * v, false)?;
            let loga = mk(gpu, if spec.lowres.is_some() { rows * v } else { 4 }, false)?;
            let epsb = mk(gpu, v.max(4), false)?;
            let fl = mk(gpu, u64::from(layout.fl_words()), false)?;
            let tab = mk(gpu, u64::from(layout.rp() + RMAX_ROWS * RP_WORDS), true)?;
            if spec.lowres.is_some() {
                gpu.write_f32(epsb, 0, &spec.eps)?;
            }
            let (lo, hi) = gumbel_tables();
            gpu.write_f32(tab, 0, &lo)?;
            gpu.write_f32(tab, KEY_COUNT as u64, &hi)?;

            let strict = spec.strict;
            let wide = kernels.fast.head_keep && matches!(spec.stage, 4 | 8);
            let format = spec.exact.format;
            let (all, all_groups) = if wide {
                (
                    keep::kernel(&layout, format, spec.stage, strict)?,
                    keep::x_groups(),
                )
            } else {
                let k = HeadKernel::Logits {
                    format,
                    rows: spec.stage,
                    list: false,
                };
                let src = crate::variant::rig::KernelSrc {
                    id: k.id(&layout, strict),
                    glsl: k.glsl(&layout, strict)?,
                };
                (src, HEAD_GW)
            };
            let p_all = build(gpu, kernels, &all.id, &all.glsl)?;
            let mut pipe = |gpu: &mut Gpu, k: HeadKernel| -> Result<PipelineId> {
                build(
                    gpu,
                    kernels,
                    &k.id(&layout, strict),
                    &k.glsl(&layout, strict)?,
                )
            };
            let p_list = pipe(
                gpu,
                HeadKernel::Logits {
                    format,
                    rows: 1,
                    list: true,
                },
            )?;
            let p_kth = pipe(gpu, HeadKernel::Kth)?;
            let p_resolve = pipe(gpu, HeadKernel::Resolve)?;
            let near = kernels.fast.head_copy && gpu.caps().max_shared_memory_size >= 18_432;
            let mut scan_pipe = |gpu: &mut Gpu, k: HeadKernel| -> Result<PipelineId> {
                let (id, glsl) = if near {
                    k.copied_source(&layout, strict)?
                } else {
                    (k.id(&layout, strict), k.glsl(&layout, strict)?)
                };
                build(gpu, kernels, &id, &glsl)
            };
            let p_floor = scan_pipe(gpu, HeadKernel::Floor)?;
            let p_cand = scan_pipe(gpu, HeadKernel::Cand)?;

            let p = arena.plan().placement(spec.exact.placement)?;
            let row_bytes = u64::from(format.row_words(layout.dim)) * 4;
            if p.unit_bytes != row_bytes || p.units != v {
                return Err(Error::Range(
                    "head: placement does not hold the output matrix".into(),
                ));
            }
            if !spec.x_base.is_multiple_of(4) {
                return Err(Error::Range(
                    "head: x_base must be a multiple of 4 words".into(),
                ));
            }
            let rows_per_unit = HEAD_GW * (HEAD_LS / HEAD_LPR);
            let segs: Vec<(u32, u32, u32, u32)> = p
                .segments
                .iter()
                .map(|s| {
                    (
                        s.chunk,
                        (s.offset / 4) as u32,
                        s.first_unit as u32,
                        s.units as u32,
                    )
                })
                .collect();
            let mut sources = 3u32;
            // Exact logits of all rows.
            let mut dense = Vec::new();
            let mut all_stages = Vec::new();
            for (chunk, off, first, units) in &segs {
                let mut pc = [0u32; PC_WORDS];
                pc[1] = *units;
                pc[2] = *off;
                pc[4] = spec.x_base;
                pc[5] = layout.dim;
                pc[7] = layout.vocab;
                pc[8] = *first;
                let n_units = units.div_ceil(rows_per_unit);
                let unit_bytes = u64::from(rows_per_unit) * row_bytes;
                all_stages.push(Stage::Work(Work {
                    label: "head-logits".into(),
                    pipeline: p_all,
                    buffers: [arena.buffer(*chunk), spec.x, log, log, log],
                    pc,
                    x_groups: all_groups,
                    max_units: n_units,
                    seconds_per_unit: cost.seconds(unit_bytes),
                    weight_bytes_per_unit: unit_bytes,
                    barrier_before: false,
                    count_source: sources as usize,
                }));
                dense.push((sources as usize, n_units));
                sources += 1;
            }
            let scan_units = spec.stage * layout.groups();
            let scan_s = cost.seconds(u64::from(GROUP_TOKENS) * 8);
            let scan = |pipeline: PipelineId, logits: BufferId, exact: u32, source: usize| {
                let mut pc = [0u32; PC_WORDS];
                pc[1] = exact;
                pc[2] = spec.x_base;
                pc[3] = layout.dim;
                Stage::Work(Work {
                    label: "head-scan".into(),
                    pipeline,
                    buffers: [logits, epsb, spec.x, fl, tab],
                    pc,
                    x_groups: 1,
                    max_units: scan_units,
                    seconds_per_unit: scan_s,
                    weight_bytes_per_unit: 0,
                    barrier_before: true,
                    count_source: source,
                })
            };
            let clear = Stage::Fill {
                buffer: fl,
                offset: u64::from(layout.fk()) * 4,
                bytes: u64::from(layout.cl() - layout.fk()) * 4,
                value: 0,
            };
            let resolve = |from_list: u32, own_sum: u32, counted: u32| {
                let mut pc = [0u32; PC_WORDS];
                pc[1] = from_list;
                pc[2] = own_sum;
                pc[3] = counted;
                Stage::Work(Work {
                    label: "head-resolve".into(),
                    pipeline: p_resolve,
                    buffers: [log, log, log, fl, tab],
                    pc,
                    x_groups: 1,
                    max_units: spec.stage,
                    seconds_per_unit: 0.0,
                    weight_bytes_per_unit: 0,
                    barrier_before: true,
                    count_source: SRC_ROWS,
                })
            };
            let list = |stages: &mut Vec<Stage>| {
                for (i, (chunk, off, first, units)) in segs.iter().enumerate() {
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = *units;
                    pc[2] = *off;
                    pc[4] = spec.x_base;
                    pc[5] = layout.dim;
                    pc[8] = *first;
                    stages.push(Stage::Work(Work {
                        label: "head-logits list".into(),
                        pipeline: p_list,
                        buffers: [arena.buffer(*chunk), spec.x, fl, fl, fl],
                        pc,
                        x_groups: spec.cap / (HEAD_LS / HEAD_LPR),
                        max_units: spec.stage,
                        seconds_per_unit: cost.seconds(u64::from(spec.cap) * row_bytes),
                        weight_bytes_per_unit: 0,
                        barrier_before: i == 0,
                        count_source: SRC_ROWS,
                    }));
                }
            };
            let p_logits = Program::build_write(gpu, &all_stages, cost.seconds_per_dispatch)?;
            let mut full = all_stages.clone();
            full.push(clear.clone());
            full.push(scan(p_floor, log, 1, SRC_SCAN));
            full.push(scan(p_kth, log, 1, SRC_KTH));
            full.push(scan(p_cand, log, 1, SRC_SCAN));
            full.push(resolve(0, 0, 1));
            let p_full = Program::build_write(gpu, &full, cost.seconds_per_dispatch)?;
            let full_stages = full.clone();
            let mut short = Vec::new();
            list(&mut short);
            short.push(resolve(1, 1, 0));
            let p_short = Program::build_write(gpu, &short, cost.seconds_per_dispatch)?;
            let short_stages = short.clone();
            let screened = match &spec.screen {
                None => None,
                Some(w) => {
                    let y = mk(gpu, rows * 4 * u64::from(layout.dim), false)?;
                    // The second round has a grid of its own.
                    let grids = if spec.rank { 4 } else { 0 };
                    let state = mk(gpu, screen::STATE_WORDS + grids, false)?;
                    let bounds = mk(gpu, rows * v, false)?;
                    let left = mk(gpu, rows * v * 2, false)?;
                    let own = screen::Own {
                        x: (spec.x, spec.x_base),
                        fl,
                        tab,
                        y,
                        state,
                        bounds,
                        list: left,
                    };
                    let mut listed = Vec::new();
                    list(&mut listed);
                    let (stages, used) = screen::stages(
                        gpu,
                        kernels,
                        &layout,
                        strict,
                        w,
                        &own,
                        &listed,
                        resolve(1, 1, 0),
                        spec.rank,
                        cost,
                        &mut sources,
                    )?;
                    Some(Screened {
                        program: Program::build_write(gpu, &stages, cost.seconds_per_dispatch)?,
                        stages,
                        sources: used,
                        buffers: [y, state, bounds, left],
                    })
                }
            };
            let mut dense_pre = Vec::new();
            let mut bound_bytes = 0;
            let p_pre = match spec.lowres {
                None => None,
                Some(low) => {
                    let mut stages = Vec::new();
                    let plan = RowPlan {
                        local_size: 64,
                        group_rows: 8,
                        grid_width: HEAD_GW,
                        stagger: 0,
                        ahead: 1,
                    };
                    dense_pre = dense_stages(
                        gpu,
                        kernels,
                        arena,
                        low,
                        spec.stage,
                        plan,
                        strict,
                        (spec.x, spec.x_base),
                        (loga, 0),
                        cost,
                        false,
                        &mut sources,
                        &mut stages,
                    )?;
                    bound_bytes = v * u64::from(low.format.row_words(low.cols)) * 4 + v * 4;
                    stages.push(clear.clone());
                    stages.push(scan(p_floor, loga, 0, SRC_SCAN));
                    stages.push(scan(p_kth, loga, 0, SRC_KTH));
                    stages.push(scan(p_cand, loga, 0, SRC_SCAN));
                    list(&mut stages);
                    stages.push(resolve(1, 0, 1));
                    Some(Program::build_write(
                        gpu,
                        &stages,
                        cost.seconds_per_dispatch,
                    )?)
                }
            };
            Ok(Head {
                panel: None,
                spec: spec.clone(),
                layout,
                log,
                loga,
                epsb,
                fl,
                tab,
                p_logits,
                p_full,
                full_stages,
                p_pre,
                p_short,
                short_stages,
                screened,
                dense,
                dense_pre,
                sources: sources as usize,
                row_bytes,
                bound_bytes,
            })
        })();
        if result.is_err() {
            for b in made {
                gpu.destroy_buffer(b);
            }
        }
        result
    }

    /// The stages of the full method (exact logits of every row, then the
    /// draw), with local count sources `0..sources`, for a program that
    /// runs the head behind other stages; see [`Head::pass_counts`]. The
    /// first stage waits for everything before it (the head reads the rows
    /// the stages in front of it wrote).
    pub fn pass_stages(&self) -> (Vec<Stage>, usize) {
        // A program may hold both methods: a pass gives live units to one of them.
        let mut stages = Vec::new();
        let mut full = self.full_stages.clone();
        if let Some(s) = &self.screened {
            stages.clone_from(&s.stages);
            // The full method clears the counts of candidates in every pass, also in one that does
            // not run it. The rank of a token is the last step of the screened one and reads them.
            if s.sources.ranked.is_some()
                && let Some(Stage::Work(w)) = full.first_mut()
            {
                w.barrier_before = true;
            }
        }
        stages.extend(full);
        if let Some(Stage::Work(w)) = stages.first_mut() {
            w.barrier_before = true;
        }
        (stages, self.sources)
    }

    /// Live units per local source for a pass of [`Head::pass_stages`]:
    /// nothing, the logits only, or logits and a draw per row (`specs`, one
    /// per live row; the parameters are written to the device here).
    pub fn pass_counts(
        &self,
        gpu: &mut Gpu,
        live: u32,
        logits: bool,
        specs: Option<&[SampleSpec]>,
    ) -> Result<Vec<u32>> {
        match specs {
            Some(specs) => {
                self.check_live(live)?;
                if specs.len() != live as usize {
                    return Err(Error::Range("head: one draw per live row".into()));
                }
                let l = self.layout;
                if !logits && let Some((words, counts)) = self.screened_draw(specs) {
                    gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
                    return Ok(counts);
                }
                let mut words = vec![0u32; (live * RP_WORDS) as usize];
                let mut any_topk = false;
                for (r, s) in specs.iter().enumerate() {
                    let w = &mut words[r * RP_WORDS as usize..(r + 1) * RP_WORDS as usize];
                    self.params(s, l.vocab, w);
                    any_topk |= w[0] & 2 != 0;
                }
                gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
                Ok(self.counts(live, any_topk, false))
            }
            None if logits => {
                self.check_live(live)?;
                Ok(self.dense_counts())
            }
            None => Ok(vec![0; self.sources]),
        }
    }

    /// Row parameters and live units of the screened method, if there is one and it serves every
    /// row: greedy, or a temperature with or without `min_p`; with [`HeadSpec::rank`] also up to
    /// [`RANKED_ROWS`] rows with `top_k` or `top_p`.
    fn screened_draw(&self, specs: &[SampleSpec]) -> Option<(Vec<u32>, Vec<u32>)> {
        let s = self.screened.as_ref()?;
        let vocab = self.layout.vocab;
        let mut words = vec![0u32; specs.len() * RP_WORDS as usize];
        let mut ranked = 0;
        for (spec, w) in specs.iter().zip(words.chunks_mut(RP_WORDS as usize)) {
            if s.sources.ranked.is_none() {
                if !self.params(spec, vocab, w) || w[0] & 2 != 0 {
                    return None;
                }
                continue;
            }
            // Drawn without `top_k` and `top_p`; flag 16 asks for the proof, with `k` in word 1
            // (all ones: off) and the nucleus in word 12.
            let free = SampleSpec {
                top_k: 0,
                top_p: 1.0,
                ..*spec
            };
            // Not a number is refused too.
            if !(spec.top_p > 0.0 && spec.top_p <= 1.0) || !self.params(&free, vocab, w) {
                return None;
            }
            let k = spec.top_k != 0 && spec.top_k < vocab;
            if spec.temperature != 0.0 && (k || spec.top_p < 1.0) {
                ranked += 1;
                w[0] |= 16;
                w[1] = if k { spec.top_k } else { u32::MAX };
                w[12] = spec.top_p.to_bits();
            }
        }
        if ranked > RANKED_ROWS {
            return None;
        }
        let mut c = vec![0u32; self.sources];
        c[s.sources.one] = 1;
        c[s.sources.first] = vocab / screen::FIRST_UNIT;
        c[s.sources.rows] = specs.len() as u32;
        if ranked > 0 {
            c[s.sources.ranked?] = specs.len() as u32;
        }
        Some((words, c))
    }

    /// Bytes the first step of the screened method reads per pass (the later steps depend on
    /// the tokens left); zero without a screen.
    pub fn screen_bytes(&self) -> u64 {
        self.spec.screen.map_or(0, |s| s.first_bytes)
    }

    /// Whether a pass with these draws runs the screened method.
    pub fn screens(&self, specs: &[SampleSpec]) -> bool {
        self.screened_draw(specs).is_some()
    }

    /// The draws of the last pass of [`Head::pass_stages`].
    pub fn read_draws(&self, gpu: &Gpu, live: u32) -> Result<Vec<HeadChoice>> {
        self.read_results(gpu, live, HeadMethod::Full)
    }

    /// The stages of the short-list method (exact logits of the listed tokens only, then
    /// the draw), with local count sources `0..sources`, for a program that runs the head
    /// behind other stages; see [`Head::short_pass_counts`]. The first stage waits for
    /// everything before it. A program may hold these stages in front of those of
    /// [`Head::pass_stages`] (the full method begins by clearing the candidate counts,
    /// which hold the length of the list): a pass gives live units to one of the two.
    pub fn short_pass_stages(&self) -> (Vec<Stage>, usize) {
        let mut stages = self.short_stages.clone();
        if let Some(Stage::Work(w)) = stages.first_mut() {
            w.barrier_before = true;
        }
        (stages, self.sources)
    }

    /// Prepares a pass of [`Head::short_pass_stages`] that draws one token per live row
    /// from `shortlist`: writes the draw parameters and the list to the device and returns
    /// the live units per local source. `None` if the device cannot serve a row's
    /// parameters; nothing usable was written then, and the caller draws with
    /// [`Head::sample`] instead.
    pub fn short_pass_counts(
        &mut self,
        gpu: &mut Gpu,
        specs: &[SampleSpec],
        shortlist: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        let live = specs.len() as u32;
        self.check_live(live)?;
        self.check_shortlist(shortlist)?;
        let l = self.layout;
        let mut words = vec![0u32; (live * RP_WORDS) as usize];
        for (r, s) in specs.iter().enumerate() {
            let w = &mut words[r * RP_WORDS as usize..(r + 1) * RP_WORDS as usize];
            if !self.params(s, shortlist.len() as u32, w) {
                return Ok(None);
            }
        }
        gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
        self.write_shortlist(gpu, live, shortlist)?;
        let mut counts = vec![0u32; self.sources];
        counts[SRC_ROWS] = live;
        Ok(Some(counts))
    }

    /// The draws of the last pass of [`Head::short_pass_stages`]. A row the device handed
    /// back has no token ([`HeadChoice::fallback`] says why).
    pub fn read_short_draws(&self, gpu: &Gpu, live: u32) -> Result<Vec<HeadChoice>> {
        let mut out = self.read_results(gpu, live, HeadMethod::Shortlist)?;
        for c in &mut out {
            if c.fallback.is_some() {
                c.token = None;
            }
        }
        Ok(out)
    }

    /// Bytes of the exact output matrix a draw from a short list of `tokens` tokens reads
    /// per row.
    pub fn list_bytes(&self, tokens: usize) -> u64 {
        tokens as u64 * self.row_bytes
    }

    fn check_shortlist(&self, shortlist: &[u32]) -> Result<()> {
        let l = self.layout;
        if shortlist.is_empty() || shortlist.len() > l.cap as usize {
            return Err(Error::Range(format!(
                "head: a short list has 1..={} tokens",
                l.cap
            )));
        }
        if shortlist.iter().any(|t| *t >= l.vocab) {
            return Err(Error::Range(
                "head: short list names a token outside the vocabulary".into(),
            ));
        }
        Ok(())
    }

    /// Writes the list and its length for the first `live` rows.
    fn write_shortlist(&self, gpu: &mut Gpu, live: u32, shortlist: &[u32]) -> Result<()> {
        let l = self.layout;
        for r in 0..live {
            gpu.write_u32(
                self.fl,
                u64::from(l.cnt() + r * 2),
                &[shortlist.len() as u32, 0],
            )?;
            gpu.write_u32(self.fl, u64::from(l.cl() + r * l.cap), shortlist)?;
        }
        Ok(())
    }

    /// Bytes of the exact output matrix (what computing all logits reads).
    pub fn matrix_bytes(&self) -> u64 {
        u64::from(self.layout.vocab) * self.row_bytes
    }

    /// The layout of this stage.
    pub fn layout(&self) -> &HeadLayout {
        &self.layout
    }

    /// Dispatches recorded for a method (at capacity).
    pub fn dispatches(&self, method: HeadMethod) -> usize {
        match method {
            HeadMethod::Full => self.p_full.plan.dispatches(),
            HeadMethod::Presorted => self.p_pre.as_ref().map_or(0, |p| p.plan.dispatches()),
            HeadMethod::Shortlist => self.p_short.plan.dispatches(),
            HeadMethod::Screened => self
                .screened
                .as_ref()
                .map_or(0, |s| s.program.plan.dispatches()),
        }
    }

    /// Counts for the program that computes all exact logits and nothing else.
    fn dense_counts(&self) -> Vec<u32> {
        let mut c = vec![0u32; self.sources];
        for (s, u) in &self.dense {
            c[*s] = *u;
        }
        c
    }

    fn counts(&self, live: u32, any_topk: bool, pre: bool) -> Vec<u32> {
        let mut c = vec![0u32; self.sources];
        c[SRC_ROWS] = live;
        c[SRC_SCAN] = live * self.layout.groups();
        c[SRC_KTH] = if any_topk {
            live * self.layout.groups()
        } else {
            0
        };
        for (s, u) in if pre { &self.dense_pre } else { &self.dense } {
            c[*s] = *u;
        }
        c
    }

    /// Computes the logits of `live` rows and leaves them on the device.
    pub fn logits(&mut self, gpu: &mut Gpu, live: u32, mode: RunMode) -> Result<PassStats> {
        self.check_live(live)?;
        let counts = self.dense_counts();
        self.p_logits.run(gpu, &counts, live, mode)
    }

    /// Reads one logit row (after [`Head::logits`] or a full sample).
    pub fn read_logits(&self, gpu: &Gpu, row: u32) -> Result<Vec<f32>> {
        let v = u64::from(self.layout.vocab);
        gpu.read_f32(self.log, u64::from(row) * v, v as usize)
    }

    fn check_live(&self, live: u32) -> Result<()> {
        if live == 0 || live > self.spec.stage {
            return Err(Error::Range(format!(
                "head: {live} rows for row stage {}",
                self.spec.stage
            )));
        }
        Ok(())
    }

    /// Row parameters; returns whether the device can decide the row.
    fn params(&self, spec: &SampleSpec, limit: u32, words: &mut [u32]) -> bool {
        let t = spec.temperature;
        let valid = t.is_finite()
            && t >= 0.0
            && spec.top_p > 0.0
            && spec.top_p <= 1.0
            && (0.0..=1.0).contains(&spec.min_p);
        let greedy = t == 0.0;
        let topk = !greedy && spec.top_k != 0 && spec.top_k < limit;
        let minp = !greedy && spec.min_p > 0.0;
        let on_device = valid
            && (greedy || spec.top_p >= 1.0)
            && (!topk || spec.top_k <= self.layout.vocab.div_ceil(64));
        if !on_device {
            words[0] = 8;
            return false;
        }
        words[0] = u32::from(greedy) | (u32::from(topk) << 1) | (u32::from(minp) << 2);
        words[1] = spec.top_k;
        let inv_t = if greedy { 1.0 } else { 1.0 / f64::from(t) };
        let lnm = if minp {
            det_ln(f64::from(spec.min_p))
        } else {
            0.0
        };
        words[2] = (inv_t as f32).to_bits();
        words[3] = (lnm as f32).to_bits();
        words[4] = inv_t.to_bits() as u32;
        words[5] = (inv_t.to_bits() >> 32) as u32;
        words[6] = lnm.to_bits() as u32;
        words[7] = (lnm.to_bits() >> 32) as u32;
        let keys = NoiseKeys::new(spec.seed, spec.position);
        words[8] = keys.coarse as u32;
        words[9] = (keys.coarse >> 32) as u32;
        words[10] = keys.fine as u32;
        words[11] = (keys.fine >> 32) as u32;
        true
    }

    /// Short-list chaining uses row zero of the existing head. The shortlist stays in
    /// place; each step replaces the draw parameters with its own position key.
    pub(crate) fn chain_slots(&self) -> ((BufferId, u64), (BufferId, u64)) {
        (
            (self.tab, u64::from(self.layout.rp()) * 4),
            (self.fl, u64::from(self.layout.res()) * 4),
        )
    }

    pub(crate) fn chain_params(&self, draw: &SampleSpec, limit: u32) -> Result<[u32; 32]> {
        let mut words = [0; 32];
        if !self.params(draw, limit, &mut words) {
            return Err(Error::Plan("unsupported chain draw".into()));
        }
        Ok(words)
    }

    /// What a draw reads and writes besides its scratch: the logits, the parameters of the rows
    /// and their results (buffer and byte offset).
    pub(crate) fn draw_buffers(&self) -> (BufferId, (BufferId, u64), (BufferId, u64)) {
        let (params, results) = self.chain_slots();
        (self.log, params, results)
    }

    /// The stages of the full method behind the logits: the draw from whatever they are.
    pub(crate) fn draw_stages(&self) -> Vec<Stage> {
        let product = |s: &&Stage| !matches!(s, Stage::Work(w) if w.label == "head-logits");
        self.full_stages.iter().filter(product).cloned().collect()
    }

    /// Counts for [`Head::draw_stages`] with all rows live.
    pub(crate) fn draw_counts(&self, top_k: bool) -> Vec<u32> {
        let mut counts = self.counts(self.spec.stage, top_k, false);
        for (source, _) in &self.dense {
            counts[*source] = 0;
        }
        counts
    }

    /// Results of full draws, eight words each.
    pub(crate) fn choices(raw: &[u32]) -> Vec<HeadChoice> {
        Self::parse(raw, HeadMethod::Full)
    }

    fn read_results(&self, gpu: &Gpu, live: u32, method: HeadMethod) -> Result<Vec<HeadChoice>> {
        let raw = gpu.read_u32(self.fl, u64::from(self.layout.res()), live as usize * 8)?;
        Ok(Self::parse(&raw, method))
    }

    fn parse(raw: &[u32], method: HeadMethod) -> Vec<HeadChoice> {
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|w| {
                let fallback = if w[1] & 8 != 0 {
                    Some(Fallback::LogitsToCpu)
                } else if w[1] & 2 != 0 {
                    Some(Fallback::InfiniteLogit)
                } else if w[1] & 4 != 0 {
                    Some(Fallback::NoCandidates)
                } else if w[1] & 1 != 0 {
                    Some(Fallback::CandidateOverflow)
                } else {
                    None
                };
                HeadChoice {
                    token: (w[0] != NO_TOKEN).then_some(w[0]),
                    fallback,
                    method,
                    score: f64::from_bits(u64::from(w[5]) | (u64::from(w[6]) << 32)),
                    confidence: f32::from_bits(w[4]),
                    candidates: w[2],
                    scores_evaluated: w[3],
                    max_logit: f32::from_bits(w[7]),
                }
            })
            .collect()
    }

    /// Draws one token per row. `shortlist` is used by
    /// [`HeadMethod::Shortlist`] only (ascending or not, without repeats, at
    /// most `cap` tokens).
    ///
    /// Rows whose parameters the device cannot serve come back with
    /// [`Fallback::LogitsToCpu`]; for those (and after any other fall-back)
    /// the full logit rows are computed and can be read with
    /// [`Head::read_logits`].
    pub fn sample(
        &mut self,
        gpu: &mut Gpu,
        method: HeadMethod,
        specs: &[SampleSpec],
        shortlist: &[u32],
        mode: RunMode,
    ) -> Result<(Vec<HeadChoice>, HeadPass)> {
        let live = specs.len() as u32;
        self.check_live(live)?;
        let l = self.layout;
        let v = u64::from(l.vocab);
        let limit = if method == HeadMethod::Shortlist {
            shortlist.len() as u32
        } else {
            l.vocab
        };
        let mut words = vec![0u32; (live * RP_WORDS) as usize];
        let mut any_topk = false;
        let mut host_rows = 0u32;
        for (r, s) in specs.iter().enumerate() {
            let w = &mut words[r * RP_WORDS as usize..(r + 1) * RP_WORDS as usize];
            if !self.params(s, limit, w) {
                host_rows += 1;
            }
            any_topk |= w[0] & 2 != 0;
        }
        gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
        let mut pass = HeadPass::default();
        let add = |pass: &mut HeadPass, s: PassStats| {
            pass.stats.submissions += s.submissions;
            pass.stats.dispatches += s.dispatches;
            pass.stats.total_s += s.total_s;
            pass.stats.longest_s = pass.stats.longest_s.max(s.longest_s);
            pass.stats.weight_bytes += s.weight_bytes;
            pass.stats.seconds.extend(s.seconds);
        };
        let full =
            |head: &mut Head, gpu: &mut Gpu, pass: &mut HeadPass| -> Result<Vec<HeadChoice>> {
                let counts = head.counts(live, any_topk, false);
                let s = head.p_full.run(gpu, &counts, live, mode)?;
                add(pass, s);
                pass.exact_rows += v;
                pass.exact_bytes += v * head.row_bytes;
                head.read_results(gpu, live, HeadMethod::Full)
            };
        let mut out = match method {
            HeadMethod::Full => full(self, gpu, &mut pass)?,
            HeadMethod::Presorted => {
                let counts = self.counts(live, any_topk, true);
                let program = self
                    .p_pre
                    .as_ref()
                    .ok_or_else(|| Error::Plan("head: no low-resolution copy was given".into()))?;
                let s = program.run(gpu, &counts, live, mode)?;
                add(&mut pass, s);
                pass.bound_bytes += self.bound_bytes;
                let mut res = self.read_results(gpu, live, HeadMethod::Presorted)?;
                for c in &res {
                    let n = u64::from(c.candidates.min(l.cap));
                    pass.exact_rows += n;
                    pass.exact_bytes += n * self.row_bytes;
                }
                // Rows the bound stage could not decide: the whole head.
                let redo: Vec<usize> = res
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.fallback.is_some())
                    .map(|(i, _)| i)
                    .collect();
                if !redo.is_empty() {
                    let again = full(self, gpu, &mut pass)?;
                    for i in redo {
                        if res[i].fallback != Some(Fallback::LogitsToCpu) {
                            pass.fallbacks += 1;
                        }
                        res[i] = again[i];
                    }
                }
                res
            }
            HeadMethod::Screened => {
                let draw = self.screened_draw(specs);
                let mut res = match (&self.screened, draw) {
                    (Some(s), Some((own, c))) => {
                        gpu.write_u32(self.tab, u64::from(l.rp()), &own)?;
                        let stats = s.program.run(gpu, &c, live, mode)?;
                        add(&mut pass, stats);
                        self.read_results(gpu, live, HeadMethod::Screened)?
                    }
                    (None, _) => return Err(Error::Plan("head: no screen was given".into())),
                    (_, None) => full(self, gpu, &mut pass)?,
                };
                if res
                    .iter()
                    .any(|c| c.method == HeadMethod::Screened && c.fallback.is_some())
                {
                    // The screened method has its own parameters for `top_k` and `top_p`.
                    gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
                    let again = full(self, gpu, &mut pass)?;
                    for (a, b) in res.iter_mut().zip(again) {
                        if a.fallback.is_some() {
                            pass.fallbacks += 1;
                            *a = b;
                        }
                    }
                }
                res
            }
            HeadMethod::Shortlist => {
                self.check_shortlist(shortlist)?;
                self.write_shortlist(gpu, live, shortlist)?;
                let counts = self.dense_counts();
                let mut counts_short = vec![0u32; counts.len()];
                counts_short[SRC_ROWS] = live;
                let s = self.p_short.run(gpu, &counts_short, live, mode)?;
                add(&mut pass, s);
                let n = u64::from(live) * shortlist.len() as u64;
                pass.exact_rows += n;
                pass.exact_bytes += n * self.row_bytes;
                let res = self.read_results(gpu, live, HeadMethod::Shortlist)?;
                if host_rows > 0 {
                    // The host needs full rows for these.
                    let s = self.p_logits.run(gpu, &counts, live, mode)?;
                    add(&mut pass, s);
                    pass.exact_rows += v;
                    pass.exact_bytes += v * self.row_bytes;
                }
                res
            }
        };
        for c in &mut out {
            if c.fallback.is_some() {
                c.token = None;
            }
        }
        Ok((out, pass))
    }

    /// Releases the recordings and buffers.
    pub fn free(self, gpu: &mut Gpu) {
        if let Some(panel) = self.panel {
            panel.free(gpu);
        }
        self.p_logits.free(gpu);
        self.p_full.free(gpu);
        self.p_short.free(gpu);
        if let Some(s) = self.screened {
            s.program.free(gpu);
            for b in s.buffers {
                gpu.destroy_buffer(b);
            }
        }
        if let Some(p) = self.p_pre {
            p.free(gpu);
        }
        for b in [self.log, self.loga, self.epsb, self.fl, self.tab] {
            gpu.destroy_buffer(b);
        }
    }
}

const RMAX_ROWS: u32 = 8;

/// The cheap draft head: a short list of frequent tokens plus the tokens
/// that occurred in the conversation, with the fall-back rule.
///
/// **This is an approximation for drafts**: the token it yields is the best
/// of the list, not necessarily of the vocabulary. Drafts are verified by
/// the exact path; after `miss_limit` rejected drafts in a row the full head
/// is used until `recover` drafts in a row were accepted.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftHead {
    frequent: Vec<u32>,
    seen: BTreeSet<u32>,
    capacity: usize,
    /// Rejected drafts in a row that switch to the full head.
    pub miss_limit: u32,
    /// Accepted drafts in a row that switch back.
    pub recover: u32,
    misses: u32,
    hits: u32,
    full: bool,
    /// Drafts reported as accepted.
    pub accepted: u64,
    /// Drafts reported as rejected.
    pub rejected: u64,
    /// Switches to the full head.
    pub fallbacks: u64,
}

impl DraftHead {
    /// `frequent` in descending order of frequency; `capacity` is the
    /// candidate capacity of the head stage.
    pub fn new(frequent: &[u32], capacity: usize, miss_limit: u32) -> DraftHead {
        let mut unique = BTreeSet::new();
        let frequent = frequent
            .iter()
            .copied()
            .filter(|t| unique.insert(*t))
            .collect();
        DraftHead {
            frequent,
            seen: BTreeSet::new(),
            capacity,
            miss_limit: miss_limit.max(1),
            recover: 8,
            misses: 0,
            hits: 0,
            full: false,
            accepted: 0,
            rejected: 0,
            fallbacks: 0,
        }
    }

    /// Adds tokens of the conversation (prompt and output).
    pub fn observe(&mut self, tokens: &[u32]) {
        self.seen.extend(tokens.iter().copied());
    }

    /// The list to hand to [`Head::sample`]: every conversation token that
    /// fits, filled up with the most frequent ones.
    pub fn shortlist(&self) -> Vec<u32> {
        let mut list: Vec<u32> = self.seen.iter().copied().take(self.capacity).collect();
        for t in &self.frequent {
            if list.len() >= self.capacity {
                break;
            }
            if !self.seen.contains(t) {
                list.push(*t);
            }
        }
        list
    }

    /// The method to use for the next draft.
    pub fn method(&self) -> HeadMethod {
        if self.full {
            HeadMethod::Full
        } else {
            HeadMethod::Shortlist
        }
    }

    /// Reports whether the verification accepted a draft token.
    pub fn report(&mut self, accepted: bool) {
        if accepted {
            self.accepted += 1;
            self.misses = 0;
            self.hits += 1;
            if self.full && self.hits >= self.recover {
                self.full = false;
            }
        } else {
            self.rejected += 1;
            self.hits = 0;
            self.misses += 1;
            if !self.full && self.misses >= self.miss_limit {
                self.full = true;
                self.fallbacks += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::random_matrix;

    #[test]
    fn kernels_are_generated() {
        let l = HeadLayout {
            vocab: 262_144,
            dim: 3072,
            cap: 2048,
            stage: 4,
        };
        assert_eq!(l.groups(), 64);
        for k in [
            HeadKernel::Logits {
                format: WeightFormat::BF16,
                rows: 4,
                list: false,
            },
            HeadKernel::Logits {
                format: WeightFormat::BF16,
                rows: 1,
                list: true,
            },
            HeadKernel::Floor,
            HeadKernel::Kth,
            HeadKernel::Cand,
            HeadKernel::Resolve,
            HeadKernel::Probe,
        ] {
            let src = k.glsl(&l, true).unwrap();
            assert!(src.starts_with("#version 450"), "{}", k.id(&l, true));
            assert!(!src.contains("__HNORM__"));
        }
        for k in [HeadKernel::Floor, HeadKernel::Cand] {
            let (id, src) = k.copied_source(&l, true).unwrap();
            assert!(id.ends_with("/copy"));
            assert_eq!(src.matches("LOG.l[").count(), 1);
            assert!(crate::requires::scan_shared_bytes(&src).unwrap() <= 18_432);
            if let Some(mut kernels) = crate::kernels::for_test("copied head kernels") {
                kernels.compiler.spirv(&src).unwrap();
            }
        }
        assert!(HeadKernel::Kth.copied_source(&l, true).is_err());
    }

    #[test]
    fn presort_bounds_hold_on_the_host() {
        // exact logit and low-resolution logit, both as the kernels sum them
        // (here: plain f32 sums in another order, which the term covers too).
        let m = random_matrix(WeightFormat::BF16, 300, 96, 5);
        let exact = HeadRef::new(&m).unwrap();
        for bits in [4u8, 6, 8] {
            let p = Presort::build(&m, bits).unwrap();
            let h: Vec<f32> = (0..96)
                .map(|i| ((i * 29 % 17) as f32 - 8.0) * 0.3)
                .collect();
            let norm = h.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
            let mut worst = 0f64;
            for t in 0..300 {
                let e = f64::from(exact.logit(t, &h));
                let mut a = 0f32;
                for (c, hc) in h.iter().enumerate() {
                    a += p.lowres.element(t, c) * p.lowres.scale(t, c / 32) * hc;
                }
                let gap = (e - f64::from(a)).abs();
                let bound = f64::from(p.eps[t]) * norm;
                assert!(gap <= bound, "bits {bits} token {t}: {gap} > {bound}");
                worst = worst.max(gap / bound);
            }
            assert!(worst > 0.01, "bound is far too loose: {worst}");
        }
        assert!(Presort::build(&m, 3).is_err());
    }

    #[test]
    fn draft_head_falls_back_and_recovers() {
        let mut d = DraftHead::new(&[5, 6, 7, 5, 8], 4, 2);
        d.observe(&[100, 6]);
        assert_eq!(d.shortlist(), vec![6, 100, 5, 7]);
        assert_eq!(d.method(), HeadMethod::Shortlist);
        d.report(false);
        d.report(true);
        d.report(false);
        assert_eq!(d.method(), HeadMethod::Shortlist);
        d.report(false);
        assert_eq!(d.method(), HeadMethod::Full);
        d.recover = 2;
        d.report(true);
        d.report(true);
        assert_eq!(d.method(), HeadMethod::Shortlist);
        assert_eq!((d.accepted, d.rejected, d.fallbacks), (3, 3, 1));
    }
}
