//! Indexer of the sparse attention on the device: scores of all visible
//! positions and the exact choice of the best `topk`, without a round trip
//! to the host.
//!
//! ```text
//! idx-score    keys of a page are read once and scored against every row
//!              of the pass that sees the page; first histogram level
//! idx-hist     second and third histogram level (radix 2048, 2048, 1024 on
//!              an order-preserving 32-bit key of the score)
//! idx-count    the threshold key is now known exactly; per chunk of
//!              positions: how many scores are above it, how many equal it
//! idx-compact  prefix over the chunks; writes the chosen positions in
//!              ascending order
//! ```
//!
//! Tie rule of the model specification: among equal scores the lower position
//! wins, and `-0` equals `+0`. Scores are stored with `-0` replaced by `+0`;
//! of the positions whose score equals the threshold, the compaction takes
//! the lowest ones. The result is exactly the first `topk` entries of the
//! order "score descending, position ascending".
//!
//! Nothing here depends on the number of rows of a pass or on the page
//! layout: the score of a position is one fixed sequence of operations.

use crate::attn::AttnLayout;
use crate::kernelgen::header;

#[path = "indexer_block.rs"]
pub mod block;
#[path = "indexer_stream.rs"]
pub mod stream;

/// Lanes per workgroup of the indexer kernels. The histogram scan relies on
/// `LS * 32 == 2048`.
pub const IDX_LS: u32 = 64;

/// The indexer kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdxKernel {
    /// Scores and first histogram level.
    Score,
    /// Histogram levels two and three.
    Hist,
    /// Counts per chunk.
    Count,
    /// Ordered compaction.
    Compact,
}

impl IdxKernel {
    /// Cache key.
    pub fn id(&self, l: &AttnLayout, strict: bool) -> String {
        let name = match self {
            IdxKernel::Score => "idx-score",
            IdxKernel::Hist => "idx-hist",
            IdxKernel::Count => "idx-count",
            IdxKernel::Compact => "idx-compact",
        };
        format!(
            "{name}/{}/{}",
            l.name(),
            if strict { "strict" } else { "fast" }
        )
    }

    /// GLSL source.
    pub fn glsl(&self, l: &AttnLayout, strict: bool) -> String {
        let mut s = header(IDX_LS, strict, &self.id(l, strict));
        s.push_str(&l.defines());
        s.push_str(SKEY);
        let score_fp8;
        s.push_str(match self {
            IdxKernel::Score if l.fp8 => {
                score_fp8 = score_fp8_source();
                &score_fp8
            }
            IdxKernel::Score => SCORE,
            IdxKernel::Hist => HIST,
            IdxKernel::Count => COUNT,
            IdxKernel::Compact => COMPACT,
        });
        with_scan(&s)
    }
}

/// Order-preserving key of a score and the histogram scan.
const SKEY: &str = r#"
// Unsigned key with the order of the float values (the caller has turned
// -0 into +0).
uint skey(float f) {
    uint b = floatBitsToUint(f);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
"#;

/// Finds, in a histogram of 2048 bins at `hb`, the bin that holds the
/// element of rank `need` (1-based, counted from the highest bin): every
/// lane sums 32 bins, lane 0 walks the 64 sums and then the 32 bins of the
/// block. Leaves the bin in `g_digit` and the number of elements in higher
/// bins in `g_above`.
const SCAN: &str = r#"
shared uint blk[LS];
shared uint g_digit;
shared uint g_above;
#define SCAN(hb, need) \
    { uint a_ = 0u; for (uint q_ = 0u; q_ < 32u; q_++) a_ += H.h[(hb) + lane * 32u + q_]; blk[lane] = a_; } \
    barrier(); \
    if (lane == 0u) { \
        uint cum_ = 0u; uint dg_ = 0u; bool found_ = false; \
        for (int b_ = int(LS) - 1; b_ >= 0 && !found_; b_--) { \
            if (cum_ + blk[b_] >= (need)) { \
                for (int q_ = 31; q_ >= 0; q_--) { \
                    uint c_ = H.h[(hb) + uint(b_) * 32u + uint(q_)]; \
                    if (cum_ + c_ >= (need)) { dg_ = uint(b_) * 32u + uint(q_); found_ = true; break; } \
                    cum_ += c_; \
                } \
            } else { cum_ += blk[b_]; } \
        } \
        g_digit = dg_; g_above = cum_; \
    } \
    barrier();
"#;

/// `SCORE` for FP8 stores: page records are decoded, pending slots hold the
/// rounded keys as `f32` (stride `PIS`). The same scores as from `f32`
/// keys with the rounded values.
fn score_fp8_source() -> String {
    let load_old = "    uint kb = pc.p[2] == 0u ? (T.t[tb] + i * DI) >> 2u : (T.t[RT + unit * 16u + 8u + i] * DI) >> 2u;\n    vec4 key[DI / 4u];\n    for (uint j = 0u; j < DI / 4u; j++) key[j] = KEYS.k[kb + j];\n";
    let load_new = r#"    vec4 key[DI / 4u];
    if (pc.p[2] == 0u) {
        uint kb = T.t[tb] + i * IREC;
        vec4 ks = vec4(uintBitsToFloat(KEYS.k[kb + DI / 4u]));
        for (uint j = 0u; j < DI / 4u; j++) key[j] = kv8_dec4(KEYS.k[kb + j]) * ks;
    } else {
        uint kb = T.t[RT + unit * 16u + 8u + i] * PIS;
        for (uint j = 0u; j < DI / 4u; j++) {
            uint o = kb + 4u * j;
            key[j] = uintBitsToFloat(uvec4(KEYS.k[o], KEYS.k[o + 1u], KEYS.k[o + 2u], KEYS.k[o + 3u]));
        }
    }
"#;
    SCORE
        .replace(
            "readonly buffer B1 { vec4 k[]; } KEYS;",
            "readonly buffer B1 { uint k[]; } KEYS;",
        )
        .replace(load_old, load_new)
}

/// Unit = one tile (a page of committed keys, or the pending path of a
/// row). p1 tile table base, p2 mode (0 page tiles, 1 pending tiles).
const SCORE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 k[]; } KEYS;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 a[]; } A;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float s[]; } SC;
layout(std430, set = 0, binding = 4) buffer B4 { uint h[]; } H;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint i = gl_WorkGroupID.x * LS + lane;
    uint tb = pc.p[1] + unit * 4u;
    if (i >= T.t[tb + 1u]) return;
    uint s = T.t[tb + 2u] + i;
    uint mask = T.t[tb + 3u];
    uint kb = pc.p[2] == 0u ? (T.t[tb] + i * DI) >> 2u : (T.t[RT + unit * 16u + 8u + i] * DI) >> 2u;
    vec4 key[DI / 4u];
    for (uint j = 0u; j < DI / 4u; j++) key[j] = KEYS.k[kb + j];
    for (uint r = 0u; r < RMAX; r++) {
        if (((mask >> r) & 1u) == 0u) continue;
        PREC float score = 0.0;
        for (uint h = 0u; h < IH; h++) {
            uint qb = (QI >> 2u) + (r * IH + h) * (DI / 4u);
            PREC vec4 t = vec4(0.0);
            for (uint j = 0u; j < DI / 4u; j++) {
                PREC vec4 p = A.a[qb + j] * key[j];
                t += p;
            }
            PREC float s01 = t.x + t.y;
            PREC float s23 = t.z + t.w;
            PREC float d = s01 + s23;
            float relu = max(d, 0.0);
            PREC float term = uintBitsToFloat(H.h[OMH + r * 8u + h]) * relu;
            score += term;
        }
        if (floatBitsToUint(score) == 0x80000000u) score = 0.0;
        SC.s[r * SCS + s] = score;
        if (T.t[RT + r * 16u + 3u] != 0u) atomicAdd(H.h[r * HS + (skey(score) >> 21u)], 1u);
    }
    // Keys read, for the balance of bytes.
    atomicAdd(H.h[STAT], 1u);
}
"#;

/// Unit = one chunk of `PAGE` positions; rows are looped inside. p1 level
/// (2 or 3).
const HIST: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float s[]; } SC;
layout(std430, set = 0, binding = 2) buffer B2 { uint h[]; } H;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
__SCAN__
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint c = FIRST + gl_WorkGroupID.y;
    uint level = pc.p[1];
    for (uint r = 0u; r < LIVE; r++) {
        uint rt = RT + r * 16u;
        if (T.t[rt + 3u] == 0u) continue;
        uint n = T.t[rt + 5u];
        uint hb = r * HS + (level - 2u) * 2048u;
        uint need = level == 2u ? TOPK : TOPK - H.h[TH + r * 8u + 1u];
        SCAN(hb, need)
        uint digit = g_digit;
        if (c == 0u && lane == 0u) {
            H.h[TH + r * 8u + (level - 2u) * 2u] = digit;
            H.h[TH + r * 8u + (level - 2u) * 2u + 1u] = g_above;
        }
        uint d1 = level == 2u ? digit : H.h[TH + r * 8u];
        for (uint q = 0u; q < PAGE / LS; q++) {
            uint s = c * PAGE + lane * (PAGE / LS) + q;
            if (s >= n) break;
            uint sk = skey(SC.s[r * SCS + s]);
            if ((sk >> 21u) != d1) continue;
            if (level == 2u) atomicAdd(H.h[r * HS + 2048u + ((sk >> 10u) & 2047u)], 1u);
            else if (((sk >> 10u) & 2047u) == digit) atomicAdd(H.h[r * HS + 4096u + (sk & 1023u)], 1u);
        }
        barrier();
    }
}
"#;

/// Unit = one chunk. Writes the threshold key and the number of equal
/// scores to take (chunk 0 only), and per chunk the counts above and equal.
const COUNT: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float s[]; } SC;
layout(std430, set = 0, binding = 2) buffer B2 { uint h[]; } H;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
__SCAN__
shared uint cg[LS];
shared uint ct[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint c = FIRST + gl_WorkGroupID.y;
    for (uint r = 0u; r < LIVE; r++) {
        uint rt = RT + r * 16u;
        if (T.t[rt + 3u] == 0u) continue;
        uint n = T.t[rt + 5u];
        uint need = TOPK - H.h[TH + r * 8u + 1u] - H.h[TH + r * 8u + 3u];
        SCAN(r * HS + 4096u, need)
        uint thr = (H.h[TH + r * 8u] << 21u) | (H.h[TH + r * 8u + 2u] << 10u) | g_digit;
        uint ties = need - g_above;
        if (c == 0u && lane == 0u) {
            H.h[TH + r * 8u + 4u] = thr;
            H.h[TH + r * 8u + 5u] = ties;
        }
        uint g = 0u;
        uint t = 0u;
        for (uint q = 0u; q < PAGE / LS; q++) {
            uint s = c * PAGE + lane * (PAGE / LS) + q;
            if (s >= n) break;
            uint sk = skey(SC.s[r * SCS + s]);
            if (sk > thr) g++;
            else if (sk == thr) t++;
        }
        cg[lane] = g;
        ct[lane] = t;
        barrier();
        for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
            if (lane < st) { cg[lane] += cg[lane + st]; ct[lane] += ct[lane + st]; }
            barrier();
        }
        if (lane == 0u) {
            H.h[CC + (r * MAXC + c) * 2u] = cg[0];
            H.h[CC + (r * MAXC + c) * 2u + 1u] = ct[0];
        }
        barrier();
    }
}
"#;

/// Unit = one chunk. The output index of a chosen position is the number of
/// scores above the threshold before it plus the number of equal scores
/// before it (capped at the number of equal scores taken).
const COMPACT: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float s[]; } SC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint h[]; } H;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { uint s[]; } SEL;
shared uint cg[LS];
shared uint ct[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint c = FIRST + gl_WorkGroupID.y;
    for (uint r = 0u; r < LIVE; r++) {
        uint rt = RT + r * 16u;
        if (T.t[rt + 3u] == 0u) continue;
        uint n = T.t[rt + 5u];
        uint thr = H.h[TH + r * 8u + 4u];
        uint ties = H.h[TH + r * 8u + 5u];
        uint g = 0u;
        uint t = 0u;
        for (uint cc = lane; cc < c; cc += LS) {
            g += H.h[CC + (r * MAXC + cc) * 2u];
            t += H.h[CC + (r * MAXC + cc) * 2u + 1u];
        }
        cg[lane] = g;
        ct[lane] = t;
        barrier();
        for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
            if (lane < st) { cg[lane] += cg[lane + st]; ct[lane] += ct[lane + st]; }
            barrier();
        }
        uint pg = cg[0];
        uint pt = ct[0];
        barrier();
        uint ks[PAGE / LS];
        g = 0u;
        t = 0u;
        for (uint q = 0u; q < PAGE / LS; q++) {
            uint s = c * PAGE + lane * (PAGE / LS) + q;
            ks[q] = 0u;
            if (s >= n) continue;
            ks[q] = skey(SC.s[r * SCS + s]);
            if (ks[q] > thr) g++;
            else if (ks[q] == thr) t++;
        }
        cg[lane] = g;
        ct[lane] = t;
        barrier();
        for (uint l = 0u; l < lane; l++) { pg += cg[l]; pt += ct[l]; }
        for (uint q = 0u; q < PAGE / LS; q++) {
            uint s = c * PAGE + lane * (PAGE / LS) + q;
            if (s >= n) break;
            if (ks[q] > thr) {
                SEL.s[r * TOPK + pg + min(pt, ties)] = s;
                pg++;
            } else if (ks[q] == thr) {
                if (pt < ties) SEL.s[r * TOPK + pg + pt] = s;
                pt++;
            }
        }
        barrier();
    }
}
"#;

/// Replaces the scan placeholder (kept out of the kernels that do not scan).
pub(crate) fn with_scan(src: &str) -> String {
    src.replace("__SCAN__", SCAN)
}

pub use moe_twin::attn::select_reference;

/// Bytes of indexer keys one token reads in one attention layer at a
/// context of `context` tokens (the token itself included), for keys of
/// `idx_dim` values in `f32`: nothing while everything is selected anyway.
pub fn indexer_bytes(context: u64, topk: u64, idx_dim: u64) -> u64 {
    if context <= topk {
        0
    } else {
        context * idx_dim * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_follows_the_tie_rule() {
        // Scores with a tie group at zero (also as -0) across the boundary.
        let scores = [0.0f32, 3.0, -0.0, 0.0, -1.0, 0.0, 2.0];
        assert_eq!(select_reference(&scores, 4), vec![0, 1, 2, 6]);
        assert_eq!(select_reference(&scores, 2), vec![1, 6]);
        assert_eq!(select_reference(&scores, 7), vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(select_reference(&scores, 6), vec![0, 1, 2, 3, 5, 6]);
    }

    #[test]
    fn bytes_per_context() {
        assert_eq!(indexer_bytes(2000, 2048, 128), 0);
        assert_eq!(indexer_bytes(18_000, 2048, 128), 9_216_000);
        assert_eq!(indexer_bytes(262_144, 2048, 128), 134_217_728);
    }
}
