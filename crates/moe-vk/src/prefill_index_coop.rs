//! Indexer scores of a prompt chunk through the matrix instructions, with the exact lists.
//!
//! The matrix instructions take FP16, so their scores are off by a little. They only sieve:
//!
//! 1. [`pack_source`]: the keys as FP16 rows, and per block of 16 keys the largest norm and
//!    the largest norm of the rounding error.
//! 2. [`score_source`]: coarse scores of 16 query rows against 256 keys per workgroup.
//! 3. [`select_source`]: `t` is the `topk`-th best coarse score (to 24 bits; the band covers
//!    the rest) and `eps` a bound on the distance of a coarse score to the exact one. The exact threshold then lies within
//!    `eps` of `t`: what is above `t + 2 eps` is selected, what is below `t - 2 eps` is not,
//!    and only the rest is scored again with the arithmetic of [`super::attn`]. The list is
//!    the one the exact scores give, ties included.
//!
//! The bound, per head with query `q` and key `k` and their rounded values `q'`, `k'`:
//! `|q.k - q'.k'| <= |q| |k - k'| + |q - q'| |k'|` (Cauchy-Schwarz), plus the rounding of
//! both sums ([`SUMS`]). A rounded value below the normal range counts as lost, so the bound also
//! holds where a device flushes it.
//!
//! Vulkan promises nothing about the matrix instruction: its order and its internal precision are
//! left to the driver. The maker of the device documents it: products and sums in binary32,
//! rounded to the nearest (RDNA3.5 instruction set architecture, 7.9 and `V_DOT2_F32_F16`).
//! The bound takes the worst case of binary32: any order of the 128 products, and every single
//! step rounded to either neighbour.

use super::attn::{PfAttnKernel, PfAttnKey};
use crate::error::{Error, Result};
use crate::kernelgen::{def, header};

/// Query rows per tile of the coarse scores.
pub const TILE: u32 = 16;
/// Keys per workgroup of the coarse scores.
pub const KEYS: u32 = 256;
/// Keys per block of the norms.
pub const BLOCK: u32 = 16;
/// Positions per row that may be scored again; more take the exact path.
pub const BAND: u32 = 1024;
/// Rounding of both sums of 128 products, relative to the product of the norms.
///
/// With `u = 2^-23`, the distance to the farther neighbour: the coarse sum has 128 products and
/// at most 128 additions in one chain, 129 `u` in any order; the exact one 33 in a lane and two
/// between them; weights and heads take 5 on either side, the ends of the band 2. That is 176 `u`,
/// `2.1e-5`.
pub const SUMS: f32 = 2.2e-5;
/// Added to the norms: more than what a square below the range of binary32 can take from them.
const TINY: f32 = 1e-17;
/// Rounds the norms and the bound itself up.
const UP: f32 = 1.0001;
const UP_EPS: f32 = 1.001;

/// Bytes of the packed keys, the norms of their blocks and the largest of these for `context`
/// positions.
pub fn bytes(context: u32) -> u64 {
    u64::from(context) * 256 + u64::from(context.div_ceil(BLOCK)) * 8 + 8
}

/// Bytes of the scores of `batch` rows; the bits of long rows use the same buffer.
pub fn scores_bytes(batch: u32, context: u32, long: u32) -> u64 {
    let batch = u64::from(batch);
    (batch * u64::from(context.min(long)) * 4).max(batch * u64::from(context.div_ceil(32)) * 4)
}

/// Earlier rows whose lists give the floors of a group, and the rows between them.
pub const LISTS: u32 = 16;
/// See [`LISTS`].
pub const STRIDE: u32 = super::index_pick::GROUP / LISTS;
/// Bits a long row may keep before its floor is raised.
pub const MOST: u32 = 24_576;

/// Bytes of the buffers long rows need besides: scratch of the exact selection, union,
/// bitmap, floors and marks, the last lists of every attention layer.
pub fn long_bytes(context: u32, layers: u32, topk: u32) -> [u64; 5] {
    use super::index_pick::{GROUP, pick_words, union_words};
    let scratch = pick_words().max(union_words(LISTS, topk));
    [
        u64::from(GROUP) * u64::from(scratch) * 4,
        u64::from(union_words(LISTS, topk)) * 4,
        u64::from(context.div_ceil(32)) * 4,
        super::index_pick::floor_bytes(),
        u64::from(layers) * u64::from(GROUP) * u64::from(topk) * 4,
    ]
}

/// Rows at a time whose scores over a whole `context` fit the buffer of the bits.
pub fn rest_rows(batch: u32, context: u32, long: u32) -> u32 {
    use super::index_pick::{GROUP, REST_ROWS};
    let rows = scores_bytes(batch, context, long) / 4 / u64::from(context.max(1));
    let rows = rows.min(u64::from(GROUP)) as u32;
    rows / REST_ROWS * REST_ROWS
}

/// Positions of a row whose coarse scores are kept ([`score_source`], [`select_source`]);
/// `long` of these functions. Longer rows leave a bit per position ([`mask_source`]).
pub const LONG: u32 = 131_072;

fn check(k: &PfAttnKey) -> Result<()> {
    if k.shape.idx_dim != 128
        || k.shape.idx_heads != 4
        || !k.context.is_multiple_of(KEYS)
        || !k.strict
    {
        return Err(Error::Plan("coarse indexer: unsupported shape".into()));
    }
    Ok(())
}

fn defs(o: &mut String, k: &PfAttnKey, scap: u32) {
    for (n, v) in [
        ("IH", k.shape.idx_heads),
        ("DI", k.shape.idx_dim),
        ("TOPK", k.shape.topk),
        ("LCAP", k.context),
        ("QT", TILE),
        ("NORMS", k.context * (k.shape.idx_dim / 2)),
        (
            "LARGEST",
            k.context * (k.shape.idx_dim / 2) + k.context.div_ceil(BLOCK) * 2,
        ),
        ("SCAP", scap),
    ] {
        def(o, n, v);
    }
}

/// FP16 bits (nearest, ties to even) and the error of the value a device may use for them.
const HALF: &str = r#"
uint f2h(float f) {
    uint x = floatBitsToUint(f);
    uint sg = (x >> 16u) & 0x8000u;
    uint ax = x & 0x7fffffffu;
    if (ax >= 0x477ff000u) return sg | 0x7c00u;
    uint e = ax >> 23u;
    if (e < 102u) return sg;
    uint m = (ax & 0x007fffffu) | 0x00800000u;
    uint sh = e >= 113u ? 13u : 126u - e;
    uint q = m >> sh;
    uint rem = m & ((1u << sh) - 1u);
    uint hb = 1u << (sh - 1u);
    if (rem > hb || (rem == hb && (q & 1u) != 0u)) q++;
    return sg | (e >= 113u ? ((e - 112u) << 10u) + (q - 1024u) : q);
}
// Error of a rounded value; below the normal range all of it.
float lost(float f, uint h) {
    if ((h & 0x7c00u) == 0u) return abs(f);
    return abs(f - uintBitsToFloat(((h & 0x8000u) << 16u) | ((((h >> 10u) & 31u) + 112u) << 23u) | ((h & 1023u) << 13u)));
}
"#;

const UNIT: &str = "#define UNIT (FIRST + gl_WorkGroupID.y + pc.p[15])\n";

const PACK: &str = r#"
layout(std430, set = 0, binding = 1) writeonly buffer B1 { uint h[]; } KH;
layout(std430, set = 0, binding = 3) readonly buffer B3 { float m[]; } MR;
shared float nn[16 * 64];
shared float ne[16 * 64];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint first = UNIT * 16u;
    uint count = min(LCAP, pc.p[5] + LIVE);
    if (first >= count) return;
    for (uint r = 0u; r < 16u; r++) {
        float a = 0.0;
        float b = 0.0;
        if (first + r < count) {
            uint at = (first + r) * DI + lane * 2u;
            a = MR.m[at];
            b = MR.m[at + 1u];
        }
        uint ha = f2h(a);
        uint hb = f2h(b);
        if (first + r < count) KH.h[((first + r) * DI >> 1u) + lane] = ha | (hb << 16u);
        float ea = lost(a, ha);
        float eb = lost(b, hb);
        nn[r * 64u + lane] = a * a + b * b;
        ne[r * 64u + lane] = ea * ea + eb * eb;
    }
    barrier();
    // One lane per key adds up, the largest wins.
    if (lane < 16u) {
        float n = 0.0;
        float e = 0.0;
        for (uint i = 0u; i < 64u; i++) {
            n += nn[lane * 64u + i];
            e += ne[lane * 64u + i];
        }
        nn[lane * 64u] = n;
        ne[lane * 64u] = e;
    }
    barrier();
    if (lane == 0u) {
        float n = 0.0;
        float e = 0.0;
        for (uint r = 0u; r < 16u; r++) {
            n = max(n, nn[r * 64u]);
            e = max(e, ne[r * 64u]);
        }
        // The norm of the rounded key: at most the norm plus the error.
        float en = sqrt(e) * UP + TINY;
        KH.h[NORMS + UNIT * 2u] = floatBitsToUint(sqrt(n) * UP + en);
        KH.h[NORMS + UNIT * 2u + 1u] = floatBitsToUint(en);
    }
}
"#;

/// Unit = 16 positions: binding 1 packed keys, 3 mirror.
pub fn pack_source(k: &PfAttnKey) -> Result<(String, String)> {
    check(k)?;
    let id = format!("pf16/index-pack/l{}", k.context);
    let mut o = header(64, true, &id);
    defs(&mut o, k, k.context);
    o.push_str(&format!("#define UP {UP:?}\n#define TINY {TINY:?}\n"));
    o.push_str(HALF);
    o.push_str(UNIT);
    o.push_str(PACK);
    Ok((id, o))
}

const EXTENSIONS: &str = "#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : enable
";

const SCORE: &str = r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { float a[]; } AW;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uvec4 h[]; } KH;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { float s[]; } SC;
#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
// Spare halves between two rows keep them out of the same banks.
#define QSTEP (DI + 8u)
shared f16vec4 qs[QT * IH * QSTEP / 4u];
shared float oms[QT * IH];
shared float scr[4u * 1024u];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = gl_SubgroupInvocationID;
    uint sg = gl_SubgroupID;
    uint seq = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint u0 = (FIRST + pc.p[15] + seq % gl_NumWorkGroups.y) * QT;
    uint block = seq / gl_NumWorkGroups.y;
    uint last = min(pc.p[9] + u0 + QT, LIVE);
    if (last <= pc.p[9] + u0) return;
    uint cmax = pc.p[5] + last;
    if (cmax <= TOPK || block * 256u >= cmax) return;
    for (uint i = tid; i < QT * IH * (DI / 4u); i += 128u) {
        uint r = i / (DI / 4u);
        uint c = i % (DI / 4u);
        uint row = pc.p[9] + u0 + r / IH;
        uvec4 h = uvec4(0u);
        if (row < LIVE) {
            uint at = pc.p[4] + (row * IH + r % IH) * DI + c * 4u;
            h = uvec4(f2h(AW.a[at]), f2h(AW.a[at + 1u]), f2h(AW.a[at + 2u]), f2h(AW.a[at + 3u]));
        }
        qs[r * (QSTEP / 4u) + c] = f16vec4(unpackFloat2x16(h.x | (h.y << 16u)), unpackFloat2x16(h.z | (h.w << 16u)));
    }
    for (uint i = tid; i < QT * IH; i += 128u) {
        uint row = pc.p[9] + u0 + i / IH;
        oms[i] = row < LIVE ? AW.a[pc.p[7] + row * 8u + i % IH] : 0.0;
    }
    barrier();
    uint s0 = block * 256u + sg * 64u;
    if (s0 >= cmax) return;
    CM_C acc[16];
    [[unroll]] for (uint i = 0u; i < 16u; i++) acc[i] = CM_C(0.0);
    CM_A fa[4];
    CM_B fb[4];
    [[unroll]] for (uint t = 0u; t < DI / 16u; t++) {
        [[unroll]] for (uint i = 0u; i < 4u; i++)
            coopMatLoad(fa[i], qs, (i * 16u * QSTEP + t * 16u) / 4u, QSTEP / 4u, gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for (uint j = 0u; j < 4u; j++)
            coopMatLoad(fb[j], KH.h, ((s0 + j * 16u) * DI + t * 16u) / 8u, DI / 8u, gl_CooperativeMatrixLayoutColumnMajor);
        [[unroll]] for (uint i = 0u; i < 4u; i++)
            [[unroll]] for (uint j = 0u; j < 4u; j++)
                acc[i * 4u + j] = coopMatMulAdd(fa[i], fb[j], acc[i * 4u + j]);
    }
    uint base = sg * 1024u;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        [[unroll]] for (uint j = 0u; j < 4u; j++)
            coopMatStore(acc[i * 4u + j], scr, base + j * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        for (uint z = lane; z < 256u; z += 32u) {
            uint q = z >> 6u;
            uint c = z & 63u;
            uint u = u0 + i * 4u + q;
            uint row = pc.p[9] + u;
            uint s = s0 + c;
            uint cnt = pc.p[5] + row + 1u;
            if (row >= LIVE || s >= cnt || cnt <= TOPK) continue;
            uint at = base + (c >> 4u) * 256u + q * 64u + (c & 15u);
            float score = 0.0;
            for (uint h = 0u; h < IH; h++) score += oms[(i * 4u + q) * IH + h] * max(scr[at + h * 16u], 0.0);
            SC.s[u * SCAP + s] = score;
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
    }
}
"#;

/// Unit = 16 rows of the query batch, x = 256 positions; neighbouring workgroups take the
/// same keys for other rows. Bindings: 2 attention work, 3 packed keys, 5 scores.
pub fn score_source(k: &PfAttnKey, long: u32) -> Result<(String, String)> {
    check(k)?;
    let scap = k.context.min(long);
    let id = format!(
        "pf16/index-score/t{TILE}-k{}-l{}-s{scap}",
        k.shape.topk, k.context
    );
    let mut o = header(128, true, &id).replacen("#version 450\n", EXTENSIONS, 1);
    defs(&mut o, k, scap);
    o.push_str(HALF);
    o.push_str(SCORE);
    Ok((id, o))
}

const BAND_SHARED: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1n { uint h[]; } KN;
shared vec4 part_n[LS];
shared vec4 part_e[LS];
shared uint band_at[BAND];
shared uint band_key[BAND];
shared uint band_in[BAND];
shared uint band_link[BAND];
shared uint band_n;
shared uint band_gt;
shared uint totals[LS];
"#;

// The inverse of `skey`; and the exact score of a position: the operations of the tiled score kernel.
const EXACT: &str = r#"
float unkey(uint k) {
    return uintBitsToFloat((k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k);
}
float exact_score(uint row, uint s) {
    vec4 key[DI / 4u];
    for (uint j = 0u; j < DI / 4u; j++) key[j] = MRV.v[(s * DI >> 2u) + j];
    PREC float score = 0.0;
    for (uint h = 0u; h < IH; h++) {
        uint qb = (pc.p[4] + (row * IH + h) * DI) >> 2u;
        PREC vec4 acc = vec4(0.0);
        for (uint j = 0u; j < DI / 4u; j++) {
            PREC vec4 p = AWV.v[qb + j] * key[j];
            acc += p;
        }
        PREC float s01 = acc.x + acc.y;
        PREC float s23 = acc.z + acc.w;
        PREC float d = s01 + s23;
        float relu = max(d, 0.0);
        PREC float term = uintBitsToFloat(AWU.u[pc.p[7] + row * 8u + h]) * relu;
        score += term;
    }
    if (floatBitsToUint(score) == 0x80000000u) score = 0.0;
    return score;
}
// Bound on |coarse - exact| for every visible position of the row.
float bound(uint row, uint cnt) {
    uint lane = gl_LocalInvocationID.x;
    vec4 n = vec4(0.0);
    vec4 e = vec4(0.0);
    if (lane < DI) {
        for (uint h = 0u; h < IH; h++) {
            float v = AW.a[pc.p[4] + (row * IH + h) * DI + lane];
            float x = lost(v, f2h(v));
            n[h] = v * v;
            e[h] = x * x;
        }
    }
    n = subgroupAdd(n);
    e = subgroupAdd(e);
    // Over all keys of the chunk, also those behind the row: a little wider, one read.
    vec2 k = vec2(uintBitsToFloat(KN.h[LARGEST]), uintBitsToFloat(KN.h[LARGEST + 1u]));
    if (subgroupElect()) {
        part_n[gl_SubgroupID] = n;
        part_e[gl_SubgroupID] = e;
    }
    barrier();
    n = vec4(0.0);
    e = vec4(0.0);
    for (uint i = 0u; i < gl_NumSubgroups; i++) {
        n += part_n[i];
        e += part_e[i];
    }
    barrier();
    float eps = 0.0;
    for (uint h = 0u; h < IH; h++) {
        float nq = sqrt(n[h]) * UP + TINY;
        float eq = sqrt(e[h]) * UP + TINY;
        float w = abs(uintBitsToFloat(AWU.u[pc.p[7] + row * 8u + h]));
        eps += w * (nq * k.y + eq * k.x + SUMS * nq * k.x);
    }
    return eps * UP_EPS;
}
"#;

// Runs after three radix rounds over coarse scores: the low eight bits of the threshold are
// open, the band takes them in. Every lane meets its positions twice in the same order, so
// it finds its members of the band again through a chain of slots. Returns with the list
// written, or goes on to a second pass over exact scores.
const BAND_STEP: &str = r#"
    if (pass_ == 0u) {
        float lo = unkey(prefix) - 2.0 * eps;
        float hi = unkey(prefix | 255u) + 2.0 * eps;
        uint gt = 0u;
        uint head = BAND;
        uint tail = BAND;
        for (uint s = lane; s < cnt; s += LS) {
            float c = SC.s[sb + s];
            if (c > hi) gt++;
            else if (c >= lo) {
                uint slot = atomicAdd(band_n, 1u);
                if (slot < BAND) {
                    band_at[slot] = s;
                    if (tail < BAND) band_link[tail] = slot;
                    else head = slot;
                    tail = slot;
                }
            }
        }
        atomicAdd(band_gt, gt);
        barrier();
        uint above = band_gt;
        uint inside = band_n;
        // The comparisons are false for a bound that is not a number.
        if (eps >= 0.0 && eps < 1e30 && inside <= BAND && above <= TOPK && above + inside >= TOPK) {
            uint need = TOPK - above;
            for (uint i = lane; i < inside; i += LS) band_key[i] = skey(exact_score(row, band_at[i]));
            barrier();
            for (uint i = lane; i < inside; i += LS) {
                uint k = band_key[i];
                uint at = band_at[i];
                uint better = 0u;
                for (uint j = 0u; j < inside; j++)
                    better += (band_key[j] > k || (band_key[j] == k && band_at[j] < at)) ? 1u : 0u;
                band_in[i] = better < need ? 1u : 0u;
            }
            barrier();
            uint out_ = 0u;
            for (uint s0 = 0u; s0 < cnt; s0 += LS) {
                uint s = s0 + lane;
                uint take = 0u;
                if (s < cnt) {
                    float c = SC.s[sb + s];
                    if (c > hi) take = 1u;
                    else if (c >= lo) {
                        take = band_in[head];
                        head = band_link[head];
                    }
                }
                uint tx = subgroupExclusiveAdd(take);
                uint tsum = subgroupAdd(take);
                if (subgroupElect()) totals[gl_SubgroupID] = tsum;
                barrier();
                uint tt = 0u;
                for (uint i = 0u; i < gl_NumSubgroups; i++) {
                    if (i < gl_SubgroupID) tx += totals[i];
                    tt += totals[i];
                }
                if (take == 1u) AWU.u[pc.p[10] + u * TOPK + out_ + tx] = s;
                out_ += tt;
                barrier();
            }
            if (lane == 0u) { STAT }
            return;
        }
        // Too many close ones: this row from exact scores.
        for (uint s = lane; s < cnt; s += LS) SC.s[sb + s] = exact_score(row, s);
        barrier();
        memoryBarrierBuffer();
        inside = 0xFFFFFFFFu;
        if (lane == 0u) { STAT }
        continue;
    }
"#;

/// Unit = one row of the query batch; binding 1 packed keys, the others as in
/// [`super::attn`]. With `stats` the number of positions scored again (`u32::MAX`: all) goes
/// behind that many rows of scores, for measurements.
pub fn select_source(k: &PfAttnKey, stats: Option<u32>, long: u32) -> Result<(String, String)> {
    check(k)?;
    let base = PfAttnKey {
        kernel: PfAttnKernel::SelectScan,
        ..*k
    };
    let mut s = base.glsl()?;
    let id = format!(
        "pf16/index-select/k{}-l{}-s{}{}",
        k.shape.topk,
        k.context,
        k.context.min(long),
        if stats.is_some() { "/stats" } else { "" }
    );
    let mut change = |from: &str, to: &str| -> Result<()> {
        if s.matches(from).count() != 1 {
            return Err(Error::Plan(format!("coarse selection: {from}")));
        }
        s = s.replacen(from, to, 1);
        Ok(())
    };
    change(
        &format!("// generated kernel: {}\n", base.id()),
        &format!("// generated kernel: {id}\n"),
    )?;
    let stat = stats.map_or(String::new(), |rows| {
        format!("SC.s[{rows}u * SCAP + u] = uintBitsToFloat(inside);")
    });
    let largest = k.context * (k.shape.idx_dim / 2) + k.context.div_ceil(BLOCK) * 2;
    let scap = k.context.min(long);
    change(
        "shared uint hist[256];\n",
        &format!(
            "#define BAND {BAND}u\n#define LARGEST {largest}u\n#define SCAP {scap}u\n#define UP {UP:?}\n#define UP_EPS {UP_EPS:?}\n#define SUMS {SUMS:?}\n#define TINY {TINY:?}\n#define STAT {stat}\n{HALF}{BAND_SHARED}shared uint hist[256];\n"
        ),
    )?;
    change("\nvoid main() {\n", &format!("{EXACT}\nvoid main() {{\n"))?;
    change("    uint sb = u * LCAP;\n", "    uint sb = u * SCAP;\n")?;
    change(
        "    uint prefix = 0u;\n    uint want = TOPK;\n",
        "    if (lane == 0u) { band_n = 0u; band_gt = 0u; }\n    float eps = bound(row, cnt);\n    for (uint pass_ = 0u; pass_ < 2u; pass_++) {\n    uint prefix = 0u;\n    uint want = TOPK;\n",
    )?;
    change(
        "for (int round = 3; round >= 0; round--) {",
        "for (int round = 3; round >= int(1u - pass_); round--) {",
    )?;
    let mark = "    // prefix is the threshold key;";
    change(mark, &format!("{BAND_STEP}{mark}"))?;
    let end = s
        .rfind('}')
        .ok_or_else(|| Error::Plan("coarse selection: end".into()))?;
    s.insert_str(end, "    }\n");
    Ok((id, s))
}

/// Names of the kernels for all rows and for the marked ones.
const AGAIN: [&str; 2] = ["", "-again"];

const LARGEST: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint h[]; } KH;
shared vec2 part[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint blocks = (min(LCAP, pc.p[5] + LIVE) + 15u) / 16u;
    vec2 k = vec2(0.0);
    for (uint b = lane; b < blocks; b += LS)
        k = max(k, vec2(uintBitsToFloat(KH.h[NORMS + b * 2u]), uintBitsToFloat(KH.h[NORMS + b * 2u + 1u])));
    part[lane] = k;
    barrier();
    if (lane == 0u) {
        for (uint i = 1u; i < LS; i++) k = max(k, part[i]);
        KH.h[LARGEST] = floatBitsToUint(k.x);
        KH.h[LARGEST + 1u] = floatBitsToUint(k.y);
    }
}
"#;

/// After [`pack_source`], one unit: the largest norms of all blocks. Binding 1: packed keys.
pub fn largest_source(k: &PfAttnKey) -> Result<(String, String)> {
    check(k)?;
    let id = format!("pf16/index-largest/l{}", k.context);
    let mut o = header(256, true, &id);
    defs(&mut o, k, k.context);
    o.push_str(LARGEST);
    Ok((id, o))
}

const LOWER: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint h[]; } KH;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float a[]; } AW;
layout(std430, set = 0, binding = 5) buffer B5 { float t[]; } FL;
shared vec2 part[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    if (row >= LIVE) return;
#ifdef AGAIN
    if (FL.t[AGAIN + u] == 0.0) return;
#endif
    // Two values per lane and head.
    vec2 sum[IH];
    for (uint h = 0u; h < IH; h++) {
        uint at = pc.p[4] + (row * IH + h) * DI + lane * 2u;
        vec2 v = vec2(AW.a[at], AW.a[at + 1u]);
        vec2 x = vec2(lost(v.x, f2h(v.x)), lost(v.y, f2h(v.y)));
        sum[h] = vec2(dot(v, v), dot(x, x));
    }
    float kn = uintBitsToFloat(KH.h[LARGEST]);
    float ke = uintBitsToFloat(KH.h[LARGEST + 1u]);
    float eps = 0.0;
    for (uint h = 0u; h < IH; h++) {
        part[lane] = sum[h];
        barrier();
        if (lane == 0u) {
            vec2 s = vec2(0.0);
            for (uint i = 0u; i < LS; i++) s += part[i];
            float nq = sqrt(s.x) * UP + TINY;
            float eq = sqrt(s.y) * UP + TINY;
            eps += abs(AW.a[pc.p[7] + row * 8u + h]) * (nq * ke + eq * kn + SUMS * nq * kn);
        }
        barrier();
    }
    if (lane == 0u) {
        eps *= UP_EPS;
        // The comparison is false for a bound that is not a number: every position stays then.
        FL.t[u] = eps < 1e30 ? FL.t[u] - eps : uintBitsToFloat(0xFF800000u);
    }
}
"#;

/// Unit = one row: takes the bound off its floor ([`super::index_pick::Kind::Floor`]), so that
/// a coarse score below it is an exact score below the floor. Bindings: 1 packed keys, 2
/// attention work, 5 floors. `again`: only the rows [`super::index_pick::Kind::Thin`] marked.
pub fn lower_source(k: &PfAttnKey, again: bool) -> Result<(String, String)> {
    check(k)?;
    let id = format!(
        "pf16/index-lower{}/l{}",
        AGAIN[usize::from(again)],
        k.context
    );
    let mut o = header(64, true, &id);
    defs(&mut o, k, k.context);
    if again {
        def(&mut o, "AGAIN", super::index_pick::GROUP);
    }
    o.push_str(&format!(
        "#define UP {UP:?}\n#define UP_EPS {UP_EPS:?}\n#define SUMS {SUMS:?}\n#define TINY {TINY:?}\n"
    ));
    o.push_str(HALF);
    o.push_str(UNIT);
    o.push_str(LOWER);
    Ok((id, o))
}

/// [`score_source`] for long rows: one bit per position, set where the coarse score is at or
/// above the lowered floor. Bindings: 1 floors, 2 attention work, 3 packed keys, 5 bits
/// (`context / 32` words per row). `again`: only the rows
/// [`super::index_pick::Kind::Thin`] marked; the others keep their bits.
pub fn mask_source(k: &PfAttnKey, again: bool) -> Result<(String, String)> {
    let (score, mut s) = score_source(k, k.context)?;
    let id = format!(
        "pf16/index-mask{}/t{TILE}-k{}-l{}",
        AGAIN[usize::from(again)],
        k.shape.topk,
        k.context
    );
    let group = super::index_pick::GROUP;
    let (skip, only) = if again {
        (
            format!(
                "    float marks = 0.0;\n    for (uint i = 0u; i < QT; i++) marks += pc.p[9] + u0 + i < LIVE ? FL.t[{group}u + u0 + i] : 0.0;\n    if (marks == 0.0) return;\n"
            ),
            format!(" && FL.t[{group}u + u0 + i / 8u] != 0.0"),
        )
    } else {
        (String::new(), String::new())
    };
    for (from, to) in [
        (
            score,
            id.clone(),
        ),
        (
            "layout(std430, set = 0, binding = 5) writeonly buffer B5 { float s[]; } SC;\n".into(),
            "layout(std430, set = 0, binding = 1) readonly buffer B1 { float t[]; } FL;\nlayout(std430, set = 0, binding = 5) writeonly buffer B5 { uint m[]; } BITS;\nshared uint bits[QT * 8u];\n".into(),
        ),
        (
            "    for (uint i = tid; i < QT * IH; i += 128u) {\n".into(),
            "    for (uint i = tid; i < QT * 8u; i += 128u) bits[i] = 0u;\n    for (uint i = tid; i < QT * IH; i += 128u) {\n".into(),
        ),
        (
            "    for (uint i = tid; i < QT * IH * (DI / 4u); i += 128u) {\n".into(),
            format!("{skip}    for (uint i = tid; i < QT * IH * (DI / 4u); i += 128u) {{\n"),
        ),
        (
            "    if (s0 >= cmax) return;\n    CM_C acc[16];".into(),
            "    CM_C acc[16];".into(),
        ),
        (
            "            SC.s[u * SCAP + s] = score;\n".into(),
            "            if (score >= FL.t[u]) atomicOr(bits[(i * 4u + q) * 8u + sg * 2u + (c >> 5u)], 1u << (c & 31u));\n".into(),
        ),
    ] {
        if s.matches(from.as_str()).count() != 1 {
            return Err(Error::Plan(format!("coarse bits: {from}")));
        }
        s = s.replacen(from.as_str(), &to, 1);
    }
    let end = s
        .rfind('}')
        .ok_or_else(|| Error::Plan("coarse bits: end".into()))?;
    s.insert_str(
        end,
        &format!("    barrier();\n    for (uint i = tid; i < QT * 8u; i += 128u)\n        if (pc.p[9] + u0 + i / 8u < LIVE{only}) BITS.m[(u0 + i / 8u) * (LCAP / 32u) + block * 8u + i % 8u] = bits[i];\n"),
    );
    Ok((id, s))
}

/// The same steps on the host, for tests and for judging captured keys and queries.
pub mod twin {
    use super::{BAND, BLOCK, SUMS, TINY, UP, UP_EPS};
    use crate::prefill::f16::attn::{f2h, h2f};
    use moe_twin::attn::{score_ref, select_reference};

    fn lost(v: f32) -> f32 {
        let h = f2h(v);
        if h & 0x7c00 == 0 {
            v.abs()
        } else {
            (v - h2f(h)).abs()
        }
    }

    fn norm(v: impl Iterator<Item = f32>) -> f32 {
        v.map(|x| x * x).sum::<f32>().sqrt() * UP + TINY
    }

    /// What a device may use for a value: the nearest, small ones kept or lost.
    pub fn coarse_value(v: f32, flush: bool) -> f32 {
        let h = f2h(v);
        if flush && h & 0x7c00 == 0 {
            0.0
        } else {
            h2f(h)
        }
    }

    /// The bound of a query over keys (rows of 128).
    pub fn bound(q: &[f32], omega: &[f32], keys: &[f32]) -> f32 {
        let (mut kn, mut ke) = (0f32, 0f32);
        for k in keys
            .chunks(128 * BLOCK as usize)
            .flat_map(|b| b.chunks(128))
        {
            let e = norm(k.iter().map(|v| lost(*v)));
            kn = kn.max(norm(k.iter().copied()) + e);
            ke = ke.max(e);
        }
        let mut eps = 0f32;
        for (qh, w) in q.chunks(128).zip(omega) {
            let n = norm(qh.iter().copied());
            let e = norm(qh.iter().map(|v| lost(*v)));
            eps += w.abs() * (n * ke + e * kn + SUMS * n * kn);
        }
        eps * UP_EPS
    }

    /// The list from coarse scores and the number of positions scored again (`None`: all).
    pub fn select(
        coarse: &[f32],
        eps: f32,
        topk: usize,
        exact: impl Fn(usize) -> f32,
    ) -> (Vec<u32>, Option<usize>) {
        let mut sorted = coarse.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        // The low eight bits of the threshold stay open.
        let bits = (sorted[topk - 1] + 0.0).to_bits();
        let ends = [bits & !255, bits | 255].map(f32::from_bits);
        let lo = ends[0].min(ends[1]) - 2.0 * eps;
        let hi = ends[0].max(ends[1]) + 2.0 * eps;
        let above = coarse.iter().filter(|c| **c > hi).count();
        let band: Vec<usize> = (0..coarse.len())
            .filter(|i| coarse[*i] <= hi && coarse[*i] >= lo)
            .collect();
        let fits = band.len() <= BAND as usize && above <= topk && above + band.len() >= topk;
        if !(0.0..1e30).contains(&eps) || !fits {
            let all: Vec<f32> = (0..coarse.len()).map(exact).collect();
            return (select_reference(&all, topk), None);
        }
        let mut order: Vec<(f32, usize)> = band.iter().map(|i| (exact(*i), *i)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut list: Vec<u32> = (0..coarse.len())
            .filter(|i| coarse[*i] > hi)
            .chain(order[..topk - above].iter().map(|(_, i)| *i))
            .map(|i| i as u32)
            .collect();
        list.sort_unstable();
        (list, Some(band.len()))
    }

    /// Result of [`judge`].
    #[derive(Debug)]
    pub struct Judged {
        /// The sieve gives the exact list.
        pub same: bool,
        /// Positions scored again; `None`: all.
        pub again: Option<usize>,
        /// Largest distance over the bound.
        pub used: f32,
    }

    /// Exact list against the list by the sieve.
    pub fn judge(q: &[f32], omega: &[f32], keys: &[f32], topk: usize, flush: bool) -> Judged {
        let exact: Vec<f32> = keys.chunks(128).map(|k| score_ref(q, omega, k)).collect();
        let round = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| coarse_value(*x, flush)).collect() };
        let q16 = round(q);
        let coarse: Vec<f32> = keys
            .chunks(128)
            .map(|k| {
                let k16 = round(k);
                let head = |(qh, w): (&[f32], &f32)| {
                    // Another order of sums than the exact path.
                    let d = qh.iter().zip(&k16).fold(0f32, |a, (x, y)| a + x * y);
                    w * d.max(0.0)
                };
                q16.chunks(128).zip(omega).map(head).sum()
            })
            .collect();
        let eps = bound(q, omega, keys);
        let far = coarse.iter().zip(&exact).map(|(c, s)| (c - s).abs());
        let used = far.fold(0f32, f32::max) / eps.max(f32::MIN_POSITIVE);
        let (list, again) = select(&coarse, eps, topk, |i| exact[i]);
        Judged {
            same: list == select_reference(&exact, topk),
            again,
            used,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_twin::attn::{AttnShape, select_reference};

    fn key(context: u32) -> PfAttnKey {
        PfAttnKey {
            kernel: PfAttnKernel::ScoreTiled(8),
            context,
            shape: AttnShape::NANO,
            strict: true,
        }
    }

    #[test]
    fn sources_translate() {
        let Some(mut k) = crate::kernels::for_test("sources_translate") else {
            return;
        };
        for context in [8192, 24576, 65536, 1 << 20] {
            let key = key(context);
            for make in [pack_source, largest_source] {
                k.compiler.spirv(&make(&key).unwrap().1).unwrap();
            }
            for again in [false, true] {
                let (_, g) = lower_source(&key, again).unwrap();
                k.compiler.spirv(&g).unwrap();
                crate::prefill::f16::spirv(&k, &mask_source(&key, again).unwrap().1).unwrap();
            }
            crate::prefill::f16::spirv(&k, &score_source(&key, LONG).unwrap().1).unwrap();
            for stats in [None, Some(256)] {
                let (_, g) = select_source(&key, stats, LONG).unwrap();
                k.compiler.spirv(&g).unwrap();
            }
        }
        let mut other = key(8192);
        other.shape.idx_dim = 64;
        assert!(score_source(&other, LONG).is_err());
    }

    #[test]
    fn the_sieve_gives_the_exact_list() {
        for (seed, spread, omega) in [
            (1u64, 1f32, 1f32),
            (2, 1e-5, 1.0),
            (3, 30.0, 0.01),
            (4, 1.0, 0.0),
        ] {
            let n = 1500;
            let mut keys = crate::synth::random_vec(n * 128, spread, seed);
            // Copies give exact ties, also at the threshold.
            for i in (0..n - 1).step_by(3) {
                keys.copy_within(i * 128..(i + 1) * 128, (i + 1) * 128);
            }
            for r in 0..6 {
                let q = crate::synth::random_vec(512, 2.0, 100 * seed + r);
                let w = crate::synth::random_vec(4, omega, 7 + r);
                for flush in [false, true] {
                    let j = twin::judge(&q, &w, &keys, 256, flush);
                    assert!(j.same && j.used <= 1.0, "{seed} {r} {flush} {j:?}");
                }
            }
        }
    }

    /// The next number towards minus or plus infinity: the worst a driver may do for a step.
    fn worst(exact: f64, up: bool) -> f32 {
        let near = exact as f32;
        match (f64::from(near).total_cmp(&exact), up) {
            (std::cmp::Ordering::Less, true) => near.next_up(),
            (std::cmp::Ordering::Greater, false) => near.next_down(),
            _ => near,
        }
    }

    /// A scalar product with every step rounded the same way, one term after the other or in
    /// pairs.
    fn dot_worst(q: &[f32], k: &[f32], up: bool, pairs: bool) -> f32 {
        let add = |a: f32, b: f32| worst(f64::from(a) + f64::from(b), up);
        let product = |(x, y): (&f32, &f32)| worst(f64::from(*x) * f64::from(*y), up);
        let mut terms: Vec<f32> = q.iter().zip(k).map(product).collect();
        if !pairs {
            return terms.into_iter().fold(0.0, add);
        }
        while terms.len() > 1 {
            terms = terms.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        terms[0]
    }

    #[test]
    fn the_bound_covers_the_worst_rounding_in_any_order() {
        let mut most = 0f64;
        for seed in 0..60u64 {
            // All terms of one sign, large ones first: rounding errors that all add up.
            let mut q = crate::synth::random_vec(512, 2.0, 10 + seed);
            let mut keys = crate::synth::random_vec(16 * 128, 1.0, 900 + seed);
            if seed % 2 == 0 {
                q.iter_mut().chain(&mut keys).for_each(|v| *v = v.abs());
            }
            if seed % 3 == 0 {
                q.chunks_mut(128).chain(keys.chunks_mut(128)).for_each(|c| {
                    c.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
                });
            }
            let w = [1.0, 0.5, 2.0, 0.25];
            let eps = f64::from(twin::bound(&q, &w, &keys));
            for k in keys.chunks(128) {
                let round = |v: &[f32]| -> Vec<f32> {
                    v.iter().map(|x| twin::coarse_value(*x, true)).collect()
                };
                for (up, pairs) in [(false, false), (true, false), (false, true), (true, true)] {
                    let score = |q: &[f32], k: &[f32], up: bool| -> f64 {
                        let heads = q.chunks(128).zip(w).map(|(q, w)| {
                            let d = dot_worst(q, k, up, pairs).max(0.0);
                            worst(f64::from(w) * f64::from(d), up)
                        });
                        f64::from(heads.fold(0.0, |a, b| worst(f64::from(a) + f64::from(b), up)))
                    };
                    // The other path with the errors the other way.
                    let far = (score(&round(&q), &round(k), up) - score(&q, k, !up)).abs();
                    assert!(far <= eps, "{seed} {up} {pairs}: {far} above {eps}");
                    most = most.max(far / eps);
                }
            }
        }
        println!("worst rounding uses {most:.3} of the bound");
        assert!(most > 0.05);
    }

    #[test]
    fn a_wrong_bound_is_noticed() {
        let exact: Vec<f32> = (0..600).map(|i| (i * 7919 % 600) as f32).collect();
        let shift = |(i, s): (usize, &f32)| if i % 2 == 0 { s + 2.0 } else { s - 2.0 };
        let coarse: Vec<f32> = exact.iter().enumerate().map(shift).collect();
        let want = select_reference(&exact, 256);
        assert_eq!(twin::select(&coarse, 2.0, 256, |i| exact[i]).0, want);
        assert_ne!(twin::select(&coarse, 0.1, 256, |i| exact[i]).0, want);
    }
}
