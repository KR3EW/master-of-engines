//! The exact selection of the indexer for long contexts, behind any scores that sieve.
//!
//! For a group of query rows, given the lists an earlier group selected:
//!
//! 1. [`Kind::Union`]: the distinct positions of some of those lists, ascending.
//! 2. [`Kind::Floor`]: per row the `topk`-th best exact score among them. The union leaves
//!    out what is not visible to every row, so the true threshold is not below it: any `topk` visible positions
//!    bound it.
//! 3. The scores of all positions, by whatever kernel is fastest, leave one bit per position:
//!    set where the score is at or above the floor, or could be (`coarse >= floor - eps`).
//! 4. [`Kind::Pick`]: the exact scores of the set bits, and the `topk` best of them, the lower
//!    position first among equals, written ascending. That is the list over all positions.
//!
//! **There is no overflow.** The pick goes through the bits in windows and keeps the best
//! `topk` so far whenever its room runs out. A position that is dropped then has `topk` better
//! ones before it, so it is in no list. Its time grows with the bits, though. A row that keeps
//! too many of them (the same text over and over, scores that are nearly all zero) is marked,
//! and its list is made from all its scores, as without a sieve ([`Kind::Rest`]).
//!
//! Bindings of all three: 1 `io` (see each), 2 the attention work buffer (queries at
//! `pc[4]`, head weights at `pc[7]`, lists at `pc[10]`), 3 the keys in FP32, 5 `bits` or
//! floors. `pc[5] + row + 1` positions are visible to a row, `pc[9]` is the first row,
//! `pc[15]` the first unit.

use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use moe_twin::attn::AttnShape;

/// Candidates a row has room for; a window brings at most 8192 more.
pub const CAP: u32 = 1 << 14;

/// Rows of a group; the floors keep one mark per row behind them ([`Kind::Thin`]).
pub const GROUP: u32 = 256;

/// The kernels of this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Lists of `lists` rows, `stride` rows apart, the first at row `pc[11]` of the lists at
    /// `pc[10]`. Binding 1: bitmap (`context / 32` words); 5: their number, then the
    /// positions ([`union_words`]). One unit.
    Union {
        /// Lists taken.
        lists: u32,
        /// Rows from one to the next.
        stride: u32,
    },
    /// Binding 1: the output of [`Kind::Union`]; 4: scratch, [`union_words`] per unit;
    /// 5: a floor per unit. A unit is a row.
    Floor {
        /// Most positions of the union: `lists * topk`.
        most: u32,
    },
    /// Between the bits and [`Kind::Pick`], for rows with more than `most` bits: takes the
    /// `topk`-th best of an even sample of them as the floor and marks the row, whose bits
    /// are then made again. Any floor from visible positions is valid; this one keeps the
    /// time of a row bounded where the earlier lists say little about it. Bindings as
    /// [`Kind::Pick`], and 4: floors, then [`GROUP`] marks (1 or 0).
    Thin {
        /// Bits a row may keep.
        most: u32,
    },
    /// Binding 1: scratch, [`pick_words`] per unit; 4: floors and marks as in [`Kind::Thin`];
    /// 5: bits, `context / 32` words per unit. A unit is a row; its number of candidates goes
    /// to the first word of its scratch. A row with more than `most` is marked and left to
    /// others ([`Kind::Rest`]): scoring a whole context in one workgroup takes long.
    Pick {
        /// Bits a row may have.
        most: u32,
    },
    /// After [`Kind::Pick`], one unit: the workgroup counts of the kernels that make the lists
    /// of the marked rows from all their scores. The rows go in groups of `pc[14]`, `pc[11]`
    /// rows in all; a group with a mark gets [`rest_offset`]: `pc[12]` by one workgroup per
    /// `pc[13]` rows, and 1 by one per row. The others get none. Binding 4 as above.
    Rest,
}

/// Fewest rows of a group of [`Kind::Rest`].
pub const REST_ROWS: u32 = 16;

/// Bytes of the floors, the marks and the workgroup counts of [`Kind::Rest`].
pub fn floor_bytes() -> u64 {
    u64::from(GROUP) * 8 + u64::from(GROUP / REST_ROWS) * 32
}

/// Byte offset of the workgroup counts of a group of rows, of the first or the second kernel.
pub fn rest_offset(group: u32, second: bool) -> u64 {
    u64::from(GROUP) * 8 + u64::from(group) * 32 + if second { 16 } else { 0 }
}

/// Words of the output of [`Kind::Union`], and of the scratch of a row of [`Kind::Floor`].
pub fn union_words(lists: u32, topk: u32) -> u32 {
    1 + lists * topk
}

/// Words of scratch of a row of [`Kind::Pick`].
pub fn pick_words() -> u32 {
    1 + 2 * CAP
}

// `barrier()` orders shared memory only. Where a lane reads a word of a buffer that another one
// writes, or the other way round, a barrier between them needs `groupMemoryBarrier()` on both
// sides: the release and the acquire have to name buffers, and the workgroup is far enough.
const COMMON: &str = r#"
layout(std430, set = 0, binding = 2) buffer B2u { uint u[]; } AWU;
layout(std430, set = 0, binding = 3) readonly buffer B3v { vec4 v[]; } K;
#define UNIT (FIRST + gl_WorkGroupID.y + pc.p[15])
shared vec4 qs[IH * (DI / 4u)];
shared float oms[IH];
shared uint hist[256];
shared uint pick[2];
// Order of the scores as an unsigned number; both zeros are one.
uint skey(float score) {
    uint b = floatBitsToUint(score);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
// The arithmetic of the indexer: four interleaved sums per head, heads in order.
uint exact(uint s) {
    PREC float score = 0.0;
    vec4 key[DI / 4u];
    for (uint j = 0u; j < DI / 4u; j++) key[j] = K.v[(s * DI >> 2u) + j];
    for (uint h = 0u; h < IH; h++) {
        PREC vec4 acc = vec4(0.0);
        for (uint j = 0u; j < DI / 4u; j++) {
            PREC vec4 p = qs[h * (DI / 4u) + j] * key[j];
            acc += p;
        }
        PREC float s01 = acc.x + acc.y;
        PREC float s23 = acc.z + acc.w;
        PREC float d = s01 + s23;
        float relu = max(d, 0.0);
        PREC float term = oms[h] * relu;
        score += term;
    }
    return skey(score);
}
#define LOAD_ROW(row) { \
    for (uint i = lane; i < IH * (DI / 4u); i += LS) { \
        uint q = pc.p[4] + (row) * IH * DI + i * 4u; \
        qs[i] = vec4(uintBitsToFloat(AWU.u[q]), uintBitsToFloat(AWU.u[q + 1u]), \
                     uintBitsToFloat(AWU.u[q + 2u]), uintBitsToFloat(AWU.u[q + 3u])); \
    } \
    for (uint i = lane; i < IH; i += LS) oms[i] = uintBitsToFloat(AWU.u[pc.p[7] + (row) * 8u + i]); \
    barrier(); }
// prefix: the TOPK-th largest of n keys; want: how many equal to it are taken.
#define KTH(KEYS, n) { \
    prefix = 0u; \
    want = TOPK; \
    for (int round = 3; round >= 0; round--) { \
        uint shift = uint(round) * 8u; \
        uint hmask = round == 3 ? 0u : (0xFFFFFFFFu << (shift + 8u)); \
        for (uint i = lane; i < 256u; i += LS) hist[i] = 0u; \
        barrier(); \
        for (uint i = lane; i < (n); i += LS) { \
            uint k = KEYS(i); \
            if ((k & hmask) == (prefix & hmask)) atomicAdd(hist[(k >> shift) & 255u], 1u); \
        } \
        barrier(); \
        if (lane == 0u) { \
            uint above = 0u; \
            uint d = 255u; \
            for (;;) { \
                uint c = hist[d]; \
                if (above + c >= want) break; \
                above += c; \
                d--; \
            } \
            pick[0] = d; \
            pick[1] = above; \
        } \
        barrier(); \
        prefix |= pick[0] << shift; \
        want -= pick[1]; \
        barrier(); \
    } }
"#;

const SCAN: &str = r#"
shared uint scan[LS];
// before: sum of v over earlier lanes; total: over all.
#define SCAN_SUM(v, before, total) { \
    before = subgroupExclusiveAdd(v); \
    uint mine_ = subgroupAdd(v); \
    if (subgroupElect()) scan[gl_SubgroupID] = mine_; \
    barrier(); \
    total = 0u; \
    for (uint i_ = 0u; i_ < gl_NumSubgroups; i_++) { \
        if (i_ < gl_SubgroupID) before += scan[i_]; \
        total += scan[i_]; \
    } \
    barrier(); }
"#;

const UNION_MAIN: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint m[]; } MAP;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { uint s[]; } SET;
void main() {
    uint lane = gl_LocalInvocationID.x;
    for (uint i = lane; i < LCAP / 32u; i += LS) MAP.m[i] = 0u;
    groupMemoryBarrier();
    barrier();
    groupMemoryBarrier();
    for (uint i = lane; i < LISTS * TOPK; i += LS) {
        uint row = pc.p[11] + (i / TOPK) * STRIDE;
        uint s = AWU.u[pc.p[10] + row * TOPK + i % TOPK];
        // Visible to every row from `pc[9]` on: a floor may come from any lists then, also
        // from those of another conversation.
        if (s < pc.p[5] + pc.p[9]) atomicOr(MAP.m[s >> 5u], 1u << (s & 31u));
    }
    groupMemoryBarrier();
    barrier();
    groupMemoryBarrier();
    uint n = 0u;
    for (uint w0 = 0u; w0 < LCAP / 32u; w0 += LS) {
        uint w = w0 + lane < LCAP / 32u ? MAP.m[w0 + lane] : 0u;
        uint c = uint(bitCount(w));
        uint before;
        uint total;
        SCAN_SUM(c, before, total)
        uint k = 1u + n + before;
        while (w != 0u) {
            SET.s[k++] = (w0 + lane) * 32u + uint(findLSB(w));
            w &= w - 1u;
        }
        n += total;
    }
    if (lane == 0u) SET.s[0] = n;
}
"#;

const FLOOR_MAIN: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint s[]; } SET;
layout(std430, set = 0, binding = 4) buffer B4 { uint k[]; } TMP;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { float t[]; } FL;
shared uint count;
#define KEY(i) TMP.k[u * (MOST + 1u) + (i)]
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    if (row >= LIVE) return;
    if (lane == 0u) count = SET.s[0];
    barrier();
    uint n = count;
    // No list to go by: every position may be one.
    if (n < TOPK) {
        if (lane == 0u) FL.t[u] = uintBitsToFloat(0xFF800000u);
        return;
    }
    LOAD_ROW(row)
    for (uint i = lane; i < n; i += LS) KEY(i) = exact(SET.s[1u + i]);
    barrier();
    memoryBarrierBuffer();
    uint prefix;
    uint want;
    KTH(KEY, n)
    if (lane == 0u) FL.t[u] = uintBitsToFloat((prefix & 0x80000000u) != 0u ? (prefix & 0x7FFFFFFFu) : ~prefix);
}
"#;

const PICK_MAIN: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint w[]; } TMP;
layout(std430, set = 0, binding = 4) buffer B4 { float t[]; } FL;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint m[]; } BITS;
#define POS(i) TMP.w[at + (i)]
#define KEY(i) TMP.w[at + CAP + (i)]
shared uint all;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    uint cnt = pc.p[5] + row + 1u;
    if (row >= LIVE || cnt <= TOPK) {
        if (lane == 0u) FL.t[GROUP + u] = 0.0;
        return;
    }
    uint words = (cnt + 31u) >> 5u;
    uint at = u * (2u * CAP + 1u) + 1u;
    uint mb = u * (LCAP / 32u);
    if (lane == 0u) all = 0u;
    barrier();
    uint mine = 0u;
    for (uint i = lane; i < words; i += LS) mine += uint(bitCount(BITS.m[mb + i]));
    atomicAdd(all, mine);
    barrier();
    uint sum = all;
    if (lane == 0u) {
        FL.t[GROUP + u] = sum > MOST ? 1.0 : 0.0;
        TMP.w[at - 1u] = sum;
    }
    if (sum > MOST) return;
    LOAD_ROW(row)
    uint n = 0u;
    uint seen = 0u;
    uint w0 = 0u;
    for (;;) {
        bool end = w0 >= words;
        if (n > TOPK && (end || n + LS * 32u > CAP)) {
            // The best so far, in place and in order.
            uint prefix;
            uint want;
            KTH(KEY, n)
            uint ties = 0u;
            uint done = 0u;
            for (uint i0 = 0u; i0 < n; i0 += LS) {
                uint i = i0 + lane;
                uint k = i < n ? KEY(i) : 0u;
                uint s = i < n ? POS(i) : 0u;
                uint eq = (i < n && k == prefix) ? 1u : 0u;
                // Another lane may write where this one has read: the sums below have the barriers
                // in between.
                groupMemoryBarrier();
                uint before;
                uint total;
                SCAN_SUM(eq, before, total)
                uint take = (i < n && k > prefix) || (eq == 1u && ties + before < want) ? 1u : 0u;
                ties += total;
                SCAN_SUM(take, before, total)
                groupMemoryBarrier();
                if (take == 1u) {
                    POS(done + before) = s;
                    KEY(done + before) = k;
                }
                done += total;
                groupMemoryBarrier();
                barrier();
                groupMemoryBarrier();
            }
            n = TOPK;
        }
        if (end) break;
        // Positions of the next set bits, ascending.
        uint w = w0 + lane < words ? BITS.m[mb + w0 + lane] : 0u;
        // Bits past the last visible position do not count.
        if (w0 + lane == words - 1u && (cnt & 31u) != 0u) w &= (1u << (cnt & 31u)) - 1u;
        uint c = uint(bitCount(w));
        uint before;
        uint total;
        SCAN_SUM(c, before, total)
        uint k = n + before;
        while (w != 0u) {
            POS(k++) = (w0 + lane) * 32u + uint(findLSB(w));
            w &= w - 1u;
        }
        groupMemoryBarrier();
        barrier();
        groupMemoryBarrier();
        for (uint i = lane; i < total; i += LS) KEY(n + i) = exact(POS(n + i));
        groupMemoryBarrier();
        barrier();
        groupMemoryBarrier();
        n += total;
        seen += total;
        w0 += LS;
    }
    if (lane == 0u) TMP.w[at - 1u] = seen;
    if (n < TOPK) return;
    for (uint i = lane; i < TOPK; i += LS) AWU.u[pc.p[10] + u * TOPK + i] = POS(i);
}
"#;

const THIN_MAIN: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint w[]; } TMP;
layout(std430, set = 0, binding = 4) buffer B4 { float t[]; } FL;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint m[]; } BITS;
#define POS(i) TMP.w[at + (i)]
#define KEY(i) TMP.w[at + CAP + (i)]
// Bits past the last visible position do not count.
#define VISIBLE(w) ((w) == words - 1u && (cnt & 31u) != 0u ? (1u << (cnt & 31u)) - 1u : 0xFFFFFFFFu)
shared uint all;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    uint row = pc.p[9] + u;
    uint cnt = pc.p[5] + row + 1u;
    if (row >= LIVE || cnt <= TOPK) return;
    uint words = (cnt + 31u) >> 5u;
    uint at = u * (2u * CAP + 1u) + 1u;
    uint mb = u * (LCAP / 32u);
    if (lane == 0u) all = 0u;
    barrier();
    uint mine = 0u;
    for (uint w0 = lane; w0 < words; w0 += LS) mine += uint(bitCount(BITS.m[mb + w0] & VISIBLE(w0)));
    atomicAdd(all, mine);
    barrier();
    uint sum = all;
    if (lane == 0u) FL.t[GROUP + u] = sum > MOST ? 1.0 : 0.0;
    if (sum <= MOST) return;
    LOAD_ROW(row)
    // Every `step_`-th set bit.
    uint step_ = (sum + CAP - 1u) / CAP;
    uint n = 0u;
    for (uint w0 = 0u; w0 < words; w0 += LS) {
        uint w = w0 + lane < words ? BITS.m[mb + w0 + lane] & VISIBLE(w0 + lane) : 0u;
        uint c = uint(bitCount(w));
        uint before;
        uint total;
        SCAN_SUM(c, before, total)
        uint k = n + before;
        while (w != 0u) {
            if (k % step_ == 0u) POS(k / step_) = (w0 + lane) * 32u + uint(findLSB(w));
            k++;
            w &= w - 1u;
        }
        n += total;
    }
    groupMemoryBarrier();
    barrier();
    groupMemoryBarrier();
    uint kept = (sum + step_ - 1u) / step_;
    for (uint i = lane; i < kept; i += LS) KEY(i) = exact(POS(i));
    groupMemoryBarrier();
    barrier();
    groupMemoryBarrier();
    uint prefix;
    uint want;
    KTH(KEY, kept)
    if (lane == 0u) FL.t[u] = uintBitsToFloat((prefix & 0x80000000u) != 0u ? (prefix & 0x7FFFFFFFu) : ~prefix);
}
"#;

const REST_MAIN: &str = r#"
layout(std430, set = 0, binding = 4) buffer B4 { uint t[]; } FL;
void main() {
    if (gl_LocalInvocationID.x != 0u) return;
    uint size = pc.p[14];
    for (uint g = 0u; g * size < GROUP; g++) {
        uint first = g * size;
        uint n = first < pc.p[11] ? min(size, pc.p[11] - first) : 0u;
        uint any = 0u;
        for (uint i = 0u; i < n; i++) any |= FL.t[GROUP + first + i];
        uint at = 2u * GROUP + g * 8u;
        FL.t[at] = any != 0u ? pc.p[12] : 0u;
        FL.t[at + 1u] = any != 0u ? (n + pc.p[13] - 1u) / pc.p[13] : 0u;
        FL.t[at + 2u] = 1u;
        FL.t[at + 4u] = any != 0u ? 1u : 0u;
        FL.t[at + 5u] = any != 0u ? n : 0u;
        FL.t[at + 6u] = 1u;
    }
}
"#;

/// Identifier and GLSL.
pub fn source(kind: Kind, s: AttnShape, context: u32) -> Result<(String, String)> {
    if !context.is_multiple_of(32)
        || !s.idx_dim.is_multiple_of(4)
        || s.topk + 8192 > CAP
        || s.idx_heads * s.idx_dim > 4096
    {
        return Err(Error::Plan("exact selection: unsupported shape".into()));
    }
    let name = match kind {
        Kind::Union { lists, stride } => format!("union-n{lists}-s{stride}"),
        Kind::Floor { most } => format!("floor-m{most}"),
        Kind::Thin { most } => format!("thin-m{most}-c{CAP}"),
        Kind::Pick { most } => format!("pick-m{most}-c{CAP}"),
        Kind::Rest => "rest".to_owned(),
    };
    let id = format!("index-exact/{name}-k{}-l{context}", s.topk);
    let mut o = header(256, true, &id).replacen(
        "#version 450\n",
        "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n",
        1,
    );
    for (n, v) in [
        ("IH", s.idx_heads),
        ("DI", s.idx_dim),
        ("TOPK", s.topk),
        ("LCAP", context),
        ("CAP", CAP),
    ] {
        def(&mut o, n, v);
    }
    match kind {
        Kind::Union { lists, stride } => {
            def(&mut o, "LISTS", lists);
            def(&mut o, "STRIDE", stride);
        }
        Kind::Floor { most } => def(&mut o, "MOST", most),
        Kind::Thin { most } => {
            if most < CAP {
                return Err(Error::Plan("exact selection: too few bits".into()));
            }
            def(&mut o, "MOST", most);
            def(&mut o, "GROUP", GROUP);
        }
        Kind::Pick { most } => {
            def(&mut o, "MOST", most);
            def(&mut o, "GROUP", GROUP);
        }
        Kind::Rest => def(&mut o, "GROUP", GROUP),
    }
    o.push_str(COMMON);
    match kind {
        Kind::Union { .. } => {
            o.push_str(SCAN);
            o.push_str(UNION_MAIN);
        }
        Kind::Floor { .. } => o.push_str(FLOOR_MAIN),
        Kind::Thin { .. } => {
            o.push_str(SCAN);
            o.push_str(THIN_MAIN);
        }
        Kind::Pick { .. } => {
            o.push_str(SCAN);
            o.push_str(PICK_MAIN);
        }
        Kind::Rest => o.push_str(REST_MAIN),
    }
    Ok((id, o))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_are_generated() {
        for kind in [
            Kind::Union {
                lists: 16,
                stride: 16,
            },
            Kind::Floor { most: 32_768 },
            Kind::Thin { most: 24_576 },
            Kind::Pick { most: 24_576 },
            Kind::Rest,
        ] {
            let (id, g) = source(kind, AttnShape::NANO, 1 << 20).unwrap();
            assert!(g.contains(&id));
            assert!(source(kind, AttnShape::NANO, 1000).is_err());
            let mut k = crate::kernels::Kernels::new(None);
            if k.compiler.glslc_available() {
                k.compiler.spirv(&g).unwrap();
            }
        }
    }
}
