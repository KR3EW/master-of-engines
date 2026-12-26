//! Optional device-f16 pair: 256 output columns, eight subgroups.
//! Both products consume the same scan table. The packed path borrows Z
//! before down, and the upper half of H between products. The final word
//! of each allocation is a sticky error flag. PC7: pair capacity, PC8:
//! record count, PC11: audit prefix length. PC4 counts halves when packed.
use super::*;
use crate::kernelgen::DECODE_FUNCTIONS;
use crate::mathfn;
/// Activations of the first product in blocks.
#[path = "prefill_pair_blocks.rs"]
pub mod blocks;
/// Other schedules of the packed pair.
#[path = "prefill_pair_shape.rs"]
pub mod shape;
#[path = "prefill_pair_vector.rs"]
pub mod vector;
const FAST_SCALES: (u8, u8) = (114, 140);
const ZERO_SCALE: u8 = 99;
/// Check tile storage and wave size before loading weights.
pub fn check_device(gpu: &Gpu, packed: bool) -> Result<()> {
    let c = gpu.caps();
    let lds =
        256 * 4 + 8 * 256 * 4 + TM * 40 * 2 + if packed { 128 * 72 * 2 } else { 96 * 136 * 2 };
    if !compile_only()
        && (c.max_shared_memory_size < lds
            || c.max_work_group_invocations < 256
            || c.max_work_group_size[0] < 256
            || !gpu
                .subgroup_size_range()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&32)))
    {
        return Err(Error::Missing(
            "expert pair needs wave32, 256 threads and tile storage".into(),
        ));
    }
    Ok(())
}
/// Select the expert products as one plan so that both use the same routes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    /// Float intermediates, 96 rows.
    S96,
    /// Packed intermediates, 128 rows.
    H128,
    /// Packed intermediates with a direct read by the up projection.
    H128x,
    H128r,
    H128v,
}
impl Choice {
    pub fn direct(self) -> bool {
        matches!(self, Self::H128x | Self::H128r | Self::H128v)
    }
    /// Whether pack and the packed intermediate storage are required.
    pub fn packed(self) -> bool {
        self != Self::S96
    }
}
/// Largest row capacity the route tables and the bound on live tiles are checked for.
pub const MAX_ROWS: u32 = 16384;
/// Matrix rows per workgroup.
pub const TM: u32 = 256;
const DIRECT_WAVES: u32 = 4;
/// Matrix rows per group of the up projection (and hence pack grid width).
pub const fn up_tm(direct: bool) -> u32 {
    if direct { DIRECT_WAVES * 32 } else { TM }
}

/// Create both products. Refuse a different subgroup rather than silently
/// choosing a different matrix geometry.
pub fn products(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    packed: bool,
) -> Result<(PipelineId, PipelineId)> {
    products_variant(gpu, kernels, shape, packed, false)
}
/// Build the selected pair, keeping the original h128 as the control.
pub fn products_variant(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    packed: bool,
    fast: bool,
) -> Result<(PipelineId, PipelineId)> {
    check_device(gpu, packed)?;
    let mut make = |up| {
        let parts = format_args!("pair {up} {shape:?} {packed} {fast}");
        made(gpu, kernels, parts, 32, || {
            source_variant(shape, up, packed, fast)
        })
    };
    Ok((make(true)?, make(false)?))
}
/// Build a fixed-width cooperative kernel.
pub fn source(shape: ExpertShape, up: bool, packed: bool) -> Result<(String, String)> {
    source_variant(shape, up, packed, false)
}
/// Offline code-generation counterpart to products_variant.
pub fn source_variant(
    shape: ExpertShape,
    up: bool,
    packed: bool,
    fast: bool,
) -> Result<(String, String)> {
    if fast && !packed {
        return Err(Error::Plan("h128x needs packed input".into()));
    }
    if (shape.latent, shape.hidden, shape.top_k) != (768, 4096, 10) {
        return Err(Error::Plan("expert pair needs 768x4096 k10".into()));
    }
    let fast = fast && up;
    let kid = if fast {
        "pf16/pair/h128x/up".to_owned()
    } else {
        format!("pf16/pair/m8x2/{up}/{packed}")
    };
    let mut s = String::from("#version 450\n");
    s.push_str("#extension GL_KHR_cooperative_matrix : require\n");
    s.push_str("#extension GL_KHR_memory_scope_semantics : require\n");
    s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
    s.push_str("#extension GL_KHR_shader_subgroup_basic : require\n");
    s.push_str("#extension GL_EXT_control_flow_attributes : enable\n");
    let (cols, rows) = if up { (768, 4096) } else { (4096, 768) };
    for (n, v) in [
        ("LS", if fast { DIRECT_WAVES * 32 } else { 256 }),
        ("SGM", if fast { DIRECT_WAVES } else { 8 }),
        ("FM", 2),
        ("FN", if packed { 8 } else { 6 }),
        ("KDW", 32),
        ("KDA", if packed { 64 } else { 128 }),
        ("NSB", 1),
        ("COLS", cols),
        ("MROWS", rows),
        ("ROW_WORDS", shape.w1_row_words()),
        ("CODE_WORDS", shape.latent / 8),
        ("W2_CODES", shape.w2_code_offset()),
        ("W2_SCALES", shape.w2_scale_offset()),
        ("COL_WORDS", shape.w2_col_words()),
        ("SBLK_WORDS", shape.w2_scale_block_words()),
        ("FAST_LO", u32::from(FAST_SCALES.0)),
        ("FAST_HI", u32::from(FAST_SCALES.1)),
        ("ZERO_HI", u32::from(ZERO_SCALE)),
        // Per pair of scale bytes: both halves ((byte - 114) << 10) + 1.
        (
            "SS_K",
            0x0001_0001u32
                .wrapping_sub(u32::from(FAST_SCALES.0) << 10)
                .wrapping_sub(u32::from(FAST_SCALES.0).wrapping_shl(26)),
        ),
    ] {
        let _ = writeln!(s, "#define {n} {v}u");
    }
    let _ = writeln!(
        s,
        "#define MODE {}\n#define PACKED {}\n#define PREFETCH 1",
        if up { 1 } else { 2 },
        u32::from(packed)
    );
    s.push_str("#define PREC precise\n");
    if up {
        let c = moe_twin::expert::EXPERT_CLAMP;
        let _ = writeln!(
            s,
            "#define M_CLAMP uintBitsToFloat(0x{:08x}u)\n#define M_INV_CLAMP uintBitsToFloat(0x{:08x}u)",
            c.to_bits(),
            (1.0 / c).to_bits()
        );
    }
    if fast {
        s.push_str("#define H128X 1\n");
    }
    s.push_str(HEAD);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&mathfn::glsl());
    s.push_str(BODY);
    Ok((kid, s))
}
// Both pack and up consume the same indirect grid. A fixed stride of 1024
// with a wider grid would make two groups write the same pair.
macro_rules! pack_shader {
    ($stride:literal) => {
        concat!(
            r#"#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x=64) in;
layout(push_constant) uniform Params {uint p[16];} pc;
layout(std430,binding=0) readonly buffer Control {uint c[];};
layout(std430,binding=2) readonly buffer X {vec4 x[];};
layout(std430,binding=3) buffer Output {uint y[];};
layout(std430,binding=5) readonly buffer Routes {uint r[];};
void main(){
 uint b=pc.p[9]+4u*(c[pc.p[0]*8u+3u]+gl_WorkGroupID.y+pc.p[15]);
 uint base=r[b+1u],n=r[b+2u];
 if(n>128u || base>pc.p[7] || n>pc.p[7]-base){atomicOr(y[y.length()-1],1u);return;}
 for(uint i=gl_WorkGroupID.x*64u+gl_LocalInvocationID.x;i<n*192u;i+="#,
            $stride,
            r#"){
    uint pair=base+i/192u;
    uint row=r[pc.p[10]+pair];
    if(row>=pc.p[7]/10u){atomicOr(y[y.length()-1],2u);return;}
    vec4 v=x[(pc.p[4]+row*pc.p[5])/4u+i%192u];
    uint dst=2u*(base*192u+i);
    // Match the matrix path's conversion, not the driver's RTZ half pack.
    y[dst]=packFloat2x16(f16vec2(v.xy));
    y[dst+1u]=packFloat2x16(f16vec2(v.zw));
 }
}
"#
        )
    };
}
/// Original input gather, 16 groups per tile.
pub const PACK: &str = pack_shader!("1024u");
/// Select the input gather matching the indirect up grid.
pub fn pack_source(direct: bool) -> (&'static str, &'static str) {
    if direct {
        (
            "pf16/pair/h128x/pack",
            pack_shader!("gl_NumWorkGroups.x*64u"),
        )
    } else {
        ("pf16/pair/pack", PACK)
    }
}
const HEAD: &str = r#"
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
#define SLOT (pc.p[0] * 8u)
#define FIRST CTL.c[SLOT + 3u]
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XF;
layout(std430, set = 0, binding = 2) readonly buffer B2h { uvec4 x[]; } XH;
layout(std430, set = 0, binding = 2) readonly buffer B2u { uint x[]; } XU;
layout(std430, set = 0, binding = 2) readonly buffer B2s { float x[]; } XS;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;
layout(std430, set = 0, binding = 3) buffer B3u { uint u[]; } YU;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#;
const BODY: &str = r#"
#define TN (FN * 16u)
// Halves per staged weight row and per subgroup slot (8 bytes of padding
// per row: consecutive rows start in different banks of workgroup memory).
#define WSTR (KDW + 4u)
#define WSLOT_H (FM * 16u * WSTR)
#define NSTEP (KDW / 16u)
#define NBATCH (COLS / KDW)
#define ASTR (KDA + 4u)
#define ASIZE_H (TN * ASTR)

shared uint mxt[256];
#if MODE == 1
shared f16vec4 sw[(SGM * WSLOT_H) / 4u];
#else
shared float16_t sw[SGM * WSLOT_H];
#endif
#ifndef H128X
shared f16vec4 sa[ASIZE_H / 4u];
#endif
shared float scr_s[SGM * 256u];

#define PUT4(arr, h, ra, rb) arr[(h) >> 2u] = f16vec4(unpackFloat2x16(ra), unpackFloat2x16(rb))
#define PUTF4(arr, h, v) arr[(h) >> 2u] = f16vec4(v)
#define PUT1(arr, h, bits) arr[h] = unpackFloat2x16(bits).x
#define PUTF1(arr, h, f) arr[h] = float16_t(f)
// Stores and loads of one subgroup's slot: the lanes of a subgroup run
// together, the barrier orders their accesses.
#define WAVE_SYNC subgroupMemoryBarrierShared(); subgroupBarrier();
#define WAVE_DONE WAVE_SYNC
#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// Table entry of one code: its FP16 bits at the smallest fast scale, minus
// one for a non-zero code (bit 0 then marks it).
uint mx_entry(uint c) {
    uint e = (c >> 1u) & 3u;
    uint m = c & 1u;
    uint sgn = (c & 8u) << 12u;
    if (e == 0u) return m == 0u ? sgn : (sgn | 0x0400u) - 1u;
    return (sgn | ((e + 1u) << 10u) | (m << 9u)) - 1u;
}
// Whether the four scale bytes of w keep every scaled code a normal FP16
// number.
bool mx_fast(uint w) {
    uvec4 sb4 = (uvec4(w) >> uvec4(0u, 8u, 16u, 24u)) & 255u;
    return all(greaterThanEqual(sb4, uvec4(FAST_LO))) && all(lessThanEqual(sb4, uvec4(FAST_HI)));
}

#if MODE == 1
#define SRC(n) T.t[pc.p[10] + p0 + (n)]
#else
#define SRC(n) (p0 + (n))
#endif

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sgid = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    for (uint i = tid; i < 256u; i += LS) mxt[i] = mx_entry(i & 15u) | (mx_entry(i >> 4u) << 16u);
    barrier();
    uint tb = pc.p[9] + (FIRST + gl_WorkGroupID.y + pc.p[15]) * 4u;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    if (e >= pc.p[8] || p0 > pc.p[7] || nrows > pc.p[7] - p0 || nrows > TN) {
        // Not a tile of this kernel: nothing is computed, the caller is told.
        if (tid == 0u) atomicOr(YU.u[YU.u.length()-1], 1u);
        return;
    }
    if (nrows == 0u) return;
    // Token fragments with at least one row of the tile.
    uint units = (nrows + 15u) / 16u;
#if PACKED == 1 && !defined(H128X)
    // Round the dispatch class up, but never read a padded pair.
    units = units <= 2u ? units : units <= 4u ? 4u : units <= 6u ? 6u : 8u;
#endif
    uint wbase = pc.p[2] + e * pc.p[3];
    // First matrix row of this subgroup.
    uint rbase = (gl_WorkGroupID.x * SGM + sgid) * FM * 16u;
    uint wslot_h = sgid * WSLOT_H;
    uint lo16 = lane & 15u;
    uint hf = lane >> 4u;

    uint cw[FM * NSTEP];
#if MODE == 1
    uint sbt[FM * NSB];
#ifdef H128X
    // Four consecutive 32-column batches share one scale word per row.
    // LOADW visits them in order including the prefetch across word boundaries.
    uint scale[FM];
#define GET_SCALE(j,wr,blk,dst) { if (((blk)&3u)==0u) scale[j]=W.w[(wr)+CODE_WORDS+((blk)>>2u)]; (dst)=(scale[j]>>(((blk)&3u)*8u))&255u; }
#define CODE_AT(t) (hf * 2u + (t))
#define H_AT(t) (hf * 16u + (t) * 8u)
#else
#define GET_SCALE(j,wr,blk,dst) (dst) = ok_ ? (W.w[(wr)+CODE_WORDS+((blk)>>2u)] >> (((blk)&3u)*8u)) & 255u : 127u
#define CODE_AT(t) ((t) * 2u + hf)
#define H_AT(t) (t) * 16u + hf * 8u
#endif
    // Lane: matrix row lo16 of every fragment, half hf of its 16 columns.
#define LOADW(b) { \
    [[unroll]] for (uint j = 0u; j < FM; j++) { \
        uint row_ = rbase + j * 16u + lo16; \
        bool ok_ = row_ < MROWS; \
        uint wr_ = wbase + row_ * ROW_WORDS; \
        [[unroll]] for (uint t = 0u; t < NSTEP; t++) cw[j * NSTEP + t] = ok_ ? W.w[wr_ + (((b) * KDW) >> 3u) + CODE_AT(t)] : 0u; \
        [[unroll]] for (uint q = 0u; q < NSB; q++) { \
            uint blk_ = ((b) * KDW) / 32u + q; \
            GET_SCALE(j,wr_,blk_,sbt[j * NSB + q]); \
        } \
    } \
}
#define D2(v) ((v) + ((v) & 0x00010001u) * s101_)
#define TAB(c, sh) (mxt[((c) >> (sh)) & 255u] & vm_)
    // A block at a scale of 2^-28 or less is all zeros in FP16 (the signs
    // stay): the table entry masked to its sign bits, no mark, no scale.
#define DECODE(b) { \
    [[unroll]] for (uint j = 0u; j < FM; j++) { \
        [[unroll]] for (uint t = 0u; t < NSTEP; t++) { \
            uint c_ = cw[j * NSTEP + t]; \
            uint sb_ = sbt[j * NSB + (t >> 1u)]; \
            uint h_ = wslot_h + (j * 16u + lo16) * WSTR + H_AT(t); \
            bool zero_ = sb_ <= ZERO_HI; \
            if (zero_ || (sb_ >= FAST_LO && sb_ <= FAST_HI)) { \
                uint s101_ = zero_ ? 0u : ((((sb_ - FAST_LO) << 10u) + 1u) & 0x7fffu); \
                uint vm_ = zero_ ? 0x80008000u : 0xffffffffu; \
                uint v0_ = TAB(c_, 0u); \
                uint v1_ = TAB(c_, 8u); \
                uint v2_ = TAB(c_, 16u); \
                uint v3_ = TAB(c_, 24u); \
                PUT4(sw, h_, D2(v0_), D2(v1_)); \
                PUT4(sw, h_ + 4u, D2(v2_), D2(v3_)); \
            } else { \
                float sc_ = e8m0(sb_); \
                PREC vec4 lo_ = mxfp4_x4(c_) * vec4(sc_); \
                PREC vec4 hi_ = mxfp4_x4(c_ >> 16u) * vec4(sc_); \
                PUTF4(sw, h_, lo_); \
                PUTF4(sw, h_ + 4u, hi_); \
            } \
        } \
    } \
}
#else
    uint sc0[FM * NSB];
    uint sc1[FM * NSB];
#define SCI(j, t) ((j) * NSB + ((t) >> 1u))
    // Lane: column lo16 of every step, the eight matrix rows hf * 8 .. of
    // every fragment (one code word of the column-major record).
#define LOADW(b) { \
    [[unroll]] for (uint j = 0u; j < FM; j++) { \
        uint m8_ = (rbase + j * 16u) / 8u + hf; \
        bool ok_ = m8_ * 8u < MROWS; \
        [[unroll]] for (uint t = 0u; t < NSTEP; t++) { \
            uint col_ = (b) * KDW + t * 16u + lo16; \
            cw[j * NSTEP + t] = ok_ ? W.w[wbase + W2_CODES + col_ * COL_WORDS + m8_] : 0u; \
        } \
        [[unroll]] for (uint q = 0u; q < NSB; q++) { \
            uint sw_ = wbase + W2_SCALES + (((b) * KDW) / 32u + q) * SBLK_WORDS + 2u * m8_; \
            sc0[j * NSB + q] = ok_ ? W.w[sw_] : 0x7f7f7f7fu; \
            sc1[j * NSB + q] = ok_ ? W.w[sw_ + 1u] : 0x7f7f7f7fu; \
        } \
    } \
}
#define DX(v, ss) ((v) + ((((v) & 0x00010001u) * 0xffffu) & (ss)))
#define TAB(c, sh) mxt[((c) >> (sh)) & 255u]
#define DECODE(b) { \
    [[unroll]] for (uint j = 0u; j < FM; j++) { \
        [[unroll]] for (uint t = 0u; t < NSTEP; t++) { \
            uint c_ = cw[j * NSTEP + t]; \
            uint a0_ = sc0[SCI(j, t)]; \
            uint a1_ = sc1[SCI(j, t)]; \
            uint h_ = wslot_h + (j * 16u + hf * 8u) * WSTR + t * 16u + lo16; \
            if (mx_fast(a0_) && mx_fast(a1_)) { \
                [[unroll]] for (uint r = 0u; r < 4u; r++) { \
                    uint pr_ = ((r < 2u ? a0_ : a1_) >> ((r & 1u) * 16u)) & 0xffffu; \
                    uint ss_ = ((pr_ & 255u) << 10u) + ((pr_ >> 8u) << 26u) + SS_K; \
                    uint v_ = TAB(c_, 8u * r); \
                    uint x_ = DX(v_, ss_); \
                    PUT1(sw, h_ + (2u * r) * WSTR, x_); \
                    PUT1(sw, h_ + (2u * r + 1u) * WSTR, x_ >> 16u); \
                } \
            } else { \
                PREC vec4 lo_ = mxfp4_x4(c_) * e8m0_x4(a0_); \
                PREC vec4 hi_ = mxfp4_x4(c_ >> 16u) * e8m0_x4(a1_); \
                [[unroll]] for (uint r = 0u; r < 4u; r++) { \
                    PUTF1(sw, h_ + r * WSTR, lo_[r]); \
                    PUTF1(sw, h_ + (4u + r) * WSTR, hi_[r]); \
                } \
            } \
        } \
    } \
}
#endif

    // Activation rows of the tile, rounded to FP16: eight columns per task.
#if PACKED == 1
#define STAGE_ROW(n,q,k0,at) { \
    uint h_ = pc.p[4] + (p0 + (n)) * COLS + (k0) + (q)*8u; \
    uvec4 a_ = (n) < nrows ? XH.x[h_ >> 3u] : uvec4(0u); \
    PUT4(sa,(at),a_.x,a_.y); \
    PUT4(sa,(at)+4u,a_.z,a_.w); \
}
#else
#define STAGE_ROW(n, q, k0, at) { \
    vec4 a0_ = vec4(0.0); \
    vec4 a1_ = vec4(0.0); \
    if ((n) < nrows) { \
        uint xe_ = pc.p[4] + SRC(n) * pc.p[5] + (k0) + (q) * 8u; \
        a0_ = XF.x[xe_ >> 2u]; \
        a1_ = XF.x[(xe_ >> 2u) + 1u]; \
    } \
    PUTF4(sa, (at), a0_); \
    PUTF4(sa, (at) + 4u, a1_); \
}

#endif
    CM_C acc[FN * FM];
    [[unroll]] for (uint i = 0u; i < FN * FM; i++) acc[i] = CM_C(0.0);
    CM_A fa[FN];
    CM_B fb[FM];
#if MODE == 1
#define LOADB(j, t) coopMatLoad(fb[j], sw, (wslot_h + (j) * 16u * WSTR + (t) * 16u) >> 2u, WSTR >> 2u, gl_CooperativeMatrixLayoutColumnMajor)
#else
#define LOADB(j, t) coopMatLoad(fb[j], sw, wslot_h + (j) * 16u * WSTR + (t) * 16u, WSTR, gl_CooperativeMatrixLayoutColumnMajor)
#endif
#ifdef H128X
// Read packed Z directly. At most 15 ignored lanes can extend past the
// last pair: Z has two halves per element and room for >=640 pairs. The
// second half is unused until down, and discarded rows are never stored.
#define LOADA(i, kslab, kabs) coopMatLoad(fa[i], XH.x, (pc.p[4]+(p0+(i)*16u)*COLS+(kabs))>>3u, COLS>>3u, gl_CooperativeMatrixLayoutRowMajor)
#undef WAVE_DONE
#define WAVE_DONE WAVE_SYNC
#else
#define LOADA(i, kslab, kabs) coopMatLoad(fa[i], sa, ((i) * 16u * ASTR + (kslab)) >> 2u, ASTR >> 2u, gl_CooperativeMatrixLayoutRowMajor)
#endif
#define MMA(i, j) acc[(i) * FM + (j)] = coopMatMulAdd(fa[i], fb[j], acc[(i) * FM + (j)])

    // One weight batch: decode into the subgroup's slot, then every step
    // of 16 columns: the weight fragments once, every live token fragment
    // against all of them.
#define W_ON(b) true
#define F_ON(b, t) true
#define B_NEXT(b) ((b) + 1u < NBATCH)
#define S_ON(b, t) true
#define BATCH(b, kslab0) { \
    if (W_ON(b)) { \
        if (PREFETCH == 0 || (b) == 0u) LOADW(b); \
        DECODE(b); \
    } \
    WAVE_SYNC \
    if (PREFETCH == 1 && W_ON((b) + 1u) && B_NEXT(b)) LOADW((b) + 1u); \
    [[unroll]] for (uint t = 0u; t < NSTEP; t++) { \
        if (S_ON(b, t)) { \
            if (F_ON(b, t)) { [[unroll]] for (uint j = 0u; j < FM; j++) LOADB(j, t); } \
            [[unroll]] for (uint i = 0u; i < FN; i++) { \
                if (i < units) { \
                    if (F_ON(b, t)) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \
                    [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); \
                } \
            } \
        } \
    } \
    WAVE_DONE \
}

#ifdef H128X
    for (uint b=0u;b<NBATCH;b++) { BATCH(b,0u); }
#else
    for (uint s = 0u; s < COLS / KDA; s++) {
        {
            for (uint task = tid; task < units * 16u * (KDA / 8u); task += LS) {
                uint n = task / (KDA / 8u);
                uint q = task % (KDA / 8u);
                STAGE_ROW(n, q, s * KDA, n * ASTR + q * 8u);
            }
        }
        barrier();
        for (uint bb = 0u; bb < KDA / KDW; bb++) {
            uint b = s * (KDA / KDW) + bb;
            BATCH(b, bb * KDW);
        }
        barrier();
    }

#endif
    // Outputs: whole fragments straight to memory, the fragment at the end
    // of the tile through this subgroup's scratch.
    uint slot = sgid * 256u;
    [[unroll]] for (uint i = 0u; i < FN; i++) {
        if (i < units) {
            [[unroll]] for (uint j = 0u; j < FM; j++) {
                CM_C c = acc[i * FM + j];
#if MODE == 1 && !defined(H128X)
                for (int q = 0; q < c.length(); q++) c[q] = det_act(c[q]);
#endif
                uint tok = i * 16u;
                uint row = rbase + j * 16u;
                uint ob = pc.p[6] + (p0 + tok) * MROWS + row;
#if PACKED == 1 && MODE == 1
                // Keep only the sampled audit prefix in full precision.
                coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierShared();
                subgroupBarrier();
                for (uint z = lane * 2u; z < 256u; z += 64u) {
                    uint t = z / 16u;
                    if (tok + t < nrows) {
                        uint dst = ob + t*MROWS + z%16u;
                        vec2 v = vec2(scr_s[slot+z],scr_s[slot+z+1u]);
#ifdef H128X
                        // Do not pay for det_act on an incomplete fragment's dead rows.
                        v = vec2(det_act(v.x),det_act(v.y));
#endif
                        YU.u[(pc.p[7]*MROWS + dst) >> 1u] = packFloat2x16(f16vec2(v));
                        if (p0 + tok + t < pc.p[11]) { Y.f[dst]=v.x; Y.f[dst+1u]=v.y; }
                    }
                }
                subgroupMemoryBarrierShared();
                subgroupBarrier();
#else
                if (tok + 16u <= nrows && row + 16u <= MROWS) {
                    coopMatStore(c, Y.f, ob, MROWS, gl_CooperativeMatrixLayoutRowMajor);
                } else if (row < MROWS) {
                    coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
                    subgroupMemoryBarrierShared();
                    subgroupBarrier();
                    for (uint e_ = lane; e_ < 256u; e_ += 32u) {
                        uint t_ = e_ / 16u;
                        uint r_ = e_ % 16u;
                        if (tok + t_ < nrows && row + r_ < MROWS) Y.f[ob + t_ * MROWS + r_] = scr_s[slot + e_];
                    }
                    subgroupMemoryBarrierShared();
                    subgroupBarrier();
                }
#endif
            }
        }
    }
}
"#;

/// Every nonempty expert gets one tile for one pair; every additional
/// tile of that expert needs at least `tile` more pairs. Each first
/// tile costs the least, so maximize the number of nonempty experts.
pub fn live_tiles(rows: u32, experts: u32, k: u32, tile: u32) -> u32 {
    let pairs = rows * k;
    let first = experts.min(pairs);
    first + (pairs - first) / tile
}

#[cfg(test)]
mod tail_tests {
    use super::*;
    #[test]
    fn live_upper_bound_is_tight() {
        for rows in 1..=MAX_ROWS {
            let pairs = rows * 10;
            let bound = live_tiles(rows, 512, 10, 128);
            let first = pairs.min(512);
            assert!(bound <= pairs.div_ceil(128) + 512);
            assert!(bound >= first && first + (bound - first) * 128 <= pairs);
            assert!(first + (bound + 1 - first) * 128 > pairs);
        }
        assert_eq!(live_tiles(1621, 512, 10, 128), 634);
        assert_eq!(live_tiles(1621, 512, 10, 128).div_ceil(11), 58);
    }
}
