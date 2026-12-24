//! Variants of the second kernel family of the prefill path: products with
//! the FP16 matrix instruction (cooperative matrices, 16 x 16 x 16, FP32
//! sums), dense and grouped by expert.
//!
//! Every variant of one rounding class computes each output with the same
//! steps in the same order: 16 columns at a time, ascending, one accumulator
//! per output. Tiles, launch order, K depth, staging buffers, prefetching
//! and where the operands are converted change no bit; the twin is
//! [`moe_twin::pvariant::coop_dot`] with the rounding model the device
//! follows (the search finds it among [`WmmaModel::candidates`]).
//! The class "split" runs the activation as two FP16 parts into two
//! accumulators ([`ActSplit::Split`]): close to F32 at twice the work.
//!
//! What the variants change, after the eight steps of the vendor's GEMM
//! study on this chip: output tile (around 128 x 96), K depth per barrier
//! (32 to 128), launch order (bands of row tiles that share activations in
//! the cache), one or two staging buffers, loads of the next slab ahead of
//! the matrix instructions, fragments of the next step loaded before the
//! current step's instructions, operands staged with 8-byte stores (instead
//! of 2-byte stores), weights and activations converted to FP16 once per
//! chunk (instead of in every workgroup), experts in large tiles plus small
//! rest tiles of 16 rows (instead of only 16-row tiles), and the order of
//! the tiles of an expert (all token tiles of a weight slab together).
//!
//! Bindings: 0 scratch (`f32`, edge fragments), 1 weights, 2 activations,
//! 3 outputs, 4 tile table and pair list. Push constants: p1 matrix rows,
//! p2 weight base (words; for FP16 weights in halves), p3 words per expert
//! record, p4 activation base (elements), p5 activation stride (elements),
//! p6 output base, p7 output stride, p9 tile table base, p10 pair list
//! base, p11 live rows, p13 first row tile, p14 row tiles of this part,
//! p15 first tile of this part.

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, WeightFormat, decoder};
use crate::mathfn;
use moe_twin::expert::ExpertShape;
use moe_twin::pvariant::{ActSplit, WmmaModel};
use std::fmt::Write as _;
use std::path::PathBuf;

/// Where the weights come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightSrc {
    /// The stored format, decoded and scaled in every workgroup.
    Packed,
    /// FP16 rows converted once per chunk by [`cvt_w_glsl`] (dense only).
    Half,
}

/// Where the activations come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActSrc {
    /// `f32` rows, converted in every workgroup.
    F32,
    /// FP16 rows converted once by [`cvt_x_glsl`] (single class only).
    Half,
}

/// What a kernel computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum F16Kind {
    /// Rows `0..live` of a region times a dense matrix.
    Dense {
        /// Weight format.
        format: WeightFormat,
        /// Matrix columns.
        cols: u32,
    },
    /// Expert up-projection over the pairs of a tile table, activation tail.
    Up {
        /// Expert shape.
        shape: ExpertShape,
    },
    /// Expert down-projection of the inner values of every pair.
    Down {
        /// Expert shape.
        shape: ExpertShape,
    },
}

impl F16Kind {
    fn name(&self) -> String {
        match self {
            F16Kind::Dense { format, cols } => format!("dense-{}-c{cols}", format.name()),
            F16Kind::Up { shape } => format!("up-{}", shape.name()),
            F16Kind::Down { shape } => format!("down-{}", shape.name()),
        }
    }

    /// Columns (the K of the product).
    pub fn cols(&self) -> u32 {
        match self {
            F16Kind::Dense { cols, .. } => *cols,
            F16Kind::Up { shape } => shape.latent,
            F16Kind::Down { shape } => shape.hidden,
        }
    }

    /// Matrix rows (the outputs per activation row) of an expert kind.
    pub fn expert_rows(&self) -> u32 {
        match self {
            F16Kind::Dense { .. } => 0,
            F16Kind::Up { shape } => shape.hidden,
            F16Kind::Down { shape } => shape.latent,
        }
    }
}

/// A variant of the second family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct F16Variant {
    /// Name in the search.
    pub name: &'static str,
    /// Subgroup size (32 or 64).
    pub subgroup: u32,
    /// Subgroups along the matrix rows.
    pub sg_m: u32,
    /// Subgroups along the activation rows.
    pub sg_n: u32,
    /// Fragments per subgroup along the matrix rows.
    pub frag_m: u32,
    /// Fragments per subgroup along the activation rows.
    pub frag_n: u32,
    /// Columns per staged slab (multiple of 32).
    pub k_depth: u32,
    /// Launch order: row tiles per band (dense).
    pub group: u32,
    /// Staging buffers (1 or 2).
    pub bufs: u32,
    /// Loads of the next slab are issued before the matrix instructions.
    pub prefetch: bool,
    /// Fragments of the next 16-column step are loaded before the matrix
    /// instructions of the current one.
    pub frag_ahead: bool,
    /// Weight source.
    pub wsrc: WeightSrc,
    /// Activation source.
    pub asrc: ActSrc,
    /// Rounding class.
    pub split: ActSplit,
    /// Experts: workgroup x walks the tiles (all token tiles of a weight
    /// slab of an expert follow each other) instead of the row tiles.
    pub tiles_inner: bool,
    /// Experts: rows per tile of the main kernel (a multiple of the tile
    /// height); the rest of an expert goes to 16-row tiles of a second
    /// kernel. `0`: one kernel, tiles of the tile height.
    pub rest16: bool,
    /// Experts: MXFP4 weights decoded to FP16 on the bits (a table of the
    /// FP16 bits of two codes per byte, the block scale added to the
    /// exponent field) wherever the scaled values are normal FP16 numbers;
    /// the decode in `f32` elsewhere. Same values.
    pub fastdec: bool,
}

impl F16Variant {
    /// Matrix rows per workgroup.
    pub fn tm(&self) -> u32 {
        self.sg_m * self.frag_m * 16
    }
    /// Activation rows per workgroup.
    pub fn tn(&self) -> u32 {
        self.sg_n * self.frag_n * 16
    }
    /// Lanes per workgroup.
    pub fn threads(&self) -> u32 {
        self.subgroup * self.sg_m * self.sg_n
    }
    /// Subgroups per workgroup.
    pub fn subgroups(&self) -> u32 {
        self.sg_m * self.sg_n
    }
    /// Bytes of workgroup memory.
    pub fn shared_bytes(&self, kind: &F16Kind) -> u32 {
        // Rows of an operand are at most 16 bytes longer than what they hold.
        let kp = self.k_depth + 8;
        let a = self.tn() * kp * 2 * if self.split == ActSplit::Split { 2 } else { 1 };
        let b = match kind {
            F16Kind::Down { .. } => self.k_depth * (self.tm() + 8) * 2,
            _ => self.tm() * kp * 2,
        };
        (a + b) * self.bufs
    }
    /// The variant for the rest tiles of an expert kind (16 rows).
    pub fn rest(&self) -> F16Variant {
        F16Variant {
            sg_n: 1,
            frag_n: 1,
            rest16: false,
            ..*self
        }
    }

    /// Checks the parameters for a kind.
    pub fn check(&self, kind: &F16Kind) -> Result<()> {
        let cols = kind.cols();
        let accs = self.frag_m * self.frag_n * if self.split == ActSplit::Split { 2 } else { 1 };
        // 8 and 16 are for software devices, where nothing is fast but everything can be
        // checked.
        let ok = matches!(self.subgroup, 8 | 16 | 32 | 64)
            && self.threads() <= 1024
            && self.frag_m > 0
            && self.frag_n > 0
            && accs <= 16
            && self.k_depth.is_multiple_of(32)
            && self.k_depth > 0
            && cols.is_multiple_of(self.k_depth)
            && self.group > 0
            && matches!(self.bufs, 1 | 2)
            && self.shared_bytes(kind) <= 65536
            && !(self.split == ActSplit::Split && self.asrc == ActSrc::Half)
            && match kind {
                F16Kind::Dense { format, .. } => format.check().is_ok(),
                F16Kind::Up { shape } | F16Kind::Down { shape } => {
                    shape.check().is_ok()
                        && self.wsrc == WeightSrc::Packed
                        && kind.expert_rows().is_multiple_of(16)
                }
            };
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "f16 variant {} for {} is not supported",
                self.name,
                kind.name()
            )))
        }
    }

    fn plan_name(&self) -> String {
        format!(
            "sg{}-{}x{}-f{}x{}-k{}-g{}-b{}{}{}-{}-{}-{}{}{}{}",
            self.subgroup,
            self.sg_m,
            self.sg_n,
            self.frag_m,
            self.frag_n,
            self.k_depth,
            self.group,
            self.bufs,
            if self.prefetch { "-pf" } else { "" },
            if self.frag_ahead { "-fa" } else { "" },
            match self.wsrc {
                WeightSrc::Packed => "wp",
                WeightSrc::Half => "wh",
            },
            match self.asrc {
                ActSrc::F32 => "xf",
                ActSrc::Half => "xh",
            },
            self.split.name(),
            if self.tiles_inner { "-ti" } else { "" },
            if self.rest16 { "-r16" } else { "" },
            if self.fastdec { "-fd" } else { "" }
        )
    }
}

/// Identifier of a generated kernel.
pub fn id(v: &F16Variant, kind: &F16Kind) -> String {
    format!("pv-f16/{}/{}/{}", kind.name(), v.name, v.plan_name())
}

/// Activation clamp of the expert tail.
fn clamp() -> f32 {
    moe_twin::expert::EXPERT_CLAMP
}

fn def(s: &mut String, name: &str, v: u32) {
    // Flags of the preprocessor take plain integers.
    if FLAGS.contains(&name) {
        let _ = writeln!(s, "#define {name} {v}");
    } else {
        let _ = writeln!(s, "#define {name} {v}u");
    }
}

const FLAGS: [&str; 9] = [
    "FASTDEC",
    "BUFS",
    "PREFETCH",
    "FRAG_AHEAD",
    "WHALF",
    "XHALF",
    "SPLIT",
    "TILES_INNER",
    "MODE",
];

fn head(s: &mut String, kernel_id: &str, ls: u32) {
    s.push_str("#version 450\n");
    s.push_str("#extension GL_KHR_cooperative_matrix : require\n");
    s.push_str("#extension GL_KHR_memory_scope_semantics : require\n");
    s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
    s.push_str("#extension GL_KHR_shader_subgroup_basic : require\n");
    s.push_str("#extension GL_EXT_control_flow_attributes : enable\n");
    let _ = writeln!(s, "// generated kernel: {kernel_id}");
    def(s, "LS", ls);
    s.push_str("#define PREC precise\n");
    s.push_str("#define AHEAD 1u\n");
    s.push_str("layout(local_size_x = LS) in;\n");
    s.push_str("layout(push_constant) uniform Params { uint p[16]; } pc;\n");
}

const BINDINGS: &str = r#"
layout(std430, set = 0, binding = 0) buffer B0 { float s[]; } SCR;
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 1) readonly buffer B1v { uvec4 w[]; } WV;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XF;
layout(std430, set = 0, binding = 2) readonly buffer B2v { uvec4 x[]; } XH;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;
"#;

/// GLSL of a product kernel.
pub fn glsl(v: &F16Variant, kind: &F16Kind) -> Result<String> {
    v.check(kind)?;
    let kid = id(v, kind);
    let mut s = String::new();
    head(&mut s, &kid, v.threads());
    let cols = kind.cols();
    let (mode, format) = match kind {
        F16Kind::Dense { format, .. } => (0, *format),
        F16Kind::Up { .. } => (1, WeightFormat::MXFP4),
        F16Kind::Down { .. } => (2, WeightFormat::MXFP4),
    };
    for (n, val) in [
        ("SG", v.subgroup),
        ("SGM", v.sg_m),
        ("SGN", v.sg_n),
        ("SGS", v.subgroups()),
        ("FM", v.frag_m),
        ("FN", v.frag_n),
        ("TM", v.tm()),
        ("TN", v.tn()),
        ("KD", v.k_depth),
        ("KP4", v.k_depth / 4 + 1),
        ("MP4", v.tm() / 4 + 1),
        ("COLS", cols),
        ("NSLAB", cols / v.k_depth),
        ("BUFS", v.bufs),
        ("GROUP", v.group),
        ("PREFETCH", u32::from(v.prefetch)),
        ("FRAG_AHEAD", u32::from(v.frag_ahead)),
        ("WHALF", u32::from(v.wsrc == WeightSrc::Half)),
        ("XHALF", u32::from(v.asrc == ActSrc::Half)),
        ("SPLIT", u32::from(v.split == ActSplit::Split)),
        ("TILES_INNER", u32::from(v.tiles_inner)),
        ("FASTDEC", u32::from(v.fastdec && mode != 0)),
        ("MODE", mode),
        ("BITS", format.bits()),
        ("CODE_WORDS", format.code_words(cols)),
        ("ROW_WORDS", format.row_words(cols)),
    ] {
        def(&mut s, n, val);
    }
    let _ = writeln!(
        s,
        "#define SPLIT_INV uintBitsToFloat(0x{:08x}u)\n#define SPLIT_SCALE uintBitsToFloat(0x{:08x}u)",
        (1.0 / moe_twin::pvariant::SPLIT_SCALE).to_bits(),
        moe_twin::pvariant::SPLIT_SCALE.to_bits()
    );
    if v.split == ActSplit::Split {
        s.push_str(RNE16);
    }
    match kind {
        F16Kind::Dense { .. } => {}
        F16Kind::Up { shape } => {
            def(&mut s, "MROWS", shape.hidden);
            let _ = writeln!(
                s,
                "#define M_CLAMP uintBitsToFloat(0x{:08x}u)\n#define M_INV_CLAMP uintBitsToFloat(0x{:08x}u)",
                clamp().to_bits(),
                (1.0 / clamp()).to_bits()
            );
        }
        F16Kind::Down { shape } => {
            def(&mut s, "MROWS", shape.latent);
            def(&mut s, "W2_CODES", shape.w2_code_offset());
            def(&mut s, "W2_SCALES", shape.w2_scale_offset());
            def(&mut s, "COL_WORDS", shape.w2_col_words());
            def(&mut s, "SBLK_WORDS", shape.w2_scale_block_words());
        }
    }
    s.push_str(BINDINGS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    s.push_str(&mathfn::glsl());
    s.push_str(BODY);
    Ok(s)
}

const BODY: &str = r#"
#define SA_SIZE (TN * KP4)
#if MODE == 2
#define SB_SIZE (KD * MP4)
#else
#define SB_SIZE (TM * KP4)
#endif
shared f16vec4 sa[BUFS * SA_SIZE];
#if SPLIT == 1
shared f16vec4 sl[BUFS * SA_SIZE];
#endif
shared f16vec4 sb[BUFS * SB_SIZE];

// Staging tasks per lane.
#define XTASKS ((TN * (KD / 8u) + LS - 1u) / LS)
#if MODE == 2
#define WTASKS ((KD * (TM / 8u) + LS - 1u) / LS)
#elif WHALF == 1
#define WTASKS ((TM * (KD / 8u) + LS - 1u) / LS)
#else
#define WTASKS ((TM * (KD / 32u) + LS - 1u) / LS)
#endif

#if XHALF == 1
uvec4 rxh[XTASKS];
#else
vec4 rx0[XTASKS];
vec4 rx1[XTASKS];
#endif
#if MODE == 2
uint rcw[WTASKS];
uint rs0[WTASKS];
uint rs1[WTASKS];
#elif WHALF == 1
uvec4 rwh[WTASKS];
#else
uint rw[WTASKS * BITS];
float rsc[WTASKS];
#endif

#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>


#if FASTDEC == 1
// FP16 bits of the two MXFP4 codes of a byte at block scale 1 (low code in
// the low half), filled once per workgroup.
shared uint mxl[256];
uint mx_code16(uint c) {
    uint e = (c >> 1u) & 3u;
    uint m = c & 1u;
    uint sgn = (c & 8u) << 12u;
    if (e == 0u) return m == 0u ? sgn : (sgn | 0x3800u);
    return sgn | ((e + 14u) << 10u) | (m << 9u);
}
// Whether the four scale bytes of w keep every scaled code a normal FP16
// number (scale exponent -13 .. 13).
bool mx_fast(uint w) {
    uvec4 sb4 = (uvec4(w) >> uvec4(0u, 8u, 16u, 24u)) & 255u;
    return all(greaterThanEqual(sb4, uvec4(114u))) && all(lessThanEqual(sb4, uvec4(140u)));
}
// One half: the code's FP16 bits with the scale exponent added (codes of
// value zero stay zero).
uint mx_half(uint h, uint sbyte) {
    return (h & 0x7fffu) == 0u ? h : ((h + ((sbyte - 127u) << 10u)) & 0xffffu);
}
// Four codes (16 bits of c, rows or columns in order) with the scale bytes
// of sw (byte i scales code i) to four FP16 values.
f16vec4 mx_rows4(uint c, uint sw) {
    uint p0 = mxl[c & 255u];
    uint p1 = mxl[(c >> 8u) & 255u];
    uint a = mx_half(p0 & 0xffffu, sw & 255u) | (mx_half(p0 >> 16u, (sw >> 8u) & 255u) << 16u);
    uint b = mx_half(p1 & 0xffffu, (sw >> 16u) & 255u) | (mx_half(p1 >> 16u, sw >> 24u) << 16u);
    return f16vec4(unpackFloat2x16(a), unpackFloat2x16(b));
}
#endif
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sgid = gl_SubgroupID;
#if FASTDEC == 1
    for (uint i = tid; i < 256u; i += LS) mxl[i] = mx_code16(i & 15u) | (mx_code16(i >> 4u) << 16u);
    barrier();
#endif
    uint lane = gl_SubgroupInvocationID;
    uint sgm = sgid % SGM;
    uint sgn = sgid / SGM;
#if MODE == 0
    uint parts = pc.p[14];
    uint live = pc.p[11];
    uint nnt = (live + TN - 1u) / TN;
    uint g = gl_WorkGroupID.x;
    if (g >= parts * nnt) return;
    // Bands of GROUP row tiles: all token tiles of a band before the next
    // band, so that the activations of a token tile serve GROUP row tiles.
    uint band = g / (GROUP * nnt);
    uint first_mt = band * GROUP;
    uint gsz = min(GROUP, parts - first_mt);
    uint inb = g - band * GROUP * nnt;
    uint mt = pc.p[13] + first_mt + inb % gsz;
    uint nt = inb / gsz;
    uint r0 = mt * TM;
    uint n0 = nt * TN;
    uint nrows = min(TN, live - n0);
    uint mrows = pc.p[1];
    uint wbase = pc.p[2];
#else
#if TILES_INNER == 1
    uint tix = gl_WorkGroupID.x;
    uint rt = gl_WorkGroupID.y;
#else
    uint tix = gl_WorkGroupID.y;
    uint rt = gl_WorkGroupID.x;
#endif
    uint tb = pc.p[9] + (tix + pc.p[15]) * 4u;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint r0 = rt * TM;
    uint mrows = MROWS;
    uint wbase = pc.p[2] + e * pc.p[3];
#endif

#if MODE == 0
#define SRC(n) (n0 + (n))
#elif MODE == 1
#define SRC(n) T.t[pc.p[10] + p0 + (n)]
#else
#define SRC(n) (p0 + (n))
#endif

    // Global memory -> registers, slab `s`.
#define LOAD_X(s) { \
    [[unroll]] for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint n = task / (KD / 8u); \
        uint q = task % (KD / 8u); \
        bool ok = task < TN * (KD / 8u) && n < nrows; \
        uint src = ok ? SRC(n) : 0u; \
        uint xe = pc.p[4] + src * pc.p[5] + (s) * KD + q * 8u; \
        LOAD_X1 \
    } \
}
#if XHALF == 1
#define LOAD_X1 rxh[i_] = ok ? XH.x[xe >> 3u] : uvec4(0u);
#else
#define LOAD_X1 rx0[i_] = ok ? XF.x[xe >> 2u] : vec4(0.0); rx1[i_] = ok ? XF.x[(xe >> 2u) + 1u] : vec4(0.0);
#endif

#if MODE == 2
#define LOAD_W(s) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint kc = task / (TM / 8u); \
        uint wj = task % (TM / 8u); \
        uint col = (s) * KD + kc; \
        uint j = r0 / 8u + wj; \
        bool ok = task < KD * (TM / 8u) && r0 + 8u * wj < mrows; \
        uint sw = wbase + W2_SCALES + (col / 32u) * SBLK_WORDS + 2u * j; \
        rcw[i_] = ok ? W.w[wbase + W2_CODES + col * COL_WORDS + j] : 0u; \
        rs0[i_] = ok ? W.w[sw] : 0u; \
        rs1[i_] = ok ? W.w[sw + 1u] : 0u; \
    } \
}
#elif WHALF == 1
#define LOAD_W(s) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint r = task / (KD / 8u); \
        uint q = task % (KD / 8u); \
        bool ok = task < TM * (KD / 8u) && r0 + r < mrows; \
        uint we = wbase + (r0 + r) * COLS + (s) * KD + q * 8u; \
        rwh[i_] = ok ? WV.w[we >> 3u] : uvec4(0u); \
    } \
}
#else
#define LOAD_W(s) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint r = task / (KD / 32u); \
        uint kb = (s) * (KD / 32u) + task % (KD / 32u); \
        bool ok = task < TM * (KD / 32u) && r0 + r < mrows; \
        uint cb = wbase + (r0 + r) * ROW_WORDS; \
        [[unroll]] for (uint b_ = 0u; b_ < BITS; b_++) rw[i_ * BITS + b_] = ok ? W.w[cb + kb * BITS + b_] : 0u; \
        rsc[i_] = ok ? BLOCK_SCALE(cb + CODE_WORDS, kb) : 0.0; \
    } \
}
#endif
#define LOAD(s) { LOAD_W(s) LOAD_X(s) }

    // Registers -> workgroup memory (8-byte stores of four FP16 values).
#if XHALF == 1
#define STORE_X(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TN * (KD / 8u)) { \
            uint at = (buf) * SA_SIZE + (task / (KD / 8u)) * KP4 + (task % (KD / 8u)) * 2u; \
            sa[at] = f16vec4(unpackFloat2x16(rxh[i_].x), unpackFloat2x16(rxh[i_].y)); \
            sa[at + 1u] = f16vec4(unpackFloat2x16(rxh[i_].z), unpackFloat2x16(rxh[i_].w)); \
        } \
    } \
}
#elif SPLIT == 1
#define STORE_X(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TN * (KD / 8u)) { \
            uint at = (buf) * SA_SIZE + (task / (KD / 8u)) * KP4 + (task % (KD / 8u)) * 2u; \
            vec4 hf0 = rne16(rx0[i_]); \
            vec4 hf1 = rne16(rx1[i_]); \
            f16vec4 h0 = f16vec4(hf0); \
            f16vec4 h1 = f16vec4(hf1); \
            PREC vec4 d0 = (rx0[i_] - hf0) * SPLIT_SCALE; \
            PREC vec4 d1 = (rx1[i_] - hf1) * SPLIT_SCALE; \
            sa[at] = h0; \
            sa[at + 1u] = h1; \
            sl[at] = f16vec4(d0); \
            sl[at + 1u] = f16vec4(d1); \
        } \
    } \
}
#else
#define STORE_X(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TN * (KD / 8u)) { \
            uint at = (buf) * SA_SIZE + (task / (KD / 8u)) * KP4 + (task % (KD / 8u)) * 2u; \
            sa[at] = f16vec4(rx0[i_]); \
            sa[at + 1u] = f16vec4(rx1[i_]); \
        } \
    } \
}
#endif

#if MODE == 2 && FASTDEC == 1
#define STORE_W(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < KD * (TM / 8u)) { \
            uint at = (buf) * SB_SIZE + (task / (TM / 8u)) * MP4 + (task % (TM / 8u)) * 2u; \
            if (mx_fast(rs0[i_]) && mx_fast(rs1[i_])) { \
                sb[at] = mx_rows4(rcw[i_] & 0xffffu, rs0[i_]); \
                sb[at + 1u] = mx_rows4(rcw[i_] >> 16u, rs1[i_]); \
            } else { \
                PREC vec4 lo = mxfp4_x4(rcw[i_]) * e8m0_x4(rs0[i_]); \
                PREC vec4 hi = mxfp4_x4(rcw[i_] >> 16u) * e8m0_x4(rs1[i_]); \
                sb[at] = f16vec4(lo); \
                sb[at + 1u] = f16vec4(hi); \
            } \
        } \
    } \
}
#elif MODE == 2
#define STORE_W(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < KD * (TM / 8u)) { \
            uint at = (buf) * SB_SIZE + (task / (TM / 8u)) * MP4 + (task % (TM / 8u)) * 2u; \
            PREC vec4 lo = mxfp4_x4(rcw[i_]) * e8m0_x4(rs0[i_]); \
            PREC vec4 hi = mxfp4_x4(rcw[i_] >> 16u) * e8m0_x4(rs1[i_]); \
            sb[at] = f16vec4(lo); \
            sb[at + 1u] = f16vec4(hi); \
        } \
    } \
}
#elif WHALF == 1
#define STORE_W(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TM * (KD / 8u)) { \
            uint at = (buf) * SB_SIZE + (task / (KD / 8u)) * KP4 + (task % (KD / 8u)) * 2u; \
            sb[at] = f16vec4(unpackFloat2x16(rwh[i_].x), unpackFloat2x16(rwh[i_].y)); \
            sb[at + 1u] = f16vec4(unpackFloat2x16(rwh[i_].z), unpackFloat2x16(rwh[i_].w)); \
        } \
    } \
}
#elif MODE == 1 && FASTDEC == 1
#define STORE_W(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TM * (KD / 32u)) { \
            uint at = (buf) * SB_SIZE + (task / (KD / 32u)) * KP4 + (task % (KD / 32u)) * 8u; \
            int so = int((floatBitsToUint(rsc[i_]) >> 23u) & 255u) - 127; \
            if (so >= -13 && so <= 13) { \
                uint sw = uint(so + 127) * 0x01010101u; \
                [[unroll]] for (uint w_ = 0u; w_ < 4u; w_++) { \
                    uint cw = rw[i_ * BITS + w_]; \
                    sb[at + 2u * w_] = mx_rows4(cw & 0xffffu, sw); \
                    sb[at + 2u * w_ + 1u] = mx_rows4(cw >> 16u, sw); \
                } \
            } else { \
                [[unroll]] for (uint b_ = 0u; b_ < BITS; b_++) blk[b_] = rw[i_ * BITS + b_]; \
                [[unroll]] for (uint j = 0u; j < 8u; j++) { \
                    PREC vec4 v = DEC4(0u, j) * vec4(rsc[i_]); \
                    sb[at + j] = f16vec4(v); \
                } \
            } \
        } \
    } \
}
#else
#define STORE_W(buf) { \
    [[unroll]] for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task < TM * (KD / 32u)) { \
            uint at = (buf) * SB_SIZE + (task / (KD / 32u)) * KP4 + (task % (KD / 32u)) * 8u; \
            [[unroll]] for (uint b_ = 0u; b_ < BITS; b_++) blk[b_] = rw[i_ * BITS + b_]; \
            [[unroll]] for (uint j = 0u; j < 8u; j++) { \
                PREC vec4 v = DEC4(0u, j) * vec4(rsc[i_]); \
                sb[at + j] = f16vec4(v); \
            } \
        } \
    } \
}
#endif
#define STORE(buf) { STORE_W(buf) STORE_X(buf) }

    CM_C acc[FN * FM];
    [[unroll]] for (uint i = 0u; i < FN * FM; i++) acc[i] = CM_C(0.0);
#if SPLIT == 1
    CM_C accl[FN * FM];
    [[unroll]] for (uint i = 0u; i < FN * FM; i++) accl[i] = CM_C(0.0);
#endif

#define LOAD_FRAGS(fa, fl, fb, buf, kk) { \
    [[unroll]] for (uint i = 0u; i < FN; i++) { \
        coopMatLoad(fa[i], sa, (buf) * SA_SIZE + (sgn * FN + i) * 16u * KP4 + (kk) * 4u, KP4, gl_CooperativeMatrixLayoutRowMajor); \
        LOAD_LO(fl, i, buf, kk) \
    } \
    [[unroll]] for (uint j = 0u; j < FM; j++) { LOAD_B(fb, j, buf, kk) } \
}
#if SPLIT == 1
#define LOAD_LO(fl, i, buf, kk) coopMatLoad(fl[i], sl, (buf) * SA_SIZE + (sgn * FN + i) * 16u * KP4 + (kk) * 4u, KP4, gl_CooperativeMatrixLayoutRowMajor);
#else
#define LOAD_LO(fl, i, buf, kk)
#endif
#if MODE == 2
#define LOAD_B(fb, j, buf, kk) coopMatLoad(fb[j], sb, (buf) * SB_SIZE + (kk) * 16u * MP4 + (sgm * FM + j) * 4u, MP4, gl_CooperativeMatrixLayoutRowMajor);
#else
#define LOAD_B(fb, j, buf, kk) coopMatLoad(fb[j], sb, (buf) * SB_SIZE + (sgm * FM + j) * 16u * KP4 + (kk) * 4u, KP4, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#define MMA(fa, fl, fb) { \
    [[unroll]] for (uint i = 0u; i < FN; i++) { \
        [[unroll]] for (uint j = 0u; j < FM; j++) { \
            acc[i * FM + j] = coopMatMulAdd(fa[i], fb[j], acc[i * FM + j]); \
            MMA_LO(fl, fb, i, j) \
        } \
    } \
}
#if SPLIT == 1
#define MMA_LO(fl, fb, i, j) accl[i * FM + j] = coopMatMulAdd(fl[i], fb[j], accl[i * FM + j]);
#else
#define MMA_LO(fl, fb, i, j)
#endif

    CM_A fa0[FN];
    CM_A fl0[FN];
    CM_B fb0[FM];
#if FRAG_AHEAD == 1
    CM_A fa1[FN];
    CM_A fl1[FN];
    CM_B fb1[FM];
#endif

    uint cur = 0u;
    LOAD(0u);
    STORE(0u);
    barrier();
    for (uint s = 0u; s < NSLAB; s++) {
#if PREFETCH == 1
        if (s + 1u < NSLAB) LOAD(s + 1u);
#endif
#if FRAG_AHEAD == 1
        LOAD_FRAGS(fa0, fl0, fb0, cur, 0u);
        [[unroll]] for (uint kk = 0u; kk < KD / 16u; kk += 2u) {
            if (kk + 1u < KD / 16u) LOAD_FRAGS(fa1, fl1, fb1, cur, kk + 1u);
            MMA(fa0, fl0, fb0);
            if (kk + 1u < KD / 16u) {
                if (kk + 2u < KD / 16u) LOAD_FRAGS(fa0, fl0, fb0, cur, kk + 2u);
                MMA(fa1, fl1, fb1);
            }
        }
#else
        [[unroll]] for (uint kk = 0u; kk < KD / 16u; kk++) {
            LOAD_FRAGS(fa0, fl0, fb0, cur, kk);
            MMA(fa0, fl0, fb0);
        }
#endif
        if (s + 1u < NSLAB) {
#if PREFETCH == 0
            LOAD(s + 1u);
#endif
#if BUFS == 1
            barrier();
            STORE(0u);
#else
            STORE(cur ^ 1u);
            cur ^= 1u;
#endif
            barrier();
        }
    }

    // Epilogue: whole fragments straight to memory, edge fragments through
    // this subgroup's slot of the scratch buffer.
    uint slot = ((gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * SGS + sgid) * 256u;
    [[unroll]] for (uint i = 0u; i < FN; i++) {
        [[unroll]] for (uint j = 0u; j < FM; j++) {
            CM_C c = acc[i * FM + j];
#if SPLIT == 1
            c = c + accl[i * FM + j] * SPLIT_INV;
#endif
#if MODE == 1
            for (int q = 0; q < c.length(); q++) c[q] = det_act(c[q]);
#endif
            uint tok = (sgn * FN + i) * 16u;
            uint row = r0 + (sgm * FM + j) * 16u;
#if MODE == 0
            uint ob = pc.p[6] + (n0 + tok) * pc.p[7] + row;
            uint ostride = pc.p[7];
#else
            uint ob = pc.p[6] + (p0 + tok) * MROWS + row;
            uint ostride = MROWS;
#endif
            if (tok + 16u <= nrows && row + 16u <= mrows) {
                coopMatStore(c, Y.f, ob, ostride, gl_CooperativeMatrixLayoutRowMajor);
            } else if (tok < nrows && row < mrows) {
                coopMatStore(c, SCR.s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierBuffer();
                subgroupBarrier();
                for (uint e_ = lane; e_ < 256u; e_ += SG) {
                    uint t_ = e_ / 16u;
                    uint r_ = e_ % 16u;
                    if (tok + t_ < nrows && row + r_ < mrows) Y.f[ob + t_ * ostride + r_] = SCR.s[slot + e_];
                }
                subgroupMemoryBarrierBuffer();
                subgroupBarrier();
            }
        }
    }
}
"#;

/// Words of scratch a dispatch of `groups` workgroups needs.
pub fn scratch_words(v: &F16Variant, groups: u64) -> u64 {
    groups * u64::from(v.subgroups()) * 256
}

/// GLSL of the activation conversion: `n8` groups of eight `f32` (binding
/// 2 from element p4) to FP16 (binding 3 from element p6, halves). p1 = n8.
pub fn cvt_x_glsl() -> String {
    let mut s = String::new();
    head(&mut s, "pv-f16/cvt-x", 256);
    s.push_str(BINDINGS);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 3) buffer B3v { uvec4 o[]; } YV;
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * LS;
    if (i >= pc.p[1]) return;
    uint xe = (pc.p[4] >> 2u) + 2u * i;
    f16vec4 a = f16vec4(XF.x[xe]);
    f16vec4 b = f16vec4(XF.x[xe + 1u]);
    YV.o[(pc.p[6] >> 3u) + i] = uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
}
"#,
    );
    s
}

/// GLSL of the weight conversion: a packed matrix (binding 1 from word p2)
/// to FP16 rows (binding 3 from element p6, halves); one lane per row and
/// block of 32 columns; p1 rows.
pub fn cvt_w_glsl(format: WeightFormat, cols: u32) -> Result<String> {
    format.check()?;
    if !cols.is_multiple_of(32) {
        return Err(Error::Plan(
            "f16 conversion: columns must be a multiple of 32".into(),
        ));
    }
    let mut s = String::new();
    head(
        &mut s,
        &format!("pv-f16/cvt-w-{}-c{cols}", format.name()),
        256,
    );
    def(&mut s, "COLS", cols);
    def(&mut s, "BITS", format.bits());
    def(&mut s, "CODE_WORDS", format.code_words(cols));
    def(&mut s, "ROW_WORDS", format.row_words(cols));
    s.push_str(BINDINGS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    s.push_str(
        r#"
layout(std430, set = 0, binding = 3) buffer B3v { uvec4 o[]; } YV;
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * LS;
    uint r = i / (COLS / 32u);
    uint kb = i % (COLS / 32u);
    if (r >= pc.p[1]) return;
    uint cb = pc.p[2] + r * ROW_WORDS;
    for (uint b_ = 0u; b_ < BITS; b_++) blk[b_] = W.w[cb + kb * BITS + b_];
    float sc = BLOCK_SCALE(cb + CODE_WORDS, kb);
    uint ob = (pc.p[6] >> 3u) + (r * COLS + kb * 32u) / 8u;
    for (uint j = 0u; j < 8u; j += 2u) {
        precise vec4 a = DEC4(0u, j) * vec4(sc);
        precise vec4 b = DEC4(0u, j + 1u) * vec4(sc);
        f16vec4 ha = f16vec4(a);
        f16vec4 hb = f16vec4(b);
        YV.o[ob + j / 2u] = uvec4(packFloat2x16(ha.xy), packFloat2x16(ha.zw), packFloat2x16(hb.xy), packFloat2x16(hb.zw));
    }
}
"#,
    );
    Ok(s)
}

/// GLSL of the peak probe: every subgroup multiplies its fragments p1 times
/// (no memory traffic in the loop) and stores the sum (binding 3).
pub fn peak_glsl(v: &F16Variant) -> String {
    let mut s = String::new();
    head(
        &mut s,
        &format!("pv-f16/peak/{}", v.plan_name()),
        v.threads(),
    );
    def(&mut s, "FM", v.frag_m);
    def(&mut s, "FN", v.frag_n);
    def(&mut s, "SGS", v.subgroups());
    s.push_str(BINDINGS);
    s.push_str(
        r#"
#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
void main() {
    CM_A a[FN];
    CM_B b[FM];
    CM_C acc[FN * FM];
    for (uint i = 0u; i < FN; i++) a[i] = CM_A(float16_t(0.001) * float16_t(i + 1u));
    for (uint j = 0u; j < FM; j++) b[j] = CM_B(float16_t(0.002) * float16_t(j + 1u));
    for (uint i = 0u; i < FN * FM; i++) acc[i] = CM_C(0.0);
    for (uint it = 0u; it < pc.p[1]; it++) {
        [[unroll]] for (uint i = 0u; i < FN; i++)
            [[unroll]] for (uint j = 0u; j < FM; j++)
                acc[i * FM + j] = coopMatMulAdd(a[i], b[j], acc[i * FM + j]);
    }
    CM_C sum = acc[0];
    for (uint i = 1u; i < FN * FM; i++) sum = sum + acc[i];
    uint slot = (gl_WorkGroupID.x * SGS + gl_SubgroupID) * 256u;
    coopMatStore(sum, Y.f, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
}
"#,
    );
    s
}

/// Words per case of the matrix-instruction probe: inputs (A and B as
/// FP16 pairs: 256 words; C: 256 floats; split activations: 256 floats).
pub const PROBE_IN_WORDS: u32 = 768;
/// Words per case of the probe's outputs: D = A·B + C, the split result
/// (activation rows from the `f32` inputs, two accumulators from zero), its
/// two partial results, and the FP16 bits of the split activations.
pub const PROBE_OUT_WORDS: u32 = 1280;

/// GLSL of the matrix-instruction probe: one subgroup of 32 per case
/// (workgroup), one 16 x 16 x 16 step. Binding 1 inputs, binding 3 outputs.
pub fn probe_wmma_glsl() -> String {
    let mut s = String::new();
    head(&mut s, "pv-f16/probe-wmma", 32);
    def(&mut s, "IN_WORDS", PROBE_IN_WORDS);
    def(&mut s, "OUT_WORDS", PROBE_OUT_WORDS);
    let _ = writeln!(
        s,
        "#define SPLIT_INV uintBitsToFloat(0x{:08x}u)\n#define SPLIT_SCALE uintBitsToFloat(0x{:08x}u)",
        (1.0 / moe_twin::pvariant::SPLIT_SCALE).to_bits(),
        moe_twin::pvariant::SPLIT_SCALE.to_bits()
    );
    s.push_str(RNE16);
    s.push_str(BINDINGS);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 3) buffer B3u { uint u[]; } YU;
#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
shared f16vec4 sa[64];
shared f16vec4 sb[64];
shared f16vec4 sh[64];
shared f16vec4 sl[64];
shared float sc[256];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint c = gl_WorkGroupID.x;
    uint ib = c * IN_WORDS;
    uint ob = c * OUT_WORDS;
    for (uint i = lane; i < 64u; i += 32u) {
        uint wa = ib + 2u * i;
        sa[i] = f16vec4(unpackFloat2x16(W.w[wa]), unpackFloat2x16(W.w[wa + 1u]));
        uint wb = ib + 128u + 2u * i;
        sb[i] = f16vec4(unpackFloat2x16(W.w[wb]), unpackFloat2x16(W.w[wb + 1u]));
        uint xb = ib + 512u + 4u * i;
        vec4 x = vec4(uintBitsToFloat(W.w[xb]), uintBitsToFloat(W.w[xb + 1u]), uintBitsToFloat(W.w[xb + 2u]), uintBitsToFloat(W.w[xb + 3u]));
        vec4 hf = rne16(x);
        f16vec4 h = f16vec4(hf);
        precise vec4 d = (x - hf) * SPLIT_SCALE;
        sh[i] = h;
        sl[i] = f16vec4(d);
        YU.u[ob + 1024u + 2u * i] = packFloat2x16(h.xy);
        YU.u[ob + 1024u + 2u * i + 1u] = packFloat2x16(h.zw);
        YU.u[ob + 1152u + 2u * i] = packFloat2x16(sl[i].xy);
        YU.u[ob + 1152u + 2u * i + 1u] = packFloat2x16(sl[i].zw);
    }
    for (uint i = lane; i < 256u; i += 32u) sc[i] = uintBitsToFloat(W.w[ib + 256u + i]);
    barrier();
    CM_A a;
    CM_B b;
    CM_C acc;
    coopMatLoad(a, sa, 0u, 4u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b, sb, 0u, 4u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(acc, sc, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    CM_C d = coopMatMulAdd(a, b, acc);
    coopMatStore(d, Y.f, ob, 16u, gl_CooperativeMatrixLayoutRowMajor);
    CM_A ah;
    CM_A al;
    coopMatLoad(ah, sh, 0u, 4u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(al, sl, 0u, 4u, gl_CooperativeMatrixLayoutRowMajor);
    CM_C hi = coopMatMulAdd(ah, b, CM_C(0.0));
    CM_C lo = coopMatMulAdd(al, b, CM_C(0.0));
    CM_C fin = hi + lo * SPLIT_INV;
    coopMatStore(fin, Y.f, ob + 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatStore(hi, Y.f, ob + 512u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatStore(lo, Y.f, ob + 768u, 16u, gl_CooperativeMatrixLayoutRowMajor);
}
"#,
    );
    s
}

/// GLSL helper: FP16 rounding on the bits (see the kernel text).
const RNE16: &str = r#"
// FP16 rounding (nearest, ties to even) of f32 values, returned as f32,
// computed on the bits: a conversion to FP16 and back may be folded away by
// the compiler (seen on RADV: the low part of a split activation was zero).
vec4 rne16(vec4 x) {
    uvec4 b = floatBitsToUint(x);
    uvec4 a = b & 0x7fffffffu;
    uvec4 sgn = b & 0x80000000u;
    uvec4 r = (a + 0x0fffu + ((a >> 13u) & 1u)) & ~0x1fffu;
    vec4 normal = uintBitsToFloat(r | sgn);
    vec4 sub = roundEven(x * 16777216.0) * (1.0 / 16777216.0);
    vec4 big = uintBitsToFloat(sgn | 0x7f800000u);
    vec4 res;
    for (int i = 0; i < 4; i++) {
        res[i] = a[i] >= 0x7f800000u ? x[i]
            : (a[i] >= 0x477ff000u ? big[i] : (a[i] >= 0x38800000u ? normal[i] : sub[i]));
    }
    return res;
}
"#;

/// Output words per case of the bit-pattern probe: those of
/// [`probe_wmma_glsl`], then `D2 = A·B + D` (two chained steps: the value
/// between two matrix instructions).
pub const PROBE_BITS_OUT_WORDS: u32 = PROBE_OUT_WORDS + 256;

/// GLSL of the bit-pattern probe: [`probe_wmma_glsl`] plus a second chained
/// step. Binding 1 inputs, binding 3 outputs.
pub fn probe_bits_glsl() -> String {
    let s = probe_wmma_glsl()
        .replace("pv-f16/probe-wmma", "pv-f16/probe-bits")
        .replace(
            &format!("OUT_WORDS {PROBE_OUT_WORDS}"),
            &format!("OUT_WORDS {PROBE_BITS_OUT_WORDS}"),
        );
    let store = "    coopMatStore(lo, Y.f, ob + 768u, 16u, gl_CooperativeMatrixLayoutRowMajor);\n";
    s.replacen(
        store,
        &format!(
            "{store}    CM_C d2 = coopMatMulAdd(a, b, d);\n    coopMatStore(d2, Y.f, ob + 1280u, 16u, gl_CooperativeMatrixLayoutRowMajor);\n"
        ),
        1,
    )
}

/// The bit decode of [`F16Variant::fastdec`] in Rust (the kernel's
/// `mx_code16` and `mx_half`): FP16 bits of one MXFP4 code at scale byte
/// `s`, or `None` where the kernel takes the `f32` decode.
pub fn mx_fast_bits(code: u8, s: u8) -> Option<u16> {
    if !(114..=140).contains(&s) {
        return None;
    }
    let c = u32::from(code & 15);
    let e = (c >> 1) & 3;
    let m = c & 1;
    let sgn = (c & 8) << 12;
    let h = if e == 0 {
        if m == 0 { sgn } else { sgn | 0x3800 }
    } else {
        sgn | ((e + 14) << 10) | (m << 9)
    };
    let out = if h & 0x7fff == 0 {
        h
    } else {
        h.wrapping_add((u32::from(s).wrapping_sub(127)) << 10) & 0xffff
    };
    Some(out as u16)
}

/// FLOP of one peak-probe dispatch.
pub fn peak_flop(v: &F16Variant, groups: u32, iterations: u32) -> f64 {
    f64::from(groups)
        * f64::from(v.subgroups())
        * f64::from(iterations)
        * f64::from(v.frag_m * v.frag_n)
        * 2.0
        * 4096.0
}

#[allow(clippy::too_many_arguments)]
const fn fv(
    name: &'static str,
    sg: (u32, u32, u32),
    frag: (u32, u32),
    k_depth: u32,
    group: u32,
    bufs: u32,
    frag_ahead: bool,
    src: (WeightSrc, ActSrc),
    split: ActSplit,
) -> F16Variant {
    F16Variant {
        name,
        subgroup: sg.0,
        sg_m: sg.1,
        sg_n: sg.2,
        frag_m: frag.0,
        frag_n: frag.1,
        k_depth,
        group,
        bufs,
        prefetch: true,
        frag_ahead,
        wsrc: src.0,
        asrc: src.1,
        split,
        tiles_inner: false,
        rest16: false,
        fastdec: false,
    }
}

/// The variant closest to the family's kernel in the prefill path today
/// (tile 128 x 96, K 64, bands of 8, one buffer, prefetch), with 8-byte
/// staging stores.
pub const START: F16Variant = fv(
    "start",
    (32, 2, 2),
    (4, 3),
    64,
    8,
    1,
    false,
    (WeightSrc::Packed, ActSrc::F32),
    ActSplit::Single,
);

/// The dense variants of the search.
pub fn dense_variants() -> Vec<F16Variant> {
    use ActSplit::{Single as S, Split as X};
    use ActSrc::{F32 as XF, Half as XH};
    use WeightSrc::{Half as WH, Packed as WP};
    vec![
        START,
        fv("g1", (32, 2, 2), (4, 3), 64, 1, 1, false, (WP, XF), S),
        fv("k32", (32, 2, 2), (4, 3), 32, 8, 1, false, (WP, XF), S),
        fv("k128", (32, 2, 2), (4, 3), 128, 8, 1, false, (WP, XF), S),
        fv("b2", (32, 2, 2), (4, 3), 64, 8, 2, false, (WP, XF), S),
        fv("ahead", (32, 2, 2), (4, 3), 64, 8, 1, true, (WP, XF), S),
        fv("half-x", (32, 2, 2), (4, 3), 64, 8, 1, false, (WP, XH), S),
        fv("half-wx", (32, 2, 2), (4, 3), 64, 8, 1, false, (WH, XH), S),
        fv(
            "half-wx-ahead",
            (32, 2, 2),
            (4, 3),
            64,
            8,
            1,
            true,
            (WH, XH),
            S,
        ),
        fv("t128x128", (32, 2, 2), (4, 4), 64, 8, 1, false, (WH, XH), S),
        fv("t256x64", (32, 4, 1), (4, 4), 64, 8, 1, false, (WH, XH), S),
        fv(
            "t64x64-sg8",
            (32, 2, 4),
            (2, 1),
            64,
            8,
            1,
            false,
            (WH, XH),
            S,
        ),
        fv("wave64", (64, 2, 2), (4, 3), 64, 8, 1, false, (WH, XH), S),
        fv("split", (32, 2, 2), (4, 2), 64, 8, 1, false, (WP, XF), X),
        fv("split-wh", (32, 2, 2), (4, 2), 64, 8, 1, false, (WH, XF), X),
    ]
}

/// The expert variants (up- and down-projection) of the search.
pub fn expert_variants() -> Vec<F16Variant> {
    use ActSplit::{Single as S, Split as X};
    use ActSrc::F32 as XF;
    use WeightSrc::Packed as WP;
    let base = fv("e16", (32, 4, 1), (2, 1), 64, 1, 1, false, (WP, XF), S);
    vec![
        // Today's form: 16-row tiles.
        base,
        F16Variant {
            name: "e16-ti",
            tiles_inner: true,
            ..base
        },
        F16Variant {
            name: "e32-r16",
            sg_n: 2,
            rest16: true,
            ..base
        },
        F16Variant {
            name: "e64-r16",
            sg_n: 2,
            frag_n: 2,
            rest16: true,
            ..base
        },
        F16Variant {
            name: "e64-r16-ti",
            sg_n: 2,
            frag_n: 2,
            rest16: true,
            tiles_inner: true,
            ..base
        },
        F16Variant {
            name: "e64-r16-k128",
            sg_n: 2,
            frag_n: 2,
            rest16: true,
            k_depth: 128,
            ..base
        },
        F16Variant {
            name: "e64-r16-ahead",
            sg_n: 2,
            frag_n: 2,
            rest16: true,
            frag_ahead: true,
            ..base
        },
        F16Variant {
            name: "e32-r16-split",
            sg_n: 2,
            rest16: true,
            split: X,
            ..base
        },
    ]
}

/// Round 2, dense: the winners of round 1 (`t64x64-sg8`, `wave64`) as
/// references next to `start`, and variants around the eight-subgroup tile.
pub fn dense_variants_r2() -> Vec<F16Variant> {
    use ActSplit::Single as S;
    use ActSrc::Half as XH;
    use WeightSrc::Half as WH;
    let base = fv(
        "t64x64-sg8",
        (32, 2, 4),
        (2, 1),
        64,
        8,
        1,
        false,
        (WH, XH),
        S,
    );
    let r1 = dense_variants();
    let mut out = vec![START];
    out.extend(
        r1.into_iter()
            .filter(|v| v.name == "wave64" || v.name == "t64x64-sg8"),
    );
    let with = |name: &'static str, f: &dyn Fn(&mut F16Variant)| {
        let mut v = F16Variant { name, ..base };
        f(&mut v);
        v
    };
    out.extend([
        with("sg8-k128", &|v| v.k_depth = 128),
        with("sg8-k32", &|v| v.k_depth = 32),
        with("sg8-g1", &|v| v.group = 1),
        with("sg8-g16", &|v| v.group = 16),
        with("sg8-b2", &|v| v.bufs = 2),
        with("sg8-ahead", &|v| v.frag_ahead = true),
        with("sg8-w64", &|v| v.subgroup = 64),
        with("sg8-t128x64", &|v| v.frag_m = 4),
        with("sg8-t64x128", &|v| v.frag_n = 2),
        with("sg16-t64x64", &|v| {
            v.sg_m = 4;
            v.sg_n = 4;
            v.frag_m = 1;
            v.frag_n = 1;
        }),
        with("sg8-t32x128", &|v| {
            v.sg_m = 1;
            v.sg_n = 8;
            v.frag_m = 2;
            v.frag_n = 1;
        }),
    ]);
    out
}

/// Round 2, experts: `e16` (today) and `e32-r16` (round 1 winner) as
/// references, and variants against the staging cost per small tile:
/// activations converted once (`xh`, up-projection), fewer registers per
/// subgroup, more matrix rows per workgroup, K depth, buffers, wave size.
pub fn expert_variants_r2() -> Vec<F16Variant> {
    let r1 = expert_variants();
    let base = r1
        .iter()
        .copied()
        .find(|v| v.name == "e32-r16")
        .unwrap_or(r1[0]);
    let mut out: Vec<F16Variant> = r1
        .into_iter()
        .filter(|v| v.name == "e16" || v.name == "e32-r16")
        .collect();
    let with = |name: &'static str, f: &dyn Fn(&mut F16Variant)| {
        let mut v = F16Variant { name, ..base };
        f(&mut v);
        v
    };
    out.extend([
        with("e32-r16-xh", &|v| v.asrc = ActSrc::Half),
        with("e32-sg8-1x1", &|v| v.frag_m = 1),
        with("e64-sg8", &|v| {
            v.sg_m = 2;
            v.sg_n = 4;
            v.frag_m = 2;
            v.frag_n = 1;
        }),
        with("e64-sg8-xh", &|v| {
            v.sg_m = 2;
            v.sg_n = 4;
            v.frag_m = 2;
            v.frag_n = 1;
            v.asrc = ActSrc::Half;
        }),
        with("e32-tm256", &|v| v.frag_m = 4),
        with("e32-r16-k32", &|v| v.k_depth = 32),
        with("e32-r16-b2", &|v| v.bufs = 2),
        with("e32-r16-w64", &|v| v.subgroup = 64),
        with("e32-r16-ti", &|v| v.tiles_inner = true),
    ]);
    out
}

/// Round 3, experts: the round-2 winners with the bit decode of the MXFP4
/// weights ([`F16Variant::fastdec`]) next to themselves without it, and
/// taller token tiles (more token fragments per decoded weight).
pub fn expert_variants_r3() -> Vec<F16Variant> {
    let r2 = expert_variants_r2();
    let pick = |n: &str| r2.iter().copied().find(|v| v.name == n);
    let mut out: Vec<F16Variant> = ["e32-r16", "e32-r16-w64", "e32-sg8-1x1", "e64-sg8-xh"]
        .into_iter()
        .filter_map(pick)
        .collect();
    let with = |name: &'static str, base: &str, f: &dyn Fn(&mut F16Variant)| {
        pick(base).map(|b| {
            let mut v = F16Variant { name, ..b };
            v.fastdec = true;
            f(&mut v);
            v
        })
    };
    out.extend(
        [
            with("e32-r16-fd", "e32-r16", &|_| {}),
            with("e32-r16-w64-fd", "e32-r16-w64", &|_| {}),
            with("e32-sg8-1x1-fd", "e32-sg8-1x1", &|_| {}),
            with("e64-sg8-xh-fd", "e64-sg8-xh", &|_| {}),
            with("e64-sg8-fd", "e64-sg8", &|_| {}),
            with("e32-sg8-1x1-fd-xh", "e32-sg8-1x1", &|v| {
                v.asrc = ActSrc::Half
            }),
            with("e64-w64-fd", "e32-r16-w64", &|v| {
                v.sg_n = 2;
                v.rest16 = true;
            }),
            with("e32-r16-fd-k32", "e32-r16", &|v| v.k_depth = 32),
        ]
        .into_iter()
        .flatten(),
    );
    out
}

/// Translates a kernel of the family (Vulkan 1.3) through a cache directory
/// (`MOE_VK_CACHE_DIR`): a cached module is used without a compiler.
pub fn spirv_cached(glsl: &str) -> Result<Vec<u32>> {
    let dir = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in "moe-vk-coop-spv-1".bytes().chain([0u8]).chain(glsl.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let file = dir.as_ref().map(|d| d.join(format!("{h:016x}.coop.spv")));
    if let Some(f) = &file
        && let Ok(bytes) = std::fs::read(f)
        && bytes.len() >= 20
        && bytes.len().is_multiple_of(4)
    {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if words[0] == 0x0723_0203 {
            return Ok(words);
        }
    }
    let words = crate::prefill::coop::translate(glsl)?;
    if let Some(f) = &file {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tmp = f.with_extension("tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
    Ok(words)
}

/// Twin of one dense output: row `r` of `m` times activation row `x`.
pub fn dense_twin(
    model: WmmaModel,
    split: ActSplit,
    m: &crate::pack::PackedMatrix,
    x: &[f32],
    r: usize,
) -> f32 {
    let cols = m.cols as usize;
    let w: Vec<f32> = (0..cols)
        .map(|c| moe_twin::pvariant::fp16(m.element(r, c) * m.scale(r, c / 32)))
        .collect();
    moe_twin::pvariant::coop_dot(model, split, &w, x)
}

/// FP16 values of the rows of an expert's `w1` (`up`) or `w2`.
pub fn expert_rows16(e: &moe_twin::expert::ExpertWeights, up: bool) -> Vec<f32> {
    let w = if up {
        moe_twin::pvariant::expert_w1(e)
    } else {
        moe_twin::pvariant::expert_w2(e)
    };
    w.into_iter().map(moe_twin::pvariant::fp16).collect()
}

/// Twin of one expert output: row `r` of `rows16` (`k` columns each) times
/// `x`, with the activation tail for the up-projection.
pub fn expert_twin(
    model: WmmaModel,
    split: ActSplit,
    rows16: &[f32],
    k: usize,
    x: &[f32],
    r: usize,
    up: bool,
) -> f32 {
    let v = moe_twin::pvariant::coop_dot(model, split, &rows16[r * k..(r + 1) * k], x);
    if up { moe_twin::expert::act(v) } else { v }
}

/// Tile tables of a variant: main tiles of the variant's height and, with
/// rest tiles, 16-row tiles for what is left of every expert. Input: the
/// routes in tiles of one row each are not needed; `routes` with tiles of
/// the variant's height are split.
pub fn split_routes(
    r: &crate::prefill::bench::HostRoutes,
    tile_rows: u32,
    rest16: bool,
) -> (Vec<u32>, Vec<u32>) {
    let mut main = Vec::new();
    let mut rest = Vec::new();
    for t in r.tiles.chunks(4) {
        if !rest16 || t[2] == tile_rows {
            main.extend_from_slice(t);
        } else {
            let mut p = t[1];
            let end = t[1] + t[2];
            while p < end {
                let n = (end - p).min(16);
                rest.extend_from_slice(&[t[0], p, n, 0]);
                p += n;
            }
        }
    }
    (main, rest)
}

/// Rows the kernels of a variant compute for a tile table (padding
/// included).
pub fn computed_rows(main: &[u32], rest: &[u32], tile_rows: u32) -> u64 {
    (main.len() / 4) as u64 * u64::from(tile_rows) + (rest.len() / 4) as u64 * 16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_decode_gives_the_fp16_of_the_scaled_code() {
        for s in 0u8..=255 {
            for code in 0u8..16 {
                let exact = moe_format::numeric::mxfp4::element_to_f32(code, s);
                let want = moe_twin::pvariant::fp16(exact);
                match mx_fast_bits(code, s) {
                    Some(bits) => {
                        let got = half_from_bits(bits);
                        assert_eq!(got.to_bits(), want.to_bits(), "code {code} scale {s}");
                        // A normal FP16 number (or zero).
                        assert!(
                            bits & 0x7fff == 0 || (bits >> 10) & 31 != 0,
                            "code {code} scale {s}"
                        );
                    }
                    None => assert!(!(114..=140).contains(&s)),
                }
            }
        }
    }

    fn half_from_bits(b: u16) -> f32 {
        let sign = if b & 0x8000 != 0 { -1.0f32 } else { 1.0 };
        let e = i32::from((b >> 10) & 31);
        let m = f32::from(b & 0x3ff);
        if e == 0 {
            sign * m * 2f32.powi(-24)
        } else {
            sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        }
    }

    fn kinds() -> Vec<F16Kind> {
        let e = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        vec![
            F16Kind::Dense {
                format: WeightFormat::FP8,
                cols: 3072,
            },
            F16Kind::Dense {
                format: WeightFormat::BF16,
                cols: 1536,
            },
            F16Kind::Up { shape: e },
            F16Kind::Down { shape: e },
        ]
    }

    #[test]
    fn variants_generate_with_unique_ids() {
        let mut ids = std::collections::HashSet::new();
        let mut n = 0;
        for k in kinds() {
            let vs = if matches!(k, F16Kind::Dense { .. }) {
                dense_variants()
            } else {
                expert_variants()
            };
            for v in vs {
                let src = glsl(&v, &k).unwrap_or_else(|e| panic!("{}: {e}", v.name));
                assert!(src.contains(&id(&v, &k)));
                assert!(ids.insert(id(&v, &k)));
                n += 1;
                if v.rest16 {
                    glsl(&v.rest(), &k).unwrap();
                }
            }
        }
        assert!(dense_variants().len() + expert_variants().len() >= 12);
        for k in kinds() {
            let vs = if matches!(k, F16Kind::Dense { .. }) {
                dense_variants_r2()
            } else {
                expert_variants_r2()
            };
            for v in vs {
                glsl(&v, &k).unwrap_or_else(|e| panic!("r2 {}: {e}", v.name));
                if v.rest16 {
                    glsl(&v.rest(), &k).unwrap();
                }
            }
        }
        assert!(n >= 40);
        // The tile of the vendor study fits two workgroups per compute unit.
        assert!(START.shared_bytes(&kinds()[0]) <= 32 * 1024);
    }

    #[test]
    fn rest_tiles_cover_every_pair_once() {
        let r = crate::prefill::bench::HostRoutes::random(300, 64, 10, 64, 5);
        let (main, rest) = split_routes(&r, 64, true);
        let mut seen = vec![0u8; r.pairs.len()];
        for t in main.chunks(4).chain(rest.chunks(4)) {
            for p in t[1]..t[1] + t[2] {
                seen[p as usize] += 1;
            }
        }
        assert!(seen.iter().all(|s| *s == 1));
        assert!(rest.chunks(4).all(|t| t[2] <= 16));
        assert!(computed_rows(&main, &rest, 64) < (r.tile_count() as u64) * 64);
    }

    #[test]
    fn kernels_translate_and_validate() {
        let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
        if std::process::Command::new(&glslc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("SKIP: no glslc");
            return;
        }
        let val = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .is_ok();
        let mut all: Vec<String> = vec![
            cvt_x_glsl(),
            peak_glsl(&START),
            probe_wmma_glsl(),
            probe_bits_glsl(),
        ];
        assert!(probe_bits_glsl().contains("d2 = coopMatMulAdd"));
        assert!(probe_bits_glsl().contains("OUT_WORDS 1536"));
        all.push(cvt_w_glsl(WeightFormat::FP8, 3072).unwrap());
        all.push(cvt_w_glsl(WeightFormat::BF16, 1536).unwrap());
        for k in kinds() {
            let mut vs = if matches!(k, F16Kind::Dense { .. }) {
                dense_variants()
            } else {
                expert_variants()
            };
            vs.extend(if matches!(k, F16Kind::Dense { .. }) {
                dense_variants_r2()
            } else {
                let mut e = expert_variants_r2();
                e.extend(expert_variants_r3());
                e
            });
            for v in vs {
                all.push(glsl(&v, &k).unwrap());
                if v.rest16 {
                    all.push(glsl(&v.rest(), &k).unwrap());
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("pvf16-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        for (i, g) in all.iter().enumerate() {
            let words = crate::prefill::coop::translate(g)
                .unwrap_or_else(|e| panic!("{e}\n{}", g.lines().nth(5).unwrap_or("")));
            if val {
                let f = dir.join(format!("{i}.spv"));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&f, bytes).unwrap();
                let out = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&f)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{}: {}",
                    g.lines().nth(5).unwrap_or(""),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
