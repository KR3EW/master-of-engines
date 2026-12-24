//! Kernels of the image encoder. Every kernel but the products has a twin in
//! [`moe_twin::vision`] and gives its bits; the products of the matrix instruction are held to
//! the bound of the class `DeviceF16` ([`crate::prefill::f16::check`]).
//!
//! Buffers: 0 control, 1 parameters, 2 and 3 inputs, 4 and 5 outputs. Bases and strides count
//! words of 32 bits.

use crate::error::{Error, Result};
use crate::kernelgen::{WeightFormat, def, header};
use crate::mathfn;
use crate::prefill::f16;
use crate::prefill::kern::PfEpilogue;
use crate::pvariant::f16::F16Variant;
use moe_twin::vision::{GELU_A, GELU_B, LOWEST, SLAB};

/// Lanes of the kernels that work on one row.
pub const LANES: u32 = 64;

/// How the operands of attention enter its two products. Rounding to FP16 loses what the scores
/// are most sensitive to. A second part of an operand brings it back, for all dimensions of a
/// head or for the first ones of an order in which the ones that matter come first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operands {
    /// `f32`, without the matrix instruction.
    F32,
    /// FP16.
    Halves {
        /// Dimensions of queries and keys in two parts: a multiple of 8. At most the head.
        scores: u32,
        /// Dimensions of the values, and of the weights they are summed with, in two parts:
        /// none, half a head or a whole one.
        values: u32,
    },
}

impl Default for Operands {
    fn default() -> Self {
        Operands::FULL
    }
}

impl Operands {
    /// Rounded once: two passes.
    pub const ROUNDED: Operands = Operands::Halves {
        scores: 0,
        values: 0,
    };
    /// Queries and keys in two parts: four passes.
    pub const SCORES: Operands = Operands::Halves {
        scores: u32::MAX,
        values: 0,
    };
    /// Weights and values as well: six passes, as close to `f32` as the split products.
    pub const FULL: Operands = Operands::Halves {
        scores: u32::MAX,
        values: u32::MAX,
    };

    /// Dimensions of a head in two parts: queries and keys, values.
    pub fn split(self, head: u32) -> (u32, u32) {
        match self {
            Operands::F32 => (0, 0),
            Operands::Halves { scores, values } => (scores.min(head), values.min(head)),
        }
    }

    /// Whether a kernel exists for heads of `head` dimensions.
    fn fits(self, head: u32) -> bool {
        let (scores, values) = self.split(head);
        scores.is_multiple_of(8) && (2 * values).is_multiple_of(head)
    }

    /// Width of queries and keys with their second parts.
    pub fn keys(self, head: u32) -> u32 {
        head + 2 * self.split(head).0
    }

    /// Multiplications and additions per pair of query and key.
    pub fn work(self, head: u32) -> u32 {
        2 * (self.keys(head) + head + 2 * self.split(head).1)
    }

    /// Words of a row of queries or keys and of a row of values.
    pub fn words(self, head: u32) -> (u32, u32) {
        match self {
            Operands::F32 => (head, head),
            _ => (self.keys(head) / 2, (head + self.split(head).1) / 2),
        }
    }

    fn name(self, head: u32) -> String {
        match self {
            Operands::F32 => "f32".to_owned(),
            _ => {
                let (scores, values) = self.split(head);
                format!("s{scores}v{values}")
            }
        }
    }
}

/// A kernel of the encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionKey {
    /// RMSNorm of a row. `half`: to FP16 with `extra` low columns, else to `f32`.
    Norm {
        /// Row width.
        d: u32,
        /// Low columns.
        extra: u32,
        /// Bits of the epsilon.
        eps_bits: u32,
        /// FP16 output.
        half: bool,
    },
    /// `silu(a) * b`, scaled below `2^14`, to FP16.
    Gate {
        /// Row width.
        d: u32,
        /// Low columns.
        extra: u32,
    },
    /// Residual: `h + y * scale`.
    Add {
        /// Row width.
        d: u32,
    },
    /// `f32` rows, scaled below `2^14`, to FP16 with low columns. `merge`: a row is a square of
    /// 2 x 2 patches.
    Pack {
        /// Width of a source row.
        d: u32,
        /// Low columns.
        extra: u32,
        /// Four patches side by side.
        merge: bool,
        /// GELU first.
        gelu: bool,
    },
    /// Queries, keys and values by head, queries and keys turned.
    Heads {
        /// Heads.
        heads: u32,
        /// Width of a head.
        head: u32,
        /// Form of the output.
        operands: Operands,
    },
    /// Attention of a few queries of a head over all its keys.
    Attend {
        /// Width of a head.
        head: u32,
        /// Form of queries, keys and values.
        operands: Operands,
        /// Lanes of the subgroup that holds a matrix; 0: plain sums in the order of the twin.
        lanes: u32,
    },
    /// A product with FP16 operands and plain sums (devices without the instruction).
    Product {
        /// Columns of the input.
        cols: u32,
        /// Columns the matrix holds; the input runs over them again where it is wider.
        stored: u32,
    },
}

impl VisionKey {
    /// Identifier.
    pub fn id(&self) -> String {
        match *self {
            VisionKey::Norm {
                d,
                extra,
                eps_bits,
                half,
            } => {
                format!(
                    "vision/norm-d{d}-x{extra}-e{eps_bits:08x}-{}",
                    if half { "h" } else { "f" }
                )
            }
            VisionKey::Gate { d, extra } => format!("vision/gate-d{d}-x{extra}"),
            VisionKey::Add { d } => format!("vision/add-d{d}"),
            VisionKey::Pack {
                d,
                extra,
                merge,
                gelu,
            } => {
                format!(
                    "vision/pack-d{d}-x{extra}-m{}-g{}",
                    u8::from(merge),
                    u8::from(gelu)
                )
            }
            VisionKey::Heads {
                heads,
                head,
                operands,
            } => format!("vision/heads-{heads}x{head}-{}", operands.name(head)),
            VisionKey::Attend {
                head,
                operands,
                lanes,
            } => {
                let how = match lanes {
                    0 => "plain".to_owned(),
                    32 => "matrix".to_owned(),
                    lanes => format!("matrix-w{lanes}"),
                };
                format!("vision/attend-{head}-{}-{how}", operands.name(head))
            }
            VisionKey::Product { cols, stored } => format!("vision/product-c{cols}-w{stored}"),
        }
    }

    /// Whether the kernel needs the matrix instruction.
    pub fn cooperative(&self) -> bool {
        matches!(self, VisionKey::Attend { lanes: 1.., .. })
    }

    /// The source.
    ///
    /// # Errors
    /// If a size does not fit the kernel.
    pub fn glsl(&self) -> Result<String> {
        let id = self.id();
        let refuse = || Error::Plan(format!("{id}: sizes that do not fit the kernel"));
        let row = |d: u32, extra: u32| d > 0 && d.is_multiple_of(4) && extra.is_multiple_of(2);
        let mut s;
        match *self {
            VisionKey::Norm {
                d,
                extra,
                eps_bits,
                half,
            } => {
                if !row(d, extra) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                bits(&mut s, "EPS", f32::from_bits(eps_bits));
                bits(&mut s, "SHARE", 1.0 / d as f32);
                rows(&mut s, d, extra, half);
                s.push_str(NORM);
            }
            VisionKey::Gate { d, extra } => {
                if !row(d, extra) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                rows(&mut s, d, extra, true);
                s.push_str(GATE);
                s.push_str(LEVEL);
            }
            VisionKey::Add { d } => {
                if !row(d, 0) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                def(&mut s, "D", d);
                s.push_str(ADD);
            }
            VisionKey::Pack {
                d,
                extra,
                merge,
                gelu,
            } => {
                let wide = if merge { d * 4 } else { d };
                if !row(wide, extra) || !d.is_multiple_of(4) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                def(&mut s, "SRC", d);
                def(&mut s, "MERGE", u32::from(merge));
                def(&mut s, "GELU", u32::from(gelu));
                bits(&mut s, "GELU_A", GELU_A);
                bits(&mut s, "GELU_B", GELU_B);
                rows(&mut s, wide, extra, true);
                s.push_str(PACK);
                s.push_str(LEVEL);
            }
            VisionKey::Heads {
                heads,
                head,
                operands,
            } => {
                if heads == 0 || head == 0 || !head.is_multiple_of(4) || !operands.fits(head) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                def(&mut s, "HEADS", heads);
                def(&mut s, "DH", head);
                forms(&mut s, operands, head);
                s.push_str(HALF);
                s.push_str(TURN);
                s.push_str(HEADS);
            }
            VisionKey::Attend {
                head,
                operands,
                lanes,
            } => {
                let matrix = lanes > 0;
                let queries = queries(matrix);
                let fits = head > 0
                    && matches!(lanes, 0 | 8 | 16 | 32 | 64)
                    && head <= 128
                    && head.is_multiple_of(if matrix { 32 } else { 16 })
                    && operands.fits(head)
                    && !(matrix && operands == Operands::F32);
                if !fits {
                    return Err(refuse());
                }
                s = header(4 * queries, true, &id);
                def(&mut s, "DH", head);
                forms(&mut s, operands, head);
                def(&mut s, "KW", operands.keys(head));
                def(&mut s, "SLAB", SLAB as u32);
                def(&mut s, "QN", queries);
                // Half a head at a time: less workgroup memory.
                def(&mut s, "DP", head / 2);
                def(&mut s, "COOP", u32::from(matrix));
                if matrix {
                    def(&mut s, "GROUPS", 4 * queries / lanes);
                }
                bits(&mut s, "INV", mathfn::rsqrt(head as f32));
                bits(&mut s, "LOWEST", LOWEST);
                if matrix {
                    s = s.replacen("#version 450\n", COOP_EXTENSIONS, 1);
                }
                s.push_str(HALF);
                s.push_str(&mathfn::glsl());
                s.push_str(ATTEND);
            }
            VisionKey::Product { cols, stored } => {
                if stored == 0 || !stored.is_multiple_of(4) || !cols.is_multiple_of(stored) {
                    return Err(refuse());
                }
                s = header(LANES, true, &id);
                def(&mut s, "COLS", cols);
                def(&mut s, "STORED", stored);
                s.push_str(PRODUCT);
            }
        }
        Ok(s.replace("WRITE_HALF\n", WRITE_HALF))
    }
}

/// The dense product of the matrix instruction for an input of `cols` columns over a matrix that
/// holds `stored`: the high parts of a row meet the matrix, then its low parts meet it again.
///
/// # Errors
/// If `cols` is no multiple of `stored`, or `stored` no multiple of the kernel's slab.
pub fn dense(variant: &F16Variant, cols: u32, stored: u32) -> Result<(String, String)> {
    let (id, glsl) = f16::dense_glsl(variant, WeightFormat::BF16, cols, &PfEpilogue::Store)?;
    if stored == cols {
        return Ok((id, glsl));
    }
    let place = "(r0 + r) * COLS + (s) * KD + q * 8u";
    let fits = cols.is_multiple_of(stored) && stored.is_multiple_of(variant.k_depth);
    if !fits || glsl.matches(place).count() != 1 {
        return Err(Error::Plan(format!("{id}: a matrix of {stored} columns")));
    }
    let again = format!("(r0 + r) * {stored}u + ((s) * KD) % {stored}u + q * 8u");
    Ok((format!("{id}/over-{stored}"), glsl.replace(place, &again)))
}

/// Queries per workgroup of the attention kernel: fewer without the matrix instruction, since
/// devices that lack it may have little workgroup memory.
pub fn queries(matrix: bool) -> u32 {
    if matrix { 64 } else { 16 }
}

/// Definitions of the layout of queries, keys and values.
fn forms(s: &mut String, operands: Operands, head: u32) {
    let (row, values) = operands.words(head);
    let (scores, of_values) = operands.split(head);
    def(s, "HALVES", u32::from(operands != Operands::F32));
    def(s, "SCORES", scores);
    // Halves of a head whose values have a second part.
    def(s, "SPLIT", 2 * of_values / head);
    def(s, "WQK", row);
    def(s, "WV", values);
}

fn bits(s: &mut String, name: &str, value: f32) {
    s.push_str(&format!(
        "#define {name} uintBitsToFloat(0x{:08x}u)\n",
        value.to_bits()
    ));
}

/// Definitions and functions of the kernels that write a row.
fn rows(s: &mut String, d: u32, extra: u32, half: bool) {
    def(s, "D", d);
    def(s, "EXTRA", extra);
    def(s, "HALF_OUT", u32::from(half));
    s.push_str(HALF);
    s.push_str(&mathfn::glsl());
}

const COOP_EXTENSIONS: &str = "#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : enable
";

/// FP16 on the bits: nearest, ties to even. A conversion and back may be folded away by a
/// driver, which would lose the low part.
const HALF: &str = r#"
uint half_bits(float x) {
    uint b = floatBitsToUint(x);
    uint a = b & 0x7fffffffu;
    uint sign = (b >> 16u) & 0x8000u;
    if (a >= 0x477ff000u) return sign | 0x7c00u;
    if (a >= 0x38800000u) {
        uint r = a + 0x0fffu + ((a >> 13u) & 1u);
        return sign | ((r >> 13u) - 0x1c000u);
    }
    precise float t = abs(x) * 16777216.0;
    return sign | uint(roundEven(t));
}
float half_value(uint h) {
    uint a = h & 0x7fffu;
    float v = a >= 0x0400u ? uintBitsToFloat((a + 0x1c000u) << 13u) : float(a) * (1.0 / 16777216.0);
    return (h & 0x8000u) != 0u ? -v : v;
}
uint low_bits(float x) {
    precise float rest = x - half_value(half_bits(x));
    return half_bits(rest);
}
uint pair_bits(float a, float b) { return half_bits(a) | (half_bits(b) << 16u); }
"#;

/// Row to FP16 words, then the low parts of the listed columns. `VALUE(c)` gives column c.
/// p5 output base, p6 output stride, p4 list base.
const WRITE_HALF: &str = r#"
#define STORE_FOUR(i, v) { \
    OUT.u[pc.p[5] + row * pc.p[6] + 2u * (i)] = pair_bits((v).x, (v).y); \
    OUT.u[pc.p[5] + row * pc.p[6] + 2u * (i) + 1u] = pair_bits((v).z, (v).w); }
#define STORE_EXTRA \
    for (uint e = lane; e < uint(EXTRA) / 2u; e += uint(LS)) { \
        float a = VALUE(P.u[pc.p[4] + 2u * e]); \
        float b = VALUE(P.u[pc.p[4] + 2u * e + 1u]); \
        OUT.u[pc.p[5] + row * pc.p[6] + uint(D) / 2u + e] = low_bits(a) | (low_bits(b) << 16u); \
    }
"#;

const NORM: &str = concat!(
    r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } P;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } H;
layout(std430, set = 0, binding = 4) buffer B4 { uint u[]; } OUT;
shared float part[LS];
"#,
    // p1 input base, p2 input stride, p3 gain base
    r#"
uint row;
float scale;
float VALUE(uint c) {
    PREC float v = H.f[pc.p[1] + row * pc.p[2] + c] * scale;
    PREC float o = v * uintBitsToFloat(P.u[pc.p[3] + c]);
    return o;
}
WRITE_HALF
void main() {
    uint lane = gl_LocalInvocationID.x;
    row = FIRST + gl_WorkGroupID.y;
    if (row >= LIVE) return;
    uint base = pc.p[1] + row * pc.p[2];
    PREC vec4 s = vec4(0.0);
    for (uint i = lane; i < uint(D) / 4u; i += uint(LS)) {
        vec4 v = vec4(H.f[base + 4u * i], H.f[base + 4u * i + 1u], H.f[base + 4u * i + 2u], H.f[base + 4u * i + 3u]);
        s = s + v * v;
    }
    PREC float mine = (s.x + s.y) + (s.z + s.w);
    part[lane] = mine;
    barrier();
    PREC float total = 0.0;
    for (uint i = 0u; i < uint(LS); i++) total = total + part[i];
    PREC float mean = total * SHARE + EPS;
    scale = det_rsqrt(mean);
    for (uint i = lane; i < uint(D) / 4u; i += uint(LS)) {
        vec4 v = vec4(VALUE(4u * i), VALUE(4u * i + 1u), VALUE(4u * i + 2u), VALUE(4u * i + 3u));
#if HALF_OUT == 1
        STORE_FOUR(i, v)
#else
        uint o = pc.p[5] + row * pc.p[6] + 4u * i;
        for (uint k = 0u; k < 4u; k++) OUT.u[o + k] = floatBitsToUint(v[k]);
#endif
    }
#if HALF_OUT == 1
    STORE_EXTRA
#endif
}
"#
);

const GATE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } P;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } A;
layout(std430, set = 0, binding = 4) buffer B4 { uint u[]; } OUT;
layout(std430, set = 0, binding = 5) buffer B5 { float f[]; } SCALE;
shared float part[LS];
uint row;
float down;
// p1 base of a, p2 stride of a and b, p3 base of b, p7 base of the scales
float inner(uint c) {
    uint i = row * pc.p[2] + c;
    PREC float v = det_silu(A.f[pc.p[1] + i]) * A.f[pc.p[3] + i];
    return v;
}
"#;

const ADD: &str = r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } Y;
layout(std430, set = 0, binding = 3) readonly buffer B3 { float f[]; } SCALE;
layout(std430, set = 0, binding = 4) buffer B4 { float f[]; } H;
// p1 base of y, p2 stride of y, p5 base of h, p6 stride of h, p7 base of the scales
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    if (row >= LIVE) return;
    float s = SCALE.f[pc.p[7] + row];
    for (uint c = lane; c < uint(D); c += uint(LS)) {
        PREC float u = Y.f[pc.p[1] + row * pc.p[2] + c] * s;
        PREC float h = H.f[pc.p[5] + row * pc.p[6] + c] + u;
        H.f[pc.p[5] + row * pc.p[6] + c] = h;
    }
}
"#;

/// The rest of a kernel whose values are `inner(c)`: brings the largest value of a row to
/// `[2^13, 2^14)` by a power of two, which is stored to undo it after the product. Without it
/// FP16 has no digits left for small rows, and no room for large ones.
const LEVEL: &str = r#"
float VALUE(uint c) {
    PREC float v = inner(c) * down;
    return v;
}
WRITE_HALF
void main() {
    uint lane = gl_LocalInvocationID.x;
    row = FIRST + gl_WorkGroupID.y;
    if (row >= LIVE) return;
    vec4 kept[(D / 4 + LS - 1) / LS];
    float top = 0.0;
    for (uint j = 0u; lane + j * uint(LS) < uint(D) / 4u; j++) {
        uint c = 4u * (lane + j * uint(LS));
        kept[j] = vec4(inner(c), inner(c + 1u), inner(c + 2u), inner(c + 3u));
        vec4 a = abs(kept[j]);
        top = max(top, max(max(a.x, a.y), max(a.z, a.w)));
    }
    part[lane] = top;
    barrier();
    for (uint i = 0u; i < uint(LS); i++) top = max(top, part[i]);
    int e = max(int(floatBitsToUint(top) >> 23u) - 127 - 13, -14);
    down = uintBitsToFloat(uint(127 - e) << 23u);
    if (lane == 0u) SCALE.f[pc.p[7] + row] = uintBitsToFloat(uint(127 + e) << 23u);
    for (uint i = lane, j = 0u; i < uint(D) / 4u; i += uint(LS), j++) {
        PREC vec4 v = kept[j] * vec4(down);
        STORE_FOUR(i, v)
    }
    STORE_EXTRA
}
"#;

const PACK: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } P;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } X;
layout(std430, set = 0, binding = 4) buffer B4 { uint u[]; } OUT;
layout(std430, set = 0, binding = 5) buffer B5 { float f[]; } SCALE;
shared float part[LS];
uint row;
float down;
// p1 input base, p2 input stride, p3 patches per row of the picture (merge), p7 base of the
// scales, p8 base of the scales the input still needs, plus one (0: none)
float inner(uint c) {
#if MERGE == 1
    uint cells = pc.p[3] / 2u;
    uint k = c / uint(SRC);
    uint patch_ = (2u * (row / cells) + k / 2u) * pc.p[3] + 2u * (row % cells) + k % 2u;
    float x = X.f[pc.p[1] + patch_ * pc.p[2] + c % uint(SRC)];
#else
    PREC float x = X.f[pc.p[1] + row * pc.p[2] + c];
    if (pc.p[8] != 0u) x = x * SCALE.f[pc.p[8] - 1u + row];
#endif
#if GELU == 1
    PREC float x3 = (x * x) * x;
    PREC float t = GELU_A * (x + GELU_B * x3);
    PREC float one = 1.0 + det_tanh(t);
    PREC float o = (0.5 * x) * one;
    return o;
#else
    return x;
#endif
}
"#;

/// Pair `u` of head row at word `base` of the source, turned. The table holds `cos, sin` per
/// position and pair: rows of the picture first (p8), then columns (p9); p10 patches per row.
const TURN: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } P;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } X;
vec2 turned(uint base, uint n, uint u) {
    uint q = uint(DH) / 4u;
    uint at = u < q ? pc.p[8] + ((n / pc.p[10]) * q + u) * 2u : pc.p[9] + ((n % pc.p[10]) * q + u - q) * 2u;
    float c = uintBitsToFloat(P.u[at]);
    float s = uintBitsToFloat(P.u[at + 1u]);
    float a = X.f[base + 2u * u];
    float b = X.f[base + 2u * u + 1u];
    PREC float x = a * c - b * s;
    PREC float y = a * s + b * c;
    return vec2(x, y);
}
"#;

const HEADS: &str = include_str!("vision_heads.comp");

const ATTEND: &str = include_str!("vision_attend.comp");

const PRODUCT: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint u[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint u[]; } X;
layout(std430, set = 0, binding = 4) buffer B4 { float f[]; } OUT;
// p1 matrix rows, p2 weight base, p4 input base, p7 input stride, p5 output base, p6 output stride
void main() {
    uint n = FIRST + gl_WorkGroupID.y;
    if (n >= LIVE) return;
    for (uint r = gl_LocalInvocationID.x; r < pc.p[1]; r += uint(LS)) {
        PREC vec4 s = vec4(0.0);
        uint w = pc.p[2] + r * uint(STORED) / 2u;
        uint x = pc.p[4] + n * pc.p[7];
        for (uint c = 0u; c < uint(COLS) / 2u; c += 2u) {
            uint at = w + c % (uint(STORED) / 2u);
            vec4 a = vec4(unpackHalf2x16(W.u[at]), unpackHalf2x16(W.u[at + 1u]));
            vec4 b = vec4(unpackHalf2x16(X.u[x + c]), unpackHalf2x16(X.u[x + c + 1u]));
            s = s + a * b;
        }
        PREC float o = (s.x + s.y) + (s.z + s.w);
        OUT.f[pc.p[5] + n * pc.p[6] + r] = o;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// One key of every kind, in the sizes of the real encoder.
    pub(crate) fn keys() -> Vec<VisionKey> {
        let eps_bits = 1e-5f32.to_bits();
        let mut out = vec![
            VisionKey::Norm {
                d: 2048,
                extra: 64,
                eps_bits,
                half: true,
            },
            VisionKey::Norm {
                d: 2048,
                extra: 0,
                eps_bits,
                half: false,
            },
            VisionKey::Gate { d: 6144, extra: 64 },
            VisionKey::Add { d: 2048 },
            VisionKey::Pack {
                d: 2048,
                extra: 64,
                merge: false,
                gelu: false,
            },
            VisionKey::Pack {
                d: 2048,
                extra: 8192,
                merge: true,
                gelu: false,
            },
            VisionKey::Pack {
                d: 3072,
                extra: 3072,
                merge: false,
                gelu: true,
            },
            VisionKey::Product {
                cols: 4096,
                stored: 2048,
            },
        ];
        let some = Operands::Halves {
            scores: 32,
            values: 64,
        };
        for operands in [
            Operands::F32,
            Operands::ROUNDED,
            Operands::SCORES,
            Operands::FULL,
            some,
        ] {
            let (heads, head) = (16, 128);
            out.push(VisionKey::Heads {
                heads,
                head,
                operands,
            });
            for lanes in [0, 8, 32] {
                if lanes == 0 || operands != Operands::F32 {
                    out.push(VisionKey::Attend {
                        head,
                        operands,
                        lanes,
                    });
                }
            }
        }
        out
    }

    #[test]
    fn sources_are_complete() {
        let mut seen = std::collections::HashSet::new();
        for key in keys() {
            let s = key.glsl().unwrap();
            assert!(!s.contains("WRITE_HALF"), "{}", key.id());
            seen.insert(key.id());
        }
        assert_eq!(seen.len(), 26);
        assert!(VisionKey::Gate { d: 102, extra: 0 }.glsl().is_err());
        let key = VisionKey::Attend {
            head: 128,
            operands: Operands::F32,
            lanes: 32,
        };
        assert!(key.glsl().is_err());
    }

    #[test]
    fn every_kernel_translates() {
        let Some(kernels) = crate::kernels::for_test("every_kernel_translates") else {
            return;
        };
        for key in keys() {
            let s = key.glsl().unwrap();
            if key.cooperative() {
                crate::prefill::coop::translate(&s).unwrap_or_else(|e| panic!("{}: {e}", key.id()));
            } else {
                let mut kernels = crate::kernels::Kernels::new(None);
                kernels
                    .compiler
                    .spirv(&s)
                    .unwrap_or_else(|e| panic!("{}: {e}", key.id()));
            }
        }
        let mut narrow = f16::DENSE_WHX;
        narrow.subgroup = 8;
        for variant in [f16::DENSE_WHX, f16::DENSE_WHX128, narrow] {
            for (cols, stored) in [(2112, 2112), (4096, 2048), (12288, 6144)] {
                let (id, s) = dense(&variant, cols, stored).unwrap();
                crate::prefill::coop::translate(&s).unwrap_or_else(|e| panic!("{id}: {e}"));
            }
        }
        assert!(dense(&f16::DENSE_WHX, 4096, 2000).is_err());
        drop(kernels);
    }
}
