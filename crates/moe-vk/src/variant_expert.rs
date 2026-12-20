//! Variants of the routed-expert block (up-projection with activation and
//! mask, down-projection, weighted sum), their kernels, the replay of their
//! buffer indices and the host tables of a pass.
//!
//! All variants read the expert records of the standard layout (see
//! [`moe_twin::expert`]) and the item and mix tables of
//! [`crate::expert::ExpertBlock`]. Bindings (binding 0 is the control buffer
//! of the standard kernels; the variant kernels ignore it):
//!
//! | kernel | 1 | 2 | 3 | 4 | 5 |
//! |---|---|---|---|---|---|
//! | up | records | inputs `x` | hidden | mask | tables |
//! | down | records | hidden | partial sums | mask | tables |
//! | mix | tables | partial sums | output `y` | `y` | `y` |
//! | fused | records | inputs `x` | hidden | partial sums | tables |

use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::expert_ref::{ExpertShape, ExpertWeights};
use crate::kernelgen::{DECODE_FUNCTIONS, ITEM_WORDS, KernelKey};
use crate::variant::rig::{Dispatch, KernelSrc, Mode, Span, Step, def, head};
use moe_twin::variant::ExpertOrder;
use std::fmt::Write as _;

/// How MXFP4 codes become floats. All three give the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dec {
    /// Sign, exponent and mantissa assembled into float bits per code (the
    /// decoder of the standard kernels).
    Field,
    /// The doubled magnitude from a nibble table in a constant, halved.
    Table,
    /// Eight codes of a word at once through binary16: two codes per
    /// half-float pair, converted and scaled by `2^14` (exact).
    Word,
}

impl Dec {
    fn tag(self) -> &'static str {
        match self {
            Dec::Field => "",
            Dec::Table => "-table",
            Dec::Word => "-word",
        }
    }
    fn define(self) -> u32 {
        match self {
            Dec::Field => 0,
            Dec::Table => 1,
            Dec::Word => 2,
        }
    }
}

/// How the up-projection is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Up {
    /// The standard kernel of [`KernelKey::ExpertUp`] with `group_rows`
    /// matrix rows per workgroup of 64 lanes (64: one lane per row, the
    /// standard plan; smaller: the lanes of a row interleave, a new order).
    Std {
        /// Matrix rows per workgroup.
        group_rows: u32,
    },
    /// One lane per `w1` row in the standard order of summation.
    Lane {
        /// The workgroup first copies its 64 row records into shared memory
        /// with consecutive lanes reading consecutive words.
        staged: bool,
        /// Decoder of the codes.
        dec: Dec,
    },
    /// Not exact: one lane per `w1` row (staged records), inputs rounded to
    /// 8-bit integers per block of 32, integer dot products of four
    /// (`GL_EXT_integer_dot_product`), see `moe_twin::variant` (`up_int8`).
    /// Uses a device feature the measuring device does not enable; the
    /// search runs it only on request.
    Int8,
}

/// How the down-projection is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Down {
    /// The standard kernel of [`KernelKey::ExpertDown`] (32 lanes).
    Std,
    /// One lane per eight output elements, the columns of one slice in
    /// ascending order.
    Cols {
        /// Columns per slice (`hidden`: the standard order).
        slice: u32,
        /// Column words a lane loads before it multiplies (1: as the
        /// standard kernel).
        unroll: u32,
        /// Lanes per workgroup.
        local_size: u32,
        /// The workgroup copies the hidden values of its rows into shared
        /// memory, 256 columns at a time, instead of every lane reading them
        /// from the buffer per column.
        hlds: bool,
        /// Word decoder (see [`Dec::Word`]) instead of the field decoder.
        word: bool,
    },
}

/// A variant of the expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertVariant {
    /// Separate up- and down-projection, then the weighted sum.
    Split {
        /// Up-projection.
        up: Up,
        /// Down-projection.
        down: Down,
    },
    /// Up- and down-projection in one kernel: a workgroup computes 64
    /// hidden units of one item and applies the matching 64 columns of the
    /// down matrix (slices of 64 columns).
    Fused {
        /// Decoder of the codes.
        dec: Dec,
    },
}

/// Columns per slice of the fused kernel.
pub const FUSED_SLICE: u32 = 64;

impl ExpertVariant {
    /// The standard block.
    pub const STD: ExpertVariant = ExpertVariant::Split {
        up: Up::Std { group_rows: 64 },
        down: Down::Std,
    };

    /// The variants of the search, standard first.
    pub fn catalogue() -> Vec<(&'static str, ExpertVariant)> {
        let lane = |staged, table: bool| Up::Lane {
            staged,
            dec: if table { Dec::Table } else { Dec::Field },
        };
        let lane_w = |staged| Up::Lane {
            staged,
            dec: Dec::Word,
        };
        let cols = |slice, unroll, local_size| Down::Cols {
            slice,
            unroll,
            local_size,
            hlds: false,
            word: false,
        };
        let cols_w = |slice, unroll, local_size| Down::Cols {
            slice,
            unroll,
            local_size,
            hlds: false,
            word: true,
        };
        let cols_h = |slice, unroll, local_size| Down::Cols {
            slice,
            unroll,
            local_size,
            hlds: true,
            word: false,
        };
        let h = u32::MAX; // "all columns": resolved against the shape
        vec![
            ("std", ExpertVariant::STD),
            (
                "mirror",
                ExpertVariant::Split {
                    up: lane(false, false),
                    down: cols(h, 1, 32),
                },
            ),
            (
                "up-lds",
                ExpertVariant::Split {
                    up: lane(true, false),
                    down: Down::Std,
                },
            ),
            (
                "up-lds-table",
                ExpertVariant::Split {
                    up: lane(true, true),
                    down: Down::Std,
                },
            ),
            (
                "up-split8",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 8 },
                    down: Down::Std,
                },
            ),
            (
                "down-unroll8",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols(h, 8, 32),
                },
            ),
            (
                "down-hlds",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols_h(h, 1, 32),
                },
            ),
            (
                "down-slice512",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols(512, 1, 96),
                },
            ),
            (
                "down-slice512-hlds",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols_h(512, 1, 96),
                },
            ),
            (
                "down-slice256",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols(256, 1, 96),
                },
            ),
            (
                "down-slice128",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols(128, 1, 96),
                },
            ),
            (
                "down-slice64",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols(64, 1, 96),
                },
            ),
            (
                "lds-table+slice256",
                ExpertVariant::Split {
                    up: lane(true, true),
                    down: cols(256, 4, 96),
                },
            ),
            (
                "lds-table+slice256-hlds",
                ExpertVariant::Split {
                    up: lane(true, true),
                    down: cols_h(256, 1, 96),
                },
            ),
            (
                "lds-table+slice64",
                ExpertVariant::Split {
                    up: lane(true, true),
                    down: cols(64, 1, 96),
                },
            ),
            (
                "up-lds-word",
                ExpertVariant::Split {
                    up: lane_w(true),
                    down: Down::Std,
                },
            ),
            (
                "down-word",
                ExpertVariant::Split {
                    up: Up::Std { group_rows: 64 },
                    down: cols_w(h, 1, 32),
                },
            ),
            (
                "lds-word+slice64-word",
                ExpertVariant::Split {
                    up: lane_w(true),
                    down: cols_w(64, 1, 96),
                },
            ),
            (
                "up-int8dot",
                ExpertVariant::Split {
                    up: Up::Int8,
                    down: Down::Std,
                },
            ),
            ("fused64", ExpertVariant::Fused { dec: Dec::Field }),
            ("fused64-table", ExpertVariant::Fused { dec: Dec::Table }),
            ("fused64-word", ExpertVariant::Fused { dec: Dec::Word }),
        ]
    }

    /// The variant with "all columns" resolved for `shape`.
    pub fn resolve(self, shape: ExpertShape) -> ExpertVariant {
        match self {
            ExpertVariant::Split {
                up,
                down:
                    Down::Cols {
                        slice,
                        unroll,
                        local_size,
                        hlds,
                        word,
                    },
            } => ExpertVariant::Split {
                up,
                down: Down::Cols {
                    slice: slice.min(shape.hidden),
                    unroll,
                    local_size,
                    hlds,
                    word,
                },
            },
            v => v,
        }
    }

    /// Order of summation (the twin of the variant).
    pub fn order(self, shape: ExpertShape) -> ExpertOrder {
        let mut o = ExpertOrder::standard(shape.hidden);
        match self.resolve(shape) {
            ExpertVariant::Split { up, down } => {
                if let Up::Std { group_rows } = up {
                    o.up_lanes = 64 / group_rows.clamp(1, 64);
                }
                o.up_int8 = matches!(up, Up::Int8);
                if let Down::Cols { slice, .. } = down {
                    o.down_slice = slice;
                }
            }
            ExpertVariant::Fused { .. } => o.down_slice = FUSED_SLICE.min(shape.hidden),
        }
        o
    }

    /// Whether the variant has the order of the standard block (a drop-in
    /// replacement, bit for bit).
    pub fn same_bits_as_standard(self, shape: ExpertShape) -> bool {
        self.order(shape) == ExpertOrder::standard(shape.hidden)
    }

    /// Number of slices of the partial sums.
    pub fn slices(self, shape: ExpertShape) -> u32 {
        shape.hidden / self.order(shape).down_slice
    }

    /// Checks that the variant fits the shape.
    pub fn check(self, shape: ExpertShape) -> Result<()> {
        shape.check()?;
        let o = self.order(shape);
        if !shape.hidden.is_multiple_of(o.down_slice) || !o.down_slice.is_multiple_of(32) {
            return Err(Error::Plan(format!(
                "slice of {} columns must divide {} and be a multiple of 32",
                o.down_slice, shape.hidden
            )));
        }
        if let ExpertVariant::Split {
            down: Down::Cols {
                unroll, local_size, ..
            },
            ..
        } = self
            && (!(1..=8).contains(&unroll) || !(8..=256).contains(&local_size))
        {
            return Err(Error::Plan("unroll in 1..=8, local_size in 8..=256".into()));
        }
        Ok(())
    }

    /// Checks that the variant fits the shape and row stage (shared memory).
    pub fn check_stage(self, shape: ExpertShape, stage: u32) -> Result<()> {
        self.check(shape)?;
        if let ExpertVariant::Split {
            down: Down::Cols {
                slice, hlds: true, ..
            },
            ..
        } = self.resolve(shape)
            && stage * hidden_chunk(slice) > 8192
        {
            return Err(Error::Plan(format!(
                "{stage} rows of {} staged hidden values exceed 32 KiB of shared memory",
                hidden_chunk(slice)
            )));
        }
        Ok(())
    }
}

/// Shape defines shared by the variant kernels.
fn shape_defs(s: &mut String, shape: ExpertShape, rows: u32) {
    def(s, "R", rows);
    def(s, "LATENT", shape.latent);
    def(s, "HIDDEN", shape.hidden);
    def(s, "MROWS", shape.hidden);
    def(s, "TOPK", shape.top_k);
    def(s, "NBLK", shape.latent / 32);
    def(s, "CODE_WORDS", shape.latent / 8);
    def(s, "ROW_WORDS", shape.w1_row_words());
    // Odd row stride in shared memory: consecutive lanes hit different banks.
    def(s, "TSTRIDE", shape.w1_row_words() | 1);
    def(s, "W2_CODES", shape.w2_code_offset());
    def(s, "W2_SCALES", shape.w2_scale_offset());
    def(s, "COL_WORDS", shape.w2_col_words());
    def(s, "SBLK_WORDS", shape.w2_scale_block_words());
    def(s, "MASK_WORDS", shape.mask_words());
    def(s, "ITEM_WORDS", ITEM_WORDS);
}

/// The nibble-table decoder: the doubled magnitudes 0, 1, 2, 3, 4, 6, 8, 12
/// sit as nibbles in one constant; the value is that nibble halved (exact)
/// with the sign bit of the code. The same bits as `mxfp4_x4` for all 16
/// codes, including the negative zero of code 8.
pub(crate) const TABLE_DECODER: &str = r#"
float mx_one(uint w, uint o) {
    uint mag2 = bitfieldExtract(0xC8643210u, int(bitfieldExtract(w, int(o), 3) << 2u), 4);
    return uintBitsToFloat(floatBitsToUint(float(mag2) * 0.5) | ((w << (28u - o)) & 0x80000000u));
}
vec4 mxfp4_x4_table(uint w) {
    return vec4(mx_one(w, 0u), mx_one(w, 4u), mx_one(w, 8u), mx_one(w, 12u));
}
"#;

/// The word decoder: codes `i` and `i + 4` of a word side by side in the
/// two halves of a binary16 pair. Sign, exponent and mantissa bits of an
/// E2M1 code placed into a half float give the element times `2^-14`, for
/// the subnormal codes (exponent 0) as well; the product with `2^14` is
/// exact. `DEC8(w, lo, hi)` sets elements 0..3 and 4..7 of the word.
pub(crate) const WORD_DECODER: &str = r#"
void mxfp4_x8_word(uint w, out vec4 lo, out vec4 hi) {
    vec2 p0, p1, p2, p3;
    uint x;
    x = w & 0x000F000Fu;
    p0 = unpackHalf2x16(((x << 12u) & 0x80008000u) | ((x << 9u) & 0x0E000E00u)) * 16384.0;
    x = (w >> 4u) & 0x000F000Fu;
    p1 = unpackHalf2x16(((x << 12u) & 0x80008000u) | ((x << 9u) & 0x0E000E00u)) * 16384.0;
    x = (w >> 8u) & 0x000F000Fu;
    p2 = unpackHalf2x16(((x << 12u) & 0x80008000u) | ((x << 9u) & 0x0E000E00u)) * 16384.0;
    x = (w >> 12u) & 0x000F000Fu;
    p3 = unpackHalf2x16(((x << 12u) & 0x80008000u) | ((x << 9u) & 0x0E000E00u)) * 16384.0;
    lo = vec4(p0.x, p1.x, p2.x, p3.x);
    hi = vec4(p0.y, p1.y, p2.y, p3.y);
}
#if DECODER == 2
#define DEC8(w, lo, hi) mxfp4_x8_word(w, lo, hi)
#elif DECODER == 1
#define DEC8(w, lo, hi) { lo = mxfp4_x4_table(w); hi = mxfp4_x4_table((w) >> 16u); }
#else
#define DEC8(w, lo, hi) { lo = mxfp4_x4(w); hi = mxfp4_x4((w) >> 16u); }
#endif
"#;

fn act_defs(s: &mut String) {
    let clamp = moe_twin::expert::EXPERT_CLAMP;
    let _ = writeln!(
        s,
        "#define M_CLAMP uintBitsToFloat(0x{:08x}u)",
        clamp.to_bits()
    );
    let _ = writeln!(
        s,
        "#define M_INV_CLAMP uintBitsToFloat(0x{:08x}u)",
        (1.0 / clamp).to_bits()
    );
    s.push_str(&crate::mathfn::glsl());
}

/// The up-projection loop of one lane over its row (`WROW(i)` is word `i`
/// of the row record), in the order of the standard kernel. Leaves `acc[R]`.
const UP_ROW_LOOP: &str = r#"
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + T.t[tb + 4u + n] * pc.p[5]) >> 2u;
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    if (live) {
        for (uint k = 0u; k < NBLK; k++) {
            float sc = e8m0((WROW(CODE_WORDS + (k >> 2u)) >> ((k & 3u) * 8u)) & 255u);
            PREC vec4 t[R];
            for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
            for (uint jw = 0u; jw < 4u; jw++) {
                vec4 vv[2];
                DEC8(WROW(k * 4u + jw), vv[0], vv[1]);
                for (uint hh = 0u; hh < 2u; hh++) {
                    uint j = 2u * jw + hh;
                    for (uint n = 0u; n < R; n++) {
                        PREC vec4 prod = vv[hh] * X.x[xb[n] + k * 8u + j];
                        t[n] += prod;
                    }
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
"#;

/// Stages the 64 row records of the workgroup (`nrows` of them) into
/// `tile`, consecutive lanes reading consecutive words.
const STAGE_TILE: &str = r#"
    uint src = wbase + r0 * ROW_WORDS;
    for (uint i = lane; i < nrows * ROW_WORDS; i += LS) {
        uint rr = i / ROW_WORDS;
        tile[rr * TSTRIDE + (i - rr * ROW_WORDS)] = LOADW(src + i);
    }
    barrier();
"#;

/// Up-projection with activation and mask, one lane per `w1` row.
///
/// p1 table base, p4 x base, p5 x row stride, p6 hidden base, p7 mask base,
/// p8 hidden buffer limit, p9 mask buffer limit (words). Grid
/// `(ceil(hidden / 64), items)`.
pub fn up_lane_glsl(
    shape: ExpertShape,
    rows: u32,
    staged: bool,
    dec: Dec,
    mode: Mode,
) -> KernelSrc {
    let id = format!(
        "variant/expert-up-lane/{}/r{rows}/{}{}/{}",
        shape.name(),
        if staged { "staged" } else { "direct" },
        dec.tag(),
        mode.name()
    );
    let mut s = head(&id, 64, mode, &[]);
    shape_defs(&mut s, shape, rows);
    def(&mut s, "STAGED", u32::from(staged));
    def(&mut s, "DECODER", dec.define());
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(TABLE_DECODER);
    s.push_str(WORD_DECODER);
    act_defs(&mut s);
    s.push_str(
        r#"
#if STAGED == 1
shared uint tile[LS * TSTRIDE];
#define WROW(i) tile[lane * TSTRIDE + (i)]
#else
#define WROW(i) LOADW(cb + (i))
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint r0 = gl_WorkGroupID.x * LS;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint nrows = min(LS, MROWS - r0);
    uint row = r0 + lane;
    bool live = lane < nrows;
    uint cb = wbase + row * ROW_WORDS;
#if STAGED == 1
"#,
    );
    s.push_str(STAGE_TILE);
    s.push_str(
        r#"
#endif
#if MODE == 2
    uint sink = 0u;
    if (live) {
        for (uint i = 0u; i < ROW_WORDS; i++) sink ^= WROW(i);
    }
    if (live && sink == SINK_MARK && pc.p[6] < pc.p[8]) H.h[pc.p[6]] = 0.0;
    return;
#endif
"#,
    );
    s.push_str(UP_ROW_LOOP);
    s.push_str(
        r#"
    if (!live) return;
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float h = det_act(acc[n]);
        if (n < m) {
            uint at = pc.p[6] + (slot + n) * MROWS + row;
            if (at < pc.p[8]) H.h[at] = h;
            nz = nz || (h != 0.0);
        }
    }
    uint mw = pc.p[7] + item * MASK_WORDS + (row >> 5u);
    if (nz && mw < pc.p[9]) atomicOr(M.m[mw], 1u << (row & 31u));
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Up-projection with 8-bit integer inputs (not exact; see [`Up::Int8`]).
/// Bindings and push constants as [`up_lane_glsl`].
pub fn up_int8_glsl(shape: ExpertShape, rows: u32, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant/expert-up-int8dot/{}/r{rows}/{}",
        shape.name(),
        mode.name()
    );
    let mut s = head(&id, 64, mode, &["GL_EXT_integer_dot_product"]);
    shape_defs(&mut s, shape, rows);
    let _ = writeln!(
        s,
        "#define M_INV127 uintBitsToFloat(0x{:08x}u)",
        moe_twin::variant::INV127.to_bits()
    );
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    act_defs(&mut s);
    s.push_str(
        r#"
shared uint tile[LS * TSTRIDE];
shared int qx[R * NBLK * 8];
shared float sxs[R * NBLK];
#define WROW(i) tile[lane * TSTRIDE + (i)]

// Four codes of a word (starting at nibble o) as packed signed bytes of
// their doubled magnitudes.
int pack_doubled(uint w, uint o) {
    uint r = 0u;
    for (uint e = 0u; e < 4u; e++) {
        uint c = bitfieldExtract(w, int(o + 4u * e), 4);
        int v = int(bitfieldExtract(0xC8643210u, int((c & 7u) << 2u), 4));
        if ((c & 8u) != 0u) v = -v;
        r |= (uint(v) & 255u) << (8u * e);
    }
    return int(r);
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint r0 = gl_WorkGroupID.x * LS;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint nrows = min(LS, MROWS - r0);
    uint row = r0 + lane;
    bool live = lane < nrows;
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + T.t[tb + 4u + n] * pc.p[5]) >> 2u;
    // Inputs to 8 bits, one scale per block of 32 (every workgroup does it
    // for its own use).
    for (uint i = lane; i < R * NBLK; i += LS) {
        uint n = i / NBLK;
        uint k = i - n * NBLK;
        float mx = 0.0;
        for (uint j = 0u; j < 8u; j++) {
            vec4 v = abs(X.x[xb[n] + k * 8u + j]);
            mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
        }
        PREC float sc = (mx >= 1e-30) ? mx * M_INV127 : 1.0;
        float inv = det_recip(sc);
        for (uint j = 0u; j < 8u; j++) {
            vec4 v = X.x[xb[n] + k * 8u + j];
            PREC vec4 y = v * inv;
            ivec4 q = ivec4(clamp(roundEven(y), vec4(-127.0), vec4(127.0)));
            qx[(n * NBLK + k) * 8u + j] = int((uint(q.x) & 255u) | ((uint(q.y) & 255u) << 8u)
                | ((uint(q.z) & 255u) << 16u) | ((uint(q.w) & 255u) << 24u));
        }
        sxs[n * NBLK + k] = sc;
    }
"#,
    );
    s.push_str(STAGE_TILE);
    s.push_str(
        r#"
#if MODE == 2
    uint sink = 0u;
    if (live) {
        for (uint i = 0u; i < ROW_WORDS; i++) sink ^= WROW(i);
    }
    if (live && sink == SINK_MARK && pc.p[6] < pc.p[8]) H.h[pc.p[6]] = 0.0;
    return;
#endif
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    if (live) {
        for (uint k = 0u; k < NBLK; k++) {
            float sc = e8m0((WROW(CODE_WORDS + (k >> 2u)) >> ((k & 3u) * 8u)) & 255u);
            PREC float sch = sc * 0.5;
            int wl[4];
            int wh[4];
            for (uint jw = 0u; jw < 4u; jw++) {
                uint w = WROW(k * 4u + jw);
                wl[jw] = pack_doubled(w, 0u);
                wh[jw] = pack_doubled(w, 16u);
            }
            for (uint n = 0u; n < R; n++) {
                int d = 0;
                for (uint jw = 0u; jw < 4u; jw++) {
                    uint qb = (n * NBLK + k) * 8u + 2u * jw;
                    d += dotPacked4x8EXT(wl[jw], qx[qb]);
                    d += dotPacked4x8EXT(wh[jw], qx[qb + 1u]);
                }
                PREC float f = sch * sxs[n * NBLK + k];
                PREC float term = f * float(d);
                acc[n] += term;
            }
        }
    }
    if (!live) return;
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float h = det_act(acc[n]);
        if (n < m) {
            uint at = pc.p[6] + (slot + n) * MROWS + row;
            if (at < pc.p[8]) H.h[at] = h;
            nz = nz || (h != 0.0);
        }
    }
    uint mw = pc.p[7] + item * MASK_WORDS + (row >> 5u);
    if (nz && mw < pc.p[9]) atomicOr(M.m[mw], 1u << (row & 31u));
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Columns of hidden values a workgroup stages at a time (`hlds`).
pub fn hidden_chunk(slice: u32) -> u32 {
    if slice.is_multiple_of(256) {
        256
    } else {
        slice
    }
}

/// Down-projection over the columns of one slice.
///
/// p1 table base, p2 hidden base, p3 partial-sum base, p4 mask base, p5
/// partial-sum buffer limit (words). Grid `(ceil(COL_WORDS / LS), items,
/// slices)`. Partial sums of row `n` of an item, slice `s`: words
/// `p3 + ((slot + n) * S + s) * latent ..` (with one slice: the `z` layout
/// of the standard kernel). With `hlds` the workgroup stages the hidden
/// values of its rows in chunks of [`hidden_chunk`] columns in shared
/// memory; the order of summation does not change.
#[allow(clippy::too_many_arguments)]
pub fn down_cols_glsl(
    shape: ExpertShape,
    rows: u32,
    slice: u32,
    unroll: u32,
    local_size: u32,
    hlds: bool,
    word: bool,
    skip: bool,
    mode: Mode,
) -> KernelSrc {
    let id = format!(
        "variant/expert-down-cols/{}/r{rows}/s{slice}-u{unroll}-ls{local_size}{}{}/{}/{}",
        shape.name(),
        if hlds { "-hlds" } else { "" },
        if word { "-word" } else { "" },
        if skip { "skip" } else { "dense" },
        mode.name()
    );
    let mut s = head(&id, local_size, mode, &[]);
    shape_defs(&mut s, shape, rows);
    def(&mut s, "SLICE", slice);
    def(&mut s, "S", shape.hidden / slice);
    def(&mut s, "U", unroll);
    def(&mut s, "SKIP", u32::from(skip));
    def(&mut s, "HLDS", u32::from(hlds));
    def(&mut s, "HCH", hidden_chunk(slice));
    def(&mut s, "DECODER", if word { 2 } else { 0 });
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float h[]; } H;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } P;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(TABLE_DECODER);
    s.push_str(WORD_DECODER);
    s.push_str(
        r#"
#if HLDS == 1
shared float hs[R * HCH];
#define HVAL(n, c) hs[(n) * HCH + (c) - c0]
#else
#define HVAL(n, c) H.h[hb[n] + (c)]
#endif

void main() {
    uint jg = gl_GlobalInvocationID.x;
    // Lanes past the last output word work on the last word and store
    // nothing (no early return: the workgroup meets at barriers).
    bool lane_on = jg < COL_WORDS;
    uint j = min(jg, COL_WORDS - 1u);
    uint item = gl_WorkGroupID.y;
    uint sl = gl_WorkGroupID.z;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint base = T.t[tb];
    uint m = max(T.t[tb + 1u], 1u);
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint hb[R];
    for (uint n = 0u; n < R; n++) hb[n] = pc.p[2] + (slot + min(n, m - 1u)) * HIDDEN;
    PREC vec4 lo[R];
    PREC vec4 hi[R];
    for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
    uint sink = 0u;
    for (uint c0 = sl * SLICE; c0 < (sl + 1u) * SLICE; c0 += HCH) {
#if HLDS == 1
        barrier();
        for (uint i = gl_LocalInvocationID.x; i < R * HCH; i += LS) {
            uint n = i / HCH;
            hs[i] = H.h[hb[n] + c0 + (i - n * HCH)];
        }
        barrier();
#endif
        for (uint cblk = c0 / 32u; cblk < (c0 + HCH) / 32u; cblk++) {
#if SKIP == 1
            uint bits = M.m[pc.p[4] + item * MASK_WORDS + cblk];
            if (bits == 0u) continue;
#else
            uint bits = 0xFFFFFFFFu;
#endif
            uint sw = base + W2_SCALES + cblk * SBLK_WORDS + 2u * j;
            uint s0 = LOADW(sw);
            uint s1 = LOADW(sw + 1u);
            sink ^= s0 ^ s1;
            vec4 sclo = e8m0_x4(s0);
            vec4 schi = e8m0_x4(s1);
            while (bits != 0u) {
                uint cs[U];
                uint ws[U];
                for (uint u = 0u; u < U; u++) {
                    cs[u] = 0xFFFFFFFFu;
                    ws[u] = 0u;
                    if (bits != 0u) {
                        uint c = cblk * 32u + uint(findLSB(bits));
                        bits &= bits - 1u;
                        cs[u] = c;
                        ws[u] = LOADW(base + W2_CODES + c * COL_WORDS + j);
                    }
                }
                for (uint u = 0u; u < U; u++) {
                    if (cs[u] != 0xFFFFFFFFu) {
#if MODE == 2
                        sink ^= ws[u];
#else
                        uint w = ws[u];
                        vec4 dlo;
                        vec4 dhi;
                        DEC8(w, dlo, dhi);
                        PREC vec4 vlo = dlo * sclo;
                        PREC vec4 vhi = dhi * schi;
                        for (uint n = 0u; n < R; n++) {
                            // The scalar is widened before it multiplies a vector.
                            vec4 h = vec4(HVAL(n, cs[u]));
                            PREC vec4 plo = h * vlo;
                            PREC vec4 phi = h * vhi;
                            lo[n] += plo;
                            hi[n] += phi;
                        }
#endif
                    }
                }
            }
        }
    }
#if MODE == 2
    if (sink != SINK_MARK) return;
#endif
    if (!lane_on) return;
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint zb = pc.p[3] + ((slot + n) * S + sl) * LATENT + 8u * j;
            if (zb + 8u <= pc.p[5]) {
                P.z[zb] = lo[n].x; P.z[zb + 1u] = lo[n].y; P.z[zb + 2u] = lo[n].z; P.z[zb + 3u] = lo[n].w;
                P.z[zb + 4u] = hi[n].x; P.z[zb + 5u] = hi[n].y; P.z[zb + 6u] = hi[n].z; P.z[zb + 7u] = hi[n].w;
            }
        }
    }
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Weighted sum per row over the slice sums of the chosen experts.
///
/// p1 mix table base, p2 partial-sum base, p3 y base, p4 y buffer limit.
/// Grid `(ceil(latent / 64), live rows)`.
pub fn mix_slices_glsl(shape: ExpertShape, slices: u32, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant/expert-mix-slices/{}/s{slices}/{}",
        shape.name(),
        mode.name()
    );
    let mut s = head(&id, 64, mode, &[]);
    shape_defs(&mut s, shape, 1);
    def(&mut s, "S", slices);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint t[]; } T;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float z[]; } P;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y[]; } Y;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= LATENT) return;
#if MODE == 1
    return;
#endif
    uint row = gl_WorkGroupID.y;
    uint mb = pc.p[1] + row * (2u + 2u * TOPK);
    uint count = min(T.t[mb], TOPK);
    PREC float acc = 0.0;
    for (uint k = 0u; k < count; k++) {
        uint sk = T.t[mb + 2u + 2u * k];
        PREC float z = 0.0;
        for (uint s = 0u; s < S; s++) z += P.z[pc.p[2] + (sk * S + s) * LATENT + i];
        PREC float term = uintBitsToFloat(T.t[mb + 3u + 2u * k]) * z;
        acc += term;
    }
    uint at = pc.p[3] + row * LATENT + i;
    if (at < pc.p[4]) Y.y[at] = acc;
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Up- and down-projection in one kernel: workgroup `(s, item)` computes the
/// hidden units `64 s .. 64 s + 63` (one lane per `w1` row, staged records,
/// standard order), keeps them and their non-zero mask in shared memory and
/// applies the matching columns of the down matrix in ascending order.
///
/// p1 table base, p3 partial-sum base, p4 x base, p5 x row stride, p6 hidden
/// base, p8 hidden buffer limit, p10 partial-sum buffer limit. Grid
/// `(hidden / 64, items)`.
pub fn fused_glsl(shape: ExpertShape, rows: u32, dec: Dec, skip: bool, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant/expert-fused64/{}/r{rows}/{}{}/{}",
        shape.name(),
        if skip { "skip" } else { "dense" },
        dec.tag(),
        mode.name()
    );
    let mut s = head(&id, 64, mode, &[]);
    shape_defs(&mut s, shape, rows);
    def(&mut s, "DECODER", dec.define());
    def(&mut s, "S", shape.hidden / FUSED_SLICE);
    def(&mut s, "SKIP", u32::from(skip));
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { float z[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(TABLE_DECODER);
    s.push_str(WORD_DECODER);
    act_defs(&mut s);
    s.push_str(
        r#"
shared uint tile[LS * TSTRIDE];
shared float hs[R * LS];
shared uint smask[2];
#define WROW(i) tile[lane * TSTRIDE + (i)]

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint sl = gl_WorkGroupID.x;
    uint r0 = sl * LS;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = max(T.t[tb + 1u], 1u);
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    if (lane < 2u) smask[lane] = 0u;
    uint nrows = min(LS, MROWS - r0);
    uint row = r0 + lane;
    bool live = lane < nrows;
"#,
    );
    s.push_str(STAGE_TILE);
    s.push_str(
        r#"
    uint sink = 0u;
#if MODE == 2
    if (live) {
        for (uint i = 0u; i < ROW_WORDS; i++) sink ^= WROW(i);
    }
    for (uint n = 0u; n < R; n++) hs[n * LS + lane] = 0.0;
    if (lane < 2u) smask[lane] = 0xFFFFFFFFu;
#else
"#,
    );
    s.push_str(UP_ROW_LOOP);
    s.push_str(
        r#"
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float h = live ? det_act(acc[n]) : 0.0;
        hs[n * LS + lane] = (n < m) ? h : 0.0;
        if (live && n < m) {
            uint at = pc.p[6] + (slot + n) * MROWS + row;
            if (at < pc.p[8]) H.h[at] = h;
            nz = nz || (h != 0.0);
        }
    }
#if SKIP == 1
    if (nz) atomicOr(smask[lane >> 5u], 1u << (lane & 31u));
#else
    if (live && (lane & 31u) == 0u) smask[lane >> 5u] = 0xFFFFFFFFu;
#endif
#endif
    barrier();
    uint hb = 0u;
    for (uint j = lane; j < COL_WORDS; j += LS) {
        PREC vec4 lo[R];
        PREC vec4 hi[R];
        for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
        for (uint b = 0u; b < 2u; b++) {
            if (r0 + 32u * b >= MROWS) break;
            uint bits = smask[b];
            if (bits == 0u) continue;
            uint cblk = (r0 >> 5u) + b;
            uint sw = wbase + W2_SCALES + cblk * SBLK_WORDS + 2u * j;
            uint s0 = LOADW(sw);
            uint s1 = LOADW(sw + 1u);
            sink ^= s0 ^ s1;
            vec4 sclo = e8m0_x4(s0);
            vec4 schi = e8m0_x4(s1);
            while (bits != 0u) {
                uint cl = 32u * b + uint(findLSB(bits));
                bits &= bits - 1u;
                uint w = LOADW(wbase + W2_CODES + (r0 + cl) * COL_WORDS + j);
#if MODE == 2
                sink ^= w;
#else
                vec4 dlo;
                vec4 dhi;
                DEC8(w, dlo, dhi);
                PREC vec4 vlo = dlo * sclo;
                PREC vec4 vhi = dhi * schi;
                for (uint n = 0u; n < R; n++) {
                    vec4 h = vec4(hs[n * LS + cl]);
                    PREC vec4 plo = h * vlo;
                    PREC vec4 phi = h * vhi;
                    lo[n] += plo;
                    hi[n] += phi;
                }
#endif
            }
        }
#if MODE == 2
        if (sink != SINK_MARK) continue;
#endif
        for (uint n = 0u; n < R; n++) {
            if (n < m) {
                uint zb = pc.p[3] + ((slot + n) * S + sl) * LATENT + 8u * j;
                if (zb + 8u <= pc.p[10]) {
                    P.z[zb] = lo[n].x; P.z[zb + 1u] = lo[n].y; P.z[zb + 2u] = lo[n].z; P.z[zb + 3u] = lo[n].w;
                    P.z[zb + 4u] = hi[n].x; P.z[zb + 5u] = hi[n].y; P.z[zb + 6u] = hi[n].z; P.z[zb + 7u] = hi[n].w;
                }
            }
        }
    }
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// One item of a pass: an expert and the rows that chose it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// Expert index in the pool.
    pub expert: u32,
    /// Word offset of its record in the pool buffer.
    pub record: u64,
    /// Rows, ascending.
    pub rows: Vec<u32>,
    /// First slot of its rows in the hidden and partial-sum buffers.
    pub slot: u32,
}

/// Item and mix table of one pass, as uploaded.
#[derive(Debug, Clone, PartialEq)]
pub struct Tables {
    /// Items in ascending expert order.
    pub items: Vec<Item>,
    /// Live rows.
    pub live: u32,
    /// Row stage of the kernels.
    pub stage: u32,
    /// Per row the chosen experts and weights (in the order of the sum).
    pub sel: Vec<u32>,
    /// Router weights.
    pub weights: Vec<f32>,
    /// The table words (items at 0, mix table at [`Tables::mix_offset`]).
    pub words: Vec<u32>,
}

impl Tables {
    /// Word offset of the mix table inside a table set.
    pub fn mix_offset(shape: ExpertShape, stage: u32) -> u32 {
        stage * shape.top_k * ITEM_WORDS
    }

    /// Words of one table set (a multiple of 16).
    pub fn set_words(shape: ExpertShape, stage: u32) -> u32 {
        (Self::mix_offset(shape, stage) + stage * (2 + 2 * shape.top_k)).next_multiple_of(16)
    }

    /// Builds the tables as [`crate::expert::ExpertBlock::run`] does.
    pub fn build(
        shape: ExpertShape,
        stage: u32,
        pool: u32,
        sel: &[u32],
        weights: &[f32],
        live: u32,
    ) -> Result<Tables> {
        let k = shape.top_k as usize;
        if live == 0 || live > stage || sel.len() != live as usize * k || weights.len() != sel.len()
        {
            return Err(Error::Range(
                "tables: selection does not match the rows".into(),
            ));
        }
        let mut map: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
        for (i, e) in sel.iter().enumerate() {
            if *e >= pool {
                return Err(Error::Range(format!("tables: no expert {e} in the pool")));
            }
            let rows = map.entry(*e).or_default();
            let n = (i / k) as u32;
            if rows.last() == Some(&n) {
                return Err(Error::Range(format!("tables: row {n} selects {e} twice")));
            }
            rows.push(n);
        }
        let mut words = vec![0u32; Self::set_words(shape, stage) as usize];
        let mut items = Vec::new();
        let mut slot = 0u32;
        let mut slot_of = std::collections::HashMap::new();
        for (i, (e, rows)) in map.iter().enumerate() {
            let at = i * ITEM_WORDS as usize;
            let record = u64::from(*e) * u64::from(shape.record_words());
            words[at] = u32::try_from(record)
                .map_err(|_| Error::Range("tables: record offset beyond 2^32 words".into()))?;
            words[at + 1] = rows.len() as u32;
            words[at + 2] = slot;
            for n in 0..stage as usize {
                words[at + 4 + n] = rows[n.min(rows.len() - 1)];
            }
            for (j, n) in rows.iter().enumerate() {
                slot_of.insert((*n, *e), slot + j as u32);
            }
            items.push(Item {
                expert: *e,
                record,
                rows: rows.clone(),
                slot,
            });
            slot += rows.len() as u32;
        }
        let mo = Self::mix_offset(shape, stage) as usize;
        for n in 0..live as usize {
            let at = mo + n * (2 + 2 * k);
            words[at] = k as u32;
            for i in 0..k {
                words[at + 2 + 2 * i] = slot_of[&(n as u32, sel[n * k + i])];
                words[at + 3 + 2 * i] = weights[n * k + i].to_bits();
            }
        }
        Ok(Tables {
            items,
            live,
            stage,
            sel: sel.to_vec(),
            weights: weights.to_vec(),
            words,
        })
    }

    /// Slots in use (sum of the rows of all items).
    pub fn slots(&self) -> u32 {
        self.items.iter().map(|i| i.rows.len() as u32).sum()
    }
}

/// Buffers of an expert rig. The table buffer holds several table sets, one
/// per pass of a submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertBuffers {
    /// Control slot of the standard kernels (8 words: first unit 0, live rows).
    pub ctl: BufferId,
    /// Expert records.
    pub pool: BufferId,
    /// Inputs, `stage * latent` words from word 0.
    pub x: BufferId,
    /// Hidden values, `stage * top_k * hidden` words.
    pub hidden: BufferId,
    /// Partial sums, `stage * top_k * (hidden / 32) * latent` words (room
    /// for slices down to 32 columns).
    pub part: BufferId,
    /// Masks (`stage * top_k * mask_words`) and the statistics words of the
    /// standard down-projection after them.
    pub mask: BufferId,
    /// Table sets.
    pub tables: BufferId,
    /// Outputs, `stage * latent` words.
    pub y: BufferId,
}

impl ExpertBuffers {
    /// Words of each work buffer for a shape and row stage.
    pub fn sizes(shape: ExpertShape, stage: u32) -> [(&'static str, u64); 5] {
        let slots = u64::from(stage * shape.top_k);
        [
            ("x", u64::from(stage * shape.latent)),
            ("hidden", slots * u64::from(shape.hidden)),
            (
                "part",
                slots * u64::from(shape.hidden / 32) * u64::from(shape.latent),
            ),
            ("mask", slots * u64::from(shape.mask_words()) + slots * 2),
            ("y", u64::from(stage * shape.latent)),
        ]
    }
}

/// Kernels of a variant (in dispatch order of [`ExpertVariant::steps`]).
pub fn kernels(
    v: ExpertVariant,
    shape: ExpertShape,
    stage: u32,
    skip: bool,
    mode: Mode,
) -> Result<Vec<KernelSrc>> {
    v.check_stage(shape, stage)?;
    let v = v.resolve(shape);
    let std_src = |key: KernelKey| -> Result<KernelSrc> {
        Ok(KernelSrc {
            id: key.id(),
            glsl: key.glsl()?,
        })
    };
    // The standard kernels exist only as the real kernel; their probes are
    // measured with the "mirror" variant.
    if mode != Mode::Full
        && matches!(
            v,
            ExpertVariant::Split {
                up: Up::Std { .. },
                ..
            } | ExpertVariant::Split {
                down: Down::Std,
                ..
            }
        )
    {
        return Err(Error::Plan(
            "the standard kernels have no probe modes; use the mirror variant".into(),
        ));
    }
    let slices = v.slices(shape);
    match v {
        ExpertVariant::Split { up, down } => {
            let up_src = match up {
                Up::Std { group_rows } => std_src(KernelKey::ExpertUp {
                    shape,
                    rows: stage,
                    local_size: 64,
                    group_rows,
                    stagger: 0,
                    ahead: 1,
                    strict: true,
                })?,
                Up::Lane { staged, dec } => up_lane_glsl(shape, stage, staged, dec, mode),
                Up::Int8 => up_int8_glsl(shape, stage, mode),
            };
            let down_src = match down {
                Down::Std => std_src(KernelKey::ExpertDown {
                    shape,
                    rows: stage,
                    local_size: 32,
                    skip_zero: skip,
                    strict: true,
                })?,
                Down::Cols {
                    slice,
                    unroll,
                    local_size,
                    hlds,
                    word,
                } => down_cols_glsl(
                    shape, stage, slice, unroll, local_size, hlds, word, skip, mode,
                ),
            };
            let mix_src = if slices == 1 && mode == Mode::Full {
                std_src(KernelKey::ExpertMix {
                    shape,
                    local_size: 64,
                    strict: true,
                })?
            } else {
                mix_slices_glsl(shape, slices, mode)
            };
            Ok(vec![up_src, down_src, mix_src])
        }
        ExpertVariant::Fused { dec } => Ok(vec![
            fused_glsl(shape, stage, dec, skip, mode),
            mix_slices_glsl(shape, slices, mode),
        ]),
    }
}

/// Push constants with the given words set.
fn pcw(pairs: &[(usize, u32)]) -> [u32; PC_WORDS] {
    let mut pc = [0u32; PC_WORDS];
    for (i, v) in pairs {
        pc[*i] = *v;
    }
    pc
}

fn words_of(gpu: &Gpu, b: BufferId) -> Result<u32> {
    let w = gpu.buffer_bytes(b)? / 4;
    u32::try_from(w).map_err(|_| Error::Range("work buffer beyond 2^32 words".into()))
}

/// Sizes in words of the work buffers the kernels guard their stores with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkLimits {
    /// Hidden values.
    pub hidden: u32,
    /// Masks and statistics.
    pub mask: u32,
    /// Partial sums.
    pub part: u32,
    /// Outputs.
    pub y: u32,
}

impl WorkLimits {
    /// The sizes of the buffers of `b` on `gpu`.
    pub fn of(gpu: &Gpu, b: &ExpertBuffers) -> Result<WorkLimits> {
        Ok(WorkLimits {
            hidden: words_of(gpu, b.hidden)?,
            mask: words_of(gpu, b.mask)?,
            part: words_of(gpu, b.part)?,
            y: words_of(gpu, b.y)?,
        })
    }
}

impl ExpertVariant {
    /// Steps of one pass with the table set at word `tbase`. Kernel indices
    /// refer to the list of [`kernels`].
    pub fn steps(
        self,
        limits: WorkLimits,
        shape: ExpertShape,
        b: &ExpertBuffers,
        t: &Tables,
        tbase: u32,
    ) -> Result<Vec<Step>> {
        let v = self.resolve(shape);
        let items = t.items.len() as u32;
        let slots_cap = t.stage * shape.top_k;
        let mask_words = slots_cap * shape.mask_words();
        let mo = tbase + Tables::mix_offset(shape, t.stage);
        let slices = v.slices(shape);
        let WorkLimits {
            hidden: lim_h,
            mask: lim_m,
            part: lim_p,
            y: lim_y,
        } = limits;
        let mut steps = Vec::new();
        // The standard mix kernel and the slice-sum kernel share their bindings
        // and push constants.
        let mix = |kernel: usize| -> Step {
            Step::Dispatch(Dispatch {
                kernel,
                buffers: [b.ctl, b.tables, b.part, b.y, b.y, b.y],
                pc: pcw(&[(1, mo), (2, 0), (3, 0), (4, lim_y)]),
                grid: [shape.latent.div_ceil(64), t.live, 1],
            })
        };
        match v {
            ExpertVariant::Split { up, down } => {
                steps.push(Step::Fill {
                    buffer: b.mask,
                    word: 0,
                    words: u64::from(mask_words),
                    value: 0,
                });
                steps.push(Step::Barrier);
                let up_grid = match up {
                    Up::Std { group_rows } => shape.hidden.div_ceil(group_rows),
                    Up::Lane { .. } | Up::Int8 => shape.hidden.div_ceil(64),
                };
                steps.push(Step::Dispatch(Dispatch {
                    kernel: 0,
                    buffers: [b.ctl, b.pool, b.x, b.hidden, b.mask, b.tables],
                    pc: pcw(&[
                        (1, tbase),
                        (4, 0),
                        (5, shape.latent),
                        (6, 0),
                        (7, 0),
                        (8, lim_h),
                        (9, lim_m),
                    ]),
                    grid: [up_grid, items, 1],
                }));
                steps.push(Step::Barrier);
                let (grid, pc) = match down {
                    Down::Std => (
                        [(shape.latent / 8).div_ceil(32), items, 1],
                        pcw(&[(1, tbase), (2, 0), (3, 0), (4, 0), (5, mask_words)]),
                    ),
                    Down::Cols { local_size, .. } => (
                        [shape.w2_col_words().div_ceil(local_size), items, slices],
                        pcw(&[(1, tbase), (2, 0), (3, 0), (4, 0), (5, lim_p)]),
                    ),
                };
                steps.push(Step::Dispatch(Dispatch {
                    kernel: 1,
                    buffers: [b.ctl, b.pool, b.hidden, b.part, b.mask, b.tables],
                    pc,
                    grid,
                }));
                steps.push(Step::Barrier);
                steps.push(mix(2));
            }
            ExpertVariant::Fused { .. } => {
                steps.push(Step::Dispatch(Dispatch {
                    kernel: 0,
                    buffers: [b.ctl, b.pool, b.x, b.hidden, b.part, b.tables],
                    pc: pcw(&[
                        (1, tbase),
                        (3, 0),
                        (4, 0),
                        (5, shape.latent),
                        (6, 0),
                        (8, lim_h),
                        (10, lim_p),
                    ]),
                    grid: [shape.hidden / FUSED_SLICE, items, 1],
                }));
                steps.push(Step::Barrier);
                steps.push(mix(1));
            }
        }
        Ok(steps)
    }

    /// Replays the buffer indices of dispatch `d` (one of [`Self::steps`]) on the
    /// host: for every binding the word ranges the kernel reads or writes,
    /// computed from the same formulas as the kernel and the uploaded
    /// tables.
    pub fn spans(self, shape: ExpertShape, d: &Dispatch, t: &Tables, ctl_words: u64) -> Vec<Span> {
        let v = self.resolve(shape);
        let r = u64::from(t.stage);
        let (l, h) = (u64::from(shape.latent), u64::from(shape.hidden));
        let tbase = u64::from(d.pc[1]);
        let item_words = u64::from(ITEM_WORDS);
        let mut out = vec![Span::read(0, 0, ctl_words)];
        let slices = u64::from(v.slices(shape));
        let is_mix = match v {
            ExpertVariant::Split { .. } => d.kernel == 2,
            ExpertVariant::Fused { .. } => d.kernel == 1,
        };
        if is_mix {
            let mb0 = u64::from(d.pc[1]);
            let rec = 2 + 2 * u64::from(shape.top_k);
            for row in 0..u64::from(d.grid[1]) {
                let mb = mb0 + row * rec;
                out.push(Span::read(1, mb, mb + rec));
                let local = Tables::mix_offset(shape, t.stage) as usize + (row * rec) as usize;
                let count = t.words.get(local).copied().unwrap_or(0).min(shape.top_k);
                for k in 0..count as usize {
                    let sk = u64::from(t.words[local + 2 + 2 * k]);
                    let z0 = u64::from(d.pc[2]) + sk * slices * l;
                    out.push(Span::read(2, z0, z0 + slices * l));
                }
                let y0 = u64::from(d.pc[3]) + row * l;
                out.push(Span::write(3, y0, y0 + l));
            }
            return out;
        }
        for (i, it) in t.items.iter().enumerate().take(d.grid[1] as usize) {
            let tb = tbase + i as u64 * item_words;
            out.push(Span::read(5, tb, tb + 4 + r));
            let m = it.rows.len() as u64;
            let slot = u64::from(it.slot);
            let rec = it.record;
            let x_rows = |out: &mut Vec<Span>| {
                for n in 0..r {
                    let row = u64::from(it.rows[(n as usize).min(it.rows.len() - 1)]);
                    let x0 = u64::from(d.pc[4]) + row * u64::from(d.pc[5]);
                    out.push(Span::read(2, x0, x0 + l));
                }
            };
            let up_part = matches!(v, ExpertVariant::Fused { .. }) || d.kernel == 0;
            if up_part {
                let w1 = rec + h * u64::from(shape.w1_row_words());
                out.push(Span::read(1, rec, w1));
                x_rows(&mut out);
                for n in 0..m {
                    let h0 = u64::from(d.pc[6]) + (slot + n) * h;
                    out.push(Span::write(3, h0, h0 + h));
                }
            }
            match v {
                ExpertVariant::Fused { .. } => {
                    out.push(Span::read(
                        1,
                        rec + u64::from(shape.w2_code_offset()),
                        rec + u64::from(shape.record_words()),
                    ));
                    for n in 0..m {
                        let p0 = u64::from(d.pc[3]) + (slot + n) * slices * l;
                        out.push(Span::write(4, p0, p0 + slices * l));
                    }
                }
                ExpertVariant::Split { down, .. } => {
                    if d.kernel == 0 {
                        let m0 = u64::from(d.pc[7]) + i as u64 * u64::from(shape.mask_words());
                        out.push(Span::write(4, m0, m0 + u64::from(shape.mask_words())));
                    } else {
                        out.push(Span::read(
                            1,
                            rec + u64::from(shape.w2_code_offset()),
                            rec + u64::from(shape.record_words()),
                        ));
                        for n in 0..r {
                            let s0 = (slot + n.min(m - 1)) * h + u64::from(d.pc[2]);
                            out.push(Span::read(2, s0, s0 + h));
                        }
                        let m0 = u64::from(d.pc[4]) + i as u64 * u64::from(shape.mask_words());
                        out.push(Span::read(4, m0, m0 + u64::from(shape.mask_words())));
                        let per_row = if matches!(down, Down::Std) {
                            l
                        } else {
                            slices * l
                        };
                        for n in 0..m {
                            let z0 = u64::from(d.pc[3]) + (slot + n) * per_row;
                            out.push(Span::write(3, z0, z0 + per_row));
                        }
                        if matches!(down, Down::Std) {
                            let st = u64::from(d.pc[5]) + i as u64 * 2;
                            out.push(Span::write(4, st, st + 2));
                        }
                    }
                }
            }
        }
        out
    }
}

/// Expert records of a pool whose slot `e` holds `distinct[e % len]`.
pub fn pool_words(distinct: &[ExpertWeights], pool: u32) -> Vec<u32> {
    let recs: Vec<Vec<u32>> = distinct.iter().map(|e| e.record()).collect();
    let mut out = Vec::with_capacity(recs[0].len() * pool as usize);
    for e in 0..pool as usize {
        out.extend_from_slice(&recs[e % recs.len()]);
    }
    out
}
