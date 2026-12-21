//! Second round of expert-block variants: other record layouts (see
//! [`moe_twin::variant2`]), up-projections that read whole pieces per wave,
//! and down-projections that load several columns per lane at once.
//!
//! A variant is an up kernel, optionally a finishing kernel (for chunked
//! up-projections), a down kernel and the slice-sum kernel of
//! [`crate::variant::expert::mix_slices_glsl`]. Bindings and push constants
//! follow [`crate::variant::expert`]:
//!
//! | kernel | 1 | 2 | 3 | 4 | 5 |
//! |---|---|---|---|---|---|
//! | up (lane, k4) | records | inputs | hidden | mask | tables |
//! | up (c32) | records | inputs | up partials | mask | tables |
//! | finish | up partials | inputs | hidden | mask | tables |
//! | down | records | hidden | partial sums | mask | tables |
//! | mix | tables | partial sums | output | output | output |
//!
//! Push constants: p1 table base, p2 hidden base (down), p3 partial-sum base
//! (down), p4 x base / mask base (down), p5 x row stride / partial-sum limit
//! (down), p6 hidden base, p7 mask base, p8 hidden limit, p9 mask limit, p10
//! up-partial limit (all in words).

use crate::device::{BufferId, PC_WORDS};
use crate::error::{Error, Result};
use crate::expert_ref::ExpertShape;
use crate::kernelgen::{DECODE_FUNCTIONS, ITEM_WORDS};
use crate::variant::expert::{
    ExpertBuffers, TABLE_DECODER, Tables, WORD_DECODER, down_cols_glsl, mix_slices_glsl,
};
use crate::variant::rig::{Dispatch, KernelSrc, Mode, Span, Step, def, head};
use moe_twin::variant2::{self as tv, DownLayout, GROUP, Layout, Order2, TILE, UpLayout, UpOrder};
use std::fmt::Write as _;

/// Up-projection of a second-round variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Up2 {
    /// The standard up kernel on the standard layout (64 rows per
    /// workgroup), standard order.
    Std,
    /// One lane per row on the T64 layout, standard order. `pf`: the next
    /// chunk is loaded while the current one is computed; `xlds`: the inputs
    /// of the rows go to shared memory once per workgroup.
    Lane {
        /// Prefetch the next chunk.
        pf: bool,
        /// Inputs in shared memory.
        xlds: bool,
    },
    /// Four waves per tile of 64 rows on the T64 layout, wave `p` over
    /// blocks `p, p + 4, ...`; order G-up4.
    K4 {
        /// Inputs in shared memory.
        xlds: bool,
    },
    /// One lane per row on the T64 layout, one wave per tile and chunk
    /// (all four block loads of the chunk at once), partial sums per chunk
    /// and the finishing kernel; order G-chunk128x1.
    T64Chunk,
    /// Two lanes per row, one wave per 32 rows and chunk on the C32 layout,
    /// partial sums per chunk and a finishing kernel; order G-chunk128x2.
    C32,
}

/// Down-projection of a second-round variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Down2 {
    /// The column kernel of round one on the standard down layout, with the
    /// word decoder and `unroll` columns loaded before they are used.
    Cols {
        /// Columns per slice.
        slice: u32,
        /// Columns loaded ahead.
        unroll: u32,
    },
    /// The grouped layout: per block of 32 columns all code words of a lane
    /// are loaded (in groups of `dg` columns per load) before any is used;
    /// the hidden values of the slice sit in shared memory.
    Grouped {
        /// Columns per slice.
        slice: u32,
    },
    /// Up- and down-projection in one kernel on a T64 + grouped layout: a
    /// workgroup computes the 64 intermediate values of its tile (one lane
    /// per row, standard order), keeps them and their mask in shared memory
    /// and applies the 64 matching columns (slices of 64 columns). No hidden
    /// or mask buffer, one dispatch less.
    Fused,
}

/// A second-round variant of the expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V2 {
    /// Record layout.
    pub layout: Layout,
    /// Up-projection.
    pub up: Up2,
    /// Down-projection.
    pub down: Down2,
}

/// Lanes of the down kernels.
pub const DOWN_LS: u32 = 96;

impl V2 {
    /// The variants of round two.
    pub fn catalogue() -> Vec<(&'static str, V2)> {
        let lay = |up, down| Layout { up, down };
        let t64 = |d| lay(UpLayout::T64, d);
        let lane = Up2::Lane {
            pf: false,
            xlds: false,
        };
        let cols128 = Down2::Cols {
            slice: 128,
            unroll: 8,
        };
        let g128 = Down2::Grouped { slice: 128 };
        vec![
            (
                "std-slice128u8",
                V2 {
                    layout: Layout::STD,
                    up: Up2::Std,
                    down: cols128,
                },
            ),
            (
                "t64",
                V2 {
                    layout: t64(DownLayout::Std),
                    up: lane,
                    down: cols128,
                },
            ),
            (
                "t64-pf",
                V2 {
                    layout: t64(DownLayout::Std),
                    up: Up2::Lane {
                        pf: true,
                        xlds: false,
                    },
                    down: cols128,
                },
            ),
            (
                "t64-x",
                V2 {
                    layout: t64(DownLayout::Std),
                    up: Up2::Lane {
                        pf: false,
                        xlds: true,
                    },
                    down: cols128,
                },
            ),
            (
                "t64k4",
                V2 {
                    layout: t64(DownLayout::Std),
                    up: Up2::K4 { xlds: false },
                    down: cols128,
                },
            ),
            (
                "c32",
                V2 {
                    layout: lay(UpLayout::C32, DownLayout::Std),
                    up: Up2::C32,
                    down: cols128,
                },
            ),
            (
                "t64+dg1",
                V2 {
                    layout: t64(DownLayout::Grouped(1)),
                    up: lane,
                    down: g128,
                },
            ),
            (
                "t64+dg2",
                V2 {
                    layout: t64(DownLayout::Grouped(2)),
                    up: lane,
                    down: g128,
                },
            ),
            (
                "t64+dg4",
                V2 {
                    layout: t64(DownLayout::Grouped(4)),
                    up: lane,
                    down: g128,
                },
            ),
            (
                "t64+dg8",
                V2 {
                    layout: t64(DownLayout::Grouped(8)),
                    up: lane,
                    down: g128,
                },
            ),
            (
                "t64+dg4-s64",
                V2 {
                    layout: t64(DownLayout::Grouped(4)),
                    up: lane,
                    down: Down2::Grouped { slice: 64 },
                },
            ),
            (
                "t64k4+dg4",
                V2 {
                    layout: t64(DownLayout::Grouped(4)),
                    up: Up2::K4 { xlds: false },
                    down: g128,
                },
            ),
            (
                "t64c",
                V2 {
                    layout: t64(DownLayout::Std),
                    up: Up2::T64Chunk,
                    down: cols128,
                },
            ),
            (
                "t64c+dg2",
                V2 {
                    layout: t64(DownLayout::Grouped(2)),
                    up: Up2::T64Chunk,
                    down: g128,
                },
            ),
            (
                "tfused-dg1",
                V2 {
                    layout: t64(DownLayout::Grouped(1)),
                    up: lane,
                    down: Down2::Fused,
                },
            ),
            (
                "tfused-dg4",
                V2 {
                    layout: t64(DownLayout::Grouped(4)),
                    up: lane,
                    down: Down2::Fused,
                },
            ),
            (
                "c32+dg8",
                V2 {
                    layout: lay(UpLayout::C32, DownLayout::Grouped(8)),
                    up: Up2::C32,
                    down: g128,
                },
            ),
        ]
    }

    /// Columns per slice of the down-projection (clamped to `hidden`).
    pub fn slice(&self, shape: ExpertShape) -> u32 {
        match self.down {
            Down2::Cols { slice, .. } | Down2::Grouped { slice } => slice.min(shape.hidden),
            Down2::Fused => TILE.min(shape.hidden),
        }
    }

    /// Order of summation.
    pub fn order(&self, shape: ExpertShape) -> Order2 {
        Order2 {
            up: match self.up {
                Up2::Std | Up2::Lane { .. } => UpOrder::Lanes(1),
                Up2::K4 { .. } => UpOrder::Lanes(4),
                Up2::C32 => UpOrder::Chunked { lanes: 2 },
                Up2::T64Chunk => UpOrder::Chunked { lanes: 1 },
            },
            down_slice: self.slice(shape),
        }
    }

    /// Whether the variant fits the shape and row stage.
    pub fn check(&self, shape: ExpertShape, stage: u32) -> Result<()> {
        shape.check()?;
        self.layout.check(shape).map_err(Error::Plan)?;
        let ok_up = match self.up {
            Up2::Std => self.layout.up == UpLayout::Std,
            Up2::Lane { .. } | Up2::K4 { .. } | Up2::T64Chunk => self.layout.up == UpLayout::T64,
            Up2::C32 => self.layout.up == UpLayout::C32,
        };
        let ok_down = match self.down {
            Down2::Cols { .. } => self.layout.down == DownLayout::Std,
            Down2::Grouped { .. } => matches!(self.layout.down, DownLayout::Grouped(_)),
            Down2::Fused => {
                matches!(self.layout.down, DownLayout::Grouped(_))
                    && matches!(
                        self.up,
                        Up2::Lane {
                            pf: false,
                            xlds: false
                        }
                    )
            }
        };
        if !ok_up || !ok_down {
            return Err(Error::Plan("kernel and layout do not match".into()));
        }
        let slice = self.slice(shape);
        if !shape.hidden.is_multiple_of(slice) || !slice.is_multiple_of(32) {
            return Err(Error::Plan(format!("slice {slice} must divide hidden")));
        }
        if matches!(self.down, Down2::Grouped { .. }) && stage * slice > 8192 {
            return Err(Error::Plan("staged hidden values exceed 32 KiB".into()));
        }
        let xlds = matches!(
            self.up,
            Up2::Lane { xlds: true, .. } | Up2::K4 { xlds: true }
        );
        if xlds && stage * shape.latent > 6144 {
            return Err(Error::Plan("staged inputs exceed 24 KiB".into()));
        }
        Ok(())
    }

    /// Whether a finishing kernel runs after the up kernel.
    pub fn has_finish(&self) -> bool {
        matches!(self.up, Up2::C32 | Up2::T64Chunk)
    }

    /// Number of slices.
    pub fn slices(&self, shape: ExpertShape) -> u32 {
        shape.hidden / self.slice(shape)
    }
}

fn shape_defs(s: &mut String, shape: ExpertShape, rows: u32) {
    def(s, "R", rows);
    def(s, "LATENT", shape.latent);
    def(s, "LAT4", shape.latent / 4);
    def(s, "HIDDEN", shape.hidden);
    def(s, "TOPK", shape.top_k);
    def(s, "NBLK", shape.latent / 32);
    def(s, "NKQ", tv::chunks(shape));
    def(s, "ROW_WORDS", shape.w1_row_words());
    def(s, "TILE", TILE);
    def(s, "TILE_WORDS", tv::t64_tile_words(shape));
    def(s, "CHUNK_WORDS", tv::t64_chunk_words());
    def(s, "GROUP", GROUP);
    def(s, "C32_WORDS", tv::c32_chunk_words());
    def(s, "W2_CODES", shape.w2_code_offset());
    def(s, "W2_SCALES", shape.w2_scale_offset());
    def(s, "COL_WORDS", shape.w2_col_words());
    def(s, "SBLK_WORDS", shape.w2_scale_block_words());
    def(s, "BLOCK_WORDS", tv::grouped_block_words(shape));
    def(s, "MASK_WORDS", shape.mask_words());
    def(s, "ITEM_WORDS", ITEM_WORDS);
    def(s, "DECODER", 2);
}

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

/// Buffer views: words, pairs and quads of the record buffer, and the
/// loads the compute-only probe replaces.
const VIEWS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 1) readonly buffer B1v2 { uvec2 w[]; } W2;
layout(std430, set = 0, binding = 1) readonly buffer B1v4 { uvec4 w[]; } W4;
#if MODE == 3
#define LOAD2(i) uvec2(hashw(2u * (i)), hashw(2u * (i) + 1u))
#define LOAD4(i) uvec4(hashw(4u * (i)), hashw(4u * (i) + 1u), hashw(4u * (i) + 2u), hashw(4u * (i) + 3u))
#else
#define LOAD2(i) W2.w[i]
#define LOAD4(i) W4.w[i]
#endif
"#;

/// Inputs of the rows, from the buffer or staged in shared memory.
const X_STAGE: &str = r#"
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + T.t[tb + 4u + n] * pc.p[5]) >> 2u;
#if XLDS == 1
    for (uint i = gl_LocalInvocationID.x; i < R * LAT4; i += LS) {
        uint n = i / LAT4;
        xs[i] = X.x[xb[n] + i - n * LAT4];
    }
    barrier();
#define XV(n, i) xs[(n) * LAT4 + (i)]
#else
#define XV(n, i) X.x[xb[n] + (i)]
#endif
"#;

/// One block `K` (code words `C`, scale `SC`) added to `acc[R]` in the
/// order of the standard row product (a macro: arrays passed to functions
/// are copied).
const BLOCK_MACRO: &str = r#"
#define ADD_BLOCK(C, SC, K) { \
    PREC vec4 t_[R]; \
    for (uint n_ = 0u; n_ < R; n_++) t_[n_] = vec4(0.0); \
    for (uint jw_ = 0u; jw_ < 4u; jw_++) { \
        vec4 vv_[2]; \
        DEC8((C)[jw_], vv_[0], vv_[1]); \
        for (uint hh_ = 0u; hh_ < 2u; hh_++) { \
            uint j_ = 2u * jw_ + hh_; \
            for (uint n_ = 0u; n_ < R; n_++) { \
                PREC vec4 prod_ = vv_[hh_] * XV(n_, (K) * 8u + j_); \
                t_[n_] += prod_; \
            } \
        } \
    } \
    for (uint n_ = 0u; n_ < R; n_++) { \
        PREC float s01_ = t_[n_].x + t_[n_].y; \
        PREC float s23_ = t_[n_].z + t_[n_].w; \
        PREC float bs_ = s01_ + s23_; \
        PREC float scaled_ = (SC) * bs_; \
        acc[n_] += scaled_; \
    } \
}
"#;

/// Store of the intermediate values and the mask of one row.
const STORE_H: &str = r#"
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float h = det_act(acc[n]);
        if (n < m) {
            uint at = pc.p[6] + (slot + n) * HIDDEN + row;
            if (at < pc.p[8]) H.h[at] = h;
            nz = nz || (h != 0.0);
        }
    }
    uint mw = pc.p[7] + item * MASK_WORDS + (row >> 5u);
    if (nz && mw < pc.p[9]) atomicOr(M.m[mw], 1u << (row & 31u));
"#;

fn up_head(id: &str, ls: u32, shape: ExpertShape, rows: u32, mode: Mode, xlds: bool) -> String {
    let mut s = head(id, ls, mode, &[]);
    shape_defs(&mut s, shape, rows);
    def(&mut s, "XLDS", u32::from(xlds));
    s.push_str(VIEWS);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#if XLDS == 1
shared vec4 xs[R * LAT4];
#endif
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(TABLE_DECODER);
    s.push_str(WORD_DECODER);
    act_defs(&mut s);
    s.push_str(BLOCK_MACRO);
    s
}

/// One lane per row on the T64 layout (grid `(hidden / 64, items)`).
pub fn up_t64_glsl(shape: ExpertShape, rows: u32, pf: bool, xlds: bool, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant2/up-t64/{}/r{rows}/{}{}/{}",
        shape.name(),
        if pf { "pf" } else { "nopf" },
        if xlds { "-xlds" } else { "" },
        mode.name()
    );
    let mut s = up_head(&id, 64, shape, rows, mode, xlds);
    def(&mut s, "PF", u32::from(pf));
    s.push_str(
        r#"
void load_chunk(uint cb, uint lane, uint nb, out uvec4 c[4], out uint sw) {
    for (uint kk = 0u; kk < 4u; kk++) c[kk] = (kk < nb) ? LOAD4((cb >> 2u) + kk * TILE + lane) : uvec4(0u);
    sw = LOADW(cb + nb * TILE * 4u + lane);
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint tile = gl_WorkGroupID.x;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint row = tile * TILE + lane;
"#,
    );
    s.push_str(X_STAGE);
    s.push_str(
        r#"
    uint base = wbase + tile * TILE_WORDS;
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    uint sink = 0u;
    uvec4 c[4];
    uint sw;
#if PF == 1
    load_chunk(base, lane, min(4u, NBLK), c, sw);
#endif
    for (uint q = 0u; q < NKQ; q++) {
        uint nb = min(4u, NBLK - 4u * q);
#if PF == 1
        uvec4 cn[4];
        uint swn = 0u;
        if (q + 1u < NKQ) load_chunk(base + (q + 1u) * CHUNK_WORDS, lane, min(4u, NBLK - 4u * q - 4u), cn, swn);
#else
        load_chunk(base + q * CHUNK_WORDS, lane, nb, c, sw);
#endif
#if MODE == 2
        sink ^= sw;
        for (uint kk = 0u; kk < 4u; kk++) sink ^= c[kk].x ^ c[kk].y ^ c[kk].z ^ c[kk].w;
#else
        for (uint kk = 0u; kk < nb; kk++) {
            float sc = e8m0((sw >> (8u * kk)) & 255u);
            uint k = 4u * q + kk;
            ADD_BLOCK(c[kk], sc, k)
        }
#endif
#if PF == 1
        c = cn;
        sw = swn;
#endif
    }
#if MODE == 2
    if (sink == SINK_MARK && pc.p[6] < pc.p[8]) H.h[pc.p[6]] = 0.0;
    return;
#endif
"#,
    );
    s.push_str(STORE_H);
    s.push_str("}\n");
    KernelSrc { id, glsl: s }
}

/// Four waves per tile on the T64 layout (grid `(hidden / 64, items)`).
pub fn up_k4_glsl(shape: ExpertShape, rows: u32, xlds: bool, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant2/up-k4/{}/r{rows}/{}/{}",
        shape.name(),
        if xlds { "xlds" } else { "xbuf" },
        mode.name()
    );
    let mut s = up_head(&id, 256, shape, rows, mode, xlds);
    s.push_str(
        r#"
shared float part[4 * R * TILE];

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint p = lid >> 6u;
    uint lane = lid & 63u;
    uint item = gl_WorkGroupID.y;
    uint tile = gl_WorkGroupID.x;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint row = tile * TILE + lane;
"#,
    );
    s.push_str(X_STAGE);
    s.push_str(
        r#"
    uint base = wbase + tile * TILE_WORDS;
    uvec4 c[NKQ];
    uint sw[NKQ];
    for (uint q = 0u; q < NKQ; q++) {
        uint nb = min(4u, NBLK - 4u * q);
        uint cb = base + q * CHUNK_WORDS;
        c[q] = (p < nb) ? LOAD4((cb >> 2u) + p * TILE + lane) : uvec4(0u);
        sw[q] = LOADW(cb + nb * TILE * 4u + lane);
    }
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
#if MODE == 2
    uint sink = 0u;
    for (uint q = 0u; q < NKQ; q++) sink ^= sw[q] ^ c[q].x ^ c[q].y ^ c[q].z ^ c[q].w;
    if (sink == SINK_MARK && pc.p[6] < pc.p[8]) H.h[pc.p[6]] = 0.0;
    return;
#else
    for (uint q = 0u; q < NKQ; q++) {
        uint nb = min(4u, NBLK - 4u * q);
        if (p < nb) {
            float sc = e8m0((sw[q] >> (8u * p)) & 255u);
            uint k = 4u * q + p;
            ADD_BLOCK(c[q], sc, k)
        }
    }
#endif
    for (uint n = 0u; n < R; n++) part[(p * R + n) * TILE + lane] = acc[n];
    barrier();
    if (p != 0u) return;
    for (uint n = 0u; n < R; n++) {
        PREC float a = part[(0u * R + n) * TILE + lane] + part[(2u * R + n) * TILE + lane];
        PREC float b = part[(1u * R + n) * TILE + lane] + part[(3u * R + n) * TILE + lane];
        acc[n] = a + b;
    }
"#,
    );
    s.push_str(STORE_H);
    s.push_str("}\n");
    KernelSrc { id, glsl: s }
}

/// Two lanes per row on the C32 layout: partial sums per chunk (grid
/// `(hidden / 32 * chunks, items)`), written to binding 3 at
/// `((slot + n) * NKQ + q) * HIDDEN + row`.
pub fn up_c32_glsl(shape: ExpertShape, rows: u32, mode: Mode) -> KernelSrc {
    let id = format!("variant2/up-c32/{}/r{rows}/{}", shape.name(), mode.name());
    let mut s = up_head(&id, 64, shape, rows, mode, false);
    s.push_str(
        r#"
shared float ps[R * 64];

void main() {
    uint l = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint g = gl_WorkGroupID.x / NKQ;
    uint q = gl_WorkGroupID.x - g * NKQ;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint rr = l >> 1u;
    uint half_ = l & 1u;
    uint row = g * GROUP + rr;
"#,
    );
    s.push_str(X_STAGE);
    s.push_str(
        r#"
    uint cb = wbase + g * GROUP * ROW_WORDS + q * C32_WORDS;
    uvec4 c0 = LOAD4((cb >> 2u) + l);
    uvec4 c1 = LOAD4((cb >> 2u) + 64u + l);
    uint sw = LOADW(cb + 512u + rr);
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
#if MODE == 2
    uint sink = sw ^ c0.x ^ c0.y ^ c0.z ^ c0.w ^ c1.x ^ c1.y ^ c1.z ^ c1.w;
    if (sink == SINK_MARK && pc.p[6] < pc.p[10]) H.h[pc.p[6]] = 0.0;
    return;
#else
    {
        uint kk = 2u * half_;
        float sc = e8m0((sw >> (8u * kk)) & 255u);
        uint k = 4u * q + kk;
        ADD_BLOCK(c0, sc, k)
    }
    {
        uint kk = 2u * half_ + 1u;
        float sc = e8m0((sw >> (8u * kk)) & 255u);
        uint k = 4u * q + kk;
        ADD_BLOCK(c1, sc, k)
    }
#endif
    for (uint n = 0u; n < R; n++) ps[n * 64u + l] = acc[n];
    barrier();
    if (half_ != 0u) return;
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            PREC float pr = ps[n * 64u + l] + ps[n * 64u + l + 1u];
            uint at = pc.p[6] + ((slot + n) * NKQ + q) * HIDDEN + row;
            if (at < pc.p[10]) H.h[at] = pr;
        }
    }
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// One lane per row, one wave per T64 tile and chunk: partial sums per
/// chunk (grid `(hidden / 64 * chunks, items)`), written to binding 3 at
/// `((slot + n) * NKQ + q) * HIDDEN + row`.
pub fn up_t64_chunk_glsl(shape: ExpertShape, rows: u32, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant2/up-t64chunk/{}/r{rows}/{}",
        shape.name(),
        mode.name()
    );
    let mut s = up_head(&id, 64, shape, rows, mode, false);
    s.push_str(
        r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint tile = gl_WorkGroupID.x / NKQ;
    uint q = gl_WorkGroupID.x - tile * NKQ;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    uint row = tile * TILE + lane;
"#,
    );
    s.push_str(X_STAGE);
    s.push_str(
        r#"
    uint cb = wbase + tile * TILE_WORDS + q * CHUNK_WORDS;
    uint nb = min(4u, NBLK - 4u * q);
    uvec4 c[4];
    for (uint kk = 0u; kk < 4u; kk++) c[kk] = (kk < nb) ? LOAD4((cb >> 2u) + kk * TILE + lane) : uvec4(0u);
    uint sw = LOADW(cb + nb * TILE * 4u + lane);
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
#if MODE == 2
    uint sink = sw;
    for (uint kk = 0u; kk < 4u; kk++) sink ^= c[kk].x ^ c[kk].y ^ c[kk].z ^ c[kk].w;
    if (sink == SINK_MARK && pc.p[6] < pc.p[10]) H.h[pc.p[6]] = 0.0;
    return;
#else
    for (uint kk = 0u; kk < nb; kk++) {
        float sc = e8m0((sw >> (8u * kk)) & 255u);
        uint k = 4u * q + kk;
        ADD_BLOCK(c[kk], sc, k)
    }
#endif
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint at = pc.p[6] + ((slot + n) * NKQ + q) * HIDDEN + row;
            if (at < pc.p[10]) H.h[at] = acc[n];
        }
    }
}
"#,
    );
    KernelSrc { id, glsl: s }
}

/// Sums the chunk partials of a row in ascending order, applies the
/// activation, stores the intermediate values and the mask (grid
/// `(hidden / 64, items)`). Binding 1 holds the partials.
pub fn finish_glsl(shape: ExpertShape, rows: u32, mode: Mode) -> KernelSrc {
    let id = format!("variant2/finish/{}/r{rows}/{}", shape.name(), mode.name());
    let mut s = head(&id, 64, mode, &[]);
    shape_defs(&mut s, shape, rows);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float p[]; } P;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    act_defs(&mut s);
    s.push_str(
        r#"
void main() {
    uint item = gl_WorkGroupID.y;
    uint row = gl_WorkGroupID.x * 64u + gl_LocalInvocationID.x;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    if (row >= HIDDEN) return;
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) {
        acc[n] = 0.0;
        if (n < m) {
            for (uint q = 0u; q < NKQ; q++) {
                uint at = ((slot + n) * NKQ + q) * HIDDEN + row;
                acc[n] += P.p[min(at, pc.p[10] - 1u)];
            }
        }
    }
"#,
    );
    s.push_str(STORE_H);
    s.push_str("}\n");
    KernelSrc { id, glsl: s }
}

/// Down-projection on the grouped layout (grid `(ceil(COL_WORDS / 96),
/// items, slices)`): per block of 32 columns a lane loads all its code
/// words (groups of `dg` columns per load), then adds the columns in
/// ascending order; the hidden values of the slice are staged in shared
/// memory.
pub fn down_grouped_glsl(
    shape: ExpertShape,
    rows: u32,
    dg: u32,
    slice: u32,
    skip: bool,
    mode: Mode,
) -> KernelSrc {
    let id = format!(
        "variant2/down-grouped/{}/r{rows}/dg{dg}-s{slice}/{}/{}",
        shape.name(),
        if skip { "skip" } else { "dense" },
        mode.name()
    );
    let mut s = head(&id, DOWN_LS, mode, &[]);
    shape_defs(&mut s, shape, rows);
    def(&mut s, "DG", dg);
    def(&mut s, "NG", 32 / dg);
    def(&mut s, "SLICE", slice);
    def(&mut s, "S", shape.hidden / slice);
    def(&mut s, "SKIP", u32::from(skip));
    s.push_str(VIEWS);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { float h[]; } H;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } P;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
shared float hs[R * SLICE];
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(TABLE_DECODER);
    s.push_str(WORD_DECODER);
    s.push_str(
        r#"
void main() {
    uint jg = gl_GlobalInvocationID.x;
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
    uint c0 = sl * SLICE;
    for (uint i = gl_LocalInvocationID.x; i < R * SLICE; i += LS) {
        uint n = i / SLICE;
        hs[i] = H.h[pc.p[2] + (slot + min(n, m - 1u)) * HIDDEN + c0 + (i - n * SLICE)];
    }
    barrier();
    PREC vec4 lo[R];
    PREC vec4 hi[R];
    for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
    uint sink = 0u;
    for (uint cblk = c0 / 32u; cblk < (c0 + SLICE) / 32u; cblk++) {
#if SKIP == 1
        uint bits = M.m[pc.p[4] + item * MASK_WORDS + cblk];
        if (bits == 0u) continue;
#else
        uint bits = 0xFFFFFFFFu;
#endif
        uint bb = base + W2_CODES + cblk * BLOCK_WORDS;
        uvec2 sp = LOAD2((bb >> 1u) + j);
        uint cw[32];
        uint cbase = bb + SBLK_WORDS + j * DG;
        for (uint g = 0u; g < NG; g++) {
            uint gb = (bits >> (g * DG)) & ((1u << DG) - 1u);
            uint at = cbase + g * COL_WORDS * DG;
#if DG == 8
            uvec4 a = (gb != 0u) ? LOAD4(at >> 2u) : uvec4(0u);
            uvec4 b = (gb != 0u) ? LOAD4((at >> 2u) + 1u) : uvec4(0u);
            cw[g * 8u] = a.x; cw[g * 8u + 1u] = a.y; cw[g * 8u + 2u] = a.z; cw[g * 8u + 3u] = a.w;
            cw[g * 8u + 4u] = b.x; cw[g * 8u + 5u] = b.y; cw[g * 8u + 6u] = b.z; cw[g * 8u + 7u] = b.w;
#elif DG == 4
            uvec4 a = (gb != 0u) ? LOAD4(at >> 2u) : uvec4(0u);
            cw[g * 4u] = a.x; cw[g * 4u + 1u] = a.y; cw[g * 4u + 2u] = a.z; cw[g * 4u + 3u] = a.w;
#elif DG == 2
            uvec2 a = (gb != 0u) ? LOAD2(at >> 1u) : uvec2(0u);
            cw[g * 2u] = a.x; cw[g * 2u + 1u] = a.y;
#else
            cw[g] = (gb != 0u) ? LOADW(at) : 0u;
#endif
        }
#if MODE == 2
        sink ^= sp.x ^ sp.y;
        for (uint i = 0u; i < 32u; i++) sink ^= cw[i];
#else
        vec4 sclo = e8m0_x4(sp.x);
        vec4 schi = e8m0_x4(sp.y);
        while (bits != 0u) {
            uint ci = uint(findLSB(bits));
            bits &= bits - 1u;
            uint w = cw[ci];
            vec4 dlo;
            vec4 dhi;
            DEC8(w, dlo, dhi);
            PREC vec4 vlo = dlo * sclo;
            PREC vec4 vhi = dhi * schi;
            uint hc = cblk * 32u + ci - c0;
            for (uint n = 0u; n < R; n++) {
                // The scalar is widened before it multiplies a vector.
                vec4 h = vec4(hs[n * SLICE + hc]);
                PREC vec4 plo = h * vlo;
                PREC vec4 phi = h * vhi;
                lo[n] += plo;
                hi[n] += phi;
            }
        }
#endif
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

/// Up and down in one kernel (see [`Down2::Fused`]); grid `(hidden / 64,
/// items)`. Partial sums of slice `tile` at `((slot + n) * S + tile) *
/// LATENT` in binding 3 (limit p10).
pub fn fused_glsl(shape: ExpertShape, rows: u32, dg: u32, skip: bool, mode: Mode) -> KernelSrc {
    let id = format!(
        "variant2/fused-t64/{}/r{rows}/dg{dg}/{}/{}",
        shape.name(),
        if skip { "skip" } else { "dense" },
        mode.name()
    );
    let mut s = up_head(&id, 64, shape, rows, mode, false);
    def(&mut s, "DG", dg);
    def(&mut s, "NG", 32 / dg);
    def(&mut s, "S", shape.hidden / TILE);
    def(&mut s, "SKIP", u32::from(skip));
    s.push_str(
        r#"
shared float hs[R * 64];
shared uint smask[2];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = gl_WorkGroupID.y;
    uint tile = gl_WorkGroupID.x;
    uint tb = pc.p[1] + item * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = max(T.t[tb + 1u], 1u);
    uint slot = T.t[tb + 2u];
#if MODE == 1
    return;
#endif
    if (lane < 2u) smask[lane] = 0u;
    uint row = tile * TILE + lane;
"#,
    );
    s.push_str(X_STAGE);
    s.push_str(
        r#"
    uint base = wbase + tile * TILE_WORDS;
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    uint sink = 0u;
    for (uint q = 0u; q < NKQ; q++) {
        uint nb = min(4u, NBLK - 4u * q);
        uint cb = base + q * CHUNK_WORDS;
        uvec4 c[4];
        for (uint kk = 0u; kk < 4u; kk++) c[kk] = (kk < nb) ? LOAD4((cb >> 2u) + kk * TILE + lane) : uvec4(0u);
        uint sw = LOADW(cb + nb * TILE * 4u + lane);
#if MODE == 2
        sink ^= sw;
        for (uint kk = 0u; kk < 4u; kk++) sink ^= c[kk].x ^ c[kk].y ^ c[kk].z ^ c[kk].w;
#else
        for (uint kk = 0u; kk < nb; kk++) {
            float sc = e8m0((sw >> (8u * kk)) & 255u);
            uint k = 4u * q + kk;
            ADD_BLOCK(c[kk], sc, k)
        }
#endif
    }
    barrier();
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float h = det_act(acc[n]);
#if MODE == 2
        h = 1.0;
#endif
        hs[n * 64u + lane] = (n < m) ? h : 0.0;
        nz = nz || (n < m && h != 0.0);
    }
#if SKIP == 1
    if (nz) atomicOr(smask[lane >> 5u], 1u << (lane & 31u));
#else
    if (lane < 2u) smask[lane] = 0xFFFFFFFFu;
#endif
    barrier();
    for (uint j = lane; j < COL_WORDS; j += 64u) {
        PREC vec4 lo[R];
        PREC vec4 hi[R];
        for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
        for (uint b = 0u; b < 2u; b++) {
            uint bits = smask[b];
            if (bits == 0u) continue;
            uint cblk = tile * 2u + b;
            uint bb = wbase + W2_CODES + cblk * BLOCK_WORDS;
            uvec2 sp = LOAD2((bb >> 1u) + j);
            uint cw[32];
            uint cbase = bb + SBLK_WORDS + j * DG;
            for (uint g = 0u; g < NG; g++) {
                uint gb = (bits >> (g * DG)) & ((1u << DG) - 1u);
                uint at = cbase + g * COL_WORDS * DG;
#if DG == 8
                uvec4 a = (gb != 0u) ? LOAD4(at >> 2u) : uvec4(0u);
                uvec4 a2 = (gb != 0u) ? LOAD4((at >> 2u) + 1u) : uvec4(0u);
                cw[g * 8u] = a.x; cw[g * 8u + 1u] = a.y; cw[g * 8u + 2u] = a.z; cw[g * 8u + 3u] = a.w;
                cw[g * 8u + 4u] = a2.x; cw[g * 8u + 5u] = a2.y; cw[g * 8u + 6u] = a2.z; cw[g * 8u + 7u] = a2.w;
#elif DG == 4
                uvec4 a = (gb != 0u) ? LOAD4(at >> 2u) : uvec4(0u);
                cw[g * 4u] = a.x; cw[g * 4u + 1u] = a.y; cw[g * 4u + 2u] = a.z; cw[g * 4u + 3u] = a.w;
#elif DG == 2
                uvec2 a = (gb != 0u) ? LOAD2(at >> 1u) : uvec2(0u);
                cw[g * 2u] = a.x; cw[g * 2u + 1u] = a.y;
#else
                cw[g] = (gb != 0u) ? LOADW(at) : 0u;
#endif
            }
#if MODE == 2
            sink ^= sp.x ^ sp.y;
            for (uint i = 0u; i < 32u; i++) sink ^= cw[i];
#else
            vec4 sclo = e8m0_x4(sp.x);
            vec4 schi = e8m0_x4(sp.y);
            while (bits != 0u) {
                uint ci = uint(findLSB(bits));
                bits &= bits - 1u;
                vec4 dlo;
                vec4 dhi;
                DEC8(cw[ci], dlo, dhi);
                PREC vec4 vlo = dlo * sclo;
                PREC vec4 vhi = dhi * schi;
                for (uint n = 0u; n < R; n++) {
                    vec4 h = vec4(hs[n * 64u + 32u * b + ci]);
                    PREC vec4 plo = h * vlo;
                    PREC vec4 phi = h * vhi;
                    lo[n] += plo;
                    hi[n] += phi;
                }
            }
#endif
        }
#if MODE == 2
        if (sink != SINK_MARK) continue;
#endif
        for (uint n = 0u; n < R; n++) {
            if (n < m) {
                uint zb = pc.p[3] + ((slot + n) * S + tile) * LATENT + 8u * j;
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
    // The up head binds the intermediate values at binding 3; the fused
    // kernel writes partial sums there instead.
    let glsl = s.replace(
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float h[]; } H;",
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } P;",
    );
    KernelSrc { id, glsl }
}

/// Kernels of a variant in dispatch order: up, (finish), down, mix.
pub fn kernels(
    v: V2,
    shape: ExpertShape,
    stage: u32,
    skip: bool,
    mode: Mode,
) -> Result<Vec<KernelSrc>> {
    v.check(shape, stage)?;
    if v.down == Down2::Fused {
        let DownLayout::Grouped(dg) = v.layout.down else {
            return Err(Error::Plan("fused kernel without grouped layout".into()));
        };
        return Ok(vec![
            fused_glsl(shape, stage, dg, skip, mode),
            mix_slices_glsl(shape, v.slices(shape), mode),
        ]);
    }
    if v.up == Up2::Std && mode != Mode::Full {
        return Err(Error::Plan(
            "the standard up kernel has no probe modes".into(),
        ));
    }
    let mut out = vec![match v.up {
        Up2::Std => {
            let key = crate::kernelgen::KernelKey::ExpertUp {
                shape,
                rows: stage,
                local_size: 64,
                group_rows: 64,
                stagger: 0,
                ahead: 1,
                strict: true,
            };
            KernelSrc {
                id: key.id(),
                glsl: key.glsl()?,
            }
        }
        Up2::Lane { pf, xlds } => up_t64_glsl(shape, stage, pf, xlds, mode),
        Up2::K4 { xlds } => up_k4_glsl(shape, stage, xlds, mode),
        Up2::C32 => up_c32_glsl(shape, stage, mode),
        Up2::T64Chunk => up_t64_chunk_glsl(shape, stage, mode),
    }];
    if v.has_finish() {
        out.push(finish_glsl(shape, stage, mode));
    }
    out.push(match v.down {
        Down2::Cols { slice, unroll } => down_cols_glsl(
            shape,
            stage,
            slice.min(shape.hidden),
            unroll,
            DOWN_LS,
            false,
            true,
            skip,
            mode,
        ),
        Down2::Grouped { slice } => {
            let DownLayout::Grouped(dg) = v.layout.down else {
                return Err(Error::Plan("grouped kernel without grouped layout".into()));
            };
            down_grouped_glsl(shape, stage, dg, slice.min(shape.hidden), skip, mode)
        }
        Down2::Fused => return Err(Error::Plan("fused handled above".into())),
    });
    out.push(mix_slices_glsl(shape, v.slices(shape), mode));
    Ok(out)
}

/// Work buffers of a second-round rig: those of round one plus the chunk
/// partials of the up-projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buffers2 {
    /// The buffers of round one (`pool` is the pool of the variant's
    /// layout).
    pub b: ExpertBuffers,
    /// Chunk partials, `stage * top_k * chunks * hidden` words.
    pub uppart: BufferId,
}

/// Sizes in words of the buffers the kernels guard their stores with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits2 {
    /// Hidden values.
    pub hidden: u32,
    /// Masks.
    pub mask: u32,
    /// Partial sums.
    pub part: u32,
    /// Outputs.
    pub y: u32,
    /// Chunk partials.
    pub uppart: u32,
}

fn pcw(pairs: &[(usize, u32)]) -> [u32; PC_WORDS] {
    let mut pc = [0u32; PC_WORDS];
    for (i, v) in pairs {
        pc[*i] = *v;
    }
    pc
}

impl V2 {
    /// Steps of one pass with the table set at word `tbase`.
    pub fn steps(
        &self,
        lim: Limits2,
        shape: ExpertShape,
        b: &Buffers2,
        t: &Tables,
        tbase: u32,
    ) -> Vec<Step> {
        let items = t.items.len() as u32;
        let e = &b.b;
        if self.down == Down2::Fused {
            let mo = tbase + Tables::mix_offset(shape, t.stage);
            return vec![
                Step::Dispatch(Dispatch {
                    kernel: 0,
                    buffers: [e.ctl, e.pool, e.x, e.part, e.mask, e.tables],
                    pc: pcw(&[
                        (1, tbase),
                        (3, 0),
                        (4, 0),
                        (5, shape.latent),
                        (10, lim.part),
                    ]),
                    grid: [shape.hidden / TILE, items, 1],
                }),
                Step::Barrier,
                Step::Dispatch(Dispatch {
                    kernel: 1,
                    buffers: [e.ctl, e.tables, e.part, e.y, e.y, e.y],
                    pc: pcw(&[(1, mo), (2, 0), (3, 0), (4, lim.y)]),
                    grid: [shape.latent.div_ceil(64), t.live, 1],
                }),
            ];
        }
        let mask_words = t.stage * shape.top_k * shape.mask_words();
        let mo = tbase + Tables::mix_offset(shape, t.stage);
        let mut steps = vec![
            Step::Fill {
                buffer: e.mask,
                word: 0,
                words: u64::from(mask_words),
                value: 0,
            },
            Step::Barrier,
        ];
        let up_pc = pcw(&[
            (1, tbase),
            (4, 0),
            (5, shape.latent),
            (6, 0),
            (7, 0),
            (8, lim.hidden),
            (9, lim.mask),
            (10, lim.uppart),
        ]);
        let (up_grid, up_out) = match self.up {
            Up2::Std | Up2::Lane { .. } | Up2::K4 { .. } => (shape.hidden.div_ceil(TILE), e.hidden),
            Up2::C32 => (shape.hidden / GROUP * tv::chunks(shape), b.uppart),
            Up2::T64Chunk => (shape.hidden / TILE * tv::chunks(shape), b.uppart),
        };
        steps.push(Step::Dispatch(Dispatch {
            kernel: 0,
            buffers: [e.ctl, e.pool, e.x, up_out, e.mask, e.tables],
            pc: up_pc,
            grid: [up_grid, items, 1],
        }));
        steps.push(Step::Barrier);
        let mut k = 1;
        if self.has_finish() {
            steps.push(Step::Dispatch(Dispatch {
                kernel: 1,
                buffers: [e.ctl, b.uppart, e.x, e.hidden, e.mask, e.tables],
                pc: up_pc,
                grid: [shape.hidden.div_ceil(64), items, 1],
            }));
            steps.push(Step::Barrier);
            k = 2;
        }
        steps.push(Step::Dispatch(Dispatch {
            kernel: k,
            buffers: [e.ctl, e.pool, e.hidden, e.part, e.mask, e.tables],
            pc: pcw(&[(1, tbase), (2, 0), (3, 0), (4, 0), (5, lim.part)]),
            grid: [
                shape.w2_col_words().div_ceil(DOWN_LS),
                items,
                self.slices(shape),
            ],
        }));
        steps.push(Step::Barrier);
        steps.push(Step::Dispatch(Dispatch {
            kernel: k + 1,
            buffers: [e.ctl, e.tables, e.part, e.y, e.y, e.y],
            pc: pcw(&[(1, mo), (2, 0), (3, 0), (4, lim.y)]),
            grid: [shape.latent.div_ceil(64), t.live, 1],
        }));
        steps
    }

    /// Replays the buffer indices of dispatch `d` of [`V2::steps`] on the
    /// host, from the kernel formulas and the uploaded tables.
    pub fn spans(&self, shape: ExpertShape, d: &Dispatch, t: &Tables, ctl_words: u64) -> Vec<Span> {
        let r = u64::from(t.stage);
        let (l, h) = (u64::from(shape.latent), u64::from(shape.hidden));
        let nkq = u64::from(tv::chunks(shape));
        let slices = u64::from(self.slices(shape));
        let mut out = vec![Span::read(0, 0, ctl_words)];
        let fin = u64::from(self.has_finish());
        let kind = d.kernel as u64;
        let fused = self.down == Down2::Fused;
        let (up, finish, down, mix) = if fused {
            (false, false, false, kind == 1)
        } else {
            (
                kind == 0,
                fin == 1 && kind == 1,
                kind == 1 + fin,
                kind == 2 + fin,
            )
        };
        if mix {
            let rec = 2 + 2 * u64::from(shape.top_k);
            let mo_local = Tables::mix_offset(shape, t.stage) as usize;
            for row in 0..u64::from(d.grid[1]) {
                let mb = u64::from(d.pc[1]) + row * rec;
                out.push(Span::read(1, mb, mb + rec));
                let local = mo_local + (row * rec) as usize;
                let count = t.words.get(local).copied().unwrap_or(0).min(shape.top_k);
                for kk in 0..count as usize {
                    let sk = u64::from(t.words[local + 2 + 2 * kk]);
                    let z0 = u64::from(d.pc[2]) + sk * slices * l;
                    out.push(Span::read(2, z0, z0 + slices * l));
                }
                let y0 = u64::from(d.pc[3]) + row * l;
                out.push(Span::write(3, y0, y0 + l));
            }
            return out;
        }
        for (i, it) in t.items.iter().enumerate().take(d.grid[1] as usize) {
            let tb = u64::from(d.pc[1]) + i as u64 * u64::from(ITEM_WORDS);
            out.push(Span::read(5, tb, tb + 4 + r));
            let m = it.rows.len() as u64;
            let slot = u64::from(it.slot);
            let rec = it.record;
            let mask0 = i as u64 * u64::from(shape.mask_words());
            if fused {
                out.push(Span::read(1, rec, rec + u64::from(shape.record_words())));
                for n in 0..r {
                    let row = u64::from(it.rows[(n as usize).min(it.rows.len() - 1)]);
                    let x0 = u64::from(d.pc[4]) + row * u64::from(d.pc[5]);
                    out.push(Span::read(2, x0, x0 + l));
                }
                for n in 0..m {
                    let z0 = u64::from(d.pc[3]) + (slot + n) * slices * l;
                    out.push(Span::write(3, z0, z0 + slices * l));
                }
            } else if up {
                out.push(Span::read(1, rec, rec + u64::from(shape.w2_code_offset())));
                for n in 0..r {
                    let row = u64::from(it.rows[(n as usize).min(it.rows.len() - 1)]);
                    let x0 = u64::from(d.pc[4]) + row * u64::from(d.pc[5]);
                    out.push(Span::read(2, x0, x0 + l));
                }
                for n in 0..m {
                    if self.has_finish() {
                        let p0 = u64::from(d.pc[6]) + (slot + n) * nkq * h;
                        out.push(Span::write(3, p0, p0 + nkq * h));
                    } else {
                        let h0 = u64::from(d.pc[6]) + (slot + n) * h;
                        out.push(Span::write(3, h0, h0 + h));
                    }
                }
                if !self.has_finish() {
                    out.push(Span::write(
                        4,
                        u64::from(d.pc[7]) + mask0,
                        u64::from(d.pc[7]) + mask0 + u64::from(shape.mask_words()),
                    ));
                }
            } else if finish {
                for n in 0..m {
                    let p0 = (slot + n) * nkq * h;
                    out.push(Span::read(1, p0, p0 + nkq * h));
                    let h0 = u64::from(d.pc[6]) + (slot + n) * h;
                    out.push(Span::write(3, h0, h0 + h));
                }
                out.push(Span::write(
                    4,
                    u64::from(d.pc[7]) + mask0,
                    u64::from(d.pc[7]) + mask0 + u64::from(shape.mask_words()),
                ));
            } else if down {
                out.push(Span::read(
                    1,
                    rec + u64::from(shape.w2_code_offset()),
                    rec + u64::from(shape.record_words()),
                ));
                for n in 0..r {
                    let s0 = u64::from(d.pc[2]) + (slot + n.min(m - 1)) * h;
                    out.push(Span::read(2, s0, s0 + h));
                }
                out.push(Span::read(
                    4,
                    u64::from(d.pc[4]) + mask0,
                    u64::from(d.pc[4]) + mask0 + u64::from(shape.mask_words()),
                ));
                for n in 0..m {
                    let z0 = u64::from(d.pc[3]) + (slot + n) * slices * l;
                    out.push(Span::write(3, z0, z0 + slices * l));
                }
            }
        }
        out
    }
}
