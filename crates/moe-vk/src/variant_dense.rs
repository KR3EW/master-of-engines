//! Variants of the dense row product `y = W x` for several activation rows
//! (trunk matrices, the projections of the GDP mixer).
//!
//! All variants read the row records of [`crate::pack`] and keep the lane
//! split of the standard plan [`RowPlan::WIDE`]: 64 lanes per matrix row,
//! lane `q` sums blocks `q, q + 64, ...`, then the tree over the 64 lane
//! sums. What changes is how much work one workgroup does and how the
//! activations travel:
//!
//! * `tile`: a workgroup computes `G` consecutive matrix rows; every
//!   activation vector a lane loads serves `G` rows (the standard kernel
//!   loads it once per matrix row). Same bits as the standard kernel.
//! * `tile-shuffle`: as `tile`, the last five steps of the tree by subgroup
//!   shuffles instead of shared memory and barriers. Same bits.
//! * `tile-rowvec`: as `tile`, with the activations stored column-major, the
//!   rows of one column as vector components. Same bits.
//! * `tile-fma`: as `tile` with fused multiply-adds: a new order of rounding
//!   with its twin [`moe_twin::variant::dense_fma`].
//!
//! Bindings: 1 weights, 2 activations (`vec4`), 3 outputs (`float`).
//! Push constants: p1 matrix rows, p2 weight base, p4 x base, p5 x row
//! stride, p6 y base, p7 y row stride, p9 y buffer limit, p10 live rows
//! (all in words; p8 is the first row of the standard kernel and stays 0). Grid `(ceil(rows / G), 1, 1)`.

use crate::device::BufferId;
use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, DenseKey, KernelKey, RowPlan, WeightFormat, decoder};
use crate::variant::rig::{Dispatch, KernelSrc, Mode, Span, def, head};

/// Lanes per matrix row (the standard plan).
pub const LANES: u32 = 64;

/// A dense variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenseVariant {
    /// The standard kernel ([`KernelKey::Dense`] with [`RowPlan::WIDE`]).
    Std,
    /// `G` matrix rows per workgroup.
    Tile {
        /// Matrix rows per workgroup (0: chosen from the row stage).
        g: u32,
        /// Tree steps below 32 by subgroup shuffles.
        shuffle: bool,
        /// Activations column-major.
        rowvec: bool,
        /// Fused multiply-adds (new order of rounding).
        fma: bool,
        /// FP8 codes four at a time through binary16 (same bits; FP8 only).
        word: bool,
        /// Integer codes by one signed bitfield extract per element (same
        /// bits; integer formats only).
        bfe: bool,
        /// Pipeline with subgroups of 32 lanes where the device offers the
        /// choice (same bits: the trees run in shared memory; not with
        /// shuffles).
        w32: bool,
    },
}

impl DenseVariant {
    /// The variants of the search, standard first.
    pub fn catalogue() -> Vec<(&'static str, DenseVariant)> {
        let tile = |g, shuffle, rowvec, fma| DenseVariant::Tile {
            g,
            shuffle,
            rowvec,
            fma,
            word: false,
            bfe: false,
            w32: false,
        };
        let bfe = |g, rowvec| DenseVariant::Tile {
            g,
            shuffle: false,
            rowvec,
            fma: false,
            word: false,
            bfe: true,
            w32: false,
        };
        let word = |g| DenseVariant::Tile {
            g,
            shuffle: false,
            rowvec: false,
            fma: false,
            word: true,
            bfe: false,
            w32: false,
        };
        vec![
            ("std", DenseVariant::Std),
            ("mirror", tile(1, false, false, false)),
            ("tile", tile(0, false, false, false)),
            ("tile2", tile(2, false, false, false)),
            ("tile4", tile(4, false, false, false)),
            ("tile-shuffle", tile(0, true, false, false)),
            ("tile-rowvec", tile(0, false, true, false)),
            ("tile-fma", tile(0, false, false, true)),
            ("mirror-word", word(1)),
            ("tile-word", word(0)),
            ("mirror-bfe", bfe(1, false)),
            ("tile2-bfe", bfe(2, false)),
            ("tile4-bfe", bfe(4, false)),
            ("tile-rowvec-bfe", bfe(0, true)),
            ("rowvec-g4-bfe", bfe(4, true)),
        ]
    }

    /// Variants of the model's products only: a wave of 32 lanes takes two or
    /// four matrix rows, a workgroup two waves ([`crate::trunkgen::wave_tile`]).
    pub fn waves() -> Vec<(&'static str, DenseVariant)> {
        let wave = |g: u32| DenseVariant::Tile {
            g: 2 * g,
            shuffle: true,
            rowvec: false,
            fma: false,
            word: false,
            bfe: true,
            w32: false,
        };
        vec![("wave2", wave(2)), ("wave4", wave(4))]
    }

    /// Matrix rows per workgroup for row stage `rows`: as many as keep the
    /// accumulators of a block at 64 registers per lane (`G * R <= 16`).
    pub fn rows_per_group(self, rows: u32) -> u32 {
        match self {
            DenseVariant::Std => 1,
            DenseVariant::Tile { g: 0, rowvec, .. } => {
                // Column-major activations pad the rows to vectors of four.
                let r = if rowvec { rows.max(4) } else { rows };
                (16 / r).clamp(1, 8)
            }
            DenseVariant::Tile { g, .. } => g,
        }
    }

    /// Whether the variant returns the bits of the standard kernel.
    pub fn same_bits_as_standard(self) -> bool {
        !matches!(self, DenseVariant::Tile { fma: true, .. })
    }

    /// Whether the variant reads the activations column-major.
    pub fn rowvec(self) -> bool {
        matches!(self, DenseVariant::Tile { rowvec: true, .. })
    }

    /// Whether the variant needs subgroups of at least 32 lanes.
    pub fn needs_subgroup_32(self) -> bool {
        matches!(self, DenseVariant::Tile { shuffle: true, .. })
    }

    /// What the variant needs from the device: the tree steps below 32 by
    /// shuffles need subgroups of at least 32 lanes.
    pub fn requires(self) -> crate::requires::Requires {
        if self.needs_subgroup_32() {
            crate::requires::Requires {
                min_subgroup: 32,
                subgroup_ops: if crate::trunkgen::wave_tile::is_wave(self) {
                    crate::requires::ops::BASIC | crate::requires::ops::SHUFFLE
                } else {
                    crate::requires::ops::SHUFFLE_RELATIVE
                },
                shared_bytes: 0,
            }
        } else {
            crate::requires::Requires::NONE
        }
    }
}

/// Activation vectors per column in the column-major layout (rows padded to
/// a multiple of four).
pub fn rowvec_width(rows: u32) -> u32 {
    rows.div_ceil(4)
}

/// The kernel of a variant.
pub fn kernel(
    v: DenseVariant,
    format: WeightFormat,
    cols: u32,
    rows: u32,
    mode: Mode,
) -> Result<KernelSrc> {
    format.check()?;
    crate::kernelgen::stage_ok(rows)?;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(Error::Plan(format!(
            "columns {cols} must be a positive multiple of 32"
        )));
    }
    let DenseVariant::Tile {
        shuffle,
        rowvec,
        fma,
        word,
        ..
    } = v
    else {
        if mode != Mode::Full {
            return Err(Error::Plan(
                "the standard kernel has no probe modes; use the mirror variant".into(),
            ));
        }
        let key = KernelKey::Dense(DenseKey {
            format,
            cols,
            rows,
            plan: RowPlan::WIDE,
            strict: true,
        });
        return Ok(KernelSrc {
            id: key.id(),
            glsl: key.glsl()?,
        });
    };
    if word && format != WeightFormat::FP8 {
        return Err(Error::Plan("the word decoder is for FP8 weights".into()));
    }
    if matches!(
        v,
        DenseVariant::Tile { bfe: true, .. } | DenseVariant::Tile { w32: true, .. }
    ) {
        return Err(Error::Plan(
            "the search rig of the first round has no bitfield decoder and no subgroup size; the model's product kernels do".into(),
        ));
    }
    let g = v.rows_per_group(rows);
    if !(1..=8).contains(&g) {
        return Err(Error::Plan(format!(
            "{g} matrix rows per workgroup (1..=8)"
        )));
    }
    let id = format!(
        "variant/dense-tile/{}/c{cols}/r{rows}/g{g}{}{}{}{}/{}",
        format.name(),
        if shuffle { "-shuffle" } else { "" },
        if rowvec { "-rowvec" } else { "" },
        if fma { "-fma" } else { "" },
        if word { "-word" } else { "" },
        mode.name()
    );
    let ext: &[&str] = if shuffle {
        &["GL_KHR_shader_subgroup_shuffle_relative"]
    } else {
        &[]
    };
    let mut s = head(&id, LANES, mode, ext);
    def(&mut s, "R", rows);
    def(&mut s, "G", g);
    def(&mut s, "GR", g * rows);
    def(&mut s, "NBLK", cols / 32);
    def(&mut s, "BITS", format.bits());
    def(&mut s, "CODE_WORDS", format.code_words(cols));
    def(&mut s, "ROW_WORDS", format.row_words(cols));
    // The decoder's block buffer holds `BITS * AHEAD` words: one block per
    // matrix row of the group.
    def(&mut s, "AHEAD", g);
    def(&mut s, "SHUFFLE", u32::from(shuffle));
    def(&mut s, "ROWVEC", u32::from(rowvec));
    def(&mut s, "NV", rowvec_width(rows));
    def(&mut s, "FMA", u32::from(fma));
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y[]; } Y;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    if word {
        s.push_str(FP8_WORD);
    }
    s.push_str(BODY);
    Ok(KernelSrc { id, glsl: s })
}

/// FP8-E4M3 codes through binary16: sign, exponent and mantissa bits of a
/// code placed into a half float give the element times `2^-8` (subnormal
/// codes included); the product with 256 is exact. Bytes 0 and 2, 1 and 3
/// are converted as pairs. Replaces the decoder's `DEC4`.
pub(crate) const FP8_WORD: &str = r#"
vec4 fp8_x4_word(uint w) {
    uint a = w & 0x00FF00FFu;
    uint b = (w >> 8u) & 0x00FF00FFu;
    vec2 pa = unpackHalf2x16(((a << 8u) & 0x80008000u) | ((a << 7u) & 0x3F803F80u)) * 256.0;
    vec2 pb = unpackHalf2x16(((b << 8u) & 0x80008000u) | ((b << 7u) & 0x3F803F80u)) * 256.0;
    return vec4(pa.x, pb.x, pa.y, pb.y);
}
#undef DEC4
#define DEC4(o, j) fp8_x4_word(blk[(o) + (j)])
"#;

const BODY: &str = r#"
shared float sh[LS * GR];

void main() {
    uint q = gl_LocalInvocationID.x;
    uint r0 = gl_WorkGroupID.x * G;
    uint nrows = pc.p[1];
    uint m = max(pc.p[10], 1u);
#if MODE == 1
    return;
#endif
    PREC float acc[GR];
    for (uint e = 0u; e < GR; e++) acc[e] = 0.0;
#if ROWVEC == 0
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
#else
    uint xc = pc.p[4] >> 2u;
#endif
    uint sink = 0u;
    for (uint k = q; k < NBLK; k += LS) {
        for (uint g = 0u; g < G; g++) {
            // Rows past the end of the matrix recompute its last row; their
            // results are never stored.
            uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
            for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = LOADW(cb + k * BITS + i);
        }
#if MODE == 2
        for (uint i = 0u; i < G * BITS; i++) sink ^= blk[i];
#else
#if ROWVEC == 0
        PREC vec4 t[GR];
        for (uint e = 0u; e < GR; e++) t[e] = vec4(0.0);
        for (uint j = 0u; j < 8u; j++) {
            vec4 xv[R];
            for (uint n = 0u; n < R; n++) xv[n] = X.x[xb[n] + k * 8u + j];
            for (uint g = 0u; g < G; g++) {
                vec4 v = DEC4(g * BITS, j);
                for (uint n = 0u; n < R; n++) {
#if FMA == 1
                    t[g * R + n] = fma(v, xv[n], t[g * R + n]);
#else
                    PREC vec4 prod = v * xv[n];
                    t[g * R + n] += prod;
#endif
                }
            }
        }
        for (uint g = 0u; g < G; g++) {
            float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS + CODE_WORDS, k);
            for (uint n = 0u; n < R; n++) {
                PREC float s01 = t[g * R + n].x + t[g * R + n].y;
                PREC float s23 = t[g * R + n].z + t[g * R + n].w;
                PREC float blocksum = s01 + s23;
#if FMA == 1
                acc[g * R + n] = fma(sc, blocksum, acc[g * R + n]);
#else
                PREC float scaled = sc * blocksum;
                acc[g * R + n] += scaled;
#endif
            }
        }
#else
        // Column-major activations: X[c * NV + v] holds rows 4v .. 4v + 3 of
        // column c. tv[(g * 4 + i) * NV + v] sums the columns c = i mod 4.
        PREC vec4 tv[G * 4 * NV];
        for (uint e = 0u; e < G * 4u * NV; e++) tv[e] = vec4(0.0);
        for (uint j = 0u; j < 8u; j++) {
            for (uint g = 0u; g < G; g++) {
                vec4 v = DEC4(g * BITS, j);
                for (uint i = 0u; i < 4u; i++) {
                    uint c = k * 32u + j * 4u + i;
                    for (uint vv = 0u; vv < NV; vv++) {
                        // The scalar is widened before it multiplies a vector.
                        PREC vec4 prod = vec4(v[i]) * X.x[xc + c * NV + vv];
                        tv[(g * 4u + i) * NV + vv] += prod;
                    }
                }
            }
        }
        for (uint g = 0u; g < G; g++) {
            float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS + CODE_WORDS, k);
            for (uint vv = 0u; vv < NV; vv++) {
                PREC vec4 s01 = tv[(g * 4u) * NV + vv] + tv[(g * 4u + 1u) * NV + vv];
                PREC vec4 s23 = tv[(g * 4u + 2u) * NV + vv] + tv[(g * 4u + 3u) * NV + vv];
                PREC vec4 blocksum = s01 + s23;
                PREC vec4 scaled = sc * blocksum;
                for (uint cmp = 0u; cmp < 4u; cmp++) {
                    uint n = 4u * vv + cmp;
                    if (n < R) acc[g * R + n] += scaled[cmp];
                }
            }
        }
#endif
#endif
    }
#if MODE == 2
    if (sink != SINK_MARK) return;
#endif
    for (uint e = 0u; e < GR; e++) sh[q * GR + e] = acc[e];
    barrier();
#if SHUFFLE == 1
    // Step 32 through shared memory, then 16 .. 1 by shuffles: lane li < s
    // adds lane li + s, exactly as the tree below. Lanes 0..31 lie in one
    // subgroup of at least 32 lanes.
    PREC float v[GR];
    for (uint e = 0u; e < GR; e++) v[e] = (q < 32u) ? sh[q * GR + e] + sh[(q + 32u) * GR + e] : 0.0;
    for (uint s = 16u; s > 0u; s >>= 1u) {
        for (uint e = 0u; e < GR; e++) {
            float o = subgroupShuffleDown(v[e], s);
            if (q < s) v[e] = v[e] + o;
        }
    }
    if (q != 0u) return;
    for (uint e = 0u; e < GR; e++) sh[e] = v[e];
#else
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (q < s) {
            for (uint e = 0u; e < GR; e++) sh[q * GR + e] += sh[(q + s) * GR + e];
        }
        barrier();
    }
    if (q != 0u) return;
#endif
    for (uint g = 0u; g < G; g++) {
        uint row = r0 + g;
        if (row >= nrows) break;
        for (uint n = 0u; n < R; n++) {
            if (n < m) {
                uint at = pc.p[6] + n * pc.p[7] + row;
                if (at < pc.p[9]) Y.y[at] = sh[g * R + n];
            }
        }
    }
}
"#;

/// Push constants and grid of one product over a whole matrix.
#[allow(clippy::too_many_arguments)]
pub fn dispatch(
    v: DenseVariant,
    stage: u32,
    rows: u32,
    cols: u32,
    live: u32,
    bufs: [BufferId; 4],
    w_base: u32,
    y_limit: u32,
) -> Dispatch {
    let [ctl, w, x, y] = bufs;
    let mut pc = [0u32; crate::device::PC_WORDS];
    pc[1] = rows;
    pc[2] = w_base;
    pc[4] = 0;
    pc[5] = if v.rowvec() {
        4 * rowvec_width(stage)
    } else {
        cols
    };
    pc[6] = 0;
    pc[7] = rows;
    pc[9] = y_limit;
    pc[10] = live;
    let grid = match v {
        DenseVariant::Std => {
            let plan = RowPlan::WIDE;
            [plan.grid_width, rows.div_ceil(plan.rows_per_unit()), 1]
        }
        DenseVariant::Tile { .. } => [rows.div_ceil(v.rows_per_group(stage)), 1, 1],
    };
    Dispatch {
        kernel: 0,
        buffers: [ctl, w, x, y, y, y],
        pc,
        grid,
    }
}

/// Replays the buffer indices of a dense dispatch on the host.
pub fn spans(
    v: DenseVariant,
    format: WeightFormat,
    stage: u32,
    cols: u32,
    live: u32,
    d: &Dispatch,
    ctl_words: u64,
) -> Vec<Span> {
    let rows = u64::from(d.pc[1]);
    let row_words = u64::from(format.row_words(cols));
    let live = u64::from(live.max(1));
    let mut out = vec![Span::read(0, 0, ctl_words)];
    let w0 = u64::from(d.pc[2]);
    // Every lane reads blocks of rows below `rows` (the tiles clamp, the
    // standard kernel tests its row), scales included.
    out.push(Span::read(1, w0, w0 + rows * row_words));
    let x0 = u64::from(d.pc[4]);
    let x_words = if v.rowvec() {
        u64::from(cols) * 4 * u64::from(rowvec_width(stage))
    } else {
        (u64::from(stage).min(live) - 1) * u64::from(d.pc[5]) + u64::from(cols)
    };
    out.push(Span::read(2, x0, x0 + x_words));
    let y0 = u64::from(d.pc[6]);
    let y_rows = match v {
        // The standard kernel writes rows of whole units of 16.
        DenseVariant::Std => rows.min(u64::from(d.grid[0]) * u64::from(d.grid[1])),
        DenseVariant::Tile { .. } => rows,
    };
    out.push(Span::write(
        3,
        y0,
        y0 + (live - 1) * u64::from(d.pc[7]) + y_rows,
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_sizes_keep_the_accumulators_bounded() {
        let t = DenseVariant::Tile {
            g: 0,
            shuffle: false,
            rowvec: false,
            fma: false,
            word: false,
            bfe: false,
            w32: false,
        };
        assert_eq!(t.rows_per_group(1), 8);
        assert_eq!(t.rows_per_group(2), 8);
        assert_eq!(t.rows_per_group(4), 4);
        assert_eq!(t.rows_per_group(8), 2);
        for (_, v) in DenseVariant::catalogue() {
            // The bitfield decoder lives in the model's product kernels only.
            if matches!(v, DenseVariant::Tile { bfe: true, .. }) {
                assert!(kernel(v, WeightFormat::int(5), 3072, 1, Mode::Full).is_err());
                continue;
            }
            for r in [1, 2, 4, 8] {
                let k = kernel(v, WeightFormat::FP8, 3072, r, Mode::Full).unwrap();
                assert!(k.glsl.contains(&k.id));
            }
        }
    }
}
