//! Third-round variants of the dense row product `y = W x` for the packed
//! integer formats (4, 5, 6 and 8 bits with the 8-bit block scale) and FP8,
//! all with the order of summation of the standard kernel.
//!
//! The standard kernel ([`KernelKey::Dense`]) gives every matrix row `L`
//! lanes (the plan's lanes per row: 64, or 32 for the GDP output
//! projection); lane `q` sums the blocks `q, q + L, ...` in ascending order,
//! each block as four vector lanes over its eight column quads, then
//! `(x + y) + (z + w)`, times the block scale, added to the lane sum; the
//! lane sums meet in a tree (`l += l + s` for `s = L/2 .. 1`). Every variant
//! here keeps exactly that, so it returns the bits of the standard kernel
//! (checked against [`moe_twin::format::dense_reference`]). What changes:
//!
//! * the **decoder** of the element codes: the standard one, a signed
//!   bitfield extract per element ([`Dec::Bfe`]), or word-wise unpacking
//!   ([`Dec::Word`]: the sign bits of a whole word flipped at once, then
//!   bytes or bit fields turned into floats without an integer conversion);
//! * **tiles**: `G` consecutive matrix rows per row group, so one load of an
//!   activation vector serves `G` rows;
//! * **activations** read from the buffer, once per workgroup into shared
//!   memory ([`Act::Lds`]), or once per workgroup into registers
//!   ([`Act::Reg`]: lane `q` always works on the same blocks);
//! * activations column-major (`rowvec`: the rows of a column as the
//!   components of a vector);
//! * the **tree** by subgroup shuffles instead of shared memory and
//!   barriers;
//! * **persistent** workgroups that loop over the tiles;
//! * **compact slots**: a matrix with fewer blocks per row than `L` leaves
//!   the slots `nblk..L` at zero in the standard kernel; the variants give a
//!   row only the next power of two of lanes and add the zeros of the
//!   skipped tree steps explicitly (`v + 0.0`, which is what the standard
//!   tree does), so two rows of 768 columns share a wave;
//! * the **layout**: row records padded to 64 bytes ([`DenseV3::pad`]);
//! * **fused read**: the RMSNorm of the residual streams that precedes the
//!   product in every sublayer, computed by every workgroup into shared
//!   memory, with the order of operations of the read kernel
//!   ([`crate::trunkgen::TrunkKey::Read`]); one kernel and one barrier less.
//!
//! Bindings: 0 control, 1 weights, 2 activations (`vec4`), 3 outputs
//! (`float`), 4 streams and read parameters (`float`, fused read only).
//! Push constants: p1 matrix rows, p2 weight base, p4 x base, p5 x row
//! stride, p6 y base, p7 y row stride, p9 y buffer limit, p10 live rows,
//! p11 stream base, p12 stream stride per row, p13 read parameter base
//! (`S` factors, then `d` gains), p15 the bits of `+0.0` (all in words).

use crate::device::BufferId;
use crate::error::{Error, Result};
use crate::kernelgen::{
    Code, DECODE_FUNCTIONS, DenseKey, KernelKey, RowPlan, WeightFormat, decoder, stage_ok,
};
use crate::variant::rig::{Dispatch, KernelSrc, Mode, Span, def, head};
use std::fmt::Write as _;

/// Lanes per workgroup of every variant.
pub const LS: u32 = 64;
/// Workgroups of a persistent dispatch (at most; fewer if there are fewer tiles).
pub const PERSIST_GROUPS: u32 = 640;
/// Shared memory a variant may use for activations (bytes).
pub const LDS_X_LIMIT: u32 = 48 << 10;
/// Activation floats a lane may hold in registers ([`Act::Reg`]).
pub const REG_X_LIMIT: u32 = 64;
/// Residual streams of the fused read.
pub const FUSED_STREAMS: u32 = 3;
/// RMSNorm epsilon of the fused read (the model's).
pub const FUSED_EPS: f32 = 1e-5;

/// Decoder of the element codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dec {
    /// The standard decoder of [`crate::kernelgen`].
    Std,
    /// One signed bitfield extract per element (integers only).
    Bfe,
    /// Word-wise: sign bits of a word flipped at once, bytes or fields to
    /// floats without an integer conversion.
    Word,
}

/// Where the activations come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Act {
    /// From the buffer at every use (as the standard kernel).
    Global,
    /// Once per workgroup into shared memory.
    Lds,
    /// Once per workgroup into registers (persistent workgroups).
    Reg,
}

/// A generated variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gen {
    /// Matrix rows per row group and tile (0: chosen from the row stage).
    pub g: u32,
    /// Decoder.
    pub dec: Dec,
    /// Activations column-major.
    pub rowvec: bool,
    /// Tree steps inside a subgroup by shuffles.
    pub shuffle: bool,
    /// Persistent workgroups.
    pub persist: bool,
    /// Activation source.
    pub act: Act,
    /// Row records padded to 64 bytes.
    pub pad: bool,
    /// RMSNorm of the residual streams fused in front of the product.
    pub fused_read: bool,
}

/// A dense variant of the third round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenseV3 {
    /// The standard kernel with the matrix's plan.
    Std,
    /// A generated variant.
    Gen(Gen),
}

const BASE: Gen = Gen {
    g: 1,
    dec: Dec::Std,
    rowvec: false,
    shuffle: false,
    persist: false,
    act: Act::Global,
    pad: false,
    fused_read: false,
};

impl DenseV3 {
    /// The variants of the search, standard first.
    pub fn catalogue() -> Vec<(&'static str, DenseV3)> {
        let v = |g: Gen| DenseV3::Gen(g);
        vec![
            ("std", DenseV3::Std),
            ("mirror", v(BASE)),
            (
                "bfe",
                v(Gen {
                    dec: Dec::Bfe,
                    ..BASE
                }),
            ),
            (
                "word",
                v(Gen {
                    dec: Dec::Word,
                    ..BASE
                }),
            ),
            (
                "shfl",
                v(Gen {
                    shuffle: true,
                    ..BASE
                }),
            ),
            ("tile2", v(Gen { g: 2, ..BASE })),
            ("tile4", v(Gen { g: 4, ..BASE })),
            (
                "tile4-word",
                v(Gen {
                    g: 4,
                    dec: Dec::Word,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "rowvec",
                v(Gen {
                    g: 0,
                    rowvec: true,
                    ..BASE
                }),
            ),
            (
                "rowvec-word",
                v(Gen {
                    g: 0,
                    rowvec: true,
                    dec: Dec::Word,
                    shuffle: true,
                    ..BASE
                }),
            ),
            ("pad64", v(Gen { pad: true, ..BASE })),
            (
                "persist-xlds",
                v(Gen {
                    persist: true,
                    act: Act::Lds,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "persist-xlds-t4w",
                v(Gen {
                    g: 4,
                    dec: Dec::Word,
                    persist: true,
                    act: Act::Lds,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "persist-xreg",
                v(Gen {
                    persist: true,
                    act: Act::Reg,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "persist-rowvec-lds",
                v(Gen {
                    g: 0,
                    rowvec: true,
                    dec: Dec::Word,
                    persist: true,
                    act: Act::Lds,
                    shuffle: true,
                    ..BASE
                }),
            ),
            // Round 2: the bitfield decoder in the tilings.
            (
                "tile4-bfe",
                v(Gen {
                    g: 4,
                    dec: Dec::Bfe,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "rowvec-bfe",
                v(Gen {
                    g: 0,
                    rowvec: true,
                    dec: Dec::Bfe,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "rowvec-g4-bfe",
                v(Gen {
                    g: 4,
                    rowvec: true,
                    dec: Dec::Bfe,
                    shuffle: true,
                    ..BASE
                }),
            ),
            (
                "fused-read",
                v(Gen {
                    g: 2,
                    dec: Dec::Word,
                    persist: true,
                    act: Act::Lds,
                    shuffle: true,
                    fused_read: true,
                    ..BASE
                }),
            ),
        ]
    }

    /// The generated parameters, if any.
    pub fn params(self) -> Option<Gen> {
        match self {
            DenseV3::Std => None,
            DenseV3::Gen(g) => Some(g),
        }
    }

    /// Whether the variant reads the activations column-major.
    pub fn rowvec(self) -> bool {
        self.params().is_some_and(|g| g.rowvec)
    }

    /// Whether the variant computes the read of the streams itself.
    pub fn fused_read(self) -> bool {
        self.params().is_some_and(|g| g.fused_read)
    }

    /// Whether the variant reads row records padded to 64 bytes.
    pub fn pad(self) -> bool {
        self.params().is_some_and(|g| g.pad)
    }

    /// Whether the variant has the probe modes (the standard kernel has not).
    pub fn has_probes(self) -> bool {
        !matches!(self, DenseV3::Std)
    }
}

/// A dense matrix shape with the plan its standard kernel uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Form {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns (multiple of 32).
    pub cols: u32,
    /// Plan of the standard kernel (its lanes per row fix the summation).
    pub plan: RowPlan,
}

impl Form {
    /// Blocks of 32 columns per row.
    pub fn nblk(&self) -> u32 {
        self.cols / 32
    }
    /// Lanes per matrix row of the standard kernel.
    pub fn lanes(&self) -> u32 {
        self.plan.lanes_per_row()
    }
    /// Words of one row record (unpadded).
    pub fn row_words(&self) -> u32 {
        self.format.row_words(self.cols)
    }
    /// Words between two rows in the layout of `v`.
    pub fn row_stride(&self, v: DenseV3) -> u32 {
        if v.pad() {
            self.row_words().next_multiple_of(16)
        } else {
            self.row_words()
        }
    }
    /// Words of the whole matrix in the layout of `v`.
    pub fn matrix_words(&self, v: DenseV3) -> u64 {
        u64::from(self.row_stride(v)) * u64::from(self.rows)
    }
    /// Lanes a row gets in the variants: the plan's, or the next power of
    /// two of the blocks if that is fewer (compact slots).
    pub fn compact_lanes(&self) -> u32 {
        let l = self.lanes();
        if self.nblk() < l {
            self.nblk().next_power_of_two().max(1)
        } else {
            l
        }
    }
    /// Blocks per lane (the most any lane has).
    pub fn blocks_per_lane(&self) -> u32 {
        self.nblk().div_ceil(self.lanes())
    }
    /// Short text form.
    pub fn name(&self) -> String {
        format!(
            "{}x{}-{}-l{}",
            self.rows,
            self.cols,
            self.format.name(),
            self.lanes()
        )
    }
}

/// Activation vectors per column in the column-major layout.
pub fn rowvec_width(rows: u32) -> u32 {
    rows.div_ceil(4)
}

/// Matrix rows per row group for row stage `rows` (`g = 0`: as many as
/// keep the accumulators of a block at 64 registers, as in round 1).
pub fn rows_per_group(g: &Gen, rows: u32) -> u32 {
    if g.g != 0 {
        return g.g;
    }
    let r = if g.rowvec { rows.max(4) } else { rows };
    (16 / r).clamp(1, 8)
}

/// Geometry of a generated variant on a form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Lanes per row group (compact).
    pub lc: u32,
    /// Row groups per workgroup.
    pub rg: u32,
    /// Matrix rows per row group and tile.
    pub g: u32,
    /// Matrix rows per tile.
    pub tile_rows: u32,
    /// Tiles of the matrix.
    pub tiles: u32,
}

/// The geometry, or why the variant does not apply to the form and stage.
pub fn geometry(g: &Gen, f: &Form, rows: u32) -> Result<Geometry> {
    stage_ok(rows)?;
    let lc = f.compact_lanes();
    if !(1..=LS).contains(&lc) || !LS.is_multiple_of(lc) {
        return Err(Error::Plan(format!("{} lanes per row", lc)));
    }
    let gg = rows_per_group(g, rows);
    if !(1..=8).contains(&gg) {
        return Err(Error::Plan(format!("{gg} matrix rows per row group")));
    }
    if g.dec == Dec::Bfe && !matches!(f.format.code, Code::Int(_)) {
        return Err(Error::Plan("the bitfield decoder is for integers".into()));
    }
    if g.dec == Dec::Word && !matches!(f.format.code, Code::Int(_) | Code::Fp8) {
        return Err(Error::Plan(
            "the word decoder is for integers and FP8".into(),
        ));
    }
    let nv = if g.rowvec { rowvec_width(rows) } else { 0 };
    let x_bytes = if g.rowvec {
        f.cols * nv * 16
    } else {
        rows * f.cols * 4
    };
    match g.act {
        Act::Lds if x_bytes > LDS_X_LIMIT => {
            return Err(Error::Plan(format!(
                "{x_bytes} bytes of activations exceed the shared-memory limit"
            )));
        }
        Act::Reg if g.rowvec || !g.persist => {
            return Err(Error::Plan(
                "activations in registers need persistent row-major tiles".into(),
            ));
        }
        Act::Reg if f.blocks_per_lane() * 32 * rows > REG_X_LIMIT => {
            return Err(Error::Plan(format!(
                "{} activation floats per lane exceed the register limit",
                f.blocks_per_lane() * 32 * rows
            )));
        }
        _ => {}
    }
    if g.fused_read && (g.act != Act::Lds || g.rowvec || !f.cols.is_multiple_of(LS)) {
        return Err(Error::Plan(
            "the fused read needs row-major activations in shared memory".into(),
        ));
    }
    let rg = LS / lc;
    let tile_rows = rg * gg;
    Ok(Geometry {
        lc,
        rg,
        g: gg,
        tile_rows,
        tiles: f.rows.div_ceil(tile_rows),
    })
}

/// Bits that flip the sign bit of every field of a block word (the word
/// decoder of the 5- and 6-bit formats works per field instead).
fn word_decoder(format: WeightFormat) -> String {
    match format.code {
        Code::Int(8) => r#"
// Four signed bytes: flipping the sign bits gives value + 128 per byte; the
// bytes convert to floats directly.
vec4 i8_word(uint w) {
    uint u = w ^ 0x80808080u;
    return vec4(float(u & 255u), float((u >> 8u) & 255u), float((u >> 16u) & 255u), float(u >> 24u)) - vec4(128.0);
}
#undef DEC4
#define DEC4(o, j) i8_word(blk[(o) + (j)])
"#
        .into(),
        Code::Int(4) => r#"
// Four signed nibbles (half `h` of the word): flipping the sign bits gives
// value + 8; nibbles 0 and 2 and nibbles 1 and 3 land in separate bytes.
vec4 i4_word(uint w, uint h) {
    uint u = (w ^ 0x88888888u) >> (h * 16u);
    uint lo = u & 0x0F0Fu;
    uint hi = (u >> 4u) & 0x0F0Fu;
    return vec4(float(lo & 255u), float(hi & 255u), float(lo >> 8u), float(hi >> 8u)) - vec4(8.0);
}
#undef DEC4
#define DEC4(o, j) i4_word(blk[(o) + ((j) >> 1u)], (j) & 1u)
"#
        .into(),
        Code::Int(b) => {
            let bias = 8_388_608u32 + (1u32 << (b - 1));
            format!(
                r#"
// Field `i` with its sign bit flipped (value + 2^(BITS-1)), inserted into
// the mantissa of 2^23: the float minus 2^23 + 2^(BITS-1) is the value.
float imag_at(uint o, uint i) {{
    uint p = i * BITS;
    uint wi = o + (p >> 5u);
    uint s = p & 31u;
    uint v = blk[wi] >> s;
    if (s + BITS > 32u) v |= blk[wi + 1u] << (32u - s);
    v ^= (1u << (BITS - 1u));
    return uintBitsToFloat(bitfieldInsert(0x4B000000u, v, 0, int(BITS))) - {bias}.0;
}}
#undef DEC4
#define DEC4(o, j) vec4(imag_at(o, 4u * (j)), imag_at(o, 4u * (j) + 1u), imag_at(o, 4u * (j) + 2u), imag_at(o, 4u * (j) + 3u))
"#
            )
        }
        Code::Fp8 => r#"
// FP8-E4M3 codes through binary16: the sign, exponent and mantissa bits of
// a code in a half float give the element times 2^-8 (subnormals included);
// times 256 is exact. Bytes 0 and 2, 1 and 3 convert as pairs.
vec4 fp8_x4_word(uint w) {
    uint a = w & 0x00FF00FFu;
    uint b = (w >> 8u) & 0x00FF00FFu;
    vec2 pa = unpackHalf2x16(((a << 8u) & 0x80008000u) | ((a << 7u) & 0x3F803F80u)) * 256.0;
    vec2 pb = unpackHalf2x16(((b << 8u) & 0x80008000u) | ((b << 7u) & 0x3F803F80u)) * 256.0;
    return vec4(pa.x, pb.x, pa.y, pb.y);
}
#undef DEC4
#define DEC4(o, j) fp8_x4_word(blk[(o) + (j)])
"#
        .into(),
        _ => String::new(),
    }
}

pub(crate) const BFE_DECODER: &str = r#"
// Element i of a block: a signed bitfield of BITS bits at bit i * BITS of
// the block's little-endian bit stream.
float ibfe_at(uint o, uint i) {
    uint p = i * BITS;
    uint wi = o + (p >> 5u);
    uint s = p & 31u;
    if (s + BITS <= 32u) return float(bitfieldExtract(int(blk[wi]), int(s), int(BITS)));
    uint v = (blk[wi] >> s) | (blk[wi + 1u] << (32u - s));
    return float(bitfieldExtract(int(v), 0, int(BITS)));
}
#undef DEC4
#define DEC4(o, j) vec4(ibfe_at(o, 4u * (j)), ibfe_at(o, 4u * (j) + 1u), ibfe_at(o, 4u * (j) + 2u), ibfe_at(o, 4u * (j) + 3u))
"#;

/// The kernel of a variant on a form for row stage `rows`.
pub fn kernel(v: DenseV3, f: &Form, rows: u32, mode: Mode) -> Result<KernelSrc> {
    f.format.check()?;
    stage_ok(rows)?;
    if f.cols == 0 || !f.cols.is_multiple_of(32) {
        return Err(Error::Plan(format!(
            "columns {} must be a positive multiple of 32",
            f.cols
        )));
    }
    let DenseV3::Gen(g) = v else {
        if mode != Mode::Full {
            return Err(Error::Plan(
                "the standard kernel has no probe modes; use the mirror variant".into(),
            ));
        }
        let key = KernelKey::Dense(DenseKey {
            format: f.format,
            cols: f.cols,
            rows,
            plan: f.plan,
            strict: true,
        });
        return Ok(KernelSrc {
            id: key.id(),
            glsl: key.glsl()?,
        });
    };
    let geo = geometry(&g, f, rows)?;
    let dec = match g.dec {
        Dec::Std => "",
        Dec::Bfe => "-bfe",
        Dec::Word => "-word",
    };
    let act = match g.act {
        Act::Global => "",
        Act::Lds => "-xlds",
        Act::Reg => "-xreg",
    };
    let id = format!(
        "variant3/dense/{}/c{}/r{rows}/l{}-lc{}-g{}{dec}{act}{}{}{}{}{}/{}",
        f.format.name(),
        f.cols,
        f.lanes(),
        geo.lc,
        geo.g,
        if g.rowvec { "-rowvec" } else { "" },
        if g.shuffle { "-shfl" } else { "" },
        if g.persist { "-persist" } else { "" },
        if g.pad { "-pad64" } else { "" },
        if g.fused_read { "-fusedread" } else { "" },
        mode.name()
    );
    let ext: &[&str] = if g.shuffle {
        &[
            "GL_KHR_shader_subgroup_basic",
            "GL_KHR_shader_subgroup_shuffle_relative",
        ]
    } else {
        &[]
    };
    let mut s = head(&id, LS, mode, ext);
    def(&mut s, "R", rows);
    def(&mut s, "G", geo.g);
    def(&mut s, "GR", geo.g * rows);
    def(&mut s, "L", f.lanes());
    def(&mut s, "LC", geo.lc);
    def(&mut s, "TR", geo.tile_rows);
    def(&mut s, "NBLK", f.nblk());
    def(&mut s, "NBL", f.blocks_per_lane());
    def(&mut s, "NB8", f.cols / 4);
    def(&mut s, "COLS", f.cols);
    def(&mut s, "BITS", f.format.bits());
    def(&mut s, "CODE_WORDS", f.format.code_words(f.cols));
    def(&mut s, "ROW_STRIDE", f.row_stride(v));
    def(&mut s, "AHEAD", geo.g);
    def(&mut s, "SHUFFLE", u32::from(g.shuffle));
    def(&mut s, "ROWVEC", u32::from(g.rowvec));
    def(&mut s, "NV", rowvec_width(rows));
    def(
        &mut s,
        "XMODE",
        match g.act {
            Act::Global => 0,
            Act::Lds => 1,
            Act::Reg => 2,
        },
    );
    def(&mut s, "PERSIST", u32::from(g.persist));
    def(&mut s, "FUSED", u32::from(g.fused_read));
    if g.fused_read {
        def(&mut s, "DMODEL", f.cols);
        def(&mut s, "NSTREAMS", FUSED_STREAMS);
        let _ = writeln!(
            s,
            "#define M_EPS uintBitsToFloat(0x{:08x}u)",
            FUSED_EPS.to_bits()
        );
        let _ = writeln!(
            s,
            "#define M_INV_D uintBitsToFloat(0x{:08x}u)",
            (1.0 / f.cols as f32).to_bits()
        );
    }
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y[]; } Y;
#if FUSED == 1
layout(std430, set = 0, binding = 4) readonly buffer B4 { float f[]; } SP;
#endif
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(f.format));
    match g.dec {
        Dec::Std => {}
        Dec::Bfe => s.push_str(BFE_DECODER),
        Dec::Word => s.push_str(&word_decoder(f.format)),
    }
    if g.fused_read {
        s.push_str(&crate::mathfn::glsl());
    }
    s.push_str(BODY);
    Ok(KernelSrc { id, glsl: s })
}

const BODY: &str = r#"
#if XMODE == 1
#if ROWVEC == 1
shared vec4 xs[COLS * NV];
#else
shared vec4 xs[R * NB8];
#endif
#endif
shared float sh[LS * GR];

#if ROWVEC == 0
#if XMODE == 0
#define XLOAD(n, k, j, i) X.x[xb[n] + (k) * 8u + (j)]
#elif XMODE == 1
#define XLOAD(n, k, j, i) xs[(n) * NB8 + (k) * 8u + (j)]
#else
#define XLOAD(n, k, j, i) xr[((i) * R + (n)) * 8u + (j)]
#endif
#else
#if XMODE == 0
#define XCOL(c, vv) X.x[xc + (c) * NV + (vv)]
#else
#define XCOL(c, vv) xs[(c) * NV + (vv)]
#endif
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint grp = lane / LC;
    uint q = lane % LC;
    uint nrows = pc.p[1];
    uint m = max(pc.p[10], 1u);
#if MODE == 1
    return;
#endif
#if ROWVEC == 0
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
#else
    uint xc = pc.p[4] >> 2u;
#endif
#if FUSED == 1
    // The read of the streams: mix_i = ((0 + f_0 x_0i) + f_1 x_1i) + ...,
    // lane l sums mix_i^2 over i = l, l + 64, ..., the tree over the 64
    // lanes, scale = rsqrt(total * (1/d) + eps), a_i = (mix_i * scale) * g_i:
    // the operations of the read kernel, so `a` has its bits.
    for (uint n = 0u; n < R; n++) {
        uint sb = pc.p[11] + min(n, m - 1u) * pc.p[12];
        PREC float a2 = 0.0;
        for (uint i = lane; i < DMODEL; i += LS) {
            PREC float mixv = 0.0;
            for (uint s = 0u; s < NSTREAMS; s++) {
                PREC float t = SP.f[pc.p[13] + s] * SP.f[sb + s * DMODEL + i];
                mixv += t;
            }
            xs[n * NB8 + (i >> 2u)][i & 3u] = mixv;
            PREC float sq = mixv * mixv;
            a2 += sq;
        }
        barrier();
        sh[lane] = a2;
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) sh[lane] += sh[lane + s];
            barrier();
        }
        PREC float mean = sh[0] * M_INV_D;
        PREC float ms = mean + M_EPS;
        float scale = det_rsqrt(ms);
        for (uint i = lane; i < DMODEL; i += LS) {
            PREC float v = xs[n * NB8 + (i >> 2u)][i & 3u] * scale;
            PREC float o = v * SP.f[pc.p[13] + NSTREAMS + i];
            xs[n * NB8 + (i >> 2u)][i & 3u] = o;
        }
        barrier();
    }
#elif XMODE == 1
#if ROWVEC == 0
    for (uint i = lane; i < R * NB8; i += LS) {
        uint n = i / NB8;
        xs[i] = X.x[((pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u) + (i - n * NB8)];
    }
#else
    for (uint i = lane; i < COLS * NV; i += LS) xs[i] = X.x[xc + i];
#endif
    barrier();
#endif
#if XMODE == 2
    // Lane q works on the blocks q, q + L, ... of every row: their
    // activations are loaded once.
    vec4 xr[NBL * R * 8];
    for (uint i = 0u; i < NBL; i++) {
        uint k = min(q + i * L, NBLK - 1u);
        for (uint n = 0u; n < R; n++) {
            for (uint j = 0u; j < 8u; j++) xr[(i * R + n) * 8u + j] = X.x[xb[n] + k * 8u + j];
        }
    }
#endif
    uint sink = 0u;
    uint tiles = (nrows + TR - 1u) / TR;
#if PERSIST == 1
    for (uint tile = gl_WorkGroupID.x; tile < tiles; tile += gl_NumWorkGroups.x) {
#else
    {
        uint tile = gl_WorkGroupID.x;
#endif
        uint r0 = tile * TR + grp * G;
        PREC float acc[GR];
        for (uint e = 0u; e < GR; e++) acc[e] = 0.0;
        for (uint i = 0u; i < NBL; i++) {
            uint k = q + i * L;
            if (k < NBLK) {
                for (uint g = 0u; g < G; g++) {
                    // Rows past the end recompute the last row; never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_STRIDE;
                    for (uint w = 0u; w < BITS; w++) blk[g * BITS + w] = LOADW(cb + k * BITS + w);
                }
#if MODE == 2
                for (uint e = 0u; e < G * BITS; e++) sink ^= blk[e];
#else
#if ROWVEC == 0
                PREC vec4 t[GR];
                for (uint e = 0u; e < GR; e++) t[e] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {
                    vec4 xv[R];
                    for (uint n = 0u; n < R; n++) xv[n] = XLOAD(n, k, j, i);
                    for (uint g = 0u; g < G; g++) {
                        vec4 v = DEC4(g * BITS, j);
                        for (uint n = 0u; n < R; n++) {
                            PREC vec4 prod = v * xv[n];
                            t[g * R + n] += prod;
                        }
                    }
                }
                for (uint g = 0u; g < G; g++) {
                    float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_STRIDE + CODE_WORDS, k);
                    for (uint n = 0u; n < R; n++) {
                        PREC float s01 = t[g * R + n].x + t[g * R + n].y;
                        PREC float s23 = t[g * R + n].z + t[g * R + n].w;
                        PREC float blocksum = s01 + s23;
                        PREC float scaled = sc * blocksum;
                        acc[g * R + n] += scaled;
                    }
                }
#else
                // Column-major activations: tv[(g * 4 + c) * NV + vv] sums the
                // columns of class c (column mod 4) for rows 4 vv .. 4 vv + 3.
                PREC vec4 tv[G * 4 * NV];
                for (uint e = 0u; e < G * 4u * NV; e++) tv[e] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {
                    for (uint g = 0u; g < G; g++) {
                        vec4 v = DEC4(g * BITS, j);
                        for (uint c = 0u; c < 4u; c++) {
                            uint col = k * 32u + j * 4u + c;
                            for (uint vv = 0u; vv < NV; vv++) {
                                // The scalar is widened before it multiplies a vector.
                                PREC vec4 prod = vec4(v[c]) * XCOL(col, vv);
                                tv[(g * 4u + c) * NV + vv] += prod;
                            }
                        }
                    }
                }
                for (uint g = 0u; g < G; g++) {
                    float sc = BLOCK_SCALE(pc.p[2] + min(r0 + g, nrows - 1u) * ROW_STRIDE + CODE_WORDS, k);
                    for (uint vv = 0u; vv < NV; vv++) {
                        PREC vec4 s01 = tv[(g * 4u) * NV + vv] + tv[(g * 4u + 1u) * NV + vv];
                        PREC vec4 s23 = tv[(g * 4u + 2u) * NV + vv] + tv[(g * 4u + 3u) * NV + vv];
                        PREC vec4 blocksum = s01 + s23;
                        PREC vec4 scaled = vec4(sc) * blocksum;
                        for (uint cmp = 0u; cmp < 4u; cmp++) {
                            uint n = 4u * vv + cmp;
                            if (n < R) acc[g * R + n] += scaled[cmp];
                        }
                    }
                }
#endif
#endif
            }
        }
#if MODE != 2
        // Slots LC .. L-1 hold +0.0 in the standard kernel: the tree steps
        // that would add them add +0.0 here.
        PREC float red[GR];
        for (uint e = 0u; e < GR; e++) red[e] = acc[e];
#if LC < L
        float zero = uintBitsToFloat(pc.p[15]);
        for (uint s = L >> 1u; s >= LC; s >>= 1u) {
            for (uint e = 0u; e < GR; e++) {
                PREC float z = red[e] + zero;
                red[e] = z;
            }
        }
#endif
        for (uint s = LC >> 1u; s > 0u; s >>= 1u) {
#if SHUFFLE == 1
            if (s < gl_SubgroupSize) {
                for (uint e = 0u; e < GR; e++) {
                    float o = subgroupShuffleDown(red[e], s);
                    if (q < s) {
                        PREC float z = red[e] + o;
                        red[e] = z;
                    }
                }
                continue;
            }
#endif
            barrier();
            for (uint e = 0u; e < GR; e++) sh[lane * GR + e] = red[e];
            barrier();
            if (q < s) {
                for (uint e = 0u; e < GR; e++) {
                    PREC float z = red[e] + sh[(lane + s) * GR + e];
                    red[e] = z;
                }
            }
        }
        if (q == 0u) {
            for (uint g = 0u; g < G; g++) {
                uint row = r0 + g;
                if (row >= nrows) break;
                for (uint n = 0u; n < R; n++) {
                    if (n < m) {
                        uint at = pc.p[6] + n * pc.p[7] + row;
                        if (at < pc.p[9]) Y.y[at] = red[g * R + n];
                    }
                }
            }
        }
#endif
    }
#if MODE == 2
    if (sink == SINK_MARK && pc.p[9] > 0u) Y.y[pc.p[6]] = 0.0;
#endif
}
"#;

/// Push constants and grid of one product over the first `rows` rows of a
/// form (`rows <= f.rows`).
#[allow(clippy::too_many_arguments)]
pub fn dispatch(
    v: DenseV3,
    f: &Form,
    stage: u32,
    rows: u32,
    live: u32,
    bufs: [BufferId; 5],
    w_base: u32,
    y_limit: u32,
) -> Result<Dispatch> {
    let [ctl, w, x, y, sp] = bufs;
    let mut pc = [0u32; crate::device::PC_WORDS];
    pc[1] = rows;
    pc[2] = w_base;
    pc[4] = 0;
    pc[5] = if v.rowvec() {
        4 * rowvec_width(stage)
    } else {
        f.cols
    };
    pc[6] = 0;
    pc[7] = rows;
    pc[9] = y_limit;
    pc[10] = live;
    pc[15] = 0f32.to_bits();
    let grid = match v {
        DenseV3::Std => [f.plan.grid_width, rows.div_ceil(f.plan.rows_per_unit()), 1],
        DenseV3::Gen(g) => {
            let mut sub = *f;
            sub.rows = rows;
            let geo = geometry(&g, &sub, stage)?;
            let groups = if g.persist {
                geo.tiles.min(PERSIST_GROUPS)
            } else {
                geo.tiles
            };
            [groups.max(1), 1, 1]
        }
    };
    Ok(Dispatch {
        kernel: 0,
        buffers: [ctl, w, x, y, sp, y],
        pc,
        grid,
    })
}

/// Sets the stream push constants of a fused read: stream base, stride per
/// row and parameter base (words of binding 4).
pub fn set_streams(d: &mut Dispatch, base: u32, stride: u32, params: u32) {
    d.pc[11] = base;
    d.pc[12] = stride;
    d.pc[13] = params;
}

/// Replays the buffer indices of a dispatch on the host.
pub fn spans(
    v: DenseV3,
    f: &Form,
    stage: u32,
    live: u32,
    d: &Dispatch,
    ctl_words: u64,
) -> Vec<Span> {
    let rows = u64::from(d.pc[1]);
    let live = u64::from(live.max(1));
    let mut out = vec![Span::read(0, 0, ctl_words)];
    let w0 = u64::from(d.pc[2]);
    // Every lane reads blocks and scales of rows below `rows` (tiles clamp,
    // the standard kernel tests its row); the last row ends with its record.
    let stride = u64::from(f.row_stride(v));
    out.push(Span::read(
        1,
        w0,
        w0 + (rows.max(1) - 1) * stride + u64::from(f.row_words()),
    ));
    let x0 = u64::from(d.pc[4]);
    if !v.fused_read() {
        let x_words = if v.rowvec() {
            u64::from(f.cols) * 4 * u64::from(rowvec_width(stage))
        } else {
            (u64::from(stage).min(live) - 1) * u64::from(d.pc[5]) + u64::from(f.cols)
        };
        out.push(Span::read(2, x0, x0 + x_words));
    } else {
        let s0 = u64::from(d.pc[11]);
        out.push(Span::read(
            4,
            s0,
            s0 + (u64::from(stage).min(live) - 1) * u64::from(d.pc[12])
                + u64::from(FUSED_STREAMS) * u64::from(f.cols),
        ));
        let p0 = u64::from(d.pc[13]);
        out.push(Span::read(
            4,
            p0,
            p0 + u64::from(FUSED_STREAMS) + u64::from(f.cols),
        ));
    }
    let y0 = u64::from(d.pc[6]);
    out.push(Span::write(
        3,
        y0,
        y0 + (live - 1) * u64::from(d.pc[7]) + rows,
    ));
    out
}

/// The row records of `words` (a matrix of `f`) in the layout of `v`.
pub fn relayout(v: DenseV3, f: &Form, words: &[u32]) -> Vec<u32> {
    if !v.pad() {
        return words.to_vec();
    }
    let rw = f.row_words() as usize;
    let st = f.row_stride(v) as usize;
    let mut out = vec![0u32; st * f.rows as usize];
    for (r, rec) in words.chunks_exact(rw).enumerate() {
        out[r * st..r * st + rw].copy_from_slice(rec);
    }
    out
}

/// Shared memory of a generated variant (bytes), to compare with the
/// device's limit.
pub fn shared_bytes(v: DenseV3, f: &Form, rows: u32) -> u32 {
    let Some(g) = v.params() else {
        return LS * rows * 4;
    };
    let gg = rows_per_group(&g, rows);
    let x = match g.act {
        Act::Lds if g.rowvec => f.cols * rowvec_width(rows) * 16,
        Act::Lds => rows * f.cols * 4,
        _ => 0,
    };
    x + LS * gg * rows * 4
}

/// The share of the lane slots of the standard plan that hold a block.
pub fn lane_use(f: &Form) -> f64 {
    let l = f.lanes() as f64;
    let nbl = f.blocks_per_lane() as f64;
    f.nblk() as f64 / (l * nbl)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(bits: u8, rows: u32, cols: u32, plan: RowPlan) -> Form {
        Form {
            format: WeightFormat::int_e4m4(bits),
            rows,
            cols,
            plan,
        }
    }

    #[test]
    fn every_variant_generates_where_it_applies() {
        let wo_plan = RowPlan {
            local_size: 64,
            group_rows: 2,
            grid_width: 8,
            stagger: 0,
            ahead: 1,
        };
        let forms = [
            form(4, 18528, 3072, RowPlan::WIDE),
            form(6, 3072, 1536, wo_plan),
            form(5, 3072, 768, RowPlan::WIDE),
            form(8, 512, 3072, RowPlan::WIDE),
            Form {
                format: WeightFormat::FP8,
                rows: 4096,
                cols: 3072,
                plan: RowPlan::WIDE,
            },
        ];
        // Two names may give the same kernel (then with the same source).
        let mut ids = std::collections::HashMap::new();
        for f in &forms {
            for (name, v) in DenseV3::catalogue() {
                for r in [1, 2, 4, 8] {
                    for mode in Mode::ALL {
                        match kernel(v, f, r, mode) {
                            Ok(k) => {
                                assert!(k.glsl.contains(&k.id), "{name}");
                                let prev = ids.insert(k.id.clone(), k.glsl.clone());
                                assert!(prev.is_none_or(|g| g == k.glsl), "duplicate {}", k.id);
                            }
                            Err(e) => {
                                // Only documented refusals.
                                let t = e.to_string();
                                assert!(
                                    t.contains("probe")
                                        || t.contains("limit")
                                        || t.contains("integers")
                                        || t.contains("persistent")
                                        || t.contains("fused"),
                                    "{name} {}: {t}",
                                    f.name()
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(ids.len() > 200, "{} kernels", ids.len());
    }

    #[test]
    fn compact_lanes_and_geometry() {
        let f = form(5, 3072, 768, RowPlan::WIDE);
        assert_eq!(f.compact_lanes(), 32);
        let g = geometry(&BASE, &f, 1).unwrap();
        assert_eq!((g.lc, g.rg, g.tile_rows, g.tiles), (32, 2, 2, 1536));
        let f = form(4, 18528, 3072, RowPlan::WIDE);
        assert_eq!(f.compact_lanes(), 64);
        assert_eq!(f.blocks_per_lane(), 2);
        assert!((lane_use(&f) - 0.75).abs() < 1e-9);
        assert_eq!(f.row_stride(DenseV3::Gen(Gen { pad: true, ..BASE })), 416);
    }
}
