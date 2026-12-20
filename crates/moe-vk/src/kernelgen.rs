//! Kernel generator: GLSL compute kernels assembled from building blocks.
//!
//! Nothing here is written per format and shape. A kernel is the
//! concatenation of
//!
//! * a header with the plan parameters and shape as inserted constants,
//! * a **format decoder** (FP8-E4M3, integers of 2..8 bits, MXFP4 computed
//!   from the bit fields without a table, BF16), all on the same storage
//!   scheme: 32 columns per block, `BITS` 32-bit words per block,
//! * a **block scale** reader (none, E8M0 exponent byte, F32),
//! * a **product skeleton**: `row product` (matrix times `R` activation rows,
//!   lanes interleaved over the blocks of a matrix row with a tree reduction,
//!   or one lane per matrix row) or `column product` (column-major matrix,
//!   one lane per eight output elements, optional skipping of zero columns),
//! * an epilogue (plain store, or squared ReLU with tanh clamp plus a bit mask
//!   of non-zero results).
//!
//! Every kernel is identified by its [`KernelKey`]; the key's text form is
//! the cache key for SPIR-V and pipelines.
//!
//! Numerical contract: the order of summation depends only on format, shape,
//! `local_size` and `group_rows`. It does not depend on the row stage `R`, on
//! the stagger, on the read-ahead or on which other rows share a pass, so a
//! row yields the same bits alone and in any bundle.

use crate::error::{Error, Result};
use std::fmt::Write as _;

/// How a weight element is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Code {
    /// FP8-E4M3, one byte per element.
    Fp8,
    /// Two's-complement integer of the given width (2..=8 bits), packed
    /// LSB-first into the words of a block.
    Int(u8),
    /// MXFP4: sign plus E2M1 magnitude, four bits per element.
    Mxfp4,
    /// bfloat16, two elements per word.
    Bf16,
}

/// How the scale of a 32-column block is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scale {
    /// No scale.
    None,
    /// One exponent byte per block: `2^(e - 127)`.
    E8m0,
    /// One `f32` per block.
    F32,
}

/// Element code plus block scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightFormat {
    /// Element code.
    pub code: Code,
    /// Block scale.
    pub scale: Scale,
}

impl WeightFormat {
    /// FP8-E4M3 with a power-of-two block scale (trunk, `exact` tier).
    pub const FP8: WeightFormat = WeightFormat {
        code: Code::Fp8,
        scale: Scale::E8m0,
    };
    /// MXFP4 as shipped for the routed experts.
    pub const MXFP4: WeightFormat = WeightFormat {
        code: Code::Mxfp4,
        scale: Scale::E8m0,
    };
    /// BF16 as stored.
    pub const BF16: WeightFormat = WeightFormat {
        code: Code::Bf16,
        scale: Scale::None,
    };

    /// Integer of `bits` bits with an `f32` block scale.
    pub const fn int(bits: u8) -> WeightFormat {
        WeightFormat {
            code: Code::Int(bits),
            scale: Scale::F32,
        }
    }

    /// Bits per element, which is also the number of words per 32-column block.
    pub fn bits(&self) -> u32 {
        match self.code {
            Code::Fp8 => 8,
            Code::Int(b) => u32::from(b),
            Code::Mxfp4 => 4,
            Code::Bf16 => 16,
        }
    }

    /// Code words per matrix row.
    pub fn code_words(&self, cols: u32) -> u32 {
        cols / 32 * self.bits()
    }

    /// Scale words per matrix row.
    pub fn scale_words(&self, cols: u32) -> u32 {
        match self.scale {
            Scale::None => 0,
            Scale::E8m0 => (cols / 32).div_ceil(4),
            Scale::F32 => cols / 32,
        }
    }

    /// Words of one row record: codes followed by the scales of that row.
    pub fn row_words(&self, cols: u32) -> u32 {
        self.code_words(cols) + self.scale_words(cols)
    }

    /// Short name used in kernel keys.
    pub fn name(&self) -> String {
        let code = match self.code {
            Code::Fp8 => "fp8".to_string(),
            Code::Int(b) => format!("i{b}"),
            Code::Mxfp4 => "mxfp4".to_string(),
            Code::Bf16 => "bf16".to_string(),
        };
        let scale = match self.scale {
            Scale::None => "",
            Scale::E8m0 => "-e8m0",
            Scale::F32 => "-f32",
        };
        format!("{code}{scale}")
    }

    pub(crate) fn check(&self) -> Result<()> {
        match self.code {
            Code::Int(b) if !(2..=8).contains(&b) => {
                Err(Error::Plan(format!("integer width {b} not in 2..=8")))
            }
            _ => Ok(()),
        }
    }
}

/// Plan parameters of a row product. These are what the tuner varies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowPlan {
    /// Lanes per workgroup (power of two).
    pub local_size: u32,
    /// Matrix rows per workgroup (power of two, at most `local_size`). The
    /// lanes of a group are divided evenly among its rows.
    pub group_rows: u32,
    /// Workgroups per unit along x (the tiling of the dispatch grid).
    pub grid_width: u32,
    /// Stagger: lane `l` of matrix row `r` starts at block
    /// `(l + r * stagger) mod lanes_per_row`. Changes which lane reads which
    /// address, not the summation.
    pub stagger: u32,
    /// Blocks a lane loads before it starts multiplying (1..=4).
    pub ahead: u32,
}

impl RowPlan {
    /// Default plan for wide rows: one row per workgroup of 64 lanes.
    pub const WIDE: RowPlan = RowPlan {
        local_size: 64,
        group_rows: 1,
        grid_width: 16,
        stagger: 0,
        ahead: 1,
    };

    /// Lanes that share one matrix row.
    pub fn lanes_per_row(&self) -> u32 {
        self.local_size / self.group_rows
    }

    /// Matrix rows one unit (one step along y) covers.
    pub fn rows_per_unit(&self) -> u32 {
        self.grid_width * self.group_rows
    }

    pub(crate) fn check(&self) -> Result<()> {
        let pow2 = |v: u32| v.is_power_of_two();
        if !pow2(self.local_size) || !(8..=256).contains(&self.local_size) {
            return Err(Error::Plan(format!(
                "local_size {} must be a power of two in 8..=256",
                self.local_size
            )));
        }
        if !pow2(self.group_rows) || self.group_rows > self.local_size {
            return Err(Error::Plan(format!(
                "group_rows {} must be a power of two up to local_size",
                self.group_rows
            )));
        }
        if self.grid_width == 0 || !(1..=4).contains(&self.ahead) {
            return Err(Error::Plan("grid_width >= 1 and ahead in 1..=4".into()));
        }
        Ok(())
    }

    pub(crate) fn name(&self) -> String {
        format!(
            "ls{}-gr{}-gw{}-st{}-ah{}",
            self.local_size, self.group_rows, self.grid_width, self.stagger, self.ahead
        )
    }
}

/// Dense product `y = W x` for up to `rows` activation rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DenseKey {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix columns (multiple of 32).
    pub cols: u32,
    /// Row stage `R`: 1, 2, 4 or 8 activation rows per pass.
    pub rows: u32,
    /// Plan parameters.
    pub plan: RowPlan,
    /// Forbid contraction and reassociation (`precise`).
    pub strict: bool,
}

/// Shape of a routed-expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertShape {
    /// Latent width `L` (768 in Mistral 5 Nano; multiple of 32).
    pub latent: u32,
    /// Expert hidden width (4096; multiple of 32).
    pub hidden: u32,
    /// Experts chosen per row (10).
    pub top_k: u32,
}

impl ExpertShape {
    /// Words of one `w1` row record (MXFP4 codes plus E8M0 scales).
    pub fn w1_row_words(&self) -> u32 {
        WeightFormat::MXFP4.row_words(self.latent)
    }
    /// Word offset of the column-major `w2` codes inside an expert record.
    pub fn w2_code_offset(&self) -> u32 {
        self.hidden * self.w1_row_words()
    }
    /// Words of one `w2` column (`latent` 4-bit codes).
    pub fn w2_col_words(&self) -> u32 {
        self.latent / 8
    }
    /// Word offset of the `w2` scales inside an expert record.
    pub fn w2_scale_offset(&self) -> u32 {
        self.w2_code_offset() + self.hidden * self.w2_col_words()
    }
    /// Words of the scales of one 32-column block of `w2` (one byte per output row).
    pub fn w2_scale_block_words(&self) -> u32 {
        self.latent / 4
    }
    /// Words of one expert record.
    pub fn record_words(&self) -> u32 {
        self.w2_scale_offset() + self.hidden / 32 * self.w2_scale_block_words()
    }
    /// Mask words per item (one bit per hidden unit).
    pub fn mask_words(&self) -> u32 {
        self.hidden / 32
    }
    fn check(&self) -> Result<()> {
        if !self.latent.is_multiple_of(32)
            || !self.hidden.is_multiple_of(32)
            || self.latent == 0
            || self.hidden == 0
        {
            return Err(Error::Plan("expert widths must be multiples of 32".into()));
        }
        if !(1..=32).contains(&self.top_k) {
            return Err(Error::Plan("top_k must be in 1..=32".into()));
        }
        Ok(())
    }
    fn name(&self) -> String {
        format!("l{}-h{}-k{}", self.latent, self.hidden, self.top_k)
    }
}

/// Words of one item record in the item table of the expert kernels:
/// record offset, row count, first slot, spare, then up to eight row indices.
pub const ITEM_WORDS: u32 = 16;

/// Identity of a generated kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelKey {
    /// Reads a word range and folds it into a checksum (first-touch pass).
    Touch {
        /// Lanes per workgroup.
        local_size: u32,
    },
    /// Dense product.
    Dense(DenseKey),
    /// Expert up-projection (`w1`, MXFP4) with squared ReLU, clamp and mask.
    ExpertUp {
        /// Shape of the block.
        shape: ExpertShape,
        /// Row stage.
        rows: u32,
        /// Lanes per workgroup.
        local_size: u32,
        /// Matrix rows per workgroup (`local_size` means one lane per row).
        group_rows: u32,
        /// Stagger of the lanes within a row (see [`RowPlan::stagger`]).
        stagger: u32,
        /// Blocks loaded ahead.
        ahead: u32,
        /// `precise` arithmetic.
        strict: bool,
    },
    /// Expert down-projection (`w2`, MXFP4, column-major).
    ExpertDown {
        /// Shape of the block.
        shape: ExpertShape,
        /// Row stage.
        rows: u32,
        /// Lanes per workgroup.
        local_size: u32,
        /// Skip columns whose intermediate value is zero in all rows.
        skip_zero: bool,
        /// `precise` arithmetic.
        strict: bool,
    },
    /// Weighted sum of the chosen experts per row.
    ExpertMix {
        /// Shape of the block.
        shape: ExpertShape,
        /// Lanes per workgroup.
        local_size: u32,
        /// `precise` arithmetic.
        strict: bool,
    },
}

/// Words one unit of the touch kernel reads.
pub const TOUCH_UNIT_WORDS: u32 = 16384;

pub(crate) fn stage_ok(rows: u32) -> Result<()> {
    if matches!(rows, 1 | 2 | 4 | 8) {
        Ok(())
    } else {
        Err(Error::Plan(format!("row stage {rows} is not 1, 2, 4 or 8")))
    }
}

/// Smallest row stage that holds `live` rows.
pub fn stage_for(live: u32) -> Result<u32> {
    [1, 2, 4, 8]
        .into_iter()
        .find(|s| *s >= live.max(1))
        .ok_or_else(|| Error::Range(format!("{live} rows exceed the largest row stage 8")))
}

impl KernelKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        let s = |strict: &bool| if *strict { "strict" } else { "fast" };
        match self {
            KernelKey::Touch { local_size } => format!("touch/ls{local_size}"),
            KernelKey::Dense(d) => format!(
                "dense/{}/c{}/r{}/{}/{}",
                d.format.name(),
                d.cols,
                d.rows,
                d.plan.name(),
                s(&d.strict)
            ),
            KernelKey::ExpertUp {
                shape,
                rows,
                local_size,
                group_rows,
                stagger,
                ahead,
                strict,
            } => format!(
                "expert-up/{}/r{rows}/ls{local_size}-gr{group_rows}-st{stagger}-ah{ahead}/{}",
                shape.name(),
                s(strict)
            ),
            KernelKey::ExpertDown {
                shape,
                rows,
                local_size,
                skip_zero,
                strict,
            } => format!(
                "expert-down/{}/r{rows}/ls{local_size}/{}/{}",
                shape.name(),
                if *skip_zero { "skip" } else { "dense" },
                s(strict)
            ),
            KernelKey::ExpertMix {
                shape,
                local_size,
                strict,
            } => format!("expert-mix/{}/ls{local_size}/{}", shape.name(), s(strict)),
        }
    }

    /// Workgroups along x of one unit.
    pub fn x_groups(&self) -> u32 {
        match self {
            KernelKey::Touch { .. } => 1,
            KernelKey::Dense(d) => d.plan.grid_width,
            KernelKey::ExpertUp {
                shape, group_rows, ..
            } => shape.hidden.div_ceil((*group_rows).max(1)),
            KernelKey::ExpertDown {
                shape, local_size, ..
            } => (shape.latent / 8).div_ceil(*local_size),
            KernelKey::ExpertMix {
                shape, local_size, ..
            } => shape.latent.div_ceil(*local_size),
        }
    }

    /// Generates the GLSL source of the kernel.
    pub fn glsl(&self) -> Result<String> {
        match self {
            KernelKey::Touch { local_size } => {
                let mut s = header(*local_size, true, &self.id());
                def(&mut s, "UNIT_WORDS", TOUCH_UNIT_WORDS);
                s.push_str(TOUCH_BODY);
                Ok(s)
            }
            KernelKey::Dense(d) => {
                d.format.check()?;
                d.plan.check()?;
                stage_ok(d.rows)?;
                if d.cols == 0 || d.cols % 32 != 0 {
                    return Err(Error::Plan(format!(
                        "columns {} must be a positive multiple of 32",
                        d.cols
                    )));
                }
                Ok(row_product(
                    &self.id(),
                    d.format,
                    d.cols,
                    d.rows,
                    d.plan,
                    d.strict,
                    None,
                ))
            }
            KernelKey::ExpertUp {
                shape,
                rows,
                local_size,
                group_rows,
                stagger,
                ahead,
                strict,
            } => {
                shape.check()?;
                stage_ok(*rows)?;
                let plan = RowPlan {
                    local_size: *local_size,
                    group_rows: *group_rows,
                    grid_width: shape.hidden.div_ceil((*group_rows).max(1)),
                    stagger: *stagger,
                    ahead: *ahead,
                };
                plan.check()?;
                Ok(row_product(
                    &self.id(),
                    WeightFormat::MXFP4,
                    shape.latent,
                    *rows,
                    plan,
                    *strict,
                    Some(*shape),
                ))
            }
            KernelKey::ExpertDown {
                shape,
                rows,
                local_size,
                skip_zero,
                strict,
            } => {
                shape.check()?;
                stage_ok(*rows)?;
                if !(8..=256).contains(local_size) {
                    return Err(Error::Plan("local_size must be in 8..=256".into()));
                }
                let mut s = header(*local_size, *strict, &self.id());
                def(&mut s, "R", *rows);
                def(&mut s, "LATENT", shape.latent);
                def(&mut s, "HIDDEN", shape.hidden);
                def(&mut s, "W2_CODES", shape.w2_code_offset());
                def(&mut s, "W2_SCALES", shape.w2_scale_offset());
                def(&mut s, "COL_WORDS", shape.w2_col_words());
                def(&mut s, "SBLK_WORDS", shape.w2_scale_block_words());
                def(&mut s, "MASK_WORDS", shape.mask_words());
                def(&mut s, "ITEM_WORDS", ITEM_WORDS);
                def(&mut s, "SKIP", u32::from(*skip_zero));
                s.push_str(DECODE_FUNCTIONS);
                s.push_str(COLUMN_PRODUCT_BODY);
                Ok(s)
            }
            KernelKey::ExpertMix {
                shape,
                local_size,
                strict,
            } => {
                shape.check()?;
                if !(8..=256).contains(local_size) {
                    return Err(Error::Plan("local_size must be in 8..=256".into()));
                }
                let mut s = header(*local_size, *strict, &self.id());
                def(&mut s, "LATENT", shape.latent);
                def(&mut s, "TOPK", shape.top_k);
                s.push_str(MIX_BODY);
                Ok(s)
            }
        }
    }
}

pub(crate) fn def(s: &mut String, name: &str, value: u32) {
    let _ = writeln!(s, "#define {name} {value}");
}

pub(crate) fn header(local_size: u32, strict: bool, id: &str) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "#version 450");
    let _ = writeln!(s, "// generated kernel: {id}");
    def(&mut s, "LS", local_size);
    let _ = writeln!(s, "#define PREC {}", if strict { "precise" } else { "" });
    s.push_str(COMMON);
    s
}

/// Shared declarations: local size, push constants, control slot.
const COMMON: &str = r#"
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
// Control buffer: one slot of 8 words per dispatch, written by the host for
// every pass: x, y, z workgroup counts, first unit, unit count, live rows.
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
#define SLOT (pc.p[0] * 8u)
#define FIRST CTL.c[SLOT + 3u]
#define COUNT CTL.c[SLOT + 4u]
#define LIVE CTL.c[SLOT + 5u]
"#;

/// Element decoders shared by all skeletons. Each returns four consecutive
/// elements from packed words; none uses a table.
pub(crate) const DECODE_FUNCTIONS: &str = r#"
// Four MXFP4 codes in the low 16 bits of w (element 0 in the lowest nibble).
// A code is sign (bit 3), two exponent bits, one mantissa bit; the float is
// assembled from the fields: exponent 0 gives 0 or 0.5, otherwise
// (1 + m/2) * 2^(e-1).
vec4 mxfp4_x4(uint w) {
    uvec4 c = (uvec4(w) >> uvec4(0u, 4u, 8u, 12u)) & 15u;
    uvec4 m = c & 1u;
    uvec4 e = (c >> 1u) & 3u;
    bvec4 sub = equal(e, uvec4(0u));
    uvec4 expo = mix(e + 126u, m * 126u, sub);
    uvec4 mant = mix(m, uvec4(0u), sub);
    return uintBitsToFloat(((c & 8u) << 28u) | (expo << 23u) | (mant << 22u));
}
// Four FP8-E4M3 codes, one per byte of w: (1 + m/8) * 2^(e-7), subnormal
// m/8 * 2^-6 for e = 0.
vec4 fp8_x4(uint w) {
    uvec4 c = (uvec4(w) >> uvec4(0u, 8u, 16u, 24u)) & 255u;
    uvec4 m = c & 7u;
    uvec4 e = (c >> 3u) & 15u;
    uvec4 normal = ((e + 120u) << 23u) | (m << 20u);
    uvec4 subn = floatBitsToUint(vec4(m) * 0.001953125);
    return uintBitsToFloat(mix(normal, subn, equal(e, uvec4(0u))) | ((c & 128u) << 24u));
}
// Four bfloat16 values from two words.
vec4 bf16_x4(uint w0, uint w1) {
    return uintBitsToFloat(uvec4(w0 << 16u, w0 & 0xFFFF0000u, w1 << 16u, w1 & 0xFFFF0000u));
}
// E8M0 exponent byte to its power of two (0 is 2^-127, a subnormal float).
float e8m0(uint e) {
    return uintBitsToFloat(e == 0u ? 0x00400000u : e << 23u);
}
vec4 e8m0_x4(uint w) {
    uvec4 e = (uvec4(w) >> uvec4(0u, 8u, 16u, 24u)) & 255u;
    return uintBitsToFloat(mix(e << 23u, uvec4(0x00400000u), equal(e, uvec4(0u))));
}
"#;

pub(crate) fn decoder(format: WeightFormat) -> String {
    let mut s = String::new();
    s.push_str("// Loaded code words of the blocks a lane is working on.\n");
    s.push_str("uint blk[BITS * AHEAD];\n");
    match format.code {
        Code::Mxfp4 => s.push_str(
            "#define DEC4(o, j) mxfp4_x4(blk[(o) + ((j) >> 1u)] >> (((j) & 1u) * 16u))\n",
        ),
        Code::Fp8 => s.push_str("#define DEC4(o, j) fp8_x4(blk[(o) + (j)])\n"),
        Code::Bf16 => s.push_str(
            "#define DEC4(o, j) bf16_x4(blk[(o) + 2u * (j)], blk[(o) + 2u * (j) + 1u])\n",
        ),
        Code::Int(8) => s.push_str(
            "#define DEC4(o, j) vec4((ivec4(int(blk[(o) + (j)])) << ivec4(24, 16, 8, 0)) >> 24)\n",
        ),
        Code::Int(4) => s.push_str(
            "#define DEC4(o, j) vec4((ivec4(int(blk[(o) + ((j) >> 1u)] >> (((j) & 1u) * 16u))) << ivec4(28, 24, 20, 16)) >> 28)\n",
        ),
        Code::Int(_) => s.push_str(
            r#"// Element i of a block: BITS bits at bit position i * BITS of the block's
// little-endian bit stream, sign-extended.
int int_at(uint o, uint i) {
    uint p = i * BITS;
    uint wi = o + (p >> 5u);
    uint s = p & 31u;
    uint v = blk[wi] >> s;
    if (s + BITS > 32u) v |= blk[wi + 1u] << (32u - s);
    return int(v << (32u - BITS)) >> int(32u - BITS);
}
#define DEC4(o, j) vec4(int_at(o, 4u * (j)), int_at(o, 4u * (j) + 1u), int_at(o, 4u * (j) + 2u), int_at(o, 4u * (j) + 3u))
"#,
        ),
    }
    match format.scale {
        Scale::None => s.push_str("#define BLOCK_SCALE(sb, k) 1.0\n"),
        Scale::E8m0 => s.push_str(
            "#define BLOCK_SCALE(sb, k) e8m0((W.w[(sb) + ((k) >> 2u)] >> (((k) & 3u) * 8u)) & 255u)\n",
        ),
        Scale::F32 => s.push_str("#define BLOCK_SCALE(sb, k) uintBitsToFloat(W.w[(sb) + (k)])\n"),
    }
    s
}

fn row_product(
    id: &str,
    format: WeightFormat,
    cols: u32,
    rows: u32,
    plan: RowPlan,
    strict: bool,
    expert: Option<ExpertShape>,
) -> String {
    let mut s = header(plan.local_size, strict, id);
    def(&mut s, "R", rows);
    def(&mut s, "NBLK", cols / 32);
    def(&mut s, "BITS", format.bits());
    def(&mut s, "CODE_WORDS", format.code_words(cols));
    def(&mut s, "ROW_WORDS", format.row_words(cols));
    def(&mut s, "LPR", plan.lanes_per_row());
    def(&mut s, "GROUP_ROWS", plan.group_rows);
    def(&mut s, "GW", plan.grid_width);
    def(&mut s, "STAGGER", plan.stagger);
    def(&mut s, "AHEAD", plan.ahead);
    def(&mut s, "ITEMS", u32::from(expert.is_some()));
    if let Some(e) = expert {
        def(&mut s, "MROWS", e.hidden);
        def(&mut s, "MASK_WORDS", e.mask_words());
        def(&mut s, "ITEM_WORDS", ITEM_WORDS);
        s.push_str("#define CLAMP 16.0\n");
    }
    s.push_str(ROW_PRODUCT_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    s.push_str(ROW_PRODUCT_BODY);
    s
}

const ROW_PRODUCT_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y[]; } Y;
#if ITEMS == 1
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#endif
"#;

/// Row product skeleton.
///
/// Matrix source (`ITEMS == 0`): unit = `GW` workgroups = `GW * GROUP_ROWS`
/// matrix rows. p1 rows in this segment, p2 weight base, p4 x base, p5 x row
/// stride, p6 y base, p7 y row stride, p8 first row of the segment (all in
/// words).
///
/// Item source (`ITEMS == 1`): unit = one item (an expert plus the rows that
/// chose it); a workgroup covers `GROUP_ROWS` matrix rows. p1 item table base, p4 x base, p5 x row
/// stride, p6 output base, p7 mask base.
const ROW_PRODUCT_BODY: &str = r#"
#if LPR > 1
shared float sh[LS * R];
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint xb[R];
#if ITEMS == 1
    uint row = gl_WorkGroupID.x * GROUP_ROWS + lane / LPR;
    uint tb = pc.p[1] + unit * ITEM_WORDS;
    uint wbase = T.t[tb];
    uint m = T.t[tb + 1u];
    uint slot = T.t[tb + 2u];
    bool live = row < MROWS;
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + T.t[tb + 4u + n] * pc.p[5]) >> 2u;
#else
    uint row = (unit * GW + gl_WorkGroupID.x) * GROUP_ROWS + lane / LPR;
    uint wbase = pc.p[2];
    uint m = max(LIVE, 1u);
    bool live = row < pc.p[1];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
#endif
    // Canonical slot of this lane within its matrix row. The stagger rotates
    // which lane reads which blocks; partial sums are kept by slot, so the
    // summation does not move with it.
    uint q = (lane + row * STAGGER) & (LPR - 1u);
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    if (live) {
        uint cb = wbase + row * ROW_WORDS;
        uint sb = cb + CODE_WORDS;
        for (uint k0 = q; k0 < NBLK; k0 += LPR * AHEAD) {
            for (uint a = 0u; a < AHEAD; a++) {
                uint k = k0 + a * LPR;
                if (k < NBLK) {
                    for (uint i = 0u; i < BITS; i++) blk[a * BITS + i] = W.w[cb + k * BITS + i];
                }
            }
            for (uint a = 0u; a < AHEAD; a++) {
                uint k = k0 + a * LPR;
                if (k >= NBLK) break;
                float sc = BLOCK_SCALE(sb, k);
                PREC vec4 t[R];
                for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {
                    vec4 v = DEC4(a * BITS, j);
                    for (uint n = 0u; n < R; n++) {
                        PREC vec4 prod = v * X.x[xb[n] + k * 8u + j];
                        t[n] += prod;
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
    }
#if LPR > 1
    uint so = (lane / LPR) * LPR;
    for (uint n = 0u; n < R; n++) sh[(so + q) * R + n] = acc[n];
    barrier();
    uint li = lane & (LPR - 1u);
    for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
        if (li < s) {
            for (uint n = 0u; n < R; n++) sh[(so + li) * R + n] += sh[(so + li + s) * R + n];
        }
        barrier();
    }
    if (li != 0u || !live) return;
    for (uint n = 0u; n < R; n++) acc[n] = sh[so * R + n];
#else
    if (!live) return;
#endif
#if ITEMS == 1
    // act(x) = max(0, c * tanh(x / c))^2, and one mask bit per hidden unit
    // that is non-zero in any live row of the item.
    bool nz = false;
    for (uint n = 0u; n < R; n++) {
        float v = max(0.0, CLAMP * tanh(acc[n] / CLAMP));
        float h = v * v;
        if (n < m) {
            Y.y[pc.p[6] + (slot + n) * MROWS + row] = h;
            nz = nz || (h != 0.0);
        }
    }
    if (nz) atomicOr(M.m[pc.p[7] + unit * MASK_WORDS + (row >> 5u)], 1u << (row & 31u));
#else
    for (uint n = 0u; n < R; n++) {
        if (n < m) Y.y[pc.p[6] + n * pc.p[7] + pc.p[8] + row] = acc[n];
    }
#endif
}
"#;

/// Column product skeleton for the expert down-projection.
///
/// The matrix is stored column-major by intermediate value: column `c` is
/// `COL_WORDS` words (one 4-bit code per output element), the scales of a
/// block of 32 columns are `SBLK_WORDS` words (one byte per output element).
/// One lane owns eight output elements (one word of every column) and walks
/// the columns in ascending order, so the summation per output element is the
/// same whether zero columns are skipped or not.
///
/// p1 item table base, p2 h base, p3 z base, p4 mask base, p5 statistics base
/// (in the mask buffer: columns read and scale blocks read per item).
const COLUMN_PRODUCT_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float h[]; } H;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } Z;
layout(std430, set = 0, binding = 4) buffer B4 { uint m[]; } M;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;

void main() {
    uint j = gl_GlobalInvocationID.x;
    if (j >= COL_WORDS) return;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint tb = pc.p[1] + unit * ITEM_WORDS;
    uint base = T.t[tb];
    uint m = max(T.t[tb + 1u], 1u);
    uint slot = T.t[tb + 2u];
    uint hb[R];
    for (uint n = 0u; n < R; n++) hb[n] = pc.p[2] + (slot + min(n, m - 1u)) * HIDDEN;
    PREC vec4 lo[R];
    PREC vec4 hi[R];
    for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
    uint ncol = 0u;
    uint nblk = 0u;
    for (uint cblk = 0u; cblk < HIDDEN / 32u; cblk++) {
#if SKIP == 1
        uint bits = M.m[pc.p[4] + unit * MASK_WORDS + cblk];
        if (bits == 0u) continue;
#else
        uint bits = 0xFFFFFFFFu;
#endif
        nblk++;
        uint sw = base + W2_SCALES + cblk * SBLK_WORDS + 2u * j;
        vec4 sclo = e8m0_x4(W.w[sw]);
        vec4 schi = e8m0_x4(W.w[sw + 1u]);
        while (bits != 0u) {
            uint c = cblk * 32u + uint(findLSB(bits));
            bits &= bits - 1u;
            ncol++;
            uint w = W.w[base + W2_CODES + c * COL_WORDS + j];
            PREC vec4 vlo = mxfp4_x4(w) * sclo;
            PREC vec4 vhi = mxfp4_x4(w >> 16u) * schi;
            for (uint n = 0u; n < R; n++) {
                float h = H.h[hb[n] + c];
                PREC vec4 plo = h * vlo;
                PREC vec4 phi = h * vhi;
                lo[n] += plo;
                hi[n] += phi;
            }
        }
    }
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint zb = pc.p[3] + (slot + n) * LATENT + 8u * j;
            Z.z[zb] = lo[n].x; Z.z[zb + 1u] = lo[n].y; Z.z[zb + 2u] = lo[n].z; Z.z[zb + 3u] = lo[n].w;
            Z.z[zb + 4u] = hi[n].x; Z.z[zb + 5u] = hi[n].y; Z.z[zb + 6u] = hi[n].z; Z.z[zb + 7u] = hi[n].w;
        }
    }
    if (j == 0u) {
        M.m[pc.p[5] + unit * 2u] = ncol;
        M.m[pc.p[5] + unit * 2u + 1u] = nblk;
    }
}
"#;

/// Weighted sum per row: unit = one row, one lane per output element.
/// Mix table per row: count, spare, then `TOPK` pairs (slot, weight bits).
/// p1 mix table base, p2 z base, p3 y base.
const MIX_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint t[]; } T;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float z[]; } Z;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y[]; } Y;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= LATENT) return;
    uint row = FIRST + gl_WorkGroupID.y;
    uint mb = pc.p[1] + row * (2u + 2u * TOPK);
    uint count = min(T.t[mb], TOPK);
    PREC float acc = 0.0;
    for (uint k = 0u; k < count; k++) {
        PREC float term = uintBitsToFloat(T.t[mb + 3u + 2u * k]) * Z.z[pc.p[2] + T.t[mb + 2u + 2u * k] * LATENT + i];
        acc += term;
    }
    Y.y[pc.p[3] + row * LATENT + i] = acc;
}
"#;

/// Touch kernel: unit = `UNIT_WORDS` words; the lanes interleave over them.
/// p1 first word, p2 end word, p3 checksum base (LS words, in binding 2).
const TOUCH_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) buffer B2 { uint s[]; } S;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint base = pc.p[1] + unit * UNIT_WORDS;
    uint end = min(base + UNIT_WORDS, pc.p[2]);
    uint x = 0u;
    for (uint i = base + lane; i < end; i += LS) x ^= W.w[i];
    atomicXor(S.s[pc.p[3] + lane], x);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(format: WeightFormat, rows: u32) -> KernelKey {
        KernelKey::Dense(DenseKey {
            format,
            cols: 3072,
            rows,
            plan: RowPlan::WIDE,
            strict: true,
        })
    }

    #[test]
    fn keys_are_unique_per_format_shape_and_plan() {
        let mut ids = std::collections::HashSet::new();
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let mut keys = vec![KernelKey::Touch { local_size: 64 }];
        for rows in [1, 2, 4, 8] {
            for f in [
                WeightFormat::FP8,
                WeightFormat::int(8),
                WeightFormat::int(6),
                WeightFormat::int(5),
                WeightFormat::int(4),
                WeightFormat::MXFP4,
                WeightFormat::BF16,
            ] {
                keys.push(dense(f, rows));
            }
            keys.push(KernelKey::ExpertUp {
                shape,
                rows,
                local_size: 64,
                group_rows: 64,
                stagger: 0,
                ahead: 1,
                strict: true,
            });
            for skip_zero in [false, true] {
                keys.push(KernelKey::ExpertDown {
                    shape,
                    rows,
                    local_size: 32,
                    skip_zero,
                    strict: true,
                });
            }
        }
        let mut staggered = RowPlan::WIDE;
        staggered.stagger = 7;
        keys.push(KernelKey::Dense(DenseKey {
            format: WeightFormat::FP8,
            cols: 3072,
            rows: 1,
            plan: staggered,
            strict: true,
        }));
        for k in &keys {
            assert!(ids.insert(k.id()), "duplicate key {}", k.id());
            let src = k.glsl().unwrap();
            assert!(src.starts_with("#version 450"));
            assert!(src.contains(&k.id()));
        }
    }

    #[test]
    fn the_same_blocks_serve_every_format() {
        // One skeleton, one decoder block per format: the sources of two
        // formats differ only in their defines and the DEC4 line.
        let a = dense(WeightFormat::FP8, 4).glsl().unwrap();
        let b = dense(WeightFormat::int(8), 4).glsl().unwrap();
        let differing = a.lines().zip(b.lines()).filter(|(x, y)| x != y).count();
        assert_eq!(a.lines().count(), b.lines().count());
        assert!(differing <= 6, "{differing} lines differ");
    }

    #[test]
    fn bad_parameters_are_refused() {
        let mut k = DenseKey {
            format: WeightFormat::FP8,
            cols: 100,
            rows: 1,
            plan: RowPlan::WIDE,
            strict: true,
        };
        assert!(KernelKey::Dense(k).glsl().is_err());
        k.cols = 64;
        k.rows = 3;
        assert!(KernelKey::Dense(k).glsl().is_err());
        k.rows = 2;
        k.plan.group_rows = 3;
        assert!(KernelKey::Dense(k).glsl().is_err());
        k.plan.group_rows = 1;
        k.format = WeightFormat::int(9);
        assert!(KernelKey::Dense(k).glsl().is_err());
        assert_eq!(stage_for(3).unwrap(), 4);
        assert_eq!(stage_for(0).unwrap(), 1);
        assert!(stage_for(9).is_err());
    }

    #[test]
    fn expert_record_has_the_shipped_size() {
        let s = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        // 4096 x 768 and 768 x 4096 four-bit codes plus one scale byte per 32.
        assert_eq!(s.record_words(), 835_584);
    }
}
