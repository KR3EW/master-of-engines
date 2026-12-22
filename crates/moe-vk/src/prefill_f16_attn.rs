//! Attention of the rounding class `DeviceF16` over the union of the
//! selections of consecutive rows.
//!
//! A tile of `T` consecutive rows of a query batch reads every record any of
//! its rows selected once. Per tile:
//!
//! 1. **Union** (exact): the selected positions of the tile's rows as one
//!    ascending list, and for every selected position of every row its
//!    index in that list.
//! 2. **Gather** (exact): the keys of the list as FP16 rows, the values as
//!    FP16 columns (transposed), the queries of the tile's rows as FP16
//!    rows. FP16 rounding is nearest, ties to even, done on the bits.
//! 3. **Query times key**: one product of the class (the device's matrix
//!    instructions; FP16 inputs, `f32` sums) of the `T * heads` query rows
//!    with the keys of the list.
//! 4. **Weights** (exact functions): per row and head the peak of the
//!    scaled products over the row's own positions, `exp` of the
//!    difference, rounded to FP16; the sum of the rounded weights with a
//!    fixed order (64 lanes over pairs of list entries, pairwise tree).
//!    Positions of the list a row did not select get weight zero.
//! 5. **Weights times values**: the second product of the class.
//! 6. **Division** by the sum of the weights (the deterministic
//!    reciprocal).
//!
//! The selection itself is not part of this module: it stays the exact
//! selection of the path. Steps 1, 2, 4 and 6 are deterministic functions
//! with a twin in this module (bit for bit); steps 3 and 5 are checked
//! against the bound of the class from the device's own inputs
//! ([`super::check`]).
//!
//! The products run the dense kernel of the class with a launch geometry
//! per tile ([`product_glsl`]); [`Products::Twin`] replaces them by a plain
//! `f32` kernel with the twin's order of sums (for devices without the
//! matrix instructions: tests).
//!
//! With [`Products::CoopGather`] step 2 is part of the products
//! ([`gather_product_glsl`]): they read the keys and values of the list
//! straight from the records and the queries from their projections,
//! rounding to FP16 while staging (the same values); no FP16 copies are
//! written.

use std::fmt::Write as _;

use serde_json::{Value, json};

use super::check::{Tail, Totals, Verdict, check_output};
use super::{DENSE_PROLOGUE, DENSE_WHX, DENSE_WHX128, dense_glsl, replace_once};
use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::{WeightFormat, def, header};
use crate::kernels::Kernels;
use crate::mathfn;
use crate::prefill::attn::{PfAttnKernel, PfAttnKey};
use crate::prefill::kern::PfEpilogue;
use crate::prefill::ops::{Cut, Live, PfCost, Piece, work};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use crate::pvariant::f16::F16Variant;
use moe_twin::attn::AttnShape;

#[path = "prefill_attn_packed.rs"]
mod packed;
#[path = "prefill_attn_packed_index.rs"]
pub(crate) mod packed_index;
#[path = "prefill_attn_weights4.rs"]
pub mod weights4;

/// Lanes of the union kernel.
pub const LS_UNION: u32 = 256;

/// Lanes of the gather, weight and division kernels (the weight kernel's
/// order of sums depends on it).
pub const LS_GLUE: u32 = 64;
/// List positions per workgroup of the gather kernel.
pub const GATHER_POSITIONS: u32 = 16;

/// How the two products run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Products {
    /// The dense kernel of the class (matrix instructions).
    Coop(F16Variant),
    /// The dense kernel of the class gathering keys, values and queries
    /// itself (no gather stage).
    CoopGather(F16Variant),
    /// Interleaved half records prepared once per layer and chunk.
    Packed(F16Variant),
    /// [`Products::Packed`] whose first product also leaves the peaks of
    /// its rows, so that the weights read the products once ([`weights4`]).
    Peaks(F16Variant),
    /// A plain `f32` kernel with the twin's order of sums, tiles of
    /// `tm x tn`.
    Twin {
        /// Matrix rows per workgroup.
        tm: u32,
        /// Query rows per workgroup.
        tn: u32,
    },
    /// [`Products::Twin`] gathering keys, values and queries itself.
    TwinGather {
        /// Matrix rows per workgroup.
        tm: u32,
        /// Query rows per workgroup.
        tn: u32,
    },
}

/// [`super::DENSE_WH`] with tiles of 128 x 128 (the weights of
/// [`DENSE_WHX128`], `f32` activations converted while staging).
pub const DENSE_WH128: F16Variant = F16Variant {
    name: "pf16-dense-t128x128-sg8-wh",
    frag_m: 4,
    frag_n: 2,
    ..super::DENSE_WH
};

impl Products {
    /// The class's kernel with tiles of 64 x 64.
    pub const COOP64: Products = Products::Coop(DENSE_WHX);
    /// The class's kernel with tiles of 128 x 128.
    pub const COOP128: Products = Products::Coop(DENSE_WHX128);
    /// The gathering kernel with tiles of 64 x 64 (four rows fill a tile).
    pub const GATHER64: Products = Products::CoopGather(DENSE_WHX);
    /// The gathering kernel with tiles of 128 x 128 (eight rows fill a
    /// tile).
    pub const GATHER128: Products = Products::CoopGather(DENSE_WHX128);

    fn tm(&self) -> u32 {
        match self {
            Products::Coop(v)
            | Products::CoopGather(v)
            | Products::Packed(v)
            | Products::Peaks(v) => v.tm(),
            Products::Twin { tm, .. } | Products::TwinGather { tm, .. } => *tm,
        }
    }

    fn tn(&self) -> u32 {
        match self {
            Products::Coop(v)
            | Products::CoopGather(v)
            | Products::Packed(v)
            | Products::Peaks(v) => v.tn(),
            Products::Twin { tn, .. } | Products::TwinGather { tn, .. } => *tn,
        }
    }

    /// Whether the products gather their inputs themselves.
    pub fn gathers(&self) -> bool {
        matches!(
            self,
            Products::Packed(_)
                | Products::Peaks(_)
                | Products::CoopGather(_)
                | Products::TwinGather { .. }
        )
    }

    /// Whether the products run on the matrix instructions.
    pub fn cooperative(&self) -> bool {
        matches!(
            self,
            Products::Coop(_) | Products::CoopGather(_) | Products::Packed(_) | Products::Peaks(_)
        )
    }

    /// The [`UnionKey::pad`] these products want: rows a power of two apart
    /// would all start in the same memory channel.
    pub fn pad(&self) -> u32 {
        if matches!(self, Products::Peaks(_)) {
            192
        } else {
            0
        }
    }

    /// Whether the products read records packed once per layer and chunk.
    pub fn packs(&self) -> bool {
        matches!(self, Products::Packed(_) | Products::Peaks(_))
    }

    /// Estimated seconds for `flops` of a product (cautious for the plain
    /// kernel, which is far slower than the matrix instructions).
    fn seconds(&self, cost: &PfCost, flops: f64) -> f64 {
        if self.cooperative() {
            cost.flops(flops) / super::DENSE_SPEEDUP
        } else {
            cost.flops(flops) * 16.0
        }
    }

    /// Name in reports.
    pub fn name(&self) -> String {
        match self {
            Products::Coop(v) => v.name.to_string(),
            Products::Packed(v) => format!("{}-packed", v.name),
            Products::Peaks(v) => format!("{}-packed-peaks", v.name),
            Products::CoopGather(v) => format!("{}-gather", v.name),
            Products::Twin { tm, tn } => format!("twin-f32-t{tm}x{tn}"),
            Products::TwinGather { tm, tn } => format!("twin-f32-t{tm}x{tn}-gather"),
        }
    }
}

/// How the prefill path sets up the union attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnionOptions {
    /// Rows per tile.
    pub tile: u32,
    /// Rows per pass (at most the query batch of the path).
    pub batch: u32,
    /// How the products run.
    pub products: Products,
}

impl UnionOptions {
    /// `TILE[,BATCH[,64|128|g64|g128|twin|gtwin]]` (batch 256 and the
    /// 128 x 128 kernel by default; `g`: the gathering kernels).
    pub fn parse(v: &str) -> std::result::Result<UnionOptions, String> {
        let mut it = v.split(',');
        let num = |s: Option<&str>, d: u32| -> std::result::Result<u32, String> {
            match s {
                None | Some("") => Ok(d),
                Some(x) => x.parse::<u32>().map_err(|e| format!("{x}: {e}")),
            }
        };
        let tile = num(it.next(), 0)?;
        let batch = num(it.next(), 256)?;
        let products = match it.next() {
            None | Some("128") => Products::COOP128,
            Some("64") => Products::COOP64,
            Some("g64") => Products::GATHER64,
            Some("p64") => Products::Packed(DENSE_WHX),
            Some("p64m") => Products::Peaks(DENSE_WHX),
            Some("p128") => Products::Packed(packed::WIDE),
            Some("g128") => Products::GATHER128,
            Some("twin") => Products::Twin { tm: 64, tn: 64 },
            Some("gtwin") => Products::TwinGather { tm: 64, tn: 64 },
            Some(x) => {
                return Err(format!(
                    "unknown product kernel {x} (64, 128, g64, g128, p64, p64m, p128, twin, gtwin)"
                ));
            }
        };
        if tile == 0 || batch == 0 {
            return Err("tile and batch must be positive".into());
        }
        Ok(UnionOptions {
            tile,
            batch,
            products,
        })
    }
}

/// What a device must offer for the kernels of a [`UnionKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Requirements {
    /// Bytes of workgroup memory of the largest kernel.
    pub shared_bytes: u32,
    /// The matrix instructions of the class (FP16 inputs, `f32` sums).
    pub cooperative: bool,
    /// Subgroup width the product kernel is built for (0: any).
    pub subgroup: u32,
}

/// The layout of the union attention: shape, tile, batch and context
/// capacity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnionKey {
    /// Layer shape.
    pub shape: AttnShape,
    /// Rows per tile.
    pub tile: u32,
    /// Largest number of rows of a query batch.
    pub batch: u32,
    /// Context capacity (positions).
    pub context: u32,
    /// Spare words between two rows of products and spare halves between
    /// two rows of weights, beyond [`UnionKey::u_cap`]
    /// ([`Products::pad`]). A multiple of 64.
    pub pad: u32,
}

impl UnionKey {
    /// Checks the layout.
    pub fn check(&self) -> Result<()> {
        let s = &self.shape;
        let ok = self.tile > 0
            && self.batch > 0
            && self.context > 0
            && s.heads > 0
            && s.heads <= 16
            && s.head_dim.is_multiple_of(64)
            && s.topk.is_multiple_of(64)
            && self.pad.is_multiple_of(64)
            && s.topk > 0;
        if !ok {
            return Err(Error::Plan(format!(
                "union attention: layout not supported: {self:?}"
            )));
        }
        let gib4 = 1u64 << 32;
        let words = [
            u64::from(self.tab_words()) * 4,
            self.wh_halves() * 2,
            self.xh_halves() * 2,
            self.lg_words() * 4,
        ];
        // Offsets are 32-bit element indices and every buffer stays below
        // 4 GiB.
        if self.wh_halves() >= gib4
            || self.xh_halves() >= gib4
            || self.lg_words() >= gib4
            || words.iter().any(|b| *b >= gib4)
        {
            return Err(Error::Plan(format!(
                "union attention: a buffer of {self:?} would reach 4 GiB"
            )));
        }
        Ok(())
    }

    /// What the kernels need from a device.
    pub fn requirements(&self, products: &Products) -> Requirements {
        let union = 4 * (2 * self.bitmap_words() + 1);
        let soft = if matches!(products, Products::Peaks(_)) {
            4 * weights4::own_words(self) + 16 * (LS_GLUE + 8)
        } else {
            4 * (self.u_cap() / 32 + LS_GLUE)
        };
        let union = if matches!(products, Products::Peaks(_)) {
            union + 4 * self.tile * weights4::own_words(self)
        } else {
            union
        };
        Requirements {
            shared_bytes: union.max(soft).max(match products {
                Products::Packed(v) | Products::Peaks(v) => {
                    4 * 128
                        + 8 * 4 * 256
                        + 8 * (v.tn() * (v.k_depth / 4 + 1) + v.tm() * (v.k_depth / 4 + 1))
                }
                _ => 0,
            }),
            cooperative: products.cooperative(),
            subgroup: match products {
                Products::Coop(v)
                | Products::CoopGather(v)
                | Products::Packed(v)
                | Products::Peaks(v) => v.subgroup,
                Products::Twin { .. } | Products::TwinGather { .. } => 0,
            },
        }
    }

    /// Whether `gpu` meets the [`Requirements`]; the reason if not.
    pub fn supported(&self, gpu: &Gpu, products: &Products) -> std::result::Result<(), String> {
        if products.packs() && packed::bytes(self, products) >= 1u64 << 32 {
            return Err("packed attention reaches 4 GiB".into());
        }
        let r = self.requirements(products);
        let have = gpu.caps().max_shared_memory_size;
        if have < r.shared_bytes {
            return Err(format!(
                "union attention needs {} bytes of workgroup memory, the device has {have}",
                r.shared_bytes
            ));
        }
        if r.cooperative && !gpu.config().cooperative && !super::compile_only() {
            return Err("union attention needs a device opened with cooperative matrices".into());
        }
        Ok(())
    }

    /// Capacity of a tile's list (a multiple of 64).
    pub fn u_cap(&self) -> u32 {
        self.context
            .next_multiple_of(64)
            .min(self.tile * self.shape.topk)
    }

    /// Words from one row of products to the next, halves from one row of
    /// weights to the next.
    pub fn row_step(&self) -> u32 {
        self.u_cap() + self.pad
    }

    /// Tiles of a batch.
    pub fn tiles(&self) -> u32 {
        self.batch.div_ceil(self.tile)
    }

    /// Query rows (row times head) of a tile.
    pub fn tile_tokens(&self) -> u32 {
        self.tile * self.shape.heads
    }

    fn bitmap_words(&self) -> u32 {
        self.context.min(WINDOW).div_ceil(32)
    }

    /// Word offset of the lists in the table buffer (after four words per
    /// tile: list length, query rows).
    pub fn tab_ul(&self) -> u32 {
        4 * self.tiles()
    }

    /// Word offset of the list indices per row and selected position.
    pub fn tab_rk(&self) -> u32 {
        self.tab_ul() + self.tiles() * self.u_cap()
    }

    /// Word offset of the weight sums per row and head.
    pub fn tab_den(&self) -> u32 {
        self.tab_rk() + self.batch * self.shape.topk
    }

    /// Words of the table buffer.
    pub fn tab_words(&self) -> u32 {
        self.tab_den() + self.batch * self.shape.heads
    }

    /// Half offset of the transposed values in the matrix buffer (the keys
    /// start at 0).
    pub fn vt_base(&self) -> u64 {
        u64::from(self.tiles()) * u64::from(self.u_cap()) * u64::from(self.shape.head_dim)
    }

    /// Halves of the matrix buffer.
    pub fn wh_halves(&self) -> u64 {
        2 * self.vt_base()
    }

    /// Half offset of the weights in the query buffer (the queries start
    /// at 0).
    pub fn ph_base(&self) -> u64 {
        u64::from(self.tiles()) * u64::from(self.tile_tokens()) * u64::from(self.shape.head_dim)
    }

    /// Halves of the query buffer.
    pub fn xh_halves(&self) -> u64 {
        self.ph_base()
            + u64::from(self.tiles()) * u64::from(self.tile_tokens()) * u64::from(self.row_step())
    }

    /// Word offset of the weighted sums in the product buffer (the scaled
    /// products start at 0).
    pub fn num_base(&self) -> u64 {
        u64::from(self.tiles()) * u64::from(self.tile_tokens()) * u64::from(self.row_step())
    }

    /// Words of the product buffer.
    pub fn lg_words(&self) -> u64 {
        self.num_base()
            + u64::from(self.batch) * u64::from(self.shape.heads) * u64::from(self.shape.head_dim)
    }

    /// Bytes of the four buffers together.
    pub fn bytes(&self) -> u64 {
        u64::from(self.tab_words()) * 4
            + self.wh_halves() * 2
            + self.xh_halves() * 2
            + self.lg_words() * 4
    }

    /// Bytes of the buffers the products need (gathering products keep no
    /// FP16 copies of keys and values).
    pub fn bytes_for(&self, products: &Products) -> u64 {
        if products.gathers() {
            self.bytes() - self.wh_halves() * 2
                + packed::bytes(self, products)
                + 4 * u64::from(self.tab_extra(products))
        } else {
            self.bytes()
        }
    }

    fn tab_extra(&self, products: &Products) -> u32 {
        if matches!(products, Products::Peaks(_)) {
            weights4::extra_words(self)
        } else {
            0
        }
    }

    fn id_tail(&self) -> String {
        let s = &self.shape;
        let pad = if self.pad > 0 {
            format!("-p{}", self.pad)
        } else {
            String::new()
        };
        format!(
            "a{}x{}-k{}-t{}-b{}-l{}{pad}",
            s.heads, s.head_dim, s.topk, self.tile, self.batch, self.context
        )
    }

    fn defs(&self, o: &mut String) {
        let s = &self.shape;
        for (name, v) in [
            ("AH", s.heads),
            ("DA", s.head_dim),
            ("TOPK", s.topk),
            ("KVW", 2 * s.head_dim),
            ("QKVS", (s.heads + 2) * s.head_dim),
            ("TILE", self.tile),
            ("UCAP", self.u_cap()),
            ("BMW", self.bitmap_words()),
            ("TAB_UL", self.tab_ul()),
            ("TAB_RK", self.tab_rk()),
            ("TAB_DEN", self.tab_den()),
            ("VT_BASE", self.vt_base() as u32),
            ("PH_BASE", self.ph_base() as u32),
            ("NUM_BASE", self.num_base() as u32),
        ] {
            def(o, name, v);
        }
        let _ = writeln!(
            o,
            "#define INV_ROOT uintBitsToFloat(0x{:08x}u)\n#define NEG_BIG (-3.0e38)",
            s.inv_root().to_bits()
        );
        o.push_str(BUFFERS);
    }

    /// Identifier and GLSL of the union kernel (unit: a tile).
    pub fn union_glsl(&self) -> Result<(String, String)> {
        self.union_source(false)
    }

    /// The union kernel of the products that find their own peaks: also one
    /// membership bit per row and list entry, from word
    /// [`UnionKey::tab_words`] on.
    pub fn union_own_glsl(&self) -> Result<(String, String)> {
        self.union_source(true)
    }

    /// Whether the bitmap of the context is merged window by window.
    pub(crate) fn windowed(&self) -> bool {
        self.context > WINDOW
    }

    fn union_source(&self, own: bool) -> Result<(String, String)> {
        if own {
            return weights4::union_own(self);
        }
        self.check()?;
        let id = format!("pf16/attn-union/{}", self.id_tail());
        let mut o = header(LS_UNION, true, &id);
        self.defs(&mut o);
        o.push_str(if self.windowed() {
            UNION_WINDOWS
        } else {
            UNION
        });
        Ok((id, o))
    }

    /// Identifier and GLSL of the gather kernel (unit: a tile; `x`: groups
    /// of [`GATHER_POSITIONS`] list positions).
    pub fn gather_glsl(&self) -> Result<(String, String)> {
        self.check()?;
        let id = format!("pf16/attn-gather/{}", self.id_tail());
        let mut o = header(LS_GLUE, true, &id);
        self.defs(&mut o);
        o.push_str(F2H);
        o.push_str(GATHER);
        Ok((id, o))
    }

    /// Identifier and GLSL of the weight kernel (unit: a row).
    pub fn soft_glsl(&self) -> Result<(String, String)> {
        self.check()?;
        if self.pad != 0 {
            return Err(Error::Plan(
                "the plain weight kernel takes no padding".into(),
            ));
        }
        let id = format!("pf16/attn-weights/{}", self.id_tail());
        let mut o = header(LS_GLUE, true, &id);
        self.defs(&mut o);
        o.push_str(&mathfn::glsl());
        o.push_str(F2H);
        o.push_str(SOFT);
        Ok((id, o))
    }

    /// Identifier and GLSL of the division kernel (unit: a row).
    pub fn norm_glsl(&self) -> Result<(String, String)> {
        self.check()?;
        let id = format!("pf16/attn-divide/{}", self.id_tail());
        let mut o = header(LS_GLUE, true, &id);
        self.defs(&mut o);
        o.push_str(&mathfn::glsl());
        o.push_str(NORM);
        Ok((id, o))
    }

    /// Workgroups along `x` of the gather kernel.
    pub fn gather_groups(&self) -> u32 {
        let s = &self.shape;
        self.u_cap()
            .div_ceil(GATHER_POSITIONS)
            .max((self.tile_tokens() * (s.head_dim / 4)).div_ceil(LS_GLUE))
    }
}

const BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint t[]; } TAB;
layout(std430, set = 0, binding = 2) buffer B2 { float a[]; } AW;
layout(std430, set = 0, binding = 2) buffer B2u { uint u[]; } AWU;
layout(std430, set = 0, binding = 2) buffer B2v { vec4 v[]; } AWV;
layout(std430, set = 0, binding = 3) buffer B3 { float m[]; } MR;
layout(std430, set = 0, binding = 3) buffer B3v { vec4 v[]; } MRV;
layout(std430, set = 0, binding = 4) buffer B4 { uint w[]; } WH;
layout(std430, set = 0, binding = 5) buffer B5 { uint x[]; } XH;
#define UNIT (FIRST + gl_WorkGroupID.y + pc.p[15])
// Rows of the query batch: p11, never past the live rows of the chunk.
#define NQ min(pc.p[11], LIVE > pc.p[9] ? LIVE - pc.p[9] : 0u)
"#;

/// FP16 bits of an `f32` (nearest, ties to even; subnormal results kept,
/// 65520 and above give infinity) and back, on the bits.
const F2H: &str = r#"
uint f2h(float f) {
    uint x = floatBitsToUint(f);
    uint sign = (x >> 16u) & 0x8000u;
    uint ax = x & 0x7fffffffu;
    if (ax >= 0x477ff000u) return sign | 0x7c00u;
    uint e = ax >> 23u;
    if (e < 102u) return sign;
    uint m = (ax & 0x7fffffu) | 0x800000u;
    uint shift = e >= 113u ? 13u : 126u - e;
    uint q = m >> shift;
    uint rem = m & ((1u << shift) - 1u);
    uint hb = 1u << (shift - 1u);
    if (rem > hb || (rem == hb && (q & 1u) != 0u)) q++;
    return sign | (e >= 113u ? ((e - 112u) << 10u) + (q - 1024u) : q);
}
uint pack2(vec2 v) { return f2h(v.x) | (f2h(v.y) << 16u); }
// A finite FP16 value as f32 (exact).
float h2f(uint h) {
    uint e = (h >> 10u) & 31u;
    uint m = h & 1023u;
    uint sign = (h & 0x8000u) << 16u;
    if (e == 0u) return uintBitsToFloat(sign | floatBitsToUint(float(m) * uintBitsToFloat(0x33800000u)));
    return uintBitsToFloat(sign | ((e + 112u) << 23u) | (m << 13u));
}
"#;

/// Positions whose bitmap fits workgroup memory at once; longer contexts
/// are merged window by window.
const WINDOW: u32 = 1 << 17;

/// [`UNION`] for contexts beyond [`WINDOW`]: the same lists and indices,
/// the bitmap covers `BMW` words at a time.
const UNION_WINDOWS: &str = r#"
shared uint bm[BMW];
shared uint pre[BMW];
shared uint total;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint tile = UNIT;
    uint row0 = tile * TILE;
    uint nq = NQ;
    if (row0 >= nq) return;
    uint rows = min(TILE, nq - row0);
    uint cmax = pc.p[5] + pc.p[9] + row0 + rows;
    uint words = (cmax + 31u) >> 5u;
    uint ub = TAB_UL + tile * UCAP;
    if (lane == 0u) total = 0u;
    for (uint w0 = 0u; w0 < words; w0 += BMW) {
        uint wn = min(BMW, words - w0);
        for (uint i = lane; i < wn; i += LS) bm[i] = 0u;
        barrier();
        for (uint t = 0u; t < rows; t++) {
            uint u = row0 + t;
            uint cnt = pc.p[5] + pc.p[9] + u + 1u;
            if (cnt > TOPK) {
                for (uint j = lane; j < TOPK; j += LS) {
                    uint s = AWU.u[pc.p[10] + u * TOPK + j];
                    uint w = (s >> 5u) - w0;
                    if (w < wn) atomicOr(bm[w], 1u << (s & 31u));
                }
            } else if (w0 == 0u) {
                for (uint i = lane; i < ((cnt + 31u) >> 5u); i += LS) {
                    uint m = (i * 32u + 32u <= cnt) ? 0xFFFFFFFFu : ((1u << (cnt & 31u)) - 1u);
                    atomicOr(bm[i], m);
                }
            }
        }
        barrier();
        if (lane == 0u) {
            uint run = total;
            for (uint i = 0u; i < wn; i++) {
                pre[i] = run;
                run += uint(bitCount(bm[i]));
            }
            total = run;
        }
        barrier();
        for (uint i = lane; i < wn; i += LS) {
            uint w = bm[i];
            uint r = pre[i];
            while (w != 0u) {
                TAB.t[ub + r] = (w0 + i) * 32u + uint(findLSB(w));
                r++;
                w &= w - 1u;
            }
        }
        for (uint t = 0u; t < rows; t++) {
            uint u = row0 + t;
            uint cnt = pc.p[5] + pc.p[9] + u + 1u;
            uint J = min(cnt, TOPK);
            for (uint j = lane; j < J; j += LS) {
                uint s = cnt > TOPK ? AWU.u[pc.p[10] + u * TOPK + j] : j;
                uint i = (s >> 5u) - w0;
                if (i < wn) TAB.t[TAB_RK + u * TOPK + j] = pre[i] + uint(bitCount(bm[i] & ((1u << (s & 31u)) - 1u)));
            }
        }
        barrier();
    }
    if (lane == 0u) {
        TAB.t[tile * 4u] = total;
        TAB.t[tile * 4u + 1u] = rows * AH;
    }
}
"#;

/// Unit = a tile of the query batch. Push constants: p5 position of the
/// chunk's first row, p9 first row of the batch, p10 selections (binding
/// 2), p11 rows of the batch.
const UNION: &str = r#"
shared uint bm[BMW];
shared uint pre[BMW + 1u];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint tile = UNIT;
    uint row0 = tile * TILE;
    uint nq = NQ;
    if (row0 >= nq) return;
    uint rows = min(TILE, nq - row0);
    uint cmax = pc.p[5] + pc.p[9] + row0 + rows;
    uint words = (cmax + 31u) >> 5u;
    for (uint i = lane; i < words; i += LS) bm[i] = 0u;
    barrier();
    for (uint t = 0u; t < rows; t++) {
        uint u = row0 + t;
        uint cnt = pc.p[5] + pc.p[9] + u + 1u;
        if (cnt > TOPK) {
            for (uint j = lane; j < TOPK; j += LS) {
                uint s = AWU.u[pc.p[10] + u * TOPK + j];
                atomicOr(bm[s >> 5u], 1u << (s & 31u));
            }
        } else {
            for (uint i = lane; i < ((cnt + 31u) >> 5u); i += LS) {
                uint m = (i * 32u + 32u <= cnt) ? 0xFFFFFFFFu : ((1u << (cnt & 31u)) - 1u);
                atomicOr(bm[i], m);
            }
        }
    }
    barrier();
    if (lane == 0u) {
        uint run = 0u;
        for (uint i = 0u; i < words; i++) {
            pre[i] = run;
            run += uint(bitCount(bm[i]));
        }
        pre[words] = run;
    }
    barrier();
    uint ub = TAB_UL + tile * UCAP;
    for (uint i = lane; i < words; i += LS) {
        uint w = bm[i];
        uint r = pre[i];
        while (w != 0u) {
            TAB.t[ub + r] = i * 32u + uint(findLSB(w));
            r++;
            w &= w - 1u;
        }
    }
    for (uint t = 0u; t < rows; t++) {
        uint u = row0 + t;
        uint cnt = pc.p[5] + pc.p[9] + u + 1u;
        uint J = min(cnt, TOPK);
        for (uint j = lane; j < J; j += LS) {
            uint s = cnt > TOPK ? AWU.u[pc.p[10] + u * TOPK + j] : j;
            uint w = bm[s >> 5u];
            TAB.t[TAB_RK + u * TOPK + j] = pre[s >> 5u] + uint(bitCount(w & ((1u << (s & 31u)) - 1u)));
        }
    }
    if (lane == 0u) {
        TAB.t[tile * 4u] = pre[words];
        TAB.t[tile * 4u + 1u] = rows * AH;
    }
}
"#;

/// Unit = a tile, x = groups of 16 list positions (and 64 query quads).
/// Push constants: p3 `[q; k; v]` projections (binding 2), p6 word offset
/// of the key/value records in the mirror (binding 3), p9, p11.
const GATHER: &str = r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint tile = UNIT;
    uint g = gl_WorkGroupID.x;
    uint row0 = tile * TILE;
    if (row0 >= NQ) return;
    uint U = TAB.t[tile * 4u];
    uint tokens = TAB.t[tile * 4u + 1u];
    uint upad = (U + 63u) & ~63u;
    uint u0 = g * 16u;
    if (u0 < upad) {
        uint pos[16];
        for (uint i = 0u; i < 16u; i++) pos[i] = (u0 + i < U) ? TAB.t[TAB_UL + tile * UCAP + u0 + i] : 0xFFFFFFFFu;
        // Keys: rows of the first product's matrix.
        for (uint i = 0u; i < 16u; i++) {
            uint dst = ((tile * UCAP + u0 + i) * DA) >> 1u;
            for (uint c = lane; c < DA / 4u; c += LS) {
                vec4 k = vec4(0.0);
                if (pos[i] != 0xFFFFFFFFu) k = MRV.v[((pc.p[6] + pos[i] * KVW) >> 2u) + c];
                WH.w[dst + 2u * c] = pack2(k.xy);
                WH.w[dst + 2u * c + 1u] = pack2(k.zw);
            }
        }
        // Values, transposed: rows of the second product's matrix.
        for (uint d = lane; d < DA; d += LS) {
            uint dst = (VT_BASE + (tile * DA + d) * UCAP + u0) >> 1u;
            for (uint i = 0u; i < 16u; i += 2u) {
                float a = 0.0;
                float b = 0.0;
                if (pos[i] != 0xFFFFFFFFu) a = MR.m[pc.p[6] + pos[i] * KVW + DA + d];
                if (pos[i + 1u] != 0xFFFFFFFFu) b = MR.m[pc.p[6] + pos[i + 1u] * KVW + DA + d];
                WH.w[dst + (i >> 1u)] = f2h(a) | (f2h(b) << 16u);
            }
        }
    }
    // Queries: one quad per lane.
    uint qi = g * LS + lane;
    if (qi < tokens * (DA / 4u)) {
        uint n = qi / (DA / 4u);
        uint c = qi % (DA / 4u);
        uint row = pc.p[9] + row0 + n / AH;
        vec4 q = AWV.v[((pc.p[3] + row * QKVS + (n % AH) * DA) >> 2u) + c];
        uint dst = ((tile * TILE * AH + n) * DA) >> 1u;
        XH.x[dst + 2u * c] = pack2(q.xy);
        XH.x[dst + 2u * c + 1u] = pack2(q.zw);
    }
}
"#;

/// Unit = a row of the query batch. Binding 3 holds the products of the
/// queries with the keys. Push constants: p5, p9, p11.
const SOFT: &str = r#"
shared uint mask[UCAP / 32u];
shared float tr[LS];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    if (u >= NQ) return;
    uint tile = u / TILE;
    uint U = TAB.t[tile * 4u];
    uint upad = (U + 63u) & ~63u;
    uint cnt = pc.p[5] + pc.p[9] + u + 1u;
    uint J = min(cnt, TOPK);
    for (uint i = lane; i < (upad >> 5u); i += LS) mask[i] = 0u;
    barrier();
    for (uint j = lane; j < J; j += LS) {
        uint r = TAB.t[TAB_RK + u * TOPK + j];
        atomicOr(mask[r >> 5u], 1u << (r & 31u));
    }
    barrier();
    for (uint h = 0u; h < AH; h++) {
        uint lb = (u * AH + h) * UCAP;
        float pk = NEG_BIG;
        for (uint r = lane; r < U; r += LS) {
            if (((mask[r >> 5u] >> (r & 31u)) & 1u) != 0u) {
                PREC float sc = MR.m[lb + r] * INV_ROOT;
                pk = max(pk, sc);
            }
        }
        tr[lane] = pk;
        barrier();
        for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
            if (lane < st) tr[lane] = max(tr[lane], tr[lane + st]);
            barrier();
        }
        float peak = tr[0];
        barrier();
        PREC float acc = 0.0;
        uint pb = (PH_BASE + (u * AH + h) * UCAP) >> 1u;
        for (uint p = lane; p < (upad >> 1u); p += LS) {
            uint word = 0u;
            for (uint e = 0u; e < 2u; e++) {
                uint r = 2u * p + e;
                if (r < U && ((mask[r >> 5u] >> (r & 31u)) & 1u) != 0u) {
                    PREC float sc = MR.m[lb + r] * INV_ROOT;
                    PREC float df = sc - peak;
                    uint hb = f2h(det_exp(df));
                    PREC float wv = h2f(hb);
                    acc += wv;
                    word |= hb << (16u * e);
                }
            }
            XH.x[pb + p] = word;
        }
        tr[lane] = acc;
        barrier();
        for (uint st = LS >> 1u; st > 0u; st >>= 1u) {
            if (lane < st) tr[lane] += tr[lane + st];
            barrier();
        }
        if (lane == 0u) TAB.t[TAB_DEN + u * AH + h] = floatBitsToUint(tr[0]);
        barrier();
    }
}
"#;

/// Unit = a row of the query batch, one lane per four outputs. Binding 3
/// holds the weighted sums. Push constants: p9, p11, p12 mixed output
/// (binding 2).
const NORM: &str = r#"
void main() {
    uint u = UNIT;
    if (u >= NQ) return;
    uint e = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    if (e >= AH * DA / 4u) return;
    uint h = e / (DA / 4u);
    float rc = det_recip(uintBitsToFloat(TAB.t[TAB_DEN + u * AH + h]));
    PREC vec4 res = MRV.v[((NUM_BASE + u * AH * DA) >> 2u) + e] * rc;
    uint o = pc.p[12] + (pc.p[9] + u) * (AH * DA) + e * 4u;
    AW.a[o] = res.x;
    AW.a[o + 1u] = res.y;
    AW.a[o + 2u] = res.z;
    AW.a[o + 3u] = res.w;
}
"#;

/// The launch geometry of a product per tile: units are (tile, matrix row
/// tile), `x` the query row tiles of a tile. Push constants: p1 row stride
/// of the matrix (second product), p2/p3 matrix base and step per tile
/// (halves), p4/p12 query base and step per tile, p5 query stride, p6/p13
/// output base and step per tile, p7 output stride, p8 first output row,
/// p9 table base (binding 5), p10 matrix row tiles per tile, p11 rows of
/// the batch, p14 rows per tile.
fn tiled_prologue(mrows: &str) -> String {
    format!(
        r#"    uint uy_ = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint tile_ = uy_ / pc.p[10];
    uint unit = uy_ - tile_ * pc.p[10];
    uint r0 = unit * TM;
    uint n0 = gl_WorkGroupID.x * TN;
    uint ucount_ = T.t[pc.p[9] + tile_ * 4u];
    uint live = T.t[pc.p[9] + tile_ * 4u + 1u];
    if (tile_ * pc.p[14] >= pc.p[11]) return;
    if (n0 >= live) return;
    uint nrows = min(TN, live - n0);
    uint mrows = {mrows};
    if (r0 >= mrows) return;
    uint wbase = pc.p[2] + tile_ * pc.p[3];
"#
    )
}

/// Identifier and GLSL of a product of the union attention: the dense
/// kernel of the class with the launch geometry per tile. `values`: the
/// second product (weights times values; the number of columns is the
/// tile's list length, rounded up to the K depth), else the first (queries
/// times keys; the number of matrix rows is the list length).
pub fn product_glsl(shape: &AttnShape, v: &F16Variant, values: bool) -> Result<(String, String)> {
    let cols = if values { v.k_depth } else { shape.head_dim };
    let (id0, g) = dense_glsl(v, WeightFormat::BF16, cols, &PfEpilogue::Store)?;
    let mrows = if values {
        format!("{}u", shape.head_dim)
    } else {
        "ucount_".to_string()
    };
    let mut s = replace_once(
        &g,
        DENSE_PROLOGUE,
        &tiled_prologue(&mrows),
        "dense prologue",
    )?;
    s = replace_once(
        &s,
        "uint xe = pc.p[4] + src * pc.p[5]",
        "uint xe = pc.p[4] + tile_ * pc.p[12] + src * pc.p[5]",
        "input address",
    )?;
    if !s.contains("pc.p[6] + ") {
        return Err(Error::Plan(
            "union attention: output address not found".into(),
        ));
    }
    s = s.replace("pc.p[6] + ", "pc.p[6] + tile_ * pc.p[13] + ");
    if values {
        s = replace_once(
            &s,
            &format!("#define COLS {cols}u\n"),
            "#define COLS pc.p[1]\n",
            "columns",
        )?;
        s = replace_once(
            &s,
            "#define NSLAB 1u\n",
            "#define NSLAB ((ucount_ + KD - 1u) / KD)\n",
            "slabs",
        )?;
    }
    let id = format!("pf16/attn-{}/{id0}", if values { "wv" } else { "qk" });
    let s = replace_once(
        &s,
        "// generated kernel: ",
        &format!("// generated kernel: {id} from "),
        "kernel name",
    )?;
    Ok((id, s))
}

/// Identifier and GLSL of a product of the union attention that gathers its
/// inputs itself: [`product_glsl`] with the matrix rows read through the
/// tile's list from the key/value records (binding 1 is the mirror, `p1`
/// the word offset of its records, `p2`/`p3` base and step per tile of the
/// lists in binding 5) and rounded to FP16 while staging. The first product
/// reads the queries as `f32` from their projections (`heads` rows of
/// `head_dim`, then two other rows, per chunk row), rounded the same way.
pub fn gather_product_glsl(
    shape: &AttnShape,
    v: &F16Variant,
    values: bool,
) -> Result<(String, String)> {
    // The first product stages `f32` queries.
    let base = if values {
        *v
    } else {
        F16Variant {
            name: if v.tm() == 128 {
                DENSE_WH128.name
            } else {
                super::DENSE_WH.name
            },
            asrc: crate::pvariant::f16::ActSrc::F32,
            ..*v
        }
    };
    let (id0, g) = product_glsl(shape, &base, values)?;
    let (da, kvw) = (shape.head_dim, 2 * shape.head_dim);
    let mut s = replace_once(
        &g,
        "layout(std430, set = 0, binding = 1) readonly buffer B1v { uvec4 w[]; } WV;",
        "layout(std430, set = 0, binding = 1) readonly buffer B1v { uvec4 w[]; } WV;
layout(std430, set = 0, binding = 1) readonly buffer B1f { vec4 w[]; } WF;
layout(std430, set = 0, binding = 1) readonly buffer B1s { float w[]; } WS;",
        "matrix binding",
    )?;
    s = replace_once(
        &s,
        "uvec4 rwh[WTASKS];",
        "uvec4 rwh[WTASKS];
vec4 rwa[WTASKS];
vec4 rwb[WTASKS];",
        "matrix registers",
    )?;
    let load = if values {
        format!(
            "        uint ub_ = (s) * KD + q * 8u; uint vb_ = pc.p[1] + {da}u + r0 + r; \\
        rwa[i_] = vec4(GV(0u), GV(1u), GV(2u), GV(3u)); rwb[i_] = vec4(GV(4u), GV(5u), GV(6u), GV(7u)); \\
"
        )
    } else {
        format!(
            "        uint we = (pc.p[1] + (ok ? T.t[wbase + r0 + r] : 0u) * {kvw}u + (s) * KD + q * 8u) >> 2u; \\
        rwa[i_] = ok ? WF.w[we] : vec4(0.0); rwb[i_] = ok ? WF.w[we + 1u] : vec4(0.0); \\
"
        )
    };
    s = replace_once(
        &s,
        "        uint we = wbase + (r0 + r) * COLS + (s) * KD + q * 8u; \\
        rwh[i_] = ok ? WV.w[we >> 3u] : uvec4(0u); \\
",
        &load,
        "matrix load",
    )?;
    s = replace_once(
        &s,
        "            sb[at] = f16vec4(unpackFloat2x16(rwh[i_].x), unpackFloat2x16(rwh[i_].y)); \\
            sb[at + 1u] = f16vec4(unpackFloat2x16(rwh[i_].z), unpackFloat2x16(rwh[i_].w)); \\
",
        "            sb[at] = f16vec4(rwa[i_]); \\
            sb[at + 1u] = f16vec4(rwb[i_]); \\
",
        "matrix staging",
    )?;
    if values {
        s = replace_once(
            &s,
            "void main() {\n",
            &format!(
                "#define GV(k_) ((ok && ub_ + k_ < ucount_) ? WS.w[vb_ + T.t[wbase + ub_ + k_] * {kvw}u] : 0.0)\nvoid main() {{\n"
            ),
            "main",
        )?;
    } else {
        s = replace_once(
            &s,
            "#define SRC(n) (n0 + (n))",
            &format!(
                "#define SRC(n) (((n0 + (n)) / {h}u) * {r}u + ((n0 + (n)) % {h}u))",
                h = shape.heads,
                r = shape.heads + 2
            ),
            "query rows",
        )?;
    }
    let id = format!(
        "pf16/attn-{}-gather/a{}x{}/{id0}",
        if values { "wv" } else { "qk" },
        shape.heads,
        shape.head_dim
    );
    let s = replace_once(
        &s,
        "// generated kernel: ",
        &format!("// generated kernel: {id} from "),
        "kernel name",
    )?;
    Ok((id, s))
}

/// Identifier and GLSL of the plain `f32` kernel with the interface of
/// [`product_glsl`] and the twin's order of sums (columns in ascending
/// order, one accumulator).
pub fn twin_product_glsl(
    shape: &AttnShape,
    tm: u32,
    tn: u32,
    values: bool,
) -> Result<(String, String)> {
    twin_product_glsl_opts(shape, tm, tn, values, false)
}

/// [`twin_product_glsl`]; with `gather` the interface of
/// [`gather_product_glsl`].
pub fn twin_product_glsl_opts(
    shape: &AttnShape,
    tm: u32,
    tn: u32,
    values: bool,
    gather: bool,
) -> Result<(String, String)> {
    if tm == 0 || tn == 0 {
        return Err(Error::Plan("union attention: empty tile".into()));
    }
    let id = format!(
        "pf16/attn-{}-twin{}/a{}x{}-t{tm}x{tn}",
        if values { "wv" } else { "qk" },
        if gather { "-gather" } else { "" },
        shape.heads,
        shape.head_dim
    );
    let mut o = header(LS_GLUE, true, &id);
    def(&mut o, "TM", tm);
    def(&mut o, "TN", tn);
    def(&mut o, "DA", shape.head_dim);
    let (mrows, cols, stride) = if values {
        ("DA", "((ucount_ + 63u) & ~63u)", "pc.p[1]")
    } else {
        ("ucount_", "DA", "DA")
    };
    o.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 1) readonly buffer B1s { float w[]; } WS;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint x[]; } X;
layout(std430, set = 0, binding = 2) readonly buffer B2s { float x[]; } XS;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    o.push_str(F2H);
    o.push_str("float half_at(uint i, bool w) { uint u = w ? W.w[i >> 1u] : X.x[i >> 1u]; return h2f((u >> (16u * (i & 1u))) & 0xffffu); }\n");
    o.push_str("float rounded(float v) { return h2f(f2h(v)); }\n");
    o.push_str("void main() {\n    uint lane = gl_LocalInvocationID.x;\n");
    o.push_str(&tiled_prologue(mrows));
    // The two factors of column `c` for matrix row `r` and query row
    // `n0 + nl`.
    let (kvw, da, heads) = (2 * shape.head_dim, shape.head_dim, shape.heads);
    let (a, b, src) = match (gather, values) {
        (false, _) => (
            format!("half_at(wbase + r * {stride} + c, true)"),
            "half_at(xb + c, false)".to_string(),
            "(n0 + nl)".to_string(),
        ),
        (true, false) => (
            format!("rounded(WS.w[pc.p[1] + T.t[wbase + r] * {kvw}u + c])"),
            "rounded(XS.x[xb + c])".to_string(),
            format!(
                "(((n0 + nl) / {heads}u) * {}u + ((n0 + nl) % {heads}u))",
                heads + 2
            ),
        ),
        (true, true) => (
            format!(
                "(c < ucount_ ? rounded(WS.w[pc.p[1] + T.t[wbase + c] * {kvw}u + {da}u + r]) : 0.0)"
            ),
            "half_at(xb + c, false)".to_string(),
            "(n0 + nl)".to_string(),
        ),
    };
    let _ = write!(
        o,
        r#"    uint cols = {cols};
    for (uint e = lane; e < TM * TN; e += LS) {{
        uint r = r0 + e % TM;
        uint nl = e / TM;
        if (r >= mrows || nl >= nrows) continue;
        uint xb = pc.p[4] + tile_ * pc.p[12] + {src} * pc.p[5];
        PREC float acc = 0.0;
        for (uint c = 0u; c < cols; c++) {{
            float a = {a};
            float b = {b};
            PREC float p = a * b;
            acc += p;
        }}
        Y.f[pc.p[6] + tile_ * pc.p[13] + (n0 + nl) * pc.p[7] + pc.p[8] + r] = acc;
    }}
}}
"#
    );
    Ok((id, o))
}

/// The pipelines of the union attention.
#[derive(Debug, Clone, Copy)]
pub struct UnionPipes {
    union: PipelineId,
    gather: PipelineId,
    qk: PipelineId,
    soft: PipelineId,
    wv: PipelineId,
    norm: PipelineId,
    tm: u32,
    tn: u32,
    products: Products,
}

/// The four work buffers of the union attention.
#[derive(Debug, Clone, Copy)]
pub struct UnionBufs {
    /// Lists, list indices and weight sums ([`UnionKey::tab_words`] words).
    pub tab: BufferId,
    /// Keys and transposed values as FP16 ([`UnionKey::wh_halves`]).
    pub wh: BufferId,
    /// Queries and weights as FP16 ([`UnionKey::xh_halves`]).
    pub xh: BufferId,
    /// Products and weighted sums ([`UnionKey::lg_words`] words).
    pub lg: BufferId,
}

impl UnionBufs {
    /// Creates the buffers of a layout.
    pub fn new(gpu: &mut Gpu, key: &UnionKey) -> Result<UnionBufs> {
        UnionBufs::new_for(gpu, key, &Products::COOP64)
    }

    /// Creates the buffers a layout needs with `products` (gathering
    /// products keep no FP16 copies of keys and values).
    pub fn new_for(gpu: &mut Gpu, key: &UnionKey, products: &Products) -> Result<UnionBufs> {
        key.check()?;
        let mut made: Vec<BufferId> = Vec::new();
        let sizes = [
            u64::from(key.tab_words() + key.tab_extra(products)) * 4,
            if products.gathers() {
                packed::bytes(key, products)
            } else {
                key.wh_halves() * 2
            },
            key.xh_halves() * 2,
            key.lg_words() * 4,
        ];
        for (i, bytes) in sizes.into_iter().enumerate() {
            // The copy of the context (1) is written before it is read.
            let buffer = if i == 1 {
                gpu.create_buffer_uninit(bytes.max(16))
            } else {
                gpu.create_buffer(bytes.max(16))
            };
            match buffer {
                Ok(b) => made.push(b),
                Err(e) => {
                    for b in made {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        Ok(UnionBufs {
            tab: made[0],
            wh: made[1],
            xh: made[2],
            lg: made[3],
        })
    }

    /// Frees the buffers.
    pub fn free(&self, gpu: &mut Gpu) {
        for b in [self.tab, self.wh, self.xh, self.lg] {
            gpu.destroy_buffer(b);
        }
    }
}

/// Where the union attention reads and writes in the path's buffers.
#[derive(Debug, Clone, Copy)]
pub struct UnionIo {
    /// The attention work buffer (queries, selections, mixed output).
    pub awb: BufferId,
    /// The mirror (key/value records).
    pub mirror: BufferId,
    /// Any small buffer for the unused parameter binding of the products.
    pub params: BufferId,
    /// Word offset of the `[q; k; v]` projections in `awb`.
    pub qkv: u32,
    /// Word offset of the selections in `awb`.
    pub sel: u32,
    /// Word offset of the mixed output in `awb`.
    pub mixed: u32,
    /// Word offset of the key/value records in the mirror.
    pub kv_off: u32,
}

/// Builds the pipelines of a layout.
pub fn pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: &UnionKey,
    products: &Products,
) -> Result<UnionPipes> {
    key.supported(gpu, products).map_err(Error::Missing)?;
    type Source<'a> = &'a dyn Fn() -> Result<(String, String)>;
    let plain = |gpu: &mut Gpu, kernels: &mut Kernels, part: &str, source: Source<'_>| {
        let parts = format_args!("union {part} {key:?} {products:?}");
        kernels.made(gpu, parts, |gpu, kernels| {
            let (id, glsl) = source()?;
            if let Some(p) = gpu.known_pipeline(&id) {
                return Ok(p);
            }
            let spirv = kernels.compiler.spirv(&glsl)?;
            gpu.pipeline(&id, &spirv)
        })
    };
    let peaks = matches!(products, Products::Peaks(_));
    let union = plain(gpu, kernels, "positions", &|| {
        if peaks {
            weights4::union_own(key)
        } else {
            key.union_glsl()
        }
    })?;
    let gather = plain(gpu, kernels, "gather", &|| {
        if products.packs() {
            packed::pack(key)
        } else {
            key.gather_glsl()
        }
    })?;
    let soft = plain(gpu, kernels, "weights", &|| {
        if peaks {
            weights4::weights_peaks(key)
        } else {
            packed::soft(key, *products)
        }
    })?;
    let norm = plain(gpu, kernels, "norm", &|| key.norm_glsl())?;
    let (qk, wv) = match products {
        Products::Coop(v) | Products::CoopGather(v) | Products::Packed(v) | Products::Peaks(v) => {
            super::ensure_deterministic(gpu, kernels)?;
            let make = if products.packs() {
                packed::product
            } else if products.gathers() {
                gather_product_glsl
            } else {
                product_glsl
            };
            let mut product = |values: bool| {
                let parts = format_args!("union product {values} {key:?} {products:?}");
                super::made(gpu, kernels, parts, v.subgroup, || {
                    if peaks && !values {
                        weights4::product_peaks(key, v)
                    } else {
                        make(&key.shape, v, values)
                    }
                })
            };
            (product(false)?, product(true)?)
        }
        Products::Twin { tm, tn } | Products::TwinGather { tm, tn } => {
            let g = products.gathers();
            (
                plain(gpu, kernels, "twin scores", &|| {
                    twin_product_glsl_opts(&key.shape, *tm, *tn, false, g)
                })?,
                plain(gpu, kernels, "twin values", &|| {
                    twin_product_glsl_opts(&key.shape, *tm, *tn, true, g)
                })?,
            )
        }
    };
    Ok(UnionPipes {
        union,
        gather,
        qk,
        soft,
        wv,
        norm,
        tm: products.tm(),
        tn: products.tn(),
        products: *products,
    })
}

/// Every kernel source of a layout (for filling a kernel cache); the
/// products with both tile sizes of the class.
pub fn sources(key: &UnionKey) -> Result<Vec<(String, String, bool)>> {
    let mut out = Vec::new();
    for g in [
        key.union_glsl()?,
        key.gather_glsl()?,
        key.soft_glsl()?,
        key.norm_glsl()?,
    ] {
        out.push((g.0, g.1, false));
    }
    let (id, body) = packed::soft(key, Products::Packed(packed::WIDE))?;
    out.push((id, body, false));
    let (id, body) = packed::pack(key)?;
    out.push((id, body, false));
    let wide = UnionKey {
        pad: Products::Peaks(DENSE_WHX).pad(),
        ..*key
    };
    if weights4::source(&wide).is_ok() && key.tile == 4 {
        for (id, body) in [
            weights4::union_own(&wide)?,
            weights4::weights_peaks(&wide)?,
            packed::pack(&wide)?,
            wide.norm_glsl()?,
        ] {
            out.push((id, body, false));
        }
        let (id, body) = weights4::product_peaks(&wide, &DENSE_WHX)?;
        out.push((id, body, true));
    }
    for values in [false, true] {
        let (id, body) = packed::product(&key.shape, &packed::WIDE, values)?;
        out.push((id, body, true));
        let (id, body) = packed::product(&key.shape, &DENSE_WHX, values)?;
        out.push((id, body, true));
    }
    for v in [DENSE_WHX, DENSE_WHX128] {
        for values in [false, true] {
            let g = product_glsl(&key.shape, &v, values)?;
            out.push((g.0, g.1, true));
            let g = gather_product_glsl(&key.shape, &v, values)?;
            out.push((g.0, g.1, true));
        }
    }
    Ok(out)
}

/// Which stages of the union attention to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Union, gather, both products and the weights (the weighted sums
    /// stay in the product buffer).
    Sums,
    /// The division into the mixed output.
    Divide,
    /// Everything.
    All,
}

/// The stages of the union attention for the rows `q0 .. q0 + nq` of a
/// chunk whose first row is at position `base`.
#[allow(clippy::too_many_arguments)]
pub fn pieces(
    key: &UnionKey,
    pipes: &UnionPipes,
    bufs: &UnionBufs,
    io: &UnionIo,
    base: u32,
    q0: u32,
    nq: u32,
    cost: &PfCost,
    label: &str,
    part: Part,
) -> Result<Vec<Piece>> {
    key.check()?;
    if nq == 0 || nq > key.batch || u64::from(base) + u64::from(q0 + nq) > u64::from(key.context) {
        return Err(Error::Range(format!(
            "union attention: rows {q0}+{nq} at {base} outside the layout {key:?}"
        )));
    }
    let s = &key.shape;
    let (ah, da, ucap) = (s.heads, s.head_dim, key.u_cap());
    let tiles = nq.div_ceil(key.tile);
    // The longest list of this batch.
    let umax = f64::from(ucap.min(base + q0 + nq));
    let mut glue = [0u32; PC_WORDS];
    glue[3] = io.qkv;
    glue[5] = base;
    glue[6] = io.kv_off;
    glue[9] = q0;
    glue[10] = io.sel;
    glue[11] = nq;
    glue[12] = io.mixed;
    let unit = |stage, units| Piece {
        cut: Cut::Units,
        ..Piece::plain(stage, Live::Fixed(units))
    };
    let mut out = Vec::new();
    if part != Part::Divide {
        let glue_bufs = [bufs.tab, io.awb, io.mirror, bufs.wh, bufs.xh];
        out.push(unit(
            work(
                format!("{label} union {q0}"),
                pipes.union,
                glue_bufs,
                glue,
                1,
                tiles,
                cost.bytes(f64::from(key.tile * s.topk) * 16.0 + umax * 8.0),
                true,
            ),
            tiles,
        ));
        let gathers = pipes.products.gathers();
        let packed = pipes.products.packs();
        // The first product's spare binding takes the partial peaks.
        let spare = if matches!(pipes.products, Products::Peaks(_)) {
            bufs.xh
        } else {
            io.params
        };
        let records = if packed { bufs.wh } else { io.mirror };
        if packed && q0 == 0 {
            let units = key.context.div_ceil(16);
            out.push(unit(
                work(
                    format!("{label} pack-kv"),
                    pipes.gather,
                    glue_bufs,
                    glue,
                    da / 64,
                    units,
                    cost.bytes(f64::from(da) * 192.0),
                    true,
                ),
                units,
            ));
        }
        if !gathers {
            out.push(unit(
                work(
                    format!("{label} gather {q0}"),
                    pipes.gather,
                    glue_bufs,
                    glue,
                    key.gather_groups(),
                    tiles,
                    cost.bytes(
                        umax * f64::from(da) * 12.0 + f64::from(key.tile_tokens() * da) * 6.0,
                    ),
                    true,
                ),
                tiles,
            ));
        }
        // Queries times keys.
        let rt = ucap.div_ceil(pipes.tm);
        let mut pc = [0u32; PC_WORDS];
        pc[2] = 0;
        pc[3] = ucap * da;
        pc[4] = 0;
        pc[5] = da;
        pc[6] = 0;
        pc[7] = key.row_step();
        pc[10] = rt;
        pc[11] = nq;
        pc[12] = key.tile_tokens() * da;
        pc[13] = key.tile_tokens() * key.row_step();
        pc[14] = key.tile;
        if gathers {
            // Keys through the lists from the records, queries from their
            // projections.
            let qkvs = (ah + 2) * da;
            pc[1] = io.kv_off;
            pc[2] = key.tab_ul();
            pc[3] = ucap;
            pc[4] = io.qkv + q0 * qkvs;
            pc[12] = key.tile * qkvs;
        }
        let flops_unit = 2.0 * f64::from(pipes.tm) * f64::from(da) * f64::from(key.tile_tokens());
        out.push(unit(
            work(
                format!("{label} query-key f16 {q0}"),
                pipes.qk,
                if gathers {
                    [records, io.awb, bufs.lg, spare, bufs.tab]
                } else {
                    [bufs.wh, bufs.xh, bufs.lg, io.params, bufs.tab]
                },
                pc,
                key.tile_tokens().div_ceil(pipes.tn),
                tiles * rt,
                pipes.products.seconds(cost, flops_unit),
                true,
            ),
            tiles * rt,
        ));
        let mut spc = glue;
        spc[6] = 0;
        out.push(unit(
            work(
                format!("{label} weights {q0}"),
                pipes.soft,
                [bufs.tab, io.awb, bufs.lg, bufs.wh, bufs.xh],
                spc,
                if pipes.products == Products::Packed(packed::WIDE)
                    || matches!(pipes.products, Products::Peaks(_))
                {
                    4
                } else {
                    1
                },
                nq,
                cost.bytes(umax * f64::from(ah) * 14.0),
                true,
            ),
            nq,
        ));
        // Weights times values.
        let rt = da.div_ceil(pipes.tm);
        let mut pc = [0u32; PC_WORDS];
        pc[1] = ucap;
        pc[2] = key.vt_base() as u32;
        pc[3] = da * ucap;
        pc[4] = key.ph_base() as u32;
        pc[5] = key.row_step();
        pc[6] = key.num_base() as u32;
        pc[7] = da;
        pc[10] = rt;
        pc[11] = nq;
        pc[12] = key.tile_tokens() * key.row_step();
        pc[13] = key.tile_tokens() * da;
        pc[14] = key.tile;
        if gathers {
            pc[1] = io.kv_off;
            pc[2] = key.tab_ul();
            pc[3] = ucap;
        }
        let flops_unit = 2.0 * f64::from(pipes.tm) * umax * f64::from(key.tile_tokens());
        out.push(unit(
            work(
                format!("{label} weights-values f16 {q0}"),
                pipes.wv,
                if gathers {
                    [records, bufs.xh, bufs.lg, io.params, bufs.tab]
                } else {
                    [bufs.wh, bufs.xh, bufs.lg, io.params, bufs.tab]
                },
                pc,
                key.tile_tokens().div_ceil(pipes.tn),
                tiles * rt,
                pipes.products.seconds(cost, flops_unit),
                true,
            ),
            tiles * rt,
        ));
    }
    if part != Part::Sums {
        out.push(unit(
            work(
                format!("{label} divide {q0}"),
                pipes.norm,
                [bufs.tab, io.awb, bufs.lg, bufs.wh, bufs.xh],
                glue,
                (ah * da / 4).div_ceil(LS_GLUE),
                nq,
                cost.bytes(f64::from(ah * da) * 8.0),
                true,
            ),
            nq,
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The twin.

/// FP16 bits of an `f32`: nearest, ties to even; subnormal results are
/// kept, 65520 and above give infinity (the kernels' `f2h`).
pub fn f2h(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let ax = x & 0x7fff_ffff;
    if ax >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    let e = ax >> 23;
    if e < 102 {
        return sign;
    }
    let m = (ax & 0x007f_ffff) | 0x0080_0000;
    let shift = if e >= 113 { 13 } else { 126 - e };
    let mut q = m >> shift;
    let rem = m & ((1u32 << shift) - 1);
    let hb = 1u32 << (shift - 1);
    if rem > hb || (rem == hb && q & 1 != 0) {
        q += 1;
    }
    sign | if e >= 113 {
        (((e - 112) << 10) + (q - 1024)) as u16
    } else {
        q as u16
    }
}

/// A finite FP16 value as `f32` (exact; the kernels' `h2f`).
pub fn h2f(h: u16) -> f32 {
    let e = u32::from(h >> 10) & 31;
    let m = u32::from(h) & 1023;
    let sign = (u32::from(h) & 0x8000) << 16;
    if e == 0 {
        return f32::from_bits(sign | (m as f32 * f32::from_bits(0x3380_0000)).to_bits());
    }
    f32::from_bits(sign | ((e + 112) << 23) | (m << 13))
}

/// The union of the rows' selections in ascending order and, per row, the
/// index of each of its selected positions in the union.
pub fn union_of(selections: &[&[u32]]) -> (Vec<u32>, Vec<Vec<u32>>) {
    let mut all: Vec<u32> = selections.iter().flat_map(|s| s.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    let ranks = selections
        .iter()
        .map(|s| {
            s.iter()
                .map(|p| all.binary_search(p).unwrap_or(0) as u32)
                .collect()
        })
        .collect();
    (all, ranks)
}

/// The weights of one row and head over a list of `u` positions: `logits`
/// are the products of the query with the list's keys, `ranks` the row's
/// own list indices. Returns the FP16 weights (padded with zeros to a
/// multiple of 64) and their sum in the kernel's order.
pub fn weights_of(logits: &[f32], ranks: &[u32], inv_root: f32) -> (Vec<u16>, f32) {
    let u = logits.len();
    let upad = u.next_multiple_of(64);
    let mut own = vec![false; upad];
    for r in ranks {
        own[*r as usize] = true;
    }
    let mut peak = -3.0e38f32;
    for r in 0..u {
        if own[r] {
            peak = peak.max(logits[r] * inv_root);
        }
    }
    let mut w = vec![0u16; upad];
    let ls = LS_GLUE as usize;
    let mut lanes = vec![0f32; ls];
    for p in 0..upad / 2 {
        for e in 0..2 {
            let r = 2 * p + e;
            if r < u && own[r] {
                let df = logits[r] * inv_root - peak;
                let hb = f2h(mathfn::exp(df));
                lanes[p % ls] += h2f(hb);
                w[r] = hb;
            }
        }
    }
    let mut st = ls / 2;
    while st > 0 {
        for l in 0..st {
            lanes[l] += lanes[l + st];
        }
        st /= 2;
    }
    (w, lanes[0])
}

/// The twin's product of two FP16 rows: columns in ascending order, one
/// `f32` accumulator (every product of two FP16 values is exact in `f32`).
pub fn dot_f32(a: &[u16], b: &[u16]) -> f32 {
    let mut acc = 0f32;
    for (x, y) in a.iter().zip(b) {
        acc += h2f(*x) * h2f(*y);
    }
    acc
}

/// The weighted sums of a row and head divided by the sum of the weights.
pub fn divide(sums: &[f32], den: f32) -> Vec<f32> {
    let rc = mathfn::recip(den);
    sums.iter().map(|v| v * rc).collect()
}

/// The data of a batch for the twin: keys and values per position, the
/// queries per row and head, the selection per row.
#[derive(Debug, Clone)]
pub struct TwinInput<'a> {
    /// Layer shape.
    pub shape: AttnShape,
    /// Keys, `head_dim` per position.
    pub keys: &'a [f32],
    /// Values, `head_dim` per position.
    pub values: &'a [f32],
    /// Queries, `heads * head_dim` per row.
    pub queries: &'a [f32],
    /// Selected positions per row, ascending.
    pub selections: &'a [Vec<u32>],
}

/// The twin of the whole union attention with [`dot_f32`] for both
/// products: the mixed output, `heads * head_dim` per row.
pub fn twin_mixed(input: &TwinInput<'_>, tile: usize) -> Vec<f32> {
    let s = &input.shape;
    let (ah, da) = (s.heads as usize, s.head_dim as usize);
    let mut out = Vec::with_capacity(input.selections.len() * ah * da);
    for (t, rows) in input.selections.chunks(tile).enumerate() {
        let sels: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
        let (list, ranks) = union_of(&sels);
        let half = |src: &[f32], p: u32| -> Vec<u16> {
            src[p as usize * da..][..da]
                .iter()
                .map(|v| f2h(*v))
                .collect()
        };
        let kh: Vec<Vec<u16>> = list.iter().map(|p| half(input.keys, *p)).collect();
        let vh: Vec<Vec<u16>> = list.iter().map(|p| half(input.values, *p)).collect();
        let upad = list.len().next_multiple_of(64);
        // Values by output column.
        let vt: Vec<Vec<u16>> = (0..da)
            .map(|d| {
                let mut col: Vec<u16> = vh.iter().map(|v| v[d]).collect();
                col.resize(upad, 0);
                col
            })
            .collect();
        for (i, rk) in ranks.iter().enumerate() {
            let row = t * tile + i;
            for h in 0..ah {
                let q: Vec<u16> = input.queries[(row * ah + h) * da..][..da]
                    .iter()
                    .map(|v| f2h(*v))
                    .collect();
                let logits: Vec<f32> = kh.iter().map(|k| dot_f32(k, &q)).collect();
                let (w, den) = weights_of(&logits, rk, s.inv_root());
                let sums: Vec<f32> = vt.iter().map(|col| dot_f32(col, &w)).collect();
                out.extend(divide(&sums, den));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The rig: measures the union attention and checks it on a device.

/// One configuration of the rig.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigConfig {
    /// Layer shape.
    pub shape: AttnShape,
    /// Context after the last row of the batch.
    pub context: u32,
    /// Rows of the batch.
    pub rows: u32,
    /// Rows per tile.
    pub tile: u32,
    /// How the products run.
    pub products: Products,
    /// Share of a row's selection that differs from the row before
    /// (synthetic selections; rows that do not select attend to every
    /// earlier position).
    pub churn: f64,
    /// Timed rounds (after one warming round).
    pub rounds: usize,
    /// Time budget per submission.
    pub budget_s: f64,
    /// Also time the row-by-row kernels of the path on the same data.
    pub baseline: bool,
    /// Compare every value of the exact stages with the twin and the mixed
    /// output with [`twin_mixed`] (small configurations only: the twin's
    /// products are slow).
    pub full_twin: bool,
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n.max(1))) as u32
    }
}

/// Synthetic selections of `rows` consecutive rows, the first with
/// `first_cnt` earlier positions (itself included): `topk` positions each,
/// ascending, a share `churn` replaced from row to row.
pub fn synthetic_selections(
    first_cnt: u32,
    rows: u32,
    topk: u32,
    churn: f64,
    seed: u64,
) -> Vec<Vec<u32>> {
    let mut rng = Lcg(seed);
    let mut out: Vec<Vec<u32>> = Vec::with_capacity(rows as usize);
    let mut member = vec![false; (first_cnt + rows) as usize];
    let mut cur: Vec<u32> = Vec::new();
    for r in 0..rows {
        let cnt = first_cnt + r;
        if cnt <= topk {
            out.push((0..cnt).collect());
            continue;
        }
        if cur.is_empty() {
            while (cur.len() as u32) < topk {
                let p = rng.below(cnt);
                if !member[p as usize] {
                    member[p as usize] = true;
                    cur.push(p);
                }
            }
        } else {
            let swaps = ((f64::from(topk) * churn).round() as u32).min(topk);
            for _ in 0..swaps {
                // A new position first, so that the swap never fails on a
                // full context.
                let mut tries = 0;
                let add = loop {
                    let p = rng.below(cnt);
                    if !member[p as usize] {
                        break Some(p);
                    }
                    tries += 1;
                    if tries > 64 {
                        break None;
                    }
                };
                let Some(add) = add else { continue };
                let at = rng.below(topk) as usize;
                member[cur[at] as usize] = false;
                member[add as usize] = true;
                cur[at] = add;
            }
        }
        let mut sorted = cur.clone();
        sorted.sort_unstable();
        out.push(sorted);
    }
    out
}

fn halves(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|w| [(*w & 0xffff) as u16, (*w >> 16) as u16])
        .collect()
}

fn run_pieces(
    gpu: &mut Gpu,
    pieces: Vec<Piece>,
    rows: u32,
    rounds: usize,
    budget_s: f64,
) -> Result<(f64, f64, u32)> {
    let planned = plan(
        &[Group {
            label: "union attention".into(),
            pieces,
        }],
        rows,
        budget_s,
        1e-5,
    )?;
    let rec = Recorded::record(gpu, planned, 1e-5)?;
    let mut times = Vec::new();
    let mut longest = 0f64;
    let mut subs = 0u32;
    let r = (|| -> Result<()> {
        for i in 0..=rounds {
            let s = rec.run(gpu, rows, &mut no_hook)?;
            longest = longest.max(s.longest_s);
            subs = s.submissions;
            if i > 0 || rounds == 0 {
                times.push(s.seconds.iter().sum::<f64>());
            }
        }
        Ok(())
    })();
    rec.free(gpu);
    r?;
    times.sort_by(f64::total_cmp);
    Ok((times[times.len() / 2], longest, subs))
}

/// What [`check_sums`] found.
#[derive(Debug, Clone)]
pub struct SumsCheck {
    /// Counts of wrong values of the exact stages (all zero when they give
    /// the twin's bits).
    pub exact: serde_json::Map<String, Value>,
    /// The sampled outputs of both products against the bound.
    pub bound: Totals,
    /// Sum of the list lengths of the tiles.
    pub union_total: u64,
    /// Tiles of the batch.
    pub tiles: u32,
}

/// Checks what the stages up to the weighted sums left on the device for a
/// batch of `nq` rows: the exact stages against the twin, sampled outputs
/// of both products against the bound of the class, all from the device's
/// own inputs. `records`: the key/value records by position (`2 *
/// head_dim` each); `proj`: the `[q; k; v]` projections of the batch's
/// rows; `sels`: the selected positions per row, ascending. With `full`
/// every value of every tile is checked (small batches only).
#[allow(clippy::too_many_arguments)]
pub fn check_sums(
    gpu: &Gpu,
    key: &UnionKey,
    bufs: &UnionBufs,
    products: &Products,
    records: &[f32],
    proj: &[f32],
    sels: &[Vec<u32>],
    nq: u32,
    full: bool,
) -> Result<SumsCheck> {
    let s = key.shape;
    let (ah, da, topk) = (s.heads, s.head_dim, s.topk);
    let kvw = 2 * da;
    let qkvs = (ah + 2) * da;
    let tab = gpu.read_u32(bufs.tab, 0, key.tab_words() as usize)?;
    let tiles = nq.div_ceil(key.tile);
    let ucap = key.u_cap() as usize;
    let step = key.row_step() as usize;
    let mut exact = serde_json::Map::new();
    let mut union_total = 0u64;
    let mut bad_union = 0u64;
    let mut bad_rank = 0u64;
    let mut tot = Totals::default();
    let mut bad_gather = 0u64;
    let mut bad_weights = 0u64;
    let mut bad_den = 0u64;
    let tt = key.tile_tokens() as usize;
    for t in 0..tiles as usize {
        let rows: Vec<&[u32]> = sels[t * key.tile as usize..]
            .iter()
            .take(key.tile as usize)
            .map(|v| v.as_slice())
            .collect();
        let (list, ranks) = union_of(&rows);
        let u = tab[t * 4] as usize;
        union_total += u as u64;
        if u != list.len()
            || tab[t * 4 + 1] as usize != rows.len() * ah as usize
            || tab[key.tab_ul() as usize + t * ucap..][..u.min(list.len())]
                != list[..u.min(list.len())]
        {
            bad_union += 1;
            continue;
        }
        for (i, rk) in ranks.iter().enumerate() {
            let row = t * key.tile as usize + i;
            let got = &tab[key.tab_rk() as usize + row * topk as usize..][..rk.len()];
            bad_rank += got.iter().zip(rk).filter(|(a, b)| a != b).count() as u64;
        }
        // Checked in full on the first, a middle and the last tile (or
        // on every tile with the full twin); sampled rows otherwise.
        let full = full || t == 0 || t == tiles as usize / 2 || t + 1 == tiles as usize;
        if !full {
            continue;
        }
        let upad = u.next_multiple_of(64);
        // The FP16 inputs of the products: the device's copies, or
        // (gathering products) the records and projections rounded here.
        let gathers = products.gathers();
        let kh: Vec<u16> = if gathers {
            list.iter()
                .flat_map(|p| {
                    records[*p as usize * kvw as usize..][..da as usize]
                        .iter()
                        .map(|v| f2h(*v))
                })
                .collect()
        } else {
            halves(&gpu.read_u32(
                bufs.wh,
                (t * ucap * da as usize / 2) as u64,
                u * da as usize / 2,
            )?)
        };
        let step_u = if full { 1 } else { (u / 24).max(1) };
        for ui in (0..u).step_by(if gathers { usize::MAX } else { step_u }) {
            let p = list[ui] as usize;
            let want = records[p * kvw as usize..][..da as usize]
                .iter()
                .map(|v| f2h(*v));
            bad_gather += kh[ui * da as usize..][..da as usize]
                .iter()
                .zip(want)
                .filter(|(a, b)| **a != *b)
                .count() as u64;
        }
        let vt: Vec<u16> = if gathers {
            let mut vt = vec![0u16; da as usize * ucap];
            for (ui, p) in list.iter().enumerate() {
                for d in 0..da as usize {
                    vt[d * ucap + ui] = f2h(records[*p as usize * kvw as usize + da as usize + d]);
                }
            }
            vt
        } else {
            halves(&gpu.read_u32(
                bufs.wh,
                (key.vt_base() as usize + t * da as usize * ucap) as u64 / 2,
                da as usize * ucap / 2,
            )?)
        };
        let step_d = if full { 1 } else { 16 };
        for d in (0..da as usize).step_by(if gathers { usize::MAX } else { step_d }) {
            for ui in 0..upad {
                let want = if ui < u {
                    f2h(records[list[ui] as usize * kvw as usize + da as usize + d])
                } else {
                    0
                };
                bad_gather += u64::from(vt[d * ucap + ui] != want);
            }
        }
        let qh: Vec<u16> = if gathers {
            (0..rows.len() * ah as usize)
                .flat_map(|n| {
                    let row = t * key.tile as usize + n / ah as usize;
                    proj[row * qkvs as usize + (n % ah as usize) * da as usize..][..da as usize]
                        .iter()
                        .map(|v| f2h(*v))
                })
                .collect()
        } else {
            halves(&gpu.read_u32(
                bufs.xh,
                (t * tt * da as usize / 2) as u64,
                rows.len() * (ah * da) as usize / 2,
            )?)
        };
        for (n, got) in qh.chunks(da as usize).enumerate() {
            let row = t * key.tile as usize + n / ah as usize;
            let src = &proj[row * qkvs as usize + (n % ah as usize) * da as usize..][..da as usize];
            bad_gather += got.iter().zip(src).filter(|(a, b)| **a != f2h(**b)).count() as u64;
        }
        // Products, weights and sums of sampled rows and heads.
        let step_n = if full {
            1
        } else {
            (rows.len() * ah as usize / 6).max(1)
        };
        let mut v1: Vec<Verdict> = Vec::new();
        let mut v2: Vec<Verdict> = Vec::new();
        for n in (0..rows.len() * ah as usize).step_by(step_n) {
            let row = t * key.tile as usize + n / ah as usize;
            let h = n % ah as usize;
            let tok = row * ah as usize + h;
            let lg = gpu.read_f32(bufs.lg, (tok * step) as u64, u)?;
            let qv: Vec<f32> = qh[n * da as usize..][..da as usize]
                .iter()
                .map(|x| h2f(*x))
                .collect();
            for ui in (0..u).step_by(step_u) {
                let kv: Vec<f32> = kh[ui * da as usize..][..da as usize]
                    .iter()
                    .map(|x| h2f(*x))
                    .collect();
                v1.push(check_output(&kv, &qv, Tail::Plain, 0.0, lg[ui]));
            }
            let (w, den) = weights_of(&lg, &ranks[n / ah as usize], s.inv_root());
            let pw = gpu.read_u32(
                bufs.xh,
                (key.ph_base() as usize + tok * step) as u64 / 2,
                upad / 2,
            )?;
            let ph = halves(&pw);
            bad_weights += ph.iter().zip(&w).filter(|(a, b)| a != b).count() as u64;
            let den_dev = f32::from_bits(tab[key.tab_den() as usize + tok]);
            bad_den += u64::from(den_dev.to_bits() != den.to_bits());
            let num = gpu.read_f32(
                bufs.lg,
                (key.num_base() as usize + tok * da as usize) as u64,
                da as usize,
            )?;
            let pv: Vec<f32> = ph.iter().map(|x| h2f(*x)).collect();
            for d in (0..da as usize).step_by(step_d) {
                let col: Vec<f32> = vt[d * ucap..][..upad].iter().map(|x| h2f(*x)).collect();
                v2.push(check_output(&col, &pv, Tail::Plain, 0.0, num[d]));
            }
        }
        tot.add(&format!("tile {t} query-key"), &v1);
        tot.add(&format!("tile {t} weights-values"), &v2);
    }
    exact.insert("tiles_with_wrong_union".into(), json!(bad_union));
    exact.insert("wrong_list_indices".into(), json!(bad_rank));
    exact.insert("wrong_fp16_inputs".into(), json!(bad_gather));
    exact.insert("wrong_weights".into(), json!(bad_weights));
    exact.insert("wrong_weight_sums".into(), json!(bad_den));
    Ok(SumsCheck {
        exact,
        bound: tot,
        union_total,
        tiles,
    })
}

/// Counts the outputs of the division that differ from the twin on the
/// device's own weighted sums and weight sums; `mixed`: the mixed output of
/// the batch's `nq` rows.
pub fn check_division(
    gpu: &Gpu,
    key: &UnionKey,
    bufs: &UnionBufs,
    mixed: &[f32],
    nq: u32,
) -> Result<u64> {
    check_mixed(gpu, key, bufs, Mixed::F32(mixed), nq)
}

/// The mixed output of a batch as its last writer left it.
#[derive(Debug, Clone, Copy)]
pub enum Mixed<'a> {
    /// One `f32` per value ([`UnionKey::norm_glsl`]).
    F32(&'a [f32]),
    /// Two halves per word, the lower one first (the same kernel through
    /// [`super::direct_x::post`]).
    Packed(&'a [u32]),
}

/// First word and number of words of the mixed output of the rows
/// `q0 .. q0 + nq` in a region that starts at word `base`. Packed rows
/// follow each other without a gap: half the stride, not just half the
/// length.
pub fn mixed_words(base: u32, q0: u32, nq: u32, width: u32, packed: bool) -> (u64, usize) {
    let stride = if packed { width / 2 } else { width };
    (
        u64::from(base) + u64::from(q0) * u64::from(stride),
        nq as usize * stride as usize,
    )
}

/// [`check_division`] for either form of the output.
pub fn check_mixed(
    gpu: &Gpu,
    key: &UnionKey,
    bufs: &UnionBufs,
    mixed: Mixed<'_>,
    nq: u32,
) -> Result<u64> {
    let (ah, da) = (key.shape.heads, key.shape.head_dim);
    let num = gpu.read_f32(bufs.lg, key.num_base(), (nq * ah * da) as usize)?;
    let den = gpu.read_u32(bufs.tab, u64::from(key.tab_den()), (nq * ah) as usize)?;
    wrong_divisions(&num, &den, da as usize, mixed)
}

/// Values of `mixed` that are not, bit for bit, the twin's quotient of
/// `sums` (`da` per row and head) and the weight sums `den` (`f32` bits);
/// packed values against the quotient rounded once to FP16.
fn wrong_divisions(sums: &[f32], den: &[u32], da: usize, mixed: Mixed<'_>) -> Result<u64> {
    let have = match mixed {
        Mixed::F32(v) => v.len(),
        Mixed::Packed(v) => v.len() * 2,
    };
    if have != sums.len() || sums.len() != den.len() * da {
        return Err(Error::Range("mixed output of the division check".into()));
    }
    let mut bad = 0u64;
    for (tok, (row, d)) in sums.chunks(da).zip(den).enumerate() {
        for (i, want) in divide(row, f32::from_bits(*d)).into_iter().enumerate() {
            let at = tok * da + i;
            bad += u64::from(match mixed {
                Mixed::F32(v) => v[at].to_bits() != want.to_bits(),
                Mixed::Packed(v) => {
                    (v[at / 2] >> (16 * (at % 2))) as u16 != super::direct_x::half(want)
                }
            });
        }
    }
    Ok(bad)
}

/// Runs one configuration: the union attention on synthetic data, every
/// exact stage compared with the twin on the device's own inputs, sampled
/// outputs of both products checked against the bound of the class, the
/// time per row; with `baseline` the row-by-row kernels of the path on the
/// same data and the largest difference of the two mixed outputs relative
/// to the root mean square of the row-by-row output.
pub fn rig(gpu: &mut Gpu, kernels: &mut Kernels, cfg: &RigConfig) -> Result<Value> {
    let s = cfg.shape;
    let (ah, da, topk) = (s.heads, s.head_dim, s.topk);
    if cfg.rows == 0 || cfg.context < cfg.rows {
        return Err(Error::Range("rig: rows must fit the context".into()));
    }
    let key = UnionKey {
        pad: 0,
        shape: s,
        tile: cfg.tile,
        batch: cfg.rows,
        context: cfg.context,
    };
    key.check()?;
    let base = cfg.context - cfg.rows;
    let nq = cfg.rows;
    let kvw = 2 * da;
    let akey = |kernel| PfAttnKey {
        kernel,
        shape: s,
        context: cfg.context,
        strict: true,
    };
    let k0 = akey(PfAttnKernel::Chunk);
    let qkvs = k0.qkv_stride();
    // Attention work buffer: projections, selections, chunk partials, two
    // mixed outputs (row by row, union).
    let qkv = 0u32;
    let sel = qkv + nq * qkvs;
    let part = sel + nq * topk;
    let mixed_ref = part + nq * k0.chunks() * k0.part_words();
    let mixed = mixed_ref + nq * ah * da;
    let aw_words = mixed + nq * ah * da;
    let mirror_f = crate::synth::random_vec((cfg.context * kvw) as usize, 1.0, 0x0a77_0001);
    let proj = crate::synth::random_vec((nq * qkvs) as usize, 1.0, 0x0a77_0002);
    let sels = synthetic_selections(base + 1, nq, topk, cfg.churn, 0x0a77_0003);
    let mut made: Vec<BufferId> = Vec::new();
    let mut ubufs: Option<UnionBufs> = None;
    let r = (|| -> Result<Value> {
        let mut mk = |gpu: &mut Gpu, bytes: u64| -> Result<BufferId> {
            let b = gpu.create_buffer(bytes.max(16))?;
            made.push(b);
            Ok(b)
        };
        let awb = mk(gpu, u64::from(aw_words) * 4)?;
        let mirror = mk(gpu, mirror_f.len() as u64 * 4)?;
        let params = mk(gpu, 256)?;
        let scores = mk(gpu, 256)?;
        let bufs = UnionBufs::new_for(gpu, &key, &cfg.products)?;
        ubufs = Some(bufs);
        gpu.write_f32(awb, u64::from(qkv), &proj)?;
        gpu.write_f32(mirror, 0, &mirror_f)?;
        for (u, row) in sels.iter().enumerate() {
            if row.len() as u32 == topk && base + u as u32 + 1 > topk {
                gpu.write_u32(awb, u64::from(sel) + u as u64 * u64::from(topk), row)?;
            }
        }
        let io = UnionIo {
            awb,
            mirror,
            params,
            qkv,
            sel,
            mixed,
            kv_off: 0,
        };
        let pipes = pipelines(gpu, kernels, &key, &cfg.products)?;
        // Cautious rates for the first run; the timed run plans with the
        // measured times.
        let slow = PfCost {
            flops_per_s: 2e12,
            bytes_per_s: 2e9,
            ..PfCost::default()
        };
        let mut report = serde_json::Map::new();
        report.insert("context".into(), json!(cfg.context));
        report.insert("rows".into(), json!(nq));
        report.insert("tile".into(), json!(cfg.tile));
        report.insert("products".into(), json!(cfg.products.name()));
        report.insert("churn".into(), json!(cfg.churn));
        report.insert("buffer_bytes".into(), json!(key.bytes_for(&cfg.products)));
        // 1. Sums, then the checks on the device's own values, then the
        // division.
        let sums = pieces(
            &key,
            &pipes,
            &bufs,
            &io,
            base,
            0,
            nq,
            &slow,
            "rig",
            Part::Sums,
        )?;
        let (_, l1, _) = run_pieces(gpu, sums, nq, 0, cfg.budget_s)?;
        let checked = check_sums(
            gpu,
            &key,
            &bufs,
            &cfg.products,
            &mirror_f,
            &proj,
            &sels,
            nq,
            cfg.full_twin,
        )?;
        let (mut exact, tot, union_total, tiles) = (
            checked.exact,
            checked.bound,
            checked.union_total,
            checked.tiles,
        );
        // 2. The division, compared with the twin on the device's sums.
        let div = pieces(
            &key,
            &pipes,
            &bufs,
            &io,
            base,
            0,
            nq,
            &slow,
            "rig",
            Part::Divide,
        )?;
        run_pieces(gpu, div, nq, 0, cfg.budget_s)?;
        let got = gpu.read_f32(awb, u64::from(mixed), (nq * ah * da) as usize)?;
        let bad_div = check_division(gpu, &key, &bufs, &got, nq)?;
        exact.insert("wrong_divisions".into(), json!(bad_div));
        if cfg.full_twin {
            let keys: Vec<f32> = mirror_f
                .chunks(kvw as usize)
                .flat_map(|r| r[..da as usize].to_vec())
                .collect();
            let values: Vec<f32> = mirror_f
                .chunks(kvw as usize)
                .flat_map(|r| r[da as usize..].to_vec())
                .collect();
            let queries: Vec<f32> = proj
                .chunks(qkvs as usize)
                .flat_map(|r| r[..(ah * da) as usize].to_vec())
                .collect();
            let want = twin_mixed(
                &TwinInput {
                    shape: s,
                    keys: &keys,
                    values: &values,
                    queries: &queries,
                    selections: &sels,
                },
                cfg.tile as usize,
            );
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            exact.insert("mixed_values_differing_from_twin".into(), json!(differ));
        }
        let exact_ok = exact.values().all(|v| v.as_u64() == Some(0));
        report.insert("exact_stages".into(), Value::Object(exact));
        report.insert("exact_stages_ok".into(), json!(exact_ok));
        report.insert("bound".into(), tot.report());
        report.insert(
            "union_per_topk".into(),
            json!(union_total as f64 / f64::from(tiles) / f64::from(topk)),
        );
        // 3. Time: every stage alone (cautious plan), then all together
        // planned with twice the measured time per unit.
        let all = pieces(
            &key,
            &pipes,
            &bufs,
            &io,
            base,
            0,
            nq,
            &slow,
            "rig",
            Part::All,
        )?;
        let mut stage_s = Vec::new();
        let mut longest = l1;
        let mut tuned = Vec::new();
        for p in &all {
            let (t, l, _) = run_pieces(gpu, vec![p.clone()], nq, cfg.rounds.min(2), cfg.budget_s)?;
            longest = longest.max(l);
            let mut q = p.clone();
            if let crate::seq::Stage::Work(w) = &mut q.stage {
                stage_s.push(json!({"stage": w.label, "seconds": t}));
                w.seconds_per_unit = (2.0 * t / f64::from(w.max_units.max(1))).max(1e-7);
            }
            tuned.push(q);
        }
        let (total, l, subs) = run_pieces(gpu, tuned, nq, cfg.rounds, cfg.budget_s)?;
        longest = longest.max(l);
        report.insert("stages".into(), json!(stage_s));
        report.insert("seconds".into(), json!(total));
        report.insert("submissions".into(), json!(subs));
        report.insert("us_per_row".into(), json!(total / f64::from(nq) * 1e6));
        if cfg.baseline {
            let mut pc = [0u32; PC_WORDS];
            pc[3] = qkv;
            pc[5] = base;
            pc[6] = 0;
            pc[10] = sel;
            pc[11] = part;
            pc[12] = mixed_ref;
            let abufs = [params, awb, mirror, params, scores];
            let mut ps = Vec::new();
            for (kernel, x, name) in [
                (PfAttnKernel::ChunkKloop, k0.chunks(), "attention"),
                (PfAttnKernel::Sum, (ah * da / 4).div_ceil(64), "combine"),
            ] {
                let k = akey(kernel);
                let spirv = kernels.compiler.spirv(&k.glsl()?)?;
                let pipe = gpu.pipeline(&k.id(), &spirv)?;
                ps.push(Piece {
                    cut: Cut::Units,
                    ..Piece::plain(
                        work(
                            format!("rig {name}"),
                            pipe,
                            abufs,
                            pc,
                            x,
                            nq,
                            if name == "attention" { 400e-6 } else { 20e-6 },
                            true,
                        ),
                        Live::Fixed(nq),
                    )
                });
            }
            let (t, l, _) = run_pieces(gpu, ps, nq, cfg.rounds, cfg.budget_s)?;
            longest = longest.max(l);
            report.insert(
                "row_by_row_us_per_row".into(),
                json!(t / f64::from(nq) * 1e6),
            );
            let want = gpu.read_f32(awb, u64::from(mixed_ref), (nq * ah * da) as usize)?;
            let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64)
                .sqrt();
            let dmax = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0.0, f64::max);
            report.insert(
                "max_difference_to_row_by_row_per_rms".into(),
                json!(dmax / rms.max(1e-30)),
            );
        }
        report.insert("longest_submission_s".into(), json!(longest));
        Ok(Value::Object(report))
    })();
    for b in made {
        gpu.destroy_buffer(b);
    }
    if let Some(b) = ubufs {
        b.free(gpu);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_twin::pvariant::fp16;

    #[test]
    fn half_bits_round_like_the_class() {
        let mut vals = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            65519.9,
            65520.0,
            1e9,
            -1e9,
            5.9604645e-8,
            2.9802322e-8,
            2.9802326e-8,
            1.4901161e-8,
            6.1035156e-5,
            6.1e-5,
            0.333_333_34,
        ];
        let mut x = 0x1234_5678u32;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let f = f32::from_bits(x);
            if f.is_finite() {
                vals.push(f);
            }
        }
        for v in vals {
            let h = f2h(v);
            let want = fp16(v);
            if want.is_infinite() {
                assert_eq!(h & 0x7fff, 0x7c00, "{v:e}");
            } else {
                assert_eq!(h2f(h).to_bits(), want.to_bits(), "{v:e}");
            }
        }
    }

    // The last batch of a chunk of 1,900 rows, as the packed division
    // kernel leaves it: uvec2 index p12 / 2 + (p9 + u) * (AH * DA / 4) + e.
    #[test]
    fn packed_divisions_are_read_where_the_kernel_writes_them() {
        const AH: usize = 16;
        const DA: usize = 256;
        const W: usize = AH * DA;
        let (base, q0, nq) = (64u32, 1792u32, 108u32);
        let n = nq as usize * W;
        let mut sums: Vec<f32> = crate::synth::random_vec(n, 40.0, 0x0d1f);
        // Midpoints, subnormal halves, overflow, signed zeros.
        let special = [
            f32::from_bits(0x3f80_1000),
            f32::from_bits(0x3f80_3000),
            f32::from_bits(0xbcf5_3000),
            2f32.powi(-25),
            -3.0 * 2f32.powi(-25),
            5.5 * 2f32.powi(-24),
            65519.996,
            65520.0,
            -70000.0,
            -0.0,
        ];
        sums[..special.len()].copy_from_slice(&special);
        let mut den = vec![1f32.to_bits(); nq as usize * AH];
        for (i, d) in den.iter_mut().enumerate().skip(1) {
            *d = (1.0 + i as f32 * 0.37).to_bits();
        }
        let want: Vec<f32> = sums
            .chunks(DA)
            .zip(&den)
            .flat_map(|(s, d)| divide(s, f32::from_bits(*d)))
            .collect();
        assert_eq!(want[..special.len()], special);
        let mut aw = vec![0u32; base as usize + (q0 + nq) as usize * W];
        for u in 0..nq as usize {
            for e in 0..W / 4 {
                let o = base as usize / 2 + (q0 as usize + u) * (W / 4) + e;
                let v = &want[u * W + 4 * e..][..4];
                let h = |i: usize| u32::from(super::super::direct_x::half(v[i]));
                aw[2 * o] = h(0) | (h(1) << 16);
                aw[2 * o + 1] = h(2) | (h(3) << 16);
            }
        }
        let count = |aw: &[u32], packed: bool| {
            let (at, len) = mixed_words(base, q0, nq, W as u32, packed);
            let got = &aw[at as usize..][..len];
            if packed {
                return wrong_divisions(&sums, &den, DA, Mixed::Packed(got)).unwrap();
            }
            let got: Vec<f32> = got.iter().map(|w| f32::from_bits(*w)).collect();
            wrong_divisions(&sums, &den, DA, Mixed::F32(&got)).unwrap()
        };
        // Read as f32 at the f32 address nothing fits: that place holds no
        // output of this chunk at all.
        let as_f32 = count(&aw, false);
        let zeros = want.iter().filter(|v| v.to_bits() == 0).count() as u64;
        assert_eq!(as_f32, n as u64 - zeros);
        assert_eq!(count(&aw, true), 0);
        // Every single flipped bit counts, at both ends and in between.
        let (at, len) = mixed_words(base, q0, nq, W as u32, true);
        for word in [0, 1, 4, len / 2, len - 1] {
            for bit in 0..32 {
                aw[at as usize + word] ^= 1 << bit;
                assert_eq!(count(&aw, true), 1, "word {word} bit {bit}");
                aw[at as usize + word] ^= 1 << bit;
            }
        }
        // A row further on is not this row.
        aw.copy_within(at as usize..at as usize + len - W / 2, at as usize + W / 2);
        assert!(count(&aw, true) > n as u64 / 2);
        // The f32 form keeps its exact comparison.
        let mut plain = want.clone();
        assert_eq!(
            wrong_divisions(&sums, &den, DA, Mixed::F32(&plain)).unwrap(),
            0
        );
        plain[77] = f32::from_bits(plain[77].to_bits() ^ 1);
        assert_eq!(
            wrong_divisions(&sums, &den, DA, Mixed::F32(&plain)).unwrap(),
            1
        );
        assert!(wrong_divisions(&sums, &den, DA, Mixed::Packed(&aw[..8])).is_err());
    }

    #[test]
    fn union_lists_and_indices() {
        let a = [1u32, 5, 9];
        let b = [2u32, 5, 7, 9];
        let (list, ranks) = union_of(&[&a, &b]);
        assert_eq!(list, vec![1, 2, 5, 7, 9]);
        assert_eq!(ranks, vec![vec![0, 2, 4], vec![1, 2, 3, 4]]);
    }

    #[test]
    fn weights_sum_to_their_sum_and_skip_foreign_positions() {
        let logits: Vec<f32> = (0..100).map(|i| (i as f32 * 0.37).sin() * 40.0).collect();
        let ranks: Vec<u32> = (0..100).filter(|i| i % 3 != 0).collect();
        let (w, den) = weights_of(&logits, &ranks, 0.0625);
        assert_eq!(w.len(), 128);
        for (r, h) in w.iter().enumerate() {
            if r >= 100 || r % 3 == 0 {
                assert_eq!(*h, 0);
            }
        }
        let plain: f64 = w.iter().map(|h| f64::from(h2f(*h))).sum();
        assert!((f64::from(den) - plain).abs() <= 1e-5 * plain);
        assert!(w.contains(&0x3c00), "the peak has weight one");
    }

    #[test]
    fn kernels_generate_and_translate() {
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            tile: 8,
            batch: 256,
            context: 20480,
        };
        let mut c = crate::compile::Compiler::new(None);
        let have = c.glslc_available();
        let mut srcs = vec![
            key.union_glsl().unwrap(),
            key.gather_glsl().unwrap(),
            key.soft_glsl().unwrap(),
            key.norm_glsl().unwrap(),
            twin_product_glsl(&key.shape, 64, 64, false).unwrap(),
            twin_product_glsl(&key.shape, 64, 64, true).unwrap(),
        ];
        for (id, g) in srcs.drain(..) {
            assert!(g.contains(&id));
            if have && let Err(e) = c.spirv(&g) {
                panic!("{id}: {e}");
            }
        }
        for v in [DENSE_WHX, DENSE_WHX128] {
            for values in [false, true] {
                for gather in [false, true] {
                    let (id, g) = if gather {
                        gather_product_glsl(&key.shape, &v, values).unwrap()
                    } else {
                        product_glsl(&key.shape, &v, values).unwrap()
                    };
                    assert!(g.contains(&id));
                    assert!(g.contains("tile_ * pc.p[13]"));
                    assert_eq!(g.contains("rwa[i_]"), gather);
                    if have && let Err(e) = crate::prefill::coop::translate(&g) {
                        panic!("{id}: {e}");
                    }
                }
            }
        }
        for values in [false, true] {
            let (id, g) = twin_product_glsl_opts(&key.shape, 64, 64, values, true).unwrap();
            if have && let Err(e) = c.spirv(&g) {
                panic!("{id}: {e}");
            }
        }
    }

    #[test]
    fn layout_stays_below_the_buffer_limit() {
        for (tile, batch, context) in [(8, 256, 20480), (16, 256, 20480), (64, 256, 131_072)] {
            let key = UnionKey {
                pad: 0,
                shape: AttnShape::NANO,
                tile,
                batch,
                context,
            };
            key.check().unwrap();
            assert!(key.bytes() < 4 << 30);
        }
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            tile: 64,
            batch: 2048,
            context: 262_144,
        };
        assert!(key.check().is_err());
    }
}
