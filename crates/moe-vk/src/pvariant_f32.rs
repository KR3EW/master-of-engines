//! Variants of the F32 prefill kernels (the many-row products of the first
//! kernel family), generated as GLSL with every per-output value in a named
//! scalar register: no indexed register arrays, so the compiler has nothing
//! to keep in scratch memory.
//!
//! Two classes:
//!
//! * **bit-equal**: the order of operations of the write kernels (and of the
//!   prefill kernels of [`crate::prefill`]): per output, the blocks of 32
//!   columns of a lane slot in ascending order, inside a block four
//!   interleaved partial sums `(x + y) + (z + w)`, times the block scale,
//!   added to the slot sum; slot sums combined by the pairwise tree of the
//!   write kernel (leaves in bit-reversed order). Twins:
//!   [`moe_twin::format::dense_reference`] and
//!   [`moe_twin::pvariant::expert_up`], [`moe_twin::pvariant::expert_down`].
//! * **fma**: the same order with fused multiply-add for the products and for
//!   the scaled block sum (a new rounding). Twins:
//!   [`moe_twin::variant::dense_fma`], [`moe_twin::pvariant::expert_up_fma`],
//!   [`moe_twin::pvariant::expert_down_fma`].
//!
//! Free parameters (no bit changes): workgroup tile, thread tile, blocks
//! staged per barrier, launch order of the tiles (groups of row tiles that
//! share the activations in the cache), layout of the staged blocks
//! (vectors over columns or component-major), the tokens of a thread
//! (interleaved, or contiguous so that whole waves skip empty rows of a
//! partial expert tile), prefetching the next slab into registers.
//!
//! Bindings and push constants follow the prefill kernels: 0 control (first
//! unit, live rows), 1 weights, 2 activations (`vec4`), 3 outputs, 4
//! parameters (unused), 5 tile table and pair list (experts).

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, RowPlan, WeightFormat, decoder, def, header};
use crate::mathfn;
use moe_twin::expert::ExpertShape;
use std::fmt::Write as _;

/// Rounding class of a variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Bit-equal to the write kernels.
    BitEqual,
    /// Fused multiply-add: a new rounding with its own twin.
    Fma,
}

impl Class {
    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            Class::BitEqual => "bit-equal",
            Class::Fma => "fma",
        }
    }
}

/// Layout of the staged blocks in workgroup memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inner {
    /// Eight `vec4` per row and block (four consecutive columns each).
    Vec4,
    /// Component-major: for each of the four partial sums its eight
    /// columns in two `vec4`; a partial sum is finished before the next
    /// begins (fewer registers per output).
    CompMajor,
}

/// A variant of the tiled product (dense rows or grouped expert
/// up-projection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProdVariant {
    /// Name in the search.
    pub name: &'static str,
    /// Matrix rows per workgroup.
    pub tm: u32,
    /// Activation rows per workgroup (for experts: the tile height).
    pub tn: u32,
    /// Matrix rows per thread.
    pub tmt: u32,
    /// Activation rows per thread.
    pub tnt: u32,
    /// Blocks of 32 columns staged per barrier pair.
    pub kb: u32,
    /// Launch order: row tiles per band (1: plain order).
    pub group: u32,
    /// Staged layout.
    pub inner: Inner,
    /// A thread's activation rows are contiguous (and a thread whose rows
    /// all lie beyond a partial tile skips the arithmetic).
    pub contiguous: bool,
    /// Load the next slab into registers while the current one is used.
    pub prefetch: bool,
    /// Rounding class.
    pub class: Class,
}

impl ProdVariant {
    /// Threads per workgroup.
    pub fn threads(&self) -> u32 {
        (self.tm / self.tmt.max(1)) * (self.tn / self.tnt.max(1))
    }

    /// Checks the parameters.
    pub fn check(&self) -> Result<()> {
        let t = self.threads();
        let ok = self.tmt > 0
            && self.tnt > 0
            && self.tm.is_multiple_of(self.tmt)
            && self.tn.is_multiple_of(self.tnt)
            && self.tmt * self.tnt <= 32
            && (32..=512).contains(&t)
            && t.is_power_of_two()
            && (1..=8).contains(&self.kb)
            && (1..=64).contains(&self.group);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "prefill variant {self:?} is not supported"
            )))
        }
    }

    /// Bytes of workgroup memory.
    pub fn shared_bytes(&self) -> u32 {
        self.kb * (self.tm + self.tn) * 9 * 16 + self.kb * self.tm * 4
    }
}

/// A variant of the grouped expert down-projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DownVariant {
    /// Name in the search.
    pub name: &'static str,
    /// Outputs per workgroup (multiple of 8).
    pub tm: u32,
    /// Rows per tile.
    pub tn: u32,
    /// Output quads per thread.
    pub tqt: u32,
    /// Rows per thread.
    pub tnt: u32,
    /// Columns staged per barrier pair (multiple of 16).
    pub cs: u32,
    /// Contiguous rows per thread with skipping (see [`ProdVariant`]).
    pub contiguous: bool,
    /// Rounding class.
    pub class: Class,
}

impl DownVariant {
    /// Threads per workgroup.
    pub fn threads(&self) -> u32 {
        (self.tm / 4 / self.tqt.max(1)) * (self.tn / self.tnt.max(1))
    }

    /// Checks the parameters.
    pub fn check(&self, shape: &ExpertShape) -> Result<()> {
        let t = self.threads();
        let ok = self.tm.is_multiple_of(8)
            && shape.latent.is_multiple_of(self.tm)
            && self.tqt > 0
            && self.tnt > 0
            && (self.tm / 4).is_multiple_of(self.tqt)
            && self.tn.is_multiple_of(self.tnt)
            && self.tqt * self.tnt <= 32
            && (32..=512).contains(&t)
            && t.is_power_of_two()
            && self.cs.is_multiple_of(16)
            && self.cs > 0
            && shape.hidden.is_multiple_of(self.cs);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "down variant {self:?} is not supported"
            )))
        }
    }

    /// Bytes of workgroup memory.
    pub fn shared_bytes(&self) -> u32 {
        self.cs * (self.tm / 4 + 1) * 16 + self.tn * (self.cs + 1) * 4
    }
}

/// What the tiled product computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProdKind {
    /// Rows `0..live` of a region; outputs stored.
    Dense {
        /// Weight format.
        format: WeightFormat,
        /// Matrix columns.
        cols: u32,
        /// Lanes per row of the write kernel (order of summation).
        lpr: u32,
    },
    /// Grouped expert up-projection (MXFP4 `w1`, activation tail).
    ExpertUp {
        /// Expert shape.
        shape: ExpertShape,
    },
}

impl ProdKind {
    /// A dense kind with the order of a write-kernel plan.
    pub fn dense(format: WeightFormat, cols: u32, plan: RowPlan) -> ProdKind {
        ProdKind::Dense {
            format,
            cols,
            lpr: plan.lanes_per_row(),
        }
    }

    fn name(&self) -> String {
        match self {
            ProdKind::Dense { format, cols, lpr } => {
                format!("dense-{}-c{cols}-lpr{lpr}", format.name())
            }
            ProdKind::ExpertUp { shape } => format!("up-{}", shape.name()),
        }
    }
}

/// Identifier of a generated product kernel.
pub fn prod_id(v: &ProdVariant, kind: &ProdKind) -> String {
    format!(
        "pv-f32/{}/{}/t{}x{}-{}x{}-kb{}-g{}/{}",
        kind.name(),
        v.name,
        v.tm,
        v.tn,
        v.tmt,
        v.tnt,
        v.kb,
        v.group,
        v.class.name()
    )
}

/// Identifier of a generated down-projection kernel.
pub fn down_id(v: &DownVariant, shape: &ExpertShape) -> String {
    format!(
        "pv-f32/down-{}/{}/t{}x{}-{}x{}-cs{}/{}",
        shape.name(),
        v.name,
        v.tm,
        v.tn,
        v.tqt,
        v.tnt,
        v.cs,
        v.class.name()
    )
}

fn hexdef(s: &mut String, name: &str, v: f32) {
    let _ = writeln!(s, "#define {name} uintBitsToFloat(0x{:08x}u)", v.to_bits());
}

/// The block order and the slots that end with each step (see the
/// prefill kernels: slots in bit-reversed order, empty slots right after
/// the slot before them).
fn order_tables(nblk: u32, lpr: u32) -> String {
    let levels = lpr.trailing_zeros();
    let bitrev = |m: u32| {
        if levels == 0 {
            0
        } else {
            m.reverse_bits() >> (32 - levels)
        }
    };
    let mut ord = Vec::new();
    let mut cm0 = Vec::new();
    let mut cmn = Vec::new();
    let mut m = 0u32;
    while m < lpr {
        let q = bitrev(m);
        let mut k = q;
        while k < nblk {
            ord.push(k);
            cm0.push(u32::MAX);
            cmn.push(0u32);
            k += lpr;
        }
        let mut n = 1u32;
        while m + n < lpr && bitrev(m + n) >= nblk {
            n += 1;
        }
        let last = cm0.len() - 1;
        cm0[last] = m;
        cmn[last] = n;
        m += n;
    }
    let list = |v: &[u32]| {
        v.iter()
            .map(|x| format!("{x}u"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "const uint ORD[NBLK] = uint[]({});\nconst uint CM0[NBLK] = uint[]({});\nconst uint CMN[NBLK] = uint[]({});\n",
        list(&ord),
        list(&cm0),
        list(&cmn)
    )
}

/// Identifier of an up-projection kernel on the T64 record layout.
pub fn prod_id_t64(v: &ProdVariant, kind: &ProdKind) -> String {
    format!("{}/t64", prod_id(v, kind))
}

/// The grouped up-projection on records of the T64 up layout
/// ([`moe_twin::variant2::UpLayout::T64`]: tiles of 64 rows, per chunk of
/// four blocks the code words block by block for all 64 rows, then one
/// scale word per row). Same order of operations as [`prod_glsl`]; only the
/// word addresses differ.
pub fn prod_glsl_t64(v: &ProdVariant, kind: &ProdKind) -> Result<String> {
    let ProdKind::ExpertUp { shape } = *kind else {
        return Err(Error::Plan(
            "the T64 layout is a layout of expert records".into(),
        ));
    };
    if !shape.hidden.is_multiple_of(64) {
        return Err(Error::Plan(format!(
            "the T64 layout needs hidden % 64 == 0, not {}",
            shape.hidden
        )));
    }
    let base = prod_glsl(v, kind)?;
    let mut s = base.replacen(&prod_id(v, kind), &prod_id_t64(v, kind), 1);
    let mut n = 0;
    for w in 0..64 {
        for b in 0..4 {
            let from = format!("W.w[wcb{w} + k_ * BITS + {b}u]");
            if s.contains(&from) {
                s = s.replace(&from, &format!("W.w[wbase + T64C(r0 + wr{w}, k_, {b}u)]"));
                n += 1;
            }
        }
        let from = format!("BLOCK_SCALE(wcb{w} + CODE_WORDS, k_)");
        if s.contains(&from) {
            s = s.replace(&from, &format!("T64SC(r0 + wr{w}, k_)"));
            n += 1;
        }
    }
    if n == 0 || s.contains("W.w[wcb") || s.contains("BLOCK_SCALE(wcb") {
        return Err(Error::Plan(
            "T64 up-projection: weight loads not found".into(),
        ));
    }
    let defs = "#define T64_TW (64u * ROW_WORDS)\n\
#define T64_CW (64u * 17u)\n\
#define T64C(r, k, b) (((r) >> 6u) * T64_TW + ((k) >> 2u) * T64_CW + ((((k) & 3u) * 64u + ((r) & 63u)) * 4u) + (b))\n\
#define T64SW(r, m) (((r) >> 6u) * T64_TW + (m) * T64_CW + min(4u, NBLK - 4u * (m)) * 256u + ((r) & 63u))\n\
#define T64SC(r, k) e8m0((W.w[wbase + T64SW(r, (k) >> 2u)] >> (((k) & 3u) * 8u)) & 255u)\n";
    let at = s
        .find("void main()")
        .ok_or_else(|| Error::Plan("T64 up-projection: no main".into()))?;
    s.insert_str(at, defs);
    Ok(s)
}

/// Generates the GLSL of a product variant.
pub fn prod_glsl(v: &ProdVariant, kind: &ProdKind) -> Result<String> {
    v.check()?;
    let (format, cols, lpr, expert) = match *kind {
        ProdKind::Dense { format, cols, lpr } => (format, cols, lpr, None),
        ProdKind::ExpertUp { shape } => {
            shape.check().map_err(|e| Error::Plan(e.to_string()))?;
            (WeightFormat::MXFP4, shape.latent, 1, Some(shape))
        }
    };
    format.check()?;
    if cols == 0 || !cols.is_multiple_of(32) || !lpr.is_power_of_two() || lpr > 256 {
        return Err(Error::Plan(format!(
            "variant {}: {cols} columns, {lpr} lanes per row",
            v.name
        )));
    }
    let id = prod_id(v, kind);
    let ls = v.threads();
    let (tgm, tgn) = (v.tm / v.tmt, v.tn / v.tnt);
    let wt = (v.kb * v.tm * 2).div_ceil(ls);
    let xt = (v.kb * v.tn * 8).div_ceil(ls);
    let levels = lpr.trailing_zeros();
    let bits = format.bits();
    let mut s = header(ls, true, &id);
    for (n, val) in [
        ("NBLK", cols / 32),
        ("BITS", bits),
        ("CODE_WORDS", format.code_words(cols)),
        ("ROW_WORDS", format.row_words(cols)),
        ("LPR", lpr),
        ("TM", v.tm),
        ("TN", v.tn),
        ("TGM", tgm),
        ("TGN", tgn),
        ("KB", v.kb),
        ("WSTR", 9),
        ("AHEAD", 1),
        ("GROUP", v.group),
        ("MODE", u32::from(expert.is_some())),
    ] {
        def(&mut s, n, val);
    }
    if let Some(sh) = expert {
        def(&mut s, "MROWS", sh.hidden);
        def(&mut s, "TILE_WORDS", crate::prefill::kern::TILE_WORDS);
        hexdef(&mut s, "M_CLAMP", moe_twin::expert::EXPERT_CLAMP);
        hexdef(&mut s, "M_INV_CLAMP", 1.0 / moe_twin::expert::EXPERT_CLAMP);
    }
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    s.push_str(&mathfn::glsl());
    s.push_str(&order_tables(cols / 32, lpr));
    s.push_str(
        r#"
shared vec4 ws[KB * TM * WSTR];
shared float wsc[KB * TM];
shared vec4 xs[KB * TN * WSTR];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tr = tid % TGM;
    uint tc = tid / TGM;
#if MODE == 0
    uint gx = gl_NumWorkGroups.x;
    uint gy = gl_NumWorkGroups.y;
    uint wx = gl_WorkGroupID.x;
    uint wy = gl_WorkGroupID.y;
#if GROUP > 1
    // Bands of GROUP row tiles: all token tiles of a band before the next
    // band, so the activations of a token tile serve GROUP row tiles.
    uint lin = wy * gx + wx;
    uint band = lin / (GROUP * gx);
    uint first_y = band * GROUP;
    uint gsz = min(GROUP, gy - first_y);
    uint inb = lin - band * GROUP * gx;
    wy = first_y + inb % gsz;
    wx = inb / gsz;
#endif
    uint unit = FIRST + wy + pc.p[15];
    uint r0 = unit * TM;
    uint n0 = wx * TN;
    uint live = LIVE;
    if (n0 >= live) return;
    uint nrows = min(TN, live - n0);
    uint wbase = pc.p[2];
    uint mrows = pc.p[1];
#else
    uint tb = pc.p[9] + (FIRST + gl_WorkGroupID.y + pc.p[15]) * TILE_WORDS;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint r0 = gl_WorkGroupID.x * TM;
    uint wbase = pc.p[2] + e * pc.p[3];
    uint mrows = MROWS;
#endif
"#,
    );
    // Staging tasks of this thread.
    for w in 0..wt {
        let _ = writeln!(
            s,
            "    uint wi{w} = tid + {w}u * LS;\n    bool won{w} = wi{w} < KB * TM * 2u;\n    uint wb{w} = wi{w} / (TM * 2u);\n    uint wr{w} = (wi{w} % (TM * 2u)) >> 1u;\n    uint wh{w} = wi{w} & 1u;\n    bool wlive{w} = won{w} && r0 + wr{w} < mrows;\n    uint wcb{w} = wbase + (r0 + wr{w}) * ROW_WORDS;\n    float sv{w} = 0.0;"
        );
        for b in 0..bits {
            let _ = writeln!(s, "    uint wv{w}_{b} = 0u;");
        }
    }
    for x in 0..xt {
        let src = if expert.is_some() {
            format!("(xlive{x} ? T.t[pc.p[10] + p0 + xn{x}] : 0u)")
        } else {
            format!("(n0 + xn{x})")
        };
        let _ = writeln!(
            s,
            "    uint xi{x} = tid + {x}u * LS;\n    bool xon{x} = xi{x} < KB * TN * 8u;\n    uint xb{x} = xi{x} / (TN * 8u);\n    uint xn{x} = (xi{x} % (TN * 8u)) >> 3u;\n    uint xj{x} = xi{x} & 7u;\n    bool xlive{x} = xon{x} && xn{x} < nrows;\n    uint xa{x} = ((pc.p[4] + {src} * pc.p[5]) >> 2u) + xj{x};\n    vec4 xv{x} = vec4(0.0);"
        );
    }
    // Rows and tokens of this thread.
    for i in 0..v.tmt {
        let _ = writeln!(s, "    uint rr{i} = tr + {i}u * TGM;");
    }
    for l in 0..v.tnt {
        let e = if v.contiguous {
            format!("tc * {}u + {l}u", v.tnt)
        } else {
            format!("tc + {l}u * TGN")
        };
        let _ = writeln!(s, "    uint nn{l} = {e};");
    }
    let skip = if v.contiguous {
        format!("tc * {}u >= nrows", v.tnt)
    } else {
        "false".to_string()
    };
    let _ = writeln!(s, "    bool idle = {skip};");
    let outs: Vec<(u32, u32)> = (0..v.tmt)
        .flat_map(|i| (0..v.tnt).map(move |l| (i, l)))
        .collect();
    for (i, l) in &outs {
        let _ = write!(s, "    PREC float acc_{i}_{l} = 0.0;");
        for lv in 0..levels {
            let _ = write!(s, " PREC float s{lv}_{i}_{l} = 0.0;");
        }
        s.push('\n');
    }
    // LOAD(slab start `s0`).
    let mut load = String::new();
    for w in 0..wt {
        let _ = write!(
            load,
            "        if (wlive{w} && s0 + wb{w} < NBLK) {{\n            uint k_ = ORD[s0 + wb{w}];\n"
        );
        for b in 0..bits {
            let _ = writeln!(
                load,
                "            wv{w}_{b} = W.w[wcb{w} + k_ * BITS + {b}u];"
            );
        }
        let _ = writeln!(
            load,
            "            sv{w} = BLOCK_SCALE(wcb{w} + CODE_WORDS, k_);\n        }}"
        );
    }
    for x in 0..xt {
        let _ = writeln!(
            load,
            "        xv{x} = vec4(0.0);\n        if (xlive{x} && s0 + xb{x} < NBLK) xv{x} = XV.x[xa{x} + ORD[s0 + xb{x}] * 8u];"
        );
    }
    // STORE into workgroup memory.
    let mut store = String::new();
    for w in 0..wt {
        let _ = writeln!(store, "        if (won{w}) {{");
        for b in 0..bits {
            let _ = writeln!(store, "            blk[{b}] = wv{w}_{b};");
        }
        let _ = writeln!(
            store,
            "            uint wbase_ = (wb{w} * TM + wr{w}) * WSTR;"
        );
        for jj in 0..4u32 {
            let _ = writeln!(
                store,
                "            {{ uint j_ = wh{w} * 4u + {jj}u; vec4 v_ = wlive{w} ? DEC4(0u, j_) : vec4(0.0);"
            );
            match v.inner {
                Inner::Vec4 => {
                    let _ = writeln!(store, "              ws[wbase_ + j_] = v_; }}");
                }
                Inner::CompMajor => {
                    let _ = writeln!(
                        store,
                        "              for (uint c_ = 0u; c_ < 4u; c_++) ws[wbase_ + c_ * 2u + (j_ >> 2u)][j_ & 3u] = v_[c_]; }}"
                    );
                }
            }
        }
        let _ = writeln!(
            store,
            "            if (wh{w} == 0u) wsc[wb{w} * TM + wr{w}] = wlive{w} ? sv{w} : 0.0;\n        }}"
        );
    }
    for x in 0..xt {
        match v.inner {
            Inner::Vec4 => {
                let _ = writeln!(
                    store,
                    "        if (xon{x}) xs[(xb{x} * TN + xn{x}) * WSTR + xj{x}] = xv{x};"
                );
            }
            Inner::CompMajor => {
                let _ = writeln!(
                    store,
                    "        if (xon{x}) for (uint c_ = 0u; c_ < 4u; c_++) xs[(xb{x} * TN + xn{x}) * WSTR + c_ * 2u + (xj{x} >> 2u)][xj{x} & 3u] = xv{x}[c_];"
                );
            }
        }
    }
    // One block's arithmetic.
    let fma = v.class == Class::Fma;
    let mut block = String::new();
    match v.inner {
        Inner::Vec4 => {
            for (i, l) in &outs {
                let _ = writeln!(block, "                PREC vec4 t_{i}_{l} = vec4(0.0);");
            }
            block.push_str("                for (uint j = 0u; j < 8u; j++) {\n");
            for i in 0..v.tmt {
                let _ = writeln!(
                    block,
                    "                    vec4 a{i} = ws[(b * TM + rr{i}) * WSTR + j];"
                );
            }
            for l in 0..v.tnt {
                let _ = writeln!(
                    block,
                    "                    vec4 x{l} = xs[(b * TN + nn{l}) * WSTR + j];"
                );
            }
            for (i, l) in &outs {
                if fma {
                    let _ = writeln!(
                        block,
                        "                    t_{i}_{l} = fma(a{i}, x{l}, t_{i}_{l});"
                    );
                } else {
                    let _ = writeln!(
                        block,
                        "                    {{ PREC vec4 p_ = a{i} * x{l}; t_{i}_{l} += p_; }}"
                    );
                }
            }
            block.push_str("                }\n");
            for (i, l) in &outs {
                let _ = writeln!(
                    block,
                    "                {{ PREC float s01_ = t_{i}_{l}.x + t_{i}_{l}.y; PREC float s23_ = t_{i}_{l}.z + t_{i}_{l}.w; PREC float bs_ = s01_ + s23_; float sc_ = wsc[b * TM + rr{i}];"
                );
                if fma {
                    let _ = writeln!(
                        block,
                        "                  acc_{i}_{l} = fma(sc_, bs_, acc_{i}_{l}); }}"
                    );
                } else {
                    let _ = writeln!(
                        block,
                        "                  PREC float scl_ = sc_ * bs_; acc_{i}_{l} += scl_; }}"
                    );
                }
            }
        }
        Inner::CompMajor => {
            for (i, l) in &outs {
                let _ = writeln!(
                    block,
                    "                PREC float s01_{i}_{l} = 0.0; PREC float tz_{i}_{l} = 0.0; PREC float bs_{i}_{l} = 0.0;"
                );
            }
            for c in 0..4u32 {
                for (i, l) in &outs {
                    if c == 0 {
                        let _ = writeln!(block, "                PREC float tc_{i}_{l} = 0.0;");
                    } else {
                        let _ = writeln!(block, "                tc_{i}_{l} = 0.0;");
                    }
                }
                for h in 0..2u32 {
                    block.push_str("                {\n");
                    for i in 0..v.tmt {
                        let _ = writeln!(
                            block,
                            "                vec4 a{i}_ = ws[(b * TM + rr{i}) * WSTR + {}u];",
                            c * 2 + h
                        );
                    }
                    for l in 0..v.tnt {
                        let _ = writeln!(
                            block,
                            "                vec4 x{l}_ = xs[(b * TN + nn{l}) * WSTR + {}u];",
                            c * 2 + h
                        );
                    }
                    for (i, l) in &outs {
                        for comp in ["x", "y", "z", "w"] {
                            if fma {
                                let _ = writeln!(
                                    block,
                                    "                tc_{i}_{l} = fma(a{i}_.{comp}, x{l}_.{comp}, tc_{i}_{l});"
                                );
                            } else {
                                let _ = writeln!(
                                    block,
                                    "                {{ PREC float p_ = a{i}_.{comp} * x{l}_.{comp}; tc_{i}_{l} += p_; }}"
                                );
                            }
                        }
                    }
                    block.push_str("                }\n");
                }
                for (i, l) in &outs {
                    let line = match c {
                        0 => format!("s01_{i}_{l} = tc_{i}_{l};"),
                        1 => format!(
                            "{{ PREC float u_ = s01_{i}_{l} + tc_{i}_{l}; s01_{i}_{l} = u_; }}"
                        ),
                        2 => format!("tz_{i}_{l} = tc_{i}_{l};"),
                        _ => format!(
                            "{{ PREC float s23_ = tz_{i}_{l} + tc_{i}_{l}; PREC float u_ = s01_{i}_{l} + s23_; bs_{i}_{l} = u_; }}"
                        ),
                    };
                    let _ = writeln!(block, "                {line}");
                }
            }
            for (i, l) in &outs {
                if fma {
                    let _ = writeln!(
                        block,
                        "                acc_{i}_{l} = fma(wsc[b * TM + rr{i}], bs_{i}_{l}, acc_{i}_{l});"
                    );
                } else {
                    let _ = writeln!(
                        block,
                        "                {{ PREC float scl_ = wsc[b * TM + rr{i}] * bs_{i}_{l}; acc_{i}_{l} += scl_; }}"
                    );
                }
            }
        }
    }
    // Combination of a finished slot `m` into the tree.
    let mut combine = String::new();
    if levels > 0 {
        for (i, l) in &outs {
            let _ = writeln!(
                combine,
                "                    PREC float v_{i}_{l} = acc_{i}_{l};"
            );
        }
        let mut indent = String::from("                    ");
        for lv in 0..levels {
            let _ = writeln!(combine, "{indent}if ((m & {}u) == 0u) {{", 1u32 << lv);
            for (i, l) in &outs {
                let _ = writeln!(combine, "{indent}    s{lv}_{i}_{l} = v_{i}_{l};");
            }
            let _ = writeln!(combine, "{indent}}} else {{");
            indent.push_str("    ");
            for (i, l) in &outs {
                let _ = writeln!(
                    combine,
                    "{indent}{{ PREC float u_ = s{lv}_{i}_{l} + v_{i}_{l}; v_{i}_{l} = u_; }}"
                );
            }
        }
        for (i, l) in &outs {
            let _ = writeln!(combine, "{indent}s{}_{i}_{l} = v_{i}_{l};", levels - 1);
        }
        for _ in 0..levels {
            indent.truncate(indent.len() - 4);
            let _ = writeln!(combine, "{indent}}}");
        }
        for (i, l) in &outs {
            let _ = writeln!(combine, "                    acc_{i}_{l} = 0.0;");
        }
    }
    let _ = write!(
        s,
        r#"
#define PREFETCH {pf}
    uint s0 = 0u;
#if PREFETCH == 1
    {{
{load}    }}
#endif
    for (uint s = 0u; s < NBLK; s += KB) {{
        barrier();
#if PREFETCH == 0
        s0 = s;
        {{
{load}        }}
#endif
{store}        barrier();
#if PREFETCH == 1
        s0 = s + KB;
        if (s0 < NBLK) {{
{load}        }}
#endif
        for (uint b = 0u; b < KB; b++) {{
            uint st = s + b;
            if (st < NBLK) {{
                if (!idle) {{
{block}                }}
                uint cmn = CMN[st];
                for (uint c = 0u; c < cmn; c++) {{
                    uint m = CM0[st] + c;
{combine}                }}
            }}
        }}
    }}
"#,
        pf = u32::from(v.prefetch),
    );
    // Results.
    let result = |i: u32, l: u32| {
        if levels == 0 {
            format!("acc_{i}_{l}")
        } else {
            format!("s{}_{i}_{l}", levels - 1)
        }
    };
    for (i, l) in &outs {
        let r = result(*i, *l);
        if expert.is_some() {
            let _ = writeln!(
                s,
                "    if (r0 + rr{i} < mrows && nn{l} < nrows) F.f[pc.p[6] + (p0 + nn{l}) * MROWS + r0 + rr{i}] = det_act({r});"
            );
        } else {
            let _ = writeln!(
                s,
                "    if (r0 + rr{i} < mrows && nn{l} < nrows) F.f[pc.p[6] + (n0 + nn{l}) * pc.p[7] + pc.p[8] + r0 + rr{i}] = {r};"
            );
        }
    }
    s.push_str("}\n");
    Ok(s)
}

/// Generates the GLSL of a down-projection variant. Push constants: p2 base
/// of expert 0's record, p3 words per record, p4 inner-value base (`hidden`
/// per pair), p5 output base (`latent` per pair), p9 tile table base
/// (binding 5), p15 tile offset.
pub fn down_glsl(v: &DownVariant, shape: &ExpertShape) -> Result<String> {
    down_glsl_ext(v, shape, None, None)
}

/// Identifier of a down-projection kernel of a kernel generation: column
/// groups of the record (`dg`) and slices of the order of summation.
pub fn down_id_ext(
    v: &DownVariant,
    shape: &ExpertShape,
    dg: Option<u32>,
    slice: Option<u32>,
) -> String {
    let mut id = down_id(v, shape);
    if let Some(g) = dg {
        id.push_str(&format!("/dg{g}"));
    }
    if let Some(s) = slice {
        id.push_str(&format!("/slice{s}"));
    }
    id
}

/// The down-projection on the records of the grouped down layout
/// ([`moe_twin::variant2::DownLayout::Grouped`], `dg` columns per group)
/// and/or in the order of a slice generation: the columns summed per slice
/// of `slice` columns in ascending order from `+0.0`, the slice sums added in
/// ascending order from `+0.0` ([`moe_twin::variant::expert_down`]). `None`
/// twice gives the text of [`down_glsl`].
pub fn down_glsl_ext(
    v: &DownVariant,
    shape: &ExpertShape,
    dg: Option<u32>,
    slice: Option<u32>,
) -> Result<String> {
    v.check(shape)?;
    if let Some(g) = dg
        && !matches!(g, 1 | 2 | 4 | 8)
    {
        return Err(Error::Plan(format!("column groups of {g}: 1, 2, 4 or 8")));
    }
    if let Some(sl) = slice
        && (sl == 0 || !sl.is_multiple_of(v.cs) || sl > shape.hidden)
    {
        return Err(Error::Plan(format!(
            "slices of {sl} columns need a multiple of the staging width {}",
            v.cs
        )));
    }
    let id = down_id_ext(v, shape, dg, slice);
    let ls = v.threads();
    let mut s = header(ls, true, &id);
    let tq = v.tm / 4;
    for (n, val) in [
        ("LATENT", shape.latent),
        ("HIDDEN", shape.hidden),
        ("W2_CODES", shape.w2_code_offset()),
        ("W2_SCALES", shape.w2_scale_offset()),
        ("COL_WORDS", shape.w2_col_words()),
        ("SBLK_WORDS", shape.w2_scale_block_words()),
        ("TM", v.tm),
        ("TQ", tq),
        ("TN", v.tn),
        ("TGQ", tq / v.tqt),
        ("TGN", v.tn / v.tnt),
        ("CS", v.cs),
        ("TILE_WORDS", crate::prefill::kern::TILE_WORDS),
    ] {
        def(&mut s, n, val);
    }
    if let Some(g) = dg {
        def(&mut s, "DG", g);
        s.push_str("#define GBW (SBLK_WORDS + 32u * COL_WORDS)\n");
    }
    if let Some(sl) = slice {
        def(&mut s, "SLICE", sl);
    }
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float h[]; } H;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float z[]; } Z;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#define QSTR (TQ + 1u)
shared vec4 wd[CS * QSTR];
shared float hs[TN * (CS + 1u)];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tq = tid % TGQ;
    uint tc = tid / TGQ;
    uint tb = pc.p[9] + (FIRST + gl_WorkGroupID.y + pc.p[15]) * TILE_WORDS;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint o0 = gl_WorkGroupID.x * TM;
    uint base = pc.p[2] + e * pc.p[3];
"#,
    );
    for l in 0..v.tnt {
        let e = if v.contiguous {
            format!("tc * {}u + {l}u", v.tnt)
        } else {
            format!("tc + {l}u * TGN")
        };
        let _ = writeln!(s, "    uint nn{l} = {e};");
    }
    let skip = if v.contiguous {
        format!("tc * {}u >= nrows", v.tnt)
    } else {
        "false".to_string()
    };
    let _ = writeln!(s, "    bool idle = {skip};");
    let outs: Vec<(u32, u32)> = (0..v.tqt)
        .flat_map(|g| (0..v.tnt).map(move |l| (g, l)))
        .collect();
    for (g, l) in &outs {
        let _ = writeln!(s, "    PREC vec4 acc_{g}_{l} = vec4(0.0);");
        if slice.is_some() {
            let _ = writeln!(s, "    PREC vec4 zs_{g}_{l} = vec4(0.0);");
        }
    }
    let mut inner = String::new();
    for g in 0..v.tqt {
        let _ = writeln!(
            inner,
            "                vec4 w{g} = wd[c * QSTR + tq + {g}u * TGQ];"
        );
    }
    for l in 0..v.tnt {
        let _ = writeln!(
            inner,
            "                vec4 h{l} = vec4(hs[nn{l} * (CS + 1u) + c]);"
        );
    }
    for (g, l) in &outs {
        if v.class == Class::Fma {
            let _ = writeln!(
                inner,
                "                acc_{g}_{l} = fma(h{l}, w{g}, acc_{g}_{l});"
            );
        } else {
            let _ = writeln!(
                inner,
                "                {{ PREC vec4 p_ = h{l} * w{g}; acc_{g}_{l} += p_; }}"
            );
        }
    }
    let wload = if dg.is_some() {
        "            uint sw = base + W2_CODES + (col / 32u) * GBW + 2u * j;\n            uint w = W.w[base + W2_CODES + (col / 32u) * GBW + SBLK_WORDS + ((col & 31u) / DG) * COL_WORDS * DG + j * DG + ((col & 31u) % DG)];"
    } else {
        "            uint sw = base + W2_SCALES + (col / 32u) * SBLK_WORDS + 2u * j;\n            uint w = W.w[base + W2_CODES + col * COL_WORDS + j];"
    };
    let mut flush = String::new();
    if slice.is_some() {
        flush.push_str("        if (((cb + CS) % SLICE) == 0u) {\n");
        for (g, l) in &outs {
            let _ = writeln!(
                flush,
                "            {{ PREC vec4 t_ = zs_{g}_{l} + acc_{g}_{l}; zs_{g}_{l} = t_; acc_{g}_{l} = vec4(0.0); }}"
            );
        }
        flush.push_str("        }\n");
    }
    let _ = write!(
        s,
        r#"
    for (uint cb = 0u; cb < HIDDEN; cb += CS) {{
        barrier();
        for (uint idx = tid; idx < CS * (TM / 8u); idx += LS) {{
            uint c = idx / (TM / 8u);
            uint wj = idx % (TM / 8u);
            uint col = cb + c;
            uint j = o0 / 8u + wj;
{wload}
            PREC vec4 vlo = mxfp4_x4(w) * e8m0_x4(W.w[sw]);
            PREC vec4 vhi = mxfp4_x4(w >> 16u) * e8m0_x4(W.w[sw + 1u]);
            wd[c * QSTR + 2u * wj] = vlo;
            wd[c * QSTR + 2u * wj + 1u] = vhi;
        }}
        for (uint idx = tid; idx < TN * CS; idx += LS) {{
            uint n = idx / CS;
            uint c = idx % CS;
            hs[n * (CS + 1u) + c] = n < nrows ? H.h[pc.p[4] + (p0 + n) * HIDDEN + cb + c] : 0.0;
        }}
        barrier();
        if (!idle) {{
            for (uint c = 0u; c < CS; c++) {{
{inner}            }}
        }}
{flush}    }}
"#
    );
    if let Some(sl) = slice
        && !shape.hidden.is_multiple_of(sl)
    {
        for (g, l) in &outs {
            let _ = writeln!(
                s,
                "    {{ PREC vec4 t_ = zs_{g}_{l} + acc_{g}_{l}; zs_{g}_{l} = t_; }}"
            );
        }
    }
    let res = if slice.is_some() { "zs" } else { "acc" };
    for (g, l) in &outs {
        let _ = writeln!(
            s,
            "    if (nn{l} < nrows) {{ uint zb = pc.p[5] + (p0 + nn{l}) * LATENT + o0 + (tq + {g}u * TGQ) * 4u; Z.z[zb] = {res}_{g}_{l}.x; Z.z[zb + 1u] = {res}_{g}_{l}.y; Z.z[zb + 2u] = {res}_{g}_{l}.z; Z.z[zb + 3u] = {res}_{g}_{l}.w; }}"
        );
    }
    s.push_str("}\n");
    Ok(s)
}

/// The arithmetic probe of the first family: eight chains per lane, a
/// `precise` multiplication then an addition (what the bit-equal kernels do)
/// or a fused multiply-add; iterations from push constant 1, `b` and `c`
/// from 2 and 3. Returns identifier and source; one lane does
/// `16 * iterations` FLOP.
pub fn probe_glsl(fused: bool) -> (String, String) {
    let id = format!("pv-probe/{}", if fused { "fma" } else { "muladd" });
    let mut src = header(256, true, &id);
    src.push_str(&format!("#define FUSED {}\n", u32::from(fused)));
    src.push_str(
        r#"
layout(std430, set = 0, binding = 1) buffer B1 { float o[]; } O;
void main() {
    uint g = gl_GlobalInvocationID.x;
    float b = uintBitsToFloat(pc.p[2]);
    float c = uintBitsToFloat(pc.p[3]);
    precise float a0 = float(g) * 1e-6, a1 = a0 + 1e-6, a2 = a0 + 2e-6, a3 = a0 + 3e-6;
    precise float a4 = a0 + 4e-6, a5 = a0 + 5e-6, a6 = a0 + 6e-6, a7 = a0 + 7e-6;
    for (uint n = 0u; n < pc.p[1]; n++) {
#if FUSED == 1
        a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        a4 = fma(a4, b, c); a5 = fma(a5, b, c); a6 = fma(a6, b, c); a7 = fma(a7, b, c);
#else
        precise float m0 = a0 * b; a0 = m0 + c; precise float m1 = a1 * b; a1 = m1 + c;
        precise float m2 = a2 * b; a2 = m2 + c; precise float m3 = a3 * b; a3 = m3 + c;
        precise float m4 = a4 * b; a4 = m4 + c; precise float m5 = a5 * b; a5 = m5 + c;
        precise float m6 = a6 * b; a6 = m6 + c; precise float m7 = a7 * b; a7 = m7 + c;
#endif
    }
    O.o[g] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
"#,
    );
    (id, src)
}

#[allow(clippy::too_many_arguments)]
const fn pv(
    name: &'static str,
    tm: u32,
    tn: u32,
    tmt: u32,
    tnt: u32,
    kb: u32,
    group: u32,
    inner: Inner,
    contiguous: bool,
    class: Class,
) -> ProdVariant {
    ProdVariant {
        name,
        tm,
        tn,
        tmt,
        tnt,
        kb,
        group,
        inner,
        contiguous,
        prefetch: true,
        class,
    }
}

/// The dense variants of the search.
pub fn dense_variants() -> Vec<ProdVariant> {
    use Class::{BitEqual as B, Fma as F};
    use Inner::{CompMajor as C, Vec4 as V};
    vec![
        // Same tiling as the prefill default, scalar registers only.
        pv("u-64x32-4x2", 64, 32, 4, 2, 1, 1, V, false, B),
        pv("u-64x64-4x4", 64, 64, 4, 4, 1, 1, V, false, B),
        pv("u-64x64-4x4-k2", 64, 64, 4, 4, 2, 1, V, false, B),
        pv("u-64x64-4x4-g8", 64, 64, 4, 4, 1, 8, V, false, B),
        pv("u-64x64-4x4-g8-k2", 64, 64, 4, 4, 2, 8, V, false, B),
        pv("u-128x32-8x2-g8", 128, 32, 8, 2, 1, 8, V, false, B),
        pv("u-64x128-4x8-g4", 64, 128, 4, 8, 1, 4, V, false, B),
        pv("u-64x64-8x2", 64, 64, 8, 2, 1, 8, V, false, B),
        pv("c-64x64-4x4-g8", 64, 64, 4, 4, 1, 8, C, false, B),
        pv("c-128x64-8x4-g8", 128, 64, 8, 4, 1, 8, C, false, B),
        pv("u-32x64-2x4-g16", 32, 64, 2, 4, 2, 16, V, false, B),
        pv("fma-64x64-4x4-g8", 64, 64, 4, 4, 1, 8, V, false, F),
        pv("fma-64x64-4x4-g8-k2", 64, 64, 4, 4, 2, 8, V, false, F),
        pv("fma-128x32-8x2-g8", 128, 32, 8, 2, 1, 8, V, false, F),
    ]
}

/// Round 4, dense, bit-equal: the round-1 winner `c-64x64-4x4-g8` with more
/// blocks per barrier pair, other launch bands, taller and wider tiles, and
/// without prefetch.
pub fn dense_variants_r4() -> Vec<ProdVariant> {
    use Class::BitEqual as B;
    use Inner::CompMajor as C;
    let mut v = vec![
        pv("c-64x64-4x4-g8", 64, 64, 4, 4, 1, 8, C, false, B),
        pv("c-64x64-4x4-g8-k2", 64, 64, 4, 4, 2, 8, C, false, B),
        pv("c-64x64-4x4-g8-k4", 64, 64, 4, 4, 4, 8, C, false, B),
        pv("c-64x64-4x4-g16", 64, 64, 4, 4, 1, 16, C, false, B),
        pv("c-64x64-4x4-g32", 64, 64, 4, 4, 1, 32, C, false, B),
        pv("c-64x128-4x8-g8", 64, 128, 4, 8, 1, 8, C, false, B),
        pv("c-128x64-8x4-g8-k2", 128, 64, 8, 4, 2, 8, C, false, B),
        pv("c-32x128-2x8-g16", 32, 128, 2, 8, 1, 16, C, false, B),
        pv("c-64x32-4x2-g8", 64, 32, 4, 2, 1, 8, C, false, B),
    ];
    let mut np = pv("c-64x64-4x4-g8-np", 64, 64, 4, 4, 1, 8, C, false, B);
    np.prefetch = false;
    v.push(np);
    v
}

/// The expert up-projection variants of the search (`tn` is the tile
/// height of their routing).
pub fn up_variants() -> Vec<ProdVariant> {
    use Class::{BitEqual as B, Fma as F};
    use Inner::Vec4 as V;
    vec![
        pv("u-up-64x16-2x2", 64, 16, 2, 2, 1, 1, V, false, B),
        pv("u-up-128x16-4x2", 128, 16, 4, 2, 1, 1, V, false, B),
        pv("u-up-128x32-4x4-skip", 128, 32, 4, 4, 1, 1, V, true, B),
        pv("u-up-128x64-4x8-skip", 128, 64, 4, 8, 1, 1, V, true, B),
        pv("u-up-128x32-4x4-k2-skip", 128, 32, 4, 4, 2, 1, V, true, B),
        pv("fma-up-128x32-4x4-skip", 128, 32, 4, 4, 1, 1, V, true, F),
    ]
}

/// The expert down-projection variants of the search.
pub fn down_variants() -> Vec<DownVariant> {
    let d = |name, tm, tn, tqt, tnt, cs, contiguous, class| DownVariant {
        name,
        tm,
        tn,
        tqt,
        tnt,
        cs,
        contiguous,
        class,
    };
    use Class::{BitEqual as B, Fma as F};
    vec![
        d("u-down-128x16-2x4", 128, 16, 2, 4, 32, false, B),
        d("u-down-128x16-2x4-c64", 128, 16, 2, 4, 64, false, B),
        d("u-down-256x16-2x4-c64", 256, 16, 2, 4, 64, false, B),
        d("u-down-256x32-2x4-skip", 256, 32, 2, 4, 32, true, B),
        d("u-down-256x64-2x8-skip", 256, 64, 2, 8, 32, true, B),
        d("u-down-128x32-4x4-c64-skip", 128, 32, 4, 4, 64, true, B),
        d("fma-down-256x32-2x4-skip", 256, 32, 2, 4, 32, true, F),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes() -> (ProdKind, ProdKind, ExpertShape) {
        let e = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        (
            ProdKind::dense(WeightFormat::FP8, 3072, RowPlan::WIDE),
            ProdKind::ExpertUp { shape: e },
            e,
        )
    }

    #[test]
    fn variants_generate_and_ids_are_unique() {
        let (d, u, e) = shapes();
        let mut ids = std::collections::HashSet::new();
        for v in dense_variants() {
            let src = prod_glsl(&v, &d).unwrap();
            assert!(src.contains(&prod_id(&v, &d)));
            assert!(ids.insert(prod_id(&v, &d)));
        }
        for v in up_variants() {
            prod_glsl(&v, &u).unwrap();
            assert!(ids.insert(prod_id(&v, &u)));
        }
        for v in down_variants() {
            down_glsl(&v, &e).unwrap();
            assert!(ids.insert(down_id(&v, &e)));
        }
        assert!(dense_variants().len() + up_variants().len() + down_variants().len() >= 20);
    }

    #[test]
    fn variants_translate_when_a_compiler_is_present() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP: no `glslc`");
            return;
        }
        let (d, u, e) = shapes();
        for v in dense_variants() {
            c.spirv(&prod_glsl(&v, &d).unwrap())
                .unwrap_or_else(|x| panic!("{}: {x}", v.name));
        }
        for v in up_variants() {
            c.spirv(&prod_glsl(&v, &u).unwrap())
                .unwrap_or_else(|x| panic!("{}: {x}", v.name));
        }
        for v in down_variants() {
            c.spirv(&down_glsl(&v, &e).unwrap())
                .unwrap_or_else(|x| panic!("{}: {x}", v.name));
        }
    }

    #[test]
    fn no_indexed_register_arrays() {
        let (d, _, _) = shapes();
        for v in dense_variants() {
            let src = prod_glsl(&v, &d).unwrap();
            assert!(!src.contains("acc["), "{}", v.name);
            assert!(!src.contains("vec4 t["), "{}", v.name);
        }
    }
}
