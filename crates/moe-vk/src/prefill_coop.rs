//! The second kernel family: products with cooperative matrices
//! (`VK_KHR_cooperative_matrix`, 16 x 16 x 16 tiles, FP16 inputs, FP32
//! sums), for the dense products and the grouped expert up-projection.
//!
//! # What it computes
//!
//! * Weights: the element code times its block scale, converted to FP16.
//!   MXFP4 and FP8-E4M3 codes have at most four significant bits and their
//!   block scales are powers of two, so the product is exact in FP16 as
//!   long as it lies in the FP16 range (`2^-24 .. 65504`);
//!   [`fp16_exact_share`] counts the weights of a matrix for which that
//!   holds. BF16 weights (eight significant bits) are exact when their
//!   exponents fit as well. The integer formats of the `fast` tier carry an
//!   arbitrary `f32` scale per block: folded into FP16 they are rounded
//!   (a second named rounding of this family for those tensors).
//! * Activations: rounded from FP32 to FP16 (nearest, ties to even). This
//!   is the named rounding of this family: the write kernels use the FP32
//!   activations.
//! * Sums: products of two FP16 values are exact in FP32; the matrix
//!   instruction adds them in an order and with an intermediate precision
//!   the specification does not fix. The steps of 16 columns are added in
//!   ascending order.
//!
//! # When it can give the bits of a write kernel
//!
//! Only if a write kernel rounds its activations the same way and adds the
//! products in the order of the matrix instruction (for example a write
//! kernel that runs the same 16 x 16 x 16 instruction on rows padded to 16,
//! or one that uses two-term dot products in the instruction's order). The
//! Rust twin ([`fn@reference`]) models three candidate orders
//! ([`CoopRounding`]); the device test reports which one the hardware
//! follows.
//!
//! # Plan parameters (none changes a bit)
//!
//! Output tile `TM x TN` (matrix rows x tokens; start 128 x 96), K depth per
//! barrier (start 64), launch order in groups of `GROUP` row tiles (cache
//! reuse), loads of the next K slab issued before the matrix instructions
//! of the current one (`PREFETCH`), one or two workgroup-memory buffers.
//!
//! The family runs only where the device offers the extension with FP16
//! inputs and FP32 sums at subgroup scope ([`probe`]). It is translated with
//! `glslc` for Vulkan 1.3 and checked with `spirv-val` in the tests; it does
//! not run on MoltenVK.

use std::ffi::{CStr, c_char};
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use ash::vk;

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, WeightFormat, decoder, def};
use crate::mathfn;
use crate::pack::PackedMatrix;

/// Where the activation rows come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoopSource {
    /// Rows `0..live` of a region; store the product.
    Dense,
    /// Grouped by expert (tile table and pair list as in the first family);
    /// the activation of the expert up-projection.
    Expert {
        /// Matrix rows (inner width of an expert).
        rows: u32,
    },
    /// Grouped by expert, the down-projection: inner values per pair
    /// (`hidden` wide) times the column-major `w2` of the expert's record;
    /// outputs per pair (`latent` wide), no tail.
    ExpertDown {
        /// The expert's shape.
        shape: moe_twin::expert::ExpertShape,
    },
}

/// Plan of a cooperative-matrix kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoopPlan {
    /// Subgroup size the kernel is built for.
    pub subgroup: u32,
    /// Subgroups along the matrix rows.
    pub sg_m: u32,
    /// Subgroups along the tokens.
    pub sg_n: u32,
    /// 16 x 16 fragments per subgroup along the matrix rows.
    pub frag_m: u32,
    /// Fragments per subgroup along the tokens.
    pub frag_n: u32,
    /// Columns per staged slab (multiple of 32).
    pub k_depth: u32,
    /// Launch order: row tiles per group.
    pub group: u32,
    /// Issue the loads of the next slab before the matrix instructions.
    pub prefetch: bool,
    /// Workgroup-memory buffers (1 or 2).
    pub buffers: u32,
}

impl CoopPlan {
    /// Start plan: output tile 128 x 96, K depth 64, four subgroups (2 x 2),
    /// 4 x 3 fragments each, launch groups of 8, prefetch, one buffer.
    pub const START: CoopPlan = CoopPlan {
        subgroup: 32,
        sg_m: 2,
        sg_n: 2,
        frag_m: 4,
        frag_n: 3,
        k_depth: 64,
        group: 8,
        prefetch: true,
        buffers: 1,
    };

    /// Matrix rows per workgroup.
    pub fn tm(&self) -> u32 {
        self.sg_m * self.frag_m * 16
    }
    /// Tokens per workgroup.
    pub fn tn(&self) -> u32 {
        self.sg_n * self.frag_n * 16
    }
    /// Lanes per workgroup.
    pub fn threads(&self) -> u32 {
        self.subgroup * self.sg_m * self.sg_n
    }
    /// Bytes of workgroup memory.
    pub fn shared_bytes(&self) -> u32 {
        let pad = 8;
        let a = self.tn() * (self.k_depth + pad) * 2;
        let b = self.k_depth * (self.tm() + pad) * 2;
        (a + b) * self.buffers + self.sg_m * self.sg_n * 256 * 4
    }
    fn check(&self) -> Result<()> {
        let ok = matches!(self.subgroup, 32 | 64)
            && self.sg_m * self.sg_n >= 1
            && self.threads() <= 1024
            && self.frag_m * self.frag_n <= 16
            && self.frag_m > 0
            && self.frag_n > 0
            && self.k_depth.is_multiple_of(32)
            && self.k_depth > 0
            && self.group > 0
            && matches!(self.buffers, 1 | 2);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "cooperative-matrix plan {self:?} is not supported"
            )))
        }
    }
    fn name(&self) -> String {
        format!(
            "sg{}-{}x{}-f{}x{}-k{}-g{}{}-b{}",
            self.subgroup,
            self.sg_m,
            self.sg_n,
            self.frag_m,
            self.frag_n,
            self.k_depth,
            self.group,
            if self.prefetch { "-pf" } else { "" },
            self.buffers
        )
    }
}

/// A cooperative-matrix kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoopKey {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix columns (multiple of `k_depth`).
    pub cols: u32,
    /// Plan.
    pub plan: CoopPlan,
    /// Row source and tail.
    pub source: CoopSource,
    /// Activation clamp of the expert tail (`f32` bits).
    pub clamp_bits: u32,
}

impl CoopKey {
    /// Cache key.
    pub fn id(&self) -> String {
        format!(
            "coop/{}/c{}/{}/{}",
            self.format.name(),
            self.cols,
            self.plan.name(),
            match self.source {
                CoopSource::Dense => "dense".to_string(),
                CoopSource::Expert { rows } => format!("expert-r{rows}-c{:08x}", self.clamp_bits),
                CoopSource::ExpertDown { shape } => format!("expert-down-{}", shape.name()),
            }
        )
    }

    /// GLSL source.
    pub fn glsl(&self) -> Result<String> {
        let p = self.plan;
        p.check()?;
        self.format.check()?;
        if self.cols == 0 || !self.cols.is_multiple_of(p.k_depth) {
            return Err(Error::Plan(format!(
                "cooperative matrices: {} columns are not a multiple of the K depth {}",
                self.cols, p.k_depth
            )));
        }
        let mut s = String::new();
        s.push_str("#version 450\n");
        s.push_str("#extension GL_KHR_cooperative_matrix : require\n");
        s.push_str("#extension GL_KHR_memory_scope_semantics : require\n");
        s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
        s.push_str("#extension GL_KHR_shader_subgroup_basic : require\n");
        let _ = writeln!(s, "// generated kernel: {}", self.id());
        def_s(&mut s, "LS", p.threads());
        s.push_str("#define PREC precise\n");
        def_s(&mut s, "SG", p.subgroup);
        def_s(&mut s, "SGM", p.sg_m);
        def_s(&mut s, "SGN", p.sg_n);
        def_s(&mut s, "FM", p.frag_m);
        def_s(&mut s, "FN", p.frag_n);
        def_s(&mut s, "TM", p.tm());
        def_s(&mut s, "TN", p.tn());
        def_s(&mut s, "KD", p.k_depth);
        def_s(&mut s, "KPAD", p.k_depth + 8);
        def_s(&mut s, "MPAD", p.tm() + 8);
        def_s(&mut s, "BUFS", p.buffers);
        def_s(&mut s, "GROUP", p.group);
        def_s(&mut s, "PREFETCH", u32::from(p.prefetch));
        def_s(&mut s, "NBLK", self.cols / 32);
        def_s(&mut s, "NSLAB", self.cols / p.k_depth);
        def_s(&mut s, "BITS", self.format.bits());
        def_s(&mut s, "CODE_WORDS", self.format.code_words(self.cols));
        def_s(&mut s, "ROW_WORDS", self.format.row_words(self.cols));
        def_s(&mut s, "AHEAD", 1);
        match self.source {
            CoopSource::Dense => def_s(&mut s, "MODE", 0),
            CoopSource::Expert { rows } => {
                def_s(&mut s, "MODE", 1);
                def_s(&mut s, "MROWS", rows);
                let c = f32::from_bits(self.clamp_bits);
                if !(c.is_finite() && c > 0.0) {
                    return Err(Error::Plan("activation clamp must be positive".into()));
                }
                let _ = writeln!(s, "#define M_CLAMP uintBitsToFloat(0x{:08x}u)", c.to_bits());
                let _ = writeln!(
                    s,
                    "#define M_INV_CLAMP uintBitsToFloat(0x{:08x}u)",
                    (1.0 / c).to_bits()
                );
            }
            CoopSource::ExpertDown { shape } => {
                shape.check().map_err(|e| Error::Plan(e.to_string()))?;
                if self.format != WeightFormat::MXFP4
                    || self.cols != shape.hidden
                    || !p.tm().is_multiple_of(8)
                {
                    return Err(Error::Plan(
                        "cooperative down-projection: MXFP4, columns = inner width".into(),
                    ));
                }
                def_s(&mut s, "MODE", 2);
                def_s(&mut s, "MROWS", shape.latent);
                def_s(&mut s, "W2_CODES", shape.w2_code_offset());
                def_s(&mut s, "W2_SCALES", shape.w2_scale_offset());
                def_s(&mut s, "COL_WORDS", shape.w2_col_words());
                def_s(&mut s, "SBLK_WORDS", shape.w2_scale_block_words());
            }
        }
        s.push_str(COOP_HEAD);
        s.push_str(DECODE_FUNCTIONS);
        s.push_str(&decoder(self.format));
        s.push_str(&mathfn::glsl());
        s.push_str(COOP_BODY);
        Ok(s)
    }
}

fn def_s(s: &mut String, name: &str, v: u32) {
    def(s, name, v);
}

use std::fmt::Write as _;

const COOP_HEAD: &str = r#"
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float x[]; } X;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;
#define SA_SIZE (TN * KPAD)
#define SB_SIZE (KD * MPAD)
shared float16_t sa[BUFS * SA_SIZE];
shared float16_t sb[BUFS * SB_SIZE];
shared float so[SGM * SGN * 256];
"#;

/// Dense source: p1 matrix rows, p2 weight base, p4 input base, p5 input
/// stride, p6 output base, p7 output stride, p11 live tokens; the grid is
/// one-dimensional, `row tiles x token tiles` workgroups, launched in groups
/// of `GROUP` row tiles.
///
/// Expert source: x = row tiles of the expert's matrix, y = tile of the
/// tile table; p2 base of expert 0's record, p3 words per record, p4 input
/// base, p5 input stride, p6 output base (`MROWS` per pair), p9 tile table
/// base, p10 pair list base (binding 4).
const COOP_BODY: &str = r#"
// Staging tasks: weight blocks (one row, 32 columns) and activation quads.
#define WTASKS ((TM * (KD / 32u) + LS - 1u) / LS)
#define XTASKS ((TN * (KD / 4u) + LS - 1u) / LS)

uint rw[WTASKS * BITS];
float rsc[WTASKS];
vec4 rx[XTASKS];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sgid = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint sgm = sgid % SGM;
    uint sgn = sgid / SGM;
#if MODE == 0
    uint mrows = pc.p[1];
    uint live = pc.p[11];
    uint nmt = (mrows + TM - 1u) / TM;
    uint nnt = (live + TN - 1u) / TN;
    uint g = gl_WorkGroupID.x;
    if (g >= nmt * nnt) return;
    // Launch order: GROUP row tiles share the activations of a token tile.
    uint band = g / (GROUP * nnt);
    uint first_mt = band * GROUP;
    uint gsz = min(GROUP, nmt - first_mt);
    uint inb = g % (GROUP * nnt);
    uint mt = first_mt + inb % gsz;
    uint nt = inb / gsz;
    uint r0 = mt * TM;
    uint n0 = nt * TN;
    uint nrows = min(TN, live - n0);
    uint wbase = pc.p[2];
#else
    uint tb = pc.p[9] + gl_WorkGroupID.y * 4u;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint nrows = T.t[tb + 2u];
    uint mrows = MROWS;
    uint r0 = gl_WorkGroupID.x * TM;
    uint wbase = pc.p[2] + e * pc.p[3];
#endif
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[FN * FM];
    for (uint i = 0u; i < FN * FM; i++)
        acc[i] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    // Registers <- global memory for slab `s`.
#define LOAD_W(s) { \
    for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint r = task / (KD / 32u); \
        uint kb = (s) * (KD / 32u) + task % (KD / 32u); \
        bool ok = task < TM * (KD / 32u) && r0 + r < mrows; \
        uint cb = wbase + (r0 + r) * ROW_WORDS; \
        for (uint b_ = 0u; b_ < BITS; b_++) rw[i_ * BITS + b_] = ok ? W.w[cb + kb * BITS + b_] : 0u; \
        rsc[i_] = ok ? BLOCK_SCALE(cb + CODE_WORDS, kb) : 0.0; \
    } \
}
#define LOAD_X(s) { \
    for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        uint n = task / (KD / 4u); \
        uint q = task % (KD / 4u); \
        bool ok = task < TN * (KD / 4u) && n < nrows; \
        uint src = 0u; \
        XROW(n, ok) \
        uint xb = pc.p[4] + src * pc.p[5] + (s) * KD + q * 4u; \
        rx[i_] = ok ? vec4(X.x[xb], X.x[xb + 1u], X.x[xb + 2u], X.x[xb + 3u]) : vec4(0.0); \
    } \
}
#if MODE == 0
#define XROW(n, ok) src = n0 + (n);
#elif MODE == 1
#define XROW(n, ok) if (ok) src = T.t[pc.p[10] + p0 + (n)];
#else
#define XROW(n, ok) src = p0 + (n);
#endif
#if MODE == 2
#define LOAD(s) LOAD_X(s)
#else
#define LOAD(s) { LOAD_W(s) LOAD_X(s) }
#endif
    // Registers -> workgroup memory: weights times their block scale in
    // FP16 (exact within the FP16 range), transposed (K major); activations
    // rounded to FP16.
#define STORE_W(buf) { \
    for (uint i_ = 0u; i_ < WTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task >= TM * (KD / 32u)) break; \
        uint r = task / (KD / 32u); \
        uint kc = (task % (KD / 32u)) * 32u; \
        for (uint b_ = 0u; b_ < BITS; b_++) blk[b_] = rw[i_ * BITS + b_]; \
        for (uint j = 0u; j < 8u; j++) { \
            vec4 v = DEC4(0u, j) * vec4(rsc[i_]); \
            for (uint c_ = 0u; c_ < 4u; c_++) \
                sb[(buf) * SB_SIZE + (kc + 4u * j + c_) * MPAD + r] = float16_t(v[c_]); \
        } \
    } \
}
/* Down-projection: columns `s * KD ..` of the column-major w2 of the
   expert, eight outputs per code word, the scale per output and 32 columns. */
#define STORE_WD(s, buf) { \
    for (uint task = tid; task < KD * (TM / 8u); task += LS) { \
        uint kc = task / (TM / 8u); \
        uint wj = task % (TM / 8u); \
        uint col = (s) * KD + kc; \
        uint j = r0 / 8u + wj; \
        vec4 lo = vec4(0.0); \
        vec4 hi = vec4(0.0); \
        if (r0 + 8u * wj < mrows) { \
            uint sw = wbase + W2_SCALES + (col / 32u) * SBLK_WORDS + 2u * j; \
            uint w = W.w[wbase + W2_CODES + col * COL_WORDS + j]; \
            lo = mxfp4_x4(w) * e8m0_x4(W.w[sw]); \
            hi = mxfp4_x4(w >> 16u) * e8m0_x4(W.w[sw + 1u]); \
        } \
        for (uint c_ = 0u; c_ < 4u; c_++) { \
            sb[(buf) * SB_SIZE + kc * MPAD + 8u * wj + c_] = float16_t(lo[c_]); \
            sb[(buf) * SB_SIZE + kc * MPAD + 8u * wj + 4u + c_] = float16_t(hi[c_]); \
        } \
    } \
}
#define STORE_X(buf) { \
    for (uint i_ = 0u; i_ < XTASKS; i_++) { \
        uint task = tid + i_ * LS; \
        if (task >= TN * (KD / 4u)) break; \
        uint n = task / (KD / 4u); \
        uint q = task % (KD / 4u); \
        for (uint c_ = 0u; c_ < 4u; c_++) \
            sa[(buf) * SA_SIZE + n * KPAD + q * 4u + c_] = float16_t(rx[i_][c_]); \
    } \
}
#if MODE == 2
#define STORE(buf) { STORE_WD(slab_, buf) STORE_X(buf) }
#else
#define STORE(buf) { STORE_W(buf) STORE_X(buf) }
#endif

    uint cur = 0u;
    uint slab_ = 0u;
    LOAD(0u);
    STORE(0u);
    barrier();
    for (uint s = 0u; s < NSLAB; s++) {
#if PREFETCH == 1
        if (s + 1u < NSLAB) LOAD(s + 1u);
#endif
        for (uint kk = 0u; kk < KD / 16u; kk++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a[FN];
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b[FM];
            for (uint i = 0u; i < FN; i++)
                coopMatLoad(a[i], sa, cur * SA_SIZE + (sgn * FN + i) * 16u * KPAD + kk * 16u, KPAD,
                            gl_CooperativeMatrixLayoutRowMajor);
            for (uint j = 0u; j < FM; j++)
                coopMatLoad(b[j], sb, cur * SB_SIZE + kk * 16u * MPAD + (sgm * FM + j) * 16u, MPAD,
                            gl_CooperativeMatrixLayoutRowMajor);
            for (uint i = 0u; i < FN; i++)
                for (uint j = 0u; j < FM; j++)
                    acc[i * FM + j] = coopMatMulAdd(a[i], b[j], acc[i * FM + j]);
        }
        if (s + 1u < NSLAB) {
            slab_ = s + 1u;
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
    // Epilogue: every fragment through workgroup memory of its subgroup.
    for (uint i = 0u; i < FN; i++) {
        for (uint j = 0u; j < FM; j++) {
            coopMatStore(acc[i * FM + j], so, sgid * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            for (uint e_ = lane; e_ < 256u; e_ += SG) {
                uint tok = (sgn * FN + i) * 16u + e_ / 16u;
                uint row = r0 + (sgm * FM + j) * 16u + e_ % 16u;
                if (tok < nrows && row < mrows) {
                    float v = so[sgid * 256u + e_];
#if MODE == 0
                    Y.f[pc.p[6] + (n0 + tok) * pc.p[7] + row] = v;
#elif MODE == 1
                    Y.f[pc.p[6] + (p0 + tok) * MROWS + row] = det_act(v);
#else
                    Y.f[pc.p[6] + (p0 + tok) * MROWS + row] = v;
#endif
                }
            }
            subgroupBarrier();
        }
    }
}
"#;

/// Translates a cooperative-matrix kernel to SPIR-V for Vulkan 1.3 with
/// `glslc` (the generic compiler of the crate targets Vulkan 1.1).
pub fn translate(glsl: &str) -> Result<Vec<u32>> {
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let mut child = Command::new(&glslc)
        .args([
            "-fshader-stage=compute",
            "--target-env=vulkan1.3",
            "-O",
            "-o",
            "-",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Error::Compile(format!("cannot start `{glslc}`: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(glsl.as_bytes())
            .map_err(|e| Error::Compile(format!("write to glslc: {e}")))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| Error::Compile(format!("wait for glslc: {e}")))?;
    if !out.status.success() {
        return Err(Error::Compile(format!(
            "glslc failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let b = out.stdout;
    if b.len() < 20 || !b.len().is_multiple_of(4) {
        return Err(Error::Compile("glslc produced no SPIR-V".into()));
    }
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// How the matrix instruction adds the 16 products of one step to the
/// accumulator; the twin computes all three, the device test tells which
/// one the hardware follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopRounding {
    /// One FP32 addition per product, in ascending column order.
    Sequential,
    /// Eight steps of `acc + (p_2i + p_2i+1)` rounded once each (a chain of
    /// two-term dot products).
    Dot2Chain,
    /// The 16 products and the accumulator added exactly, rounded once.
    Exact16,
}

/// IEEE-754 binary16 rounding (nearest, ties to even) of an `f32`, returned
/// as `f32`; subnormal results are kept, overflow gives infinity.
pub fn fp16(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    // Spacing of binary16 at |x|: 2^(e - 10), and 2^-24 for subnormals.
    let e = (a.to_bits() >> 23) as i32 - 127;
    let q = 2f64.powi(e.max(-14) - 10);
    let v = f64::from(a) / q;
    let r = v.round_ties_even();
    ((r * q) as f32).copysign(x)
}

/// Share of the weights of `m` (code times block scale) that are exact in
/// FP16.
pub fn fp16_exact_share(m: &PackedMatrix) -> f64 {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let mut exact = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            let w = m.element(r, c) * m.scale(r, c / 32);
            if fp16(w) == w {
                exact += 1;
            }
        }
    }
    exact as f64 / (rows * cols).max(1) as f64
}

/// The 16-column steps of one output in the order of the family: FP16
/// operands (already rounded), products exact in FP32, each step added to
/// the accumulator as `rounding` models it.
fn dot_steps(wr: &[f32], xr: &[f32], rounding: CoopRounding) -> f32 {
    let mut acc = 0f32;
    for k0 in (0..wr.len()).step_by(16) {
        let p: Vec<f32> = (k0..(k0 + 16).min(wr.len()))
            .map(|k| wr[k] * xr[k])
            .collect();
        acc = match rounding {
            CoopRounding::Sequential => p.iter().fold(acc, |a, v| a + v),
            CoopRounding::Dot2Chain => p.chunks(2).fold(acc, |a, q| {
                (f64::from(a) + f64::from(q[0]) + f64::from(q.get(1).copied().unwrap_or(0.0)))
                    as f32
            }),
            // Products of two FP16 values are exact in f64 sums of this size.
            CoopRounding::Exact16 => {
                (p.iter().map(|v| f64::from(*v)).sum::<f64>() + f64::from(acc)) as f32
            }
        };
    }
    acc
}

/// The twin of the cooperative-matrix product for `live` activation rows
/// (`x` row-major, `live * cols`): result row-major per activation row.
pub fn reference(m: &PackedMatrix, x: &[f32], live: usize, rounding: CoopRounding) -> Vec<f32> {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| fp16(m.element(i / cols, i % cols) * m.scale(i / cols, (i % cols) / 32)))
        .collect();
    let mut out = vec![0f32; live * rows];
    for n in 0..live {
        let xr: Vec<f32> = x[n * cols..(n + 1) * cols]
            .iter()
            .map(|v| fp16(*v))
            .collect();
        for r in 0..rows {
            out[n * rows + r] = dot_steps(&w[r * cols..(r + 1) * cols], &xr, rounding);
        }
    }
    out
}

/// The twin of the family's expert down-projection: inner values `h`
/// (`live` rows of `hidden`) times `w2` of one expert; result `live` rows
/// of `latent`.
pub fn reference_down(
    e: &moe_twin::expert::ExpertWeights,
    h: &[f32],
    live: usize,
    rounding: CoopRounding,
) -> Vec<f32> {
    use moe_twin::numeric::{e2m1, e8m0};
    let (l, m) = (e.shape.latent as usize, e.shape.hidden as usize);
    let w: Vec<f32> = (0..l * m)
        .map(|i| {
            let (o, c) = (i / m, i % m);
            fp16(e2m1(e.w2_codes[i]) * e8m0(e.w2_scales[o * (m / 32) + c / 32]))
        })
        .collect();
    let mut out = vec![0f32; live * l];
    for n in 0..live {
        let xr: Vec<f32> = h[n * m..(n + 1) * m].iter().map(|v| fp16(*v)).collect();
        for o in 0..l {
            out[n * l + o] = dot_steps(&w[o * m..(o + 1) * m], &xr, rounding);
        }
    }
    out
}

/// Whether a device offers what the family needs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CoopSupport {
    /// Device name.
    pub device: String,
    /// `VK_KHR_cooperative_matrix` is present.
    pub extension: bool,
    /// A 16 x 16 x 16 shape with FP16 inputs and FP32 sums at subgroup scope.
    pub f16_f32_16: bool,
    /// Every shape the device reports (`MxNxK a/b/c/result`).
    pub shapes: Vec<String>,
    /// Shader FP16 arithmetic.
    pub shader_float16: bool,
    /// Vulkan memory model (used by the extension's loads and stores).
    pub memory_model: bool,
    /// Subgroup size control.
    pub subgroup_size_control: bool,
    /// Why the family cannot run, if it cannot.
    pub missing: Vec<String>,
}

impl CoopSupport {
    /// Whether the family can run.
    pub fn usable(&self) -> bool {
        self.missing.is_empty()
    }

    /// As JSON.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "device": self.device,
            "extension": self.extension,
            "f16_f32_16x16x16": self.f16_f32_16,
            "shapes": self.shapes,
            "shader_float16": self.shader_float16,
            "memory_model": self.memory_model,
            "subgroup_size_control": self.subgroup_size_control,
            "usable": self.usable(),
            "missing": self.missing,
        })
    }
}

fn load_entry() -> Result<ash::Entry> {
    // SAFETY: loading the system Vulkan loader; its initialisers are trusted.
    unsafe {
        if let Ok(path) = std::env::var("MOE_VULKAN_LIB") {
            return ash::Entry::load_from(path).map_err(|e| Error::Loader(e.to_string()));
        }
        let first = ash::Entry::load();
        if let Ok(e) = first {
            return Ok(e);
        }
        for path in [
            "/opt/homebrew/lib/libvulkan.dylib",
            "/usr/local/lib/libvulkan.dylib",
        ] {
            if std::path::Path::new(path).exists()
                && let Ok(e) = ash::Entry::load_from(path)
            {
                return Ok(e);
            }
        }
        first.map_err(|e| Error::Loader(e.to_string()))
    }
}

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |r| Error::Vk {
        what,
        code: format!("{r:?}"),
    }
}

fn cstr(chars: &[c_char]) -> String {
    // SAFETY: Vulkan strings are NUL-terminated within their fixed arrays.
    unsafe { CStr::from_ptr(chars.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn instance(entry: &ash::Entry) -> Result<ash::Instance> {
    // SAFETY: plain query on a loaded entry.
    let exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(vk_err("instance extensions"))?;
    let portability = exts
        .iter()
        .any(|e| cstr(&e.extension_name) == "VK_KHR_portability_enumeration");
    let mut names: Vec<*const c_char> = Vec::new();
    let mut flags = vk::InstanceCreateFlags::empty();
    if portability {
        names.push(c"VK_KHR_portability_enumeration".as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }
    let app = vk::ApplicationInfo::default()
        .application_name(c"moe-vk-coop")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let ci = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&names)
        .flags(flags);
    // SAFETY: `ci` and everything it points to outlive the call.
    unsafe { entry.create_instance(&ci, None) }.map_err(vk_err("create instance"))
}

fn pick(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    // SAFETY: enumeration on a live instance.
    let pds = unsafe { instance.enumerate_physical_devices() }.map_err(vk_err("devices"))?;
    let index = std::env::var("MOE_VK_DEVICE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    pds.get(index)
        .copied()
        .ok_or_else(|| Error::Missing("no Vulkan device".into()))
}

fn support_of(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
) -> Result<CoopSupport> {
    let mut s = CoopSupport::default();
    // SAFETY: read-only queries on a physical device of `instance`.
    unsafe {
        let props = instance.get_physical_device_properties(pd);
        s.device = cstr(&props.device_name);
        let exts = instance
            .enumerate_device_extension_properties(pd)
            .map_err(vk_err("device extensions"))?;
        s.extension = exts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_KHR_cooperative_matrix");
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        instance.get_physical_device_features2(pd, &mut f2);
        s.shader_float16 = f12.shader_float16 == vk::TRUE;
        s.memory_model = f12.vulkan_memory_model == vk::TRUE;
        s.subgroup_size_control = f13.subgroup_size_control == vk::TRUE;
        if s.extension {
            let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            for p in cm
                .get_physical_device_cooperative_matrix_properties(pd)
                .map_err(vk_err("cooperative matrix properties"))?
            {
                s.shapes.push(format!(
                    "{}x{}x{} {:?}/{:?}/{:?}/{:?} {:?}",
                    p.m_size,
                    p.n_size,
                    p.k_size,
                    p.a_type,
                    p.b_type,
                    p.c_type,
                    p.result_type,
                    p.scope
                ));
                if p.m_size == 16
                    && p.n_size == 16
                    && p.k_size == 16
                    && p.a_type == vk::ComponentTypeKHR::FLOAT16
                    && p.b_type == vk::ComponentTypeKHR::FLOAT16
                    && p.c_type == vk::ComponentTypeKHR::FLOAT32
                    && p.result_type == vk::ComponentTypeKHR::FLOAT32
                    && p.scope == vk::ScopeKHR::SUBGROUP
                {
                    s.f16_f32_16 = true;
                }
            }
        }
    }
    for (ok, what) in [
        (s.extension, "VK_KHR_cooperative_matrix"),
        (
            s.f16_f32_16,
            "16x16x16 FP16 x FP16 -> FP32 at subgroup scope",
        ),
        (s.shader_float16, "shaderFloat16"),
        (s.memory_model, "vulkanMemoryModel"),
    ] {
        if !ok {
            s.missing.push(what.to_string());
        }
    }
    Ok(s)
}

/// Checks the device (`MOE_VK_DEVICE`, default 0) for the family.
pub fn probe() -> Result<CoopSupport> {
    let entry = load_entry()?;
    let inst = instance(&entry)?;
    let r = pick(&inst).and_then(|pd| support_of(&entry, &inst, pd));
    // SAFETY: nothing created from the instance is alive.
    unsafe { inst.destroy_instance(None) };
    r
}

/// Whether the device the kernels run on (`MOE_VK_DEVICE`, otherwise the
/// first that is not a CPU, as `Gpu::new` chooses) offers the basic and
/// quad operations of the subgroup in compute shaders (the sequential GDP
/// kernels with 2 or 4 lanes per state row need them).
pub fn subgroup_quad() -> Result<bool> {
    let entry = load_entry()?;
    let inst = instance(&entry)?;
    let chosen = || -> Result<vk::PhysicalDevice> {
        if std::env::var_os("MOE_VK_DEVICE").is_some() {
            return pick(&inst);
        }
        // SAFETY: enumeration and read-only queries on a live instance.
        let pds = unsafe { inst.enumerate_physical_devices() }.map_err(vk_err("devices"))?;
        pds.iter()
            .copied()
            .find(|pd| {
                // SAFETY: handle from the enumeration above.
                unsafe { inst.get_physical_device_properties(*pd) }.device_type
                    != vk::PhysicalDeviceType::CPU
            })
            .or_else(|| pds.first().copied())
            .ok_or_else(|| Error::Missing("no Vulkan device".into()))
    };
    let r = chosen().map(|pd| {
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        // SAFETY: read-only query on a physical device of `inst`; the chained
        // structure lives until the call returns (Vulkan 1.1 core).
        unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        sg.supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::QUAD)
            && sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    });
    // SAFETY: nothing created from the instance is alive.
    unsafe { inst.destroy_instance(None) };
    r
}

/// A small device of its own for the family: the extension and its
/// features enabled, storage buffers, one pipeline at a time, timing by
/// host clock around submit and fence.
pub struct CoopDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    dpool: vk::DescriptorPool,
    mem_type: u32,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    /// What the device offers.
    pub support: CoopSupport,
    /// Whether the cooperative-matrix features were enabled (otherwise only
    /// plain kernels run, for checking the plumbing).
    pub coop: bool,
}

/// Bindings of a [`CoopDevice`] pipeline (0..5).
pub const COOP_BINDINGS: usize = 5;

impl CoopDevice {
    /// Opens the device; with `coop` the extension and features are
    /// required, without it a plain compute device is opened.
    pub fn open(coop: bool) -> Result<CoopDevice> {
        let entry = load_entry()?;
        let inst = instance(&entry)?;
        match Self::build(entry, inst, coop) {
            Ok(d) => Ok(d),
            Err((inst, e)) => {
                // SAFETY: nothing else was created from the instance.
                unsafe { inst.destroy_instance(None) };
                Err(e)
            }
        }
    }

    #[allow(clippy::result_large_err)]
    fn build(
        entry: ash::Entry,
        instance: ash::Instance,
        coop: bool,
    ) -> std::result::Result<CoopDevice, (ash::Instance, Error)> {
        let pd = match pick(&instance) {
            Ok(p) => p,
            Err(e) => return Err((instance, e)),
        };
        let support = match support_of(&entry, &instance, pd) {
            Ok(s) => s,
            Err(e) => return Err((instance, e)),
        };
        if coop && !support.usable() {
            let msg = format!(
                "cooperative matrices not usable: {}",
                support.missing.join(", ")
            );
            return Err((instance, Error::Missing(msg)));
        }
        // SAFETY: all create-info structures outlive the calls; on an error
        // the device is destroyed before the instance is handed back.
        unsafe {
            let qf = instance.get_physical_device_queue_family_properties(pd);
            let Some(qfi) = qf
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                return Err((instance, Error::Missing("no compute queue".into())));
            };
            let qfi = qfi as u32;
            let dev_exts = match instance.enumerate_device_extension_properties(pd) {
                Ok(e) => e,
                Err(e) => return Err((instance, vk_err("device extensions")(e))),
            };
            let mut names: Vec<*const c_char> = Vec::new();
            if dev_exts
                .iter()
                .any(|e| cstr(&e.extension_name) == "VK_KHR_portability_subset")
            {
                names.push(c"VK_KHR_portability_subset".as_ptr());
            }
            if coop {
                names.push(c"VK_KHR_cooperative_matrix".as_ptr());
            }
            let mut cmf =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(coop)
                .vulkan_memory_model(coop && support.memory_model)
                .vulkan_memory_model_device_scope(coop && support.memory_model);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(coop && support.subgroup_size_control)
                .compute_full_subgroups(coop && support.subgroup_size_control);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&prio)];
            let mut dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&names);
            if coop {
                dci = dci
                    .push_next(&mut cmf)
                    .push_next(&mut f12)
                    .push_next(&mut f13);
            }
            let device = match instance.create_device(pd, &dci, None) {
                Ok(d) => d,
                Err(e) => return Err((instance, vk_err("create device")(e))),
            };
            let mem = instance.get_physical_device_memory_properties(pd);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..mem.memory_type_count)
                .filter(|i| mem.memory_types[*i as usize].property_flags.contains(want))
                .max_by_key(|i| {
                    let f = mem.memory_types[*i as usize].property_flags;
                    (
                        f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        std::cmp::Reverse(*i),
                    )
                });
            let parts = (|| -> Result<_> {
                let mem_type =
                    mem_type.ok_or_else(|| Error::Missing("no host-visible memory".into()))?;
                let queue = device.get_device_queue(qfi, 0);
                let pool = device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(qfi)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .map_err(vk_err("command pool"))?;
                let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..COOP_BINDINGS as u32)
                    .map(|i| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(i)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    })
                    .collect();
                let dsl = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .map_err(vk_err("set layout"))?;
                let pcr = [vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(64)];
                let dsls = [dsl];
                let layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&dsls)
                            .push_constant_ranges(&pcr),
                        None,
                    )
                    .map_err(vk_err("pipeline layout"))?;
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(COOP_BINDINGS as u32 * 64)];
                let dpool = device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(64)
                            .pool_sizes(&sizes)
                            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                        None,
                    )
                    .map_err(vk_err("descriptor pool"))?;
                Ok((mem_type, queue, pool, dsl, layout, dpool))
            })();
            match parts {
                Ok((mem_type, queue, pool, dsl, layout, dpool)) => Ok(CoopDevice {
                    _entry: entry,
                    instance,
                    device,
                    queue,
                    pool,
                    dsl,
                    layout,
                    dpool,
                    mem_type,
                    bufs: Vec::new(),
                    support,
                    coop,
                }),
                Err(e) => {
                    device.destroy_device(None);
                    Err((instance, e))
                }
            }
        }
    }

    /// Creates a host-visible buffer; returns its index.
    pub fn buffer(&mut self, bytes: u64) -> Result<usize> {
        let bytes = bytes.max(16).next_multiple_of(16);
        // SAFETY: the buffer and memory belong to this device and are
        // destroyed in `Drop`; the mapping stays valid until then.
        unsafe {
            let b = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .map_err(vk_err("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(b);
            let mem = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.mem_type),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(b, None);
                    return Err(vk_err("memory")(e));
                }
            };
            let ptr = match self.device.bind_buffer_memory(b, mem, 0).and_then(|_| {
                self.device
                    .map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty())
            }) {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(mem, None);
                    return Err(vk_err("map")(e));
                }
            };
            std::ptr::write_bytes(ptr, 0, bytes as usize);
            self.bufs.push((b, mem, ptr, bytes));
        }
        Ok(self.bufs.len() - 1)
    }

    /// Writes words into buffer `i` at word `at`.
    pub fn write_u32(&mut self, i: usize, at: usize, data: &[u32]) -> Result<()> {
        let (_, _, ptr, bytes) = self.bufs[i];
        if (at + data.len()) * 4 > bytes as usize {
            return Err(Error::Range("coop buffer write out of range".into()));
        }
        // SAFETY: the range was checked against the mapped size.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u32>().add(at), data.len());
        }
        Ok(())
    }

    /// Reads `count` floats of buffer `i` from word `at`.
    pub fn read_f32(&self, i: usize, at: usize, count: usize) -> Result<Vec<f32>> {
        let (_, _, ptr, bytes) = self.bufs[i];
        if (at + count) * 4 > bytes as usize {
            return Err(Error::Range("coop buffer read out of range".into()));
        }
        let mut out = vec![0f32; count];
        // SAFETY: the range was checked against the mapped size.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.cast::<f32>().add(at), out.as_mut_ptr(), count);
        }
        Ok(out)
    }

    /// Runs `spirv` over `groups` workgroups `rounds` times with buffers
    /// `buffers` at bindings 0..5; returns the seconds of every round. With
    /// `subgroup` the pipeline requires that subgroup size.
    pub fn run(
        &mut self,
        spirv: &[u32],
        buffers: [usize; COOP_BINDINGS],
        pc: [u32; 16],
        groups: [u32; 3],
        rounds: usize,
        subgroup: Option<u32>,
    ) -> Result<Vec<f64>> {
        let d = &self.device;
        // SAFETY: every object is created and destroyed within this call;
        // the command buffer has finished (fence) before anything is freed.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                .map_err(vk_err("shader module"))?;
            let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup.unwrap_or(32));
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if subgroup.is_some() && self.support.subgroup_size_control {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut req);
            }
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let pipe = match d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) {
                Ok(p) => p[0],
                Err((_, e)) => {
                    d.destroy_shader_module(module, None);
                    return Err(vk_err("pipeline")(e));
                }
            };
            d.destroy_shader_module(module, None);
            let result = (|| -> Result<Vec<f64>> {
                let dsls = [self.dsl];
                let set = d
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(self.dpool)
                            .set_layouts(&dsls),
                    )
                    .map_err(vk_err("descriptor set"))?[0];
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                    .iter()
                    .map(|i| {
                        [vk::DescriptorBufferInfo::default()
                            .buffer(self.bufs[*i].0)
                            .offset(0)
                            .range(vk::WHOLE_SIZE)]
                    })
                    .collect();
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .enumerate()
                    .map(|(b, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(b as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(info)
                    })
                    .collect();
                d.update_descriptor_sets(&writes, &[]);
                let cb = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .command_buffer_count(1),
                    )
                    .map_err(vk_err("command buffer"))?[0];
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(vk_err("fence"))?;
                let mut times = Vec::new();
                let pc_bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
                let run = (|| -> Result<()> {
                    for _ in 0..rounds {
                        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                            .map_err(vk_err("begin"))?;
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                        d.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.layout,
                            0,
                            &[set],
                            &[],
                        );
                        d.cmd_push_constants(
                            cb,
                            self.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &pc_bytes,
                        );
                        d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                        d.end_command_buffer(cb).map_err(vk_err("end"))?;
                        let cbs = [cb];
                        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                        let t = Instant::now();
                        d.queue_submit(self.queue, &si, fence)
                            .map_err(vk_err("submit"))?;
                        d.wait_for_fences(&[fence], true, 60_000_000_000)
                            .map_err(vk_err("wait"))?;
                        times.push(t.elapsed().as_secs_f64());
                        d.reset_fences(&[fence]).map_err(vk_err("reset"))?;
                        d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                            .map_err(vk_err("reset command buffer"))?;
                    }
                    Ok(())
                })();
                d.destroy_fence(fence, None);
                d.free_command_buffers(self.pool, &[cb]);
                let _ = d.free_descriptor_sets(self.dpool, &[set]);
                run.map(|_| times)
            })();
            d.destroy_pipeline(pipe, None);
            result
        }
    }
}

impl Drop for CoopDevice {
    fn drop(&mut self) {
        // SAFETY: orderly teardown of objects this value owns; the device is
        // idle after the wait.
        unsafe {
            let _ = self.device.device_wait_idle();
            for (b, m, _, _) in self.bufs.drain(..) {
                self.device.unmap_memory(m);
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
            self.device.destroy_descriptor_pool(self.dpool, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Result of measuring the family on a device.
#[derive(Debug, Clone, PartialEq)]
pub struct CoopRate {
    /// Kernel key.
    pub key: String,
    /// Tokens of the chunk.
    pub rows: u32,
    /// Median seconds.
    pub seconds: f64,
    /// FLOP per second.
    pub flops_per_s: f64,
    /// Largest deviation from the FP32 product, relative to the sum of the
    /// magnitudes of the terms (sampled rows).
    pub max_rel_to_fp32: f64,
    /// Share of sampled outputs bit-equal to each twin variant.
    pub twin_bit_equal: Vec<(String, f64)>,
}

/// Measures the dense product of the family on a device of its own:
/// `rows x cols` matrix in `format`, `chunk` tokens, `rounds` rounds.
#[allow(clippy::too_many_arguments)]
pub fn measure_dense(
    dev: &mut CoopDevice,
    format: WeightFormat,
    rows: u32,
    cols: u32,
    chunk: u32,
    plan: CoopPlan,
    rounds: usize,
) -> Result<CoopRate> {
    let key = CoopKey {
        format,
        cols,
        plan,
        source: CoopSource::Dense,
        clamp_bits: 0,
    };
    let spirv = translate(&key.glsl()?)?;
    let m = crate::synth::random_matrix(format, rows, cols, 21);
    let x = crate::synth::random_vec((chunk * cols) as usize, 1.0, 22);
    let ctl = dev.buffer(64)?;
    let wb = dev.buffer(u64::from(rows) * u64::from(format.row_words(cols)) * 4)?;
    let xb = dev.buffer(u64::from(chunk) * u64::from(cols) * 4)?;
    let yb = dev.buffer(u64::from(chunk) * u64::from(rows) * 4)?;
    let tb = dev.buffer(64)?;
    dev.write_u32(wb, 0, &m.words)?;
    let xw: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
    dev.write_u32(xb, 0, &xw)?;
    let mut pc = [0u32; 16];
    pc[1] = rows;
    pc[4] = 0;
    pc[5] = cols;
    pc[6] = 0;
    pc[7] = rows;
    pc[11] = chunk;
    let groups = rows.div_ceil(plan.tm()) * chunk.div_ceil(plan.tn());
    let mut times = dev.run(
        &spirv,
        [ctl, wb, xb, yb, tb],
        pc,
        [groups, 1, 1],
        rounds + 1,
        Some(plan.subgroup),
    )?;
    times.remove(0);
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    let y = dev.read_f32(yb, 0, (chunk * rows) as usize)?;
    // Sample a few activation rows for the comparisons.
    let sample: Vec<usize> = (0..chunk as usize)
        .step_by((chunk as usize / 4).max(1))
        .take(4)
        .collect();
    let mut max_rel = 0f64;
    let mut equal = vec![0usize; 3];
    let mut total = 0usize;
    let variants = [
        CoopRounding::Sequential,
        CoopRounding::Dot2Chain,
        CoopRounding::Exact16,
    ];
    for &n in &sample {
        let xr = &x[n * cols as usize..(n + 1) * cols as usize];
        let fp32 = crate::pack::dense_reference(&m, crate::kernelgen::RowPlan::WIDE, xr, 1);
        let twins: Vec<Vec<f32>> = variants.iter().map(|v| reference(&m, xr, 1, *v)).collect();
        for r in 0..rows as usize {
            let got = y[n * rows as usize + r];
            let rel =
                (f64::from(got) - f64::from(fp32.values[r])).abs() / fp32.magnitude[r].max(1e-30);
            max_rel = max_rel.max(rel);
            for (i, t) in twins.iter().enumerate() {
                if t[r].to_bits() == got.to_bits() {
                    equal[i] += 1;
                }
            }
            total += 1;
        }
    }
    Ok(CoopRate {
        key: key.id(),
        rows: chunk,
        seconds: med,
        flops_per_s: 2.0 * f64::from(rows) * f64::from(cols) * f64::from(chunk) / med,
        max_rel_to_fp32: max_rel,
        twin_bit_equal: variants
            .iter()
            .zip(equal)
            .map(|(v, e)| (format!("{v:?}"), e as f64 / total.max(1) as f64))
            .collect(),
    })
}

/// The routed experts of a block with the second family: grouped up- and
/// down-projection over the routes, the experts made as
/// [`crate::prefill::bench::block_family1`] makes them (same seeds), so the
/// outputs compare. Returns (seconds, down-projection outputs).
pub fn experts_family2(
    dev: &mut CoopDevice,
    shape: moe_twin::expert::ExpertShape,
    experts: u32,
    routes: &crate::prefill::bench::HostRoutes,
    latent_in: &[f32],
    rounds: usize,
) -> Result<(f64, Vec<f32>)> {
    let tile = CoopPlan {
        sg_n: 1,
        frag_n: 1,
        ..CoopPlan::START
    };
    if tile.tn() != 16 {
        return Err(Error::Plan("cooperative experts: tiles of 16 rows".into()));
    }
    let up = CoopKey {
        format: WeightFormat::MXFP4,
        cols: shape.latent,
        plan: CoopPlan {
            k_depth: 32.max(shape.latent.min(64)),
            ..tile
        },
        source: CoopSource::Expert { rows: shape.hidden },
        clamp_bits: 16f32.to_bits(),
    };
    let down = CoopKey {
        format: WeightFormat::MXFP4,
        cols: shape.hidden,
        plan: tile,
        source: CoopSource::ExpertDown { shape },
        clamp_bits: 0,
    };
    let up_spv = translate(&up.glsl()?)?;
    let down_spv = translate(&down.glsl()?)?;
    let rec = u64::from(shape.record_words());
    let pairs = routes.pairs.len() as u64;
    let ctl = dev.buffer(64)?;
    let wb = dev.buffer(u64::from(experts) * rec * 4)?;
    let xb = dev.buffer((latent_in.len() as u64).max(4) * 4)?;
    let hb = dev.buffer((pairs * u64::from(shape.hidden)).max(4) * 4)?;
    let zb = dev.buffer((pairs * u64::from(shape.latent)).max(4) * 4)?;
    let tb = dev.buffer(((routes.tiles.len() + routes.pairs.len()) as u64).max(4) * 4)?;
    for first in (0..experts).step_by(32) {
        let n = 32.min(experts - first);
        let ex = crate::synth::random_experts(shape, n, 90 + u64::from(first), None);
        let words: Vec<u32> = ex.iter().flat_map(|e| e.record()).collect();
        dev.write_u32(wb, (u64::from(first) * rec) as usize, &words)?;
    }
    let xw: Vec<u32> = latent_in.iter().map(|v| v.to_bits()).collect();
    dev.write_u32(xb, 0, &xw)?;
    let mut table = routes.tiles.clone();
    table.extend_from_slice(&routes.pairs);
    dev.write_u32(tb, 0, &table)?;
    let tiles = routes.tile_count();
    let mut pc = [0u32; 16];
    pc[2] = 0;
    pc[3] = shape.record_words();
    pc[4] = 0;
    pc[5] = shape.latent;
    pc[6] = 0;
    pc[9] = 0;
    pc[10] = routes.tiles.len() as u32;
    let t_up = dev.run(
        &up_spv,
        [ctl, wb, xb, hb, tb],
        pc,
        [shape.hidden.div_ceil(up.plan.tm()), tiles, 1],
        rounds + 1,
        Some(tile.subgroup),
    )?;
    let mut pc = [0u32; 16];
    pc[2] = 0;
    pc[3] = shape.record_words();
    pc[4] = 0;
    pc[5] = shape.hidden;
    pc[6] = 0;
    pc[9] = 0;
    let t_down = dev.run(
        &down_spv,
        [ctl, wb, hb, zb, tb],
        pc,
        [shape.latent.div_ceil(down.plan.tm()), tiles, 1],
        rounds + 1,
        Some(tile.subgroup),
    )?;
    let med = |mut t: Vec<f64>| {
        t.remove(0);
        t.sort_by(|a, b| a.total_cmp(b));
        t[t.len() / 2]
    };
    let z = dev.read_f32(zb, 0, (pairs * u64::from(shape.latent)) as usize)?;
    Ok((med(t_up) + med(t_down), z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_rounding_matches_the_format() {
        assert_eq!(fp16(1.0), 1.0);
        assert_eq!(fp16(1.0 + 1.0 / 2048.0), 1.0); // tie to even
        assert_eq!(fp16(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(fp16(65504.0), 65504.0);
        assert!(fp16(70000.0).is_infinite());
        assert_eq!(fp16(2f32.powi(-24)), 2f32.powi(-24));
        assert_eq!(fp16(2f32.powi(-26)), 0.0);
        assert_eq!(fp16(-3.0e-5), -fp16(3.0e-5));
    }

    #[test]
    fn scaled_codes_are_exact_in_fp16() {
        // MXFP4 and FP8 codes with power-of-two scales in the usual range.
        for f in [WeightFormat::MXFP4, WeightFormat::FP8] {
            let m = crate::synth::random_matrix(f, 16, 64, 3);
            assert!(fp16_exact_share(&m) > 0.999, "{}", f.name());
        }
        // Integer codes with an arbitrary `f32` scale per block are not.
        let m = crate::synth::random_matrix(WeightFormat::int(8), 16, 64, 3);
        assert!(fp16_exact_share(&m) < 0.5);
    }

    #[test]
    fn twin_is_close_to_fp32() {
        let m = crate::synth::random_matrix(WeightFormat::FP8, 8, 256, 4);
        let x = crate::synth::random_vec(2 * 256, 1.0, 5);
        let f32r = crate::pack::dense_reference(&m, crate::kernelgen::RowPlan::WIDE, &x, 2);
        for v in [
            CoopRounding::Sequential,
            CoopRounding::Dot2Chain,
            CoopRounding::Exact16,
        ] {
            let t = reference(&m, &x, 2, v);
            for (i, (a, b)) in t.iter().zip(&f32r.values).enumerate() {
                // Activations in FP16: relative error about 2^-11 per term.
                assert!(
                    (f64::from(*a) - f64::from(*b)).abs() <= f32r.magnitude[i] * 1e-3,
                    "{v:?} {a} {b}"
                );
            }
        }
    }

    #[test]
    fn down_twin_is_close_to_the_column_sum() {
        let shape = moe_twin::expert::ExpertShape {
            latent: 32,
            hidden: 64,
            top_k: 2,
        };
        let e = &crate::synth::random_experts(shape, 1, 7, None)[0];
        let h = crate::synth::random_vec(3 * 64, 1.0, 8);
        use moe_twin::numeric::{e2m1, e8m0};
        for v in [
            CoopRounding::Sequential,
            CoopRounding::Dot2Chain,
            CoopRounding::Exact16,
        ] {
            let t = reference_down(e, &h, 3, v);
            for n in 0..3 {
                for o in 0..32 {
                    let mut exact = 0f64;
                    let mut mag = 0f64;
                    for c in 0..64 {
                        let w = f64::from(e2m1(e.w2_codes[o * 64 + c]))
                            * f64::from(e8m0(e.w2_scales[o * 2 + c / 32]));
                        exact += w * f64::from(h[n * 64 + c]);
                        mag += (w * f64::from(h[n * 64 + c])).abs();
                    }
                    let got = f64::from(t[n * 32 + o]);
                    assert!((got - exact).abs() <= mag * 1e-3 + 1e-30, "{v:?}");
                }
            }
        }
    }

    fn keys() -> Vec<CoopKey> {
        let mut v = Vec::new();
        for f in [
            WeightFormat::FP8,
            WeightFormat::BF16,
            WeightFormat::int(6),
            WeightFormat::MXFP4,
        ] {
            v.push(CoopKey {
                format: f,
                cols: 3072,
                plan: CoopPlan::START,
                source: CoopSource::Dense,
                clamp_bits: 0,
            });
        }
        v.push(CoopKey {
            format: WeightFormat::FP8,
            cols: 3072,
            plan: CoopPlan {
                prefetch: false,
                buffers: 2,
                k_depth: 32,
                ..CoopPlan::START
            },
            source: CoopSource::Dense,
            clamp_bits: 0,
        });
        v.push(CoopKey {
            format: WeightFormat::MXFP4,
            cols: 768,
            plan: CoopPlan {
                sg_n: 1,
                frag_n: 1,
                ..CoopPlan::START
            },
            source: CoopSource::Expert { rows: 4096 },
            clamp_bits: 16f32.to_bits(),
        });
        v.push(CoopKey {
            format: WeightFormat::MXFP4,
            cols: 4096,
            plan: CoopPlan {
                sg_n: 1,
                frag_n: 1,
                ..CoopPlan::START
            },
            source: CoopSource::ExpertDown {
                shape: moe_twin::expert::ExpertShape {
                    latent: 768,
                    hidden: 4096,
                    top_k: 10,
                },
            },
            clamp_bits: 0,
        });
        v
    }

    #[test]
    fn coop_kernels_translate_and_validate() {
        let have = Command::new(std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into()))
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !have {
            eprintln!("SKIP coop_kernels_translate_and_validate: no `glslc`");
            return;
        }
        let val = Command::new("spirv-val")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let dir = std::env::temp_dir().join(format!("moe-vk-coop-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        for k in keys() {
            let src = k.glsl().unwrap();
            let spv = translate(&src).unwrap_or_else(|e| panic!("{}: {e}", k.id()));
            if val {
                let path = dir.join("k.spv");
                let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&path, bytes).unwrap();
                let out = Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&path)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{}: {}",
                    k.id(),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        if !val {
            eprintln!("note: spirv-val not found, translated only");
        }
    }

    #[test]
    fn shared_memory_of_the_start_plan_fits_64_kib() {
        assert!(CoopPlan::START.shared_bytes() <= 64 * 1024);
        assert_eq!(CoopPlan::START.tm(), 128);
        assert_eq!(CoopPlan::START.tn(), 96);
    }
}
