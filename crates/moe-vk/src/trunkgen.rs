//! Kernels of the dense trunk (GDP mixer, stream read and write, dense
//! feed-forward), generated from the same building blocks as the kernels of
//! [`crate::kernelgen`]: its format decoders, its storage scheme and the
//! summation of its row product, plus the deterministic functions of
//! [`crate::mathfn`].
//!
//! Three kernel shapes cover a whole sublayer:
//!
//! * **read**: `RMSNorm(sum_s factor_s * X[s]; gain, eps)` for every row of
//!   the pass, one workgroup per row (the norm needs the whole vector);
//! * **product with epilogue**: matrix times the rows of the pass, and per
//!   matrix row a small tail that would otherwise be its own dispatch:
//!   the causal convolution with the private window plus SiLU (GDP input
//!   projections), the feed-forward activation, or the write into the
//!   residual streams;
//! * **GDP state**: per head the key and query norms, decay, the Householder
//!   steps on the recurrent matrix, the read-out, the output gate and the
//!   per-head norm; the rows of a pass run one after the other inside the
//!   dispatch, each reading the state its parent left.
//!
//! Buffer bindings shared by all of them (binding 0 is the control buffer):
//!
//! | Binding | Product kernels | Read | GDP state |
//! |---|---|---|---|
//! | 1 | weights (`uint`) | unused | state pool as `vec4` |
//! | 2 | work buffer as `vec4` (inputs) | unused | work buffer as `vec4` |
//! | 3 | work buffer as `float` | same | same |
//! | 4 | parameters and row table (`uint`) | same | same |
//! | 5 | state pool as `float` | unused | unused |
//!
//! Numerical contract: as in `kernelgen`, the summation depends on format,
//! shape, `local_size` and `group_rows` only; in the read and state kernels
//! it depends on the shape only. Row stage, stagger, read-ahead, grid width
//! and the composition of a pass change no bit.

use crate::error::{Error, Result};
use crate::kernelgen::{DECODE_FUNCTIONS, RowPlan, WeightFormat, decoder, def, header, stage_ok};
use crate::mathfn;
use std::fmt::Write as _;

/// Words of one entry of the row table: parent row (or [`RT_NONE`]), word
/// offset of the state slot the row reads, word offset of the slot it
/// writes, one spare word.
pub const RT_WORDS: u32 = 4;
/// Parent entry of a row that hangs on the committed state.
pub const RT_NONE: u32 = u32::MAX;
/// Lanes of the read kernel and of its reduction (fixed: part of the
/// summation order).
pub const READ_LS: u32 = 64;
/// Epsilon of the key and query normalisation of the GDP mixer.
pub const GDP_KEY_EPS: f32 = 1e-6;

/// What a product kernel does with each finished matrix row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Epilogue {
    /// Store the product.
    Store,
    /// Matrix rows below `channels`: causal convolution over the last
    /// `taps - 1` raw products of the row's window plus the current one,
    /// SiLU, and the new window into the row's private slot. Other rows:
    /// store the product.
    GdpConv {
        /// Convolution channels `C`.
        channels: u32,
        /// Kernel size `K` (2..=8).
        taps: u32,
    },
    /// `(max(0, c * tanh(x / c)))^2`.
    Act {
        /// The clamp `c` as `f32` bits.
        clamp_bits: u32,
    },
    /// `X[s] <- keep_s * X[s] + gain_s * product` for every stream.
    Write {
        /// Number of streams `S`.
        streams: u32,
        /// Model width `d` (the product has `d` rows).
        d: u32,
        /// Also store the product itself (diagnostics, golden tests).
        store_update: bool,
    },
}

impl Epilogue {
    fn name(&self) -> String {
        match self {
            Epilogue::Store => "store".into(),
            Epilogue::GdpConv { channels, taps } => format!("conv-c{channels}-k{taps}"),
            Epilogue::Act { clamp_bits } => format!("act-{clamp_bits:08x}"),
            Epilogue::Write {
                streams,
                d,
                store_update,
            } => format!(
                "write-s{streams}-d{d}{}",
                if *store_update { "-upd" } else { "" }
            ),
        }
    }
}

/// Product kernel: `W x` for up to `rows` rows with an epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProdKey {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix columns (multiple of 32).
    pub cols: u32,
    /// Row stage (1, 2, 4 or 8).
    pub rows: u32,
    /// Plan parameters; `local_size` and `group_rows` fix the summation.
    pub plan: RowPlan,
    /// `precise` accumulation.
    pub strict: bool,
    /// Tail per matrix row.
    pub epilogue: Epilogue,
}

/// GDP state kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpStateKey {
    /// Heads `H`.
    pub heads: u32,
    /// Key width `Dk` (multiple of 4).
    pub key_dim: u32,
    /// Value width `Dv` (multiple of 4, at most 256).
    pub value_dim: u32,
    /// Householder steps `J` (1..=8).
    pub steps: u32,
    /// RMSNorm epsilon as `f32` bits.
    pub eps_bits: u32,
    /// Row stage.
    pub rows: u32,
}

impl GdpStateKey {
    /// Lanes per workgroup: one per row of a head's state matrix.
    pub fn local_size(&self) -> u32 {
        self.value_dim.next_power_of_two().max(8)
    }
}

/// Identity of a trunk kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrunkKey {
    /// Stream read with RMSNorm.
    Read {
        /// Model width.
        d: u32,
        /// Streams.
        streams: u32,
        /// RMSNorm epsilon as `f32` bits.
        eps_bits: u32,
    },
    /// Product with epilogue.
    Prod(ProdKey),
    /// GDP state update.
    GdpState(GdpStateKey),
    /// Evaluates the functions of [`crate::mathfn`] (self test).
    MathProbe,
}

fn hexdef(s: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        s,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

impl TrunkKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        match self {
            TrunkKey::Read {
                d,
                streams,
                eps_bits,
            } => format!("trunk-read/d{d}-s{streams}-e{eps_bits:08x}/ls{READ_LS}"),
            TrunkKey::Prod(p) => format!(
                "trunk-prod/{}/c{}/r{}/{}/{}/{}",
                p.format.name(),
                p.cols,
                p.rows,
                p.plan.name(),
                if p.strict { "strict" } else { "fast" },
                p.epilogue.name()
            ),
            TrunkKey::GdpState(g) => format!(
                "gdp-state/h{}-k{}-v{}-j{}-e{:08x}/r{}",
                g.heads, g.key_dim, g.value_dim, g.steps, g.eps_bits, g.rows
            ),
            TrunkKey::MathProbe => "mathfn-probe/ls64".into(),
        }
    }

    /// Workgroups along x of one unit.
    pub fn x_groups(&self) -> u32 {
        match self {
            TrunkKey::Prod(p) => p.plan.grid_width,
            _ => 1,
        }
    }

    /// Generates the GLSL source of the kernel.
    pub fn glsl(&self) -> Result<String> {
        match self {
            TrunkKey::Read {
                d,
                streams,
                eps_bits,
            } => {
                if *d == 0 || !d.is_multiple_of(4) || !(1..=8).contains(streams) {
                    return Err(Error::Plan(format!(
                        "read: width {d} must be a positive multiple of 4 and streams {streams} in 1..=8"
                    )));
                }
                let mut s = header(READ_LS, true, &self.id());
                def(&mut s, "DMODEL", *d);
                def(&mut s, "NSTREAMS", *streams);
                hexdef(&mut s, "M_EPS", f32::from_bits(*eps_bits));
                hexdef(&mut s, "M_INV_D", 1.0 / *d as f32);
                s.push_str(&mathfn::glsl());
                s.push_str(READ_BODY);
                Ok(s)
            }
            TrunkKey::Prod(p) => {
                p.format.check()?;
                p.plan.check()?;
                stage_ok(p.rows)?;
                if p.cols == 0 || !p.cols.is_multiple_of(32) {
                    return Err(Error::Plan(format!(
                        "columns {} must be a positive multiple of 32",
                        p.cols
                    )));
                }
                let mut s = header(p.plan.local_size, p.strict, &self.id());
                def(&mut s, "R", p.rows);
                def(&mut s, "NBLK", p.cols / 32);
                def(&mut s, "BITS", p.format.bits());
                def(&mut s, "CODE_WORDS", p.format.code_words(p.cols));
                def(&mut s, "ROW_WORDS", p.format.row_words(p.cols));
                def(&mut s, "LPR", p.plan.lanes_per_row());
                def(&mut s, "GROUP_ROWS", p.plan.group_rows);
                def(&mut s, "GW", p.plan.grid_width);
                def(&mut s, "STAGGER", p.plan.stagger);
                def(&mut s, "AHEAD", p.plan.ahead);
                def(&mut s, "RT_WORDS", RT_WORDS);
                match p.epilogue {
                    Epilogue::Store => def(&mut s, "EPI", 0),
                    Epilogue::GdpConv { channels, taps } => {
                        if channels == 0 || !(2..=8).contains(&taps) {
                            return Err(Error::Plan(format!(
                                "convolution: {channels} channels, kernel size {taps} (2..=8)"
                            )));
                        }
                        def(&mut s, "EPI", 1);
                        def(&mut s, "CONV_CH", channels);
                        def(&mut s, "KTAPS", taps);
                    }
                    Epilogue::Act { clamp_bits } => {
                        let clamp = f32::from_bits(clamp_bits);
                        if !(clamp.is_finite() && clamp > 0.0) {
                            return Err(Error::Plan("activation clamp must be positive".into()));
                        }
                        def(&mut s, "EPI", 2);
                        hexdef(&mut s, "M_CLAMP", clamp);
                        hexdef(&mut s, "M_INV_CLAMP", 1.0 / clamp);
                    }
                    Epilogue::Write {
                        streams,
                        d,
                        store_update,
                    } => {
                        if !(1..=8).contains(&streams) || d == 0 {
                            return Err(Error::Plan(format!(
                                "write: streams {streams} must be in 1..=8, width {d} positive"
                            )));
                        }
                        def(&mut s, "EPI", 3);
                        def(&mut s, "NSTREAMS", streams);
                        def(&mut s, "DMODEL", d);
                        def(&mut s, "STORE_UPDATE", u32::from(store_update));
                    }
                }
                s.push_str(PROD_BUFFERS);
                s.push_str(DECODE_FUNCTIONS);
                s.push_str(&decoder(p.format));
                s.push_str(&mathfn::glsl());
                s.push_str(PROD_BODY);
                Ok(s)
            }
            TrunkKey::GdpState(g) => {
                stage_ok(g.rows)?;
                let ok = g.heads > 0
                    && g.key_dim > 0
                    && g.key_dim.is_multiple_of(4)
                    && g.value_dim > 0
                    && g.value_dim.is_multiple_of(4)
                    && g.value_dim <= 256
                    && (1..=8).contains(&g.steps);
                if !ok {
                    return Err(Error::Plan(format!(
                        "gdp state: heads {}, key width {} and value width {} (multiples of 4, value width up to 256), steps {} (1..=8)",
                        g.heads, g.key_dim, g.value_dim, g.steps
                    )));
                }
                let channels =
                    g.heads * g.key_dim * (1 + g.steps) + g.heads * g.steps * g.value_dim;
                let mut s = header(g.local_size(), true, &self.id());
                def(&mut s, "R", g.rows);
                def(&mut s, "NHEADS", g.heads);
                def(&mut s, "DK", g.key_dim);
                def(&mut s, "DV", g.value_dim);
                def(&mut s, "NJ", g.steps);
                def(&mut s, "RT_WORDS", RT_WORDS);
                def(&mut s, "OFF_K", g.heads * g.key_dim);
                def(&mut s, "OFF_V", g.heads * g.key_dim * (1 + g.steps));
                def(&mut s, "OFF_GATE", channels);
                def(&mut s, "OFF_DECAY", channels + g.heads * g.value_dim);
                def(
                    &mut s,
                    "OFF_BETA",
                    channels + g.heads * g.value_dim + g.heads,
                );
                hexdef(&mut s, "M_EPS", f32::from_bits(g.eps_bits));
                hexdef(&mut s, "M_KEY_EPS", GDP_KEY_EPS);
                hexdef(&mut s, "M_INV_DV", 1.0 / g.value_dim as f32);
                hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / (g.key_dim as f32).sqrt());
                s.push_str(&mathfn::glsl());
                s.push_str(GDP_STATE_BODY);
                Ok(s)
            }
            TrunkKey::MathProbe => {
                let mut s = header(64, true, &self.id());
                s.push_str(&mathfn::glsl());
                s.push_str(mathfn::PROBE_BODY);
                Ok(s)
            }
        }
    }
}

/// Stream read. Unit = one row of the pass, one workgroup per row.
///
/// p1 stream base, p2 stream stride per row (`S * d` or more), p3 output
/// base, p4 output stride per row (all words of binding 3), p5 parameter
/// base in binding 4: `S` read factors, then `d` gains.
///
/// Order of operations: `mix_i = ((0 + f_0 x_0i) + f_1 x_1i) + ...`; lane `l`
/// sums `mix_i^2` over `i = l, l + LS, ...`; the lanes are reduced as a
/// tree; `scale = rsqrt(total * (1/d) + eps)`; `out_i = (mix_i * scale) * g_i`.
const READ_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint xb = pc.p[1] + row * pc.p[2];
    uint ob = pc.p[3] + row * pc.p[4];
    float fac[NSTREAMS];
    for (uint s = 0u; s < NSTREAMS; s++) fac[s] = PF(pc.p[5] + s);
    precise float acc = 0.0;
    for (uint i = lane; i < DMODEL; i += LS) {
        precise float mixv = 0.0;
        for (uint s = 0u; s < NSTREAMS; s++) {
            precise float t = fac[s] * F.f[xb + s * DMODEL + i];
            mixv += t;
        }
        F.f[ob + i] = mixv;
        precise float sq = mixv * mixv;
        acc += sq;
    }
    sh[lane] = acc;
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) sh[lane] += sh[lane + s];
        barrier();
    }
    precise float mean = sh[0] * M_INV_D;
    precise float ms = mean + M_EPS;
    float scale = det_rsqrt(ms);
    for (uint i = lane; i < DMODEL; i += LS) {
        precise float v = F.f[ob + i] * scale;
        precise float o = v * PF(pc.p[5] + NSTREAMS + i);
        F.f[ob + i] = o;
    }
}
"#;

const PROD_BUFFERS: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) buffer B5 { float s[]; } S;
#define PF(i) uintBitsToFloat(P.p[i])
"#;

/// Product with epilogue. The product part is the row product of
/// `kernelgen` for a matrix source, operation for operation.
///
/// Unit = `GW` workgroups = `GW * GROUP_ROWS` matrix rows. p1 rows in this
/// segment, p2 weight base, p4 input base, p5 input stride per row, p6
/// output base, p7 output stride per row, p8 first matrix row of the
/// segment (all in words; inputs in binding 2/3, outputs in binding 3).
///
/// Epilogue parameters:
/// * convolution: p9 taps base in binding 4 (`K` per channel, oldest tap
///   first), p10 row table base in binding 4, p11 word offset of the window
///   inside a state slot (`K - 1` values per channel, oldest first);
/// * write: p9 factor base in binding 4 (`S` keep factors, `S` write gains),
///   p10 stream base, p11 stream stride per row; p6/p7 the copy of the
///   product if it is stored.
const PROD_BODY: &str = r#"
#if LPR > 1
shared float sh[LS * R];
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint unit = FIRST + gl_WorkGroupID.y;
    uint xb[R];
    uint row = (unit * GW + gl_WorkGroupID.x) * GROUP_ROWS + lane / LPR;
    uint wbase = pc.p[2];
    uint m = max(LIVE, 1u);
    bool live = row < pc.p[1];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
    // Canonical slot of this lane within its matrix row; partial sums are
    // kept by slot, so the stagger does not move the summation.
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
                        PREC vec4 prod = v * XV.x[xb[n] + k * 8u + j];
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
    uint grow = pc.p[8] + row;
#if EPI == 1
    if (grow < CONV_CH) {
        uint tb = pc.p[9] + grow * KTAPS;
        uint wo = pc.p[11] + grow * (KTAPS - 1u);
        for (uint n = 0u; n < R; n++) {
            if (n < m) {
                // The rows of a pass are in dependency order and the slot a
                // row reads is the one its parent wrote earlier in this loop.
                uint rb = pc.p[10] + n * RT_WORDS;
                uint sbase = P.p[rb + 1u] + wo;
                uint dbase = P.p[rb + 2u] + wo;
                float hist[KTAPS - 1];
                for (uint j = 0u; j + 1u < KTAPS; j++) hist[j] = S.s[sbase + j];
                precise float sum = 0.0;
                for (uint j = 0u; j + 1u < KTAPS; j++) {
                    precise float t = PF(tb + j) * hist[j];
                    sum += t;
                }
                precise float tl = PF(tb + KTAPS - 1u) * acc[n];
                sum += tl;
                F.f[pc.p[6] + n * pc.p[7] + grow] = det_silu(sum);
                for (uint j = 0u; j + 2u < KTAPS; j++) S.s[dbase + j] = hist[j + 1u];
                S.s[dbase + KTAPS - 2u] = acc[n];
            }
        }
    } else {
        for (uint n = 0u; n < R; n++) {
            if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
        }
    }
#elif EPI == 2
    for (uint n = 0u; n < R; n++) {
        if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = det_act(acc[n]);
    }
#elif EPI == 3
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint xs = pc.p[10] + n * pc.p[11] + grow;
            for (uint s = 0u; s < NSTREAMS; s++) {
                precise float kx = PF(pc.p[9] + s) * F.f[xs + s * DMODEL];
                precise float gu = PF(pc.p[9] + NSTREAMS + s) * acc[n];
                precise float nx = kx + gu;
                F.f[xs + s * DMODEL] = nx;
            }
#if STORE_UPDATE == 1
            F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
#endif
        }
    }
#else
    for (uint n = 0u; n < R; n++) {
        if (n < m) F.f[pc.p[6] + n * pc.p[7] + grow] = acc[n];
    }
#endif
}
"#;

/// GDP state update. Unit = one head; lane `r` owns row `r` of the head's
/// state matrix (`Dk` values), for every row of the pass in turn.
///
/// p1 base of the projection outputs, p2 their stride per row (binding 2/3,
/// multiples of 4 words: `q | k | v | gate | decay | beta`), p3 parameter
/// base in binding 4 (`H` values `-exp(A_log)`, `H` values `dt_bias`,
/// `H * Dv` output gains), p4 row table base in binding 4, p5 word offset of
/// the state matrices inside a slot (multiple of 4), p6 output base, p7
/// output stride per row.
///
/// Order of operations per row of the pass and head:
/// 1. sums of squares of the `J` keys and of the query: lane `l` adds the
///    elements `l, l + LS, ...`, the lanes are reduced as a tree;
///    `nk_j = rsqrt(sum + 1e-6)`, `nq = rsqrt(sum + 1e-6) * (1/sqrt(Dk))`;
/// 2. `gamma = exp(-exp(A_log) * softplus(decay + dt_bias))`,
///    `beta_j = sigmoid(b_j)`;
/// 3. per state row, `J + 1` sweeps over its `Dk / 4` vectors: sweep `p`
///    rebuilds `z_p = gamma * Z + sum_{j<p} c_j * (k_j * nk_j)` (terms added
///    in ascending `j`) and accumulates `z_p * (k_p * nk_p)` (sweep `J`:
///    stores `z_J` and accumulates `z_J * (q * nq)`) in a `vec4`, reduced
///    as `(x + y) + (z + w)`; `c_p = beta_p * (v_p - dot_p)`;
/// 4. `y = dot_J * silu(gate)`; sum of `y^2` over the head as a tree over
///    the lanes; `out = (y * rsqrt(sum * (1/Dv) + eps)) * gain`.
///
/// Scalars are widened with `vec4(s)` before they multiply a vector: a
/// vector-times-scalar operation is not covered by `precise` on every
/// translation path (on MoltenVK the results then differed from the scalar
/// twin by a few units in the last place).
const GDP_STATE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { vec4 z[]; } SV;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sa[LS * (NJ + 1)];
shared float sc[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = FIRST + gl_WorkGroupID.y;
    uint m = max(LIVE, 1u);
    for (uint n = 0u; n < R; n++) {
        bool on = n < m && lane < DV;
        uint yb = pc.p[1] + min(n, m - 1u) * pc.p[2];
        uint qb = yb + h * DK;
        uint kb = yb + OFF_K + h * NJ * DK;
        for (uint j = 0u; j <= NJ; j++) {
            uint b = j < NJ ? kb + j * DK : qb;
            precise float a = 0.0;
            for (uint i = lane; i < DK; i += LS) {
                float v = F.f[b + i];
                precise float sq = v * v;
                a += sq;
            }
            sa[j * LS + lane] = a;
        }
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) {
                for (uint j = 0u; j <= NJ; j++) sa[j * LS + lane] += sa[j * LS + lane + s];
            }
            barrier();
        }
        float nk[NJ];
        for (uint j = 0u; j < NJ; j++) {
            precise float t = sa[j * LS] + M_KEY_EPS;
            nk[j] = det_rsqrt(t);
        }
        precise float tq = sa[NJ * LS] + M_KEY_EPS;
        precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
        float gated = 0.0;
        if (on) {
            uint rb = pc.p[4] + n * RT_WORDS;
            uint zo = pc.p[5] + (h * DV + lane) * DK;
            uint zs = (P.p[rb + 1u] + zo) >> 2u;
            uint zd = (P.p[rb + 2u] + zo) >> 2u;
            precise float da = F.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
            precise float ga = PF(pc.p[3] + h) * det_softplus(da);
            float gamma = det_exp(ga);
            float coef[NJ];
            for (uint p = 0u; p <= NJ; p++) {
                precise vec4 a4 = vec4(0.0);
                for (uint c = 0u; c < DK / 4u; c++) {
                    precise vec4 zv = vec4(gamma) * SV.z[zs + c];
                    for (uint j = 0u; j < p; j++) {
                        precise vec4 kh = XV.x[(kb >> 2u) + j * (DK / 4u) + c] * vec4(nk[j]);
                        precise vec4 up = vec4(coef[j]) * kh;
                        zv += up;
                    }
                    if (p < NJ) {
                        precise vec4 kh = XV.x[(kb >> 2u) + p * (DK / 4u) + c] * vec4(nk[p]);
                        precise vec4 t = zv * kh;
                        a4 += t;
                    } else {
                        SV.z[zd + c] = zv;
                        precise vec4 qh = XV.x[(qb >> 2u) + c] * vec4(nq);
                        precise vec4 t = zv * qh;
                        a4 += t;
                    }
                }
                precise float s01 = a4.x + a4.y;
                precise float s23 = a4.z + a4.w;
                precise float dt = s01 + s23;
                if (p < NJ) {
                    float beta = det_sigmoid(F.f[yb + OFF_BETA + h * NJ + p]);
                    precise float e = F.f[yb + OFF_V + (h * NJ + p) * DV + lane] - dt;
                    precise float cf = beta * e;
                    coef[p] = cf;
                } else {
                    precise float g = dt * det_silu(F.f[yb + OFF_GATE + h * DV + lane]);
                    gated = g;
                }
            }
        }
        precise float gsq = gated * gated;
        sc[lane] = gsq;
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) sc[lane] += sc[lane + s];
            barrier();
        }
        precise float mean = sc[0] * M_INV_DV;
        precise float ms = mean + M_EPS;
        float scale = det_rsqrt(ms);
        if (on) {
            precise float o1 = gated * scale;
            precise float o2 = o1 * PF(pc.p[3] + 2u * NHEADS + h * DV + lane);
            F.f[pc.p[6] + n * pc.p[7] + h * DV + lane] = o2;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn prod(epilogue: Epilogue, rows: u32) -> TrunkKey {
        TrunkKey::Prod(ProdKey {
            format: WeightFormat::BF16,
            cols: 3072,
            rows,
            plan: RowPlan::WIDE,
            strict: true,
            epilogue,
        })
    }

    fn all_keys() -> Vec<TrunkKey> {
        let mut keys = vec![
            TrunkKey::Read {
                d: 3072,
                streams: 3,
                eps_bits: 1e-5f32.to_bits(),
            },
            TrunkKey::MathProbe,
        ];
        for rows in [1, 2, 4, 8] {
            for e in [
                Epilogue::Store,
                Epilogue::GdpConv {
                    channels: 16896,
                    taps: 4,
                },
                Epilogue::Act {
                    clamp_bits: 16f32.to_bits(),
                },
                Epilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: false,
                },
                Epilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: true,
                },
            ] {
                keys.push(prod(e, rows));
            }
            keys.push(TrunkKey::GdpState(GdpStateKey {
                heads: 24,
                key_dim: 128,
                value_dim: 64,
                steps: 3,
                eps_bits: 1e-5f32.to_bits(),
                rows,
            }));
        }
        keys
    }

    #[test]
    fn keys_are_unique_and_generate() {
        let mut ids = std::collections::HashSet::new();
        for k in all_keys() {
            assert!(ids.insert(k.id()), "duplicate key {}", k.id());
            let src = k.glsl().unwrap();
            assert!(src.starts_with("#version 450"));
            assert!(src.contains(&k.id()));
        }
    }

    #[test]
    fn no_kernel_uses_a_driver_function() {
        // Division and the built-in elementary functions differ per driver.
        for k in all_keys() {
            if k == TrunkKey::MathProbe {
                continue;
            }
            let src = k.glsl().unwrap();
            for line in src.lines() {
                let code = line.split("//").next().unwrap_or("");
                for banned in [
                    " / ",
                    "sqrt(",
                    "exp(",
                    "tanh(",
                    "log(",
                    "pow(",
                    "inversesqrt(",
                ] {
                    let hit = code.match_indices(banned).any(|(at, _)| {
                        // `det_exp(` and friends are ours; `DK / 4u` is integer.
                        let own = code[..at].ends_with("det_")
                            || code[..at].ends_with("det_r")
                            || banned == " / "
                                && (code[at..].starts_with(" / 4u")
                                    || code[at..].starts_with(" / LPR"));
                        !own
                    });
                    assert!(!hit, "{}: `{banned}` in `{line}`", k.id());
                }
            }
        }
    }

    #[test]
    fn sources_translate_when_a_compiler_is_present() {
        let mut compiler = crate::compile::Compiler::new(None);
        if !compiler.glslc_available() {
            eprintln!("SKIP sources_translate_when_a_compiler_is_present: no `glslc`");
            return;
        }
        for k in all_keys() {
            let src = k.glsl().unwrap();
            if let Err(e) = compiler.spirv(&src) {
                panic!("{}: {e}", k.id());
            }
        }
    }

    #[test]
    fn bad_parameters_are_refused() {
        assert!(
            prod(
                Epilogue::GdpConv {
                    channels: 8,
                    taps: 1
                },
                1
            )
            .glsl()
            .is_err()
        );
        assert!(prod(Epilogue::Store, 3).glsl().is_err());
        assert!(
            TrunkKey::Read {
                d: 30,
                streams: 3,
                eps_bits: 0
            }
            .glsl()
            .is_err()
        );
        assert!(
            TrunkKey::GdpState(GdpStateKey {
                heads: 2,
                key_dim: 126,
                value_dim: 64,
                steps: 3,
                eps_bits: 0,
                rows: 1
            })
            .glsl()
            .is_err()
        );
    }
}
