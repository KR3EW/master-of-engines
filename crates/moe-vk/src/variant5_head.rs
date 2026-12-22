//! Fifth-round helpers for the output head of the packed tiers (`int6` in
//! `fast-v0`, `int8` in `dense8-v0`):
//!
//! * [`head_logit`]: host twin of the head's logit kernel for any packed
//!   format (block scales included), in the kernel's order of summation.
//! * [`presort_exact`]: the low-resolution copy and the error terms of
//!   [`crate::head::Presort`] for an exact matrix in any packed format (the
//!   existing builder takes BF16 only). The terms bound the difference of
//!   the two computed logits, so the presorted method of
//!   [`crate::head::Head`] returns the token of the full method whatever the
//!   exact format is.
//! * [`plant`]: a synthetic head whose exact logits follow a given profile
//!   (the leading logits and the log-sum-exp of real positions): rows are a
//!   planted component along a few orthogonal hidden states plus a random
//!   remainder of a chosen norm.
//! * [`HeadLogitsV`]: variants of the logit kernel for several hidden rows,
//!   each with the order of operations of the standard kernel (eight lanes
//!   per matrix row over its blocks, the same pairwise tree): activations
//!   once per workgroup in shared memory, several matrix rows per group of
//!   eight lanes, the tree by subgroup shuffles, a bitfield decoder,
//!   persistent workgroups.

use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::head::{HEAD_LPR, HEAD_LS, HeadKernel, HeadLayout, Presort};
use crate::kernelgen::{Code, DECODE_FUNCTIONS, Scale, WeightFormat, decoder, def, header};
use crate::pack::{PackedMatrix, ScaleData};
use crate::synth::Rng;
use crate::variant::rig::{Dispatch, KernelSrc, Ledger, Span, Step, check_spans};
use crate::variant3::search::{CTL_WORDS, par_map};

/// Rows per chunk of the host builders.
const CHUNK_ROWS: usize = 2048;

/// Host twin of the head's logit kernel: eight lanes per matrix row over its
/// blocks of 32 columns (block `k` on lane `k % 8`), per block four partial
/// sums over the eight words, `(t0 + t1) + (t2 + t3)` times the block scale,
/// then the pairwise tree over the lanes.
pub fn head_logit(m: &PackedMatrix, token: usize, h: &[f32]) -> f32 {
    let cols = m.cols as usize;
    let lpr = HEAD_LPR as usize;
    let mut lanes = vec![0f32; lpr];
    for k in 0..cols / 32 {
        let mut t = [0f32; 4];
        for j in 0..8 {
            for (i, ti) in t.iter_mut().enumerate() {
                let c = k * 32 + j * 4 + i;
                let p = m.element(token, c) * h[c];
                *ti += p;
            }
        }
        let sc = m.scale(token, k);
        let blocksum = (t[0] + t[1]) + (t[2] + t[3]);
        let scaled = sc * blocksum;
        lanes[k % lpr] += scaled;
    }
    let mut s = lpr / 2;
    while s > 0 {
        for i in 0..s {
            lanes[i] += lanes[i + s];
        }
        s /= 2;
    }
    lanes[0]
}

/// The copy and error terms of [`Presort`] for an exact matrix in any packed
/// format: the exact values (element times block scale, exact in `f64`) are
/// requantized to `bits` bits with one `f32` scale per 32 columns, and
///
/// ```text
/// eps = |w - c|_2 + (d + d/32 + 8) * 2^-24 * (|w|_2 + |c|_2)
/// ```
///
/// as in [`Presort::build`]: Cauchy-Schwarz on the difference of the two
/// exact dot products plus the rounding of both computed sums (a sum of `n`
/// products in any order, block scales included, is off by at most
/// `n * 2^-24 / (1 - n * 2^-24)` times the sum of the magnitudes of its
/// terms). Evaluated in binary64 and rounded up.
pub fn presort_exact(exact: &PackedMatrix, bits: u8) -> Result<Presort> {
    if !(2..=8).contains(&bits) {
        return Err(Error::Plan("presort: 2 to 8 bits".into()));
    }
    let (rows, cols) = (exact.rows as usize, exact.cols as usize);
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(Error::Plan("presort: width a multiple of 32".into()));
    }
    let nblk = cols / 32;
    let qmax = f64::from((1i32 << (bits - 1)) - 1);
    let mask = (1u32 << bits) - 1;
    let n_ops = (cols + nblk + 8) as f64;
    let gamma = n_ops * 2f64.powi(-24) / (1.0 - n_ops * 2f64.powi(-24));
    let format = WeightFormat {
        code: Code::Int(bits),
        scale: Scale::F32,
    };
    let parts = rows.div_ceil(CHUNK_ROWS);
    let res: Vec<Result<(Vec<u32>, Vec<f32>)>> = par_map(parts, &|c| {
        let r0 = c * CHUNK_ROWS;
        let r1 = (r0 + CHUNK_ROWS).min(rows);
        let n = r1 - r0;
        let mut codes = vec![0u16; n * cols];
        let mut scales = vec![0f32; n * nblk];
        let mut eps = Vec::with_capacity(n);
        let mut block = [0f64; 32];
        for r in r0..r1 {
            let (mut d2, mut w2, mut c2) = (0f64, 0f64, 0f64);
            for k in 0..nblk {
                let s = f64::from(exact.scale(r, k));
                let mut top = 0f64;
                for (i, b) in block.iter_mut().enumerate() {
                    *b = f64::from(exact.element(r, k * 32 + i)) * s;
                    top = top.max(b.abs());
                }
                // As the BF16 builder: the scale is the f32 of top / qmax.
                let scale = if top > 0.0 {
                    (top / qmax) as f32
                } else {
                    1e-30
                };
                scales[(r - r0) * nblk + k] = scale;
                for (i, v) in block.iter().enumerate() {
                    let q = (v / f64::from(scale)).round().clamp(-qmax, qmax);
                    codes[(r - r0) * cols + k * 32 + i] = ((q as i32) as u32 & mask) as u16;
                    let cv = q * f64::from(scale);
                    d2 += (v - cv).powi(2);
                    w2 += v * v;
                    c2 += cv * cv;
                }
            }
            let e = (d2.sqrt() + gamma * (w2.sqrt() + c2.sqrt())) * (1.0 + 1e-6);
            let mut f = e as f32;
            if f64::from(f) < e {
                f = f32::from_bits(f.to_bits() + 1);
            }
            eps.push(f);
        }
        let m = PackedMatrix::pack(
            format,
            n as u32,
            cols as u32,
            &codes,
            &ScaleData::F32(scales),
        )?;
        Ok((m.words, eps))
    });
    let mut words = Vec::new();
    let mut eps = Vec::with_capacity(rows);
    for r in res {
        let (w, e) = r?;
        words.extend(w);
        eps.extend(e);
    }
    Ok(Presort {
        lowres: PackedMatrix {
            format,
            rows: exact.rows,
            cols: exact.cols,
            words,
        },
        eps,
    })
}

/// Logits of one real position: the leading values (descending) and the
/// log-sum-exp over the whole vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// Leading logits, descending.
    pub top: Vec<f32>,
    /// Log-sum-exp of all logits.
    pub lse: f64,
}

/// A synthetic head to plant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantSpec {
    /// Packed format of the exact matrix (integer codes with E4M4 scales).
    pub format: WeightFormat,
    /// Vocabulary.
    pub vocab: u32,
    /// Model width.
    pub dim: u32,
    /// Spread of the logits outside the leaders.
    pub sigma: f64,
    /// Alignment: the row norm is `sigma / align` for hidden states of norm
    /// `sqrt(dim)`; 1 is the case of random directions (logit spread = row
    /// norm times hidden norm over `sqrt(dim)`), larger values make the
    /// logits larger against the rows.
    pub align: f64,
    /// Hidden states (positions) to plant, at most 32.
    pub positions: usize,
    /// Seed.
    pub seed: u64,
}

/// A planted head.
#[derive(Debug, Clone, PartialEq)]
pub struct Planted {
    /// The exact matrix.
    pub matrix: PackedMatrix,
    /// Hidden states, `positions * dim`.
    pub hidden: Vec<f32>,
    /// Tokens that carry the leading logits of each position.
    pub leaders: Vec<Vec<u32>>,
    /// Mean of the logits outside the leaders, per position.
    pub bulk_mean: Vec<f64>,
}

fn gauss(rng: &mut Rng) -> f64 {
    let u1 = (f64::from((rng.next_u64() >> 40) as u32) + 0.5) / 16_777_216.0;
    let u2 = (f64::from((rng.next_u64() >> 40) as u32) + 0.5) / 16_777_216.0;
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Smallest E4M4 scale byte (with biased exponent `base`) whose scale is at
/// least `need`, and that scale.
fn e4m4_at_least(need: f64, base: u32) -> (u8, f64) {
    let unit = 2f64.powi(base as i32 - 127);
    for c in 0..=255u8 {
        let s = unit * 2f64.powi(i32::from(c >> 4)) * (1.0 + f64::from(c & 15) / 16.0);
        if s >= need {
            return (c, s);
        }
    }
    (255, unit * 2f64.powi(15) * (1.0 + 15.0 / 16.0))
}

/// Plants a head: per position `p` a hidden state `h_p = sqrt(d) u_p` with
/// orthonormal `u_p`, per token the logits `L_v^p` (the profile's leaders on
/// pseudo-random tokens, the rest normal with spread `sigma` and the mean
/// that gives the profile's log-sum-exp, cut below the last leader), and the
/// row `w_v = sum_p L_v^p / sqrt(d) u_p + r_v` with a random remainder `r_v`
/// orthogonal to all `u_p`, of the norm that makes `|w_v| = sigma / align`.
/// The rows are then quantized to the packed format, so the exact logits
/// differ from the planted ones by the quantization (as in a real head).
pub fn plant(spec: &PlantSpec, profiles: &[Profile]) -> Result<Planted> {
    let (v, d, np) = (spec.vocab as usize, spec.dim as usize, spec.positions);
    let Code::Int(bits) = spec.format.code else {
        return Err(Error::Plan("plant: integer formats only".into()));
    };
    if spec.format.scale != Scale::E4m4 || profiles.is_empty() || !(1..=32).contains(&np) {
        return Err(Error::Plan(
            "plant: E4M4 scales, 1 to 32 positions, a profile".into(),
        ));
    }
    if d == 0 || !d.is_multiple_of(32) || v < 1024 {
        return Err(Error::Plan(
            "plant: width a multiple of 32, vocabulary >= 1024".into(),
        ));
    }
    let mut rng = Rng(spec.seed);
    // Orthonormal directions (Gram-Schmidt in f64).
    let mut u: Vec<Vec<f64>> = Vec::new();
    for _ in 0..np {
        let mut g: Vec<f64> = (0..d).map(|_| gauss(&mut rng)).collect();
        for b in &u {
            let dot: f64 = g.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in g.iter_mut().zip(b) {
                *x -= dot * y;
            }
        }
        let n = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        u.push(g.iter().map(|x| x / n).collect());
    }
    let sd = (d as f64).sqrt();
    let hidden: Vec<f32> = u.iter().flatten().map(|x| (x * sd) as f32).collect();
    // Leaders and bulk means.
    let mut leaders = Vec::new();
    let mut lead_val: Vec<std::collections::HashMap<u32, f32>> = Vec::new();
    let mut bulk_mean = Vec::new();
    let mut cut = Vec::new();
    for p in 0..np {
        let prof = &profiles[p % profiles.len()];
        let mut toks = Vec::new();
        let mut map = std::collections::HashMap::new();
        let mut r = Rng(spec.seed ^ 0x5EED ^ (p as u64) << 20);
        for val in &prof.top {
            let t = loop {
                let t = (r.next_u64() % v as u64) as u32;
                if !map.contains_key(&t) {
                    break t;
                }
            };
            toks.push(t);
            map.insert(t, *val);
        }
        let lead_mass: f64 = prof.top.iter().map(|x| f64::from(*x).exp()).sum();
        let rest = (prof.lse.exp() - lead_mass).max(1e-300);
        let bulk = (v - prof.top.len()) as f64;
        let mu = (rest / bulk).ln() - spec.sigma * spec.sigma / 2.0;
        bulk_mean.push(mu);
        cut.push(f64::from(*prof.top.last().unwrap_or(&0.0)));
        leaders.push(toks);
        lead_val.push(map);
    }
    let wnorm = spec.sigma / spec.align;
    let qmax = f64::from((1i32 << (bits - 1)) - 1);
    let mask = (1u32 << bits) - 1;
    // Scale range: blocks of a row of norm wnorm have maxima around
    // 3 wnorm / sqrt(d); the range starts 2^4 below.
    let typ = 3.0 * wnorm / sd / qmax;
    let base = (127 + typ.log2().floor() as i32 - 4).clamp(1, 239) as u32;
    let parts = v.div_ceil(CHUNK_ROWS);
    let nblk = d / 32;
    let res: Vec<Result<Vec<u32>>> = par_map(parts, &|c| {
        let r0 = c * CHUNK_ROWS;
        let r1 = (r0 + CHUNK_ROWS).min(v);
        let n = r1 - r0;
        let mut codes = vec![0u16; n * d];
        let mut sbytes = vec![0u8; n * nblk];
        let mut w = vec![0f64; d];
        for row in r0..r1 {
            let mut rng = Rng(spec.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ row as u64);
            // Planted part.
            let mut planted2 = 0f64;
            let mut lv = vec![0f64; np];
            for p in 0..np {
                let l = match lead_val[p].get(&(row as u32)) {
                    Some(x) => f64::from(*x),
                    None => loop {
                        let x = bulk_mean[p] + spec.sigma * gauss(&mut rng);
                        if x < cut[p] {
                            break x;
                        }
                    },
                };
                lv[p] = l / sd;
                planted2 += lv[p] * lv[p];
            }
            // Remainder orthogonal to the directions.
            for x in w.iter_mut() {
                *x = gauss(&mut rng);
            }
            for b in &u {
                let dot: f64 = w.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in w.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
            let rn = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            let want = (wnorm * wnorm - planted2).max(wnorm * wnorm * 1e-4).sqrt();
            for x in w.iter_mut() {
                *x *= want / rn;
            }
            for (p, b) in u.iter().enumerate() {
                for (x, y) in w.iter_mut().zip(b) {
                    *x += lv[p] * y;
                }
            }
            // Quantize.
            for k in 0..nblk {
                let blk = &w[k * 32..(k + 1) * 32];
                let top = blk.iter().fold(0f64, |m, x| m.max(x.abs()));
                let (sc, s) = e4m4_at_least(top / qmax, base);
                sbytes[(row - r0) * nblk + k] = sc;
                for (i, x) in blk.iter().enumerate() {
                    let q = (x / s).round().clamp(-qmax, qmax);
                    codes[(row - r0) * d + k * 32 + i] = ((q as i32) as u32 & mask) as u16;
                }
            }
        }
        let m = PackedMatrix::pack(
            spec.format,
            n as u32,
            d as u32,
            &codes,
            &ScaleData::E4m4 {
                codes: sbytes,
                base,
            },
        )?;
        Ok(m.words)
    });
    let mut words = Vec::new();
    for r in res {
        words.extend(r?);
    }
    Ok(Planted {
        matrix: PackedMatrix {
            format: spec.format,
            rows: spec.vocab,
            cols: spec.dim,
            words,
        },
        hidden,
        leaders,
        bulk_mean,
    })
}

/// A variant of the head's logit kernel for all rows of the matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeadLogitsV {
    /// Matrix rows per group of eight lanes.
    pub g: u32,
    /// Activations once per workgroup in shared memory.
    pub xlds: bool,
    /// Bitfield decoder (integer formats).
    pub bfe: bool,
    /// Tree over the eight lanes by subgroup shuffles.
    pub shfl: bool,
}

impl HeadLogitsV {
    /// The variants of the search (`None`: the standard kernel).
    pub fn catalogue() -> Vec<(&'static str, Option<HeadLogitsV>)> {
        let v = |g, xlds, bfe, shfl| Some(HeadLogitsV { g, xlds, bfe, shfl });
        vec![
            ("std", None),
            ("persist", v(1, false, false, false)),
            ("shfl", v(1, false, false, true)),
            ("g2-shfl", v(2, false, false, true)),
            ("g4-shfl", v(4, false, false, true)),
            ("xlds-shfl", v(1, true, false, true)),
            ("xlds-g2-shfl", v(2, true, false, true)),
            ("xlds-g4-shfl", v(4, true, false, true)),
            ("bfe-g2-shfl", v(2, false, true, true)),
            ("xlds-bfe-g2-shfl", v(2, true, true, true)),
        ]
    }

    /// Shared memory of the variant (bytes).
    pub fn shared_bytes(self, dim: u32, rows: u32) -> u32 {
        let x = if self.xlds { rows * dim * 4 } else { 0 };
        let t = if self.shfl {
            0
        } else {
            HEAD_LS * self.g * rows * 4
        };
        x + t
    }
}

/// Workgroups of a persistent logit dispatch (at most).
pub const HEAD_GROUPS: u32 = 1024;

/// The layout the standard kernels of a head of `vocab` rows use.
pub fn head_layout(vocab: u32, dim: u32, rows: u32) -> HeadLayout {
    HeadLayout {
        vocab,
        dim,
        cap: 2048,
        stage: rows,
    }
}

/// The logit kernel of a variant (`None`: the standard kernel) for `rows`
/// hidden rows.
pub fn logits_kernel(
    v: Option<HeadLogitsV>,
    format: WeightFormat,
    vocab: u32,
    dim: u32,
    rows: u32,
) -> Result<KernelSrc> {
    let l = head_layout(vocab, dim, rows);
    let Some(v) = v else {
        let k = HeadKernel::Logits {
            format,
            rows,
            list: false,
        };
        return Ok(KernelSrc {
            id: k.id(&l, true),
            glsl: k.glsl(&l, true)?,
        });
    };
    crate::kernelgen::stage_ok(rows)?;
    if !(1..=4).contains(&v.g) || dim == 0 || !dim.is_multiple_of(32) {
        return Err(Error::Plan("head variant: 1 to 4 rows per group".into()));
    }
    if v.bfe && !matches!(format.code, Code::Int(_)) {
        return Err(Error::Plan("the bitfield decoder is for integers".into()));
    }
    let id = format!(
        "variant5/head-logits/{}/d{dim}/r{rows}/g{}{}{}{}",
        format.name(),
        v.g,
        if v.xlds { "-xlds" } else { "" },
        if v.bfe { "-bfe" } else { "" },
        if v.shfl { "-shfl" } else { "" },
    );
    let mut s = header(HEAD_LS, true, &id);
    if v.shfl {
        s = s.replacen(
            "#version 450\n",
            "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle_relative : require\n",
            1,
        );
    }
    def(&mut s, "R", rows);
    def(&mut s, "G", v.g);
    def(&mut s, "GR", v.g * rows);
    def(&mut s, "NBLK", dim / 32);
    def(&mut s, "DIM4", dim / 4);
    def(&mut s, "BITS", format.bits());
    def(&mut s, "CODE_WORDS", format.code_words(dim));
    def(&mut s, "ROW_WORDS", format.row_words(dim));
    def(&mut s, "LPR", HEAD_LPR);
    def(&mut s, "AHEAD", v.g);
    def(&mut s, "XLDS", u32::from(v.xlds));
    def(&mut s, "SHFL", u32::from(v.shfl));
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 3) buffer B3 { uint y[]; } Y;
"#,
    );
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    if v.bfe {
        s.push_str(BFE);
    }
    s.push_str(LOGITS_V_BODY);
    Ok(KernelSrc { id, glsl: s })
}

const BFE: &str = r#"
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

/// Push constants as the standard kernel: p1 rows, p2 weight base, p4 x base,
/// p5 x row stride, p6 output base, p7 output row stride, p8 first row.
const LOGITS_V_BODY: &str = r#"
#if XLDS == 1
shared vec4 xs[R * DIM4];
#define XV(n, i) xs[(n) * DIM4 + (i)]
#else
#define XV(n, i) X.x[xb[n] + (i)]
#endif
#if SHFL == 0
shared float sh[LS * GR];
#endif
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint q = lane & (LPR - 1u);
    uint sub = lane / LPR;
    uint m = max(LIVE, 1u);
    uint nrows = pc.p[1];
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
#if XLDS == 1
    for (uint i = lane; i < R * DIM4; i += LS) {
        uint n = i / DIM4;
        xs[i] = X.x[xb[n] + (i - n * DIM4)];
    }
    barrier();
#endif
    uint per = (LS / LPR) * G;
    for (uint base = gl_WorkGroupID.x * per; base < nrows; base += gl_NumWorkGroups.x * per) {
        uint r0 = base + sub * G;
        PREC float acc[GR];
        for (uint e = 0u; e < GR; e++) acc[e] = 0.0;
        for (uint k = q; k < NBLK; k += LPR) {
            for (uint g = 0u; g < G; g++) {
                // Rows past the end recompute the last row; never stored.
                uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = W.w[cb + k * BITS + i];
            }
            PREC vec4 t[GR];
            for (uint e = 0u; e < GR; e++) t[e] = vec4(0.0);
            for (uint j = 0u; j < 8u; j++) {
                vec4 xv[R];
                for (uint n = 0u; n < R; n++) xv[n] = XV(n, k * 8u + j);
                for (uint g = 0u; g < G; g++) {
                    vec4 v = DEC4(g * BITS, j);
                    for (uint n = 0u; n < R; n++) {
                        PREC vec4 prod = v * xv[n];
                        t[g * R + n] += prod;
                    }
                }
            }
            for (uint g = 0u; g < G; g++) {
                uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                float sc = BLOCK_SCALE(cb + CODE_WORDS, k);
                for (uint n = 0u; n < R; n++) {
                    PREC float s01 = t[g * R + n].x + t[g * R + n].y;
                    PREC float s23 = t[g * R + n].z + t[g * R + n].w;
                    PREC float blocksum = s01 + s23;
                    PREC float scaled = sc * blocksum;
                    acc[g * R + n] += scaled;
                }
            }
        }
        // The tree of the standard kernel: lane q adds lane q + s, s = 4, 2, 1.
#if SHFL == 1
        for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
            for (uint e = 0u; e < GR; e++) {
                float o = subgroupShuffleDown(acc[e], s);
                if (q < s) {
                    PREC float z = acc[e] + o;
                    acc[e] = z;
                }
            }
        }
#else
        uint so = sub * LPR;
        for (uint e = 0u; e < GR; e++) sh[(so + q) * GR + e] = acc[e];
        barrier();
        for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
            if (q < s) {
                for (uint e = 0u; e < GR; e++) sh[(so + q) * GR + e] += sh[(so + q + s) * GR + e];
            }
            barrier();
        }
        for (uint e = 0u; e < GR; e++) acc[e] = sh[so * GR + e];
        barrier();
#endif
        if (q == 0u) {
            for (uint g = 0u; g < G; g++) {
                uint row = r0 + g;
                if (row >= nrows) break;
                for (uint n = 0u; n < R; n++) {
                    if (n < m) Y.y[pc.p[6] + n * pc.p[7] + pc.p[8] + row] = floatBitsToUint(acc[g * R + n]);
                }
            }
        }
    }
}
"#;

/// Operands of the logit kernels: one matrix in one buffer, hidden rows,
/// logits.
#[derive(Debug)]
pub struct HeadLogitsRig {
    /// Format.
    pub format: WeightFormat,
    /// Vocabulary (matrix rows).
    pub vocab: u32,
    /// Width.
    pub dim: u32,
    /// Control buffer.
    pub ctl: BufferId,
    /// Matrix.
    pub w: BufferId,
    /// Hidden rows (8).
    pub x: BufferId,
    /// Logits (8 rows of `vocab`).
    pub y: BufferId,
    own: Vec<BufferId>,
}

impl HeadLogitsRig {
    /// Uploads a matrix of `vocab` rows: `block` repeated (the logits
    /// repeat too, which changes neither the work nor the check).
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        block: &PackedMatrix,
        vocab: u32,
        seed: u64,
    ) -> Result<HeadLogitsRig> {
        if block.rows == 0 || !vocab.is_multiple_of(block.rows) {
            return Err(Error::Range(
                "head rig: vocabulary a multiple of the block".into(),
            ));
        }
        let rw = u64::from(block.format.row_words(block.cols));
        let mut own = Vec::new();
        let mut mk = |gpu: &mut Gpu, ledger: &mut Ledger, words: u64| -> Result<BufferId> {
            let b = ledger.create(gpu, words.max(4) * 4, true)?;
            own.push(b);
            Ok(b)
        };
        let ctl = mk(gpu, ledger, CTL_WORDS)?;
        let w = mk(gpu, ledger, rw * u64::from(vocab))?;
        let x = mk(gpu, ledger, 8 * u64::from(block.cols))?;
        let y = mk(gpu, ledger, 8 * u64::from(vocab))?;
        let per = block.words.len() as u64;
        for i in 0..u64::from(vocab / block.rows) {
            gpu.write_u32(w, i * per, &block.words)?;
        }
        gpu.write_f32(
            x,
            0,
            &crate::synth::random_vec(8 * block.cols as usize, 1.0, seed),
        )?;
        Ok(HeadLogitsRig {
            format: block.format,
            vocab,
            dim: block.cols,
            ctl,
            w,
            x,
            y,
            own,
        })
    }

    /// Writes the hidden rows.
    pub fn set_hidden(&self, gpu: &mut Gpu, h: &[f32]) -> Result<()> {
        gpu.write_f32(self.x, 0, h)
    }

    /// The dispatch of variant `v` for `rows` live hidden rows (stage
    /// `stage`) over the first `nrows` matrix rows, with its buffer ranges
    /// checked.
    pub fn steps(
        &self,
        gpu: &mut Gpu,
        v: Option<HeadLogitsV>,
        stage: u32,
        rows: u32,
        nrows: u32,
    ) -> Result<(Vec<Step>, usize)> {
        if nrows == 0 || nrows > self.vocab || rows == 0 || rows > stage {
            return Err(Error::Range("head rig: rows out of range".into()));
        }
        let per_unit = HEAD_LS / HEAD_LPR * 16;
        let units = nrows.div_ceil(per_unit);
        gpu.write_u32(self.ctl, 0, &[0, 0, 0, 0, units, rows, 0, 0])?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = nrows;
        pc[2] = 0;
        pc[4] = 0;
        pc[5] = self.dim;
        pc[6] = 0;
        pc[7] = self.vocab;
        pc[8] = 0;
        let grid = match v {
            None => [16, units, 1],
            Some(v) => [
                nrows.div_ceil(HEAD_LS / HEAD_LPR * v.g).min(HEAD_GROUPS),
                1,
                1,
            ],
        };
        let d = Dispatch {
            kernel: 0,
            buffers: [self.ctl, self.w, self.x, self.y, self.y, self.y],
            pc,
            grid,
        };
        let rw = u64::from(self.format.row_words(self.dim));
        let spans = vec![
            Span::read(0, 0, CTL_WORDS),
            Span::read(1, 0, rw * u64::from(nrows)),
            Span::read(2, 0, u64::from(stage * self.dim)),
            Span::write(3, 0, u64::from((rows - 1) * self.vocab + nrows)),
        ];
        let n = check_spans(gpu, &d, &spans, "head logits")?;
        Ok((vec![Step::Dispatch(d)], n))
    }

    /// Runs one pass and returns the logit words of `rows` rows.
    pub fn output(
        &self,
        gpu: &mut Gpu,
        pipe: crate::device::PipelineId,
        v: Option<HeadLogitsV>,
        stage: u32,
        rows: u32,
    ) -> Result<Vec<u32>> {
        let n = (rows * self.vocab) as usize;
        gpu.write_u32(self.y, 0, &vec![0x7FC0_0000; n])?;
        let (steps, _) = self.steps(gpu, v, stage, rows, self.vocab)?;
        crate::variant::rig::submit(gpu, &[pipe], 1, &mut |_| steps.clone())?;
        gpu.read_u32(self.y, 0, n)
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::random_matrix;

    #[test]
    fn presort_bounds_hold_for_packed_integer_heads() {
        for format in [WeightFormat::int_e4m4(6), WeightFormat::int_e4m4(8)] {
            let m = random_matrix(format, 200, 96, 7);
            for bits in [3u8, 4, 5, 6] {
                let p = presort_exact(&m, bits).unwrap();
                let h: Vec<f32> = (0..96)
                    .map(|i| ((i * 29 % 17) as f32 - 8.0) * 0.3)
                    .collect();
                let norm = h.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
                for t in 0..200 {
                    let e = f64::from(head_logit(&m, t, &h));
                    let a = f64::from(head_logit(&p.lowres, t, &h));
                    assert!(
                        (e - a).abs() <= f64::from(p.eps[t]) * norm,
                        "{} bits {bits} token {t}",
                        format.name()
                    );
                }
            }
        }
    }

    #[test]
    fn planted_logits_follow_the_profile() {
        let prof = Profile {
            top: vec![12.0, 11.0, 9.5, 9.0],
            lse: 13.0,
        };
        let spec = PlantSpec {
            format: WeightFormat::int_e4m4(8),
            vocab: 4096,
            dim: 256,
            sigma: 2.0,
            align: 1.0,
            positions: 3,
            seed: 5,
        };
        let pl = plant(&spec, std::slice::from_ref(&prof)).unwrap();
        for p in 0..3 {
            let h = &pl.hidden[p * 256..(p + 1) * 256];
            let lead = pl.leaders[p][0] as usize;
            let l = head_logit(&pl.matrix, lead, h);
            assert!((l - 12.0).abs() < 0.5, "leader logit {l}");
            let best = (0..4096)
                .map(|t| head_logit(&pl.matrix, t, h))
                .fold(f32::MIN, f32::max);
            assert!((best - 12.0).abs() < 0.5, "best {best}");
        }
    }

    #[test]
    fn every_logit_variant_generates() {
        for (name, v) in HeadLogitsV::catalogue() {
            for f in [WeightFormat::int_e4m4(6), WeightFormat::int_e4m4(8)] {
                for r in [1, 2, 4, 8] {
                    let k = logits_kernel(v, f, 262_144, 3072, r).unwrap();
                    assert!(k.glsl.contains("void main"), "{name}");
                }
            }
        }
    }
}
