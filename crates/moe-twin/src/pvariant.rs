//! Twins of the prefill kernel variants: the expert products of the many-row
//! kernels, the matrix instruction of the FP16 family under a family of
//! candidate rounding models, and the FP16 products built on it (activations
//! rounded once, or split into two FP16 parts).
//!
//! The F32 variants that keep the order of the write kernels need no new
//! twin: [`crate::format::dense_reference`] (dense) and the functions here
//! for the grouped experts give their bits. The F32 variants with fused
//! multiply-add use [`crate::variant::dense_fma`] (the same order as the FMA
//! generation of the write kernels) and [`expert_up_fma`].
//!
//! # The matrix instruction
//!
//! A 16 x 16 x 16 step adds 16 products of FP16 values to an FP32
//! accumulator. How a device rounds inside the step is not specified; this
//! module describes candidates by [`WmmaModel`]: the 16 products are taken in
//! groups of `group` consecutive ones; each group is added to the
//! accumulator in one operation that is either exact (then rounded once) or
//! aligns every term to the largest exponent and drops the bits below
//! `align_bits` (as some matrix units do), and rounds the result to nearest
//! or toward zero. A device run evaluates every model on the same data and
//! reports which one gives its bits.

use crate::format::PackedMatrix;
use crate::numeric::{e2m1, e8m0};

/// How the result of a group is rounded to `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepRound {
    /// To nearest, ties to even.
    Nearest,
    /// Toward zero.
    TowardZero,
}

/// A candidate model of the FP16 x FP16 + FP32 matrix step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WmmaModel {
    /// Products per fused group (1, 2, 4, 8 or 16).
    pub group: usize,
    /// `None`: the group sum is exact before its single rounding. `Some(w)`:
    /// every term is aligned to the largest exponent of the group (the
    /// accumulator included) and truncated to `w` bits below it.
    pub align_bits: Option<u32>,
    /// Rounding of the group result.
    pub round: StepRound,
    /// The products of a group are summed (and rounded) first and then
    /// added to the accumulator with a second rounding.
    pub two_step: bool,
    /// Subnormal FP16 inputs count as zero (as measured for the BF16 form
    /// of the instruction on this chip family).
    pub daz: bool,
}

impl WmmaModel {
    /// One product at a time, each added with a rounding to nearest
    /// (sequential `f32`).
    pub const SEQUENTIAL: WmmaModel = WmmaModel {
        group: 1,
        align_bits: None,
        round: StepRound::Nearest,
        two_step: false,
        daz: false,
    };

    /// Short name.
    pub fn name(&self) -> String {
        format!(
            "g{}-{}-{}{}{}",
            self.group,
            self.align_bits
                .map_or("exact".to_string(), |w| format!("align{w}")),
            match self.round {
                StepRound::Nearest => "rne",
                StepRound::TowardZero => "rtz",
            },
            if self.two_step { "-2step" } else { "" },
            if self.daz { "-daz" } else { "" }
        )
    }

    /// Every model the device probe evaluates.
    pub fn candidates() -> Vec<WmmaModel> {
        let mut out = Vec::new();
        for group in [1usize, 2, 4, 8, 16] {
            for align_bits in [None, Some(24), Some(25), Some(26), Some(27), Some(28)] {
                for round in [StepRound::Nearest, StepRound::TowardZero] {
                    for two_step in [false, true] {
                        if group == 1 && two_step {
                            continue;
                        }
                        for daz in [false, true] {
                            out.push(WmmaModel {
                                group,
                                align_bits,
                                round,
                                two_step,
                                daz,
                            });
                        }
                    }
                }
            }
        }
        out
    }
}

/// `f64` value rounded to `f32` in the given mode.
pub fn round_f32(v: f64, round: StepRound) -> f32 {
    let n = v as f32;
    match round {
        StepRound::Nearest => n,
        StepRound::TowardZero => {
            if n.is_infinite() {
                return f32::MAX.copysign(n);
            }
            if f64::from(n).abs() > v.abs() {
                // One step toward zero.
                let b = n.to_bits();
                if n == 0.0 { n } else { f32::from_bits(b - 1) }
            } else {
                n
            }
        }
    }
}

/// Truncates `v` toward zero to a multiple of `2^e`.
fn truncate_to(v: f64, e: i32) -> f64 {
    let q = 2f64.powi(e);
    (v / q).trunc() * q
}

/// Exponent of the leading bit of `v` (`v != 0`).
fn exponent(v: f64) -> i32 {
    ((v.abs().to_bits() >> 52) as i32 & 0x7ff) - 1023
}

/// Sum of the terms of a group under the alignment rule, before rounding.
/// Products of two FP16 values and an `f32` accumulator: the plain `f64`
/// sum is exact for the data the models are tested on (exponent spread
/// below 53 bits), the aligned sum is exact by construction.
fn group_sum(terms: &[f64], align_bits: Option<u32>) -> f64 {
    match align_bits {
        None => terms.iter().sum(),
        Some(w) => {
            let Some(emax) = terms
                .iter()
                .filter(|t| **t != 0.0)
                .map(|t| exponent(*t))
                .max()
            else {
                return 0.0;
            };
            let lsb = emax - w as i32 + 1;
            terms.iter().map(|t| truncate_to(*t, lsb)).sum()
        }
    }
}

/// Whether an `f32` holding an FP16 value is an FP16 subnormal.
fn fp16_subnormal(v: f32) -> bool {
    v != 0.0 && v.abs() < 2f32.powi(-14)
}

/// One step of up to 16 products: `acc + sum_k a[k] * b[k]` under `model`.
/// `a` and `b` hold FP16 values (as `f32`).
pub fn wmma_step(model: WmmaModel, a: &[f32], b: &[f32], acc: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let g = model.group.clamp(1, 16);
    let mut acc = acc;
    let mut k = 0;
    let mut terms = [0f64; 17];
    while k < a.len() {
        let end = (k + g).min(a.len());
        let mut n = 0;
        // Products of two FP16 values are exact in f64.
        for i in k..end {
            let (x, y) = if model.daz && (fp16_subnormal(a[i]) || fp16_subnormal(b[i])) {
                (0.0, 0.0)
            } else {
                (f64::from(a[i]), f64::from(b[i]))
            };
            terms[1 + n] = x * y;
            n += 1;
        }
        acc = if model.two_step {
            let s = round_f32(group_sum(&terms[1..=n], model.align_bits), model.round);
            round_f32(
                group_sum(&[f64::from(acc), f64::from(s)], model.align_bits),
                model.round,
            )
        } else {
            terms[0] = f64::from(acc);
            round_f32(group_sum(&terms[..=n], model.align_bits), model.round)
        };
        k = end;
    }
    acc
}

/// IEEE binary16 rounding (nearest, ties to even) of an `f32`, as `f32`;
/// subnormal results are kept, overflow gives infinity.
pub fn fp16(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    let e = (a.to_bits() >> 23) as i32 - 127;
    let q = 2f64.powi(e.max(-14) - 10);
    let r = (f64::from(a) / q).round_ties_even();
    ((r * q) as f32).copysign(x)
}

/// Scale of the low part of a split activation (keeps it a normal FP16
/// number for every activation of normal size; at most `2^e` for an
/// activation of exponent `e`, so no overflow below 65504).
pub const SPLIT_SCALE: f32 = 2048.0;

/// How the activations enter the FP16 products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActSplit {
    /// Rounded once to FP16.
    Single,
    /// Split into `hi = fp16(x)` and `lo = fp16((x - hi) * SPLIT_SCALE)`;
    /// both run through the matrix instruction into two accumulators (same
    /// steps, same order); the result is `acc_hi + acc_lo * (1 / SPLIT_SCALE)`
    /// (one `f32` multiplication, exact, and one addition).
    Split,
}

impl ActSplit {
    /// The FP16 parts of an activation.
    pub fn parts(self, x: f32) -> (f32, f32) {
        let hi = fp16(x);
        match self {
            ActSplit::Single => (hi, 0.0),
            ActSplit::Split => (hi, fp16((x - hi) * SPLIT_SCALE)),
        }
    }

    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            ActSplit::Single => "single",
            ActSplit::Split => "split",
        }
    }
}

/// One output of an FP16 product: `w` (FP16 values) times `x` (`f32`) over
/// steps of 16 ascending, under `model` and `split`.
pub fn coop_dot(model: WmmaModel, split: ActSplit, w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    let mut acc_lo = 0f32;
    let mut hi = [0f32; 16];
    let mut lo = [0f32; 16];
    for k0 in (0..w.len()).step_by(16) {
        let n = (w.len() - k0).min(16);
        for i in 0..n {
            let (h, l) = split.parts(x[k0 + i]);
            hi[i] = h;
            lo[i] = l;
        }
        acc = wmma_step(model, &w[k0..k0 + n], &hi[..n], acc);
        if split == ActSplit::Split {
            acc_lo = wmma_step(model, &w[k0..k0 + n], &lo[..n], acc_lo);
        }
    }
    match split {
        ActSplit::Single => acc,
        ActSplit::Split => acc + acc_lo * (1.0 / SPLIT_SCALE),
    }
}

/// The weights of a packed matrix as FP16 values (element times block
/// scale, rounded once), row-major.
pub fn fp16_weights(m: &PackedMatrix) -> Vec<f32> {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    (0..rows * cols)
        .map(|i| fp16(m.element(i / cols, i % cols) * m.scale(i / cols, (i % cols) / 32)))
        .collect()
}

/// Twin of the FP16 dense product for activation rows `tokens` (row-major,
/// `cols` each): `out[t * rows + r]`.
pub fn coop_dense(
    model: WmmaModel,
    split: ActSplit,
    m: &PackedMatrix,
    w16: &[f32],
    x: &[f32],
    tokens: &[usize],
) -> Vec<f32> {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let mut out = vec![0f32; tokens.len() * rows];
    for (t, n) in tokens.iter().enumerate() {
        let xr = &x[n * cols..(n + 1) * cols];
        for r in 0..rows {
            out[t * rows + r] = coop_dot(model, split, &w16[r * cols..(r + 1) * cols], xr);
        }
    }
    out
}

/// The `w1` rows of an expert (hidden x latent, MXFP4 times E8M0) as `f32`
/// values: element `r * latent + c`.
pub fn expert_w1(e: &crate::expert::ExpertWeights) -> Vec<f32> {
    let (l, h) = (e.shape.latent as usize, e.shape.hidden as usize);
    (0..h * l)
        .map(|i| {
            let (r, c) = (i / l, i % l);
            e2m1(e.w1_codes[i]) * e8m0(e.w1_scales[r * (l / 32) + c / 32])
        })
        .collect()
}

/// The `w2` rows of an expert (latent x hidden) as `f32` values: element
/// `o * hidden + c`.
pub fn expert_w2(e: &crate::expert::ExpertWeights) -> Vec<f32> {
    let (l, h) = (e.shape.latent as usize, e.shape.hidden as usize);
    (0..l * h)
        .map(|i| {
            let (o, c) = (i / h, i % h);
            e2m1(e.w2_codes[i]) * e8m0(e.w2_scales[o * (h / 32) + c / 32])
        })
        .collect()
}

/// Twin of the grouped expert up-projection of the F32 kernels (one lane
/// per row on the write path: blocks of 32 ascending, inside a block four
/// interleaved partial sums, then the activation): inner value `r` of an
/// activation row `x` (`latent` values).
pub fn expert_up(e: &crate::expert::ExpertWeights, x: &[f32], r: usize) -> f32 {
    let l = e.shape.latent as usize;
    let mut acc = 0f32;
    for k in 0..l / 32 {
        let sc = e8m0(e.w1_scales[r * (l / 32) + k]);
        let mut t = [0f32; 4];
        for j in 0..8 {
            for (i, ti) in t.iter_mut().enumerate() {
                let c = k * 32 + j * 4 + i;
                *ti += e2m1(e.w1_codes[r * l + c]) * x[c];
            }
        }
        acc += sc * ((t[0] + t[1]) + (t[2] + t[3]));
    }
    crate::expert::act(acc)
}

/// [`expert_up`] with fused multiply-add (the FMA class of the variants).
pub fn expert_up_fma(e: &crate::expert::ExpertWeights, x: &[f32], r: usize) -> f32 {
    let l = e.shape.latent as usize;
    let mut acc = 0f32;
    for k in 0..l / 32 {
        let sc = e8m0(e.w1_scales[r * (l / 32) + k]);
        let mut t = [0f32; 4];
        for j in 0..8 {
            for (i, ti) in t.iter_mut().enumerate() {
                let c = k * 32 + j * 4 + i;
                *ti = e2m1(e.w1_codes[r * l + c]).mul_add(x[c], *ti);
            }
        }
        acc = sc.mul_add((t[0] + t[1]) + (t[2] + t[3]), acc);
    }
    crate::expert::act(acc)
}

/// Twin of the grouped expert down-projection of the F32 kernels: output
/// `o` of inner values `h` (`hidden` values), every column in ascending
/// order, `h_c * (code * scale)`.
pub fn expert_down(w2: &[f32], hidden: usize, h: &[f32], o: usize) -> f32 {
    let row = &w2[o * hidden..(o + 1) * hidden];
    let mut acc = 0f32;
    for (c, w) in row.iter().enumerate() {
        acc += h[c] * *w;
    }
    acc
}

/// [`expert_down`] with fused multiply-add.
pub fn expert_down_fma(w2: &[f32], hidden: usize, h: &[f32], o: usize) -> f32 {
    let row = &w2[o * hidden..(o + 1) * hidden];
    let mut acc = 0f32;
    for (c, w) in row.iter().enumerate() {
        acc = h[c].mul_add(*w, acc);
    }
    acc
}

/// Share of `got` bit-equal to `want` (the sign of a zero aside).
pub fn bit_share(got: &[f32], want: &[f32]) -> f64 {
    if got.is_empty() {
        return 1.0;
    }
    let same = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    same as f64 / got.len() as f64
}

/// Largest deviation of `got` from `want`, relative to the RMS of `want`.
pub fn max_rel_to_rms(got: &[f32], want: &[f32]) -> f64 {
    let n = want.len().max(1) as f64;
    let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n).sqrt();
    got.iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_modes() {
        let v = 1.0 + 2f64.powi(-30);
        assert_eq!(round_f32(v, StepRound::Nearest), 1.0);
        assert_eq!(round_f32(v, StepRound::TowardZero), 1.0);
        let v = 1.0 + 3.0 * 2f64.powi(-25);
        assert_eq!(round_f32(v, StepRound::Nearest), 1.0 + 2f32.powi(-23));
        assert_eq!(round_f32(v, StepRound::TowardZero), 1.0);
        assert_eq!(round_f32(-v, StepRound::TowardZero), -1.0);
    }

    #[test]
    fn sequential_model_is_plain_f32() {
        let a: Vec<f32> = (0..16).map(|i| fp16(0.37 * i as f32 - 2.1)).collect();
        let b: Vec<f32> = (0..16).map(|i| fp16(1.13 - 0.29 * i as f32)).collect();
        let mut want = 0.5f32;
        for i in 0..16 {
            want += a[i] * b[i];
        }
        assert_eq!(wmma_step(WmmaModel::SEQUENTIAL, &a, &b, 0.5), want);
    }

    #[test]
    fn exact_group_rounds_once() {
        // 1 + 2^-30 - 1 is lost by sequential rounding, kept by one rounding.
        let a = [1.0f32, 2f32.powi(-15), -1.0];
        let b = [1.0f32, 2f32.powi(-15), 1.0];
        let seq = wmma_step(WmmaModel::SEQUENTIAL, &a, &b, 0.0);
        let exact = wmma_step(
            WmmaModel {
                group: 16,
                align_bits: None,
                round: StepRound::Nearest,
                two_step: false,
                daz: false,
            },
            &a,
            &b,
            0.0,
        );
        assert_eq!(seq, 0.0);
        assert_eq!(exact, 2f32.powi(-30));
    }

    #[test]
    fn candidates_have_unique_names() {
        let c = WmmaModel::candidates();
        let mut names: Vec<String> = c.iter().map(|m| m.name()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), c.len());
        assert!(c.len() > 160);
    }

    #[test]
    fn split_activation_is_close_to_f32() {
        let w: Vec<f32> = (0..64)
            .map(|i| fp16(((i * 37) % 17) as f32 * 0.11 - 0.9))
            .collect();
        let x: Vec<f32> = (0..64)
            .map(|i| ((i * 53) % 29) as f32 * 0.0731 - 1.01)
            .collect();
        let exact: f64 = w
            .iter()
            .zip(&x)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let mag: f64 = w
            .iter()
            .zip(&x)
            .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
            .sum();
        let m = WmmaModel {
            group: 16,
            align_bits: None,
            round: StepRound::Nearest,
            two_step: false,
            daz: false,
        };
        let single = f64::from(coop_dot(m, ActSplit::Single, &w, &x));
        let split = f64::from(coop_dot(m, ActSplit::Split, &w, &x));
        assert!((split - exact).abs() <= mag * 1e-6, "{split} {exact}");
        assert!((split - exact).abs() < (single - exact).abs() || single == split);
    }

    #[test]
    fn fp16_rounding() {
        assert_eq!(fp16(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(fp16(65504.0), 65504.0);
        assert!(fp16(70000.0).is_infinite());
        assert_eq!(fp16(2f32.powi(-24)), 2f32.powi(-24));
    }
}
