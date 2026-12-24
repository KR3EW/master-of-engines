//! Twins of the image encoder kernels: norm, gate, residual, rotation, packing to FP16 and
//! attention. Same operations in the same order as the kernels, in `f32`.
//!
//! Products of the encoder take FP16 operands. What the rounding of the input loses is put
//! back by extra columns: the row holds `fp16(x)` for every column, then
//! `fp16(x - fp16(x))` for the columns of a list, and the matrix repeats those columns. The
//! product itself stays the ordinary one, a little wider.
//!
//! Attention walks the keys in slabs of [`SLAB`]. The largest score so far is the reference
//! of the weights, so that they never overflow; when it grows, what was summed is scaled down.
//! With FP16 operands every factor of both products is split in two; the product of the two low
//! parts is left out.

use crate::mathfn::{exp, recip, rsqrt, silu, tanh};
use crate::pvariant::fp16;

/// Keys per step of the attention kernel.
pub const SLAB: usize = 64;
/// Lanes of the kernels that sum over a row.
const LANES: usize = 64;

/// `fp16(x)` of every column, then `fp16(x - fp16(x))` of the listed ones.
pub fn widen(x: &[f32], extra: &[u32]) -> Vec<f32> {
    let low = |&c: &u32| {
        let v = x[c as usize];
        fp16(v - fp16(v))
    };
    x.iter()
        .map(|&v| fp16(v))
        .chain(extra.iter().map(low))
        .collect()
}

/// RMSNorm of a row, the sum of squares in the kernel's order: 64 lanes of four columns.
pub fn norm(h: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let d = h.len();
    let mut lanes = [[0f32; 4]; LANES];
    for (i, four) in h.as_chunks::<4>().0.iter().enumerate() {
        for (sum, v) in lanes[i % LANES].iter_mut().zip(four) {
            *sum += v * v;
        }
    }
    let mut total = 0f32;
    for [a, b, c, e] in lanes {
        total += (a + b) + (c + e);
    }
    let scale = rsqrt(total * (1.0 / d as f32) + eps);
    h.iter().zip(gain).map(|(v, g)| (v * scale) * g).collect()
}

/// A row brought to `[2^13, 2^14)` by a power of two (at most `2^14`), and the power to undo it.
pub fn level(row: Vec<f32>) -> (Vec<f32>, f32) {
    let top = row.iter().fold(0f32, |m, v| m.max(v.abs()));
    let e = ((top.to_bits() >> 23) as i32 - 127 - 13).max(-14);
    let down = f32::from_bits(((127 - e) as u32) << 23);
    let up = f32::from_bits(((127 + e) as u32) << 23);
    (row.into_iter().map(|v| v * down).collect(), up)
}

/// [`level`] of `silu(a) * b`.
pub fn gate(a: &[f32], b: &[f32]) -> (Vec<f32>, f32) {
    level(a.iter().zip(b).map(|(a, b)| silu(*a) * b).collect())
}

/// `h + y * scale`.
pub fn add(h: &mut [f32], y: &[f32], scale: f32) {
    for (h, y) in h.iter_mut().zip(y) {
        *h += y * scale;
    }
}

/// GELU with the tanh approximation.
pub fn gelu(x: f32) -> f32 {
    let x3 = (x * x) * x;
    let inner = GELU_A * (x + GELU_B * x3);
    (0.5 * x) * (1.0 + tanh(inner))
}
/// `sqrt(2 / pi)`.
pub const GELU_A: f32 = 0.797_884_6;
/// The cubic term of the approximation.
pub const GELU_B: f32 = 0.044_715;

/// Turns the neighbouring pairs of a head by `cos, sin` pairs.
pub fn turn(row: &mut [f32], turns: &[[f32; 2]]) {
    for (pair, [cos, sin]) in row.as_chunks_mut::<2>().0.iter_mut().zip(turns) {
        let [a, b] = *pair;
        *pair = [a * cos - b * sin, a * sin + b * cos];
    }
}

/// A product in the order of the plain kernel: four sums over every fourth column.
pub fn dot4(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for i in 0..4 {
            s[i] += a[i] * b[i];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// `fp16(x)` and `fp16(x - fp16(x))`.
pub fn split(x: f32) -> (f32, f32) {
    let high = fp16(x);
    (high, fp16(x - high))
}

/// Attention of one query over all keys of its head, in the order of the plain kernel.
///
/// `keys` has the width of `q`. `values` holds rows of `d` values; `lows`, if not empty, what
/// rounding lost of the first ones of each row, and the weights are then split as well for
/// these. Everything else is summed with the weights rounded once (`rounded`) or as they are.
pub fn attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    lows: &[f32],
    d: usize,
    rounded: bool,
) -> Vec<f32> {
    let kw = q.len();
    let n = keys.len() / kw;
    let inv = rsqrt(d as f32);
    let mut out = vec![0f32; d];
    let split_to = lows.len() / n;
    let mut total = 0f32;
    let mut total_high = 0f32;
    let mut top = LOWEST;
    for first in (0..n).step_by(SLAB) {
        let count = SLAB.min(n - first);
        let mut s = [LOWEST; SLAB];
        for (k, s) in s[..count].iter_mut().enumerate() {
            *s = dot4(q, &keys[(first + k) * kw..][..kw]);
        }
        let new = s.iter().fold(top, |m, v| m.max(*v));
        let shrink = exp((top - new) * inv);
        top = new;
        let a = s.map(|s| exp((s - top) * inv));
        let (high, low): (Vec<f32>, Vec<f32>) = a
            .iter()
            .map(|&a| match (rounded, lows.is_empty()) {
                (false, _) => (a, 0.0),
                (true, true) => (fp16(a), 0.0),
                (true, false) => split(a),
            })
            .unzip();
        let sum = |w: &dyn Fn(usize) -> f32| {
            let quarter = |i: usize| {
                let of = i * SLAB / 4..(i + 1) * SLAB / 4;
                of.fold(0f32, |s, k| s + w(k))
            };
            (quarter(0) + quarter(1)) + (quarter(2) + quarter(3))
        };
        total = total * shrink + sum(&|k| high[k] + low[k]);
        total_high = total_high * shrink + sum(&|k| high[k]);
        for (i, o) in out.iter_mut().enumerate() {
            let at = |k: usize| (first + k) * d + i;
            let mut p = 0f32;
            for (k, a) in high[..count].iter().enumerate() {
                p += a * values[at(k)];
            }
            if i < split_to {
                for (k, a) in low[..count].iter().enumerate() {
                    p += a * values[at(k)];
                }
                for (k, a) in high[..count].iter().enumerate() {
                    p += a * lows[(first + k) * split_to + i];
                }
            }
            *o = *o * shrink + p;
        }
    }
    let shares = [recip(total), recip(total_high)];
    let share = |i: usize| shares[usize::from(i >= split_to)];
    out.iter().enumerate().map(|(i, o)| o * share(i)).collect()
}

/// Below every score; its weight is zero.
pub const LOWEST: f32 = -1.0e30;

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Attention by definition, in `f64`.
    fn plain(q: &[f32], keys: &[f32], vals: &[f32], d: usize) -> Vec<f64> {
        let w = q.len();
        let s: Vec<f64> = keys
            .chunks_exact(w)
            .map(|k| {
                let dot: f64 = q
                    .iter()
                    .zip(k)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                dot / (d as f64).sqrt()
            })
            .collect();
        let top = s.iter().copied().fold(f64::MIN, f64::max);
        let a: Vec<f64> = s.iter().map(|s| (s - top).exp()).collect();
        let sum: f64 = a.iter().sum();
        (0..d)
            .map(|i| {
                let rows = vals.chunks_exact(d).zip(&a);
                rows.map(|(v, a)| f64::from(v[i]) * a).sum::<f64>() / sum
            })
            .collect()
    }

    #[test]
    fn walking_in_slabs_is_attention() {
        let d = 128;
        for n in [1, 63, 64, 65, 300] {
            let q: Vec<f32> = values(d, 1).iter().map(|v| v * 6.0).collect();
            let (keys, vals) = (values(n * d, 2), values(n * d, 3));
            let got = attend(&q, &keys, &vals, &[], d, false);
            for (a, b) in got.iter().zip(plain(&q, &keys, &vals, d)) {
                assert!((f64::from(*a) - b).abs() < 2e-6, "{n}: {a} {b}");
            }
        }
    }

    /// The reference grows with every slab: old sums must fade out, never overflow.
    #[test]
    fn a_rising_peak_is_followed() {
        let d = 4;
        let q = vec![100.0, 0.0, 0.0, 0.0];
        let keys: Vec<f32> = (0..256).flat_map(|k| [k as f32, 0.0, 0.0, 0.0]).collect();
        let vals: Vec<f32> = (0..256).flat_map(|k| [k as f32; 4]).collect();
        let got = attend(&q, &keys, &vals, &[], d, false);
        assert!(got.iter().all(|v| (v - 255.0).abs() < 1e-3), "{got:?}");
        assert_eq!(got.len(), d);
    }

    /// Queries, keys, weights and values in two parts come close to `f32`; rounded ones do not.
    #[test]
    fn split_operands_lose_almost_nothing() {
        let (n, d) = (200, 128);
        let q: Vec<f32> = values(d, 5).iter().map(|v| v * 3.0).collect();
        let (keys, vals) = (values(n * d, 6), values(n * d, 7));
        let want = plain(&q, &keys, &vals, d);
        let worst = |got: Vec<f32>| {
            let pairs = got.iter().zip(&want);
            pairs
                .map(|(a, b)| (f64::from(*a) - b).abs())
                .fold(0.0, f64::max)
        };
        let parts = |v: &[f32]| -> (Vec<f32>, Vec<f32>) { v.iter().map(|v| split(*v)).unzip() };
        let ((qh, ql), (kh, kl), (vh, vl)) = (parts(&q), parts(&keys), parts(&vals));
        let wide_q = [&qh[..], &ql, &qh].concat();
        let rows = kh.chunks_exact(d).zip(kl.chunks_exact(d));
        let wide_k: Vec<f32> = rows.flat_map(|(h, l)| [h, h, l].concat()).collect();
        let exact = worst(attend(&q, &keys, &vals, &[], d, false));
        let split = worst(attend(&wide_q, &wide_k, &vh, &vl, d, true));
        let rounded = worst(attend(&qh, &kh, &vh, &[], d, true));
        assert!(split < 4.0 * exact + 1e-6, "{split:e} {exact:e}");
        assert!(rounded > 10.0 * split, "{rounded:e} {split:e}");
    }

    #[test]
    fn extra_columns_put_the_rounding_back() {
        let x: Vec<f32> = values(64, 8).iter().map(|v| v * 30.0).collect();
        let all: Vec<u32> = (0..64).collect();
        let wide = widen(&x, &all);
        for (i, v) in x.iter().enumerate() {
            assert!((wide[i] + wide[64 + i] - v).abs() <= v.abs() * 2f32.powi(-21));
        }
        assert_eq!(widen(&x, &[]).len(), 64);
    }

    #[test]
    fn the_gate_stays_in_the_range_of_fp16() {
        for size in [1e-6f32, 1.0, 300.0, 5e4] {
            let a: Vec<f32> = values(64, 9).iter().map(|v| v * size).collect();
            let b = values(64, 10);
            let (row, up) = gate(&a, &b);
            let top = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(top < 16384.0, "{size}: {top}");
            for ((r, a), b) in row.iter().zip(&a).zip(&b) {
                assert_eq!(r * up, silu(*a) * b);
            }
        }
    }

    #[test]
    fn gelu_is_the_approximation() {
        for i in -80..=80 {
            let x = f64::from(i) / 10.0;
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
            let want = 0.5 * x * (1.0 + inner.tanh());
            assert!((f64::from(gelu(x as f32)) - want).abs() < 1e-6, "{x}");
        }
    }
}
