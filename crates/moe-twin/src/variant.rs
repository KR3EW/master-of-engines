//! Scalar twins of the kernel variants that change the order of summation.
//!
//! The standard kernels have their twins in [`crate::expert`] and
//! [`crate::format`]. The variants here are candidates for a new kernel
//! generation: each fixes a different, but again fully determined, order of
//! operations, and its twin follows that order in `f32`. With the standard
//! parameters (one lane per `w1` row, one slice for `w2`, no fused
//! multiply-add) every function returns the bits of the standard twin; the
//! tests check that.
//!
//! * `up_lanes` (`LPR`): the lanes of a `w1` row interleave over its blocks,
//!   lane `q` takes blocks `q, q + LPR, ...`, and the lane sums are combined
//!   by the tree of the row product (`s = LPR/2, ..., 1`).
//! * `down_slice`: the hidden units are cut into slices of `down_slice`
//!   columns; per slice the columns are summed in ascending order starting
//!   from `+0.0`, and the slice sums are added in ascending slice order
//!   (again from `+0.0`) before the router weight multiplies them.
//! * `fma`: every multiply-add of the dense row product is one fused
//!   operation (`f32::mul_add`), both inside a block and when the scaled
//!   block sum is added.
//! * `up_int8` (not exact, a comparison variant): the inputs of every block
//!   of 32 are rounded to 8-bit integers with the scale `max|x| / 127`, the
//!   codes become their doubled magnitudes with sign (integers -12..12),
//!   the 32 products are summed exactly as integers, and the block adds
//!   `(scale_w / 2 * scale_x) * sum` in `f32`.

use crate::expert::{ExpertWeights, act};
use crate::format::{PackedMatrix, RowPlan};
use crate::numeric::{e2m1, e8m0};

/// Order of operations of an expert-block variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertOrder {
    /// Lanes per `w1` row (power of two; 1 is the standard order).
    pub up_lanes: u32,
    /// Columns of `w2` per slice (divides `hidden`; `hidden` is the standard
    /// order).
    pub down_slice: u32,
    /// Up-projection with 8-bit integer inputs (see the module text).
    pub up_int8: bool,
}

impl ExpertOrder {
    /// The order of the standard kernels for a block with `hidden` units.
    pub fn standard(hidden: u32) -> ExpertOrder {
        ExpertOrder {
            up_lanes: 1,
            down_slice: hidden,
            up_int8: false,
        }
    }
}

/// Up-projection of one row of `w1` against `x` in the order of `up_lanes`.
fn up_row(
    ex: &ExpertWeights,
    value: &[f32],
    scale: &[f32],
    xn: &[f32],
    r: usize,
    lanes: usize,
) -> f32 {
    let l = ex.shape.latent as usize;
    let nblk = l / 32;
    let mut slots = vec![0f32; lanes];
    for (q, slot) in slots.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut b = q;
        while b < nblk {
            let sc = scale[ex.w1_scales[r * nblk + b] as usize];
            let mut t = [0f32; 4];
            for j in 0..8 {
                for (i, ti) in t.iter_mut().enumerate() {
                    let c = b * 32 + j * 4 + i;
                    *ti += value[ex.w1_codes[r * l + c] as usize] * xn[c];
                }
            }
            acc += sc * ((t[0] + t[1]) + (t[2] + t[3]));
            b += lanes;
        }
        *slot = acc;
    }
    let mut s = lanes / 2;
    while s > 0 {
        for li in 0..s {
            slots[li] += slots[li + s];
        }
        s /= 2;
    }
    slots[0]
}

/// `1/127` as the kernels use it.
pub const INV127: f32 = 1.0 / 127.0;

/// Block scales and 8-bit codes of one input row (blocks of 32).
pub fn quantize_int8(xn: &[f32]) -> (Vec<f32>, Vec<i32>) {
    let mut scales = Vec::new();
    let mut q = Vec::with_capacity(xn.len());
    for blk in xn.chunks(32) {
        let mx = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if mx >= 1e-30 { mx * INV127 } else { 1.0 };
        let inv = crate::mathfn::recip(s);
        scales.push(s);
        q.extend(
            blk.iter()
                .map(|v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32),
        );
    }
    (scales, q)
}

/// The doubled magnitude with sign of an E2M1 code (-12..12).
pub fn e2m1_doubled(code: u8) -> i32 {
    let mag = ((0xC864_3210u32 >> ((code & 7) * 4)) & 15) as i32;
    if code & 8 != 0 { -mag } else { mag }
}

fn up_row_int8(ex: &ExpertWeights, scale: &[f32], sx: &[f32], q: &[i32], r: usize) -> f32 {
    let l = ex.shape.latent as usize;
    let mut acc = 0f32;
    for b in 0..l / 32 {
        let sc_half = scale[ex.w1_scales[r * (l / 32) + b] as usize] * 0.5;
        let d: i32 = (0..32)
            .map(|i| e2m1_doubled(ex.w1_codes[r * l + b * 32 + i]) * q[b * 32 + i])
            .sum();
        acc += (sc_half * sx[b]) * d as f32;
    }
    acc
}

/// Intermediate values (after the activation) of one expert for one row.
pub fn expert_hidden(ex: &ExpertWeights, xn: &[f32], order: ExpertOrder) -> Vec<f32> {
    let value: Vec<f32> = (0..16).map(e2m1).collect();
    let scale: Vec<f32> = (0..=255u8).map(e8m0).collect();
    if order.up_int8 {
        let (sx, q) = quantize_int8(xn);
        return (0..ex.shape.hidden as usize)
            .map(|r| act(up_row_int8(ex, &scale, &sx, &q, r)))
            .collect();
    }
    let lanes = order.up_lanes.max(1) as usize;
    (0..ex.shape.hidden as usize)
        .map(|r| act(up_row(ex, &value, &scale, xn, r, lanes)))
        .collect()
}

/// Down-projection of one expert for one row of intermediate values, in the
/// slice order of `order`.
pub fn expert_down(ex: &ExpertWeights, hval: &[f32], order: ExpertOrder) -> Vec<f32> {
    let value: Vec<f32> = (0..16).map(e2m1).collect();
    let scale: Vec<f32> = (0..=255u8).map(e8m0).collect();
    let (l, h) = (ex.shape.latent as usize, ex.shape.hidden as usize);
    let slice = (order.down_slice as usize).clamp(1, h);
    (0..l)
        .map(|o| {
            let mut z = 0f32;
            for s0 in (0..h).step_by(slice) {
                let mut acc = 0f32;
                for c in s0..(s0 + slice).min(h) {
                    // Zero columns are skipped by the kernels; adding the
                    // product of a zero changes no bit (the sum starts at +0).
                    let wv = value[ex.w2_codes[o * h + c] as usize]
                        * scale[ex.w2_scales[o * (h / 32) + c / 32] as usize];
                    acc += hval[c] * wv;
                }
                z += acc;
            }
            z
        })
        .collect()
}

/// The expert block in the order of `order`: `live * latent` outputs.
pub fn block_variant(
    experts: &[ExpertWeights],
    x: &[f32],
    sel: &[u32],
    weights: &[f32],
    live: usize,
    order: ExpertOrder,
) -> Vec<f32> {
    let shape = experts[0].shape;
    let (l, k) = (shape.latent as usize, shape.top_k as usize);
    let mut y = vec![0f32; live * l];
    for n in 0..live {
        let xn = &x[n * l..(n + 1) * l];
        for ki in 0..k {
            let ex = &experts[sel[n * k + ki] as usize];
            let w = weights[n * k + ki];
            let hval = expert_hidden(ex, xn, order);
            let z = expert_down(ex, &hval, order);
            for o in 0..l {
                y[n * l + o] += w * z[o];
            }
        }
    }
    y
}

/// Dense row product with fused multiply-adds (see the module text), for
/// `live` rows of `x`; the lane split is that of `plan`.
pub fn dense_fma(m: &PackedMatrix, plan: RowPlan, x: &[f32], live: usize) -> Vec<f32> {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let nblk = cols / 32;
    let lpr = plan.lanes_per_row() as usize;
    let mut out = vec![0f32; live * rows];
    for n in 0..live {
        let xn = &x[n * cols..(n + 1) * cols];
        for r in 0..rows {
            let mut slots = vec![0f32; lpr];
            for (q, slot) in slots.iter_mut().enumerate() {
                let mut acc = 0f32;
                let mut k = q;
                while k < nblk {
                    let sc = m.scale(r, k);
                    let mut t = [0f32; 4];
                    for j in 0..8 {
                        for (i, ti) in t.iter_mut().enumerate() {
                            let c = k * 32 + j * 4 + i;
                            *ti = m.element(r, c).mul_add(xn[c], *ti);
                        }
                    }
                    acc = sc.mul_add((t[0] + t[1]) + (t[2] + t[3]), acc);
                    k += lpr;
                }
                *slot = acc;
            }
            let mut s = lpr / 2;
            while s > 0 {
                for li in 0..s {
                    slots[li] += slots[li + s];
                }
                s /= 2;
            }
            out[n * rows + r] = slots[0];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert::{ExpertShape, block_reference};
    use crate::format::{ScaleData, WeightFormat, dense_reference};
    use crate::mathfn::same_bits;

    fn experts(shape: ExpertShape, count: usize, seed: u32) -> Vec<ExpertWeights> {
        let (l, h) = (shape.latent as usize, shape.hidden as usize);
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as u8
        };
        (0..count)
            .map(|_| ExpertWeights {
                shape,
                w1_codes: (0..h * l).map(|_| next() & 15).collect(),
                w1_scales: (0..h * l / 32).map(|_| 118 + next() % 6).collect(),
                w2_codes: (0..h * l).map(|_| next() & 15).collect(),
                w2_scales: (0..h * l / 32).map(|_| 118 + next() % 6).collect(),
            })
            .collect()
    }

    #[test]
    fn standard_order_gives_the_bits_of_the_standard_twin() {
        let shape = ExpertShape {
            latent: 64,
            hidden: 96,
            top_k: 3,
        };
        let ex = experts(shape, 5, 11);
        let live = 2;
        let x: Vec<f32> = (0..live * 64)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0)
            .collect();
        let sel = vec![0, 2, 4, 1, 2, 3];
        let w = vec![0.3, 0.2, 0.1, 0.25, 0.15, 0.05];
        let want = block_reference(&ex, &x, &sel, &w, live);
        let got = block_variant(&ex, &x, &sel, &w, live, ExpertOrder::standard(96));
        assert!(got.iter().zip(&want.y).all(|(a, b)| same_bits(*a, *b)));
        // A different order is a different function of the same inputs:
        // close, but in general not the same bits.
        let other = block_variant(
            &ex,
            &x,
            &sel,
            &w,
            live,
            ExpertOrder {
                up_lanes: 2,
                down_slice: 32,
                up_int8: false,
            },
        );
        let close = other
            .iter()
            .zip(&want.y)
            .zip(&want.tol)
            .all(|((a, b), t)| (f64::from(*a) - f64::from(*b)).abs() <= *t);
        assert!(close);
    }

    #[test]
    fn fused_product_matches_the_plain_one_within_rounding() {
        let rows = 8;
        let cols = 128;
        let codes: Vec<u16> = (0..rows * cols)
            .map(|i| ((i * 29) % 255) as u16 & 0x77)
            .collect();
        let scales = ScaleData::E8m0((0..rows * cols / 32).map(|i| 120 + (i % 5) as u8).collect());
        let m = PackedMatrix::pack(WeightFormat::FP8, rows as u32, cols as u32, &codes, &scales)
            .unwrap();
        let x: Vec<f32> = (0..2 * cols)
            .map(|i| ((i * 13 % 37) as f32 - 18.0) / 7.0)
            .collect();
        let plain = dense_reference(&m, RowPlan::WIDE, &x, 2);
        let fused = dense_fma(&m, RowPlan::WIDE, &x, 2);
        for ((a, b), mag) in fused.iter().zip(&plain.values).zip(&plain.magnitude) {
            assert!((f64::from(*a) - f64::from(*b)).abs() <= 1e-5 * mag + 1e-30);
        }
    }

    #[test]
    fn int8_inputs_stay_close_to_the_exact_up_projection() {
        let shape = ExpertShape {
            latent: 256,
            hidden: 64,
            top_k: 1,
        };
        let ex = &experts(shape, 1, 5)[0];
        let x: Vec<f32> = (0..256)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) / 30.0)
            .collect();
        let exact = expert_hidden(ex, &x, ExpertOrder::standard(64));
        let mut o = ExpertOrder::standard(64);
        o.up_int8 = true;
        let q = expert_hidden(ex, &x, o);
        let mag = exact.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = exact
            .iter()
            .zip(&q)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // 8-bit inputs: about 0.4 % per value, far from exact, close enough
        // to rank the variant.
        assert!(worst <= 0.05 * mag, "worst {worst} of {mag}");
        assert!(q != exact);
    }
}
