//! Twin of the sequential GDP kernels of the prefill path: the state step of
//! [`crate::trunk::gdp_state_ref`], split into three parts with the same
//! operations in the same order.
//!
//! 1. [`pack_ref`] (parallel over rows and heads): the norms of keys and
//!    query, the normalised keys and query in a lane-major order, the decay
//!    `gamma`, `sigmoid(beta)` and `silu(gate)`, written in place over the
//!    projections of the row.
//! 2. [`seq_row_ref`] (sequential over the rows, parallel over the rows of
//!    the state matrix): decay, Householder steps and read-out, with no
//!    elementary function left in the loop. Each state row is owned by
//!    `lanes` lanes; lane `l` holds the columns `4c + l·(4/lanes) + m`
//!    (`m < 4/lanes`), so that the four partial sums of the write kernel's
//!    `vec4` accumulator are spread over the lanes without changing their
//!    order. The partial updates of the state are kept between the steps
//!    instead of being recomputed from the decayed state (same additions).
//! 3. [`post_ref`] (parallel over rows and heads): the norm of the read-out.
//!
//! On the CPU (IEEE binary32, no contraction) the three parts give the bits
//! of [`crate::trunk::gdp_state_ref`]; the module tests check it.

use crate::mathfn::{exp, rsqrt, sigmoid, silu, softplus};
use crate::trunk::{GDP_KEY_EPS, GdpParams, GdpShape, gdp_state_local_size, tree_sum};

/// Column of the state row held at flat index `i` of lane `lane`, when
/// `lanes` lanes (1, 2 or 4) own a row.
pub fn lane_column(lanes: usize, lane: usize, i: usize) -> usize {
    let per = 4 / lanes;
    4 * (i / per) + lane * per + i % per
}

/// Position of column `col` of a key or query vector of width `key_dim` in
/// the lane-major order of [`pack_ref`]: lane after lane, each lane's
/// columns in the order of [`lane_column`].
pub fn packed_position(key_dim: usize, lanes: usize, col: usize) -> usize {
    let per = 4 / lanes;
    let c = col / 4;
    let rem = col % 4;
    let lane = rem / per;
    let m = rem % per;
    lane * (key_dim / lanes) + c * per + m
}

/// Word offsets of the parts of a projection row (the write kernel's layout
/// `q | k | v | gate | decay | beta`).
struct Offsets {
    k: usize,
    v: usize,
    gate: usize,
    decay: usize,
    beta: usize,
}

fn offsets(shape: &GdpShape) -> Offsets {
    let (heads, dk, dv, nj) = (
        shape.heads as usize,
        shape.key_dim as usize,
        shape.value_dim as usize,
        shape.steps as usize,
    );
    let c = shape.channels() as usize;
    Offsets {
        k: heads * dk,
        v: heads * dk * (1 + nj),
        gate: c,
        decay: c + heads * dv,
        beta: c + heads * dv + heads,
    }
}

/// Rewrites one projection row (after the convolution) in place for
/// [`seq_row_ref`]: normalised keys and query in lane-major order, `gamma`
/// over the decay input, `sigmoid` over the betas, `silu` over the gate.
pub fn pack_ref(shape: &GdpShape, lanes: usize, p: &GdpParams, proj: &mut [f32]) {
    let (heads, dk, dv, nj) = (
        shape.heads as usize,
        shape.key_dim as usize,
        shape.value_dim as usize,
        shape.steps as usize,
    );
    let ls = gdp_state_local_size(shape.value_dim) as usize;
    let o = offsets(shape);
    let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();
    let sum_sq = |v: &[f32]| -> f32 {
        let mut part = vec![0f32; ls];
        for (lane, slot) in part.iter_mut().enumerate() {
            let mut a = 0f32;
            let mut i = lane;
            while i < dk {
                a += v[i] * v[i];
                i += ls;
            }
            *slot = a;
        }
        tree_sum(&mut part)
    };
    for h in 0..heads {
        for j in 0..=nj {
            let base = if j < nj {
                o.k + (h * nj + j) * dk
            } else {
                h * dk
            };
            let raw: Vec<f32> = proj[base..base + dk].to_vec();
            let n = if j < nj {
                rsqrt(sum_sq(&raw) + GDP_KEY_EPS)
            } else {
                rsqrt(sum_sq(&raw) + GDP_KEY_EPS) * inv_sqrt_dk
            };
            for (col, v) in raw.iter().enumerate() {
                proj[base + packed_position(dk, lanes, col)] = v * n;
            }
        }
        let da = proj[o.decay + h] + p.dt_bias[h];
        proj[o.decay + h] = exp(p.neg_exp_a[h] * softplus(da));
        for j in 0..nj {
            proj[o.beta + h * nj + j] = sigmoid(proj[o.beta + h * nj + j]);
        }
        for r in 0..dv {
            proj[o.gate + h * dv + r] = silu(proj[o.gate + h * dv + r]);
        }
    }
}

/// One row of the sequential kernel over a packed row: updates `z` (`[H,
/// Dv, Dk]`) in place and returns the gated read-out before its norm (`H *
/// Dv`).
pub fn seq_row_ref(shape: &GdpShape, lanes: usize, packed: &[f32], z: &mut [f32]) -> Vec<f32> {
    let (heads, dk, dv, nj) = (
        shape.heads as usize,
        shape.key_dim as usize,
        shape.value_dim as usize,
        shape.steps as usize,
    );
    let o = offsets(shape);
    let per = 4 / lanes;
    let w = dk / lanes;
    let mut out = vec![0f32; heads * dv];
    for h in 0..heads {
        let gamma = packed[o.decay + h];
        let vec_at = |j: usize, lane: usize, i: usize| -> f32 {
            let base = if j < nj {
                o.k + (h * nj + j) * dk
            } else {
                h * dk
            };
            packed[base + lane * w + i]
        };
        for r in 0..dv {
            let row = &mut z[(h * dv + r) * dk..(h * dv + r + 1) * dk];
            // Lane l's flat values, in the order of `lane_column`.
            let mut zr: Vec<Vec<f32>> = (0..lanes)
                .map(|l| {
                    (0..w)
                        .map(|i| gamma * row[lane_column(lanes, l, i)])
                        .collect()
                })
                .collect();
            let mut coef = 0f32;
            for sweep in 0..=nj {
                let mut acc = vec![[0f32; 4]; lanes];
                for (l, zl) in zr.iter_mut().enumerate() {
                    for (i, zv) in zl.iter_mut().enumerate() {
                        if sweep > 0 {
                            *zv += coef * vec_at(sweep - 1, l, i);
                        }
                        acc[l][i % per] += *zv * vec_at(sweep, l, i);
                    }
                }
                // The four partial sums of the write kernel, lane by lane.
                let mut a4 = [0f32; 4];
                for (l, a) in acc.iter().enumerate() {
                    a4[l * per..(l + 1) * per].copy_from_slice(&a[..per]);
                }
                let dot = (a4[0] + a4[1]) + (a4[2] + a4[3]);
                if sweep < nj {
                    let beta = packed[o.beta + h * nj + sweep];
                    coef = beta * (packed[o.v + (h * nj + sweep) * dv + r] - dot);
                } else {
                    out[h * dv + r] = dot * packed[o.gate + h * dv + r];
                }
            }
            for (l, zl) in zr.iter().enumerate() {
                for (i, zv) in zl.iter().enumerate() {
                    row[lane_column(lanes, l, i)] = *zv;
                }
            }
        }
    }
    out
}

/// The norm of the read-out of one row (`H * Dv` gated values in, the
/// inputs of the output projection out).
pub fn post_ref(shape: &GdpShape, eps: f32, p: &GdpParams, gated: &[f32]) -> Vec<f32> {
    let (heads, dv) = (shape.heads as usize, shape.value_dim as usize);
    let ls = gdp_state_local_size(shape.value_dim) as usize;
    let inv_dv = 1.0 / dv as f32;
    let mut out = vec![0f32; heads * dv];
    for h in 0..heads {
        let mut part = vec![0f32; ls];
        for r in 0..dv {
            part[r] = gated[h * dv + r] * gated[h * dv + r];
        }
        let scale = rsqrt(tree_sum(&mut part) * inv_dv + eps);
        for r in 0..dv {
            out[h * dv + r] = (gated[h * dv + r] * scale) * p.out_gain[h * dv + r];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trunk::gdp_state_ref;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn params(shape: &GdpShape, seed: &mut u64) -> GdpParams {
        let (h, dv) = (shape.heads as usize, shape.value_dim as usize);
        GdpParams {
            read_factors: vec![],
            norm_gain: vec![],
            taps: vec![],
            neg_exp_a: (0..h).map(|_| -0.2 - 0.5 * rng(seed).abs()).collect(),
            dt_bias: (0..h).map(|_| rng(seed)).collect(),
            out_gain: (0..h * dv).map(|_| 1.0 + 0.3 * rng(seed)).collect(),
            keep: vec![],
            write: vec![],
        }
    }

    #[test]
    fn positions_invert_columns() {
        for lanes in [1usize, 2, 4] {
            for dk in [16usize, 32, 128] {
                let mut seen = vec![false; dk];
                for l in 0..lanes {
                    for i in 0..dk / lanes {
                        let col = lane_column(lanes, l, i);
                        assert_eq!(packed_position(dk, lanes, col), l * (dk / lanes) + i);
                        assert!(!seen[col]);
                        seen[col] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn three_parts_give_the_bits_of_the_state_step() {
        let shapes = [
            GdpShape::NANO,
            GdpShape {
                heads: 2,
                key_dim: 16,
                value_dim: 24,
                steps: 2,
                taps: 3,
            },
        ];
        for shape in shapes {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let p = params(&shape, &mut seed);
            let width = shape.proj_rows() as usize;
            let zlen = shape.z_len() as usize;
            let z0: Vec<f32> = (0..zlen).map(|_| 0.5 * rng(&mut seed)).collect();
            let rows: Vec<Vec<f32>> = (0..5)
                .map(|_| (0..width).map(|_| rng(&mut seed)).collect())
                .collect();
            let mut z_ref = z0.clone();
            let want: Vec<Vec<f32>> = rows
                .iter()
                .map(|r| gdp_state_ref(&shape, 1e-5, &p, r, &mut z_ref))
                .collect();
            for lanes in [1usize, 2, 4] {
                if !(shape.key_dim as usize).is_multiple_of(4 * lanes) {
                    continue;
                }
                let mut z = z0.clone();
                for (n, r) in rows.iter().enumerate() {
                    let mut packed = r.clone();
                    pack_ref(&shape, lanes, &p, &mut packed);
                    let gated = seq_row_ref(&shape, lanes, &packed, &mut z);
                    let got = post_ref(&shape, 1e-5, &p, &gated);
                    for (a, b) in got.iter().zip(&want[n]) {
                        assert_eq!(a.to_bits(), b.to_bits(), "lanes {lanes}, row {n}");
                    }
                }
                for (a, b) in z.iter().zip(&z_ref) {
                    assert_eq!(a.to_bits(), b.to_bits(), "state, lanes {lanes}");
                }
            }
        }
    }
}
