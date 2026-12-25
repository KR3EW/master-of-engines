//! The rotation of the screen from the output matrix and final states of the model.
//!
//! With `C` the covariance of the matrix rows and `S` the second moment of the states, the
//! rotation `A` makes the rows white and `B`, its inverse transposed, makes the states
//! uncorrelated with falling variance: `C = L L^T`, `L^T S L = U D U^T`, `A = U^T L^-1`,
//! `B = U^T L^T`. A bad rotation costs speed, never a token: the bound is formed from the stored
//! `A` and `B` whatever they are.
use super::*;
use std::sync::{Mutex, PoisonError};

/// Share of an isotropic part in the second moment of the states: directions the texts did not
/// reach must not count as empty.
const SHRINK: f64 = 0.08;
/// Every `STRIDE`-th row of the matrix enters its covariance.
const STRIDE: usize = 4;
/// Fewer states than this do not describe the model.
pub const MIN_STATES: usize = 256;

/// Runs `f(unit number, unit)` over the units of `out`; free cores take the next one.
fn each<T: Send>(out: &mut [T], unit: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let threads = crate::spare::cores();
    let work = Mutex::new(out.chunks_mut(unit).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    crate::spare::turn();
                    let next = work.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((i, part)) = next else { break };
                    f(i, part);
                }
            });
        }
    });
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a8, ar), (b8, br)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut s = [0f64; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f64>() + ar.iter().zip(br).map(|(x, y)| x * y).sum::<f64>()
}

fn transposed<T: Copy + Default + Send + Sync>(a: &[T], cols: usize) -> Vec<T> {
    let rows = a.len() / cols;
    let mut t = vec![T::default(); a.len()];
    each(&mut t, rows, |c, out| {
        for (r, o) in out.iter_mut().enumerate() {
            *o = a[r * cols + c];
        }
    });
    t
}

/// Sum of the outer products of `m` rows of width `n`, and the sum of the rows.
fn gram(n: usize, m: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> (Vec<f64>, Vec<f64>) {
    let (mut g, mut sum) = (vec![0f64; n * n], vec![0f64; n]);
    for first in (0..m).step_by(4096) {
        let k = (m - first).min(4096);
        // Zero rows fill up to whole groups of eight.
        let mut part = vec![0f32; k.next_multiple_of(8) * n];
        each(&mut part[..k * n], n, |i, out| row(first + i, out));
        let columns = transposed(&part, n);
        let len = columns.len() / n;
        each(&mut g, n, |i, out| {
            let own = &columns[i * len..][..len];
            for (j, o) in out.iter_mut().enumerate().skip(i) {
                *o += dot64(own, &columns[j * len..][..len]);
            }
        });
        for (s, c) in sum.iter_mut().zip(columns.chunks(len)) {
            *s += c.iter().map(|v| f64::from(*v)).sum::<f64>();
        }
    }
    for i in 0..n {
        for j in 0..i {
            g[i * n + j] = g[j * n + i];
        }
    }
    (g, sum)
}

/// Lower triangular `L` with `a = L L^T`; zeros above the diagonal.
fn cholesky(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for j in 0..n {
        let (head, tail) = a.split_at_mut((j + 1) * n);
        let own = &mut head[j * n..];
        let d = own[j] - dot(&own[..j], &own[..j]);
        if !(d.is_finite() && d > 0.0) {
            return None;
        }
        let d = d.sqrt();
        own[j] = d;
        own[j + 1..].fill(0.0);
        let own = &*own;
        let step = |r: &mut [f64]| r[j] = (r[j] - dot(&r[..j], &own[..j])) / d;
        if n - j > 256 && j > 256 {
            each(tail, 64 * n, |_, part| part.chunks_mut(n).for_each(step));
        } else {
            tail.chunks_mut(n).for_each(step);
        }
    }
    Some(a)
}

/// Eigenvalues (falling) and eigenvectors (rows) of a symmetric matrix: Householder reflections
/// to tridiagonal form, then the QL method with implicit shifts.
fn eigen(mut a: Vec<f64>, n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    const LANES: usize = 8;
    let (mut d, mut e) = (vec![0f64; n], vec![0f64; n]);
    // Reflection `k` is `I - beta v v^T` with `v` on the indices above `k`.
    let mut reflect: Vec<(f64, Vec<f64>)> = Vec::new();
    for k in 0..n.saturating_sub(2) {
        let mut v = a[k * n + k + 1..(k + 1) * n].to_vec();
        let norm = dot(&v, &v).sqrt();
        d[k] = a[k * n + k];
        if norm == 0.0 {
            reflect.push((0.0, Vec::new()));
            continue;
        }
        let alpha = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= alpha;
        e[k] = alpha;
        let beta = 2.0 / dot(&v, &v);
        let rest = &mut a[(k + 1) * n..];
        let mut p = vec![0f64; v.len()];
        {
            let rest = &*rest;
            each(&mut p, 64, |b, out| {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = beta * dot(&rest[(b * 64 + i) * n + k + 1..][..v.len()], &v);
                }
            });
        }
        let half = 0.5 * beta * dot(&p, &v);
        for (p, v) in p.iter_mut().zip(&v) {
            *p -= half * v;
        }
        each(rest, 64 * n, |b, part| {
            for (i, row) in part.chunks_mut(n).enumerate() {
                let (vi, pi) = (v[b * 64 + i], p[b * 64 + i]);
                for ((o, v), p) in row[k + 1..].iter_mut().zip(&v).zip(&p) {
                    *o -= vi * p + pi * v;
                }
            }
        });
        reflect.push((beta, v));
    }
    if n > 1 {
        d[n - 2] = a[(n - 2) * n + n - 2];
        e[n - 2] = a[(n - 2) * n + n - 1];
    }
    d[n - 1] = a[n * n - 1];
    drop(a);
    // The product of the reflections, eight rows side by side, so that a rotation of two columns
    // is one operation on eight lanes.
    let mut z = vec![[0f64; LANES]; n.div_ceil(LANES) * n];
    each(&mut z, n, |b, part| {
        let mut row = vec![0f64; n];
        for lane in 0..LANES.min(n - b * LANES) {
            row.fill(0.0);
            row[b * LANES + lane] = 1.0;
            for (k, (beta, v)) in reflect.iter().enumerate() {
                if v.is_empty() {
                    continue;
                }
                let f = beta * dot(&row[k + 1..], v);
                for (o, v) in row[k + 1..].iter_mut().zip(v) {
                    *o -= f * v;
                }
            }
            for (o, v) in part.iter_mut().zip(&row) {
                o[lane] = *v;
            }
        }
    });
    drop(reflect);
    let mut turns: Vec<(u32, f64, f64)> = Vec::new();
    let mut flush = |turns: &mut Vec<(u32, f64, f64)>| {
        let list = std::mem::take(turns);
        each(&mut z, n, |_, part| {
            for &(i, c, s) in &list {
                let i = i as usize;
                let (x, y) = (part[i], part[i + 1]);
                for l in 0..LANES {
                    part[i + 1][l] = s * x[l] + c * y[l];
                    part[i][l] = c * x[l] - s * y[l];
                }
            }
        });
    };
    for l in 0..n {
        let mut tries = 0;
        loop {
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs()))
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            tries += 1;
            if tries > 60 {
                return None;
            }
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut g = d[m] - d[l] + e[l] / (g + g.hypot(1.0).copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut whole = true;
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    whole = false;
                    break;
                }
                s = f / r;
                c = g / r;
                let q = d[i + 1] - p;
                let r = (d[i] - q) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = q + p;
                g = c * r - b;
                turns.push((i as u32, c, s));
            }
            if whole {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
            if turns.len() > 1 << 20 {
                flush(&mut turns);
            }
        }
    }
    flush(&mut turns);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| d[*b].total_cmp(&d[*a]));
    let mut rows = vec![0f64; n * n];
    each(&mut rows, n, |k, out| {
        for (r, o) in out.iter_mut().enumerate() {
            *o = z[r / LANES * n + order[k]][r % LANES];
        }
    });
    Some((order.iter().map(|k| d[*k]).collect(), rows))
}

/// Nearest FP16, ties to even, and zero for everything below the normal range: a driver may read
/// subnormal numbers as zero, and the bound must not depend on that. Values beyond the range give
/// the infinity code, which [`ScreenBasis::check`] refuses.
pub(super) fn to_half(v: f64) -> u16 {
    let sign = u16::from(v.is_sign_negative()) << 15;
    let a = v.abs();
    if a < 2f64.powi(-14) {
        return sign;
    }
    if a.is_nan() || a >= 65520.0 {
        return sign | 0x7c00;
    }
    let e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let m = (a * 2f64.powi(10 - e)).round_ties_even() as u16;
    sign | ((((e + 15) as u16) << 10) + (m - 1024))
}

/// Moves a power of two from `A` to `B`, so that the largest value of `B` lies in
/// `2^12 .. 2^13`. That is far from the end of FP16 (`2^16`), and as few values as possible fall
/// below its normal range. `A^T B` and the weights stay what they are, bit for bit.
pub(super) fn balance(a: &mut [f64], b: &mut [f64]) {
    let most = b.iter().fold(0f64, |m, v| m.max(v.abs()));
    if !(most.is_normal() && most < 1e100) {
        return;
    }
    let exponent = ((most.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let factor = 2f64.powi(12 - exponent);
    a.iter_mut().for_each(|v| *v /= factor);
    b.iter_mut().for_each(|v| *v *= factor);
}

/// `A`, `B` (rows) and the weight per direction for a covariance and a second moment.
type Fit = (Vec<f64>, Vec<f64>, Vec<f64>);
fn rotation(mut c: Vec<f64>, mut s: Vec<f64>, n: usize) -> Option<Fit> {
    let mean = |m: &[f64]| (0..n).map(|i| m[i * n + i]).sum::<f64>() / n as f64;
    let (cm, sm) = (mean(&c), mean(&s));
    if !(cm.is_finite() && cm > 0.0 && sm.is_finite() && sm > 0.0) {
        return None;
    }
    for v in &mut s {
        *v *= 1.0 - SHRINK;
    }
    for i in 0..n {
        s[i * n + i] += SHRINK * sm;
        c[i * n + i] += 1e-9 * cm;
    }
    let l = cholesky(c, n)?;
    let lt = transposed(&l, n);
    // `S L` transposed, then `L^T S L`.
    let mut sl = vec![0f64; n * n];
    each(&mut sl, n, |j, out| {
        for (i, o) in out.iter_mut().enumerate() {
            *o = dot(&s[i * n + j..(i + 1) * n], &lt[j * n + j..(j + 1) * n]);
        }
    });
    drop(s);
    let mut m = vec![0f64; n * n];
    each(&mut m, n, |i, out| {
        for (j, o) in out.iter_mut().enumerate() {
            *o = dot(&lt[i * n + i..(i + 1) * n], &sl[j * n + i..(j + 1) * n]);
        }
    });
    drop(sl);
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (m[i * n + j] + m[j * n + i]);
            m[i * n + j] = v;
            m[j * n + i] = v;
        }
    }
    let (values, u) = eigen(m, n)?;
    let (mut a, mut b) = (vec![0f64; n * n], vec![0f64; n * n]);
    each(&mut a, n, |k, x| {
        let u = &u[k * n..][..n];
        for j in (0..n).rev() {
            let own = &lt[j * n..][..n];
            x[j] = (u[j] - dot(&x[j + 1..], &own[j + 1..])) / own[j];
        }
    });
    each(&mut b, n, |k, x| {
        let u = &u[k * n..][..n];
        for (j, o) in x.iter_mut().enumerate() {
            *o = dot(&u[..=j], &l[j * n..][..=j]);
        }
    });
    let weight = values.iter().map(|v| v.max(1e-12).sqrt()).collect();
    Some((a, b, weight))
}

impl ScreenBasis {
    /// The rotation for the output matrix `m` and final states of the model (rows of 3072).
    pub fn fit(m: &PackedMatrix, states: &[f32]) -> Result<ScreenBasis> {
        let count = states.len() / DIM;
        if m.cols as usize != DIM
            || !states.len().is_multiple_of(DIM)
            || count < MIN_STATES
            || states.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Plan(format!(
                "screen: at least {MIN_STATES} finite states of width {DIM} required"
            )));
        }
        let rows = (m.rows as usize).div_ceil(STRIDE);
        let (mut c, sum) = gram(DIM, rows, |i, out| {
            for (j, o) in out.iter_mut().enumerate() {
                *o = m.element(i * STRIDE, j) * m.scale(i * STRIDE, j / 32);
            }
        });
        let mean: Vec<f64> = sum.iter().map(|v| v / rows as f64).collect();
        each(&mut c, DIM, |i, out| {
            for (o, v) in out.iter_mut().zip(&mean) {
                *o = *o / rows as f64 - mean[i] * v;
            }
        });
        let (mut s, _) = gram(DIM, count, |i, out| {
            out.copy_from_slice(&states[i * DIM..][..DIM]);
        });
        for v in &mut s {
            *v /= count as f64;
        }
        let (mut a, mut b, weight) = rotation(c, s, DIM)
            .ok_or_else(|| Error::Plan("screen: the states give no rotation".into()))?;
        balance(&mut a, &mut b);
        let single = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
        let out = ScreenBasis {
            a: single(a),
            b: b.into_iter().map(to_half).collect(),
            mu: single(mean),
            weight: single(weight),
        };
        out.check()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::random_vec;

    fn product(a: &[f64], bt: &[f64], n: usize) -> Vec<f64> {
        (0..n * n)
            .map(|i| dot(&a[i / n * n..][..n], &bt[i % n * n..][..n]))
            .collect()
    }

    #[test]
    fn half_rounds_to_the_nearest_code() {
        for code in (0..0x7c00u16).chain(0x8000..0xfc00) {
            let v = half(code);
            if code & 0x7c00 == 0 {
                // Below the normal range; the sign stays.
                assert_eq!(to_half(v), code & 0x8000, "{code:04x}");
                continue;
            }
            assert_eq!(to_half(v), code, "{code:04x}");
            if code & 0x7fff < 0x7bff {
                let next = half(code + 1);
                let even = if code & 1 == 0 { code } else { code + 1 };
                assert_eq!(to_half((v + next) / 2.0), even);
                assert_eq!(to_half(v * 0.51 + next * 0.49), code);
            }
        }
        assert_eq!(to_half(1e6), 0x7c00);
        assert_eq!(to_half(f64::NAN) & 0x7c00, 0x7c00);
    }

    #[test]
    fn a_power_of_two_moves_between_the_sides() {
        for scale in [1e-30, 3e-9, 0.02, 1.0, 9e4, 1e30] {
            let one: Vec<f64> = random_vec(64, 1.0, 3)
                .iter()
                .map(|v| f64::from(*v) * scale)
                .collect();
            let (mut a, mut b) = (one.clone(), one.clone());
            balance(&mut a, &mut b);
            let most = b.iter().fold(0f64, |m, v| m.max(v.abs()));
            assert!((4096.0..8192.0).contains(&most), "{most}");
            for ((a, b), v) in a.iter().zip(&b).zip(&one) {
                assert_eq!(a * b, v * v);
            }
        }
        let mut zero = vec![0.0; 4];
        balance(&mut [1.0; 4], &mut zero);
        assert_eq!(zero, [0.0; 4]);
    }

    #[test]
    fn eigenvectors_rebuild_the_matrix() {
        for n in [1, 2, 3, 17, 96] {
            let x: Vec<f64> = random_vec(n * n, 1.0, 11)
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            let mut a: Vec<f64> = (0..n * n).map(|i| x[i] + x[i % n * n + i / n]).collect();
            if n == 17 {
                // Equal eigenvalues and a decoupled index.
                a.fill(0.0);
                for i in 0..n {
                    a[i * n + i] = f64::from(u8::from(i % 3 == 0));
                }
            }
            let (d, u) = eigen(a.clone(), n).unwrap();
            assert!(d.windows(2).all(|w| w[0] >= w[1]));
            let one = product(&u, &u, n);
            for i in 0..n * n {
                assert!((one[i] - f64::from(u8::from(i / n == i % n))).abs() < 1e-12);
                let v: f64 = (0..n)
                    .map(|k| u[k * n + i / n] * d[k] * u[k * n + i % n])
                    .sum();
                assert!((v - a[i]).abs() < 1e-11, "n {n}: {v} {}", a[i]);
            }
        }
    }

    #[test]
    fn the_rotation_whitens_rows_and_orders_states() {
        let n = 64;
        let moment = |seed, fall: f64| {
            let x = random_vec(n * 512, 1.0, seed);
            gram(n, 512, |i, out| {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = (f64::from(x[i * n + j] + 0.3 * x[i * n + (j + 1) % n])
                        * fall.powi(j as i32)) as f32;
                }
            })
            .0
        };
        let (c, s) = (moment(3, 0.97), moment(4, 1.05));
        let (a, b, weight) = rotation(c.clone(), s.clone(), n).unwrap();
        let close = |x: &[f64], want: &dyn Fn(usize, usize) -> f64, tol: f64| {
            for (i, x) in x.iter().enumerate() {
                let w = want(i / n, i % n);
                assert!((x - w).abs() < tol * (1.0 + w.abs()), "{i}: {x} {w}");
            }
        };
        let unit = |i: usize, j: usize| f64::from(u8::from(i == j));
        close(&product(&a, &b, n), &unit, 1e-9);
        // `A C A^T`: white up to the small ridge.
        let ca = product(&a, &c, n);
        close(&product(&ca, &a, n), &unit, 1e-5);
        let sm = (0..n).map(|i| s[i * n + i]).sum::<f64>() / n as f64;
        let shrunk: Vec<f64> = (0..n * n)
            .map(|i| (1.0 - SHRINK) * s[i] + SHRINK * sm * unit(i / n, i % n))
            .collect();
        let sb = product(&b, &shrunk, n);
        close(
            &product(&sb, &b, n),
            &|i, j| weight[i].powi(2) * unit(i, j),
            1e-5 * sm,
        );
        assert!(weight.windows(2).all(|w| w[0] >= w[1]));
        // No spread, no rotation.
        assert!(rotation(vec![0.0; n * n], s, n).is_none());
    }
}
