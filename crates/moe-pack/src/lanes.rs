//! Matrix products whose bits do not depend on the machine: a fixed number of lanes, a fixed
//! order, multiplication and addition rounded separately. What `feedback-2` packs with, and the
//! pass that finds the inputs.
#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

static TURN: OnceLock<fn()> = OnceLock::new();

/// Has `turn` called between two pieces of work, some ten milliseconds each: whoever computes
/// beside a server waits there while a request is served. The first call counts.
pub fn set_turn(turn: fn()) {
    let _ = TURN.set(turn);
}

/// Between two pieces of work.
pub fn turn() {
    if let Some(turn) = TURN.get() {
        turn();
    }
}

const LANES: usize = 8;
const LANES_F64: usize = 4;

/// Sums of the eight lanes of `A × B` dot products over whole groups of eight values. The
/// instruction set changes the speed, not a bit: every version multiplies and adds separately,
/// in the same order.
#[inline(always)]
fn lanes<const A: usize, const B: usize>(x: [&[f32]; A], w: [&[f32]; B]) -> [[[f32; LANES]; B]; A] {
    let n = w[0].len() / LANES;
    assert!(x.iter().chain(&w).all(|v| v.len() >= n * LANES));
    let (x, w) = (x.map(<[f32]>::as_ptr), w.map(<[f32]>::as_ptr));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the architecture; the lengths are checked above.
    unsafe {
        lanes_neon(x, w, n)
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2; the lengths are checked above.
        return unsafe { lanes_avx2(x, w, n) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: the lengths are checked above.
    unsafe {
        lanes_plain(x, w, n)
    }
}

/// # Safety
/// Every pointer is good for `8 n` values.
#[cfg(any(test, not(target_arch = "aarch64")))]
unsafe fn lanes_plain<const A: usize, const B: usize>(
    x: [*const f32; A],
    w: [*const f32; B],
    n: usize,
) -> [[[f32; LANES]; B]; A] {
    let mut acc = [[[0f32; LANES]; B]; A];
    for i in 0..n * LANES {
        for a in 0..A {
            for b in 0..B {
                // SAFETY: `i` is below `8 n`.
                acc[a][b][i % LANES] += unsafe { *x[a].add(i) * *w[b].add(i) };
            }
        }
    }
    acc
}

/// # Safety
/// Every pointer is good for `8 n` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lanes_neon<const A: usize, const B: usize>(
    x: [*const f32; A],
    w: [*const f32; B],
    n: usize,
) -> [[[f32; LANES]; B]; A] {
    use std::arch::aarch64::*;
    // SAFETY: all offsets stay below `8 n`; the stores go to eight values each.
    unsafe {
        let mut acc = [[[vdupq_n_f32(0.0); 2]; B]; A];
        for i in 0..n {
            for half in 0..2 {
                let at = i * LANES + half * 4;
                let mut xs = [vdupq_n_f32(0.0); A];
                for a in 0..A {
                    xs[a] = vld1q_f32(x[a].add(at));
                }
                for b in 0..B {
                    let ws = vld1q_f32(w[b].add(at));
                    for a in 0..A {
                        acc[a][b][half] = vaddq_f32(acc[a][b][half], vmulq_f32(xs[a], ws));
                    }
                }
            }
        }
        let mut out = [[[0f32; LANES]; B]; A];
        for a in 0..A {
            for b in 0..B {
                vst1q_f32(out[a][b].as_mut_ptr(), acc[a][b][0]);
                vst1q_f32(out[a][b].as_mut_ptr().add(4), acc[a][b][1]);
            }
        }
        out
    }
}

/// # Safety
/// The processor has AVX2, and every pointer is good for `8 n` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lanes_avx2<const A: usize, const B: usize>(
    x: [*const f32; A],
    w: [*const f32; B],
    n: usize,
) -> [[[f32; LANES]; B]; A] {
    use std::arch::x86_64::*;
    // SAFETY: all offsets stay below `8 n`; the stores go to eight values each.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); B]; A];
        for i in 0..n {
            let mut xs = [_mm256_setzero_ps(); A];
            for a in 0..A {
                xs[a] = _mm256_loadu_ps(x[a].add(i * LANES));
            }
            for b in 0..B {
                let ws = _mm256_loadu_ps(w[b].add(i * LANES));
                for a in 0..A {
                    acc[a][b] = _mm256_add_ps(acc[a][b], _mm256_mul_ps(xs[a], ws));
                }
            }
        }
        let mut out = [[[0f32; LANES]; B]; A];
        for a in 0..A {
            for b in 0..B {
                _mm256_storeu_ps(out[a][b].as_mut_ptr(), acc[a][b]);
            }
        }
        out
    }
}

/// `A × B` dot products at once.
#[inline(always)]
fn dots_body<const A: usize, const B: usize>(x: [&[f32]; A], w: [&[f32]; B]) -> [[f32; B]; A] {
    let acc = lanes(x, w);
    let n = w[0].len() / LANES;
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let l = &acc[a][b];
            let mut sum = ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
            for i in n * LANES..w[b].len() {
                sum += x[a][i] * w[b][i];
            }
            sum
        })
    })
}

/// `out[t][r] = x[t] · w[r]` for a few rows `r`; `out` is ordered by row, then token.
pub fn panel(x: &[f32], w: &[f32], cols: usize, out: &mut [f32]) {
    panel_strided((x, cols), (w, cols), cols, out);
}

/// The same over the first `cols` values of rows that lie `x.1` and `w.1` apart.
pub fn panel_strided(
    (x, xs): (&[f32], usize),
    (w, ws): (&[f32], usize),
    cols: usize,
    out: &mut [f32],
) {
    const A: usize = 3;
    const B: usize = 4;
    let tokens = x.len().div_ceil(xs);
    let rows = w.len().div_ceil(ws);
    let xr = |t: usize| &x[t * xs..t * xs + cols];
    let wr = |r: usize| &w[r * ws..r * ws + cols];
    let mut t = 0;
    while t + A <= tokens {
        let xt: [&[f32]; A] = std::array::from_fn(|a| xr(t + a));
        let mut r = 0;
        while r + B <= rows {
            let d = dots_body(xt, std::array::from_fn::<_, B, _>(|b| wr(r + b)));
            for a in 0..A {
                for b in 0..B {
                    out[(r + b) * tokens + t + a] = d[a][b];
                }
            }
            r += B;
        }
        while r < rows {
            let d = dots_body(xt, [wr(r)]);
            for a in 0..A {
                out[r * tokens + t + a] = d[a][0];
            }
            r += 1;
        }
        t += A;
    }
    while t < tokens {
        for r in 0..rows {
            out[r * tokens + t] = dots_body([xr(t)], [wr(r)])[0][0];
        }
        t += 1;
    }
}

/// One dot product.
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    dots_body([x], [y])[0][0]
}

/// Sums of the four lanes of `A × B` dot products over whole groups of four values. The
/// instruction set changes the speed, not a bit: every version multiplies and adds separately,
/// in the same order.
#[inline(always)]
fn lanes_f64<const A: usize, const B: usize>(
    x: [&[f64]; A],
    w: [&[f64]; B],
) -> [[[f64; LANES_F64]; B]; A] {
    let n = w[0].len() / LANES_F64;
    assert!(x.iter().chain(&w).all(|v| v.len() >= n * LANES_F64));
    let (x, w) = (x.map(<[f64]>::as_ptr), w.map(<[f64]>::as_ptr));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the architecture; the lengths are checked above.
    unsafe {
        lanes_f64_neon(x, w, n)
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2; the lengths are checked above.
        return unsafe { lanes_f64_avx2(x, w, n) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: the lengths are checked above.
    unsafe {
        lanes_f64_plain(x, w, n)
    }
}

/// # Safety
/// Every pointer is good for `4 n` values.
#[cfg(any(test, not(target_arch = "aarch64")))]
unsafe fn lanes_f64_plain<const A: usize, const B: usize>(
    x: [*const f64; A],
    w: [*const f64; B],
    n: usize,
) -> [[[f64; LANES_F64]; B]; A] {
    let mut acc = [[[0f64; LANES_F64]; B]; A];
    for i in 0..n * LANES_F64 {
        for a in 0..A {
            for b in 0..B {
                // SAFETY: `i` is below `4 n`.
                acc[a][b][i % LANES_F64] += unsafe { *x[a].add(i) * *w[b].add(i) };
            }
        }
    }
    acc
}

/// # Safety
/// Every pointer is good for `4 n` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lanes_f64_neon<const A: usize, const B: usize>(
    x: [*const f64; A],
    w: [*const f64; B],
    n: usize,
) -> [[[f64; LANES_F64]; B]; A] {
    use std::arch::aarch64::*;
    // SAFETY: all offsets stay below `4 n`; the stores go to four values each.
    unsafe {
        let mut acc = [[[vdupq_n_f64(0.0); 2]; B]; A];
        for i in 0..n {
            for half in 0..2 {
                let at = i * LANES_F64 + half * 2;
                let mut xs = [vdupq_n_f64(0.0); A];
                for a in 0..A {
                    xs[a] = vld1q_f64(x[a].add(at));
                }
                for b in 0..B {
                    let ws = vld1q_f64(w[b].add(at));
                    for a in 0..A {
                        acc[a][b][half] = vaddq_f64(acc[a][b][half], vmulq_f64(xs[a], ws));
                    }
                }
            }
        }
        let mut out = [[[0f64; LANES_F64]; B]; A];
        for a in 0..A {
            for b in 0..B {
                vst1q_f64(out[a][b].as_mut_ptr(), acc[a][b][0]);
                vst1q_f64(out[a][b].as_mut_ptr().add(2), acc[a][b][1]);
            }
        }
        out
    }
}

/// # Safety
/// The processor has AVX2, and every pointer is good for `4 n` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lanes_f64_avx2<const A: usize, const B: usize>(
    x: [*const f64; A],
    w: [*const f64; B],
    n: usize,
) -> [[[f64; LANES_F64]; B]; A] {
    use std::arch::x86_64::*;
    // SAFETY: all offsets stay below `4 n`; the stores go to four values each.
    unsafe {
        let mut acc = [[_mm256_setzero_pd(); B]; A];
        for i in 0..n {
            let mut xs = [_mm256_setzero_pd(); A];
            for a in 0..A {
                xs[a] = _mm256_loadu_pd(x[a].add(i * LANES_F64));
            }
            for b in 0..B {
                let ws = _mm256_loadu_pd(w[b].add(i * LANES_F64));
                for a in 0..A {
                    acc[a][b] = _mm256_add_pd(acc[a][b], _mm256_mul_pd(xs[a], ws));
                }
            }
        }
        let mut out = [[[0f64; LANES_F64]; B]; A];
        for a in 0..A {
            for b in 0..B {
                _mm256_storeu_pd(out[a][b].as_mut_ptr(), acc[a][b]);
            }
        }
        out
    }
}

/// `A × B` dot products at once.
#[inline(always)]
fn dots_f64<const A: usize, const B: usize>(x: [&[f64]; A], w: [&[f64]; B]) -> [[f64; B]; A] {
    let acc = lanes_f64(x, w);
    let n = w[0].len() / LANES_F64;
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let l = &acc[a][b];
            let mut sum = (l[0] + l[2]) + (l[1] + l[3]);
            for i in n * LANES_F64..w[b].len() {
                sum += x[a][i] * w[b][i];
            }
            sum
        })
    })
}

/// `out[t][r] = x[t] · w[r]` for a few rows `r`; `out` is ordered by row, then token.
pub fn panel_f64(x: &[f64], w: &[f64], cols: usize, out: &mut [f64]) {
    const A: usize = 3;
    const B: usize = 4;
    let tokens = x.len() / cols;
    let rows = w.len() / cols;
    let xr = |t: usize| &x[t * cols..(t + 1) * cols];
    let wr = |r: usize| &w[r * cols..(r + 1) * cols];
    let mut t = 0;
    while t + A <= tokens {
        let xs: [&[f64]; A] = std::array::from_fn(|a| xr(t + a));
        let mut r = 0;
        while r + B <= rows {
            let d = dots_f64(xs, std::array::from_fn::<_, B, _>(|b| wr(r + b)));
            for a in 0..A {
                for b in 0..B {
                    out[(r + b) * tokens + t + a] = d[a][b];
                }
            }
            r += B;
        }
        while r < rows {
            let d = dots_f64(xs, [wr(r)]);
            for a in 0..A {
                out[r * tokens + t + a] = d[a][0];
            }
            r += 1;
        }
        t += A;
    }
    while t < tokens {
        for r in 0..rows {
            out[r * tokens + t] = dots_f64([xr(t)], [wr(r)])[0][0];
        }
        t += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_instruction_set_does_not_change_a_bit() {
        let v = |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let (x, w) = (
            [v(640, 0.7), v(640, 1.3), v(640, 2.9)],
            [v(640, 0.3), v(640, 5.1), v(640, 7.7), v(640, 0.9)],
        );
        let x: [&[f32]; 3] = std::array::from_fn(|i| x[i].as_slice());
        let w: [&[f32]; 4] = std::array::from_fn(|i| w[i].as_slice());
        // SAFETY: 80 groups of eight values are 640.
        let plain = unsafe { lanes_plain(x.map(<[f32]>::as_ptr), w.map(<[f32]>::as_ptr), 80) };
        assert_eq!(
            lanes(x, w).map(|r| r.map(|l| l.map(f32::to_bits))),
            plain.map(|r| r.map(|l| l.map(f32::to_bits)))
        );
    }

    #[test]
    fn the_same_in_double_precision() {
        let v = |n: usize, f: f64| -> Vec<f64> { (0..n).map(|i| (i as f64 * f).sin()).collect() };
        let (x, w) = (v(3 * 640, 0.7), v(4 * 640, 1.3));
        let x: [&[f64]; 3] = std::array::from_fn(|i| &x[i * 640..(i + 1) * 640]);
        let w: [&[f64]; 4] = std::array::from_fn(|i| &w[i * 640..(i + 1) * 640]);
        // SAFETY: 160 groups of four values are 640.
        let plain = unsafe { lanes_f64_plain(x.map(<[f64]>::as_ptr), w.map(<[f64]>::as_ptr), 160) };
        assert_eq!(lanes_f64(x, w), plain);
    }
}
