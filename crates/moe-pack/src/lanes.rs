//! The integer encoder for many blocks at a time.
//!
//! The search of a block scale tries about twenty scales on 32 values. Block after block that
//! is slow: the error of a scale is a sum in a fixed order, which cannot use vectors, and
//! rounding is a library call on processors that are only known to have SSE2. Here every block
//! has a lane of its own. A lane does the operations of the plain encoder in the same order on
//! the same numbers, so the bytes are the same; only the lanes run side by side.

use crate::codec::ScaleSearch;
use crate::format::{BLOCK, exponent_of};

/// Most blocks encoded together.
const LANES: usize = 32;

/// Element `i` of every lane, for all `i`.
type Turned = [[f32; LANES]; BLOCK];

/// The block scales a tensor can choose from.
pub(crate) struct Grid {
    scales: [f32; 256],
    /// `2^-scale_exp`; dividing by the power and multiplying by this give the same number.
    inverse: f64,
}

impl Grid {
    pub(crate) fn new(scale_exp: i32) -> Self {
        Grid {
            scales: std::array::from_fn(|code| crate::codec::int_scale(code as u8, scale_exp)),
            inverse: 2f64.powi(-scale_exp),
        }
    }

    /// The scale code whose scale is nearest to `scale` (`up = false`) or the smallest one that
    /// is not below it (`up = true`), saturating at both ends of the grid. No library calls.
    #[inline(always)]
    pub(crate) fn code(&self, scale: f64, up: bool) -> u8 {
        // In units of 2^scale_exp the grid runs from 16 to 31 * 2^15.
        let units = scale * self.inverse;
        if units.is_nan() || units <= 16.0 {
            return 0;
        }
        let exponent = (exponent_of(units) - 4).clamp(0, 15);
        // A power of two up to 2^15: the quotient is exact.
        let mantissa = (units * f64::from_bits(((1023 - exponent) as u64) << 52)).min(1e6);
        let whole = mantissa as i64;
        let rest = mantissa - whole as f64;
        let more = if up {
            rest > 0.0
        } else {
            // Ties to even.
            rest > 0.5 || (rest == 0.5 && whole & 1 == 1)
        };
        // A mantissa of 32 carries into the next exponent by itself: e * 16 + 16.
        let code = i64::from(exponent) * 16 + whole + i64::from(more) - 16;
        code.clamp(0, 255) as u8
    }
}

/// The best scale of every lane so far.
struct Best {
    error: [f64; LANES],
    code: [u8; LANES],
    any: [bool; LANES],
}

/// The integers of `x` on `scale`, in `q`. Plain comparisons instead of `min` and `max`, whose
/// rules for NaN keep the compiler from using vectors; there are no NaN here.
#[inline(always)]
fn quantize(x: &[f32], scale: &[f32], qmax: f32, q: &mut [f32]) {
    for ((q, x), scale) in q.iter_mut().zip(x).zip(scale) {
        let to = (x / scale).round_ties_even();
        let to = if to > qmax { qmax } else { to };
        *q = if to < -qmax { -qmax } else { to };
    }
}

/// Tries one scale per lane where `on`, and keeps it where its squared error is smaller.
#[inline(always)]
fn consider(
    x: &Turned,
    n: usize,
    grid: &Grid,
    qmax: f32,
    codes: &[u8; LANES],
    on: &[bool; LANES],
    best: &mut Best,
) {
    let mut scale = [1f32; LANES];
    let mut valid = [false; LANES];
    for l in 0..n {
        let s = grid.scales[codes[l] as usize];
        valid[l] = on[l] && s.is_finite() && s > 0.0;
        if valid[l] {
            scale[l] = s;
        }
    }
    let (mut q, mut sum) = ([0f32; LANES], [0f64; LANES]);
    let (scale, q, sums) = (&scale[..n], &mut q[..n], &mut sum[..n]);
    for x in x {
        quantize(&x[..n], scale, qmax, q);
        for (((sum, x), q), scale) in sums.iter_mut().zip(&x[..n]).zip(&*q).zip(scale) {
            // The product is formed in f32, exactly as a decoder does.
            let diff = (q * scale) as f64 - *x as f64;
            *sum += diff * diff;
        }
    }
    for l in 0..n {
        if valid[l] && (!best.any[l] || sum[l] < best.error[l]) {
            best.error[l] = sum[l];
            best.code[l] = codes[l];
            best.any[l] = true;
        }
    }
}

/// Encodes `n` blocks: integers in `q`, scale codes in `out`. The length of every inner loop is
/// `n`, which the compiler does not know; loops of a known length it unrolls into single steps.
#[inline(always)]
fn encode(
    encoder: &Encoder,
    blocks: &[[f32; BLOCK]; LANES],
    n: usize,
    q: &mut [[i8; BLOCK]; LANES],
    out: &mut [u8; LANES],
) {
    let n = n.min(LANES);
    let grid = &encoder.grid;
    let qmax = ((1i32 << (encoder.bits - 1)) - 1) as f32;
    let mut x: Turned = [[0.0; LANES]; BLOCK];
    for (l, block) in blocks[..n].iter().enumerate() {
        for i in 0..BLOCK {
            x[i][l] = block[i];
        }
    }
    let mut peak = [0f32; LANES];
    for x in &x {
        for (peak, x) in peak[..n].iter_mut().zip(&x[..n]) {
            let size = x.abs();
            *peak = if size > *peak { size } else { *peak };
        }
    }
    // A block of zeros has code 0 and is never searched.
    let live = peak.map(|p| p != 0.0);
    let top = peak.map(|p| p / qmax);
    let mut best = Best {
        error: [0.0; LANES],
        code: [0; LANES],
        any: [false; LANES],
    };
    let mut codes = [0u8; LANES];
    // The largest scale is rounded up on the grid, so that it never clips.
    for l in 0..n {
        codes[l] = grid.code(top[l] as f64, true);
    }
    consider(&x, n, grid, qmax, &codes, &live, &mut best);
    if encoder.search == ScaleSearch::MinSquaredError {
        for &factor in encoder.factors {
            let start = top.map(|t| t * factor);
            if factor != 1.0 {
                for l in 0..n {
                    codes[l] = grid.code(start[l] as f64, false);
                }
                consider(&x, n, grid, qmax, &codes, &live, &mut best);
            }
            // Least-squares scale for the integers that the start scale gives.
            let mut on = [false; LANES];
            let mut scale = [1f32; LANES];
            for l in 0..n {
                on[l] = live[l] && start[l].is_finite() && start[l] > 0.0;
                if on[l] {
                    scale[l] = start[l];
                }
            }
            let (mut num, mut den) = ([0f64; LANES], [0f64; LANES]);
            let mut whole = [0f32; LANES];
            for x in &x {
                quantize(&x[..n], &scale[..n], qmax, &mut whole[..n]);
                let sums = num[..n].iter_mut().zip(&mut den[..n]);
                for (((num, den), q), x) in sums.zip(&whole[..n]).zip(&x[..n]) {
                    *num += *q as f64 * *x as f64;
                    *den += *q as f64 * *q as f64;
                }
            }
            for l in 0..n {
                on[l] &= den[l] > 0.0;
                if on[l] {
                    codes[l] = grid.code(num[l] / den[l], false);
                }
            }
            consider(&x, n, grid, qmax, &codes, &on, &mut best);
        }
        // The grid is coarse (3 to 6 % between neighbours): try both neighbours of the winner.
        let (winner, any) = (best.code, best.any);
        let on = std::array::from_fn(|l| any[l] && winner[l] > 0);
        let below = winner.map(|c| c.saturating_sub(1));
        consider(&x, n, grid, qmax, &below, &on, &mut best);
        let on = std::array::from_fn(|l| any[l] && winner[l] < u8::MAX);
        let above = winner.map(|c| c.saturating_add(1));
        consider(&x, n, grid, qmax, &above, &on, &mut best);
    }
    out.copy_from_slice(&best.code);
    for l in 0..n {
        let scale = grid.scales[best.code[l] as usize];
        for (q, x) in q[l].iter_mut().zip(&blocks[l]) {
            let to = (x / scale).round_ties_even();
            let to = if to > qmax { qmax } else { to };
            let to = if to < -qmax { -qmax } else { to };
            // Without any valid scale the block is zero for every purpose.
            *q = if best.any[l] { to as i8 } else { 0 };
        }
    }
}

/// Writes 32 two's complement integers of `bits` bits into `4 * bits` bytes.
#[inline(always)]
pub(crate) fn pack_bits(q: &[i8; BLOCK], bits: usize, out: &mut [u8]) {
    let mask = (1u64 << bits) - 1;
    for (eight, out) in q.as_chunks::<8>().0.iter().zip(out.chunks_exact_mut(bits)) {
        let mut word = 0u64;
        for (i, &value) in eight.iter().enumerate() {
            word |= (value as u8 as u64 & mask) << (i * bits);
        }
        out.copy_from_slice(&word.to_le_bytes()[..bits]);
    }
}

/// How the rows of a tensor are encoded.
pub(crate) struct Encoder {
    pub(crate) grid: Grid,
    pub(crate) bits: usize,
    /// Candidate factors on the largest scale.
    pub(crate) factors: &'static [f32],
    pub(crate) search: ScaleSearch,
}

impl Encoder {
    /// Encodes one row of finite values into its codes (`4 * bits` bytes per block) and scale
    /// codes. The last block may be short; it is filled up with zeros.
    pub(crate) fn row(&self, values: &[f32], codes: &mut [u8], scales: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { self.row_avx2(values, codes, scales) };
        }
        self.row_body(values, codes, scales);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn row_avx2(&self, values: &[f32], codes: &mut [u8], scales: &mut [u8]) {
        self.row_body(values, codes, scales);
    }

    #[inline(always)]
    fn row_body(&self, values: &[f32], codes: &mut [u8], scales: &mut [u8]) {
        let bits = self.bits;
        let groups = values
            .chunks(BLOCK * LANES)
            .zip(codes.chunks_mut(4 * bits * LANES))
            .zip(scales.chunks_mut(LANES));
        for ((values, codes), scales) in groups {
            let mut blocks = [[0f32; BLOCK]; LANES];
            for (block, chunk) in blocks.iter_mut().zip(values.chunks(BLOCK)) {
                block[..chunk.len()].copy_from_slice(chunk);
            }
            let (mut q, mut out) = ([[0i8; BLOCK]; LANES], [0u8; LANES]);
            let n = values.len().div_ceil(BLOCK);
            encode(self, &blocks, n, &mut q, &mut out);
            for (q, codes) in q[..n].iter().zip(codes.chunks_exact_mut(4 * bits)) {
                pack_bits(q, bits, codes);
            }
            scales[..n].copy_from_slice(&out[..n]);
        }
    }
}
