//! Scalar building blocks in `f32`. Every sum runs left to right over its operands; nothing here
//! is reordered or fused. Matrix products may compute several rows at once and on several
//! threads; a row's own sum is never split.

use std::sync::OnceLock;

use moe_format::numeric::mxfp4;
use rayon::prelude::*;

/// `Σ a_i · b_i`, summed in index order.
///
/// This and [`add_scaled`] are the two inner loops of the whole forward pass. They are written
/// as plain indexed loops because iterator adaptors are not inlined in unoptimised builds,
/// where `cargo test` runs them billions of times; the arithmetic and its order are the same.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0f32;
    let mut i = 0;
    while i < a.len() {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// `acc_i ← acc_i + factor · x_i`.
#[inline]
pub fn add_scaled(acc: &mut [f32], factor: f32, x: &[f32]) {
    assert_eq!(acc.len(), x.len());
    let mut i = 0;
    while i < acc.len() {
        acc[i] += factor * x[i];
        i += 1;
    }
}

/// How the rows of a matrix product are spread over threads.
///
/// Threads never change a result: every output element is one row's dot product, summed left
/// to right, whichever thread computes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Par {
    /// Products with fewer weights than this run on the calling thread.
    pub min_weights: usize,
    /// How the inputs of a product are rounded ([`ProductRounding`]); threads still never
    /// change a result.
    pub rounding: ProductRounding,
}

impl Par {
    /// Everything on the calling thread.
    pub const SERIAL: Par = Par {
        min_weights: usize::MAX,
        rounding: ProductRounding::F32,
    };
    /// Threads for every product, however small (for tests of the threaded path).
    pub const ALWAYS: Par = Par {
        min_weights: 0,
        rounding: ProductRounding::F32,
    };
    /// Threads where a product is large enough to pay for the hand-over.
    pub const AUTO: Par = Par {
        min_weights: 1 << 17,
        rounding: ProductRounding::F32,
    };

    /// Whether a product of `weights` weights is split.
    #[inline]
    pub fn splits(self, weights: usize) -> bool {
        self.min_weights != usize::MAX && weights >= self.min_weights
    }

    /// The same spreading with another rounding of the inputs.
    pub fn with_rounding(self, rounding: ProductRounding) -> Par {
        Par { rounding, ..self }
    }

    /// The same spreading with `f32` inputs (products that keep them in every mode).
    pub fn exact(self) -> Par {
        self.with_rounding(ProductRounding::F32)
    }
}

impl Default for Par {
    fn default() -> Self {
        Par::AUTO
    }
}

/// How the weights and activations of a matrix product enter it.
///
/// [`ProductRounding::F32`] is the definition of the model. The other two are the named
/// rounding of prefill on devices with FP16 matrix instructions (FP16 inputs, `f32` sums), so
/// that this reference can recompute such a prefill: weights and activations rounded to FP16
/// (nearest, ties to even; subnormals kept, overflow to infinity), every product of two FP16
/// values exact in `f32`, the sum in index order as everywhere in this module. The order of
/// the sums inside the matrix instruction is not modelled here; it moves a result by a few
/// units in the last place, the rounding of the activations by up to `2^-11` of each input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProductRounding {
    /// `f32` inputs.
    #[default]
    F32,
    /// Weights and activations rounded once to FP16.
    Fp16,
    /// Weights rounded to FP16; every activation split into `hi = fp16(x)` and
    /// `lo = fp16((x − hi) · 2048)`; the result is `Σ w·hi + (Σ w·lo) · 2^-11`.
    Fp16Split,
}

impl ProductRounding {
    /// Name used on the command line and in results.
    pub fn name(self) -> &'static str {
        match self {
            ProductRounding::F32 => "f32",
            ProductRounding::Fp16 => "fp16",
            ProductRounding::Fp16Split => "fp16-split",
        }
    }

    /// The rounding of a name ([`ProductRounding::name`]).
    pub fn from_name(name: &str) -> Option<ProductRounding> {
        [
            ProductRounding::F32,
            ProductRounding::Fp16,
            ProductRounding::Fp16Split,
        ]
        .into_iter()
        .find(|r| r.name() == name)
    }
}

/// Scale of the low part of a split activation.
pub const SPLIT_SCALE: f32 = 2048.0;

/// IEEE binary16 rounding of an `f32` (nearest, ties to even), returned as `f32`; subnormal
/// results are kept, overflow gives infinity, zeros and non-finite values pass unchanged.
#[inline]
pub fn fp16(x: f32) -> f32 {
    let bits = x.to_bits();
    let abs = bits & 0x7fff_ffff;
    // Normal FP16 results (`2^-14 ≤ |x| < 65520`): drop 13 mantissa bits, nearest even; a
    // carry runs into the exponent as it should.
    if (0x3880_0000..0x477f_f000).contains(&abs) {
        let lsb = (abs >> 13) & 1;
        let r = (abs + 0x0fff + lsb) & !0x1fff;
        return f32::from_bits(r | (bits & 0x8000_0000));
    }
    fp16_by_scaling(x)
}

/// [`fp16`] for every input, by scaling to the FP16 quantum.
fn fp16_by_scaling(x: f32) -> f32 {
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

/// `out[r] = W[r] · x` under an FP16 rounding, for consecutive rows given as `f32` values.
/// `row_values(r, buf)` writes the `f32` weights of row `r` (of this call) into `buf`. Rows
/// are rounded [`LANES`] at a time and multiplied by [`mul_rows`]: every sum in index order.
fn mul_rows_rounded(
    rounding: ProductRounding,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    mut row_values: impl FnMut(usize, &mut [f32]),
) {
    let hi: Vec<f32> = x.iter().map(|&v| fp16(v)).collect();
    let lo: Vec<f32> = match rounding {
        ProductRounding::Fp16Split => x
            .iter()
            .zip(&hi)
            .map(|(&v, &h)| fp16((v - h) * SPLIT_SCALE))
            .collect(),
        _ => Vec::new(),
    };
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    let mut w = vec![0f32; LANES * cols];
    let mut low = [0f32; LANES];
    for (group, out) in out.chunks_mut(LANES).enumerate() {
        let n = out.len();
        for (i, row) in w[..n * cols].chunks_exact_mut(cols).enumerate() {
            row_values(group * LANES + i, row);
            for v in row.iter_mut() {
                *v = fp16(*v);
            }
        }
        mul_rows(&w[..n * cols], cols, &hi, out);
        if !lo.is_empty() {
            mul_rows(&w[..n * cols], cols, &lo, &mut low[..n]);
            for (o, l) in out.iter_mut().zip(&low) {
                *o += l * (1.0 / SPLIT_SCALE);
            }
        }
    }
}

/// Rows computed together by [`mul_rows`]. The eight sums are independent, so the processor
/// works on them at once instead of waiting for one addition after the other; each sum still
/// adds its products in index order.
const LANES: usize = 8;

/// `out[r] = Σ_i data[r · cols + i] · x[i]` for consecutive rows, every sum in index order.
fn mul_rows(data: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), cols);
    assert_eq!(data.len(), out.len() * cols);
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    let (groups, rest) = out.as_chunks_mut::<LANES>();
    let grouped = groups.len() * LANES * cols;
    for (group, block) in groups
        .iter_mut()
        .zip(data[..grouped].chunks_exact(LANES * cols))
    {
        let mut rows = block.chunks_exact(cols);
        let mut next = || rows.next().unwrap_or(&[]);
        let (r0, r1, r2, r3) = (next(), next(), next(), next());
        let (r4, r5, r6, r7) = (next(), next(), next(), next());
        // Equal lengths, stated so that the loop needs no bounds checks.
        let n = cols;
        let (r0, r1, r2, r3) = (&r0[..n], &r1[..n], &r2[..n], &r3[..n]);
        let (r4, r5, r6, r7) = (&r4[..n], &r5[..n], &r6[..n], &r7[..n]);
        let x = &x[..n];
        let mut acc = [0f32; LANES];
        for i in 0..n {
            let xi = x[i];
            acc[0] += r0[i] * xi;
            acc[1] += r1[i] * xi;
            acc[2] += r2[i] * xi;
            acc[3] += r3[i] * xi;
            acc[4] += r4[i] * xi;
            acc[5] += r5[i] * xi;
            acc[6] += r6[i] * xi;
            acc[7] += r7[i] * xi;
        }
        *group = acc;
    }
    for (value, row) in rest.iter_mut().zip(data[grouped..].chunks_exact(cols)) {
        *value = dot(row, x);
    }
}

/// Number of rows one task takes when `rows` rows are split over the thread pool: a multiple
/// of [`LANES`], several tasks per thread so that uneven progress evens out.
fn rows_per_task(rows: usize) -> usize {
    let tasks = rayon::current_num_threads().max(1) * 4;
    rows.div_ceil(tasks).next_multiple_of(LANES).max(LANES)
}

/// A dense matrix `[rows, cols]` in row-major order; a "linear layer" without bias.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    /// Number of outputs.
    pub rows: usize,
    /// Number of inputs.
    pub cols: usize,
    /// The values, `rows · cols`.
    pub data: Vec<f32>,
}

impl Mat {
    /// Wraps decoded values.
    ///
    /// # Panics
    /// If `data` does not hold `rows · cols` values.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Mat { rows, cols, data }
    }

    /// Row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// The product `W x`, row after row on the calling thread: the definition every other
    /// product of this module is tested against.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.data
            .chunks_exact(self.cols)
            .map(|row| dot(row, x))
            .collect()
    }

    /// The product `W x` with the rows spread over the thread pool as `par` says. Returns the
    /// same bits as [`Mat::mul`].
    pub fn mul_par(&self, x: &[f32], par: Par) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let mut out = vec![0f32; self.rows];
        if par.rounding != ProductRounding::F32 {
            let cols = self.cols;
            let run = |first: usize, out: &mut [f32]| {
                mul_rows_rounded(par.rounding, cols, x, out, |r, buf| {
                    buf.copy_from_slice(self.row(first + r));
                });
            };
            if cols == 0 || !par.splits(self.data.len()) {
                run(0, &mut out);
            } else {
                let rows = rows_per_task(self.rows);
                out.par_chunks_mut(rows)
                    .enumerate()
                    .for_each(|(task, out)| run(task * rows, out));
            }
            return out;
        }
        if self.cols == 0 || !par.splits(self.data.len()) {
            mul_rows(&self.data, self.cols, x, &mut out);
        } else {
            let rows = rows_per_task(self.rows);
            out.par_chunks_mut(rows)
                .zip(self.data.par_chunks(rows * self.cols))
                .for_each(|(out, data)| mul_rows(data, self.cols, x, out));
        }
        out
    }
}

/// The value of every MXFP4 element: `[scale][code]`, as `moe_format` decodes it.
fn mxfp4_table() -> &'static [[f32; 16]; 256] {
    static TABLE: OnceLock<Box<[[f32; 16]; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([[0f32; 16]; 256]);
        for (scale, row) in table.iter_mut().enumerate() {
            for (code, value) in row.iter_mut().enumerate() {
                *value = mxfp4::element_to_f32(code as u8, scale as u8);
            }
        }
        table
    })
}

/// A matrix in packed MXFP4, borrowed from the checkpoint mapping: two E2M1 codes per byte
/// (even element in the low nibble), one E8M0 scale per 32 elements of a row.
///
/// Products are computed from the packed bytes. Every element takes the value
/// `moe_format::numeric::mxfp4` decodes it to, and every sum runs in index order, so the
/// result has the same bits as decoding to a [`Mat`] first.
#[derive(Clone, Copy, Debug)]
pub struct Mxfp4Mat<'a> {
    rows: usize,
    cols: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

impl<'a> Mxfp4Mat<'a> {
    /// Wraps packed data. `None` unless `cols` is a multiple of 32 and the lengths are
    /// `rows · cols / 2` codes and `rows · cols / 32` scales.
    pub fn new(rows: usize, cols: usize, codes: &'a [u8], scales: &'a [u8]) -> Option<Self> {
        let elements = rows.checked_mul(cols)?;
        (cols.is_multiple_of(mxfp4::BLOCK)
            && codes.len() == elements / 2
            && scales.len() == elements / mxfp4::BLOCK)
            .then_some(Mxfp4Mat {
                rows,
                cols,
                codes,
                scales,
            })
    }

    /// Number of outputs.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of inputs.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Decodes to a dense matrix.
    pub fn decode(&self) -> Mat {
        let table = mxfp4_table();
        let mut data = Vec::with_capacity(self.rows * self.cols);
        let blocks = self.codes.as_chunks::<{ mxfp4::BYTES_PER_BLOCK }>().0;
        for (block, &scale) in blocks.iter().zip(self.scales) {
            let values = &table[scale as usize];
            for &byte in block {
                data.push(values[(byte & 15) as usize]);
                data.push(values[(byte >> 4) as usize]);
            }
        }
        Mat::new(self.rows, self.cols, data)
    }

    /// The `f32` values of row `r`.
    fn decode_row(&self, r: usize, out: &mut [f32]) {
        let table = mxfp4_table();
        let row_codes = self.cols / 2;
        let row_scales = self.cols / mxfp4::BLOCK;
        let codes = &self.codes[r * row_codes..(r + 1) * row_codes];
        let scales = &self.scales[r * row_scales..(r + 1) * row_scales];
        let blocks = codes.as_chunks::<{ mxfp4::BYTES_PER_BLOCK }>().0;
        for ((block, &scale), out) in blocks
            .iter()
            .zip(scales)
            .zip(out.as_chunks_mut::<{ mxfp4::BLOCK }>().0)
        {
            let values = &table[scale as usize];
            for (&byte, pair) in block.iter().zip(out.as_chunks_mut::<2>().0) {
                pair[0] = values[(byte & 15) as usize];
                pair[1] = values[(byte >> 4) as usize];
            }
        }
    }

    /// `out[r] = Σ_i W[first + r, i] · x[i]` for consecutive rows starting at `first`.
    fn mul_rows(&self, first: usize, x: &[f32], out: &mut [f32]) {
        const BYTES: usize = mxfp4::BYTES_PER_BLOCK;
        let table = mxfp4_table();
        let row_codes = self.cols / 2;
        let row_scales = self.cols / mxfp4::BLOCK;
        let codes = &self.codes[first * row_codes..(first + out.len()) * row_codes];
        let scales = &self.scales[first * row_scales..(first + out.len()) * row_scales];
        if self.cols == 0 {
            out.fill(0.0);
            return;
        }
        // The input in blocks of 16 pairs, as the packed bytes hold the elements.
        let x_blocks = x.as_chunks::<2>().0.as_chunks::<BYTES>().0;
        let (groups, rest) = out.as_chunks_mut::<LANES>();
        let grouped = groups.len() * LANES;
        let lanes = groups
            .iter_mut()
            .zip(codes[..grouped * row_codes].chunks_exact(LANES * row_codes))
            .zip(scales[..grouped * row_scales].chunks_exact(LANES * row_scales));
        for ((group, codes), scales) in lanes {
            let mut acc = [0f32; LANES];
            for (block, pairs) in x_blocks.iter().enumerate() {
                // The 16 element values of each lane's block, and its 16 bytes.
                let values: [&[f32; 16]; LANES] =
                    std::array::from_fn(|lane| &table[scales[lane * row_scales + block] as usize]);
                let bytes: [&[u8]; LANES] = std::array::from_fn(|lane| {
                    let start = lane * row_codes + block * BYTES;
                    &codes[start..start + BYTES]
                });
                for (j, pair) in pairs.iter().enumerate() {
                    for lane in 0..LANES {
                        let byte = bytes[lane][j];
                        acc[lane] += values[lane][(byte & 15) as usize] * pair[0];
                        acc[lane] += values[lane][(byte >> 4) as usize] * pair[1];
                    }
                }
            }
            *group = acc;
        }
        let rows = rest
            .iter_mut()
            .zip(codes[grouped * row_codes..].chunks_exact(row_codes))
            .zip(scales[grouped * row_scales..].chunks_exact(row_scales));
        for ((value, codes), scales) in rows {
            let mut sum = 0f32;
            let blocks = codes
                .as_chunks::<BYTES>()
                .0
                .iter()
                .zip(scales)
                .zip(x_blocks);
            for ((bytes, &scale), pairs) in blocks {
                let values = &table[scale as usize];
                for (&byte, pair) in bytes.iter().zip(pairs) {
                    sum += values[(byte & 15) as usize] * pair[0];
                    sum += values[(byte >> 4) as usize] * pair[1];
                }
            }
            *value = sum;
        }
    }

    /// The product `W x` from the packed bytes, rows spread over the thread pool as `par`
    /// says. Same bits as `self.decode().mul(x)`.
    pub fn mul_par(&self, x: &[f32], par: Par) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let mut out = vec![0f32; self.rows];
        if par.rounding != ProductRounding::F32 {
            let run = |first: usize, out: &mut [f32]| {
                mul_rows_rounded(par.rounding, self.cols, x, out, |r, buf| {
                    self.decode_row(first + r, buf);
                });
            };
            if self.cols == 0 || !par.splits(self.rows * self.cols) {
                run(0, &mut out);
            } else {
                let rows = rows_per_task(self.rows);
                out.par_chunks_mut(rows)
                    .enumerate()
                    .for_each(|(task, out)| run(task * rows, out));
            }
            return out;
        }
        if self.cols == 0 || !par.splits(self.rows * self.cols) {
            self.mul_rows(0, x, &mut out);
        } else {
            let rows = rows_per_task(self.rows);
            out.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(task, out)| self.mul_rows(task * rows, x, out));
        }
        out
    }
}

/// `1 / (1 + e^-x)`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x · σ(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `ln(1 + e^x)`; linear above 20, where the difference is below `f32` resolution.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The feed-forward activation `(max(0, c · tanh(x / c)))²`.
#[inline]
pub fn act(x: f32, clamp: f32) -> f32 {
    let t = (clamp * (x / clamp).tanh()).max(0.0);
    t * t
}

/// `x / sqrt(mean(x²) + ε)`, without gain.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mean = dot(x, x) / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// `RMSNorm(x; g, ε) = x / sqrt(mean(x²) + ε) ⊙ g`.
pub fn rms_norm(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), gain.len());
    let scale = rms_scale(x, eps);
    x.iter().zip(gain).map(|(x, g)| x * scale * g).collect()
}

/// `LayerNorm(x; g, b, ε) = (x − mean) / sqrt(var + ε) ⊙ g + b` with the biased variance.
pub fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), gain.len());
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().fold(0.0, |sum, v| sum + (v - mean) * (v - mean)) / n;
    let scale = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(gain.iter().zip(bias))
        .map(|(x, (g, b))| (x - mean) * scale * g + b)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_fast_path_equals_scaling() {
        let mut bits = 0u32;
        loop {
            let x = f32::from_bits(bits);
            let (a, b) = (fp16(x), fp16_by_scaling(x));
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{bits:08x}"
            );
            match bits.checked_add(4093) {
                Some(next) => bits = next,
                None => break,
            }
        }
        for b in 0x3880_0000u32..0x3880_4000 {
            assert_eq!(
                fp16(f32::from_bits(b)).to_bits(),
                fp16_by_scaling(f32::from_bits(b)).to_bits()
            );
        }
        for b in 0x477f_c000u32..0x4780_4000 {
            assert_eq!(
                fp16(f32::from_bits(b)).to_bits(),
                fp16_by_scaling(f32::from_bits(b)).to_bits()
            );
        }
    }

    #[test]
    fn fp16_rounds_to_nearest_even() {
        assert_eq!(fp16(1.0), 1.0);
        // 1 + 2^-11 is halfway between 1 and 1 + 2^-10: ties to even.
        assert_eq!(fp16(1.0 + 2f32.powi(-11)), 1.0);
        assert_eq!(fp16(1.0 + 3.0 * 2f32.powi(-11)), 1.0 + 2.0 * 2f32.powi(-10));
        assert_eq!(fp16(65504.0), 65504.0);
        assert_eq!(fp16(65519.0), 65504.0);
        assert_eq!(fp16(65520.0), f32::INFINITY);
        assert_eq!(fp16(-2f32.powi(-24)), -2f32.powi(-24));
        assert_eq!(fp16(2f32.powi(-26)), 0.0);
        assert_eq!(fp16(3.0 * 2f32.powi(-25)), 2f32.powi(-23));
        assert_eq!(fp16(0.1), 0.099975586);
    }

    #[test]
    fn rounded_products_match_their_definition() {
        let (rows, cols) = (19, 64);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 11 % 17) as f32 - 8.0) * 0.377)
            .collect();
        let m = Mat::new(rows, cols, data.clone());
        for rounding in [ProductRounding::Fp16, ProductRounding::Fp16Split] {
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    let w: Vec<f32> = m.row(r).iter().map(|&v| fp16(v)).collect();
                    let hi: Vec<f32> = x.iter().map(|&v| fp16(v)).collect();
                    let mut s = dot(&w, &hi);
                    if rounding == ProductRounding::Fp16Split {
                        let lo: Vec<f32> = x
                            .iter()
                            .zip(&hi)
                            .map(|(&v, &h)| fp16((v - h) * SPLIT_SCALE))
                            .collect();
                        s += dot(&w, &lo) * (1.0 / SPLIT_SCALE);
                    }
                    s
                })
                .collect();
            for par in [Par::SERIAL, Par::ALWAYS] {
                let got = m.mul_par(&x, par.with_rounding(rounding));
                assert_eq!(bits(&got), bits(&want), "{rounding:?} {par:?}");
            }
        }
        // The split form is closer to the f32 product than the single rounding.
        let exact = m.mul(&x);
        let err = |r: ProductRounding| -> f32 {
            m.mul_par(&x, Par::SERIAL.with_rounding(r))
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .sum()
        };
        assert!(err(ProductRounding::Fp16Split) < err(ProductRounding::Fp16));
        assert_eq!(
            ProductRounding::from_name("fp16-split"),
            Some(ProductRounding::Fp16Split)
        );
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Deterministic values with a wide spread of magnitudes and both signs.
    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..count)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = (raw >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                unit * 2f32.powi((raw & 15) as i32 - 8)
            })
            .collect()
    }

    /// Rows at once and threads give the bits of the plain row-by-row product.
    #[test]
    fn products_equal_the_plain_loop_bit_for_bit() {
        for &(rows, cols) in &[
            (1usize, 1usize),
            (7, 33),
            (8, 64),
            (9, 5),
            (67, 130),
            (300, 96),
        ] {
            let mat = Mat::new(rows, cols, noise(rows * cols, 1 + rows as u64));
            let x = noise(cols, 99);
            let plain = mat.mul(&x);
            for par in [Par::SERIAL, Par::ALWAYS, Par::AUTO] {
                assert_eq!(bits(&mat.mul_par(&x, par)), bits(&plain), "{rows}x{cols}");
            }
        }
        let empty = Mat::new(3, 0, Vec::new());
        assert_eq!(empty.mul_par(&[], Par::ALWAYS), [0.0, 0.0, 0.0]);
    }

    /// The product from packed MXFP4 has the bits of decoding first.
    #[test]
    fn packed_products_equal_decoding_first() {
        for &(rows, cols) in &[(1usize, 32usize), (8, 64), (13, 96), (70, 160)] {
            let values = noise(rows * cols, 7 + cols as u64);
            let (codes, scales) = mxfp4::encode(&values).unwrap();
            let packed = Mxfp4Mat::new(rows, cols, &codes, &scales).unwrap();
            let mut reference = vec![0f32; rows * cols];
            mxfp4::decode(&codes, &scales, &mut reference).unwrap();
            let dense = packed.decode();
            assert_eq!(bits(&dense.data), bits(&reference));
            let x = noise(cols, 5);
            let plain = dense.mul(&x);
            for par in [Par::SERIAL, Par::ALWAYS, Par::AUTO] {
                assert_eq!(
                    bits(&packed.mul_par(&x, par)),
                    bits(&plain),
                    "{rows}x{cols}"
                );
                for r in [ProductRounding::Fp16, ProductRounding::Fp16Split] {
                    assert_eq!(
                        bits(&packed.mul_par(&x, par.with_rounding(r))),
                        bits(&dense.mul_par(&x, Par::SERIAL.with_rounding(r))),
                        "{rows}x{cols} {r:?}"
                    );
                }
            }
        }
        // Wrong lengths and row lengths that are not whole blocks are refused.
        assert!(Mxfp4Mat::new(2, 32, &[0; 31], &[0; 2]).is_none());
        assert!(Mxfp4Mat::new(2, 32, &[0; 32], &[0; 3]).is_none());
        assert!(Mxfp4Mat::new(2, 48, &[0; 48], &[0; 3]).is_none());
        assert!(Mxfp4Mat::new(usize::MAX, 32, &[], &[]).is_none());
    }

    #[test]
    fn hand_values() {
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        let mut acc = [1.0, 2.0];
        add_scaled(&mut acc, 2.0, &[10.0, 20.0]);
        assert_eq!(acc, [21.0, 42.0]);
        let m = Mat::new(2, 3, vec![1.0, 0.0, 2.0, 0.0, 1.0, -1.0]);
        assert_eq!(m.mul(&[1.0, 2.0, 3.0]), [7.0, -1.0]);
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(silu(0.0), 0.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        assert_eq!(softplus(30.0), 30.0);
        // Activation: zero for non-positive inputs, about x² for small ones, saturates at c².
        assert_eq!(act(-3.0, 16.0), 0.0);
        assert_eq!(act(0.0, 16.0), 0.0);
        assert!((act(0.5, 16.0) - 0.25).abs() < 1e-3);
        assert!((act(1000.0, 16.0) - 256.0).abs() < 1e-3);
        // RMS norm of (3, 4): mean square 12.5.
        let y = rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0);
        assert!((y[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-7);
        assert!((y[1] - 8.0 / 12.5f32.sqrt()).abs() < 1e-6);
        // Layer norm of (1, 3): mean 2, variance 1.
        let y = layer_norm(&[1.0, 3.0], &[1.0, 1.0], &[0.5, 0.5], 0.0);
        assert_eq!(y, [-0.5, 1.5]);
    }
}
