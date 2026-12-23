//! Rounding with error feedback: the integers of a row are chosen so that the error of the
//! *product* with typical inputs is small, not the error of the weights.
//!
//! For inputs `x` with second moments `H = E[x xᵀ]` the expected squared error of `W x` is
//! `Σ_rows e H eᵀ` with `e = W - Ŵ`. With `H = U Uᵀ` (`U` upper triangular) this is
//! `Σ_k (Σ_{i≤k} e_i U_ik)²`: going through the columns in order, each new column can absorb what
//! the earlier ones left behind. Blocks of 32 keep one scale, as everywhere in this crate; it is
//! chosen for the block after feedback, weighted with `U_kk²`. The stored format is unchanged.
//!
//! The method is the one of Optimal Brain Quantization and GPTQ (Frantar et al., 2022), written
//! in its LDL form (Chee et al., 2023).

use moe_format::WeightView;
use rayon::prelude::*;

use crate::codec::{ScaleSearch, int_scale, pack_int_block, scale_code};
use crate::error::{Error, Result};
use crate::format::{BLOCK, Layout, PackFormat, scale_exp_for};
use crate::lanes::{panel, panel_f64, panel_strided, turn};
use crate::pack::{Planes, effective_weights};

/// The feedback coefficients for inputs of one width.
#[derive(Clone, Debug)]
pub struct Feedback {
    cols: usize,
    /// Independent runs of columns, `(first, length)`; feedback stays inside a run.
    runs: Vec<(usize, usize)>,
    /// Per block: `U_ik / U_kk` for the 32 columns `k`, rows `i` from the start of its run.
    coefficients: Vec<Vec<f32>>,
    /// `U_kk²`, scaled to mean 1.
    weights: Vec<f32>,
}

impl Feedback {
    /// From the inputs themselves: `rows` holds inputs of `cols` values. `damping` is the share
    /// of the mean diagonal that is added to the diagonal; `run` bounds the columns that see
    /// each other's errors (a multiple of 32), which bounds the cost for wide inputs.
    pub fn from_inputs(rows: &[f32], cols: usize, damping: f64, run: usize) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(BLOCK) || !run.is_multiple_of(BLOCK) || run == 0 {
            return Err(Error::Codec("feedback needs blocks of 32 columns".into()));
        }
        if rows.is_empty() || !rows.len().is_multiple_of(cols) {
            return Err(Error::Codec("feedback needs whole inputs".into()));
        }
        let runs: Vec<(usize, usize)> = (0..cols)
            .step_by(run)
            .map(|a| (a, run.min(cols - a)))
            .collect();
        let mut out = Feedback {
            cols,
            runs: runs.clone(),
            coefficients: Vec::with_capacity(cols / BLOCK),
            weights: Vec::with_capacity(cols),
        };
        for (first, n) in runs {
            let mut h = moments(rows, cols, first, n);
            let mean = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64;
            if !(mean.is_finite() && mean >= 0.0) {
                return Err(Error::Codec("feedback: inputs are not finite".into()));
            }
            // An input that is always zero has no error to feed back.
            let add = if mean > 0.0 { mean * damping } else { 1.0 };
            for i in 0..n {
                h[i * n + i] += add;
            }
            upper_factor(&mut h, n)?;
            for b in (0..n).step_by(BLOCK) {
                let mut c = vec![0f32; BLOCK * (b + BLOCK)];
                for (j, column) in c.chunks_exact_mut(b + BLOCK).enumerate() {
                    let k = b + j;
                    for (i, v) in column[..k].iter_mut().enumerate() {
                        *v = (h[i * n + k] / h[k * n + k]) as f32;
                    }
                }
                out.coefficients.push(c);
            }
            out.weights
                .extend((0..n).map(|k| (h[k * n + k] * h[k * n + k] / mean.max(1e-300)) as f32));
        }
        Ok(out)
    }

    /// Width of the inputs.
    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// `XᵀX / rows` of `n` columns from `first` on.
fn moments(rows: &[f32], cols: usize, first: usize, n: usize) -> Vec<f64> {
    let count = rows.len() / cols;
    // Columns together, so that one entry is a dot product of two contiguous runs.
    let mut t = vec![0f32; n * count];
    t.par_chunks_mut(count).enumerate().for_each(|(c, out)| {
        for (r, v) in out.iter_mut().enumerate() {
            *v = rows[r * cols + first + c];
        }
    });
    // Tiles: a task reads all columns once for many of them, not once for each.
    const TILE: usize = 48;
    let mut h = vec![0f64; n * n];
    h.par_chunks_mut(TILE * n)
        .enumerate()
        .for_each(|(part, out)| {
            turn();
            let first = part * TILE;
            let own = out.len() / n;
            let a = &t[first * count..(first + own) * count];
            let mut tile = vec![0f32; own * TILE];
            for from in (first..n).step_by(TILE) {
                let width = TILE.min(n - from);
                let tile = &mut tile[..own * width];
                panel(a, &t[from * count..(from + width) * count], count, tile);
                for j in 0..width {
                    for i in 0..own {
                        out[i * n + from + j] = f64::from(tile[j * own + i]) / count as f64;
                    }
                }
            }
        });
    for i in 0..n {
        for j in 0..i {
            h[i * n + j] = h[j * n + i];
        }
    }
    h
}

/// Sixteen running sums: the compiler turns them into vector instructions.
/// Replaces the upper triangle of a symmetric positive matrix by `U` with `H = U Uᵀ`, from the
/// last column to the first, in panels.
fn upper_factor(h: &mut [f64], n: usize) -> Result<()> {
    const P: usize = 64;
    let mut end = n;
    while end > 0 {
        let start = end.saturating_sub(P);
        let w = end - start;
        // The panel's own triangle.
        for k in (start..end).rev() {
            let mut d = h[k * n + k];
            for j in k + 1..end {
                d -= h[k * n + j] * h[k * n + j];
            }
            if d.is_nan() || d <= 0.0 {
                return Err(Error::Codec("feedback: moments are not positive".into()));
            }
            let d = d.sqrt();
            h[k * n + k] = d;
            for i in start..k {
                let mut v = h[i * n + k];
                for j in k + 1..end {
                    v -= h[i * n + j] * h[k * n + j];
                }
                h[i * n + k] = v / d;
            }
        }
        // The rows above the panel.
        let tri: Vec<f64> = (0..w)
            .flat_map(|r| h[(start + r) * n + start..(start + r) * n + end].to_vec())
            .collect();
        let (above, _) = h.split_at_mut(start * n);
        above.par_chunks_mut(n).for_each(|row| {
            for k in (0..w).rev() {
                let mut v = row[start + k];
                for j in k + 1..w {
                    v -= row[start + j] * tri[k * w + j];
                }
                row[start + k] = v / tri[k * w + k];
            }
        });
        // What is left of the matrix.
        let right: Vec<f64> = above
            .chunks(n)
            .flat_map(|row| row[start..end].to_vec())
            .collect();
        const TILE: usize = 48;
        above
            .par_chunks_mut(TILE * n)
            .enumerate()
            .for_each(|(part, rows)| {
                turn();
                let first = part * TILE;
                let own = rows.len() / n;
                let a = &right[first * w..(first + own) * w];
                let mut tile = vec![0f64; own * TILE];
                for from in (first..start).step_by(TILE) {
                    let width = TILE.min(start - from);
                    let tile = &mut tile[..own * width];
                    panel_f64(a, &right[from * w..(from + width) * w], w, tile);
                    for j in 0..width {
                        for i in 0..own {
                            rows[i * n + from + j] -= tile[j * own + i];
                        }
                    }
                }
            });
        end = start;
    }
    Ok(())
}

/// The best scale code of a block for the weighted squared error, and its integers.
#[inline(always)]
fn weighted_block(
    x: &[f32; BLOCK],
    weight: &[f32; BLOCK],
    bits: u32,
    scale_exp: i32,
    factors: &[f32],
) -> u8 {
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let max_abs = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if max_abs == 0.0 {
        return 0;
    }
    let best = std::cell::Cell::new((f32::INFINITY, 0u8));
    let consider = |code: u8| -> Option<f32> {
        let s = int_scale(code, scale_exp);
        if !(s.is_finite() && s > 0.0) {
            return None;
        }
        let (mut e, mut num, mut den) = (0f32, 0f32, 0f32);
        for k in 0..BLOCK {
            let q = (x[k] / s).round_ties_even().clamp(-qmax, qmax);
            let d = q * s - x[k];
            e += d * d * weight[k];
            num += q * x[k] * weight[k];
            den += q * q * weight[k];
        }
        if e < best.get().0 {
            best.set((e, code));
        }
        (den > 0.0).then(|| num / den)
    };
    let top = max_abs / qmax;
    for &f in factors {
        if let Some(s) = consider(scale_code(f64::from(top * f), scale_exp, f == 1.0)) {
            consider(scale_code(f64::from(s), scale_exp, false));
        }
    }
    let code = best.get().1;
    consider(code.saturating_sub(1));
    consider(code.saturating_add(1));
    best.get().1
}

/// Encodes whole rows of an integer format with feedback.
#[inline(always)]
fn encode_rows_body(
    layout: &Layout,
    values: &[f32],
    feedback: &Feedback,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    let bits = layout
        .format
        .int_bits()
        .ok_or_else(|| Error::Codec("feedback needs an integer format".into()))?;
    if feedback.cols != layout.cols {
        return Err(Error::Codec(format!(
            "feedback for {} columns, the tensor has {}",
            feedback.cols, layout.cols
        )));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let factors = crate::codec::clip_factors(bits);
    let bytes = layout.format.code_bytes_per_block();
    let count = values.len() / layout.cols;
    let mut errors = vec![0f32; values.len()];
    let mut shift = vec![0f32; count * BLOCK];
    for &(first, n) in &feedback.runs {
        for b in (0..n).step_by(BLOCK) {
            let at = first + b;
            let c = &feedback.coefficients[at / BLOCK];
            let weight: [f32; BLOCK] = feedback.weights[at..at + BLOCK]
                .try_into()
                .unwrap_or([1.0; BLOCK]);
            // All rows before the next block: its coefficients are read from memory once.
            let len = b + BLOCK;
            if b > 0 {
                panel_strided((&errors[first..], layout.cols), (c, len), b, &mut shift);
            }
            for r in 0..count {
                let row = &values[r * layout.cols..(r + 1) * layout.cols];
                let error = &mut errors[r * layout.cols..(r + 1) * layout.cols];
                let mut x: [f32; BLOCK] = row[at..at + BLOCK].try_into().unwrap_or([0.0; BLOCK]);
                for k in 0..BLOCK {
                    x[k] += shift[k * count + r];
                }
                let code = weighted_block(&x, &weight, bits, layout.scale_exp, factors);
                let s = int_scale(code, layout.scale_exp);
                let mut q = [0i8; BLOCK];
                for k in 0..BLOCK {
                    let v = if s > 0.0 {
                        (x[k] / s).round_ties_even().clamp(-qmax, qmax)
                    } else {
                        0.0
                    };
                    q[k] = v as i8;
                    // The error of the stored weight, not of the shifted target.
                    let e = row[at + k] - v * s;
                    error[at + k] = e;
                    for j in k + 1..BLOCK {
                        x[j] += e * c[j * len + b + k];
                    }
                }
                let i = r * layout.code_row_stride + at / BLOCK * bytes;
                pack_int_block(&q, bits, &mut codes[i..i + bytes]);
                scales[r * layout.scale_row_stride + at / BLOCK] = code;
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn encode_rows_avx2(
    layout: &Layout,
    values: &[f32],
    feedback: &Feedback,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    encode_rows_body(layout, values, feedback, codes, scales)
}

/// Encodes whole rows. The instruction set changes the speed, not a bit: Rust neither fuses
/// nor reorders operations.
fn encode_rows(
    layout: &Layout,
    values: &[f32],
    feedback: &Feedback,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, which is all the function asks for.
        return unsafe { encode_rows_avx2(layout, values, feedback, codes, scales) };
    }
    encode_rows_body(layout, values, feedback, codes, scales)
}

/// Packs a matrix into an integer format with feedback.
pub fn pack(weight: &WeightView<'_>, format: PackFormat, feedback: &Feedback) -> Result<Planes> {
    let values = effective_weights(weight, PackFormat::Keep, ScaleSearch::Max)?;
    pack_values(&values, weight.shape(), format, feedback)
}

/// The same for given values of the matrix.
pub fn pack_values(
    values: &[f32],
    shape: &[usize],
    format: PackFormat,
    feedback: &Feedback,
) -> Result<Planes> {
    let max_abs = values
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f32, |m, v| m.max(v.abs()));
    let layout = Layout::new(format, shape)?.with_scale_exp(scale_exp_for(format, max_abs));
    if values.len() != layout.elements() || feedback.cols != layout.cols {
        return Err(Error::Codec("feedback: shapes do not match".into()));
    }
    let mut codes = vec![0u8; layout.code_len()];
    let mut scales = vec![0u8; layout.scale_len()];
    const ROWS: usize = 16;
    codes
        .par_chunks_mut(ROWS * layout.code_row_stride)
        .zip(scales.par_chunks_mut(ROWS * layout.scale_row_stride))
        .zip(values.par_chunks(ROWS * layout.cols))
        .try_for_each(|((codes, scales), values)| {
            turn();
            encode_rows(&layout, values, feedback, codes, scales)
        })?;
    Ok(Planes {
        codes,
        scales,
        layout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{PackFormat, scale_exp_for};

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn the_factor_multiplies_back() {
        let (n, rows) = (160, 400);
        let x = noise(n * rows, 5);
        let mut h = moments(&x, n, 0, n);
        let full = h.clone();
        upper_factor(&mut h, n).unwrap();
        for i in 0..n {
            for j in i..n {
                let s: f64 = (j..n).map(|k| h[i * n + k] * h[j * n + k]).sum();
                assert!((s - full[i * n + j]).abs() < 1e-9, "{i} {j}");
            }
        }
    }

    /// `cargo test --release -p moe-pack speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn speed() {
        let (cols, count, rows) = (3072, 5693, 4096);
        let x = noise(cols * count, 5);
        let t = std::time::Instant::now();
        let mut h = moments(&x, cols, 0, cols);
        let a = t.elapsed().as_secs_f64();
        (0..cols).for_each(|i| h[i * cols + i] += 0.01);
        upper_factor(&mut h, cols).unwrap();
        let b = t.elapsed().as_secs_f64();
        let f = Feedback::from_inputs(&x, cols, 0.1, cols).unwrap();
        let w = noise(rows * cols, 3);
        let t = std::time::Instant::now();
        let p = pack_values(&w, &[rows, cols], PackFormat::Int5, &f).unwrap();
        eprintln!(
            "moments {a:.2} s, factor {:.2} s, {rows} rows {:.2} s, {}",
            b - a,
            t.elapsed().as_secs_f64(),
            crate::Digest::of(&p.codes)
        );
    }

    #[test]
    fn feedback_lowers_the_error_of_products_with_new_inputs() {
        let (cols, rank, count) = (256, 24, 2000);
        let mix = noise(cols * rank, 9);
        let inputs = |seed| {
            let z = noise(count * rank, seed);
            let own = noise(count * cols, seed + 1);
            let mut x = vec![0f32; count * cols];
            for r in 0..count {
                for c in 0..cols {
                    let s: f32 = (0..rank).map(|k| z[r * rank + k] * mix[k * cols + c]).sum();
                    x[r * cols + c] = s + 0.1 * own[r * cols + c];
                }
            }
            x
        };
        let (fit, test) = (inputs(11), inputs(77));
        let rows = 40;
        let w = noise(rows * cols, 3);
        let max = w.iter().fold(0f32, |m, v| m.max(v.abs()));
        let layout = Layout::new(PackFormat::Int4, &[rows, cols])
            .unwrap()
            .with_scale_exp(scale_exp_for(PackFormat::Int4, max));
        let error = |v: &[f32]| -> f64 {
            let mut s = 0f64;
            for x in test.chunks_exact(cols) {
                for r in 0..rows {
                    let d: f32 = (0..cols)
                        .map(|c| (v[r * cols + c] - w[r * cols + c]) * x[c])
                        .sum();
                    s += f64::from(d * d);
                }
            }
            s
        };
        let decode = |codes: &[u8], scales: &[u8]| {
            crate::codec::decode_tensor(&layout, codes, scales).unwrap()
        };
        let (mut codes, mut scales) = (vec![0; layout.code_len()], vec![0; layout.scale_len()]);
        crate::codec::encode_rows(
            &layout,
            &w,
            None,
            crate::ScaleSearch::MinSquaredError,
            &mut codes,
            &mut scales,
        )
        .unwrap();
        let plain = error(&decode(&codes, &scales));
        for (run, share) in [(cols, 0.5), (64, 0.9)] {
            let f = Feedback::from_inputs(&fit, cols, 0.1, run).unwrap();
            encode_rows(&layout, &w, &f, &mut codes, &mut scales).unwrap();
            let with = error(&decode(&codes, &scales));
            assert!(with < share * plain, "run {run}: {with} against {plain}");
        }
    }
}
