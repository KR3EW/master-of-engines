//! The output head: scalar twin of the logit kernel.

use crate::error::{Error, Result};
use crate::format::{PackedMatrix, WeightFormat};

/// Lanes that share one row of the output matrix in the logit kernel (part
/// of the summation order).
pub const LANES_PER_ROW: u32 = 8;

/// A matrix of bfloat16 values decoded to `f32` (row-major).
pub fn decode_bf16(m: &PackedMatrix) -> Result<Vec<f32>> {
    if m.format != WeightFormat::BF16 {
        return Err(Error::Range("head: the exact matrix must be BF16".into()));
    }
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let rw = m.format.row_words(m.cols) as usize;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let rec = &m.words[r * rw..(r + 1) * rw];
        for c in 0..cols {
            let w = rec[c / 2];
            out.push(f32::from_bits(((w >> (16 * (c % 2))) & 0xffff) << 16));
        }
    }
    Ok(out)
}

/// Host twin of the logit kernel: the output matrix decoded once, logits in
/// the kernel's order of summation.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadRef {
    values: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl HeadRef {
    /// Decodes a BF16 matrix.
    pub fn new(m: &PackedMatrix) -> Result<HeadRef> {
        Ok(HeadRef {
            values: decode_bf16(m)?,
            rows: m.rows as usize,
            cols: m.cols as usize,
        })
    }

    /// The logit of one token.
    pub fn logit(&self, token: usize, h: &[f32]) -> f32 {
        let w = &self.values[token * self.cols..(token + 1) * self.cols];
        let lpr = LANES_PER_ROW as usize;
        let mut lanes = [0f32; LANES_PER_ROW as usize];
        for k in 0..self.cols / 32 {
            let mut t = [0f32; 4];
            for j in 0..8 {
                for (i, ti) in t.iter_mut().enumerate() {
                    let c = k * 32 + j * 4 + i;
                    *ti += w[c] * h[c];
                }
            }
            lanes[k % lpr] += 1.0 * ((t[0] + t[1]) + (t[2] + t[3]));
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

    /// All logits of one hidden state.
    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        (0..self.rows).map(|t| self.logit(t, h)).collect()
    }
}
