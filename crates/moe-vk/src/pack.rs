//! Packed matrices in the storage scheme of the kernels, and the scalar CPU
//! reference of the dense product.
//!
//! Storage scheme (all formats): a matrix row is one record of 32-bit words:
//! for every block of 32 columns `bits` words holding the 32 element codes
//! LSB-first, followed by the block scales of that row. Element values are
//! decoded with `moe-format`, never with a copy of the kernel's decoder.

use crate::error::{Error, Result};
use crate::kernelgen::{Code, RowPlan, Scale, WeightFormat};
use moe_format::numeric::{bf16, e8m0, fp8, mxfp4};

/// Block scales of a matrix, one per (row, 32 columns).
#[derive(Debug, Clone, PartialEq)]
pub enum ScaleData {
    /// No scales.
    None,
    /// E8M0 exponent bytes.
    E8m0(Vec<u8>),
    /// `f32` scales.
    F32(Vec<f32>),
}

/// A matrix packed into row records.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedMatrix {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns.
    pub cols: u32,
    /// Row records, `rows * format.row_words(cols)` words.
    pub words: Vec<u32>,
}

impl PackedMatrix {
    /// Packs element codes (one raw code per element, row-major) and scales.
    pub fn pack(
        format: WeightFormat,
        rows: u32,
        cols: u32,
        codes: &[u16],
        scales: &ScaleData,
    ) -> Result<PackedMatrix> {
        let nblk = (cols / 32) as usize;
        if !cols.is_multiple_of(32) || codes.len() != rows as usize * cols as usize {
            return Err(Error::Range(
                "pack: columns must be a multiple of 32 and codes rows x cols".into(),
            ));
        }
        let scale_ok = match (format.scale, scales) {
            (Scale::None, ScaleData::None) => true,
            (Scale::E8m0, ScaleData::E8m0(s)) => s.len() == rows as usize * nblk,
            (Scale::F32, ScaleData::F32(s)) => s.len() == rows as usize * nblk,
            _ => false,
        };
        if !scale_ok {
            return Err(Error::Range("pack: scales do not match the format".into()));
        }
        let bits = format.bits() as usize;
        let row_words = format.row_words(cols) as usize;
        let code_words = format.code_words(cols) as usize;
        let mask = (1u64 << bits) - 1;
        let mut words = vec![0u32; rows as usize * row_words];
        for r in 0..rows as usize {
            let rec = &mut words[r * row_words..(r + 1) * row_words];
            for k in 0..nblk {
                for i in 0..32 {
                    let code = u64::from(codes[r * cols as usize + k * 32 + i]) & mask;
                    let p = i * bits;
                    let (w, s) = (k * bits + p / 32, p % 32);
                    rec[w] |= (code << s) as u32;
                    if s + bits > 32 {
                        rec[w + 1] |= (code >> (32 - s)) as u32;
                    }
                }
                match scales {
                    ScaleData::None => {}
                    ScaleData::E8m0(s) => {
                        rec[code_words + k / 4] |= u32::from(s[r * nblk + k]) << ((k % 4) * 8);
                    }
                    ScaleData::F32(s) => rec[code_words + k] = s[r * nblk + k].to_bits(),
                }
            }
        }
        Ok(PackedMatrix {
            format,
            rows,
            cols,
            words,
        })
    }

    /// The row records as bytes (what is uploaded).
    pub fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Bytes of one row record.
    pub fn row_bytes(&self) -> u64 {
        u64::from(self.format.row_words(self.cols)) * 4
    }

    fn raw_code(&self, row: usize, col: usize) -> u32 {
        let bits = self.format.bits() as usize;
        let rec = &self.words[row * self.format.row_words(self.cols) as usize..];
        let p = (col % 32) * bits;
        let (w, s) = ((col / 32) * bits + p / 32, p % 32);
        let mut v = u64::from(rec[w]) >> s;
        if s + bits > 32 {
            v |= u64::from(rec[w + 1]) << (32 - s);
        }
        (v & ((1u64 << bits) - 1)) as u32
    }

    /// Unscaled value of an element, decoded with `moe-format`.
    pub fn element(&self, row: usize, col: usize) -> f32 {
        let c = self.raw_code(row, col);
        match self.format.code {
            Code::Fp8 => fp8::e4m3_to_f32(c as u8),
            Code::Mxfp4 => mxfp4::e2m1_to_f32(c as u8),
            Code::Bf16 => bf16::to_f32(c as u16),
            Code::Int(b) => {
                let shift = 32 - u32::from(b);
                (((c << shift) as i32) >> shift) as f32
            }
        }
    }

    /// Scale of block `block` of `row`.
    pub fn scale(&self, row: usize, block: usize) -> f32 {
        let rec = &self.words[row * self.format.row_words(self.cols) as usize..];
        let cw = self.format.code_words(self.cols) as usize;
        match self.format.scale {
            Scale::None => 1.0,
            Scale::E8m0 => e8m0::to_f32(((rec[cw + block / 4] >> ((block % 4) * 8)) & 255) as u8),
            Scale::F32 => f32::from_bits(rec[cw + block]),
        }
    }
}

/// Result of a reference computation: values and, per value, the sum of the
/// magnitudes of all terms (the scale for the comparison tolerance).
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    /// Reference values in `f32`, computed in the kernel's order of operations.
    pub values: Vec<f32>,
    /// Sum of `|term|` per value, in `f64`.
    pub magnitude: Vec<f64>,
}

/// Relative tolerance of the comparison against the reference, as a factor
/// on the magnitude sum.
///
/// The reference follows the kernel's order of operations in `f32`, so on a
/// driver that honours `precise` the results agree bit for bit. A driver may
/// still contract a multiply-add or use its own reduction inside a vector
/// operation; the worst case for a sum of `n` products is about `n` rounding
/// errors of `2^-24` each relative to the magnitude sum. With `n` up to 4096
/// that is `2.4e-4`; a wrong binding, offset or decoder produces errors of
/// the order of the magnitude sum divided by `sqrt(n)`, far above it.
pub fn tolerance(terms: usize) -> f64 {
    terms.max(64) as f64 * 2.0f64.powi(-24)
}

/// Scalar reference of the dense product for `live` activation rows
/// (`x` is `live * cols`, the result `live * rows`, row-major by activation row).
pub fn dense_reference(m: &PackedMatrix, plan: RowPlan, x: &[f32], live: usize) -> Reference {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let nblk = cols / 32;
    let lpr = plan.lanes_per_row() as usize;
    let mut values = vec![0f32; live * rows];
    let mut magnitude = vec![0f64; live * rows];
    for n in 0..live {
        let xn = &x[n * cols..(n + 1) * cols];
        for r in 0..rows {
            let mut slots = vec![0f32; lpr];
            let mut mag = 0f64;
            for (q, slot) in slots.iter_mut().enumerate() {
                let mut acc = 0f32;
                let mut k = q;
                while k < nblk {
                    let sc = m.scale(r, k);
                    let mut t = [0f32; 4];
                    for j in 0..8 {
                        for (i, ti) in t.iter_mut().enumerate() {
                            let c = k * 32 + j * 4 + i;
                            let v = m.element(r, c);
                            *ti += v * xn[c];
                            mag += (f64::from(v) * f64::from(sc) * f64::from(xn[c])).abs();
                        }
                    }
                    acc += sc * ((t[0] + t[1]) + (t[2] + t[3]));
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
            values[n * rows + r] = slots[0];
            magnitude[n * rows + r] = mag;
        }
    }
    Reference { values, magnitude }
}

/// Outcome of comparing device values against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    /// Values compared.
    pub count: usize,
    /// Values that are bit-identical.
    pub bit_equal: usize,
    /// Largest `|got - want| / magnitude`.
    pub max_rel: f64,
    /// Values outside the tolerance.
    pub failures: usize,
}

/// Compares device values with a reference under `tol * magnitude`.
pub fn compare(got: &[f32], want: &Reference, tol: f64) -> Comparison {
    let mut c = Comparison {
        count: got.len(),
        bit_equal: 0,
        max_rel: 0.0,
        failures: usize::from(got.len() != want.values.len()),
    };
    for ((g, w), mag) in got.iter().zip(&want.values).zip(&want.magnitude) {
        if g.to_bits() == w.to_bits() {
            c.bit_equal += 1;
            continue;
        }
        let diff = (f64::from(*g) - f64::from(*w)).abs();
        let rel = diff / mag.max(f64::MIN_POSITIVE);
        if diff.is_nan() || diff > tol * mag {
            c.failures += 1;
        }
        if rel.is_finite() {
            c.max_rel = c.max_rel.max(rel);
        } else {
            c.max_rel = f64::INFINITY;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_round_trips_every_width() {
        for format in [
            WeightFormat::FP8,
            WeightFormat::int(8),
            WeightFormat::int(6),
            WeightFormat::int(5),
            WeightFormat::int(4),
            WeightFormat::MXFP4,
            WeightFormat::BF16,
        ] {
            let (rows, cols) = (3u32, 96u32);
            let bits = format.bits();
            let codes: Vec<u16> = (0..rows * cols)
                .map(|i| ((i.wrapping_mul(2654435761) >> 7) & ((1 << bits) - 1)) as u16)
                .collect();
            let nblk = (rows * cols / 32) as usize;
            let scales = match format.scale {
                Scale::None => ScaleData::None,
                Scale::E8m0 => ScaleData::E8m0((0..nblk).map(|i| 120 + (i % 5) as u8).collect()),
                Scale::F32 => ScaleData::F32((0..nblk).map(|i| 0.01 + i as f32 * 0.003).collect()),
            };
            let m = PackedMatrix::pack(format, rows, cols, &codes, &scales).unwrap();
            assert_eq!(m.words.len(), (rows * format.row_words(cols)) as usize);
            for r in 0..rows as usize {
                for c in 0..cols as usize {
                    assert_eq!(
                        m.raw_code(r, c),
                        u32::from(codes[r * cols as usize + c]),
                        "{} r{r} c{c}",
                        format.name()
                    );
                }
            }
            if let ScaleData::E8m0(s) = &scales {
                assert_eq!(m.scale(2, 1), e8m0::to_f32(s[2 * 3 + 1]));
            }
        }
    }

    #[test]
    fn integer_elements_are_sign_extended() {
        let codes = vec![0b11111u16; 32];
        let m = PackedMatrix::pack(
            WeightFormat::int(5),
            1,
            32,
            &codes,
            &ScaleData::F32(vec![1.0]),
        )
        .unwrap();
        assert_eq!(m.element(0, 31), -1.0);
    }

    #[test]
    fn mxfp4_layout_matches_the_shipped_bytes() {
        // Shipped: two codes per byte, even column in the low nibble.
        let codes: Vec<u16> = (0..32).map(|i| (i % 16) as u16).collect();
        let m = PackedMatrix::pack(
            WeightFormat::MXFP4,
            1,
            32,
            &codes,
            &ScaleData::E8m0(vec![127]),
        )
        .unwrap();
        let bytes = m.bytes();
        let mut decoded = vec![0f32; 32];
        mxfp4::decode(&bytes[..16], &[127], &mut decoded).unwrap();
        for (c, d) in decoded.iter().enumerate() {
            assert_eq!(m.element(0, c).to_bits(), d.to_bits());
        }
    }
}
