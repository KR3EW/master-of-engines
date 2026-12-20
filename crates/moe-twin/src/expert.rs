//! Routed experts: the block shape, the weights in the engine's storage
//! layout, and the scalar twin of the expert block.
//!
//! Engine layout of one expert record (32-bit words, same size as shipped):
//!
//! 1. `w1` (hidden x latent), row-major: per row the MXFP4 codes followed by
//!    that row's scale bytes;
//! 2. `w2` (latent x hidden) codes, **column-major by intermediate value**:
//!    per hidden unit `c` the codes of all output elements;
//! 3. `w2` scales: per block of 32 hidden units one byte per output element.
//!
//! The reordering of `w2` is a pure permutation of codes and scale bytes
//! (lossless, see `from_record`).

use crate::error::{Error, Result};
use crate::format::{WeightFormat, tolerance};
use crate::mathfn;
use crate::numeric::{e2m1, e8m0, nibbles};

/// Shape of a routed-expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertShape {
    /// Latent width `L` (768 in Mistral 5 Nano; multiple of 32).
    pub latent: u32,
    /// Expert hidden width (4096; multiple of 32).
    pub hidden: u32,
    /// Experts chosen per row (10).
    pub top_k: u32,
}

impl ExpertShape {
    /// Words of one `w1` row record (MXFP4 codes plus E8M0 scales).
    pub fn w1_row_words(&self) -> u32 {
        WeightFormat::MXFP4.row_words(self.latent)
    }
    /// Word offset of the column-major `w2` codes inside an expert record.
    pub fn w2_code_offset(&self) -> u32 {
        self.hidden * self.w1_row_words()
    }
    /// Words of one `w2` column (`latent` 4-bit codes).
    pub fn w2_col_words(&self) -> u32 {
        self.latent / 8
    }
    /// Word offset of the `w2` scales inside an expert record.
    pub fn w2_scale_offset(&self) -> u32 {
        self.w2_code_offset() + self.hidden * self.w2_col_words()
    }
    /// Words of the scales of one 32-column block of `w2` (one byte per output row).
    pub fn w2_scale_block_words(&self) -> u32 {
        self.latent / 4
    }
    /// Words of one expert record.
    pub fn record_words(&self) -> u32 {
        self.w2_scale_offset() + self.hidden / 32 * self.w2_scale_block_words()
    }
    /// Mask words per item (one bit per hidden unit).
    pub fn mask_words(&self) -> u32 {
        self.hidden / 32
    }
    /// Checks the sizes the kernels support.
    pub fn check(&self) -> Result<()> {
        if !self.latent.is_multiple_of(32)
            || !self.hidden.is_multiple_of(32)
            || self.latent == 0
            || self.hidden == 0
        {
            return Err(Error::Plan("expert widths must be multiples of 32".into()));
        }
        if !(1..=32).contains(&self.top_k) {
            return Err(Error::Plan("top_k must be in 1..=32".into()));
        }
        Ok(())
    }
    /// Short form used in kernel keys.
    pub fn name(&self) -> String {
        format!("l{}-h{}-k{}", self.latent, self.hidden, self.top_k)
    }
}

/// Largest E8M0 scale byte an expert may carry (see `from_shipped`).
pub const MAX_SCALE_CODE: u8 = 252;

/// One expert as element codes (one 4-bit code per byte) and scale bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertWeights {
    /// Shape of the block.
    pub shape: ExpertShape,
    /// `w1` codes, `hidden * latent`, row-major.
    pub w1_codes: Vec<u8>,
    /// `w1` scale bytes, `hidden * latent / 32`.
    pub w1_scales: Vec<u8>,
    /// `w2` codes, `latent * hidden`, row-major.
    pub w2_codes: Vec<u8>,
    /// `w2` scale bytes, `latent * hidden / 32`.
    pub w2_scales: Vec<u8>,
}

fn unpack_nibbles(packed: &[u8]) -> Vec<u8> {
    packed
        .iter()
        .flat_map(|b| {
            let (even, odd) = nibbles(*b);
            [even, odd]
        })
        .collect()
}

impl ExpertWeights {
    /// Builds an expert from the shipped tensors: `w1` and `w2` packed two
    /// codes per byte (even column in the low nibble) plus their scales.
    pub fn from_shipped(
        shape: ExpertShape,
        w1: &[u8],
        w1_scales: &[u8],
        w2: &[u8],
        w2_scales: &[u8],
    ) -> Result<ExpertWeights> {
        let (l, h) = (shape.latent as usize, shape.hidden as usize);
        if w1.len() != h * l / 2
            || w2.len() != h * l / 2
            || w1_scales.len() != h * l / 32
            || w2_scales.len() != l * h / 32
        {
            return Err(Error::Range(
                "expert tensors do not match the block shape".into(),
            ));
        }
        // Largest element is 6 * 2^(e - 127); above e = 252 it leaves the
        // range of f32. Zero times infinity would be NaN in the dense
        // down-projection and nothing in the skipping one, so such scales
        // (and the NaN code 255) are refused here, once, at load time.
        if let Some(bad) = w1_scales
            .iter()
            .chain(w2_scales)
            .find(|s| **s > MAX_SCALE_CODE)
        {
            return Err(Error::Range(format!(
                "expert scale byte {bad} is above {MAX_SCALE_CODE}: weights would not be finite in f32"
            )));
        }
        Ok(ExpertWeights {
            shape,
            w1_codes: unpack_nibbles(w1),
            w1_scales: w1_scales.to_vec(),
            w2_codes: unpack_nibbles(w2),
            w2_scales: w2_scales.to_vec(),
        })
    }

    /// The expert record in the engine layout.
    pub fn record(&self) -> Vec<u32> {
        let s = &self.shape;
        let (l, h) = (s.latent as usize, s.hidden as usize);
        let mut rec = vec![0u32; s.record_words() as usize];
        let row_words = s.w1_row_words() as usize;
        let code_words = l / 8;
        for r in 0..h {
            let row = &mut rec[r * row_words..(r + 1) * row_words];
            for c in 0..l {
                row[c / 8] |= u32::from(self.w1_codes[r * l + c] & 15) << ((c % 8) * 4);
            }
            for k in 0..l / 32 {
                row[code_words + k / 4] |=
                    u32::from(self.w1_scales[r * (l / 32) + k]) << ((k % 4) * 8);
            }
        }
        let codes = s.w2_code_offset() as usize;
        let col_words = s.w2_col_words() as usize;
        for c in 0..h {
            let col = &mut rec[codes + c * col_words..codes + (c + 1) * col_words];
            for o in 0..l {
                col[o / 8] |= u32::from(self.w2_codes[o * h + c] & 15) << ((o % 8) * 4);
            }
        }
        let scales = s.w2_scale_offset() as usize;
        let sblk = s.w2_scale_block_words() as usize;
        for cb in 0..h / 32 {
            let blk = &mut rec[scales + cb * sblk..scales + (cb + 1) * sblk];
            for o in 0..l {
                blk[o / 4] |= u32::from(self.w2_scales[o * (h / 32) + cb]) << ((o % 4) * 8);
            }
        }
        rec
    }

    /// Inverse of [`ExpertWeights::record`].
    pub fn from_record(shape: ExpertShape, rec: &[u32]) -> Result<ExpertWeights> {
        if rec.len() != shape.record_words() as usize {
            return Err(Error::Range("expert record has the wrong size".into()));
        }
        let s = &shape;
        let (l, h) = (s.latent as usize, s.hidden as usize);
        let row_words = s.w1_row_words() as usize;
        let code_words = l / 8;
        let mut out = ExpertWeights {
            shape,
            w1_codes: vec![0; h * l],
            w1_scales: vec![0; h * l / 32],
            w2_codes: vec![0; l * h],
            w2_scales: vec![0; l * h / 32],
        };
        for r in 0..h {
            let row = &rec[r * row_words..(r + 1) * row_words];
            for c in 0..l {
                out.w1_codes[r * l + c] = ((row[c / 8] >> ((c % 8) * 4)) & 15) as u8;
            }
            for k in 0..l / 32 {
                out.w1_scales[r * (l / 32) + k] = (row[code_words + k / 4] >> ((k % 4) * 8)) as u8;
            }
        }
        let codes = s.w2_code_offset() as usize;
        let col_words = s.w2_col_words() as usize;
        let scales = s.w2_scale_offset() as usize;
        let sblk = s.w2_scale_block_words() as usize;
        for c in 0..h {
            let col = &rec[codes + c * col_words..codes + (c + 1) * col_words];
            for o in 0..l {
                out.w2_codes[o * h + c] = ((col[o / 8] >> ((o % 8) * 4)) & 15) as u8;
            }
        }
        for cb in 0..h / 32 {
            let blk = &rec[scales + cb * sblk..scales + (cb + 1) * sblk];
            for o in 0..l {
                out.w2_scales[o * (h / 32) + cb] = (blk[o / 4] >> ((o % 4) * 8)) as u8;
            }
        }
        Ok(out)
    }
}

/// Writes the engine record of one expert straight from the shipped tensors
/// (`w1`, `w2` packed two codes per byte, even element in the low nibble,
/// plus their scale bytes) into `out` (`shape.record_words()` words): the
/// same words as `ExpertWeights::from_shipped(..)?.record()`, without the
/// detour over one byte per code. `w1` rows are copied, `w2` is transposed
/// in tiles of 8 x 8 codes.
pub fn record_from_shipped(
    shape: ExpertShape,
    w1: &[u8],
    w1_scales: &[u8],
    w2: &[u8],
    w2_scales: &[u8],
    out: &mut [u32],
) -> Result<()> {
    let (l, h) = (shape.latent as usize, shape.hidden as usize);
    if w1.len() != h * l / 2
        || w2.len() != h * l / 2
        || w1_scales.len() != h * l / 32
        || w2_scales.len() != l * h / 32
        || out.len() != shape.record_words() as usize
    {
        return Err(Error::Range(
            "expert tensors do not match the block shape".into(),
        ));
    }
    if let Some(bad) = w1_scales
        .iter()
        .chain(w2_scales)
        .find(|s| **s > MAX_SCALE_CODE)
    {
        return Err(Error::Range(format!(
            "expert scale byte {bad} is above {MAX_SCALE_CODE}: weights would not be finite in f32"
        )));
    }
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    // w1: per row the codes (L/8 words, the shipped bytes) and the scale bytes.
    let row_words = shape.w1_row_words() as usize;
    let code_words = l / 8;
    let sblk = l / 32;
    for r in 0..h {
        let rec = &mut out[r * row_words..(r + 1) * row_words];
        let codes = &w1[r * l / 2..(r + 1) * l / 2];
        for (k, q) in codes.as_chunks::<4>().0.iter().enumerate() {
            rec[k] = u32::from_le_bytes(*q);
        }
        let scales = &w1_scales[r * sblk..(r + 1) * sblk];
        for w in rec[code_words..].iter_mut() {
            *w = 0;
        }
        for (k, b) in scales.iter().enumerate() {
            rec[code_words + k / 4] |= u32::from(*b) << ((k % 4) * 8);
        }
    }
    // w2 codes: column c holds the codes of all L outputs. Tiles of 8
    // outputs x 8 columns: one word per output row in, one per column out.
    let base = shape.w2_code_offset() as usize;
    let col_words = shape.w2_col_words() as usize;
    let row_bytes = h / 2;
    for o0 in (0..l).step_by(8) {
        for c0 in (0..h).step_by(8) {
            let mut rows = [0u32; 8];
            for (i, r) in rows.iter_mut().enumerate() {
                let at = (o0 + i) * row_bytes + c0 / 2;
                *r = word(&w2[at..at + 4]);
            }
            for j in 0..8 {
                let mut col = 0u32;
                for (i, r) in rows.iter().enumerate() {
                    col |= ((r >> (4 * j)) & 15) << (4 * i);
                }
                out[base + (c0 + j) * col_words + o0 / 8] = col;
            }
        }
    }
    // w2 scales: per block of 32 columns one byte per output.
    let scales = shape.w2_scale_offset() as usize;
    let sw = shape.w2_scale_block_words() as usize;
    let blocks = h / 32;
    for cb in 0..blocks {
        let blk = &mut out[scales + cb * sw..scales + (cb + 1) * sw];
        for (q, w) in blk.iter_mut().enumerate() {
            let mut v = 0u32;
            for k in 0..4 {
                let o = q * 4 + k;
                if o < l {
                    v |= u32::from(w2_scales[o * blocks + cb]) << (8 * k);
                }
            }
            *w = v;
        }
    }
    Ok(())
}

/// Clamp `c` of the expert activation the kernels are built for.
pub const EXPERT_CLAMP: f32 = 16.0;

/// The activation of the experts, `max(0, c * tanh(x / c))^2` with
/// `c = 16`, with the deterministic functions of [`crate::mathfn`] (what the
/// up-projection kernel computes).
pub fn act(x: f32) -> f32 {
    mathfn::act(x, EXPERT_CLAMP, 1.0 / EXPERT_CLAMP)
}

/// Reference result of an expert block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockReference {
    /// Output, `live * latent`.
    pub y: Vec<f32>,
    /// Allowed absolute deviation per output value.
    pub tol: Vec<f64>,
    /// Columns of `w2` a zero-skipping kernel reads: per item (an expert and
    /// all rows that chose it) the hidden units that are non-zero in any row.
    pub columns_read: u64,
    /// Blocks of 32 columns with at least one such column.
    pub blocks_read: u64,
    /// Number of items (distinct experts over all live rows).
    pub items: u32,
    /// Share of intermediate values that are exactly zero, over all (row, expert).
    pub zero_fraction: f64,
}

/// Scalar reference of the expert block for `live` rows.
///
/// `x` is `live * latent`; `sel` and `weights` are `live * top_k`. Sums follow
/// the kernels' order of operations in `f32`, and the activation is the
/// deterministic one of the kernel, so on a device that honours `precise`
/// the values are bit-identical. The tolerance is kept for devices that do
/// not: it propagates the summation error (see [`tolerance`]), an allowance
/// of `1e-5` absolute plus `1e-6` relative on `16 * tanh`, and their growth
/// through the square and the two following sums.
pub fn block_reference(
    experts: &[ExpertWeights],
    x: &[f32],
    sel: &[u32],
    weights: &[f32],
    live: usize,
) -> BlockReference {
    let shape = experts[0].shape;
    let (l, h, k) = (
        shape.latent as usize,
        shape.hidden as usize,
        shape.top_k as usize,
    );
    let value: Vec<f32> = (0..16).map(e2m1).collect();
    let scale: Vec<f32> = (0..=255u8).map(e8m0).collect();
    let mut y = vec![0f32; live * l];
    let mut tol = vec![0f64; live * l];
    let mut ymag = vec![0f64; live * l];
    let mut union: std::collections::BTreeMap<u32, Vec<bool>> = std::collections::BTreeMap::new();
    let (mut zeros, mut total) = (0u64, 0u64);
    for n in 0..live {
        let xn = &x[n * l..(n + 1) * l];
        for ki in 0..k {
            let e = sel[n * k + ki];
            let w = weights[n * k + ki];
            let ex = &experts[e as usize];
            // Up-projection, activation.
            let mut hval = vec![0f32; h];
            let mut dh = vec![0f64; h];
            for r in 0..h {
                let (mut acc, mut mag) = (0f32, 0f64);
                for b in 0..l / 32 {
                    let sc = scale[ex.w1_scales[r * (l / 32) + b] as usize];
                    let mut t = [0f32; 4];
                    for j in 0..8 {
                        for (i, ti) in t.iter_mut().enumerate() {
                            let c = b * 32 + j * 4 + i;
                            let v = value[ex.w1_codes[r * l + c] as usize];
                            *ti += v * xn[c];
                            mag += f64::from((v * sc * xn[c]).abs());
                        }
                    }
                    acc += sc * ((t[0] + t[1]) + (t[2] + t[3]));
                }
                let hv = act(acc);
                let v = f64::from(hv).sqrt();
                let dv = tolerance(l) * mag + 1e-5 + 1e-6 * v;
                dh[r] = 2.0 * v * dv + dv * dv;
                hval[r] = hv;
            }
            let u = union.entry(e).or_insert_with(|| vec![false; h]);
            for r in 0..h {
                u[r] |= hval[r] != 0.0;
            }
            zeros += hval.iter().filter(|v| **v == 0.0).count() as u64;
            total += h as u64;
            // Down-projection (columns in ascending order) and weighted sum.
            for o in 0..l {
                let (mut acc, mut mag, mut dz) = (0f32, 0f64, 0f64);
                for c in 0..h {
                    let wv = value[ex.w2_codes[o * h + c] as usize]
                        * scale[ex.w2_scales[o * (h / 32) + c / 32] as usize];
                    acc += hval[c] * wv;
                    mag += f64::from((hval[c] * wv).abs());
                    dz += f64::from(wv.abs()) * dh[c];
                }
                dz += tolerance(h) * mag;
                y[n * l + o] += w * acc;
                ymag[n * l + o] += f64::from((w * acc).abs());
                tol[n * l + o] += f64::from(w.abs()) * dz;
            }
        }
    }
    for (t, m) in tol.iter_mut().zip(&ymag) {
        *t += tolerance(k) * m + 1e-30;
    }
    let columns_read = union
        .values()
        .map(|u| u.iter().filter(|b| **b).count() as u64)
        .sum();
    let blocks_read = union
        .values()
        .map(|u| u.chunks(32).filter(|c| c.iter().any(|b| *b)).count() as u64)
        .sum();
    BlockReference {
        y,
        tol,
        columns_read,
        blocks_read,
        items: union.len() as u32,
        zero_fraction: zeros as f64 / total.max(1) as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(shape: ExpertShape, seed: u32) -> ExpertWeights {
        let (l, h) = (shape.latent as usize, shape.hidden as usize);
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as u8
        };
        ExpertWeights {
            shape,
            w1_codes: (0..h * l).map(|_| next() & 15).collect(),
            w1_scales: (0..h * l / 32).map(|_| 100 + next() % 40).collect(),
            w2_codes: (0..h * l).map(|_| next() & 15).collect(),
            w2_scales: (0..h * l / 32).map(|_| 100 + next() % 40).collect(),
        }
    }

    #[test]
    fn records_from_the_shipped_bytes_equal_the_plain_reordering() {
        for (l, h) in [(32usize, 64usize), (96, 160), (64, 32)] {
            let shape = ExpertShape {
                latent: l as u32,
                hidden: h as u32,
                top_k: 2,
            };
            let mut s = 7u32;
            let mut next = move || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 13) as u8
            };
            let w1: Vec<u8> = (0..h * l / 2).map(|_| next()).collect();
            let w2: Vec<u8> = (0..h * l / 2).map(|_| next()).collect();
            let s1: Vec<u8> = (0..h * l / 32).map(|_| 100 + next() % 40).collect();
            let s2: Vec<u8> = (0..h * l / 32).map(|_| 100 + next() % 40).collect();
            let want = ExpertWeights::from_shipped(shape, &w1, &s1, &w2, &s2)
                .unwrap()
                .record();
            let mut got = vec![0xdead_beef; shape.record_words() as usize];
            record_from_shipped(shape, &w1, &s1, &w2, &s2, &mut got).unwrap();
            assert_eq!(got, want, "l {l} h {h}");
            let mut bad = s2.clone();
            bad[0] = 253;
            assert!(record_from_shipped(shape, &w1, &s1, &w2, &bad, &mut got).is_err());
        }
    }

    #[test]
    fn reordering_the_down_matrix_is_lossless() {
        let shape = ExpertShape {
            latent: 96,
            hidden: 160,
            top_k: 2,
        };
        let e = sample(shape, 3);
        let rec = e.record();
        assert_eq!(rec.len(), shape.record_words() as usize);
        assert_eq!(ExpertWeights::from_record(shape, &rec).unwrap(), e);
    }

    #[test]
    fn shipped_bytes_are_accepted_and_nan_scales_refused() {
        let shape = ExpertShape {
            latent: 32,
            hidden: 64,
            top_k: 1,
        };
        let w: Vec<u8> = (0..32 * 64 / 2).map(|i| (i * 7) as u8).collect();
        let s = vec![127u8; 64];
        let e = ExpertWeights::from_shipped(shape, &w, &s, &w, &s).unwrap();
        // Even column in the low nibble.
        assert_eq!(e.w1_codes[0], w[0] & 15);
        assert_eq!(e.w1_codes[1], w[0] >> 4);
        // The w1 part of the record is the shipped byte stream plus scales.
        let rec = e.record();
        let first = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        assert_eq!(rec[0], first);
        for code in [255u8, 253] {
            let mut bad = s.clone();
            bad[5] = code;
            assert!(ExpertWeights::from_shipped(shape, &w, &bad, &w, &s).is_err());
            assert!(ExpertWeights::from_shipped(shape, &w, &s, &w, &bad).is_err());
        }
        // The largest accepted scale still gives finite weights.
        assert!((6.0 * e8m0(MAX_SCALE_CODE)).is_finite());
        assert!(!(6.0 * e8m0(MAX_SCALE_CODE + 1)).is_finite());
        assert!(ExpertWeights::from_shipped(shape, &w[1..], &s, &w, &s).is_err());
    }

    /// Not a check: prints how long the reordering of one real expert takes.
    /// `cargo test -p moe-vk --release --lib -- --ignored --nocapture reorder`
    #[test]
    #[ignore = "timing only"]
    fn reorder_timing_of_one_real_expert() {
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let e = sample(shape, 9);
        let t = std::time::Instant::now();
        let rec = e.record();
        eprintln!(
            "record of one 768/4096 expert ({} bytes): {:.1} ms",
            rec.len() * 4,
            t.elapsed().as_secs_f64() * 1e3
        );
        let pack =
            |codes: &[u8]| -> Vec<u8> { codes.chunks(2).map(|p| p[0] | (p[1] << 4)).collect() };
        let (w1, w2) = (pack(&e.w1_codes), pack(&e.w2_codes));
        let mut out = vec![0u32; rec.len()];
        let t = std::time::Instant::now();
        record_from_shipped(shape, &w1, &e.w1_scales, &w2, &e.w2_scales, &mut out).unwrap();
        eprintln!(
            "record_from_shipped of the same expert: {:.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        assert_eq!(out, rec);
    }

    #[test]
    fn activation_is_zero_for_non_positive_input_and_clamped() {
        assert_eq!(act(-3.0), 0.0);
        assert_eq!(act(0.0), 0.0);
        assert!((act(1.0) - 0.9974).abs() < 1e-3);
        assert!(act(1e6) <= 256.0);
    }
}
