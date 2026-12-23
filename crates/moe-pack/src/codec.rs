//! Encoders and decoders of the block formats.
//!
//! All functions work on whole rows: `values` holds `rows * cols` elements row-major, the code
//! and scale planes hold `rows` rows with the strides of the [`Layout`]. Padding bytes are zero.
//!
//! # Formats
//!
//! **`fp8-e4m3`** (vendor grid). Code plane: one E4M3 byte per element. Scale plane: one E8M0
//! byte per block. `value = E4M3(code) * 2^(scale - 127)`. The encoder does exactly what the
//! model specification describes for loading: divide by the block scale that ships with the
//! checkpoint, saturate at ±448, round to the nearest E4M3 value, ties to the even mantissa.
//!
//! **`int8`, `int6`, `int5`, `int4`**. Code plane: per block `32 * bits` bits, that is `bits`
//! little-endian 32-bit words; element `i` occupies the bits `i * bits .. (i + 1) * bits` of the
//! block (bit 0 is the lowest bit of the first byte) as a two's complement integer `q`. Scale
//! plane: one byte `c` per block, a small float with a 4-bit exponent and a 4-bit mantissa:
//! `s = (16 + (c & 15)) * 2^(scale_exp + (c >> 4))`, where `scale_exp` is one integer per
//! tensor ([`Layout::scale_exp`]). `value = q * s`; the product is exact in `f32`. The encoder
//! emits `|q| <= 2^(bits-1) - 1`.
//!
//! **`mxfp4`**. Code plane: two E2M1 codes per byte, the element with the even index in the low
//! nibble. Scale plane: one E8M0 byte per block. Identical to the format of the routed experts.

use std::sync::OnceLock;

use moe_format::numeric::{e8m0, fp8, mxfp4};
use serde::{Deserialize, Serialize};

use crate::blocks;
use crate::error::{Error, Result};
use crate::format::{BLOCK, Layout, PackFormat, SCALE_EXP_RANGE, exponent_of};

/// Revision of the encoders. Part of every cache key: bump it whenever an encoder may produce
/// different bytes for the same input.
///
/// Revision 2: the integer formats carry an 8-bit block scale instead of a BF16 one.
pub const CODEC_REVISION: u32 = 2;

/// The block scale of the integer formats for the scale code `code` of a tensor with the
/// exponent offset `scale_exp`: `(16 + (code & 15)) * 2^(scale_exp + (code >> 4))`.
///
/// For offsets in [`SCALE_EXP_RANGE`] the result is finite; it is exact unless it falls below
/// the normal range of `f32`.
#[inline]
pub fn int_scale(code: u8, scale_exp: i32) -> f32 {
    let mantissa = (16 + (code & 15)) as f64;
    (mantissa * 2f64.powi(scale_exp + (code >> 4) as i32)) as f32
}

/// The scale code whose scale is nearest to `scale` (`up = false`) or the smallest one that is
/// not below it (`up = true`), saturating at both ends of the grid.
pub(crate) fn scale_code(scale: f64, scale_exp: i32, up: bool) -> u8 {
    // In units of 2^scale_exp the grid runs from 16 to 31 * 2^15.
    let units = scale / 2f64.powi(scale_exp);
    if units.is_nan() || units <= 16.0 {
        return 0;
    }
    let exponent = (exponent_of(units) - 4).clamp(0, 15);
    let mantissa = units / 2f64.powi(exponent);
    let mantissa = if up {
        mantissa.ceil()
    } else {
        mantissa.round_ties_even()
    };
    // A mantissa of 32 carries into the next exponent by itself: e * 16 + 16.
    let code = exponent as i64 * 16 + (mantissa.min(1e6) as i64 - 16);
    code.clamp(0, 255) as u8
}

/// How the block scale of the integer formats and of MXFP4 is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleSearch {
    /// Smallest squared error of the block among a fixed set of candidate scales. Never worse
    /// than [`ScaleSearch::Max`], which is always one of the candidates.
    #[default]
    #[serde(rename = "mse")]
    MinSquaredError,
    /// The scale that maps the largest magnitude of the block to the largest code.
    #[serde(rename = "max")]
    Max,
    /// Rounding with error feedback ([`crate::feedback`]) for the matrices whose inputs are
    /// known, [`ScaleSearch::MinSquaredError`] for the others. The number is the revision of
    /// the method and of the texts the inputs come from: another one is another file.
    #[serde(rename = "feedback-2")]
    Feedback,
}

impl ScaleSearch {
    /// Stable label used in recipes.
    pub fn label(self) -> &'static str {
        match self {
            ScaleSearch::MinSquaredError => "mse",
            ScaleSearch::Max => "max",
            ScaleSearch::Feedback => "feedback-2",
        }
    }
}

fn length_error(what: &str, expected: usize, actual: usize) -> Error {
    Error::Codec(format!("{what}: expected {expected}, found {actual}"))
}

/// Number of rows held by a buffer of `len` items when one row has `per_row` items.
fn rows_of(what: &str, len: usize, per_row: usize) -> Result<usize> {
    if per_row == 0 {
        return if len == 0 {
            Ok(0)
        } else {
            Err(length_error(what, 0, len))
        };
    }
    if len.is_multiple_of(per_row) {
        Ok(len / per_row)
    } else {
        Err(length_error(what, len.next_multiple_of(per_row), len))
    }
}

/// Encodes whole rows.
///
/// - `values`: `rows * layout.cols` finite values;
/// - `grid_scales`: for [`PackFormat::Fp8E4m3`] the `rows * layout.blocks_per_row` block scales
///   from the checkpoint (each a power of two); ignored by the other formats;
/// - `codes`, `scales`: `rows * layout.code_row_stride` and `rows * layout.scale_row_stride`
///   bytes, overwritten completely.
pub fn encode_rows(
    layout: &Layout,
    values: &[f32],
    grid_scales: Option<&[f32]>,
    search: ScaleSearch,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    let rows = rows_of("values", values.len(), layout.cols)?;
    if codes.len() != rows * layout.code_row_stride {
        return Err(length_error(
            "code plane bytes",
            rows * layout.code_row_stride,
            codes.len(),
        ));
    }
    if scales.len() != rows * layout.scale_row_stride {
        return Err(length_error(
            "scale plane bytes",
            rows * layout.scale_row_stride,
            scales.len(),
        ));
    }
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(Error::Codec(format!(
            "value {index} is not finite ({})",
            values[index]
        )));
    }
    codes.fill(0);
    scales.fill(0);
    if rows == 0 {
        return Ok(());
    }
    match layout.format {
        PackFormat::Keep => Err(Error::Codec("format `keep` cannot be encoded".to_string())),
        PackFormat::Fp8E4m3 => encode_fp8_rows(layout, values, grid_scales, codes, scales),
        PackFormat::Mxfp4 => for_each_block(
            layout,
            values,
            codes,
            scales,
            |block, code_out, scale_out| {
                let (packed, scale) = encode_mxfp4_block(block, search)?;
                code_out.copy_from_slice(&packed);
                scale_out[0] = scale;
                Ok(())
            },
        ),
        PackFormat::Int8 | PackFormat::Int6 | PackFormat::Int5 | PackFormat::Int4 => {
            let bits = layout.format.code_bits();
            let scale_exp = layout.scale_exp;
            if !SCALE_EXP_RANGE.contains(&scale_exp) {
                return Err(Error::Codec(format!(
                    "scale exponent {scale_exp} is outside {SCALE_EXP_RANGE:?}"
                )));
            }
            let encoder = blocks::Encoder {
                grid: blocks::Grid::new(scale_exp),
                bits: bits as usize,
                factors: clip_factors(bits),
                search,
            };
            let rows = values
                .chunks_exact(layout.cols)
                .zip(codes.chunks_exact_mut(layout.code_row_stride))
                .zip(scales.chunks_exact_mut(layout.scale_row_stride));
            for ((row, codes), scales) in rows {
                encoder.row(row, codes, scales);
            }
            Ok(())
        }
    }
}

/// Calls `encode` for every block of every row with the zero-padded block values and the output
/// slices of the block in both planes.
fn for_each_block(
    layout: &Layout,
    values: &[f32],
    codes: &mut [u8],
    scales: &mut [u8],
    mut encode: impl FnMut(&[f32; BLOCK], &mut [u8], &mut [u8]) -> Result<()>,
) -> Result<()> {
    let code_block = layout.format.code_bytes_per_block();
    let scale_block = layout.format.scale_bytes_per_block();
    let rows = values
        .chunks_exact(layout.cols)
        .zip(codes.chunks_exact_mut(layout.code_row_stride))
        .zip(scales.chunks_exact_mut(layout.scale_row_stride));
    for ((row, code_row), scale_row) in rows {
        let blocks = row
            .chunks(BLOCK)
            .zip(code_row.chunks_exact_mut(code_block))
            .zip(scale_row.chunks_exact_mut(scale_block));
        for ((chunk, code_out), scale_out) in blocks {
            let mut block = [0f32; BLOCK];
            block[..chunk.len()].copy_from_slice(chunk);
            encode(&block, code_out, scale_out)?;
        }
    }
    Ok(())
}

fn encode_fp8_rows(
    layout: &Layout,
    values: &[f32],
    grid_scales: Option<&[f32]>,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    let Some(grid) = grid_scales else {
        return Err(Error::Codec(
            "fp8-e4m3 needs the block scales of the checkpoint".to_string(),
        ));
    };
    if !layout.cols.is_multiple_of(BLOCK) {
        return Err(Error::Codec(format!(
            "fp8-e4m3 needs a row length that is a multiple of {BLOCK}, found {}",
            layout.cols
        )));
    }
    let rows = values.len() / layout.cols;
    if grid.len() != rows * layout.blocks_per_row {
        return Err(length_error(
            "fp8 block scales",
            rows * layout.blocks_per_row,
            grid.len(),
        ));
    }
    let mut exponents = Vec::with_capacity(grid.len());
    for (index, &scale) in grid.iter().enumerate() {
        let code = e8m0::from_f32(scale).filter(|&code| code != e8m0::NAN);
        exponents.push(code.ok_or_else(|| {
            Error::Codec(format!(
                "fp8 block scale {index} is {scale}, not a power of two in the E8M0 range"
            ))
        })?);
    }
    // Division in f64 (exact for power-of-two scales), saturation at 448, ties to even.
    let all_codes = fp8::encode_blocks(values, grid, BLOCK)?;
    let rows = all_codes
        .chunks_exact(layout.cols)
        .zip(exponents.chunks_exact(layout.blocks_per_row))
        .zip(codes.chunks_exact_mut(layout.code_row_stride))
        .zip(scales.chunks_exact_mut(layout.scale_row_stride));
    for (((code_row, exponent_row), code_out), scale_out) in rows {
        code_out[..layout.cols].copy_from_slice(code_row);
        scale_out[..layout.blocks_per_row].copy_from_slice(exponent_row);
    }
    Ok(())
}

/// Candidate factors on the max scale, per bit width. Smaller factors clip the largest values of
/// a block in exchange for a finer grid for the rest.
pub(crate) fn clip_factors(bits: u32) -> &'static [f32] {
    match bits {
        8 => &[1.0, 0.98, 0.96],
        6 => &[1.0, 0.95, 0.9, 0.85, 0.8],
        5 => &[1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7],
        _ => &[1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6],
    }
}

#[cfg(test)]
#[inline]
fn quantize_int(block: &[f32; BLOCK], scale: f32, qmax: f32) -> [i8; BLOCK] {
    let mut q = [0i8; BLOCK];
    for (q, &x) in q.iter_mut().zip(block) {
        *q = (x / scale).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    q
}

#[cfg(test)]
#[inline]
fn int_error(block: &[f32; BLOCK], q: &[i8; BLOCK], scale: f32) -> f64 {
    let mut sum = 0f64;
    for (&q, &x) in q.iter().zip(block) {
        // The product is formed in f32, exactly as a decoder does.
        let diff = (q as f32 * scale) as f64 - x as f64;
        sum += diff * diff;
    }
    sum
}

/// The plain encoder, which says what [`crate::blocks`] has to give.
/// Encodes one block as integers of `bits` bits and returns them with the scale code.
#[cfg(test)]
fn encode_int_block(
    block: &[f32; BLOCK],
    bits: u32,
    search: ScaleSearch,
    scale_exp: i32,
) -> ([i8; BLOCK], u8) {
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let max_abs = block.iter().fold(0f32, |m, &x| m.max(x.abs()));
    if max_abs == 0.0 {
        return ([0; BLOCK], 0);
    }
    let mut best: Option<(f64, [i8; BLOCK], u8)> = None;
    let mut consider = |code: u8| {
        let scale = int_scale(code, scale_exp);
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let q = quantize_int(block, scale, qmax);
        let error = int_error(block, &q, scale);
        if best.as_ref().is_none_or(|(least, ..)| error < *least) {
            best = Some((error, q, code));
        }
        best.as_ref().map(|(_, _, code)| *code)
    };
    // The max scale is rounded up on the grid, so that it never clips.
    let max_scale = max_abs / qmax;
    let mut winner = consider(scale_code(max_scale as f64, scale_exp, true));
    if search != ScaleSearch::Max {
        for &factor in clip_factors(bits) {
            let start = max_scale * factor;
            if factor != 1.0 {
                winner = consider(scale_code(start as f64, scale_exp, false)).or(winner);
            }
            // Least-squares scale for the integers that the start scale gives.
            if start.is_finite() && start > 0.0 {
                let q = quantize_int(block, start, qmax);
                let (mut num, mut den) = (0f64, 0f64);
                for (&q, &x) in q.iter().zip(block) {
                    num += q as f64 * x as f64;
                    den += q as f64 * q as f64;
                }
                if den > 0.0 {
                    winner = consider(scale_code(num / den, scale_exp, false)).or(winner);
                }
            }
        }
        // The grid is coarse (3 to 6 % between neighbours): try both neighbours of the winner.
        if let Some(code) = winner {
            if code > 0 {
                consider(code - 1);
            }
            if code < u8::MAX {
                consider(code + 1);
            }
        }
    }
    match best {
        Some((_, q, code)) => (q, code),
        // Every scale of the tensor's grid underflows: the block is zero for every purpose.
        None => ([0; BLOCK], 0),
    }
}

/// Writes 32 two's complement integers of `bits` bits into `4 * bits` bytes.
pub(crate) fn pack_int_block(q: &[i8; BLOCK], bits: u32, out: &mut [u8]) {
    let mask = (1u64 << bits) - 1;
    let mut acc = 0u64;
    let mut filled = 0u32;
    let mut out = out.iter_mut();
    for &value in q {
        acc |= (value as u8 as u64 & mask) << filled;
        filled += bits;
        while filled >= 8 {
            if let Some(byte) = out.next() {
                *byte = acc as u8;
            }
            acc >>= 8;
            filled -= 8;
        }
    }
}

/// Inverse of [`pack_int_block`].
fn unpack_int_block(bytes: &[u8], bits: u32) -> [i8; BLOCK] {
    let mask = (1u64 << bits) - 1;
    let mut acc = 0u64;
    let mut filled = 0u32;
    let mut bytes = bytes.iter();
    let mut q = [0i8; BLOCK];
    for value in &mut q {
        while filled < bits {
            acc |= (bytes.next().copied().unwrap_or(0) as u64) << filled;
            filled += 8;
        }
        let raw = (acc & mask) as u8;
        acc >>= bits;
        filled -= bits;
        // Sign extension from `bits` to 8 bits.
        *value = ((raw << (8 - bits)) as i8) >> (8 - bits);
    }
    q
}

/// Encodes one block as MXFP4 and returns the packed nibbles and the E8M0 scale.
fn encode_mxfp4_block(block: &[f32; BLOCK], search: ScaleSearch) -> Result<([u8; BLOCK / 2], u8)> {
    let max_abs = block.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let base = mxfp4::scale_for_max(max_abs)
        .ok_or_else(|| Error::Codec("mxfp4 block with a non-finite value".to_string()))?;
    let candidates: &[i16] = match search {
        ScaleSearch::Max => &[0],
        ScaleSearch::MinSquaredError | ScaleSearch::Feedback => &[0, 1, -1],
    };
    let mut best: Option<(f64, [u8; BLOCK], u8)> = None;
    for &offset in candidates {
        let scale = base as i16 + offset;
        if !(0..=254).contains(&scale) {
            continue;
        }
        let scale = scale as u8;
        let factor = e8m0::to_f32(scale);
        let mut codes = [0u8; BLOCK];
        let mut error = 0f64;
        for (code, &x) in codes.iter_mut().zip(block) {
            *code = mxfp4::e2m1_from_f32(x / factor)
                .ok_or_else(|| Error::Codec("mxfp4 block with a non-finite value".to_string()))?;
            let diff = (mxfp4::e2m1_to_f32(*code) * factor) as f64 - x as f64;
            error += diff * diff;
        }
        if best.as_ref().is_none_or(|(least, ..)| error < *least) {
            best = Some((error, codes, scale));
        }
    }
    let (_, codes, scale) =
        best.ok_or_else(|| Error::Codec("mxfp4 block scale out of range".to_string()))?;
    let mut packed = [0u8; BLOCK / 2];
    for (byte, pair) in packed.iter_mut().zip(codes.as_chunks::<2>().0) {
        *byte = mxfp4::pack(pair[0], pair[1]);
    }
    Ok((packed, scale))
}

fn e4m3_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0f32; 256];
        for (code, value) in table.iter_mut().enumerate() {
            *value = fp8::e4m3_to_f32(code as u8);
        }
        table
    })
}

/// Decodes whole rows: the inverse of [`encode_rows`].
///
/// `out` receives `rows * layout.cols` values; `codes` and `scales` must hold the same number
/// of rows in the strides of the layout. Damaged data never panics; it decodes to whatever the
/// bytes say (possibly NaN for an invalid E4M3 code or E8M0 scale).
pub fn decode_rows(layout: &Layout, codes: &[u8], scales: &[u8], out: &mut [f32]) -> Result<()> {
    let rows = rows_of("output values", out.len(), layout.cols)?;
    if codes.len() != rows * layout.code_row_stride {
        return Err(length_error(
            "code plane bytes",
            rows * layout.code_row_stride,
            codes.len(),
        ));
    }
    if scales.len() != rows * layout.scale_row_stride {
        return Err(length_error(
            "scale plane bytes",
            rows * layout.scale_row_stride,
            scales.len(),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let format = layout.format;
    if format == PackFormat::Keep {
        return Err(Error::Codec("format `keep` cannot be decoded".to_string()));
    }
    if format.int_bits().is_some() && !SCALE_EXP_RANGE.contains(&layout.scale_exp) {
        return Err(Error::Codec(format!(
            "scale exponent {} is outside {SCALE_EXP_RANGE:?}",
            layout.scale_exp
        )));
    }
    let code_block = format.code_bytes_per_block();
    let scale_block = format.scale_bytes_per_block();
    let table = e4m3_table();
    let rows = out
        .chunks_exact_mut(layout.cols)
        .zip(codes.chunks_exact(layout.code_row_stride))
        .zip(scales.chunks_exact(layout.scale_row_stride));
    for ((row, code_row), scale_row) in rows {
        let blocks = row
            .chunks_mut(BLOCK)
            .zip(code_row.chunks_exact(code_block))
            .zip(scale_row.chunks_exact(scale_block));
        for ((values, code), scale) in blocks {
            match format {
                PackFormat::Keep => {}
                PackFormat::Fp8E4m3 => {
                    let factor = e8m0::to_f32(scale[0]);
                    for (value, &code) in values.iter_mut().zip(code) {
                        *value = table[code as usize] * factor;
                    }
                }
                PackFormat::Mxfp4 => {
                    let factor = e8m0::to_f32(scale[0]);
                    for (index, value) in values.iter_mut().enumerate() {
                        let (even, odd) = mxfp4::unpack(code[index / 2]);
                        let nibble = if index % 2 == 0 { even } else { odd };
                        *value = mxfp4::E2M1_VALUES[(nibble & 0x0F) as usize] * factor;
                    }
                }
                PackFormat::Int8 | PackFormat::Int6 | PackFormat::Int5 | PackFormat::Int4 => {
                    let factor = int_scale(scale[0], layout.scale_exp);
                    let q = unpack_int_block(code, format.code_bits());
                    for (value, &q) in values.iter_mut().zip(&q) {
                        *value = q as f32 * factor;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Encodes a whole tensor given as a matrix and returns `(code plane, scale plane)`.
///
/// Convenience for tests and tools; the packer works chunk by chunk with [`encode_rows`].
pub fn encode_tensor(
    layout: &Layout,
    values: &[f32],
    grid_scales: Option<&[f32]>,
    search: ScaleSearch,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if values.len() != layout.elements() {
        return Err(length_error("values", layout.elements(), values.len()));
    }
    let mut codes = vec![0u8; layout.code_len()];
    let mut scales = vec![0u8; layout.scale_len()];
    encode_rows(layout, values, grid_scales, search, &mut codes, &mut scales)?;
    Ok((codes, scales))
}

/// Decodes a whole tensor: the inverse of [`encode_tensor`].
pub fn decode_tensor(layout: &Layout, codes: &[u8], scales: &[u8]) -> Result<Vec<f32>> {
    let mut out = vec![0f32; layout.elements()];
    decode_rows(layout, codes, scales, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_format::numeric::bf16;

    /// Small deterministic generator for tests (xorshift64*); not used outside tests.
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        pub(crate) fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// Uniform in [0, 1).
        pub(crate) fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Approximately normal (sum of 12 uniforms), rounded to BF16 like checkpoint weights.
        pub(crate) fn weight(&mut self, sigma: f32) -> f32 {
            let sum: f64 = (0..12).map(|_| self.unit()).sum();
            bf16::to_f32(bf16::from_f32((sum - 6.0) as f32 * sigma))
        }
    }

    fn random_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
        // Every row gets its own magnitude, a few blocks get an outlier.
        let mut values = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            let sigma = 2f32.powf((rng.unit() * 12.0 - 10.0) as f32);
            for _ in 0..cols {
                let outlier = if rng.unit() < 0.01 { 6.0 } else { 1.0 };
                values.push(rng.weight(sigma) * outlier);
            }
        }
        values
    }

    fn sq_error(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum()
    }

    const LOSSY: [PackFormat; 5] = [
        PackFormat::Int8,
        PackFormat::Int6,
        PackFormat::Int5,
        PackFormat::Int4,
        PackFormat::Mxfp4,
    ];

    #[test]
    fn bit_packing_round_trip_all_widths() {
        let mut rng = Rng::new(1);
        for bits in [4u32, 5, 6, 8] {
            let low = -(1i32 << (bits - 1));
            let span = 1u64 << bits;
            for _ in 0..200 {
                let mut q = [0i8; BLOCK];
                for value in &mut q {
                    *value = (low + (rng.next_u64() % span) as i32) as i8;
                }
                let mut bytes = vec![0u8; bits as usize * 4];
                pack_int_block(&q, bits, &mut bytes);
                assert_eq!(unpack_int_block(&bytes, bits), q, "bits {bits}");
            }
        }
    }

    /// The documented bit position: element `i` sits at bit `i * bits` of the little-endian
    /// 32-bit words of its block.
    #[test]
    fn bit_layout_matches_word_arithmetic() {
        let mut rng = Rng::new(2);
        for bits in [4u32, 5, 6, 8] {
            let mut q = [0i8; BLOCK];
            for value in &mut q {
                *value = ((rng.next_u64() % (1 << bits)) as i32 - (1 << (bits - 1))) as i8;
            }
            let mut bytes = vec![0u8; bits as usize * 4];
            pack_int_block(&q, bits, &mut bytes);
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            for (i, &expected) in q.iter().enumerate() {
                let bit = i as u32 * bits;
                let (word, shift) = ((bit / 32) as usize, bit % 32);
                let mut raw = words[word] >> shift;
                if shift + bits > 32 {
                    raw |= words[word + 1] << (32 - shift);
                }
                // Sign extension by two shifts, as a GPU kernel does it.
                let value = ((raw << (32 - bits)) as i32) >> (32 - bits);
                assert_eq!(value, expected as i32, "bits {bits} element {i}");
            }
        }
    }

    #[test]
    fn scale_grid_by_hand() {
        // Codes are monotonic and exact: (16 + m) * 2^(exp + e).
        assert_eq!(int_scale(0, 0), 16.0);
        assert_eq!(int_scale(15, 0), 31.0);
        assert_eq!(int_scale(16, 0), 32.0);
        assert_eq!(int_scale(255, 0), 31.0 * 32768.0);
        assert_eq!(int_scale(0x35, -10), 21.0 * 8.0 / 1024.0);
        for exp in [-180, -40, 0, 108] {
            let mut last = 0f32;
            for code in 0..=255u8 {
                let scale = int_scale(code, exp);
                assert!(scale.is_finite());
                assert!(scale > last || scale == 0.0, "code {code} exp {exp}");
                last = scale;
                if scale > 0.0 && scale.is_normal() {
                    // Grid points map to themselves in both rounding directions.
                    assert_eq!(scale_code(scale as f64, exp, false), code);
                    assert_eq!(scale_code(scale as f64, exp, true), code);
                }
            }
        }
        // Rounding: 16.4 -> 16 (nearest) or 17 (up); 31.6 -> 32 = code 16 by the carry.
        assert_eq!(scale_code(16.4, 0, false), 0);
        assert_eq!(scale_code(16.4, 0, true), 1);
        assert_eq!(scale_code(31.6, 0, false), 16);
        assert_eq!(scale_code(33.0, 0, false), 16);
        assert_eq!(scale_code(33.0, 0, true), 17);
        // Saturation at both ends, and no panic for odd inputs.
        assert_eq!(scale_code(1.0, 0, true), 0);
        assert_eq!(scale_code(0.0, 0, false), 0);
        assert_eq!(scale_code(f64::NAN, 0, false), 0);
        assert_eq!(scale_code(1e300, 0, true), 255);
        assert_eq!(scale_code(f64::INFINITY, 0, false), 255);
    }

    #[test]
    fn int_formats_reject_an_exponent_outside_the_range() {
        let layout = Layout::new(PackFormat::Int4, &[1, 32]).unwrap();
        for exp in [-181, 109, i32::MAX, i32::MIN] {
            let layout = layout.with_scale_exp(exp);
            assert!(encode_tensor(&layout, &[0.5f32; 32], None, ScaleSearch::Max).is_err());
            assert!(decode_tensor(&layout, &[0u8; 64], &[0u8; 64]).is_err());
        }
    }

    #[test]
    fn int4_block_by_hand() {
        // Largest magnitude 7 -> max scale exactly 1; integers survive unchanged.
        let mut block = [0f32; BLOCK];
        for (i, value) in block.iter_mut().enumerate() {
            *value = (i as i32 % 15 - 7) as f32;
        }
        let scale_exp = crate::format::scale_exp_for(PackFormat::Int4, 7.0);
        let (q, scale) = encode_int_block(&block, 4, ScaleSearch::MinSquaredError, scale_exp);
        // 1.0 = 16 * 2^(-18 + 14): exponent field 14, mantissa field 0.
        assert_eq!((scale_exp, scale), (-18, 14 << 4));
        assert_eq!(int_scale(scale, scale_exp), 1.0);
        for (q, x) in q.iter().zip(&block) {
            assert_eq!(*q as f32, *x);
        }
        // First byte: elements 0 and 1 are -7 (0b1001) and -6 (0b1010), low nibble first.
        let mut bytes = [0u8; 16];
        pack_int_block(&q, 4, &mut bytes);
        assert_eq!(bytes[0], 0b1010_1001);
    }

    #[test]
    fn lossy_formats_round_trip_within_half_a_step() {
        let mut rng = Rng::new(3);
        for format in LOSSY {
            for &(rows, cols) in &[(1usize, 32usize), (5, 96), (3, 100), (2, 7), (4, 1)] {
                let values = random_matrix(&mut rng, rows, cols);
                let layout = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
                // Smallest scale of the tensor's grid; blocks far below it are stored coarsely.
                let floor = match format.int_bits() {
                    Some(_) => int_scale(0, layout.scale_exp),
                    None => 0.0,
                };
                let (codes, scales) =
                    encode_tensor(&layout, &values, None, ScaleSearch::Max).unwrap();
                assert_eq!(codes.len(), layout.code_len());
                assert_eq!(scales.len(), layout.scale_len());
                let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
                for (row, (orig, dec)) in values.chunks(cols).zip(decoded.chunks(cols)).enumerate()
                {
                    for (block, (orig, dec)) in
                        orig.chunks(BLOCK).zip(dec.chunks(BLOCK)).enumerate()
                    {
                        let max = orig.iter().fold(0f32, |m, x| m.max(x.abs()));
                        // Max scaling: no value is off by more than one step of the block.
                        let step = match format.int_bits() {
                            Some(bits) => max / ((1 << (bits - 1)) - 1) as f32,
                            // MXFP4: the largest value lies in [4, 8) steps of the scale, the
                            // coarsest spacing of E2M1 is 2 steps.
                            None => max / 4.0 * 2.0,
                        };
                        // The max scale is rounded up on the scale grid by at most 1/16.
                        let step = (step * 1.0625).max(floor);
                        for (o, d) in orig.iter().zip(dec) {
                            assert!(
                                (o - d).abs() <= step * 1.01 + f32::MIN_POSITIVE,
                                "{format} row {row} block {block}: {o} -> {d}, step {step}"
                            );
                        }
                    }
                }
                // MXFP4: decoding and encoding again changes nothing. (The integer formats do
                // not promise that: the re-derived max scale may land on another grid point.)
                if format == PackFormat::Mxfp4 {
                    let (codes2, scales2) =
                        encode_tensor(&layout, &decoded, None, ScaleSearch::Max).unwrap();
                    let decoded2 = decode_tensor(&layout, &codes2, &scales2).unwrap();
                    assert_eq!(decoded, decoded2, "{format} {rows}x{cols}");
                }
            }
        }
    }

    #[test]
    fn mse_search_is_never_worse_than_max_per_block() {
        let mut rng = Rng::new(4);
        for format in LOSSY {
            let (rows, cols) = (64, 160);
            let values = random_matrix(&mut rng, rows, cols);
            let layout = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
            let decode_with = |search| {
                let (codes, scales) = encode_tensor(&layout, &values, None, search).unwrap();
                decode_tensor(&layout, &codes, &scales).unwrap()
            };
            let by_max = decode_with(ScaleSearch::Max);
            let by_mse = decode_with(ScaleSearch::MinSquaredError);
            let mut improved = 0;
            for ((orig, a), b) in values
                .chunks(BLOCK)
                .zip(by_max.chunks(BLOCK))
                .zip(by_mse.chunks(BLOCK))
            {
                let (max_error, mse_error) = (sq_error(orig, a), sq_error(orig, b));
                assert!(
                    mse_error <= max_error,
                    "{format}: {mse_error} > {max_error}"
                );
                improved += (mse_error < max_error) as usize;
            }
            assert!(improved > 0, "{format}: the search never helped");
        }
    }

    #[test]
    fn more_bits_mean_less_error() {
        let mut rng = Rng::new(5);
        let (rows, cols) = (32, 256);
        let values = random_matrix(&mut rng, rows, cols);
        let energy: f64 = values.iter().map(|&v| (v as f64).powi(2)).sum();
        let mut last = f64::INFINITY;
        for format in [
            PackFormat::Int4,
            PackFormat::Int5,
            PackFormat::Int6,
            PackFormat::Int8,
        ] {
            let layout = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
            let (codes, scales) =
                encode_tensor(&layout, &values, None, ScaleSearch::MinSquaredError).unwrap();
            let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
            let relative = sq_error(&values, &decoded) / energy;
            assert!(relative < last / 2.5, "{format}: {relative} after {last}");
            last = relative;
        }
        assert!(last < 1e-4);
    }

    #[test]
    fn mxfp4_matches_the_reference_encoder_and_decoder() {
        let mut rng = Rng::new(6);
        let (rows, cols) = (8, 128);
        let values = random_matrix(&mut rng, rows, cols);
        let layout = Layout::new(PackFormat::Mxfp4, &[rows, cols]).unwrap();
        let (codes, scales) = encode_tensor(&layout, &values, None, ScaleSearch::Max).unwrap();
        // Same bytes as moe-format's encoder (OCP scale rule), row by row.
        let (packed, exponents) = mxfp4::encode(&values).unwrap();
        for row in 0..rows {
            let ours = &codes[row * layout.code_row_stride..][..layout.code_row_bytes];
            assert_eq!(ours, &packed[row * cols / 2..][..cols / 2]);
            let ours = &scales[row * layout.scale_row_stride..][..layout.scale_row_bytes];
            assert_eq!(ours, &exponents[row * cols / 32..][..cols / 32]);
        }
        // Same values as moe-format's decoder.
        let mut reference = vec![0f32; values.len()];
        mxfp4::decode(&packed, &exponents, &mut reference).unwrap();
        assert_eq!(decode_tensor(&layout, &codes, &scales).unwrap(), reference);
        // Values that are MXFP4 already survive bit for bit, also with the scale search.
        let (codes, scales) =
            encode_tensor(&layout, &reference, None, ScaleSearch::MinSquaredError).unwrap();
        assert_eq!(decode_tensor(&layout, &codes, &scales).unwrap(), reference);
    }

    #[test]
    fn fp8_rounding_rules_by_hand() {
        // One row, two blocks with the scales 1 and 1/4.
        let mut values = vec![0f32; 64];
        let cases: [(f32, f32); 12] = [
            (448.0, 448.0), // largest value
            (500.0, 448.0), // saturation
            (-1000.0, -448.0),
            (17.0, 16.0), // tie between 16 and 18: even mantissa (16 = 1.000b * 2^4)
            (19.0, 20.0), // tie between 18 and 20: even mantissa (20 = 1.010b * 2^4)
            (-17.0, -16.0),
            (1.0625, 1.0),              // tie between 1.0 and 1.125
            (1.1875, 1.25),             // tie between 1.125 and 1.25
            (0.001, 0.001953125),       // subnormal grid 2^-9: 0.001 * 512 = 0.512 -> 1
            (0.0009765625, 0.0),        // exactly half a subnormal step: ties to even (0)
            (0.0029296875, 0.00390625), // 1.5 steps -> 2 steps
            (3.3, 3.25),
        ];
        for (i, &(input, _)) in cases.iter().enumerate() {
            values[i] = input;
            values[32 + i] = input / 4.0;
        }
        let layout = Layout::new(PackFormat::Fp8E4m3, &[1, 64]).unwrap();
        let grid = [1.0f32, 0.25];
        let (codes, scales) =
            encode_tensor(&layout, &values, Some(&grid), ScaleSearch::Max).unwrap();
        assert_eq!(&scales[..2], &[127, 125]);
        assert!(scales[2..].iter().all(|&b| b == 0));
        let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
        for (i, &(input, expected)) in cases.iter().enumerate() {
            assert_eq!(decoded[i], expected, "{input} at scale 1");
            assert_eq!(decoded[32 + i], expected / 4.0, "{input} / 4 at scale 1/4");
        }
        // Values on the grid are a fixed point.
        let (codes2, _) = encode_tensor(&layout, &decoded, Some(&grid), ScaleSearch::Max).unwrap();
        assert_eq!(codes, codes2);
    }

    #[test]
    fn fp8_rejects_bad_scales_and_shapes() {
        let layout = Layout::new(PackFormat::Fp8E4m3, &[1, 32]).unwrap();
        let values = vec![1f32; 32];
        let encode = |grid: Option<&[f32]>| {
            encode_tensor(&layout, &values, grid, ScaleSearch::Max).map(|_| ())
        };
        assert!(encode(None).is_err());
        assert!(encode(Some(&[0.3])).is_err());
        assert!(encode(Some(&[0.0])).is_err());
        assert!(encode(Some(&[-1.0])).is_err());
        assert!(encode(Some(&[f32::NAN])).is_err());
        assert!(encode(Some(&[1.0, 1.0])).is_err());
        assert!(encode(Some(&[0.5])).is_ok());
        let odd = Layout::new(PackFormat::Fp8E4m3, &[1, 33]).unwrap();
        assert!(encode_tensor(&odd, &[1f32; 33], Some(&[1.0, 1.0]), ScaleSearch::Max).is_err());
    }

    #[test]
    fn rejects_non_finite_values_and_wrong_lengths() {
        for format in PackFormat::PACKED {
            let layout = Layout::new(format, &[2, 32]).unwrap();
            let grid = [1f32, 1.0];
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut values = vec![0.5f32; 64];
                values[40] = bad;
                assert!(
                    encode_tensor(&layout, &values, Some(&grid), ScaleSearch::Max).is_err(),
                    "{format} {bad}"
                );
            }
            assert!(encode_tensor(&layout, &[0f32; 63], Some(&grid), ScaleSearch::Max).is_err());
            let mut codes = vec![0u8; layout.code_len() - 1];
            let mut scales = vec![0u8; layout.scale_len()];
            assert!(
                encode_rows(
                    &layout,
                    &[0f32; 64],
                    Some(&grid),
                    ScaleSearch::Max,
                    &mut codes,
                    &mut scales
                )
                .is_err()
            );
            let mut out = vec![0f32; 64];
            assert!(decode_rows(&layout, &codes, &scales, &mut out).is_err());
            assert!(decode_rows(&layout, &[0u8; 128], &scales, &mut out[..63]).is_err());
        }
    }

    #[test]
    fn zero_and_extreme_blocks() {
        for format in LOSSY {
            let mut values = vec![0f32; 96];
            // Block 1: tiny values near the bottom of the f32 range; block 2: huge values.
            for i in 0..32 {
                values[32 + i] = 1e-37 * (i as f32 - 16.0);
                values[64 + i] = 1e37 * (i as f32 - 16.0);
            }
            let layout = Layout::new(format, &[1, 96]).unwrap().fitted(&values);
            for search in [ScaleSearch::Max, ScaleSearch::MinSquaredError] {
                let (codes, scales) = encode_tensor(&layout, &values, None, search).unwrap();
                let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
                assert!(decoded[..32].iter().all(|&v| v == 0.0), "{format}");
                assert!(decoded.iter().all(|v| v.is_finite()), "{format}");
                let energy: f64 = values[64..].iter().map(|&v| (v as f64).powi(2)).sum();
                let error = sq_error(&values[64..], &decoded[64..]);
                assert!(error < 0.05 * energy, "{format}: {error} of {energy}");
            }
        }
    }

    /// Multiplying all weights by a power of two changes nothing but the scales (MXFP4) or the
    /// exponent offset of the tensor (integer formats): same codes, same relative error. (This
    /// is why `tiny` and `tiny-x32` report identical errors.)
    #[test]
    fn power_of_two_rescaling_keeps_the_codes() {
        let mut rng = Rng::new(8);
        let (rows, cols) = (16, 96);
        let values = random_matrix(&mut rng, rows, cols);
        let scaled: Vec<f32> = values.iter().map(|v| v * 32.0).collect();
        for format in LOSSY {
            let layout = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
            let layout32 = layout.fitted(&scaled);
            for search in [ScaleSearch::Max, ScaleSearch::MinSquaredError] {
                let (codes, scales) = encode_tensor(&layout, &values, None, search).unwrap();
                let (codes32, scales32) = encode_tensor(&layout32, &scaled, None, search).unwrap();
                assert_eq!(codes, codes32, "{format}");
                if format.int_bits().is_some() {
                    assert_eq!(scales, scales32, "{format}");
                    assert_eq!(layout32.scale_exp, layout.scale_exp + 5, "{format}");
                } else {
                    assert_ne!(scales, scales32, "{format}");
                }
                let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
                let decoded32 = decode_tensor(&layout32, &codes32, &scales32).unwrap();
                let expected: Vec<f32> = decoded.iter().map(|v| v * 32.0).collect();
                assert_eq!(decoded32, expected, "{format}");
            }
        }
    }

    /// Arbitrary bytes decode without a panic in every format.
    #[test]
    fn decoding_garbage_never_panics() {
        let mut rng = Rng::new(7);
        for format in PackFormat::PACKED {
            let layout = Layout::new(format, &[3, 70]).unwrap();
            for _ in 0..50 {
                let codes: Vec<u8> = (0..layout.code_len())
                    .map(|_| rng.next_u64() as u8)
                    .collect();
                let scales: Vec<u8> = (0..layout.scale_len())
                    .map(|_| rng.next_u64() as u8)
                    .collect();
                let decoded = decode_tensor(&layout, &codes, &scales).unwrap();
                assert_eq!(decoded.len(), 210);
            }
        }
    }

    /// The encoder in lanes gives the bytes of the plain one: every width and search, short
    /// last blocks, ties, zeros, subnormal values and scales at both ends of the grid.
    #[test]
    fn lanes_give_the_bytes_of_the_plain_encoder() {
        let mut rng = Rng::new(77);
        let mut compared = 0;
        for format in [
            PackFormat::Int4,
            PackFormat::Int5,
            PackFormat::Int6,
            PackFormat::Int8,
        ] {
            for search in [
                ScaleSearch::MinSquaredError,
                ScaleSearch::Max,
                ScaleSearch::Feedback,
            ] {
                for (round, cols) in [768, 768, 768, 256, 300, 31, 1].into_iter().enumerate() {
                    let rows = 24;
                    let mut values = random_matrix(&mut rng, rows, cols);
                    for (i, v) in values.iter_mut().enumerate() {
                        match (round, i / BLOCK % 11) {
                            (1, 0) => *v = 0.0,
                            (1, 1) if i % 5 > 0 => *v = -0.0,
                            // Whole and half steps of one scale: ties everywhere.
                            (1, 2) => *v = (rng.next_u64() % 31) as f32 * 0.5 - 7.5,
                            (1, 3) => *v = f32::from_bits((rng.next_u64() % 4000) as u32),
                            (2, 4) => *v *= 1e30,
                            (2, 5) => *v = f32::MAX * (rng.unit() as f32 - 0.5),
                            _ => {}
                        }
                    }
                    let fitted = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
                    for exp in [fitted.scale_exp, fitted.scale_exp + 9, -180, 108] {
                        let layout = fitted.with_scale_exp(exp.clamp(-180, 108));
                        let mut codes = vec![0xaa; layout.code_len()];
                        let mut scales = vec![0xaa; layout.scale_len()];
                        encode_rows(&layout, &values, None, search, &mut codes, &mut scales)
                            .unwrap();
                        let mut want = (vec![0; codes.len()], vec![0; scales.len()]);
                        let bits = format.code_bits();
                        for_each_block(
                            &layout,
                            &values,
                            &mut want.0,
                            &mut want.1,
                            |block, code, scale| {
                                let (q, c) =
                                    encode_int_block(block, bits, search, layout.scale_exp);
                                pack_int_block(&q, bits, code);
                                scale[0] = c;
                                Ok(())
                            },
                        )
                        .unwrap();
                        assert!(codes == want.0, "{format} {search:?} {cols} {exp}");
                        assert!(scales == want.1, "{format} {search:?} {cols} {exp}");
                        compared += scales.len();
                    }
                }
            }
        }
        assert!(compared > 10_000, "{compared}");
    }

    #[test]
    fn the_grid_rounds_like_the_plain_function() {
        let mut rng = Rng::new(5);
        for exp in [-180, -31, -18, 0, 7, 108] {
            let grid = blocks::Grid::new(exp);
            for i in 0..40_000 {
                let units = match i % 4 {
                    // Between and on the points of the grid, and halfway.
                    0 => rng.unit() * 40.0,
                    1 => (rng.next_u64() % 4096) as f64 * 0.25,
                    2 => 2f64.powf(rng.unit() * 24.0),
                    _ => {
                        (rng.next_u64() % 64) as f64 * 2f64.powi((rng.next_u64() % 16) as i32) * 0.5
                    }
                };
                let scale = units * 2f64.powi(exp);
                for up in [false, true] {
                    assert_eq!(
                        grid.code(scale, up),
                        scale_code(scale, exp, up),
                        "{scale:e}"
                    );
                }
            }
            for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE, 1e300] {
                for up in [false, true] {
                    assert_eq!(
                        grid.code(scale, up),
                        scale_code(scale, exp, up),
                        "{scale:e}"
                    );
                }
            }
        }
    }

    /// `cargo test --release -p moe-pack --lib -- --ignored speed --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn speed_of_the_encoders() {
        let mut rng = Rng::new(3);
        let (rows, cols) = (16, 3072);
        let values = random_matrix(&mut rng, rows, cols);
        for format in [PackFormat::Int4, PackFormat::Int5, PackFormat::Int6] {
            let layout = Layout::new(format, &[rows, cols]).unwrap().fitted(&values);
            let (mut c, mut s) = (vec![0; layout.code_len()], vec![0; layout.scale_len()]);
            let bits = format.code_bits();
            let search = ScaleSearch::MinSquaredError;
            // The least of many: other programs only make it longer.
            let least = |run: &mut dyn FnMut()| {
                let times = (0..400).map(|_| {
                    let start = std::time::Instant::now();
                    run();
                    start.elapsed().as_secs_f64() * 1e9 / values.len() as f64
                });
                times.fold(f64::MAX, f64::min)
            };
            let plain = least(&mut || {
                for_each_block(&layout, &values, &mut c, &mut s, |block, code, scale| {
                    let (q, at) = encode_int_block(block, bits, search, layout.scale_exp);
                    pack_int_block(&q, bits, code);
                    scale[0] = at;
                    Ok(())
                })
                .unwrap();
            });
            let lanes = least(&mut || {
                encode_rows(&layout, &values, None, search, &mut c, &mut s).unwrap();
            });
            println!("{format}: plain {plain:.1} ns, lanes {lanes:.1} ns per value");
        }
    }
}
