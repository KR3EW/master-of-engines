//! FP8 E4M3 elements with one scale per block ("MXFP8" when the scale is an E8M0 power of two).
//!
//! **Element (E4M3).** Eight bits `s eeee mmm`: sign, four exponent bits (bias 7), three mantissa
//! bits.
//!
//! - exponent 0: subnormal, `0.mmm * 2^-6`, so the smallest step is `2^-9`;
//! - exponent 1 to 15: normal, `1.mmm * 2^(e - 7)`;
//! - the single exception is `s 1111 111`, which is NaN. There are no infinities.
//!
//! The largest finite magnitude is `1.75 * 2^8 = 448` (code `0x7E`).
//!
//! **Block scales.** `params.json` of Mistral 5 declares `qformat_weight: fp8_e4m3` with blocks of
//! `block_size_out x block_size_in = 1 x 32`: 32 consecutive elements along the last axis share a
//! scale. The checkpoint stores the scales as an `F32` tensor `<name>.qscale_weight` of shape
//! `[rows, cols / 32]` next to the `BF16` weight; with `use_ue8m0_for_qscales` every scale is a
//! power of two. The quantised element is `code = E4M3(weight / scale)` and the value is
//! `E4M3(code) * scale`. The scale is the grid of the stored weights, not an extra factor: the
//! `BF16` tensor already holds the final values.

use super::check_len;
use crate::error::FormatError;

/// Largest finite E4M3 magnitude.
pub const E4M3_MAX: f32 = 448.0;

/// Code of the largest finite positive value.
pub const E4M3_MAX_CODE: u8 = 0x7E;

/// Code of the positive NaN; the negative NaN is `0xFF`.
pub const E4M3_NAN: u8 = 0x7F;

/// `true` for the two NaN codes `0x7F` and `0xFF`.
#[inline]
pub fn e4m3_is_nan(code: u8) -> bool {
    code & 0x7F == E4M3_NAN
}

/// Decodes one E4M3 code. Exact for every code.
#[inline]
pub fn e4m3_to_f32(code: u8) -> f32 {
    let negative = code & 0x80 != 0;
    let exponent = ((code >> 3) & 0x0F) as i32;
    let mantissa = (code & 0x07) as f32;
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else if exponent == 15 && mantissa == 7.0 {
        f32::NAN
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    if negative { -magnitude } else { magnitude }
}

/// Encodes a value as the nearest E4M3 code, ties to even.
///
/// Magnitudes of 448 and above saturate to ±448 (this includes infinities); the format has no
/// infinity. NaN becomes the NaN code with the sign of the input. The sign of zero is kept.
#[inline]
pub fn e4m3_from_f32(value: f32) -> u8 {
    if value.is_nan() {
        // Read the sign before any conversion; a float cast need not keep the sign of a NaN.
        return if value.is_sign_negative() {
            0x80 | E4M3_NAN
        } else {
            E4M3_NAN
        };
    }
    e4m3_from_f64(value as f64)
}

fn e4m3_from_f64(value: f64) -> u8 {
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    if value.is_nan() {
        return sign | E4M3_NAN;
    }
    let magnitude = value.abs();
    if magnitude >= E4M3_MAX as f64 {
        return sign | E4M3_MAX_CODE;
    }
    let code = if magnitude < 0.015625 {
        // Subnormal range: multiples of 2^-9. A result of 8 is the smallest normal, whose code
        // is 0b0001_000, so the rounded count is the code in every case.
        (magnitude * 512.0).round_ties_even() as u8
    } else {
        // Normal range. `magnitude` is a normal f64 here, the exponent field is floor(log2).
        let exponent = ((magnitude.to_bits() >> 52) & 0x7FF) as i32 - 1023;
        let fraction = magnitude / f64::from_bits(((exponent + 1023) as u64) << 52);
        let steps = ((fraction - 1.0) * 8.0).round_ties_even() as u8;
        // `steps == 8` carries into the next exponent with mantissa 0, which is correct.
        (((exponent + 7) as u8) << 3) + steps
    };
    sign | code.min(E4M3_MAX_CODE)
}

/// What [`encode_blocks`] followed by [`decode_blocks`] gives, bit for bit, without the codes in
/// between: every value rounded to the FP8 grid of its block.
pub fn round_blocks(
    values: &[f32],
    scales: &[f32],
    block: usize,
    out: &mut [f32],
) -> Result<(), FormatError> {
    check_blocks(values.len(), scales.len(), block)?;
    check_len("fp8 output", values.len(), out.len())?;
    if let Some(block) = scales.iter().position(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(FormatError::InvalidScale { block });
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe { round_avx2(values, scales, block, out) };
        return Ok(());
    }
    round_body(values, scales, block, out);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn round_avx2(values: &[f32], scales: &[f32], block: usize, out: &mut [f32]) {
    round_body(values, scales, block, out);
}

#[inline(always)]
fn round_body(values: &[f32], scales: &[f32], block: usize, out: &mut [f32]) {
    let blocks = values.chunks_exact(block).zip(scales);
    for ((values, &scale), out) in blocks.zip(out.chunks_exact_mut(block)) {
        for (&value, out) in values.iter().zip(out) {
            let x = value as f64 / scale as f64;
            // A NaN fails the comparison and stays one below.
            let m = if x.abs() >= E4M3_MAX as f64 {
                E4M3_MAX as f64
            } else {
                x.abs()
            };
            // The distance of E4M3 values around `m`: 2^(e - 3) with e at least -6.
            let field = (m.to_bits() >> 52) as i64;
            let field = if field < 1023 - 6 { 1023 - 6 } else { field };
            let step = f64::from_bits(((field - 3) as u64) << 52);
            let back = f64::from_bits(((2046 - (field - 3)) as u64) << 52);
            let rounded = (m * back).round_ties_even() * step;
            *out = rounded.copysign(x) as f32 * scale;
        }
    }
}

/// Decodes block-scaled FP8: `out[i] = E4M3(codes[i]) * scales[i / block]`.
///
/// Required: `codes.len() == out.len() == block * scales.len()` and `block > 0`.
pub fn decode_blocks(
    codes: &[u8],
    scales: &[f32],
    block: usize,
    out: &mut [f32],
) -> Result<(), FormatError> {
    check_blocks(codes.len(), scales.len(), block)?;
    check_len("fp8 output", codes.len(), out.len())?;
    for ((codes, &scale), values) in codes
        .chunks_exact(block)
        .zip(scales)
        .zip(out.chunks_exact_mut(block))
    {
        for (&code, value) in codes.iter().zip(values) {
            *value = e4m3_to_f32(code) * scale;
        }
    }
    Ok(())
}

/// Quantises values to block-scaled FP8: `codes[i] = E4M3(values[i] / scales[i / block])`.
///
/// The division is carried out in `f64`, which is exact for power-of-two scales. Every scale must
/// be finite and positive. Required: `values.len() == block * scales.len()` and `block > 0`.
pub fn encode_blocks(values: &[f32], scales: &[f32], block: usize) -> Result<Vec<u8>, FormatError> {
    check_blocks(values.len(), scales.len(), block)?;
    let mut codes = Vec::with_capacity(values.len());
    for (index, (chunk, &scale)) in values.chunks_exact(block).zip(scales).enumerate() {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(FormatError::InvalidScale { block: index });
        }
        codes.extend(
            chunk
                .iter()
                .map(|&value| e4m3_from_f64(value as f64 / scale as f64)),
        );
    }
    Ok(codes)
}

/// Counts the values that are not exactly representable as `E4M3(code) * scale` of their block.
///
/// A count of zero means the values lie on the FP8 grid given by the scales, so that
/// [`encode_blocks`] followed by [`decode_blocks`] reproduces them bit for bit (negative zero
/// included). NaN counts as off grid.
pub fn count_off_grid(values: &[f32], scales: &[f32], block: usize) -> Result<usize, FormatError> {
    let codes = encode_blocks(values, scales, block)?;
    let mut count = 0;
    for ((codes, &scale), chunk) in codes
        .chunks_exact(block)
        .zip(scales)
        .zip(values.chunks_exact(block))
    {
        for (&code, &value) in codes.iter().zip(chunk) {
            if (e4m3_to_f32(code) * scale).to_bits() != value.to_bits() {
                count += 1;
            }
        }
    }
    Ok(count)
}

fn check_blocks(elements: usize, scales: usize, block: usize) -> Result<(), FormatError> {
    if block == 0 {
        return Err(FormatError::LengthMismatch {
            what: "fp8 block size",
            expected: 1,
            actual: 0,
        });
    }
    match scales.checked_mul(block) {
        Some(expected) => check_len("fp8 elements", expected, elements),
        None => Err(FormatError::LengthMismatch {
            what: "fp8 elements",
            expected: usize::MAX,
            actual: elements,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 128 non-negative codes. Generated independently of the decoder from the definition
    /// with exact rational arithmetic, then checked row by row: each row is one exponent, the
    /// eight entries are the mantissas 0 to 7.
    #[rustfmt::skip]
    const POSITIVE: [f32; 128] = [
        0.0, 0.001953125, 0.00390625, 0.005859375, 0.0078125, 0.009765625, 0.01171875, 0.013671875, // 0x00: subnormal, k * 2^-9
        0.015625, 0.017578125, 0.01953125, 0.021484375, 0.0234375, 0.025390625, 0.02734375, 0.029296875, // 0x08: 2^-6
        0.03125, 0.03515625, 0.0390625, 0.04296875, 0.046875, 0.05078125, 0.0546875, 0.05859375, // 0x10: 2^-5
        0.0625, 0.0703125, 0.078125, 0.0859375, 0.09375, 0.1015625, 0.109375, 0.1171875, // 0x18: 2^-4
        0.125, 0.140625, 0.15625, 0.171875, 0.1875, 0.203125, 0.21875, 0.234375, // 0x20: 2^-3
        0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875, // 0x28: 2^-2
        0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375, // 0x30: 2^-1
        1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875, // 0x38: 2^0
        2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, // 0x40: 2^1
        4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, // 0x48: 2^2
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, // 0x50: 2^3
        16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, // 0x58: 2^4
        32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0, // 0x60: 2^5
        64.0, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 120.0, // 0x68: 2^6
        128.0, 144.0, 160.0, 176.0, 192.0, 208.0, 224.0, 240.0, // 0x70: 2^7
        256.0, 288.0, 320.0, 352.0, 384.0, 416.0, 448.0, f32::NAN, // 0x78: 2^8, last code is NaN
    ];

    #[test]
    fn all_256_codes() {
        for code in 0..=u8::MAX {
            let decoded = e4m3_to_f32(code);
            let expected = POSITIVE[(code & 0x7F) as usize];
            if expected.is_nan() {
                assert!(decoded.is_nan(), "code {code:#04x}");
                assert!(e4m3_is_nan(code));
                assert!(code == 0x7F || code == 0xFF);
                continue;
            }
            assert!(!e4m3_is_nan(code));
            let expected = if code & 0x80 != 0 {
                -expected
            } else {
                expected
            };
            assert_eq!(decoded.to_bits(), expected.to_bits(), "code {code:#04x}");
            // Every finite value encodes back to its own code, negative zero included.
            assert_eq!(e4m3_from_f32(decoded), code, "code {code:#04x}");
        }
    }

    #[test]
    fn hand_computed_anchors() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert!(e4m3_to_f32(0x80) == 0.0 && e4m3_to_f32(0x80).is_sign_negative());
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9)); // smallest subnormal
        assert_eq!(e4m3_to_f32(0x07), 7.0 * 2f32.powi(-9)); // largest subnormal
        assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6)); // smallest normal
        assert_eq!(e4m3_to_f32(0x38), 1.0); // exponent 7 = bias
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x3C), 1.5);
        assert_eq!(e4m3_to_f32(0x45), 3.25); // 1.625 * 2
        assert_eq!(e4m3_to_f32(0x7E), 448.0); // largest finite: 1.75 * 2^8
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        assert_eq!(e4m3_to_f32(0x78), 256.0); // exponent 15 is a normal exponent
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn codes_are_monotonic() {
        for code in 0..0x7Eu8 {
            assert!(e4m3_to_f32(code) < e4m3_to_f32(code + 1));
            assert!(e4m3_to_f32(code | 0x80) >= e4m3_to_f32((code + 1) | 0x80));
        }
    }

    #[test]
    fn rounding_is_nearest_with_ties_to_even() {
        // Between every pair of neighbours: below, at and above the midpoint.
        for code in 0..0x7Eu8 {
            let low = e4m3_to_f32(code) as f64;
            let high = e4m3_to_f32(code + 1) as f64;
            let midpoint = (low + high) / 2.0;
            let quarter = (high - low) / 4.0;
            let even = if code % 2 == 0 { code } else { code + 1 };
            assert_eq!(
                e4m3_from_f64(midpoint - quarter),
                code,
                "below, code {code:#04x}"
            );
            assert_eq!(
                e4m3_from_f64(midpoint + quarter),
                code + 1,
                "above, code {code:#04x}"
            );
            assert_eq!(e4m3_from_f64(midpoint), even, "tie, code {code:#04x}");
            assert_eq!(
                e4m3_from_f64(-midpoint),
                even | 0x80,
                "negative tie, code {code:#04x}"
            );
        }
        // A few by hand.
        assert_eq!(e4m3_from_f32(1.0625), 0x38); // tie between 1.0 (0x38) and 1.125 (0x39)
        assert_eq!(e4m3_from_f32(1.1875), 0x3A); // tie between 1.125 (0x39) and 1.25 (0x3A)
        assert_eq!(e4m3_from_f32(1.9375), 0x40); // tie between 1.875 (0x3F) and 2.0 (0x40)
        assert_eq!(e4m3_from_f32(2f32.powi(-10)), 0x00); // tie between 0 and 2^-9
        assert_eq!(e4m3_from_f32(3.0 * 2f32.powi(-10)), 0x02); // tie between 2^-9 and 2^-8
        assert_eq!(e4m3_from_f32(7.5 * 2f32.powi(-9)), 0x08); // tie between 0x07 and 0x08
        assert_eq!(e4m3_from_f32(f32::from_bits(1)), 0x00);
        assert_eq!(e4m3_from_f32(-f32::from_bits(1)), 0x80);
    }

    #[test]
    fn saturation_and_nan() {
        assert_eq!(e4m3_from_f32(448.0), 0x7E);
        assert_eq!(e4m3_from_f32(447.0), 0x7E);
        assert_eq!(e4m3_from_f32(432.0), 0x7E); // tie between 416 (0x7D) and 448 (0x7E)
        assert_eq!(e4m3_from_f32(431.0), 0x7D);
        assert_eq!(e4m3_from_f32(449.0), 0x7E);
        assert_eq!(e4m3_from_f32(480.0), 0x7E); // no rounding up to a non-existent 512
        assert_eq!(e4m3_from_f32(1.0e30), 0x7E);
        assert_eq!(e4m3_from_f32(f32::INFINITY), 0x7E);
        assert_eq!(e4m3_from_f32(f32::NEG_INFINITY), 0xFE);
        assert_eq!(e4m3_from_f32(-1.0e30), 0xFE);
        assert_eq!(e4m3_from_f32(f32::NAN) & 0x7F, 0x7F);
        assert_eq!(e4m3_from_f32(-f32::NAN) & 0x7F, 0x7F);
        assert_ne!(e4m3_from_f32(f32::NAN), e4m3_from_f32(-f32::NAN));
    }

    #[test]
    fn hand_computed_blocks() {
        // Two blocks of four elements with scales 2^-4 and 2^3.
        let codes = [0x38, 0xBC, 0x01, 0x7E, 0x00, 0x80, 0x45, 0xFE];
        let scales = [0.0625f32, 8.0];
        let mut out = [0f32; 8];
        decode_blocks(&codes, &scales, 4, &mut out).unwrap();
        assert_eq!(out[0], 0.0625); // 1.0 * 2^-4
        assert_eq!(out[1], -0.09375); // -1.5 * 2^-4
        assert_eq!(out[2], 2f32.powi(-13)); // 2^-9 * 2^-4
        assert_eq!(out[3], 28.0); // 448 * 2^-4
        assert!(out[4] == 0.0 && out[4].is_sign_positive());
        assert!(out[5] == 0.0 && out[5].is_sign_negative());
        assert_eq!(out[6], 26.0); // 3.25 * 8
        assert_eq!(out[7], -3584.0); // -448 * 8
        assert_eq!(encode_blocks(&out, &scales, 4).unwrap(), codes);
        assert_eq!(count_off_grid(&out, &scales, 4).unwrap(), 0);

        // Off-grid values are counted and saturate.
        let values = [0.0625, 0.07, 30.0, -0.0, 27.0, 3600.0, 1.0, 0.5];
        // 0.07 / 2^-4 = 1.12 -> 1.125; 30 / 2^-4 = 480 -> saturates; 27 / 8 = 3.375 -> tie
        // between 3.25 (0x45) and 3.5 (0x46) -> even; 3600 / 8 = 450 -> saturates;
        // 1 / 8 = 0.125 and 0.5 / 8 = 0.0625 are exact.
        assert_eq!(
            encode_blocks(&values, &scales, 4).unwrap(),
            [0x38, 0x39, 0x7E, 0x80, 0x46, 0x7E, 0x20, 0x18]
        );
        assert_eq!(count_off_grid(&values, &scales, 4).unwrap(), 4);
    }

    #[test]
    fn block_argument_checks() {
        let mut out = [0f32; 8];
        assert!(decode_blocks(&[0; 8], &[1.0; 2], 4, &mut out).is_ok());
        assert!(decode_blocks(&[0; 7], &[1.0; 2], 4, &mut out).is_err());
        assert!(decode_blocks(&[0; 8], &[1.0; 3], 4, &mut out).is_err());
        assert!(decode_blocks(&[0; 8], &[1.0; 2], 0, &mut out).is_err());
        assert!(decode_blocks(&[0; 8], &[1.0; 2], 4, &mut out[..7]).is_err());
        assert!(decode_blocks(&[], &[], usize::MAX, &mut []).is_ok());
        assert!(encode_blocks(&[0.0; 8], &[1.0; 2], usize::MAX).is_err());
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                encode_blocks(&[0.0; 8], &[1.0, bad], 4).unwrap_err(),
                FormatError::InvalidScale { block: 1 }
            );
        }
    }

    /// All BF16 values on scales of every kind, and values around the ends of the grid.
    #[test]
    fn rounding_blocks_is_encoding_and_decoding() {
        let mut values: Vec<f32> = (0..=u16::MAX)
            .map(|bits| f32::from_bits(u32::from(bits) << 16))
            .collect();
        for near in [448.0f32, 432.0, 464.0, 0.015625, 0.001953125, 0.0009765625] {
            for step in -20i32..20 {
                let v = f32::from_bits((near.to_bits() as i32 + step) as u32);
                values.extend([v, -v]);
            }
        }
        values.resize(values.len().next_multiple_of(32), 0.3);
        for scale in [
            1.0f32,
            2f32.powi(-9),
            2f32.powi(-60),
            2f32.powi(100),
            0.7,
            3.1e-5,
        ] {
            let scales = vec![scale; values.len() / 32];
            let mut want = vec![0f32; values.len()];
            let codes = encode_blocks(&values, &scales, 32).unwrap();
            decode_blocks(&codes, &scales, 32, &mut want).unwrap();
            let mut got = vec![0f32; values.len()];
            round_blocks(&values, &scales, 32, &mut got).unwrap();
            for ((x, a), b) in values.iter().zip(&got).zip(&want) {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{x:e} on {scale:e}: {a:e}, not {b:e}"
                );
            }
        }
        assert!(round_blocks(&[1.0; 32], &[0.0], 32, &mut [0.0; 32]).is_err());
    }
}
