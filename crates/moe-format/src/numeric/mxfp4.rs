//! MXFP4: 4-bit E2M1 elements with one shared E8M0 scale per block of 32 elements.
//!
//! This is the 4-bit format of the OCP Microscaling (MX) specification, as it is stored for the
//! routed experts of Mistral 5 checkpoints.
//!
//! **Element (E2M1).** Four bits `s ee m`: sign, two exponent bits (bias 1), one mantissa bit.
//! Exponent 0 is subnormal. The eight magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. There is a
//! negative zero and there are no infinities or NaNs.
//!
//! **Packing.** Two elements per byte. The element with the even index sits in the low nibble,
//! the element with the odd index in the high nibble:
//! `byte = code[2j] | code[2j + 1] << 4`.
//!
//! **Scale (E8M0).** One byte per block of [`BLOCK`] consecutive elements, see
//! [`e8m0`]. Blocks run along the last axis of a tensor. Because every row holds a
//! multiple of 32 elements, a row-major tensor is simply a sequence of blocks: 16 data bytes per
//! scale byte.
//!
//! **Value.** `value[i] = E2M1(code[i]) * 2^(scale[i / 32] - 127)`.
//!
//! In the checkpoint a logical weight of shape `[rows, cols]` is stored as a `U8` tensor
//! `<name>.weight` of shape `[rows, cols / 2]` plus a `U8` tensor `<name>.weight_scale` of shape
//! `[rows, cols / 32]`.

use super::{check_len, e8m0};
use crate::error::FormatError;

/// Number of elements that share one scale.
pub const BLOCK: usize = 32;

/// Number of packed data bytes per block.
pub const BYTES_PER_BLOCK: usize = BLOCK / 2;

/// The value of each of the 16 E2M1 codes. Codes 8 to 15 are the negatives of codes 0 to 7.
pub const E2M1_VALUES: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Largest magnitude an element can hold.
pub const E2M1_MAX: f32 = 6.0;

/// Decodes one E2M1 code (the low four bits of `code`; the high four bits are ignored).
///
/// Computed from the bit fields, not from [`E2M1_VALUES`]; the tests check that both agree.
#[inline]
pub fn e2m1_to_f32(code: u8) -> f32 {
    let negative = code & 0b1000 != 0;
    let exponent = (code >> 1) & 0b11;
    let mantissa = (code & 1) as f32;
    let magnitude = if exponent == 0 {
        // Subnormal: 0.m * 2^(1 - bias) = m / 2.
        mantissa * 0.5
    } else {
        // Normal: 1.m * 2^(exponent - bias).
        (1.0 + mantissa * 0.5) * [1.0, 2.0, 4.0][exponent as usize - 1]
    };
    if negative { -magnitude } else { magnitude }
}

/// Encodes a value as the nearest E2M1 code, ties to the code with an even mantissa bit.
///
/// Magnitudes above 6 saturate to ±6 (this includes infinities). The sign of zero is kept.
/// Returns `None` for NaN, which E2M1 cannot represent.
#[inline]
pub fn e2m1_from_f32(value: f32) -> Option<u8> {
    e2m1_from_f64(value as f64)
}

fn e2m1_from_f64(value: f64) -> Option<u8> {
    if value.is_nan() {
        return None;
    }
    const MAGNITUDES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = value.abs();
    // Above the largest magnitude the value saturates.
    let mut code = 7u8;
    for (lower, pair) in MAGNITUDES.windows(2).enumerate() {
        if magnitude < pair[1] {
            let midpoint = (pair[0] + pair[1]) / 2.0;
            let round_up = magnitude > midpoint || (magnitude == midpoint && lower % 2 == 1);
            code = lower as u8 + round_up as u8;
            break;
        }
    }
    Some(if value.is_sign_negative() {
        code | 0b1000
    } else {
        code
    })
}

/// Splits a packed byte into its two codes: `(even element, odd element)`.
#[inline]
pub fn unpack(byte: u8) -> (u8, u8) {
    (byte & 0x0F, byte >> 4)
}

/// Packs two codes into a byte; `even` goes to the low nibble, `odd` to the high nibble.
#[inline]
pub fn pack(even: u8, odd: u8) -> u8 {
    (even & 0x0F) | (odd << 4)
}

/// Decodes one element from its E2M1 code and the E8M0 scale of its block.
///
/// The product is exact in `f32` except where it leaves the range: scales of 253 and 254
/// overflow to infinity for the largest codes. A scale of 255 (NaN) yields NaN.
#[inline]
pub fn element_to_f32(code: u8, scale: u8) -> f32 {
    e2m1_to_f32(code) * e8m0::to_f32(scale)
}

/// Decodes packed MXFP4 data.
///
/// `packed` holds two elements per byte, `scales` one byte per block of 32 elements, `out`
/// receives the values. Required: `out.len() == 2 * packed.len() == 32 * scales.len()`.
pub fn decode(packed: &[u8], scales: &[u8], out: &mut [f32]) -> Result<(), FormatError> {
    check_len(
        "mxfp4 packed bytes",
        scales.len() * BYTES_PER_BLOCK,
        packed.len(),
    )?;
    check_len("mxfp4 output", scales.len() * BLOCK, out.len())?;
    let blocks = packed.as_chunks::<BYTES_PER_BLOCK>().0;
    let values = out.as_chunks_mut::<BLOCK>().0;
    for ((bytes, &scale), values) in blocks.iter().zip(scales).zip(values) {
        let factor = e8m0::to_f32(scale);
        for (&byte, pair) in bytes.iter().zip(values.as_chunks_mut::<2>().0) {
            let (even, odd) = unpack(byte);
            *pair = [e2m1_to_f32(even) * factor, e2m1_to_f32(odd) * factor];
        }
    }
    Ok(())
}

/// Encodes values with given block scales and returns the packed bytes.
///
/// Each value is divided by the scale of its block (exactly, the scale is a power of two) and
/// rounded to the nearest E2M1 code, saturating at ±6. Required:
/// `values.len() == 32 * scales.len()`. NaN values and NaN scales are errors.
pub fn encode_with_scales(values: &[f32], scales: &[u8]) -> Result<Vec<u8>, FormatError> {
    check_len("mxfp4 values", scales.len() * BLOCK, values.len())?;
    let mut packed = Vec::with_capacity(values.len() / 2);
    let blocks = values.as_chunks::<BLOCK>().0;
    for (block, (chunk, &scale)) in blocks.iter().zip(scales).enumerate() {
        let exponent = e8m0::exponent(scale).ok_or(FormatError::InvalidScale { block })?;
        let factor = 2f64.powi(-exponent);
        for (pair_index, pair) in chunk.as_chunks::<2>().0.iter().enumerate() {
            let code = |offset: usize| {
                e2m1_from_f64(pair[offset] as f64 * factor).ok_or(FormatError::NotRepresentable {
                    index: block * BLOCK + pair_index * 2 + offset,
                })
            };
            packed.push(pack(code(0)?, code(1)?));
        }
    }
    Ok(packed)
}

/// Chooses the block scale for a block whose largest magnitude is `max_abs`.
///
/// This is the conversion given in the OCP MX specification: the shared exponent is
/// `floor(log2(max_abs)) - 2`, where 2 is the largest exponent of an E2M1 element. The largest
/// value of the block then lands in `[4, 8)` and saturates at 6 if it exceeds it. The exponent is
/// clamped to the E8M0 range. A block of zeros gets the scale 1.0.
///
/// Returns `None` if `max_abs` is NaN or infinite.
pub fn scale_for_max(max_abs: f32) -> Option<u8> {
    if !max_abs.is_finite() {
        return None;
    }
    let magnitude = max_abs.abs() as f64;
    if magnitude == 0.0 {
        return Some(e8m0::ONE);
    }
    // Every non-zero f32 is a normal f64, so the exponent field is floor(log2).
    let floor_log2 = ((magnitude.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    e8m0::from_exponent((floor_log2 - 2).clamp(-127, 127))
}

/// Encodes values as MXFP4 and returns `(packed, scales)`.
///
/// Scales are chosen per block with [`scale_for_max`]. `values.len()` must be a multiple of 32.
/// Non-finite values are errors.
pub fn encode(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>), FormatError> {
    if !values.len().is_multiple_of(BLOCK) {
        return Err(FormatError::LengthMismatch {
            what: "mxfp4 values (must be a multiple of 32)",
            expected: values.len().next_multiple_of(BLOCK),
            actual: values.len(),
        });
    }
    let mut scales = Vec::with_capacity(values.len() / BLOCK);
    for (block, chunk) in values.as_chunks::<BLOCK>().0.iter().enumerate() {
        let mut max_abs = 0f32;
        for (offset, value) in chunk.iter().enumerate() {
            if !value.is_finite() {
                return Err(FormatError::NotRepresentable {
                    index: block * BLOCK + offset,
                });
            }
            max_abs = max_abs.max(value.abs());
        }
        scales.push(scale_for_max(max_abs).ok_or(FormatError::InvalidScale { block })?);
    }
    let packed = encode_with_scales(values, &scales)?;
    Ok((packed, scales))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All 16 codes, written out by hand: `s ee m`.
    #[test]
    fn all_sixteen_codes() {
        let expected: [(u8, f32); 16] = [
            (0b0000, 0.0), // subnormal, m = 0
            (0b0001, 0.5), // subnormal, m = 1: 0.1b * 2^0
            (0b0010, 1.0), // 1.0b * 2^0
            (0b0011, 1.5), // 1.1b * 2^0
            (0b0100, 2.0), // 1.0b * 2^1
            (0b0101, 3.0), // 1.1b * 2^1
            (0b0110, 4.0), // 1.0b * 2^2
            (0b0111, 6.0), // 1.1b * 2^2
            (0b1000, -0.0),
            (0b1001, -0.5),
            (0b1010, -1.0),
            (0b1011, -1.5),
            (0b1100, -2.0),
            (0b1101, -3.0),
            (0b1110, -4.0),
            (0b1111, -6.0),
        ];
        for (code, value) in expected {
            let decoded = e2m1_to_f32(code);
            assert_eq!(decoded.to_bits(), value.to_bits(), "code {code:#06b}");
            assert_eq!(
                E2M1_VALUES[code as usize].to_bits(),
                value.to_bits(),
                "table entry {code}"
            );
            assert_eq!(e2m1_from_f32(value), Some(code), "encode {value}");
            // The high nibble of the argument is ignored.
            assert_eq!(e2m1_to_f32(code | 0xF0).to_bits(), value.to_bits());
        }
    }

    #[test]
    fn negative_zero_is_a_distinct_code() {
        assert!(e2m1_to_f32(8) == 0.0 && e2m1_to_f32(8).is_sign_negative());
        assert!(e2m1_to_f32(0) == 0.0 && e2m1_to_f32(0).is_sign_positive());
        assert_eq!(e2m1_from_f32(-0.0), Some(8));
        assert_eq!(e2m1_from_f32(0.0), Some(0));
        // Tiny negative values round to negative zero.
        assert_eq!(e2m1_from_f32(-0.1), Some(8));
    }

    #[test]
    fn rounding_is_nearest_with_ties_to_even() {
        let cases: [(f32, u8); 22] = [
            (0.24, 0),
            (0.25, 0), // tie between 0 (code 0) and 0.5 (code 1) -> even code 0
            (0.26, 1),
            (0.75, 2), // tie between 0.5 (code 1) and 1.0 (code 2) -> 1.0
            (1.25, 2), // tie between 1.0 (code 2) and 1.5 (code 3) -> 1.0
            (1.26, 3),
            (1.75, 4), // tie between 1.5 (code 3) and 2.0 (code 4) -> 2.0
            (2.49, 4),
            (2.5, 4), // tie between 2 (code 4) and 3 (code 5) -> 2
            (2.51, 5),
            (3.5, 6), // tie between 3 (code 5) and 4 (code 6) -> 4
            (3.49, 5),
            (4.99, 6),
            (5.0, 6), // tie between 4 (code 6) and 6 (code 7) -> 4
            (5.01, 7),
            (6.0, 7),
            (6.01, 7), // saturates
            (1.0e30, 7),
            (f32::INFINITY, 7),
            (-5.0, 14),
            (-7.0, 15),
            (f32::NEG_INFINITY, 15),
        ];
        for (value, code) in cases {
            assert_eq!(e2m1_from_f32(value), Some(code), "value {value}");
        }
        assert_eq!(e2m1_from_f32(f32::NAN), None);
    }

    #[test]
    fn nibble_order() {
        // Low nibble = even element, high nibble = odd element.
        assert_eq!(unpack(0x72), (0x2, 0x7));
        assert_eq!(pack(0x2, 0x7), 0x72);
        for byte in 0..=u8::MAX {
            let (even, odd) = unpack(byte);
            assert_eq!(pack(even, odd), byte);
        }
    }

    #[test]
    fn hand_computed_block() {
        // Block 0 with scale 2^-3 (code 124), block 1 with scale 2^1 (code 128).
        let mut packed = [0u8; 32];
        packed[0] = 0x72; // elements 0, 1: codes 2, 7 -> 1.0, 6.0
        packed[1] = 0x9B; // elements 2, 3: codes 11, 9 -> -1.5, -0.5
        packed[15] = 0x18; // elements 30, 31: codes 8, 1 -> -0.0, 0.5
        packed[16] = 0x5F; // elements 32, 33: codes 15, 5 -> -6.0, 3.0
        let scales = [124u8, 128u8];
        let mut out = [f32::NAN; 64];
        decode(&packed, &scales, &mut out).unwrap();
        assert_eq!(out[0], 0.125); // 1.0 * 2^-3
        assert_eq!(out[1], 0.75); // 6.0 * 2^-3
        assert_eq!(out[2], -0.1875); // -1.5 * 2^-3
        assert_eq!(out[3], -0.0625); // -0.5 * 2^-3
        assert!(out[30] == 0.0 && out[30].is_sign_negative());
        assert_eq!(out[31], 0.0625);
        assert_eq!(out[32], -12.0); // -6.0 * 2^1
        assert_eq!(out[33], 6.0); // 3.0 * 2^1
        for (index, value) in out.iter().enumerate() {
            if ![0, 1, 2, 3, 30, 31, 32, 33].contains(&index) {
                assert!(*value == 0.0 && value.is_sign_positive(), "element {index}");
            }
        }
        // Encoding with the same scales gives the same bytes back.
        assert_eq!(encode_with_scales(&out, &scales).unwrap(), packed);
    }

    #[test]
    fn every_code_with_every_scale() {
        for scale in 0..=u8::MAX {
            for code in 0..16u8 {
                let value = element_to_f32(code, scale);
                if scale == e8m0::NAN {
                    assert!(value.is_nan());
                    continue;
                }
                let exact = E2M1_VALUES[code as usize] as f64 * 2f64.powi(scale as i32 - 127);
                if exact.abs() > f32::MAX as f64 {
                    // Only scales 253 and 254 with the largest codes leave the f32 range.
                    assert!(
                        scale >= 253 && value.is_infinite(),
                        "code {code} scale {scale}"
                    );
                } else {
                    assert_eq!(value as f64, exact, "code {code} scale {scale}");
                    assert_eq!(value.is_sign_negative(), code >= 8);
                }
            }
        }
        // Largest scale for which every code stays finite.
        for code in 0..16u8 {
            assert!(element_to_f32(code, 252).is_finite());
        }
        assert!(element_to_f32(7, 253).is_infinite());
        // Smallest scale: 0.5 * 2^-127 = 2^-128, still exact as an f32 subnormal.
        assert_eq!(element_to_f32(1, 0), f32::from_bits(1 << 21));
    }

    #[test]
    fn length_checks() {
        let mut out = [0f32; 32];
        assert!(decode(&[0; 16], &[127], &mut out).is_ok());
        assert!(decode(&[0; 15], &[127], &mut out).is_err());
        assert!(decode(&[0; 16], &[127, 127], &mut out).is_err());
        assert!(decode(&[0; 16], &[127], &mut out[..31]).is_err());
        assert!(encode_with_scales(&out[..31], &[127]).is_err());
        assert!(encode(&out[..31]).is_err());
    }

    #[test]
    fn scale_selection() {
        // floor(log2(max)) - 2.
        assert_eq!(scale_for_max(6.0), Some(127)); // 2 - 2 = 0
        assert_eq!(scale_for_max(4.0), Some(127));
        assert_eq!(scale_for_max(7.9), Some(127)); // lands in [4, 8), saturates at 6
        assert_eq!(scale_for_max(8.0), Some(128));
        assert_eq!(scale_for_max(3.9), Some(126));
        assert_eq!(scale_for_max(1.0), Some(125));
        assert_eq!(scale_for_max(0.02), Some(119)); // floor(log2(0.02)) = -6
        assert_eq!(scale_for_max(-0.02), Some(119));
        assert_eq!(scale_for_max(0.0), Some(127));
        assert_eq!(scale_for_max(f32::MAX), Some(252)); // 127 - 2
        assert_eq!(scale_for_max(f32::from_bits(1)), Some(0)); // clamped
        assert_eq!(scale_for_max(f32::NAN), None);
        assert_eq!(scale_for_max(f32::INFINITY), None);
    }

    #[test]
    fn encode_then_decode_is_stable() {
        // Values on the grid survive unchanged; decode(encode(x)) is a fixed point in general.
        let mut values = [0f32; 64];
        for (index, value) in values.iter_mut().enumerate() {
            let code = (index % 16) as u8;
            *value = E2M1_VALUES[code as usize] * if index < 32 { 0.25 } else { 8.0 };
        }
        let (packed, scales) = encode(&values).unwrap();
        assert_eq!(scales, [125, 130]); // 6 * 0.25 = 1.5 -> 0 - 2; 6 * 8 = 48 -> 5 - 2
        let mut decoded = [0f32; 64];
        decode(&packed, &scales, &mut decoded).unwrap();
        for (a, b) in values.iter().zip(&decoded) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let rough: Vec<f32> = (0..96)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let (packed, scales) = encode(&rough).unwrap();
        let mut once = vec![0f32; 96];
        decode(&packed, &scales, &mut once).unwrap();
        let (packed_again, scales_again) = encode(&once).unwrap();
        let mut twice = vec![0f32; 96];
        decode(&packed_again, &scales_again, &mut twice).unwrap();
        assert_eq!(once, twice);
        // The error of one element is at most half the largest step (1 * scale) plus saturation.
        for ((value, decoded), block) in rough.iter().zip(&once).zip((0..96).map(|i| i / 32)) {
            let scale = e8m0::to_f32(scales[block]);
            assert!(
                (value - decoded).abs() <= 2.0 * scale,
                "{value} vs {decoded}"
            );
        }
    }

    #[test]
    fn encode_rejects_non_finite() {
        let mut values = [0f32; 32];
        values[5] = f32::NAN;
        assert_eq!(
            encode(&values).unwrap_err(),
            FormatError::NotRepresentable { index: 5 }
        );
        assert_eq!(
            encode_with_scales(&values, &[127]).unwrap_err(),
            FormatError::NotRepresentable { index: 5 }
        );
        values[5] = 1.0;
        assert_eq!(
            encode_with_scales(&values, &[255]).unwrap_err(),
            FormatError::InvalidScale { block: 0 }
        );
    }
}
