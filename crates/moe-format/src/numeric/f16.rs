//! IEEE 754 binary16 ("half precision").
//!
//! Layout: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits. Every binary16 value is
//! exactly representable as `f32`, so decoding is exact. Encoding rounds to nearest, ties to
//! even.

use super::check_len;
use crate::error::FormatError;

/// Decodes one binary16 bit pattern. Exact for every pattern; NaN payloads are kept.
#[inline]
pub fn to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x03FF) as u32;
    let out = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            // Subnormal: mantissa * 2^-24. Shift the leading one up to the implicit position.
            let shift = mantissa.leading_zeros() - 21;
            let mantissa = (mantissa << shift) & 0x03FF;
            // A subnormal has the exponent of the smallest normal (2^-14); each shift lowers it.
            let exponent = 127 - 14 - shift;
            sign | (exponent << 23) | (mantissa << 13)
        }
        0x1F => sign | 0x7F80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(out)
}

/// Encodes an `f32` as binary16, rounding to nearest with ties to even.
///
/// Values beyond the largest finite binary16 (65504) round to infinity when they are at or above
/// the rounding boundary 65520. NaN stays NaN.
#[inline]
pub fn from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;

    if exponent == 0xFF {
        if mantissa == 0 {
            return sign | 0x7C00;
        }
        // Keep the upper payload bits; make sure the result is not an infinity.
        let payload = (mantissa >> 13) as u16;
        return sign | 0x7C00 | if payload == 0 { 0x0200 } else { payload };
    }

    // Exponent in binary16 bias.
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exponent <= 0 {
        // Result is subnormal or zero. Below 2^-25 everything rounds to zero; this also covers
        // f32 zeros and subnormals.
        if half_exponent < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32; // 14 ..= 24
        let kept = mantissa >> shift;
        let dropped = mantissa & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let round_up = dropped > half || (dropped == half && kept & 1 == 1);
        // A carry out of the subnormal range lands on the smallest normal, which is correct.
        return sign | (kept + round_up as u32) as u16;
    }
    let kept = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let dropped = mantissa & 0x1FFF;
    let round_up = dropped > 0x1000 || (dropped == 0x1000 && kept & 1 == 1);
    // A carry may run into the exponent and up to infinity (0x7C00), which is correct.
    sign | (kept + round_up as u32) as u16
}

/// Decodes little-endian binary16 bytes into `out`.
///
/// `bytes.len()` must be `2 * out.len()`.
pub fn decode(bytes: &[u8], out: &mut [f32]) -> Result<(), FormatError> {
    check_len("f16 bytes", out.len() * 2, bytes.len())?;
    for (pair, value) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *value = to_f32(u16::from_le_bytes(*pair));
    }
    Ok(())
}

/// Encodes `values` as little-endian binary16 bytes.
pub fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| from_f32(v).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent decoder that uses floating point arithmetic instead of bit assembly.
    fn reference(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = ((bits >> 10) & 0x1F) as i32;
        let mantissa = (bits & 0x03FF) as f64;
        match exponent {
            0 => sign * mantissa * 2f64.powi(-24),
            0x1F if mantissa == 0.0 => sign * f64::INFINITY,
            0x1F => f64::NAN,
            _ => sign * (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15),
        }
    }

    #[test]
    fn hand_computed_values() {
        assert_eq!(to_f32(0x0000), 0.0);
        assert!(to_f32(0x8000) == 0.0 && to_f32(0x8000).is_sign_negative());
        assert_eq!(to_f32(0x3C00), 1.0); // exponent 15
        assert_eq!(to_f32(0xBC00), -1.0);
        assert_eq!(to_f32(0x3E00), 1.5);
        assert_eq!(to_f32(0x4000), 2.0);
        assert_eq!(to_f32(0xC000), -2.0);
        assert_eq!(to_f32(0x3C01), 1.0 + 1.0 / 1024.0);
        assert_eq!(to_f32(0x3555), 1365.0 / 4096.0); // nearest binary16 to 1/3: 1.0101010101b / 4
        assert_eq!(to_f32(0x7BFF), 65504.0); // largest finite
        assert_eq!(to_f32(0x0400), 2f32.powi(-14)); // smallest normal
        assert_eq!(to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(to_f32(0x03FF), 1023.0 * 2f32.powi(-24)); // largest subnormal
        assert_eq!(to_f32(0x0200), 2f32.powi(-15));
        assert_eq!(to_f32(0x7C00), f32::INFINITY);
        assert_eq!(to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(to_f32(0x7E00).is_nan());
        assert!(to_f32(0x7C01).is_nan());
        assert!(to_f32(0xFFFF).is_nan());
    }

    #[test]
    fn every_pattern_matches_the_arithmetic_reference_and_round_trips() {
        for bits in 0..=u16::MAX {
            let value = to_f32(bits);
            let expected = reference(bits);
            if expected.is_nan() {
                assert!(value.is_nan(), "pattern {bits:#06x}");
            } else {
                assert_eq!(value as f64, expected, "pattern {bits:#06x}");
                assert_eq!(
                    value.is_sign_negative(),
                    bits & 0x8000 != 0,
                    "pattern {bits:#06x}"
                );
            }
            assert_eq!(from_f32(value), bits, "pattern {bits:#06x}");
        }
    }

    #[test]
    fn rounding_is_nearest_even() {
        let step = 1.0 / 1024.0; // spacing in [1, 2)
        assert_eq!(from_f32(1.0 + step * 0.49), 0x3C00);
        assert_eq!(from_f32(1.0 + step * 0.5), 0x3C00); // tie -> even
        assert_eq!(from_f32(1.0 + step * 0.51), 0x3C01);
        assert_eq!(from_f32(1.0 + step * 1.5), 0x3C02); // tie -> even
        assert_eq!(from_f32(-(1.0 + step * 1.5)), 0xBC02);
        assert_eq!(from_f32(2.0 - step * 0.25), 0x4000); // carry into the exponent
        // Overflow boundary: 65520 is the midpoint between 65504 and 2^16.
        assert_eq!(from_f32(65519.0), 0x7BFF);
        assert_eq!(from_f32(65520.0), 0x7C00); // tie -> even mantissa -> infinity
        assert_eq!(from_f32(1.0e9), 0x7C00);
        assert_eq!(from_f32(-1.0e9), 0xFC00);
        assert_eq!(from_f32(f32::INFINITY), 0x7C00);
        // Subnormal range: spacing is 2^-24.
        let tiny = 2f32.powi(-24);
        assert_eq!(from_f32(tiny * 0.5), 0x0000); // tie -> even -> zero
        assert_eq!(from_f32(tiny * 0.75), 0x0001);
        assert_eq!(from_f32(tiny * 1.5), 0x0002); // tie -> even
        assert_eq!(from_f32(tiny * 2.5), 0x0002); // tie -> even
        assert_eq!(from_f32(tiny * 0.49), 0x0000);
        assert_eq!(from_f32(-tiny * 0.25), 0x8000);
        assert_eq!(from_f32(tiny * 1023.5), 0x0400); // tie -> even -> smallest normal
        assert_eq!(from_f32(f32::from_bits(1)), 0x0000);
        assert_eq!(from_f32(0.0), 0x0000);
        assert_eq!(from_f32(-0.0), 0x8000);
    }

    #[test]
    fn nan_stays_nan() {
        assert!(to_f32(from_f32(f32::NAN)).is_nan());
        assert_eq!(from_f32(f32::from_bits(0x7F80_0001)), 0x7E00);
        assert_eq!(from_f32(f32::from_bits(0xFF80_0001)), 0xFE00);
    }

    #[test]
    fn slices() {
        let bytes = [0x00, 0x3C, 0x00, 0xC0];
        let mut out = [0f32; 2];
        decode(&bytes, &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
        assert_eq!(encode(&out), bytes);
        assert!(decode(&bytes[..3], &mut out).is_err());
    }
}
