//! bfloat16: the upper 16 bits of an IEEE 754 binary32.
//!
//! Layout: 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits. Decoding is exact: append 16
//! zero bits. Encoding rounds to nearest, ties to even.

use super::check_len;
use crate::error::FormatError;

/// Decodes one bfloat16 bit pattern. Exact for every pattern, including NaN payloads.
#[inline]
pub fn to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Encodes an `f32` as bfloat16, rounding to nearest with ties to even.
///
/// Values beyond the largest finite bfloat16 round to infinity, as IEEE rounding prescribes. NaN
/// stays NaN (the sign and the upper payload bits are kept).
#[inline]
pub fn from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        let upper = (bits >> 16) as u16;
        // A NaN whose payload sits only in the dropped bits would turn into infinity.
        return if upper & 0x007F == 0 {
            upper | 0x0040
        } else {
            upper
        };
    }
    // Add half of the dropped range minus one, plus the lowest kept bit: this rounds to nearest
    // and resolves ties towards an even result. A carry into the exponent is the correct result.
    let lowest_kept = (bits >> 16) & 1;
    ((bits + 0x7FFF + lowest_kept) >> 16) as u16
}

/// Decodes little-endian bfloat16 bytes into `out`.
///
/// `bytes.len()` must be `2 * out.len()`.
pub fn decode(bytes: &[u8], out: &mut [f32]) -> Result<(), FormatError> {
    check_len("bf16 bytes", out.len() * 2, bytes.len())?;
    for (pair, value) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *value = to_f32(u16::from_le_bytes(*pair));
    }
    Ok(())
}

/// Encodes `values` as little-endian bfloat16 bytes.
pub fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| from_f32(v).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_values() {
        // sign | exponent (8) | mantissa (7)
        assert_eq!(to_f32(0x0000), 0.0);
        assert!(to_f32(0x8000) == 0.0 && to_f32(0x8000).is_sign_negative());
        assert_eq!(to_f32(0x3F80), 1.0); // exponent 127, mantissa 0
        assert_eq!(to_f32(0xBF80), -1.0);
        assert_eq!(to_f32(0x3FC0), 1.5); // mantissa 0b1000000 = 1/2
        assert_eq!(to_f32(0x4000), 2.0);
        assert_eq!(to_f32(0x3F00), 0.5);
        assert_eq!(to_f32(0x3F81), 1.0 + 1.0 / 128.0); // one mantissa step
        assert_eq!(to_f32(0x4049), 3.140625); // 1.5703125 * 2
        assert_eq!(to_f32(0x7F80), f32::INFINITY);
        assert_eq!(to_f32(0xFF80), f32::NEG_INFINITY);
        assert!(to_f32(0x7FC0).is_nan());
        assert!(to_f32(0xFF81).is_nan());
        // Largest finite: (2 - 2^-7) * 2^127.
        assert_eq!(to_f32(0x7F7F), (2.0 - 1.0 / 128.0) * 2f32.powi(127));
        // Smallest normal and subnormals: mantissa step is 2^-7 of 2^-126.
        // (Written with divisions: `powi` with a large negative exponent underflows on the way.)
        let smallest = f32::MIN_POSITIVE / 128.0; // 2^-133
        assert_eq!(to_f32(0x0080), f32::MIN_POSITIVE); // 2^-126
        assert_eq!(to_f32(0x0001), smallest);
        assert_eq!(to_f32(0x007F), 127.0 * smallest);
    }

    #[test]
    fn every_pattern_round_trips() {
        for bits in 0..=u16::MAX {
            let value = to_f32(bits);
            assert_eq!(value.to_bits(), (bits as u32) << 16);
            assert_eq!(from_f32(value), bits, "pattern {bits:#06x}");
        }
    }

    #[test]
    fn rounding_is_nearest_even() {
        let step = 1.0 / 128.0; // spacing of bfloat16 in [1, 2)
        // Just below, at and just above the midpoint between 1.0 (even) and 1 + step (odd).
        assert_eq!(from_f32(1.0 + step * 0.49), 0x3F80);
        assert_eq!(from_f32(1.0 + step * 0.5), 0x3F80); // tie -> even
        assert_eq!(from_f32(1.0 + step * 0.51), 0x3F81);
        // Midpoint between 1 + step (odd) and 1 + 2 step (even).
        assert_eq!(from_f32(1.0 + step * 1.5), 0x3F82); // tie -> even
        assert_eq!(from_f32(-(1.0 + step * 1.5)), 0xBF82);
        // Carry into the exponent: just below 2.0.
        assert_eq!(from_f32(2.0 - step * 0.25), 0x4000);
        // Overflow to infinity.
        assert_eq!(from_f32(f32::MAX), 0x7F80);
        assert_eq!(from_f32(f32::MIN), 0xFF80);
        // Subnormal input: the smallest f32 rounds to zero and keeps its sign.
        assert_eq!(from_f32(f32::from_bits(1)), 0x0000);
        assert_eq!(from_f32(-f32::from_bits(1)), 0x8000);
        // Exactly half of the smallest bfloat16 subnormal: tie -> even -> zero.
        let half_step = f32::MIN_POSITIVE / 256.0; // 2^-134
        assert_eq!(from_f32(half_step), 0x0000);
        assert_eq!(from_f32(half_step * 1.5), 0x0001);
    }

    #[test]
    fn nan_stays_nan() {
        assert!(to_f32(from_f32(f32::NAN)).is_nan());
        // Payload only in the low 16 bits.
        let low_payload = f32::from_bits(0x7F80_0001);
        assert!(low_payload.is_nan());
        assert_eq!(from_f32(low_payload), 0x7FC0);
        let negative = f32::from_bits(0xFF80_0001);
        assert_eq!(from_f32(negative), 0xFFC0);
    }

    #[test]
    fn slices() {
        let bytes = [0x80, 0x3F, 0x00, 0xC0, 0x00, 0x80];
        let mut out = [0f32; 3];
        decode(&bytes, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.0);
        assert!(out[2] == 0.0 && out[2].is_sign_negative());
        assert_eq!(encode(&out), bytes);
        assert!(decode(&bytes[..5], &mut out).is_err());
        assert!(decode(&bytes, &mut out[..2]).is_err());
    }
}
