//! E8M0: an 8-bit power-of-two scale.
//!
//! The byte `e` stands for `2^(e - 127)`. There is no sign and no mantissa. Following the OCP
//! Microscaling specification the byte 255 is NaN. The byte equals the biased exponent field of
//! an IEEE 754 binary32, which is how the conversions below work.

/// Code that represents NaN.
pub const NAN: u8 = 0xFF;

/// Code of the scale 1.0.
pub const ONE: u8 = 127;

/// Decodes an E8M0 scale to `f32`.
///
/// Every code is exact: `1..=254` are normal powers of two, `0` is `2^-127` (a subnormal `f32`),
/// `255` is NaN.
#[inline]
pub fn to_f32(code: u8) -> f32 {
    match code {
        0 => f32::from_bits(1 << 22),
        NAN => f32::NAN,
        _ => f32::from_bits((code as u32) << 23),
    }
}

/// The exponent `e - 127` of a scale, or `None` for the NaN code.
#[inline]
pub fn exponent(code: u8) -> Option<i32> {
    (code != NAN).then_some(code as i32 - 127)
}

/// Encodes an exact positive power of two in `2^-127 ..= 2^127`.
///
/// Returns `None` for everything else (zero, negative numbers, non powers of two, infinities,
/// NaN). No rounding takes place.
#[inline]
pub fn from_f32(scale: f32) -> Option<u8> {
    let bits = scale.to_bits();
    if bits == 1 << 22 {
        return Some(0);
    }
    let exponent = bits >> 23; // includes the sign bit, which must be zero
    let mantissa = bits & 0x007F_FFFF;
    (mantissa == 0 && (1..=254).contains(&exponent)).then_some(exponent as u8)
}

/// Encodes the exponent `p` of the scale `2^p`, for `p` in `-127 ..= 127`.
#[inline]
pub fn from_exponent(p: i32) -> Option<u8> {
    (-127..=127).contains(&p).then_some((p + 127) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_values() {
        assert_eq!(to_f32(127), 1.0);
        assert_eq!(to_f32(128), 2.0);
        assert_eq!(to_f32(126), 0.5);
        assert_eq!(to_f32(117), 1.0 / 1024.0);
        assert_eq!(to_f32(137), 1024.0);
        assert_eq!(to_f32(1), f32::MIN_POSITIVE); // 2^-126
        assert_eq!(to_f32(0), f32::MIN_POSITIVE / 2.0); // 2^-127, subnormal
        assert_eq!(to_f32(254), 2f32.powi(127));
        assert!(to_f32(255).is_nan());
    }

    #[test]
    fn every_code() {
        for code in 0..=254u8 {
            let value = to_f32(code);
            assert_eq!(value as f64, 2f64.powi(code as i32 - 127), "code {code}");
            assert_eq!(from_f32(value), Some(code));
            assert_eq!(exponent(code), Some(code as i32 - 127));
            assert_eq!(from_exponent(code as i32 - 127), Some(code));
        }
        assert_eq!(exponent(255), None);
        assert_eq!(from_exponent(128), None);
        assert_eq!(from_exponent(-128), None);
    }

    #[test]
    fn rejects_what_is_not_a_power_of_two() {
        for value in [
            0.0,
            -0.0,
            -1.0,
            3.0,
            1.5,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(1),       // 2^-149: a power of two, but out of range
            f32::from_bits(1 << 21), // 2^-128
            f32::from_bits(3 << 21), // subnormal, not a power of two
        ] {
            assert_eq!(from_f32(value), None, "{value:e}");
        }
    }
}
