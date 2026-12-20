//! Element and scale codes of the weight formats, decoded from their
//! definitions (exact for every code; no tables).

/// bfloat16: the upper half of a binary32.
#[inline]
pub fn bf16(code: u16) -> f32 {
    f32::from_bits(u32::from(code) << 16)
}

/// E8M0 scale byte: `2^(e - 127)`; `0` is `2^-127` (a subnormal binary32),
/// `255` is NaN.
#[inline]
pub fn e8m0(code: u8) -> f32 {
    match code {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(code) << 23),
    }
}

/// FP8-E4M3: sign, four exponent bits (bias 7), three mantissa bits;
/// exponent 0 is subnormal (`m/8 * 2^-6`); `S.1111.111` is NaN.
#[inline]
pub fn e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = (code >> 3) & 15;
    let m = code & 7;
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    let mag = if e == 0 {
        f32::from(m) * (1.0 / 512.0)
    } else {
        f32::from_bits((u32::from(e) + 120) << 23 | u32::from(m) << 20)
    };
    sign * mag
}

/// MXFP4 element (E2M1): sign, two exponent bits, one mantissa bit;
/// exponent 0 gives `0` or `0.5`, otherwise `(1 + m/2) * 2^(e-1)`.
#[inline]
pub fn e2m1(code: u8) -> f32 {
    let sign = if code & 8 != 0 { -1.0 } else { 1.0 };
    let e = (code >> 1) & 3;
    let m = code & 1;
    let mag = if e == 0 {
        0.5 * f32::from(m)
    } else {
        (1.0 + 0.5 * f32::from(m)) * f32::from_bits((u32::from(e) + 126) << 23)
    };
    sign * mag
}

/// The two codes of a packed MXFP4 byte: (even element, odd element).
#[inline]
pub fn nibbles(byte: u8) -> (u8, u8) {
    (byte & 15, byte >> 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_decode_to_their_definitions() {
        assert_eq!(bf16(0x3f80), 1.0);
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(0), 2f32.powi(-127));
        assert!(e8m0(255).is_nan());
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert_eq!(e4m3(0xb8), -1.0);
        assert!(e4m3(0x7f).is_nan());
        let mx: Vec<f32> = (0..8).map(e2m1).collect();
        assert_eq!(mx, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
        assert_eq!(e2m1(15), -6.0);
        assert_eq!(nibbles(0xa3), (3, 10));
    }
}
