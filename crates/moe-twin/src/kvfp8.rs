//! FP8 storage of key, value and indexer-key vectors (the scalar twin of
//! the kernels that write and read the stores in this precision).
//!
//! Every vector (one key, one value or one indexer key of one token) is
//! stored as E4M3 codes with one power-of-two scale `2^k`: `k` is the
//! smallest integer with `max|v| <= 448 * 2^k` (0 for a vector of zeros),
//! every element is `v * 2^-k` rounded to the nearest E4M3 value (ties to
//! the even code). `v * 2^-k` and the decoded `e4m3(c) * 2^k` are exact in
//! `f32`, so the only rounding is the one to the E4M3 grid. The functions
//! use integer operations on the bits only; the kernels repeat them.

/// Smallest and largest scale exponent.
pub const K_RANGE: std::ops::RangeInclusive<i32> = -100..=100;

/// The scale exponent `k` of a vector with largest magnitude `max_abs`.
pub fn scale_exp(max_abs: f32) -> i32 {
    let b = max_abs.to_bits() & 0x7FFF_FFFF;
    // Below 2^-100 (and zero): nothing to scale.
    if b < 0x0D80_0000 {
        return 0;
    }
    let e = (b >> 23) as i32 - 127;
    // 448 = 1.75 * 2^8: a mantissa above 1.75 needs one more octave.
    let k = e - 8 + i32::from((b & 0x7F_FFFF) > 0x60_0000);
    k.clamp(*K_RANGE.start(), *K_RANGE.end())
}

/// `2^k` for `k` in [`K_RANGE`].
pub fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// The E4M3 code nearest to `x` (`|x| <= 448`), ties to the even code.
pub fn encode(x: f32) -> u8 {
    let b = x.to_bits();
    let sign = (b >> 24) & 0x80;
    let a = b & 0x7FFF_FFFF;
    let mag = if a < 0x3C80_0000 {
        // Below 2^-6: multiples of 2^-9 (subnormal E4M3); 8 is 2^-6.
        let y = f32::from_bits(a) * 512.0;
        let m = y as u32;
        let frac = y - m as f32;
        m + u32::from(frac > 0.5 || (frac == 0.5 && m & 1 == 1))
    } else {
        let r = a + 0x7_FFFF + ((a >> 20) & 1);
        let e = (r >> 23) - 120;
        (e << 3) | ((r >> 20) & 7)
    };
    (sign | mag) as u8
}

/// The value of an E4M3 code (never NaN for codes [`encode`] gives).
pub fn decode(c: u8) -> f32 {
    let c = u32::from(c);
    let e = (c >> 3) & 15;
    let m = c & 7;
    let mag = if e == 0 {
        m as f32 * 0.001_953_125
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    };
    if c & 128 != 0 { -mag } else { mag }
}

/// Codes and scale exponent of a vector.
pub fn encode_vector(v: &[f32]) -> (Vec<u8>, i32) {
    let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let k = scale_exp(max);
    let inv = pow2(-k);
    (v.iter().map(|x| encode(x * inv)).collect(), k)
}

/// The values of codes with scale exponent `k`.
pub fn decode_vector(codes: &[u8], k: i32) -> Vec<f32> {
    let s = pow2(k);
    codes.iter().map(|c| decode(*c) * s).collect()
}

/// A vector rounded to its FP8 storage (encode, then decode).
pub fn round_vector(v: &[f32]) -> Vec<f32> {
    let (c, k) = encode_vector(v);
    decode_vector(&c, k)
}

/// Codes packed four to a word (little endian), followed by the scale as
/// `f32` bits: the record layout of one vector in the stores.
pub fn pack_words(codes: &[u8], k: i32) -> Vec<u32> {
    let mut out: Vec<u32> = codes
        .chunks(4)
        .map(|q| {
            q.iter()
                .enumerate()
                .fold(0u32, |w, (i, c)| w | (u32::from(*c) << (8 * i)))
        })
        .collect();
    out.push(pow2(k).to_bits());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::e4m3;

    #[test]
    fn decoding_matches_the_format_definition() {
        for c in 0..=255u8 {
            if c & 0x7F == 0x7F {
                continue; // NaN
            }
            assert_eq!(decode(c).to_bits(), e4m3(c).to_bits(), "code {c:#04x}");
        }
    }

    #[test]
    fn every_value_of_the_grid_encodes_to_itself_and_rounding_is_to_nearest_even() {
        for c in 0..=255u8 {
            if c & 0x7F == 0x7F {
                continue;
            }
            let v = decode(c);
            let back = encode(v);
            assert_eq!(decode(back).to_bits(), v.to_bits(), "code {c:#04x}");
        }
        // Midpoints round to the even mantissa: 1.0625 lies between 1 and 1.125.
        assert_eq!(decode(encode(1.0625)), 1.0);
        assert_eq!(decode(encode(1.1875)), 1.25);
        assert_eq!(decode(encode(-1.0625)), -1.0);
        // Subnormal range: 2^-10 is half of 2^-9, ties to even (0).
        assert_eq!(decode(encode(0.000_976_562_5)), 0.0);
        assert_eq!(decode(encode(0.000_976_562_5 * 3.0)), 0.003_906_25);
        // Largest value and the boundary to the normal range.
        assert_eq!(decode(encode(448.0)), 448.0);
        assert_eq!(decode(encode(0.015_625)), 0.015_625);
        // Against an exhaustive nearest search on a fine sweep.
        let grid: Vec<f32> = (0..=255u8)
            .filter(|c| c & 0x7F != 0x7F)
            .map(decode)
            .collect();
        let mut x = -448.0f32;
        while x <= 448.0 {
            let got = decode(encode(x));
            let best = grid
                .iter()
                .map(|g| (g - x).abs())
                .fold(f32::INFINITY, f32::min);
            assert!((got - x).abs() <= best, "{x}: {got}");
            x += 0.013_7;
        }
    }

    #[test]
    fn the_scale_keeps_the_largest_value_in_range() {
        for m in [
            448.0f32, 449.0, 256.0, 255.9, 224.0, 1.0, 3.0e-3, 7.5e8, 1e-31,
        ] {
            let k = scale_exp(m);
            let x = m * pow2(-k);
            assert!(x <= 448.0, "{m}");
            if m > 1e-30 {
                assert!(x > 224.0, "{m}: not the smallest octave");
            }
        }
        assert_eq!(scale_exp(0.0), 0);
        let v: Vec<f32> = (0..256).map(|i| (i as f32 - 100.0) * 0.731).collect();
        let r = round_vector(&v);
        let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        for (a, b) in v.iter().zip(&r) {
            // Relative step of E4M3 is 2^-3; the error is at most half a step.
            assert!(
                (a - b).abs() <= max / 448.0 * 16.0 + a.abs() / 16.0,
                "{a} {b}"
            );
        }
        let (codes, k) = encode_vector(&v);
        let w = pack_words(&codes, k);
        assert_eq!(w.len(), 65);
        assert_eq!(f32::from_bits(w[64]), pow2(k));
        assert_eq!(w[0] & 0xFF, u32::from(codes[0]));
    }
}
