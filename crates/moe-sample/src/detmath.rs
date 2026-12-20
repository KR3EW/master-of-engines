//! Deterministic `ln` and `exp` for `f64`.
//!
//! The system math library is allowed to differ in the last bit between platforms, and a sampler
//! whose result must be bit-identical everywhere cannot depend on that. Both functions here use
//! only IEEE 754 addition, subtraction, multiplication, division and bit manipulation, all of
//! which are correctly rounded on every conforming target. Rust never contracts `a * b + c` into
//! a fused multiply-add on its own, so the sequence of rounded operations is fixed.
//!
//! Accuracy (checked against the standard library in the tests): `ln` is within `2e-15` relative
//! error (absolute near 1), `exp` within `1e-15` relative error. Neither is correctly rounded, and
//! neither needs to be: the sampler only requires that every platform computes the *same* value
//! and that the value is far closer to the true one than any difference that could matter
//! statistically (see [`mod@crate::noise`]).

// The split of ln 2 used for exact argument reduction: `LN2_HI` has its low 20 mantissa bits
// zero, so `k * LN2_HI` is exact for every exponent `k` that can occur.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const SQRT_2: f64 = f64::from_bits(0x3ff6_a09e_667f_3bcd);

/// Coefficients `1 / (2n + 1)` of the series `atanh(s) = s + s^3/3 + s^5/5 + ...`.
const ATANH_COEFF: [f64; 14] = [
    1.0,
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
];

/// Coefficients `1 / n!` for `n = 0..=13`.
const INV_FACT: [f64; 14] = [
    1.0,
    1.0,
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5_040.0,
    1.0 / 40_320.0,
    1.0 / 362_880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
    1.0 / 6_227_020_800.0,
];

/// `2 * atanh(s)` for `|s| <= 0.1716` (`s^2 <= 0.0295`).
///
/// Fourteen terms leave a truncation error below `0.0295^14 / 29 < 2e-23` relative to `s`.
#[inline]
pub(crate) fn two_atanh(s: f64) -> f64 {
    let s2 = s * s;
    let mut p = ATANH_COEFF[13];
    let mut n = 13;
    while n > 0 {
        n -= 1;
        p = p * s2 + ATANH_COEFF[n];
    }
    2.0 * s * p
}

/// Natural logarithm, bit-identical on every IEEE 754 platform.
///
/// Returns NaN for negative input and NaN input, negative infinity for zero and positive infinity
/// for positive infinity.
#[must_use]
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    let (x, bias) = if x < f64::MIN_POSITIVE {
        // Subnormal: scale into the normal range (exact, a power of two).
        (x * f64::from_bits(0x4350_0000_0000_0000), 54)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023 - bias;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // m is in (sqrt(1/2), sqrt(2)], so |s| <= 0.1716.
    let s = (m - 1.0) / (m + 1.0);
    let r = two_atanh(s);
    let e = e as f64;
    e * LN2_HI + (e * LN2_LO + r)
}

/// `2^k` for `-1022 <= k <= 1023`.
#[inline]
fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Exponential function, bit-identical on every IEEE 754 platform.
///
/// Returns `0.0` below the underflow threshold and positive infinity above the overflow
/// threshold; NaN stays NaN.
#[must_use]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.14 {
        return 0.0;
    }
    let k = (x * INV_LN2 + 0.5).floor();
    // |r| <= ln(2) / 2 = 0.3466; the truncated term r^14 / 14! is below 5e-18.
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = INV_FACT[13];
    let mut n = 13;
    while n > 0 {
        n -= 1;
        p = p * r + INV_FACT[n];
    }
    let k = k as i32;
    if k >= -1022 {
        if k <= 1023 {
            p * pow2(k)
        } else {
            p * pow2(k - 1) * 2.0
        }
    } else {
        p * pow2(k + 100) * pow2(-100)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN: [u64; 6] = [
        0x40026bb1bbb55516,
        0xc015317a1b949c53,
        0xc085963447f87fb5,
        0x4005bf0a8b14576a,
        0x3f757e6bfe8de51a,
        0x34cda9fb9e4ee720,
    ];

    /// Small deterministic generator for test inputs (SplitMix64).
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(state: &mut u64) -> f64 {
        (next(state) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    #[test]
    fn ln_matches_std() {
        let mut s = 1;
        let mut worst: f64 = 0.0;
        for _ in 0..200_000 {
            // Log-uniform over about 2^-70 .. 2^70 plus values near 1.
            let x = (unit(&mut s) * 97.0 - 48.5).exp();
            let y = 1.0 + (unit(&mut s) - 0.5) * 1e-3;
            for v in [x, y] {
                let want = v.ln();
                let got = ln(v);
                let err = (got - want).abs() / want.abs().max(1e-3);
                worst = worst.max(err);
            }
        }
        println!("ln: worst relative error against std = {worst:.3e}");
        assert!(worst < 2e-15, "worst = {worst:e}");
    }

    #[test]
    fn ln_special_values() {
        assert_eq!(ln(1.0), 0.0);
        assert!(ln(-1.0).is_nan());
        assert!(ln(f64::NAN).is_nan());
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert_eq!(ln(f64::INFINITY), f64::INFINITY);
        let tiny = f64::from_bits(1);
        assert!((ln(tiny) - tiny.ln()).abs() < 1e-12);
        assert!((ln(2.0) - std::f64::consts::LN_2).abs() < 1e-16);
    }

    #[test]
    fn exp_matches_std() {
        let mut s = 2;
        let mut worst: f64 = 0.0;
        for _ in 0..200_000 {
            let x = unit(&mut s) * 1400.0 - 700.0;
            let y = unit(&mut s) * 60.0 - 50.0;
            for v in [x, y] {
                let want = v.exp();
                let got = exp(v);
                worst = worst.max((got - want).abs() / want);
            }
        }
        println!("exp: worst relative error against std = {worst:.3e}");
        assert!(worst < 1e-15, "worst = {worst:e}");
    }

    #[test]
    fn exp_special_values() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp(-800.0), 0.0);
        assert_eq!(exp(800.0), f64::INFINITY);
        assert!(exp(f64::NAN).is_nan());
        assert!((exp(-740.0) - (-740.0f64).exp()).abs() <= 1e-320);
        assert!((exp(709.5) / 709.5f64.exp() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn golden_bits() {
        // Fixed bit patterns: any platform that disagrees breaks reproducibility.
        let got = [
            ln(10.0).to_bits(),
            ln(0.005).to_bits(),
            ln(1.0e-300).to_bits(),
            exp(1.0).to_bits(),
            exp(-5.25).to_bits(),
            exp(-123.456).to_bits(),
        ];
        println!("detmath golden: {got:?}");
        assert_eq!(got, GOLDEN);
    }
}
