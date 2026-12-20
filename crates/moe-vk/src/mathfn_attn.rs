//! Deterministic math for the attention and head kernels: every function
//! exists twice, as a GLSL building block and as a Rust function that
//! performs the same sequence of correctly rounded operations.
//!
//! This file complements [`crate::mathfn`] (binary32 functions) with what the
//! output head needs:
//!
//! * Keyed noise of `moe-sample` rebuilt for the device: the 64 noise bits of
//!   a token from integer mixing on 32-bit halves, and the Gumbel variate
//!   `-ln(-ln(u))` in IEEE binary64 **emulated with 32-bit integers**
//!   ([`glsl_noise`]). Devices without 64-bit floats (Metal) therefore produce
//!   the very bits of the Rust function.
//! * Bound tables for the Gumbel variate, indexed by a monotone key of the
//!   leading noise bits ([`gumbel_key`], [`gumbel_tables`]); kernels use them
//!   to discard almost every token before the exact evaluation.
//!
//! The formulas of the logarithm and of the noise are those of `moe-sample`
//! (`detmath`, `noise`); tests compare both crates bit for bit.

use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Deterministic f64 logarithm (same formulas as `moe-sample::detmath`).

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const SQRT_2: f64 = f64::from_bits(0x3ff6_a09e_667f_3bcd);
const TWO_POW_MINUS_64: f64 = f64::from_bits(0x3bf0_0000_0000_0000);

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

fn two_atanh(s: f64) -> f64 {
    let s2 = s * s;
    let mut p = ATANH_COEFF[13];
    for c in ATANH_COEFF[..13].iter().rev() {
        p = p * s2 + c;
    }
    2.0 * s * p
}

/// Natural logarithm for positive, normal `f64`, bit-identical everywhere
/// (the formula of `moe-sample::detmath::ln`). Returns NaN for negative
/// input and negative infinity for zero.
pub fn det_ln(x: f64) -> f64 {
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
    let s = (m - 1.0) / (m + 1.0);
    let r = two_atanh(s);
    let e = e as f64;
    e * LN2_HI + (e * LN2_LO + r)
}

// ---------------------------------------------------------------------------
// Keyed noise (the construction of `moe-sample::noise`).

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const POSITION_GAMMA: u64 = 0xD1B5_4A32_D192_ED03;
const SEED_TWEAK: u64 = 0x2545_F491_4F6C_DD1D;
const FINE_TWEAK: u64 = 0x6A09_E667_F3BC_C908;
const MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_B: u64 = 0x94D0_49BB_1331_11EB;

const fn mix13(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(MIX_A);
    z = (z ^ (z >> 27)).wrapping_mul(MIX_B);
    z ^ (z >> 31)
}

const fn fmix64(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z ^= z >> 33;
    z = z.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^ (z >> 33)
}

/// The two stream keys of one sampling step `(seed, position)`. They are
/// computed on the host (three mixing rounds) and handed to the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoiseKeys {
    /// Key of the coarse 16 bits.
    pub coarse: u64,
    /// Key of the fine 48 bits.
    pub fine: u64,
}

impl NoiseKeys {
    /// Keys for a seed and a position in the conversation.
    pub const fn new(seed: u64, position: u64) -> NoiseKeys {
        let base = mix13(seed ^ SEED_TWEAK).wrapping_add(position.wrapping_mul(POSITION_GAMMA));
        NoiseKeys {
            coarse: fmix64(base),
            fine: fmix64(base ^ FINE_TWEAK),
        }
    }

    /// The 64 noise bits of `token`.
    pub const fn bits(self, token: u32) -> u64 {
        let word = mix13(
            self.coarse
                .wrapping_add(((token >> 2) as u64 + 1).wrapping_mul(GAMMA)),
        );
        let coarse = (word >> (16 * (token & 3))) & 0xffff;
        let fine = mix13(
            self.fine
                .wrapping_add((token as u64 + 1).wrapping_mul(GAMMA)),
        );
        (coarse << 48) | (fine >> 16)
    }

    /// The Gumbel variate of `token`.
    pub fn gumbel(self, token: u32) -> f64 {
        gumbel_from_bits(self.bits(token))
    }
}

/// `-ln(-ln((bits + 1/2) / 2^64))` with the deterministic logarithm.
pub fn gumbel_from_bits(bits: u64) -> f64 {
    let e = if bits < (1 << 63) {
        -det_ln((bits as f64 + 0.5) * TWO_POW_MINUS_64)
    } else {
        let d = ((!bits) as f64 + 0.5) * TWO_POW_MINUS_64;
        if d > 0.25 {
            -det_ln(1.0 - d)
        } else {
            two_atanh(d / (2.0 - d))
        }
    };
    -det_ln(e)
}

/// Mantissa bits of the bound-table key.
pub const KEY_MANT_BITS: u32 = 7;
/// Entries of each bound table.
pub const KEY_COUNT: usize = 64 << KEY_MANT_BITS;

/// Monotone key of 64 noise bits: a floating-point style index of the
/// distance to the nearer end of the range (leading-zero count plus seven
/// further bits), so that every bucket is narrow in the Gumbel variate
/// (about 0.01) in both tails. Uses the upper 32 bits only.
pub const fn gumbel_key(bits: u64) -> u32 {
    let h = (bits >> 32) as u32;
    let upper = h & 0x8000_0000 != 0;
    let v = if upper { !h } else { h };
    let lz = v.leading_zeros();
    let mant = if lz >= 31 {
        0
    } else {
        (v << (lz + 1)) >> (32 - KEY_MANT_BITS)
    };
    let per = 1u32 << KEY_MANT_BITS;
    if upper {
        32 * per + (lz - 1) * per + (per - 1 - mant)
    } else {
        (32 - lz) * per + mant
    }
}

/// Unsigned key with the order of the scores; `-0` and `+0` get the same key.
pub fn sortable_key(score: f32) -> u32 {
    let b = if score == 0.0 { 0 } else { score.to_bits() };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

fn round_up_f32(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) >= v {
        f
    } else {
        f32::from_bits(if f >= 0.0 {
            f.to_bits() + 1
        } else {
            f.to_bits() - 1
        })
    }
}

fn round_down_f32(v: f64) -> f32 {
    -round_up_f32(-v)
}

/// Bound tables `(lower, upper)` with [`KEY_COUNT`] entries each: for every
/// `bits`, `lower[gumbel_key(bits)] <= gumbel_from_bits(bits) <=
/// upper[gumbel_key(bits)]`. The margin of `1e-9` covers the (much smaller)
/// non-monotonicity of the logarithm approximation.
pub fn gumbel_tables() -> (Vec<f32>, Vec<f32>) {
    let per = 1u32 << KEY_MANT_BITS;
    let mut lo = vec![f32::NEG_INFINITY; KEY_COUNT];
    let mut hi = vec![f32::INFINITY; KEY_COUNT];
    // Range of the folded upper word `v` for every (leading zeros, mantissa).
    for lz in 1..=32u32 {
        for mant in 0..per {
            let (vmin, vmax) = if lz == 32 {
                (0u32, 0u32)
            } else {
                let nb = 31 - lz; // bits below the leading one
                let lead = 1u32 << nb;
                if nb >= KEY_MANT_BITS {
                    let low = nb - KEY_MANT_BITS;
                    let base = lead | (mant << low);
                    (base, base | ((1u32 << low) - 1))
                } else {
                    let drop = KEY_MANT_BITS - nb;
                    if mant & ((1 << drop) - 1) != 0 {
                        continue; // this mantissa cannot occur
                    }
                    let base = lead | (mant >> drop);
                    (base, base)
                }
            };
            if lz == 32 && mant != 0 {
                continue;
            }
            // Lower hf: bits = v; upper hf: bits = !v.
            let lower_idx = ((32 - lz) * per + mant) as usize;
            let (b0, b1) = ((vmin as u64) << 32, ((vmax as u64) << 32) | 0xffff_ffff);
            lo[lower_idx] = round_down_f32(gumbel_from_bits(b0) - 1e-9);
            hi[lower_idx] = round_up_f32(gumbel_from_bits(b1) + 1e-9);
            let upper_idx = (32 * per + (lz - 1) * per + (per - 1 - mant)) as usize;
            let (u0, u1) = (!b1, !b0);
            lo[upper_idx] = round_down_f32(gumbel_from_bits(u0) - 1e-9);
            hi[upper_idx] = round_up_f32(gumbel_from_bits(u1) + 1e-9);
        }
    }
    (lo, hi)
}

fn c64(v: u64) -> String {
    format!("uvec2(0x{:08x}u, 0x{:08x}u)", v as u32, (v >> 32) as u32)
}

/// GLSL source of the noise functions. A 64-bit value is a `uvec2`
/// (`x` low word, `y` high word); an `f64` is its bit pattern.
///
/// * `uvec2 noise_bits(uvec2 coarse_key, uvec2 fine_key, uint token)`
/// * `uint gumbel_key(uvec2 bits)`
/// * `uvec2 gumbel_from_bits(uvec2 bits)`
/// * `uvec2 sf_from_f32(float)`, `sf_add`, `sf_sub`, `sf_mul`, `sf_div`,
///   `int sf_cmp(uvec2, uvec2)`
///
/// The emulation covers finite values whose results are normal or zero,
/// which is all the sampler produces for finite logits.
pub fn glsl_noise() -> String {
    let mut s = String::from(SF64_CORE);
    let _ = writeln!(s, "const uvec2 SF_ONE = {};", c64(1.0f64.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_TWO = {};", c64(2.0f64.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_HALF = {};", c64(0.5f64.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_QUARTER = {};", c64(0.25f64.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_SQRT2 = {};", c64(SQRT_2.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_LN2_HI = {};", c64(LN2_HI.to_bits()));
    let _ = writeln!(s, "const uvec2 SF_LN2_LO = {};", c64(LN2_LO.to_bits()));
    let _ = writeln!(s, "const uvec2 NOISE_GAMMA = {};", c64(GAMMA));
    let _ = writeln!(s, "const uvec2 NOISE_MIX_A = {};", c64(MIX_A));
    let _ = writeln!(s, "const uvec2 NOISE_MIX_B = {};", c64(MIX_B));
    let _ = writeln!(s, "const uvec2 SF_ATANH[14] = uvec2[14](");
    for (i, c) in ATANH_COEFF.iter().enumerate() {
        let _ = writeln!(
            s,
            "    {}{}",
            c64(c.to_bits()),
            if i == 13 { "" } else { "," }
        );
    }
    let _ = writeln!(s, ");");
    let _ = writeln!(s, "#define KEY_MANT {KEY_MANT_BITS}u");
    s.push_str(SF64_FUNCS);
    s
}

/// 64-bit integer helpers and IEEE binary64 arithmetic on `uvec2`.
const SF64_CORE: &str = r#"
// ---- 64-bit unsigned integers as uvec2(lo, hi) ----
uvec2 u64_add(uvec2 a, uvec2 b) {
    uint lo = a.x + b.x;
    return uvec2(lo, a.y + b.y + (lo < a.x ? 1u : 0u));
}
uvec2 u64_sub(uvec2 a, uvec2 b) {
    return uvec2(a.x - b.x, a.y - b.y - (a.x < b.x ? 1u : 0u));
}
bool u64_lt(uvec2 a, uvec2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
bool u64_eq(uvec2 a, uvec2 b) { return a.x == b.x && a.y == b.y; }
uvec2 u64_shl(uvec2 a, uint n) {
    if (n == 0u) return a;
    if (n >= 64u) return uvec2(0u);
    if (n >= 32u) return uvec2(0u, a.x << (n - 32u));
    return uvec2(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
uvec2 u64_shr(uvec2 a, uint n) {
    if (n == 0u) return a;
    if (n >= 64u) return uvec2(0u);
    if (n >= 32u) return uvec2(a.y >> (n - 32u), 0u);
    return uvec2((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
// Shift right, OR-ing every lost bit into bit 0 ("sticky").
uvec2 u64_shrj(uvec2 a, uint n) {
    if (n == 0u) return a;
    if (n >= 64u) return uvec2((a.x | a.y) != 0u ? 1u : 0u, 0u);
    uvec2 r = u64_shr(a, n);
    if (!u64_eq(u64_shl(r, n), a)) r.x |= 1u;
    return r;
}
// Low 64 bits of the product.
uvec2 u64_mul(uvec2 a, uvec2 b) {
    uint hi, lo;
    umulExtended(a.x, b.x, hi, lo);
    return uvec2(lo, hi + a.x * b.y + a.y * b.x);
}
// Index of the highest set bit (0..63); the value must not be zero.
uint u64_msb(uvec2 a) { return a.y != 0u ? 32u + uint(findMSB(a.y)) : uint(findMSB(a.x)); }

// ---- IEEE binary64 on bit patterns, round to nearest even ----
bool sf_is_zero(uvec2 a) { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }
uvec2 sf_neg(uvec2 a) { return uvec2(a.x, a.y ^ 0x80000000u); }
uint sf_exp(uvec2 a) { return (a.y >> 20u) & 0x7FFu; }
// Significand with the implicit bit (53 bits).
uvec2 sf_man(uvec2 a) { return uvec2(a.x, (a.y & 0xFFFFFu) | 0x100000u); }
uvec2 sf_pack(uint sgn, uint e, uvec2 m) {
    return uvec2(m.x, (sgn << 31u) | (e << 20u) | (m.y & 0xFFFFFu));
}
// -1, 0, 1 for a < b, a == b, a > b (finite values; -0 equals +0).
int sf_cmp(uvec2 a, uvec2 b) {
    bool za = sf_is_zero(a), zb = sf_is_zero(b);
    if (za && zb) return 0;
    bool na = (a.y >> 31u) != 0u, nb = (b.y >> 31u) != 0u;
    if (za) return nb ? 1 : -1;
    if (zb) return na ? -1 : 1;
    if (na != nb) return na ? -1 : 1;
    uvec2 ma = uvec2(a.x, a.y & 0x7FFFFFFFu), mb = uvec2(b.x, b.y & 0x7FFFFFFFu);
    if (u64_eq(ma, mb)) return 0;
    bool less = u64_lt(ma, mb);
    return (less != na) ? -1 : 1;
}
// Rounds a significand with three extra low bits (guard, round, sticky).
uvec2 sf_round_pack(uint sgn, uint e, uvec2 m) {
    uint low = m.x & 7u;
    m = u64_shr(m, 3u);
    if (low > 4u || (low == 4u && (m.x & 1u) != 0u)) m = u64_add(m, uvec2(1u, 0u));
    if ((m.y & 0x200000u) != 0u) { m = u64_shr(m, 1u); e += 1u; }
    return sf_pack(sgn, e, m);
}
uvec2 sf_add(uvec2 a, uvec2 b) {
    if (sf_is_zero(a)) return sf_is_zero(b) ? uvec2(0u) : b;
    if (sf_is_zero(b)) return a;
    uint ea = sf_exp(a), eb = sf_exp(b);
    uvec2 ma = u64_shl(sf_man(a), 3u), mb = u64_shl(sf_man(b), 3u);
    uint sa = a.y >> 31u, sb = b.y >> 31u;
    if (ea < eb || (ea == eb && u64_lt(ma, mb))) {
        uint t = ea; ea = eb; eb = t;
        uvec2 tm = ma; ma = mb; mb = tm;
        t = sa; sa = sb; sb = t;
    }
    mb = u64_shrj(mb, ea - eb);
    uvec2 m;
    if (sa == sb) {
        m = u64_add(ma, mb);
        if ((m.y & 0x1000000u) != 0u) { m = u64_shrj(m, 1u); ea += 1u; }
    } else {
        m = u64_sub(ma, mb);
        if (m.x == 0u && m.y == 0u) return uvec2(0u);
        uint up = 55u - u64_msb(m);
        m = u64_shl(m, up);
        ea -= up;
    }
    return sf_round_pack(sa, ea, m);
}
uvec2 sf_sub(uvec2 a, uvec2 b) { return sf_add(a, sf_neg(b)); }
uvec2 sf_mul(uvec2 a, uvec2 b) {
    uint sgn = (a.y ^ b.y) >> 31u;
    if (sf_is_zero(a) || sf_is_zero(b)) return uvec2(0u, sgn << 31u);
    uint e = sf_exp(a) + sf_exp(b) - 1023u;
    uvec2 ma = sf_man(a), mb = sf_man(b);
    // 106-bit product in four words.
    uint h0, l0, h1, l1, h2, l2, h3, l3;
    umulExtended(ma.x, mb.x, h0, l0);
    umulExtended(ma.x, mb.y, h1, l1);
    umulExtended(ma.y, mb.x, h2, l2);
    umulExtended(ma.y, mb.y, h3, l3);
    uint w0 = l0;
    uint w1 = h0 + l1; uint c1 = w1 < h0 ? 1u : 0u;
    w1 += l2; c1 += w1 < l2 ? 1u : 0u;
    uint w2 = h1 + h2; uint c2 = w2 < h1 ? 1u : 0u;
    w2 += l3; c2 += w2 < l3 ? 1u : 0u;
    w2 += c1; c2 += w2 < c1 ? 1u : 0u;
    uint w3 = h3 + c2;
    // The product is in [2^104, 2^106).
    uint sh = (w3 & 0x200u) != 0u ? 21u : 20u; // shift - 32
    if (sh == 21u) e += 1u;
    uvec2 m = uvec2((w1 >> sh) | (w2 << (32u - sh)), (w2 >> sh) | (w3 << (32u - sh)));
    uint rem_hi = w1 & ((1u << sh) - 1u);
    uint half_hi = 1u << (sh - 1u);
    bool above = rem_hi > half_hi || (rem_hi == half_hi && w0 != 0u);
    bool tie = rem_hi == half_hi && w0 == 0u;
    if (above || (tie && (m.x & 1u) != 0u)) m = u64_add(m, uvec2(1u, 0u));
    if ((m.y & 0x200000u) != 0u) { m = u64_shr(m, 1u); e += 1u; }
    return sf_pack(sgn, e, m);
}
uvec2 sf_div(uvec2 a, uvec2 b) {
    uint sgn = (a.y ^ b.y) >> 31u;
    if (sf_is_zero(a)) return uvec2(0u, sgn << 31u);
    uint e = sf_exp(a) + 1023u - sf_exp(b);
    uvec2 rem = sf_man(a), mb = sf_man(b);
    if (u64_lt(rem, mb)) { rem = u64_shl(rem, 1u); e -= 1u; }
    // 55 quotient bits: 53 of the significand, guard, round.
    uvec2 q = uvec2(0u);
    for (uint i = 0u; i < 55u; i++) {
        q = u64_shl(q, 1u);
        if (!u64_lt(rem, mb)) { rem = u64_sub(rem, mb); q.x |= 1u; }
        rem = u64_shl(rem, 1u);
    }
    bool sticky = rem.x != 0u || rem.y != 0u;
    uvec2 m = u64_shr(q, 2u);
    bool guard = (q.x & 2u) != 0u;
    bool rest = (q.x & 1u) != 0u || sticky;
    if (guard && (rest || (m.x & 1u) != 0u)) m = u64_add(m, uvec2(1u, 0u));
    if ((m.y & 0x200000u) != 0u) { m = u64_shr(m, 1u); e += 1u; }
    return sf_pack(sgn, e, m);
}
// Exact widening of a finite float (subnormals included).
uvec2 sf_from_f32(float x) {
    uint b = floatBitsToUint(x);
    uint sgn = b >> 31u;
    uint e = (b >> 23u) & 0xFFu;
    uint m = b & 0x7FFFFFu;
    if (e == 0u) {
        if (m == 0u) return uvec2(0u, sgn << 31u);
        uint p = uint(findMSB(m));
        m = (m << (23u - p)) & 0x7FFFFFu;
        e = p + 874u; // (p - 149) + 1023
    } else {
        e += 896u; // -127 + 1023
    }
    return uvec2(m << 29u, (sgn << 31u) | (e << 20u) | (m >> 3u));
}
// A 64-bit unsigned integer, rounded to nearest even.
uvec2 sf_from_u64(uvec2 v) {
    if (v.x == 0u && v.y == 0u) return uvec2(0u);
    uint p = u64_msb(v);
    uint e = 1023u + p;
    uvec2 m;
    if (p <= 52u) {
        m = u64_shl(v, 52u - p);
    } else {
        uint s = p - 52u;
        m = u64_shr(v, s);
        uvec2 rem = u64_sub(v, u64_shl(m, s));
        uvec2 hf = u64_shl(uvec2(1u, 0u), s - 1u);
        if (u64_lt(hf, rem) || (u64_eq(hf, rem) && (m.x & 1u) != 0u)) m = u64_add(m, uvec2(1u, 0u));
        if ((m.y & 0x200000u) != 0u) { m = u64_shr(m, 1u); e += 1u; }
    }
    return sf_pack(0u, e, m);
}
// A small signed integer (exact).
uvec2 sf_from_int(int v) {
    if (v == 0) return uvec2(0u);
    uvec2 r = sf_from_u64(uvec2(uint(abs(v)), 0u));
    if (v < 0) r.y |= 0x80000000u;
    return r;
}
"#;

/// Logarithm, Gumbel variate, noise bits and the bound-table key.
const SF64_FUNCS: &str = r#"
uvec2 sf_two_atanh(uvec2 s) {
    uvec2 s2 = sf_mul(s, s);
    uvec2 p = SF_ATANH[13];
    for (int n = 12; n >= 0; n--) p = sf_add(sf_mul(p, s2), SF_ATANH[n]);
    return sf_mul(sf_mul(SF_TWO, s), p);
}
// ln for positive normal x.
uvec2 sf_ln(uvec2 x) {
    int e = int(sf_exp(x)) - 1023;
    uvec2 m = uvec2(x.x, (x.y & 0xFFFFFu) | 0x3FF00000u);
    if (sf_cmp(m, SF_SQRT2) > 0) { m.y -= 0x100000u; e += 1; }
    uvec2 s = sf_div(sf_sub(m, SF_ONE), sf_add(m, SF_ONE));
    uvec2 r = sf_two_atanh(s);
    uvec2 ef = sf_from_int(e);
    return sf_add(sf_mul(ef, SF_LN2_HI), sf_add(sf_mul(ef, SF_LN2_LO), r));
}
// (v + 1/2) / 2^64 for a 64-bit integer v.
uvec2 sf_unit(uvec2 v) {
    uvec2 u = sf_add(sf_from_u64(v), SF_HALF);
    u.y -= 64u << 20u;
    return u;
}
uvec2 gumbel_from_bits(uvec2 bits) {
    uvec2 e;
    if ((bits.y & 0x80000000u) == 0u) {
        e = sf_neg(sf_ln(sf_unit(bits)));
    } else {
        uvec2 d = sf_unit(~bits);
        if (sf_cmp(d, SF_QUARTER) > 0) e = sf_neg(sf_ln(sf_sub(SF_ONE, d)));
        else e = sf_two_atanh(sf_div(d, sf_sub(SF_TWO, d)));
    }
    return sf_neg(sf_ln(e));
}
uvec2 noise_mix13(uvec2 z) {
    z = u64_mul(z ^ u64_shr(z, 30u), NOISE_MIX_A);
    z = u64_mul(z ^ u64_shr(z, 27u), NOISE_MIX_B);
    return z ^ u64_shr(z, 31u);
}
// The 64 noise bits of a token: 16 coarse bits shared by four tokens per
// mixing round, 48 fine bits of the token's own round.
uvec2 noise_bits(uvec2 ck, uvec2 fk, uint token) {
    uvec2 word = noise_mix13(u64_add(ck, u64_mul(uvec2((token >> 2u) + 1u, 0u), NOISE_GAMMA)));
    uint coarse = u64_shr(word, 16u * (token & 3u)).x & 0xFFFFu;
    uvec2 q = u64_add(uvec2(token, 0u), uvec2(1u, 0u));
    uvec2 fine = noise_mix13(u64_add(fk, u64_mul(q, NOISE_GAMMA)));
    return uvec2((fine.y << 16u) | (fine.x >> 16u), (coarse << 16u) | (fine.y >> 16u));
}
// Only the upper word of the noise bits (enough for gumbel_key).
uint noise_bits_hi(uvec2 ck, uvec2 fk, uint token) { return noise_bits(ck, fk, token).y; }
uint gumbel_key(uint h) {
    bool upper = (h & 0x80000000u) != 0u;
    uint v = upper ? ~h : h;
    uint lz = v == 0u ? 32u : 31u - uint(findMSB(v));
    uint mant = lz >= 31u ? 0u : (v << (lz + 1u)) >> (32u - KEY_MANT);
    uint per = 1u << KEY_MANT;
    return upper ? 32u * per + (lz - 1u) * per + (per - 1u - mant) : (32u - lz) * per + mant;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(GAMMA);
        mix13(*state)
    }

    #[test]
    fn key_is_monotone_and_tables_bound_the_variate() {
        let (lo, hi) = gumbel_tables();
        let mut s = 7u64;
        let mut widest = 0f32;
        for i in 0..400_000u32 {
            let mut bits = next(&mut s);
            match i % 4 {
                1 => bits >>= i % 62,
                2 => bits = !(bits >> (i % 62)),
                _ => {}
            }
            let key = gumbel_key(bits) as usize;
            let g = gumbel_from_bits(bits);
            assert!(
                f64::from(lo[key]) <= g && g <= f64::from(hi[key]),
                "{bits:x}"
            );
            if (0x0001_0000_0000_0000..0xffff_0000_0000_0000).contains(&bits) {
                widest = widest.max(hi[key] - lo[key]);
            }
            let other = next(&mut s);
            let (a, b) = (bits.min(other), bits.max(other));
            assert!(gumbel_key(a) <= gumbel_key(b));
        }
        for bits in [
            0u64,
            1,
            u64::MAX,
            1 << 63,
            (1 << 63) - 1,
            1 << 32,
            !(1u64 << 32),
        ] {
            let key = gumbel_key(bits) as usize;
            let g = gumbel_from_bits(bits);
            assert!(
                f64::from(lo[key]) <= g && g <= f64::from(hi[key]),
                "{bits:x}"
            );
        }
        assert!(widest < 0.03, "widest bucket {widest}");
        assert!((gumbel_key(u64::MAX) as usize) < KEY_COUNT);
    }

    #[test]
    fn pinned_noise_values() {
        // The pinned outputs of `moe-sample` (seed, position, token).
        let cases: [(u64, u64, u32, u64, u64); 3] = [
            (0, 0, 0, 0x0d75_3e99_8e8a_84e2, 0xbff1_48f7_79c4_0b19),
            (
                0xDEAD_BEEF,
                123_456,
                262_143,
                0xc6b1_ad51_4ce5_f007,
                0x3ff5_f6bf_f8d3_aeda,
            ),
            (
                u64::MAX,
                u64::MAX,
                u32::MAX,
                0xedc0_a0cd_5db5_199b,
                0x4004_d5d0_290e_9279,
            ),
        ];
        for (seed, pos, token, bits, g) in cases {
            let k = NoiseKeys::new(seed, pos);
            assert_eq!(k.bits(token), bits);
            assert_eq!(k.gumbel(token).to_bits(), g);
        }
    }

    #[test]
    fn sources_are_generated() {
        let n = glsl_noise();
        assert!(n.contains("gumbel_from_bits") && n.contains("SF_ATANH[14]"));
    }
}
