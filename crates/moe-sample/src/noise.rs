//! Keyed noise: a pure function from `(seed, position, token)` to a Gumbel(0, 1) variate.
//!
//! # Construction
//!
//! The generator is counter based (in the sense of Salmon et al., "Parallel Random Numbers: As
//! Easy as 1, 2, 3", SC 2011): there is no running state, every value is computed from its
//! coordinates alone.
//!
//! 1. **Stream keys.** `base = mix13(seed ^ C) + position * G2`, then
//!    `coarse_key = fmix64(base)` and `fine_key = fmix64(base ^ C2)`. For a fixed seed `base` is
//!    a bijection of the position, for a fixed position a bijection of the seed.
//! 2. **Token bits.** The 64 bits of a token are a 16-bit *coarse* part followed by a 48-bit
//!    *fine* part:
//!    - coarse: tokens `4q .. 4q + 3` share the word `mix13(coarse_key + (q + 1) * G)` and take
//!      its four 16-bit fields, lowest field for the lowest id;
//!    - fine: the top 48 bits of `mix13(fine_key + (token + 1) * G)`.
//!
//!    Both words are outputs of a SplitMix64 generator whose state was initialised with the
//!    respective key, addressed by index instead of advanced step by step.
//! 3. **Uniform.** `u = (bits + 1/2) / 2^64`, strictly inside `(0, 1)`.
//! 4. **Gumbel.** `g = -ln(-ln(u))`, evaluated with the deterministic logarithm of
//!    [`crate::detmath`]. For `u >= 1/2` the inner logarithm is taken from `1 - u`, which is
//!    computed without cancellation from the complemented bits, so the upper tail (the part that
//!    decides which token wins) keeps full relative precision.
//!
//! Why the split: the sampler rejects almost every token by looking at the leading 11 bits of
//! its noise only (see `upper_table`). With the coarse part shared by four tokens, that test
//! costs a quarter of a mixing round per token; the fine part is computed only for the handful
//! of tokens that survive it. The fields of one well-mixed word are as independent as separate
//! words, and the statistical tests in `tests/noise_statistics.rs` check neighbouring tokens
//! explicitly.
//!
//! Sources: SplitMix64 is from Steele, Lea and Flood, "Fast Splittable Pseudorandom Number
//! Generators" (OOPSLA 2014); its output function is David Stafford's "Mix13" variant of the
//! MurmurHash3 finaliser, and the constants are those of the public-domain reference
//! implementation by Sebastiano Vigna. `fmix64` is the 64-bit finaliser of MurmurHash3 by Austin
//! Appleby (public domain). `G` is the odd integer nearest to `2^64 / phi`; `C2` is the
//! fractional part of the square root of 2.
//!
//! # Precision and range
//!
//! `u` lies on a grid of `2^64` points, so the generated law differs from the continuous
//! Gumbel law by at most `2^-64` in the distribution function. The value range is
//! `[GUMBEL_MIN, GUMBEL_MAX]`, about `[-3.81, 45.05]`. The deterministic logarithm is accurate to
//! about `2e-15`; the resulting error of `g` is below `1e-14` (tested), which is eleven orders of
//! magnitude below the resolution any statistical test over a feasible number of draws can see.
//!
//! # Platform independence
//!
//! Integer mixing is exact. The conversion to floating point and the logarithms use only
//! correctly rounded IEEE 754 operations. The same `(seed, position, token)` therefore yields the
//! same 64 bits on every platform; `golden_values` in the tests pins a set of them.

use std::sync::OnceLock;

use crate::detmath::{ln, two_atanh};

/// Weyl increment of SplitMix64, the odd integer nearest to `2^64 / phi`.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// Weyl increment for the position, an odd constant unrelated to [`GAMMA`].
const POSITION_GAMMA: u64 = 0xD1B5_4A32_D192_ED03;
/// Tweak xored into the seed so that seed 0 does not start from the all-zero state.
const SEED_TWEAK: u64 = 0x2545_F491_4F6C_DD1D;
/// Separates the key of the fine part from the key of the coarse part.
const FINE_TWEAK: u64 = 0x6A09_E667_F3BC_C908;

const TWO_POW_MINUS_64: f64 = f64::from_bits(0x3bf0_0000_0000_0000);

/// Largest value [`noise()`] can return (`u = 1 - 2^-65`), rounded up.
pub const GUMBEL_MAX: f64 = 45.054_566_8;
/// Smallest value [`noise()`] can return (`u = 2^-65`), rounded down.
pub const GUMBEL_MIN: f64 = -3.807_875_3;

/// Output function of SplitMix64 (Stafford's Mix13).
#[inline]
const fn mix13(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 64-bit finaliser of MurmurHash3.
#[inline]
const fn fmix64(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z ^= z >> 33;
    z = z.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^ (z >> 33)
}

/// The noise stream of one sampling step, identified by `(seed, position)`.
///
/// Building the key costs three mixing rounds. Keys are plain values: copy them freely, there is
/// nothing to advance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NoiseKey {
    coarse: u64,
    fine: u64,
}

impl NoiseKey {
    /// Key for the given seed and position in the conversation.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64, position: u64) -> Self {
        let base = mix13(seed ^ SEED_TWEAK).wrapping_add(position.wrapping_mul(POSITION_GAMMA));
        Self {
            coarse: fmix64(base),
            fine: fmix64(base ^ FINE_TWEAK),
        }
    }

    /// The word whose four 16-bit fields are the coarse parts of tokens `4 * quad ..= 4 * quad
    /// + 3`.
    #[inline(always)]
    const fn coarse_word(self, quad: u32) -> u64 {
        mix13(
            self.coarse
                .wrapping_add((quad as u64 + 1).wrapping_mul(GAMMA)),
        )
    }

    /// The leading 16 bits of `token`.
    #[inline(always)]
    const fn coarse(self, token: u32) -> u64 {
        (self.coarse_word(token >> 2) >> (16 * (token & 3))) & 0xffff
    }

    /// The leading [`BUCKET_BITS`] bits of `token`: its index into [`upper_table`].
    #[inline(always)]
    pub(crate) const fn bucket(self, token: u32) -> usize {
        (self.coarse(token) >> (16 - BUCKET_BITS)) as usize
    }

    /// The buckets of the four tokens `4 * quad ..= 4 * quad + 3`, from one mixing round.
    #[inline(always)]
    pub(crate) const fn buckets(self, quad: u32) -> [usize; 4] {
        let word = self.coarse_word(quad);
        let mask = BUCKETS as u64 - 1;
        let low = 16 - BUCKET_BITS;
        [
            ((word >> low) & mask) as usize,
            ((word >> (16 + low)) & mask) as usize,
            ((word >> (32 + low)) & mask) as usize,
            ((word >> (48 + low)) & mask) as usize,
        ]
    }

    /// The 64 uniformly distributed bits of `token`.
    #[inline]
    #[must_use]
    pub const fn bits(self, token: u32) -> u64 {
        let fine = mix13(
            self.fine
                .wrapping_add((token as u64 + 1).wrapping_mul(GAMMA)),
        );
        (self.coarse(token) << 48) | (fine >> 16)
    }

    /// The uniform variate of `token`, strictly inside `(0, 1)`, rounded to `f64`.
    #[inline]
    #[must_use]
    pub fn uniform(self, token: u32) -> f64 {
        // 53 bits plus one half: never 0, never 1.
        ((self.bits(token) >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// The Gumbel(0, 1) variate of `token`.
    #[inline]
    #[must_use]
    pub fn gumbel(self, token: u32) -> f64 {
        gumbel_from_bits(self.bits(token))
    }
}

/// Gumbel(0, 1) noise as a pure function of seed, position and token id.
///
/// This is the one source of randomness of the engine. Sampling picks
/// `argmax(logit / T + noise(seed, position, token))`.
#[inline]
#[must_use]
pub fn noise(seed: u64, position: u64, token: u32) -> f64 {
    NoiseKey::new(seed, position).gumbel(token)
}

/// The raw 64 bits behind [`noise()`].
#[inline]
#[must_use]
pub fn noise_bits(seed: u64, position: u64, token: u32) -> u64 {
    NoiseKey::new(seed, position).bits(token)
}

/// Maps 64 uniform bits to a Gumbel(0, 1) variate: `-ln(-ln((bits + 1/2) / 2^64))`.
///
/// Monotone non-decreasing in `bits` up to the accuracy of the logarithm (about `1e-14`).
#[must_use]
pub fn gumbel_from_bits(bits: u64) -> f64 {
    // e = -ln(u) is a standard exponential variate.
    let e = if bits < (1 << 63) {
        // u < 1/2. The product with the power of two is exact.
        -ln((bits as f64 + 0.5) * TWO_POW_MINUS_64)
    } else {
        // d = 1 - u = (2^64 - bits - 1/2) / 2^64, and !bits = 2^64 - 1 - bits.
        let d = ((!bits) as f64 + 0.5) * TWO_POW_MINUS_64;
        if d > 0.25 {
            -ln(1.0 - d)
        } else {
            // -ln(1 - d) = 2 atanh(d / (2 - d)), with d / (2 - d) <= 1/7.
            two_atanh(d / (2.0 - d))
        }
    };
    -ln(e)
}

/// Number of leading bits that select a bucket of [`upper_table`].
pub(crate) const BUCKET_BITS: u32 = 11;
pub(crate) const BUCKET_SHIFT: u32 = 64 - BUCKET_BITS;
pub(crate) const BUCKETS: usize = 1 << BUCKET_BITS;

/// For each value of the top [`BUCKET_BITS`] bits, an upper bound on the Gumbel variate of every
/// bit pattern with that prefix.
///
/// The sampler uses it to reject almost every token with one table lookup and one addition
/// instead of two logarithms. The margin of `1e-9` covers the (far smaller) non-monotonicity of
/// the logarithm approximation; because the bound is only ever used to *skip* work, the margin
/// costs a negligible number of extra exact evaluations and never changes a result.
pub(crate) fn upper_table() -> &'static [f64; BUCKETS] {
    static TABLE: OnceLock<[f64; BUCKETS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.0; BUCKETS];
        for (bucket, slot) in table.iter_mut().enumerate() {
            let last = ((bucket as u64) << BUCKET_SHIFT) | ((1u64 << BUCKET_SHIFT) - 1);
            *slot = gumbel_from_bits(last) + 1e-9;
        }
        table
    })
}

/// Running maximum of `z + gumbel`, with ties resolved towards the lower token id.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Best {
    pub score: f64,
    pub token: u32,
}

impl Best {
    pub(crate) const NONE: Self = Self {
        score: f64::NEG_INFINITY,
        token: u32::MAX,
    };

    /// Offers token `token` with tempered logit `z` (finite). Tokens may arrive in any order.
    #[inline(always)]
    pub(crate) fn offer(&mut self, key: NoiseKey, table: &[f64; BUCKETS], z: f64, token: u32) {
        self.offer_bucket(key, table, z, token, key.bucket(token));
    }

    /// As [`Best::offer`], with the bucket of the token already known.
    #[inline(always)]
    pub(crate) fn offer_bucket(
        &mut self,
        key: NoiseKey,
        table: &[f64; BUCKETS],
        z: f64,
        token: u32,
        bucket: usize,
    ) {
        if z + table[bucket] >= self.score {
            let score = z + key.gumbel(token);
            if score > self.score || (score == self.score && token < self.token) {
                self.score = score;
                self.token = token;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_splitmix64_outputs() {
        // Reference outputs of SplitMix64 seeded with 0: e220a8397b1dcdaf, 6e789e6aa1b965f4,
        // 06c45d188009454f.
        let key = NoiseKey { coarse: 0, fine: 0 };
        assert_eq!(key.coarse_word(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(key.coarse_word(1), 0x6E78_9E6A_A1B9_65F4);
        // Token 0: lowest field of word 0, then the top 48 bits of fine output 0.
        assert_eq!(key.bits(0), 0xCDAF_E220_A839_7B1D);
        // Token 1: second field of word 0, fine output 1.
        assert_eq!(key.bits(1), 0x7B1D_6E78_9E6A_A1B9);
        // Token 2: third field of word 0, fine output 2.
        assert_eq!(key.bits(2), 0xA839_06C4_5D18_8009);
        // Token 4: lowest field of word 1.
        assert_eq!(key.bits(4) >> 48, 0x65F4);
    }

    #[test]
    fn buckets_are_the_leading_bits() {
        let key = NoiseKey::new(5, 6);
        for quad in 0..5000u32 {
            let four = key.buckets(quad);
            for (j, &bucket) in four.iter().enumerate() {
                let token = 4 * quad + j as u32;
                assert_eq!(bucket, (key.bits(token) >> BUCKET_SHIFT) as usize);
                assert_eq!(bucket, key.bucket(token));
            }
        }
    }

    #[test]
    fn range_constants_hold() {
        let max = gumbel_from_bits(u64::MAX);
        let min = gumbel_from_bits(0);
        println!("gumbel range: [{min}, {max}]");
        assert!((GUMBEL_MAX - 1e-6..=GUMBEL_MAX).contains(&max), "{max}");
        assert!((GUMBEL_MIN..GUMBEL_MIN + 1e-6).contains(&min), "{min}");
    }

    #[test]
    fn gumbel_matches_std_formula() {
        let mut worst: f64 = 0.0;
        let key = NoiseKey::new(7, 9);
        for token in 0..200_000u32 {
            let mut bits = key.bits(token);
            // Stress both tails as well: shift some patterns towards 0 and towards 2^64.
            match token % 4 {
                1 => bits >>= token % 60,
                2 => bits = !(bits >> (token % 60)),
                _ => {}
            }
            // Reference in extended precision is not available; use ln_1p for the upper half.
            let want = if bits < (1 << 63) {
                let u = (bits as f64 + 0.5) * TWO_POW_MINUS_64;
                -(-u.ln()).ln()
            } else {
                let d = ((!bits) as f64 + 0.5) * TWO_POW_MINUS_64;
                -(-(-d).ln_1p()).ln()
            };
            worst = worst.max((gumbel_from_bits(bits) - want).abs());
        }
        println!("gumbel: worst absolute error against std = {worst:.3e}");
        assert!(worst < 1e-14, "worst = {worst:e}");
    }

    #[test]
    fn table_is_an_upper_bound() {
        let table = upper_table();
        let key = NoiseKey::new(3, 4);
        for token in 0..300_000u32 {
            let bits = key.bits(token);
            assert!(gumbel_from_bits(bits) <= table[(bits >> BUCKET_SHIFT) as usize]);
        }
        for bucket in 0..BUCKETS as u64 {
            for bits in [
                bucket << BUCKET_SHIFT,
                ((bucket + 1) << BUCKET_SHIFT).wrapping_sub(1),
            ] {
                assert!(gumbel_from_bits(bits) <= table[bucket as usize]);
            }
        }
        assert!(table[BUCKETS - 1] <= GUMBEL_MAX + 1e-6);
    }

    #[test]
    fn golden_values() {
        // Pinned outputs. A platform or a change that alters any of them breaks reproducibility
        // of every recorded generation.
        let cases: [(u64, u64, u32); 6] = [
            (0, 0, 0),
            (0, 0, 1),
            (1, 0, 0),
            (0, 1, 0),
            (0xDEAD_BEEF, 123_456, 262_143),
            (u64::MAX, u64::MAX, u32::MAX),
        ];
        let got: Vec<(u64, u64)> = cases
            .iter()
            .map(|&(s, p, t)| (noise_bits(s, p, t), noise(s, p, t).to_bits()))
            .collect();
        for (case, (bits, g)) in cases.iter().zip(&got) {
            println!("{case:?}: bits = {bits:#018x}, gumbel bits = {g:#018x}");
        }
        assert_eq!(got, GOLDEN);
    }

    const GOLDEN: [(u64, u64); 6] = [
        (0x0d75_3e99_8e8a_84e2, 0xbff1_48f7_79c4_0b19),
        (0xd5cf_d573_a894_9452, 0x3ffb_6df8_9e0f_f6b9),
        (0x1a11_8080_b4ed_93c8, 0xbfea_6fa2_c5ca_af60),
        (0x7543_4c40_86d6_4d53, 0x3fcf_adb4_4b50_96fd),
        (0xc6b1_ad51_4ce5_f007, 0x3ff5_f6bf_f8d3_aeda),
        (0xedc0_a0cd_5db5_199b, 0x4004_d5d0_290e_9279),
    ];
}
