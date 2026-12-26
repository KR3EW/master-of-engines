//! Number formats of the conversation stores: the records of a page, on the host and as GLSL.
//!
//! A record holds one vector (an indexer key, or a key followed by its value) in whole words:
//!
//! * `F32`: the values.
//! * `F16`: two values to a word. Below 2^-14 a value is zero, so that nothing depends on how
//!   a device treats subnormal numbers.
//! * `Fp8`: four E4M3 codes to a word, then one `f32` power of two per 128 values. That is what
//!   the vendor's reference keeps and computes with (`dsa.fp8_kv_cache` of the model). It
//!   rounds the queries of the indexer in the same way ([`rounds_queries`]).
//!
//! The kernels take the text of this module, so a further format is a further arm here.

use crate::kvstore::StorePrecision;
use moe_twin::kvfp8;

/// Values that share a scale in `Fp8` records.
pub const GROUP: u32 = 128;

/// Whether the queries of the indexer are rounded like its keys before they are compared.
pub fn rounds_queries(p: StorePrecision) -> bool {
    p == StorePrecision::Fp8
}

/// Words of a record of `n` values.
pub fn record_words(p: StorePrecision, n: u32) -> u32 {
    match p {
        StorePrecision::F32 => n,
        StorePrecision::F16 => n / 2,
        StorePrecision::Fp8 => n / 4 + n.div_ceil(GROUP),
    }
}

/// Bits of the binary16 number nearest to `x`, ties to even, without subnormal numbers.
pub fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let m = b & 0x7FFF_FFFF;
    let sign = (b >> 16) as u16 & 0x8000;
    if m < 0x387F_F000 {
        return sign;
    }
    let r = ((m + 0xFFF + ((m >> 13) & 1)) & 0xFFFF_E000).min(0x477F_E000);
    sign | ((r - 0x3800_0000) >> 13) as u16
}

/// The value of [`half`] bits.
pub fn half_value(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let m = u32::from(h & 0x7FFF);
    f32::from_bits(
        sign | if m < 0x400 {
            0
        } else {
            (m << 13) + 0x3800_0000
        },
    )
}

/// The record of a vector.
pub fn pack(p: StorePrecision, v: &[f32]) -> Vec<u32> {
    match p {
        StorePrecision::F32 => v.iter().map(|x| x.to_bits()).collect(),
        StorePrecision::F16 => v
            .chunks(2)
            .map(|c| {
                let high = c.get(1).map_or(0, |x| half(*x));
                u32::from(half(c[0])) | u32::from(high) << 16
            })
            .collect(),
        StorePrecision::Fp8 => {
            let mut words = Vec::new();
            let mut scales = Vec::new();
            for g in v.chunks(GROUP as usize) {
                let (codes, k) = kvfp8::encode_vector(g);
                let mut w = kvfp8::pack_words(&codes, k);
                scales.extend(w.pop());
                words.extend(w);
            }
            words.extend(scales);
            words
        }
    }
}

/// The `n` values of a record.
pub fn unpack(p: StorePrecision, words: &[u32], n: usize) -> Vec<f32> {
    match p {
        StorePrecision::F32 => words[..n].iter().map(|w| f32::from_bits(*w)).collect(),
        StorePrecision::F16 => words[..n / 2]
            .iter()
            .flat_map(|w| [half_value(*w as u16), half_value((w >> 16) as u16)])
            .collect(),
        StorePrecision::Fp8 => words[..n / 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .enumerate()
            .map(|(i, c)| kvfp8::decode(c) * f32::from_bits(words[n / 4 + i / GROUP as usize]))
            .collect(),
    }
}

/// A vector as the store gives it back.
pub fn round(p: StorePrecision, v: &[f32]) -> Vec<f32> {
    unpack(p, &pack(p, v), v.len())
}

/// GLSL that reads records: `REC4(buffer, record, c, N)` is the `c`-th group of four values of a
/// record of `N` values that begins at word `record` of a `uint` array.
pub fn read_glsl(p: StorePrecision) -> &'static str {
    match p {
        StorePrecision::F32 => {
            "#define REC4(B, i, c, N) uintBitsToFloat(uvec4(B[(i) + 4u * (c)], B[(i) + 4u * (c) + 1u], B[(i) + 4u * (c) + 2u], B[(i) + 4u * (c) + 3u]))\n"
        }
        StorePrecision::F16 => {
            "#define REC4(B, i, c, N) vec4(unpackHalf2x16(B[(i) + 2u * (c)]), unpackHalf2x16(B[(i) + 2u * (c) + 1u]))\n"
        }
        StorePrecision::Fp8 => {
            "#define REC4(B, i, c, N) (kv8_dec4(B[(i) + (c)]) * uintBitsToFloat(B[(i) + (N) / 4u + ((c) >> 5u)]))\n"
        }
    }
}

/// GLSL that writes records, for kernels with `LS` lanes that name theirs `lane`:
/// `PACK(N, GET, WORD, BACK)` rounds the `N` values `GET(i)`, gives the words of the record to
/// `WORD(w, bits)` and the rounded values to `BACK(i, value)`. All lanes must reach it.
pub fn write_glsl(p: StorePrecision) -> &'static str {
    match p {
        StorePrecision::F32 => "",
        StorePrecision::F16 => {
            r#"
uint h16(float x) {
    uint b = floatBitsToUint(x);
    uint m = b & 0x7FFFFFFFu;
    uint s = (b >> 16u) & 0x8000u;
    if (m < 0x387FF000u) return s;
    uint r = min((m + 0xFFFu + ((m >> 13u) & 1u)) & 0xFFFFE000u, 0x477FE000u);
    return s | ((r - 0x38000000u) >> 13u);
}
#define PACK(N, GET, WORD, BACK) \
    for (uint w_ = lane; w_ < (N) / 2u; w_ += LS) { \
        uint a_ = h16(GET(2u * w_)); \
        uint b_ = h16(GET(2u * w_ + 1u)); \
        WORD(w_, a_ | (b_ << 16u)); \
        vec2 v_ = unpackHalf2x16(a_ | (b_ << 16u)); \
        BACK(2u * w_, v_.x); \
        BACK(2u * w_ + 1u, v_.y); \
    }
"#
        }
        StorePrecision::Fp8 => {
            r#"
shared float mxs[LS];
#define PACK(N, GET, WORD, BACK) \
    for (uint g_ = 0u; g_ < (N); g_ += 128u) { \
        float m_ = 0.0; \
        for (uint i_ = lane; i_ < 128u; i_ += LS) m_ = max(m_, abs(GET(g_ + i_))); \
        mxs[lane] = m_; \
        barrier(); \
        for (uint st_ = LS >> 1u; st_ > 0u; st_ >>= 1u) { \
            if (lane < st_) mxs[lane] = max(mxs[lane], mxs[lane + st_]); \
            barrier(); \
        } \
        int k_ = kv8_k(mxs[0]); \
        groupMemoryBarrier(); \
        barrier(); \
        groupMemoryBarrier(); \
        for (uint w_ = lane; w_ < 32u; w_ += LS) { \
            uint word_ = 0u; \
            for (uint q_ = 0u; q_ < 4u; q_++) { \
                uint c_ = kv8_enc(GET(g_ + 4u * w_ + q_) * kv8_pow2(-k_)); \
                word_ |= c_ << (8u * q_); \
                BACK(g_ + 4u * w_ + q_, kv8_dec(c_) * kv8_pow2(k_)); \
            } \
            WORD((g_ >> 2u) + w_, word_); \
        } \
        if (lane == 0u) WORD((N) / 4u + (g_ >> 7u), floatBitsToUint(kv8_pow2(k_))); \
        barrier(); \
    }
"#
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        let mut s = 7u64;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(0x1405_7B7E_F767_814F);
                let x = (s >> 40) as f32 / (1u32 << 23) as f32 - 1.0;
                x * 2f32.powi((s >> 32 & 31) as i32 - 18)
            })
            .collect()
    }

    #[test]
    fn records_have_their_size_and_rounding_again_changes_nothing() {
        for p in [
            StorePrecision::F32,
            StorePrecision::F16,
            StorePrecision::Fp8,
        ] {
            for n in [128, 512] {
                let v = values(n);
                let words = pack(p, &v);
                assert_eq!(words.len() as u32, record_words(p, n as u32));
                let back = unpack(p, &words, n);
                assert_eq!(round(p, &back), back, "{p:?}");
                let most = match p {
                    StorePrecision::F32 => 0.0,
                    StorePrecision::F16 => 2f32.powi(-11),
                    StorePrecision::Fp8 => 2f32.powi(-4),
                };
                for (g, w) in v.chunks(128).zip(back.chunks(128)) {
                    // What is far below the largest value of its group may become zero.
                    let top = g.iter().fold(0f32, |a, b| a.max(b.abs()));
                    for (a, b) in g.iter().zip(w) {
                        let floor = (top * 2f32.powi(-14)).max(2f32.powi(-14));
                        assert!((a - b).abs() <= a.abs() * most + floor, "{p:?} {a} {b}");
                    }
                }
            }
        }
        let bytes = |p| 4 * (record_words(p, 512) + record_words(p, 128));
        assert_eq!(bytes(StorePrecision::F16), 1280);
        assert_eq!(bytes(StorePrecision::Fp8), 528 + 132);
    }

    #[test]
    fn halves_are_binary16() {
        for (x, h) in [
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (65504.0, 0x7BFF),
            (1e9, 0x7BFF),
            (6.103_515_6e-5, 0x0400),
            (3e-5, 0),
            (1.000_488_3, 0x3C00),
            (1.001_464_8, 0x3C02),
        ] {
            assert_eq!(half(x), h, "{x}");
        }
        for h in (0..0x7C00u16).filter(|h| *h == 0 || *h >= 0x400) {
            assert_eq!(half(half_value(h)), h);
        }
    }
}
