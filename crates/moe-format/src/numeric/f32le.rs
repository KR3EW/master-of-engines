//! IEEE 754 binary32, stored little-endian.

use super::check_len;
use crate::error::FormatError;

/// Decodes little-endian `f32` bytes into `out`.
///
/// `bytes.len()` must be `4 * out.len()`. The bytes need not be aligned.
pub fn decode(bytes: &[u8], out: &mut [f32]) -> Result<(), FormatError> {
    check_len("f32 bytes", out.len() * 4, bytes.len())?;
    for (quad, value) in bytes.as_chunks::<4>().0.iter().zip(out.iter_mut()) {
        *value = f32::from_le_bytes(*quad);
    }
    Ok(())
}

/// Encodes `values` as little-endian bytes.
pub fn encode(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_values() {
        // 1.0 = 0x3F800000, -2.5 = 0xC0200000, smallest subnormal = 0x00000001.
        let bytes = [
            0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x20, 0xC0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x80,
        ];
        let mut out = [0f32; 4];
        decode(&bytes, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.5);
        assert_eq!(out[2], f32::MIN_POSITIVE / 8_388_608.0); // 2^-126 / 2^23 = 2^-149
        assert!(out[3] == 0.0 && out[3].is_sign_negative());
        assert_eq!(encode(&out), bytes);
        assert!(decode(&bytes[..15], &mut out).is_err());
    }

    #[test]
    fn nan_payload_survives() {
        let bits = 0x7FA1_2345u32;
        let mut out = [0f32; 1];
        decode(&bits.to_le_bytes(), &mut out).unwrap();
        assert_eq!(out[0].to_bits(), bits);
        assert_eq!(encode(&out), bits.to_le_bytes());
    }
}
