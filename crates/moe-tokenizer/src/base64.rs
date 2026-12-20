//! Minimal standard-alphabet base64 decoder for the `token_bytes` fields.

const INVALID: u8 = 0xFF;

const fn build_table() -> [u8; 256] {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut table = [INVALID; 256];
    let mut i = 0;
    while i < 64 {
        table[alphabet[i] as usize] = i as u8;
        i += 1;
    }
    table
}

static TABLE: [u8; 256] = build_table();

/// Appends the decoded bytes of `input` to `out`.
///
/// Accepts the standard alphabet with `=` padding; the padding may be
/// missing. Returns `false` (leaving `out` in an unspecified but valid state)
/// on any malformed input.
pub(crate) fn decode_into(input: &[u8], out: &mut Vec<u8>) -> bool {
    let mut end = input.len();
    while end > 0 && input[end - 1] == b'=' {
        end -= 1;
    }
    if input.len() - end > 2 {
        return false;
    }
    let body = &input[..end];
    let (chunks, rest) = body.as_chunks::<4>();
    for chunk in chunks {
        let a = TABLE[chunk[0] as usize];
        let b = TABLE[chunk[1] as usize];
        let c = TABLE[chunk[2] as usize];
        let d = TABLE[chunk[3] as usize];
        if (a | b | c | d) == INVALID {
            return false;
        }
        let v = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
    }
    match rest.len() {
        0 => true,
        2 => {
            let a = TABLE[rest[0] as usize];
            let b = TABLE[rest[1] as usize];
            if (a | b) == INVALID || b & 0x0F != 0 {
                return false;
            }
            out.push((a << 2) | (b >> 4));
            true
        }
        3 => {
            let a = TABLE[rest[0] as usize];
            let b = TABLE[rest[1] as usize];
            let c = TABLE[rest[2] as usize];
            if (a | b | c) == INVALID || c & 0x03 != 0 {
                return false;
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::decode_into;

    fn dec(s: &str) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        decode_into(s.as_bytes(), &mut out).then_some(out)
    }

    #[test]
    fn decodes_all_lengths() {
        assert_eq!(dec("").unwrap(), b"");
        assert_eq!(dec("AA==").unwrap(), [0]);
        assert_eq!(dec("Zg==").unwrap(), b"f");
        assert_eq!(dec("Zm8=").unwrap(), b"fo");
        assert_eq!(dec("Zm9v").unwrap(), b"foo");
        assert_eq!(dec("Zm9vYg==").unwrap(), b"foob");
        assert_eq!(dec("Zm9vYmE=").unwrap(), b"fooba");
        assert_eq!(dec("Zm9vYmFy").unwrap(), b"foobar");
        assert_eq!(dec("Zm8").unwrap(), b"fo");
        assert_eq!(dec("/+8=").unwrap(), [0xFF, 0xEF]);
    }

    #[test]
    fn rejects_malformed_input() {
        for bad in [
            "A", "A===", "Zm9v*A==", "Zh==", "Zm9=", "====", "Zm 9v", "Zg=a",
        ] {
            assert!(dec(bad).is_none(), "{bad:?} must be rejected");
        }
    }
}
