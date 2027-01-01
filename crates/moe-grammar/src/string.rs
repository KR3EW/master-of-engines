//! The inside of JSON strings, byte by byte.
//!
//! Output strings are valid UTF-8, and `\u` escapes never leave half of a
//! surrogate pair behind, so every reader accepts them.

/// What the next byte of a string has to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Inside {
    /// Between two characters.
    Plain,
    /// One more continuation byte.
    Tail1,
    /// Two more continuation bytes.
    Tail2,
    /// Three more continuation bytes.
    Tail3,
    /// After `E0`: no overlong forms.
    AfterE0,
    /// After `ED`: no surrogates.
    AfterEd,
    /// After `F0`: no overlong forms.
    AfterF0,
    /// After `F4`: nothing above U+10FFFF.
    AfterF4,
    /// After a backslash.
    Escape,
    /// After `\u`.
    Hex4,
    /// After `\ud`: the next digit tells whether this is half of a pair.
    HexD,
    /// Three more hexadecimal digits.
    Hex3,
    /// Two more hexadecimal digits.
    Hex2,
    /// One more hexadecimal digit.
    Hex1,
    /// Two more digits of a high surrogate.
    High2,
    /// One more digit of a high surrogate.
    High1,
    /// The backslash of the low surrogate.
    LowEscape,
    /// The `u` of the low surrogate.
    LowU,
    /// The `d` of the low surrogate.
    LowD,
    /// The digit `c` to `f` of the low surrogate.
    LowC,
}

use Inside::*;

impl Inside {
    pub const ALL: [Self; 20] = [
        Plain, Tail1, Tail2, Tail3, AfterE0, AfterEd, AfterF0, AfterF4, Escape, Hex4, HexD, Hex3,
        Hex2, Hex1, High2, High1, LowEscape, LowU, LowD, LowC,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// The byte does not fit.
    No,
    /// The byte is the closing quote.
    Close,
    /// Still inside. The flag is set if a new character begins.
    Stay(Inside, bool),
}

/// Reads one byte. Without `escapes` a backslash does not fit.
pub(crate) fn step(inside: Inside, byte: u8, escapes: bool) -> Step {
    let next = match (inside, byte) {
        (Plain, b'"') => return Step::Close,
        (Plain, b'\\') if escapes => return Step::Stay(Escape, true),
        (Plain, b'\\') => return Step::No,
        (Plain, 0x20..=0x7f) => return Step::Stay(Plain, true),
        (Plain, 0xc2..=0xdf) => return Step::Stay(Tail1, true),
        (Plain, 0xe0) => return Step::Stay(AfterE0, true),
        (Plain, 0xed) => return Step::Stay(AfterEd, true),
        (Plain, 0xe1..=0xef) => return Step::Stay(Tail2, true),
        (Plain, 0xf0) => return Step::Stay(AfterF0, true),
        (Plain, 0xf1..=0xf3) => return Step::Stay(Tail3, true),
        (Plain, 0xf4) => return Step::Stay(AfterF4, true),
        (Tail1, 0x80..=0xbf) => Plain,
        (Tail2, 0x80..=0xbf) | (AfterE0, 0xa0..=0xbf) | (AfterEd, 0x80..=0x9f) => Tail1,
        (Tail3, 0x80..=0xbf) | (AfterF0, 0x90..=0xbf) | (AfterF4, 0x80..=0x8f) => Tail2,
        (Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Plain,
        (Escape, b'u') => Hex4,
        (Hex4, b'd' | b'D') => HexD,
        (Hex4, _) if byte.is_ascii_hexdigit() => Hex3,
        (HexD, b'0'..=b'7') => Hex2,
        (HexD, b'8' | b'9' | b'a' | b'b' | b'A' | b'B') => High2,
        (Hex3, _) if byte.is_ascii_hexdigit() => Hex2,
        (Hex2, _) if byte.is_ascii_hexdigit() => Hex1,
        (Hex1, _) if byte.is_ascii_hexdigit() => Plain,
        (High2, _) if byte.is_ascii_hexdigit() => High1,
        (High1, _) if byte.is_ascii_hexdigit() => LowEscape,
        (LowEscape, b'\\') => LowU,
        (LowU, b'u') => LowD,
        (LowD, b'd' | b'D') => LowC,
        (LowC, b'c'..=b'f' | b'C'..=b'F') => Hex2,
        _ => return Step::No,
    };
    Step::Stay(next, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characters of the string if `body` is complete.
    fn count(body: &[u8]) -> Option<usize> {
        let mut inside = Plain;
        let mut chars = 0;
        for &byte in body {
            match step(inside, byte, true) {
                Step::Stay(next, begins) => {
                    inside = next;
                    chars += usize::from(begins);
                }
                Step::No | Step::Close => return None,
            }
        }
        (inside == Plain).then_some(chars)
    }

    #[test]
    fn utf8_matches_the_standard_library() {
        // Every sequence of two bytes, and every edge of the longer ones.
        let edges = [
            0x00, 0x1f, 0x20, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xff,
        ];
        let mut bodies: Vec<Vec<u8>> = Vec::new();
        for a in 0..=255u8 {
            bodies.push(vec![a]);
            for b in 0..=255u8 {
                bodies.push(vec![a, b]);
            }
            for b in edges {
                for c in edges {
                    bodies.push(vec![a, b, c]);
                    for d in edges {
                        bodies.push(vec![a, b, c, d]);
                    }
                }
            }
        }
        for body in bodies {
            if body.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\') {
                continue;
            }
            let expected = std::str::from_utf8(&body).ok().map(|s| s.chars().count());
            assert_eq!(count(&body), expected, "{body:x?}");
        }
    }

    #[test]
    fn unicode_escapes_match_a_general_reader() {
        let units = [
            0x0000, 0x0041, 0xd7ff, 0xd800, 0xdbff, 0xdc00, 0xdfff, 0xe000, 0xffff,
        ];
        let mut bodies = Vec::new();
        for a in units {
            bodies.push(format!("\\u{a:04x}"));
            bodies.push(format!("\\u{a:04X}x"));
            for b in units {
                bodies.push(format!("\\u{a:04X}\\u{b:04x}"));
            }
        }
        for body in bodies {
            let general = serde_json::from_str::<String>(&format!("\"{body}\""));
            let expected = general.ok().map(|s| s.chars().count());
            assert_eq!(count(body.as_bytes()), expected, "{body}");
        }
    }
}
