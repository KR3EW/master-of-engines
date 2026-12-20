//! Character class lookup for the built-in pre-tokenizer.

use std::sync::OnceLock;

use crate::unicode_tables::RANGES;

pub(crate) use crate::unicode_tables::{LETTER, LOWER, MARK, NEWLINE, NUMBER, OTHER, SPACE, UPPER};

const CODE_POINTS: usize = 0x11_0000;

/// One class code per Unicode code point.
pub(crate) struct Classes {
    table: Box<[u8; CODE_POINTS]>,
}

impl Classes {
    fn build() -> Self {
        let table: Box<[u8]> = vec![OTHER; CODE_POINTS].into_boxed_slice();
        let mut table: Box<[u8; CODE_POINTS]> = match table.try_into() {
            Ok(table) => table,
            Err(_) => unreachable!("the vector has exactly CODE_POINTS elements"),
        };
        for &(first, last, class) in RANGES.iter() {
            table[first as usize..=last as usize].fill(class);
        }
        Classes { table }
    }

    /// Class of a code point given as `u32`; values above `0x10FFFF` map to
    /// the class of ordinary symbols.
    #[inline(always)]
    pub(crate) fn of(&self, code_point: u32) -> u8 {
        match self.table.get(code_point as usize) {
            Some(&class) => class,
            None => OTHER,
        }
    }
}

/// Unicode version of the character tables in the built-in pre-tokenizer.
///
/// The tables are fixed so that tokenization does not change with the Rust
/// toolchain or a dependency.
pub const UNICODE_VERSION: &str = crate::unicode_tables::UNICODE_VERSION;

/// The process-wide class table, built on first use (about 1 MiB).
pub(crate) fn classes() -> &'static Classes {
    static CLASSES: OnceLock<Classes> = OnceLock::new();
    CLASSES.get_or_init(Classes::build)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_checks() {
        let c = classes();
        assert_eq!(c.of('a' as u32), LOWER);
        assert_eq!(c.of('Z' as u32), UPPER);
        assert_eq!(c.of('ß' as u32), LOWER);
        assert_eq!(c.of('Ä' as u32), UPPER);
        assert_eq!(c.of('ǅ' as u32), UPPER); // Lt
        assert_eq!(c.of('中' as u32), LETTER);
        assert_eq!(c.of('ʰ' as u32), LETTER); // Lm
        assert_eq!(c.of('\u{301}' as u32), MARK);
        assert_eq!(c.of('7' as u32), NUMBER);
        assert_eq!(c.of('½' as u32), NUMBER);
        assert_eq!(c.of('Ⅷ' as u32), NUMBER);
        assert_eq!(c.of(' ' as u32), SPACE);
        assert_eq!(c.of('\t' as u32), SPACE);
        assert_eq!(c.of('\u{3000}' as u32), SPACE);
        assert_eq!(c.of('\u{85}' as u32), SPACE);
        assert_eq!(c.of('\n' as u32), NEWLINE);
        assert_eq!(c.of('\r' as u32), NEWLINE);
        assert_eq!(c.of('.' as u32), OTHER);
        assert_eq!(c.of(0), OTHER);
        assert_eq!(c.of(0x1F), OTHER); // not White_Space
        assert_eq!(c.of(0x200B), OTHER); // zero width space is not White_Space
        assert_eq!(c.of('😀' as u32), OTHER);
        assert_eq!(c.of(0x10FFFF), OTHER);
        assert_eq!(c.of(0x110000), OTHER);
    }

    #[test]
    fn ranges_are_sorted_and_disjoint() {
        let mut previous_last = None;
        for &(first, last, class) in RANGES.iter() {
            assert!(first <= last && last < CODE_POINTS as u32);
            assert!(class != OTHER && class <= NEWLINE);
            if let Some(previous) = previous_last {
                assert!(first > previous);
            }
            previous_last = Some(last);
        }
        assert_eq!(UNICODE_VERSION, "16.0.0");
    }
}
