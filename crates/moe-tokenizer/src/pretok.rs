//! Pre-tokenizer: cuts text into the pieces that byte-pair encoding runs on.
//!
//! A tekken file carries the split rule as a regex (`config.pattern`). The two
//! patterns Mistral ships are implemented here by hand, as a linear scanner
//! over character classes; it yields exactly the matches a backtracking regex
//! engine finds for the pattern, without lookahead or backtracking cost. Any
//! other pattern is compiled with `fancy-regex` when the `regex-fallback`
//! feature is enabled.
//!
//! # The pattern
//!
//! With `U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`, `W = [\p{Ll}\p{Lm}\p{Lo}\p{M}]`,
//! `N = \p{N}` and `X = [^\s\p{L}\p{N}]`, the alternatives are tried in this
//! order at every position:
//!
//! 1. `[^\r\n\p{L}\p{N}]? U* W+`: a word, with one optional leading
//!    non-letter such as a space.
//! 2. `[^\r\n\p{L}\p{N}]? U+ W*`: an upper-case word.
//! 3. numbers: either one digit (`\p{N}`), or groups of three counted from the
//!    right end of the digit run
//!    (`N{1,3}(?=(?:N{3})*(?!N))`, followed by an unreachable `N{1,2}`).
//! 4. ` ?X+[\r\n/]*`: punctuation and symbols.
//! 5. `\s*[\r\n]+`: whitespace up to the last line break of the run.
//! 6. `\s+(?!\S)`: whitespace, leaving the last character to the next word.
//! 7. `\s+`.

use crate::error::{Error, Result};
use crate::unicode::{Classes, LETTER, LOWER, MARK, NEWLINE, NUMBER, OTHER, SPACE, UPPER, classes};

/// Pattern of Mistral tokenizers up to format v13: every digit on its own.
pub(crate) const PATTERN_SINGLE_DIGITS: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Pattern of the Mistral 5 tokenizer: digits in groups of three from the right.
pub(crate) const PATTERN_DIGIT_TRIPLES: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// How the built-in scanner cuts runs of numeric characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DigitGrouping {
    /// Every numeric character is its own piece.
    Single,
    /// Groups of three counted from the right end of the run.
    TriplesFromRight,
}

/// A compiled split rule.
pub(crate) enum Splitter {
    /// Hand-written scanner for the two known Mistral patterns.
    Builtin(DigitGrouping),
    /// Any other pattern, run by a backtracking regex engine.
    #[cfg(feature = "regex-fallback")]
    Regex(Box<fancy_regex::Regex>),
}

impl Splitter {
    /// Picks the scanner for `pattern`.
    pub(crate) fn for_pattern(pattern: &str) -> Result<Self> {
        if pattern == PATTERN_DIGIT_TRIPLES {
            return Ok(Splitter::Builtin(DigitGrouping::TriplesFromRight));
        }
        if pattern == PATTERN_SINGLE_DIGITS {
            return Ok(Splitter::Builtin(DigitGrouping::Single));
        }
        Self::regex(pattern)
    }

    /// Compiles `pattern` with the regex engine even if it is built in.
    #[cfg(feature = "regex-fallback")]
    pub(crate) fn regex(pattern: &str) -> Result<Self> {
        fancy_regex::Regex::new(pattern)
            .map(|regex| Splitter::Regex(Box::new(regex)))
            .map_err(|e| Error::UnsupportedPattern(e.to_string()))
    }

    /// Without the `regex-fallback` feature only the built-in patterns work.
    #[cfg(not(feature = "regex-fallback"))]
    pub(crate) fn regex(_pattern: &str) -> Result<Self> {
        Err(Error::UnsupportedPattern(
            "pattern is not built in and the `regex-fallback` feature is disabled".to_owned(),
        ))
    }

    /// `true` if the hand-written scanner is in use.
    pub(crate) fn is_builtin(&self) -> bool {
        matches!(self, Splitter::Builtin(_))
    }

    /// Calls `emit` with every piece of `text`, in order.
    ///
    /// The built-in scanner never fails and covers the whole text. The regex
    /// fallback can fail (backtracking limit) and skips text that the pattern
    /// does not match, like the reference implementation does.
    #[inline]
    pub(crate) fn split<F>(&self, text: &str, mut emit: F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        match self {
            Splitter::Builtin(grouping) => {
                let bytes = text.as_bytes();
                let mut scanner = Scanner {
                    bytes,
                    classes: classes(),
                    grouping: *grouping,
                    number_run_end: 0,
                };
                let mut start = 0;
                while start < bytes.len() {
                    let end = scanner.piece_end(start);
                    debug_assert!(end > start && end <= bytes.len());
                    emit(&bytes[start..end])?;
                    start = end;
                }
                Ok(())
            }
            #[cfg(feature = "regex-fallback")]
            Splitter::Regex(regex) => {
                for found in regex.find_iter(text) {
                    let found = found.map_err(|e| Error::Pretokenize(e.to_string()))?;
                    if !found.as_str().is_empty() {
                        emit(found.as_str().as_bytes())?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Result of matching the two word alternatives at one position.
struct Word {
    /// End of `U* W+`, if it matches.
    lower: Option<usize>,
    /// End of `U+ W*`, if it matches.
    upper: Option<usize>,
}

struct Scanner<'a> {
    bytes: &'a [u8],
    classes: &'static Classes,
    grouping: DigitGrouping,
    /// End of the numeric run that is currently cut into triples; the number
    /// of characters between the current position and this offset is a
    /// multiple of three.
    number_run_end: usize,
}

impl Scanner<'_> {
    /// Class and byte length of the character that starts at `i`.
    ///
    /// `i` must be a character boundary below `bytes.len()`. The input is
    /// valid UTF-8 (it comes from a `&str`); a truncated sequence cannot
    /// occur, and the fallbacks below only keep the code free of panics.
    #[inline(always)]
    fn class_at(&self, i: usize) -> (u8, usize) {
        let b0 = self.bytes[i];
        if b0 < 0x80 {
            return (self.classes.of(u32::from(b0)), 1);
        }
        let cont = |k: usize| u32::from(self.bytes.get(i + k).copied().unwrap_or(0x80) & 0x3F);
        if b0 < 0xE0 {
            (self.classes.of(((u32::from(b0) & 0x1F) << 6) | cont(1)), 2)
        } else if b0 < 0xF0 {
            (
                self.classes
                    .of(((u32::from(b0) & 0x0F) << 12) | (cont(1) << 6) | cont(2)),
                3,
            )
        } else {
            let code = ((u32::from(b0) & 0x07) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3);
            (self.classes.of(code), 4)
        }
    }

    /// End of the piece that starts at `start` (`start < bytes.len()`).
    #[inline]
    fn piece_end(&mut self, start: usize) -> usize {
        let len = self.bytes.len();
        if start < self.number_run_end {
            // Inside a numeric run with a multiple of three characters left.
            let mut end = start;
            for _ in 0..3 {
                end += self.class_at(end).1;
            }
            return end.min(len);
        }
        let (class, width) = self.class_at(start);
        let after = (start + width).min(len);
        match class {
            UPPER | LOWER | LETTER => {
                let word = self.word(start);
                word.lower.or(word.upper).unwrap_or(after)
            }
            NUMBER => self.number(after),
            NEWLINE => self.whitespace(start),
            _ => {
                // Symbols, marks and spaces may lead a word (alternatives 1
                // and 2). A mark may also be part of the word itself, which
                // the regex tries after the "one leading character" reading.
                let led = self.word(after);
                if let Some(end) = led.lower {
                    return end;
                }
                let own = if class == MARK {
                    self.word(start)
                } else {
                    Word {
                        lower: None,
                        upper: None,
                    }
                };
                if let Some(end) = own.lower.or(led.upper).or(own.upper) {
                    return end;
                }
                if class != SPACE {
                    return self.symbols(start);
                }
                if self.bytes[start] == b' ' && after < len {
                    let next = self.class_at(after).0;
                    if next != SPACE && next != NEWLINE {
                        // A letter or number would have matched above, so
                        // this is a symbol or mark: ` ?X+[\r\n/]*`.
                        return self.symbols(after);
                    }
                }
                self.whitespace(start)
            }
        }
    }

    /// Matches `U* W+` and `U+ W*` at `start` (which may be `bytes.len()`).
    #[inline]
    fn word(&self, start: usize) -> Word {
        let len = self.bytes.len();
        // Greedy `U*`. A regex engine that then fails to find `W+` gives
        // characters back one by one; the first position that works is the
        // last character of the run that is in both classes.
        let mut i = start;
        let mut last_shared_end = None;
        while i < len {
            let (class, width) = self.class_at(i);
            match class {
                UPPER => i += width,
                LETTER | MARK => {
                    i += width;
                    last_shared_end = Some(i);
                }
                _ => break,
            }
        }
        let upper_end = i;
        // `W` after the `U` run can only start with a lower-case letter.
        let mut j = upper_end;
        while j < len {
            let (class, width) = self.class_at(j);
            match class {
                LOWER => j += width,
                LETTER | MARK if j > upper_end => j += width,
                _ => break,
            }
        }
        Word {
            lower: if j > upper_end {
                Some(j)
            } else {
                last_shared_end
            },
            upper: if upper_end > start { Some(j) } else { None },
        }
    }

    /// Numeric run whose first character ends at `after`.
    #[inline]
    fn number(&mut self, after: usize) -> usize {
        if self.grouping == DigitGrouping::Single {
            return after;
        }
        let len = self.bytes.len();
        // Ends of the first three characters, and the length of the run.
        let mut ends = [after; 3];
        let mut count = 1usize;
        let mut i = after;
        while i < len {
            let (class, width) = self.class_at(i);
            if class != NUMBER {
                break;
            }
            i += width;
            if count < 3 {
                ends[count] = i;
            }
            count += 1;
        }
        // The lookahead `(?=(?:N{3})*(?!N))` holds exactly when a multiple of
        // three numeric characters follows, so the first group takes the
        // remainder and all later groups take three.
        let first = match count % 3 {
            0 => 3,
            rest => rest,
        };
        self.number_run_end = i;
        ends[first - 1]
    }

    /// ` ?X+[\r\n/]*` with the `X` run starting at `start`.
    #[inline]
    fn symbols(&self, start: usize) -> usize {
        let len = self.bytes.len();
        let mut i = start;
        while i < len {
            let (class, width) = self.class_at(i);
            if class != OTHER && class != MARK {
                break;
            }
            i += width;
        }
        while i < len && matches!(self.bytes[i], b'\r' | b'\n' | b'/') {
            i += 1;
        }
        i
    }

    /// The three whitespace alternatives at `start`.
    #[inline]
    fn whitespace(&self, start: usize) -> usize {
        let len = self.bytes.len();
        let mut i = start;
        let mut last_start = start;
        let mut last_newline_end = None;
        let mut count = 0usize;
        while i < len {
            let (class, width) = self.class_at(i);
            if class != SPACE && class != NEWLINE {
                break;
            }
            last_start = i;
            i += width;
            count += 1;
            if class == NEWLINE {
                last_newline_end = Some(i);
            }
        }
        if let Some(end) = last_newline_end {
            // `\s*[\r\n]+`: greedy `\s*` backs off to the last line break.
            return end;
        }
        if i == len || count < 2 {
            // `\s+(?!\S)` at the end of the text, or plain `\s+` for a single
            // whitespace character in front of something else.
            return i;
        }
        // `\s+(?!\S)` gives the last whitespace character back.
        last_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(splitter: &Splitter, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        splitter
            .split(text, |piece| {
                out.push(String::from_utf8(piece.to_vec()).unwrap());
                Ok(())
            })
            .unwrap();
        out
    }

    fn triples(text: &str) -> Vec<String> {
        pieces(&Splitter::Builtin(DigitGrouping::TriplesFromRight), text)
    }

    #[test]
    fn selects_builtin_scanner_for_known_patterns() {
        assert!(
            Splitter::for_pattern(PATTERN_DIGIT_TRIPLES)
                .unwrap()
                .is_builtin()
        );
        assert!(
            Splitter::for_pattern(PATTERN_SINGLE_DIGITS)
                .unwrap()
                .is_builtin()
        );
    }

    #[test]
    fn words_and_spaces() {
        assert_eq!(triples("Hello world"), ["Hello", " world"]);
        assert_eq!(triples("Straße über Öl"), ["Straße", " über", " Öl"]);
        assert_eq!(triples("HTTPServer"), ["HTTPServer"]);
        assert_eq!(triples("fooBar"), ["foo", "Bar"]);
        assert_eq!(triples("ABC def"), ["ABC", " def"]);
        assert_eq!(triples("a  b"), ["a", " ", " b"]);
        assert_eq!(triples("a   "), ["a", "   "]);
        assert_eq!(triples(""), Vec::<String>::new());
    }

    #[test]
    fn numbers_group_from_the_right() {
        assert_eq!(triples("1"), ["1"]);
        assert_eq!(triples("12"), ["12"]);
        assert_eq!(triples("123"), ["123"]);
        assert_eq!(triples("1234"), ["1", "234"]);
        assert_eq!(triples("12345"), ["12", "345"]);
        assert_eq!(triples("1234567"), ["1", "234", "567"]);
        assert_eq!(
            triples("x 1234567.25"),
            ["x", " ", "1", "234", "567", ".", "25"]
        );
        assert_eq!(triples("٣٤٥٦"), ["٣", "٤٥٦"]);
        assert_eq!(
            pieces(&Splitter::Builtin(DigitGrouping::Single), "1234"),
            ["1", "2", "3", "4"]
        );
    }

    #[test]
    fn symbols_and_line_breaks() {
        assert_eq!(triples("a, b"), ["a", ",", " b"]);
        assert_eq!(triples("x == y"), ["x", " ==", " y"]);
        assert_eq!(triples("..hello"), ["..", "hello"]);
        assert_eq!(triples(".hello"), [".hello"]);
        assert_eq!(triples("a;\n\nb"), ["a", ";\n\n", "b"]);
        assert_eq!(triples("http://x"), ["http", "://", "x"]);
        assert_eq!(triples("a \n  b"), ["a", " \n", " ", " b"]);
        assert_eq!(triples("\r\n\r\n"), ["\r\n\r\n"]);
        assert_eq!(triples("\t\tx"), ["\t", "\tx"]);
        assert_eq!(triples("a\u{0}b"), ["a", "\u{0}b"]);
    }

    #[test]
    fn caseless_letters_and_marks() {
        assert_eq!(triples("中文字"), ["中文字"]);
        assert_eq!(triples("中A"), ["中", "A"]);
        assert_eq!(triples("A中"), ["A中"]);
        assert_eq!(triples("e\u{301}a"), ["e\u{301}a"]);
        // A mark in front of capitals is its own piece: the regex first reads
        // it as the leading character, fails, then reads it as the word.
        assert_eq!(triples("\u{301}ABC"), ["\u{301}", "ABC"]);
        assert_eq!(triples("\u{301}abc"), ["\u{301}abc"]);
        assert_eq!(triples("\u{301}"), ["\u{301}"]);
        assert_eq!(triples("👍🏽 ok"), ["👍🏽", " ok"]);
    }

    #[cfg(feature = "regex-fallback")]
    mod against_regex {
        use super::*;

        /// Small deterministic generator (xorshift64*), enough for test input.
        struct Rng(u64);

        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 >> 12;
                self.0 ^= self.0 << 25;
                self.0 ^= self.0 >> 27;
                self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
            }

            fn below(&mut self, n: usize) -> usize {
                (self.next() % n as u64) as usize
            }
        }

        /// Characters from every class the pattern distinguishes, weighted
        /// towards the ones with special treatment.
        const ALPHABET: &[char] = &[
            'a',
            'b',
            'z',
            'ß',
            'é',
            'A',
            'B',
            'Ä',
            'ǅ',
            'ʰ',
            '中',
            'あ',
            'ع',
            '\u{301}',
            '\u{20DD}',
            '\u{93E}',
            '0',
            '1',
            '7',
            '٣',
            '½',
            'Ⅷ',
            ' ',
            ' ',
            ' ',
            '\t',
            '\u{A0}',
            '\u{3000}',
            '\u{2028}',
            '\u{85}',
            '\u{B}',
            '\n',
            '\n',
            '\r',
            '.',
            ',',
            '/',
            '/',
            '-',
            '_',
            '"',
            '\\',
            '😀',
            '\u{200D}',
            '\u{0}',
            '\u{1F}',
            '\u{7F}',
            '\u{FFFD}',
            '\u{E000}',
            '\u{10FFFF}',
        ];

        fn check(pattern: &str, seed: u64, rounds: usize) {
            let builtin = Splitter::for_pattern(pattern).unwrap();
            assert!(builtin.is_builtin());
            let regex = Splitter::regex(pattern).unwrap();
            let mut rng = Rng(seed);
            for _ in 0..rounds {
                let len = rng.below(24);
                let text: String = (0..len)
                    .map(|_| ALPHABET[rng.below(ALPHABET.len())])
                    .collect();
                assert_eq!(
                    pieces(&builtin, &text),
                    pieces(&regex, &text),
                    "text: {text:?}"
                );
            }
        }

        #[test]
        fn digit_triples_pattern_matches_regex_engine() {
            check(PATTERN_DIGIT_TRIPLES, 0x9E37_79B9_7F4A_7C15, 200_000);
        }

        #[test]
        fn single_digit_pattern_matches_regex_engine() {
            check(PATTERN_SINGLE_DIGITS, 0xD1B5_4A32_D192_ED03, 100_000);
        }

        #[test]
        fn unknown_patterns_use_the_regex_engine() {
            let splitter = Splitter::for_pattern(r"\w+|\s+|.").unwrap();
            assert!(!splitter.is_builtin());
            assert_eq!(pieces(&splitter, "ab  c!"), ["ab", "  ", "c", "!"]);
            assert!(matches!(
                Splitter::for_pattern("(unclosed"),
                Err(Error::UnsupportedPattern(_))
            ));
        }
    }
}
