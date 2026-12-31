//! The vocabulary, prepared for masks.

use std::fmt;

use crate::string::{Inside, Step, step};
use crate::trie::{ByteTrie, NONE};

/// Largest number of bytes of all tokens together.
const MAX_BYTES: usize = 1 << 28;
/// Most characters for which a ready mask is kept.
const READY_CHARS: usize = 31;
/// Fewer tokens than this are set one by one.
const READY_TOKENS: usize = 4096;

/// The tokens of a model, indexed for [`GrammarMask`](crate::GrammarMask).
///
/// Building it takes a moment and some megabytes; one value serves all
/// grammars and generations.
#[derive(Debug)]
pub struct Vocabulary {
    /// All token texts, one after the other.
    bytes: Vec<u8>,
    /// Start of each token in `bytes`, and the end of the last.
    starts: Vec<u32>,
    pub(crate) trie: ByteTrie,
    /// Tokens with the text of an earlier one: earlier token, this token.
    copies: Vec<(u32, u32)>,
    /// Per [`Inside`], with and without escapes.
    strings: Vec<[StringTokens; 2]>,
}

/// Why a [`Vocabulary`] cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VocabularyError {
    /// No token consists of just this byte, so output could get stuck.
    MissingByte(u8),
    /// The vocabulary is too large.
    TooLarge,
}

impl fmt::Display for VocabularyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingByte(byte) => write!(f, "no token consists of just the byte {byte:#04x}"),
            Self::TooLarge => write!(f, "the vocabulary is too large"),
        }
    }
}

impl std::error::Error for VocabularyError {}

/// The tokens that fit at one position inside a string.
#[derive(Debug)]
pub(crate) struct StringTokens {
    /// Tokens that stay inside, by the number of characters they begin.
    stay: Vec<u32>,
    /// `stay[..stay_ends[n]]` begin at most `n` characters.
    stay_ends: Vec<u32>,
    /// The masks of `stay[..stay_ends[n]]` for small `n`.
    ready: Vec<Box<[u64]>>,
    /// The mask of `stay`.
    all: Option<Box<[u64]>>,
    /// What follows the closing quote in the tokens that have one. Values
    /// index `closing_ends`.
    pub tails: ByteTrie,
    pub closing: Vec<Closing>,
    pub closing_ends: Vec<u32>,
}

/// A token with the closing quote of a string.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Closing {
    pub token: u32,
    /// Characters it begins before the quote.
    pub chars: u32,
    /// Bytes before the quote.
    pub before: u32,
}

impl Vocabulary {
    /// `tokens` yields the bytes of each token in order of the ids, or `None`
    /// for tokens without text (control tokens), which no mask ever allows.
    ///
    /// Every byte that occurs in UTF-8 text, control characters aside, must
    /// also exist as a token of its own.
    pub fn new<'a>(
        tokens: impl IntoIterator<Item = Option<&'a [u8]>>,
    ) -> Result<Self, VocabularyError> {
        let mut bytes = Vec::new();
        let mut starts = vec![0];
        for token in tokens {
            bytes.extend_from_slice(token.unwrap_or_default());
            if bytes.len() > MAX_BYTES || starts.len() >= NONE as usize {
                return Err(VocabularyError::TooLarge);
            }
            starts.push(bytes.len() as u32);
        }
        let text = |token: u32| {
            let token = token as usize;
            &bytes[starts[token] as usize..starts[token + 1] as usize]
        };
        let mut order: Vec<u32> = (0..starts.len() as u32 - 1)
            .filter(|&token| !text(token).is_empty())
            .collect();
        order.sort_unstable_by(|&a, &b| text(a).cmp(text(b)).then(a.cmp(&b)));
        let mut copies: Vec<(u32, u32)> = Vec::new();
        order.dedup_by(|token, first| {
            let same = text(*token) == text(*first);
            if same {
                copies.push((*first, *token));
            }
            same
        });
        let trie = ByteTrie::from_sorted(order.iter().map(|&token| (text(token), token)));
        for byte in (0x20..=0xf4).filter(|byte| !(0xc0..=0xc1).contains(byte)) {
            if trie
                .child(0, byte)
                .is_none_or(|node| trie.value(node) == NONE)
            {
                return Err(VocabularyError::MissingByte(byte));
            }
        }
        let words = (starts.len() - 1).div_ceil(64);
        let strings = Inside::ALL
            .iter()
            .map(|&inside| {
                [false, true].map(|escapes| StringTokens::new(&trie, words, inside, escapes))
            })
            .collect();
        Ok(Self {
            trie,
            copies,
            strings,
            bytes,
            starts,
        })
    }

    /// Number of tokens, those without text included.
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// Whether there are no tokens; never true for a usable vocabulary.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of words of a mask.
    pub fn words(&self) -> usize {
        self.len().div_ceil(64)
    }

    /// The bytes of a token; `None` outside the vocabulary or without text.
    pub fn text(&self, token: u32) -> Option<&[u8]> {
        let token = token as usize;
        let end = *self.starts.get(token.checked_add(1)?)?;
        let text = &self.bytes[self.starts[token] as usize..end as usize];
        (!text.is_empty()).then_some(text)
    }

    pub(crate) fn inside(&self, inside: Inside, escapes: bool) -> &StringTokens {
        &self.strings[inside as usize][usize::from(escapes)]
    }

    /// Gives every copy the bit of the first token with the same text.
    pub(crate) fn set_copies(&self, allowed: &mut [u64]) {
        for &(first, copy) in &self.copies {
            if allowed[first as usize / 64] >> (first % 64) & 1 == 1 {
                set(allowed, copy);
            }
        }
    }
}

pub(crate) fn set(allowed: &mut [u64], token: u32) {
    allowed[token as usize / 64] |= 1 << (token % 64);
}

fn union(allowed: &mut [u64], other: &[u64]) {
    for (word, other) in allowed.iter_mut().zip(other) {
        *word |= other;
    }
}

impl StringTokens {
    fn new(trie: &ByteTrie, words: usize, start: Inside, escapes: bool) -> Self {
        let mut stay: Vec<(u32, u32)> = Vec::new();
        let mut closing: Vec<(Vec<u8>, Closing)> = Vec::new();
        // State, characters and end of each node on the path.
        let mut path: Vec<(Inside, u32, u32)> = vec![(start, 0, trie.nodes[0].end)];
        let mut at = 1;
        while at < trie.nodes[0].end {
            while path.last().is_some_and(|&(_, _, end)| end <= at) {
                path.pop();
            }
            let Some(&(inside, chars, _)) = path.last() else {
                break;
            };
            let node = trie.nodes[at as usize];
            match step(inside, node.byte, escapes) {
                Step::No => at = node.end,
                Step::Close => {
                    let before = path.len() as u32 - 1;
                    collect_tails(trie, at, |tail, token| {
                        let entry = Closing {
                            token,
                            chars,
                            before,
                        };
                        closing.push((tail.to_vec(), entry));
                    });
                    at = node.end;
                }
                Step::Stay(next, begins) => {
                    let chars = chars + u32::from(begins);
                    if node.value != NONE {
                        stay.push((chars, node.value));
                    }
                    path.push((next, chars, node.end));
                    at += 1;
                }
            }
        }

        stay.sort_unstable();
        let most = stay.last().map_or(0, |&(chars, _)| chars);
        let stay_ends: Vec<u32> = (0..=most)
            .map(|n| stay.partition_point(|&(chars, _)| chars <= n) as u32)
            .collect();
        let stay: Vec<u32> = stay.into_iter().map(|(_, token)| token).collect();
        let mut ready = Vec::new();
        let mut all = None;
        if stay.len() >= READY_TOKENS {
            let mut mask = vec![0; words];
            let mut from = 0;
            for &end in stay_ends.iter().take(READY_CHARS + 1) {
                for &token in &stay[from..end as usize] {
                    set(&mut mask, token);
                }
                from = end as usize;
                ready.push(mask.clone().into_boxed_slice());
            }
            for &token in &stay[from..] {
                set(&mut mask, token);
            }
            all = Some(mask.into_boxed_slice());
        }

        closing.sort_by(|a, b| a.0.cmp(&b.0));
        let mut closing_ends: Vec<u32> = Vec::new();
        let mut tails: Vec<&[u8]> = Vec::new();
        for (i, (tail, _)) in closing.iter().enumerate() {
            if tails.last() == Some(&tail.as_slice()) {
                closing_ends.pop();
            } else {
                tails.push(tail);
            }
            closing_ends.push(i as u32 + 1);
        }
        let tails = ByteTrie::from_sorted(tails.into_iter().zip(0..));
        Self {
            stay,
            stay_ends,
            ready,
            all,
            tails,
            closing: closing.into_iter().map(|(_, entry)| entry).collect(),
            closing_ends,
        }
    }

    /// Adds the tokens that stay inside and begin at most `chars` characters.
    pub fn add_staying(&self, chars: u32, allowed: &mut [u64]) {
        let limit = (chars as usize).min(self.stay_ends.len() - 1);
        let (mut from, to) = (0, self.stay_ends[limit] as usize);
        if let Some(all) = &self.all {
            if to == self.stay.len() {
                return union(allowed, all);
            }
            let ready = limit.min(self.ready.len() - 1);
            union(allowed, &self.ready[ready]);
            from = self.stay_ends[ready] as usize;
        }
        for &token in &self.stay[from..to] {
            set(allowed, token);
        }
    }

    /// The tokens whose text after the closing quote is the tail `value`.
    pub fn closing(&self, value: u32) -> &[Closing] {
        let value = value as usize;
        let start = if value == 0 {
            0
        } else {
            self.closing_ends[value - 1]
        };
        &self.closing[start as usize..self.closing_ends[value] as usize]
    }
}

/// Calls `found` for every token at or below `node` with its bytes after it.
fn collect_tails(trie: &ByteTrie, node: u32, mut found: impl FnMut(&[u8], u32)) {
    let mut tail: Vec<u8> = Vec::new();
    let mut ends: Vec<u32> = Vec::new();
    if trie.value(node) != NONE {
        found(&tail, trie.value(node));
    }
    for at in node + 1..trie.nodes[node as usize].end {
        while ends.last().is_some_and(|&end| end <= at) {
            ends.pop();
            tail.pop();
        }
        let entry = trie.nodes[at as usize];
        tail.push(entry.byte);
        ends.push(entry.end);
        if entry.value != NONE {
            found(&tail, entry.value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_bytes() -> Vec<Vec<u8>> {
        (0..=255).map(|b| vec![b]).collect()
    }

    fn build(tokens: &[Vec<u8>]) -> Result<Vocabulary, VocabularyError> {
        Vocabulary::new(tokens.iter().map(|t| Some(t.as_slice())))
    }

    #[test]
    fn missing_bytes_are_reported() {
        let mut tokens = all_bytes();
        tokens[0x7b] = b"{{".to_vec();
        assert_eq!(
            build(&tokens).unwrap_err(),
            VocabularyError::MissingByte(0x7b)
        );
        assert_eq!(build(&[]).unwrap_err(), VocabularyError::MissingByte(0x20));
        // Raw control characters never occur in the output.
        tokens = all_bytes();
        tokens[1] = b"  ".to_vec();
        assert!(build(&tokens).is_ok());
    }

    #[test]
    fn text_of_control_tokens_is_absent() {
        let bytes = all_bytes();
        let tokens = [None]
            .into_iter()
            .chain(bytes.iter().map(|t| Some(t.as_slice())));
        let vocabulary = Vocabulary::new(tokens).unwrap();
        assert_eq!(vocabulary.len(), 257);
        assert_eq!(vocabulary.words(), 5);
        assert_eq!(vocabulary.text(0), None);
        assert_eq!(vocabulary.text(98), Some(&b"a"[..]));
        assert_eq!(vocabulary.text(257), None);
        assert_eq!(vocabulary.text(u32::MAX), None);
    }

    /// Enough tokens that ready masks are used, with 0 to 40 characters.
    #[test]
    fn staying_tokens_are_counted_in_characters() {
        let mut tokens = all_bytes();
        for i in 0..5000u32 {
            tokens.push(format!("{i:0width$}", width = 4 + i as usize % 37).into_bytes());
            tokens.push(format!("\u{e4}\\n{i}").into_bytes());
        }
        let vocabulary = build(&tokens).unwrap();
        let strings = vocabulary.inside(Inside::Plain, true);
        assert!(strings.all.is_some());
        for limit in [0, 1, 4, 5, 30, 31, 32, 33, 39, 40, 41, u32::MAX] {
            let mut mask = vec![0; vocabulary.words()];
            strings.add_staying(limit, &mut mask);
            for (token, text) in tokens.iter().enumerate() {
                let expected = if token < 256 {
                    let byte = token as u8;
                    let fits = (0x20..=0xf4).contains(&byte)
                        && byte != b'"'
                        && !(0x80..=0xc1).contains(&byte);
                    fits && limit >= 1
                } else {
                    let text = std::str::from_utf8(text).unwrap();
                    let chars = text.chars().count() - usize::from(text.contains('\\'));
                    chars <= limit as usize
                };
                let bit = mask[token / 64] >> (token % 64) & 1 == 1;
                assert_eq!(bit, expected, "limit {limit}, token {text:?}");
            }
        }
    }
}
