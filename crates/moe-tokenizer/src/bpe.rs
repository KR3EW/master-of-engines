//! Byte-pair encoding by rank.
//!
//! The vocabulary is a list of byte strings; the index of a string is its
//! rank. Encoding a piece starts with one part per byte and repeatedly joins
//! the two neighbouring parts whose concatenation has the lowest rank (the
//! leftmost such pair on ties), until no concatenation of two neighbours is
//! in the vocabulary. This is the scheme of the reference tokenizer; note that
//! it looks up byte strings, not a list of merge rules.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::error::{Error, Result};

/// Marks "no such token" in the rank tables.
const NONE: u32 = u32::MAX;

/// Pieces up to this many bytes use the simple quadratic merge loop; longer
/// ones use a heap so that pathological input stays `O(n log n)`.
const SMALL_PIECE_MAX: usize = 96;

#[derive(Clone, Copy)]
struct Slot {
    /// Upper hash bits, to skip most byte comparisons.
    tag: u32,
    /// Rank stored in this slot, or [`NONE`] if the slot is empty.
    rank: u32,
}

/// The byte-level vocabulary with its lookup structures.
pub(crate) struct Vocab {
    /// All token byte strings, concatenated in rank order.
    blob: Vec<u8>,
    /// `offsets[rank]..offsets[rank + 1]` is the range of a token in `blob`.
    offsets: Vec<u32>,
    /// Open-addressing hash table over tokens of three or more bytes.
    slots: Vec<Slot>,
    mask: usize,
    /// Direct table for two-byte tokens, indexed by `first << 8 | second`.
    pairs: Vec<u32>,
}

/// Reusable buffers for [`Vocab::encode_piece`].
#[derive(Default)]
pub(crate) struct Scratch {
    starts: Vec<u32>,
    tokens: Vec<u32>,
    ranks: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

#[inline(always)]
fn mix(value: u64) -> u64 {
    let wide = u128::from(value).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835);
    (wide as u64) ^ ((wide >> 64) as u64)
}

/// Hash of a byte string; tuned for short keys, not for adversarial input
/// (the table is fixed once the vocabulary is loaded).
#[inline(always)]
fn hash(bytes: &[u8]) -> u64 {
    let mut state = (bytes.len() as u64).wrapping_mul(0xA076_1D64_78BD_642F);
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        state = mix(state ^ u64::from_le_bytes(*word));
    }
    if !rest.is_empty() {
        let mut word = [0u8; 8];
        word[..rest.len()].copy_from_slice(rest);
        state = mix(state ^ u64::from_le_bytes(word));
    }
    mix(state ^ 0xE703_7ED1_A0B4_28DB)
}

impl Vocab {
    /// Builds the lookup tables.
    ///
    /// `blob` and `offsets` describe the tokens in rank order. The first 256
    /// tokens must be the single bytes `0..=255` and all tokens must be
    /// distinct and non-empty; anything else is rejected.
    pub(crate) fn new(blob: Vec<u8>, offsets: Vec<u32>) -> Result<Self> {
        let invalid = |message: &str| Error::InvalidTokenizer(message.to_owned());
        if offsets.first() != Some(&0) || offsets.last().copied() != u32::try_from(blob.len()).ok()
        {
            return Err(invalid("vocabulary offsets do not cover the token bytes"));
        }
        let count = offsets.len() - 1;
        if count < 256 {
            return Err(invalid(
                "vocabulary must start with the 256 single-byte tokens",
            ));
        }
        if count >= NONE as usize {
            return Err(invalid("vocabulary is too large"));
        }
        if offsets.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid("vocabulary contains an empty token"));
        }
        for byte in 0..256usize {
            if offsets[byte] as usize != byte || blob[byte] as usize != byte {
                return Err(invalid(
                    "vocabulary must start with the 256 single-byte tokens",
                ));
            }
        }

        let capacity = (count * 2).next_power_of_two().max(16);
        let mut vocab = Vocab {
            blob,
            offsets,
            slots: vec![Slot { tag: 0, rank: NONE }; capacity],
            mask: capacity - 1,
            pairs: vec![NONE; 1 << 16],
        };
        for rank in 256..count {
            let range = vocab.offsets[rank] as usize..vocab.offsets[rank + 1] as usize;
            let length = range.len();
            let duplicate = match length {
                1 => true,
                2 => {
                    let index = (usize::from(vocab.blob[range.start]) << 8)
                        | usize::from(vocab.blob[range.start + 1]);
                    let seen = vocab.pairs[index] != NONE;
                    vocab.pairs[index] = rank as u32;
                    seen
                }
                _ => {
                    let bytes = &vocab.blob[range];
                    let seen = vocab.find_long(bytes) != NONE;
                    let hashed = hash(bytes);
                    let mut index = hashed as usize & vocab.mask;
                    while vocab.slots[index].rank != NONE {
                        index = (index + 1) & vocab.mask;
                    }
                    vocab.slots[index] = Slot {
                        tag: (hashed >> 32) as u32,
                        rank: rank as u32,
                    };
                    seen
                }
            };
            if duplicate {
                return Err(Error::InvalidTokenizer(format!(
                    "token bytes of rank {rank} occur twice in the vocabulary"
                )));
            }
        }
        Ok(vocab)
    }

    /// Bytes of the token with the given rank.
    #[inline]
    pub(crate) fn bytes(&self, rank: u32) -> Option<&[u8]> {
        let rank = rank as usize;
        let start = *self.offsets.get(rank)? as usize;
        let end = *self.offsets.get(rank + 1)? as usize;
        self.blob.get(start..end)
    }

    #[inline(always)]
    fn find_pair(&self, first: u8, second: u8) -> u32 {
        self.pairs[(usize::from(first) << 8) | usize::from(second)]
    }

    #[inline(always)]
    fn find_long(&self, bytes: &[u8]) -> u32 {
        let hashed = hash(bytes);
        let tag = (hashed >> 32) as u32;
        let mut index = hashed as usize & self.mask;
        loop {
            let slot = self.slots[index];
            if slot.rank == NONE {
                return NONE;
            }
            if slot.tag == tag {
                let start = self.offsets[slot.rank as usize] as usize;
                let end = self.offsets[slot.rank as usize + 1] as usize;
                if &self.blob[start..end] == bytes {
                    return slot.rank;
                }
            }
            index = (index + 1) & self.mask;
        }
    }

    /// Rank of `bytes`, or [`NONE`].
    #[inline(always)]
    fn find(&self, bytes: &[u8]) -> u32 {
        match *bytes {
            [] => NONE,
            [byte] => u32::from(byte),
            [first, second] => self.find_pair(first, second),
            _ => self.find_long(bytes),
        }
    }

    /// Rank of `bytes` if it is a token.
    pub(crate) fn rank_of(&self, bytes: &[u8]) -> Option<u32> {
        match self.find(bytes) {
            NONE => None,
            rank => Some(rank),
        }
    }

    /// Encodes one pre-tokenizer piece, appending `rank + id_offset` values.
    #[inline]
    pub(crate) fn encode_piece(
        &self,
        piece: &[u8],
        id_offset: u32,
        scratch: &mut Scratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let whole = self.find(piece);
        if whole != NONE {
            out.push(whole + id_offset);
            return Ok(());
        }
        if piece.len() <= SMALL_PIECE_MAX {
            self.merge_small(piece, id_offset, scratch, out);
            Ok(())
        } else if piece.len() < NONE as usize {
            self.merge_large(piece, id_offset, scratch, out);
            Ok(())
        } else {
            Err(Error::InputTooLarge)
        }
    }

    /// Merge loop with a linear search for the lowest rank; `piece` has at
    /// least two bytes.
    fn merge_small(&self, piece: &[u8], id_offset: u32, scratch: &mut Scratch, out: &mut Vec<u32>) {
        let len = piece.len();
        let Scratch {
            starts,
            tokens,
            ranks,
            ..
        } = scratch;
        starts.clear();
        tokens.clear();
        ranks.clear();
        // Part `i` covers `starts[i]..starts[i + 1]`; `ranks[i]` is the rank
        // of parts `i` and `i + 1` joined.
        for i in 0..len {
            starts.push(i as u32);
            tokens.push(u32::from(piece[i]));
            ranks.push(if i + 1 < len {
                self.find_pair(piece[i], piece[i + 1])
            } else {
                NONE
            });
        }
        starts.push(len as u32);

        loop {
            let mut best = NONE;
            let mut at = 0;
            for (i, &rank) in ranks.iter().enumerate() {
                if rank < best {
                    best = rank;
                    at = i;
                }
            }
            if best == NONE {
                break;
            }
            // Join parts `at` and `at + 1`.
            tokens[at] = best;
            starts.remove(at + 1);
            tokens.remove(at + 1);
            ranks.remove(at + 1);
            let parts = tokens.len();
            ranks[at] = if at + 1 < parts {
                self.find(&piece[starts[at] as usize..starts[at + 2] as usize])
            } else {
                NONE
            };
            if at > 0 {
                ranks[at - 1] = self.find(&piece[starts[at - 1] as usize..starts[at + 1] as usize]);
            }
        }
        out.extend(tokens.iter().map(|&token| token + id_offset));
    }

    /// Same result as [`Self::merge_small`], with a heap of candidate pairs
    /// and a linked list of parts.
    fn merge_large(&self, piece: &[u8], id_offset: u32, scratch: &mut Scratch, out: &mut Vec<u32>) {
        let len = piece.len();
        let Scratch {
            tokens,
            ranks,
            next,
            prev,
            heap,
            ..
        } = scratch;
        // All arrays are indexed by the byte offset at which a part starts.
        // `tokens[i] == NONE` marks an offset that no longer starts a part.
        tokens.clear();
        ranks.clear();
        next.clear();
        prev.clear();
        heap.clear();
        for i in 0..len {
            tokens.push(u32::from(piece[i]));
            next.push(i as u32 + 1);
            prev.push((i as u32).wrapping_sub(1));
            let rank = if i + 1 < len {
                self.find_pair(piece[i], piece[i + 1])
            } else {
                NONE
            };
            ranks.push(rank);
            if rank != NONE {
                heap.push(Reverse((rank, i as u32)));
            }
        }

        while let Some(Reverse((rank, start))) = heap.pop() {
            let at = start as usize;
            // Entries go stale when one of the two parts was merged away or
            // grew; a pair of parts has a unique byte string, hence a unique
            // rank, so comparing the rank is enough.
            if tokens[at] == NONE || ranks[at] != rank {
                continue;
            }
            let second = next[at] as usize;
            let after = next[second] as usize;
            tokens[at] = rank;
            tokens[second] = NONE;
            ranks[second] = NONE;
            next[at] = after as u32;
            let joined = if after < len {
                prev[after] = start;
                self.find(&piece[at..next[after] as usize])
            } else {
                NONE
            };
            ranks[at] = joined;
            if joined != NONE {
                heap.push(Reverse((joined, start)));
            }
            if at > 0 {
                let before = prev[at] as usize;
                let joined = self.find(&piece[before..after]);
                ranks[before] = joined;
                if joined != NONE {
                    heap.push(Reverse((joined, before as u32)));
                }
            }
        }

        let mut at = 0;
        while at < len {
            out.push(tokens[at] + id_offset);
            at = next[at] as usize;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(extra: &[&[u8]]) -> Vocab {
        let mut blob: Vec<u8> = (0..=255).collect();
        let mut offsets: Vec<u32> = (0..=256).collect();
        for token in extra {
            blob.extend_from_slice(token);
            offsets.push(blob.len() as u32);
        }
        Vocab::new(blob, offsets).unwrap()
    }

    fn encode(vocab: &Vocab, piece: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        vocab
            .encode_piece(piece, 0, &mut Scratch::default(), &mut out)
            .unwrap();
        out
    }

    fn encode_both(vocab: &Vocab, piece: &[u8]) -> Vec<u32> {
        let mut small = Vec::new();
        let mut large = Vec::new();
        let mut scratch = Scratch::default();
        vocab.merge_small(piece, 0, &mut scratch, &mut small);
        vocab.merge_large(piece, 0, &mut scratch, &mut large);
        assert_eq!(small, large, "piece {piece:?}");
        small
    }

    #[test]
    fn lowest_rank_merges_first() {
        // "ab" = 256, "bc" = 257, "abc" = 258, "cd" = 259
        let v = vocab(&[b"ab", b"bc", b"abc", b"cd"]);
        assert_eq!(encode(&v, b"abc"), [258]);
        assert_eq!(encode_both(&v, b"abcd"), [258, u32::from(b'd')]);
        assert_eq!(encode_both(&v, b"bcd"), [257, u32::from(b'd')]);
        assert_eq!(
            encode_both(&v, b"xbcdx"),
            [u32::from(b'x'), 257, u32::from(b'd'), u32::from(b'x')]
        );
    }

    #[test]
    fn a_token_is_only_reachable_through_its_merges() {
        // "abcd" exists but neither "ab"+"cd" nor "abc"+"d" nor "a"+"bcd" can
        // be built, so it only matches as a whole piece.
        let v = vocab(&[b"abcd", b"bc"]);
        assert_eq!(encode(&v, b"abcd"), [256]);
        assert_eq!(
            encode_both(&v, b"abcde"),
            [u32::from(b'a'), 257, u32::from(b'd'), u32::from(b'e')]
        );
    }

    #[test]
    fn ties_resolve_left_to_right() {
        let v = vocab(&[b"aa", b"aaa"]);
        assert_eq!(encode_both(&v, b"aaaa"), [256, 256]);
        assert_eq!(encode_both(&v, b"aaaaa"), [256, 257]);
        let v = vocab(&[b"aa", b"aaaa"]);
        assert_eq!(encode_both(&v, b"aaaaaa"), [257, 256]);
    }

    #[test]
    fn small_and_large_paths_agree_on_generated_input() {
        let v = vocab(&[
            b"ab",
            b"ba",
            b"aa",
            b"aba",
            b"bab",
            b"abab",
            b"bb",
            b"abba",
            b"aab",
            b"baab",
            b"\xE4\xB8",
            b"\xE4\xB8\xAD",
        ]);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let alphabet: &[&[u8]] = &[b"a", b"b", b"a", b"b", b"c", b"\xE4\xB8\xAD"];
        for round in 0..2000 {
            let mut piece = Vec::new();
            let parts = 2 + round % 40;
            for _ in 0..parts {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                piece.extend_from_slice(alphabet[(state % alphabet.len() as u64) as usize]);
            }
            encode_both(&v, &piece);
        }
    }

    #[test]
    fn long_pieces_take_the_heap_path() {
        let v = vocab(&[b"ab", b"abab", b"abababab"]);
        let piece = b"ab".repeat(1000);
        let ids = encode(&v, &piece);
        assert_eq!(ids, vec![258; 250]);
        let piece = vec![b'z'; 5000];
        assert_eq!(encode(&v, &piece), vec![u32::from(b'z'); 5000]);
    }

    #[test]
    fn rejects_broken_vocabularies() {
        let bytes: Vec<u8> = (0..=255).collect();
        let offsets: Vec<u32> = (0..=256).collect();
        assert!(Vocab::new(bytes.clone(), offsets.clone()).is_ok());
        // too short
        assert!(Vocab::new(bytes[..10].to_vec(), (0..=10).collect()).is_err());
        // wrong single bytes
        let mut swapped = bytes.clone();
        swapped.swap(3, 4);
        assert!(Vocab::new(swapped, offsets.clone()).is_err());
        // duplicate tokens
        for duplicate in [&b"a"[..], b"ab", b"abc"] {
            let mut blob = bytes.clone();
            let mut offs = offsets.clone();
            for _ in 0..2 {
                blob.extend_from_slice(duplicate);
                offs.push(blob.len() as u32);
            }
            assert!(Vocab::new(blob, offs).is_err(), "{duplicate:?}");
        }
        // empty token
        let mut offs = offsets.clone();
        offs.push(256);
        assert!(Vocab::new(bytes.clone(), offs).is_err());
        // offsets that do not match the blob
        assert!(Vocab::new(bytes, (0..=255).collect()).is_err());
    }
}
