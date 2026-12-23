//! Vectors of pictures on their way into the text model.
//!
//! A place in a picture has a number at or above [`PICTURE_TOKENS`] ([`moe_core::picture`]) and
//! no row in the embedding table. Its vector lies in host memory until a pass needs it; the
//! pass writes the vectors of its rows to a small buffer of its own and hands the kernels
//! `2^31 + row` as the token.

use std::collections::BTreeMap;

use moe_core::{PICTURE_TOKENS, TokenId};

use crate::device::{BufferId, Gpu};
use crate::error::{Error, Result};

/// The vectors kept in host memory, by the number of their first place.
#[derive(Debug, Default)]
pub struct Held {
    width: usize,
    runs: BTreeMap<TokenId, Vec<f32>>,
}

impl Held {
    /// Nothing yet, for vectors of `width` values.
    pub fn new(width: usize) -> Held {
        Held {
            width,
            runs: BTreeMap::new(),
        }
    }

    /// Keeps the vectors of the places from `first` on.
    ///
    /// # Errors
    /// If the numbers are those of tokens or in use, or the vectors have another width.
    pub fn hold(&mut self, first: TokenId, vectors: Vec<f32>) -> Result<()> {
        let bad = |what: &str| Error::Range(format!("picture vectors from {first}: {what}"));
        if vectors.is_empty() || self.width == 0 || !vectors.len().is_multiple_of(self.width) {
            return Err(bad("another width"));
        }
        let places = (vectors.len() / self.width) as u32;
        let end = first
            .checked_add(places)
            .filter(|_| first >= PICTURE_TOKENS)
            .ok_or_else(|| bad("not the number of a place"))?;
        let before = self.runs.range(..end).next_back();
        if before.is_some_and(|(at, v)| at + (v.len() / self.width) as u32 > first) {
            return Err(bad("in use"));
        }
        self.runs.insert(first, vectors);
        Ok(())
    }

    /// Drops the vectors kept from `first` on.
    pub fn release(&mut self, first: TokenId) {
        self.runs.remove(&first);
    }

    /// The vector of a place.
    pub fn row(&self, token: TokenId) -> Option<&[f32]> {
        let (first, vectors) = self.runs.range(..=token).next_back()?;
        let at = (token - first) as usize * self.width;
        vectors.get(at..at + self.width)
    }

    /// Whether `token` can be the input of a row: in the vocabulary, or a place whose vector
    /// is kept.
    pub fn knows(&self, token: TokenId, vocab: usize) -> bool {
        (token as usize) < vocab || self.row(token).is_some()
    }

    /// What the kernels get for `tokens`: tokens of the vocabulary as they are, and `2^31 +
    /// row` for a place in a picture, whose vector `put(row, vector)` stores.
    fn place(
        &self,
        tokens: &[TokenId],
        mut put: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let one = |(row, &token): (usize, &TokenId)| {
            if token < PICTURE_TOKENS {
                return Ok(token);
            }
            let vector = self.row(token).ok_or_else(|| {
                Error::Range("a row of a picture whose vectors are not here".into())
            })?;
            put(row, vector)?;
            Ok(PICTURE_TOKENS + row as u32)
        };
        tokens.iter().enumerate().map(one).collect()
    }

    /// Writes the vectors among the rows of a pass to `buffer`; the tokens for the kernels.
    ///
    /// # Errors
    /// If a place has no vector here, or the buffer has fewer rows than the pass.
    pub fn upload(&self, gpu: &mut Gpu, buffer: BufferId, tokens: &[TokenId]) -> Result<Vec<u32>> {
        let width = self.width as u64;
        self.place(tokens, |row, vector| {
            gpu.write_f32(buffer, row as u64 * width, vector)
        })
    }
}

/// A buffer for the vectors of a pass of up to `rows` rows, if the model takes pictures.
pub(crate) fn buffer(gpu: &mut Gpu, held: Option<&Held>, rows: u32) -> Result<Option<BufferId>> {
    held.map(|h| gpu.create_buffer(u64::from(rows) * h.width as u64 * 4))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_gets_the_vectors_of_its_own_rows() {
        let mut held = Held::new(2);
        let cat = PICTURE_TOKENS + 10;
        held.hold(cat, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        held.hold(cat + 2, vec![5.0, 6.0]).unwrap();
        // Numbers in use, a token of the vocabulary, half a vector.
        assert!(held.hold(cat - 1, vec![0.0; 4]).is_err());
        assert!(held.hold(cat + 1, vec![0.0; 2]).is_err());
        assert!(held.hold(7, vec![0.0; 2]).is_err());
        assert!(held.hold(cat + 9, vec![0.0; 3]).is_err());

        let mut written = Vec::new();
        let tokens = held.place(&[7, cat + 1, cat + 2, 9], |row, v| {
            written.push((row, v.to_vec()));
            Ok(())
        });
        assert_eq!(
            tokens.unwrap(),
            [7, PICTURE_TOKENS + 1, PICTURE_TOKENS + 2, 9]
        );
        assert_eq!(written, [(1, vec![3.0, 4.0]), (2, vec![5.0, 6.0])]);

        assert!(held.knows(99, 100) && !held.knows(100, 100) && held.knows(cat, 100));
        held.release(cat);
        assert!(!held.knows(cat, 100) && held.knows(cat + 2, 100));
        assert!(held.place(&[cat], |_, _| Ok(())).is_err());
    }
}
