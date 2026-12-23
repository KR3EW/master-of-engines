//! Pictures in a prompt.
//!
//! A picture enters the model as a run of input vectors in place of embedding rows. In a token
//! list these places could all hold the model's image token, but then two prompts with
//! different pictures of one size would be equal, and a conversation could be continued from
//! the state of somebody else's picture. So every place gets a number of its own at or above
//! [`PICTURE_TOKENS`], and pictures get the same numbers only if the SHA-256 digests of their
//! preprocessed pixels are equal. Every comparison of token lists (the next turn, a common
//! beginning, a conversation parked in host memory) then compares the pictures as well.
//!
//! The numbers hold for one running process. A token list written to disk needs the digests
//! next to it.

use std::collections::HashMap;
use std::ops::Range;

use crate::row::TokenId;

/// The first number that is a place in a picture and not a token of the vocabulary.
pub const PICTURE_TOKENS: TokenId = 1 << 31;

/// SHA-256 of the preprocessed pixels of a picture and its size.
pub type PictureDigest = [u8; 32];

/// Hands out the numbers of pictures.
#[derive(Clone, Debug)]
pub struct PictureIds {
    next: TokenId,
    known: HashMap<PictureDigest, Range<TokenId>>,
}

impl Default for PictureIds {
    fn default() -> Self {
        PictureIds {
            next: PICTURE_TOKENS,
            known: HashMap::new(),
        }
    }
}

impl PictureIds {
    /// The numbers of the picture with this digest, one per image token: the ones it had
    /// before, or new ones. `None` if there are no numbers left, which takes 700,000 different
    /// pictures of the largest size.
    pub fn of(&mut self, digest: PictureDigest, tokens: u32) -> Option<Range<TokenId>> {
        if let Some(range) = self.known.get(&digest) {
            // The digest covers the size.
            return (range.len() == tokens as usize).then(|| range.clone());
        }
        let end = self.next.checked_add(tokens)?;
        let range = self.next..end;
        self.next = end;
        self.known.insert(digest, range.clone());
        Some(range)
    }

    /// Forgets a picture. Its numbers are never given to another one, so token lists that
    /// still hold them stay unequal to all others; the same picture gets new numbers.
    pub fn forget(&mut self, digest: &PictureDigest) {
        self.known.remove(digest);
    }

    /// Pictures with numbers.
    pub fn len(&self) -> usize {
        self.known.len()
    }

    /// Whether no picture has numbers.
    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }
}

/// How an image encoder cuts pictures into tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureShape {
    /// Side of a patch in pixels.
    pub patch: u32,
    /// Patches along each side of a token.
    pub merge: u32,
    /// Longest side of a picture in pixels.
    pub max_side: u32,
}

/// A preprocessed picture of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// The number of its first place ([`PictureIds`]).
    pub first: TokenId,
    /// Its places: tokens of the prompt that stand for it.
    pub places: u32,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Normalised values `[channel, row, column]`.
    pub pixels: std::sync::Arc<Vec<f32>>,
}

impl Picture {
    /// The numbers of its places.
    pub fn numbers(&self) -> Range<TokenId> {
        self.first..self.first.saturating_add(self.places)
    }
}

/// What a backend with an image encoder offers besides [`crate::Backend`]
/// ([`crate::Backend::pictures`]).
pub trait Pictures<E> {
    /// How the encoder cuts pictures.
    fn shape(&self) -> PictureShape;

    /// Begins a picture; one that is not finished is given up. `pixels` are the preprocessed
    /// values `[channel, row, column]`.
    ///
    /// # Errors
    /// If the encoder does not take the size, or has no room for it.
    fn begin_picture(&mut self, pixels: &[f32], width: usize, height: usize) -> Result<(), E>;

    /// Computes a part of the picture begun last, short enough that passes of the text model
    /// can run in between. The input vectors once it is finished: one of the model's width per
    /// image token, row by row.
    ///
    /// # Errors
    /// If no picture was begun or the computation fails; the picture is given up then.
    fn picture_step(&mut self) -> Result<Option<Vec<f32>>, E>;

    /// Computes a whole picture.
    ///
    /// # Errors
    /// As [`Pictures::begin_picture`] and [`Pictures::picture_step`].
    fn encode_picture(
        &mut self,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, E> {
        self.begin_picture(pixels, width, height)?;
        loop {
            if let Some(vectors) = self.picture_step()? {
                return Ok(vectors);
            }
        }
    }

    /// Keeps input vectors for the numbers from `first` on ([`PictureIds`]). Until they are
    /// released, a row whose token is one of these numbers reads its vector in place of an
    /// embedding, in the text model and in the MTP block.
    ///
    /// # Errors
    /// If `first` lies below [`PICTURE_TOKENS`], the numbers overlap with others that are kept,
    /// or the vectors have another width.
    fn hold_picture(&mut self, first: TokenId, vectors: Vec<f32>) -> Result<(), E>;

    /// Drops the vectors kept from `first` on. Conversations that read them are not affected.
    fn release_picture(&mut self, first: TokenId);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StateImage;

    /// Two prompts with the same text and pictures of the same size but different content must
    /// not count as a common beginning beyond the text before the picture.
    #[test]
    fn a_prompt_with_another_picture_is_another_prompt() {
        let mut ids = PictureIds::default();
        let mut prompt = |digest| -> Vec<TokenId> {
            let picture = ids.of(digest, 6).unwrap();
            [1, 3]
                .into_iter()
                .chain(picture)
                .chain([13, 9000])
                .collect()
        };
        let (cat, dog) = (prompt([1; 32]), prompt([2; 32]));
        let held = StateImage {
            tokens: cat.clone(),
            ..StateImage::default()
        };
        assert_eq!(held.common(&dog), 2);
        assert_eq!(held.common(&prompt([1; 32])), cat.len());
        assert!(cat[2..8].iter().all(|&t| t >= PICTURE_TOKENS));
    }

    #[test]
    fn numbers_are_never_given_twice() {
        let mut ids = PictureIds::default();
        let first = ids.of([1; 32], 10).unwrap();
        ids.forget(&[1; 32]);
        assert!(ids.is_empty());
        let again = ids.of([1; 32], 10).unwrap();
        assert_eq!(again.start, first.end);
        assert_eq!(ids.of([1; 32], 11), None);
        ids.next = TokenId::MAX - 5;
        assert_eq!(ids.of([3; 32], 6), None);
        assert_eq!(ids.of([3; 32], 5).unwrap().len(), 5);
        assert_eq!(ids.len(), 2);
    }
}
