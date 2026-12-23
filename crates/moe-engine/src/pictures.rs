//! Which pictures are computed, which is next, and which leave.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use moe_core::{Backend, PICTURE_TOKENS, Picture, TokenId};

/// Whether a place in a picture is among `tokens`. The numbers of places mean something in this
/// process only, so such a conversation must never be written to disk: the next process would
/// give the same numbers to other pictures.
pub(crate) fn any(tokens: &[TokenId]) -> bool {
    tokens.iter().any(|&t| t >= PICTURE_TOKENS)
}

/// The vectors of pictures the backend keeps ([`moe_core::Pictures::hold_picture`]).
#[derive(Debug, Default)]
pub(crate) struct PictureShelf {
    /// Bytes and last use by the number of the first place.
    held: HashMap<TokenId, (u64, u64)>,
    clock: u64,
    /// The picture the encoder is at.
    running: Option<TokenId>,
    pub(crate) encoded: u64,
    pub(crate) seconds: f64,
}

impl PictureShelf {
    /// Pictures kept.
    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// The pictures with a place among `tokens`, in the order of the prompt.
    pub(crate) fn due(tokens: &[TokenId], pictures: &[Picture]) -> VecDeque<usize> {
        let reads = |p: &Picture| tokens.iter().any(|t| p.numbers().contains(t));
        let due = pictures.iter().enumerate().filter(|(_, p)| reads(p));
        due.map(|(i, _)| i).collect()
    }

    /// Works on the first picture of `due` that is not here, for one step of the encoder.
    /// `false`: all are here. Pictures `in_use` stay when room is made for a new one.
    pub(crate) fn step<B: Backend>(
        &mut self,
        backend: &mut B,
        pictures: &[Picture],
        due: &mut VecDeque<usize>,
        max_bytes: u64,
        in_use: impl Fn(TokenId) -> bool,
    ) -> Result<bool, String> {
        while let Some(picture) = due.front().map(|&i| &pictures[i]) {
            self.clock += 1;
            if let Some((_, used)) = self.held.get_mut(&picture.first) {
                *used = self.clock;
                due.pop_front();
                continue;
            }
            let started = Instant::now();
            let encoder = backend
                .pictures()
                .ok_or_else(|| "the backend takes no pictures".to_owned())?;
            if self.running != Some(picture.first) {
                self.running = None;
                encoder
                    .begin_picture(&picture.pixels, picture.width, picture.height)
                    .map_err(|e| e.to_string())?;
                self.running = Some(picture.first);
            }
            let step = encoder.picture_step().map_err(|e| {
                self.running = None;
                e.to_string()
            })?;
            if let Some(vectors) = step {
                self.running = None;
                let bytes = vectors.len() as u64 * 4;
                loop {
                    let total: u64 = self.held.values().map(|(b, _)| b).sum();
                    let idle = self.held.iter().filter(|(first, _)| !in_use(**first));
                    let oldest = idle.min_by_key(|(_, (_, used))| *used).map(|(f, _)| *f);
                    match oldest {
                        Some(first) if total + bytes > max_bytes => {
                            encoder.release_picture(first);
                            self.held.remove(&first);
                        }
                        _ => break,
                    }
                }
                encoder
                    .hold_picture(picture.first, vectors)
                    .map_err(|e| e.to_string())?;
                self.held.insert(picture.first, (bytes, self.clock));
                self.encoded += 1;
            }
            self.seconds += started.elapsed().as_secs_f64();
            return Ok(true);
        }
        Ok(false)
    }
}
