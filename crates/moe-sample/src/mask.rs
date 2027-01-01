//! Drawing with a token mask.
//!
//! A [`TokenMask`] says which tokens may come next. The draw with a mask is the draw of
//! [`mod@crate::sample`] on logits in which every other token is negative infinity: a forbidden
//! token is banned before the temperature and before any filter, so `top_k`, `top_p` and `min_p`
//! work on the allowed tokens alone, and the noise of a token stays what it is without a mask.
//!
//! End tokens are no part of a mask. They are allowed exactly where the mask may end.
//!
//! [`OutputMask`] is what a request carries: the mask, and the stretches of the output that are
//! left free. [`MaskedOutput`] follows one output. It can run ahead over draft tokens and come
//! back ([`MaskedOutput::rollback`]); what is not kept leaves no trace.
//!
//! # Free stretches
//!
//! In a free stretch (reasoning before the answer, text before a tool call) nearly every token is
//! allowed. There the token is drawn as without a mask, and only if that token is forbidden it is
//! drawn again with the mask. A device that draws in its output head can thus go on doing so.
//! Both steps are pure functions of (logits, mask, parameters, seed, position), so the output
//! still does not depend on drafts, on the batch or on where a token was drawn.

use std::sync::{Arc, Mutex, PoisonError};

use moe_grammar::{MaskError, TokenMask};

use crate::params::{Error, Result, SamplerParams};
use crate::sample::{Choice, sample};

/// `logits` with negative infinity for every token whose bit in `allowed` is not set (bit
/// `t % 64` of word `t / 64`).
///
/// # Errors
///
/// `allowed` does not have one bit per logit, rounded up to whole words.
pub fn masked_logits(logits: &[f32], allowed: &[u64]) -> Result<Vec<f32>> {
    let words = logits.len().div_ceil(64);
    if allowed.len() != words {
        return Err(Error::LengthMismatch {
            expected: words,
            actual: allowed.len(),
        });
    }
    let mut out = logits.to_vec();
    for (chunk, &word) in out.chunks_mut(64).zip(allowed) {
        match word {
            u64::MAX => {}
            0 => chunk.fill(f32::NEG_INFINITY),
            _ => {
                for (bit, logit) in chunk.iter_mut().enumerate() {
                    if word >> bit & 1 == 0 {
                        *logit = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Draws one token among those whose bit in `allowed` is set: [`sample()`] on
/// [`masked_logits`].
///
/// # Errors
///
/// As [`sample()`]; [`Error::NoCandidates`] if no token is allowed.
pub fn sample_masked(
    logits: &[f32],
    allowed: &[u64],
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<Choice> {
    sample(&masked_logits(logits, allowed)?, params, seed, position)
}

/// The mask of a request, in the state before the first token of the output.
///
/// Clones share the mask; it is never advanced itself, only the copies of
/// [`OutputMask::follow`] are. Two are equal if they are clones of each other.
#[derive(Clone)]
pub struct OutputMask {
    mask: Arc<Mutex<Box<dyn TokenMask>>>,
    free: bool,
    enter: Arc<[u32]>,
    leave: Arc<[u32]>,
}

impl std::fmt::Debug for OutputMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputMask")
            .field("free", &self.free)
            .field("enter", &self.enter)
            .field("leave", &self.leave)
            .finish_non_exhaustive()
    }
}

impl PartialEq for OutputMask {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mask, &other.mask)
            && (self.free, &self.enter, &self.leave) == (other.free, &other.enter, &other.leave)
    }
}

impl OutputMask {
    /// A mask that holds from the first token on.
    #[must_use]
    pub fn new(mask: Box<dyn TokenMask>) -> Self {
        OutputMask {
            mask: Arc::new(Mutex::new(mask)),
            free: false,
            enter: Arc::default(),
            leave: Arc::default(),
        }
    }

    /// Declares free stretches: the output begins in one if `at_start`, a token of `enter`
    /// begins one, a token of `leave` ends it. The mask sees these tokens like all others and
    /// still has the last word on each; a stretch only says how its tokens are drawn (see the
    /// [module documentation](self)).
    #[must_use]
    pub fn with_free(mut self, at_start: bool, enter: &[u32], leave: &[u32]) -> Self {
        self.free = at_start;
        self.enter = enter.into();
        self.leave = leave.into();
        self
    }

    /// Follows one output of a model with `vocab` tokens that ends with one of `end`.
    #[must_use]
    pub fn follow(&self, vocab: usize, end: &[u32]) -> MaskedOutput {
        let mask = self
            .mask
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone_box();
        MaskedOutput {
            mask,
            free: self.free,
            enter: Arc::clone(&self.enter),
            leave: Arc::clone(&self.leave),
            end: end.into(),
            allowed: vec![0; vocab.div_ceil(64)],
            filled: false,
            ahead: Vec::new(),
        }
    }
}

/// The mask of one running output.
pub struct MaskedOutput {
    mask: Box<dyn TokenMask>,
    free: bool,
    enter: Arc<[u32]>,
    leave: Arc<[u32]>,
    end: Arc<[u32]>,
    allowed: Vec<u64>,
    /// `allowed` belongs to the current state.
    filled: bool,
    /// For every accepted token that is not kept yet: whether the stretch before it was free.
    ahead: Vec<bool>,
}

impl std::fmt::Debug for MaskedOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskedOutput")
            .field("free", &self.free)
            .field("ahead", &self.ahead.len())
            .finish_non_exhaustive()
    }
}

impl MaskedOutput {
    /// Whether the next token is drawn as without a mask at first.
    #[must_use]
    pub fn is_free(&self) -> bool {
        self.free
    }

    /// Whether the stretch behind `token` is free, if the one before it is as `free` says.
    #[must_use]
    pub fn free_after(&self, free: bool, token: u32) -> bool {
        if free {
            !self.leave.contains(&token)
        } else {
            self.enter.contains(&token)
        }
    }

    /// Whether `token` ends the output.
    #[must_use]
    pub fn is_end(&self, token: u32) -> bool {
        self.end.contains(&token)
    }

    /// One bit per token that may come next, end tokens included.
    pub fn allowed(&mut self) -> &[u64] {
        if !self.filled {
            self.mask.fill(&mut self.allowed);
            let may_end = self.mask.may_end();
            for &token in self.end.iter() {
                if let Some(word) = self.allowed.get_mut(token as usize / 64) {
                    let bit = 1 << (token % 64);
                    *word = if may_end { *word | bit } else { *word & !bit };
                }
            }
            self.filled = true;
        }
        &self.allowed
    }

    /// Whether `token` may come next.
    pub fn allows(&mut self, token: u32) -> bool {
        let word = self.allowed().get(token as usize / 64);
        word.is_some_and(|w| w >> (token % 64) & 1 == 1)
    }

    /// [`masked_logits`] with the tokens that may come next.
    ///
    /// # Errors
    ///
    /// `logits` has not the length of the vocabulary.
    pub fn mask(&mut self, logits: &[f32]) -> Result<Vec<f32>> {
        masked_logits(logits, self.allowed())
    }

    /// Draws the next token from its full logits. Changes nothing: see
    /// [`MaskedOutput::accept`].
    ///
    /// # Errors
    ///
    /// As [`sample_masked`].
    pub fn draw(
        &mut self,
        logits: &[f32],
        params: &SamplerParams,
        seed: u64,
        position: u64,
    ) -> Result<Choice> {
        if self.free {
            let choice = sample(logits, params, seed, position)?;
            if self.allows(choice.token) {
                return Ok(choice);
            }
        }
        sample(&self.mask(logits)?, params, seed, position)
    }

    /// Goes on by one token, for now: [`MaskedOutput::keep`] makes it final,
    /// [`MaskedOutput::rollback`] takes it back. Nothing comes behind an end token, so it is
    /// not to be given here.
    ///
    /// # Errors
    ///
    /// The mask does not allow the token; nothing has changed.
    pub fn accept(&mut self, token: u32) -> std::result::Result<(), MaskError> {
        self.mask.accept(token)?;
        self.ahead.push(self.free);
        self.free = self.free_after(self.free, token);
        self.filled = false;
        Ok(())
    }

    /// Number of accepted tokens that are not kept.
    #[must_use]
    pub fn ahead(&self) -> usize {
        self.ahead.len()
    }

    /// Makes the accepted tokens final.
    pub fn keep(&mut self) {
        self.ahead.clear();
    }

    /// Takes back accepted tokens until `ahead` of those that are not kept are left; none if
    /// there are no more than that.
    ///
    /// # Errors
    ///
    /// The mask cannot go back; nothing has changed.
    pub fn rollback(&mut self, ahead: usize) -> std::result::Result<(), MaskError> {
        if let Some(&free) = self.ahead.get(ahead) {
            self.mask.rollback(self.ahead.len() - ahead)?;
            self.ahead.truncate(ahead);
            self.free = free;
            self.filled = false;
        }
        Ok(())
    }
}
