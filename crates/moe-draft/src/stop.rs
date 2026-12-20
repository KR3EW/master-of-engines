//! Stop conditions, applied token by token to the committed output.
//!
//! The driver feeds every accepted token through [`StopState::push`] in
//! order, exactly as generation without drafts would. Tokens accepted in the
//! same pass after a stop are dropped, so drafts cannot move a stop.

use crate::model::Token;

/// Why a conversation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// An end token was generated (the token is part of the output).
    Eos(Token),
    /// The stop sequence with this index was completed by the last token.
    StopSequence(usize),
    /// The custom hook asked to stop.
    Hook,
    /// The limit on new tokens was reached.
    Length,
}

/// A user-supplied stop condition with its own state, e.g. stop strings
/// matched on bytes across token boundaries (see [`ByteStop`]).
pub trait StopHook {
    /// Called once per committed output token, in order. Returns `true` to
    /// stop after this token.
    fn push(&mut self, token: Token) -> bool;
}

/// Stop conditions of one conversation.
#[derive(Default)]
pub struct StopRules {
    /// Tokens that end the conversation.
    pub eos: Vec<Token>,
    /// Maximum number of generated tokens.
    pub max_new_tokens: u64,
    /// Token sequences that end the conversation once they appear in the
    /// output (they may span any number of passes).
    pub stop_sequences: Vec<Vec<Token>>,
    /// Optional custom condition.
    pub hook: Option<Box<dyn StopHook>>,
}

impl StopRules {
    /// Rules with only a length limit.
    pub fn max_new_tokens(max_new_tokens: u64) -> Self {
        Self {
            max_new_tokens,
            ..Self::default()
        }
    }
}

impl std::fmt::Debug for StopRules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StopRules")
            .field("eos", &self.eos)
            .field("max_new_tokens", &self.max_new_tokens)
            .field("stop_sequences", &self.stop_sequences)
            .field("hook", &self.hook.is_some())
            .finish()
    }
}

/// Running state of [`StopRules`].
#[derive(Debug)]
pub struct StopState {
    rules: StopRules,
    generated: u64,
    tail: Vec<Token>,
    tail_cap: usize,
}

impl StopState {
    /// Starts with no generated tokens.
    pub fn new(rules: StopRules) -> Self {
        let tail_cap = rules.stop_sequences.iter().map(Vec::len).max().unwrap_or(0);
        Self {
            rules,
            generated: 0,
            tail: Vec::new(),
            tail_cap,
        }
    }

    /// Number of tokens that may still be generated.
    pub fn remaining(&self) -> u64 {
        self.rules.max_new_tokens.saturating_sub(self.generated)
    }

    /// Number of tokens generated so far.
    pub fn generated(&self) -> u64 {
        self.generated
    }

    /// Feeds the next output token; returns the reason if generation stops
    /// with it. Order of precedence: end token, stop sequence, hook, length.
    pub fn push(&mut self, token: Token) -> Option<FinishReason> {
        self.generated += 1;
        let hook = self.rules.hook.as_mut().is_some_and(|h| h.push(token));
        if self.tail_cap > 0 {
            if self.tail.len() == self.tail_cap {
                self.tail.remove(0);
            }
            self.tail.push(token);
        }
        if self.rules.eos.contains(&token) {
            return Some(FinishReason::Eos(token));
        }
        for (i, seq) in self.rules.stop_sequences.iter().enumerate() {
            if !seq.is_empty() && self.tail.ends_with(seq) {
                return Some(FinishReason::StopSequence(i));
            }
        }
        if hook {
            return Some(FinishReason::Hook);
        }
        if self.generated >= self.rules.max_new_tokens {
            return Some(FinishReason::Length);
        }
        None
    }
}

/// Stop strings matched on the bytes of the output, across token boundaries.
///
/// `token_bytes` maps a token to its bytes (the tokenizer's job; this crate
/// has no tokenizer).
pub struct ByteStop<F> {
    stops: Vec<Vec<u8>>,
    token_bytes: F,
    tail: Vec<u8>,
    keep: usize,
}

impl<F: FnMut(Token, &mut Vec<u8>)> ByteStop<F> {
    /// `token_bytes` appends the bytes of a token to the given buffer.
    pub fn new(stops: Vec<Vec<u8>>, token_bytes: F) -> Self {
        let stops: Vec<Vec<u8>> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let keep = stops.iter().map(Vec::len).max().unwrap_or(1) - 1;
        Self {
            stops,
            token_bytes,
            tail: Vec::new(),
            keep,
        }
    }
}

impl<F: FnMut(Token, &mut Vec<u8>)> StopHook for ByteStop<F> {
    fn push(&mut self, token: Token) -> bool {
        (self.token_bytes)(token, &mut self.tail);
        let hit = self
            .stops
            .iter()
            .any(|s| self.tail.windows(s.len()).any(|w| w == s.as_slice()));
        if self.tail.len() > self.keep {
            let cut = self.tail.len() - self.keep;
            self.tail.drain(..cut);
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_and_length() {
        let mut s = StopState::new(StopRules {
            eos: vec![9],
            max_new_tokens: 4,
            stop_sequences: vec![vec![1, 2], vec![]],
            hook: None,
        });
        assert_eq!(s.remaining(), 4);
        assert_eq!(s.push(1), None);
        assert_eq!(s.push(3), None);
        assert_eq!(s.push(1), None);
        assert_eq!(s.push(2), Some(FinishReason::StopSequence(0)));
        let mut s = StopState::new(StopRules::max_new_tokens(2));
        assert_eq!(s.push(5), None);
        assert_eq!(s.push(5), Some(FinishReason::Length));
        let mut s = StopState::new(StopRules {
            eos: vec![9],
            max_new_tokens: 1,
            ..Default::default()
        });
        assert_eq!(s.push(9), Some(FinishReason::Eos(9)));
    }

    #[test]
    fn byte_stop_spans_tokens() {
        let bytes = |t: Token, out: &mut Vec<u8>| {
            out.extend_from_slice(&[b"ab", b"c\n", b"\nX"][t as usize][..])
        };
        let mut h = ByteStop::new(vec![b"\n\n".to_vec()], bytes);
        assert!(!h.push(0));
        assert!(!h.push(1));
        assert!(h.push(2));
    }
}
