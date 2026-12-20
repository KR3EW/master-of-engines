//! Draft source "lookup": continue the longest earlier occurrence of the
//! current end of the conversation.
//!
//! The index is a hash over n-grams of `min_match` tokens with
//! verification: a bucket table holds the last position at which an n-gram
//! with that hash ended, and a chain array links each position to the
//! previous one in the same bucket. Appending a token is O(`min_match`); a
//! query follows the chain of the last n-gram (most recent first), verifies
//! every hit by comparing tokens backwards and keeps the longest match.
//! Compared with a suffix automaton over 32-bit tokens it is several times
//! faster to build, needs 8 bytes per token besides the tokens, and prefers
//! recent occurrences (see `examples/lookup_bench.rs` for the measurement).

use std::collections::HashMap;

use crate::model::{ConversationId, DraftSource, Proposal, Token};

const NONE: u32 = u32::MAX;

/// Settings of the lookup source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookupConfig {
    /// Shortest match that leads to a proposal (at least 1).
    pub min_match: usize,
    /// Matches are not measured beyond this length.
    pub max_match: usize,
    /// Verified earlier occurrences examined per query.
    pub max_candidates: usize,
    /// Longest proposal, whatever the driver asks for.
    pub max_len: usize,
    /// The proposal ends where the estimated probability that it is still
    /// right falls below this value.
    pub min_reach: f32,
    /// Estimated acceptance of every token after the first.
    pub continue_p: f32,
}

impl Default for LookupConfig {
    fn default() -> Self {
        Self {
            min_match: 3,
            max_match: 32,
            max_candidates: 8,
            max_len: 32,
            min_reach: 0.05,
            continue_p: 0.9,
        }
    }
}

/// An earlier occurrence of the current end of the token sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    /// Index of the last matched token of the earlier occurrence; the
    /// continuation starts at `end + 1`.
    pub end: usize,
    /// Number of matching tokens (capped at `max_match`).
    pub len: usize,
}

/// Incremental n-gram index over one token sequence.
#[derive(Debug, Clone)]
pub struct LookupIndex {
    min_match: usize,
    tokens: Vec<Token>,
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl LookupIndex {
    /// An empty index for matches of at least `min_match` tokens.
    pub fn new(min_match: usize) -> Self {
        Self {
            min_match: min_match.max(1),
            tokens: Vec::new(),
            head: vec![NONE; 1024],
            prev: Vec::new(),
        }
    }

    /// The indexed tokens.
    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    /// Bytes held by the index, tokens included.
    pub fn memory_bytes(&self) -> usize {
        4 * (self.tokens.capacity() + self.head.capacity() + self.prev.capacity())
    }

    fn bucket_of(&self, gram: &[Token]) -> usize {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &t in gram {
            h = (h ^ u64::from(t)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            h ^= h >> 32;
        }
        (h as usize) & (self.head.len() - 1)
    }

    fn bucket(&self, end: usize) -> usize {
        self.bucket_of(&self.tokens[end + 1 - self.min_match..=end])
    }

    /// Occurrences in the index of the end of `suffix`, a sequence that
    /// need not be indexed itself: up to `max_candidates` verified matches of
    /// at least `min_match` tokens, most recent first, appended to `out`.
    pub fn matches_of(
        &self,
        suffix: &[Token],
        max_match: usize,
        max_candidates: usize,
        out: &mut Vec<Match>,
    ) {
        if suffix.len() < self.min_match {
            return;
        }
        let last = suffix.len() - 1;
        let mut verified = 0;
        let mut steps = 0;
        let mut at = self.head[self.bucket_of(&suffix[suffix.len() - self.min_match..])];
        while at != NONE && verified < max_candidates && steps < 4 * max_candidates.max(1) {
            let end = at as usize;
            at = self.prev[end];
            steps += 1;
            let limit = max_match.min(end + 1).min(suffix.len());
            let mut len = 0;
            while len < limit && self.tokens[end - len] == suffix[last - len] {
                len += 1;
            }
            if len >= self.min_match {
                verified += 1;
                out.push(Match { end, len });
            }
        }
    }

    fn insert(&mut self, end: usize) {
        if end + 1 < self.min_match {
            return;
        }
        let b = self.bucket(end);
        self.prev[end] = self.head[b];
        self.head[b] = end as u32;
    }

    /// Appends a token. Sequences longer than `u32::MAX - 1` tokens are not
    /// indexed further.
    pub fn push(&mut self, token: Token) {
        let i = self.tokens.len();
        if i >= NONE as usize {
            return;
        }
        self.tokens.push(token);
        self.prev.push(NONE);
        if self.tokens.len() > self.head.len() {
            let size = self.head.len() * 2;
            self.head.clear();
            self.head.resize(size, NONE);
            for end in 0..self.tokens.len() {
                self.insert(end);
            }
        } else {
            self.insert(i);
        }
    }

    /// Appends several tokens.
    pub fn extend(&mut self, tokens: &[Token]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// The longest earlier occurrence of the end of the sequence, measured
    /// up to `max_match` tokens, among the `max_candidates` most recent
    /// occurrences of the last `min_match` tokens. The most recent wins
    /// among equally long ones.
    pub fn longest_match(&self, max_match: usize, max_candidates: usize) -> Option<Match> {
        let n = self.tokens.len();
        if n <= self.min_match {
            return None;
        }
        let last = n - 1;
        let mut best: Option<Match> = None;
        let mut verified = 0;
        let mut steps = 0;
        let mut at = self.head[self.bucket(last)];
        while at != NONE && verified < max_candidates && steps < 4 * max_candidates.max(1) {
            let end = at as usize;
            at = self.prev[end];
            if end == last {
                continue;
            }
            steps += 1;
            let limit = max_match.min(end + 1);
            let mut len = 0;
            while len < limit && self.tokens[end - len] == self.tokens[last - len] {
                len += 1;
            }
            if len < self.min_match {
                continue; // hash collision
            }
            verified += 1;
            if best.is_none_or(|b| len > b.len) {
                best = Some(Match { end, len });
                if len >= max_match {
                    break;
                }
            }
        }
        best
    }

    /// Writes the continuation of `m` to `out`, at most `max_len` tokens. If
    /// the earlier occurrence runs into the end of the sequence, the copy
    /// continues into itself (a repeating pattern keeps repeating).
    pub fn continuation(&self, m: Match, max_len: usize, out: &mut Vec<Token>) {
        let n = self.tokens.len();
        let period = n - 1 - m.end;
        let first = out.len();
        for k in 0..max_len {
            let token = match self.tokens.get(m.end + 1 + k) {
                Some(&t) => t,
                None => out[first + k - period],
            };
            out.push(token);
        }
    }
}

/// The lookup draft source: one index per conversation over prompt and
/// output.
#[derive(Debug, Default)]
pub struct LookupSource {
    cfg: LookupConfig,
    indexes: HashMap<ConversationId, LookupIndex>,
    buffer: Vec<Token>,
}

impl LookupSource {
    /// A source with the given settings.
    pub fn new(cfg: LookupConfig) -> Self {
        Self {
            cfg,
            indexes: HashMap::new(),
            buffer: Vec::new(),
        }
    }

    /// Estimated acceptance of the first proposed token after a match of
    /// `len` tokens: 0.6 for 3, 0.8 for 8, 0.94 for 32. The gate corrects
    /// the level from experience; what matters here is the order.
    pub fn first_p(len: usize) -> f32 {
        len as f32 / (len as f32 + 2.0)
    }
}

impl DraftSource for LookupSource {
    fn name(&self) -> &str {
        "lookup"
    }

    fn observe(&mut self, conversation: ConversationId, tokens: &[Token]) {
        let min_match = self.cfg.min_match;
        self.indexes
            .entry(conversation)
            .or_insert_with(|| LookupIndex::new(min_match))
            .extend(tokens);
    }

    fn propose(
        &mut self,
        conversation: ConversationId,
        _history: &[Token],
        max_len: usize,
        out: &mut Proposal,
    ) {
        let Some(index) = self.indexes.get(&conversation) else {
            return;
        };
        let Some(m) = index.longest_match(self.cfg.max_match, self.cfg.max_candidates) else {
            return;
        };
        let first = Self::first_p(m.len);
        let rest = self.cfg.continue_p.max(first);
        // Length by confidence: stop where the chain is unlikely to hold.
        let mut len = 0;
        let mut reach = 1.0f32;
        while len < max_len.min(self.cfg.max_len) {
            reach *= if len == 0 { first } else { rest };
            if reach < self.cfg.min_reach {
                break;
            }
            len += 1;
        }
        self.buffer.clear();
        index.continuation(m, len, &mut self.buffer);
        for (k, &t) in self.buffer.iter().enumerate() {
            out.push_chain(t, if k == 0 { first } else { rest });
        }
    }

    fn forget(&mut self, conversation: ConversationId) {
        self.indexes.remove(&conversation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toy::TestRng;

    /// Longest earlier occurrence by brute force.
    fn brute(tokens: &[Token], min: usize, max: usize) -> Option<Match> {
        let last = tokens.len().checked_sub(1)?;
        let mut best: Option<Match> = None;
        for end in (0..last).rev() {
            let mut len = 0;
            while len < max.min(end + 1) && tokens[end - len] == tokens[last - len] {
                len += 1;
            }
            if len >= min && best.is_none_or(|b| len > b.len) {
                best = Some(Match { end, len });
            }
        }
        best
    }

    #[test]
    fn matches_brute_force_on_random_sequences() {
        let mut rng = TestRng(7);
        for case in 0..300 {
            let vocab = 2 + rng.below(6);
            let min = 1 + rng.below(4) as usize;
            let max = min + rng.below(12) as usize;
            let mut index = LookupIndex::new(min);
            for _ in 0..rng.below(1500) {
                index.push(rng.below(vocab) as Token);
                // With unlimited candidates the index must find the optimum.
                let got = index.longest_match(max, usize::MAX / 8);
                assert_eq!(got, brute(index.tokens(), min, max), "case {case}");
            }
        }
    }

    #[test]
    fn continuation_copies_and_wraps() {
        let mut index = LookupIndex::new(2);
        index.extend(&[1, 2, 3, 4, 5, 9, 1, 2, 3]);
        let m = index.longest_match(32, 8).unwrap();
        assert_eq!(m, Match { end: 2, len: 3 });
        let mut out = Vec::new();
        index.continuation(m, 3, &mut out);
        assert_eq!(out, vec![4, 5, 9]);
        // Period 2: the copy runs into itself.
        let mut index = LookupIndex::new(2);
        index.extend(&[7, 8, 7, 8]);
        let m = index.longest_match(32, 8).unwrap();
        assert_eq!(m, Match { end: 1, len: 2 });
        let mut out = Vec::new();
        index.continuation(m, 5, &mut out);
        assert_eq!(out, vec![7, 8, 7, 8, 7]);
    }

    #[test]
    fn source_respects_min_match_and_limits() {
        let mut src = LookupSource::new(LookupConfig {
            min_match: 3,
            ..LookupConfig::default()
        });
        src.observe(1, &[1, 2, 3, 4, 5, 6, 7, 8, 2, 3]);
        let mut p = Proposal::default();
        src.propose(1, &[], 8, &mut p);
        assert!(p.nodes.is_empty(), "two tokens are not enough");
        src.observe(1, &[4]);
        src.propose(1, &[], 3, &mut p);
        let tokens: Vec<Token> = p.nodes.iter().map(|n| n.token).collect();
        assert_eq!(tokens, vec![5, 6, 7]);
        assert!(p.nodes[0].p_accept < p.nodes[1].p_accept);
        p.clear();
        src.propose(2, &[], 3, &mut p);
        assert!(p.nodes.is_empty(), "unknown conversation");
        src.forget(1);
        src.propose(1, &[], 3, &mut p);
        assert!(p.nodes.is_empty());
    }
}
