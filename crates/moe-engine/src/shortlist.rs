//! The short list of a cheap draft head: frequent tokens plus the tokens of the conversation.
//!
//! A draft head that computes the logits of a few tens of thousands of tokens instead of the
//! whole vocabulary costs a fraction of a full head, and a draft that falls outside the list only
//! costs speed (every draft is verified). Which tokens to list: the most frequent ones of the
//! traffic (a fixed list, given at start) and those that occurred in the conversation (its
//! prompt and its output, the most recent first). This covers names, technical terms and the
//! words of any language the conversation is in, without a per-language switch.
//!
//! [`DraftShortlist`] keeps both parts and counts how often the next generated token was on the
//! list before it appeared (the coverage, the number that decides whether a list is good). The
//! engine hands the list of a conversation to its backend with
//! [`moe_core::Backend::set_draft_shortlist`] whenever it changed.

use std::collections::{HashMap, VecDeque};

/// Default number of frequent tokens kept.
pub const DEFAULT_FREQUENT: usize = 32_768;

/// Default number of distinct tokens kept per conversation (prompt and output, the most
/// recent ones). With [`crate::DEFAULT_BUILTIN_TOKENS`] frequent tokens a list holds at most
/// 4,096 tokens.
pub const DEFAULT_CONTEXT: usize = 2_048;

#[derive(Clone, Debug, Default)]
struct ConvList {
    /// Every observation (token, logical time), oldest first; may hold stale entries.
    order: VecDeque<(u32, u64)>,
    /// Listed tokens (not in the frequent list) with the time they were last seen.
    seen: HashMap<u32, u64>,
    /// Logical time of the last observation.
    clock: u64,
    /// Changed since [`DraftShortlist::take_changed`] was last asked.
    changed: bool,
}

/// Frequent tokens plus the most recent distinct tokens of every conversation.
#[derive(Clone, Debug)]
pub struct DraftShortlist {
    /// Frequent tokens, sorted ascending.
    frequent: Vec<u32>,
    context: usize,
    conversations: HashMap<u64, ConvList>,
    hits: u64,
    misses: u64,
}

impl DraftShortlist {
    /// A list from `frequent` (most frequent first; only the first `frequent_capacity` distinct
    /// ones are kept) and room for `context` distinct tokens per conversation.
    pub fn new(frequent: &[u32], frequent_capacity: usize, context: usize) -> Self {
        let mut kept: Vec<u32> = Vec::with_capacity(frequent.len().min(frequent_capacity));
        let mut unique = std::collections::HashSet::new();
        for &token in frequent {
            if kept.len() >= frequent_capacity {
                break;
            }
            if unique.insert(token) {
                kept.push(token);
            }
        }
        kept.sort_unstable();
        DraftShortlist {
            frequent: kept,
            context,
            conversations: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn is_frequent(&self, token: u32) -> bool {
        self.frequent.binary_search(&token).is_ok()
    }

    /// `true` if `token` is on the list of `conversation`.
    pub fn contains(&self, conversation: u64, token: u32) -> bool {
        self.is_frequent(token)
            || self
                .conversations
                .get(&conversation)
                .is_some_and(|c| c.seen.contains_key(&token))
    }

    /// Adds tokens the conversation read or generated (a prompt, or committed output).
    pub fn observe(&mut self, conversation: u64, tokens: &[u32]) {
        if self.context == 0 {
            return;
        }
        let context = self.context;
        let frequent = &self.frequent;
        let list = self.conversations.entry(conversation).or_default();
        for &token in tokens {
            if frequent.binary_search(&token).is_ok() {
                continue;
            }
            list.clock += 1;
            if list.seen.insert(token, list.clock).is_none() {
                list.changed = true;
            }
            list.order.push_back((token, list.clock));
            // The least recently seen token leaves; entries whose token was seen again later
            // are stale and skipped.
            while list.seen.len() > context {
                let Some((oldest, stamp)) = list.order.pop_front() else {
                    break;
                };
                if list.seen.get(&oldest) == Some(&stamp) {
                    list.seen.remove(&oldest);
                }
            }
            if list.order.len() > 4 * context {
                let mut live: Vec<(u32, u64)> = list.seen.iter().map(|(&t, &s)| (t, s)).collect();
                live.sort_unstable_by_key(|&(_, stamp)| stamp);
                list.order = live.into();
            }
        }
    }

    /// Counts whether a generated token was on the list before it was observed, then observes
    /// it. Returns whether it was.
    pub fn record(&mut self, conversation: u64, token: u32) -> bool {
        let hit = self.contains(conversation, token);
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        self.observe(conversation, &[token]);
        hit
    }

    /// The whole list of `conversation`, sorted ascending.
    pub fn tokens(&self, conversation: u64) -> Vec<u32> {
        let mut tokens = self.frequent.clone();
        if let Some(list) = self.conversations.get(&conversation) {
            tokens.extend(list.seen.keys().copied());
            tokens.sort_unstable();
        }
        tokens
    }

    /// Number of tokens on the list of `conversation`.
    pub fn len(&self, conversation: u64) -> usize {
        self.frequent.len()
            + self
                .conversations
                .get(&conversation)
                .map_or(0, |l| l.seen.len())
    }

    /// `true` if the list of `conversation` is empty.
    pub fn is_empty(&self, conversation: u64) -> bool {
        self.len(conversation) == 0
    }

    /// `true` once if the list of `conversation` changed since the last call.
    pub fn take_changed(&mut self, conversation: u64) -> bool {
        self.conversations
            .get_mut(&conversation)
            .is_some_and(|l| std::mem::take(&mut l.changed))
    }

    /// Forgets a conversation.
    pub fn forget(&mut self, conversation: u64) {
        self.conversations.remove(&conversation);
    }

    /// Generated tokens that were on the list before they appeared, and those that were not.
    pub fn coverage(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

impl Default for DraftShortlist {
    fn default() -> Self {
        DraftShortlist::new(&[], DEFAULT_FREQUENT, DEFAULT_CONTEXT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequent_and_context_tokens_are_listed() {
        let mut list = DraftShortlist::new(&[5, 3, 5, 9, 1], 3, 4);
        assert_eq!(list.tokens(1), vec![3, 5, 9]);
        assert!(list.contains(1, 9) && !list.contains(1, 1));
        list.observe(1, &[100, 101, 100, 3]);
        assert_eq!(list.tokens(1), vec![3, 5, 9, 100, 101]);
        assert!(list.take_changed(1));
        assert!(!list.take_changed(1));
        // Other conversations do not see it.
        assert!(!list.contains(2, 100));
        assert_eq!(list.len(1), 5);
    }

    #[test]
    fn the_oldest_context_tokens_leave_first() {
        let mut list = DraftShortlist::new(&[], 0, 3);
        list.observe(7, &[1, 2, 3]);
        list.observe(7, &[1]); // 1 is recent again
        list.observe(7, &[4]); // 2 is the oldest now
        assert_eq!(list.tokens(7), vec![1, 3, 4]);
        list.observe(7, &[5, 6]);
        assert_eq!(list.tokens(7), vec![4, 5, 6]);
        for round in 0..100u32 {
            list.observe(7, &[round % 5, 9]);
        }
        assert_eq!(list.len(7), 3);
        list.forget(7);
        assert_eq!(list.len(7), 0);
    }

    #[test]
    fn coverage_counts_tokens_before_they_are_observed() {
        let mut list = DraftShortlist::new(&[1], 10, 10);
        assert!(list.record(1, 1));
        assert!(!list.record(1, 2));
        assert!(list.record(1, 2));
        assert_eq!(list.coverage(), (2, 1));
    }
}
