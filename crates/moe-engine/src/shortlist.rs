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
//!
//! A list has a size the draft head is built for. A conversation with few distinct tokens (a
//! short prompt) leaves places free; [`DraftShortlist::with_fill`] fills them with the next
//! frequent tokens in their order of frequency, so that every list is as long as the head
//! allows. And a list is only worth its saving while it holds the next token often enough:
//! every token missing from it is a draft that cannot be right. [`DraftShortlist::pays`] compares
//! the share of generated tokens that were missing (per conversation, recent ones weighing
//! more) with a limit and tells the engine when to draft from the whole vocabulary instead
//! ([`break_even_miss_share`] derives the limit from the cost profile of the device).

use std::collections::{HashMap, VecDeque};

/// Default number of frequent tokens kept.
pub const DEFAULT_FREQUENT: usize = 32_768;

/// Default number of distinct tokens kept per conversation (prompt and output, the most
/// recent ones). With [`crate::DEFAULT_BUILTIN_TOKENS`] frequent tokens a list holds at most
/// 4,096 tokens.
pub const DEFAULT_CONTEXT: usize = 2_048;

/// Start value of the share of missing tokens above which a short list is switched off, for
/// devices without a profile that names both draft steps: a list that saves about half a draft
/// step pays up to roughly this share ([`break_even_miss_share`]).
pub const DEFAULT_MAX_MISS_SHARE: f64 = 0.4;

/// Start value of [`break_even_miss_share`]'s `lost_share`: of the tokens missing from a short
/// list, the part the whole head would have drafted right. Missing tokens are rare ones, which
/// the draft head gets right less often than the listed ones.
pub const DEFAULT_LOST_SHARE: f64 = 0.35;

/// Generated tokens a conversation must have before its own coverage decides whether its list
/// pays ([`DraftShortlist::pays`]).
const MIN_COVERAGE_SAMPLES: f64 = 48.0;

/// Decay of the coverage of a conversation per generated token (a window of a few hundred).
const COVERAGE_DECAY: f64 = 0.995;

/// A list that was switched off is switched on again once the share of missing tokens falls
/// below this part of the limit (so that it does not flip with every token).
const COVERAGE_HYSTERESIS: f64 = 0.8;

/// The share of generated tokens missing from a short list above which drafting from the whole
/// vocabulary is faster, from the times of the device in units of a pass with one row:
///
/// - `pass_two_rel`: a pass with two rows (one draft row),
/// - `step_list_rel` and `step_full_rel`: one draft step with the list and with the whole head,
/// - `acceptance`: how often a draft of the whole head is accepted,
/// - `lost_share`: of the tokens missing from the list, the part the whole head would have
///   drafted right (the rest costs nothing: the draft would have been wrong anyway).
///
/// A missing token loses `lost_share` accepted tokens; the list saves
/// `step_full_rel - step_list_rel` per pass, worth that time multiplied by the tokens per time
/// of a pass with one draft. The list pays while `misses * lost_share` is below that worth.
/// Returns a share in `0..=1` (`1`: the list always pays; `0`: never).
pub fn break_even_miss_share(
    pass_two_rel: f64,
    step_list_rel: f64,
    step_full_rel: f64,
    acceptance: f64,
    lost_share: f64,
) -> f64 {
    let saved = step_full_rel - step_list_rel;
    let time = pass_two_rel + step_list_rel;
    let finite = [
        pass_two_rel,
        step_list_rel,
        step_full_rel,
        acceptance,
        lost_share,
    ]
    .iter()
    .all(|v| v.is_finite());
    if !finite || saved <= 0.0 || time <= 0.0 {
        return 0.0;
    }
    if lost_share <= 0.0 {
        return 1.0;
    }
    let rate = (1.0 + acceptance.clamp(0.0, 1.0)) / time;
    (rate * saved / lost_share).clamp(0.0, 1.0)
}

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
    /// Generated tokens that were on the list before they appeared, and those that were not
    /// (decayed, recent ones weigh more).
    hits: f64,
    misses: f64,
    /// The list was found not to pay ([`DraftShortlist::pays`]).
    off: bool,
}

/// Frequent tokens plus the most recent distinct tokens of every conversation.
#[derive(Clone, Debug)]
pub struct DraftShortlist {
    /// Frequent tokens, sorted ascending.
    frequent: Vec<u32>,
    /// Further frequent tokens in their order of frequency, for the free places of a list.
    reserve: Vec<u32>,
    /// Size a list is filled up to from `reserve` (`0`: no filling).
    fill: usize,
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
            reserve: Vec::new(),
            fill: 0,
            context,
            conversations: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Like [`DraftShortlist::new`], and every list is filled up to `fill` tokens: `frequent`
    /// (most frequent first) may be longer than `frequent_capacity`; its first
    /// `frequent_capacity` distinct tokens are on every list, the following ones take the places
    /// the tokens of a conversation leave free, in their order.
    pub fn with_fill(
        frequent: &[u32],
        frequent_capacity: usize,
        context: usize,
        fill: usize,
    ) -> Self {
        let mut list = Self::new(frequent, frequent_capacity, context);
        let mut unique: std::collections::HashSet<u32> = list.frequent.iter().copied().collect();
        list.reserve = frequent
            .iter()
            .copied()
            .filter(|t| unique.insert(*t))
            .take(fill.saturating_sub(list.frequent.len()))
            .collect();
        list.fill = fill;
        list
    }

    fn is_frequent(&self, token: u32) -> bool {
        self.frequent.binary_search(&token).is_ok()
    }

    /// The reserve tokens that fill the list of a conversation with `own` tokens of its own.
    fn filling(&self, own: usize) -> &[u32] {
        let free = self.fill.saturating_sub(self.frequent.len() + own);
        &self.reserve[..free.min(self.reserve.len())]
    }

    /// `true` if `token` is on the list of `conversation`.
    pub fn contains(&self, conversation: u64, token: u32) -> bool {
        if self.is_frequent(token) {
            return true;
        }
        let list = self.conversations.get(&conversation);
        list.is_some_and(|c| c.seen.contains_key(&token))
            || self
                .filling(list.map_or(0, |c| c.seen.len()))
                .contains(&token)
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
                // Also when the token was on the list as a filling one: the filling shrinks.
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
        let list = self.conversations.entry(conversation).or_default();
        list.hits = list.hits * COVERAGE_DECAY + if hit { 1.0 } else { 0.0 };
        list.misses = list.misses * COVERAGE_DECAY + if hit { 0.0 } else { 1.0 };
        self.observe(conversation, &[token]);
        hit
    }

    /// The share of the recent generated tokens of `conversation` that were missing from its
    /// list, once enough were generated to tell.
    pub fn miss_share(&self, conversation: u64) -> Option<f64> {
        let list = self.conversations.get(&conversation)?;
        let n = list.hits + list.misses;
        (n >= MIN_COVERAGE_SAMPLES).then(|| list.misses / n)
    }

    /// Whether the list of `conversation` pays: `false` once the share of generated tokens
    /// missing from it rose above `max_miss_share`, until it falls clearly below again. The
    /// second value is `true` if the answer changed with this call (the engine then hands the
    /// list, or an empty one, to the backend). A conversation that generated too little to tell
    /// pays.
    pub fn pays(&mut self, conversation: u64, max_miss_share: f64) -> (bool, bool) {
        let share = self.miss_share(conversation);
        let Some(list) = self.conversations.get_mut(&conversation) else {
            return (true, false);
        };
        let was_off = list.off;
        if let Some(share) = share {
            list.off = if was_off {
                share > max_miss_share * COVERAGE_HYSTERESIS
            } else {
                share > max_miss_share
            };
        }
        (!list.off, list.off != was_off)
    }

    /// The whole list of `conversation`, sorted ascending.
    pub fn tokens(&self, conversation: u64) -> Vec<u32> {
        let mut tokens = self.frequent.clone();
        let list = self.conversations.get(&conversation);
        if let Some(list) = list {
            tokens.extend(list.seen.keys().copied());
        }
        tokens.extend_from_slice(self.filling(list.map_or(0, |l| l.seen.len())));
        tokens.sort_unstable();
        // A filling token the conversation holds too is listed once.
        tokens.dedup();
        tokens
    }

    /// Number of tokens on the list of `conversation`.
    pub fn len(&self, conversation: u64) -> usize {
        match self.conversations.get(&conversation) {
            Some(list) => {
                let filling = self.filling(list.seen.len());
                let twice = filling.iter().filter(|t| list.seen.contains_key(t)).count();
                self.frequent.len() + list.seen.len() + filling.len() - twice
            }
            None => self.frequent.len() + self.filling(0).len(),
        }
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
    fn free_places_are_filled_with_the_next_frequent_tokens() {
        // Two tokens on every list, room for six in all, three per conversation.
        let ranked = [5, 3, 9, 1, 7, 8, 2];
        let mut list = DraftShortlist::with_fill(&ranked, 2, 3, 6);
        // No conversation yet: the next four frequent tokens fill the list.
        assert_eq!(list.tokens(1), vec![1, 3, 5, 7, 8, 9]);
        assert_eq!(list.len(1), 6);
        assert!(list.contains(1, 8) && !list.contains(1, 2));
        // Tokens of the conversation push filling tokens out, the least frequent first.
        list.observe(1, &[100, 101]);
        assert!(list.take_changed(1));
        assert_eq!(list.tokens(1), vec![1, 3, 5, 9, 100, 101]);
        assert!(!list.contains(1, 7) && list.contains(1, 100));
        // A token of the conversation that is also a filling token is listed once.
        list.observe(1, &[9]);
        assert_eq!(list.tokens(1), vec![3, 5, 9, 100, 101]);
        assert_eq!(list.len(1), 5);
        assert_eq!(list.tokens(1).len(), list.len(1));
        // Every listed token is contained and nothing else.
        for t in 0..110 {
            assert_eq!(list.contains(1, t), list.tokens(1).contains(&t), "{t}");
        }
        // Without filling the list is the two parts alone.
        let plain = DraftShortlist::new(&ranked, 2, 3);
        assert_eq!(plain.tokens(1), vec![3, 5]);
    }

    #[test]
    fn a_list_that_misses_too_often_stops_paying_and_recovers() {
        let mut list = DraftShortlist::new(&[1], 1, 0);
        // Too few tokens to tell: the list pays.
        for _ in 0..10 {
            list.record(1, 2);
        }
        assert_eq!(list.miss_share(1), None);
        assert_eq!(list.pays(1, 0.4), (true, false));
        // Mostly missing tokens: it stops paying, and says so once.
        for _ in 0..100 {
            list.record(1, 2);
        }
        assert!(list.miss_share(1).unwrap() > 0.9);
        assert_eq!(list.pays(1, 0.4), (false, true));
        assert_eq!(list.pays(1, 0.4), (false, false));
        // Listed tokens again: back on only clearly below the limit.
        let mut flipped = 0;
        for _ in 0..400 {
            list.record(1, 1);
            let (pays, changed) = list.pays(1, 0.4);
            if changed {
                flipped += 1;
                assert!(pays);
                assert!(list.miss_share(1).unwrap() <= 0.4 * COVERAGE_HYSTERESIS);
            }
        }
        assert_eq!(flipped, 1);
        // Another conversation is judged on its own.
        assert_eq!(list.pays(2, 0.4), (true, false));
    }

    #[test]
    fn the_break_even_follows_the_saving_of_the_list() {
        // The list saves nothing: it never pays.
        assert_eq!(break_even_miss_share(1.25, 0.2, 0.2, 0.6, 0.35), 0.0);
        // A larger saving tolerates more missing tokens.
        let small = break_even_miss_share(1.25, 0.15, 0.2, 0.6, 0.35);
        let large = break_even_miss_share(1.25, 0.1, 0.2, 0.6, 0.35);
        assert!(
            0.0 < small && small < large && large < 1.0,
            "{small} {large}"
        );
        // Nothing is lost with a missing token: the list always pays.
        assert_eq!(break_even_miss_share(1.25, 0.1, 0.2, 0.6, 0.0), 1.0);
        assert_eq!(break_even_miss_share(f64::NAN, 0.1, 0.2, 0.6, 0.35), 0.0);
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
