//! Draft source "shared lookup": continue what earlier conversations wrote
//! after the same tokens.
//!
//! Finished conversations are appended to one log with a boundary marker
//! between them and indexed like in [`LookupSource`](crate::LookupSource).
//! A query finds the most recent occurrences of the end of the running
//! conversation in that log and counts which token followed: the proposal
//! is a tree with the most frequent continuations as branches, each with
//! its share of the occurrences as probability. Agents repeat themselves
//! across turns and sessions (tool calls, file contents, boilerplate); that
//! is where this source pays.

use std::collections::HashMap;

use crate::lookup::{LookupIndex, LookupSource, Match};
use crate::model::{ConversationId, DraftSource, Proposal, Token};

/// Marker between conversations in the log; never a real token.
pub const BOUNDARY: Token = u32::MAX;

/// Settings of the shared lookup source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedLookupConfig {
    /// Shortest match that leads to a proposal (at least 1).
    pub min_match: usize,
    /// Matches are not measured beyond this length.
    pub max_match: usize,
    /// Earlier occurrences examined (and counted) per query.
    pub max_candidates: usize,
    /// Longest chain per branch.
    pub max_len: usize,
    /// Number of different continuations proposed.
    pub max_branches: usize,
    /// Estimated acceptance of every token after the first of a branch.
    pub continue_p: f32,
    /// Size of the log in tokens; when it is full the older half is dropped.
    pub max_tokens: usize,
}

impl Default for SharedLookupConfig {
    fn default() -> Self {
        Self {
            min_match: 4,
            max_match: 32,
            max_candidates: 16,
            max_len: 24,
            max_branches: 2,
            continue_p: 0.9,
            max_tokens: 4_000_000,
        }
    }
}

struct Group {
    token: Token,
    count: u32,
    best: Match,
}

/// The shared lookup source; see the module documentation.
pub struct SharedLookupSource {
    cfg: SharedLookupConfig,
    index: LookupIndex,
    live: HashMap<ConversationId, Vec<Token>>,
    matches: Vec<Match>,
    groups: Vec<Group>,
}

impl SharedLookupSource {
    /// A source with an empty log.
    pub fn new(cfg: SharedLookupConfig) -> Self {
        let cfg = SharedLookupConfig {
            max_tokens: cfg.max_tokens.max(16),
            ..cfg
        };
        Self {
            cfg,
            index: LookupIndex::new(cfg.min_match),
            live: HashMap::new(),
            matches: Vec::new(),
            groups: Vec::new(),
        }
    }

    /// Number of tokens in the log, boundaries included.
    pub fn log_len(&self) -> usize {
        self.index.tokens().len()
    }

    /// Appends a finished token sequence to the log.
    pub fn add(&mut self, tokens: &[Token]) {
        let half = self.cfg.max_tokens / 2;
        let tokens = &tokens[tokens.len().saturating_sub(half)..];
        if self.log_len() + tokens.len() + 1 > self.cfg.max_tokens {
            let old = std::mem::replace(&mut self.index, LookupIndex::new(self.cfg.min_match));
            let keep = old.tokens().len().min(half.saturating_sub(1));
            self.index
                .extend(&old.tokens()[old.tokens().len() - keep..]);
        }
        self.index.push(BOUNDARY);
        self.index.extend(tokens);
    }
}

impl DraftSource for SharedLookupSource {
    fn name(&self) -> &str {
        "shared-lookup"
    }

    fn observe(&mut self, conversation: ConversationId, tokens: &[Token]) {
        self.live
            .entry(conversation)
            .or_default()
            .extend_from_slice(tokens);
    }

    fn propose(
        &mut self,
        _conversation: ConversationId,
        history: &[Token],
        max_len: usize,
        out: &mut Proposal,
    ) {
        self.matches.clear();
        self.index.matches_of(
            history,
            self.cfg.max_match,
            self.cfg.max_candidates,
            &mut self.matches,
        );
        let log = self.index.tokens();
        self.groups.clear();
        let mut total = 0u32;
        for &m in &self.matches {
            let Some(&next) = log.get(m.end + 1).filter(|&&t| t != BOUNDARY) else {
                continue;
            };
            total += 1;
            match self.groups.iter_mut().find(|g| g.token == next) {
                Some(g) => {
                    g.count += 1;
                    if m.len > g.best.len {
                        g.best = m;
                    }
                }
                None => self.groups.push(Group {
                    token: next,
                    count: 1,
                    best: m,
                }),
            }
        }
        if total == 0 {
            return;
        }
        self.groups
            .sort_by(|a, b| b.count.cmp(&a.count).then(b.best.len.cmp(&a.best.len)));
        let len = max_len.min(self.cfg.max_len);
        for g in self.groups.iter().take(self.cfg.max_branches) {
            let share = g.count as f32 / total as f32;
            let mut parent =
                out.push_node(g.token, None, share * LookupSource::first_p(g.best.len));
            for k in 1..len {
                let Some(&t) = log.get(g.best.end + 1 + k).filter(|&&t| t != BOUNDARY) else {
                    break;
                };
                parent = out.push_node(t, Some(parent), self.cfg.continue_p);
            }
        }
    }

    fn forget(&mut self, conversation: ConversationId) {
        if let Some(tokens) = self.live.remove(&conversation) {
            self.add(&tokens);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(p: &Proposal) -> Vec<(Token, Option<u32>)> {
        p.nodes.iter().map(|n| (n.token, n.parent)).collect()
    }

    #[test]
    fn proposes_the_most_frequent_continuations_as_branches() {
        let mut s = SharedLookupSource::new(SharedLookupConfig {
            min_match: 2,
            ..Default::default()
        });
        s.add(&[1, 2, 3, 4, 5]);
        s.add(&[9, 2, 3, 4, 6]);
        s.add(&[1, 2, 3, 7, 7]);
        let mut p = Proposal::default();
        s.propose(0, &[8, 2, 3], 3, &mut p);
        // 4 followed twice, 7 once; the chain of a branch ends at the boundary.
        assert_eq!(
            tokens(&p),
            vec![(4, None), (6, Some(0)), (7, None), (7, Some(2))]
        );
        assert!(p.nodes[0].p_accept > p.nodes[2].p_accept);
        p.clear();
        s.propose(0, &[5, 9], 3, &mut p);
        assert!(p.nodes.is_empty(), "no match across a boundary");
        s.propose(0, &[3], 3, &mut p);
        assert!(p.nodes.is_empty(), "shorter than min_match");
    }

    #[test]
    fn learns_from_forgotten_conversations_and_stays_bounded() {
        let cfg = SharedLookupConfig {
            min_match: 2,
            max_tokens: 64,
            ..Default::default()
        };
        let mut s = SharedLookupSource::new(cfg);
        s.observe(1, &[1, 2, 3]);
        s.observe(1, &[4, 5]);
        let mut p = Proposal::default();
        s.propose(2, &[1, 2, 3], 4, &mut p);
        assert!(
            p.nodes.is_empty(),
            "running conversations are not in the log"
        );
        s.forget(1);
        s.propose(2, &[1, 2, 3], 4, &mut p);
        assert_eq!(tokens(&p), vec![(4, None), (5, Some(0))]);
        for i in 0..100 {
            s.add(&[i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6]);
            assert!(s.log_len() <= 64);
        }
        p.clear();
        s.propose(2, &[99, 100, 101], 2, &mut p);
        assert_eq!(tokens(&p), vec![(102, None), (103, Some(0))]);
        s.add(&(0..1000).collect::<Vec<Token>>());
        assert!(s.log_len() <= 64);
    }
}
