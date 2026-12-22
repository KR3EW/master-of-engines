//! Long verified chains where the output repeats the conversation.
//!
//! Editing code, correcting a text or quoting copies long runs of tokens that are already
//! in the conversation. While such a run lasts, the next tokens are known in advance, and
//! a pass can verify as many of them as it has rows. Outside of a run the same rows would
//! be wasted. The rule here therefore grows a chain only on evidence: a chain may be used
//! once the output has followed one earlier occurrence for [`CopyConfig::start`] tokens,
//! never holds more rows than tokens were confirmed, and the first wrong token ends the run
//! and sets the count back to zero. Following an occurrence costs a comparison per token
//! and no rows, so a text that repeats nothing is written exactly as without the rule.
//!
//! The chain is verified like every draft: a token is kept only if it is the token the
//! picker chooses from the true logits. Whether that means "the same output as without
//! chains" depends on the pass alone: a backend must compute the rows of a long chain with
//! the same bits as single rows (see [`CopyConfig::max_rows`]).

use crate::lookup::LookupIndex;
use crate::model::Token;

/// Settings of the copy rule. The default is off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyConfig {
    /// Most rows of a pass that verifies a copied chain (the mandatory row included); below
    /// 2 the rule is off. No larger than the widest pass the backend computes with the same
    /// bits as a single row.
    pub max_rows: usize,
    /// Confirmed tokens before the first chain.
    pub start: usize,
    /// Shortest repetition that is followed at all.
    pub min_match: usize,
    /// Confirmed tokens before the next chain where a run of [`CopyConfig::start`] tokens or
    /// more broke and the output goes on close behind the break: an edited name, a corrected
    /// word. At least `start`: every run is confirmed alike.
    pub resume: usize,
}

/// How far from the break of a run its continuation is looked for, in tokens.
const NEAR: usize = 48;

impl Default for CopyConfig {
    fn default() -> Self {
        Self {
            max_rows: 0,
            start: 8,
            min_match: 3,
            resume: 3,
        }
    }
}

impl CopyConfig {
    /// Chains of up to `max_rows` rows with the default thresholds.
    pub fn rows(max_rows: usize) -> Self {
        Self {
            max_rows,
            ..Self::default()
        }
    }

    /// Whether chains are used at all.
    pub fn on(&self) -> bool {
        self.max_rows >= 2
    }

    /// Rows of the next pass after `confirmed` right tokens: a power of two (or
    /// `max_rows`), at most `confirmed`; 0 while the run is too short.
    pub fn rows_after(&self, confirmed: usize) -> usize {
        self.rows_from(confirmed, self.start)
    }

    fn rows_from(&self, confirmed: usize, start: usize) -> usize {
        if !self.on() || confirmed < start.max(1) {
            return 0;
        }
        if confirmed >= self.max_rows {
            return self.max_rows;
        }
        let rows = 1usize << confirmed.ilog2();
        if rows >= 2 { rows } else { 0 }
    }
}

/// Counters of the copy rule.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CopyStats {
    /// Passes that verified a copied chain.
    pub passes: u64,
    /// Draft rows in those passes.
    pub rows: u64,
    /// Of those, rows whose token was accepted.
    pub accepted: u64,
    /// Chains that ended with a wrong token.
    pub broken: u64,
}

/// What one conversation is copying from.
#[derive(Debug)]
pub(crate) struct CopyState {
    index: LookupIndex,
    /// Position of the token that the last committed token repeats.
    at: Option<usize>,
    /// Tokens the run has been confirmed for.
    confirmed: usize,
    /// Output tokens since the last wrong prediction (or the start of the output).
    since: usize,
    /// Where the last run of [`CopyConfig::start`] tokens or more broke: the token expected.
    broke: Option<usize>,
    /// The run goes on behind that break.
    resumed: bool,
    /// Tokens for the next pass after the mandatory row.
    pub(crate) chain: Vec<Token>,
}

impl CopyState {
    pub(crate) fn new(cfg: &CopyConfig, prompt: &[Token]) -> Self {
        let mut index = LookupIndex::new(cfg.min_match);
        index.extend(prompt);
        Self {
            index,
            at: None,
            confirmed: 0,
            since: 0,
            broke: None,
            resumed: false,
            chain: Vec::new(),
        }
    }

    /// Takes the tokens committed by a pass.
    pub(crate) fn observe(&mut self, cfg: &CopyConfig, tokens: &[Token]) {
        self.chain.clear();
        for &t in tokens {
            match self.at {
                Some(at) if self.index.tokens().get(at + 1) == Some(&t) => {
                    self.at = Some(at + 1);
                    self.confirmed += 1;
                    self.since += 1;
                }
                Some(at) => {
                    // One wrong guess about the continuation, and the count starts at zero.
                    let long = self.confirmed
                        >= if self.resumed {
                            2 * cfg.min_match
                        } else {
                            cfg.start
                        };
                    self.broke = if long {
                        Some(at + 1)
                    } else {
                        self.broke.filter(|_| !self.resumed)
                    };
                    self.resumed = false;
                    self.at = None;
                    self.confirmed = 0;
                    self.since = 0;
                }
                None => self.since += 1,
            }
            self.index.push(t);
            // Until the run carries a chain, the longest repetition wins; matches never
            // reach back over a wrong token or into the prompt.
            if self.confirmed < cfg.start && self.since >= cfg.min_match {
                if !self.resumed
                    && self.confirmed < cfg.min_match.max(cfg.resume)
                    && let Some(end) = self.behind_the_break(cfg)
                {
                    self.at = Some(end);
                    self.confirmed = cfg.min_match;
                    self.resumed = true;
                    continue;
                }
                let limit = self.since.min(cfg.start.max(cfg.min_match) + 24);
                if let Some(m) = self.index.longest_match(limit, 8)
                    && m.len > self.confirmed
                {
                    self.resumed &= self.at == Some(m.end);
                    self.at = Some(m.end);
                    self.confirmed = m.len;
                }
            }
        }
    }

    /// The place close to the last break that the newest `min_match` tokens repeat, the
    /// first one behind it.
    fn behind_the_break(&self, cfg: &CopyConfig) -> Option<usize> {
        let broke = self.broke.filter(|_| cfg.resume < cfg.start)?;
        let (tokens, n) = (self.index.tokens(), cfg.min_match.max(1));
        // Only while the change itself is short.
        if self.since > NEAR {
            return None;
        }
        let newest = &tokens[tokens.len() - n..];
        // The change ends where the source first repeats what was written since.
        (broke + n - 1..=broke + n + NEAR)
            .take_while(|end| end + n < tokens.len())
            .find(|&end| tokens[end + 1 - n..=end] == *newest)
    }

    /// Prepares the chain of the next pass, at most `budget` tokens.
    pub(crate) fn plan(&mut self, cfg: &CopyConfig, budget: usize) {
        self.chain.clear();
        let Some(at) = self.at else { return };
        let start = if self.resumed { cfg.resume } else { cfg.start };
        let len = cfg
            .rows_from(self.confirmed, start)
            .saturating_sub(1)
            .min(budget);
        if len > 0 {
            let from = crate::lookup::Match {
                end: at,
                len: self.confirmed,
            };
            self.index.continuation(from, len, &mut self.chain);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_grow_with_confirmed_tokens_only() {
        let cfg = CopyConfig::rows(128);
        assert_eq!(CopyConfig::default().rows_after(1000), 0);
        assert_eq!(cfg.rows_after(7), 0);
        for (confirmed, rows) in [(8, 8), (15, 8), (16, 16), (100, 64), (128, 128), (999, 128)] {
            assert_eq!(cfg.rows_after(confirmed), rows);
        }
        assert_eq!(CopyConfig::rows(8).rows_after(500), 8);
    }

    #[test]
    fn a_wrong_token_ends_the_run() {
        let cfg = CopyConfig {
            resume: 8,
            ..CopyConfig::rows(64)
        };
        let prompt: Vec<Token> = (100..200).collect();
        let mut s = CopyState::new(&cfg, &prompt);
        s.observe(&cfg, &prompt[20..27]);
        s.plan(&cfg, 99);
        assert!(s.chain.is_empty(), "seven tokens are not enough");
        s.observe(&cfg, &prompt[27..28]);
        s.plan(&cfg, 99);
        assert_eq!(s.chain, prompt[28..35]);
        s.plan(&cfg, 3);
        assert_eq!(s.chain, prompt[28..31]);
        s.observe(&cfg, &prompt[28..36]);
        s.plan(&cfg, 99);
        assert_eq!(s.chain, prompt[36..51]);
        // One other token, then the copy goes on: the count starts again.
        s.observe(&cfg, &[7]);
        s.plan(&cfg, 99);
        assert!(s.chain.is_empty());
        s.observe(&cfg, &prompt[37..44]);
        s.plan(&cfg, 99);
        assert!(s.chain.is_empty());
        s.observe(&cfg, &prompt[44..45]);
        s.plan(&cfg, 99);
        assert_eq!(s.chain, prompt[45..52]);
    }

    /// Behind a changed word the copy goes on after three tokens, behind an inserted part
    /// too; a wrong guess about the continuation is made once.
    #[test]
    fn a_run_goes_on_behind_a_change() {
        let cfg = CopyConfig::rows(4);
        let prompt: Vec<Token> = (100..300).collect();
        let run = |written: &[Token], cfg: &CopyConfig| {
            let mut s = CopyState::new(cfg, &prompt);
            s.observe(cfg, written);
            s.plan(cfg, 99);
            s.chain
        };
        let old = CopyConfig {
            resume: cfg.start,
            ..cfg
        };
        // One token for another, two for one, five more, three left out.
        for (new, from) in [(1, 41), (2, 41), (5, 40), (1, 44)] {
            let mut w = prompt[20..40].to_vec();
            w.extend((0..new).map(|i| 9000 + i));
            w.extend(&prompt[from..from + 2]);
            assert!(run(&w, &cfg).is_empty(), "two tokens are not enough");
            w.push(prompt[from + 2]);
            assert_eq!(run(&w, &cfg), prompt[from + 3..from + 4]);
            assert!(run(&w, &old).is_empty());
            w.push(prompt[from + 3]);
            assert_eq!(run(&w, &cfg), prompt[from + 4..from + 7]);
        }
        // The guess was wrong: from then on the start counts again.
        let mut w = prompt[20..40].to_vec();
        w.push(9000);
        w.extend(&prompt[41..44]);
        w.push(9001);
        w.extend(&prompt[45..50]);
        assert!(run(&w, &cfg).is_empty());
        w.extend(&prompt[50..53]);
        assert_eq!(run(&w, &cfg), prompt[53..56]);
    }

    #[test]
    fn a_text_without_repetition_gets_no_chain() {
        let cfg = CopyConfig::rows(8);
        let mut s = CopyState::new(&cfg, &[1, 2, 3]);
        for t in 10..500 {
            s.observe(&cfg, &[t]);
            s.plan(&cfg, 99);
            assert!(s.chain.is_empty());
        }
    }
}
