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

use crate::edits::Edits;
use crate::lookup::{LookupIndex, Match};
use crate::model::Token;

/// Settings of the copy rule. The default is off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyConfig {
    /// Most rows of a pass that verifies a copied chain (the mandatory row included); below
    /// 2 the rule is off. No larger than the widest pass the backend computes with the same
    /// bits as a single row.
    pub max_rows: usize,
    /// Rows of the chain while one conversation is running and its copies hold well enough to
    /// be worth the longer pass; no more than [`CopyConfig::max_rows`]: no wider chain. The
    /// share of several conversations never grows with it.
    pub wide_rows: usize,
    /// Confirmed tokens before the first chain.
    pub start: usize,
    /// Shortest repetition that is followed at all.
    pub min_match: usize,
    /// Confirmed tokens before the next chain where a run of [`CopyConfig::start`] tokens or
    /// more broke and the output goes on close behind the break: an edited name, a corrected
    /// word. At least `start`: every run is confirmed alike.
    pub resume: usize,
    /// Propose a change again where the source comes to the same tokens: a renamed word, a
    /// field added to every entry.
    pub edits: bool,
    /// Most rows of a block: a chain that the backend computes on its prompt path, for one
    /// conversation alone; below 32 there are none. **The output can change**: the prompt path
    /// rounds differently from single rows. When writing alone with enough memory and no
    /// interruptions, the tokens alone determine the blocks. Shortening a chain can shift
    /// later blocks and change the output under a different load.
    pub blocks: usize,
}

/// Rows a block can have; fewer take the write path.
const BLOCKS: [usize; 5] = [32, 48, 64, 96, 128];

/// Prices in passes of eight rows: a block, each of its rows, and going on after a wrong token.
const BLOCK: f64 = 3.0;
const BLOCK_ROW: f64 = 0.0165;
const BLOCK_BROKEN: f64 = 0.7;

/// Most tokens of the texts beside the prompt that a conversation can copy from
/// ([`Driver::start_with_texts`](crate::Driver::start_with_texts)), their ends included.
pub const COPY_TEXT_TOKENS: usize = 1 << 17;

/// Stands behind every text beside the prompt. No token: it never matches, and chains end at it.
const GAP: Token = Token::MAX;

/// How far from the break of a run its continuation is looked for, in tokens.
const NEAR: usize = 48;

/// Longest repetition compared, and earlier places looked at, where a run may go on in a text
/// beside the prompt or back in the prompt.
const LONGEST: usize = 32;
const PLACES: usize = 64;

/// What an older prediction counts against the next one.
const KEEP: f64 = 0.99;

/// What the blocks of a text may lose against passes of eight rows, in such passes: this much,
/// and this share of all passes the text will take.
const LOSS: f64 = 0.9;
const LOSS_SHARE: f64 = 0.02;

/// Passes per token for that share, in a chain and elsewhere. By token and not by pass: how many
/// rows a pass has can depend on measured times, and where blocks begin must not.
const IN_CHAIN: f64 = 1.0 / 8.0;
const ELSEWHERE: f64 = 1.0 / 2.0;

/// Tokens a run has carried chains for before its first block. More than a pass without a chain
/// brings, so that every such pass ends before the first place where a block can begin.
const SETTLED: usize = 8;

impl Default for CopyConfig {
    fn default() -> Self {
        Self {
            max_rows: 0,
            wide_rows: 0,
            start: 8,
            min_match: 3,
            resume: 3,
            edits: false,
            blocks: 0,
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

    /// Chains of up to `rows` rows; beyond four only where that pays
    /// ([`CopyConfig::wide_rows`]).
    pub fn up_to(rows: usize) -> Self {
        Self {
            wide_rows: if rows > 4 { rows } else { 0 },
            ..Self::rows(rows.min(4))
        }
    }

    /// Most rows of a pass with `running` conversations.
    pub(crate) fn most_rows(&self, running: usize) -> usize {
        if running == 1 && self.on() {
            self.max_rows.max(self.wide_rows).max(self.blocks)
        } else {
            self.max_rows
        }
    }

    /// Whether [`CopyConfig::wide_rows`] rows are worth `price` passes of
    /// [`CopyConfig::max_rows`], if a copied token is right with chance `hold`: a chain of `n`
    /// rows brings `1 + hold + ... + hold^(n-1)` tokens.
    fn wide_pays(&self, hold: f64, price: f64) -> bool {
        let tokens = |n: usize| (0..n as i32).map(|i| hold.powi(i)).sum::<f64>();
        self.wide_rows > self.max_rows && tokens(self.wide_rows) > price * tokens(self.max_rows)
    }

    /// Rows of the block worth more tokens per time than passes of eight rows, after a run of
    /// `confirmed` tokens, if a copied token is right with chance `hold`. None that could lose
    /// more than `purse` passes, should its first tokens be wrong already, and with at most
    /// `most` rows; 0: none.
    fn block_rows(&self, confirmed: usize, hold: f64, purse: f64, most: usize) -> usize {
        let holds = |k: usize| hold.powi(k as i32);
        let tokens = |n: usize| (0..n).map(holds).sum::<f64>();
        let mut best = (tokens(8), 0);
        for n in BLOCKS {
            if n > self.blocks.min(most) || n > 2 * confirmed {
                break;
            }
            let price = BLOCK + BLOCK_ROW * n as f64 + (1.0 - holds(n - 1)) * BLOCK_BROKEN;
            let rate = tokens(n) / price;
            if rate > best.0 && purse >= price - 1.0 {
                best = (rate, n);
            }
        }
        best.1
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
    /// Of `rows`, those copied from a text beside the prompt
    /// ([`Driver::start_with_texts`](crate::Driver::start_with_texts)).
    pub text_rows: u64,
    /// Of those, rows whose token was accepted.
    pub text_accepted: u64,
}

/// What one conversation is copying from.
#[derive(Debug)]
pub(crate) struct CopyState {
    index: LookupIndex,
    /// Position of the token that the last committed token repeats.
    at: Option<usize>,
    /// Tokens the run has been confirmed for.
    confirmed: usize,
    /// Of those, the tokens since the run can carry chains.
    carried: usize,
    /// Where in the source the run is, counted by its tokens: edits do not move it.
    place: usize,
    /// Output tokens since the last wrong prediction (or the start of the output).
    since: usize,
    /// Where the last run of [`CopyConfig::start`] tokens or more broke: the token expected.
    broke: Option<usize>,
    /// The run goes on behind that break.
    resumed: bool,
    /// Right and wrong predictions within runs that carry chains, older ones counting less.
    held: f64,
    broken: f64,
    /// Rows of the block that is planned or under way.
    block: usize,
    /// What the blocks so far won against passes of eight rows, in such passes.
    won: f64,
    /// Passes so far by [`IN_CHAIN`] and [`ELSEWHERE`], or what blocks were worth in them.
    passes: f64,
    /// Tokens of the prompt, with the texts in front of it.
    prompt: usize,
    /// Where each of the texts in front of the prompt ends.
    texts: Vec<usize>,
    edits: Edits,
    /// Inside the new text of an edit: which one, and how many of its tokens are written.
    inside: Option<(usize, usize)>,
    /// First source token copied so far, in the text (or the prompt) the copy is in now.
    from: usize,
    /// First output token (as an index of the source) behind the break of `broke`.
    changed: usize,
    /// A block begins behind the mandatory row: the next pass has no drafts of any kind, which
    /// could go past that place.
    pub(crate) single: bool,
    /// Tokens for the next pass after the mandatory row.
    pub(crate) chain: Vec<Token>,
    /// They are from a text in front of the prompt.
    pub(crate) from_text: bool,
}

impl CopyState {
    /// The texts come first: among equal repetitions the prompt wins, as without them.
    pub(crate) fn new(cfg: &CopyConfig, texts: &[Vec<Token>], prompt: &[Token]) -> Self {
        let mut index = LookupIndex::new(cfg.min_match);
        let mut room = COPY_TEXT_TOKENS;
        let fits = |t: &&Vec<Token>| {
            let left = room.checked_sub(t.len() + 1);
            room = left.unwrap_or(0);
            left.is_some()
        };
        let kept = texts.iter().rev().take_while(fits).count();
        let mut ends = Vec::with_capacity(kept);
        for text in &texts[texts.len() - kept..] {
            index.extend(text);
            ends.push(index.tokens().len());
            index.push(GAP);
        }
        index.extend(prompt);
        Self {
            at: None,
            confirmed: 0,
            carried: 0,
            place: 0,
            since: 0,
            broke: None,
            resumed: false,
            held: 0.0,
            broken: 0.0,
            block: 0,
            won: 0.0,
            passes: 0.0,
            prompt: index.tokens().len(),
            texts: ends,
            index,
            edits: Edits::default(),
            inside: None,
            from: usize::MAX,
            changed: 0,
            single: false,
            chain: Vec::new(),
            from_text: false,
        }
    }

    /// Takes the tokens committed by a pass.
    pub(crate) fn observe(&mut self, cfg: &CopyConfig, tokens: &[Token]) {
        let block = self.settle(tokens.len());
        self.single = false;
        self.chain.clear();
        for &t in tokens {
            let source = self.index.tokens();
            // Without edits this is the next token of the source.
            let next = self
                .at
                .and_then(|at| self.edits.next(source, at, self.inside));
            let chained = self.at.is_some() && self.chained(cfg);
            if !block {
                self.passes += if chained { IN_CHAIN } else { ELSEWHERE };
            }
            // The run breaks. Where that is a line number in the prompt, the same file without
            // them goes on, and the other way round. An edit that was refused breaks nothing.
            if let Some(at) = self.at.filter(|_| self.inside.is_none())
                && next.is_some_and(|step| step.token != t)
                && source.get(at + 1) != Some(&t)
                && let Some(m) = self.other_side(at, t)
            {
                if self.confirmed >= cfg.start || self.resumed {
                    self.held *= KEEP;
                    self.broken = self.broken * KEEP + 1.0;
                }
                (self.at, self.confirmed) = (Some(m.end + 1), m.len + 1);
                self.from = self.copied_from(m.end);
                (self.carried, self.place) = (0, m.end + 1);
                (self.broke, self.resumed) = (None, false);
                self.since += 1;
                self.index.push(t);
                continue;
            }
            match (self.at, next) {
                (Some(at), Some(step)) if step.token == t => {
                    if cfg.edits {
                        self.from = self.copied_from(at);
                        self.edits.followed(source, at, &step);
                    }
                    self.at = Some(step.at);
                    self.inside = step.inside;
                    self.carried += usize::from(chained);
                    self.place += 1;
                    self.since += 1;
                    let counts = (self.confirmed, self.held, self.broken);
                    (self.confirmed, self.held, self.broken) = self.right(cfg, counts);
                }
                // An edit was proposed, and the output went on copying.
                (Some(at), _) if self.inside.is_none() && source.get(at + 1) == Some(&t) => {
                    self.edits.refused(source, at);
                    self.held *= KEEP;
                    self.broken = self.broken * KEEP + 1.0;
                    self.at = Some(at + 1);
                    (self.carried, self.place) = (0, at + 1);
                    self.confirmed = cfg.min_match;
                    self.since += 1;
                    self.resumed = true;
                }
                (Some(at), _) => {
                    let at = self.edits.left(at, self.inside);
                    self.inside = None;
                    if self.confirmed >= cfg.start || self.resumed {
                        self.held *= KEEP;
                        self.broken = self.broken * KEEP + 1.0;
                    }
                    // One wrong guess about the continuation, and the count starts at zero.
                    let long = self.confirmed
                        >= if self.resumed {
                            2 * cfg.min_match
                        } else {
                            cfg.start
                        };
                    self.broke = if long {
                        self.changed = source.len();
                        Some(at + 1)
                    } else {
                        self.broke.filter(|_| !self.resumed)
                    };
                    self.resumed = false;
                    self.at = None;
                    self.carried = 0;
                    self.confirmed = 0;
                    self.since = 0;
                }
                (None, _) => self.since += 1,
            }
            self.index.push(t);
            // Until the run carries a chain, the longest repetition wins; matches never
            // reach back over a wrong token or into the prompt.
            if self.confirmed < cfg.start && self.since >= cfg.min_match {
                if !self.resumed
                    && self.confirmed < cfg.min_match.max(cfg.resume)
                    && let Some(end) = self.behind_the_break(cfg)
                {
                    self.inside = None;
                    if cfg.edits {
                        self.learn(end, cfg.min_match.max(1));
                    }
                    self.at = Some(end);
                    (self.carried, self.place) = (0, end);
                    self.confirmed = cfg.min_match;
                    self.resumed = true;
                    continue;
                }
                let limit = self.since.min(cfg.start.max(cfg.min_match) + 24);
                if self.inside.is_none()
                    && let Some(m) = self.index.longest_match(limit, 8)
                    && m.len > self.confirmed
                {
                    self.resumed &= self.at == Some(m.end);
                    self.at = Some(m.end);
                    (self.carried, self.place) = (0, m.end);
                    self.confirmed = m.len;
                }
            }
        }
    }

    /// For a run that ends at `at` in the prompt: the longest repetition in the texts beside it
    /// of what was written since the last wrong token, if it goes on with `next`. For one in the
    /// texts: the same in the prompt.
    fn other_side(&self, at: usize, next: Token) -> Option<Match> {
        let texts = *self.texts.last()?;
        let source = self.index.tokens();
        let mut found = Vec::new();
        let limit = self.since.min(LONGEST);
        self.index.matches_of(source, limit, PLACES, &mut found);
        found.retain(|m| {
            m.end < self.prompt && (m.end < texts) != (at < texts) && source[m.end + 1] == next
        });
        // The latest of the longest, as everywhere.
        found.into_iter().rev().max_by_key(|m| m.len)
    }

    /// First source token copied, once the copy is at `at`: what lies between two texts, or
    /// between a text and the prompt, was not copied by going from one to the other.
    fn copied_from(&self, at: usize) -> usize {
        let text = |at: usize| self.texts.partition_point(|&end| end < at);
        if text(self.from) == text(at) {
            self.from.min(at)
        } else {
            at
        }
    }

    /// Learns the change between the last break and the `n` newest tokens, which repeat the
    /// source up to `end`.
    fn learn(&mut self, end: usize, n: usize) {
        let source = self.index.tokens();
        let (cut, put) = (end + 1 - n, source.len() - n);
        if let Some(broke) = self.broke
            && broke <= cut
            && self.changed <= put
        {
            let from = self.copied_from(broke.saturating_sub(1));
            let edits = &mut self.edits;
            edits.learn(source, broke..cut, self.changed..put, from);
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
        // Behind the end of a text stands another one.
        let last = self.texts.iter().find(|&&end| broke <= end);
        let last = *last.unwrap_or(&tokens.len());
        // The change ends where the source first repeats what was written since.
        (broke + n - 1..=broke + n + NEAR)
            .take_while(|&end| end + n < tokens.len() && end < last)
            .find(|&end| tokens[end + 1 - n..=end] == *newest)
    }

    /// Whether the run is long enough for chains.
    fn chained(&self, cfg: &CopyConfig) -> bool {
        let start = if self.resumed { cfg.resume } else { cfg.start };
        cfg.rows_from(self.confirmed, start) > 0
    }

    /// Confirmed tokens and the right and wrong predictions after one more right token.
    fn right(&self, cfg: &CopyConfig, (n, held, broken): (usize, f64, f64)) -> (usize, f64, f64) {
        let n = n + 1;
        if n == cfg.start {
            (n, held + cfg.start as f64, broken)
        } else if n > cfg.start || self.resumed {
            (n, held * KEEP + 1.0, broken * KEEP)
        } else {
            (n, held, broken)
        }
    }

    /// Chance that the next copied token is right, by the runs so far.
    fn hold(&self) -> f64 {
        (self.held + 1.0) / (self.held + self.broken + 2.0)
    }

    /// What the blocks won so far, and the passes so far.
    #[cfg(test)]
    pub(crate) fn booked(&self) -> (f64, f64) {
        (self.won, self.passes)
    }

    /// Books the pass that brought `tokens` tokens if it was a block, against the passes of
    /// eight rows that would have brought them. Whether it was one.
    fn settle(&mut self, tokens: usize) -> bool {
        let rows = std::mem::take(&mut self.block);
        if rows == 0 {
            return false;
        }
        let broken = if tokens < rows { BLOCK_BROKEN } else { 0.0 };
        let instead = tokens.div_ceil(8) as f64;
        self.passes += instead;
        self.won += instead - (BLOCK + BLOCK_ROW * rows as f64 + broken);
        true
    }

    /// Rows of the block that may begin once `ahead` more tokens were right, with at most `most`
    /// rows; 0: none. Computed as [`CopyState::observe`] will, so that it does not matter where
    /// the passes in front of it end.
    fn block_after(&self, cfg: &CopyConfig, ahead: usize, most: usize) -> usize {
        if !self.chained(cfg) || self.carried + ahead < SETTLED {
            return 0;
        }
        let mut counts = (self.confirmed, self.held, self.broken);
        for _ in 0..ahead {
            counts = self.right(cfg, counts);
        }
        let (confirmed, held, broken) = counts;
        let hold = (held + 1.0) / (held + broken + 2.0);
        // What the block may lose: what the blocks won, and a small part of all passes of this
        // text. How long it will be is taken from what is left of the source.
        let text = self.texts.iter().find(|&&end| self.at < Some(end));
        let end = *text.unwrap_or(&self.prompt);
        let left = end.saturating_sub(self.place + ahead);
        // A chain ends with its text: no block where that is too close. Counted like the rest by
        // the tokens of the run, which are the same wherever the passes end.
        if text.is_some() && left < BLOCKS[0] {
            return 0;
        }
        let passes = self.passes + ahead as f64 * IN_CHAIN;
        let purse = self.won + LOSS + LOSS_SHARE * (passes + left as f64 / 8.0);
        cfg.block_rows(confirmed, hold, purse, most)
    }

    /// Rows of a chain of at most `rows` that ends at the first token that allows a block,
    /// however many rows the times of the passes have made it.
    fn short_of_block(&self, cfg: &CopyConfig, budget: usize, rows: usize) -> usize {
        let block = |ahead: usize| match (budget + 1).checked_sub(ahead) {
            Some(most) => self.block_after(cfg, ahead, most),
            None => 0,
        };
        (1..rows).find(|&k| block(k) > 0).unwrap_or(rows)
    }

    /// Cuts the planned chain to `len` tokens. A block is booked by the rows it still has; below
    /// the smallest one the chain takes the write path: with no more rows than that has, and no
    /// block is booked.
    pub(crate) fn cut(&mut self, cfg: &CopyConfig, len: usize) {
        self.chain.truncate(len);
        if !self.is_block() {
            return;
        }
        self.block = self.chain.len() + 1;
        if self.block < BLOCKS[0] {
            self.block = 0;
            let most = cfg.max_rows.max(cfg.wide_rows);
            self.chain.truncate(most.saturating_sub(1));
        }
    }

    /// Whether the planned chain is a block.
    pub(crate) fn is_block(&self) -> bool {
        self.block > 0
    }

    /// Prepares the chain of the next pass, at most `budget` tokens. `price`: what a pass of
    /// [`CopyConfig::wide_rows`] costs in passes of [`CopyConfig::max_rows`].
    pub(crate) fn plan(&mut self, cfg: &CopyConfig, budget: usize, price: f64) {
        self.block = 0;
        self.single = false;
        self.chain.clear();
        let Some(at) = self.at else { return };
        self.from_text = self.texts.last().is_some_and(|&end| at < end);
        let start = if self.resumed { cfg.resume } else { cfg.start };
        let rows = cfg.rows_from(self.confirmed, start);
        let wide = self.confirmed >= cfg.wide_rows && cfg.wide_pays(self.hold(), price);
        let rows = if rows > 0 && wide {
            cfg.wide_rows
        } else {
            rows
        };
        // A block begins at the first token that allows one.
        let mut short = self.short_of_block(cfg, budget, rows);
        let block = self.block_after(cfg, 0, budget + 1);
        let len = block.max(short).saturating_sub(1).min(budget);
        // Only a chain that comes to an edit differs from the continuation of the source.
        let (mut place, mut edited) = ((at, self.inside), self.inside.is_some());
        while cfg.edits && self.chain.len() < len {
            let source = self.index.tokens();
            let Some(step) = self.edits.next(source, place.0, place.1) else {
                break;
            };
            edited |= step.inside.is_some() || step.at != place.0 + 1;
            self.chain.push(step.token);
            place = (step.at, step.inside);
        }
        if len > 0 && !edited {
            self.chain.clear();
            let from = Match {
                end: at,
                len: self.confirmed,
            };
            self.index.continuation(from, len, &mut self.chain);
        }
        let end = self.chain.iter().position(|&t| t == GAP);
        self.chain.truncate(end.unwrap_or(usize::MAX));
        // The source ended early: too short for a block, too long for a pass.
        if block > 0 && self.chain.len() + 1 < BLOCKS[0] {
            if end.is_some() {
                // Edits have made the rest of the text shorter than the tokens of the run say.
                // The next place for a block is counted from here, whatever the passes cost.
                self.carried = 0;
                short = self.short_of_block(cfg, budget, rows);
            }
            self.chain.truncate(short.saturating_sub(1));
        } else if block > 0 {
            self.block = self.chain.len() + 1;
        }
        self.single = self.chain.is_empty() && short == 1 && end.is_none();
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

    /// Eight rows where copies hold long enough for their price, four elsewhere, and never
    /// eight where they cost as much as two passes of four.
    #[test]
    fn wide_chains_have_to_pay() {
        let cfg = CopyConfig::up_to(8);
        assert_eq!((cfg.max_rows, cfg.wide_rows), (4, 8));
        assert_eq!((cfg.most_rows(1), cfg.most_rows(2)), (8, 4));
        assert_eq!(CopyConfig::up_to(4), CopyConfig::rows(4));
        assert_eq!(CopyConfig::up_to(0), CopyConfig::rows(0));
        // Twice the rows bring 1 + hold^4 times the tokens.
        for (hold, price, pays) in [
            (0.97, 1.85, true),
            (0.95, 1.85, false),
            (0.95, 1.80, true),
            (1.0, 2.0, false),
            (1.0, 1.99, true),
        ] {
            assert_eq!(cfg.wide_pays(hold, price), pays, "{hold} {price}");
        }
        let prompt: Vec<Token> = (100..1100).collect();
        // Copies `runs` pieces of `run` tokens with one changed token between them.
        let after = |run: usize, runs: usize, price: f64| {
            let mut s = CopyState::new(&cfg, &[], &prompt);
            for k in 0..runs {
                let from = k * (run + 1);
                s.observe(&cfg, &prompt[from..from + run]);
                s.observe(&cfg, &[9000 + k as Token]);
            }
            let from = runs * (run + 1);
            s.observe(&cfg, &prompt[from..from + 12]);
            s.plan(&cfg, 99, price);
            s.chain.len() + 1
        };
        assert_eq!(after(80, 6, 1.8), 8);
        assert_eq!(after(14, 20, 1.8), 4);
        assert_eq!(after(80, 6, 2.0), 4);
        // The first copy has to hold for a while; without the wide chain it never matters.
        assert_eq!(after(14, 0, 1.8), 4);
        let mut s = CopyState::new(&cfg, &[], &prompt);
        s.observe(&cfg, &prompt[..60]);
        s.plan(&cfg, 99, 1.8);
        assert_eq!(s.chain, prompt[60..67]);
        s.plan(&cfg, 5, 1.8);
        assert_eq!(s.chain, prompt[60..65]);
        let plain = CopyConfig::rows(4);
        s.plan(&plain, 99, 1.0);
        assert_eq!(s.chain.len(), 3);
    }

    /// A renamed word breaks the first chain only; with the switch off it breaks every one.
    #[test]
    fn a_repeated_edit_keeps_the_chain() {
        // Ten sentences of 20 tokens, each with the word 7 in the middle.
        let line = |i: Token| (0..20).map(move |k| if k == 10 { 7 } else { 100 * (i + 1) + k });
        let prompt: Vec<Token> = (0..10).flat_map(line).collect();
        let output: Vec<Token> = prompt
            .iter()
            .flat_map(|&t| if t == 7 { vec![8, 9] } else { vec![t] })
            .collect();
        let accepted = |edits: bool| {
            let cfg = CopyConfig {
                edits,
                ..CopyConfig::rows(4)
            };
            let mut s = CopyState::new(&cfg, &[], &prompt);
            let (mut at, mut rows, mut passes) = (0, 0, 0);
            while at < output.len() {
                s.plan(&cfg, output.len() - at - 1, 2.0);
                let right = s
                    .chain
                    .iter()
                    .zip(&output[at..])
                    .take_while(|(a, b)| a == b);
                let n = right.count() + 1;
                rows += n - 1;
                passes += 1;
                let new = output[at..(at + n).min(output.len())].to_vec();
                s.observe(&cfg, &new);
                at += n;
            }
            (rows, passes)
        };
        let (plain, edited) = (accepted(false), accepted(true));
        assert!(
            edited.0 > plain.0 && edited.1 + 10 < plain.1,
            "{plain:?} {edited:?}"
        );
    }

    /// Where blocks begin and how long they are does not depend on the times of the passes.
    #[test]
    fn blocks_depend_on_the_tokens_alone() {
        let prompt: Vec<Token> = (100..2100).collect();
        let mut output = prompt.clone();
        for at in [150, 163, 400, 900, 931] {
            output[at] = 9;
        }
        let blocks = |wide_rows: usize, price: f64, most: usize| {
            let cfg = CopyConfig {
                blocks: most,
                wide_rows,
                ..CopyConfig::rows(4)
            };
            let mut s = CopyState::new(&cfg, &[], &prompt);
            let (mut at, mut seen) = (0, Vec::new());
            while at < output.len() {
                s.plan(&cfg, output.len() - at - 1, price);
                let rows = s.chain.len() + 1;
                assert!(rows <= 8 || BLOCKS.contains(&rows) || rows > 32, "{rows}");
                if rows >= BLOCKS[0] {
                    seen.push((at, rows));
                }
                let right = s
                    .chain
                    .iter()
                    .zip(&output[at..])
                    .take_while(|(a, b)| a == b);
                let n = (right.count() + 1).min(output.len() - at);
                s.observe(&cfg, &output[at..at + n]);
                at += n;
            }
            seen
        };
        let first = blocks(8, 1.2, 128);
        assert!(
            first.len() > 10 && first.iter().any(|b| b.1 == 128),
            "{first:?}"
        );
        assert_eq!(first, blocks(8, 5.0, 128));
        assert_eq!(first, blocks(0, 1.0, 128));
        assert!(blocks(8, 1.2, 0).is_empty());
    }

    /// The same for many texts, with names that change and changes that are learned, whatever the
    /// passes have cost at each moment and however many drafts were right between the chains.
    #[test]
    fn times_that_change_move_no_block() {
        let mut seed = 7u64;
        let mut random = move |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (mut moved, mut all) = (0, 0);
        for text in 0..200 {
            let prompt: Vec<Token> = (0..1500).map(|_| 100 + random(400) as Token).collect();
            let mut output = prompt.clone();
            let mean = [15, 40, 90, 250][text % 4];
            for (i, t) in output.iter_mut().enumerate() {
                if random(mean) == 0 {
                    *t = 7 + (i % 2) as Token;
                }
            }
            let cfg = CopyConfig {
                blocks: 128,
                edits: text % 2 == 1,
                ..CopyConfig::up_to(8)
            };
            let mut blocks = |prices: [f64; 2]| {
                let mut s = CopyState::new(&cfg, &[], &prompt);
                let (mut at, mut seen) = (0, Vec::new());
                while at < output.len() {
                    let price = prices[random(2) as usize];
                    s.plan(&cfg, output.len() - at - 1, price);
                    if s.block > 0 {
                        seen.push((at, s.block));
                    }
                    let pairs = s.chain.iter().zip(&output[at..]);
                    let right = pairs.take_while(|(a, b)| a == b).count();
                    // Without a chain a pass has drafts, whose number can depend on times too.
                    let drafts = if s.chain.is_empty() && !s.single {
                        random(3) as usize
                    } else {
                        0
                    };
                    let n = (right + 1 + drafts).min(output.len() - at);
                    s.observe(&cfg, &output[at..at + n]);
                    at += n;
                }
                seen
            };
            let first = blocks([1.2, 1.2]);
            all += first.len();
            for prices in [[5.0, 5.0], [1.2, 5.0]] {
                moved += usize::from(blocks(prices) != first);
            }
        }
        assert!(all > 1000, "{all} blocks");
        assert_eq!(moved, 0, "of 400 runs, {all} blocks");
    }

    /// Blocks that keep breaking stop before they cost more than the text may lose; what blocks
    /// won before pays for later ones.
    #[test]
    fn blocks_that_break_stop() {
        let cfg = CopyConfig {
            blocks: 128,
            ..CopyConfig::up_to(8)
        };
        let source: Vec<Token> = (100..4100).collect();
        // Every block ends at its `right`-th token; between them the copy runs on.
        let run = |right: usize| {
            let mut s = CopyState::new(&cfg, &[], &source);
            let (mut at, mut blocks, mut worst) = (0, 0, 0f64);
            while at < source.len() - 200 {
                let rows = s.chain.len() + 1;
                let mut got: Vec<Token> = source[at..at + rows].to_vec();
                if rows >= BLOCKS[0] {
                    blocks += 1;
                    got.truncate(right.min(rows));
                    if right < rows {
                        got[right - 1] = 7;
                    }
                }
                at += got.len();
                s.observe(&cfg, &got);
                worst = worst.min(s.won);
                s.plan(&cfg, source.len() - at, 1.2);
            }
            (blocks, worst, s.passes)
        };
        let (few, lost, passes) = run(2);
        let (many, _, _) = run(128);
        assert!(few >= 1 && few < many, "{few} {many}");
        assert!(
            -lost <= LOSS + LOSS_SHARE * (passes + 500.0) + 1.0,
            "{lost}"
        );
        assert!(many > 25, "{many}");
    }

    #[test]
    fn a_wrong_token_ends_the_run() {
        let cfg = CopyConfig {
            resume: 8,
            ..CopyConfig::rows(64)
        };
        let prompt: Vec<Token> = (100..200).collect();
        let mut s = CopyState::new(&cfg, &[], &prompt);
        s.observe(&cfg, &prompt[20..27]);
        s.plan(&cfg, 99, 2.0);
        assert!(s.chain.is_empty(), "seven tokens are not enough");
        s.observe(&cfg, &prompt[27..28]);
        s.plan(&cfg, 99, 2.0);
        assert_eq!(s.chain, prompt[28..35]);
        s.plan(&cfg, 3, 2.0);
        assert_eq!(s.chain, prompt[28..31]);
        s.observe(&cfg, &prompt[28..36]);
        s.plan(&cfg, 99, 2.0);
        assert_eq!(s.chain, prompt[36..51]);
        // One other token, then the copy goes on: the count starts again.
        s.observe(&cfg, &[7]);
        s.plan(&cfg, 99, 2.0);
        assert!(s.chain.is_empty());
        s.observe(&cfg, &prompt[37..44]);
        s.plan(&cfg, 99, 2.0);
        assert!(s.chain.is_empty());
        s.observe(&cfg, &prompt[44..45]);
        s.plan(&cfg, 99, 2.0);
        assert_eq!(s.chain, prompt[45..52]);
    }

    /// Behind a changed word the copy goes on after three tokens, behind an inserted part
    /// too; a wrong guess about the continuation is made once.
    #[test]
    fn a_run_goes_on_behind_a_change() {
        let cfg = CopyConfig::rows(4);
        let prompt: Vec<Token> = (100..300).collect();
        let run = |written: &[Token], cfg: &CopyConfig| {
            let mut s = CopyState::new(cfg, &[], &prompt);
            s.observe(cfg, written);
            s.plan(cfg, 99, 2.0);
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

    /// A chain ends where its text ends, blocks too, and what follows is not taken for the
    /// same text behind a change.
    #[test]
    fn a_chain_ends_with_its_text() {
        let texts: [Vec<Token>; 2] = [(1000..3000).collect(), (3000..5000).collect()];
        let prompt: Vec<Token> = (5000..7000).collect();
        for blocks in [0, 128] {
            let cfg = CopyConfig {
                blocks,
                edits: true,
                ..CopyConfig::up_to(8)
            };
            for text in &texts {
                let mut s = CopyState::new(&cfg, &texts, &prompt);
                let mut longest = 0;
                let mut at = 0;
                while at < text.len() {
                    // All of a chain is right, and the token behind it.
                    let n = (s.chain.len() + 1).min(text.len() - at);
                    s.observe(&cfg, &text[at..at + n]);
                    at += n;
                    s.plan(&cfg, 999, 1.2);
                    assert!(text[at..].starts_with(&s.chain), "{:?}", s.chain);
                    assert!(s.block == 0 || s.block == s.chain.len() + 1);
                    longest = longest.max(s.chain.len() + 1);
                }
                assert_eq!(longest > 8, blocks > 0, "{longest}");
                assert!(!s.single, "nothing begins behind the end");
                let next = if text[0] == 1000 { &texts[1] } else { &prompt };
                // The first one ends the run, eight more begin another.
                for t in &next[..8] {
                    s.observe(&cfg, &[*t]);
                    s.plan(&cfg, 999, 1.2);
                    assert!(s.chain.is_empty(), "{:?}", s.chain);
                }
                s.observe(&cfg, &next[8..9]);
                s.plan(&cfg, 999, 1.2);
                assert!(next[9..].starts_with(&s.chain) && !s.chain.is_empty());
            }
        }
    }

    /// The times move no block with texts beside the prompt either: the output goes from one to
    /// another in the middle and at their ends, and renames words to shorter and longer ones.
    #[test]
    fn times_that_change_move_no_block_in_texts() {
        let mut seed = 11u64;
        let mut random = move |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let (mut moved, mut all, mut in_texts) = (0, 0, 0);
        for run in 0..300 {
            // Words of up to nine tokens stand between tokens of their own; new ones can be longer.
            let old: Vec<usize> = (0..3).map(|_| random(10)).collect();
            let new: Vec<usize> = (0..3).map(|_| random([10, 45][run % 2])).collect();
            let every = [12, 30, 70][run % 3];
            let (mut views, mut outputs) = (Vec::new(), Vec::new());
            for v in 0..4 {
                let (mut view, mut output) = (Vec::new(), Vec::new());
                for i in 0..300 + random(500) {
                    if random(every) == 0 {
                        let w = random(3);
                        let word = |first: usize, n: usize| {
                            (0..n).map(move |k| (first * (w + 1) + k) as Token)
                        };
                        view.extend(word(10, old[w]));
                        // Now and then the old word stays.
                        if random(6) == 0 {
                            output.extend(word(10, old[w]));
                        } else {
                            output.extend(word(50, new[w]));
                        }
                    }
                    // Every second view repeats the one in front of it.
                    let own = (1000 * (1 + v / 2) + i) as Token;
                    view.push(own);
                    output.push(own);
                }
                views.push(view);
                outputs.push(output);
            }
            let prompt = views.pop().unwrap();
            let mut output = Vec::new();
            for _ in 0..6 {
                let from = &outputs[random(4)];
                let start = random(from.len() / 2);
                let end = [from.len(), start + random(from.len() - start)][random(2)];
                output.extend(&from[start..end]);
            }
            let cfg = CopyConfig {
                blocks: 128,
                edits: run % 4 > 0,
                ..CopyConfig::up_to(8)
            };
            let mut blocks = |prices: [f64; 2]| {
                let mut s = CopyState::new(&cfg, &views, &prompt);
                let (mut at, mut seen, mut texts) = (0, Vec::new(), 0);
                while at < output.len() {
                    s.plan(&cfg, output.len() - at - 1, prices[random(2)]);
                    assert!(!s.chain.contains(&GAP));
                    if s.block > 0 {
                        assert!(s.block >= BLOCKS[0] && s.block == s.chain.len() + 1);
                        seen.push((at, s.block));
                        texts += usize::from(s.from_text);
                    }
                    let pairs = s.chain.iter().zip(&output[at..]);
                    let right = pairs.take_while(|(a, b)| a == b).count();
                    let drafts = if s.chain.is_empty() && !s.single {
                        random(3)
                    } else {
                        0
                    };
                    let n = (right + 1 + drafts).min(output.len() - at);
                    s.observe(&cfg, &output[at..at + n]);
                    at += n;
                }
                (seen, texts)
            };
            let (first, texts) = blocks([1.2, 1.2]);
            all += first.len();
            in_texts += texts;
            for prices in [[5.0, 5.0], [1.2, 5.0]] {
                moved += usize::from(blocks(prices).0 != first);
            }
        }
        assert!(in_texts > 500 && all > 2 * in_texts, "{in_texts} of {all}");
        assert_eq!(moved, 0, "of 600 runs, {all} blocks");
    }

    /// A run that begins close to the end of a text has the same chains with blocks as without:
    /// none is cut short for a block that has no room.
    #[test]
    fn no_chain_waits_for_a_block_that_has_no_room() {
        let text: Vec<Token> = (1000..2000).collect();
        for left in 12..BLOCKS[0] {
            for (wrong, rows) in (0..left).flat_map(|w| [(w, 8), (w, 6)]) {
                let mut output = text[text.len() - left..].to_vec();
                output[wrong] = 7;
                let chains = [0, 128].map(|blocks| {
                    let cfg = CopyConfig {
                        blocks,
                        ..CopyConfig::up_to(rows)
                    };
                    let mut s = CopyState::new(&cfg, std::slice::from_ref(&text), &[1, 2, 3]);
                    // Blocks have won before, and copies have held.
                    (s.won, s.held) = (50.0, 90.0);
                    let (mut at, mut seen) = (0, Vec::new());
                    while at < output.len() {
                        s.plan(&cfg, 999, 1.2);
                        let pairs = s.chain.iter().zip(&output[at..]);
                        let right = pairs.take_while(|(a, b)| a == b).count();
                        seen.push((at, s.chain.clone(), s.single));
                        let n = (right + 1).min(output.len() - at);
                        s.observe(&cfg, &output[at..at + n]);
                        at += n;
                    }
                    seen
                });
                assert_eq!(chains[0], chains[1], "{left} left, wrong at {wrong}");
            }
        }
    }

    /// Too little of a text is left for a block: the short chains go on to its end, also where
    /// changes have made the output shorter or longer than the source.
    #[test]
    fn short_chains_go_on_to_the_end_of_a_text() {
        // Every 40 tokens `cut` of them become `put`.
        for (cut, put) in [(0, 0), (1, 1), (9, 1), (1, 9)] {
            // Long enough that blocks have won before the end.
            for len in 900..1100 {
                let (mut text, mut output) = (Vec::new(), Vec::new());
                for i in 0..len {
                    if cut > 0 && i % 40 == 20 {
                        text.extend((0..cut).map(|k| 10 + k));
                        output.extend((0..put).map(|k| 30 + k));
                    }
                    text.push(1000 + i);
                    output.push(1000 + i);
                }
                let (mut passes, mut seen) = (Vec::new(), 0);
                for blocks in [0, 128] {
                    let cfg = CopyConfig {
                        blocks,
                        edits: true,
                        ..CopyConfig::up_to(8)
                    };
                    let mut s = CopyState::new(&cfg, std::slice::from_ref(&text), &[1, 2, 3]);
                    let (mut at, mut last) = (0, 0);
                    while at < output.len() {
                        s.plan(&cfg, 999, 1.2);
                        seen += usize::from(s.block > 0);
                        // What is too short for a block takes the write path, which has eight rows.
                        assert!(s.block > 0 || s.chain.len() < 8, "{} tokens", s.chain.len());
                        // Where the tokens of the run count the source, no chain is left out.
                        let near = (2..BLOCKS[0]).contains(&(output.len() - at));
                        assert!(
                            cut != put || !near || !s.chain.is_empty(),
                            "no chain at {at} of {len} tokens, {cut} to {put}"
                        );
                        let pairs = s.chain.iter().zip(&output[at..]);
                        let right = pairs.take_while(|(a, b)| a == b).count();
                        let n = (right + 1).min(output.len() - at);
                        s.observe(&cfg, &output[at..at + n]);
                        at += n;
                        last += usize::from(at + 31 > output.len());
                    }
                    passes.push(last);
                }
                assert!(seen > 0, "no block in {len} tokens, {cut} to {put}");
                // One pass more may be needed, to where a block could have begun.
                assert!(
                    passes[1] <= passes[0] + 1,
                    "{passes:?} passes for the end of {len} tokens, {cut} to {put}"
                );
            }
        }
    }

    /// The newest texts stay, whole; what does not fit is left out, with all in front of it.
    #[test]
    fn the_texts_are_bounded() {
        let cfg = CopyConfig::rows(4);
        let text = |first: Token, n: usize| -> Vec<Token> { (first..).take(n).collect() };
        let kept = |texts: &[Vec<Token>]| {
            let s = CopyState::new(&cfg, texts, &[1, 2, 3]);
            assert!(s.index.tokens().len() <= COPY_TEXT_TOKENS + 3);
            assert_eq!(s.prompt, s.index.tokens().len());
            assert!(s.index.tokens().ends_with(&[1, 2, 3]));
            s.texts.len()
        };
        let small = text(5, 10);
        assert_eq!(kept(&[]), 0);
        assert_eq!(kept(&[text(5, COPY_TEXT_TOKENS - 1)]), 1);
        assert_eq!(kept(&[text(5, COPY_TEXT_TOKENS)]), 0);
        assert_eq!(kept(&[small.clone(), text(5, COPY_TEXT_TOKENS - 1)]), 1);
        let large = text(5, COPY_TEXT_TOKENS);
        assert_eq!(kept(&[small.clone(), large, small.clone()]), 1);
        assert_eq!(kept(&[small.clone(), small]), 2);
    }

    #[test]
    fn a_text_without_repetition_gets_no_chain() {
        let cfg = CopyConfig::rows(8);
        let mut s = CopyState::new(&cfg, &[], &[1, 2, 3]);
        for t in 10..500 {
            s.observe(&cfg, &[t]);
            s.plan(&cfg, 99, 2.0);
            assert!(s.chain.is_empty());
        }
    }
}
