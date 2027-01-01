//! Whose drafts are worth their time while several conversations write, by what this machine was
//! seen to take ([`crate::Gate::set_draft_probes`]).
//!
//! [`crate::DriverConfig::by_cost`] plans with a table until a pass was computed. A row count that
//! the table holds for too dear is never computed, so the table is never corrected. It also
//! decides for every conversation by itself and for the most tokens of all together, so that one
//! of them can be left behind for long while the others draft.
//!
//! Here passes with drafts are tried a few times if they could pay at all. Who drafts follows
//! from the last drafts of every conversation, played against the measured times, and a token
//! less for one counts for more than a token more for another.

use std::collections::VecDeque;

/// Most conversations these decisions were tested with; with more, the rule without probes holds.
pub(crate) const MOST: usize = 4;

/// Drafts of a conversation that are remembered and played against the times.
const WINDOW: usize = 32;

/// Drafts of a conversation that have to be known before anybody is left out.
const FIRST: usize = 2;

/// Weight of each one's own tokens against those of all together. Above one: among two plans
/// with the same tokens the more even one wins, even if it has a few less.
const EVEN: f64 = 2.0;

/// How much better, as a share of the speed, drafts must be than none.
const MARGIN: f64 = 0.02;

/// How much better a plan that leaves somebody out must be.
const LEAVE_OUT: f64 = 0.03;

/// Share of the time that may go into drafts of those left out, to see whether they got better.
const LOOK: f64 = 0.001;

/// Passes in front of the first try, and between two tries.
const SOON: u32 = 4;
const EVERY: u32 = 16;

/// Times after which a row count is known, and tries after which it is given up.
const ENOUGH: u64 = 2;
const TRIES: u32 = 4;

/// Passes after which the time of a row count may be that of a slow spell that is over. Doubles
/// with every try that finds it unchanged.
const AGAIN: u32 = 256;

/// A time so far below the known one is a new level, not noise.
const LEVEL: f64 = 0.88;

/// What is known about passes of one row count, or about draft steps of so many conversations.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Times {
    seen: u64,
    mean: f64,
    tries: u32,
    /// Passes since the last one of this kind.
    missed: u32,
    again: u32,
}

impl Times {
    fn learn(&mut self, seconds: f64) {
        self.missed = 0;
        if self.seen == 0 || seconds < LEVEL * self.mean {
            (self.seen, self.mean) = (1, seconds);
            (self.tries, self.again) = (self.tries.min(1), 0);
            return;
        }
        // The first use of a program takes longer than every later one: of few times the least.
        self.mean = match self.seen {
            ..4 => self.mean.min(seconds),
            _ => self.mean + 0.1 * (seconds - self.mean),
        };
        self.seen += 1;
    }

    pub(crate) fn seconds(&self) -> Option<f64> {
        (self.seen > 0).then_some(self.mean)
    }
}

fn at(list: &mut Vec<Times>, n: usize) -> &mut Times {
    if list.len() < n {
        list.resize(n, Times::default());
    }
    &mut list[n - 1]
}

/// How likely each of the last drafts of a conversation was right, before its row was chosen.
#[derive(Debug, Clone, Default)]
pub(crate) struct Offers(VecDeque<f64>);

impl Offers {
    pub(crate) fn add(&mut self, p: f64) {
        if p.is_finite() {
            self.0.truncate(WINDOW - 1);
            self.0.push_front(p);
        }
    }

    fn mean(&self) -> f64 {
        self.0.iter().sum::<f64>() / self.0.len().max(1) as f64
    }
}

/// Who is asked for a draft for the next pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Plan {
    pub(crate) ask: Vec<bool>,
    /// The pass computes all these drafts, whether or not they seem to pay: its time is wanted.
    pub(crate) probe: bool,
}

/// State of the draft probes.
#[derive(Debug, Clone, Default)]
pub(crate) struct Beside {
    /// By rows of a pass.
    passes: Vec<Times>,
    /// By conversations in one draft step.
    steps: Vec<Times>,
    since: u32,
    /// Seconds that may still go into drafts of those left out.
    spare: f64,
}

impl Beside {
    pub(crate) fn learn_pass(&mut self, rows: usize, seconds: f64) {
        at(&mut self.passes, rows).learn(seconds);
        self.spare += LOOK * seconds;
    }

    pub(crate) fn learn_step(&mut self, drafts: usize, seconds: f64) {
        at(&mut self.steps, drafts).learn(seconds);
    }

    /// Measured seconds of a pass of `rows` rows, if there was one.
    pub(crate) fn pass_seconds(&self, rows: usize) -> Option<f64> {
        self.passes.get(rows - 1).and_then(Times::seconds)
    }

    /// How far passes of about `rows` rows are from a table: a wide pass that is dear says little
    /// about a narrow one, so only the nearest row counts on both sides are asked.
    pub(crate) fn level(&self, rows: usize, table: impl Fn(usize) -> f64) -> f64 {
        let ratio = |r: usize| self.pass_seconds(r).map(|s| (r as f64, s / table(r)));
        let below = (1..=rows).rev().find_map(ratio);
        let above = (rows + 1..=self.passes.len()).find_map(ratio);
        match (below, above) {
            (Some((a, x)), Some((b, y))) => x + (y - x) * (rows as f64 - a) / (b - a),
            (Some((_, x)), None) | (None, Some((_, x))) => x,
            (None, None) => 1.0,
        }
    }

    /// Seconds of a draft step of `drafts` conversations; `each`: of one, before any was seen.
    fn step_seconds(&self, drafts: usize, each: f64) -> f64 {
        let own = |k: usize| self.steps.get(k - 1).and_then(Times::seconds);
        let share = |k: usize| own(k).map(|s| s * drafts as f64 / k as f64);
        (1..=self.steps.len())
            .filter(|&k| drafts > 0 && own(k).is_some())
            .min_by_key(|k| k.abs_diff(drafts))
            .and_then(share)
            .unwrap_or(each * drafts as f64)
    }

    /// Plans the drafts beside the mandatory rows of all `offers`, at most `room`. `may`: who has
    /// drafts at all. `pass`: seconds by rows as expected now; `each`: of one draft step.
    /// `held`: no try now.
    pub(crate) fn plan(
        &mut self,
        offers: &[&Offers],
        may: &[bool],
        room: usize,
        held: bool,
        pass: &dyn Fn(usize) -> f64,
        each: f64,
    ) -> Plan {
        let n = offers.len();
        let mut order: Vec<usize> = (0..n).filter(|&i| may[i]).collect();
        order.sort_by(|&a, &b| offers[b].mean().total_cmp(&offers[a].mean()));
        order.truncate(room);
        let most = order.len();
        self.since = self.since.saturating_add(1);
        for times in &mut self.passes {
            times.missed = times.missed.saturating_add(1);
        }
        let plan = |k: usize, probe| {
            let mut ask = vec![false; n];
            order[..k].iter().for_each(|&i| ask[i] = true);
            Plan { ask, probe }
        };
        if most == 0 || order.iter().any(|&i| offers[i].0.len() < FIRST) {
            return plan(most, false);
        }
        let worth = |k: usize, pass: &dyn Fn(usize) -> f64| {
            let left_out = if k < most { LEAVE_OUT } else { 0.0 };
            worth(offers, &order[..k], pass, self.step_seconds(k, each)) - left_out
        };
        let none = worth(0, pass) + LEAVE_OUT + MARGIN;
        let (mut best, mut chosen) = (none, 0);
        for k in 1..=most {
            let w = worth(k, pass);
            if w > best {
                (best, chosen) = (w, k);
            }
        }

        let tried = self.passes.iter().skip(n).any(|t| t.tries > 0);
        if !held && self.since >= if tried { EVERY } else { SOON } {
            // At best a further row costs what those so far did, or nearly.
            let row = 0.8 * ((pass(n) - pass(1)) / (n.max(2) - 1) as f64).max(0.0);
            let (mut hope, mut next) = (best + if chosen > 0 { 0.01 } else { 0.005 }, 0);
            for k in 1..=most {
                let times = self.passes.get(n + k - 1).copied().unwrap_or_default();
                let old = times.missed >= AGAIN << times.again.min(4);
                if !old && (times.seen >= ENOUGH || times.tries >= TRIES) {
                    continue;
                }
                let low = |r: usize| match self.pass_seconds(r) {
                    _ if r <= n => pass(r),
                    Some(own) if !old => 0.93 * own,
                    _ => pass(r).min(pass(n) + row * (r - n) as f64),
                };
                let w = worth(k, &low);
                if w > hope {
                    (hope, next) = (w, k);
                }
            }
            if next > 0 {
                self.since = 0;
                let times = at(&mut self.passes, n + next);
                times.again += u32::from(times.seen >= ENOUGH || times.tries >= TRIES);
                times.tries += 1;
                times.missed = 0;
                return plan(next, true);
            }
        }

        let more = self.step_seconds(most, each) - self.step_seconds(chosen, each);
        if chosen < most && self.spare >= more {
            self.spare = 0.0;
            return plan(most, false);
        }
        self.spare = self.spare.min(more.max(0.0));
        plan(chosen, false)
    }
}

/// What it is worth to ask `who` for drafts in a step of `step` seconds, as the logarithm of a
/// speed: the last drafts are played, each time with the rows that would be chosen.
fn worth(offers: &[&Offers], who: &[usize], pass: &dyn Fn(usize) -> f64, step: f64) -> f64 {
    let n = offers.len();
    let mut tokens = vec![1.0; n];
    let mut seconds = 0.0;
    let mut drafts: Vec<(f64, usize)> = Vec::with_capacity(who.len());
    for round in 0..WINDOW {
        drafts.clear();
        drafts.extend(who.iter().map(|&i| {
            let last = &offers[i].0;
            (last[round % last.len()], i)
        }));
        drafts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut sum, mut best, mut rows) = (n as f64, n as f64 / pass(n), 0);
        for (k, draft) in drafts.iter().enumerate() {
            sum += draft.0;
            let rate = sum / pass(n + k + 1);
            if rate > best {
                (best, rows) = (rate, k + 1);
            }
        }
        for draft in &drafts[..rows] {
            tokens[draft.1] += draft.0 / WINDOW as f64;
        }
        seconds += (pass(n + rows) + step) / WINDOW as f64;
    }
    let all = (tokens.iter().sum::<f64>() / n as f64).ln();
    let each = tokens.iter().map(|t| t.ln()).sum::<f64>() / n as f64;
    all + EVEN * (each - all) - seconds.ln()
}
