//! Fold already qualified, adjacent command lists; no dispatch is retiled.
use super::{HeadChoice, KernelTuning, PassOptions, PassOutput, RowRequest, SampleSpec, VkBackend};
use crate::error::{Error, Result};
use crate::seq::{Plan, Planned};

const LIMIT: f64 = 0.099;
/// Counts of rows a folded plan can be proved for: every row stage of the write path.
const FOLDS: [u32; 5] = [1, 2, 3, 4, 8];

/// A recipe is admitted with three times its worst rehearsal below the limit. In use
/// it stays while twice the last time is below it, the growth rule of every other
/// submission; single slow passes of a shared device do not end it.
pub(super) fn retires(seconds: f64) -> bool {
    2. * seconds >= LIMIT
}

// Conservatively sum the worse observation of each child, not the better pair.
fn peaks(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if n == 0
        || a.len() != n
        || b.len() != n
        || a.iter().chain(b).any(|&v| !(v > 0. && 2. * v < LIMIT))
    {
        return None;
    }
    Some(a.iter().zip(b).map(|(&x, &y)| x.max(y)).collect())
}
/// Which neighbors the next plan joins, from the worst time of each submission.
fn groups(cost: &[f64]) -> Vec<std::ops::Range<usize>> {
    let n = cost.len();
    // Leave the heavier end alone if there is an odd list. In particular
    // avoid a tiny tail for the two final halves.
    let solo = if n.is_multiple_of(2) {
        n
    } else if cost[0] >= cost[n - 1] {
        0
    } else {
        n - 1
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        // Six two-row slices: first 2+1 | 1+2, then 3 | 3. Pairing all six
        // immediately would produce a 4 | 2 rehearsal, not two halves.
        let size = if i != solo && !(n == 6 && (i == 2 || i == 3)) {
            2
        } else {
            1
        };
        out.push(i..i + size);
        i += size;
    }
    out
}
fn fold(p: &Plan, a: &[f64], b: &[f64]) -> Option<Plan> {
    let n = p.submissions.len();
    let cost = peaks(n, a, b)?;
    if n < 2 || p.submissions.iter().any(Vec::is_empty) {
        return None;
    }
    let mut next = Plan {
        submissions: Vec::new(),
        slots: p.slots.clone(),
        est_seconds: Vec::new(),
    };
    for group in groups(&cost) {
        let mut cmds = p.submissions[group.start].clone();
        for right in &p.submissions[group.start + 1..group.end] {
            // Preserve the entry dependency of a former command buffer even
            // if the cut was in a chunked stage with no explicit barrier.
            if !matches!(right.first(), Some(Planned::Barrier)) {
                cmds.push(Planned::Barrier);
            }
            cmds.extend_from_slice(right);
        }
        let seconds: f64 = cost[group].iter().sum();
        if 3. * seconds >= LIMIT {
            return None;
        }
        next.submissions.push(cmds);
        next.est_seconds.push(3. * seconds);
    }
    Some(next)
}

/// Passes before the counted repeats of a series. The first pass after a new recording
/// follows a pause of the device and is often slower than all later ones. It is checked
/// like every other pass, with the limit a plan has in use instead of the reserve.
const WARM: usize = 2;
/// Series of a plan whose only trouble is one repeat that blocks the next fold.
const TRIES: usize = 3;
/// All series of one plan in one round. The first proves the plan if it is clean. After a
/// slow repeat it takes two clean series in direct succession.
const SERIES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    /// Every repeat ran with equal bits and within its limit.
    Full,
    /// A counted repeat without the reserve.
    Slow,
    /// A pass at the limit that ends a plan in use. Never repeated.
    Over,
    /// Other bits or another number of submissions. Never repeated.
    Changed,
}
#[derive(Debug)]
struct Series {
    warm: Vec<Vec<f64>>,
    counted: Vec<Vec<f64>>,
    end: End,
}
/// One pass: whether its output equals the reference, and the time of each submission.
type Observed = (bool, Vec<f64>);

fn worst(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = rows.first().cloned().unwrap_or_default();
    for row in rows {
        for (o, &v) in out.iter_mut().zip(row) {
            *o = o.max(v);
        }
    }
    out
}

fn median(rows: &[Vec<f64>]) -> Vec<f64> {
    let n = rows.first().map_or(0, Vec::len);
    (0..n)
        .map(|i| {
            let mut v: Vec<f64> = rows.iter().map(|r| r[i]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        })
        .collect()
}

/// Runs the warm passes and the counted repeats, up to the first one that fails.
fn series(
    repeats: usize,
    factor: f64,
    pass: &mut dyn FnMut() -> Result<Observed>,
) -> Result<Series> {
    let mut s = Series {
        warm: Vec::new(),
        counted: Vec::new(),
        end: End::Full,
    };
    for i in 0..WARM + repeats {
        let (same, seconds) = pass()?;
        let n = s.warm.first().map_or(seconds.len(), Vec::len);
        let within = |factor: f64| seconds.iter().all(|&v| v > 0. && factor * v < LIMIT);
        s.end = if !same || seconds.is_empty() || seconds.len() != n {
            End::Changed
        } else if !within(2.) {
            End::Over
        } else if i >= WARM && !within(factor) {
            End::Slow
        } else {
            End::Full
        };
        if i < WARM {
            s.warm.push(seconds);
        } else {
            s.counted.push(seconds);
        }
        if s.end != End::Full {
            break;
        }
    }
    Ok(s)
}

/// Whether the next plan keeps the reserve, and its warm passes the limit in use.
fn grows(cost: &[f64], warm: &[f64]) -> bool {
    cost.len() > 1
        && groups(cost).into_iter().all(|g| {
            3. * cost[g.clone()].iter().sum::<f64>() < LIMIT
                && 2. * warm[g].iter().sum::<f64>() < LIMIT
        })
}

/// Whether nothing but outliers keeps a proved plan from its next fold.
fn blocked(level: &Level) -> bool {
    !grows(&level.cost, &level.warm) && grows(&level.usual, &level.usual)
}

/// Whether one repeat alone keeps the next plan from its reserve.
fn single_outlier(s: &Series, warm: &[f64]) -> bool {
    s.counted.len() > 1
        && worst(&s.counted).len() > 1
        && !grows(&worst(&s.counted), warm)
        && (0..s.counted.len()).any(|skip| {
            let mut rest = s.counted.clone();
            rest.remove(skip);
            grows(&worst(&rest), warm)
        })
}

/// What the series of one plan showed.
struct Level {
    /// Worst counted times of the last series; the next plan is built from them.
    cost: Vec<f64>,
    /// Median counted times of that series: what the plan takes without its outliers.
    usual: Vec<f64>,
    /// Worst counted times of every complete series.
    peak: Vec<f64>,
    /// Worst warm times of every series.
    warm: Vec<f64>,
    end: End,
}

/// Rehearses one plan under the same limits in every series; nothing of a failed series
/// counts as a proof. A clean first series is enough. Once a series failed, or in a second
/// round (`again`), two clean ones in direct succession are, within [`SERIES`] in total. The
/// more often a plan may try, the more it has to show: for one that is slow in fact this is
/// less likely than one clean series out of three.
///
/// Without `patient` the older rule: at most [`TRIES`] series, and the last one decides.
fn rehearse(
    repeats: usize,
    factor: f64,
    (patient, again): (bool, bool),
    pass: &mut dyn FnMut() -> Result<Observed>,
    log: &mut dyn FnMut(usize, &Series),
) -> Result<Level> {
    let mut level = Level {
        cost: Vec::new(),
        usual: Vec::new(),
        peak: Vec::new(),
        warm: Vec::new(),
        end: End::Changed,
    };
    let most = if patient { SERIES } else { TRIES };
    let mut need = if patient && again { 2 } else { 1 };
    // Worst times of the clean series in direct succession.
    let mut clean: Vec<Vec<f64>> = Vec::new();
    for attempt in 1..=most {
        let s = series(repeats, factor, pass)?;
        log(attempt, &s);
        level.end = s.end;
        if matches!(s.end, End::Changed | End::Over) {
            break;
        }
        let mut warm = s.warm.clone();
        if attempt > 1 {
            if warm[0].len() != level.warm.len() {
                level.end = End::Changed;
                break;
            }
            warm.push(level.warm);
        }
        level.warm = worst(&warm);
        if s.end == End::Slow {
            need = if patient { 2 } else { 1 };
            clean.clear();
            continue;
        }
        clean.push(worst(&s.counted));
        level.peak = if level.peak.is_empty() {
            clean[clean.len() - 1].clone()
        } else {
            worst(&[level.peak, clean[clean.len() - 1].clone()])
        };
        if clean.len() < need {
            level.end = End::Slow;
            continue;
        }
        level.cost.clone_from(&clean[clean.len() - 1]);
        level.usual = median(&s.counted);
        if attempt >= TRIES || !single_outlier(&s, &level.warm) {
            break;
        }
    }
    Ok(level)
}

impl Plan {
    // Even when the request uses twice the warm-up budget, the commands
    // (including every original dependency) must agree, not just their count.
    pub(crate) fn permits_packed(&self, base: &Plan, selected: &Plan, budget: f64) -> bool {
        if selected.submissions.is_empty()
            || selected.submissions.len() >= self.submissions.len()
            || selected.submissions.len() != selected.est_seconds.len()
            || !selected
                .est_seconds
                .iter()
                .all(|&s| s > 0. && s < LIMIT && s < budget)
            || self.slots != base.slots
            || base.slots != selected.slots
            || !self
                .submissions
                .iter()
                .flatten()
                .eq(base.submissions.iter().flatten())
        {
            return false;
        }
        let mut original = self.submissions.iter().flatten().peekable();
        for op in selected.submissions.iter().flatten() {
            if original.peek() == Some(&op) {
                original.next();
            } else if !matches!(op, Planned::Barrier) {
                return false;
            }
        }
        original.next().is_none()
    }
}
struct Recipe {
    tuning: KernelTuning,
    rows: u32,
    budget: f64,
    base: Plan,
    selected: Plan,
}
#[derive(Default)]
pub(super) struct Book {
    active: bool,
    entries: Vec<Recipe>,
    /// Counts of rows whose next plan failed, or was not reached, by slow repeats alone: one
    /// more round.
    open: Vec<(KernelTuning, u32)>,
}
impl Book {
    fn take(&mut self, tuning: &KernelTuning, rows: u32) -> Option<Recipe> {
        let at = self
            .entries
            .iter()
            .position(|e| e.rows == rows && &e.tuning == tuning)?;
        Some(self.entries.swap_remove(at))
    }
    pub(super) fn lookup(
        &self,
        tuning: &KernelTuning,
        rows: u32,
        trace: bool,
    ) -> Option<(f64, &Plan, &Plan)> {
        if !self.active || trace || !FOLDS.contains(&rows) {
            return None;
        }
        self.entries
            .iter()
            .find(|p| p.rows == rows && &p.tuning == tuning)
            .map(|p| (p.budget, &p.base, &p.selected))
    }
    pub(super) fn revoke(&mut self, tuning: &KernelTuning, rows: u32) {
        eprintln!("decode-one retire R{rows} {}", tuning.name);
        self.entries
            .retain(|p| p.rows != rows || &p.tuning != tuning);
    }
}
fn bits(x: Option<&[f32]>) -> Option<Vec<u32>> {
    x.map(|v| v.iter().map(|x| x.to_bits()).collect())
}
type Output = (PassOutput, Vec<Option<HeadChoice>>);
fn identical(a: &Output, b: &Output) -> bool {
    a.1.len() == b.1.len()
        && a.1.iter().zip(&b.1).all(|(x, y)| match (x, y) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.token == y.token
                    && x.fallback == y.fallback
                    && x.method == y.method
                    && x.score.to_bits() == y.score.to_bits()
                    // The screened head sums over its list in the order the device wrote it.
                    && (x.method == crate::head::HeadMethod::Screened
                        || x.confidence.to_bits() == y.confidence.to_bits())
                    && x.max_logit.to_bits() == y.max_logit.to_bits()
                    && x.candidates == y.candidates
                    && x.scores_evaluated == y.scores_evaluated
            }
            _ => false,
        })
        && a.0.rows() == b.0.rows()
        && (0..a.0.rows()).all(|i| {
            bits(Some(a.0.hidden(i))) == bits(Some(b.0.hidden(i)))
                && bits(a.0.logits(i)) == bits(b.0.logits(i))
                && bits(a.0.mtp_hidden(i)) == bits(b.0.mtp_hidden(i))
        })
}
impl VkBackend {
    pub(super) fn drop_decode(&mut self, rows: u32) {
        if let Some(p) = self.programs.remove(&(rows, false)) {
            p.free(&mut self.gpu);
        }
    }
    /// Enable only recipes proved on this device during audited warm-up.
    pub fn set_decode_one(&mut self, on: bool) -> Result<()> {
        if self.decode_pack.active == on {
            return Ok(());
        }
        if self.pending.is_some() || !crate::audit::enabled() {
            return Err(Error::Plan(
                "decode-one requires audited idle backend".into(),
            ));
        }
        self.decode_pack.active = on;
        for rows in FOLDS {
            self.drop_decode(rows);
        }
        Ok(())
    }
    /// Forgets every folded plan, so that a further proof can prove them at a longer context.
    pub fn forget_folds(&mut self) {
        self.decode_pack.entries.clear();
        self.decode_pack.open.clear();
    }
    /// Records the write passes of one to four rows, and of eight with several users
    /// ([`super::VkOptions::for_users`]). Per count of rows: the submissions of
    /// a pass, and whether they are a folded plan proved by the rehearsal.
    pub fn record_decode(&mut self) -> Result<Vec<(usize, bool)>> {
        let wide = self.opts.reserve_pages;
        let proved: Vec<u32> = self.decode_pack.entries.iter().map(|e| e.rows).collect();
        FOLDS
            .into_iter()
            .filter(|rows| *rows <= 4 || wide || proved.contains(rows))
            .map(|rows| {
                self.ensure_program(rows, false)?;
                let p = &self.programs[&(rows, false)].program;
                Ok((p.plan.submissions.len(), p.measured_decode()))
            })
            .collect()
    }
    /// After both isolated warm-ups and regular bundled replay. Replaying a
    /// fresh, uncommitted pass preserves the prefix and all draw positions.
    pub fn qualify_decode(
        &mut self,
        requests: &[RowRequest],
        opts: &PassOptions,
        draws: &[Option<SampleSpec>],
    ) -> Result<()> {
        self.qualify(requests, opts, draws, false).map(|_| ())
    }
    /// The one other round of a plan that failed in [`Self::qualify_decode`] by slow repeats
    /// alone, later in the warm-up and before any request. The limits are the same and every
    /// plan needs two clean series. What was proved before stays unless this round proves
    /// fewer submissions; other bits take it away. Does nothing for all other counts of rows.
    pub fn requalify_decode(
        &mut self,
        requests: &[RowRequest],
        opts: &PassOptions,
        draws: &[Option<SampleSpec>],
    ) -> Result<()> {
        let rows = requests.len() as u32;
        let tuning = self.tuning.clone();
        let Some(at) = (self.decode_pack.open.iter()).position(|o| *o == (tuning.clone(), rows))
        else {
            return Ok(());
        };
        self.decode_pack.open.swap_remove(at);
        eprintln!("decode-one again R{rows} {}", tuning.name);
        let held = self.decode_pack.take(&tuning, rows);
        let refused = self.qualify(requests, opts, draws, true)?;
        // Never a third round.
        self.decode_pack
            .open
            .retain(|o| *o != (tuning.clone(), rows));
        let new = self.decode_pack.take(&tuning, rows);
        if !refused && let Some(best) = better(held, new) {
            self.decode_pack.entries.push(best);
        }
        Ok(())
    }
    /// Whether the plan was refused for good (other bits or another plan).
    fn qualify(
        &mut self,
        requests: &[RowRequest],
        opts: &PassOptions,
        draws: &[Option<SampleSpec>],
        again: bool,
    ) -> Result<bool> {
        let rows = requests.len() as u32;
        if !crate::audit::in_bundled_warmup()
            || self.trace.is_some()
            || self.pending.is_some()
            || self.decode_pack.active
            || !FOLDS.contains(&rows)
            || !opts.mtp_context
            || draws.len() != requests.len()
            || draws.iter().any(Option::is_none)
        {
            return Err(Error::Plan(
                "decode-one qualification outside warm-up".into(),
            ));
        }
        let cfg = self.gpu.config();
        let budget = cfg.budget_s;
        if !(budget >= LIMIT
            && cfg.fence_timeout_s >= LIMIT
            && cfg.abort_s >= LIMIT
            && cfg.abort_s <= 0.3
            && cfg.submission_guard)
        {
            return Err(Error::Plan("decode-one budget or guard".into()));
        }
        if self
            .decode_pack
            .entries
            .iter()
            .any(|e| e.rows == rows && e.tuning == self.tuning)
        {
            return Ok(false);
        }
        let mut reference = None;
        let mut accepted = None;
        self.decode_pack.active = true;
        let mut base = None;
        // Wrong bits or missing reserve refuse the recipe and keep the stock plan. Only
        // the device and its guards end the process.
        let mut refused = false;
        loop {
            let trial = self.decode_pack.lookup(&self.tuning, rows, false).is_some();
            let (repeats, factor) = if trial { (8, 3.) } else { (2, 2.) };
            let name = self.tuning.name.clone();
            let level = rehearse(
                repeats,
                factor,
                (self.opts.patient_rehearsal, again),
                &mut || {
                    let output = self.forward_draw(requests, opts, draws)?;
                    let same = reference.as_ref().is_none_or(|r| identical(r, &output));
                    reference.get_or_insert(output);
                    self.discard()?;
                    Ok((same, self.last.seconds.clone()))
                },
                &mut |attempt, s| {
                    eprintln!(
                        "decode-one series R{rows} {name} try={attempt} end={:?} warm={:?} counted={:?}",
                        s.end, s.warm, s.counted
                    );
                },
            )?;
            match level.end {
                End::Full => (),
                End::Changed => {
                    eprintln!("decode-one refused R{rows} {name}: changed output, draw or plan");
                    refused = true;
                    break;
                }
                End::Slow | End::Over if trial => {
                    eprintln!(
                        "decode-one margin R{rows} {name} stop at {:?}",
                        self.last.seconds
                    );
                    self.decode_pack.entries.pop();
                    self.drop_decode(rows);
                    if level.end == End::Slow && self.opts.patient_rehearsal {
                        self.decode_pack.open.push((self.tuning.clone(), rows));
                    }
                    break;
                }
                End::Slow | End::Over => {
                    eprintln!(
                        "decode-one refused R{rows} {name}: growth guard {:?}",
                        self.last.seconds
                    );
                    refused = true;
                    break;
                }
            }
            let program = &self
                .programs
                .get(&(rows, false))
                .ok_or_else(|| Error::Plan("decode-one missing rehearsal".into()))?
                .program;
            let p = &program.plan;
            let root = base.get_or_insert_with(|| p.clone());
            let count = p.submissions.len();
            let measured = program.measured_decode();
            if measured != self.decode_pack.lookup(&self.tuning, rows, false).is_some()
                || measured != (count < root.submissions.len())
                || (measured
                    && self
                        .decode_pack
                        .lookup(&self.tuning, rows, false)
                        .is_none_or(|(_, _, s)| s != p))
            {
                eprintln!(
                    "decode-one refused R{rows} {}: plan changed during rehearsal",
                    self.tuning.name
                );
                refused = true;
                break;
            }
            if peaks(count, &level.cost, &level.peak).is_none() {
                refused = true;
                break;
            }
            eprintln!(
                "decode-one R{rows} {} n={count} measured={measured} estimate={:?} repeats={repeats} maxima={:?} warm={:?}",
                self.tuning.name, p.est_seconds, level.cost, level.warm
            );
            let next = if grows(&level.cost, &level.warm) {
                fold(p, &level.cost, &level.cost)
            } else {
                if trial && self.opts.patient_rehearsal && blocked(&level) {
                    self.decode_pack.open.push((self.tuning.clone(), rows));
                }
                None
            };
            if measured {
                let mut proved = self
                    .decode_pack
                    .entries
                    .pop()
                    .ok_or_else(|| Error::Plan("decode-one lost rehearsal".into()))?;
                for (i, e) in proved.selected.est_seconds.iter_mut().enumerate() {
                    *e = e.max(3. * level.peak[i]).max(2. * level.warm[i]);
                }
                accepted = Some(proved);
            }
            self.drop_decode(rows);
            let Some(selected) = next else { break };
            self.decode_pack.entries.push(Recipe {
                tuning: self.tuning.clone(),
                rows,
                budget,
                base: root.clone(),
                selected,
            });
        }
        if refused {
            accepted = None;
            self.decode_pack
                .entries
                .retain(|e| e.rows != rows || e.tuning != self.tuning);
            self.drop_decode(rows);
        }
        // Passes without logits draw from the screened head: the same plan with other live
        // counts. It needs its own complete proof, or the plan stays unfolded for both.
        if self.screen.is_some()
            && let Some(mut recipe) = accepted.take()
        {
            let quick: Vec<RowRequest> = requests
                .iter()
                .map(|r| RowRequest {
                    logits: false,
                    ..*r
                })
                .collect();
            let n = recipe.selected.submissions.len();
            self.decode_pack.entries.push(recipe);
            let name = self.tuning.name.clone();
            let mut reference = None;
            let level = rehearse(
                8,
                3.,
                (self.opts.patient_rehearsal, again),
                &mut || {
                    let output = self.forward_draw(&quick, opts, draws)?;
                    let same = self.last.head_screened_rows == rows
                        && self.last.seconds.len() == n
                        && reference.as_ref().is_none_or(|r| identical(r, &output));
                    reference.get_or_insert(output);
                    self.discard()?;
                    Ok((same, self.last.seconds.clone()))
                },
                &mut |attempt, s| {
                    eprintln!(
                        "decode-one screened R{rows} {name} try={attempt} end={:?} warm={:?} counted={:?}",
                        s.end, s.warm, s.counted
                    );
                },
            )?;
            recipe = self
                .decode_pack
                .entries
                .pop()
                .ok_or_else(|| Error::Plan("decode-one lost rehearsal".into()))?;
            self.drop_decode(rows);
            if level.end == End::Full && level.peak.len() == n {
                for (i, e) in recipe.selected.est_seconds.iter_mut().enumerate() {
                    *e = e.max(3. * level.peak[i]).max(2. * level.warm[i]);
                }
                accepted = Some(recipe);
            } else {
                eprintln!(
                    "decode-one refused R{rows} {}: screened head {:?}",
                    self.tuning.name, level.end
                );
                // As for the plan itself: other bits refuse it for good, slow repeats alone
                // leave it the one other round.
                match level.end {
                    End::Slow if self.opts.patient_rehearsal => {
                        let open = (self.tuning.clone(), rows);
                        if !self.decode_pack.open.contains(&open) {
                            self.decode_pack.open.push(open);
                        }
                    }
                    End::Slow | End::Over => {}
                    End::Full | End::Changed => refused = true,
                }
            }
        }
        if let Some(recipe) = accepted {
            eprintln!(
                "decode-one qualified R{rows} {} n={} estimate={:?}",
                self.tuning.name,
                recipe.selected.submissions.len(),
                recipe.selected.est_seconds
            );
            self.decode_pack.entries.push(recipe);
        }
        self.decode_pack.active = false;
        Ok(refused)
    }
}

/// Of two proved recipes the one with fewer submissions. For the same plan the worse times of
/// both rounds count.
fn better(held: Option<Recipe>, new: Option<Recipe>) -> Option<Recipe> {
    let (mut held, new) = match (held, new) {
        (Some(h), Some(n)) => (h, n),
        (h, n) => return h.or(n),
    };
    if new.selected.submissions.len() < held.selected.submissions.len() {
        return Some(new);
    }
    if held.selected.submissions == new.selected.submissions {
        for (a, b) in held
            .selected
            .est_seconds
            .iter_mut()
            .zip(&new.selected.est_seconds)
        {
            *a = a.max(*b);
        }
    }
    Some(held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::Planned;
    #[test]
    fn folds_only_proven_neighbors() {
        for n in 3..=17 {
            let mut p = Plan {
                submissions: (0..n)
                    .map(|i| vec![Planned::Barrier, Planned::Timestamp { stage: i }])
                    .collect(),
                slots: vec![],
                est_seconds: vec![0.1; n],
            };
            let order = p.submissions.concat();
            while p.submissions.len() > 1 {
                let m = p.submissions.len();
                let q = fold(&p, &vec![0.004; m], &vec![0.005; m]).unwrap();
                assert_eq!(q.submissions.concat(), order);
                assert_eq!(q.submissions.len(), if m == 6 { 4 } else { m.div_ceil(2) });
                if n == 6 && q.submissions.len() == 2 {
                    assert_eq!(q.submissions[0].len(), q.submissions[1].len());
                }
                assert!(
                    q.submissions
                        .iter()
                        .all(|v| v.len() <= 2 * p.submissions.iter().map(Vec::len).max().unwrap())
                );
                assert!((q.longest_estimate() - 0.030).abs() < 1e-10);
                p = q;
            }
        }
    }
    #[test]
    fn proof_binds_slots_order_and_budget() {
        let p = Plan {
            submissions: vec![
                vec![Planned::Timestamp { stage: 0 }],
                vec![Planned::Timestamp { stage: 1 }],
            ],
            slots: vec![],
            est_seconds: vec![0.1; 2],
        };
        let mut candidate = fold(&p, &[0.01; 2], &[0.012; 2]).unwrap();
        assert!(p.permits_packed(&p, &candidate, 0.099));
        assert!(!p.permits_packed(&p, &candidate, 0.07));
        assert!(!p.permits_packed(&p, &p, 0.2));
        candidate.submissions[0].reverse();
        assert!(!p.permits_packed(&p, &candidate, 0.099));
        candidate.submissions[0].reverse();
        candidate.slots.push(crate::seq::Slot {
            first: 0,
            cap: 1,
            x_groups: 1,
            count_source: 0,
            weight_bytes_per_unit: 0,
        });
        assert!(!p.permits_packed(&p, &candidate, 0.099));
    }
    #[test]
    fn keeps_a_recipe_through_single_slow_passes() {
        assert!(!retires(0.024) && !retires(0.0442));
        assert!(retires(0.0495) && retires(0.09));
    }
    #[test]
    fn rejects_bad_pair_and_no_margin() {
        let p = Plan {
            submissions: vec![vec![Planned::Barrier]; 2],
            slots: vec![],
            est_seconds: vec![0.1; 2],
        };
        for t in [0., -1., f64::NAN, f64::INFINITY, 0.017, 0.0495] {
            assert!(fold(&p, &[0.016, 0.016], &[t, 0.016]).is_none());
        }
        assert!(fold(&p, &[0.001], &[0.001, 0.001]).is_none());
        assert!(fold(&p, &[0.017, 0.010], &[0.010, 0.017]).is_none());
        assert!(fold(&p, &[0.016, 0.016], &[0.016, 0.016]).is_some());
    }
    /// Feeds times to a rehearsal; the pass after the last one is an error.
    fn replay(factor: f64, passes: &[(bool, &[f64])]) -> (Level, Vec<(End, usize)>, usize) {
        replay_round(factor, false, passes)
    }
    fn replay_round(
        factor: f64,
        again: bool,
        passes: &[(bool, &[f64])],
    ) -> (Level, Vec<(End, usize)>, usize) {
        let mut at = 0;
        let mut log = Vec::new();
        let level = rehearse(
            8,
            factor,
            (true, again),
            &mut || {
                let (same, t) = *passes
                    .get(at)
                    .ok_or_else(|| Error::Plan("more passes than expected".into()))?;
                at += 1;
                Ok((same, t.to_vec()))
            },
            &mut |attempt, s| {
                assert_eq!(attempt, log.len() + 1);
                log.push((s.end, s.counted.len()));
            },
        )
        .unwrap();
        (level, log, at)
    }
    const OK: (bool, &[f64]) = (true, &[0.023]);
    #[test]
    fn a_slow_first_pass_is_not_a_repeat() {
        let mut v = vec![OK; 10];
        v[0] = (true, &[0.038]);
        let (level, log, used) = replay(3., &v);
        assert_eq!((log, used), (vec![(End::Full, 8)], 10));
        assert_eq!((level.cost, level.warm), (vec![0.023], vec![0.038]));
        // It still has the limit of a plan in use.
        v[0] = (true, &[0.0495]);
        let (level, log, used) = replay(3., &v);
        assert_eq!((level.end, log.len(), used), (End::Over, 1, 1));
    }
    #[test]
    fn an_outlier_asks_for_two_clean_series() {
        // At the start, in the middle or at the end of the first series: two warm passes, the
        // repeats up to the outlier, then twice all ten.
        for at in [2, 7, 9] {
            let mut v = vec![OK; at + 21];
            v[at] = (true, &[0.034]);
            let (level, log, used) = replay(3., &v);
            assert_eq!(log, [(End::Slow, at - 1), (End::Full, 8), (End::Full, 8)]);
            assert_eq!((level.end, used), (End::Full, at + 21));
            assert_eq!((level.cost, level.peak), (vec![0.023], vec![0.023]));
        }
        // The clean series have to follow each other.
        let mut v = vec![OK; 3 + 10 + 3 + 20];
        for i in [2, 15] {
            v[i] = (true, &[0.034]);
        }
        let (level, log, used) = replay(3., &v);
        assert_eq!((level.end, log.len(), used), (End::Full, 5, v.len()));
        // One clean series at the very end is not enough, and there is no sixth.
        let mut v = vec![OK; 4 * 3 + 10];
        for i in 0..4 {
            v[3 * i + 2] = (true, &[0.034]);
        }
        let (level, log, used) = replay(3., &v);
        assert_eq!((level.end, log.len(), used), (End::Slow, 5, v.len()));
        assert!(level.cost.is_empty());
        // The estimate keeps the worst of both.
        const FAST: (bool, &[f64]) = (true, &[0.013, 0.010]);
        let mut v = vec![FAST; 23];
        v[2] = (true, &[0.034, 0.010]);
        v[5] = (true, &[0.015, 0.011]);
        let (level, _, _) = replay(3., &v);
        assert_eq!(
            (level.cost, level.peak),
            (vec![0.013, 0.010], vec![0.015, 0.011])
        );
        let mut v = vec![OK; 18];
        // An outlier at the limit in use is no reason for another series.
        v[7] = (true, &[0.05]);
        let (level, _, used) = replay(3., &v);
        assert_eq!((level.end, used), (End::Over, 8));
    }
    #[test]
    fn an_outlier_that_only_blocks_the_next_fold_is_repeated() {
        const HALVES: (bool, &[f64]) = (true, &[0.013, 0.010]);
        let mut v = vec![HALVES; 20];
        v[4] = (true, &[0.021, 0.019]);
        let (level, log, used) = replay(3., &v);
        assert_eq!((log.len(), used), (2, 20));
        assert!(grows(&level.cost, &level.warm));
        // The slow repeat stays in the estimate of the plan that was proved.
        assert_eq!(level.peak, [0.021, 0.019]);
        // Two slow repeats are no outlier.
        v[5] = v[4];
        let (level, log, _) = replay(3., &v);
        assert_eq!(log.len(), 1);
        assert!(!grows(&level.cost, &level.warm));
        // Nor is a warm pass that breaks the limit in use for the next plan.
        let mut v = vec![HALVES; 10];
        v[0] = (true, &[0.026, 0.024]);
        let (level, log, _) = replay(3., &v);
        assert_eq!((level.end, log.len()), (End::Full, 1));
        assert!(!grows(&level.cost, &level.warm));
    }
    #[test]
    fn a_plan_that_stays_slow_ends_after_five_series() {
        let slow = [(true, &[0.0331][..]); 15];
        let (level, log, used) = replay(3., &slow);
        assert_eq!((level.end, used), (End::Slow, 15));
        assert_eq!(log, [(End::Slow, 1); 5]);
        assert!(level.cost.is_empty() && level.peak.is_empty());
        // A later failure outweighs an earlier complete series.
        const HALVES: (bool, &[f64]) = (true, &[0.013, 0.010]);
        let mut v = vec![HALVES; 25];
        v[4] = (true, &[0.021, 0.019]);
        for i in [12, 15, 18, 21, 24] {
            v[i] = (true, &[0.034, 0.010]);
        }
        assert_eq!(replay(3., &v).0.end, End::Slow);
    }
    /// With the switch off the rule is the older one: three series, the last one decides.
    #[test]
    fn without_patience_one_clean_series_out_of_three_is_enough() {
        let run = |slow: &[usize], passes: usize| {
            let mut at = 0;
            let mut pass = || {
                let t = if slow.contains(&at) { 0.034 } else { 0.023 };
                at += 1;
                Ok((true, vec![t]))
            };
            let level = rehearse(8, 3., (false, true), &mut pass, &mut |_, _| ()).unwrap();
            assert_eq!(at, passes);
            level.end
        };
        assert_eq!(run(&[7], 18), End::Full);
        assert_eq!(run(&[2, 5], 16), End::Full);
        assert_eq!(run(&[2, 5, 8], 9), End::Slow);
    }
    #[test]
    fn wrong_bits_end_at_once_in_every_pass() {
        for at in 0..10 {
            let mut v = vec![OK; 10];
            v[at] = (false, &[0.023]);
            let (level, log, used) = replay(3., &v);
            assert_eq!((level.end, log.len(), used), (End::Changed, 1, at + 1));
        }
        // Also in the series after an outlier, and for another number of submissions.
        let mut v = vec![OK; 18];
        v[2] = (true, &[0.034]);
        v[9] = (false, &[0.023]);
        let (level, log, used) = replay(3., &v);
        assert_eq!((level.end, log.len(), used), (End::Changed, 2, 10));
        v[1] = (true, &[0.012, 0.011]);
        assert_eq!(replay(3., &v).0.end, End::Changed);
    }
    /// Two outliers in one series of the plan before: the fold was never tried (measured at the
    /// start of a real run). That asks for the second round; a plan too slow without them does not.
    #[test]
    fn outliers_before_the_fold_leave_it_open() {
        let run = |a: f64, b: f64, outliers: usize| {
            let (usual, slow) = ([a, b], [a + 0.010, b]);
            let mut v: Vec<(bool, &[f64])> = vec![(true, &usual); 10];
            for p in v.iter_mut().skip(7).take(outliers) {
                *p = (true, &slow);
            }
            let (level, log, _) = replay(3., &v);
            assert_eq!((level.end, log.len()), (End::Full, 1));
            (grows(&level.cost, &level.warm), blocked(&level))
        };
        assert_eq!(run(0.0158, 0.0117, 2), (false, true));
        assert_eq!(run(0.0158, 0.0117, 0), (true, false));
        assert_eq!(run(0.0180, 0.0155, 2), (false, false));
        assert_eq!(run(0.0180, 0.0155, 0), (false, false));
    }
    #[test]
    fn wrong_bits_end_a_second_round_and_the_second_clean_series() {
        for at in [0, 9, 10, 19] {
            let mut v = vec![OK; 20];
            v[at] = (false, &[0.023]);
            let (level, _, used) = replay_round(3., true, &v);
            assert_eq!((level.end, used), (End::Changed, at + 1));
            v[at] = (true, &[0.0495]);
            let (level, _, used) = replay_round(3., true, &v);
            assert_eq!((level.end, used), (End::Over, at + 1));
        }
        let (level, log, used) = replay_round(3., true, &[OK; 20]);
        assert_eq!((level.end, log.len(), used), (End::Full, 2, 20));
    }
    /// All outcomes of five series through the rule, weighted with the chance `s` of a clean
    /// one, against one clean series out of three: never likelier where fewer than half of the
    /// series are clean, at the start and with the second round added.
    #[test]
    fn more_series_do_not_favor_a_slow_plan() {
        let chance = |s: f64, again: bool| -> f64 {
            (0..32u32)
                .filter(|bits| {
                    let mut v = Vec::new();
                    for i in 0..5 {
                        let clean = bits >> i & 1 == 1;
                        v.extend(vec![OK; if clean { 10 } else { 2 }]);
                        if !clean {
                            v.push((true, &[0.034][..]));
                        }
                    }
                    replay_round(3., again, &v).0.end == End::Full
                })
                .map(|bits| {
                    let n = bits.count_ones() as i32;
                    s.powi(n) * (1. - s).powi(5 - n)
                })
                .sum()
        };
        for i in 1..50 {
            let s = f64::from(i) / 100.;
            let before = 1. - (1. - s).powi(3);
            let first = chance(s, false);
            assert!(first < before, "{s}: {first} {before}");
            let both = first + (1. - first) * chance(s, true);
            assert!(both < before || s > 0.29, "{s}: {both} {before}");
        }
        // The whole way: the plan before has to show a series without outliers first (a single
        // one asks for another series, three at most), and `p` of all passes are too slow in
        // both. From 15 % on nothing passes more often than with one clean series out of
        // three; a good plan with the measured 7.3 % still does in four of five starts.
        let whole = |p: f64| {
            let (s, lone) = ((1. - p).powi(8), 8. * p * (1. - p).powi(7));
            let gate = s * (1. + lone + lone * lone);
            let first = gate * chance(s, false);
            let after = first + (1. - first) * s * (1. + lone) * chance(s, true);
            // 1 - (1 - s)^3, written so that a tiny `s` does not cancel.
            (gate * s * (3. - 3. * s + s * s), after)
        };
        for i in 150..1000 {
            let (before, after) = whole(f64::from(i) / 1000.);
            assert!(after <= before, "{i}: {after} {before}");
        }
        let (before, after) = whole(0.073);
        assert!(after > 0.8 && before < 0.73, "{after} {before}");
    }
    #[test]
    fn a_second_round_never_loses_a_proved_plan() {
        let recipe = |n: usize, est: f64| Recipe {
            tuning: KernelTuning::radeon_8060s_g128(),
            rows: 3,
            budget: 0.2,
            base: Plan {
                submissions: vec![vec![Planned::Barrier]; 4],
                slots: vec![],
                est_seconds: vec![0.05; 4],
            },
            selected: Plan {
                submissions: vec![vec![Planned::Barrier]; n],
                slots: vec![],
                est_seconds: vec![est; n],
            },
        };
        let show = |r: Option<Recipe>| {
            r.map(|r| (r.selected.submissions.len(), r.selected.est_seconds[0]))
        };
        assert_eq!(
            show(better(Some(recipe(2, 0.05)), Some(recipe(1, 0.08)))),
            Some((1, 0.08))
        );
        assert_eq!(
            show(better(Some(recipe(2, 0.05)), Some(recipe(2, 0.06)))),
            Some((2, 0.06))
        );
        assert_eq!(
            show(better(Some(recipe(2, 0.06)), Some(recipe(2, 0.05)))),
            Some((2, 0.06))
        );
        assert_eq!(
            show(better(Some(recipe(2, 0.05)), Some(recipe(3, 0.04)))),
            Some((2, 0.05))
        );
        assert_eq!(show(better(Some(recipe(2, 0.05)), None)), Some((2, 0.05)));
        assert_eq!(show(better(None, Some(recipe(2, 0.05)))), Some((2, 0.05)));
        assert_eq!(show(better(None, None)), None);
    }
    #[test]
    fn a_failed_pass_ends_the_rehearsal() {
        let mut n = 0;
        let r = rehearse(
            8,
            3.,
            (true, false),
            &mut || {
                n += 1;
                Err(Error::Plan("device".into()))
            },
            &mut |_, _| panic!("no series"),
        );
        assert!(r.is_err() && n == 1);
    }
}
