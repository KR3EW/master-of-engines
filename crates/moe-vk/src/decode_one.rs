//! Fold already qualified, adjacent command lists; no dispatch is retiled.
use super::{HeadChoice, KernelTuning, PassOptions, PassOutput, RowRequest, SampleSpec, VkBackend};
use crate::error::{Error, Result};
use crate::seq::{Plan, Planned};

const LIMIT: f64 = 0.099;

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
    // Leave the heavier end alone if there is an odd list. In particular
    // avoid a tiny tail for the two final halves.
    let solo = if n.is_multiple_of(2) {
        n
    } else if cost[0] >= cost[n - 1] {
        0
    } else {
        n - 1
    };
    let mut i = 0;
    while i < n {
        let mut cmds = p.submissions[i].clone();
        let mut seconds = cost[i];
        // Six two-row slices: first 2+1 | 1+2, then 3 | 3. Pairing all six
        // immediately would produce a 4 | 2 rehearsal, not two halves.
        if i != solo && !(n == 6 && (i == 2 || i == 3)) {
            i += 1;
            let right = &p.submissions[i];
            // Preserve the entry dependency of a former command buffer even
            // if the cut was in a chunked stage with no explicit barrier.
            if !matches!(right.first(), Some(Planned::Barrier)) {
                cmds.push(Planned::Barrier);
            }
            cmds.extend_from_slice(right);
            seconds += cost[i];
        }
        if 3. * seconds >= LIMIT {
            return None;
        }
        next.submissions.push(cmds);
        next.est_seconds.push(3. * seconds);
        i += 1;
    }
    Some(next)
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
}
impl Book {
    pub(super) fn lookup(
        &self,
        tuning: &KernelTuning,
        rows: u32,
        trace: bool,
    ) -> Option<(f64, &Plan, &Plan)> {
        if !self.active || trace || rows > 4 {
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
                    && x.confidence.to_bits() == y.confidence.to_bits()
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
        for rows in 1..=4 {
            self.drop_decode(rows);
        }
        Ok(())
    }
    /// Records the write passes of one to four rows. Per count of rows: the submissions of
    /// a pass, and whether they are a folded plan proved by the rehearsal.
    pub fn record_decode(&mut self) -> Result<Vec<(usize, bool)>> {
        (1..=4)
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
        let rows = requests.len() as u32;
        if !crate::audit::in_bundled_warmup()
            || self.trace.is_some()
            || self.pending.is_some()
            || self.decode_pack.active
            || !(1..=4).contains(&rows)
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
            return Ok(());
        }
        let mut reference = None;
        let mut accepted = None;
        self.decode_pack.active = true;
        let mut base = None;
        // Wrong bits or missing reserve refuse the recipe and keep the stock plan. Only
        // the device and its guards end the process.
        let mut refused = false;
        'levels: loop {
            let trial = self.decode_pack.lookup(&self.tuning, rows, false).is_some();
            let repeats = if trial { 8 } else { 2 };
            let mut pair = [Vec::new(), Vec::new()];
            for repeat in 0..repeats {
                let output = self.forward_draw(requests, opts, draws)?;
                if let Some(ref expected) = reference {
                    if !identical(expected, &output) {
                        self.discard()?;
                        eprintln!(
                            "decode-one refused R{rows} {}: changed output or draw",
                            self.tuning.name
                        );
                        refused = true;
                        break 'levels;
                    }
                } else {
                    reference = Some(output);
                }
                self.discard()?;
                if self
                    .last
                    .seconds
                    .iter()
                    .any(|&v| !(v > 0. && 2. * v < LIMIT))
                    && !trial
                {
                    eprintln!(
                        "decode-one refused R{rows} {}: growth guard {:?}",
                        self.tuning.name, self.last.seconds
                    );
                    refused = true;
                    break 'levels;
                }
                if trial
                    && self
                        .last
                        .seconds
                        .iter()
                        .any(|&v| !(v > 0. && 3. * v < LIMIT))
                {
                    eprintln!(
                        "decode-one margin R{rows} {} stop at {:?}",
                        self.tuning.name, self.last.seconds
                    );
                    self.decode_pack.entries.pop();
                    self.drop_decode(rows);
                    break 'levels;
                }
                // Keep the worst of all four pairs, including the cold recording.
                let times = &mut pair[repeat % 2];
                if repeat < 2 {
                    *times = self.last.seconds.clone();
                } else {
                    let Some(worst) = peaks(times.len(), times, &self.last.seconds) else {
                        refused = true;
                        break 'levels;
                    };
                    *times = worst;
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
                break 'levels;
            }
            let Some(max) = peaks(count, &pair[0], &pair[1]) else {
                refused = true;
                break 'levels;
            };
            eprintln!(
                "decode-one R{rows} {} n={count} measured={measured} estimate={:?} repeats={repeats} maxima={pair:?}",
                self.tuning.name, p.est_seconds
            );
            let next = fold(p, &pair[0], &pair[1]);
            if measured {
                let mut proved = self
                    .decode_pack
                    .entries
                    .pop()
                    .ok_or_else(|| Error::Plan("decode-one lost rehearsal".into()))?;
                for (e, v) in proved.selected.est_seconds.iter_mut().zip(max) {
                    *e = e.max(3. * v);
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
        Ok(())
    }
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
}
