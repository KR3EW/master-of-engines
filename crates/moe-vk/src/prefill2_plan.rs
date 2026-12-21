//! Planner of the prefill path, second stage: start rates from a device
//! profile, re-planning inside a chunk from the first measured submissions,
//! and an upper limit of submissions per chunk.
//!
//! The first plan of a chunk ([`super::super::plan::plan`]) cuts its pieces
//! with the assumed rates at a quarter of the budget. Only a first window of
//! it is recorded and run; then the rest is packed anew: consecutive stages go into one submission
//! until its estimate, scaled by what the device measured so far, reaches
//! the target. The target is the planning budget, raised so that the chunk
//! needs at most [`super::PrefillOptions::max_submissions`] submissions, but
//! never above 60 % of the hard limit per submission. Packing never cuts a
//! stage, it only joins them (the first plan already cut every piece to the
//! budget), so no bit changes: the same dispatches run in the same order.

use std::collections::HashMap;

use crate::device::{Capabilities, Gpu};
use crate::error::Result;
use crate::seq::Stage;

use super::super::ops::PfCost;
use super::super::plan::{Planned, Recorded};
use super::{ChunkRun, Prefill};

/// Submissions of the first window of a chunk.
pub const FIRST_WINDOW: usize = 6;

/// Submissions per later window (after each one the rest is packed anew).
pub const WINDOW: usize = 24;

/// Submissions recorded at once in a profile run
/// ([`super::PrefillOptions::profile`]).
pub const PROFILE_WINDOW: usize = 128;

/// Share of the hard limit a packed submission may be estimated at.
pub const HARD_SHARE: f64 = 0.6;

/// Label and number of kernel stages of every planned submission.
pub fn labels<'a>(planned: impl Iterator<Item = &'a Planned>) -> Vec<(String, usize)> {
    planned
        .map(|p| {
            let n = p
                .stages
                .iter()
                .filter(|s| matches!(s, Stage::Work(_) | Stage::Indirect { .. }))
                .count();
            (p.label.clone(), n)
        })
        .collect()
}

/// The kind of work of a stage label (for the time per kind of a profile
/// run, [`super::PrefillOptions::profile`]).
pub fn category(label: &str) -> &'static str {
    let l = label.to_ascii_lowercase();
    if l.contains("expert") || l.contains("route") || l.contains("router") || l.contains("place") {
        if l.contains("expert") {
            "experts"
        } else {
            "routing"
        }
    } else if l.contains("state")
        || l.ends_with(" pack")
        || l.ends_with(" norms")
        || l.contains("read-out norm")
        || l.contains("convolution")
    {
        // The sequential GDP steps and their preparation, read-out norm and
        // causal convolution over the rows of the chunk.
        "gdp_recurrence"
    } else if l.contains("score")
        || l.contains("select")
        || l.contains("attention")
        || l.contains("keys")
        || l.contains("combine")
        || l.contains("indexer")
        || l.contains("mirror")
    {
        "attention_indexer"
    } else if l.contains("projection")
        || l.contains("output")
        || l.contains("w1")
        || l.contains("w2")
        || l.contains("shared")
        || l.contains("linear")
        || l.contains("qkv")
        || l.contains("up")
        || l.contains("down")
    {
        "dense_products"
    } else if l.contains("copy") || l.contains("fill") {
        "copies"
    } else {
        "other"
    }
}

/// Start rates of the planner on a known device, or `None`.
///
/// These are start values of the planner, not results to compare: the
/// planner corrects them with every submission it measures, and the hard cap
/// on every submission does not depend on them. On the AMD Radeon 8060S with
/// RADV they are set at the slower end of what the device does (the grouped
/// experts of the first kernel family set the product rate, so dense products
/// are estimated pessimistically).
pub fn device_cost(caps: &Capabilities) -> Option<PfCost> {
    let name = caps.device_name.to_ascii_lowercase();
    let driver = format!("{} {}", caps.driver_name, caps.driver_info).to_ascii_lowercase();
    if name.contains("8060s") && (driver.contains("radv") || name.contains("radv")) {
        return Some(PfCost {
            flops_per_s: 1.2e12,
            bytes_per_s: 60e9,
            seconds_per_dispatch: 20e-6,
            gdp_row_s: 32e-6,
        });
    }
    None
}

/// Estimate of every stage of a planned submission: work stages by their
/// units, the rest share what the submission's estimate leaves.
fn stage_estimates(p: &Planned, dispatch_s: f64) -> Vec<f64> {
    let est: Vec<Option<f64>> = p
        .stages
        .iter()
        .zip(&p.live)
        .map(|(s, live)| match s {
            Stage::Work(w) => Some(f64::from(*live) * w.seconds_per_unit + dispatch_s),
            Stage::Indirect { work, .. } => {
                Some(f64::from(work.max_units) * work.seconds_per_unit + dispatch_s)
            }
            _ => None,
        })
        .collect();
    let known: f64 = est.iter().flatten().sum();
    let others = est.iter().filter(|e| e.is_none()).count();
    let share = if others > 0 {
        (p.est_s - known).max(0.0) / others as f64
    } else {
        0.0
    };
    est.into_iter().map(|e| e.unwrap_or(share)).collect()
}

/// What the device measured so far in a chunk: the ratio of measured to
/// estimated time per kernel (pipeline), and over all submissions. A kernel
/// not measured yet is not assumed faster than its estimate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scales {
    /// Over all weighty submissions ([`measured_scale`]).
    pub global: Option<f64>,
    /// Ratios per pipeline: of every weighty submission the kernel ran in.
    pub per: HashMap<u32, Vec<f64>>,
    /// The same scale for every stage (tests).
    pub uniform: Option<f64>,
}

impl Scales {
    /// One scale for every stage.
    pub fn uniform(s: f64) -> Scales {
        Scales {
            uniform: Some(s),
            ..Scales::default()
        }
    }

    /// The scale of a stage.
    pub fn of(&self, stage: &Stage) -> f64 {
        if let Some(u) = self.uniform {
            return u.max(1e-6);
        }
        let fallback = self.global.unwrap_or(1.0).max(1.0);
        match stage {
            Stage::Work(w) | Stage::Indirect { work: w, .. } => self
                .per
                .get(&w.pipeline.0)
                .and_then(|r| combine(r.clone()))
                .unwrap_or(fallback),
            _ => self.global.unwrap_or(1.0),
        }
    }

    /// Learns from submissions that ran (planned, measured seconds).
    pub fn learn(&mut self, items: &[Planned], seconds: &[f64]) {
        let n = items.len().min(seconds.len());
        let top_e = items[..n].iter().map(|p| p.est_s).fold(0.0, f64::max);
        let top_g = seconds[..n].iter().copied().fold(0.0, f64::max);
        for (p, g) in items[..n].iter().zip(&seconds[..n]) {
            // Weighty: not dominated by fixed costs.
            let weighty = (p.est_s >= 0.25 * top_e || *g >= 0.25 * top_g) && *g >= 0.002;
            if !weighty || p.est_s <= 0.0 {
                continue;
            }
            let r = g / p.est_s;
            for st in &p.stages {
                if let Stage::Work(w) | Stage::Indirect { work: w, .. } = st {
                    self.per.entry(w.pipeline.0).or_default().push(r);
                }
            }
        }
    }
}

/// 1.25 times the median and 0.75 times the worst of the ratios, the
/// larger, held to 1/64..8.
fn combine(mut r: Vec<f64>) -> Option<f64> {
    if r.is_empty() {
        return None;
    }
    r.sort_by(f64::total_cmp);
    let median = if r.len() % 2 == 1 {
        r[r.len() / 2]
    } else {
        0.5 * (r[r.len() / 2 - 1] + r[r.len() / 2])
    };
    let s = (1.25 * median).max(0.75 * r[r.len() - 1]);
    (s > 0.0).then(|| s.clamp(1.0 / 64.0, 8.0))
}

/// Packs planned submissions anew: consecutive stages join until the
/// scaled estimate of a submission reaches `target` seconds. Estimates stay
/// in the planner's units (unscaled).
pub fn pack(planned: Vec<Planned>, scales: &Scales, target: f64, dispatch_s: f64) -> Vec<Planned> {
    let mut out: Vec<Planned> = Vec::new();
    let mut cur: Option<Planned> = None;
    let mut cur_scaled = 0.0;
    for p in planned {
        let ests = stage_estimates(&p, dispatch_s);
        for ((stage, live), est) in p.stages.into_iter().zip(p.live).zip(ests) {
            let est_scaled = est * scales.of(&stage);
            let full = cur
                .as_ref()
                .is_some_and(|c| !c.stages.is_empty() && cur_scaled + est_scaled > target);
            if full && let Some(c) = cur.take() {
                out.push(c);
                cur_scaled = 0.0;
            }
            let c = cur.get_or_insert_with(|| Planned {
                label: p.label.clone(),
                stages: Vec::new(),
                live: Vec::new(),
                est_s: 0.0,
            });
            let mut stage = stage;
            let idx = c.stages.len();
            if let Stage::Work(w) | Stage::Indirect { work: w, .. } = &mut stage {
                w.count_source = idx;
            }
            c.stages.push(stage);
            c.live.push(live);
            c.est_s += est;
            cur_scaled += est_scaled;
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

/// Target seconds of a packed submission: the planning budget, raised so
/// that `left` submissions remain for `total` estimated seconds, at most
/// [`HARD_SHARE`] of the hard limit.
pub fn target(budget: f64, hard: f64, total: f64, left: u32) -> f64 {
    // Three quarters of the submissions left, so that splits by the device
    // and estimates that come out short keep the count below the limit.
    let need = if left > 0 {
        total / (0.75 * f64::from(left))
    } else {
        0.0
    };
    budget.max(need).min(HARD_SHARE * hard).max(1e-6)
}

/// Ratio of measured to estimated time over the submissions that carry
/// weight (estimated or measured at a quarter of the largest or more, so
/// that a kind of work the rates underestimate counts even in small
/// submissions): the larger of 1.25
/// times the median and 0.75 times the worst ratio, held to 1/64..8. With
/// packed submissions at 60 % of the hard limit, a submission as far off as
/// the worst one so far still ends at 80 % of the limit.
pub fn measured_scale(estimates: &[f64], seconds: &[f64]) -> Option<f64> {
    let n = estimates.len().min(seconds.len());
    let top = estimates[..n].iter().copied().fold(0.0, f64::max);
    if n == 0 || top <= 0.0 {
        return None;
    }
    let top_s = seconds[..n].iter().copied().fold(0.0, f64::max);
    let mut r: Vec<f64> = estimates[..n]
        .iter()
        .zip(&seconds[..n])
        .filter(|(e, g)| (**e >= 0.25 * top || **g >= 0.25 * top_s) && **e >= 0.05 * top)
        .map(|(e, g)| g / e.max(1e-9))
        .collect();
    combine(std::mem::take(&mut r))
}

/// A planned submission with every stage's estimate in measured units
/// (times `scale`); a stage that cannot be cut, and one unit of a stage that
/// can, are held below 95 % of the hard limit, so that rates that came out
/// too pessimistic never make a chunk impossible to record (the device's
/// abort limit still guards the run).
pub fn scaled(p: &Planned, scales: &Scales, hard: f64, dispatch_s: f64) -> Planned {
    let mut q = p.clone();
    let unit_cap = (0.95 * hard - dispatch_s).max(0.0);
    let mut est = 0.0;
    for (stage, e) in q.stages.iter_mut().zip(stage_estimates(p, dispatch_s)) {
        let k = scales.of(stage);
        est += e * k;
        match stage {
            Stage::Work(w) => {
                w.seconds_per_unit = (w.seconds_per_unit * k).min(unit_cap);
            }
            Stage::Indirect { work, .. } => {
                work.seconds_per_unit *= k;
                let e = f64::from(work.max_units) * work.seconds_per_unit + dispatch_s;
                if e > 0.95 * hard && work.max_units > 0 {
                    work.seconds_per_unit =
                        (0.95 * hard - dispatch_s).max(0.0) / f64::from(work.max_units);
                }
            }
            _ => {}
        }
    }
    q.est_s = est;
    q
}

impl Prefill {
    /// The hard limit per submission.
    fn hard_limit(&self, gpu: &Gpu) -> f64 {
        self.opts.budget_s.unwrap_or(gpu.config().budget_s)
    }

    /// Splits the first plan of a chunk. With re-planning: its first
    /// [`FIRST_WINDOW`] submissions now (cut at a quarter of the budget, so
    /// that rates that are off by up to eight times stay below the limit),
    /// the rest later, packed with the measured scale. Without: the whole
    /// plan, packed to the submission limit.
    pub(super) fn first_window(
        &self,
        gpu: &Gpu,
        planned: Vec<Planned>,
    ) -> (Vec<Planned>, Vec<Planned>) {
        let o = &self.opts;
        if o.profile {
            let hard = self.hard_limit(gpu);
            let mut out = Vec::new();
            for p in &planned {
                let ests = stage_estimates(p, o.cost.seconds_per_dispatch);
                for ((stage, live), est) in p.stages.iter().zip(&p.live).zip(ests) {
                    let mut stage = stage.clone();
                    let label = match &mut stage {
                        Stage::Work(w) | Stage::Indirect { work: w, .. } => {
                            w.count_source = 0;
                            w.label.clone()
                        }
                        Stage::Copy { .. } => format!("{} copy", p.label),
                        Stage::Fill { .. } => format!("{} fill", p.label),
                        Stage::Timestamp { .. } => format!("{} timestamp", p.label),
                    };
                    let one = Planned {
                        label,
                        stages: vec![stage],
                        live: vec![*live],
                        est_s: est,
                    };
                    out.push(scaled(
                        &one,
                        &Scales::uniform(1.0),
                        hard,
                        o.cost.seconds_per_dispatch,
                    ));
                }
            }
            // Recorded in windows: one recording of thousands of single-stage
            // submissions exhausts the descriptor pool.
            let rest = if out.len() > PROFILE_WINDOW {
                out.split_off(PROFILE_WINDOW)
            } else {
                Vec::new()
            };
            return (out, rest);
        }
        if o.adapt {
            let hard = self.hard_limit(gpu);
            let mut now = planned;
            let rest = if now.len() > FIRST_WINDOW {
                now.split_off(FIRST_WINDOW)
            } else {
                Vec::new()
            };
            let now = now
                .iter()
                .map(|p| scaled(p, &Scales::uniform(1.0), hard, o.cost.seconds_per_dispatch))
                .collect();
            return (now, rest);
        }
        if o.max_submissions == 0 {
            return (planned, Vec::new());
        }
        let total: f64 = planned.iter().map(|p| p.est_s).sum();
        let t = target(
            self.budget(gpu),
            self.hard_limit(gpu),
            total,
            o.max_submissions,
        );
        (
            pack(
                planned,
                &Scales::uniform(1.0),
                t,
                o.cost.seconds_per_dispatch,
            ),
            Vec::new(),
        )
    }

    /// Records the next window of a chunk after the current one has run:
    /// the rest is packed with the measured scale first.
    pub(super) fn next_window(&self, gpu: &mut Gpu, run: &mut ChunkRun) -> Result<()> {
        let o = &self.opts;
        // Planned submissions run so far and their measured seconds (a
        // planned submission may run as several device submissions); the
        // window that just ran teaches the scales of its kernels.
        let done = run.item_s.len().min(run.report.estimates.len());
        let window = run.rec.planned.len().min(done);
        run.scales
            .learn(&run.rec.planned[..window], &run.item_s[done - window..done]);
        run.scales.global = measured_scale(&run.report.estimates[..done], &run.item_s[..done])
            .or(run.scales.global);
        let mut pending = std::mem::take(&mut run.pending);
        if o.profile {
            // Single-stage submissions, as planned; only cut into windows.
            let rest = if pending.len() > PROFILE_WINDOW {
                pending.split_off(PROFILE_WINDOW)
            } else {
                Vec::new()
            };
            let rec = Recorded::record(gpu, pending, o.cost.seconds_per_dispatch)?;
            run.report.run.record_s += rec.record_s;
            let old = std::mem::replace(&mut run.rec, rec);
            old.free(gpu);
            run.next = 0;
            run.pending = rest;
            run.windows += 1;
            return Ok(());
        }
        let total: f64 = pending
            .iter()
            .flat_map(|p| {
                p.stages
                    .iter()
                    .zip(stage_estimates(p, o.cost.seconds_per_dispatch))
                    .map(|(s, e)| e * run.scales.of(s))
                    .collect::<Vec<_>>()
            })
            .sum();
        let left = if o.max_submissions > 0 {
            o.max_submissions.saturating_sub(done as u32).max(1)
        } else {
            0
        };
        let t = target(self.budget(gpu), self.hard_limit(gpu), total, left);
        let mut packed = pack(pending, &run.scales, t, o.cost.seconds_per_dispatch);
        let rest = if packed.len() > WINDOW {
            packed.split_off(WINDOW)
        } else {
            Vec::new()
        };
        let r = &mut run.report;
        r.estimates.truncate(done);
        r.labels.truncate(done);
        for p in packed.iter().chain(&rest) {
            r.estimates.push(p.est_s);
            let n = p
                .stages
                .iter()
                .filter(|s| matches!(s, Stage::Work(_) | Stage::Indirect { .. }))
                .count();
            r.labels.push((p.label.clone(), n));
        }
        r.longest_estimate_s = r.estimates.iter().copied().fold(0.0, f64::max);
        // The programs see measured units, so that the device's own
        // splitting by its budget does not cut the packed submissions again.
        let hard = self.hard_limit(gpu);
        let recorded: Vec<Planned> = packed
            .iter()
            .map(|p| scaled(p, &run.scales, hard, o.cost.seconds_per_dispatch))
            .collect();
        let rec = Recorded::record(gpu, recorded, o.cost.seconds_per_dispatch)?;
        r.run.record_s += rec.record_s;
        let old = std::mem::replace(&mut run.rec, rec);
        old.free(gpu);
        run.next = 0;
        run.pending = rest;
        run.windows += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{BufferId, PC_WORDS, PipelineId};

    fn work(units: u32, per: f64) -> Stage {
        super::super::super::ops::work(
            "w".into(),
            PipelineId(0),
            [BufferId(0); crate::device::BINDINGS - 1],
            [0; PC_WORDS],
            1,
            units,
            per,
            true,
        )
    }

    fn planned(n: usize, est: f64) -> Vec<Planned> {
        (0..n)
            .map(|i| Planned {
                label: format!("p{i}"),
                stages: vec![work(4, est / 4.0)],
                live: vec![4],
                est_s: est,
            })
            .collect()
    }

    #[test]
    fn pack_joins_up_to_the_target_and_keeps_order() {
        let p = planned(100, 0.15);
        let packed = pack(p, &Scales::uniform(1.0 / 20.0), 0.2, 0.0);
        // 0.15 s estimated is 7.5 ms at a scale of 1/20: 26 per 0.2 s.
        assert_eq!(packed.len(), 4);
        assert!(packed.iter().all(|q| q.est_s / 20.0 <= 0.2 + 1e-12));
        let stages: usize = packed.iter().map(|q| q.stages.len()).sum();
        assert_eq!(stages, 100);
        for q in &packed {
            for (i, s) in q.stages.iter().enumerate() {
                if let Stage::Work(w) = s {
                    assert_eq!(w.count_source, i);
                }
            }
        }
    }

    #[test]
    fn pack_never_cuts_a_stage() {
        let p = planned(3, 0.5);
        let packed = pack(p, &Scales::uniform(1.0), 0.2, 0.0);
        assert_eq!(packed.len(), 3);
    }

    #[test]
    fn gdp_stages_count_as_recurrence() {
        for l in [
            "layers.1 gdp state",
            "layers.1 gdp pack",
            "layers.1 gdp norms",
            "layers.1 gdp read-out norm",
            "layers.1 gdp convolution",
        ] {
            assert_eq!(category(l), "gdp_recurrence", "{l}");
        }
        assert_eq!(category("layers.2 experts up part 0"), "experts");
    }

    #[test]
    fn kernels_not_measured_yet_are_not_assumed_faster() {
        let mut sc = Scales::default();
        let items = planned(4, 0.1);
        // Kernel 0 ran at a twentieth of its estimate.
        sc.learn(&items, &[0.005, 0.005, 0.005, 0.005]);
        sc.global = Some(0.05);
        assert!((sc.of(&items[0].stages[0]) - 0.0625).abs() < 1e-12);
        let other = super::super::super::ops::work(
            "v".into(),
            PipelineId(7),
            [BufferId(0); crate::device::BINDINGS - 1],
            [0; PC_WORDS],
            1,
            4,
            0.025,
            true,
        );
        assert_eq!(sc.of(&other), 1.0);
        // Small, fixed-cost submissions teach nothing.
        let mut sc = Scales::default();
        sc.learn(&items, &[0.001, 0.001, 0.001, 0.001]);
        assert!(sc.per.is_empty());
    }

    #[test]
    fn target_and_scale_rules() {
        // A cap of 40 submissions for 12 s would need 0.4 s; it is held
        // at 60 % of the hard limit.
        assert!((target(0.1, 0.3, 12.0, 40) - 0.18).abs() < 1e-12);
        assert!((target(0.15, 0.3, 2.0, 40) - 0.15).abs() < 1e-12);
        assert!((target(0.1, 0.3, 3.0, 40) - 0.1).abs() < 1e-12);
        assert!((target(0.05, 0.3, 3.0, 40) - 0.1).abs() < 1e-12);
        let s = measured_scale(&[0.1, 0.1, 0.001], &[0.04, 0.05, 0.002]).unwrap();
        assert!((s - 0.5625).abs() < 1e-12, "{s}");
        // A small submission of a kind the rates underestimate counts by its
        // measured time.
        let s = measured_scale(&[1.0, 0.1], &[0.1, 0.2]).unwrap();
        assert!((s - 1.5).abs() < 1e-12, "{s}");
        let s = measured_scale(&[0.1; 5], &[0.01, 0.01, 0.01, 0.01, 0.05]).unwrap();
        assert!((s - 0.375).abs() < 1e-12, "{s}");
        assert_eq!(measured_scale(&[1.0], &[1000.0]), Some(8.0));
        assert_eq!(measured_scale(&[], &[]), None);
    }
}
