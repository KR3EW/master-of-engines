//! The acceptance rule for a comparison of the device against the reference
//! on the same weights (`vk_generate --compare-ref`).
//!
//! A fixed bound on the largest deviation over all positions depends on how
//! long the run is; the rule here judges the distribution and the decisions
//! instead:
//!
//! * every discrete decision is the same (top-1, drawn tokens, expert
//!   choice; the indexer selection where the run reaches it), except at a
//!   proven near tie: at a position where the reference's distance between
//!   its best and second-best logit is smaller than twice the largest
//!   deviation there, the top-1 and the drawn token may differ (and an
//!   expert row may differ where the router keys tie, as decided by the
//!   caller);
//! * the median of the per-position deviation (largest absolute logit
//!   difference over the RMS of the reference logits) is at most
//!   [`MEDIAN_LIMIT`], its 99th percentile at most [`P99_LIMIT`];
//! * no position reaches the hard limit [`HARD_LIMIT`];
//! * the largest deviation is reported; above [`WARN_LIMIT`] it is a warning,
//!   as are positions whose largest deviation is a quarter of the
//!   reference's top-two gap or more, and a KL divergence (either
//!   direction) with a mean above [`KL_MEAN_WARN`] or a maximum above
//!   [`KL_MAX_WARN`] nats.

use serde_json::{Value, json};

/// Largest median of the deviation over the RMS.
pub const MEDIAN_LIMIT: f64 = 3e-5;
/// Largest 99th percentile of the deviation over the RMS.
pub const P99_LIMIT: f64 = 2e-4;
/// Deviation over the RMS above which a position is reported.
pub const WARN_LIMIT: f64 = 2e-4;
/// Deviation over the RMS that fails a run at any position.
pub const HARD_LIMIT: f64 = 1e-3;
/// Mean KL divergence per position above which a warning is given (nats).
pub const KL_MEAN_WARN: f64 = 1e-7;
/// KL divergence at one position above which a warning is given (nats).
pub const KL_MAX_WARN: f64 = 1e-5;

/// What one position of a comparison gave.
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    /// Position in the sequence.
    pub position: usize,
    /// Largest absolute logit difference over the RMS of the reference
    /// logits.
    pub deviation: f64,
    /// Largest absolute logit difference.
    pub deviation_abs: f64,
    /// Index of the logit with the largest difference.
    pub worst_logit: usize,
    /// Reference: best minus second-best logit.
    pub gap: f64,
    /// Top-1 of the device and of the reference.
    pub top1: (u32, u32),
    /// KL(reference ‖ device) and KL(device ‖ reference) in nats.
    pub kl: (f64, f64),
    /// Drawn tokens (device, reference), where the run drew one.
    pub drawn: Option<(u32, u32)>,
}

impl Position {
    /// Compares the logits of one position.
    pub fn of(position: usize, device: &[f32], reference: &[f32]) -> Position {
        let rms = (reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
            / reference.len().max(1) as f64)
            .sqrt();
        let (mut worst, mut worst_logit) = (0f64, 0usize);
        for (i, (a, b)) in device.iter().zip(reference).enumerate() {
            let d = (f64::from(*a) - f64::from(*b)).abs();
            if d > worst {
                worst = d;
                worst_logit = i;
            }
        }
        let (r1, r2) = top_two(reference);
        Position {
            position,
            deviation: worst / rms.max(1e-30),
            deviation_abs: worst,
            worst_logit,
            gap: f64::from(reference[r1]) - r2.map_or(f64::INFINITY, |j| f64::from(reference[j])),
            top1: (top_two(device).0 as u32, r1 as u32),
            kl: (kl(reference, device), kl(device, reference)),
            drawn: None,
        }
    }

    /// A proven near tie: the reference's top-two gap is smaller than twice
    /// the largest deviation.
    pub fn near_tie(&self) -> bool {
        self.gap < 2.0 * self.deviation_abs
    }

    /// The position as JSON.
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "position": self.position,
            "max_logit_deviation_over_rms": self.deviation,
            "max_logit_deviation": self.deviation_abs,
            "worst_logit": self.worst_logit,
            "reference_top_two_gap": self.gap,
            "near_tie": self.near_tie(),
            "top1": [self.top1.0, self.top1.1],
            "kl_reference_device": self.kl.0,
            "kl_device_reference": self.kl.1,
        });
        if let Some((d, r)) = self.drawn {
            v["drawn"] = json!({ "device": d, "reference": r });
        }
        v
    }
}

fn top_two(v: &[f32]) -> (usize, Option<usize>) {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    let mut second: Option<usize> = None;
    for (i, x) in v.iter().enumerate() {
        if i != best && second.is_none_or(|s| *x > v[s]) {
            second = Some(i);
        }
    }
    (best, second)
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let peak = v.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x)) as f64;
    let lse = peak
        + v.iter()
            .map(|x| (f64::from(*x) - peak).exp())
            .sum::<f64>()
            .ln();
    v.iter().map(|x| f64::from(*x) - lse).collect()
}

/// KL(p ‖ q) of the softmax distributions of two logit rows, in nats.
pub fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter()
        .zip(&lq)
        .map(|(a, b)| a.exp() * (a - b))
        .sum::<f64>()
        .max(0.0)
}

/// The value at quantile `q` (0..=1) of `v` (nearest rank).
pub fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let rank = ((q * s.len() as f64).ceil() as usize).clamp(1, s.len());
    s[rank - 1]
}

/// The decisions besides the per-position ones, as the caller counted them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Decisions {
    /// Expert rows compared.
    pub expert_rows: usize,
    /// Expert rows with another set of experts.
    pub expert_rows_differ: usize,
    /// Of those, rows where the reference's router keys tie at the boundary.
    pub expert_rows_differ_on_near_tie: usize,
    /// The prefill path gave other bits than the write path (rows).
    pub prefill_mismatches: usize,
    /// The device's draw differs from the host sampler on the device logits.
    pub device_draw_mismatches: usize,
}

/// The verdict over all positions.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// Accepted by the rule.
    pub ok: bool,
    /// Why not, if not.
    pub failures: Vec<String>,
    /// What is worth a look without failing the run.
    pub warnings: Vec<String>,
    /// The summary as JSON (median, 99th percentile, maximum with position,
    /// positions over the warning limit, top-1 and draws, KL).
    pub summary: Value,
}

/// Judges a comparison by the rule of the module text.
pub fn judge(positions: &[Position], d: &Decisions) -> Verdict {
    let dev: Vec<f64> = positions.iter().map(|p| p.deviation).collect();
    let median = quantile(&dev, 0.5);
    let p99 = quantile(&dev, 0.99);
    let worst = positions
        .iter()
        .max_by(|a, b| a.deviation.total_cmp(&b.deviation));
    let max = worst.map_or(0.0, |p| p.deviation);
    let over_warn = dev.iter().filter(|x| **x > WARN_LIMIT).count();
    let mut failures = Vec::new();
    let mut warnings = Vec::new();
    let top1_differ: Vec<&Position> = positions.iter().filter(|p| p.top1.0 != p.top1.1).collect();
    let top1_unexplained = top1_differ.iter().filter(|p| !p.near_tie()).count();
    let drawn: Vec<&Position> = positions.iter().filter(|p| p.drawn.is_some()).collect();
    let drawn_differ: Vec<&&Position> = drawn
        .iter()
        .filter(|p| p.drawn.is_some_and(|(a, b)| a != b))
        .collect();
    let drawn_unexplained = drawn_differ.iter().filter(|p| !p.near_tie()).count();
    if top1_unexplained > 0 {
        failures.push(format!(
            "top-1 differs at {top1_unexplained} positions without a near tie"
        ));
    }
    if drawn_unexplained > 0 {
        failures.push(format!(
            "the drawn token differs at {drawn_unexplained} positions without a near tie"
        ));
    }
    if d.expert_rows_differ > d.expert_rows_differ_on_near_tie {
        failures.push(format!(
            "{} expert rows differ without a tie of the router keys",
            d.expert_rows_differ - d.expert_rows_differ_on_near_tie
        ));
    }
    if d.prefill_mismatches > 0 {
        failures.push(format!(
            "the prefill path differs from the write path in {} values",
            d.prefill_mismatches
        ));
    }
    if d.device_draw_mismatches > 0 {
        failures.push(format!(
            "the device drew another token than the host sampler on the device logits at {} positions",
            d.device_draw_mismatches
        ));
    }
    if median > MEDIAN_LIMIT {
        failures.push(format!("median deviation {median:.3e} > {MEDIAN_LIMIT:e}"));
    }
    if p99 > P99_LIMIT {
        failures.push(format!("99th percentile {p99:.3e} > {P99_LIMIT:e}"));
    }
    if max >= HARD_LIMIT {
        failures.push(format!(
            "deviation {max:.3e} at position {} reaches the hard limit {HARD_LIMIT:e}",
            worst.map_or(0, |p| p.position)
        ));
    }
    if max > WARN_LIMIT {
        warnings.push(format!(
            "largest deviation {max:.3e} at position {} is above {WARN_LIMIT:e} ({over_warn} positions above it)",
            worst.map_or(0, |p| p.position)
        ));
    }
    let gap_close = positions
        .iter()
        .filter(|p| p.deviation_abs >= p.gap / 4.0)
        .count();
    if gap_close > 0 {
        warnings.push(format!(
            "{gap_close} positions deviate by a quarter of the reference's top-two gap or more"
        ));
    }
    if !top1_differ.is_empty() || !drawn_differ.is_empty() {
        warnings.push(format!(
            "{} top-1 and {} draws differ on near ties",
            top1_differ.len() - top1_unexplained,
            drawn_differ.len() - drawn_unexplained
        ));
    }
    let n = positions.len().max(1) as f64;
    let kl_rd: Vec<f64> = positions.iter().map(|p| p.kl.0).collect();
    let kl_dr: Vec<f64> = positions.iter().map(|p| p.kl.1).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let maxv = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    for (name, v) in [
        ("KL(reference || device)", &kl_rd),
        ("KL(device || reference)", &kl_dr),
    ] {
        if mean(v) > KL_MEAN_WARN || maxv(v) > KL_MAX_WARN {
            warnings.push(format!(
                "{name}: mean {:.3e}, max {:.3e} nats",
                mean(v),
                maxv(v)
            ));
        }
    }
    let summary = json!({
        "rule": "decisions equal except at near ties; median <= 3e-5 and 99th percentile <= 2e-4 of the RMS; no position at 1e-3; maximum reported, above 2e-4 a warning",
        "positions": positions.len(),
        "median_deviation_over_rms": median,
        "p99_deviation_over_rms": p99,
        "max_deviation_over_rms": max,
        "max_deviation_position": worst.map(|p| p.position),
        "positions_over_2e-4": over_warn,
        "positions_within_a_quarter_of_the_gap": gap_close,
        "top1_equal": positions.len() - top1_differ.len(),
        "top1_differ_on_near_tie": top1_differ.len() - top1_unexplained,
        "drawn_checked": drawn.len(),
        "drawn_equal": drawn.len() - drawn_differ.len(),
        "kl_reference_device": { "mean": mean(&kl_rd), "max": maxv(&kl_rd) },
        "kl_device_reference": { "mean": mean(&kl_dr), "max": maxv(&kl_dr) },
    });
    Verdict {
        ok: failures.is_empty(),
        failures,
        warnings,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(position: usize, dev: f64, gap: f64, top1_same: bool) -> Position {
        Position {
            position,
            deviation: dev,
            deviation_abs: dev,
            worst_logit: 0,
            gap,
            top1: (1, if top1_same { 1 } else { 2 }),
            kl: (0.0, 0.0),
            drawn: None,
        }
    }

    #[test]
    fn one_outlier_above_the_old_bound_is_only_a_warning() {
        // The fast-v0 case of the first night: 2.002e-4 at one position of
        // 133, all decisions equal.
        let mut p: Vec<Position> = (0..133).map(|i| pos(i, 2e-5, 1.0, true)).collect();
        p[57].deviation = 2.002e-4;
        let v = judge(&p, &Decisions::default());
        assert!(v.ok, "{:?}", v.failures);
        assert_eq!(v.summary["positions_over_2e-4"], 1);
        assert_eq!(v.summary["max_deviation_position"], 57);
        assert!(v.warnings.iter().any(|w| w.contains("largest deviation")));
    }

    #[test]
    fn median_percentile_hard_limit_and_decisions_fail_a_run() {
        let wide: Vec<Position> = (0..100).map(|i| pos(i, 5e-5, 1.0, true)).collect();
        assert!(!judge(&wide, &Decisions::default()).ok);
        let mut tail: Vec<Position> = (0..100).map(|i| pos(i, 1e-5, 1.0, true)).collect();
        for p in tail.iter_mut().take(3) {
            p.deviation = 3e-4;
        }
        assert!(!judge(&tail, &Decisions::default()).ok);
        let mut hard: Vec<Position> = (0..1000).map(|i| pos(i, 1e-5, 1.0, true)).collect();
        hard[3].deviation = 1.2e-3;
        assert!(!judge(&hard, &Decisions::default()).ok);
        let mut flip: Vec<Position> = (0..100).map(|i| pos(i, 1e-5, 1.0, true)).collect();
        flip[9] = pos(9, 1e-5, 1.0, false);
        assert!(!judge(&flip, &Decisions::default()).ok);
        // A flip on a near tie (gap below twice the deviation) passes.
        flip[9] = pos(9, 1e-5, 1.5e-5, false);
        let v = judge(&flip, &Decisions::default());
        assert!(v.ok, "{:?}", v.failures);
        let experts = Decisions {
            expert_rows: 10,
            expert_rows_differ: 1,
            ..Decisions::default()
        };
        let ok: Vec<Position> = (0..10).map(|i| pos(i, 1e-5, 1.0, true)).collect();
        assert!(!judge(&ok, &experts).ok);
    }

    #[test]
    fn positions_from_logits() {
        let reference = [1.0f32, 3.0, 2.0, 0.5];
        let device = [1.0f32, 3.0001, 2.0, 0.5];
        let p = Position::of(4, &device, &reference);
        assert_eq!(p.top1, (1, 1));
        assert_eq!(p.worst_logit, 1);
        assert!((p.gap - 1.0).abs() < 1e-12);
        assert!(p.kl.0 > 0.0 && p.kl.1 > 0.0);
        assert!(kl(&reference, &reference).abs() < 1e-15);
        assert_eq!(quantile(&[3.0, 1.0, 2.0], 0.5), 2.0);
        assert_eq!(
            quantile(&(1..=100).map(f64::from).collect::<Vec<_>>(), 0.99),
            99.0
        );
    }
}
