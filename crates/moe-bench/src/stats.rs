//! Statistics exactly as `leaderboard/tools/validate.py` computes them.

use serde::Serialize;

/// Summary of the counted runs of one metric.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Summary {
    /// Every counted run, in order.
    pub runs: Vec<f64>,
    /// Median of the runs.
    pub median: f64,
    /// Smallest run.
    pub min: f64,
    /// Largest run.
    pub max: f64,
    /// Sample standard deviation (n - 1) divided by the mean, times 100.
    pub cv_pct: f64,
    /// True if `cv_pct` is above the noise limit of the suite.
    pub noisy: bool,
    /// Indices of runs that are far away from the median (a sign of foreign load).
    pub outliers: Vec<usize>,
}

/// Rounds to three decimals, the precision used in result files.
#[must_use]
pub fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// Median of a non-empty slice; 0 for an empty one.
#[must_use]
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    }
}

/// Percentile by the nearest-rank method (`pct` in 0..=100); 0 for an empty slice.
#[must_use]
pub fn percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank.min(sorted.len()) - 1]
}

/// Coefficient of variation in percent (sample standard deviation over mean).
#[must_use]
pub fn cv_pct(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if mean <= 0.0 {
        return 0.0;
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    variance.sqrt() / mean * 100.0
}

/// Summarises raw runs. The runs are rounded first and the statistics are computed from the
/// rounded values, so that a validator recomputing them gets the same numbers.
#[must_use]
pub fn summarise(raw: &[f64], noisy_cv_pct: f64, outlier_pct: f64) -> Summary {
    let runs: Vec<f64> = raw.iter().copied().map(round3).collect();
    let mid = median(&runs);
    let spread = cv_pct(&runs);
    let outliers = runs
        .iter()
        .enumerate()
        .filter(|(_, value)| mid > 0.0 && ((*value - mid).abs() / mid * 100.0) > outlier_pct)
        .map(|(index, _)| index)
        .collect();
    Summary {
        median: round3(mid),
        min: runs
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(f64::MAX),
        max: runs.iter().copied().fold(0.0, f64::max),
        cv_pct: round3(spread),
        noisy: spread > noisy_cv_pct,
        outliers,
        runs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_statistics() {
        // python3: statistics.median / stdev / fmean of the same list.
        let runs = [41.2, 40.9, 41.5, 39.8, 41.0];
        let summary = summarise(&runs, 5.0, 15.0);
        assert!((summary.median - 41.0).abs() < 1e-9);
        assert!((summary.min - 39.8).abs() < 1e-9);
        assert!((summary.max - 41.5).abs() < 1e-9);
        assert!((summary.cv_pct - 1.580).abs() < 1e-3, "{}", summary.cv_pct);
        assert!(!summary.noisy);
        assert!(summary.outliers.is_empty());
    }

    #[test]
    fn marks_noise_and_outliers() {
        let summary = summarise(&[10.0, 10.1, 9.9, 10.0, 5.0], 5.0, 15.0);
        assert!(summary.noisy);
        assert_eq!(summary.outliers, vec![4]);
    }

    #[test]
    fn percentile_is_nearest_rank() {
        let values = [1.0, 2.0, 3.0, 4.0];
        assert!((percentile(&values, 95.0) - 4.0).abs() < 1e-12);
        assert!((percentile(&values, 50.0) - 2.0).abs() < 1e-12);
        assert!((median(&values) - 2.5).abs() < 1e-12);
    }
}
