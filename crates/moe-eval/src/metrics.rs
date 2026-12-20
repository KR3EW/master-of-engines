//! Per-position metrics from two rows of logits.
//!
//! Both rows are logits over the same vocabulary for the same position and the same prefix.
//! All arithmetic is done in `f64` on log-probabilities relative to the row maximum, so a row
//! with logits around 30 and one with logits around −30 are treated alike and nothing
//! overflows.
//!
//! # Definitions
//!
//! With `p = softmax(reference)` and `q = softmax(candidate)`:
//!
//! - **KL divergence** `KL(p ‖ q) = Σ p_i · (ln p_i − ln q_i)` in nats. It is evaluated as
//!   `Σ [p_i · (ln p_i − ln q_i) + q_i − p_i]`: the added terms sum to zero, every summand is
//!   non-negative in exact arithmetic, and identical rows give exactly `0.0`. Rounding can
//!   still leave a sum of the order of −1e-17; it is clamped to zero.
//! - **Top-1**: the token with the largest logit, ties broken by the smaller ID.
//! - **Top-k overlap**: `|topk(p) ∩ topk(q)| / k` (same tie rule).
//! - **Reference margin**: largest minus second largest reference logit, i.e. the log-odds
//!   between the two most likely tokens. A small margin marks a near-tie, where a different
//!   top-1 says little about accuracy.
//! - **Logit error**: `d_i = candidate_i − reference_i`; reported are `max |d_i|`,
//!   `mean |d_i|` and the *centred* maximum `max |d_i − mean(d)|`. Logits are only defined up
//!   to an additive constant, so the centred value is the one that says something about the
//!   distribution; the raw values show what a backend actually computed.
//! - **Negative log-likelihood** of the token that really follows (`−ln p_target`,
//!   `−ln q_target`), the ingredient of perplexity.

use crate::error::{Error, Result, Side};

/// Settings of the per-position comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricConfig {
    /// Size of the top-k sets that are compared (1 to 4096).
    pub top_k: usize,
    /// A position counts as a near-tie if the reference margin (top-1 logit minus top-2
    /// logit, in nats) is below this value.
    pub near_tie_margin: f64,
}

impl Default for MetricConfig {
    fn default() -> Self {
        MetricConfig {
            top_k: 10,
            near_tie_margin: 0.1,
        }
    }
}

impl MetricConfig {
    /// Checks the ranges.
    pub fn validate(&self) -> Result<()> {
        if self.top_k == 0 || self.top_k > 4096 {
            return Err(Error::Config(format!(
                "top_k must be between 1 and 4096, found {}",
                self.top_k
            )));
        }
        if !(self.near_tie_margin >= 0.0 && self.near_tie_margin.is_finite()) {
            return Err(Error::Config(format!(
                "near_tie_margin must be finite and not negative, found {}",
                self.near_tie_margin
            )));
        }
        Ok(())
    }
}

/// The numbers of one position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionMetrics {
    /// `KL(reference ‖ candidate)` in nats, never negative.
    pub kl: f64,
    /// Most likely token of the reference.
    pub ref_top1: u32,
    /// Most likely token of the candidate.
    pub cand_top1: u32,
    /// Largest minus second largest reference logit (infinite for a vocabulary of one).
    pub ref_margin: f64,
    /// Share of the reference top-k set that is also in the candidate top-k set (0 to 1).
    pub topk_overlap: f64,
    /// `max |candidate_i − reference_i|`.
    pub logit_err_max: f64,
    /// `mean |candidate_i − reference_i|`.
    pub logit_err_mean: f64,
    /// `max |d_i − mean(d)|` with `d = candidate − reference`: invariant against a constant
    /// shift of either row.
    pub logit_err_centered_max: f64,
    /// `−ln p_target` of the reference, if the position has a target token.
    pub ref_nll: Option<f64>,
    /// `−ln q_target` of the candidate, if the position has a target token.
    pub cand_nll: Option<f64>,
}

impl PositionMetrics {
    /// Whether both sides agree on the most likely token.
    pub fn top1_match(&self) -> bool {
        self.ref_top1 == self.cand_top1
    }

    /// Whether the reference is a near-tie under the given margin.
    pub fn near_tie(&self, margin: f64) -> bool {
        self.ref_margin < margin
    }
}

/// Reusable buffers for [`compare_rows`] (two `f64` per vocabulary entry).
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    ref_exp: Vec<f64>,
    cand_exp: Vec<f64>,
    ref_top: Vec<(f32, u32)>,
    cand_top: Vec<(f32, u32)>,
}

/// Maximum of a row and a check that every value is finite.
fn checked_max(row: &[f32], side: Side) -> Result<f64> {
    let mut max = f32::NEG_INFINITY;
    for (index, &value) in row.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::NonFinite { side, index });
        }
        if value > max {
            max = value;
        }
    }
    Ok(f64::from(max))
}

/// Fills `out` with `exp(row_i − max)` and returns `ln Σ exp(row_i − max)`.
fn exp_relative(row: &[f32], max: f64, out: &mut Vec<f64>) -> f64 {
    out.clear();
    out.reserve(row.len());
    let mut sum = 0.0f64;
    for &value in row {
        let e = (f64::from(value) - max).exp();
        sum += e;
        out.push(e);
    }
    sum.ln()
}

/// The `k` largest entries of a row as `(logit, token)`, in rank order: larger logit first,
/// on a tie the smaller token ID first.
pub fn top_k(row: &[f32], k: usize, out: &mut Vec<(f32, u32)>) {
    out.clear();
    let k = k.min(row.len());
    if k == 0 {
        return;
    }
    for (index, &value) in row.iter().enumerate() {
        if out.len() == k {
            // Tokens arrive in ascending ID order, so an equal value never displaces.
            if value <= out[k - 1].0 {
                continue;
            }
            out.pop();
        }
        let at = out.partition_point(|&(v, _)| v >= value);
        out.insert(at, (value, index as u32));
    }
}

/// `ln Σ exp(row_i)` in `f64`, relative to the row maximum.
pub fn log_sum_exp(row: &[f32]) -> f64 {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    if !max.is_finite() {
        return f64::from(max);
    }
    let max = f64::from(max);
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    max + sum.ln()
}

/// Compares the logits of one position.
///
/// `target` is the token that really follows this position in the text, if there is one; it
/// is only used for the negative log-likelihoods.
pub fn compare_rows(
    reference: &[f32],
    candidate: &[f32],
    target: Option<u32>,
    config: &MetricConfig,
    scratch: &mut Scratch,
) -> Result<PositionMetrics> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(Error::RowLength {
            reference: reference.len(),
            candidate: candidate.len(),
        });
    }
    let vocab = reference.len();
    if let Some(target) = target
        && target as usize >= vocab
    {
        return Err(Error::TargetOutOfRange { target, vocab });
    }

    let ref_max = checked_max(reference, Side::Reference)?;
    let cand_max = checked_max(candidate, Side::Candidate)?;
    let ref_ln_z = exp_relative(reference, ref_max, &mut scratch.ref_exp);
    let cand_ln_z = exp_relative(candidate, cand_max, &mut scratch.cand_exp);
    let ref_z = ref_ln_z.exp();
    let cand_z = cand_ln_z.exp();

    let mut kl = 0.0f64;
    let mut diff_sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut diff_min = f64::INFINITY;
    let mut diff_max = f64::NEG_INFINITY;
    for i in 0..vocab {
        let r = f64::from(reference[i]);
        let c = f64::from(candidate[i]);
        let ln_p = (r - ref_max) - ref_ln_z;
        let ln_q = (c - cand_max) - cand_ln_z;
        let p = scratch.ref_exp[i] / ref_z;
        let q = scratch.cand_exp[i] / cand_z;
        kl += p * (ln_p - ln_q) + (q - p);

        let d = c - r;
        diff_sum += d;
        abs_sum += d.abs();
        diff_min = diff_min.min(d);
        diff_max = diff_max.max(d);
    }
    let diff_mean = diff_sum / vocab as f64;

    let k = config.top_k.min(vocab);
    top_k(reference, k.max(2), &mut scratch.ref_top);
    top_k(candidate, k.max(2), &mut scratch.cand_top);
    let ref_margin = match scratch.ref_top.get(1) {
        Some(second) => f64::from(scratch.ref_top[0].0) - f64::from(second.0),
        None => f64::INFINITY,
    };
    let cand_set = &scratch.cand_top[..k];
    let shared = scratch.ref_top[..k]
        .iter()
        .filter(|(_, token)| cand_set.iter().any(|(_, other)| other == token))
        .count();

    let nll = |row: &[f32], max: f64, ln_z: f64| {
        target.map(|t| -((f64::from(row[t as usize]) - max) - ln_z))
    };

    Ok(PositionMetrics {
        kl: kl.max(0.0),
        ref_top1: scratch.ref_top[0].1,
        cand_top1: scratch.cand_top[0].1,
        ref_margin,
        topk_overlap: shared as f64 / k as f64,
        logit_err_max: diff_max.abs().max(diff_min.abs()),
        logit_err_mean: abs_sum / vocab as f64,
        logit_err_centered_max: (diff_max - diff_mean).max(diff_mean - diff_min),
        ref_nll: nll(reference, ref_max, ref_ln_z),
        cand_nll: nll(candidate, cand_max, cand_ln_z),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmp(reference: &[f32], candidate: &[f32], target: Option<u32>) -> PositionMetrics {
        compare_rows(
            reference,
            candidate,
            target,
            &MetricConfig {
                top_k: 2,
                near_tie_margin: 0.1,
            },
            &mut Scratch::default(),
        )
        .unwrap()
    }

    /// Logits that give exactly the listed probabilities (up to f32 rounding of the log).
    fn logits_of(probabilities: &[f64]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln() as f32).collect()
    }

    #[test]
    fn hand_computed_two_token_distribution() {
        // p = (1/2, 1/2), q = (1/4, 3/4):
        // KL = 1/2 ln(1/2 / 1/4) + 1/2 ln(1/2 / 3/4) = 1/2 ln 2 + 1/2 ln(2/3)
        //    = 1/2 ln(4/3) = 0.143841036...
        let m = cmp(&logits_of(&[0.5, 0.5]), &logits_of(&[0.25, 0.75]), Some(1));
        assert!((m.kl - 0.143_841_036_225_890_4).abs() < 1e-7, "{}", m.kl);
        // Reference is an exact tie: token 0 wins by the smaller ID, margin 0.
        assert_eq!(m.ref_top1, 0);
        assert_eq!(m.cand_top1, 1);
        assert!(!m.top1_match());
        assert_eq!(m.ref_margin, 0.0);
        assert!(m.near_tie(0.1));
        // Target token 1: −ln(1/2) and −ln(3/4).
        assert!((m.ref_nll.unwrap() - std::f64::consts::LN_2).abs() < 1e-7);
        assert!((m.cand_nll.unwrap() - 0.287_682_072_451_780_9).abs() < 1e-7);
    }

    #[test]
    fn hand_computed_three_token_distribution() {
        // p = (0.7, 0.2, 0.1), q = (0.5, 0.3, 0.2)
        // KL = 0.7 ln 1.4 + 0.2 ln(2/3) + 0.1 ln(1/2)
        //    = 0.235530564 − 0.081093022 − 0.069314718 = 0.085122824
        let m = cmp(
            &logits_of(&[0.7, 0.2, 0.1]),
            &logits_of(&[0.5, 0.3, 0.2]),
            None,
        );
        let expected = 0.7 * (1.4f64).ln() + 0.2 * (2.0f64 / 3.0).ln() + 0.1 * (0.5f64).ln();
        assert!((expected - 0.085_122_824).abs() < 1e-8);
        assert!((m.kl - expected).abs() < 1e-7, "{}", m.kl);
        assert!(m.top1_match());
        assert_eq!(m.topk_overlap, 1.0);
        // Margin: ln 0.7 − ln 0.2 = ln 3.5.
        assert!((m.ref_margin - (3.5f64).ln()).abs() < 1e-6);
        assert_eq!(m.ref_nll, None);
    }

    #[test]
    fn hand_computed_logit_errors() {
        let reference = [1.0f32, 2.0, 3.0, 4.0];
        let candidate = [1.5f32, 2.0, 2.0, 5.0];
        // d = (0.5, 0, −1, 1): max |d| = 1, mean |d| = 0.625, mean d = 0.125,
        // centred maximum = max(1 − 0.125, 0.125 + 1) = 1.125.
        let m = cmp(&reference, &candidate, None);
        assert_eq!(m.logit_err_max, 1.0);
        assert_eq!(m.logit_err_mean, 0.625);
        assert_eq!(m.logit_err_centered_max, 1.125);
        // Top-2 sets: reference {3, 2}, candidate {3, 1} (2.0 ties at tokens 1 and 2, the
        // smaller ID wins): overlap 1/2.
        assert_eq!(m.topk_overlap, 0.5);
    }

    #[test]
    fn identical_rows_give_exact_zero() {
        let row: Vec<f32> = (0..1000)
            .map(|i| ((i * 37 % 101) as f32) * 0.37 - 9.0)
            .collect();
        let m = cmp(&row, &row, Some(5));
        assert_eq!(m.kl, 0.0);
        assert_eq!(m.logit_err_max, 0.0);
        assert_eq!(m.logit_err_mean, 0.0);
        assert_eq!(m.logit_err_centered_max, 0.0);
        assert_eq!(m.topk_overlap, 1.0);
        assert!(m.top1_match());
        assert_eq!(m.ref_nll, m.cand_nll);
    }

    #[test]
    fn large_magnitudes_do_not_overflow() {
        let reference = [900.0f32, 899.0, -900.0];
        let candidate = [-900.0f32, -901.0, -2700.0];
        let m = cmp(&reference, &candidate, None);
        // Same distribution over the first two tokens; the third has probability zero on
        // both sides.
        assert!(m.kl < 1e-12, "{}", m.kl);
        assert!(m.kl.is_finite());
    }

    #[test]
    fn rejects_bad_input() {
        let mut scratch = Scratch::default();
        let config = MetricConfig::default();
        assert!(matches!(
            compare_rows(&[1.0], &[1.0, 2.0], None, &config, &mut scratch),
            Err(Error::RowLength { .. })
        ));
        assert!(matches!(
            compare_rows(&[], &[], None, &config, &mut scratch),
            Err(Error::RowLength { .. })
        ));
        assert!(matches!(
            compare_rows(&[1.0, f32::NAN], &[1.0, 2.0], None, &config, &mut scratch),
            Err(Error::NonFinite {
                side: Side::Reference,
                index: 1
            })
        ));
        assert!(matches!(
            compare_rows(
                &[1.0, 2.0],
                &[f32::INFINITY, 2.0],
                None,
                &config,
                &mut scratch
            ),
            Err(Error::NonFinite {
                side: Side::Candidate,
                index: 0
            })
        ));
        assert!(matches!(
            compare_rows(&[1.0, 2.0], &[1.0, 2.0], Some(2), &config, &mut scratch),
            Err(Error::TargetOutOfRange { .. })
        ));
        assert!(MetricConfig { top_k: 0, ..config }.validate().is_err());
        assert!(
            MetricConfig {
                near_tie_margin: f64::NAN,
                ..config
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn top_k_orders_by_value_then_id() {
        let mut out = Vec::new();
        top_k(&[1.0, 5.0, 3.0, 5.0, 3.0, 0.0], 4, &mut out);
        assert_eq!(out, vec![(5.0, 1), (5.0, 3), (3.0, 2), (3.0, 4)]);
        top_k(&[1.0, 2.0], 5, &mut out);
        assert_eq!(out, vec![(2.0, 1), (1.0, 0)]);
    }

    #[test]
    fn vocabulary_of_one() {
        let m = cmp(&[3.0], &[-2.0], Some(0));
        assert_eq!(m.kl, 0.0);
        assert_eq!(m.ref_margin, f64::INFINITY);
        assert_eq!(m.topk_overlap, 1.0);
        assert_eq!(m.ref_nll, Some(0.0));
    }

    #[test]
    fn log_sum_exp_matches_direct_sum() {
        let row = [0.5f32, -1.0, 2.0];
        let direct: f64 = row.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln();
        assert!((log_sum_exp(&row) - direct).abs() < 1e-12);
    }
}
