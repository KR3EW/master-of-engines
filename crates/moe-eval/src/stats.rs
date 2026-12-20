//! Aggregation over positions and texts, with bootstrap confidence intervals.
//!
//! Positions of one text are not independent (they share a prefix, a topic, a language), so
//! the uncertainty of a corpus-wide number is estimated by resampling **texts**, not
//! positions: a replicate draws as many texts as the corpus has, with replacement, pools their
//! positions and evaluates the statistic. The interval is the central share of the replicate
//! values (percentile bootstrap). The random numbers come from a fixed seed, so the same
//! measurement always reports the same interval.
//!
//! Quantiles (median, 99th percentile) use the nearest-rank rule: the value at rank
//! `ceil(q · n)` of the sorted values. The result is always an observed value.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::metrics::{MetricConfig, PositionMetrics};

/// Settings of the bootstrap.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BootstrapConfig {
    /// Number of replicates.
    pub resamples: usize,
    /// Seed of the resampling.
    pub seed: u64,
    /// Confidence level, e.g. `0.95`.
    pub level: f64,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        BootstrapConfig {
            resamples: 1000,
            seed: 0x4D6F_4500_6576_616C,
            level: 0.95,
        }
    }
}

impl BootstrapConfig {
    /// Checks the ranges.
    pub fn validate(&self) -> Result<()> {
        if self.resamples < 10 || self.resamples > 1_000_000 {
            return Err(Error::Config(format!(
                "bootstrap resamples must be between 10 and 1000000, found {}",
                self.resamples
            )));
        }
        if !(self.level > 0.0 && self.level < 1.0) {
            return Err(Error::Config(format!(
                "bootstrap level must be between 0 and 1, found {}",
                self.level
            )));
        }
        Ok(())
    }
}

/// A confidence interval.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// Lower end.
    pub lo: f64,
    /// Upper end.
    pub hi: f64,
}

/// SplitMix64 (Steele, Lea, Flood 2014; public domain constants): the generator behind the
/// resampling. Not used anywhere near sampling of tokens.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// A generator with the given seed.
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..n` (`n > 0`); the bias is below `n / 2^64`.
    pub fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}

/// The value at rank `ceil(q · n)` of the values, which are reordered. `None` if empty.
pub fn quantile(values: &mut [f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let n = values.len();
    let rank = ((q * n as f64).ceil() as usize).clamp(1, n);
    let (_, value, _) = values.select_nth_unstable_by(rank - 1, f64::total_cmp);
    Some(*value)
}

/// Percentile-bootstrap interval of a statistic over texts.
///
/// `stat` receives the indices of the texts of one replicate (with repetitions) and returns
/// the statistic, or `None` if it is undefined for that replicate. Every call of this function
/// with the same `texts` and `config` sees the same replicates, so intervals of different
/// statistics belong to the same resampling. Returns `None` for fewer than two texts or if
/// the statistic is undefined in more than half of the replicates.
pub fn bootstrap_interval(
    texts: usize,
    config: &BootstrapConfig,
    mut stat: impl FnMut(&[usize]) -> Option<f64>,
) -> Option<Interval> {
    if texts < 2 {
        return None;
    }
    let mut rng = SplitMix64::new(config.seed);
    let mut draw = vec![0usize; texts];
    let mut values = Vec::with_capacity(config.resamples);
    for _ in 0..config.resamples {
        for slot in &mut draw {
            *slot = rng.below(texts);
        }
        if let Some(value) = stat(&draw)
            && !value.is_nan()
        {
            values.push(value);
        }
    }
    if values.len() * 2 < config.resamples {
        return None;
    }
    let tail = (1.0 - config.level) / 2.0;
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    let lo_rank = ((tail * n as f64).floor() as usize).min(n - 1);
    let hi_rank = (((1.0 - tail) * n as f64).ceil() as usize).clamp(1, n) - 1;
    Some(Interval {
        lo: values[lo_rank],
        hi: values[hi_rank],
    })
}

/// Confidence intervals of the main numbers of a [`Summary`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceIntervals {
    /// Confidence level.
    pub level: f64,
    /// Number of replicates.
    pub resamples: usize,
    /// Seed of the resampling.
    pub seed: u64,
    /// Interval of the mean KL divergence.
    pub kl_mean: Interval,
    /// Interval of the median KL divergence.
    pub kl_median: Interval,
    /// Interval of the 99th percentile of the KL divergence.
    pub kl_p99: Interval,
    /// Interval of the top-1 agreement.
    pub top1_agreement: Interval,
    /// Interval of the top-1 agreement on positions that are not near-ties.
    pub top1_agreement_decided: Option<Interval>,
    /// Interval of the top-k overlap.
    pub topk_agreement: Interval,
    /// Interval of the perplexity ratio.
    pub ppl_ratio: Option<Interval>,
}

/// The numbers of one comparison over a set of texts.
///
/// KL divergences are in nats, agreements and shares are fractions between 0 and 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    /// Number of texts.
    pub texts: usize,
    /// Number of compared positions.
    pub positions: usize,
    /// Mean `KL(reference ‖ candidate)` over all positions.
    pub kl_mean: f64,
    /// Median of the KL divergence.
    pub kl_median: f64,
    /// 99th percentile of the KL divergence.
    pub kl_p99: f64,
    /// Largest KL divergence of any position.
    pub kl_max: f64,
    /// Share of positions where both sides have the same most likely token.
    pub top1_agreement: f64,
    /// Size of the compared top-k sets.
    pub top_k: usize,
    /// Mean share of the reference top-k set found in the candidate top-k set.
    pub topk_agreement: f64,
    /// Margin (top-1 minus top-2 reference logit, nats) below which a position is a near-tie.
    pub near_tie_margin: f64,
    /// Number of near-tie positions.
    pub near_tie_positions: usize,
    /// Share of near-tie positions.
    pub near_tie_share: f64,
    /// Top-1 agreement on positions that are not near-ties: the number to judge by.
    pub top1_agreement_decided: Option<f64>,
    /// Top-1 agreement on near-tie positions only.
    pub top1_agreement_near_tie: Option<f64>,
    /// Largest absolute logit difference of any position and token.
    pub logit_err_max: f64,
    /// Mean absolute logit difference.
    pub logit_err_mean: f64,
    /// Largest absolute logit difference after removing the mean difference per position.
    pub logit_err_centered_max: f64,
    /// Number of positions with a target token (basis of the perplexities).
    pub ppl_positions: usize,
    /// Perplexity of the reference on the corpus.
    pub ppl_reference: Option<f64>,
    /// Perplexity of the candidate on the corpus.
    pub ppl_candidate: Option<f64>,
    /// `ppl_candidate / ppl_reference`.
    pub ppl_ratio: Option<f64>,
    /// Mean negative log-likelihood of the candidate minus that of the reference (nats per
    /// token); `ln(ppl_ratio)`.
    pub nll_delta: Option<f64>,
    /// Bootstrap confidence intervals over texts, if requested and at least two texts.
    pub ci: Option<ConfidenceIntervals>,
}

/// Sums of one text, so replicates of the mean-type statistics cost one addition per text.
#[derive(Clone, Debug, Default)]
struct TextSums {
    n: usize,
    kl: f64,
    top1: usize,
    topk: f64,
    near: usize,
    near_match: usize,
    nll_n: usize,
    ref_nll: f64,
    cand_nll: f64,
}

impl TextSums {
    fn of(text: &[PositionMetrics], margin: f64) -> Self {
        let mut sums = TextSums::default();
        for m in text {
            sums.n += 1;
            sums.kl += m.kl;
            sums.top1 += usize::from(m.top1_match());
            sums.topk += m.topk_overlap;
            if m.near_tie(margin) {
                sums.near += 1;
                sums.near_match += usize::from(m.top1_match());
            }
            if let (Some(r), Some(c)) = (m.ref_nll, m.cand_nll) {
                sums.nll_n += 1;
                sums.ref_nll += r;
                sums.cand_nll += c;
            }
        }
        sums
    }

    fn add(&mut self, other: &TextSums) {
        self.n += other.n;
        self.kl += other.kl;
        self.top1 += other.top1;
        self.topk += other.topk;
        self.near += other.near;
        self.near_match += other.near_match;
        self.nll_n += other.nll_n;
        self.ref_nll += other.ref_nll;
        self.cand_nll += other.cand_nll;
    }

    fn kl_mean(&self) -> Option<f64> {
        (self.n > 0).then(|| self.kl / self.n as f64)
    }

    fn top1(&self) -> Option<f64> {
        (self.n > 0).then(|| self.top1 as f64 / self.n as f64)
    }

    fn topk(&self) -> Option<f64> {
        (self.n > 0).then(|| self.topk / self.n as f64)
    }

    fn top1_decided(&self) -> Option<f64> {
        let decided = self.n - self.near;
        (decided > 0).then(|| (self.top1 - self.near_match) as f64 / decided as f64)
    }

    fn top1_near(&self) -> Option<f64> {
        (self.near > 0).then(|| self.near_match as f64 / self.near as f64)
    }

    fn nll_delta(&self) -> Option<f64> {
        (self.nll_n > 0).then(|| (self.cand_nll - self.ref_nll) / self.nll_n as f64)
    }
}

fn pooled(sums: &[TextSums], draw: &[usize]) -> TextSums {
    let mut total = TextSums::default();
    for &index in draw {
        total.add(&sums[index]);
    }
    total
}

/// Summarises the positions of a set of texts (`texts[i]` holds the positions of text `i`).
///
/// With `bootstrap` set and at least two texts the summary carries confidence intervals.
pub fn summarize(
    texts: &[Vec<PositionMetrics>],
    metric: &MetricConfig,
    bootstrap: Option<&BootstrapConfig>,
) -> Result<Summary> {
    metric.validate()?;
    if let Some(config) = bootstrap {
        config.validate()?;
    }
    let sums: Vec<TextSums> = texts
        .iter()
        .map(|text| TextSums::of(text, metric.near_tie_margin))
        .collect();
    let all: Vec<usize> = (0..texts.len()).collect();
    let total = pooled(&sums, &all);
    if total.n == 0 {
        return Err(Error::Empty);
    }

    let mut kls: Vec<f64> = texts.iter().flatten().map(|m| m.kl).collect();
    let kl_median = quantile(&mut kls, 0.5).ok_or(Error::Empty)?;
    let kl_p99 = quantile(&mut kls, 0.99).ok_or(Error::Empty)?;
    let kl_max = kls.iter().copied().fold(0.0f64, f64::max);

    let positions = texts.iter().flatten();
    let logit_err_max = positions
        .clone()
        .map(|m| m.logit_err_max)
        .fold(0.0, f64::max);
    let logit_err_centered_max = positions
        .clone()
        .map(|m| m.logit_err_centered_max)
        .fold(0.0, f64::max);
    let logit_err_mean = positions.map(|m| m.logit_err_mean).sum::<f64>() / total.n as f64;

    let nll_delta = total.nll_delta();
    let ppl = |sum: f64| (total.nll_n > 0).then(|| (sum / total.nll_n as f64).exp());

    let ci = bootstrap.and_then(|config| {
        let n = texts.len();
        let mut pool: Vec<f64> = Vec::with_capacity(kls.len() * 2);
        let mut kl_quantile = |q: f64| {
            bootstrap_interval(n, config, |draw| {
                pool.clear();
                for &index in draw {
                    pool.extend(texts[index].iter().map(|m| m.kl));
                }
                quantile(&mut pool, q)
            })
        };
        let kl_median = kl_quantile(0.5)?;
        let kl_p99 = kl_quantile(0.99)?;
        let of = |stat: fn(&TextSums) -> Option<f64>| {
            bootstrap_interval(n, config, |draw| stat(&pooled(&sums, draw)))
        };
        Some(ConfidenceIntervals {
            level: config.level,
            resamples: config.resamples,
            seed: config.seed,
            kl_mean: of(TextSums::kl_mean)?,
            kl_median,
            kl_p99,
            top1_agreement: of(TextSums::top1)?,
            top1_agreement_decided: of(TextSums::top1_decided),
            topk_agreement: of(TextSums::topk)?,
            ppl_ratio: of(|sums| sums.nll_delta().map(f64::exp)),
        })
    });

    Ok(Summary {
        texts: texts.len(),
        positions: total.n,
        kl_mean: total.kl / total.n as f64,
        kl_median,
        kl_p99,
        kl_max,
        top1_agreement: total.top1 as f64 / total.n as f64,
        top_k: metric.top_k,
        topk_agreement: total.topk / total.n as f64,
        near_tie_margin: metric.near_tie_margin,
        near_tie_positions: total.near,
        near_tie_share: total.near as f64 / total.n as f64,
        top1_agreement_decided: total.top1_decided(),
        top1_agreement_near_tie: total.top1_near(),
        logit_err_max,
        logit_err_mean,
        logit_err_centered_max,
        ppl_positions: total.nll_n,
        ppl_reference: ppl(total.ref_nll),
        ppl_candidate: ppl(total.cand_nll),
        ppl_ratio: nll_delta.map(f64::exp),
        nll_delta,
        ci,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(kl: f64, same_top1: bool, margin: f64, nll: Option<(f64, f64)>) -> PositionMetrics {
        PositionMetrics {
            kl,
            ref_top1: 1,
            cand_top1: if same_top1 { 1 } else { 2 },
            ref_margin: margin,
            topk_overlap: if same_top1 { 1.0 } else { 0.5 },
            logit_err_max: kl * 2.0,
            logit_err_mean: kl,
            logit_err_centered_max: kl * 1.5,
            ref_nll: nll.map(|n| n.0),
            cand_nll: nll.map(|n| n.1),
        }
    }

    #[test]
    fn nearest_rank_quantiles() {
        let mut values = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(quantile(&mut values, 0.5), Some(2.0));
        assert_eq!(quantile(&mut values, 0.99), Some(4.0));
        assert_eq!(quantile(&mut values, 0.0), Some(1.0));
        assert_eq!(quantile(&mut values, 1.0), Some(4.0));
        let mut hundred: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(quantile(&mut hundred, 0.99), Some(99.0));
        assert_eq!(quantile(&mut hundred, 0.5), Some(50.0));
        assert_eq!(quantile(&mut [], 0.5), None);
    }

    #[test]
    fn hand_computed_summary() {
        // Text A: three positions, text B: two positions.
        let a = vec![
            position(0.1, true, 2.0, Some((1.0, 1.2))),
            position(0.3, false, 0.05, Some((2.0, 2.1))),
            position(0.2, true, 0.01, None),
        ];
        let b = vec![
            position(0.0, true, 3.0, Some((0.5, 0.5))),
            position(0.4, false, 1.0, Some((1.5, 2.2))),
        ];
        let summary = summarize(&[a, b], &MetricConfig::default(), None).unwrap();
        assert_eq!(summary.texts, 2);
        assert_eq!(summary.positions, 5);
        assert!((summary.kl_mean - 0.2).abs() < 1e-15);
        assert_eq!(summary.kl_median, 0.2);
        assert_eq!(summary.kl_p99, 0.4);
        assert_eq!(summary.kl_max, 0.4);
        assert_eq!(summary.top1_agreement, 0.6);
        assert!((summary.topk_agreement - 0.8).abs() < 1e-15);
        // Near-ties (margin below 0.1): two positions, one of them agrees.
        assert_eq!(summary.near_tie_positions, 2);
        assert_eq!(summary.near_tie_share, 0.4);
        assert_eq!(summary.top1_agreement_near_tie, Some(0.5));
        // Decided: three positions, two agree.
        assert_eq!(summary.top1_agreement_decided, Some(2.0 / 3.0));
        assert_eq!(summary.logit_err_max, 0.8);
        assert!((summary.logit_err_mean - 0.2).abs() < 1e-15);
        assert!((summary.logit_err_centered_max - 0.6).abs() < 1e-15);
        // Perplexity over the four positions with a target:
        // reference mean NLL = (1 + 2 + 0.5 + 1.5) / 4 = 1.25, candidate = 6 / 4 = 1.5.
        assert_eq!(summary.ppl_positions, 4);
        assert!((summary.ppl_reference.unwrap() - (1.25f64).exp()).abs() < 1e-12);
        assert!((summary.ppl_candidate.unwrap() - (1.5f64).exp()).abs() < 1e-12);
        assert!((summary.nll_delta.unwrap() - 0.25).abs() < 1e-12);
        assert!((summary.ppl_ratio.unwrap() - (0.25f64).exp()).abs() < 1e-12);
        assert_eq!(summary.ci, None);
    }

    #[test]
    fn empty_input_is_an_error() {
        assert!(matches!(
            summarize(&[], &MetricConfig::default(), None),
            Err(Error::Empty)
        ));
        assert!(matches!(
            summarize(&[vec![], vec![]], &MetricConfig::default(), None),
            Err(Error::Empty)
        ));
    }

    #[test]
    fn bootstrap_is_deterministic_and_brackets_the_estimate() {
        // 40 texts whose mean KL varies between texts.
        let texts: Vec<Vec<PositionMetrics>> = (0..40)
            .map(|t| {
                (0..25)
                    .map(|i| {
                        let kl = 0.01 * (1.0 + f64::from(t % 5)) + 0.001 * f64::from(i % 3);
                        position(kl, (t + i) % 7 != 0, 1.0, Some((1.0, 1.0 + kl)))
                    })
                    .collect()
            })
            .collect();
        let config = BootstrapConfig::default();
        let first = summarize(&texts, &MetricConfig::default(), Some(&config)).unwrap();
        let second = summarize(&texts, &MetricConfig::default(), Some(&config)).unwrap();
        assert_eq!(first, second);
        let ci = first.ci.clone().unwrap();
        assert!(ci.kl_mean.lo < first.kl_mean && first.kl_mean < ci.kl_mean.hi);
        assert!(ci.top1_agreement.lo <= first.top1_agreement);
        assert!(first.top1_agreement <= ci.top1_agreement.hi);
        assert!(ci.kl_median.lo <= first.kl_median && first.kl_median <= ci.kl_median.hi);
        let ratio = ci.ppl_ratio.unwrap();
        assert!(ratio.lo < first.ppl_ratio.unwrap() && first.ppl_ratio.unwrap() < ratio.hi);

        // Text means are 0.011, 0.021, ..., 0.051 (eight texts each): the standard deviation
        // between texts is 0.01·sqrt(2), the standard error of the mean of 40 texts is
        // 0.01·sqrt(2/40) = 0.002236, so the 95 % interval is about ±0.0044 wide.
        let half_width = (ci.kl_mean.hi - ci.kl_mean.lo) / 2.0;
        assert!((half_width - 0.0044).abs() < 0.0008, "{half_width}");

        // Another seed gives another, similar interval.
        let other = BootstrapConfig { seed: 7, ..config };
        let third = summarize(&texts, &MetricConfig::default(), Some(&other)).unwrap();
        assert_ne!(third.ci, first.ci);
    }

    #[test]
    fn a_single_text_has_no_interval() {
        let texts = vec![vec![position(0.1, true, 1.0, None)]];
        let summary = summarize(
            &texts,
            &MetricConfig::default(),
            Some(&BootstrapConfig::default()),
        )
        .unwrap();
        assert_eq!(summary.ci, None);
    }

    #[test]
    fn rejects_bad_bootstrap_settings() {
        let texts = vec![vec![position(0.1, true, 1.0, None)]];
        let bad = BootstrapConfig {
            level: 1.0,
            ..BootstrapConfig::default()
        };
        assert!(summarize(&texts, &MetricConfig::default(), Some(&bad)).is_err());
    }
}
