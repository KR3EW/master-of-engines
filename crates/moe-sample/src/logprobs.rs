//! Log-probabilities of the chosen token and of the most likely alternatives.
//!
//! All sums are taken as log-sum-exp relative to the largest term, in `f64`, with the
//! deterministic `exp` and `ln` of [`crate::detmath`]: `ln sum_j exp(x_j) = x_max +
//! ln sum_j exp(x_j - x_max)`. The inner sum is at least 1 and at most the vocabulary size, so
//! nothing can overflow or cancel, whatever the scale of the logits.

use crate::detmath::{exp, ln};
use crate::params::{Error, Result, SamplerParams};
use crate::sample::{Choice, Plan, Row, Survivors, check_vocab, draw, effective, survivors, top_n};

/// Which distribution the log-probabilities describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogprobSpace {
    /// The distribution of the model: softmax of the raw logits. Temperature, bias and filters do
    /// not enter. This is what the `logprobs` field of the OpenAI interface reports.
    Model,
    /// The distribution the token was actually drawn from: after bias, temperature and all
    /// filters, renormalised over the kept tokens. Filtered tokens have negative infinity. For
    /// greedy decoding this is the point mass on the chosen token.
    Sampling,
}

/// A token with its natural-log probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenLogprob {
    /// The token id.
    pub token: u32,
    /// Natural logarithm of its probability.
    pub logprob: f64,
}

/// Log-probabilities for one position.
#[derive(Debug, Clone, PartialEq)]
pub struct Logprobs {
    /// The chosen token.
    pub chosen: TokenLogprob,
    /// The most likely tokens, most likely first, lowest id first among equals. In
    /// [`LogprobSpace::Sampling`] the list is shorter than requested if fewer tokens were kept.
    pub top: Vec<TokenLogprob>,
}

/// `ln sum_i exp(values_i)`, numerically stable. NaN entries are ignored; the result is negative
/// infinity if no entry is larger than negative infinity.
#[must_use]
pub fn log_sum_exp(values: &[f32]) -> f64 {
    let (max, ln_sum) = lse_parts(values);
    max + ln_sum
}

/// The two parts of a log-sum-exp: the largest value and `ln sum_i exp(values_i - max)`. Kept
/// apart so that `value - max - ln_sum` stays exact when the values are huge.
fn lse_parts(values: &[f32]) -> (f64, f64) {
    let max = crate::sample::max_f32(values);
    if max.is_infinite() {
        return (f64::from(max), 0.0);
    }
    let max = f64::from(max);
    let sum: f64 = values
        .iter()
        .filter(|&&v| v > f32::NEG_INFINITY)
        .map(|&v| exp(f64::from(v) - max))
        .sum();
    (max, ln(sum))
}

/// Log-probabilities of `chosen` and of the `top_n` most likely tokens for a dense row.
///
/// # Errors
///
/// Invalid parameters or row, `chosen` outside the row, or no token left.
pub fn logprobs(
    logits: &[f32],
    params: &SamplerParams,
    chosen: u32,
    top_n_count: usize,
    space: LogprobSpace,
) -> Result<Logprobs> {
    let plan = Plan::new(params, 0, 0)?;
    check_vocab(logits.len())?;
    if chosen as usize >= logits.len() {
        return Err(Error::TokenOutOfRange {
            token: chosen,
            vocab: logits.len(),
        });
    }
    match space {
        LogprobSpace::Model => {
            Row::new(logits)?;
            let (max, ln_sum) = lse_parts(logits);
            let lp = |token: u32| TokenLogprob {
                token,
                logprob: model_logprob(logits[token as usize], max, ln_sum),
            };
            let top = if top_n_count == 0 {
                Vec::new()
            } else {
                top_n(logits, top_n_count)
                    .iter()
                    .map(|r| lp(r.token))
                    .collect()
            };
            Ok(Logprobs {
                chosen: lp(chosen),
                top,
            })
        }
        LogprobSpace::Sampling => {
            let eff = effective(logits, params)?;
            let row = Row::new(&eff)?;
            Ok(sampling_logprobs(&row, &plan, chosen, top_n_count))
        }
    }
}

fn model_logprob(logit: f32, max: f64, ln_sum: f64) -> f64 {
    if logit.is_nan() {
        f64::NEG_INFINITY
    } else {
        f64::from(logit) - max - ln_sum
    }
}

fn sampling_logprobs(row: &Row<'_>, plan: &Plan, chosen: u32, top_n_count: usize) -> Logprobs {
    let eff = row.eff;
    if plan.greedy {
        let argmax = row.argmax();
        let point = |token| TokenLogprob {
            token,
            logprob: if token == argmax {
                0.0
            } else {
                f64::NEG_INFINITY
            },
        };
        return Logprobs {
            chosen: point(chosen),
            top: if top_n_count == 0 {
                Vec::new()
            } else {
                vec![point(argmax)]
            },
        };
    }
    let z_max = plan.z(row.max);
    match survivors(row, plan) {
        Survivors::Threshold(theta) => {
            let mass: f64 = eff
                .iter()
                .map(|&l| plan.z(l))
                .filter(|&z| z >= theta)
                .map(|z| exp(z - z_max))
                .sum();
            let ln_mass = ln(mass);
            let lp = |token: u32| {
                let z = plan.z(eff[token as usize]);
                TokenLogprob {
                    token,
                    logprob: if z >= theta {
                        z - z_max - ln_mass
                    } else {
                        f64::NEG_INFINITY
                    },
                }
            };
            let top = if top_n_count == 0 {
                Vec::new()
            } else {
                row.top_n(top_n_count)
                    .iter()
                    .map(|r| lp(r.token))
                    .take_while(|t| t.logprob > f64::NEG_INFINITY)
                    .collect()
            };
            Logprobs {
                chosen: lp(chosen),
                top,
            }
        }
        Survivors::Ranked(kept) => {
            let mut by_id = kept.clone();
            by_id.sort_unstable_by_key(|&(_, token)| token);
            let mass: f64 = by_id.iter().map(|&(z, _)| exp(z - z_max)).sum();
            let ln_mass = ln(mass);
            let chosen_lp = by_id
                .binary_search_by_key(&chosen, |&(_, token)| token)
                .map_or(f64::NEG_INFINITY, |i| by_id[i].0 - z_max - ln_mass);
            Logprobs {
                chosen: TokenLogprob {
                    token: chosen,
                    logprob: chosen_lp,
                },
                top: kept
                    .iter()
                    .take(top_n_count)
                    .map(|&(z, token)| TokenLogprob {
                        token,
                        logprob: z - z_max - ln_mass,
                    })
                    .collect(),
            }
        }
    }
}

/// Draws one token and reports its log-probability and the `top_n` alternatives.
///
/// The token is the same as [`crate::sample()`] returns for the same arguments.
///
/// # Errors
///
/// As [`crate::sample()`].
pub fn sample_with_logprobs(
    logits: &[f32],
    params: &SamplerParams,
    seed: u64,
    position: u64,
    top_n_count: usize,
    space: LogprobSpace,
) -> Result<(Choice, Logprobs)> {
    let plan = Plan::new(params, seed, position)?;
    check_vocab(logits.len())?;
    let eff = effective(logits, params)?;
    let row = Row::new(&eff)?;
    let choice = draw(&row, &plan);
    let lp = match space {
        LogprobSpace::Model => logprobs(logits, params, choice.token, top_n_count, space)?,
        LogprobSpace::Sampling => sampling_logprobs(&row, &plan, choice.token, top_n_count),
    };
    Ok((choice, lp))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn softmax_ln(xs: &[f64]) -> Vec<f64> {
        let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = xs.iter().map(|x| (x - m).exp()).sum();
        xs.iter().map(|x| x - m - s.ln()).collect()
    }

    #[test]
    fn model_space_is_log_softmax_of_raw_logits() {
        let logits = [1.0f32, -2.0, 3.5, 0.25, 3.5];
        let params = SamplerParams {
            temperature: 0.3,
            top_k: 2,
            ..SamplerParams::default()
        };
        let got = logprobs(&logits, &params, 3, 3, LogprobSpace::Model).unwrap();
        let want = softmax_ln(&logits.map(f64::from));
        assert!((got.chosen.logprob - want[3]).abs() < 1e-14);
        let ids: Vec<u32> = got.top.iter().map(|t| t.token).collect();
        assert_eq!(ids, vec![2, 4, 0]);
        for t in &got.top {
            assert!((t.logprob - want[t.token as usize]).abs() < 1e-14);
        }
        let total: f64 = (0..5)
            .map(|t| {
                logprobs(&logits, &params, t, 0, LogprobSpace::Model)
                    .unwrap()
                    .chosen
                    .logprob
                    .exp()
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-14);
    }

    #[test]
    fn stable_for_huge_and_tiny_logits() {
        let logits = [1.0e30f32, 1.0e30, -1.0e30, 0.0];
        let got = logprobs(
            &logits,
            &SamplerParams::default(),
            0,
            4,
            LogprobSpace::Model,
        )
        .unwrap();
        assert!((got.chosen.logprob - 0.5f64.ln()).abs() < 1e-15);
        assert_eq!(
            got.top[2].logprob,
            -1.0e30f64 - f64::from(1.0e30f32) + 1.0e30 - 2f64.ln()
        );
        assert!(got.top[3].logprob < -1.9e30);
        assert!((log_sum_exp(&[1000.0, 1000.0]) - (1000.0 + 2f64.ln())).abs() < 1e-12);
        assert!((log_sum_exp(&[-1000.0, -1000.0]) - (-1000.0 + 2f64.ln())).abs() < 1e-12);
        assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
    }

    #[test]
    fn sampling_space_renormalises_over_kept_tokens() {
        let logits = [2.0f32, 1.0, 0.0, -1.0, -9.0];
        // top_k 3, T = 2: kept tokens 0, 1, 2 with z = 1, 0.5, 0.
        let params = SamplerParams {
            temperature: 2.0,
            top_k: 3,
            top_p: 1.0,
            min_p: 0.0,
            logit_bias: Vec::new(),
        };
        let want = softmax_ln(&[1.0, 0.5, 0.0]);
        let got = logprobs(&logits, &params, 1, 5, LogprobSpace::Sampling).unwrap();
        assert!((got.chosen.logprob - want[1]).abs() < 1e-14);
        assert_eq!(got.top.len(), 3);
        for (t, w) in got.top.iter().zip(&want) {
            assert!((t.logprob - w).abs() < 1e-14);
        }
        let out = logprobs(&logits, &params, 4, 0, LogprobSpace::Sampling).unwrap();
        assert_eq!(out.chosen.logprob, f64::NEG_INFINITY);

        // Threshold path (min_p only): tokens within ln(0.3) of the maximum.
        let params = SamplerParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.3,
            logit_bias: Vec::new(),
        };
        let got = logprobs(&logits, &params, 0, 5, LogprobSpace::Sampling).unwrap();
        let want = softmax_ln(&[2.0, 1.0]);
        assert_eq!(got.top.len(), 2);
        assert!((got.chosen.logprob - want[0]).abs() < 1e-14);
        assert!((got.top[1].logprob - want[1]).abs() < 1e-14);
    }

    #[test]
    fn greedy_sampling_space_is_a_point_mass() {
        let logits = [0.0f32, 4.0, 1.0];
        let (choice, lp) = sample_with_logprobs(
            &logits,
            &SamplerParams::greedy(),
            0,
            0,
            2,
            LogprobSpace::Sampling,
        )
        .unwrap();
        assert_eq!(choice.token, 1);
        assert_eq!(lp.chosen.logprob, 0.0);
        assert_eq!(lp.top.len(), 1);
    }

    #[test]
    fn sample_with_logprobs_agrees_with_sample() {
        let logits: Vec<f32> = (0..300).map(|i| ((i * 37) % 101) as f32 * 0.07).collect();
        let params = SamplerParams::default();
        for position in 0..50 {
            let plain = crate::sample(&logits, &params, 5, position).unwrap();
            for space in [LogprobSpace::Model, LogprobSpace::Sampling] {
                let (c, lp) =
                    sample_with_logprobs(&logits, &params, 5, position, 5, space).unwrap();
                assert_eq!(c, plain);
                assert_eq!(lp.chosen.token, plain.token);
                assert!(lp.chosen.logprob <= 0.0 && lp.chosen.logprob.is_finite());
                assert!(lp.top.windows(2).all(|w| w[0].logprob >= w[1].logprob));
            }
        }
    }
}
