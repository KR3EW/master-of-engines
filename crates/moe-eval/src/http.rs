//! Other engines over HTTP: an **approximate** comparison from reported top log-probabilities.
//!
//! An OpenAI-compatible endpoint does not hand out logits. The most it reports for a position
//! is the log-probability of its `N` most likely tokens (`logprobs` of the completions
//! endpoint, typically 5 to 20). This module compares that with the full reference rows.
//!
//! # What can be measured this way
//!
//! - **Top-1 agreement**, exactly (as far as reported token texts can be mapped to token IDs).
//! - **Top-k overlap** for `k ≤ N`.
//! - A **lower bound of the KL divergence**. Let `M` be the reported tokens, `p` the
//!   reference distribution (known completely) and `q` the reported probabilities. Merging
//!   all other tokens into one outcome "rest" gives two distributions over `M ∪ {rest}`, and
//!   `Σ_{i∈M} p_i ln(p_i/q_i) + p_rest ln(p_rest/q_rest) ≤ KL(p ‖ q)`
//!   by the log-sum inequality. The bound is tight when the remote engine distorts the tail
//!   uniformly and loose when it reshuffles probability *inside* the tail. It is reported as
//!   `kl_lower_bound_*` and must never be printed next to an exact KL divergence without
//!   that label.
//!
//! # What cannot be measured
//!
//! - The exact KL divergence, its tail percentiles and any logit error.
//! - Perplexity, unless the next token of the text happens to be among the reported ones.
//! - The write path as the engine runs it in production: a forced prefix with one new token
//!   per request exercises reading plus a single step, never a drafted bundle. An engine that
//!   verifies drafts with fewer experts looks exact here.
//! - Whether the endpoint reports the distribution it samples from. Some servers report
//!   log-probabilities after temperature or filters, some round them to a few digits.
//!
//! One request is sent per scored position (the prefix up to that position, one new token).
//! Without a prefix cache on the server the cost grows with the square of the text length;
//! thin the positions with [`HttpConfig::select`].

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::corpus::TokenizedText;
use crate::error::{Error, Result, Side};
use crate::metrics::{log_sum_exp, top_k};
use crate::read::{PositionSelect, RowSource};
use crate::stats::{BootstrapConfig, Interval, bootstrap_interval, quantile};

/// Probability assumed for the rest outcome if the reported numbers leave it with none.
const MASS_FLOOR: f64 = 1e-9;

/// One reported token.
#[derive(Clone, Debug, PartialEq)]
pub struct ReportedToken {
    /// The token as text, as the endpoint spells it.
    pub text: String,
    /// The token ID, if the endpoint reports one.
    pub id: Option<u32>,
    /// Its natural-log probability.
    pub logprob: f64,
}

/// The most likely next tokens an endpoint reported for one prefix, most likely first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReportedTop {
    /// The reported tokens.
    pub tokens: Vec<ReportedToken>,
}

/// Something that reports top log-probabilities for the token after a prefix.
pub trait TopSource {
    /// A description for the result file (never includes credentials).
    fn describe(&self) -> String;

    /// The `n` most likely next tokens after `prefix`.
    fn top(&mut self, prefix: &[u32], n: usize) -> Result<ReportedTop>;
}

/// Maps reported token texts back to token IDs.
#[derive(Clone, Debug)]
pub struct TokenTexts {
    texts: Vec<Option<String>>,
    by_text: HashMap<String, Option<u32>>,
}

impl TokenTexts {
    /// Builds the map from the text of every token (`None` for tokens without a text form,
    /// such as control tokens). Texts shared by several tokens cannot be mapped back and are
    /// counted as unresolved when an endpoint reports them without an ID.
    pub fn new(vocab: usize, mut text_of: impl FnMut(u32) -> Option<String>) -> Self {
        let mut texts = Vec::with_capacity(vocab);
        let mut by_text: HashMap<String, Option<u32>> = HashMap::with_capacity(vocab);
        for id in 0..vocab as u32 {
            let text = text_of(id);
            if let Some(text) = &text {
                by_text
                    .entry(text.clone())
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(id));
            }
            texts.push(text);
        }
        TokenTexts { texts, by_text }
    }

    /// Number of tokens.
    pub fn vocab(&self) -> usize {
        self.texts.len()
    }

    fn resolve(&self, token: &ReportedToken) -> Option<u32> {
        match token.id {
            Some(id) => ((id as usize) < self.texts.len()).then_some(id),
            None => self.by_text.get(&token.text).copied().flatten(),
        }
    }

    fn text(&self, id: u32) -> Option<&str> {
        self.texts.get(id as usize)?.as_deref()
    }
}

/// The approximate numbers of one position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApproxPosition {
    /// Whether the most likely token is the same.
    pub top1_match: bool,
    /// Lower bound of `KL(reference ‖ remote)` in nats.
    pub kl_lower_bound: f64,
    /// Share of the reference top-k found among the reported top-k.
    pub topk_overlap: f64,
    /// Reference probability of the tokens that were reported and resolved.
    pub reference_mass_covered: f64,
    /// Sum of the reported probabilities.
    pub reported_mass: f64,
    /// Reported tokens that could not be mapped to a token ID.
    pub unresolved: usize,
    /// Largest minus second largest reference logit.
    pub ref_margin: f64,
}

/// Compares the full reference row of a position with what a remote engine reported.
pub fn compare_reported(
    reference: &[f32],
    reported: &ReportedTop,
    texts: &TokenTexts,
    k: usize,
) -> Result<ApproxPosition> {
    if reference.is_empty() || reference.len() != texts.vocab() {
        return Err(Error::RowLength {
            reference: reference.len(),
            candidate: texts.vocab(),
        });
    }
    if let Some(index) = reference.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFinite {
            side: Side::Reference,
            index,
        });
    }
    let first = reported
        .tokens
        .first()
        .ok_or_else(|| Error::Http("the endpoint reported no top log-probabilities".into()))?;
    if reported
        .tokens
        .iter()
        .any(|t| !t.logprob.is_finite() || t.logprob > 1e-6)
    {
        return Err(Error::Http(
            "a reported log-probability is not a log-probability".into(),
        ));
    }
    let lse = log_sum_exp(reference);
    let mut ref_top = Vec::new();
    top_k(reference, k.max(2), &mut ref_top);
    let ref_top1 = ref_top[0].1;
    let ref_margin = ref_top.get(1).map_or(f64::INFINITY, |second| {
        f64::from(ref_top[0].0) - f64::from(second.0)
    });

    let mut resolved: Vec<(u32, f64)> = Vec::with_capacity(reported.tokens.len());
    let mut unresolved = 0usize;
    for token in &reported.tokens {
        match texts.resolve(token) {
            Some(id) if !resolved.iter().any(|&(other, _)| other == id) => {
                resolved.push((id, token.logprob));
            }
            _ => unresolved += 1,
        }
    }
    let top1_match = match texts.resolve(first) {
        Some(id) => id == ref_top1,
        None => texts.text(ref_top1) == Some(first.text.as_str()),
    };

    let mut kl = 0.0f64;
    let mut p_covered = 0.0f64;
    let mut q_covered = 0.0f64;
    for &(id, logprob) in &resolved {
        let ln_p = f64::from(reference[id as usize]) - lse;
        let p = ln_p.exp();
        kl += p * (ln_p - logprob);
        p_covered += p;
        q_covered += logprob.exp();
    }
    // If the reported probabilities already sum to one (or, by rounding on the remote side,
    // to slightly more), the rest gets a tiny floor. A floor can only lower the rest term,
    // so the result stays a lower bound.
    let p_rest = (1.0 - p_covered).max(0.0);
    let q_rest = (1.0 - q_covered).max(MASS_FLOOR);
    if p_rest > 0.0 {
        kl += p_rest * (p_rest.ln() - q_rest.ln());
    }

    let k = k.min(reference.len()).max(1);
    let reported_top: Vec<u32> = resolved.iter().take(k).map(|&(id, _)| id).collect();
    let shared = ref_top
        .iter()
        .take(k)
        .filter(|(_, id)| reported_top.contains(id))
        .count();

    Ok(ApproxPosition {
        top1_match,
        kl_lower_bound: kl.max(0.0),
        topk_overlap: shared as f64 / k as f64,
        reference_mass_covered: p_covered,
        reported_mass: reported.tokens.iter().map(|t| t.logprob.exp()).sum(),
        unresolved,
        ref_margin,
    })
}

/// Settings of the approximate comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HttpConfig {
    /// Number of top log-probabilities to ask for.
    pub top_n: usize,
    /// Size of the compared top-k sets (at most `top_n`).
    pub top_k: usize,
    /// Margin below which a reference position is a near-tie (nats).
    pub near_tie_margin: f64,
    /// Which positions are scored. One request per scored position.
    pub select: PositionSelect,
    /// Rows of reference logits per pass.
    pub chunk: usize,
    /// Bootstrap over texts.
    pub bootstrap: Option<BootstrapConfig>,
}

impl Default for HttpConfig {
    fn default() -> Self {
        HttpConfig {
            top_n: 20,
            top_k: 5,
            near_tie_margin: 0.1,
            select: PositionSelect {
                stride: 8,
                offset: 7,
            },
            chunk: 16,
            bootstrap: Some(BootstrapConfig::default()),
        }
    }
}

/// The result of an approximate comparison. Not comparable with a read-path result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HttpReport {
    /// What kind of number this is; always the same sentence, so nobody can miss it.
    pub approximation: String,
    /// Description of the remote side.
    pub endpoint: String,
    /// Number of top log-probabilities requested per position.
    pub top_n: usize,
    /// Which positions were scored.
    pub select: PositionSelect,
    /// Number of texts.
    pub texts: usize,
    /// Number of scored positions (one request each).
    pub positions: usize,
    /// Share of positions with the same most likely token.
    pub top1_agreement: f64,
    /// Bootstrap interval of the top-1 agreement.
    pub top1_agreement_ci: Option<Interval>,
    /// Margin below which a reference position is a near-tie.
    pub near_tie_margin: f64,
    /// Share of near-tie positions.
    pub near_tie_share: f64,
    /// Top-1 agreement on positions that are not near-ties.
    pub top1_agreement_decided: Option<f64>,
    /// Size of the compared top-k sets.
    pub top_k: usize,
    /// Mean share of the reference top-k found among the reported top-k.
    pub topk_agreement: f64,
    /// Mean of the lower bound of the KL divergence (nats).
    pub kl_lower_bound_mean: f64,
    /// Bootstrap interval of that mean.
    pub kl_lower_bound_mean_ci: Option<Interval>,
    /// 99th percentile of the lower bound.
    pub kl_lower_bound_p99: f64,
    /// Mean reference probability of the reported tokens: how much of the distribution the
    /// bound actually looks at.
    pub reference_mass_covered_mean: f64,
    /// Mean sum of the reported probabilities.
    pub reported_mass_mean: f64,
    /// Reported tokens that could not be mapped to a token ID, over all positions.
    pub unresolved_tokens: usize,
}

/// The sentence every [`HttpReport`] carries.
pub const APPROXIMATION_NOTE: &str = "approximation from reported top-N log-probabilities: top-1 is exact, \
     kl_lower_bound is a lower bound of the KL divergence, not the KL divergence";

/// Compares a remote engine with a reference through reported top log-probabilities.
pub fn compare_http(
    reference: &mut dyn RowSource,
    remote: &mut dyn TopSource,
    token_texts: &TokenTexts,
    texts: &[TokenizedText],
    config: &HttpConfig,
) -> Result<HttpReport> {
    config.select.validate()?;
    if let Some(bootstrap) = &config.bootstrap {
        bootstrap.validate()?;
    }
    if config.top_n == 0 || config.top_k == 0 || config.top_k > config.top_n || config.chunk == 0 {
        return Err(Error::Config(
            "http comparison needs top_n >= top_k >= 1 and chunk >= 1".into(),
        ));
    }
    let vocab = reference.vocab();
    if vocab != token_texts.vocab() {
        return Err(Error::RowLength {
            reference: vocab,
            candidate: token_texts.vocab(),
        });
    }
    let mut all: Vec<Vec<ApproxPosition>> = Vec::with_capacity(texts.len());
    let mut rows: Vec<f32> = Vec::new();
    let mut want: Vec<bool> = Vec::new();
    for text in texts {
        reference.begin_text(text)?;
        let mut positions = Vec::new();
        for start in (0..text.tokens.len()).step_by(config.chunk) {
            let end = (start + config.chunk).min(text.tokens.len());
            want.clear();
            want.extend((start..end).map(|p| config.select.selects(p)));
            rows.clear();
            reference.rows(text, start, &want, &mut rows)?;
            let scored = (start..end).filter(|&p| config.select.selects(p));
            for (slot, position) in scored.enumerate() {
                let row = rows
                    .get(slot * vocab..(slot + 1) * vocab)
                    .ok_or_else(|| Error::Protocol("reference returned too few rows".into()))?;
                let reported = remote.top(&text.tokens[..=position], config.top_n)?;
                positions.push(compare_reported(row, &reported, token_texts, config.top_k)?);
            }
        }
        reference.end_text()?;
        all.push(positions);
    }

    let flat: Vec<&ApproxPosition> = all.iter().flatten().collect();
    if flat.is_empty() {
        return Err(Error::Empty);
    }
    let n = flat.len() as f64;
    let mean = |f: fn(&ApproxPosition) -> f64| flat.iter().map(|p| f(p)).sum::<f64>() / n;
    let near = flat
        .iter()
        .filter(|p| p.ref_margin < config.near_tie_margin)
        .count();
    let decided_match = flat
        .iter()
        .filter(|p| p.ref_margin >= config.near_tie_margin && p.top1_match)
        .count();
    let mut bounds: Vec<f64> = flat.iter().map(|p| p.kl_lower_bound).collect();
    let over_texts = |f: fn(&ApproxPosition) -> f64| {
        config.bootstrap.as_ref().and_then(|bootstrap| {
            bootstrap_interval(all.len(), bootstrap, |draw| {
                let (sum, count) = draw.iter().fold((0.0, 0usize), |(s, c), &i| {
                    (s + all[i].iter().map(f).sum::<f64>(), c + all[i].len())
                });
                (count > 0).then(|| sum / count as f64)
            })
        })
    };

    Ok(HttpReport {
        approximation: APPROXIMATION_NOTE.to_string(),
        endpoint: remote.describe(),
        top_n: config.top_n,
        select: config.select,
        texts: texts.len(),
        positions: flat.len(),
        top1_agreement: mean(|p| f64::from(u8::from(p.top1_match))),
        top1_agreement_ci: over_texts(|p| f64::from(u8::from(p.top1_match))),
        near_tie_margin: config.near_tie_margin,
        near_tie_share: near as f64 / n,
        top1_agreement_decided: (flat.len() > near)
            .then(|| decided_match as f64 / (flat.len() - near) as f64),
        top_k: config.top_k,
        topk_agreement: mean(|p| p.topk_overlap),
        kl_lower_bound_mean: mean(|p| p.kl_lower_bound),
        kl_lower_bound_mean_ci: over_texts(|p| p.kl_lower_bound),
        kl_lower_bound_p99: quantile(&mut bounds, 0.99).unwrap_or(0.0),
        reference_mass_covered_mean: mean(|p| p.reference_mass_covered),
        reported_mass_mean: mean(|p| p.reported_mass),
        unresolved_tokens: flat.iter().map(|p| p.unresolved).sum(),
    })
}

/// Reads the top log-probabilities of the first generated token from the answer of an
/// OpenAI-compatible endpoint. Understands the completions layout
/// (`choices[0].logprobs.top_logprobs[0]`, an object from token text to log-probability) and
/// the chat layout (`choices[0].logprobs.content[0].top_logprobs`, a list of objects with
/// `token`, `logprob` and, on some servers, `id`).
pub fn parse_top_logprobs(answer: &Value) -> Result<ReportedTop> {
    let logprobs = answer
        .pointer("/choices/0/logprobs")
        .filter(|v| !v.is_null())
        .ok_or_else(|| Error::Http("the answer carries no `logprobs`".into()))?;
    let mut tokens = Vec::new();
    if let Some(map) = logprobs
        .pointer("/top_logprobs/0")
        .and_then(Value::as_object)
    {
        for (text, value) in map {
            let logprob = value
                .as_f64()
                .ok_or_else(|| Error::Http("a log-probability is not a number".into()))?;
            tokens.push(ReportedToken {
                text: text.clone(),
                id: None,
                logprob,
            });
        }
    } else if let Some(list) = logprobs
        .pointer("/content/0/top_logprobs")
        .and_then(Value::as_array)
    {
        for entry in list {
            let text = entry.get("token").and_then(Value::as_str);
            let logprob = entry.get("logprob").and_then(Value::as_f64);
            let (Some(text), Some(logprob)) = (text, logprob) else {
                return Err(Error::Http(
                    "a top_logprobs entry lacks `token` or `logprob`".into(),
                ));
            };
            tokens.push(ReportedToken {
                text: text.to_string(),
                id: entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .and_then(|id| u32::try_from(id).ok()),
                logprob,
            });
        }
    } else {
        return Err(Error::Http("unknown layout of `logprobs`".into()));
    }
    // Most likely first; equal values keep the order of the text for a stable result.
    tokens.sort_by(|a, b| {
        b.logprob
            .total_cmp(&a.logprob)
            .then_with(|| a.text.cmp(&b.text))
    });
    Ok(ReportedTop { tokens })
}

/// The completions endpoint of an OpenAI-compatible server (`POST <base>/v1/completions`,
/// plain HTTP). The prompt is sent as an array of token IDs, so the server needs to accept
/// that form; one new token is requested with `logprobs`.
pub struct HttpCompletions {
    agent: ureq::Agent,
    url: String,
    model: String,
    api_key: Option<String>,
    /// Number of requests sent so far.
    pub requests: u64,
}

impl HttpCompletions {
    /// `base` is the address up to but not including `/v1`, e.g. `http://127.0.0.1:8080`.
    pub fn new(base: &str, model: &str, timeout: Duration) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            // Explicitly no proxy: the default would read proxy settings from the environment.
            .proxy(None)
            .build()
            .into();
        HttpCompletions {
            agent,
            url: format!("{}/v1/completions", base.trim_end_matches('/')),
            model: model.to_string(),
            api_key: None,
            requests: 0,
        }
    }

    /// Sends `Authorization: Bearer <key>` with every request.
    pub fn with_api_key(mut self, key: String) -> Self {
        self.api_key = Some(key);
        self
    }

    /// The request body for a prefix.
    pub fn body(&self, prefix: &[u32], n: usize) -> Value {
        json!({
            "model": self.model,
            "prompt": prefix,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": n,
            "seed": 0,
            "stream": false,
        })
    }
}

impl TopSource for HttpCompletions {
    fn describe(&self) -> String {
        format!("openai-completions model={}", self.model)
    }

    fn top(&mut self, prefix: &[u32], n: usize) -> Result<ReportedTop> {
        let payload = self.body(prefix, n).to_string();
        let mut request = self
            .agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json");
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        self.requests += 1;
        let mut response = request
            .send(payload.as_str())
            .map_err(|e| Error::Http(format!("request failed: {e}")))?;
        let status = response.status().as_u16();
        let text = response
            .body_mut()
            .read_to_string()
            .map_err(|e| Error::Http(format!("reading the answer failed: {e}")))?;
        if !(200..300).contains(&status) {
            let start: String = text.chars().take(200).collect();
            return Err(Error::Http(format!("status {status}: {start}")));
        }
        let answer: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Http(format!("the answer is not JSON: {e}")))?;
        parse_top_logprobs(&answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(vocab: usize) -> TokenTexts {
        TokenTexts::new(vocab, |id| Some(format!("t{id}")))
    }

    fn reported(entries: &[(u32, f64)]) -> ReportedTop {
        ReportedTop {
            tokens: entries
                .iter()
                .map(|&(id, p)| ReportedToken {
                    text: format!("t{id}"),
                    id: None,
                    logprob: p.ln(),
                })
                .collect(),
        }
    }

    fn logits(probabilities: &[f64]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln() as f32).collect()
    }

    #[test]
    fn hand_computed_lower_bound() {
        // p = (0.5, 0.3, 0.1, 0.1); the remote reports its top two: token 0 with 0.6 and
        // token 1 with 0.2. Partition {0}, {1}, rest: p = (0.5, 0.3, 0.2), q = (0.6, 0.2, 0.2).
        // Bound = 0.5 ln(0.5/0.6) + 0.3 ln(0.3/0.2) + 0.2 ln(0.2/0.2)
        //       = −0.091161 + 0.121640 + 0 = 0.030479.
        let m = compare_reported(
            &logits(&[0.5, 0.3, 0.1, 0.1]),
            &reported(&[(0, 0.6), (1, 0.2)]),
            &texts(4),
            2,
        )
        .unwrap();
        assert!(
            (m.kl_lower_bound - 0.030_479).abs() < 1e-5,
            "{}",
            m.kl_lower_bound
        );
        assert!(m.top1_match);
        assert_eq!(m.topk_overlap, 1.0);
        assert!((m.reference_mass_covered - 0.8).abs() < 1e-6);
        assert!((m.reported_mass - 0.8).abs() < 1e-12);
        assert_eq!(m.unresolved, 0);
    }

    #[test]
    fn the_bound_never_exceeds_the_true_divergence() {
        use crate::metrics::{MetricConfig, Scratch, compare_rows};
        let mut rng = crate::stats::SplitMix64::new(17);
        let mut scratch = Scratch::default();
        let vocab = 200;
        let map = texts(vocab);
        for case in 0..400 {
            let row = |rng: &mut crate::stats::SplitMix64| -> Vec<f32> {
                (0..vocab)
                    .map(|_| (rng.below(2000) as f32 / 100.0) - 10.0)
                    .collect()
            };
            let reference = row(&mut rng);
            let noise = [0.0f32, 0.05, 0.5, 3.0][case % 4];
            let candidate: Vec<f32> = reference
                .iter()
                .map(|v| v + noise * ((rng.below(2001) as f32 / 1000.0) - 1.0))
                .collect();
            let exact = compare_rows(
                &reference,
                &candidate,
                None,
                &MetricConfig::default(),
                &mut scratch,
            )
            .unwrap();
            // What an honest remote would report: its top n with exact log-probabilities.
            let lse = log_sum_exp(&candidate);
            for n in [1usize, 5, 20, vocab] {
                let mut top = Vec::new();
                top_k(&candidate, n, &mut top);
                let report = ReportedTop {
                    tokens: top
                        .iter()
                        .map(|&(logit, id)| ReportedToken {
                            text: format!("t{id}"),
                            id: None,
                            logprob: f64::from(logit) - lse,
                        })
                        .collect(),
                };
                let approx = compare_reported(&reference, &report, &map, n.min(5)).unwrap();
                assert!(
                    approx.kl_lower_bound <= exact.kl + 1e-9,
                    "case {case} n {n}"
                );
                assert_eq!(approx.top1_match, exact.top1_match());
                if n == vocab {
                    // With every token reported the bound is the divergence itself.
                    assert!((approx.kl_lower_bound - exact.kl).abs() < 1e-9);
                }
                if noise == 0.0 {
                    assert!(approx.kl_lower_bound < 1e-12);
                }
            }
        }
    }

    #[test]
    fn ambiguous_and_unknown_texts_are_counted_not_guessed() {
        // Tokens 2 and 3 share a text.
        let map = TokenTexts::new(4, |id| {
            Some(if id >= 2 {
                "dup".into()
            } else {
                format!("t{id}")
            })
        });
        let report = ReportedTop {
            tokens: vec![
                ReportedToken {
                    text: "t0".into(),
                    id: None,
                    logprob: (0.5f64).ln(),
                },
                ReportedToken {
                    text: "dup".into(),
                    id: None,
                    logprob: (0.3f64).ln(),
                },
                ReportedToken {
                    text: "???".into(),
                    id: None,
                    logprob: (0.1f64).ln(),
                },
                ReportedToken {
                    text: "dup".into(),
                    id: Some(3),
                    logprob: (0.05f64).ln(),
                },
                ReportedToken {
                    text: "x".into(),
                    id: Some(99),
                    logprob: (0.01f64).ln(),
                },
            ],
        };
        let m = compare_reported(&logits(&[0.5, 0.2, 0.2, 0.1]), &report, &map, 2).unwrap();
        assert_eq!(m.unresolved, 3);
        assert!(m.top1_match);
        // An unresolvable top token is compared by its text.
        let by_text = ReportedTop {
            tokens: vec![ReportedToken {
                text: "dup".into(),
                id: None,
                logprob: -0.1,
            }],
        };
        let m = compare_reported(&logits(&[0.1, 0.1, 0.6, 0.2]), &by_text, &map, 1).unwrap();
        assert!(m.top1_match);
    }

    #[test]
    fn rejects_unusable_reports() {
        let map = texts(3);
        let row = logits(&[0.5, 0.3, 0.2]);
        assert!(compare_reported(&row, &ReportedTop::default(), &map, 1).is_err());
        let positive = ReportedTop {
            tokens: vec![ReportedToken {
                text: "t0".into(),
                id: None,
                logprob: 0.5,
            }],
        };
        assert!(compare_reported(&row, &positive, &map, 1).is_err());
        assert!(compare_reported(&row[..2], &reported(&[(0, 0.5)]), &map, 1).is_err());
    }

    #[test]
    fn parses_both_layouts() {
        let completions = json!({"choices": [{"text": " a", "logprobs": {
            "tokens": [" a"], "token_logprobs": [-0.2],
            "top_logprobs": [{" a": -0.2, " b": -2.0, "c": -3.5}]}}]});
        let top = parse_top_logprobs(&completions).unwrap();
        assert_eq!(top.tokens.len(), 3);
        assert_eq!(top.tokens[0].text, " a");
        assert_eq!(top.tokens[2].logprob, -3.5);

        let chat = json!({"choices": [{"logprobs": {"content": [{"token": "x", "logprob": -0.1,
            "top_logprobs": [{"token": "y", "logprob": -2.5, "id": 7},
                             {"token": "x", "logprob": -0.1, "id": 4}]}]}}]});
        let top = parse_top_logprobs(&chat).unwrap();
        assert_eq!(top.tokens[0].id, Some(4));
        assert_eq!(top.tokens[1].text, "y");

        for bad in [
            json!({}),
            json!({"choices": []}),
            json!({"choices": [{"logprobs": null}]}),
            json!({"choices": [{"logprobs": {"other": 1}}]}),
            json!({"choices": [{"logprobs": {"top_logprobs": [{"a": "x"}]}}]}),
            json!({"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "a"}]}]}}]}),
        ] {
            assert!(parse_top_logprobs(&bad).is_err(), "{bad}");
        }
    }
}
