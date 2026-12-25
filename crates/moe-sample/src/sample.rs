//! Sampling as a maximum search.
//!
//! # Definition
//!
//! Given one row of logits `l`, parameters, a seed and a position, the chosen token is defined by
//! the following steps. Every step is a pure function of its inputs; there is no generator state.
//!
//! 1. **Bias.** `e_i = l_i + bias_i` in `f32`. A bias of negative infinity bans the token. NaN
//!    logits are treated as banned.
//! 2. **Greedy.** If `temperature == 0`, the result is the token with the largest `e_i`, the
//!    lowest id among equals. No further step applies.
//! 3. **Ranking.** Tokens are ranked by descending `e_i`, ascending id among equals.
//! 4. **Temperature.** `z_i = e_i * (1 / T)` in `f64`; `z_max` is the largest.
//! 5. **top_k.** If `0 < top_k < vocabulary`, keep the first `top_k` tokens of the ranking.
//! 6. **top_p.** If `top_p < 1`, let `w_i = exp(z_i - z_max)`, `Z` the sum of `w_i` over the
//!    tokens kept so far (added in ascending id order) and `S_n` the sum over the first `n`
//!    tokens of the ranking (added in rank order). Keep the first `n` tokens for the smallest
//!    `n` with `S_n >= top_p * Z`, or all of them if there is no such `n`. The nucleus is thus
//!    taken over the distribution *after* `top_k`, renormalised.
//! 7. **min_p.** If `min_p > 0`, keep the tokens with `z_i >= z_max + ln(min_p)`. This is the
//!    condition `p_i >= min_p * p_max`; it depends on logit differences only.
//! 8. **Draw.** The result is the kept token with the largest `z_i + noise(seed, position, i)`,
//!    the lowest id among equals.
//!
//! Step 8 is the Gumbel-max trick: with independent Gumbel(0, 1) noise the maximum falls on
//! token `i` with probability `exp(z_i) / sum_j exp(z_j)` over the kept tokens. `exp` and `ln`
//! are the deterministic versions of [`crate::detmath`], so the definition is bit-exact on every
//! platform.
//!
//! All three filters keep a prefix of the ranking, so the kept set is always "the first `n`
//! tokens". Consequences worth knowing: `top_k`, `top_p` and `min_p` commute with each other
//! except that `top_p` sees the mass after `top_k` and before `min_p`; and the token with the
//! largest logit always survives.
//!
//! # Implementations
//!
//! [`sample()`] works on a dense row and is tuned for a vocabulary of 262,144.
//! [`sample_sparse`] implements the same definition in the most direct way on an arbitrary
//! subset of tokens; it is the reference the dense path is tested against and the resolver for
//! the bound-based preselection in [`crate::bound`].

use std::borrow::Cow;
use std::collections::BinaryHeap;

use crate::detmath::{exp, ln};
use crate::noise::{Best, NoiseKey, upper_table};
use crate::params::{Error, Result, SamplerParams};

/// The outcome of one sampling step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    /// The chosen token.
    pub token: u32,
    /// The winning value `z + noise` (for greedy decoding: the biased logit).
    pub score: f64,
}

/// Parameters in the form the kernels need.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plan {
    pub greedy: bool,
    pub inv_t: f64,
    /// `usize::MAX` when off.
    pub top_k: usize,
    pub top_p: f64,
    /// Negative infinity when off.
    pub ln_min_p: f64,
    pub key: NoiseKey,
}

impl Plan {
    pub(crate) fn new(params: &SamplerParams, seed: u64, position: u64) -> Result<Self> {
        params.validate()?;
        let greedy = params.temperature == 0.0;
        Ok(Self {
            greedy,
            inv_t: if greedy {
                1.0
            } else {
                1.0 / f64::from(params.temperature)
            },
            top_k: if params.top_k == 0 {
                usize::MAX
            } else {
                params.top_k as usize
            },
            top_p: f64::from(params.top_p),
            ln_min_p: if params.min_p == 0.0 {
                f64::NEG_INFINITY
            } else {
                ln(f64::from(params.min_p))
            },
            key: NoiseKey::new(seed, position),
        })
    }

    /// The min_p threshold for a given `z_max`; `f64::MIN` (every finite value passes) when off.
    #[inline]
    pub(crate) fn theta(&self, z_max: f64) -> f64 {
        (z_max + self.ln_min_p).max(f64::MIN)
    }

    #[inline]
    pub(crate) fn z(&self, e: f32) -> f64 {
        f64::from(e) * self.inv_t
    }
}

pub(crate) fn check_vocab(len: usize) -> Result<()> {
    if len == 0 || len > u32::MAX as usize {
        return Err(Error::InvalidVocabulary(len));
    }
    Ok(())
}

/// Applies the bias list to a dense row (step 1).
pub(crate) fn effective<'a>(logits: &'a [f32], params: &SamplerParams) -> Result<Cow<'a, [f32]>> {
    if params.logit_bias.is_empty() {
        return Ok(Cow::Borrowed(logits));
    }
    let mut owned = logits.to_vec();
    for &(token, bias) in &params.logit_bias {
        let slot = owned
            .get_mut(token as usize)
            .ok_or(Error::TokenOutOfRange {
                token,
                vocab: logits.len(),
            })?;
        *slot += bias;
    }
    Ok(Cow::Owned(owned))
}

/// Largest value of a slice, ignoring NaN; negative infinity if there is none.
///
/// Sixteen independent running maxima, so the compiler turns the loop into vector compares.
#[inline]
pub(crate) fn max_f32(xs: &[f32]) -> f32 {
    const LANES: usize = 16;
    let (chunks, rest) = xs.as_chunks::<LANES>();
    let mut acc = [f32::NEG_INFINITY; LANES];
    for chunk in chunks {
        for (a, &x) in acc.iter_mut().zip(chunk) {
            if x > *a {
                *a = x;
            }
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &x in acc.iter().chain(rest) {
        if x > m {
            m = x;
        }
    }
    m
}

/// Tokens per block of the block maxima. A multiple of four, see `draw_threshold`.
pub(crate) const CHUNK: usize = 256;

/// The maximum of every block of [`CHUNK`] consecutive tokens.
fn chunk_maxima(eff: &[f32]) -> Vec<f32> {
    eff.chunks(CHUNK).map(max_f32).collect()
}

/// A biased dense row with the maximum of every block of tokens. The filters use the block
/// maxima to skip blocks that cannot contain a kept token, which is almost all of them.
pub(crate) struct Row<'a> {
    pub eff: &'a [f32],
    chunk_max: Vec<f32>,
    /// The largest effective logit (finite).
    pub max: f32,
}

impl<'a> Row<'a> {
    pub(crate) fn new(eff: &'a [f32]) -> Result<Self> {
        let chunk_max = chunk_maxima(eff);
        let max = max_f32(&chunk_max);
        if max == f32::NEG_INFINITY {
            return Err(Error::NoCandidates);
        }
        let row = Self {
            eff,
            chunk_max,
            max,
        };
        if max == f32::INFINITY {
            return Err(Error::InfiniteLogit {
                token: row.argmax(),
            });
        }
        Ok(row)
    }

    /// The lowest token id that attains the maximum.
    pub(crate) fn argmax(&self) -> u32 {
        let c = self
            .chunk_max
            .iter()
            .position(|&m| m == self.max)
            .unwrap_or(0);
        let start = c * CHUNK;
        let j = self.eff[start..]
            .iter()
            .position(|&x| x == self.max)
            .unwrap_or(0);
        (start + j) as u32
    }

    /// The first `n` tokens of the ranking (fewer if fewer are valid).
    pub(crate) fn top_n(&self, n: usize) -> Vec<Ranked> {
        top_n_chunks(self.eff, &self.chunk_max, n)
    }
}

/// One ranked token. The ordering is "greater means worse", so a max-heap keeps the worst kept
/// token on top and `into_sorted_vec` yields the ranking, best first.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ranked {
    pub e: f32,
    pub token: u32,
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .e
            .total_cmp(&self.e)
            .then(self.token.cmp(&other.token))
    }
}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for Ranked {}

/// The first `n` tokens of the ranking of a dense row (fewer if fewer are valid).
pub(crate) fn top_n(eff: &[f32], n: usize) -> Vec<Ranked> {
    top_n_chunks(eff, &chunk_maxima(eff), n)
}

fn top_n_chunks(eff: &[f32], chunk_max: &[f32], n: usize) -> Vec<Ranked> {
    if n >= eff.len() {
        return whole_ranking(eff);
    }
    let mut heap: BinaryHeap<Ranked> = BinaryHeap::with_capacity(n.min(eff.len()) + 1);
    let mut kth = f32::NEG_INFINITY;
    for (c, (chunk, &chunk_max)) in eff.chunks(CHUNK).zip(chunk_max).enumerate() {
        // A block whose maximum is negative infinity (all banned) is skipped as well.
        if chunk_max <= kth {
            continue;
        }
        for (j, &l) in chunk.iter().enumerate() {
            // Ids ascend, so an equal logit ranks behind what is already kept.
            if l > kth {
                // Adding 0.0 turns -0.0 into +0.0, so the total order agrees with the values.
                heap.push(Ranked {
                    e: l + 0.0,
                    token: (c * CHUNK + j) as u32,
                });
                if heap.len() > n {
                    heap.pop();
                }
                if heap.len() == n {
                    kth = heap.peek().map_or(f32::NEG_INFINITY, |r| r.e);
                }
            }
        }
    }
    heap.into_sorted_vec()
}

/// The ranking of all valid tokens of a dense row. top_p needs it when the distribution is so flat
/// that the nucleus takes in most tokens. The order is total, so sorting gives what a heap would,
/// in a fraction of the time.
fn whole_ranking(eff: &[f32]) -> Vec<Ranked> {
    let valid = eff.iter().zip(0..).filter(|(l, _)| **l > f32::NEG_INFINITY);
    // Adding 0.0: as in `top_n_chunks`.
    let mut all: Vec<Ranked> = valid
        .map(|(&l, token)| Ranked { e: l + 0.0, token })
        .collect();
    all.sort_unstable();
    all
}

/// The kept set after all filters (steps 5 to 7).
pub(crate) enum Survivors {
    /// Every token with `z >= theta`.
    Threshold(f64),
    /// These tokens, in rank order, with their `z`.
    Ranked(Vec<(f64, u32)>),
}

/// Sum of `exp(z - z_max)` over `ranked`, added in ascending id order.
fn mass_by_id(ranked: &[Ranked], plan: &Plan, z_max: f64) -> f64 {
    let mut by_id: Vec<Ranked> = ranked.to_vec();
    by_id.sort_unstable_by_key(|r| r.token);
    by_id.iter().map(|r| exp(plan.z(r.e) - z_max)).sum()
}

/// Applies top_p and min_p to a ranked list that already had top_k applied.
///
/// `ranked` holds the first tokens of the ranking. If `complete` is false it may be a strict
/// prefix of the set top_p works on; `None` is then returned when the nucleus does not end inside
/// it. `total` is the mass `Z` of the full set if it was computed elsewhere.
fn filter_ranked(
    ranked: &[Ranked],
    complete: bool,
    total: Option<f64>,
    plan: &Plan,
) -> Option<Vec<(f64, u32)>> {
    let z_max = plan.z(ranked.first()?.e);
    let mut keep = ranked.len();
    if plan.top_p < 1.0 {
        let total = total.unwrap_or_else(|| mass_by_id(ranked, plan, z_max));
        let target = plan.top_p * total;
        let mut partial = 0.0;
        let mut cut = None;
        for (n, r) in ranked.iter().enumerate() {
            partial += exp(plan.z(r.e) - z_max);
            if partial >= target {
                cut = Some(n + 1);
                break;
            }
        }
        match cut {
            Some(n) => keep = n,
            None if complete => {}
            None => return None,
        }
    }
    let theta = plan.theta(z_max);
    Some(
        ranked[..keep]
            .iter()
            .map(|r| (plan.z(r.e), r.token))
            .take_while(|&(z, _)| z >= theta)
            .collect(),
    )
}

/// Steps 5 to 7 on a dense row.
pub(crate) fn survivors(row: &Row<'_>, plan: &Plan) -> Survivors {
    let eff = row.eff;
    let z_max = plan.z(row.max);
    let top_k_active = plan.top_k < eff.len();
    if !top_k_active && plan.top_p >= 1.0 {
        return Survivors::Threshold(plan.theta(z_max));
    }
    if top_k_active {
        let ranked = row.top_n(plan.top_k);
        return Survivors::Ranked(filter_ranked(&ranked, true, None, plan).unwrap_or_default());
    }
    // top_p over the whole vocabulary: the total mass needs every logit once. The nucleus is
    // then searched in a growing prefix of the ranking, so a peaked distribution never pays for
    // a full sort.
    let total: f64 = eff
        .iter()
        .filter(|&&l| l > f32::NEG_INFINITY)
        .map(|&l| exp(plan.z(l) - z_max))
        .sum();
    let mut n = 256;
    loop {
        let ranked = row.top_n(n);
        let complete = ranked.len() < n || n >= eff.len();
        if let Some(kept) = filter_ranked(&ranked, complete, Some(total), plan) {
            return Survivors::Ranked(kept);
        }
        // One more try, then all of them: a heap of tens of thousands costs more than sorting.
        n = if n == 256 { 4096 } else { eff.len() };
    }
}

/// Step 8 over a dense row with a threshold filter.
fn draw_threshold(row: &Row<'_>, plan: &Plan, theta: f64) -> Best {
    scan_best(row.eff, Some(&row.chunk_max), plan, theta)
}

/// The largest `z + noise` over the tokens of a dense row with `z >= theta` (`theta` finite).
/// `chunk_max` are the block maxima of `eff` if they are already known.
pub(crate) fn scan_best(eff: &[f32], chunk_max: Option<&[f32]>, plan: &Plan, theta: f64) -> Best {
    let table = upper_table();
    let mut best = Best::NONE;
    for (c, chunk) in eff.chunks(CHUNK).enumerate() {
        let chunk_max = chunk_max.map_or_else(|| max_f32(chunk), |m| m[c]);
        if plan.z(chunk_max) < theta {
            continue;
        }
        // Blocks start at a multiple of four, so the shared noise words line up.
        let (quads, rest) = chunk.as_chunks::<4>();
        let base = c * CHUNK;
        for (q, quad) in quads.iter().enumerate() {
            let first = base + 4 * q;
            let buckets = plan.key.buckets((first / 4) as u32);
            for (j, (&l, &bucket)) in quad.iter().zip(&buckets).enumerate() {
                let z = plan.z(l);
                if z >= theta {
                    best.offer_bucket(plan.key, table, z, (first + j) as u32, bucket);
                }
            }
        }
        for (j, &l) in rest.iter().enumerate() {
            let z = plan.z(l);
            if z >= theta {
                best.offer(plan.key, table, z, (base + 4 * quads.len() + j) as u32);
            }
        }
    }
    best
}

/// Whether a slice contains a NaN. Written as a sum so that it vectorises.
pub(crate) fn has_nan(xs: &[f32]) -> bool {
    xs.iter().map(|x| u32::from(x.is_nan())).sum::<u32>() != 0
}

/// Steps 2 to 8 when no filter is set: one pass, no block maxima.
///
/// The running maximum starts at the most negative finite number instead of negative infinity,
/// so banned tokens (`z` of negative infinity) and NaN never pass the comparison and need no
/// test of their own.
fn draw_unfiltered(eff: &[f32], plan: &Plan) -> Result<Choice> {
    let table = upper_table();
    let mut best = Best {
        score: f64::MIN,
        token: u32::MAX,
    };
    let (quads, rest) = eff.as_chunks::<4>();
    for (q, quad) in quads.iter().enumerate() {
        // One mixing round yields the leading noise bits of four tokens.
        let buckets = plan.key.buckets(q as u32);
        for (j, (&l, &bucket)) in quad.iter().zip(&buckets).enumerate() {
            best.offer_bucket(plan.key, table, plan.z(l), (4 * q + j) as u32, bucket);
        }
    }
    for (j, &l) in rest.iter().enumerate() {
        best.offer(plan.key, table, plan.z(l), (4 * quads.len() + j) as u32);
    }
    if best.token == u32::MAX {
        return Err(Error::NoCandidates);
    }
    if best.score == f64::INFINITY {
        return Err(Error::InfiniteLogit { token: best.token });
    }
    Ok(Choice {
        token: best.token,
        score: best.score,
    })
}

/// Draws one token from a dense row of logits.
///
/// The result is a pure function of `(logits, params, seed, position)`; see the
/// [module documentation](self) for the exact definition.
///
/// # Errors
///
/// Invalid parameters, an empty row, a bias for a token outside the row, a logit of positive
/// infinity, or no token left (all banned or NaN).
pub fn sample(logits: &[f32], params: &SamplerParams, seed: u64, position: u64) -> Result<Choice> {
    let plan = Plan::new(params, seed, position)?;
    check_vocab(logits.len())?;
    let eff = effective(logits, params)?;
    let unfiltered =
        plan.top_k >= eff.len() && plan.top_p >= 1.0 && plan.ln_min_p == f64::NEG_INFINITY;
    if !plan.greedy && unfiltered {
        return draw_unfiltered(&eff, &plan);
    }
    Ok(draw(&Row::new(&eff)?, &plan))
}

/// Steps 2 to 8 on a biased dense row.
pub(crate) fn draw(row: &Row<'_>, plan: &Plan) -> Choice {
    if plan.greedy {
        return Choice {
            token: row.argmax(),
            score: f64::from(row.max),
        };
    }
    let best = match survivors(row, plan) {
        Survivors::Threshold(theta) => draw_threshold(row, plan, theta),
        Survivors::Ranked(kept) => draw_ranked(&kept, plan),
    };
    Choice {
        token: best.token,
        score: best.score,
    }
}

fn draw_ranked(kept: &[(f64, u32)], plan: &Plan) -> Best {
    let table = upper_table();
    let mut best = Best::NONE;
    for &(z, token) in kept {
        best.offer(plan.key, table, z, token);
    }
    best
}

/// Draws one token from a subset of the vocabulary, given as parallel slices of token ids and
/// logits.
///
/// This is the direct transcription of the definition in the [module documentation](self): it
/// sorts the whole subset and applies the steps one by one. With `tokens = 0..vocabulary` it
/// returns exactly what [`sample()`] returns. Token ids must be unique.
///
/// `top_k` counts as off when it is not smaller than the number of tokens given.
///
/// # Errors
///
/// Invalid parameters, slices of different length, or no token left.
pub fn sample_sparse(
    tokens: &[u32],
    logits: &[f32],
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<Choice> {
    let plan = Plan::new(params, seed, position)?;
    if tokens.len() != logits.len() {
        return Err(Error::LengthMismatch {
            expected: tokens.len(),
            actual: logits.len(),
        });
    }
    let mut ranked = Vec::with_capacity(tokens.len());
    for (&token, &l) in tokens.iter().zip(logits) {
        let e = l + params.bias_of(token) + 0.0;
        if e == f32::INFINITY {
            return Err(Error::InfiniteLogit { token });
        }
        if e > f32::NEG_INFINITY {
            ranked.push(Ranked { e, token });
        }
    }
    ranked.sort_unstable();
    let first = *ranked.first().ok_or(Error::NoCandidates)?;
    if plan.greedy {
        return Ok(Choice {
            token: first.token,
            score: f64::from(first.e),
        });
    }
    ranked.truncate(plan.top_k);
    let kept = filter_ranked(&ranked, true, None, &plan).unwrap_or_default();
    let best = draw_ranked(&kept, &plan);
    Ok(Choice {
        token: best.token,
        score: best.score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::noise;

    #[test]
    fn greedy_picks_lowest_id_of_the_maximum() {
        let logits = [1.0, 5.0, 5.0, -2.0];
        let c = sample(&logits, &SamplerParams::greedy(), 1, 2).unwrap();
        assert_eq!(c.token, 1);
        let ids = [3, 2, 1, 0];
        let rev = [-2.0, 5.0, 5.0, 1.0];
        assert_eq!(
            sample_sparse(&ids, &rev, &SamplerParams::greedy(), 1, 2)
                .unwrap()
                .token,
            1
        );
    }

    /// Sorted at once or kept in a heap: the same ranking, bit by bit, for flat rows, equal and
    /// opposite zeros, banned tokens and NaN.
    #[test]
    fn the_whole_ranking_is_that_of_the_heap() {
        let tokens = 3 * CHUNK + 5;
        let flat = vec![0.0f32; tokens];
        let few = |i: usize| ((i * 7919) % 23) as f32 - 11.0;
        let mixed: Vec<f32> = (0..tokens)
            .map(|i| match i % 9 {
                0 => f32::NEG_INFINITY,
                1 => -0.0,
                2 => 0.0,
                3 => f32::NAN,
                _ => few(i),
            })
            .collect();
        for row in [&flat, &mixed] {
            let bits = |r: &Ranked| (r.e.to_bits(), r.token);
            let whole: Vec<_> = top_n(row, tokens).iter().map(bits).collect();
            let valid = row.iter().filter(|l| **l > f32::NEG_INFINITY).count();
            assert_eq!(whole.len(), valid);
            for n in [1, 256, valid.min(tokens - 1)] {
                let heap: Vec<_> = top_n(row, n).iter().map(bits).collect();
                assert_eq!(heap, whole[..n]);
            }
        }
    }

    #[test]
    fn draw_is_the_noisy_maximum() {
        let logits = [0.3f32, -1.0, 2.0, 0.9, 1.5];
        let params = SamplerParams::temperature(0.7);
        for position in 0..200 {
            let c = sample(&logits, &params, 11, position).unwrap();
            let inv_t = 1.0 / f64::from(0.7f32);
            let scores: Vec<f64> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| f64::from(l) * inv_t + noise(11, position, i as u32))
                .collect();
            let want = (0..5)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap();
            assert_eq!(c.token as usize, want);
            assert_eq!(c.score, scores[want]);
        }
    }

    #[test]
    fn errors() {
        let p = SamplerParams::default();
        assert_eq!(sample(&[], &p, 0, 0), Err(Error::InvalidVocabulary(0)));
        assert_eq!(
            sample(&[f32::NAN, f32::NEG_INFINITY], &p, 0, 0),
            Err(Error::NoCandidates)
        );
        assert_eq!(
            sample(&[0.0, f32::INFINITY], &p, 0, 0),
            Err(Error::InfiniteLogit { token: 1 })
        );
        let banned = p.clone().with_logit_bias([(0, f32::NEG_INFINITY)]);
        assert_eq!(sample(&[1.0], &banned, 0, 0), Err(Error::NoCandidates));
        let out = p.clone().with_logit_bias([(9, 1.0)]);
        assert_eq!(
            sample(&[1.0], &out, 0, 0),
            Err(Error::TokenOutOfRange { token: 9, vocab: 1 })
        );
        assert!(sample_sparse(&[0], &[1.0, 2.0], &p, 0, 0).is_err());
    }

    #[test]
    fn nan_and_banned_tokens_are_never_drawn() {
        let logits = [f32::NAN, 0.0, 50.0, 0.5, f32::NEG_INFINITY];
        let params = SamplerParams::temperature(1.0).with_logit_bias([(2, f32::NEG_INFINITY)]);
        for position in 0..500 {
            let t = sample(&logits, &params, 3, position).unwrap().token;
            assert!(t == 1 || t == 3, "{t}");
        }
    }
}
