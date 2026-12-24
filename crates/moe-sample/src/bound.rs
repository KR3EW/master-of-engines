//! Candidate preselection from bounds: an exact output head that does not compute every logit.
//!
//! # Setting
//!
//! The output head of the model is one matrix row per token; a full pass computes all of them.
//! A cheaper first stage (a low-precision copy, a low-rank projection with a residual norm, one
//! value per band of tokens, ...) can deliver, for every token `i`, an **upper bound** `U_i` on
//! its logit and often also a **lower bound** `L_i`:
//!
//! ```text
//! L_i <= l_i <= U_i
//! ```
//!
//! This module answers: which tokens must be computed exactly so that the sampler returns the
//! *same token* as it would on the full row? It never looks at the first stage itself; all it
//! needs is that the bounds are valid.
//!
//! The reason this works for sampling and not just for greedy decoding is the keyed noise: the
//! noise `g_i = noise(seed, position, i)` of every token is known before any logit is. Sampling
//! is the maximum of `l_i / T + g_i`, a deterministic objective, and a deterministic objective
//! can be pruned with bounds.
//!
//! # Notation
//!
//! As in [`mod@crate::sample`]: `e_i = l_i + bias_i` (the bias is known exactly, so bounds on `l`
//! carry over: `u_i = U_i + bias_i >= e_i`, by monotonicity of rounded addition),
//! `z_i = e_i / T`, score `s_i = z_i + g_i`. `V` is the vocabulary, `w` the token the full
//! computation returns. A *floor* is a proven lower bound on a quantity of the full computation.
//!
//! All inequalities below hold for the rounded floating-point values, not just for real numbers:
//! the only operations between a logit and the value that is compared are an addition of the
//! bias, a multiplication by `1/T > 0` and an addition of `g_i`, each of which is monotone
//! non-decreasing under IEEE rounding. So `u_i >= e_i` implies `u_i/T + g_i >= s_i` bit for bit.
//!
//! # The resolver lemma
//!
//! Let `X` be any set of tokens whose logits are known exactly, and run the ordinary sampler
//! ([`crate::sample_sparse`]) on `X` alone. Each case below names a *candidate set* `C` and
//! shows: **if `C ⊆ X ⊆ V`, the sampler on `X` returns `w`.** Evaluating more tokens than
//! necessary is therefore always safe, and a caller may add any tokens it likes (for example
//! tokens with repetition penalties).
//!
//! ## Greedy (`T = 0`)
//!
//! `w` is the lowest id among the tokens with `e_i = e_max`. Let `F <= e_max` be a floor.
//!
//! ```text
//! C = { i : u_i >= F }
//! ```
//!
//! Every token with `e_i = e_max` has `u_i >= e_i = e_max >= F`, so all of them are in `C`, and
//! no token of `X` has a larger logit than `e_max`. The maximum over `X` and its tie-break are
//! those of `V`. ∎
//!
//! ## Temperature only (no `top_k`, `top_p = 1`, `min_p = 0`)
//!
//! `w` is the token with the largest `s_i` (lowest id among equals). Let `S <= s_w` be a floor on
//! the winning score.
//!
//! ```text
//! C = { i : u_i / T + g_i >= S }
//! ```
//!
//! Every token with `s_i = s_w` satisfies `u_i/T + g_i >= s_i = s_w >= S`. ∎ Note that tokens
//! with small noise drop out however large their bound is: the noise does part of the pruning.
//!
//! ## `min_p` (no `top_k`, `top_p = 1`)
//!
//! The kept set is `M = { i : z_i >= z_max + ln(min_p) }` and `w = argmax_{i in M} s_i`. Two
//! things must be right: the threshold (so `z_max`) and the maximum over `M`. Let `F <= e_max`
//! and `S <= s_w` be floors.
//!
//! ```text
//! A = { i : u_i >= F }                                              (pins z_max)
//! B = { i : u_i / T >= F / T + ln(min_p)  and  u_i / T + g_i >= S } (possible winners)
//! C = A ∪ B
//! ```
//!
//! *Proof.* As in the greedy case `A` contains a token attaining `e_max`, so `z_max` computed on
//! `X` is the true one and the sampler on `X` keeps exactly `M ∩ X`. The winner is in `M`, so
//! `u_w/T >= z_w >= z_max + ln(min_p) >= F/T + ln(min_p)`, and `u_w/T + g_w >= s_w >= S`; hence
//! `w ∈ B`, together with every token of `M` that ties with it. The maximum of `s` over `M ∩ X`
//! is attained at `w`. ∎
//!
//! `A` alone is not enough and `B` alone is not either: a token that attains `z_max` may have
//! small noise and miss `B`; without it the sampler on `X` would use too low a threshold and
//! could keep, and draw, a token that the full computation filters out.
//!
//! No sum over the vocabulary is needed anywhere: `min_p` only compares logit differences. This
//! is the vendor's recommended setting (`top_p = 1`, `min_p = 0.005`).
//!
//! ## `top_k` (alone or followed by `top_p` and `min_p`)
//!
//! The kept set starts from `K`, the first `k` tokens of the ranking. Let `F_k` be a floor on the
//! `k`-th largest effective logit.
//!
//! ```text
//! C = { i : u_i >= F_k }
//! ```
//!
//! *Proof.* Every member of `K` has `e_i >= e_(k) >= F_k`, so `K ⊆ C ⊆ X`. `K` is the top `k` of
//! `V`, hence also the top `k` of any `X` between `K` and `V`, with the same tie-breaks. From
//! here the sampler works inside `K` only (`top_p` is defined on the mass of `K`, `min_p` on
//! differences to the maximum, which is in `K`), so everything that follows is identical. ∎
//!
//! There is no score-based pruning here, and there cannot be: a token outside `K` with a high
//! score can only be recognised as "outside `K`" if the `k`-th value is known exactly, and that
//! needs all of `K`. In return `top_p` comes for free, because our filter order applies `top_k`
//! first and the nucleus is taken over `K`'s own mass.
//!
//! ## `top_p` without `top_k`: not exact from bounds, full head
//!
//! The nucleus is the shortest prefix of the ranking whose mass reaches `top_p * Z`, where
//! `Z = sum_{i in V} exp(z_i - z_max)` runs over the whole vocabulary. Bounds give only an
//! enclosure of the unevaluated tail,
//! `0 <= R <= R_hi = sum_{i not in X} exp(u_i / T - z_max)`, hence
//! `Z ∈ [Z_X, Z_X + R_hi]`. The cut after `n` tokens is certain only if
//!
//! ```text
//! S_n >= top_p * (Z_X + R_hi)      and      S_{n-1} < top_p * Z_X
//! ```
//!
//! and, in addition, every token outside `X` is certain to rank behind the cut
//! (`u_i < e_(n)`). That requires a tail bound `R_hi` that is small compared with the gap
//! between `S_n / top_p` and `Z_X`; with per-token bounds that are loose by a constant factor
//! `c` in probability, `R_hi` is `c` times the true tail and the test fails whenever the true
//! tail mass exceeds roughly `(1 - top_p) / c` of the total. Even when it holds, the full
//! computation adds 262,144 terms in a fixed order, and reproducing its rounded `Z` bit for bit
//! from a subset is impossible; the result would be "the same token unless the cut is within
//! rounding distance", which is not the guarantee this module gives. [`preselect`] therefore
//! answers [`Preselection::FullHead`], and the caller computes the whole row. The same applies
//! to log-probability requests, which need `Z` by definition.
//!
//! # Where the floors come from
//!
//! - **From lower bounds** ([`Floors::from_lower`]), in one shot: `F = max_i (L_i + bias_i)`;
//!   `F_k` is the `k`-th largest of these; `S` is the largest `(L_i + bias_i)/T + g_i` over
//!   tokens that are *certain* to be kept, i.e. all tokens if `min_p = 0`, otherwise those with
//!   `(L_i + bias_i)/T >= max_j u_j / T + ln(min_p)` (their lower bound clears the largest
//!   threshold that is still possible). This form needs one exact batch and suits a GPU: one
//!   bound pass, one compaction, one exact pass.
//! - **From exact values** ([`Floors::from_exact`]): any exactly evaluated token is its own
//!   lower bound. [`sample_with_bounds`] uses this to work with upper bounds only: it evaluates
//!   a few probes (the tokens with the largest upper bounds and the token with the largest upper
//!   score), derives floors from them and then evaluates the candidates. For `min_p` it first
//!   evaluates `A`, after which `z_max` is exact and `B` is as tight as it can be.
//!
//! Floors from different sources combine by taking the larger one ([`Floors::merge`]).
//!
//! # Summary
//!
//! | Setting | Exact from bounds | Candidate set |
//! |---|---|---|
//! | greedy | yes | `u_i >= F` |
//! | temperature | yes | `u_i/T + g_i >= S` |
//! | temperature + `min_p` | yes | `u_i >= F`, or `u_i/T >= F/T + ln(min_p)` and `u_i/T + g_i >= S` |
//! | `top_k` (+ `top_p`, + `min_p`) | yes | `u_i >= F_k` |
//! | `logit_bias`, bans | yes | bias is added to the bounds; banned tokens are dropped |
//! | `top_p` without `top_k` | no | full head |
//! | log-probabilities | no | full head |
//!
//! NaN bounds are treated conservatively: a NaN upper bound counts as positive infinity, a NaN
//! lower bound as negative infinity.
//!
//! # Usage
//!
//! One shot, as a two-pass output head would do it:
//!
//! ```
//! use moe_sample::bound::{Bounds, Floors, Preselection, preselect, resolve};
//! use moe_sample::{SamplerParams, sample};
//!
//! let logits = [1.0f32, 4.0, 3.5, -2.0, 0.5, -6.0]; // what the exact head would compute
//! // A cheap first stage knows every logit to within 0.25.
//! let upper: Vec<f32> = logits.iter().map(|l| l + 0.25).collect();
//! let lower: Vec<f32> = logits.iter().map(|l| l - 0.25).collect();
//! let (upper, lower) = (Bounds::PerToken(&upper), Bounds::PerToken(&lower));
//! let params = SamplerParams::default();
//! let (seed, position) = (42, 7);
//!
//! let floors = Floors::from_lower(&lower, &upper, &params, seed, position)?;
//! let choice = match preselect(&upper, &floors, &params, seed, position)? {
//!     Preselection::Candidates(tokens) => {
//!         assert!(tokens.len() < logits.len());
//!         // Compute only these rows exactly.
//!         let exact: Vec<f32> = tokens.iter().map(|&t| logits[t as usize]).collect();
//!         resolve(&tokens, &exact, &params, seed, position)?
//!     }
//!     Preselection::FullHead(_) => sample(&logits, &params, seed, position)?,
//! };
//! assert_eq!(choice, sample(&logits, &params, seed, position)?);
//! # Ok::<(), moe_sample::Error>(())
//! ```
//!
//! [`sample_with_bounds`] wraps the same steps around an evaluator callback and also works with
//! upper bounds alone.

use std::borrow::Cow;

use crate::noise::{Best, upper_table};
use crate::params::{Error, Result, SamplerParams};
use crate::sample::{
    CHUNK, Choice, Plan, check_vocab, has_nan, max_f32, sample, sample_sparse, scan_best, top_n,
};

/// Bounds on the raw logits of every token.
#[derive(Debug, Clone, Copy)]
pub enum Bounds<'a> {
    /// One bound per token.
    PerToken(&'a [f32]),
    /// One bound per group of `group_size` consecutive token ids; the last group may be shorter.
    Grouped {
        /// Vocabulary size.
        vocab: usize,
        /// Tokens per group, at least 1.
        group_size: usize,
        /// One bound per group, `ceil(vocab / group_size)` values.
        values: &'a [f32],
    },
}

impl Bounds<'_> {
    /// Number of tokens covered.
    #[must_use]
    pub fn vocab(&self) -> usize {
        match *self {
            Self::PerToken(values) => values.len(),
            Self::Grouped { vocab, .. } => vocab,
        }
    }

    fn check(&self) -> Result<()> {
        check_vocab(self.vocab())?;
        if let Self::Grouped {
            vocab,
            group_size,
            values,
        } = *self
        {
            if group_size == 0 {
                return Err(Error::InvalidVocabulary(0));
            }
            let expected = vocab.div_ceil(group_size);
            if values.len() != expected {
                return Err(Error::LengthMismatch {
                    expected,
                    actual: values.len(),
                });
            }
        }
        Ok(())
    }

    /// Bounds on the effective (biased) logits, one per token.
    pub(crate) fn effective(&self, params: &SamplerParams) -> Result<Cow<'_, [f32]>> {
        self.check()?;
        let vocab = self.vocab();
        let mut owned: Vec<f32> = match *self {
            Self::PerToken(values) if params.logit_bias.is_empty() => {
                return Ok(Cow::Borrowed(values));
            }
            Self::PerToken(values) => values.to_vec(),
            Self::Grouped {
                group_size, values, ..
            } => (0..vocab).map(|i| values[i / group_size]).collect(),
        };
        for &(token, bias) in &params.logit_bias {
            let slot = owned
                .get_mut(token as usize)
                .ok_or(Error::TokenOutOfRange { token, vocab })?;
            // A ban wins over a NaN bound.
            *slot = if bias == f32::NEG_INFINITY {
                f32::NEG_INFINITY
            } else {
                *slot + bias
            };
        }
        Ok(Cow::Owned(owned))
    }
}

/// Why the whole row must be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullHeadReason {
    /// `top_p < 1` without an effective `top_k`: the nucleus needs the mass of the whole
    /// vocabulary.
    TopPWithoutTopK,
}

/// Whether the parameters force a full row, independent of any bounds.
///
/// Log-probability requests always need the full row; that is the caller's knowledge and not
/// part of the parameters.
#[must_use]
pub fn full_head_reason(params: &SamplerParams, vocab: usize) -> Option<FullHeadReason> {
    let top_k_active = params.top_k != 0 && (params.top_k as usize) < vocab;
    (params.temperature != 0.0 && params.top_p < 1.0 && !top_k_active)
        .then_some(FullHeadReason::TopPWithoutTopK)
}

/// Proven lower bounds on quantities of the full computation. See the
/// [module documentation](self).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Floors {
    /// `F`: not larger than the largest effective logit.
    pub max_logit: f32,
    /// `F_k`: not larger than the `k`-th largest effective logit. Only used with `top_k`.
    pub kth_logit: f32,
    /// `S`: not larger than the score of the token the full computation returns. Only used when
    /// sampling without `top_k`.
    pub score: f64,
}

impl Floors {
    /// No knowledge: every token stays a candidate.
    pub const NONE: Self = Self {
        max_logit: f32::NEG_INFINITY,
        kth_logit: f32::NEG_INFINITY,
        score: f64::NEG_INFINITY,
    };

    /// The tighter of two valid sets of floors, component by component.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        Self {
            max_logit: self.max_logit.max(other.max_logit),
            kth_logit: self.kth_logit.max(other.kth_logit),
            score: self.score.max(other.score),
        }
    }

    /// Floors from lower bounds on every logit. `upper` is needed for the `min_p` case, where a
    /// token only counts towards the score floor if it is certain to pass the filter.
    ///
    /// # Errors
    ///
    /// Invalid parameters or bounds of different or unsupported size.
    pub fn from_lower(
        lower: &Bounds<'_>,
        upper: &Bounds<'_>,
        params: &SamplerParams,
        seed: u64,
        position: u64,
    ) -> Result<Self> {
        let plan = Plan::new(params, seed, position)?;
        let lo = lower.effective(params)?;
        let hi = upper.effective(params)?;
        if lo.len() != hi.len() {
            return Err(Error::LengthMismatch {
                expected: hi.len(),
                actual: lo.len(),
            });
        }
        Ok(floors_dense(&lo, max_upper(&hi), &plan))
    }

    /// Floors from exactly evaluated tokens (raw logits, parallel to `tokens`).
    ///
    /// `max_upper` must be an upper bound on the largest effective logit of the whole
    /// vocabulary: the largest biased upper bound, or the exact maximum once it is known. Pass
    /// positive infinity if nothing is known; the score floor is then only available without
    /// `min_p`.
    ///
    /// # Errors
    ///
    /// Invalid parameters or slices of different length.
    pub fn from_exact(
        tokens: &[u32],
        logits: &[f32],
        max_upper: f32,
        vocab: usize,
        params: &SamplerParams,
        seed: u64,
        position: u64,
    ) -> Result<Self> {
        let plan = Plan::new(params, seed, position)?;
        if tokens.len() != logits.len() {
            return Err(Error::LengthMismatch {
                expected: tokens.len(),
                actual: logits.len(),
            });
        }
        Ok(floors_from(
            tokens
                .iter()
                .zip(logits)
                .map(|(&t, &l)| (t, l + params.bias_of(t))),
            max_upper,
            &plan,
            vocab,
        ))
    }
}

/// Floors from a dense row of lower bounds on the effective logits. Same result as
/// [`floors_from`], computed with the vectorised kernels of the sampler.
fn floors_dense(lo: &[f32], max_upper: f32, plan: &Plan) -> Floors {
    let mut floors = Floors::NONE;
    floors.max_logit = max_f32(lo);
    if plan.greedy || floors.max_logit == f32::INFINITY {
        // (An infinite lower bound is not a usable bound; keep only the trivial floor.)
        return floors;
    }
    if plan.top_k < lo.len() {
        let ranked = top_n(lo, plan.top_k);
        if ranked.len() == plan.top_k {
            floors.kth_logit = ranked[plan.top_k - 1].e;
        }
        return floors;
    }
    if plan.top_p >= 1.0 {
        let guard = plan.theta(plan.z(max_upper));
        floors.score = scan_best(lo, None, plan, guard).score;
    }
    floors
}

/// Largest biased upper bound; positive infinity if any bound is NaN.
fn max_upper(hi: &[f32]) -> f32 {
    if has_nan(hi) {
        f32::INFINITY
    } else {
        max_f32(hi)
    }
}

pub(crate) fn floors_from(
    items: impl Iterator<Item = (u32, f32)> + Clone,
    max_upper: f32,
    plan: &Plan,
    vocab: usize,
) -> Floors {
    let mut floors = Floors::NONE;
    for (_, v) in items.clone() {
        if v > floors.max_logit {
            floors.max_logit = v;
        }
    }
    if plan.greedy {
        return floors;
    }
    if plan.top_k < vocab {
        let mut values: Vec<f32> = items
            .map(|(_, v)| v)
            .filter(|&v| v > f32::NEG_INFINITY)
            .collect();
        if values.len() >= plan.top_k {
            let (_, kth, _) = values.select_nth_unstable_by(plan.top_k - 1, |a, b| b.total_cmp(a));
            floors.kth_logit = *kth;
        }
        return floors;
    }
    if plan.top_p >= 1.0 {
        // A token counts if its lower bound clears the highest threshold still possible.
        let guard = plan.theta(plan.z(if max_upper.is_nan() {
            f32::INFINITY
        } else {
            max_upper
        }));
        let table = upper_table();
        let mut best = Best::NONE;
        for (token, v) in items {
            let z = plan.z(v);
            if z >= guard && z < f64::INFINITY {
                best.offer(plan.key, table, z, token);
            }
        }
        floors.score = best.score;
    }
    floors
}

/// The answer of [`preselect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Preselection {
    /// Compute these tokens exactly (ascending ids) and pass them to [`resolve`].
    Candidates(Vec<u32>),
    /// The parameters cannot be served from bounds; compute the whole row and call
    /// [`crate::sample()`].
    FullHead(FullHeadReason),
}

/// The tokens that can still be the result, given upper bounds on the logits and floors.
///
/// Guarantee: if the bounds and floors are valid and every returned token is evaluated exactly,
/// [`resolve`] on those tokens (or on any superset) returns the token and score that
/// [`crate::sample()`] returns on the full row.
///
/// # Errors
///
/// Invalid parameters or bounds.
pub fn preselect(
    upper: &Bounds<'_>,
    floors: &Floors,
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<Preselection> {
    let plan = Plan::new(params, seed, position)?;
    let hi = upper.effective(params)?;
    Ok(preselect_eff(&hi, floors, &plan))
}

/// Set `A` of the derivation: the tokens whose upper bound reaches the floor of the maximum.
/// Evaluating them exactly yields the exact largest logit.
///
/// # Errors
///
/// Invalid parameters or bounds.
pub fn max_candidates(
    upper: &Bounds<'_>,
    floors: &Floors,
    params: &SamplerParams,
) -> Result<Vec<u32>> {
    params.validate()?;
    let hi = upper.effective(params)?;
    Ok(at_least(&hi, floors.max_logit))
}

/// Tokens with `u >= floor`; NaN bounds are kept, banned tokens dropped.
pub(crate) fn at_least(hi: &[f32], floor: f32) -> Vec<u32> {
    let mut out = Vec::new();
    if has_nan(hi) {
        out.extend(
            hi.iter()
                .enumerate()
                .filter(|&(_, &u)| u != f32::NEG_INFINITY && (u >= floor || u.is_nan()))
                .map(|(i, _)| i as u32),
        );
    } else {
        for (c, chunk) in hi.chunks(CHUNK).enumerate() {
            if max_f32(chunk) < floor {
                continue;
            }
            for (j, &u) in chunk.iter().enumerate() {
                if u >= floor && u != f32::NEG_INFINITY {
                    out.push((c * CHUNK + j) as u32);
                }
            }
        }
    }
    out
}

pub(crate) fn preselect_eff(hi: &[f32], floors: &Floors, plan: &Plan) -> Preselection {
    if plan.greedy {
        return Preselection::Candidates(at_least(hi, floors.max_logit));
    }
    if plan.top_k < hi.len() {
        return Preselection::Candidates(at_least(hi, floors.kth_logit));
    }
    if plan.top_p < 1.0 {
        return Preselection::FullHead(FullHeadReason::TopPWithoutTopK);
    }
    let pin_max = plan.ln_min_p > f64::NEG_INFINITY;
    let theta_lo = plan.theta(plan.z(floors.max_logit));
    let floor_score = floors.score;
    let table = upper_table();
    let mut out = Vec::new();
    // Sets A and B of the derivation for one token, exact test. `u` is not NaN.
    let mut visit = |token: u32, u: f32| {
        if u == f32::NEG_INFINITY {
            return;
        }
        if pin_max && u >= floors.max_logit {
            out.push(token);
            return;
        }
        let uz = plan.z(u);
        if uz >= theta_lo && uz + plan.key.gumbel(token) >= floor_score {
            out.push(token);
        }
    };
    if has_nan(hi) {
        for (i, &u) in hi.iter().enumerate() {
            visit(i as u32, if u.is_nan() { f32::INFINITY } else { u });
        }
    } else {
        // A block is skipped if even its largest bound misses the lowest possible min_p
        // threshold; a token of set A always clears that threshold, so nothing is lost. Without
        // min_p the threshold is the most negative number and only banned blocks are skipped.
        let block_floor = if pin_max {
            lowest_logit_reaching(theta_lo, plan)
        } else {
            f32::MIN
        };
        for (c, chunk) in hi.chunks(CHUNK).enumerate() {
            if max_f32(chunk) < block_floor {
                continue;
            }
            for (q, quad) in chunk.chunks(4).enumerate() {
                let first = c * CHUNK + 4 * q;
                let buckets = plan.key.buckets((first / 4) as u32);
                for (j, (&u, &bucket)) in quad.iter().zip(&buckets).enumerate() {
                    // Cheap necessary condition first: the table lookup rejects almost every
                    // token before the exact noise is computed.
                    let uz = plan.z(u);
                    if (uz >= theta_lo && uz + table[bucket] >= floor_score)
                        || (pin_max && u >= floors.max_logit)
                    {
                        visit((first + j) as u32, u);
                    }
                }
            }
        }
    }
    Preselection::Candidates(out)
}

/// A logit `f` such that every logit `u` with `z(u) >= theta` satisfies `u >= f`: a safe block
/// threshold on the logit scale for a threshold given on the `z` scale.
fn lowest_logit_reaching(theta: f64, plan: &Plan) -> f32 {
    // theta / (1/T) = theta * T, rounded towards negative infinity and then lowered by a
    // relative margin that covers the rounding of the multiplication and the conversion.
    let estimate = theta / plan.inv_t;
    let lowered = estimate - estimate.abs() * 1e-6 - 1e-30;
    let f = lowered as f32;
    // The conversion to f32 rounds to nearest; make sure it did not round up past the margin.
    if f64::from(f) > lowered {
        f32::from_bits(if f > 0.0 {
            f.to_bits() - 1
        } else if f < 0.0 {
            f.to_bits() + 1
        } else {
            (-f32::MIN_POSITIVE).to_bits()
        })
    } else {
        f
    }
}

/// Draws the token from exactly evaluated candidates (raw logits, parallel to `tokens`).
///
/// This is [`crate::sample_sparse`]; the name marks its role as the second half of
/// [`preselect`].
///
/// # Errors
///
/// As [`crate::sample_sparse`].
pub fn resolve(
    tokens: &[u32],
    exact_logits: &[f32],
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<Choice> {
    sample_sparse(tokens, exact_logits, params, seed, position)
}

/// Number of probes [`sample_with_bounds`] evaluates beyond the minimum when it has no lower
/// bounds: the tokens with the largest upper bounds. A few more probes cost a few exact rows and
/// make the floors much tighter than a single one does.
const EXTRA_PROBES: usize = 4;

/// The result of [`sample_with_bounds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedChoice {
    /// The drawn token, identical to the full computation.
    pub choice: Choice,
    /// Number of logits that were computed exactly.
    pub evaluated: usize,
    /// Number of calls to the exact evaluator.
    pub batches: u32,
    /// Set if the whole row had to be computed.
    pub full_head: Option<FullHeadReason>,
}

/// Samples with an exact evaluator that is called only for the tokens that need it.
///
/// `upper` are upper bounds on the raw logits, `lower` optional lower bounds. `exact` receives a
/// list of token ids and must push exactly one raw logit per token onto the vector, in order.
///
/// With lower bounds the evaluator is called once (twice with `min_p`); without, a small probe
/// batch comes first. If the parameters need the whole row, it is called once with every token.
///
/// # Example
///
/// ```
/// use moe_sample::bound::{Bounds, sample_with_bounds};
/// use moe_sample::{SamplerParams, sample};
///
/// let logits = [1.0f32, 4.0, 3.5, -2.0, 0.5, -6.0];
/// // Upper bounds only: one value per group of two tokens.
/// let upper = Bounds::Grouped {
///     vocab: 6,
///     group_size: 2,
///     values: &[4.5, 3.75, 0.75],
/// };
/// let params = SamplerParams::greedy();
/// let got = sample_with_bounds(
///     &upper,
///     None,
///     |tokens, out| out.extend(tokens.iter().map(|&t| logits[t as usize])),
///     &params,
///     0,
///     0,
/// )?;
/// assert_eq!(got.choice, sample(&logits, &params, 0, 0)?);
/// assert_eq!(got.evaluated, 4); // the last group can never reach the maximum
/// # Ok::<(), moe_sample::Error>(())
/// ```
///
/// # Errors
///
/// Invalid parameters or bounds, an evaluator that returns the wrong number of values, or no
/// token left.
pub fn sample_with_bounds<F>(
    upper: &Bounds<'_>,
    lower: Option<&Bounds<'_>>,
    mut exact: F,
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<BoundedChoice>
where
    F: FnMut(&[u32], &mut Vec<f32>),
{
    let plan = Plan::new(params, seed, position)?;
    let hi = upper.effective(params)?;
    let vocab = hi.len();

    let mut known_tokens: Vec<u32> = Vec::new();
    let mut known_logits: Vec<f32> = Vec::new();
    let mut is_known = vec![false; vocab];
    let mut batches = 0;
    let mut evaluate = |mut tokens: Vec<u32>,
                        known_tokens: &mut Vec<u32>,
                        known_logits: &mut Vec<f32>|
     -> Result<()> {
        tokens.retain(|&t| !std::mem::replace(&mut is_known[t as usize], true));
        if tokens.is_empty() {
            return Ok(());
        }
        let mut out = Vec::with_capacity(tokens.len());
        exact(&tokens, &mut out);
        if out.len() != tokens.len() {
            return Err(Error::LengthMismatch {
                expected: tokens.len(),
                actual: out.len(),
            });
        }
        batches += 1;
        known_tokens.extend_from_slice(&tokens);
        known_logits.extend_from_slice(&out);
        Ok(())
    };

    if let Some(reason) = full_head_reason(params, vocab) {
        evaluate(
            (0..vocab as u32).collect(),
            &mut known_tokens,
            &mut known_logits,
        )?;
        return Ok(BoundedChoice {
            choice: sample(&known_logits, params, seed, position)?,
            evaluated: vocab,
            batches,
            full_head: Some(reason),
        });
    }

    let hi_max = max_upper(&hi);
    let exact_floors = |tokens: &[u32], logits: &[f32], max_upper: f32| {
        floors_from(
            tokens
                .iter()
                .zip(logits)
                .map(|(&t, &l)| (t, l + params.bias_of(t))),
            max_upper,
            &plan,
            vocab,
        )
    };

    let mut floors = Floors::NONE;
    match lower {
        Some(lower) => {
            floors = floors.merge(Floors::from_lower(lower, upper, params, seed, position)?);
        }
        None => {
            // Probes: the tokens most likely to set the floors.
            let top_k_active = !plan.greedy && plan.top_k < vocab;
            let wanted = if top_k_active { plan.top_k } else { 0 }.saturating_add(EXTRA_PROBES);
            let mut probes: Vec<u32> = top_n(&hi, wanted.min(vocab))
                .iter()
                .map(|r| r.token)
                .collect();
            if !plan.greedy && !top_k_active {
                let table = upper_table();
                let mut best = Best::NONE;
                for (i, &u) in hi.iter().enumerate() {
                    let uz = plan.z(u);
                    if uz > f64::NEG_INFINITY && uz < f64::INFINITY {
                        best.offer(plan.key, table, uz, i as u32);
                    }
                }
                if best.token != u32::MAX {
                    probes.push(best.token);
                }
            }
            evaluate(probes, &mut known_tokens, &mut known_logits)?;
            floors = floors.merge(exact_floors(&known_tokens, &known_logits, hi_max));
        }
    }

    let pin_max = !plan.greedy && plan.top_k >= vocab && plan.ln_min_p > f64::NEG_INFINITY;
    if pin_max {
        // Set A first: afterwards the maximum is exact and set B is as small as it can be.
        evaluate(
            at_least(&hi, floors.max_logit),
            &mut known_tokens,
            &mut known_logits,
        )?;
        let exact_max = known_tokens
            .iter()
            .zip(&known_logits)
            .map(|(&t, &l)| l + params.bias_of(t))
            .fold(f32::NEG_INFINITY, |m, e| if e > m { e } else { m });
        floors = floors.merge(exact_floors(&known_tokens, &known_logits, exact_max));
    }

    if let Preselection::Candidates(candidates) = preselect_eff(&hi, &floors, &plan) {
        evaluate(candidates, &mut known_tokens, &mut known_logits)?;
    }
    Ok(BoundedChoice {
        choice: sample_sparse(&known_tokens, &known_logits, params, seed, position)?,
        evaluated: known_tokens.len(),
        batches,
        full_head: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_threshold_never_cuts_off_a_reaching_logit() {
        // Every logit below the returned value must miss the threshold on the z scale.
        let mut state = 9u64;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut finite = 0;
        for _ in 0..200_000 {
            let temperature = (10f64.powf(next() * 8.0 - 5.0)) as f32;
            let params = SamplerParams {
                temperature,
                min_p: 0.005,
                ..SamplerParams::default()
            };
            let plan = Plan::new(&params, 0, 0).unwrap();
            let magnitude = 10f64.powf(next() * 50.0 - 40.0);
            let theta = match (next() * 4.0) as u32 {
                0 => 0.0,
                1 => magnitude,
                _ => -magnitude,
            };
            let f = lowest_logit_reaching(theta, &plan);
            if f == f32::NEG_INFINITY {
                continue;
            }
            finite += 1;
            assert!(
                plan.z(f.next_down()) < theta,
                "T = {temperature}, theta = {theta}, f = {f}"
            );
            // And the threshold is not uselessly low: within a factor of the true cut.
            if theta.abs() > 1e-20 && f.is_finite() {
                let true_cut = theta * f64::from(temperature);
                assert!((f64::from(f) - true_cut).abs() <= true_cut.abs() * 1e-5 + 1e-29);
            }
        }
        assert!(finite > 150_000);
        let plan = Plan::new(&SamplerParams::default(), 0, 0).unwrap();
        assert_eq!(lowest_logit_reaching(f64::MIN, &plan), f32::NEG_INFINITY);
    }
}
