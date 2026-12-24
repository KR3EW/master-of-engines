//! Drawing with bounds that come in two steps, and `top_k` and `top_p` without the whole row.
//!
//! [`sample_two_step`] is the order of work of a screened output head on a device: upper bounds
//! of all logits, exact logits of a few seeds for the floors, better bounds for the tokens left,
//! exact logits of what is left after that, the draw. If the bounds hold, the token and its
//! score are those of [`crate::sample()`] on the full row.
//!
//! # `top_k` and `top_p` from the free draw
//!
//! `top_k` and `top_p` keep a prefix `P` of the ranking; `min_p` keeps the set `M`. The result is
//! the token with the largest score in `P` and `M`. Let `w` be the winner over `M` alone, the
//! *free draw*. **If `w` lies in `P`, it is the result:** it has the largest score of a larger
//! set and belongs to the smaller one. So neither the `k`-th largest logit nor the mass of the
//! whole vocabulary is needed, only the place of `w` in the ranking:
//!
//! - All tokens ranked before `w` have `e_i >= e_w`, so they are among the tokens with
//!   `u_i >= e_w`. With their exact logits the number `r` and the mass `B` of the tokens before
//!   `w` are known.
//! - `w` survives `top_k` if `r < top_k`.
//! - `w` survives `top_p` if `B < top_p Z`, because the nucleus ends at the first token that
//!   brings the sum to `top_p Z`. Any lower bound of `Z` will do. Without `top_k` that is the
//!   mass of all exact logits; with `top_k` it is that of the tokens above the floor, if there
//!   are at most `top_k` of them, or else `B` plus the mass of `w`: what is known to be kept. A
//!   relative margin of `1e-9` covers the rounding of both sums (at most
//!   `2^18` terms, each addition off by `2^-53`).
//!
//! Nothing here is a matter of chance: the bounds hold for every row, and where the place of the
//! free draw is not shown, or it lies outside the nucleus, the whole row is computed.

use crate::bound::{Bounds, Floors, Preselection, at_least, floors_from, preselect_eff};
use crate::detmath::exp;
use crate::noise::{Best, upper_table};
use crate::params::{Error, Result, SamplerParams};
use crate::sample::{Choice, Plan, check_vocab, sample, sample_sparse};

/// Relative margin of the comparison of two sums.
const MARGIN: f64 = 1e-9;

/// Whether the free draw `free` (the draw without `top_k` and `top_p`) is also the draw with
/// them; see the [module documentation](self). `false` means "not proven".
///
/// `tokens` with their raw `logits` must hold every token whose biased logit is at least `floor`,
/// without repeats; more tokens do no harm. Nothing is proven for a free draw below the floor.
///
/// # Errors
///
/// Invalid parameters, slices of different length, or `free.token` not among the tokens.
pub fn free_draw_stands(
    tokens: &[u32],
    logits: &[f32],
    free: u32,
    floor: f32,
    params: &SamplerParams,
) -> Result<bool> {
    let plan = Plan::new(params, 0, 0)?;
    if tokens.len() != logits.len() {
        return Err(Error::LengthMismatch {
            expected: tokens.len(),
            actual: logits.len(),
        });
    }
    let biased = || {
        tokens
            .iter()
            .zip(logits)
            .map(|(t, l)| (*t, l + params.bias_of(*t)))
            .filter(|(_, e)| *e > f32::NEG_INFINITY)
    };
    let (_, own) = biased()
        .find(|(t, _)| *t == free)
        .ok_or(Error::NoCandidates)?;
    if plan.greedy {
        return Ok(true);
    }
    let z_own = plan.z(own);
    // Relative to the free draw instead of the maximum: the same factor on both sides.
    let top = biased().fold(f32::NEG_INFINITY, |m, (_, e)| m.max(e));
    let z_top = plan.z(top);
    if own < floor {
        return Ok(false);
    }
    let (mut rank, mut before, mut known) = (0usize, 0f64, 0f64);
    let (mut above, mut top_mass) = (0usize, 0f64);
    for (t, e) in biased() {
        let mass = exp(plan.z(e) - z_top);
        known += mass;
        if e >= floor {
            above += 1;
            top_mass += mass;
        }
        if e > own || (e == own && t < free) {
            rank += 1;
            before += mass;
        }
    }
    let kept = if params.top_k == 0 {
        known
    } else if above <= plan.top_k {
        top_mass
    } else {
        before + exp(z_own - z_top)
    };
    Ok(rank < plan.top_k
        && (plan.top_p >= 1.0 || before * (1.0 + MARGIN) < plan.top_p * kept * (1.0 - MARGIN)))
}

/// The result of [`sample_two_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepChoice {
    /// The drawn token.
    pub choice: Choice,
    /// Tokens that got a second bound.
    pub second: usize,
    /// Exact logits, seeds included.
    pub exact: usize,
    /// The whole row had to be computed.
    pub full: bool,
}

/// Tokens the steps have seen.
struct Known {
    second: Vec<f32>,
    seen: usize,
    is_exact: Vec<bool>,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

/// Draws from upper bounds in two steps.
///
/// `first` are upper bounds of all raw logits. `second` and `exact` receive token ids and push
/// one better upper bound or one raw logit per token. `block` tokens share one seed for the
/// floors (two when drawing).
///
/// # Errors
///
/// Invalid parameters or bounds, or a callback that returns the wrong number of values.
pub fn sample_two_step(
    first: &[f32],
    block: usize,
    mut second: impl FnMut(&[u32], &mut Vec<f32>),
    mut exact: impl FnMut(&[u32], &mut Vec<f32>),
    params: &SamplerParams,
    seed: u64,
    position: u64,
) -> Result<StepChoice> {
    check_vocab(first.len())?;
    if block == 0 {
        return Err(Error::InvalidVocabulary(0));
    }
    let vocab = first.len();
    let filtered = params.temperature != 0.0 && (params.top_k != 0 || params.top_p < 1.0);
    let free = SamplerParams {
        top_k: 0,
        top_p: 1.0,
        ..params.clone()
    };
    params.validate()?;
    let plan = Plan::new(&free, seed, position)?;
    let up = Bounds::PerToken(first);
    let up = up.effective(&free)?;
    let mut known = Known {
        second: vec![f32::INFINITY; vocab],
        seen: 0,
        is_exact: vec![false; vocab],
        tokens: Vec::new(),
        logits: Vec::new(),
    };
    let mut evaluate = |known: &mut Known, mut list: Vec<u32>| -> Result<()> {
        list.retain(|t| !std::mem::replace(&mut known.is_exact[*t as usize], true));
        let mut out = Vec::with_capacity(list.len());
        exact(&list, &mut out);
        same_length(list.len(), out.len())?;
        known.tokens.extend(&list);
        known.logits.extend(&out);
        Ok(())
    };
    let mut refine = |known: &mut Known, mut list: Vec<u32>| -> Result<()> {
        list.retain(|t| known.second[*t as usize] == f32::INFINITY && !known.is_exact[*t as usize]);
        let mut out = Vec::with_capacity(list.len());
        second(&list, &mut out);
        same_length(list.len(), out.len())?;
        known.seen += list.len();
        for (t, u) in list.iter().zip(out) {
            let u = u + free.bias_of(*t);
            // A bound that is not a number says nothing.
            known.second[*t as usize] = if u.is_nan() { f32::MAX } else { u };
        }
        Ok(())
    };

    evaluate(&mut known, seeds(&up, block, &plan))?;
    let exact_top = |known: &Known| {
        known
            .tokens
            .iter()
            .zip(&known.logits)
            .map(|(t, l)| l + free.bias_of(*t))
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let mut top = exact_top(&known);
    let mut floors = Floors::NONE;
    let choice = loop {
        // The score floor holds only if the seed passes the true threshold of `min_p`; that is
        // known after the exact step and checked below.
        let items = known
            .tokens
            .iter()
            .zip(&known.logits)
            .map(|(t, l)| (*t, l + free.bias_of(*t)));
        floors = Floors {
            score: floors.score,
            ..floors_from(items.clone(), top, &plan, vocab)
        };
        if floors.score == f64::NEG_INFINITY {
            floors.score = floors_from(items, top, &plan, vocab).score;
        }
        let list = |hi: &[f32]| match preselect_eff(hi, &floors, &plan) {
            Preselection::Candidates(c) => c,
            Preselection::FullHead(_) => Vec::new(),
        };
        let one = list(&up);
        refine(&mut known, one.clone())?;
        let mut left = vec![f32::NEG_INFINITY; vocab];
        for t in &one {
            left[*t as usize] = up[*t as usize].min(known.second[*t as usize]);
        }
        let two = list(&left);
        evaluate(&mut known, two)?;
        let choice = sample_sparse(&known.tokens, &known.logits, &free, seed, position)?;
        // `choice` is a kept token under the true maximum, so its score is a floor.
        if plan.greedy || choice.score >= floors.score {
            break choice;
        }
        top = exact_top(&known);
        floors.score = choice.score;
    };
    let mut full = false;
    let mut result = choice;
    if filtered {
        let own = known
            .tokens
            .iter()
            .position(|t| *t == choice.token)
            .map_or(f32::NEG_INFINITY, |i| {
                known.logits[i] + free.bias_of(choice.token)
            });
        let one = at_least(&up, own);
        refine(&mut known, one.clone())?;
        let two = one
            .into_iter()
            .filter(|t| known.second[*t as usize] >= own)
            .collect();
        evaluate(&mut known, two)?;
        if !free_draw_stands(&known.tokens, &known.logits, choice.token, own, params)? {
            full = true;
            let mut row = Vec::with_capacity(vocab);
            exact(&(0..vocab as u32).collect::<Vec<_>>(), &mut row);
            same_length(vocab, row.len())?;
            result = sample(&row, params, seed, position)?;
        }
    }
    Ok(StepChoice {
        choice: result,
        second: known.seen,
        exact: if full { vocab } else { known.tokens.len() },
        full,
    })
}

/// Per block the token with the largest bound and, when drawing, the one with the largest noisy
/// bound.
fn seeds(up: &[f32], block: usize, plan: &Plan) -> Vec<u32> {
    let table = upper_table();
    let mut seeds = Vec::new();
    for (b, part) in up.chunks(block).enumerate() {
        let (mut top, mut at) = (f32::NEG_INFINITY, None);
        let mut best = Best::NONE;
        for (i, u) in part.iter().enumerate() {
            let t = (b * block + i) as u32;
            if *u > top {
                (top, at) = (*u, Some(t));
            }
            let z = plan.z(*u);
            if !plan.greedy && z > f64::NEG_INFINITY && z < f64::INFINITY {
                best.offer(plan.key, table, z, t);
            }
        }
        seeds.extend(at);
        if best.token != u32::MAX && Some(best.token) != at {
            seeds.push(best.token);
        }
    }
    seeds
}

fn same_length(expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::LengthMismatch { expected, actual })
    }
}
