//! Property tests: the dense sampler equals the reference definition, and sampling through
//! bound-based preselection equals the full computation, for random logits, parameters and
//! valid bounds.

mod common;

use common::Rng;
use moe_sample::bound::{
    Bounds, Floors, FullHeadReason, Preselection, full_head_reason, preselect, resolve,
    sample_with_bounds,
};
use moe_sample::{
    LogprobSpace, SamplerParams, logprobs, sample, sample_sparse, sample_with_logprobs,
};

fn random_logits(rng: &mut Rng, vocab: usize) -> Vec<f32> {
    let style = rng.below(4);
    let scale = rng.pick(&[0.5, 2.0, 6.0]);
    (0..vocab)
        .map(|_| {
            let x = rng.normal() * scale;
            match style {
                // Coarse grid: many exact ties.
                0 => (x * 2.0).round() as f32 / 2.0,
                // A few special values.
                1 if rng.below(40) == 0 => rng.pick(&[f32::NAN, f32::NEG_INFINITY, 0.0, -0.0]),
                _ => x as f32,
            }
        })
        .collect()
}

fn random_params(rng: &mut Rng, vocab: usize) -> SamplerParams {
    let mut p = SamplerParams {
        temperature: rng.pick(&[0.0, 0.25, 0.7, 1.0, 1.0, 1.0, 1.9]),
        top_k: rng.pick(&[0, 0, 0, 1, 2, 5, 20, 40, 300, 100_000]),
        top_p: rng.pick(&[1.0, 1.0, 1.0, 0.95, 0.5, 0.999, 0.01]),
        min_p: rng.pick(&[0.0, 0.0, 0.005, 0.005, 0.1, 0.7, 1.0]),
        logit_bias: Vec::new(),
    };
    if rng.below(3) == 0 {
        let n = rng.below(6);
        let bias: Vec<(u32, f32)> = (0..n)
            .map(|_| {
                (
                    rng.below(vocab) as u32,
                    rng.pick(&[f32::NEG_INFINITY, -3.0, 2.5, 8.0, 0.0]),
                )
            })
            .collect();
        p = p.with_logit_bias(bias);
    }
    p
}

fn random_vocab(rng: &mut Rng) -> usize {
    match rng.below(10) {
        0 => 1 + rng.below(4),
        1 => 3000 + rng.below(4000),
        _ => 5 + rng.below(600),
    }
}

#[test]
fn dense_equals_reference() {
    let mut rng = Rng(2026);
    let mut compared = 0;
    for case in 0..6000u64 {
        let vocab = random_vocab(&mut rng);
        let logits = random_logits(&mut rng, vocab);
        let params = random_params(&mut rng, vocab);
        let ids: Vec<u32> = (0..vocab as u32).collect();
        let (seed, position) = (rng.next_u64(), rng.next_u64() >> 30);
        let dense = sample(&logits, &params, seed, position);
        let reference = sample_sparse(&ids, &logits, &params, seed, position);
        assert_eq!(dense, reference, "case {case}: {params:?}");
        if let Ok(choice) = dense {
            compared += 1;
            assert_eq!(choice.score.to_bits(), reference.unwrap().score.to_bits());
        }
    }
    println!("dense == reference in 6000 cases ({compared} with a token, the rest equal errors)");
    assert!(compared > 5000);
}

#[test]
fn result_does_not_depend_on_token_order() {
    let mut rng = Rng(7);
    for _ in 0..500 {
        let vocab = 2 + rng.below(100);
        let logits = random_logits(&mut rng, vocab);
        let params = random_params(&mut rng, vocab);
        let mut ids: Vec<u32> = (0..vocab as u32).collect();
        for i in (1..vocab).rev() {
            ids.swap(i, rng.below(i + 1));
        }
        let shuffled: Vec<f32> = ids.iter().map(|&t| logits[t as usize]).collect();
        assert_eq!(
            sample_sparse(&ids, &shuffled, &params, 3, 4),
            sample(&logits, &params, 3, 4)
        );
    }
}

/// Random valid bounds around the logits: `lower <= logit <= upper`.
struct TestBounds {
    upper: Vec<f32>,
    lower: Vec<f32>,
    group_size: usize,
    vocab: usize,
}

impl TestBounds {
    fn new(rng: &mut Rng, logits: &[f32]) -> Self {
        let width = rng.pick(&[0.0, 0.05, 0.5, 2.0, 6.0]);
        let group_size = rng.pick(&[0, 0, 4, 32]);
        let nan_bounds = rng.below(8) == 0;
        let mut upper: Vec<f32> = Vec::new();
        let mut lower: Vec<f32> = Vec::new();
        for &l in logits {
            // NaN logits count as banned; any bound is valid for them.
            let l = if l.is_nan() { f32::NEG_INFINITY } else { l };
            let (mut u, mut d) = (
                l + (rng.unit() * width) as f32,
                l - (rng.unit() * width) as f32,
            );
            if nan_bounds && rng.below(30) == 0 {
                u = f32::NAN;
            }
            if nan_bounds && rng.below(30) == 0 {
                d = f32::NAN;
            }
            upper.push(u);
            lower.push(d);
        }
        if group_size > 0 {
            let fold = |values: &[f32], up: bool| -> Vec<f32> {
                values
                    .chunks(group_size)
                    .map(|c| {
                        if c.iter().any(|v| v.is_nan()) {
                            f32::NAN
                        } else if up {
                            c.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        } else {
                            c.iter().copied().fold(f32::INFINITY, f32::min)
                        }
                    })
                    .collect()
            };
            upper = fold(&upper, true);
            lower = fold(&lower, false);
        }
        Self {
            upper,
            lower,
            group_size,
            vocab: logits.len(),
        }
    }

    fn view<'a>(&self, values: &'a [f32]) -> Bounds<'a> {
        if self.group_size == 0 {
            Bounds::PerToken(values)
        } else {
            Bounds::Grouped {
                vocab: self.vocab,
                group_size: self.group_size,
                values,
            }
        }
    }
}

#[test]
fn preselection_equals_full_computation() {
    let mut rng = Rng(424_242);
    let (mut one_shot, mut full_heads, mut errors) = (0u64, 0u64, 0u64);
    let (mut kept, mut total) = (0u64, 0u64);
    let (mut driver_evaluated, mut driver_total) = (0u64, 0u64);
    for case in 0..8000u64 {
        let vocab = random_vocab(&mut rng);
        let logits = random_logits(&mut rng, vocab);
        let params = random_params(&mut rng, vocab);
        let (seed, position) = (rng.next_u64(), rng.next_u64() >> 30);
        let bounds = TestBounds::new(&mut rng, &logits);
        let (upper, lower) = (bounds.view(&bounds.upper), bounds.view(&bounds.lower));
        let full = sample(&logits, &params, seed, position);
        let context = || format!("case {case}: vocab {vocab}, {params:?}");

        // One shot: floors from lower bounds, candidates, exact evaluation, resolve.
        let floors = Floors::from_lower(&lower, &upper, &params, seed, position).unwrap();
        match preselect(&upper, &floors, &params, seed, position).unwrap() {
            Preselection::Candidates(mut tokens) => {
                assert_eq!(full_head_reason(&params, vocab), None, "{}", context());
                let exact: Vec<f32> = tokens.iter().map(|&t| logits[t as usize]).collect();
                assert_eq!(
                    resolve(&tokens, &exact, &params, seed, position),
                    full,
                    "{}",
                    context()
                );
                one_shot += 1;
                kept += tokens.len() as u64;
                total += vocab as u64;
                // Any superset gives the same answer.
                for _ in 0..rng.below(20) {
                    let extra = rng.below(vocab) as u32;
                    if !tokens.contains(&extra) {
                        tokens.push(extra);
                    }
                }
                let exact: Vec<f32> = tokens.iter().map(|&t| logits[t as usize]).collect();
                assert_eq!(
                    resolve(&tokens, &exact, &params, seed, position),
                    full,
                    "superset, {}",
                    context()
                );
            }
            Preselection::FullHead(reason) => {
                assert_eq!(reason, FullHeadReason::TopPWithoutTopK);
                assert_eq!(full_head_reason(&params, vocab), Some(reason));
                full_heads += 1;
            }
        }

        // Driver, with and without lower bounds.
        for with_lower in [true, false] {
            let got = sample_with_bounds(
                &upper,
                with_lower.then_some(&lower),
                |tokens, out| out.extend(tokens.iter().map(|&t| logits[t as usize])),
                &params,
                seed,
                position,
            );
            match (&got, &full) {
                (Ok(got), Ok(full)) => {
                    assert_eq!(got.choice, *full, "driver({with_lower}), {}", context());
                    assert_eq!(got.full_head, full_head_reason(&params, vocab));
                    if got.full_head.is_none() {
                        driver_evaluated += got.evaluated as u64;
                        driver_total += vocab as u64;
                    }
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a, b, "driver({with_lower}), {}", context());
                    errors += 1;
                }
                _ => panic!(
                    "driver({with_lower}) {got:?} != full {full:?}, {}",
                    context()
                ),
            }
        }
    }
    println!(
        "preselection == full computation in 8000 cases: {one_shot} one-shot candidate sets \
         (kept {:.1} % of the tokens), {full_heads} full-head answers, driver evaluated {:.1} % \
         of the tokens, {errors} equal errors",
        100.0 * kept as f64 / total as f64,
        100.0 * driver_evaluated as f64 / driver_total as f64
    );
    assert!(one_shot > 5000 && full_heads > 500);
}

#[test]
fn exact_bounds_leave_only_what_is_needed() {
    // With bounds equal to the logits, greedy keeps exactly the tokens tied for the maximum.
    let logits = [0.5f32, 3.0, -1.0, 3.0, 2.9];
    let b = Bounds::PerToken(&logits);
    let p = SamplerParams::greedy();
    let floors = Floors::from_lower(&b, &b, &p, 0, 0).unwrap();
    assert_eq!(
        preselect(&b, &floors, &p, 0, 0).unwrap(),
        Preselection::Candidates(vec![1, 3])
    );
    // Temperature sampling with exact bounds keeps exactly the winner.
    let p = SamplerParams::temperature(1.0);
    for position in 0..200 {
        let floors = Floors::from_lower(&b, &b, &p, 9, position).unwrap();
        let winner = sample(&logits, &p, 9, position).unwrap().token;
        assert_eq!(
            preselect(&b, &floors, &p, 9, position).unwrap(),
            Preselection::Candidates(vec![winner])
        );
    }
    // top_k keeps exactly the top k.
    let p = SamplerParams {
        top_k: 3,
        ..SamplerParams::temperature(1.0)
    };
    let floors = Floors::from_lower(&b, &b, &p, 0, 0).unwrap();
    assert_eq!(
        preselect(&b, &floors, &p, 0, 0).unwrap(),
        Preselection::Candidates(vec![1, 3, 4])
    );
}

#[test]
fn invalid_bounds_are_rejected() {
    let p = SamplerParams::default();
    let short = Bounds::Grouped {
        vocab: 10,
        group_size: 4,
        values: &[0.0, 0.0],
    };
    assert!(preselect(&short, &Floors::NONE, &p, 0, 0).is_err());
    assert!(preselect(&Bounds::PerToken(&[]), &Floors::NONE, &p, 0, 0).is_err());
    // An evaluator that returns the wrong number of values must not pass silently.
    let upper = [1.0f32, 2.0];
    let wrong = sample_with_bounds(
        &Bounds::PerToken(&upper),
        None,
        |_, _| {},
        &SamplerParams::temperature(1.0),
        0,
        0,
    );
    assert!(matches!(
        wrong,
        Err(moe_sample::Error::LengthMismatch { actual: 0, .. })
    ));
    // Lower and upper bounds of different size.
    let lower = [0.0f32; 3];
    assert!(
        Floors::from_lower(
            &Bounds::PerToken(&lower),
            &Bounds::PerToken(&upper),
            &p,
            0,
            0
        )
        .is_err()
    );
}

#[test]
fn large_vocabulary_savings() {
    // A row of realistic size: bounds 0.5 wide, vendor default parameters.
    let vocab = 262_144;
    let mut rng = Rng(11);
    let logits: Vec<f32> = (0..vocab).map(|_| (rng.normal() * 2.5) as f32).collect();
    let upper: Vec<f32> = logits
        .iter()
        .map(|&l| l + (rng.unit() * 0.5) as f32)
        .collect();
    let lower: Vec<f32> = logits
        .iter()
        .map(|&l| l - (rng.unit() * 0.5) as f32)
        .collect();
    let (upper, lower) = (Bounds::PerToken(&upper), Bounds::PerToken(&lower));
    for (name, params) in [
        ("greedy", SamplerParams::greedy()),
        ("temperature 1.0", SamplerParams::temperature(1.0)),
        ("default (min_p 0.005)", SamplerParams::default()),
        (
            "top_k 20 + top_p 0.95",
            SamplerParams {
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
                ..SamplerParams::default()
            },
        ),
    ] {
        let mut evaluated = 0;
        for position in 0..8 {
            let full = sample(&logits, &params, 1, position).unwrap();
            let got = sample_with_bounds(
                &upper,
                Some(&lower),
                |tokens, out| out.extend(tokens.iter().map(|&t| logits[t as usize])),
                &params,
                1,
                position,
            )
            .unwrap();
            assert_eq!(got.choice, full);
            evaluated += got.evaluated;
        }
        println!(
            "vocabulary 262,144, bounds +-0.5, {name}: {:.1} exact rows per position on average",
            evaluated as f64 / 8.0
        );
        assert!(evaluated / 8 < vocab / 20);
    }
}

#[test]
fn logprobs_are_a_distribution_and_match_the_draw() {
    let mut rng = Rng(99);
    let mut worst: f64 = 0.0;
    let mut checked = 0;
    for case in 0..600u64 {
        let vocab = 2 + rng.below(300);
        let logits = random_logits(&mut rng, vocab);
        let params = random_params(&mut rng, vocab);
        let (seed, position) = (rng.next_u64(), rng.next_u64() >> 30);
        let Ok(plain) = sample(&logits, &params, seed, position) else {
            continue;
        };
        for space in [LogprobSpace::Model, LogprobSpace::Sampling] {
            let (choice, lp) =
                sample_with_logprobs(&logits, &params, seed, position, 7, space).unwrap();
            assert_eq!(choice, plain, "case {case}: {params:?}");
            // The drawn token has positive probability, in either space.
            assert!(
                lp.chosen.logprob.is_finite() && lp.chosen.logprob <= 1e-12,
                "case {case}: {space:?} {lp:?} {params:?}"
            );
            // Probabilities sum to one.
            let all: Vec<f64> = (0..vocab as u32)
                .map(|t| {
                    logprobs(&logits, &params, t, 0, space)
                        .unwrap()
                        .chosen
                        .logprob
                })
                .collect();
            let total: f64 = all.iter().map(|l| l.exp()).sum();
            worst = worst.max((total - 1.0).abs());
            assert!(
                (total - 1.0).abs() < 1e-11,
                "case {case}: {space:?} sum {total}"
            );
            // The top list is the head of the ranking by log-probability, lowest id first.
            let mut order: Vec<u32> = (0..vocab as u32)
                .filter(|&t| all[t as usize] > f64::NEG_INFINITY)
                .collect();
            order.sort_by(|&a, &b| all[b as usize].total_cmp(&all[a as usize]).then(a.cmp(&b)));
            order.truncate(7);
            let top: Vec<u32> = lp.top.iter().map(|t| t.token).collect();
            if space == LogprobSpace::Sampling && params.temperature == 0.0 {
                assert_eq!(top, vec![plain.token]);
            } else {
                assert_eq!(top, order, "case {case}: {space:?} {params:?}");
            }
            for t in &lp.top {
                assert_eq!(t.logprob, all[t.token as usize]);
            }
            checked += 1;
        }
    }
    println!("logprobs: {checked} rows checked, worst |sum of probabilities - 1| = {worst:.2e}");
}
