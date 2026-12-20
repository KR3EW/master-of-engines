//! The drawn distribution equals the target distribution: chi-square tests over many seeds and
//! positions for small vocabularies, with and without filters.
//!
//! The expected distribution is computed here, independently of the crate, from the documented
//! filter order and with the standard library's `exp`.

mod common;

use common::{Rng, chi_square, chi_z};
use moe_sample::{SamplerParams, sample};

/// Target distribution by the documented definition, written out naively.
fn target(logits: &[f32], params: &SamplerParams) -> Vec<f64> {
    let mut items: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, f64::from(l + params.bias_of(i as u32))))
        .filter(|&(_, e)| e > f64::NEG_INFINITY)
        .collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut probs = vec![0.0; logits.len()];
    if params.temperature == 0.0 {
        probs[items[0].0] = 1.0;
        return probs;
    }
    if params.top_k != 0 {
        items.truncate(params.top_k as usize);
    }
    let t = f64::from(params.temperature);
    let z_max = items[0].1 / t;
    let weight = |e: f64| (e / t - z_max).exp();
    let total: f64 = items.iter().map(|&(_, e)| weight(e)).sum();
    if params.top_p < 1.0 {
        let mut partial = 0.0;
        let mut keep = items.len();
        for (n, &(_, e)) in items.iter().enumerate() {
            partial += weight(e);
            if partial >= f64::from(params.top_p) * total {
                keep = n + 1;
                break;
            }
        }
        items.truncate(keep);
    }
    if params.min_p > 0.0 {
        items.retain(|&(_, e)| weight(e) >= f64::from(params.min_p));
    }
    let kept: f64 = items.iter().map(|&(_, e)| weight(e)).sum();
    for &(i, e) in &items {
        probs[i] = weight(e) / kept;
    }
    probs
}

/// Draws `seeds * positions` tokens and returns chi-square, degrees of freedom and z.
fn check(name: &str, logits: &[f32], params: &SamplerParams, seeds: u64, positions: u64) -> f64 {
    let probs = target(logits, params);
    let mut counts = vec![0u64; logits.len()];
    for seed in 0..seeds {
        for position in 0..positions {
            let c = sample(logits, params, seed * 7919 + 13, position).unwrap();
            counts[c.token as usize] += 1;
        }
    }
    let n = (seeds * positions) as f64;
    let expected: Vec<f64> = probs.iter().map(|p| p * n).collect();
    for (i, (&o, &e)) in counts.iter().zip(&expected).enumerate() {
        assert!(
            e > 0.0 || o == 0,
            "{name}: token {i} has probability 0 but was drawn {o} times"
        );
    }
    let df = probs.iter().filter(|&&p| p > 0.0).count() as f64 - 1.0;
    if df == 0.0 {
        println!("{name}: point mass, all {n} draws on one token");
        return 0.0;
    }
    let chi2 = chi_square(&counts, &expected);
    let z = chi_z(chi2, df);
    println!(
        "{name}: n = {n}, kept = {}, chi2 = {chi2:.2}, df = {df}, z = {z:.2}",
        df + 1.0
    );
    assert!(z < 4.0, "{name}: chi2 = {chi2}, df = {df}, z = {z}");
    z
}

const LOGITS: [f32; 10] = [2.0, 1.5, 1.5, 0.3, 0.0, -0.7, -1.5, -2.5, -4.0, -7.0];

fn params(temperature: f32, top_k: u32, top_p: f32, min_p: f32) -> SamplerParams {
    SamplerParams {
        temperature,
        top_k,
        top_p,
        min_p,
        logit_bias: Vec::new(),
    }
}

#[test]
fn plain_temperature() {
    check("T=1.0", &LOGITS, &params(1.0, 0, 1.0, 0.0), 400, 1000);
    check("T=0.6", &LOGITS, &params(0.6, 0, 1.0, 0.0), 400, 1000);
    check("T=1.8", &LOGITS, &params(1.8, 0, 1.0, 0.0), 400, 1000);
}

#[test]
fn uniform_logits_give_uniform_tokens() {
    check(
        "uniform over 64",
        &[0.25; 64],
        &params(1.0, 0, 1.0, 0.0),
        400,
        1000,
    );
}

#[test]
fn random_logits_larger_vocabulary() {
    let mut rng = Rng(5);
    let logits: Vec<f32> = (0..200).map(|_| (rng.normal() * 1.5) as f32).collect();
    check(
        "random 200, T=1",
        &logits,
        &params(1.0, 0, 1.0, 0.0),
        500,
        1000,
    );
    check(
        "random 200, default",
        &logits,
        &SamplerParams::default(),
        500,
        1000,
    );
}

#[test]
fn vendor_default_min_p() {
    // ln(0.005) = -5.3: tokens 8 and 9 (6.0 and 9.0 below the maximum) are filtered.
    let z = check(
        "default (min_p 0.005)",
        &LOGITS,
        &SamplerParams::default(),
        400,
        1000,
    );
    assert!(z != 0.0);
    assert_eq!(target(&LOGITS, &SamplerParams::default())[8], 0.0);
    check("min_p 0.2", &LOGITS, &params(1.0, 0, 1.0, 0.2), 400, 1000);
}

#[test]
fn top_k() {
    check("top_k 3", &LOGITS, &params(1.0, 3, 1.0, 0.0), 400, 1000);
    // The cut falls between the two equal logits 1.5: the lower id stays.
    check("top_k 2", &LOGITS, &params(1.0, 2, 1.0, 0.0), 400, 1000);
    assert_eq!(target(&LOGITS, &params(1.0, 2, 1.0, 0.0))[2], 0.0);
    check("top_k 1", &LOGITS, &params(1.0, 1, 1.0, 0.0), 20, 1000);
}

#[test]
fn top_p() {
    check("top_p 0.8", &LOGITS, &params(1.0, 0, 0.8, 0.0), 400, 1000);
    check(
        "top_p 0.5, T=1.5",
        &LOGITS,
        &params(1.5, 0, 0.5, 0.0),
        400,
        1000,
    );
}

#[test]
fn combined_filters() {
    check(
        "top_k 6 + top_p 0.9",
        &LOGITS,
        &params(1.0, 6, 0.9, 0.0),
        400,
        1000,
    );
    check(
        "top_k 20 + top_p 0.95",
        &LOGITS,
        &params(0.8, 20, 0.95, 0.0),
        400,
        1000,
    );
    check(
        "all: top_k 7, top_p 0.97, min_p 0.05",
        &LOGITS,
        &params(1.2, 7, 0.97, 0.05),
        400,
        1000,
    );
}

#[test]
fn bias_and_bans() {
    let p = params(1.0, 0, 1.0, 0.0).with_logit_bias([(0, f32::NEG_INFINITY), (9, 6.0), (4, -1.0)]);
    check("bias + ban", &LOGITS, &p, 400, 1000);
    assert_eq!(target(&LOGITS, &p)[0], 0.0);
    let p = SamplerParams::default().with_logit_bias([(1, f32::NEG_INFINITY), (7, 3.0)]);
    check("bias + ban + min_p", &LOGITS, &p, 400, 1000);
}

#[test]
fn greedy_is_deterministic() {
    check("greedy", &LOGITS, &SamplerParams::greedy(), 20, 1000);
}

#[test]
fn consecutive_positions_are_independent() {
    // Joint distribution of the tokens at positions p and p + 1 for the same seed.
    let logits = [1.0f32, 0.5, 0.0, -0.5];
    let p = params(1.0, 0, 1.0, 0.0);
    let probs = target(&logits, &p);
    let mut cells = [0u64; 16];
    let n = 400_000u64;
    for i in 0..n {
        let (seed, position) = (i / 1000, 2 * (i % 1000));
        let a = sample(&logits, &p, seed, position).unwrap().token as usize;
        let b = sample(&logits, &p, seed, position + 1).unwrap().token as usize;
        cells[a * 4 + b] += 1;
    }
    let expected: Vec<f64> = (0..16)
        .map(|c| probs[c / 4] * probs[c % 4] * n as f64)
        .collect();
    let chi2 = chi_square(&cells, &expected);
    let z = chi_z(chi2, 15.0);
    println!("pairs of consecutive positions: chi2 = {chi2:.2}, df = 15, z = {z:.2}");
    assert!(z < 4.0);

    // Same for neighbouring seeds at one position.
    let mut cells = [0u64; 16];
    for i in 0..n {
        let (seed, position) = (2 * (i / 1000), i % 1000);
        let a = sample(&logits, &p, seed, position).unwrap().token as usize;
        let b = sample(&logits, &p, seed + 1, position).unwrap().token as usize;
        cells[a * 4 + b] += 1;
    }
    let chi2 = chi_square(&cells, &expected);
    let z = chi_z(chi2, 15.0);
    println!("pairs of consecutive seeds: chi2 = {chi2:.2}, df = 15, z = {z:.2}");
    assert!(z < 4.0);
}

#[test]
fn draft_and_target_agree_as_often_as_theory_says() {
    // A draft distribution q and the target p see the same noise; the draft token is accepted
    // exactly when both pick the same token. For the Gumbel coupling the agreement probability
    // lies between (1 - TV) / (1 + TV) and the optimum 1 - TV, TV being the total variation
    // distance of p and q.
    let mut rng = Rng(77);
    let p_logits: Vec<f32> = (0..50).map(|_| (rng.normal() * 2.0) as f32).collect();
    let plain = params(1.0, 0, 1.0, 0.0);
    let p = target(&p_logits, &plain);
    for spread in [0.1, 0.5, 1.0, 2.0] {
        let q_logits: Vec<f32> = p_logits
            .iter()
            .map(|&l| l + (rng.normal() * spread) as f32)
            .collect();
        let q = target(&q_logits, &plain);
        let tv: f64 = p.iter().zip(&q).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0;
        let n = 200_000u64;
        let mut agree = 0u64;
        for i in 0..n {
            let (seed, position) = (1000 + i / 500, i % 500);
            let a = sample(&p_logits, &plain, seed, position).unwrap().token;
            let b = sample(&q_logits, &plain, seed, position).unwrap().token;
            agree += u64::from(a == b);
        }
        let rate = agree as f64 / n as f64;
        let (low, high) = ((1.0 - tv) / (1.0 + tv), 1.0 - tv);
        println!(
            "coupling, logit noise {spread}: TV = {tv:.3}, agreement = {rate:.4}, bounds \
             [{low:.4}, {high:.4}]"
        );
        assert!(rate > low - 0.01 && rate < high + 0.01);
    }
}
