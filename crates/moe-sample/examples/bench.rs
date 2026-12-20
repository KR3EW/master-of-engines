//! Timing of one sampling step over a vocabulary of 262,144 on one core.
//!
//! Run with `cargo run --release -p moe-sample --example bench`.

use std::hint::black_box;
use std::time::Instant;

use moe_sample::bound::{Bounds, Floors, Preselection, preselect};
use moe_sample::{LogprobSpace, NoiseKey, SamplerParams, sample, sample_with_logprobs};

const VOCAB: usize = 262_144;

/// Standard normal values from a fixed generator (independent of the crate's noise).
fn normals(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    let mut unit = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (unit().max(1e-300), unit());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        })
        .collect()
}

/// Median, minimum and maximum time of `f` in microseconds over `runs` calls.
fn time(runs: u64, mut f: impl FnMut(u64) -> u32) -> (f64, f64, f64) {
    let mut times: Vec<f64> = (0..runs)
        .map(|position| {
            let start = Instant::now();
            black_box(f(position));
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

fn main() {
    // "flat": a wide bell, the worst case for pruning by logit (no filter can skip much).
    // "peaked": the same bell 12 units below a handful of likely tokens, as a language model
    // produces it.
    let flat: Vec<f32> = normals(1, VOCAB).iter().map(|x| (x * 2.5) as f32).collect();
    let mut peaked: Vec<f32> = flat.iter().map(|x| x - 12.0).collect();
    for (i, slot) in peaked.iter_mut().step_by(VOCAB / 40).enumerate() {
        *slot = 6.0 - 0.4 * i as f32;
    }

    let with = |top_k, top_p, min_p| SamplerParams {
        temperature: 1.0,
        top_k,
        top_p,
        min_p,
        logit_bias: Vec::new(),
    };
    let cases: Vec<(&str, SamplerParams)> = vec![
        ("greedy", SamplerParams::greedy()),
        ("temperature 1.0, no filter", with(0, 1.0, 0.0)),
        ("vendor default (min_p 0.005)", with(0, 1.0, 0.005)),
        ("top_k 20 + top_p 0.95", with(20, 0.95, 0.0)),
        ("top_p 0.95 (full mass)", with(0, 0.95, 0.0)),
        (
            "default + 3 biases",
            with(0, 1.0, 0.005).with_logit_bias([(5, -2.0), (77, f32::NEG_INFINITY), (9000, 1.0)]),
        ),
    ];

    println!("vocabulary {VOCAB}, one core, median [min .. max] in microseconds over 300 steps");
    println!(
        "{:<34} {:>24} {:>24}",
        "parameters", "flat logits", "peaked logits"
    );
    for (name, params) in &cases {
        let mut cells = Vec::new();
        for logits in [&flat, &peaked] {
            let (median, min, max) = time(300, |position| {
                sample(logits, params, 42, position).unwrap().token
            });
            cells.push(format!("{median:7.1} [{min:6.1} .. {max:6.1}]"));
        }
        println!("{name:<34} {:>24} {:>24}", cells[0], cells[1]);
    }
    for (name, space) in [
        ("default + logprobs (model)", LogprobSpace::Model),
        ("default + logprobs (sampling)", LogprobSpace::Sampling),
    ] {
        let mut cells = Vec::new();
        for logits in [&flat, &peaked] {
            let (median, min, max) = time(100, |position| {
                sample_with_logprobs(logits, &cases[2].1, 42, position, 20, space)
                    .unwrap()
                    .0
                    .token
            });
            cells.push(format!("{median:7.1} [{min:6.1} .. {max:6.1}]"));
        }
        println!("{name:<34} {:>24} {:>24}", cells[0], cells[1]);
    }

    // Bound-based preselection on the peaked row: exact rows needed and time of the bound pass,
    // for first stages of different tightness (logit known to within +-width).
    println!("preselection on peaked logits: exact rows [time of the bound pass in microseconds]");
    let widths = [0.25f32, 0.5, 1.0, 2.0, 4.0];
    for (name, params) in [&cases[0], &cases[1], &cases[2], &cases[3]] {
        let mut line = format!("{name:<34}");
        for width in widths {
            let noise = normals(7, VOCAB);
            let upper: Vec<f32> = peaked
                .iter()
                .zip(&noise)
                .map(|(l, n)| l + width * (0.5 + 0.5 * n.abs().min(1.0) as f32))
                .collect();
            let lower: Vec<f32> = peaked
                .iter()
                .zip(&noise)
                .map(|(l, n)| l - width * (0.5 + 0.5 * (1.0 - n.abs().min(1.0)) as f32))
                .collect();
            let (upper, lower) = (Bounds::PerToken(&upper), Bounds::PerToken(&lower));
            let mut rows = 0;
            let (median, _, _) = time(50, |position| {
                let floors = Floors::from_lower(&lower, &upper, params, 42, position).unwrap();
                match preselect(&upper, &floors, params, 42, position).unwrap() {
                    Preselection::Candidates(tokens) => {
                        rows += tokens.len();
                        tokens.len() as u32
                    }
                    Preselection::FullHead(_) => {
                        rows += VOCAB;
                        0
                    }
                }
            });
            line += &format!("  +-{width}: {:8.1} [{median:6.1}]", rows as f64 / 50.0);
        }
        println!("{line}");
    }

    // Building blocks.
    let (hash, _, _) = time(300, |position| {
        let key = NoiseKey::new(42, position);
        (0..VOCAB as u32).fold(0u64, |acc, t| acc ^ key.bits(t)) as u32
    });
    let (gumbel, _, _) = time(30, |position| {
        let key = NoiseKey::new(42, position);
        (0..VOCAB as u32).map(|t| key.gumbel(t)).sum::<f64>() as u32
    });
    let (max, _, _) = time(300, |_| {
        black_box(&flat)
            .iter()
            .fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m }) as u32
    });
    println!(
        "building blocks per {VOCAB} tokens: noise bits {hash:.1} us, exact Gumbel values \
         {gumbel:.1} us, plain maximum {max:.1} us"
    );
}
