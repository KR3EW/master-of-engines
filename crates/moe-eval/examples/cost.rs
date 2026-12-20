//! Measures what the comparison itself costs at a given vocabulary size, without any model:
//! the per-position metrics, the encoding of a reference row, and the bootstrap.
//!
//! ```sh
//! cargo run --release -p moe-eval --example cost -- 262144
//! ```

use std::time::Instant;

use moe_eval::metrics::{MetricConfig, PositionMetrics, Scratch, compare_rows};
use moe_eval::pack::{Encoding, f16_to_f32, f32_to_f16, pack_body_bytes};
use moe_eval::stats::{BootstrapConfig, SplitMix64, summarize};

fn main() {
    let vocab: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(262_144);
    let mut rng = SplitMix64::new(1);
    let mut row = |spread: f32| -> Vec<f32> {
        (0..vocab)
            .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * spread)
            .collect()
    };
    let reference = row(20.0);
    let candidate: Vec<f32> = reference.iter().zip(row(0.1)).map(|(a, b)| a + b).collect();

    let mut scratch = Scratch::default();
    let config = MetricConfig::default();
    let rounds = 50;
    let start = Instant::now();
    let mut metrics = Vec::new();
    for round in 0..rounds {
        let target = Some((round * 7919 % vocab) as u32);
        metrics.push(compare_rows(&reference, &candidate, target, &config, &mut scratch).unwrap());
    }
    let per_position = start.elapsed().as_secs_f64() / rounds as f64;
    println!("vocabulary                     {vocab}");
    println!(
        "metrics per position           {:.2} ms (one core)",
        per_position * 1e3
    );
    println!("  KL of the test rows          {:.6} nats", metrics[0].kl);

    let start = Instant::now();
    let mut sink = 0u32;
    for _ in 0..rounds {
        let lse = moe_eval::metrics::log_sum_exp(&reference);
        for &value in &reference {
            sink = sink.wrapping_add(u32::from(f32_to_f16((f64::from(value) - lse) as f32)));
        }
    }
    let per_row = start.elapsed().as_secs_f64() / rounds as f64;
    println!(
        "f16 encoding per row           {:.2} ms (checksum {sink})",
        per_row * 1e3
    );

    // Noise floor of the half-precision encoding: the row against its own stored form.
    let lse = moe_eval::metrics::log_sum_exp(&reference);
    let stored: Vec<f32> = reference
        .iter()
        .map(|&value| f16_to_f32(f32_to_f16((f64::from(value) - lse) as f32)))
        .collect();
    let floor = compare_rows(&reference, &stored, None, &config, &mut scratch).unwrap();
    println!(
        "f16-logprobs noise floor       {:.2e} nats on this row",
        floor.kl
    );

    // Bootstrap over a corpus of 48 texts and 60,000 positions.
    let texts: Vec<Vec<PositionMetrics>> = (0..48)
        .map(|t| {
            (0..1250)
                .map(|i| PositionMetrics {
                    kl: 0.001 * (1.0 + f64::from(t % 5)) * (1.0 + f64::from(i % 9)),
                    ..metrics[0]
                })
                .collect()
        })
        .collect();
    let start = Instant::now();
    let summary = summarize(&texts, &config, Some(&BootstrapConfig::default())).unwrap();
    println!(
        "summary with 1000 resamples    {:.2} s for {} positions in {} texts",
        start.elapsed().as_secs_f64(),
        summary.positions,
        summary.texts
    );
    println!(
        "memory per kept position       {} bytes",
        std::mem::size_of::<PositionMetrics>()
    );
    for (label, rows) in [
        ("1,000 rows", 1000u64),
        ("10,000 rows", 10_000),
        ("60,000 rows", 60_000),
    ] {
        let gib =
            |encoding| pack_body_bytes(vocab, rows, rows, encoding) as f64 / (1u64 << 30) as f64;
        println!(
            "pack with {label:<12}         {:.2} GiB as f32-logits, {:.2} GiB as f16-logprobs",
            gib(Encoding::F32Logits),
            gib(Encoding::F16Logprobs)
        );
    }
}
