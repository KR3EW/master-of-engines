//! Times the matrix products of the reference backend on artificial tensors in the shapes of a
//! real model, and checks on the way that every variant returns the same bits.
//!
//! ```text
//! cargo run --release -p moe-ref --example kernel_bench -- [--quick]
//! ```
//!
//! Output: one line per shape with the time of one product as a plain loop, with eight rows at
//! once on one thread, and on the thread pool; for the MXFP4 shapes also the time to decode
//! the matrix first. The numbers feed the estimate of seconds per token on the real model.

use std::process::ExitCode;
use std::time::Instant;

use moe_format::numeric::mxfp4;
use moe_ref::math::{Mat, Mxfp4Mat, Par};

/// Deterministic values in (-1, 1).
fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (raw >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Best of `runs` timings in seconds, and the last result.
fn time<T>(runs: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut result = None;
    for _ in 0..runs {
        let start = Instant::now();
        let value = f();
        best = best.min(start.elapsed().as_secs_f64());
        result = Some(value);
    }
    (best, result.expect("at least one run"))
}

fn main() -> ExitCode {
    let quick = std::env::args().any(|a| a == "--quick");
    let runs = if quick { 2 } else { 5 };
    println!(
        "threads: {}, best of {runs} runs, times in ms per product",
        rayon::current_num_threads()
    );
    println!(
        "{:<34} {:>12} {:>10} {:>10} {:>10} {:>12}",
        "shape (rows x cols)", "weights", "plain", "8 rows", "threads", "Gweights/s"
    );
    // Dense shapes of Mistral 5 Nano (rows reduced where the full matrix would be gigabytes;
    // the time per weight does not depend on the row count).
    let dense: &[(&str, usize, usize)] = &[
        ("GDP wq [3072, 3072]", 3072, 3072),
        ("GDP wk/wv [9216, 3072]", 9216, 3072),
        ("dense FFN w1 [12288, 3072]", 12288, 3072),
        ("dense FFN w2 [3072, 12288]", 3072, 12288),
        ("head, 1/16 [16384, 3072]", 16384, 3072),
        ("tiny head [262144, 32]", 262144, 32),
    ];
    for &(name, rows, cols) in dense {
        if quick && rows * cols > 40_000_000 {
            continue;
        }
        let mat = Mat::new(rows, cols, noise(rows * cols, rows as u64));
        let x = noise(cols, 3);
        let (plain, reference) = time(runs, || mat.mul(&x));
        let (lanes, a) = time(runs, || mat.mul_par(&x, Par::SERIAL));
        let (threads, b) = time(runs, || mat.mul_par(&x, Par::AUTO));
        if bits(&a) != bits(&reference) || bits(&b) != bits(&reference) {
            eprintln!("{name}: results differ");
            return ExitCode::FAILURE;
        }
        println!(
            "{name:<34} {:>12} {:>10.2} {:>10.2} {:>10.2} {:>12.2}",
            rows * cols,
            plain * 1e3,
            lanes * 1e3,
            threads * 1e3,
            (rows * cols) as f64 / threads / 1e9
        );
    }
    println!();
    println!(
        "{:<34} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "MXFP4 shape", "weights", "decode", "dense 8r", "packed 8r", "packed thr", "dense thr"
    );
    let packed: &[(&str, usize, usize)] = &[
        ("expert w1 [4096, 768]", 4096, 768),
        ("expert w2 [768, 4096]", 768, 4096),
        ("tiny expert w1 [64, 32]", 64, 32),
    ];
    for &(name, rows, cols) in packed {
        let values = noise(rows * cols, cols as u64);
        let (codes, scales) = match mxfp4::encode(&values) {
            Ok(encoded) => encoded,
            Err(error) => {
                eprintln!("{name}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let Some(mat) = Mxfp4Mat::new(rows, cols, &codes, &scales) else {
            eprintln!("{name}: bad shape");
            return ExitCode::FAILURE;
        };
        let x = noise(cols, 5);
        let reps = (2_000_000 / (rows * cols)).max(1);
        let (decode, dense) = time(runs, || {
            let mut last = mat.decode();
            for _ in 1..reps {
                last = mat.decode();
            }
            last
        });
        let reference = dense.mul(&x);
        let check = |par: Par, from_packed: bool| {
            let (seconds, out) = time(runs, || {
                let mut last = Vec::new();
                for _ in 0..reps {
                    last = if from_packed {
                        mat.mul_par(&x, par)
                    } else {
                        dense.mul_par(&x, par)
                    };
                }
                last
            });
            (bits(&out) == bits(&reference)).then_some(seconds / reps as f64)
        };
        let results = [
            check(Par::SERIAL, false),
            check(Par::SERIAL, true),
            check(Par::AUTO, true),
            check(Par::AUTO, false),
        ];
        let [
            Some(dense_lanes),
            Some(packed_lanes),
            Some(packed_threads),
            Some(dense_threads),
        ] = results
        else {
            eprintln!("{name}: results differ");
            return ExitCode::FAILURE;
        };
        println!(
            "{name:<34} {:>12} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
            rows * cols,
            decode / reps as f64 * 1e3,
            dense_lanes * 1e3,
            packed_lanes * 1e3,
            packed_threads * 1e3,
            dense_threads * 1e3
        );
    }
    ExitCode::SUCCESS
}
