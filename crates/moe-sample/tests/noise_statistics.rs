//! Statistical tests of the keyed noise function.
//!
//! All inputs are fixed, so the tests are deterministic: a statistic that passes once passes
//! always. The limits are set at 4.5 standard deviations (two-sided probability about 7e-6 per
//! statistic for a perfect generator).

mod common;

use common::{chi_square, chi_z};
use moe_sample::noise::gumbel_from_bits;
use moe_sample::{NoiseKey, noise_bits};

const LIMIT: f64 = 4.5;
const N: usize = 1 << 20;

/// The three axes along which neighbours must be independent.
#[derive(Clone, Copy, Debug)]
enum Axis {
    Token,
    Position,
    Seed,
}

fn bits_along(axis: Axis, i: u64) -> u64 {
    match axis {
        Axis::Token => noise_bits(0x5EED, 77, i as u32),
        Axis::Position => noise_bits(0x5EED, i, 1234),
        Axis::Seed => noise_bits(i, 77, 1234),
    }
}

const AXES: [Axis; 3] = [Axis::Token, Axis::Position, Axis::Seed];

#[test]
fn bytes_are_uniform() {
    let mut worst: f64 = 0.0;
    for axis in AXES {
        let mut counts = [[0u64; 256]; 8];
        for i in 0..N as u64 {
            let b = bits_along(axis, i);
            for (byte, row) in counts.iter_mut().enumerate() {
                row[((b >> (8 * byte)) & 0xff) as usize] += 1;
            }
        }
        for row in &counts {
            let z = chi_z(chi_square(row, &[N as f64 / 256.0; 256]), 255.0);
            worst = worst.max(z.abs());
        }
    }
    println!("uniformity: worst |z| of 24 byte histograms (df 255, n = 2^20) = {worst:.2}");
    assert!(worst < LIMIT);
}

#[test]
fn every_bit_is_balanced() {
    let mut worst: f64 = 0.0;
    for axis in AXES {
        let mut ones = [0u64; 64];
        for i in 0..N as u64 {
            let b = bits_along(axis, i);
            for (bit, count) in ones.iter_mut().enumerate() {
                *count += (b >> bit) & 1;
            }
        }
        for &count in &ones {
            let z = (count as f64 - N as f64 / 2.0) / (N as f64 / 4.0).sqrt();
            worst = worst.max(z.abs());
        }
    }
    println!("bit balance: worst |z| of 192 bits (n = 2^20) = {worst:.2}");
    assert!(worst < LIMIT);
}

#[test]
fn neighbours_are_independent() {
    let mut worst_corr: f64 = 0.0;
    let mut worst_chi: f64 = 0.0;
    let mut worst_xor: f64 = 0.0;
    for axis in AXES {
        for lag in [1u64, 2, 64] {
            let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cells = [0u64; 256];
            let mut xor_bits = 0u64;
            for i in 0..N as u64 {
                let a = bits_along(axis, i);
                let b = bits_along(axis, i + lag);
                let x = (a >> 11) as f64 / (1u64 << 53) as f64;
                let y = (b >> 11) as f64 / (1u64 << 53) as f64;
                sx += x;
                sy += y;
                sxx += x * x;
                syy += y * y;
                sxy += x * y;
                cells[(((a >> 60) << 4) | (b >> 60)) as usize] += 1;
                xor_bits += u64::from((a ^ b).count_ones());
            }
            let n = N as f64;
            let cov = sxy / n - sx / n * sy / n;
            let corr = cov / ((sxx / n - (sx / n).powi(2)) * (syy / n - (sy / n).powi(2))).sqrt();
            worst_corr = worst_corr.max((corr * n.sqrt()).abs());
            worst_chi = worst_chi.max(chi_z(chi_square(&cells, &[n / 256.0; 256]), 255.0).abs());
            // The XOR of two independent words has Binomial(64, 1/2) ones.
            let z = (xor_bits as f64 - 32.0 * n) / (16.0 * n).sqrt();
            worst_xor = worst_xor.max(z.abs());
        }
    }
    println!(
        "independence (3 axes x lags 1, 2, 64; n = 2^20): worst |z| correlation = {worst_corr:.2}, \
         16x16 contingency = {worst_chi:.2}, xor popcount = {worst_xor:.2}"
    );
    assert!(worst_corr < LIMIT && worst_chi < LIMIT && worst_xor < LIMIT);
}

#[test]
fn single_bit_changes_avalanche() {
    // Flip each of the 160 input bits for many base inputs; every output bit must flip with
    // probability one half.
    const BASES: u64 = 4000;
    let mut worst_mean: f64 = 0.0;
    let mut worst_cell: f64 = 0.0;
    for in_bit in 0..160u32 {
        let mut flips = [0u32; 64];
        for base in 0..BASES {
            let seed = noise_bits(1, base, 0);
            let position = noise_bits(2, base, 1) >> 20;
            let token = (noise_bits(3, base, 2) >> 32) as u32;
            let (s2, p2, t2) = match in_bit {
                0..64 => (seed ^ (1 << in_bit), position, token),
                64..128 => (seed, position ^ (1 << (in_bit - 64)), token),
                _ => (seed, position, token ^ (1 << (in_bit - 128))),
            };
            let d = noise_bits(seed, position, token) ^ noise_bits(s2, p2, t2);
            for (bit, count) in flips.iter_mut().enumerate() {
                *count += ((d >> bit) & 1) as u32;
            }
        }
        let n = BASES as f64;
        let total: u32 = flips.iter().sum();
        // Mean number of flipped bits: 32, standard deviation 4 / sqrt(n).
        worst_mean = worst_mean.max(((f64::from(total) / n - 32.0) / (4.0 / n.sqrt())).abs());
        for &count in &flips {
            worst_cell = worst_cell.max(((f64::from(count) - n / 2.0) / (n / 4.0).sqrt()).abs());
        }
    }
    println!(
        "avalanche (160 input bits x 64 output bits, 4000 bases): worst |z| mean flips = \
         {worst_mean:.2}, worst |z| single cell = {worst_cell:.2}"
    );
    assert!(worst_mean < LIMIT);
    // 10,240 cells: allow the expected maximum of that many normal variates.
    assert!(worst_cell < 5.0);
}

fn gumbel_cdf(g: f64) -> f64 {
    (-(-g).exp()).exp()
}

/// Kolmogorov-Smirnov statistic `sqrt(n) * D` against the Gumbel distribution function.
fn ks_gumbel(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len() as f64;
    let mut d: f64 = 0.0;
    for (i, &g) in values.iter().enumerate() {
        let f = gumbel_cdf(g);
        d = d
            .max((f - i as f64 / n).abs())
            .max(((i + 1) as f64 / n - f).abs());
    }
    d * n.sqrt()
}

#[test]
fn gumbel_law_moments_and_ks() {
    for (name, seed, position) in [("a", 1u64, 0u64), ("b", 99, 1 << 40)] {
        let key = NoiseKey::new(seed, position);
        let mut values: Vec<f64> = (0..N as u32).map(|t| key.gumbel(t)).collect();
        let n = N as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / n;
        let euler = 0.577_215_664_901_532_9;
        let var_true = std::f64::consts::PI.powi(2) / 6.0;
        let z_mean = (mean - euler) / (var_true / n).sqrt();
        // Variance of the sample variance: sigma^4 (kurtosis - 1) / n, Gumbel kurtosis 5.4.
        let z_var = (var - var_true) / (var_true * (4.4 / n).sqrt());
        let ks = ks_gumbel(&mut values);
        println!(
            "gumbel law {name} (n = 2^20): mean = {mean:.5} (z = {z_mean:.2}), variance = \
             {var:.5} (z = {z_var:.2}), KS sqrt(n) D = {ks:.3}"
        );
        assert!(z_mean.abs() < LIMIT && z_var.abs() < LIMIT);
        // P(sqrt(n) D > 1.95) is about 0.001.
        assert!(ks < 1.95);
    }
}

#[test]
fn tails_have_the_right_mass() {
    // Counts of extreme values over 2^24 draws, compared with the binomial expectation.
    let n = 1u64 << 24;
    let hi = (-(-10.0f64).exp()).exp(); // P(g <= 10)
    let lo = (-(2.0f64).exp()).exp(); // P(g <= -2)
    let (mut above, mut below) = (0u64, 0u64);
    for position in 0..64u64 {
        let key = NoiseKey::new(4242, position);
        for token in 0..(n / 64) as u32 {
            let u = key.uniform(token);
            above += u64::from(u > hi);
            below += u64::from(u <= lo);
        }
    }
    let z = |count: u64, p: f64| (count as f64 - n as f64 * p) / (n as f64 * p * (1.0 - p)).sqrt();
    let (z_hi, z_lo) = (z(above, 1.0 - hi), z(below, lo));
    println!(
        "tails (n = 2^24): g > 10: {above} (expected {:.1}, z = {z_hi:.2}); g <= -2: {below} \
         (expected {:.1}, z = {z_lo:.2})",
        n as f64 * (1.0 - hi),
        n as f64 * lo
    );
    assert!(z_hi.abs() < LIMIT && z_lo.abs() < LIMIT);
}

#[test]
fn maximum_over_the_vocabulary_is_gumbel() {
    // The largest of n Gumbel variates is Gumbel shifted by ln(n). The Gumbel transform is
    // monotone, so the maximum can be taken on the raw bits.
    const VOCAB: u32 = 262_144;
    const STEPS: u64 = 256;
    let mut maxima: Vec<f64> = (0..STEPS)
        .map(|position| {
            let key = NoiseKey::new(31_337, position);
            let top = (0..VOCAB).map(|t| key.bits(t)).max().unwrap_or(0);
            gumbel_from_bits(top) - f64::from(VOCAB).ln()
        })
        .collect();
    let mean = maxima.iter().sum::<f64>() / STEPS as f64;
    let z_mean = (mean - 0.577_215_664_9) / (1.644_934 / STEPS as f64).sqrt();
    let ks = ks_gumbel(&mut maxima);
    println!(
        "extremes: maximum over 262,144 tokens at 256 positions, minus ln(262144): mean = \
         {mean:.3} (z = {z_mean:.2}), KS sqrt(n) D = {ks:.3}"
    );
    assert!(z_mean.abs() < LIMIT);
    assert!(ks < 1.95);
}
