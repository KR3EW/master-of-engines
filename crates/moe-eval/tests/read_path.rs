//! Read path with the toy backend: identical backends give exact zero, a disturbed copy gives
//! numbers of the size the disturbance predicts.

use moe_eval::corpus::{ByteTokenizer, TokenizedText, Tokenizer};
use moe_eval::metrics::{MetricConfig, Scratch, compare_rows};
use moe_eval::read::{PositionSelect, ReadConfig, compare_read};
use moe_eval::stats::SplitMix64;
use moe_eval::toy::{Perturbation, ToyBackend};

const VOCAB: usize = 512;

fn texts() -> Vec<TokenizedText> {
    let sources = [
        "The harbour office opens at six. Two vessels were sighted before noon, both from the north.",
        "Um kurz nach sechs lag der Hafen noch im Dunst, und niemand sprach ein Wort.",
        "fn main() { let total: u32 = (1..=10).sum(); println!(\"{total}\"); }",
        "{\"order\": {\"id\": \"o-88213\", \"items\": 3, \"total\": 57.40, \"currency\": \"EUR\"}}",
        "| Posten | Betrag |\n|---|---:|\n| Pacht | 10.980,00 |\n| Wasser | 3.045,00 |",
        "12 x 12 = 144, 13 x 13 = 169, 14 x 14 = 196, 15 x 15 = 225, 16 x 16 = 256.",
    ];
    sources
        .iter()
        .enumerate()
        .map(|(i, source)| TokenizedText {
            id: format!("t{i}"),
            tokens: ByteTokenizer.encode(&source.repeat(3)).unwrap(),
        })
        .collect()
}

fn reference() -> ToyBackend {
    ToyBackend::new(VOCAB, 24, 0xA11CE)
}

#[test]
fn identical_backends_give_exact_zero() {
    let mut a = reference();
    let mut b = reference();
    let report = compare_read(&mut a, &mut b, &texts(), &ReadConfig::default()).unwrap();
    let s = &report.summary;
    assert_eq!(s.kl_mean, 0.0);
    assert_eq!(s.kl_max, 0.0);
    assert_eq!(s.kl_p99, 0.0);
    assert_eq!(s.top1_agreement, 1.0);
    assert_eq!(s.topk_agreement, 1.0);
    assert_eq!(s.logit_err_max, 0.0);
    assert_eq!(s.ppl_ratio, Some(1.0));
    assert_eq!(s.nll_delta, Some(0.0));
    let ci = s.ci.as_ref().unwrap();
    assert_eq!((ci.kl_mean.lo, ci.kl_mean.hi), (0.0, 0.0));
    assert_eq!((ci.top1_agreement.lo, ci.top1_agreement.hi), (1.0, 1.0));

    let tokens: usize = texts().iter().map(|t| t.tokens.len()).sum();
    assert_eq!(report.tokens, tokens);
    assert_eq!(s.positions, tokens);
    assert_eq!(s.texts, 6);
    // The last position of every text has no target token.
    assert_eq!(s.ppl_positions, tokens - 6);
    assert_eq!(a.rows_computed, tokens as u64);
    assert!(s.ppl_reference.unwrap() > 1.0);
}

#[test]
fn a_constant_shift_changes_the_logits_but_not_the_distribution() {
    let mut a = reference();
    let mut b = reference().perturbed(Perturbation::Shift(8.0));
    let report = compare_read(&mut a, &mut b, &texts(), &ReadConfig::default()).unwrap();
    let s = &report.summary;
    // Adding 8 in f32 rounds the last bits of each logit, so "equal" means to about 1e-6.
    assert!(s.kl_max < 1e-10, "{}", s.kl_max);
    assert_eq!(s.top1_agreement_decided, Some(1.0));
    assert!((s.logit_err_max - 8.0).abs() < 1e-4);
    assert!((s.logit_err_mean - 8.0).abs() < 1e-4);
    assert!(
        s.logit_err_centered_max < 1e-4,
        "{}",
        s.logit_err_centered_max
    );
    assert!((s.ppl_ratio.unwrap() - 1.0).abs() < 1e-6);
}

/// `1 − Σ p_i²` of the reference, averaged over the scored positions: the factor between
/// `sigma² / 2` and the expected KL divergence under independent logit noise.
fn mean_one_minus_collision(texts: &[TokenizedText]) -> f64 {
    use moe_core::{Backend, PassOptions, Row, RowRequest};
    let mut backend = reference();
    let mut sum = 0.0;
    let mut n = 0usize;
    for text in texts {
        backend.open(1).unwrap();
        for (position, &token) in text.tokens.iter().enumerate() {
            let request = RowRequest {
                row: Row {
                    conversation: 1,
                    position: position as u64,
                    parent: None,
                },
                token,
                logits: true,
            };
            let out = backend
                .forward(&[request], &PassOptions::default())
                .unwrap();
            let logits = out.logits(0).unwrap();
            let max = logits.iter().fold(f32::MIN, |m, &v| m.max(v));
            let exps: Vec<f64> = logits.iter().map(|&v| f64::from(v - max).exp()).collect();
            let z: f64 = exps.iter().sum();
            sum += 1.0 - exps.iter().map(|e| (e / z) * (e / z)).sum::<f64>();
            n += 1;
            backend.commit(&[0]).unwrap();
        }
        backend.close(1).unwrap();
    }
    sum / n as f64
}

#[test]
fn logit_noise_is_sized_correctly() {
    let texts = texts();
    let factor = mean_one_minus_collision(&texts);
    assert!(factor > 0.3 && factor < 1.0, "{factor}");

    let mut previous = None;
    for sigma in [0.02f32, 0.05, 0.1, 0.2] {
        let mut a = reference();
        let mut b = reference().perturbed(Perturbation::LogitNoise { sigma, seed: 5 });
        let report = compare_read(&mut a, &mut b, &texts, &ReadConfig::default()).unwrap();
        let s = &report.summary;
        // Second-order expansion: E[KL] = sigma² / 2 · (1 − Σ p²). The noise is drawn per
        // position, so the mean over about 1,500 positions is within a few percent.
        let expected = f64::from(sigma).powi(2) / 2.0 * factor;
        let ratio = s.kl_mean / expected;
        assert!(
            (0.85..1.15).contains(&ratio),
            "sigma {sigma}: ratio {ratio}"
        );

        // The largest logit error of Gaussian noise over 512 tokens and 1,500 positions is
        // around 4.5 to 5.5 standard deviations; the mean absolute error is sigma·sqrt(2/π).
        let max_in_sigmas = s.logit_err_max / f64::from(sigma);
        assert!((3.8..6.5).contains(&max_in_sigmas), "{max_in_sigmas}");
        let mean_in_sigmas = s.logit_err_mean / f64::from(sigma);
        assert!((mean_in_sigmas - 0.7979).abs() < 0.02, "{mean_in_sigmas}");

        // More noise, more divergence and less agreement; the interval brackets the mean.
        let ci = s.ci.as_ref().unwrap();
        assert!(ci.kl_mean.lo <= s.kl_mean && s.kl_mean <= ci.kl_mean.hi);
        assert!(s.kl_median <= s.kl_p99 && s.kl_p99 <= s.kl_max);
        if let Some((kl, top1)) = previous {
            assert!(
                s.kl_mean > 3.0 * kl,
                "doubling sigma should about quadruple KL"
            );
            assert!(s.top1_agreement <= top1);
        }
        previous = Some((s.kl_mean, s.top1_agreement));

        // Positions that are not near-ties agree more often than near-ties.
        if let (Some(decided), Some(near)) = (s.top1_agreement_decided, s.top1_agreement_near_tie) {
            assert!(decided >= near, "sigma {sigma}: {decided} < {near}");
            assert!(decided >= s.top1_agreement);
        }
        // Symmetric noise barely moves the perplexity: the shift is second order.
        assert!((s.ppl_ratio.unwrap() - 1.0).abs() < 4.0 * f64::from(sigma).powi(2) + 0.002);
    }
}

#[test]
fn quantisation_is_sized_correctly() {
    let texts = texts();
    let factor = mean_one_minus_collision(&texts);
    let step = 0.125f32;
    let mut a = reference();
    let mut b = reference().perturbed(Perturbation::Quantize { step });
    let report = compare_read(&mut a, &mut b, &texts, &ReadConfig::default()).unwrap();
    let s = &report.summary;
    // Rounding error is uniform in ±step/2: variance step²/12, never more than step/2.
    let expected = f64::from(step).powi(2) / 24.0 * factor;
    let ratio = s.kl_mean / expected;
    assert!((0.8..1.2).contains(&ratio), "ratio {ratio}");
    assert!(s.logit_err_max <= f64::from(step) / 2.0 + 1e-6);
    assert!((s.logit_err_mean - f64::from(step) / 4.0).abs() < 0.003);
}

#[test]
fn chunk_size_and_stride_do_not_change_the_numbers() {
    let texts = texts();
    let run = |chunk: usize, select: PositionSelect| {
        let mut a = reference();
        let mut b = reference().perturbed(Perturbation::LogitNoise {
            sigma: 0.1,
            seed: 5,
        });
        let config = ReadConfig {
            chunk,
            select,
            bootstrap: None,
            ..ReadConfig::default()
        };
        compare_read(&mut a, &mut b, &texts, &config).unwrap()
    };
    let one = run(1, PositionSelect::default());
    let sixteen = run(16, PositionSelect::default());
    let odd = run(7, PositionSelect::default());
    assert_eq!(one, sixteen);
    assert_eq!(one, odd);

    let select = PositionSelect {
        stride: 4,
        offset: 3,
    };
    let sparse = run(16, select);
    let expected: usize = texts.iter().map(|t| select.count(t.tokens.len())).sum();
    assert_eq!(sparse.summary.positions, expected);
    assert_eq!(sparse.tokens, one.tokens);
    assert_eq!(sparse, run(5, select));
    // A quarter of the positions estimates the same quantity.
    let ratio = sparse.summary.kl_mean / one.summary.kl_mean;
    assert!((0.8..1.25).contains(&ratio), "{ratio}");
}

#[test]
fn mismatched_backends_and_bad_tokens_are_errors() {
    let texts = texts();
    let mut a = reference();
    let mut small = ToyBackend::new(300, 24, 1);
    assert!(compare_read(&mut a, &mut small, &texts, &ReadConfig::default()).is_err());

    let mut b = reference();
    let bad = vec![TokenizedText {
        id: "bad".into(),
        tokens: vec![1, 2, VOCAB as u32],
    }];
    assert!(compare_read(&mut a, &mut b, &bad, &ReadConfig::default()).is_err());
    let config = ReadConfig {
        chunk: 0,
        ..ReadConfig::default()
    };
    assert!(compare_read(&mut a, &mut b, &texts, &config).is_err());
}

// Property tests of the per-position metrics on random rows.

fn random_row(rng: &mut SplitMix64, vocab: usize, spread: f32) -> Vec<f32> {
    (0..vocab)
        .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * spread)
        .collect()
}

#[test]
fn kl_is_never_negative_and_zero_only_for_equal_distributions() {
    let mut rng = SplitMix64::new(42);
    let config = MetricConfig::default();
    let mut scratch = Scratch::default();
    for case in 0..2000 {
        let vocab = 2 + rng.below(300);
        let spread = [0.01f32, 1.0, 10.0, 60.0][case % 4];
        let reference = random_row(&mut rng, vocab, spread);
        let mut candidate = reference.clone();
        // Disturb between one and all logits by amounts from 1e-6 to 1.
        let touched = 1 + rng.below(vocab);
        let size = [1e-6f32, 1e-4, 1e-2, 1.0][(case / 4) % 4];
        for _ in 0..touched {
            let index = rng.below(vocab);
            candidate[index] += (rng.below(2001) as f32 / 1000.0 - 1.0) * size;
        }
        let m = compare_rows(&reference, &candidate, None, &config, &mut scratch).unwrap();
        assert!(m.kl >= 0.0 && m.kl.is_finite(), "case {case}: {}", m.kl);
        let same = compare_rows(&reference, &reference, None, &config, &mut scratch).unwrap();
        assert_eq!(same.kl, 0.0);
        // A visibly different distribution has a positive divergence.
        if m.logit_err_centered_max > 1e-3 {
            assert!(m.kl > 0.0, "case {case}");
        }
        // KL is not symmetric but both directions are non-negative.
        let back = compare_rows(&candidate, &reference, None, &config, &mut scratch).unwrap();
        assert!(back.kl >= 0.0);
    }
}

#[test]
fn metrics_are_invariant_under_a_constant_shift() {
    let mut rng = SplitMix64::new(7);
    let config = MetricConfig::default();
    let mut scratch = Scratch::default();
    for case in 0..500 {
        let vocab = 2 + rng.below(200);
        // Logits on a grid of 1/64 and shifts by multiples of 1/4 are exact in f32, so the
        // shifted rows describe exactly the same distributions.
        let grid = |rng: &mut SplitMix64| -> Vec<f32> {
            (0..vocab)
                .map(|_| (rng.below(1281) as f32 - 640.0) / 64.0)
                .collect()
        };
        let reference = grid(&mut rng);
        let candidate = grid(&mut rng);
        let target = Some(rng.below(vocab) as u32);
        let base = compare_rows(&reference, &candidate, target, &config, &mut scratch).unwrap();

        let shift_ref = (rng.below(801) as f32 - 400.0) / 4.0;
        let shift_cand = (rng.below(801) as f32 - 400.0) / 4.0;
        let shifted_ref: Vec<f32> = reference.iter().map(|v| v + shift_ref).collect();
        let shifted_cand: Vec<f32> = candidate.iter().map(|v| v + shift_cand).collect();
        let shifted =
            compare_rows(&shifted_ref, &shifted_cand, target, &config, &mut scratch).unwrap();

        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + a.abs());
        assert!(
            close(base.kl, shifted.kl),
            "case {case}: {} {}",
            base.kl,
            shifted.kl
        );
        assert_eq!(base.ref_top1, shifted.ref_top1);
        assert_eq!(base.cand_top1, shifted.cand_top1);
        assert_eq!(base.topk_overlap, shifted.topk_overlap);
        assert_eq!(base.ref_margin, shifted.ref_margin);
        assert!(close(base.ref_nll.unwrap(), shifted.ref_nll.unwrap()));
        assert!(close(base.cand_nll.unwrap(), shifted.cand_nll.unwrap()));
        assert!(close(
            base.logit_err_centered_max,
            shifted.logit_err_centered_max
        ));
    }
}

#[test]
fn kl_matches_a_direct_evaluation() {
    // Independent formula in plain f64 on small rows: Σ p (ln p − ln q).
    let mut rng = SplitMix64::new(99);
    let mut scratch = Scratch::default();
    for _ in 0..300 {
        let vocab = 2 + rng.below(40);
        let reference = random_row(&mut rng, vocab, 8.0);
        let candidate = random_row(&mut rng, vocab, 8.0);
        let softmax = |row: &[f32]| -> Vec<f64> {
            let exps: Vec<f64> = row.iter().map(|&v| f64::from(v).exp()).collect();
            let z: f64 = exps.iter().sum();
            exps.iter().map(|e| e / z).collect()
        };
        let p = softmax(&reference);
        let q = softmax(&candidate);
        let direct: f64 = p.iter().zip(&q).map(|(p, q)| p * (p.ln() - q.ln())).sum();
        let m = compare_rows(
            &reference,
            &candidate,
            None,
            &MetricConfig::default(),
            &mut scratch,
        )
        .unwrap();
        assert!(
            (m.kl - direct).abs() < 1e-12 * (1.0 + direct),
            "{} {direct}",
            m.kl
        );
    }
}
