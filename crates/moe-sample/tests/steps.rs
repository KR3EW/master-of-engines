//! The draw in two steps against the draw from the full row.
mod common;

use common::Rng;
use moe_sample::steps::{free_draw_stands, sample_two_step};
use moe_sample::{SamplerParams, sample};

fn row(rng: &mut Rng, vocab: usize) -> Vec<f32> {
    let peak = rng.unit() * 12.0;
    let coarse = rng.below(3) == 0;
    (0..vocab)
        .map(|i| {
            let v = rng.normal() * 2.0 + if i % 97 == 5 { peak } else { 0.0 };
            // Coarse values give ties.
            (if coarse { (v * 2.0).round() / 2.0 } else { v }) as f32
        })
        .collect()
}

fn params(rng: &mut Rng, vocab: usize) -> SamplerParams {
    let mut p = SamplerParams {
        temperature: rng.pick(&[0.0, 0.3, 0.7, 1.0, 1.5]),
        top_k: rng.pick(&[0, 0, 1, 5, 40, 1 << 20]),
        top_p: rng.pick(&[1.0, 1.0, 0.95, 0.5, 0.01]),
        min_p: rng.pick(&[0.0, 0.005, 0.2, 1.0]),
        logit_bias: Vec::new(),
    };
    if rng.below(4) == 0 {
        let list: Vec<(u32, f32)> = (0..5)
            .map(|_| {
                (
                    rng.below(vocab) as u32,
                    rng.pick(&[f32::NEG_INFINITY, 3.0, -2.0]),
                )
            })
            .collect();
        p = p.with_logit_bias(list);
    }
    p
}

#[test]
fn two_steps_equal_the_full_row() {
    let mut rng = Rng(77);
    let (mut proven, mut filtered) = (0, 0);
    for round in 0..6000u64 {
        let vocab = 200 + rng.below(3000);
        let l = row(&mut rng, vocab);
        let p = params(&mut rng, vocab);
        let wide = rng.unit() * 3.0;
        let first: Vec<f32> = l.iter().map(|v| v + (rng.unit() * wide) as f32).collect();
        let better: Vec<f32> = l
            .iter()
            .map(|v| v + (rng.unit() * wide * 0.4) as f32)
            .collect();
        let got = sample_two_step(
            &first,
            64,
            |t, o| o.extend(t.iter().map(|t| better[*t as usize])),
            |t, o| o.extend(t.iter().map(|t| l[*t as usize])),
            &p,
            9,
            round,
        )
        .unwrap();
        let want = sample(&l, &p, 9, round).unwrap();
        assert_eq!(got.choice, want, "{p:?}");
        if p.temperature > 0.0 && (p.top_p < 1.0 || p.top_k != 0) {
            filtered += 1;
            proven += u32::from(!got.full);
        } else {
            assert!(!got.full);
        }
    }
    assert!(
        filtered > 2000 && proven > filtered / 3,
        "{proven} {filtered}"
    );
}

#[test]
fn the_free_draw_is_never_accepted_wrongly() {
    // Every token of small rows as the free draw, with the kept set by definition.
    let mut rng = Rng(5);
    let mut accepted = 0;
    for _ in 0..3000 {
        let vocab = 2 + rng.below(40);
        // Without negative zeros, which rank as zeros.
        let l: Vec<f32> = row(&mut rng, vocab).iter().map(|v| v + 0.0).collect();
        let p = SamplerParams {
            temperature: 1.0,
            top_k: rng.pick(&[0, 1, 3, 10]),
            top_p: rng.pick(&[1.0, 0.9, 0.5]),
            min_p: 0.0,
            logit_bias: Vec::new(),
        };
        // A token is kept if some noise draws it.
        let ids: Vec<u32> = (0..vocab as u32).collect();
        let mut order = ids.clone();
        order.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
        if p.top_k != 0 {
            order.truncate(p.top_k as usize);
        }
        let mass = |t: &u32| f64::from(l[*t as usize]).exp();
        let total: f64 = order.iter().map(mass).sum();
        let mut sum = 0.0;
        let mut kept = Vec::new();
        for t in &order {
            if p.top_p < 1.0 && sum >= f64::from(p.top_p) * total * (1.0 + 1e-12) {
                break;
            }
            sum += mass(t);
            kept.push(*t);
        }
        for t in &ids {
            if free_draw_stands(&ids, &l, *t, f32::NEG_INFINITY, &p).unwrap() {
                accepted += 1;
                assert!(kept.contains(t), "{t} {p:?}");
            } else if p.top_k == 0 {
                assert!(!kept.contains(t), "{t} {p:?}");
            }
        }
    }
    assert!(accepted > 1000);
    assert!(free_draw_stands(&[1], &[0.0], 2, 0.0, &SamplerParams::default()).is_err());
}

#[test]
fn a_wrong_callback_is_refused() {
    let p = SamplerParams::default();
    let l = [1.0f32, 2.0, 3.0];
    assert!(sample_two_step(&l, 2, |_, _| {}, |_, _| {}, &p, 0, 0).is_err());
    assert!(sample_two_step(&[], 2, |_, _| {}, |_, _| {}, &p, 0, 0).is_err());
    assert!(sample_two_step(&l, 0, |_, _| {}, |_, _| {}, &p, 0, 0).is_err());
}
