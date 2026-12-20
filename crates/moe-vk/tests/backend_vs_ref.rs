//! The Vulkan backend and the reference backend side by side over a longer
//! random token sequence (long enough for the indexer to select): every
//! discrete decision must agree (experts, indexer selection, drawn tokens)
//! unless the reference itself sits on a near tie; logits stay within the
//! tolerance of the model specification. Tokens are drawn greedily and with
//! the default sampler (temperature 1, `min_p` 0.005) under the same seed:
//! on the device by the head, on the host by `moe-sample`.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_sample::SamplerParams;
use moe_vk::backend::VkOptions;
use moe_vk::head::SampleSpec;

/// Prompt length: above the indexer's 2048, so the last rows select.
const PROMPT: usize = 2200;
/// Rows per pass of the prompt.
const CHUNK: usize = 64;
/// Generated tokens per sampler.
const STEPS: usize = 24;

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 262_144) as u32
        })
        .collect()
}

fn chain(conversation: u64, start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits,
        })
        .collect()
}

fn max_scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

/// Gap between the `k`-th and the `k+1`-th largest value.
fn boundary_gap(values: &[f32], k: usize) -> f32 {
    let mut v: Vec<f32> = values
        .iter()
        .map(|x| if x.is_nan() { f32::INFINITY } else { *x })
        .collect();
    v.sort_by(|a, b| b.total_cmp(a));
    if v.len() <= k {
        f32::INFINITY
    } else {
        v[k - 1] - v[k]
    }
}

#[test]
fn decisions_agree_with_the_reference_backend() {
    let test = "decisions_agree_with_the_reference_backend";
    let opts = VkOptions {
        max_context: 4096,
        ..VkOptions::default()
    };
    let Some(mut vk) = backend_support::backend(Checkpoint::TinyX32, test, opts) else {
        return;
    };
    let dir = Checkpoint::TinyX32.dir().expect("model");
    let mut rf = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
    let desc = vk.desc().clone();
    let k = desc.moe.top_k;
    let prompt = tokens(2026, PROMPT);
    vk.open(1).unwrap();
    rf.open(1).unwrap();
    vk.set_trace(true);
    rf.set_trace(true);
    let mut worst_logits = 0f64;
    for (i, part) in prompt.chunks(CHUNK).enumerate() {
        let last = (i + 1) * CHUNK >= PROMPT;
        let rows = chain(1, i * CHUNK, part, last);
        let a = vk.forward(&rows, &PassOptions::default()).unwrap();
        let b = rf.forward(&rows, &PassOptions::default()).unwrap();
        if last {
            for r in 0..part.len() {
                worst_logits =
                    worst_logits.max(max_scaled(a.logits(r).unwrap(), b.logits(r).unwrap()));
            }
        }
        let all: Vec<u32> = (0..part.len() as u32).collect();
        vk.commit(&all).unwrap();
        rf.commit(&all).unwrap();
    }
    let tv = vk.take_trace();
    let tr = rf.take_trace();
    vk.set_trace(false);
    rf.set_trace(false);
    println!(
        "prompt of {PROMPT}: logits of the last chunk within {worst_logits:.3e} of the reference"
    );
    assert!(worst_logits < 2e-4);

    // Experts per row and MoE sublayer.
    let (mut rows_checked, mut differ, mut explained) = (0usize, 0usize, 0usize);
    for (key, mine) in tv
        .ints
        .iter()
        .filter(|(k, _)| k.starts_with("router_topk."))
    {
        let theirs = &tr.ints[key];
        assert_eq!(mine.len(), theirs.len(), "{key}");
        let keys = &tr.floats[&key.replace("topk", "keys")];
        let e = desc.moe.experts;
        for (row, (m, t)) in mine.chunks(k).zip(theirs.chunks(k)).enumerate() {
            rows_checked += 1;
            if m != t {
                differ += 1;
                let gap = boundary_gap(&keys[row * e..(row + 1) * e], k);
                if gap < 1e-5 {
                    explained += 1;
                }
                let row_keys = &keys[row * e..(row + 1) * e];
                let mut ms = m.to_vec();
                let mut ts = t.to_vec();
                ms.sort_unstable();
                ts.sort_unstable();
                if ms == ts {
                    // Same set in another order: only a near tie inside the selection can do that.
                    let close = m.iter().zip(t).all(|(a, b)| {
                        a == b || (row_keys[*a as usize] - row_keys[*b as usize]).abs() < 1e-5
                    });
                    if close {
                        explained += 1;
                    }
                    println!(
                        "{key} row {row}: same experts, order differs on keys {:?}",
                        m.iter()
                            .zip(t)
                            .filter(|(a, b)| a != b)
                            .map(|(a, b)| (row_keys[*a as usize], row_keys[*b as usize]))
                            .collect::<Vec<_>>()
                    );
                    continue;
                }
                println!(
                    "{key} row {row}: experts differ {m:?} vs {t:?}, reference boundary gap {gap:.3e}"
                );
            }
        }
    }
    println!(
        "experts: {rows_checked} rows, {differ} differ ({explained} on a near tie of the reference)"
    );
    assert_eq!(differ, explained);

    // Indexer selection of every selecting row.
    let topk = desc.attn.topk;
    for (key, counts) in tv
        .ints
        .iter()
        .filter(|(k, _)| k.starts_with("indexer_excluded_counts."))
    {
        let p = key.rsplit('.').next().unwrap();
        let theirs_counts = &tr.ints[key];
        assert_eq!(counts, theirs_counts, "{key}: rows or counts");
        let mine = &tv.ints[&format!("indexer_excluded.{p}")];
        let theirs = &tr.ints[&format!("indexer_excluded.{p}")];
        let scores = &tv.floats[&format!("indexer_scores_all.{p}")];
        let (mut at, mut sat, mut differ, mut explained) = (0usize, 0usize, 0usize, 0usize);
        for (row, n) in counts.iter().enumerate() {
            let n = *n as usize;
            let total = topk + n;
            let s = &scores[sat..sat + total];
            if mine[at..at + n] != theirs[at..at + n] {
                differ += 1;
                let gap = boundary_gap(s, topk);
                if gap < 1e-4 {
                    explained += 1;
                }
                println!("indexer {p} row {row}: selection differs, boundary gap {gap:.3e}");
            }
            at += n;
            sat += total;
        }
        println!(
            "indexer {p}: {} selecting rows, {differ} differ ({explained} on a near tie)",
            counts.len()
        );
        assert_eq!(differ, explained);
    }

    // Generation: greedy, then the default sampler, same seed on both sides.
    let params = SamplerParams::default();
    let seed = 1234u64;
    for (name, temperature) in [("greedy", 0.0f32), ("sampled", params.temperature)] {
        let mut token = 42u32;
        let (mut same, mut near) = (0usize, 0usize);
        vk.open(2).unwrap();
        rf.open(2).unwrap();
        vk.import_state(2, vk.export_state(1).unwrap()).unwrap();
        rf.import_state(2, rf.export_state(1).unwrap()).unwrap();
        // Continue the prompt step by step on copies of its state.
        for step in 0..STEPS {
            let position = (PROMPT + step) as u64;
            let row = [RowRequest {
                row: Row {
                    conversation: 2,
                    position,
                    parent: None,
                },
                token,
                logits: true,
            }];
            let spec = SampleSpec {
                temperature,
                top_k: 0,
                top_p: 1.0,
                min_p: if temperature == 0.0 {
                    0.0
                } else {
                    params.min_p
                },
                seed,
                position: position + 1,
            };
            let (a, drawn) = vk
                .forward_draw(&row, &PassOptions::default(), &[Some(spec)])
                .unwrap();
            let b = rf.forward(&row, &PassOptions::default()).unwrap();
            let host_params = if temperature == 0.0 {
                SamplerParams::greedy()
            } else {
                params.clone()
            };
            let on_device = drawn[0]
                .as_ref()
                .and_then(|c| c.token)
                .expect("drawn on the device");
            // The device draws what the host sampler draws from the device's own logits.
            let own = moe_sample::sample(a.logits(0).unwrap(), &host_params, seed, position + 1)
                .unwrap()
                .token;
            assert_eq!(
                on_device, own,
                "{name}: device draw against host draw on the same logits"
            );
            let theirs =
                moe_sample::sample(b.logits(0).unwrap(), &host_params, seed, position + 1).unwrap();
            if on_device == theirs.token {
                same += 1;
            } else {
                // Explained only if the reference's own scores of both tokens are close.
                let score = |t: u32| {
                    let l = f64::from(b.logits(0).unwrap()[t as usize]);
                    if temperature == 0.0 {
                        l
                    } else {
                        l / f64::from(temperature) + moe_sample::noise(seed, position + 1, t)
                    }
                };
                let gap = (score(theirs.token) - score(on_device)).abs();
                println!("{name}: step at {position} differs, reference score gap {gap:.3e}");
                assert!(gap < 1e-4, "{name}: a decisive draw differs");
                near += 1;
            }
            vk.commit(&[0]).unwrap();
            rf.commit(&[0]).unwrap();
            // Both continue with the reference token.
            token = theirs.token;
        }
        println!("{name}: {same} of {STEPS} drawn tokens equal, {near} on a near tie");
        vk.close(2).unwrap();
        rf.close(2).unwrap();
    }
}
