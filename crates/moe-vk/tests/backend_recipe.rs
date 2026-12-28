//! The tier `fast` from a precision recipe of `moe-pack`: the Vulkan backend
//! loaded with recipe `fast-v0`, `near-v0` or `dense8-v0` against the reference
//! backend loaded with the same recipe. Both compute with the same weights
//! (the device decodes the 8-bit block scales of the packer exactly), so
//! logits stay within the tolerance of the model specification, every
//! discrete decision agrees (experts, top-1) and the tokens drawn on the
//! device equal the tokens the host sampler draws from the reference
//! logits, greedily and with the vendor's sampler.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightSource};
use moe_sample::SamplerParams;
use moe_vk::backend::VkOptions;
use moe_vk::head::SampleSpec;
use moe_vk::model::{LoadOptions, Precision};

const PROMPT: usize = 40;
const STEPS: usize = 12;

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

fn chain(start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: 1,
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

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

fn run(checkpoint: Checkpoint, recipe_name: &str, test: &str) {
    let recipe = moe_pack::Recipe::builtin(recipe_name).expect("built-in recipe");
    let opts = VkOptions {
        load: LoadOptions {
            precision: Precision {
                name: recipe_name.into(),
                classes: Vec::new(),
            },
            recipe: Some(recipe.clone()),
            ..LoadOptions::default()
        },
        max_context: 4096,
        ..VkOptions::default()
    };
    let Some(mut vk) = backend_support::backend(checkpoint, test, opts) else {
        return;
    };
    let dir = checkpoint.dir().expect("model");
    let mut rf = RefBackend::new(RefModel::load_from(&dir, WeightSource::Recipe(&recipe)).unwrap());
    let desc = vk.desc().clone();
    let k = desc.moe.top_k;
    let prompt = tokens(77, PROMPT);
    vk.open(1).unwrap();
    rf.open(1).unwrap();
    vk.set_trace(true);
    rf.set_trace(true);
    let mut worst = 0f64;
    let mut top1 = 0usize;
    for (i, part) in prompt.chunks(8).enumerate() {
        let rows = chain(i * 8, part, true);
        let a = vk.forward(&rows, &PassOptions::default()).unwrap();
        let b = rf.forward(&rows, &PassOptions::default()).unwrap();
        for r in 0..part.len() {
            let (x, y) = (a.logits(r).unwrap(), b.logits(r).unwrap());
            worst = worst.max(max_scaled(x, y));
            top1 += usize::from(argmax(x) == argmax(y));
        }
        let all: Vec<u32> = (0..part.len() as u32).collect();
        vk.commit(&all).unwrap();
        rf.commit(&all).unwrap();
    }
    let (tv, tr) = (vk.take_trace(), rf.take_trace());
    vk.set_trace(false);
    rf.set_trace(false);
    let (mut rows, mut differ) = (0usize, 0usize);
    for (key, mine) in tv
        .ints
        .iter()
        .filter(|(k, _)| k.starts_with("router_topk."))
    {
        let theirs = &tr.ints[key];
        for (m, t) in mine.chunks(k).zip(theirs.chunks(k)) {
            rows += 1;
            let (mut ms, mut ts) = (m.to_vec(), t.to_vec());
            ms.sort_unstable();
            ts.sort_unstable();
            differ += usize::from(ms != ts);
        }
    }
    println!(
        "{} {recipe_name}: prompt of {PROMPT}: logits within {worst:.3e} of the reference, top-1 {top1}/{PROMPT}, experts {rows} rows, {differ} differ",
        checkpoint.name()
    );
    assert!(worst < 2e-4, "logits {worst:.3e}");
    assert_eq!(top1, PROMPT);
    assert_eq!(differ, 0);

    // Drawn tokens: greedy and the vendor's sampler under the same seed.
    let mut at = PROMPT;
    let mut token = *prompt.last().unwrap();
    for (label, params) in [
        ("greedy", SamplerParams::greedy()),
        ("vendor", SamplerParams::default()),
    ] {
        let mut same = 0;
        for _ in 0..STEPS {
            let rows = [RowRequest {
                row: Row {
                    conversation: 1,
                    position: at as u64,
                    parent: None,
                },
                token,
                logits: false,
            }];
            let spec = SampleSpec {
                temperature: params.temperature,
                top_k: 0,
                top_p: 1.0,
                min_p: params.min_p,
                seed: 9,
                position: at as u64 + 1,
            };
            let (_, drawn) = vk
                .forward_draw(&rows, &PassOptions::default(), &[Some(spec)])
                .unwrap();
            let mut rrows = rows;
            rrows[0].logits = true;
            let b = rf.forward(&rrows, &PassOptions::default()).unwrap();
            let want = moe_sample::sample(b.logits(0).unwrap(), &params, 9, at as u64 + 1)
                .unwrap()
                .token;
            let got = drawn[0].and_then(|c| c.token).expect("drawn on the device");
            same += usize::from(got == want);
            vk.commit(&[0]).unwrap();
            rf.commit(&[0]).unwrap();
            // Both continue with the reference's token.
            token = want;
            at += 1;
        }
        println!(
            "{} {recipe_name}: {label}: {same}/{STEPS} drawn tokens equal",
            checkpoint.name()
        );
        assert_eq!(same, STEPS, "{label}");
    }
}

#[test]
fn fast_v0_matches_the_reference_with_the_same_recipe() {
    for c in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        run(
            c,
            "fast-v0",
            "fast_v0_matches_the_reference_with_the_same_recipe",
        );
    }
}

#[test]
fn near_v0_matches_the_reference_with_the_same_recipe() {
    for c in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        run(
            c,
            "near-v0",
            "near_v0_matches_the_reference_with_the_same_recipe",
        );
    }
}

#[test]
fn dense8_v0_matches_the_reference_with_the_same_recipe() {
    for c in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        run(
            c,
            "dense8-v0",
            "dense8_v0_matches_the_reference_with_the_same_recipe",
        );
    }
}
