//! Weights from a precision recipe or a pack cache instead of the checkpoint reading.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips itself without it.

mod common;

use common::{Checkpoint, Golden};
use moe_core::{Backend, PassOptions, PassOutput, Row, RowRequest};
use moe_format::MistralCheckpoint;
use moe_pack::{PackCache, PackOptions, Recipe, pack_checkpoint};
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// One pass over the whole sequence as a chain, with logits and MTP context for every row.
fn run(model: RefModel, tokens: &[u32]) -> PassOutput {
    let mut backend = RefBackend::new(model);
    backend.open(7).unwrap();
    let requests: Vec<RowRequest> = tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 7,
                position: i as u64,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token,
            logits: true,
        })
        .collect();
    backend
        .forward(&requests, &PassOptions { mtp_context: true })
        .unwrap()
}

fn assert_same_bits(a: &PassOutput, b: &PassOutput, rows: usize, what: &str) {
    for row in 0..rows {
        assert_eq!(
            bits(a.hidden(row)),
            bits(b.hidden(row)),
            "{what}: hidden {row}"
        );
        assert_eq!(
            a.logits(row).map(bits),
            b.logits(row).map(bits),
            "{what}: logits {row}"
        );
        assert_eq!(
            a.mtp_hidden(row).map(bits),
            b.mtp_hidden(row).map(bits),
            "{what}: MTP hidden {row}"
        );
    }
}

/// `KLD(p ‖ q)` of two logit rows, in `f64`.
fn kld(p: &[f32], q: &[f32]) -> f64 {
    let log_sum = |x: &[f32]| {
        let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        max + x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (log_sum(p), log_sum(q));
    p.iter()
        .zip(q)
        .map(|(&a, &b)| {
            let log_p = a as f64 - lp;
            log_p.exp() * (log_p - (b as f64 - lq))
        })
        .sum()
}

#[test]
fn recipe_exact_is_the_normative_reading_bit_for_bit() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = checkpoint.dir() else { return };
        let tokens = Golden::open(checkpoint).tokens("s64");
        let direct = run(RefModel::load(&dir, WeightMode::Fp8).unwrap(), &tokens);
        let recipe = Recipe::exact();
        let model = RefModel::load_from(&dir, WeightSource::Recipe(&recipe)).unwrap();
        assert_eq!(model.weights_label(), "recipe:exact");
        assert_eq!(model.mode(), WeightMode::Fp8);
        let through_recipe = run(model, &tokens);
        assert_same_bits(&direct, &through_recipe, tokens.len(), checkpoint.name());
    }
}

#[test]
fn lossy_recipes_give_finite_logits_close_to_exact() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = checkpoint.dir() else { return };
        let tokens = Golden::open(checkpoint).tokens("s64");
        let exact = run(RefModel::load(&dir, WeightMode::Fp8).unwrap(), &tokens);
        let mut last = 0f64;
        // More bits, less deviation: fast-v0 (4 to 8 bits) before dense8-v0 (8 bits).
        for recipe in [Recipe::fast_v0(), Recipe::dense8_v0()] {
            let model = RefModel::load_from(&dir, WeightSource::Recipe(&recipe)).unwrap();
            let lossy = run(model, &tokens);
            let (mut sum, mut worst, mut same_top1, mut differing) = (0f64, 0f32, 0, 0);
            for row in 0..tokens.len() {
                let (p, q) = (exact.logits(row).unwrap(), lossy.logits(row).unwrap());
                assert!(q.iter().all(|v| v.is_finite()), "{}", recipe.name);
                differing += (bits(p) != bits(q)) as usize;
                sum += kld(p, q);
                let diff = p.iter().zip(q).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                worst = worst.max(diff);
                let top = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j]));
                same_top1 += (top(p) == top(q)) as usize;
            }
            let mean = sum / tokens.len() as f64;
            eprintln!(
                "{} {}: mean KLD {mean:.3e}, max |logit diff| {worst:.3e}, top-1 equal {same_top1}/{}",
                checkpoint.name(),
                recipe.name,
                tokens.len()
            );
            assert_eq!(
                differing,
                tokens.len(),
                "{}: logits must differ",
                recipe.name
            );
            assert!(mean > 0.0 && mean.is_finite(), "{}", recipe.name);
            // Random weights amplify every perturbation; the bound only catches a broken decode.
            assert!(mean < 0.5, "{}: mean KLD {mean}", recipe.name);
            if last > 0.0 {
                assert!(mean < last, "{}: {mean} is not below {last}", recipe.name);
            }
            last = mean;
        }
    }
}

#[test]
fn a_pack_cache_gives_the_same_weights_as_its_recipe() {
    let checkpoint = Checkpoint::Tiny;
    let Some(dir) = checkpoint.dir() else { return };
    let tokens = Golden::open(checkpoint).tokens("s8");
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("recipe-cache");
    let source = MistralCheckpoint::open(&dir).unwrap();
    for recipe in [Recipe::exact(), Recipe::fast_v0()] {
        let outcome = pack_checkpoint(&source, &recipe, &out, &PackOptions::default()).unwrap();
        let cache = PackCache::open(&out, &recipe, &outcome.key).unwrap();
        let from_cache = RefModel::load_from(&dir, WeightSource::Cache(&cache)).unwrap();
        assert_eq!(from_cache.weights_label(), format!("cache:{}", recipe.name));
        let from_recipe = RefModel::load_from(&dir, WeightSource::Recipe(&recipe)).unwrap();
        let a = run(from_cache, &tokens);
        let b = run(from_recipe, &tokens);
        assert_same_bits(&a, &b, tokens.len(), &recipe.name);
    }
}
