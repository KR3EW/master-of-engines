//! The attention of the prefill path over the union of the selections of
//! tiles of consecutive rows (`PrefillOptions::attn_union`), with its two
//! products on the plain `f32` kernel of the twin: the path must stay close
//! to the write path (queries, keys, weights and values are rounded to
//! FP16, so no bit equality), below and past the selection size, on both
//! tiny checkpoints.
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; skips otherwise.

#![allow(dead_code)]

mod backend_support;

use std::sync::Mutex;

use backend_support::Checkpoint;
use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::head::SampleSpec;
use moe_vk::model::{LoadOptions, Precision};

/// One device user at a time (the time budget is a statement about it).
static DEVICE: Mutex<()> = Mutex::new(());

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

fn chain(conv: u64, start: usize, toks: &[u32], logits_last: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: conv,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits: logits_last && i + 1 == toks.len(),
        })
        .collect()
}

/// Same bits up to the sign of a zero; the number of differences.
fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| !(x.to_bits() == y.to_bits() || (**x == 0.0 && **y == 0.0)))
        .count()
}

fn state_diff(a: &ConversationState, b: &ConversationState) -> Vec<String> {
    let mut out = Vec::new();
    assert_eq!(a.tokens, b.tokens, "tokens");
    for (i, (x, y)) in a.gdp.iter().zip(&b.gdp).enumerate() {
        let d = diff(&x.z, &y.z) + diff(&x.window, &y.window);
        if d > 0 {
            out.push(format!("gdp {i}: {d}"));
        }
    }
    for (i, (x, y)) in a.attn.iter().zip(&b.attn).enumerate() {
        let d = diff(&x.k, &y.k) + diff(&x.v, &y.v) + diff(&x.ki, &y.ki);
        if d > 0 {
            out.push(format!("attention {i}: {d}"));
        }
    }
    if diff(&a.last_hidden, &b.last_hidden) > 0 {
        out.push("last hidden".into());
    }
    match (&a.mtp, &b.mtp) {
        (Some(x), Some(y)) => {
            assert_eq!(x.len(), y.len(), "MTP rows");
            let d = diff(&x.k, &y.k) + diff(&x.v, &y.v) + diff(&x.ki, &y.ki);
            if d > 0 {
                out.push(format!("mtp rows: {d}"));
            }
        }
        (None, None) => {}
        _ => out.push("mtp rows on one side only".into()),
    }
    out
}

fn options(tier: &str) -> VkOptions {
    let load = if tier == "exact" {
        LoadOptions::default()
    } else {
        LoadOptions {
            precision: Precision {
                name: tier.into(),
                classes: Vec::new(),
            },
            recipe: Some(moe_pack::Recipe::builtin(tier).expect("built-in recipe")),
            ..LoadOptions::default()
        }
    };
    VkOptions {
        load,
        max_context: 4096,
        max_pass_rows: 128,
        prefill_chunk: 1024,
        prefill: moe_vk::prefill::run::PrefillOptions {
            attn_union: Some(moe_vk::prefill::f16::attn::UnionOptions {
                tile: 8,
                batch: 64,
                products: moe_vk::prefill::f16::attn::Products::Twin { tm: 64, tn: 64 },
            }),
            ..Default::default()
        },
        ..VkOptions::default()
    }
}

/// Reads `prompt` into conversation `conv` with the current threshold, in
/// passes of `pass` rows, the last row drawing greedily; then writes
/// `steps` tokens. Returns hidden states, last logits, the drawn tokens
/// and the state after the prompt.
fn run(
    vk: &mut VkBackend,
    conv: u64,
    prompt: &[u32],
    pass: usize,
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<u32>, ConversationState, u32) {
    run_with(vk, conv, prompt, pass, steps, &PassOptions::default())
}

fn run_with(
    vk: &mut VkBackend,
    conv: u64,
    prompt: &[u32],
    pass: usize,
    steps: usize,
    options: &PassOptions,
) -> (Vec<f32>, Vec<f32>, Vec<u32>, ConversationState, u32) {
    vk.open(conv).unwrap();
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    let mut drawn = Vec::new();
    let mut prefill_rows = 0;
    let n_parts = prompt.len().div_ceil(pass);
    for (k, part) in prompt.chunks(pass).enumerate() {
        let last = k + 1 == n_parts;
        let rows = chain(conv, k * pass, part, last);
        let mut draws = vec![None; part.len()];
        if last {
            draws[part.len() - 1] = Some(SampleSpec {
                position: prompt.len() as u64,
                ..SampleSpec::greedy()
            });
        }
        let (out, ch) = vk.forward_draw(&rows, options, &draws).unwrap();
        prefill_rows += vk.last.prefill_rows;
        for r in 0..part.len() {
            hidden.extend_from_slice(out.hidden(r));
        }
        if last {
            logits = out.logits(part.len() - 1).unwrap().to_vec();
            drawn.push(ch[part.len() - 1].and_then(|c| c.token).unwrap());
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .unwrap();
    }
    let state = vk.export_state(conv).unwrap();
    for _ in 1..steps {
        let pos = prompt.len() + drawn.len() - 1;
        let rows = vec![RowRequest {
            row: Row {
                conversation: conv,
                position: pos as u64,
                parent: None,
            },
            token: *drawn.last().unwrap(),
            logits: false,
        }];
        let (_, ch) = vk
            .forward_draw(
                &rows,
                options,
                &[Some(SampleSpec {
                    position: pos as u64 + 1,
                    ..SampleSpec::greedy()
                })],
            )
            .unwrap();
        drawn.push(ch[0].and_then(|c| c.token).unwrap());
        vk.commit(&[0]).unwrap();
    }
    vk.close(conv).unwrap();
    (hidden, logits, drawn, state, prefill_rows)
}

/// Largest difference relative to the root mean square of `b`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths");
    let rms = (b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

fn compare(checkpoint: Checkpoint, tier: &str, sizes: &[usize]) {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = format!("prefill_attn_union_{}_{tier}", checkpoint.name());
    let Some(mut vk) = backend_support::backend(checkpoint, &test, options(tier)) else {
        return;
    };
    for &n in sizes {
        let prompt = tokens(n as u64 + 29, n);
        vk.set_prefill_threshold(0);
        let (h0, l0, _, s0, p0) = run(&mut vk, 1, &prompt, 128, 1);
        assert_eq!(p0, 0);
        vk.set_prefill_threshold(32);
        let (h1, l1, _, s1, p1) = run(&mut vk, 2, &prompt, n, 1);
        assert_eq!(p1 as usize, n, "{test}: rows through the prefill path");
        let dh = rel(&h1, &h0);
        let dl = rel(&l1, &l0);
        let mut dk = 0f64;
        for (x, y) in s1.attn.iter().zip(&s0.attn) {
            dk = dk
                .max(rel(&x.k, &y.k))
                .max(rel(&x.v, &y.v))
                .max(rel(&x.ki, &y.ki));
        }
        println!("{test} n={n}: hidden {dh:.3e}, logits {dl:.3e}, keys and values {dk:.3e}");
        assert!(dh < 5e-2, "{test} n={n}: hidden states {dh}");
        assert!(dl < 5e-2, "{test} n={n}: logits {dl}");
        assert!(dk < 5e-2, "{test} n={n}: keys and values {dk}");
        // Not the row-by-row kernels: FP16 rounding must show.
        assert!(dh > 0.0, "{test} n={n}: the union attention did not run");
    }
}

#[test]
fn exact_tiny_union_attention() {
    compare(Checkpoint::Tiny, "exact", &[300, 2304]);
}

#[test]
fn exact_tiny_x32_union_attention() {
    compare(Checkpoint::TinyX32, "exact", &[2304]);
}
