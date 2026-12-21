//! The prefill path with the expert kernels of a write kernel generation:
//! with a kernel tuning whose expert kernels sum the down-projection in
//! slices (`G-slice-<n>`) and/or read the expert records in another layout
//! (`t64+dg2`: T64 up layout, column groups of two), a prompt read through
//! the prefill path must leave the bits the write kernels of that tuning
//! leave token by token: hidden states, logits, draws, GDP state, keys,
//! values and indexer keys, and the tokens written afterwards.
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use std::sync::Mutex;

use backend_support::Checkpoint;
use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::head::SampleSpec;
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::model::{LoadOptions, Precision};

/// One device user at a time.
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

#[allow(dead_code)]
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

fn compare(checkpoint: Checkpoint, tier: &str, tuning: KernelTuning, name: &str, sizes: &[usize]) {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = format!("prefill_generation_{}_{tier}_{name}", checkpoint.name());
    let opts = VkOptions {
        kernels: Some(tuning),
        any_expert_generation: true,
        ..options(tier)
    };
    let Some(mut vk) = backend_support::backend(checkpoint, &test, opts) else {
        return;
    };
    for &n in sizes {
        let prompt = tokens(n as u64 + 23, n);
        vk.set_prefill_threshold(0);
        let (h0, l0, t0, s0, p0) = run(&mut vk, 1, &prompt, 128, 6);
        assert_eq!(p0, 0);
        vk.set_prefill_threshold(32);
        let (h1, l1, t1, s1, p1) = run(&mut vk, 2, &prompt, n, 6);
        assert_eq!(p1 as usize, n, "{test}: rows through the prefill path");
        let dh = diff(&h1, &h0);
        let dl = diff(&l1, &l0);
        let ds = state_diff(&s1, &s0);
        println!(
            "{test} n={n}: hidden {dh} of {} differ, logits {dl}, state {ds:?}, tokens {t0:?} / {t1:?}",
            h0.len()
        );
        assert_eq!(dh, 0, "{test} n={n}: hidden states");
        assert_eq!(dl, 0, "{test} n={n}: logits");
        assert!(ds.is_empty(), "{test} n={n}: {ds:?}");
        assert_eq!(t0, t1, "{test} n={n}: tokens");
    }
}

fn tuning(json: &str) -> KernelTuning {
    KernelTuning::from_json(&serde_json::from_str(json).expect("json")).expect("tuning")
}

/// The expert kernels of the built-in profile G-slice-128 (`t64+dg2`). The
/// tiny experts are 64 wide, narrower than a slice: the order is the
/// standard one, the records are in the T64 up layout with column groups of
/// two. (The profile itself declares G-slice-128 and cannot load them; the
/// slices are checked with `down-slice32` below and in the real shape.)
const T64_DG2: &str = r#"{"moe_kernel_tuning": 1, "expert": {"*": "t64+dg2"}}"#;

#[test]
fn t64_dg2_tiny() {
    compare(
        Checkpoint::Tiny,
        "exact",
        tuning(T64_DG2),
        "t64dg2",
        &[64, 512],
    );
}

#[test]
fn t64_dg2_tiny_x32() {
    compare(
        Checkpoint::TinyX32,
        "exact",
        tuning(T64_DG2),
        "t64dg2",
        &[64, 512, 2304],
    );
}

#[test]
fn t64_dg2_tiny_x32_fast_v0() {
    compare(
        Checkpoint::TinyX32,
        "fast-v0",
        tuning(T64_DG2),
        "t64dg2",
        &[512],
    );
}

/// Slices narrower than the tiny experts (two slices of 32 columns), on the
/// standard record layout.
#[test]
fn g_slice_32_tiny() {
    compare(
        Checkpoint::Tiny,
        "exact",
        tuning(r#"{"moe_kernel_tuning": 1, "expert": {"*": "down-slice32"}}"#),
        "slice32",
        &[64, 512],
    );
}

#[test]
fn g_slice_32_tiny_x32() {
    compare(
        Checkpoint::TinyX32,
        "exact",
        tuning(r#"{"moe_kernel_tuning": 1, "expert": {"*": "down-slice32"}}"#),
        "slice32",
        &[512],
    );
}
