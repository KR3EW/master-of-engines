//! The prefill path behind the backend: a prompt read in one pass through
//! [`VkBackend`] with the prefill path on must leave the same bits as the
//! same backend with it off (token by token through the write kernels):
//! hidden states of every row, logits and draws of the rows that ask, GDP
//! state, keys, values and indexer keys, and the tokens written afterwards.
//! For the tiers `exact`, `fast-v0` and `dense8-v0`, both tiny checkpoints,
//! 64, 512 and 2,304 tokens. Also: a commit of part of a prefill chain,
//! checkpoints from inside a prompt, and a prompt read step by step while
//! write passes of another conversation run in between.
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; skips otherwise.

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

fn compare(checkpoint: Checkpoint, tier: &str, sizes: &[usize]) {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = format!("prefill_backend_{}_{tier}", checkpoint.name());
    let Some(mut vk) = backend_support::backend(checkpoint, &test, options(tier)) else {
        return;
    };
    for &n in sizes {
        let prompt = tokens(n as u64 + 17, n);
        // Write path: passes of 128 rows (sub-passes of eight).
        vk.set_prefill_threshold(0);
        let (h0, l0, t0, s0, p0) = run(&mut vk, 1, &prompt, 128, 6);
        assert_eq!(p0, 0);
        // Prefill path: the whole prompt in one pass.
        vk.set_prefill_threshold(32);
        let (h1, l1, t1, s1, p1) = run(&mut vk, 2, &prompt, n, 6);
        let c = vk.last.clone();
        assert_eq!(p1 as usize, n, "{test}: rows through the prefill path");
        let dh = diff(&h1, &h0);
        let dl = diff(&l1, &l0);
        let ds = state_diff(&s1, &s0);
        println!(
            "{test} n={n}: hidden {dh} of {} differ, logits {dl}, state {ds:?}, tokens {t0:?} / {t1:?}",
            h0.len()
        );
        let _ = c;
        assert_eq!(dh, 0, "{test} n={n}: hidden states");
        assert_eq!(dl, 0, "{test} n={n}: logits");
        assert!(ds.is_empty(), "{test} n={n}: {ds:?}");
        assert_eq!(t0, t1, "{test} n={n}: tokens");
    }
}

#[test]
fn exact_tiny() {
    compare(Checkpoint::Tiny, "exact", &[64, 512, 2304]);
}

#[test]
fn exact_tiny_x32() {
    compare(Checkpoint::TinyX32, "exact", &[64, 512, 2304]);
}

#[test]
fn fast_v0_tiny_x32() {
    compare(Checkpoint::TinyX32, "fast-v0", &[64, 512]);
}

#[test]
fn dense8_v0_tiny_x32() {
    compare(Checkpoint::TinyX32, "dense8-v0", &[64, 512]);
}

#[test]
fn fast_v0_tiny() {
    compare(Checkpoint::Tiny, "fast-v0", &[300]);
}

/// A commit of the first rows of a prefill chain: the state equals that of
/// those rows token by token (the kept part is read again).
#[test]
fn partial_commit_of_a_prefill_chain() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "partial_commit_of_a_prefill_chain";
    let Some(mut vk) = backend_support::backend(Checkpoint::TinyX32, test, options("exact")) else {
        return;
    };
    let prompt = tokens(5, 100);
    vk.set_prefill_threshold(0);
    let (_, _, _, want, _) = run(&mut vk, 1, &prompt[..60], 60, 1);
    vk.set_prefill_threshold(32);
    vk.open(2).unwrap();
    vk.forward(&chain(2, 0, &prompt, false), &PassOptions::default())
        .unwrap();
    assert_eq!(vk.last.prefill_rows, 100);
    vk.commit(&(0..60).collect::<Vec<_>>()).unwrap();
    assert_eq!(vk.last.prefill_recomputed_rows, 60);
    let got = vk.export_state(2).unwrap();
    let ds = state_diff(&got, &want);
    assert!(ds.is_empty(), "{ds:?}");
}

/// A prompt read step by step with write passes of another conversation in
/// between; checkpoints from inside the prompt.
#[test]
fn interleaved_with_another_conversation() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "interleaved_with_another_conversation";
    let mut o = options("exact");
    // Short submissions, so that there is room in between.
    o.prefill.budget_s = Some(0.004);
    o.prefill.fill = 1.0;
    let Some(mut vk) = backend_support::backend(Checkpoint::Tiny, test, o) else {
        return;
    };
    let prompt = tokens(9, 700);
    let other = tokens(10, 200);
    // References, token by token.
    vk.set_prefill_threshold(0);
    let (_, _, _, want_a, _) = run(&mut vk, 11, &prompt, 128, 1);
    let (_, _, _, want_cp, _) = run(&mut vk, 12, &prompt[..300], 128, 1);
    let mut want_b = Vec::new();
    {
        vk.open(13).unwrap();
        vk.forward(&chain(13, 0, &other[..20], false), &PassOptions::default())
            .unwrap();
        vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
        for (i, t) in other[20..].iter().enumerate() {
            vk.forward(
                &[RowRequest {
                    row: Row {
                        conversation: 13,
                        position: (20 + i) as u64,
                        parent: None,
                    },
                    token: *t,
                    logits: false,
                }],
                &PassOptions::default(),
            )
            .unwrap();
            vk.commit(&[0]).unwrap();
            want_b.push(vk.export_state(13).unwrap().last_hidden);
        }
        vk.close(13).unwrap();
    }
    // Conversation 1 reads the prompt; conversation 2 writes one token per
    // interruption.
    vk.set_prefill_threshold(32);
    vk.open(1).unwrap();
    vk.open(2).unwrap();
    vk.forward(&chain(2, 0, &other[..20], false), &PassOptions::default())
        .unwrap();
    vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
    let mut written = 0usize;
    let mut got_b = Vec::new();
    let mut busy_refused = false;
    let done = vk
        .prefill_conversation(1, &prompt, &[300], false, &mut |b, at| {
            assert!(at.done <= at.total);
            // The conversation being read is not available.
            busy_refused |= b.export_state(1).is_err();
            if 20 + written < other.len() {
                b.forward(
                    &[RowRequest {
                        row: Row {
                            conversation: 2,
                            position: (20 + written) as u64,
                            parent: None,
                        },
                        token: other[20 + written],
                        logits: false,
                    }],
                    &PassOptions::default(),
                )?;
                b.commit(&[0])?;
                got_b.push(b.export_state(2)?.last_hidden);
                written += 1;
            }
            Ok(())
        })
        .unwrap();
    println!(
        "{test}: {} submissions in {} chunks, hook called {} times, {written} tokens of the other conversation written in between, longest submission {:.4} s",
        done.submissions(),
        done.reports.len(),
        done.interruptions,
        done.longest_s()
    );
    assert!(busy_refused);
    assert!(
        done.interruptions >= 10,
        "{} interruptions",
        done.interruptions
    );
    assert_eq!(done.interruptions as usize, done.submissions() as usize - 1);
    assert!(written >= 10);
    for (k, h) in got_b.iter().enumerate() {
        assert_eq!(diff(h, &want_b[k]), 0, "other conversation, token {k}");
    }
    let got_a = vk.export_state(1).unwrap();
    let ds = state_diff(&got_a, &want_a);
    assert!(ds.is_empty(), "{ds:?}");
    // The checkpoint at 300 tokens returns to the state token by token.
    let (at, cp) = &done.checkpoints[0];
    assert_eq!(*at, 300);
    vk.rollback(1, cp).unwrap();
    let ds = state_diff(&vk.export_state(1).unwrap(), &want_cp);
    assert!(ds.is_empty(), "checkpoint: {ds:?}");
}

/// With MTP context the prefill path fills the rows of the MTP block, so that
/// drafting starts right after the prompt with the same tokens.
fn mtp_case(checkpoint: Checkpoint, sizes: &[usize]) {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = format!("prefill_backend_mtp_{}", checkpoint.name());
    let Some(mut vk) = backend_support::backend(checkpoint, &test, options("exact")) else {
        return;
    };
    let opts = PassOptions { mtp_context: true };
    for &n in sizes {
        let prompt = tokens(n as u64 + 3, n);
        vk.set_prefill_threshold(0);
        let (h0, l0, t0, s0, _) = run_with(&mut vk, 1, &prompt, 128, 4, &opts);
        vk.set_prefill_threshold(32);
        let (h1, l1, t1, s1, p1) = run_with(&mut vk, 2, &prompt, n, 4, &opts);
        assert_eq!(p1 as usize, n);
        let ds = state_diff(&s1, &s0);
        println!(
            "{test} n={n}: hidden {}, logits {}, state {ds:?}, MTP rows {}",
            diff(&h1, &h0),
            diff(&l1, &l0),
            s1.mtp.as_ref().map_or(0, |m| m.len())
        );
        assert_eq!(diff(&h1, &h0), 0);
        assert_eq!(diff(&l1, &l0), 0);
        assert!(ds.is_empty(), "{test} n={n}: {ds:?}");
        assert_eq!(t0, t1);
        // Drafting right after the prompt.
        for conv in [1u64, 2] {
            vk.open(conv).unwrap();
            vk.import_state(conv, if conv == 1 { s0.clone() } else { s1.clone() })
                .unwrap();
        }
        let first = t0[0];
        let d1 = vk.mtp_draft(1, first, 3).unwrap();
        let d2 = vk.mtp_draft(2, first, 3).unwrap();
        assert_eq!(d1.tokens, d2.tokens, "{test} n={n}: drafts");
        vk.close(1).unwrap();
        vk.close(2).unwrap();
    }
    // A prompt read step by step with MTP rows, then drafted from.
    let prompt = tokens(77, 400);
    vk.set_prefill_threshold(0);
    let (_, _, _, want, _) = run_with(&mut vk, 1, &prompt, 128, 1, &opts);
    vk.set_prefill_threshold(32);
    vk.open(3).unwrap();
    vk.prefill_conversation(3, &prompt, &[], true, &mut |_, _| Ok(()))
        .unwrap();
    let got = vk.export_state(3).unwrap();
    let ds = state_diff(&got, &want);
    assert!(ds.is_empty(), "stepwise with MTP: {ds:?}");
}

#[test]
fn mtp_rows_tiny() {
    mtp_case(Checkpoint::Tiny, &[64, 512]);
}

#[test]
fn mtp_rows_tiny_x32() {
    mtp_case(Checkpoint::TinyX32, &[64, 2304]);
}
