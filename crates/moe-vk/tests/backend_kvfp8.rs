//! The key/value and indexer-key stores in FP8 (E4M3 codes with one
//! power-of-two scale per vector) against the stores in `f32`, on the
//! derived test model whose values are large enough to make the rounding
//! visible:
//!
//! * the twin: the first attention layer sees the same inputs in both runs,
//!   so its stored vectors in FP8 are bit for bit the `f32` vectors rounded
//!   by `moe_twin::kvfp8`;
//! * the logits stay finite and close;
//! * the indexer picks the same positions in every row where no key's
//!   score moved across the selection boundary of the `f32` scores;
//! * the bytes the indexer reads per written token shrink by 128 / 33.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::VkOptions;
use moe_vk::kvstore::{StorePrecision, StoreShape};

/// Above the indexer's 2048, so the last rows select.
const PROMPT: usize = 2200;
const CHUNK: usize = 64;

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

fn boundary_gap(values: &[f32], k: usize) -> f32 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    if v.len() <= k {
        f32::INFINITY
    } else {
        v[k - 1] - v[k]
    }
}

struct Run {
    logits: Vec<Vec<f32>>,
    state: moe_core::ConversationState,
    trace: moe_vk::backend::Trace,
    indexer_bytes: u64,
    indexer_bytes_expected: u64,
}

fn run(checkpoint: Checkpoint, precision: StorePrecision, test: &str) -> Option<Run> {
    let opts = VkOptions {
        max_context: 4096,
        store_precision: precision,
        ..VkOptions::default()
    };
    let mut vk = backend_support::backend(checkpoint, test, opts)?;
    let prompt = tokens(2027, PROMPT);
    vk.open(1).unwrap();
    vk.set_trace(true);
    let mut logits = Vec::new();
    for (i, part) in prompt.chunks(CHUNK).enumerate() {
        let last = (i + 1) * CHUNK >= PROMPT;
        let out = vk
            .forward(&chain(i * CHUNK, part, last), &PassOptions::default())
            .unwrap();
        if last {
            for r in 0..part.len() {
                logits.push(out.logits(r).unwrap().to_vec());
            }
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .unwrap();
    }
    let trace = vk.take_trace();
    vk.set_trace(false);
    // One written token: the bytes the indexer read.
    let step = [RowRequest {
        row: Row {
            conversation: 1,
            position: PROMPT as u64,
            parent: None,
        },
        token: 7,
        logits: false,
    }];
    vk.forward(&step, &PassOptions::default()).unwrap();
    let (indexer_bytes, indexer_bytes_expected) =
        (vk.last.indexer_bytes, vk.last.indexer_bytes_expected);
    vk.commit(&[]).unwrap();
    let state = vk.export_state(1).unwrap();
    Some(Run {
        logits,
        state,
        trace,
        indexer_bytes,
        indexer_bytes_expected,
    })
}

/// Compares the indexer choices of an `f32` and an FP8 run row by row.
fn indexer_check(model: &str, tf: &moe_vk::backend::Trace, t8: &moe_vk::backend::Trace) {
    let topk = 2048usize;
    let (mut decidable, mut total, mut differ_decidable, mut differ) = (0, 0, 0, 0);
    let mut per_layer: std::collections::BTreeMap<String, (usize, usize, usize)> =
        std::collections::BTreeMap::new();
    for (key, counts) in tf
        .ints
        .iter()
        .filter(|(k, _)| k.starts_with("indexer_excluded_counts."))
    {
        let p = key.rsplit('.').next().unwrap();
        assert_eq!(counts, &t8.ints[key]);
        let (ea, eb) = (
            &tf.ints[&format!("indexer_excluded.{p}")],
            &t8.ints[&format!("indexer_excluded.{p}")],
        );
        let (sa, sb) = (
            &tf.floats[&format!("indexer_scores_all.{p}")],
            &t8.floats[&format!("indexer_scores_all.{p}")],
        );
        let (mut at, mut sat) = (0usize, 0usize);
        for n in counts {
            let n = *n as usize;
            let all = topk + n;
            let (x, y) = (&sa[sat..sat + all], &sb[sat..sat + all]);
            // Decidable: every key keeps its side of the boundary of the f32
            // scores (midway between the k-th and the k+1-th) by more than
            // its score moved.
            let gap = boundary_gap(x, topk);
            let mut sorted = x.to_vec();
            sorted.sort_by(|u, v| v.total_cmp(u));
            let theta = 0.5 * (sorted[topk - 1] + sorted[topk]);
            let crossing = x
                .iter()
                .zip(y)
                .any(|(u, v)| (u - theta).abs() <= (u - v).abs());
            let moved = if crossing { f32::INFINITY } else { 0.0 };
            let same = ea[at..at + n] == eb[at..at + n];
            total += 1;
            differ += usize::from(!same);
            *per_layer.entry(p.to_string()).or_insert((0, 0, 0)) = {
                let e = per_layer.get(p).copied().unwrap_or((0, 0, 0));
                (
                    e.0 + 1,
                    e.1 + usize::from(gap > moved),
                    e.2 + usize::from(!same),
                )
            };
            if gap > moved {
                decidable += 1;
                differ_decidable += usize::from(!same);
            }
            at += n;
            sat += all;
        }
    }
    println!(
        "{model} indexer: {total} selecting rows, {decidable} decidable (no key's score moved across the boundary of the f32 scores), {differ} differ, {differ_decidable} of them decidable"
    );
    for (p, (n, d, x)) in &per_layer {
        println!("  layer {p}: {n} rows, {d} decidable, {x} differ");
    }
    assert!(total > 0);
    assert_eq!(differ_decidable, 0);
}

#[test]
fn fp8_stores_stay_close_to_f32_and_round_like_the_twin() {
    let test = "fp8_stores_stay_close_to_f32_and_round_like_the_twin";
    // The original test model: small values, a nearly linear response; the
    // rounding of the stores is the only difference.
    let Some(a) = run(Checkpoint::Tiny, StorePrecision::F32, test) else {
        return;
    };
    let Some(b) = run(Checkpoint::Tiny, StorePrecision::Fp8, test) else {
        return;
    };
    let mut worst = 0f64;
    for (x, y) in b.logits.iter().zip(&a.logits) {
        assert!(x.iter().all(|v| v.is_finite()));
        worst = worst.max(max_scaled(x, y));
    }
    println!("tiny: logits of the last {CHUNK} rows: largest deviation {worst:.3e} of the RMS");
    assert!(worst < 1e-2, "{worst}");
    indexer_check("tiny", &a.trace, &b.trace);
    drop((a, b));

    // The derived model with large values: it amplifies every perturbation
    // (FP8 weights instead of bfloat16 alone move its logits by a KL
    // divergence of 0.37), so here only finiteness is asked of the logits.
    let Some(f32run) = run(Checkpoint::TinyX32, StorePrecision::F32, test) else {
        return;
    };
    let Some(fp8run) = run(Checkpoint::TinyX32, StorePrecision::Fp8, test) else {
        return;
    };

    // The twin: the first attention layer's stored vectors.
    let (a, b) = (&f32run.state.attn[0], &fp8run.state.attn[0]);
    assert_eq!(a.len(), b.len());
    let rows = a.len();
    let da = a.k.len() / rows;
    let di = a.ki.len() / rows;
    let mut checked = 0usize;
    for t in 0..rows {
        for (x, y, w) in [(&a.k, &b.k, da), (&a.v, &b.v, da), (&a.ki, &b.ki, di)] {
            let want = moe_vk::store_format::round(StorePrecision::Fp8, &x[t * w..(t + 1) * w]);
            let got = &y[t * w..(t + 1) * w];
            for (g, e) in got.iter().zip(&want) {
                assert!(
                    g.to_bits() == e.to_bits() || (*g == 0.0 && *e == 0.0),
                    "token {t}: {g} vs twin {e}"
                );
                checked += 1;
            }
        }
    }
    println!("first attention layer: {checked} stored values equal the twin, bit for bit");

    // Logits of the last chunk.
    let mut worst = 0f64;
    for (x, y) in fp8run.logits.iter().zip(&f32run.logits) {
        assert!(x.iter().all(|v| v.is_finite()));
        worst = worst.max(max_scaled(x, y));
    }
    println!(
        "tiny-x32: logits of the last {CHUNK} rows: largest deviation {worst:.3e} of the RMS (finite)"
    );

    // Indexer selection in decidable rows.
    indexer_check("tiny-x32", &f32run.trace, &fp8run.trace);

    // Bytes the indexer read for one written token.
    println!(
        "indexer bytes per written token at {PROMPT} context: f32 {} (expected {}), fp8 {} (expected {})",
        f32run.indexer_bytes,
        f32run.indexer_bytes_expected,
        fp8run.indexer_bytes,
        fp8run.indexer_bytes_expected
    );
    assert_eq!(fp8run.indexer_bytes, fp8run.indexer_bytes_expected);
    assert_eq!(f32run.indexer_bytes, f32run.indexer_bytes_expected);
    assert_eq!(fp8run.indexer_bytes * 128, f32run.indexer_bytes * 33);
}

#[test]
fn bytes_read_per_token_at_long_contexts() {
    // Mistral 5 Nano: keys and values of 256, indexer keys of 128, 2048
    // selected, eight attention layers and the MTP block's one.
    let shape = |precision| StoreShape {
        key_dim: 256,
        idx_dim: 128,
        page_tokens: 256,
        pages_per_buffer: 64,
        max_rows: 8,
        precision,
    };
    let (f, e) = (shape(StorePrecision::F32), shape(StorePrecision::Fp8));
    assert_eq!(f.bytes_per_token(), 2560);
    assert_eq!(e.bytes_per_token(), 528 + 132);
    for context in [18_000u64, 100_000, 262_144] {
        let read = |s: &StoreShape| {
            let layers = 9u64;
            let idx = context * u64::from(s.idx_row_words()) * 4;
            let kv = context.min(2048) * u64::from(s.kv_row_words()) * 4;
            layers * (idx + kv)
        };
        println!(
            "context {context}: per written token f32 {:.1} MB, fp8 {:.1} MB ({:.2} times fewer)",
            read(&f) as f64 / 1e6,
            read(&e) as f64 / 1e6,
            read(&f) as f64 / read(&e) as f64
        );
        assert!(read(&f) > 3 * read(&e));
    }
}
