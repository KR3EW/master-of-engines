//! The Vulkan backend against every golden file of both tiny checkpoints,
//! with the comparison rules of the reference backend's golden test: the
//! tolerance of the model specification for every float file, equality for
//! every discrete choice (experts, indexer selection on decisive rows,
//! top-16 token ids, top-1, MTP draft tokens).
//!
//! Needs a Vulkan device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; `tiny-x32` is read from `MOE_TINY_X32_MODEL_DIR` or
//! derived. Without them the tests skip themselves. Run with `--nocapture`
//! to see the largest deviation per stage.

mod backend_support;

use std::time::Instant;

use backend_support::{Checkpoint, Golden, Report};
use moe_core::{Backend, PassOptions, Row, RowRequest, SublayerKind};
use moe_ref::{RefModel, WeightMode};
use moe_vk::backend::{Trace, VkBackend, VkOptions};
use moe_vk::model::{LoadOptions, Precision};

/// Rows per pass of the main run.
const CHUNK: usize = 64;
/// Rows per pass inside a part of a continuation run (deliberately not a divisor of `CHUNK`).
const CONTINUATION_CHUNK: usize = 100;
/// Absolute bound on logits.
const LOGIT_ABS: f64 = 1e-3;
/// Bound on the mean KLD(golden || engine) per position.
const MEAN_KLD: f64 = 1e-7;

fn chain(conversation: u64, start: usize, tokens: &[u32], logits: bool) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits,
        })
        .collect()
}

fn commit_all(backend: &mut VkBackend, rows: usize) {
    let all: Vec<u32> = (0..rows as u32).collect();
    backend.commit(&all).expect("commit");
}

fn top16(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let by_logit = |x: &usize, y: &usize| logits[*y].total_cmp(&logits[*x]).then(x.cmp(y));
    order.select_nth_unstable_by(15, by_logit);
    order.truncate(16);
    order.sort_by(by_logit);
    order
}

fn log_sum_exp(logits: &[f32]) -> f64 {
    let peak = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
    peak + logits
        .iter()
        .map(|v| (*v as f64 - peak).exp())
        .sum::<f64>()
        .ln()
}

fn kld(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let (lp, lq) = (log_sum_exp(p_logits), log_sum_exp(q_logits));
    p_logits
        .iter()
        .zip(q_logits)
        .map(|(p, q)| {
            let (log_p, log_q) = (*p as f64 - lp, *q as f64 - lq);
            log_p.exp() * (log_p - log_q)
        })
        .sum()
}

fn stage_of(kind: &str) -> &'static str {
    match kind {
        "embedding" => "embedding",
        "read" | "shortcut_read" => "stream reads",
        "update" => "sublayer outputs",
        "streams" => "residual streams",
        "router_keys" => "router keys",
        "router_topk" => "router expert choice",
        "routed_latent_normed" => "routed latent (normed)",
        "indexer_scores_last" => "indexer scores",
        other => panic!("trace entry {other} has no stage"),
    }
}

fn compare_state(
    backend: &VkBackend,
    conversation: u64,
    golden: &mut Golden,
    report: &mut Report,
    prefix: &str,
    stages: [&'static str; 3],
) {
    let state = backend.export_state(conversation).expect("export");
    for sublayer in &backend.desc().sublayers {
        let p = sublayer.position;
        let mut compare = |quantity: &str, stage, values: &[f32]| {
            let name = format!("{prefix}.{quantity}.{p}");
            if golden.has(&name) {
                report.floats(&name, stage, values, &golden.f32(&name));
            }
        };
        match sublayer.kind {
            SublayerKind::Gdp => {
                compare("gdp_state", stages[0], &state.gdp[sublayer.slot].z);
                compare("gdp_conv", stages[1], &state.gdp[sublayer.slot].window);
            }
            SublayerKind::Attention => {
                compare("kv_k", stages[2], &state.attn[sublayer.slot].k);
                compare("kv_v", stages[2], &state.attn[sublayer.slot].v);
                compare("indexer_k", stages[2], &state.attn[sublayer.slot].ki);
            }
            _ => {}
        }
    }
}

fn compare_indexer(
    golden: &mut Golden,
    report: &mut Report,
    prefix: &str,
    p: usize,
    trace: &Trace,
) {
    let name = |part: &str| format!("{prefix}.indexer_{part}.{p}");
    if !golden.has(&name("excluded")) {
        return;
    }
    let counts = golden.i32(&name("excluded_counts"));
    let flat = golden.i32(&name("excluded"));
    let gaps = golden.f32(&name("boundary_gap"));
    let empty = Vec::new();
    let mine_counts = trace
        .ints
        .get(&format!("indexer_excluded_counts.{p}"))
        .unwrap_or(&empty);
    let mine_flat = trace
        .ints
        .get(&format!("indexer_excluded.{p}"))
        .unwrap_or(&empty);
    let split = |counts: &[i32], flat: &[i32]| -> Vec<Vec<i32>> {
        let mut at = 0;
        counts
            .iter()
            .map(|&n| {
                let part = flat[at..at + n as usize].to_vec();
                at += n as usize;
                part
            })
            .collect()
    };
    let rows_equal = mine_counts.len() == counts.len();
    let (mut wrong, mut decisive, mut fragile, mut fragile_differ, mut ties) = (0, 0, 0, 0, 0);
    if rows_equal {
        let expected = split(&counts, &flat);
        let mine = split(mine_counts, mine_flat);
        for ((e, m), gap) in expected.iter().zip(&mine).zip(&gaps) {
            if *gap == 0.0 {
                ties += 1;
            }
            if *gap == 0.0 || *gap >= 1e-4 {
                decisive += 1;
                wrong += usize::from(e != m);
            } else {
                fragile += 1;
                fragile_differ += usize::from(e != m);
            }
        }
    }
    report.custom(
        &name("excluded"),
        "indexer selection (decisive rows, mismatches)",
        rows_equal && wrong == 0,
        wrong as f64,
    );
    println!(
        "{}: {decisive} decisive rows ({ties} exact ties), {wrong} differ; \
         {fragile} near-tie rows, {fragile_differ} differ (informative)",
        name("excluded")
    );
    report.custom(
        &name("excluded.near_ties"),
        "indexer selection (near-tie rows that differ, informative)",
        true,
        fragile_differ as f64,
    );
}

#[allow(clippy::too_many_arguments)]
fn check_sequence(
    backend: &mut VkBackend,
    reference: &RefModel,
    mode: &str,
    golden: &mut Golden,
    report: &mut Report,
    sequence: &str,
    conversation: u64,
) {
    let prefix = format!("{mode}.{sequence}");
    let tokens = golden.tokens(sequence);
    let t = tokens.len();
    let d = backend.desc().dim;
    let with_mtp = golden.has(&format!("{prefix}.mtp.context_hidden"));
    let cols: Vec<usize> = golden
        .i32("vocab_cols")
        .iter()
        .map(|c| *c as usize)
        .collect();
    let positions: Vec<usize> = if golden.has(&format!("{prefix}.logits_positions")) {
        let list = golden.i32(&format!("{prefix}.logits_positions"));
        list.iter().map(|p| *p as usize).collect()
    } else {
        (0..t).collect()
    };
    let golden_hidden = golden.f32(&format!("{prefix}.hidden"));

    backend.open(conversation).expect("open");
    backend.set_trace(true);
    let options = PassOptions {
        mtp_context: with_mtp,
    };
    let mut hidden = Vec::with_capacity(t * d);
    let mut mtp_context = Vec::new();
    let mut logsumexp = Vec::with_capacity(t);
    let mut top_ids = Vec::new();
    let mut top_logits = Vec::new();
    let mut logits_cols = Vec::new();
    let (mut kld_sum, mut kld_max, mut top1_differs) = (0f64, 0f64, 0usize);
    let mut last_top1 = 0u32;
    let (mut dispatches, mut submissions, mut subpasses) = (0u64, 0u64, 0u64);
    for (index, part) in tokens.chunks(CHUNK).enumerate() {
        let start = index * CHUNK;
        let out = backend
            .forward(&chain(conversation, start, part, true), &options)
            .expect("forward");
        dispatches += u64::from(backend.last.dispatches);
        submissions += u64::from(backend.last.submissions);
        subpasses += u64::from(backend.last.subpasses);
        for row in 0..part.len() {
            let position = start + row;
            hidden.extend_from_slice(out.hidden(row));
            if let Some(h) = out.mtp_hidden(row) {
                mtp_context.extend_from_slice(h);
            }
            let logits = out.logits(row).expect("logits were requested");
            logsumexp.push(log_sum_exp(logits) as f32);
            if position + 1 == t {
                last_top1 = top16(logits)[0] as u32;
            }
            if positions.contains(&position) {
                let top = top16(logits);
                top_ids.extend(top.iter().map(|id| *id as i32));
                top_logits.extend(top.iter().map(|id| logits[*id]));
                logits_cols.extend(cols.iter().map(|c| logits[*c]));
                let refl = reference.logits(&golden_hidden[position * d..(position + 1) * d]);
                let divergence = kld(&refl, logits);
                kld_sum += divergence;
                kld_max = kld_max.max(divergence);
                top1_differs += usize::from(top16(&refl)[0] != top[0]);
            }
        }
        commit_all(backend, part.len());
    }
    println!(
        "{prefix}: {subpasses} sub-passes, {dispatches} dispatches, {submissions} submissions"
    );
    let trace = backend.take_trace();
    backend.set_trace(false);

    for (key, values) in &trace.floats {
        let kind = key.split('.').next().unwrap_or_default();
        let name = format!("{prefix}.{key}");
        if !golden.has(&name) {
            continue;
        }
        let stage = if kind == "mtp" { "MTP" } else { stage_of(kind) };
        report.floats(&name, stage, values, &golden.f32(&name));
    }
    for (key, values) in &trace.ints {
        let name = format!("{prefix}.{key}");
        if key.starts_with("indexer_") || !golden.has(&name) {
            continue;
        }
        let stage = if key.starts_with("mtp.") {
            "MTP expert choice"
        } else {
            stage_of(key.split('.').next().unwrap_or_default())
        };
        report.ints(&name, stage, values, &golden.i32(&name));
    }
    let attention: Vec<usize> = backend
        .desc()
        .of_kind(SublayerKind::Attention)
        .map(|s| s.position)
        .collect();
    for p in attention {
        compare_indexer(golden, report, &prefix, p, &trace);
    }
    compare_state(
        backend,
        conversation,
        golden,
        report,
        &prefix,
        ["GDP state", "GDP conv window", "attention cache"],
    );
    report.floats(
        &format!("{prefix}.hidden"),
        "final hidden",
        &hidden,
        &golden_hidden,
    );
    let mut logits_check = |quantity: &str, mine: &[f32]| {
        let name = format!("{prefix}.{quantity}");
        let expected = golden.f32(&name);
        report.floats_with(
            &name,
            "logits",
            mine,
            &expected,
            backend_support::TOLERANCE,
            LOGIT_ABS,
        );
    };
    logits_check("logsumexp", &logsumexp);
    logits_check("logits_cols", &logits_cols);
    logits_check("top16_logits", &top_logits);
    let name = format!("{prefix}.top16_ids");
    report.ints(&name, "top-16 token IDs", &top_ids, &golden.i32(&name));
    let mean_kld = kld_sum / positions.len() as f64;
    report.custom(
        &format!("{prefix}.kld"),
        "mean KLD(golden || engine) per position",
        mean_kld <= MEAN_KLD,
        mean_kld,
    );
    report.custom(
        &format!("{prefix}.top1"),
        "top-1 token (positions that differ)",
        top1_differs == 0,
        top1_differs as f64,
    );
    println!("{prefix}: mean KLD {mean_kld:.3e}, max KLD {kld_max:.3e}");

    if with_mtp {
        let name = format!("{prefix}.mtp.context_hidden");
        report.floats(&name, "MTP", &mtp_context, &golden.f32(&name));
        let depth = backend.desc().mtp.expect("MTP block").depth;
        let draft = backend
            .mtp_draft(conversation, last_top1, depth)
            .expect("draft");
        let name = format!("{prefix}.mtp.draft_hidden");
        report.floats(&name, "MTP", &draft.hidden, &golden.f32(&name));
        let mut drafted = vec![last_top1 as i32];
        drafted.extend(draft.tokens.iter().map(|t| *t as i32));
        let name = format!("{prefix}.mtp.draft_tokens");
        report.ints(&name, "MTP draft tokens", &drafted, &golden.i32(&name));
    }
    backend.close(conversation).expect("close");

    let splits = golden.index["sequences"][sequence]["continuation_splits"].clone();
    for split in splits.as_array().expect("continuation_splits") {
        let mut bounds = vec![0usize];
        bounds.extend(
            split
                .as_array()
                .expect("split")
                .iter()
                .map(|v| v.as_u64().expect("split point") as usize),
        );
        bounds.push(t);
        let conversation = conversation + 1000;
        backend.open(conversation).expect("open");
        let mut resumed = Vec::with_capacity(t * d);
        for window in bounds.windows(2) {
            let (begin, end) = (window[0], window[1]);
            for (index, part) in tokens[begin..end].chunks(CONTINUATION_CHUNK).enumerate() {
                let start = begin + index * CONTINUATION_CHUNK;
                let out = backend
                    .forward(
                        &chain(conversation, start, part, false),
                        &PassOptions::default(),
                    )
                    .expect("forward");
                for row in 0..part.len() {
                    resumed.extend_from_slice(out.hidden(row));
                }
                commit_all(backend, part.len());
            }
            compare_state(
                backend,
                conversation,
                golden,
                report,
                &format!("{prefix}.at{end}"),
                [
                    "continuation state",
                    "continuation state",
                    "continuation state",
                ],
            );
        }
        backend.close(conversation).expect("close");
        let differing = resumed
            .iter()
            .zip(&hidden)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        report.custom(
            &format!("{prefix}.continuation{split}"),
            "continuation vs main run (values with different bits)",
            differing == 0 && resumed.len() == hidden.len(),
            differing as f64,
        );
        report.floats(
            &format!("{prefix}.continuation{split}.vs_golden"),
            "continuation vs golden",
            &resumed,
            &golden_hidden,
        );
    }
}

fn check_model(checkpoint: Checkpoint, test: &str) {
    let Some(dir) = checkpoint.dir() else {
        return;
    };
    let mut golden = Golden::open(checkpoint);
    let mut report = Report::default();
    let mut conversation = 0;
    for (mode, precision, weight_mode) in [
        ("fp8", Precision::exact(), WeightMode::Fp8),
        ("bf16", Precision::as_stored(), WeightMode::Bf16),
    ] {
        let started = Instant::now();
        let opts = VkOptions {
            load: LoadOptions {
                precision,
                ..LoadOptions::default()
            },
            max_context: 4096,
            // The golden files hold the output of the MTP block on its context rows.
            mtp_context_output: true,
            ..VkOptions::default()
        };
        let Some(mut backend) = backend_support::backend(checkpoint, test, opts) else {
            return;
        };
        let reference = RefModel::load(&dir, weight_mode).expect("reference model");
        println!(
            "{} {mode}: loaded in {:.2} s ({:.3} s expert reordering, {} experts)",
            checkpoint.name(),
            started.elapsed().as_secs_f64(),
            backend.model().report.expert_reorder_seconds,
            backend.model().report.experts,
        );
        for sequence in ["s3", "s8", "s64", "s2304"] {
            if !golden.has(&format!("{mode}.{sequence}.hidden")) {
                continue;
            }
            let started = Instant::now();
            conversation += 1;
            check_sequence(
                &mut backend,
                &reference,
                mode,
                &mut golden,
                &mut report,
                sequence,
                conversation,
            );
            println!(
                "{} {mode}.{sequence}: {:.2} s",
                checkpoint.name(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let unused = golden.unused();
    report.custom(
        "golden files without a comparison",
        "coverage (golden files not compared)",
        unused.is_empty(),
        unused.len() as f64,
    );
    if !unused.is_empty() {
        println!("golden files without a comparison: {unused:?}");
    }
    report.finish(checkpoint.name());
}

#[test]
fn tiny_matches_every_golden_file() {
    check_model(Checkpoint::Tiny, "tiny_matches_every_golden_file");
}

#[test]
fn tiny_x32_matches_every_golden_file() {
    check_model(Checkpoint::TinyX32, "tiny_x32_matches_every_golden_file");
}
