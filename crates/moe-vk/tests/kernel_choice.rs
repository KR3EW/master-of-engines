//! Kernel variants in the whole model: every variant with the order of the
//! standard kernels, chosen per kernel kind and row stage, gives the bits of
//! the standard kernels on both tiny checkpoints (every traced intermediate
//! value, hidden states, logits, MTP outputs and drafts), and the standard
//! run agrees with the golden values.
//!
//! A kernel generation with slices of the expert down-projection: every
//! expert block of the model gives the bits of its twin
//! (`moe_twin::variant::block_variant`) at every row stage, the run agrees
//! with the golden values within their tolerance, and every discrete
//! decision (experts, top-1, draft tokens) equals the standard run. The
//! experts of the tiny checkpoints have 64 inner units, so the generation of
//! the model (slices of 128) is the standard order there; the tests use
//! slices of 32 (the same kernels with another slice width).
//!
//! Needs a Vulkan device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; without them the tests skip themselves.

mod backend_support;

use backend_support::{Checkpoint, Golden};
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_twin::expert::ExpertWeights;
use moe_twin::variant::block_variant;
use moe_vk::backend::{Trace, VkBackend, VkOptions};
use moe_vk::kernel_choice::{KernelTuning, expert_catalogue};
use moe_vk::mathfn::same_bits;
use moe_vk::model::{LoadOptions, Precision};
use moe_vk::variant::dense::DenseVariant;

/// Rows per pass: every row stage several times, 64 rows in all.
const PARTS: [usize; 17] = [8, 4, 2, 1, 8, 1, 2, 4, 3, 5, 7, 6, 1, 2, 4, 2, 4];

fn chain(start: usize, tokens: &[u32]) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: true,
        })
        .collect()
}

/// Everything a run produced.
struct Run {
    trace: Trace,
    hidden: Vec<f32>,
    logits: Vec<Vec<f32>>,
    mtp_hidden: Vec<f32>,
    draft: (Vec<f32>, Vec<u32>),
}

fn run(b: &mut VkBackend, tokens: &[u32]) -> Run {
    run_in(b, tokens, &PARTS)
}

/// The same in passes of these numbers of rows.
fn run_in(b: &mut VkBackend, tokens: &[u32], parts: &[usize]) -> Run {
    let mtp = b.desc().mtp.is_some();
    let options = PassOptions { mtp_context: mtp };
    b.set_trace(true);
    b.open(1).unwrap();
    let mut at = 0;
    let (mut hidden, mut logits, mut mtp_hidden) = (Vec::new(), Vec::new(), Vec::new());
    for &size in parts {
        let rows = chain(at, &tokens[at..at + size]);
        let out = b.forward(&rows, &options).unwrap();
        for r in 0..out.rows() {
            hidden.extend_from_slice(out.hidden(r));
            logits.push(out.logits(r).unwrap().to_vec());
            if let Some(m) = out.mtp_hidden(r) {
                mtp_hidden.extend_from_slice(m);
            }
        }
        b.commit(&(0..size as u32).collect::<Vec<_>>()).unwrap();
        at += size;
    }
    assert_eq!(at, tokens.len());
    let draft = if mtp {
        let d = b.mtp_draft(1, tokens[0], 3).unwrap();
        (d.hidden, d.tokens)
    } else {
        (Vec::new(), Vec::new())
    };
    b.close(1).unwrap();
    let trace = b.take_trace();
    b.set_trace(false);
    Run {
        trace,
        hidden,
        logits,
        mtp_hidden,
        draft,
    }
}

/// Number of values that differ in their bits (a zero of either sign
/// counts as equal).
fn differing(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| !same_bits(**x, **y))
        .count()
}

fn compare(name: &str, want: &Run, got: &Run) -> Vec<String> {
    let mut bad = Vec::new();
    let check = |bad: &mut Vec<String>, what: String, a: &[f32], b: &[f32]| {
        if a.len() != b.len() {
            bad.push(format!(
                "{name}: {what}: {} against {} values",
                b.len(),
                a.len()
            ));
            return;
        }
        let n = differing(a, b);
        if n > 0 {
            bad.push(format!("{name}: {what}: {n} of {} values differ", a.len()));
        }
    };
    for (k, v) in &want.trace.floats {
        match got.trace.floats.get(k) {
            Some(g) => check(&mut bad, format!("trace {k}"), v, g),
            None => bad.push(format!("{name}: trace {k} missing")),
        }
    }
    for (k, v) in &want.trace.ints {
        if got.trace.ints.get(k) != Some(v) {
            bad.push(format!("{name}: trace {k} differs"));
        }
    }
    check(&mut bad, "hidden".into(), &want.hidden, &got.hidden);
    check(
        &mut bad,
        "logits".into(),
        &want.logits.concat(),
        &got.logits.concat(),
    );
    check(
        &mut bad,
        "mtp hidden".into(),
        &want.mtp_hidden,
        &got.mtp_hidden,
    );
    check(&mut bad, "draft hidden".into(), &want.draft.0, &got.draft.0);
    if want.draft.1 != got.draft.1 {
        bad.push(format!("{name}: draft tokens differ"));
    }
    bad
}

/// The tunings to check: every variant of the standard order alone (on
/// all row stages, the other kinds standard), the device profile, and a mix
/// that changes the variant from stage to stage.
fn tunings() -> Vec<KernelTuning> {
    let mut out = Vec::new();
    for (name, _) in expert_catalogue() {
        let t = KernelTuning::uniform(name, "std", "std");
        if name != "std" && t.check(None).is_ok_and(|g| g.is_standard()) {
            out.push(t);
        }
    }
    for (name, v) in DenseVariant::catalogue() {
        // The bitfield decoder needs integer weights (the tiny checkpoints
        // are FP8): `bitfield_products_give_the_standard_bits_*`.
        if name != "std"
            && v.same_bits_as_standard()
            && !matches!(v, DenseVariant::Tile { bfe: true, .. })
        {
            out.push(KernelTuning::uniform("std", name, name));
        }
    }
    let s = |v: [&str; 4]| v.map(str::to_string);
    out.push(KernelTuning {
        name: "mixed stages".into(),
        expert: s(["up-lds-table", "down-word", "down-unroll8", "mirror"]),
        dense: s(["tile-word", "tile", "tile-shuffle", "tile2"]),
        gdp: s(["tile-rowvec", "mirror-word", "tile4", "tile-word"]),
        dense_by_form: Default::default(),
        declared: None,
        fast: Default::default(),
    });
    out.push(KernelTuning::radeon_8060s_standard_order());
    // Products by form (the trunk of the tiny checkpoints is FP8).
    let mut by_form = KernelTuning::radeon_8060s_standard_order();
    by_form.name = "by form".into();
    by_form.dense_by_form.insert(
        "fp8-e8m0/*".into(),
        s(["tile4", "tile-rowvec", "tile2", "tile-word"]),
    );
    out.push(by_form);
    out
}

fn top1(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best
}

fn log_sum_exp(logits: &[f32]) -> f64 {
    let peak = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
    peak + logits
        .iter()
        .map(|v| (*v as f64 - peak).exp())
        .sum::<f64>()
        .ln()
}

/// The standard run against the golden values: top-1 and the log of the
/// partition sum of every position, and the final hidden states.
fn against_golden(checkpoint: Checkpoint, base: &Run) {
    let mut g = Golden::open(checkpoint);
    let ids = g.i32("fp8.s64.top16_ids");
    let lse = g.f32("fp8.s64.logsumexp");
    let hidden = g.f32("fp8.s64.hidden");
    for (p, l) in base.logits.iter().enumerate() {
        assert_eq!(top1(l) as i32, ids[p * 16], "top-1 at {p}");
        let d = (log_sum_exp(l) - f64::from(lse[p])).abs();
        assert!(d <= 1e-3, "log-sum-exp at {p}: {d:.3e}");
    }
    let rms =
        (hidden.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / hidden.len() as f64).sqrt();
    let worst = hidden
        .iter()
        .zip(&base.hidden)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max);
    assert!(worst <= 2e-4 * rms, "hidden: {worst:.3e} of rms {rms:.3e}");
    println!(
        "{}: standard run against golden: top-1 64/64, hidden {:.2e} of rms",
        checkpoint.name(),
        worst / rms
    );
}

/// The tuning with one rounding per weight in its products ([`moe_vk::fuse`]).
fn with_fma(mut t: KernelTuning) -> KernelTuning {
    t.fast.insert("mul_add".into(), "fma".into());
    t
}

/// The set-up of these tests with one tuning.
fn options(tuning: KernelTuning) -> VkOptions {
    VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(tuning),
        ..VkOptions::default()
    }
}

fn check_checkpoint(checkpoint: Checkpoint, fma: bool) {
    let test = "variants_of_the_standard_order_give_its_bits";
    let choice = |t: KernelTuning| if fma { with_fma(t) } else { t };
    let tokens = Golden::open(checkpoint).tokens("s64");
    assert_eq!(tokens.len(), 64);
    let (mut plain, mut switched) = (None, None);
    if fma {
        let opts = options(KernelTuning::standard());
        let Some(mut b) = backend_support::backend(checkpoint, test, opts) else {
            return;
        };
        let first = run(&mut b, &tokens);
        // The names of the pipelines stay, the modules do not: a change while the model is open
        // has to give the bits of an opening with the switch, and back those from before.
        b.set_kernel_tuning(with_fma(KernelTuning::standard()))
            .unwrap();
        switched = Some(run(&mut b, &tokens));
        b.set_kernel_tuning(KernelTuning::standard()).unwrap();
        let back = compare("back without fma", &first, &run(&mut b, &tokens));
        assert!(back.is_empty(), "{back:#?}");
        plain = Some(first);
    }
    let opts = options(choice(KernelTuning::standard()));
    let Some(mut b) = backend_support::backend(checkpoint, test, opts) else {
        return;
    };
    let base = run(&mut b, &tokens);
    against_golden(checkpoint, &base);
    if let Some(switched) = switched {
        let bad = compare("fma switched on later", &base, &switched);
        assert!(bad.is_empty(), "{bad:#?}");
    }
    // Row by row, in every layer: what a layer adds can be so small that the sum hides a
    // difference, so equal hidden states say little.
    let single = run_in(&mut b, &tokens, &[1; 64]);
    let bad = compare("row by row", &base, &single);
    assert!(bad.is_empty(), "{bad:#?}");
    if let Some(plain) = plain {
        // Another rounding, so other bits: the switch is on.
        let n = differing(&plain.hidden, &base.hidden);
        println!(
            "{}: fma changes {n} of {} values",
            checkpoint.name(),
            base.hidden.len()
        );
        assert!(n > 0);
    }
    let mut failures = Vec::new();
    let limits = b.gpu().caps().limits();
    for t in tunings().into_iter().map(choice) {
        if let Some(unmet) = t.unmet(&limits) {
            // The device lacks what the choice needs: refused, never run.
            let e = b.set_kernel_tuning(t.clone()).unwrap_err();
            assert!(e.to_string().contains("cannot run on this device"), "{e}");
            println!("{}: {:<40} refused ({unmet})", checkpoint.name(), t.name);
            continue;
        }
        b.set_kernel_tuning(t.clone()).unwrap();
        assert!(b.kernel_generations().is_standard());
        let before = b.gpu().pipeline_count();
        let got = run(&mut b, &tokens);
        // Every variant alone runs at least one kernel no earlier one ran
        // (the mixes at the end reuse them).
        assert!(
            !t.name.starts_with("uniform") || b.gpu().pipeline_count() > before,
            "{}: no new kernel",
            t.name
        );
        let bad = compare(&t.name, &base, &got);
        println!(
            "{}: {:<40} {}",
            checkpoint.name(),
            t.name,
            if bad.is_empty() {
                "bit-identical to the standard run".to_string()
            } else {
                format!("{} mismatches", bad.len())
            }
        );
        failures.extend(bad);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn variants_of_the_standard_order_give_its_bits_on_tiny() {
    check_checkpoint(Checkpoint::Tiny, false);
}

/// One rounding per weight: other bits than the standard, the same in every kernel, at every
/// number of rows, and as near to the golden values.
#[test]
fn fused_products_give_the_same_bits_in_every_kernel_on_tiny() {
    check_checkpoint(Checkpoint::Tiny, true);
}

/// The comparison above notices a product that keeps its two roundings: in every form the
/// device can run, the products of the trunk or of the experts are left out on purpose, and the
/// kernel of two products alone, which was forgotten once.
#[test]
fn a_product_that_was_forgotten_is_seen_on_tiny() {
    let test = "a_product_that_was_forgotten_is_seen";
    let checkpoint = Checkpoint::Tiny;
    let tokens = Golden::open(checkpoint).tokens("s64");
    let standard = with_fma(KernelTuning::standard());
    let opts = options(standard.clone());
    let Some(mut b) = backend_support::backend(checkpoint, test, opts) else {
        return;
    };
    let want = run(&mut b, &tokens);
    let limits = b.gpu().caps().limits();
    drop(b);
    let mut cases = vec![
        (standard.clone(), "trunk-dual/"),
        (standard.clone(), "trunk-prod/"),
        (standard, "expert-"),
    ];
    for t in tunings().into_iter().map(with_fma) {
        if t.unmet(&limits).is_none() {
            let experts = t.expert != KernelTuning::standard().expert;
            cases.push((t, if experts { "expert-" } else { "trunk-prod/" }));
        }
    }
    for (t, part) in cases {
        let name = format!("{} without {part}", t.name);
        moe_vk::fuse::forget(Some(part));
        let mut b = backend_support::backend(checkpoint, test, options(t)).unwrap();
        let got = run(&mut b, &tokens);
        let left = moe_vk::fuse::forget(None);
        let bad = compare(&name, &want, &got);
        println!(
            "tiny: {name}: {left} kernels left out, {} mismatches",
            bad.len()
        );
        assert!(left > 0, "{name}: nothing was left out");
        assert!(!bad.is_empty(), "{name}: not seen");
    }
}

#[test]
fn variants_of_the_standard_order_give_its_bits_on_tiny_x32() {
    check_checkpoint(Checkpoint::TinyX32, false);
}

/// The generation with slices of 32 columns, its ingredients varied over the
/// row stages, with the device profile of the products.
fn slices_32() -> KernelTuning {
    let s = |v: [&str; 4]| v.map(str::to_string);
    KernelTuning {
        name: "slices of 32".into(),
        expert: s([
            "down-slice32",
            "lds-word+slice32-word",
            "down-slice32",
            "lds-word+slice32-word",
        ]),
        dense: s(["std", "mirror-word", "tile4", "tile-rowvec"]),
        gdp: s(["std", "mirror", "tile", "tile-rowvec"]),
        dense_by_form: Default::default(),
        declared: None,
        fast: Default::default(),
    }
}

/// One pass of `rows` rows of a fresh conversation, traced; then every
/// expert block of the model against its twin.
fn twin_check(b: &mut VkBackend, tokens: &[u32], rows: usize) -> usize {
    let mtp = b.desc().mtp.is_some();
    b.set_trace(true);
    b.open(2).unwrap();
    let req: Vec<RowRequest> = chain(0, &tokens[..rows])
        .into_iter()
        .map(|mut r| {
            r.row.conversation = 2;
            r
        })
        .collect();
    b.forward(&req, &PassOptions { mtp_context: mtp }).unwrap();
    let trace = b.take_trace();
    b.commit(&[]).unwrap();
    let shape = b.model().moe.experts_shape();
    let order = b
        .kernel_tuning()
        .expert_at(rows.next_power_of_two() as u32)
        .unwrap()
        .order(shape);
    let mut positions: Vec<usize> = trace
        .floats
        .keys()
        .filter_map(|k| k.strip_prefix("experts_in.")?.parse().ok())
        .collect();
    positions.sort_unstable();
    let l = shape.latent as usize;
    let mut values = 0;
    for (i, q) in positions.iter().enumerate() {
        let (chosen, weights) = b.router_choice(i, rows as u32).unwrap();
        // The chosen experts only, numbered in order of appearance.
        let mut ids: Vec<u32> = Vec::new();
        let sel: Vec<u32> = chosen
            .iter()
            .map(|e| match ids.iter().position(|x| x == e) {
                Some(p) => p as u32,
                None => {
                    ids.push(*e);
                    ids.len() as u32 - 1
                }
            })
            .collect();
        let layout = b.model().expert_layout;
        let experts: Vec<ExpertWeights> = ids
            .iter()
            .map(|e| {
                let mut rec = b.expert_record(i, *e).unwrap();
                moe_vk::model::from_layout(shape, layout, &mut rec);
                ExpertWeights::from_record(shape, &rec).unwrap()
            })
            .collect();
        let x = &trace.floats[&format!("experts_in.{q}")];
        let y = &trace.floats[&format!("experts_out.{q}")];
        assert_eq!(x.len(), rows * l);
        let want = block_variant(&experts, x, &sel, &weights, rows, order);
        let bad = differing(&want, y);
        assert_eq!(
            bad,
            0,
            "rows {rows}, expert block {q}: {bad} of {} values differ from the twin",
            want.len()
        );
        values += want.len();
    }
    b.close(2).unwrap();
    b.set_trace(false);
    values
}

fn check_generation(checkpoint: Checkpoint) {
    let test = "a_generation_with_slices";
    let opts = VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(KernelTuning::standard()),
        any_expert_generation: true,
        ..VkOptions::default()
    };
    let Some(mut b) = backend_support::backend(checkpoint, test, opts) else {
        return;
    };
    let tokens = Golden::open(checkpoint).tokens("s64");
    let base = run(&mut b, &tokens);
    b.set_kernel_tuning(slices_32()).unwrap();
    assert_eq!(b.kernel_generations().expert, "G-slice-32");
    let report = b.kernel_report();
    // The prefill path has the expert kernels of the slice generations.
    assert_eq!(
        report["prefill_path"].as_str().unwrap(),
        "same order as the write path",
        "{report}"
    );
    // Every expert block against its twin, every row stage.
    let mut values = 0;
    for rows in [1, 2, 3, 4, 8] {
        values += twin_check(&mut b, &tokens, rows);
    }
    // The whole run: golden values within their tolerance, the decisions of
    // the standard run.
    let got = run(&mut b, &tokens);
    against_golden(checkpoint, &got);
    for (k, v) in &base.trace.ints {
        assert_eq!(
            got.trace.ints.get(k),
            Some(v),
            "{k} differs from the standard run"
        );
    }
    for (p, (a, g)) in base.logits.iter().zip(&got.logits).enumerate() {
        assert_eq!(top1(a), top1(g), "top-1 at {p}");
    }
    assert_eq!(base.draft.1, got.draft.1, "draft tokens");
    let differ = differing(&base.hidden, &got.hidden);
    println!(
        "{}: G-slice-32: {values} expert outputs bit-identical to the twin; experts, top-1 and drafts as in the standard run; {differ} of {} hidden values differ from it",
        checkpoint.name(),
        base.hidden.len()
    );
}

#[test]
fn a_generation_with_slices_matches_its_twin_on_tiny() {
    check_generation(Checkpoint::Tiny);
}

#[test]
fn a_generation_with_slices_matches_its_twin_on_tiny_x32() {
    check_generation(Checkpoint::TinyX32);
}

/// The generation of the model (T64 up-projection, slices of 128) in the real widths: every
/// expert block of a synthetic checkpoint with the real shapes (written by
/// the `nano_synth` example; its directory in `MOE_NANO_SYNTH_DIR`) gives
/// the bits of its twin at every row stage. Skips without the directory.
#[test]
fn slices_of_128_match_the_twin_in_the_real_widths() {
    let Some(dir) = std::env::var_os("MOE_NANO_SYNTH_DIR").filter(|d| !d.is_empty()) else {
        eprintln!(
            "SKIP slices_of_128_match_the_twin_in_the_real_widths: MOE_NANO_SYNTH_DIR is not set"
        );
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let tuning = KernelTuning::from_json(&serde_json::json!({
        "moe_kernel_tuning": 1,
        "name": "G-slice-128",
        "expert": {"*": "t64+dg2"},
        "generation": {"expert": "G-slice-128"}
    }))
    .unwrap();
    let opts = VkOptions {
        max_pass_rows: 8,
        max_conversations: 2,
        max_checkpoints: 1,
        max_context: 2048,
        kernels: Some(tuning),
        ..VkOptions::default()
    };
    let mut gpu = match moe_vk::Gpu::new(opts.device.clone()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no usable Vulkan device ({e})");
            return;
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    let mut kernels = moe_vk::Kernels::new(Some(cache));
    let load = moe_vk::model::LoadOptions {
        expert_layout: opts.kernels.as_ref().unwrap().expert_layout().unwrap(),
        ..opts.load.clone()
    };
    let model = moe_vk::model::DeviceModel::load(&mut gpu, &mut kernels, &dir, &load)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut b = VkBackend::with_model(gpu, kernels, model, opts).unwrap();
    assert_eq!(b.kernel_generations().expert, "G-slice-128");
    let vocab = b.desc().vocab as u64;
    let tokens: Vec<u32> = (0..8u64)
        .map(|i| ((i * 2_654_435_761 + 12_345) % vocab) as u32)
        .collect();
    let mut values = 0;
    for rows in [1, 2, 3, 4, 8] {
        values += twin_check(&mut b, &tokens, rows);
    }
    println!("G-slice-128, real widths: {values} expert outputs bit-identical to the twin");
}

/// The T64 layout and up-projection on the tiny checkpoints (experts of 64
/// inner units: one tile, and the slices of 128 are the whole down
/// projection, so the order is the standard one): every expert block equals
/// its twin, the run gives the bits of the standard run, prompts go through
/// the write path.
fn check_t64(checkpoint: Checkpoint, experts: [&str; 4]) {
    let test = "the_t64_layout";
    let s = |v: [&str; 4]| v.map(str::to_string);
    let tuning = KernelTuning {
        name: "t64".into(),
        expert: s(experts),
        dense: s(["std", "mirror-word", "tile4", "tile-rowvec"]),
        gdp: s(["std", "mirror", "tile", "tile-rowvec"]),
        dense_by_form: Default::default(),
        declared: None,
        fast: Default::default(),
    };
    let opts = |k: KernelTuning| VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(k),
        ..VkOptions::default()
    };
    let Some(mut std_b) =
        backend_support::backend(checkpoint, test, opts(KernelTuning::standard()))
    else {
        return;
    };
    let tokens = Golden::open(checkpoint).tokens("s64");
    let base = run(&mut std_b, &tokens);
    drop(std_b);
    let mut b = backend_support::backend(checkpoint, test, opts(tuning)).unwrap();
    assert_ne!(b.model().expert_layout, moe_twin::variant2::Layout::STD);
    // The prefill path reads the T64 layout.
    assert_eq!(
        b.kernel_report()["prefill_path"].as_str().unwrap(),
        "same order as the write path"
    );
    let mut values = 0;
    for rows in [1, 2, 3, 4, 8] {
        values += twin_check(&mut b, &tokens, rows);
    }
    let got = run(&mut b, &tokens);
    let bad = compare("t64", &base, &got);
    assert!(bad.is_empty(), "{bad:#?}");
    println!(
        "{}: {:?}: {values} expert outputs bit-identical to the twin; the run bit-identical to the standard run",
        checkpoint.name(),
        experts
    );
}

#[test]
fn the_t64_layout_matches_its_twin_on_tiny() {
    check_t64(Checkpoint::Tiny, ["t64-x", "t64", "t64-pf", "t64"]);
    check_t64(Checkpoint::Tiny, ["t64+dg2"; 4]);
}

#[test]
fn the_t64_layout_matches_its_twin_on_tiny_x32() {
    check_t64(Checkpoint::TinyX32, ["t64-x", "t64", "t64-pf", "t64"]);
    check_t64(Checkpoint::TinyX32, ["t64+dg2"; 4]);
}

/// GPU timestamps between the parts of a pass change no bit, and every part
/// of the tiny model gets time.
#[test]
fn gpu_timestamps_change_nothing_and_cover_the_parts() {
    let test = "gpu_timestamps_change_nothing_and_cover_the_parts";
    let opts = |ts: bool| VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(KernelTuning::standard()),
        gpu_timestamps: ts,
        ..VkOptions::default()
    };
    let Some(mut plain) = backend_support::backend(Checkpoint::Tiny, test, opts(false)) else {
        return;
    };
    let tokens = Golden::open(Checkpoint::Tiny).tokens("s64");
    let base = run(&mut plain, &tokens);
    assert!(plain.last.gpu_seconds.is_empty());
    drop(plain);
    let mut b = backend_support::backend(Checkpoint::Tiny, test, opts(true)).unwrap();
    let got = run(&mut b, &tokens);
    let bad = compare("timestamps", &base, &got);
    assert!(bad.is_empty(), "{bad:#?}");
    b.open(3).unwrap();
    b.forward(
        &chain(0, &tokens[..4])
            .into_iter()
            .map(|mut r| {
                r.row.conversation = 3;
                r
            })
            .collect::<Vec<_>>(),
        &PassOptions { mtp_context: true },
    )
    .unwrap();
    let g = b.last.gpu_seconds.clone();
    for part in [
        "experts",
        "moe_other",
        "gdp",
        "dense_ffn",
        "attention",
        "head",
        "mtp",
        "rows4/experts",
    ] {
        assert!(g.get(part).is_some_and(|s| *s > 0.0), "{part}: {g:?}");
    }
    println!("GPU seconds of a pass of 4 rows: {g:?}");
}

/// Timestamps at every change of the kind of kernel inside a part change no
/// bit, and the stages of the tiny model get their time under finer keys.
#[test]
fn fine_gpu_timestamps_change_nothing_and_name_the_stages() {
    let test = "fine_gpu_timestamps_change_nothing_and_name_the_stages";
    let opts = |ts: bool| VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(KernelTuning::standard()),
        gpu_timestamps: ts,
        ..VkOptions::default()
    };
    let Some(mut plain) = backend_support::backend(Checkpoint::Tiny, test, opts(false)) else {
        return;
    };
    let tokens = Golden::open(Checkpoint::Tiny).tokens("s64");
    let base = run(&mut plain, &tokens);
    drop(plain);
    let mut b = backend_support::backend(Checkpoint::Tiny, test, opts(true)).unwrap();
    // Switched on a backend that ran: the programs are recorded again.
    let coarse = run(&mut b, &tokens);
    assert!(compare("coarse", &base, &coarse).is_empty());
    b.set_gpu_timestamps_fine(true).unwrap();
    let got = run(&mut b, &tokens);
    let bad = compare("fine timestamps", &base, &got);
    assert!(bad.is_empty(), "{bad:#?}");
    b.open(3).unwrap();
    b.forward(
        &chain(0, &tokens[..4])
            .into_iter()
            .map(|mut r| {
                r.row.conversation = 3;
                r
            })
            .collect::<Vec<_>>(),
        &PassOptions { mtp_context: true },
    )
    .unwrap();
    let g = b.last.gpu_seconds.clone();
    // The stages get their keys on every device; their times only where the
    // device has timestamps (the coarse test checks that).
    for part in [
        "gdp:projections",
        "gdp:state",
        "gdp:output",
        "attention:projections",
        "attention:gather",
        "attention:chunk",
        "attention:sum",
        "attention:wo",
        "moe_other:pre",
        "moe_other:router",
        "moe_other:shared_w1",
        "moe_other:mix",
        "moe_other:up_w2",
        "experts:up",
        "experts:down",
        "dense_ffn:w1",
        "dense_ffn:w2",
        "head:logits",
        "mtp",
        "rows4/gdp:state",
    ] {
        assert!(g.contains_key(part), "{part}: {g:?}");
    }
    let timed = g.values().any(|s| *s > 0.0);
    for part in ["gdp:projections", "attention:chunk", "experts:up"] {
        assert!(!timed || g[part] > 0.0, "{part}: {g:?}");
    }
    println!("GPU seconds of a pass of 4 rows by stage: {g:?}");
}

/// The faster small kernels of the trunk (read, paired read, mix, router, GDP
/// state step) give the bits of the kernels of their keys in a whole run,
/// at every row stage, with and without the slices of a generation.
fn check_plain_trunk(checkpoint: Checkpoint) {
    let test = "fast_trunk_kernels_give_the_bits_of_the_plain_ones";
    for tuning in [
        KernelTuning::standard(),
        KernelTuning::uniform("t64+dg2", "std", "std"),
    ] {
        let opts = || VkOptions {
            load: LoadOptions {
                precision: Precision::exact(),
                ..LoadOptions::default()
            },
            max_pass_rows: 64,
            kernels: Some(tuning.clone()),
            any_expert_generation: true,
            ..VkOptions::default()
        };
        let tokens = Golden::open(checkpoint).tokens("s64");
        let Some(mut plain) = backend_support::backend_with(checkpoint, test, opts(), true) else {
            return;
        };
        let want = run(&mut plain, &tokens);
        drop(plain);
        let mut fast = backend_support::backend_with(checkpoint, test, opts(), false).unwrap();
        let got = run(&mut fast, &tokens);
        let bad = compare(&tuning.name, &want, &got);
        assert!(bad.is_empty(), "{}: {bad:#?}", checkpoint.name());
    }
}

#[test]
fn fast_trunk_kernels_give_the_bits_of_the_plain_ones_on_tiny() {
    check_plain_trunk(Checkpoint::Tiny);
}

#[test]
fn fast_trunk_kernels_give_the_bits_of_the_plain_ones_on_tiny_x32() {
    check_plain_trunk(Checkpoint::TinyX32);
}

/// The kernels a tuning names in `fast` (router with the grouping by all
/// lanes, attention kernel with the key read once, gather with the lanes
/// across a record) give the bits of the standard kernels in a whole run, at
/// every row stage, alone and together, with and without the slices of a
/// generation.
fn check_fast_by_name(checkpoint: Checkpoint) {
    let test = "fast_kernels_by_name_give_the_standard_bits";
    let tokens = Golden::open(checkpoint).tokens("s64");
    for base in [
        KernelTuning::standard(),
        KernelTuning::uniform("t64+dg2", "std", "std"),
    ] {
        let opts = |k: KernelTuning| VkOptions {
            load: LoadOptions {
                precision: Precision::exact(),
                ..LoadOptions::default()
            },
            max_pass_rows: 64,
            kernels: Some(k),
            any_expert_generation: true,
            ..VkOptions::default()
        };
        let Some(mut std) = backend_support::backend(checkpoint, test, opts(base.clone())) else {
            return;
        };
        let limits = std.gpu().caps().limits();
        let want = run(&mut std, &tokens);
        drop(std);
        let all: &[(&str, &str)] = &[
            ("router", "group"),
            ("attn_chunk", "kloop"),
            ("attn_gather", "wide4"),
        ];
        let sets: [&[(&str, &str)]; 5] = [
            &all[0..1],
            &all[1..2],
            &all[2..3],
            &[("attn_gather", "wide16")],
            all,
        ];
        for names in sets {
            let mut t = base.clone();
            t.name = format!("{} + {names:?}", base.name);
            t.fast = names
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            if let Some(unmet) = t.unmet(&limits) {
                println!(
                    "{}: {:<60} not on this device ({unmet})",
                    checkpoint.name(),
                    t.name
                );
                continue;
            }
            let mut fast = backend_support::backend(checkpoint, test, opts(t.clone())).unwrap();
            assert_eq!(fast.kernel_tuning().fast, t.fast);
            let got = run(&mut fast, &tokens);
            let bad = compare(&t.name, &want, &got);
            println!(
                "{}: {:<60} {} pipelines, {}",
                checkpoint.name(),
                t.name,
                fast.gpu().pipeline_count(),
                if bad.is_empty() {
                    "bit-identical"
                } else {
                    "MISMATCH"
                }
            );
            assert!(bad.is_empty(), "{}: {bad:#?}", checkpoint.name());
        }
    }
}

#[test]
fn fast_kernels_by_name_give_the_standard_bits_on_tiny() {
    check_fast_by_name(Checkpoint::Tiny);
}

#[test]
fn fast_kernels_by_name_give_the_standard_bits_on_tiny_x32() {
    check_fast_by_name(Checkpoint::TinyX32);
}

/// The bitfield decoder and subgroups of 32 lanes in the products give the
/// bits of the standard kernels in a whole run with integer weights (the
/// recipe `fast-v0`), with the epilogues of every product of the model.
fn check_bfe(checkpoint: Checkpoint) {
    let test = "bitfield_products_give_the_standard_bits";
    let s = |v: [&str; 4]| v.map(str::to_string);
    let opts = |kernels: KernelTuning| VkOptions {
        load: LoadOptions {
            precision: Precision {
                name: "fast-v0".into(),
                classes: Vec::new(),
            },
            recipe: moe_pack::Recipe::builtin("fast-v0"),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        kernels: Some(kernels),
        ..VkOptions::default()
    };
    let tokens = Golden::open(checkpoint).tokens("s64");
    let Some(mut b) = backend_support::backend(checkpoint, test, opts(KernelTuning::standard()))
    else {
        return;
    };
    let want = run(&mut b, &tokens);
    let mut failures = Vec::new();
    for (name, dense) in [
        (
            "bfe",
            s(["mirror-bfe", "tile2-bfe", "tile4-bfe", "rowvec-g4-bfe"]),
        ),
        (
            "bfe-w32",
            s([
                "mirror-bfe@w32",
                "tile2-bfe@w32",
                "tile-rowvec-bfe@w32",
                "rowvec-g4-bfe@w32",
            ]),
        ),
    ] {
        let mut t = KernelTuning::standard();
        t.name = name.into();
        t.dense = dense.clone();
        t.gdp = dense.clone();
        t.dense_by_form.insert(
            "i5-e4m4/*".into(),
            s(["tile4-bfe", "mirror-bfe", "tile2-bfe", "tile-rowvec-bfe"]),
        );
        b.set_kernel_tuning(t).unwrap();
        let got = run(&mut b, &tokens);
        failures.extend(compare(name, &want, &got));
    }
    assert!(failures.is_empty(), "{}: {failures:#?}", checkpoint.name());
}

#[test]
fn bitfield_products_give_the_standard_bits_on_tiny() {
    check_bfe(Checkpoint::Tiny);
}

#[test]
fn bitfield_products_give_the_standard_bits_on_tiny_x32() {
    check_bfe(Checkpoint::TinyX32);
}
