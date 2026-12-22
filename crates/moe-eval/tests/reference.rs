//! The comparison with the reference backend on the tiny checkpoints (feature `reference`).
//!
//! Needs `MOE_TINY_MODEL_DIR` (the published tiny checkpoint with its `tekken.json`);
//! `tiny-x32` is derived from it. Without the variable every test returns early with a note.
//! The numbers say nothing about the real model (random weights); the tests check the whole
//! path: identical weights give exactly zero on both paths, lossy recipes give small finite
//! deviations, the result does not depend on threads, interruptions or reference packs, and
//! the manifest fits into a leaderboard result that the repository's validator accepts.

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Checkpoint, corpus_dir, scratch};
use moe_eval::SampleChooser;
use moe_eval::corpus::{Tokenizer, load_corpus};
use moe_eval::draft::{DraftSettings, DriverWriter};
use moe_eval::manifest::AccuracyManifest;
use moe_eval::pack::Encoding;
use moe_eval::reference::{WeightSpec, load_side};
use moe_eval::run::{ChooserSpec, Common, CompareArgs, PackArgs, Paths, compare, reference_pack};
use moe_eval::tekken::TekkenTokenizer;
use moe_eval::write::{Chooser, StepWriter, WriteConfig, Writer, compare_write, prompts_from};
use sha2::{Digest, Sha256};

fn quiet() -> impl FnMut(&str) {
    |_line: &str| {}
}

/// Settings that give at least 1,024 positions on both paths (the leaderboard's minimum)
/// with the small set: 12 texts of 128 tokens, 96 written tokens after 64.
fn leaderboard_common(model: PathBuf, id: &str) -> Common {
    let mut common = Common::new(model, corpus_dir());
    common.model_id = id.to_string();
    common.max_tokens = Some(128);
    common.prompt_tokens = 64;
    common.new_tokens = 96;
    common
}

/// Smaller settings for the tests that compare runs with each other.
fn small_common(model: PathBuf) -> Common {
    let mut common = Common::new(model, corpus_dir());
    common.model_id = String::from("tiny");
    common.max_tokens = Some(40);
    common.prompt_tokens = 24;
    common.new_tokens = 12;
    common
}

fn compare_args(common: Common, candidate: &str, out: PathBuf) -> CompareArgs {
    CompareArgs {
        common,
        reference: String::from("exact"),
        candidate: candidate.to_string(),
        reference_pack: None,
        write_pack: None,
        draft: DraftSettings::default(),
        out,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn tiny_x32_is_derived_like_the_reference_tests_derive_it() {
    let Some(dir) = Checkpoint::TinyX32.dir() else {
        return;
    };
    if std::env::var_os("MOE_TINY_X32_MODEL_DIR").is_some() {
        return;
    }
    let bytes = std::fs::read(dir.join("consolidated.safetensors")).expect("tiny-x32");
    assert_eq!(sha256_hex(&bytes), common::TINY_X32_SHA256);
}

#[test]
fn chats_are_encoded_with_the_prompt_format() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let set = load_corpus(&corpus_dir(), "small").expect("corpus");
    let neutral = TekkenTokenizer::from_file(&dir.join("tekken.json"), true).expect("tekken");
    let chat = TekkenTokenizer::from_file(&dir.join("tekken.json"), true)
        .expect("tekken")
        .with_chat_template(true)
        .expect("v15");
    assert!(chat.id().ends_with(":chat=v15"));
    assert!(!neutral.id().contains("chat"));
    let special = |name: &str| chat.tekken().special_id(name).expect(name);
    let (bos, eos, inst, end_inst, system) = (
        special("<s>"),
        special("</s>"),
        special("[INST]"),
        special("[/INST]"),
        special("[SYSTEM_PROMPT]"),
    );
    let mut chats = 0;
    for text in &set.texts {
        let with = chat.encode_text(text).expect("encode");
        let without = neutral.encode_text(text).expect("encode");
        if text.format != "chat" {
            assert_eq!(with, without, "{}", text.id);
            continue;
        }
        chats += 1;
        assert_eq!(with[0], bos);
        assert_eq!(with[1], system, "{}: system prompt first", text.id);
        assert_eq!(with.iter().filter(|&&t| t == bos).count(), 1);
        let opened = with.iter().filter(|&&t| t == inst).count();
        assert!(opened >= 2, "{}", text.id);
        assert_eq!(opened, with.iter().filter(|&&t| t == end_inst).count());
        // Every assistant turn ends with `</s>`, the last one included.
        assert_eq!(with.last(), Some(&eos), "{}", text.id);
        assert!(!without.contains(&inst));
    }
    assert_eq!(chats, 2);
}

/// Every proposal is the true continuation, so drafts are accepted and rounds deliver
/// several tokens: the bundles the engine writes in.
struct Oracle {
    texts: Vec<Vec<u32>>,
}

impl moe_draft::DraftSource for Oracle {
    fn name(&self) -> &str {
        "oracle"
    }

    fn propose(
        &mut self,
        _conversation: u64,
        history: &[u32],
        max_len: usize,
        out: &mut moe_draft::Proposal,
    ) {
        if let Some(text) = self
            .texts
            .iter()
            .find(|t| t.len() > history.len() && t.starts_with(history))
        {
            for &token in text[history.len()..].iter().take(max_len) {
                out.push_chain(token, 0.95);
            }
        }
    }
}

#[test]
fn bundles_with_accepted_drafts_write_the_reference_text_exactly() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = checkpoint.dir() else {
            return;
        };
        let set = load_corpus(&corpus_dir(), "small").expect("corpus");
        let tokenizer = TekkenTokenizer::from_file(&dir.join("tekken.json"), true)
            .expect("tekken")
            .with_chat_template(true)
            .expect("v15");
        let texts = set.tokenize(&tokenizer, Some(48)).expect("tokens");
        let prompts = prompts_from(&texts, 24);
        let config = WriteConfig {
            new_tokens: 24,
            bootstrap: None,
            ..WriteConfig::default()
        };
        for chooser in [SampleChooser::greedy(), SampleChooser::vendor(11)] {
            // The texts the reference and the lossy candidate write freely, for the oracles.
            let exact = WeightSpec::parse("exact").expect("exact");
            let fast = WeightSpec::parse("fast-v0").expect("fast-v0");
            let free_texts = |spec: &WeightSpec| -> Vec<Vec<u32>> {
                let mut writer = StepWriter::new(
                    load_side(&dir, spec).expect("load").backend,
                    chooser.clone(),
                );
                prompts
                    .iter()
                    .map(|prompt| {
                        writer.start(&prompt.tokens).expect("start");
                        let mut text = prompt.tokens.clone();
                        let (mut tokens, mut rows) = (Vec::new(), Vec::new());
                        while text.len() < prompt.tokens.len() + config.new_tokens {
                            tokens.clear();
                            writer.round(1, &mut tokens, &mut rows).expect("round");
                            text.extend_from_slice(&tokens);
                        }
                        text
                    })
                    .collect()
            };
            let oracle_texts = free_texts(&exact);
            let own_texts = free_texts(&fast);
            let mut step = StepWriter::new(
                load_side(&dir, &exact).expect("load").backend,
                chooser.clone(),
            );

            let mut candidate = DriverWriter::new(
                load_side(&dir, &exact).expect("load").backend,
                chooser.clone(),
                DraftSettings::default(),
            );
            candidate
                .add_source(Box::new(Oracle {
                    texts: oracle_texts.clone(),
                }))
                .expect("source");
            let report = compare_write(&mut step, &mut candidate, &prompts, &chooser.id(), &config)
                .expect("compare");
            let name = checkpoint.name();
            assert_eq!(report.token_mismatches, 0, "{name}");
            assert_eq!(report.identical_texts, prompts.len(), "{name}");
            assert_eq!(report.summary.kl_max, 0.0, "{name}");
            assert_eq!(report.summary.logit_err_max, 0.0, "{name}");
            assert!(
                report.candidate_tokens_per_round > 2.0,
                "{name}: {} tokens per round",
                report.candidate_tokens_per_round
            );
            assert!(candidate.stats().accepted_draft_rows > 0);

            // A lossy candidate in bundles, drafting its own free text: its drafts are accepted
            // past the first token that differs from the reference, so the rest of the round
            // is discarded and the backend returns to the round's checkpoint.
            let mut lossy = DriverWriter::new(
                load_side(&dir, &fast).expect("load").backend,
                chooser.clone(),
                DraftSettings::default(),
            );
            lossy
                .add_source(Box::new(Oracle { texts: own_texts }))
                .expect("source");
            let report = compare_write(&mut step, &mut lossy, &prompts, &chooser.id(), &config)
                .expect("compare");
            assert_eq!(report.summary.positions, prompts.len() * config.new_tokens);
            assert!(report.summary.kl_mean > 0.0 && report.summary.kl_mean.is_finite());
            eprintln!(
                "{name} {}: fast-v0 in bundles: {} mismatches, {:.2} tokens per round, {} discarded",
                chooser.id(),
                report.token_mismatches,
                report.candidate_tokens_per_round,
                report.candidate_tokens_discarded
            );
            assert!(report.candidate_tokens_per_round > 1.0, "{name}");
            if report.token_mismatches > 0 {
                assert!(
                    report.candidate_tokens_discarded > 0,
                    "{name}: no mismatch inside a round"
                );
            }
            if checkpoint == Checkpoint::TinyX32 {
                assert!(report.token_mismatches > 0, "{name}: no mismatch to force");
            }

            // The numbers do not depend on how the candidate drafts: the same candidate with
            // the reference text as drafts, and without any drafts, measures the same.
            for (texts, settings) in [
                (oracle_texts.clone(), DraftSettings::default()),
                (
                    Vec::new(),
                    DraftSettings {
                        policy: moe_draft::Policy::Off,
                        ..DraftSettings::default()
                    },
                ),
            ] {
                let mut other = DriverWriter::new(
                    load_side(&dir, &fast).expect("load").backend,
                    chooser.clone(),
                    settings,
                );
                other
                    .add_source(Box::new(Oracle { texts }))
                    .expect("source");
                let again = compare_write(&mut step, &mut other, &prompts, &chooser.id(), &config)
                    .expect("compare");
                assert_eq!(again.summary, report.summary, "{name}");
                assert_eq!(again.per_text, report.per_text, "{name}");
                assert_eq!(again.token_mismatches, report.token_mismatches, "{name}");
            }
        }
    }
}

/// A leaderboard result file from one of the validator's own examples with the
/// accuracy, tier and switches of a manifest.
fn leaderboard_file(manifest: &AccuracyManifest, reference_id: &str) -> serde_json::Value {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let template = if manifest.candidate.tier == "exact" {
        "moe-exact.json"
    } else {
        "moe-fast.json"
    };
    let text = std::fs::read_to_string(
        repo.join("leaderboard/tools/tests/examples/valid")
            .join(template),
    )
    .expect("example result file");
    let mut document: serde_json::Value = serde_json::from_str(&text).expect("example");
    document["accuracy"] = manifest
        .leaderboard_accuracy(reference_id)
        .expect("accuracy object");
    document["settings"]["tier"] = manifest.candidate.tier.clone().into();
    document["settings"]["approximations"] =
        serde_json::to_value(&manifest.candidate.approximations).expect("switches");
    // The accuracy manifest does not know the kind of a switch; the submitter adds it. The
    // recipes of these tests change number formats only.
    for switch in document["settings"]["approximations"]
        .as_array_mut()
        .expect("list")
    {
        switch["kind"] = "number-format".into();
    }
    document["settings"]["computes_full_model"] = true.into();
    document["notes"] = "Accuracy measured on random tiny weights; not a speed result.".into();
    document["result_id"] = result_id(&document).into();
    document
}

/// The identifier the validator derives from a result file.
fn result_id(d: &serde_json::Value) -> String {
    let s = |v: &serde_json::Value| v.as_str().expect("string").to_string();
    let mut parts = vec![
        String::from("moe-result"),
        s(&d["schema_version"]),
        s(&d["created_utc"]),
        s(&d["submission"]["github"]).to_lowercase(),
        s(&d["challenge"]["value"]),
        s(&d["engine"]["name"]),
        s(&d["engine"]["version"]),
        s(&d["engine"]["binary_sha256"]),
    ];
    for file in d["model"]["files"].as_array().expect("files") {
        parts.push(s(&file["sha256"]));
    }
    parts.push(s(&d["hardware"]["class_id"]));
    parts.push(s(&d["settings"]["tier"]));
    for item in d["settings"]["approximations"].as_array().expect("list") {
        parts.push(format!("{}={}", s(&item["name"]), s(&item["value"])));
    }
    parts.push(s(&d["determinism"]["kind"]));
    parts.push(s(&d["determinism"]["sequence_sha256"]));
    parts.push(s(&d["settings"]["rounding_class"]));
    parts.push(s(&d["settings"]["context_lookup"]));
    let limit = &d["conditions"]["power_limit_w"];
    parts.push(
        limit
            .as_str()
            .map_or_else(|| limit.to_string(), str::to_owned),
    );
    sha256_hex(parts.join("\n").as_bytes())[..12].to_string()
}

/// Runs the repository's validator on a result file; `false` (with a note) without python3.
fn validate(file: &Path) -> bool {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let Ok(output) = Command::new("python3")
        .arg(repo.join("leaderboard/tools/validate.py"))
        .arg(file)
        .output()
    else {
        eprintln!("SKIPPED: python3 is not available, the validator did not run");
        return false;
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "validator rejected the file:\n{text}"
    );
    assert!(text.contains("checked 1, failed 0"), "{text}");
    true
}

#[test]
fn exact_against_exact_is_zero_and_recipes_are_small_and_finite() {
    let dir = scratch("recipes");
    let mut read_kl: HashMap<(&str, &str), f64> = HashMap::new();
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(model) = checkpoint.dir() else {
            return;
        };
        let name = checkpoint.name();
        for candidate in ["exact", "dense8-v0", "fast-v0"] {
            let out = dir.join(format!("{name}-{candidate}.json"));
            let manifest = compare(
                &compare_args(
                    leaderboard_common(model.clone(), name),
                    candidate,
                    out.clone(),
                ),
                &mut quiet(),
            )
            .expect("compare");
            assert_eq!(AccuracyManifest::read(&out).expect("read back"), manifest);
            let read = manifest.read.as_ref().expect("read path");
            let write = &manifest.write.as_ref().expect("write path").report;
            assert!(read.summary.positions >= 1024 && write.summary.positions >= 1024);
            for summary in [&read.summary, &write.summary] {
                if candidate == "exact" {
                    assert_eq!(summary.kl_mean, 0.0, "{name}");
                    assert_eq!(summary.kl_max, 0.0, "{name}");
                    assert_eq!(summary.logit_err_max, 0.0, "{name}");
                    assert_eq!(summary.top1_agreement, 1.0, "{name}");
                } else {
                    assert!(
                        summary.kl_mean > 0.0 && summary.kl_max < 10.0,
                        "{name} {candidate}: {}",
                        summary.kl_mean
                    );
                    assert!(summary.logit_err_max.is_finite());
                }
            }
            if candidate == "exact" {
                assert_eq!(write.token_mismatches, 0);
                assert_eq!(write.identical_texts, write.per_text.len());
                assert!(manifest.candidate.approximations.is_empty());
            } else {
                assert_eq!(manifest.candidate.tier, "fast");
                assert_eq!(manifest.candidate.approximations.len(), 1);
            }
            read_kl.insert((name, candidate), read.summary.kl_mean);

            let file = dir.join(format!("{name}-{candidate}.result.json"));
            let document = leaderboard_file(&manifest, &format!("{name}-ref-exact"));
            std::fs::write(
                &file,
                serde_json::to_string_pretty(&document).expect("json"),
            )
            .expect("write result file");
            validate(&file);
        }
    }
    // Eight bits everywhere stay closer to `exact` than the mix of four to eight bits.
    for name in ["tiny", "tiny-x32"] {
        assert!(
            read_kl[&(name, "dense8-v0")] < read_kl[&(name, "fast-v0")],
            "{name}"
        );
    }
}

#[test]
fn threads_and_interruptions_do_not_change_the_result() {
    let Some(model) = Checkpoint::TinyX32.dir() else {
        return;
    };
    let dir = scratch("resume");
    let run = |out: PathBuf, threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| {
            compare(
                &compare_args(small_common(model.clone()), "fast-v0", out),
                &mut quiet(),
            )
        })
        .expect("compare");
    };
    let one = dir.join("one.json");
    let four = dir.join("four.json");
    run(one.clone(), 1);
    run(four.clone(), 4);
    let bytes = std::fs::read(&one).expect("manifest");
    assert_eq!(bytes, std::fs::read(&four).expect("manifest"));

    // Interrupt after the fifth read text and after the third written prompt, then resume.
    let resumed = dir.join("resumed.json");
    for stop in ["read 5/12", "write 3/12"] {
        let args = compare_args(small_common(model.clone()), "fast-v0", resumed.clone());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut progress = |line: &str| {
                if line.starts_with(stop) {
                    panic!("interrupted");
                }
            };
            let _ = compare(&args, &mut progress);
        }));
        assert!(outcome.is_err(), "the run was not interrupted at {stop}");
        assert!(moe_eval::run::partial_dir(&resumed).exists());
    }
    let mut lines = Vec::new();
    let mut progress = |line: &str| lines.push(line.to_string());
    compare(
        &compare_args(small_common(model.clone()), "fast-v0", resumed.clone()),
        &mut progress,
    )
    .expect("resume");
    assert!(
        lines
            .iter()
            .any(|l| l.contains("12 of 12 texts done earlier")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("3 of 12 prompts done earlier")),
        "{lines:?}"
    );
    assert_eq!(std::fs::read(&resumed).expect("manifest"), bytes);
    assert!(!moe_eval::run::partial_dir(&resumed).exists());

    // Another setting with the same output refuses the old state.
    let other = dir.join("other.json");
    let args = compare_args(small_common(model.clone()), "fast-v0", other.clone());
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut progress = |line: &str| {
            if line.starts_with("read 2/12") {
                panic!("interrupted");
            }
        };
        let _ = compare(&args, &mut progress);
    }));
    let changed = compare_args(small_common(model), "dense8-v0", other);
    assert!(compare(&changed, &mut quiet()).is_err());
}

#[test]
fn reference_packs_replace_the_live_reference() {
    let Some(model) = Checkpoint::Tiny.dir() else {
        return;
    };
    let dir = scratch("packs");
    let mut common = small_common(model);
    common.stride = 3;
    common.chooser = ChooserSpec::Vendor(5);
    let live = compare(
        &compare_args(common.clone(), "fast-v0", dir.join("live.json")),
        &mut quiet(),
    )
    .expect("live");

    let read_pack = dir.join("small.refpack");
    let write_pack = dir.join("small.write.refpack");
    let args = PackArgs {
        common: common.clone(),
        reference: String::from("exact"),
        encoding: Encoding::F32Logits,
        out_read: Some(read_pack.clone()),
        out_write: Some(write_pack.clone()),
    };
    // Interrupted once, then finished: the packs are the same as from one run.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut progress = |line: &str| {
            if line.starts_with("read pack 4/12") {
                panic!("interrupted");
            }
        };
        let _ = reference_pack(&args, &mut progress);
    }));
    let packs = reference_pack(&args, &mut quiet()).expect("packs");
    let (_, read_info) = packs.read.expect("read pack");
    // Finished packs are kept as they are when the command runs again.
    let before = std::fs::read(&read_pack).expect("pack");
    let mut lines = Vec::new();
    let again =
        reference_pack(&args, &mut |line: &str| lines.push(line.to_string())).expect("again");
    assert!(again.read.is_none() && again.write.is_none());
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.contains("exists already; kept"))
            .count(),
        2,
        "{lines:?}"
    );
    assert_eq!(std::fs::read(&read_pack).expect("pack"), before);
    assert_eq!(packs.write.as_ref().map(|(_, i)| i.rows), Some(12 * 12));

    let mut with_packs = compare_args(common.clone(), "fast-v0", dir.join("packed.json"));
    with_packs.reference_pack = Some(read_pack.clone());
    with_packs.write_pack = Some(write_pack.clone());
    let packed = compare(&with_packs, &mut quiet()).expect("with packs");
    assert_eq!(packed.read, live.read);
    assert_eq!(
        packed.write.as_ref().map(|w| &w.report),
        live.write.as_ref().map(|w| &w.report)
    );
    let pack_ref = packed.reference_pack.as_ref().expect("pack recorded");
    assert_eq!(pack_ref.content_sha256, read_info.content_sha256);

    // A pack of another chooser or stride is refused.
    let mut wrong = with_packs.clone();
    wrong.out = dir.join("wrong.json");
    wrong.common.chooser = ChooserSpec::Greedy;
    assert!(compare(&wrong, &mut quiet()).is_err());
    let mut wrong = with_packs;
    wrong.out = dir.join("wrong2.json");
    wrong.common.stride = 1;
    wrong.common.paths = Paths::Read;
    assert!(compare(&wrong, &mut quiet()).is_err());
}
