//! The binary end to end: result file accepted by the leaderboard validator, comparison of
//! two endpoints, and no trace of this machine's host name or user name in any output.

mod truth;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use moe_bench::report::Manifest;
use moe_bench::toy::{ToyConfig, ToyOrigin, ToyServer};
use serde_json::Value;
use truth::{Timed, settle};

const BIN: &str = env!("CARGO_BIN_EXE_moe-bench");
const FAKE_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// Timing tests share the processor with each other when they run at the same time, and the
/// toy server keeps its schedule by spinning. One at a time keeps them honest on small machines.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

fn run(arguments: &[&str]) -> Output {
    Command::new(BIN)
        .args(arguments)
        .output()
        .expect("moe-bench runs")
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn files(dir: &Path) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).expect("directory").flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Ok(content) = std::fs::read_to_string(entry.path()) {
            found.push((name, content));
        }
    }
    found
}

fn write_manifest(dir: &Path) -> PathBuf {
    // The template is complete; the values are placeholders and the note says so.
    let mut manifest = Manifest::template();
    manifest["notes"] = "Synthetic example against the toy server. Not a measurement.".into();
    let path = dir.join("manifest.json");
    std::fs::write(&path, manifest.to_string()).expect("manifest written");
    path
}

/// Names of this machine, read here only to prove their absence.
fn own_names() -> Vec<String> {
    let mut names = Vec::new();
    for (program, arguments) in [("hostname", vec![]), ("id", vec!["-un"])] {
        if let Ok(output) = Command::new(program).args(arguments).output() {
            let value = String::from_utf8_lossy(&output.stdout)
                .trim()
                .to_lowercase();
            if let Some(short) = value.split('.').next() {
                names.push(short.to_owned());
            }
            names.push(value);
        }
    }
    names.retain(|name| name.len() >= 3);
    names
}

fn leaderboard_run(dir: &Path) -> Output {
    let manifest = write_manifest(dir);
    run(&[
        "run",
        "--toy",
        "--toy-tok-per-s",
        "4000",
        "--scenarios",
        "leaderboard",
        "--manifest",
        manifest.to_str().expect("path"),
        "--github-user",
        "example-user",
        "--challenge",
        FAKE_COMMIT,
        "--tool-commit",
        FAKE_COMMIT,
        "--out-dir",
        dir.to_str().expect("path"),
        "--force",
        "--idle-seconds",
        "0",
    ])
}

fn result_file(dir: &Path) -> PathBuf {
    std::fs::read_dir(dir)
        .expect("directory")
        .flatten()
        .map(|entry| entry.path())
        .find(|path| {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            name.starts_with("20") && name.ends_with(".json")
        })
        .expect("a leaderboard result file was written")
}

/// Whether the validator rejected a file only because a measured rate is implausibly high.
///
/// The toy server paces 4,000 tokens per second against absolute deadlines. On a starved
/// machine a stall of a few tens of milliseconds delivers a whole short answer in one
/// burst, and the rate measured for that run exceeds the plausibility bound. That is noise
/// of the machine running the test, not a property of the file.
fn only_timing_noise(validator_output: &str) -> bool {
    let mut failures = validator_output
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with('['))
        .peekable();
    failures.peek().is_some()
        && failures.all(|line| {
            line.starts_with("[plausibility] /scenarios/")
                && line.contains("/runs: value is beyond what is physically plausible")
        })
}

#[test]
fn result_file_passes_the_leaderboard_validator() {
    let _serial = serial();
    // Timing noise is the only thing a repetition is allowed to cure, and only twice.
    for attempt in 0..3 {
        if validator_accepts_a_run(attempt < 2) {
            return;
        }
        eprintln!("the measured rates were implausible (machine stalled), measuring again");
    }
    unreachable!("the last attempt either passes or panics");
}

/// One measured run, checked by the validator. `false` only when `tolerate_noise` is set
/// and the validator's sole complaint was timing noise.
fn validator_accepts_a_run(tolerate_noise: bool) -> bool {
    let dir = scratch("validator");
    let output = leaderboard_run(&dir);
    assert!(output.status.success(), "{}", text(&output));
    let file = result_file(&dir);
    let document: Value =
        serde_json::from_str(&std::fs::read_to_string(&file).expect("file")).expect("json");
    assert_eq!(document["schema_version"], "0.4");
    assert_eq!(document["determinism"]["kind"], "token-ids");
    assert_eq!(document["accuracy"]["status"], "measured");
    assert!(document["accuracy"]["decode"].is_object());
    assert_eq!(document["conditions"]["throttled"], "unknown");
    assert!(
        document["settings"]["approximations"]
            .as_array()
            .is_some_and(|switches| !switches.is_empty())
    );
    assert_eq!(document["settings"]["prompt_cache"], false);
    assert_eq!(
        document["determinism"]["token_ids"]
            .as_array()
            .map(Vec::len),
        Some(256)
    );
    let ids: Vec<&str> = document["scenarios"]
        .as_array()
        .expect("scenarios")
        .iter()
        .filter_map(|s| s["id"].as_str())
        .collect();
    for id in [
        "decode-short",
        "decode-long",
        "prefill-512",
        "prefill-8k",
        "ttft-chat",
        "parallel-4-total",
        "parallel-16-ttft-p95",
    ] {
        assert!(ids.contains(&id), "{id} missing in {ids:?}");
    }
    // Since format 0.3: one English series per scenario, with its sampling preset; the toy
    // reports drafting counters, so the generation rates carry draft statistics.
    for scenario in document["scenarios"].as_array().expect("scenarios") {
        assert_eq!(scenario["language"], "en");
        assert_eq!(scenario["sampling_preset"], "greedy");
    }
    let long = document["scenarios"]
        .as_array()
        .expect("scenarios")
        .iter()
        .find(|s| s["id"] == "decode-long")
        .expect("decode-long");
    assert_eq!(long["draft"]["tokens_per_pass"], 2.0);
    assert_statements(&document);
    assert_eq!(document["device_profile"]["memory_read_gb_s"], 200.0);
    // The address of the endpoint is not in the file.
    let raw = std::fs::read_to_string(&file).expect("file");
    assert!(
        !raw.contains("127.0.0.1") && !raw.contains("://"),
        "address leaked"
    );

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let validator = repo.join("leaderboard/tools/validate.py");
    let Ok(check) = Command::new("python3").arg(&validator).arg(&file).output() else {
        eprintln!("SKIPPED: python3 is not available, the validator did not run");
        return true;
    };
    if tolerate_noise && !check.status.success() && only_timing_noise(&text(&check)) {
        return false;
    }
    assert!(
        check.status.success(),
        "validator rejected the file:\n{}",
        text(&check)
    );
    assert!(
        text(&check).contains("checked 1, failed 0"),
        "{}",
        text(&check)
    );
    true
}

/// What format 0.4 states next to every speed. The built-in toy claims 40 % of every answer
/// for the draft head and 10 % for lookup, rounded down per answer.
fn assert_statements(document: &Value) {
    let scenario = |id: &str| {
        document["scenarios"]
            .as_array()
            .expect("scenarios")
            .iter()
            .find(|s| s["id"] == id)
            .unwrap_or_else(|| panic!("{id}"))
    };
    let short = scenario("decode-short");
    assert_eq!(
        short["origin"],
        serde_json::json!({"generated": 640, "mtp": 255, "lookup": 60, "normal": 325})
    );
    assert_eq!(short["writing"]["answer"]["tokens"], 640);
    assert_eq!(short["writing"]["reasoning"]["tokens"], 0);
    // 128 tokens at 4,000 tokens per second: far too short for a speed, and marked.
    assert_eq!(short["marks"], serde_json::json!(["short-window"]));
    let reading = &scenario("prefill-8k")["reading"];
    let count = |name: &str| reading[name].as_u64().expect("count");
    assert_eq!(count("cold") + count("reused"), count("prompt"));
    assert!(count("cold") > 0);
    for users in [2, 4, 8] {
        let total = scenario(&format!("parallel-{users}-total"));
        assert_eq!(total["users"]["count"], users);
        assert_eq!(
            total["users"]["all_writing_s"].as_array().map(Vec::len),
            Some(5)
        );
        assert_eq!(total["origin"]["generated"], 5 * 256 * users);
        scenario(&format!("parallel-{users}-writing"));
        scenario(&format!("parallel-{users}-slowest"));
    }
    assert_eq!(document["settings"]["context_lookup"], "on");
    assert_eq!(document["settings"]["computes_full_model"], false);
    assert_eq!(document["conditions"]["power_limit_w"], 120);
}

#[test]
fn both_languages_land_in_one_file_with_english_first() {
    let _serial = serial();
    for attempt in 0..3 {
        let dir = scratch("languages");
        let output = full_run(
            &dir,
            &Manifest::template(),
            "decode-short,decode-long,prefill-512,prefill-8k",
            &[TOY, &["--languages", "de,en", "--calibrate"]].concat(),
        );
        assert!(output.status.success(), "{}", text(&output));
        // Progress order on the console: every English line before the first German one.
        let console = text(&output);
        let first_de = console.find("/de ").expect("a German line");
        assert!(
            console.rfind("/en ").expect("an English line") < first_de,
            "{console}"
        );
        assert!(
            console.contains("toy (en): prompt size calibrated"),
            "{console}"
        );
        assert!(
            console.contains("toy (de): prompt size calibrated"),
            "{console}"
        );
        let file = result_file(&dir);
        let document: Value =
            serde_json::from_str(&std::fs::read_to_string(&file).expect("file")).expect("json");
        let series: Vec<(String, String)> = document["scenarios"]
            .as_array()
            .expect("scenarios")
            .iter()
            .map(|s| {
                (
                    s["id"].as_str().unwrap_or("").to_owned(),
                    s["language"].as_str().unwrap_or("").to_owned(),
                )
            })
            .collect();
        let english: Vec<&str> = series
            .iter()
            .filter(|(_, lang)| lang == "en")
            .map(|(id, _)| id.as_str())
            .collect();
        let german: Vec<&str> = series
            .iter()
            .filter(|(_, lang)| lang == "de")
            .map(|(id, _)| id.as_str())
            .collect();
        assert_eq!(
            english,
            ["decode-short", "decode-long", "prefill-512", "prefill-8k"]
        );
        assert_eq!(german, english);
        assert_eq!(series[0].1, "en", "English first in the file");
        // The detail report keeps both series, each with its own prompt sizing.
        let report: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("moe-bench-report-toy.json")).expect("report"),
        )
        .expect("json");
        assert_eq!(report["languages"], serde_json::json!(["en", "de"]));
        assert_eq!(report["ranked_language"], "en");
        assert_eq!(report["determinism"]["language"], "en");
        let sizing = report["run_settings"]["prompt_sizing"]
            .as_array()
            .expect("sizing");
        assert_eq!(sizing.len(), 2);
        assert!(sizing.iter().all(|s| s["calibrated"] == true));
        let Some(check) = validate(&file) else {
            eprintln!("SKIPPED: python3 is not available, the validator did not run");
            return;
        };
        if attempt < 2 && !check.status.success() && only_timing_noise(&text(&check)) {
            eprintln!("the measured rates were implausible (machine stalled), measuring again");
            continue;
        }
        assert!(check.status.success(), "{}", text(&check));
        return;
    }
}

#[test]
fn a_session_without_english_gets_no_leaderboard_file() {
    let _serial = serial();
    let dir = scratch("german-only");
    let output = full_run(
        &dir,
        &Manifest::template(),
        "decode-short,decode-long,prefill-512,prefill-8k",
        &[TOY, &["--languages", "de"]].concat(),
    );
    assert!(!output.status.success());
    let message = text(&output);
    assert!(
        message.contains("mandatory scenario decode-short in English"),
        "{message}"
    );
    assert!(dir.join("moe-bench-report-toy.json").exists());
}

#[test]
fn timing_noise_is_told_apart_from_other_rejections() {
    let noise = "FAIL  file.json\n      [plausibility] /scenarios/0/runs: value is beyond what is physically plausible\nchecked 1, failed 1\n";
    assert!(only_timing_noise(noise));
    let other = "FAIL  file.json\n      [plausibility] /scenarios/0/runs: value is beyond what is physically plausible\n      [stats] /scenarios/0/median: does not match the median of the raw runs\nchecked 1, failed 1\n";
    assert!(!only_timing_noise(other));
    assert!(!only_timing_noise("checked 1, failed 0\n"));
}

/// Runs the validator of the repository on a result file; `None` without python3.
fn validate(file: &Path) -> Option<Output> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let validator = repo.join("leaderboard/tools/validate.py");
    Command::new("python3")
        .arg(&validator)
        .arg(file)
        .output()
        .ok()
}

fn full_run(dir: &Path, manifest: &Value, scenarios: &str, target: &[&str]) -> Output {
    let path = dir.join("manifest.json");
    std::fs::write(&path, manifest.to_string()).expect("manifest");
    let mut arguments = vec![
        "run",
        "--scenarios",
        scenarios,
        "--runs",
        "5",
        "--manifest",
        path.to_str().expect("path"),
        "--github-user",
        "example-user",
        "--challenge",
        FAKE_COMMIT,
        "--tool-commit",
        FAKE_COMMIT,
        "--out-dir",
        dir.to_str().expect("path"),
        "--force",
        "--idle-seconds",
        "0",
        "--quiet",
    ];
    arguments.extend_from_slice(target);
    run(&arguments)
}

/// The built-in toy server, fast enough for a full leaderboard set.
const TOY: &[&str] = &["--toy", "--toy-tok-per-s", "4000"];

#[test]
fn an_incomplete_session_or_manifest_gets_no_leaderboard_file() {
    let _serial = serial();
    // Approximation switches are mandatory: not declared is not the same as none.
    let dir = scratch("no-approximations");
    let mut manifest = Manifest::template();
    manifest["settings"]
        .as_object_mut()
        .expect("settings")
        .remove("approximations");
    let output = full_run(&dir, &manifest, "leaderboard", TOY);
    assert!(!output.status.success());
    let message = text(&output);
    assert!(message.contains("settings.approximations"), "{message}");

    // Tier fast with an empty list, and tier exact with switches, are contradictions.
    for (tier, switches) in [
        ("fast", serde_json::json!([])),
        (
            "exact",
            serde_json::json!([{"name": "draft-experts", "kind": "skipped-experts", "value": "6 of 10"}]),
        ),
    ] {
        let dir = scratch(&format!("contradiction-{tier}"));
        let mut manifest = Manifest::template();
        manifest["settings"]["tier"] = tier.into();
        manifest["settings"]["approximations"] = switches;
        let output = full_run(&dir, &manifest, "leaderboard", TOY);
        assert!(!output.status.success(), "{tier}");
        assert!(
            text(&output).contains("settings.approximations"),
            "{tier}: {}",
            text(&output)
        );
    }

    // Conditions a speed means nothing without.
    for (name, expected) in [
        ("rounding_class", "settings.rounding_class"),
        ("computes_full_model", "settings.computes_full_model"),
    ] {
        let dir = scratch(&format!("no-{name}"));
        let mut manifest = Manifest::template();
        manifest["settings"]
            .as_object_mut()
            .expect("settings")
            .remove(name);
        let output = full_run(&dir, &manifest, "decode-short", TOY);
        assert!(!output.status.success(), "{name}");
        assert!(text(&output).contains(expected), "{}", text(&output));
    }
    let dir = scratch("no-power-limit");
    let mut manifest = Manifest::template();
    let fields = manifest.as_object_mut().expect("object");
    fields.remove("power_limit_w");
    fields.remove("device_profile");
    let output = full_run(&dir, &manifest, "decode-short", TOY);
    assert!(text(&output).contains("power_limit_w"), "{}", text(&output));
    // Left-out experts can not be passed off as the whole model.
    let dir = scratch("full-model-claim");
    let mut manifest = Manifest::template();
    manifest["settings"]["computes_full_model"] = true.into();
    let output = full_run(&dir, &manifest, "decode-short", TOY);
    assert!(
        text(&output).contains("settings.computes_full_model"),
        "{}",
        text(&output)
    );

    // A session without the mandatory scenarios.
    let dir = scratch("too-few-scenarios");
    let output = full_run(&dir, &Manifest::template(), "decode-short", TOY);
    assert!(!output.status.success());
    let message = text(&output);
    assert!(
        message.contains("mandatory scenario decode-long"),
        "{message}"
    );
    assert!(dir.join("moe-bench-report-toy.json").exists());
    assert_eq!(
        std::fs::read_dir(&dir).expect("dir").count(),
        2,
        "only manifest and report"
    );
}

/// The report says in which language the engine wrote, and has no text. The text is in a file of
/// its own, only on request, and only for the tasks of the suite.
#[test]
fn texts_are_kept_on_request_only() {
    let _serial = serial();
    let toy = ToyServer::start(
        ToyConfig {
            tok_per_s: 4000.0,
            reasoning_tokens: 3,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy server");
    let url = toy.base_url();
    let run_with = |dir: &Path, more: &[&str]| {
        let dir = dir.to_str().expect("path");
        let arguments = [
            &["run", "--url", &url, "--label", "kept", "--remote"][..],
            &["--scenarios", "decode-short,followup,parallel-2"],
            &["--runs", "2", "--no-determinism", "--out-dir", dir],
            more,
        ];
        run(&arguments.concat())
    };
    let read = |dir: &Path, name: &str| -> Value {
        let text = std::fs::read_to_string(dir.join(name)).expect("file");
        serde_json::from_str(&text).expect("json")
    };
    let plain = scratch("texts-not-kept");
    let output = run_with(&plain, &[]);
    assert!(output.status.success(), "{}", text(&output));
    assert_eq!(files(&plain).len(), 1, "only the report");
    let report = &files(&plain)[0].1;
    assert!(!report.contains("w5 "), "the report has generated text");
    let report = read(&plain, "moe-bench-report-kept.json");
    assert_eq!(report["format_version"], "0.3");
    let short = &report["scenarios"][0];
    assert_eq!(short["id"], "decode-short");
    // The toy writes "w0 w1 ...", 128 words in each of two runs, three of them as reasoning.
    let written = &short["written_language"];
    assert_eq!(written["reasoning"]["words"], 6);
    assert_eq!(written["answer"]["words"], 2 * 125);
    assert_eq!(written["answer"]["language"], "unclear");

    let kept = scratch("texts-kept");
    let output = run_with(&kept, &["--keep-texts"]);
    assert!(output.status.success(), "{}", text(&output));
    let file = read(&kept, "moe-bench-texts-kept.json");
    assert_eq!(file["format"], "moe-bench-texts");
    let texts = file["texts"].as_array().expect("texts");
    let of = |id: &str| texts.iter().filter(|t| t["scenario"] == id).count();
    let report = read(&kept, "moe-bench-report-kept.json");
    assert_eq!(report["scenarios"].as_array().map(Vec::len), Some(3));
    assert_eq!((of("decode-short"), of("parallel-2")), (2, 4));
    assert!(of("followup") > 2, "one entry per turn");
    let (reasoning, answer) = toy_text(3, 128);
    assert_eq!(texts[0]["reasoning"], reasoning);
    assert_eq!(texts[0]["answer"], answer);
    // No leaderboard file: the validator refuses it.
    if let Some(check) = validate(&kept.join("moe-bench-texts-kept.json")) {
        assert!(!check.status.success(), "{}", text(&check));
    }

    let other = scratch("texts-of-others");
    let body = r#"{"messages":[{"role":"user","content":"mine"}]}"#;
    let output = run_with(&other, &["--keep-texts", "--extra-body", body]);
    assert!(!output.status.success());
    assert!(text(&output).contains("tasks of the suite only"));
    assert!(files(&other).is_empty());
}

/// The words the toy server writes: the first `reasoning` ones as reasoning.
fn toy_text(reasoning: u64, total: u64) -> (String, String) {
    (
        (0..reasoning).map(|i| format!("w{i} ")).collect(),
        (reasoning..total).map(|i| format!("w{i} ")).collect(),
    )
}

#[test]
fn a_foreign_endpoint_gets_a_file_without_accuracy_and_token_ids() {
    let _serial = serial();
    // Timing noise is the only thing a repetition is allowed to cure, and only twice.
    for attempt in 0..3 {
        if foreign_endpoint_file_is_accepted(attempt < 2) {
            return;
        }
        eprintln!("the measured rates were implausible (machine stalled), measuring again");
    }
    unreachable!("the last attempt either passes or panics");
}

/// One run against an endpoint without token ids, checked by the validator. `false` only
/// when `tolerate_noise` is set and the validator's sole complaint was timing noise.
fn foreign_endpoint_file_is_accepted(tolerate_noise: bool) -> bool {
    // An endpoint that ignores `return_token_ids`, measured from "another machine", with
    // a manifest that has no accuracy and declares tier exact (no approximation switch).
    let toy = ToyServer::start(
        ToyConfig {
            tok_per_s: 4000.0,
            prefill_tok_per_s: Some(20_000.0),
            reasoning_tokens: 3,
            with_cached_count: false,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let dir = scratch("foreign");
    let machine = dir.join("machine.json");
    let output = run(&[
        "machine",
        "--idle-seconds",
        "0",
        "--out",
        machine.to_str().expect("path"),
    ]);
    assert!(output.status.success(), "{}", text(&output));
    let mut manifest = Manifest::template();
    manifest.as_object_mut().expect("object").remove("accuracy");
    manifest["settings"]["tier"] = "exact".into();
    manifest["settings"]["approximations"] = serde_json::json!([]);
    manifest["settings"]["computes_full_model"] = true.into();
    manifest["power_limit_w"] = "unknown".into();
    manifest["device_profile"]
        .as_object_mut()
        .expect("profile")
        .remove("power_limit_w");
    let output = full_run(
        &dir,
        &manifest,
        "leaderboard",
        &[
            "--url",
            &toy.base_url(),
            "--model",
            "toy",
            "--label",
            "toy",
            "--remote",
            "--machine-file",
            machine.to_str().expect("path"),
        ],
    );
    assert!(output.status.success(), "{}", text(&output));
    let file = result_file(&dir);
    let document: Value =
        serde_json::from_str(&std::fs::read_to_string(&file).expect("file")).expect("json");
    assert_eq!(
        document["accuracy"],
        serde_json::json!({"status": "not-measured"})
    );
    assert_eq!(document["submission"]["state"], "submitted");
    assert_eq!(document["settings"]["tier"], "exact");
    assert_eq!(
        document["settings"]["approximations"],
        serde_json::json!([])
    );
    assert_eq!(document["conditions"]["throttled"], "unknown");
    // What this endpoint does not report is named, never written as zero.
    assert_eq!(document["settings"]["context_lookup"], "not-reported");
    assert_eq!(document["conditions"]["power_limit_w"], "unknown");
    for scenario in document["scenarios"].as_array().expect("scenarios") {
        let id = scenario["id"].as_str().unwrap_or("");
        if id.starts_with("decode-") || id.ends_with("-total") {
            assert_eq!(scenario["origin"], "not-reported", "{id}");
        }
        if id.starts_with("prefill-") {
            assert_eq!(scenario["reading"], "not-reported", "{id}");
        }
    }
    let determinism = &document["determinism"];
    assert_eq!(determinism["kind"], "text");
    assert!(determinism.get("token_ids").is_none());
    let (reasoning, answer) = toy_text(3, 256);
    assert_eq!(
        determinism["sequence_sha256"],
        moe_bench::report::text_sha256(&reasoning, &answer)
    );
    // The detail report says that accuracy was not measured as well.
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("moe-bench-report-toy.json")).expect("report"),
    )
    .expect("json");
    assert_eq!(report["accuracy"]["status"], "not-measured");
    let Some(check) = validate(&file) else {
        eprintln!("SKIPPED: python3 is not available, the validator did not run");
        return true;
    };
    if tolerate_noise && !check.status.success() && only_timing_noise(&text(&check)) {
        return false;
    }
    assert!(check.status.success(), "{}", text(&check));
    true
}

#[test]
fn an_endpoint_that_refuses_the_token_id_field_is_asked_again_without_it() {
    let _serial = serial();
    let toy = ToyServer::start(
        ToyConfig {
            tok_per_s: 4000.0,
            refuse_token_ids_field: true,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let dir = scratch("refuses-ids");
    let output = run(&[
        "run",
        "--url",
        &toy.base_url(),
        "--model",
        "toy",
        "--label",
        "toy",
        "--remote",
        "--scenarios",
        "decode-short",
        "--runs",
        "5",
        "--out-dir",
        dir.to_str().expect("path"),
        "--quiet",
    ]);
    assert!(output.status.success(), "{}", text(&output));
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("moe-bench-report-toy.json")).expect("report"),
    )
    .expect("json");
    let determinism = &report["determinism"];
    assert_eq!(determinism["outcome"], "complete", "{determinism}");
    assert_eq!(determinism["repeatable"], true);
    assert_eq!(determinism["ids_streamed"], 0);
    let (reasoning, answer) = toy_text(0, 256);
    assert_eq!(
        determinism["text_sha256"],
        moe_bench::report::text_sha256(&reasoning, &answer)
    );
}

#[test]
fn no_output_contains_host_name_or_user_name() {
    let _serial = serial();
    let names = own_names();
    assert!(
        !names.is_empty(),
        "could not determine the names to look for"
    );
    let dir = scratch("privacy");
    let mut everything = String::new();
    for arguments in [
        vec!["machine", "--idle-seconds", "0"],
        vec![
            "run",
            "--toy",
            "--dry-run",
            "--idle-seconds",
            "0",
            "--scenarios",
            "all",
        ],
        vec!["list"],
        vec!["manifest-template"],
        vec!["--help"],
    ] {
        let output = run(&arguments);
        assert!(output.status.success(), "{arguments:?}: {}", text(&output));
        everything.push_str(&text(&output));
    }
    let output = leaderboard_run(&dir);
    assert!(output.status.success(), "{}", text(&output));
    everything.push_str(&text(&output));
    let machine_file = dir.join("machine.json");
    let output = run(&[
        "machine",
        "--idle-seconds",
        "0",
        "--out",
        machine_file.to_str().expect("path"),
    ]);
    everything.push_str(&text(&output));
    // A failing invocation must not print paths either.
    let missing = dir.join("does-not-exist.json");
    let output = run(&[
        "run",
        "--toy",
        "--machine-file",
        missing.to_str().expect("path"),
    ]);
    assert!(!output.status.success());
    everything.push_str(&text(&output));
    for (name, content) in files(&dir) {
        if name != "manifest.json" {
            everything.push_str(&content);
        }
    }
    let lower = everything.to_lowercase();
    for name in &names {
        assert!(
            !lower.contains(name.as_str()),
            "an output contains a name of this machine"
        );
    }
    assert!(
        !lower.contains("/users/") && !lower.contains("/home/"),
        "an output contains a home path"
    );
    assert!(
        !lower.contains("127.0.0.1"),
        "an output contains the endpoint address"
    );
}

#[test]
fn compare_alternates_and_reports_the_ratio() {
    let _serial = serial();
    settle(|| {
        let fast = ToyServer::start(
            ToyConfig {
                tok_per_s: 600.0,
                ..ToyConfig::default()
            },
            0,
        )
        .expect("toy");
        let slow = ToyServer::start(
            ToyConfig {
                tok_per_s: 300.0,
                ..ToyConfig::default()
            },
            0,
        )
        .expect("toy");
        let dir = scratch("compare");
        let output = run(&[
            "compare",
            "--a-url",
            &fast.base_url(),
            "--a-label",
            "fast",
            "--b-url",
            &slow.base_url(),
            "--b-label",
            "slow",
            "--scenarios",
            "decode-short,ttft-chat",
            "--runs",
            "5",
            "--remote",
            "--no-determinism",
            "--out-dir",
            dir.to_str().expect("path"),
            "--quiet",
        ]);
        assert!(output.status.success(), "{}", text(&output));
        let table = text(&output);
        assert!(
            table.contains("decode-short") && table.contains("A/B"),
            "{table}"
        );
        let comparison: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("moe-bench-comparison.json")).expect("comparison"),
        )
        .expect("json");
        let row = &comparison["rows"][0];
        assert_eq!(row["metric"], "decode_tok_s");
        let ratio = row["ratio_a_over_b"].as_f64().expect("ratio");
        // The ratio is that of the two medians, and each run is close to what its server did.
        let reports = ["fast", "slow"].map(|label| -> Value {
            let file = dir.join(format!("moe-bench-report-{label}.json"));
            serde_json::from_str(&std::fs::read_to_string(file).expect(label)).expect("json")
        });
        let mut timed = Vec::new();
        let mut medians = Vec::new();
        for ((name, server), report) in [("fast", &fast), ("slow", &slow)].into_iter().zip(&reports)
        {
            let raw = report["scenarios"][0]["raw"].as_array().expect("runs");
            assert_eq!(report["scenarios"][0]["id"], "decode-short");
            let sent = server.stats.timelines.lock().expect("timelines");
            // Without the warm-up.
            let sent: Vec<_> = sent
                .iter()
                .filter(|s| s.sent_s.len() == 128)
                .skip(1)
                .collect();
            assert_eq!((raw.len(), sent.len()), (5, 5));
            let mut rates = Vec::new();
            for (run, sent) in raw.iter().zip(sent) {
                let metric = |name: &str| run["metrics"][name].as_f64().expect("metric");
                let late = metric("ttft_ms") / 1000.0 - sent.first_s();
                let writing = 127.0 / metric("decode_tok_s");
                let truth = sent.last_s() - sent.first_s();
                timed.push(Timed::since_first(name, writing, late, truth).within(3.0));
                rates.push(metric("decode_tok_s"));
            }
            rates.sort_by(f64::total_cmp);
            medians.push(rates[2]);
        }
        let expected = medians[0] / medians[1];
        assert!((ratio - expected).abs() < 0.002, "{ratio} {expected}");
        let better = row["better"].as_str().expect("better");
        assert_eq!(better.starts_with("fast"), ratio > 1.0, "{row}");
        assert_eq!(row["a"]["runs"].as_array().map(Vec::len), Some(5));
        for name in ["moe-bench-report-fast.json", "moe-bench-report-slow.json"] {
            assert!(dir.join(name).exists(), "{name}");
        }
        // Both endpoints saw the same number of requests: (1 warm-up + 5 runs) x 2 scenarios.
        use std::sync::atomic::Ordering;
        assert_eq!(fast.stats.requests.load(Ordering::Relaxed), 12);
        assert_eq!(slow.stats.requests.load(Ordering::Relaxed), 12);
        assert_eq!(fast.stats.peak_in_flight.load(Ordering::Relaxed), 1);
        let ids = fast.stats.request_ids.lock().expect("ids");
        assert!(ids.iter().all(|id| id.starts_with("moe-bench-")), "{ids:?}");
        let mut unique = ids.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), ids.len(), "request ids repeat");
        drop(ids);
        timed
    });
}

#[test]
fn a_series_without_lookup_is_a_series_of_its_own() {
    let _serial = serial();
    let start = |lookup, lookup_pct| {
        ToyServer::start(
            ToyConfig {
                tok_per_s: 1000.0,
                lookup,
                engine_counters: Some(ToyOrigin {
                    mtp_pct: 40,
                    lookup_pct,
                    foreign_tokens: 0,
                }),
                ..ToyConfig::default()
            },
            0,
        )
        .expect("toy")
    };
    let measure = |server: &ToyServer, dir: &Path| {
        run(&[
            "run",
            "--url",
            &server.base_url(),
            "--label",
            "engine",
            "--without-lookup",
            "--remote",
            "--scenarios",
            "agent-prose,agent-copy",
            "--runs",
            "2",
            "--no-determinism",
            "--out-dir",
            dir.to_str().expect("path"),
            "--quiet",
        ])
    };
    let dir = scratch("without-lookup");
    let output = measure(&start(Some(false), 0), &dir);
    assert!(output.status.success(), "{}", text(&output));
    // Its report does not overwrite the one of the ordinary series.
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("moe-bench-report-engine-no-lookup.json"))
            .expect("report"),
    )
    .expect("json");
    assert_eq!(report["context_lookup"]["setting"], "off");
    assert_eq!(report["context_lookup"]["series_without_lookup"], true);
    let prose = &report["scenarios"][0];
    assert_eq!(prose["origin"]["lookup"], 0);
    assert_eq!(prose["origin"]["mtp"], 480);
    assert_eq!(prose["counted_runs"], 2);
    let mean = &report["writing_mean"][0];
    assert_eq!(mean["language"], "en");
    assert_eq!(mean["included"], serde_json::json!(["agent-prose"]));
    assert_eq!(
        mean["excluded"],
        serde_json::json!([{"scenario": "agent-copy", "reason": "copying-task"}])
    );
    // Nothing was declared about the conditions, and the report says so.
    assert_eq!(report["conditions"]["power_limit_w"], "not-stated");
    let console = text(&output);
    assert!(console.contains("from the draft head"), "{console}");
    assert!(console.contains("mean of the writing tasks"), "{console}");

    // An endpoint that says lookup is on is refused before anything is measured.
    let server = start(Some(true), 10);
    let output = measure(&server, &scratch("lookup-on"));
    assert!(!output.status.success());
    assert!(
        text(&output).contains("without lookup"),
        "{}",
        text(&output)
    );
    assert_eq!(
        server
            .stats
            .requests
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

/// The report of a `write-*` scenario, and a session in which the answers do not count.
#[test]
fn visible_answers_land_in_the_report_and_short_ones_say_so() {
    let _serial = serial();
    let dir = scratch("writing");
    let measured = || {
        run(&[
            "run",
            "--toy",
            "--toy-tok-per-s",
            "2000",
            "--scenarios",
            "write-code",
            "--runs",
            "2",
            "--remote",
            "--no-determinism",
            "--out-dir",
            dir.to_str().expect("path"),
        ])
    };
    let mut output = measured();
    for _ in 0..4 {
        // The machine stood still and got many tokens at once: such an answer does not count.
        if output.status.success() || !text(&output).contains("answer-in-pieces") {
            break;
        }
        output = measured();
    }
    assert!(output.status.success(), "{}", text(&output));
    let report = |dir: &Path, name: &str| -> Value {
        let raw = std::fs::read_to_string(dir.join(name)).expect("report");
        serde_json::from_str(&raw).expect("json")
    };
    let document = report(&dir, "moe-bench-report-toy.json");
    assert_eq!(document["tool"]["suite_version"], "0.3");
    let scenario = &document["scenarios"][0];
    assert_eq!(scenario["kind"], "write");
    assert_eq!(scenario["key_metric"], "answer_tok_s");
    assert_eq!(scenario["counted_runs"], 2);
    // Two runs of three answers of 2100 tokens.
    assert_eq!(scenario["writing"]["answer"]["tokens"], 12_600);
    assert!(scenario["writing"]["answer"]["tok_s"].is_number());
    assert_eq!(scenario["writing"]["reasoning"]["tokens"], 0);
    let flags = scenario["flags"].as_array().expect("flags");
    assert!(flags.contains(&"no-reasoning-seen".into()), "{flags:?}");
    assert!(flags.contains(&"little-code".into()), "{flags:?}");

    let server = ToyServer::start(
        ToyConfig {
            tok_per_s: 4000.0,
            answer_tokens: Some(50),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let output = run(&[
        "run",
        "--url",
        &server.base_url(),
        "--label",
        "short",
        "--scenarios",
        "write-prose",
        "--runs",
        "1",
        "--remote",
        "--no-determinism",
        "--out-dir",
        dir.to_str().expect("path"),
    ]);
    assert_eq!(output.status.code(), Some(1), "{}", text(&output));
    let console = text(&output);
    assert!(
        console.contains("no counted run (answer-too-short)"),
        "{console}"
    );
    let document = report(&dir, "moe-bench-report-short.json");
    let scenario = &document["scenarios"][0];
    assert_eq!(scenario["status"], "failed");
    assert_eq!(scenario["failed"][0]["outcome"], "answer-too-short");
    assert_eq!(
        scenario["failed"][0]["metrics"]["text_1_answer_tokens"],
        50.0
    );
}
