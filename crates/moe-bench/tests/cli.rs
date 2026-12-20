//! The binary end to end: result file accepted by the leaderboard validator, comparison of
//! two endpoints, and no trace of this machine's host name or user name in any output.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use moe_bench::report::Manifest;
use moe_bench::toy::{ToyConfig, ToyServer};
use serde_json::Value;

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

#[test]
fn result_file_passes_the_leaderboard_validator() {
    let _serial = serial();
    let dir = scratch("validator");
    let output = leaderboard_run(&dir);
    assert!(output.status.success(), "{}", text(&output));
    let file = result_file(&dir);
    let document: Value =
        serde_json::from_str(&std::fs::read_to_string(&file).expect("file")).expect("json");
    assert_eq!(document["schema_version"], "0.1");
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
        return;
    };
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
}

#[test]
fn without_measured_accuracy_there_is_no_leaderboard_file() {
    let _serial = serial();
    let dir = scratch("no-accuracy");
    let mut manifest = Manifest::template();
    manifest.as_object_mut().expect("object").remove("accuracy");
    let path = dir.join("manifest.json");
    std::fs::write(&path, manifest.to_string()).expect("manifest");
    let output = run(&[
        "run",
        "--toy",
        "--toy-tok-per-s",
        "4000",
        "--scenarios",
        "decode-short",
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
    ]);
    assert!(!output.status.success());
    let message = text(&output);
    assert!(message.contains("accuracy (not measured"), "{message}");
    assert!(
        message.contains("mandatory scenario decode-long"),
        "{message}"
    );
    // The detail report is still there and says so.
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("moe-bench-report-toy.json")).expect("report"),
    )
    .expect("json");
    assert_eq!(report["accuracy"]["status"], "not-measured");
    assert_eq!(
        std::fs::read_dir(&dir).expect("dir").count(),
        2,
        "only manifest and report"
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
    assert!((ratio - 2.0).abs() < 0.06, "ratio {ratio}");
    assert_eq!(row["better"], "fast");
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
}
