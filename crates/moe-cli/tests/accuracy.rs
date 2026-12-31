//! The file of `--accuracy` seen from outside: nothing that happens to it ends a run.
//!
//! Needs `MOE_TINY_MODEL_DIR`. Uses the reference backend and the hidden `--calibrate`, which
//! takes the same way as `--accuracy` without a device profile.
#![cfg(unix)]

use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use moe_format::testing::TempDir;
use serde_json::Value;

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

/// `moe generate` behind `before`, a piece of shell, on a machine with enough memory.
fn moe(before: &str, model: &Path, dir: &Path) -> Command {
    let memory = dir.with_file_name("enough");
    let kb = 100_000_000;
    let text = format!("MemTotal: {kb} kB\nMemAvailable: {kb} kB\n");
    std::fs::write(&memory, text).unwrap();
    let mut c = Command::new("sh");
    c.env("MOE_TEST_MEMINFO", memory);
    c.arg("-c")
        .arg(format!("{before} exec \"$0\" \"$@\""))
        .arg(env!("CARGO_BIN_EXE_moe"))
        .args(["generate", "--backend", "reference", "--tier", "fast-v0"])
        .args(["--calibrate", "--json", "--seed", "5", "--max-tokens", "8"])
        .args(["--prompt", "Hello, who are you?", "--model"])
        .arg(model)
        .arg("--pack-cache")
        .arg(dir)
        .stdin(Stdio::null());
    c
}

/// The answer, and the states the log names.
fn run(before: &str, model: &Path, dir: &Path) -> (Value, Vec<String>) {
    let out = moe(before, model, dir).output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    let states = log
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["event"] == "accuracy")
        .map(|v| v["state"].as_str().unwrap().to_owned())
        .collect();
    (serde_json::from_slice(&out.stdout).unwrap(), states)
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    all.sort();
    all
}

#[test]
fn a_full_disk_and_a_killed_run_leave_nothing_behind() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-accuracy-disk").unwrap();
    let dir = base.path().join("cache");

    // The disk is full in the middle of the file: here a limit of 64 KB for every file. The
    // run goes on with the usual packing, and no part of the file stays.
    let (plain, states) = run("trap '' XFSZ; ulimit -f 128;", &model, &dir);
    assert_eq!(states.last().unwrap(), "failed", "{states:?}");
    assert!(
        plain["backend"]
            .as_str()
            .unwrap()
            .ends_with("tier fast-v0)")
    );
    assert_eq!(files(&dir), Vec::<PathBuf>::new());

    // Killed while it works.
    let mut child = moe("", &model, &dir)
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let log = BufReader::new(child.stderr.take().unwrap());
    let begun = log
        .lines()
        .map_while(Result::ok)
        .any(|l| l.contains("\"state\":\"packing\""));
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(begun);
    // What a run killed in the middle of writing leaves: a part under a temporary name. An old
    // one goes away, that of a run that may still write stays.
    std::fs::create_dir_all(&dir).unwrap();
    let part = |pid: u32| dir.join(format!(".fast-v0-0123456789abcdef.p00.moepack.tmp-{pid}-0"));
    std::fs::write(part(1), [0u8; 512]).unwrap();
    std::fs::write(part(2), [0u8; 512]).unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
    let file = std::fs::File::options().append(true).open(part(1)).unwrap();
    file.set_modified(old).unwrap();

    let (made, states) = run("", &model, &dir);
    assert_eq!(states.last().unwrap(), "done", "{states:?}");
    assert!(made["backend"].as_str().unwrap().contains("feedback-"));
    assert!(!part(1).exists() && part(2).exists());

    // Later runs read it; one that is cut short is made again.
    let (again, states) = run("", &model, &dir);
    assert_eq!(states, ["used"]);
    assert_eq!(again["tokens"], made["tokens"]);
    let cache = files(&dir)
        .into_iter()
        .find(|f| !f.file_name().unwrap().to_string_lossy().starts_with('.'));
    let cache = cache.unwrap();
    let whole = std::fs::read(&cache).unwrap();
    std::fs::write(&cache, &whole[..whole.len() / 2]).unwrap();
    let (again, states) = run("", &model, &dir);
    assert_eq!(states.last().unwrap(), "done", "{states:?}");
    assert_eq!(again["tokens"], made["tokens"]);
    assert!(std::fs::read(&cache).unwrap() == whole);
}

/// The work needs 8 GB. With less the system may end the run in the middle of it, so it is not
/// begun, and the log names the weights that are used instead.
#[test]
fn too_little_memory_is_known_before_the_work() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-accuracy-memory").unwrap();
    let dir = base.path().join("cache");
    let memory = base.path().join("meminfo");
    std::fs::write(&memory, "MemTotal: 16000000 kB\nMemAvailable: 4000000 kB\n").unwrap();
    let out = moe("", &model, &dir)
        .env("MOE_TEST_MEMINFO", &memory)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    assert!(!log.contains("\"state\":\"packing\""), "{log}");
    assert!(log.contains("8000 MB are needed"), "{log}");
    assert!(
        log.contains("\"weights\":\"fast-v0, usual packing\""),
        "{log}"
    );
    assert!(files(&dir).is_empty());
}
