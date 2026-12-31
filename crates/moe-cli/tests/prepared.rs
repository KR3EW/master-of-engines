//! The files a server makes for its next start, seen from outside: by `moe prepare`, and by a
//! server that has nothing to do.
//!
//! Needs `MOE_TINY_MODEL_DIR`. The file of `--head-screen` belongs to the width of the real model,
//! so here it is always the one that cannot be made: the other one has to come all the same.
#![cfg(unix)]

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use moe_format::testing::TempDir;
use serde_json::Value;

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

/// The program without what the shell of a developer sets, on a machine with `gb` free.
fn moe(base: &Path, gb: u64) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_moe"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("MOE_") {
            command.env_remove(name);
        }
    }
    let memory = base.join(format!("meminfo-{gb}"));
    let kb = gb * 1_000_000;
    std::fs::write(
        &memory,
        format!("MemTotal: {kb} kB\nMemAvailable: {kb} kB\n"),
    )
    .unwrap();
    command.env("MOE_TEST_MEMINFO", memory).env("HOME", base);
    command
}

/// `moe prepare`: whether it worked, what it says, and its log.
fn prepare(base: &Path, gb: u64, model: &Path, more: &[&str]) -> (bool, Value, String) {
    let out = moe(base, gb)
        .args(["prepare", "--model"])
        .arg(model)
        .args(more)
        .env_remove("XDG_CACHE_HOME")
        .output()
        .unwrap();
    let said = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.success(), said, log)
}

fn packed(dir: &Path) -> Option<PathBuf> {
    let files = std::fs::read_dir(dir).ok()?.flatten().map(|f| f.path());
    let mut files = files.filter(|f| f.extension().is_some_and(|e| e == "moepack"));
    files.next()
}

#[test]
fn one_command_makes_the_files_and_says_whether_it_did() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-prepared").unwrap();
    let base = base.path();
    let home = base.join(".cache/moe");

    // Too little memory is known before the work, and nothing is written.
    let (ok, _, log) = prepare(base, 7, &model, &["--head-screen", "off"]);
    assert!(!ok && log.contains("MB are needed"), "{log}");
    assert!(packed(&home).is_none());

    // The weights of the default, where a server without options looks for them.
    let (ok, said, log) = prepare(base, 100, &model, &["--head-screen", "off"]);
    assert!(ok, "{log}");
    assert_eq!(said["weights"]["name"], "fast-v1");
    assert_eq!(said["weights"]["made"], true);
    assert!(log.contains("\"minutes_left\""), "{log}");
    let file = packed(&home).unwrap();
    let whole = std::fs::read(&file).unwrap();

    // There already: nothing is done. Damaged: made again, the same bytes.
    let (ok, said, _) = prepare(base, 100, &model, &["--head-screen", "off"]);
    assert!(ok);
    assert_eq!(said["weights"]["made"], false);
    std::fs::write(&file, &whole[..whole.len() / 2]).unwrap();
    let (ok, said, _) = prepare(base, 100, &model, &["--head-screen", "off"]);
    assert!(ok);
    assert_eq!(said["weights"]["made"], true);
    assert!(std::fs::read(&file).unwrap() == whole);

    // A file of an earlier version has no record of its sources: it gets one, and stays.
    let record = file.with_file_name(
        file.file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".p00.moepack", ".sources.json"),
    );
    let good = std::fs::read(&record).unwrap();
    std::fs::remove_file(&record).unwrap();
    let (ok, said, log) = prepare(base, 100, &model, &["--head-screen", "off"]);
    assert!(ok, "{log}");
    if std::fs::metadata(&file).unwrap().created().is_ok() {
        assert_eq!(said["weights"]["made"], false);
        assert!(log.contains("\"state\":\"recording\""), "{log}");
        assert!(std::fs::read(&record).unwrap() == good);
    }

    // One of the two cannot be made: an error that says what is there.
    let (ok, _, log) = prepare(base, 100, &model, &[]);
    assert!(!ok, "{log}");
    assert!(log.contains("the file of --head-screen"), "{log}");
    assert!(log.contains("the weights are there"), "{log}");
    assert!(std::fs::read(&file).unwrap() == whole);

    // A directory nobody can write to.
    let blocked = file.join("x");
    let more = ["--head-screen", "off", "--pack-cache"];
    let (ok, _, log) = prepare(
        base,
        100,
        &model,
        &[&more[..], &[blocked.to_str().unwrap()]].concat(),
    );
    assert!(!ok && log.contains("not everything is prepared"), "{log}");
    // `plain` needs no file.
    let more = ["--accuracy", "plain", "--head-screen", "off"];
    let (ok, said, _) = prepare(base, 100, &model, &more);
    assert!(ok && said["weights"].is_null());
    // Another choice gets a file of its own.
    let more = ["--accuracy", "near", "--head-screen", "off"];
    let (ok, said, log) = prepare(base, 100, &model, &more);
    assert!(ok, "{log}");
    assert_eq!(said["weights"]["name"], "near-v0");
    assert_eq!(said["weights"]["made"], true);
    assert!(std::fs::read(&file).unwrap() == whole);
}

struct Server {
    child: Child,
    address: String,
    /// The backend as the log names it, with the recipe of its weights.
    backend: String,
    log: Receiver<Value>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    /// With the driver that computes nothing, and the hidden `--calibrate`, which takes the same
    /// way as `--accuracy` without a device profile.
    fn start(base: &Path, model: &Path, dir: &Path) -> Server {
        let mut child = moe(base, 100)
            .args(["serve", "--model-id", "tiny", "--backend", "vulkan"])
            .args(["--tier", "fast-v0", "--calibrate", "--users", "1"])
            .args(["--max-context", "8192", "--model"])
            .arg(model)
            .arg("--pack-cache")
            .arg(dir)
            .arg("--head-screen")
            .arg(dir)
            .env("MOE_PORT", "0")
            .env("MOE_TEST_NULL_DRIVER", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, log) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Ok(entry) = serde_json::from_str::<Value>(&line) {
                    let _ = tx.send(entry);
                } else {
                    eprintln!("{line}");
                }
            }
        });
        Server {
            child,
            address: String::new(),
            backend: String::new(),
            log,
        }
    }

    /// The states of the two files in the order of the log, up to `last`.
    fn until(&mut self, last: &str) -> Vec<String> {
        let deadline = Instant::now() + Duration::from_secs(300);
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let entry = self.log.recv_timeout(left);
            let entry = entry.unwrap_or_else(|e| panic!("no `{last}` after {seen:?}: {e}"));
            let event = entry["event"].as_str().unwrap_or_default();
            if event == "start" {
                self.address = entry["bind"].as_str().unwrap().to_owned();
                self.backend = entry["engine"]["backend"].as_str().unwrap().to_owned();
            }
            if ["accuracy", "preparation", "start"].contains(&event) {
                let state = entry["state"].as_str().unwrap_or_default();
                let name = format!("{event} {state}").trim_end().to_owned();
                if seen.last() != Some(&name) {
                    seen.push(name.clone());
                }
                if name == last {
                    return seen;
                }
            }
        }
    }

    /// Whether it still answers.
    fn answers(&self) -> bool {
        let mut stream = TcpStream::connect(&self.address).unwrap();
        let host = &self.address;
        write!(
            stream,
            "GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut text = String::new();
        stream.read_to_string(&mut text).unwrap();
        text.starts_with("HTTP/1.1 200")
    }
}

/// Both files are seen to in one idle time, the quick one first, and one that cannot be made does
/// not take the other with it. The server that made them had chosen its weights before.
#[test]
fn an_idle_server_makes_both_files_and_changes_nothing_under_way() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-idle").unwrap();
    let dir = base.path().join("cache");
    let mut server = Server::start(base.path(), &model, &dir);
    let seen = server.until("accuracy done");
    let at = |name: &str| {
        let place = seen.iter().position(|s| s == name);
        place.unwrap_or_else(|| panic!("no `{name}`: {seen:?}"))
    };
    assert!(at("accuracy waiting") < at("start"), "{seen:?}");
    assert!(at("start") < at("preparation reading"), "{seen:?}");
    assert!(
        at("preparation skipped") < at("accuracy packing"),
        "{seen:?}"
    );
    assert!(packed(&dir).is_some());
    assert!(!server.backend.contains("feedback"), "{}", server.backend);
    assert!(server.answers());
    drop(server);

    let mut server = Server::start(base.path(), &model, &dir);
    let seen = server.until("start");
    assert!(seen.contains(&"accuracy used".to_owned()), "{seen:?}");
    assert!(server.backend.contains("feedback"), "{}", server.backend);
    drop(server);

    // A file without a record of its sources gets it beside the running server.
    let records = || -> Vec<PathBuf> {
        let files = std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.path());
        let is_record = |f: &PathBuf| f.to_string_lossy().ends_with(".sources.json");
        files.filter(is_record).collect()
    };
    // The usual weights of the first server have one too.
    assert_eq!(records().len(), 2);
    for record in records() {
        std::fs::remove_file(record).unwrap();
    }
    if std::fs::metadata(packed(&dir).unwrap())
        .unwrap()
        .created()
        .is_err()
    {
        return;
    }
    let mut server = Server::start(base.path(), &model, &dir);
    let mut seen = server.until("start");
    // The start does not wait for it: the line comes before or after that of the start.
    if !seen.contains(&"accuracy recorded".to_owned()) {
        seen.extend(server.until("accuracy recorded"));
    }
    assert_eq!(records().len(), 1, "{seen:?}");
    assert!(server.answers());
}
