//! `moe serve` with a real SIGTERM and conversations on disk: what is not there yet is written
//! before the process ends, and the next start goes on from it.
//!
//! The Vulkan backend runs with the driver that computes nothing (`MOE_TEST_NULL_DRIVER`, only in
//! builds for tests), because only that backend has growing memory. So the text of an answer means
//! nothing here; `moe-engine/tests/reuse.rs` compares tokens. Needs `MOE_TINY_MODEL_DIR`.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use moe_format::testing::TempDir;
use serde_json::{Value, json};

struct Server {
    child: Child,
    address: String,
    log: Receiver<Value>,
}

impl Server {
    fn start(model: &Path, dir: &Path, save_on_stop: &str) -> Server {
        let mut command = Command::new(env!("CARGO_BIN_EXE_moe"));
        // Settings of the developer's shell must not leak into the tests.
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("MOE_") {
                command.env_remove(name);
            }
        }
        let mut child = command
            .args(["serve", "--model-id", "tiny", "--backend", "vulkan"])
            .args(["--users", "2", "--grow-context", "--max-context", "16384"])
            .args(["--disk-keep", "restarts", "--disk-min-tokens", "1024"])
            .args(["--save-on-stop", save_on_stop, "--model"])
            .arg(model)
            .arg("--disk-dir")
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
        let mut server = Server {
            child,
            address: String::new(),
            log,
        };
        server.address = server.event("start")["bind"].as_str().unwrap().to_owned();
        server
    }

    /// The next line of the log about `event`.
    fn event(&self, event: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let entry = self.log.recv_timeout(left);
            let entry = entry.unwrap_or_else(|e| panic!("no line about {event}: {e}"));
            if entry["event"] == event {
                return entry;
            }
        }
    }

    /// Asks `text` and returns how many tokens the prompt has, and how many were there.
    fn ask(&self, text: &str) -> (u64, u64) {
        let body = json!({"messages": [{"role": "user", "content": text}], "max_tokens": 4,
            "temperature": 0})
        .to_string();
        let mut stream = TcpStream::connect(&self.address).unwrap();
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.address,
            body.len()
        )
        .unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
        let body = answer.split_once("\r\n\r\n").unwrap().1;
        let usage = &serde_json::from_str::<Value>(body).unwrap()["usage"];
        let tokens = usage["prompt_tokens"].as_u64().unwrap();
        let there = &usage["prompt_tokens_details"]["cached_tokens"];
        (tokens, there.as_u64().unwrap_or(0))
    }

    /// Sends SIGTERM and waits for the end; the last word about what was saved.
    fn stop(mut self) -> Value {
        let id = self.child.id().to_string();
        let sent = Command::new("kill").args(["-TERM", &id]).status().unwrap();
        assert!(sent.success());
        let saved = self.event("saved_before_stop");
        assert_eq!(self.child.wait().unwrap().code(), Some(0));
        assert!(TcpStream::connect(&self.address).is_err(), "still there");
        saved
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn text(seed: usize) -> String {
    let words: Vec<String> = (0..900)
        .map(|i| format!("word{}", (i * 7 + seed * 131) % 997))
        .collect();
    words.join(" ")
}

#[test]
fn sigterm_saves_conversations_and_the_next_start_goes_on() {
    let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let model = Path::new(&model);
    let scratch = TempDir::new("moe-cli-stop").unwrap();
    let dir = scratch.path().join("conversations");
    let texts = [text(1), text(2)];

    // No time to save: the next start finds nothing.
    let server = Server::start(model, &dir, "0");
    let (tokens, there) = server.ask(&texts[0]);
    assert!(tokens > 1024 && there == 0, "{tokens}, {there}");
    let saved = server.stop();
    assert_eq!(saved["conversations_saved"], 0, "{saved}");
    assert_eq!(saved["not_saved"], 1, "{saved}");

    // Time enough, also for a build without optimization on a busy machine.
    let server = Server::start(model, &dir, "120");
    for text in &texts {
        assert_eq!(server.ask(text).1, 0);
    }
    let saved = server.stop();
    assert_eq!(saved["conversations_saved"], 2, "{saved}");
    assert_eq!(saved["tokens_to_read_again"], 0, "{saved}");

    let server = Server::start(model, &dir, "120");
    for text in &texts {
        let (tokens, there) = server.ask(text);
        println!("{there} of {tokens} tokens were there");
        assert!(there + 64 > tokens, "{there} of {tokens}");
    }
    // All of it is there already.
    let saved = server.stop();
    assert_eq!(saved["tokens_to_read_again"], 0, "{saved}");

    // The disk hangs while the server writes a longer turn: it ends in time all the same, and the
    // turn before is still there.
    let longer = format!("{} {}", texts[0], text(3));
    let server = Server::start(model, &dir, "1");
    let (_, before) = server.ask(&longer);
    let day = dir.join("written-today");
    let pipe = dir.join("pipe");
    let made = Command::new("mkfifo").arg(&pipe).status().unwrap();
    assert!(made.success());
    std::fs::rename(&pipe, &day).unwrap();
    let begun = Instant::now();
    let saved = server.stop();
    let took = begun.elapsed();
    println!("ended after {took:?} with a disk that hangs");
    // One second to save, a moment for the last files, and the rest for a busy machine.
    assert!(took < Duration::from_secs(20), "{took:?}");
    assert_eq!(saved["not_saved"], 1, "{saved}");
    std::fs::remove_file(&day).unwrap();
    let server = Server::start(model, &dir, "0");
    let (tokens, there) = server.ask(&longer);
    println!("{there} of {tokens} tokens were there, {before} before");
    assert!(there == before && there > 1024, "{there}, {before}");
}
