//! Runs `moe generate` and `moe serve` as processes on the public tiny checkpoint.
//!
//! Needs `MOE_TINY_MODEL_DIR`; the tests that use the model skip themselves with a note if it
//! is not set. The error tests run without it.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use moe_format::testing::TempDir;
use serde_json::{Value, json};

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("MOE_TINY_MODEL_DIR") {
        Some(dir) => Some(PathBuf::from(dir)),
        None => {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            None
        }
    }
}

fn moe() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_moe"));
    // Settings of the developer's shell must not leak into the tests.
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("MOE_") {
            command.env_remove(name);
        }
    }
    command
}

fn generate(model: &Path, extra: &[&str]) -> Output {
    moe()
        .args(["generate", "--model"])
        .arg(model)
        .args(["--prompt", "Hello, who are you?"])
        .args(extra)
        .output()
        .unwrap()
}

fn generate_json(model: &Path, extra: &[&str]) -> Value {
    let output = generate(model, &[&["--json"], extra].concat());
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn generate_gives_the_same_tokens_for_a_seed_with_and_without_drafts() {
    let Some(model) = model_dir() else { return };
    let base = ["--seed", "5", "--max-tokens", "24"];
    let first = generate_json(&model, &base);
    let second = generate_json(&model, &base);
    assert_eq!(first["tokens"], second["tokens"]);
    assert_eq!(first["text"], second["text"]);
    assert_eq!(first["tokens"].as_array().unwrap().len(), 24);
    assert_eq!(first["finish_reason"], "length");
    assert_eq!(first["seed"], 5);
    assert_eq!(first["usage"]["completion_tokens"], 24);
    assert!(first["usage"]["prompt_tokens"].as_u64().unwrap() > 5);
    assert!(first["engine"]["passes"].as_u64().unwrap() > 0);

    let plain = generate_json(&model, &[&base[..], &["--no-draft"]].concat());
    assert_eq!(plain["tokens"], first["tokens"]);
    assert_eq!(plain["engine"]["draft_rows"], 0);
    let forced = generate_json(&model, &[&base[..], &["--draft", "3"]].concat());
    assert_eq!(forced["tokens"], first["tokens"]);
    assert!(forced["engine"]["draft_rows"].as_u64().unwrap() > 0);
    assert!(forced["engine"]["mtp_steps"].as_u64().unwrap() > 0);

    let other = generate_json(&model, &["--seed", "6", "--max-tokens", "24"]);
    assert_ne!(other["tokens"], first["tokens"]);

    // Sampler flags reach the engine: greedy does not depend on the seed.
    let greedy = ["--temperature", "0", "--max-tokens", "12"];
    let a = generate_json(&model, &[&greedy[..], &["--seed", "1"]].concat());
    let b = generate_json(&model, &[&greedy[..], &["--seed", "2"]].concat());
    assert_eq!(a["tokens"], b["tokens"]);
    let filtered = generate_json(
        &model,
        &[
            "--seed",
            "5",
            "--max-tokens",
            "12",
            "--temperature",
            "0.7",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
            "--min-p",
            "0.01",
        ],
    );
    assert_eq!(filtered["tokens"].as_array().unwrap().len(), 12);
}

#[test]
fn generate_streams_text_to_stdout_and_counters_to_stderr() {
    let Some(model) = model_dir() else { return };
    let output = generate(&model, &["--seed", "5", "--max-tokens", "16"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let json = generate_json(&model, &["--seed", "5", "--max-tokens", "16"]);
    assert_eq!(text.trim_end_matches('\n'), json["text"].as_str().unwrap());
    let counters = String::from_utf8(output.stderr).unwrap();
    assert!(counters.contains("generated: 16 tokens"), "{counters}");
    assert!(counters.contains("seed: 5"), "{counters}");
    assert!(counters.contains("passes:"), "{counters}");

    // Without a seed the engine chooses one and says which.
    let unseeded = generate_json(&model, &["--max-tokens", "4"]);
    assert!(unseeded["seed"].is_u64());
    assert_eq!(unseeded["engine"]["seeds_chosen"], 1);
}

fn assert_clean_failure(output: &Output, needle: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.starts_with("moe: "), "{stderr}");
    assert!(stderr.contains(needle), "expected {needle:?} in: {stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(output.stdout.is_empty());
}

#[test]
fn a_wrong_path_or_a_broken_model_fails_with_a_clear_message() {
    let scratch = TempDir::new("moe-cli-engine").unwrap();
    let missing = scratch.path().join("nothing-here");
    for command in ["generate", "serve"] {
        let mut run = moe();
        run.arg(command).arg("--model").arg(&missing);
        if command == "generate" {
            run.args(["--prompt", "x"]);
        }
        assert_clean_failure(&run.output().unwrap(), "does not exist");
    }

    // A directory without a model.
    let empty = scratch.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    assert_clean_failure(&generate(&empty, &[]), "cannot load the model");

    // params.json that is not JSON.
    let broken = scratch.path().join("broken");
    std::fs::create_dir(&broken).unwrap();
    std::fs::write(broken.join("params.json"), b"{ not json").unwrap();
    std::fs::write(broken.join("consolidated.safetensors"), [0u8; 64]).unwrap();
    assert_clean_failure(&generate(&broken, &[]), "cannot load the model");

    let Some(model) = model_dir() else { return };
    // Weights cut off in the middle.
    let truncated = scratch.path().join("truncated");
    std::fs::create_dir(&truncated).unwrap();
    std::fs::copy(model.join("params.json"), truncated.join("params.json")).unwrap();
    let weights = std::fs::read(model.join("consolidated.safetensors")).unwrap();
    std::fs::write(
        truncated.join("consolidated.safetensors"),
        &weights[..weights.len() / 3],
    )
    .unwrap();
    assert_clean_failure(&generate(&truncated, &[]), "cannot load the model");

    // A model without its tokenizer.
    let untokenized = scratch.path().join("untokenized");
    std::fs::create_dir(&untokenized).unwrap();
    std::fs::copy(model.join("params.json"), untokenized.join("params.json")).unwrap();
    std::fs::write(untokenized.join("consolidated.safetensors"), &weights).unwrap();
    assert_clean_failure(&generate(&untokenized, &[]), "cannot load the tokenizer");
    std::fs::write(untokenized.join("tekken.json"), b"[1, 2").unwrap();
    assert_clean_failure(&generate(&untokenized, &[]), "cannot load the tokenizer");

    // Settings the sampler or the engine refuse.
    assert_clean_failure(
        &generate(&model, &["--temperature", "-1"]),
        "invalid request",
    );
    assert_clean_failure(&generate(&model, &["--top-p", "0"]), "invalid request");
    assert_clean_failure(&generate(&model, &["--draft", "sometimes"]), "draft");
    let output = moe()
        .args(["serve", "--model"])
        .arg(&model)
        .env("MOE_PORT", "not-a-port")
        .output()
        .unwrap();
    assert_clean_failure(&output, "MOE_PORT");
    let output = moe()
        .args(["serve", "--model"])
        .arg(&model)
        .env("MOE_DRAFT", "sometimes")
        .output()
        .unwrap();
    assert_clean_failure(&output, "MOE_DRAFT");
}

/// A running `moe serve`; killed when dropped.
struct Served {
    child: Child,
    address: String,
    log: std::sync::mpsc::Receiver<String>,
}

impl Served {
    fn start(model: &Path, env: &[(&str, &str)]) -> Served {
        let mut command = moe();
        command
            .args(["serve", "--model"])
            .arg(model)
            .args(["--model-id", "tiny"])
            .env("MOE_PORT", "0")
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        for (name, value) in env {
            command.env(name, value);
        }
        let mut child = command.spawn().unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, log) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        let address = loop {
            let line = log
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("the server writes a start line");
            let Ok(entry) = serde_json::from_str::<Value>(&line) else {
                panic!("log line is not JSON: {line}");
            };
            if entry["event"] == "start" {
                break entry["bind"].as_str().unwrap().to_owned();
            }
        };
        assert!(address.starts_with("127.0.0.1:"), "{address}");
        Served {
            child,
            address,
            log,
        }
    }

    fn connect(&self) -> TcpStream {
        let stream = TcpStream::connect(&self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        stream
    }

    fn send(&self, method: &str, path: &str, body: Option<&Value>) -> TcpStream {
        let mut stream = self.connect();
        let body = body.map(Value::to_string).unwrap_or_default();
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.address,
            body.len()
        )
        .unwrap();
        stream
    }

    /// Status and body of a request.
    fn request(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
        let mut stream = self.send(method, path, body);
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").expect("a response head");
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        let chunked = head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked");
        let body = if chunked {
            dechunk(rest)
        } else {
            rest.to_owned()
        };
        (status, body)
    }

    fn json(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        let (status, body) = self.request(method, path, body);
        let value = serde_json::from_str(&body).unwrap_or_else(|_| panic!("not JSON: {body}"));
        (status, value)
    }

    fn engine_stats(&self) -> Value {
        let (status, stats) = self.json("GET", "/v1/moe/stats", None);
        assert_eq!(status, 200);
        stats
    }

    /// Sends SIGTERM and returns the exit code.
    fn terminate(mut self) -> Option<i32> {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .unwrap();
        assert!(status.success());
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            assert!(Instant::now() < deadline, "the server did not stop");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn dechunk(mut rest: &str) -> String {
    let mut body = String::new();
    while let Some((size, tail)) = rest.split_once("\r\n") {
        let size = usize::from_str_radix(size.trim(), 16).unwrap();
        if size == 0 {
            break;
        }
        body.push_str(&tail[..size]);
        rest = &tail[size + 2..];
    }
    body
}

/// The JSON payloads of a stream, without the final `[DONE]`.
fn sse_chunks(body: &str) -> Vec<Value> {
    let mut lines: Vec<&str> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert_eq!(lines.pop(), Some("[DONE]"));
    lines
        .into_iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn chat(extra: Value) -> Value {
    let mut body = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "Hello, who are you?"}],
        "max_tokens": 20,
        "seed": 5,
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

#[test]
fn serve_answers_chat_requests_with_and_without_stream() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_DRAFT", "2")]);

    let (status, models) = served.json("GET", "/v1/models", None);
    assert_eq!(status, 200);
    assert_eq!(models["data"][0]["id"], "tiny");
    let (status, health) = served.json("GET", "/health", None);
    assert_eq!(status, 200, "{health}");
    // The engine's recommendation (min_p 0.005) is the default of the server.
    let defaults = &health["defaults"];
    assert_eq!(defaults["sampling_source"]["min_p"], "model", "{health}");
    assert!((defaults["min_p"].as_f64().unwrap() - 0.005).abs() < 1e-6);

    // Without stream.
    let (status, answer) = served.json("POST", "/v1/chat/completions", Some(&chat(json!({}))));
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["object"], "chat.completion");
    assert_eq!(answer["model"], "tiny");
    let choice = &answer["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["finish_reason"], "length");
    let content = choice["message"]["content"].as_str().unwrap().to_owned();
    let reasoning = choice["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(!content.is_empty() || !reasoning.is_empty());
    let usage = &answer["usage"];
    let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 5);
    assert_eq!(usage["completion_tokens"], 20);
    assert_eq!(usage["total_tokens"], prompt_tokens + 20);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);

    // The same request as a stream: same text, the prompt comes from the held conversation.
    let (status, body) = served.request(
        "POST",
        "/v1/chat/completions",
        Some(&chat(
            json!({"stream": true, "stream_options": {"include_usage": true}}),
        )),
    );
    assert_eq!(status, 200, "{body}");
    let chunks = sse_chunks(&body);
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let mut streamed = String::new();
    let mut streamed_reasoning = String::new();
    let mut finishes = Vec::new();
    for chunk in &chunks {
        if let Some(choice) = chunk["choices"].get(0) {
            streamed.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
            streamed_reasoning
                .push_str(choice["delta"]["reasoning_content"].as_str().unwrap_or(""));
            if !choice["finish_reason"].is_null() {
                finishes.push(choice["finish_reason"].clone());
            }
        }
    }
    assert_eq!(streamed, content);
    assert_eq!(streamed_reasoning, reasoning);
    assert_eq!(finishes, [json!("length")]);
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 20);
    assert_eq!(last["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(
        last["usage"]["prompt_tokens_details"]["cached_tokens"],
        prompt_tokens - 1
    );

    // Another seed gives another text; greedy ignores the seed.
    let (_, other) = served.json(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"seed": 6}))),
    );
    assert_ne!(
        other["choices"][0]["message"],
        answer["choices"][0]["message"]
    );
    let greedy = |seed: u64| {
        served
            .json(
                "POST",
                "/v1/chat/completions",
                Some(&chat(json!({"seed": seed, "temperature": 0}))),
            )
            .1["choices"][0]["message"]
            .clone()
    };
    assert_eq!(greedy(1), greedy(2));

    // Log probabilities.
    let (status, with_logprobs) = served.json(
        "POST",
        "/v1/chat/completions",
        Some(&chat(
            json!({"logprobs": true, "top_logprobs": 2, "max_tokens": 5}),
        )),
    );
    assert_eq!(status, 200, "{with_logprobs}");
    let entries = with_logprobs["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(entries.len(), 5);
    for entry in entries {
        assert!(entry["logprob"].as_f64().unwrap() <= 0.0);
        assert_eq!(entry["top_logprobs"].as_array().unwrap().len(), 2);
    }

    // Requests the engine or the server refuse.
    let (status, error) = served.json(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"model": "another"}))),
    );
    assert_eq!(status, 404, "{error}");
    let (status, error) = served.json(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"response_format": {"type": "json_object"}}))),
    );
    assert_eq!(status, 400, "{error}");

    // Counters of server and engine.
    let stats = served.engine_stats();
    assert_eq!(stats["chat_completed_total"], 6);
    let engine = &stats["engine"];
    assert_eq!(engine["completed"], 6);
    assert_eq!(engine["requests"], 6);
    assert_eq!(engine["completion_tokens"], 20 * 5 + 5);
    assert_eq!(engine["seeds_chosen"], 0);
    assert_eq!(engine["last_seed"], 5);
    assert!(engine["cached_tokens"].as_u64().unwrap() >= prompt_tokens - 1);
    assert!(engine["passes"].as_u64().unwrap() > 0);
    assert!(engine["draft_rows"].as_u64().unwrap() > 0);
    assert!(engine["mtp_steps"].as_u64().unwrap() > 0);
    assert_eq!(engine["draft_sources"][0]["name"], "model");
    assert_eq!(engine["draft_sources"][1]["name"], "lookup");

    assert_eq!(served.terminate(), Some(0));
}

#[test]
fn closing_the_connection_cancels_the_generation_and_sigterm_stops_the_server() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[]);

    // A long answer; the client leaves after a few chunks.
    let stream = served.send(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"stream": true, "max_tokens": 200000}))),
    );
    let mut reader = BufReader::new(stream);
    let mut seen = 0;
    let mut line = String::new();
    while seen < 4 {
        line.clear();
        assert!(
            reader.read_line(&mut line).unwrap() > 0,
            "stream ended early"
        );
        if line.starts_with("data: ") {
            seen += 1;
        }
    }
    drop(reader);
    let deadline = Instant::now() + Duration::from_secs(30);
    let stats = loop {
        let stats = served.engine_stats();
        if stats["engine"]["cancelled"] == 1 && stats["engine"]["active"] == 0 {
            break stats;
        }
        assert!(Instant::now() < deadline, "not cancelled: {stats}");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(stats["chat_cancelled_total"], 1);
    let written = stats["engine"]["completion_tokens"].as_u64().unwrap();
    assert!(written < 100_000, "{written} tokens written");
    // Nothing is written after the cancellation.
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        served.engine_stats()["engine"]["rows"],
        stats["engine"]["rows"]
    );

    // The server still answers, without a seed this time.
    let mut unseeded = chat(json!({"max_tokens": 6}));
    unseeded.as_object_mut().unwrap().remove("seed");
    let (status, answer) = served.json("POST", "/v1/chat/completions", Some(&unseeded));
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["usage"]["completion_tokens"], 6);
    let stats = served.engine_stats();
    assert_eq!(stats["engine"]["seeds_chosen"], 1);
    assert!(stats["engine"]["last_seed"].is_u64());

    // SIGTERM while an answer is being streamed: the server stops anyway.
    let stream = served.send(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"stream": true, "max_tokens": 200000}))),
    );
    let mut reader = BufReader::new(stream);
    line.clear();
    assert!(reader.read_line(&mut line).unwrap() > 0);
    let Served { ref log, .. } = served;
    while log.try_recv().is_ok() {}
    assert_eq!(served.terminate(), Some(0));
}
