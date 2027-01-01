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
    // The reference unless a test chooses: its numbers are the ones the tests know.
    let backend: &[&str] = if extra.contains(&"--backend") {
        &[]
    } else {
        &["--backend", "reference"]
    };
    moe()
        .args(["generate", "--model"])
        .arg(model)
        .args(["--prompt", "Hello, who are you?"])
        .args(backend)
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
    // The machine-readable summary names the settings and where they come from.
    assert_eq!(first["draft"], "gate");
    assert_eq!(first["seed_chosen_by_engine"], false);
    assert_eq!(first["backend"], "moe-ref (scalar CPU reference)");
    let sampler = &first["sampler"];
    assert_eq!(sampler["temperature"], json!(1.0));
    assert_eq!(sampler["min_p"], json!(0.005));
    assert!(
        sampler["source"]["min_p"]
            .as_str()
            .unwrap()
            .contains("vendor recommendation")
    );
    assert!(first["engine"]["mtp_coupled"].as_bool().unwrap());
    assert!(first["engine"]["cache"].is_object());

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
    assert_eq!(a["sampler"]["source"]["temperature"], "command line");
    assert_eq!(a["sampler"]["temperature"], json!(0.0));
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
    // `moe serve` checks its address first, and another program may have the usual port.
    let port = std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .unwrap()
        .port()
        .to_string();
    let missing = scratch.path().join("nothing-here");
    for command in ["generate", "serve"] {
        let mut run = moe();
        run.arg(command).arg("--model").arg(&missing);
        if command == "generate" {
            run.args(["--prompt", "x"]);
        } else {
            run.args(["--port", &port]);
        }
        assert_clean_failure(&run.output().unwrap(), "does not exist");
    }

    // A directory without a model: every missing file is named, before anything is loaded.
    let empty = scratch.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    for command in ["generate", "serve"] {
        let mut run = moe();
        run.arg(command).arg("--model").arg(&empty);
        if command == "generate" {
            run.args(["--prompt", "x"]);
        } else {
            run.args(["--port", &port]);
        }
        assert_clean_failure(
            &run.output().unwrap(),
            "is incomplete, missing: params.json, tekken.json, the weights",
        );
    }

    // A sharded checkpoint with a shard missing.
    let sharded = scratch.path().join("sharded");
    std::fs::create_dir(&sharded).unwrap();
    std::fs::write(sharded.join("params.json"), b"{}").unwrap();
    std::fs::write(sharded.join("tekken.json"), b"{}").unwrap();
    std::fs::write(
        sharded.join("consolidated-00001-of-00002.safetensors"),
        [0u8; 64],
    )
    .unwrap();
    assert_clean_failure(&generate(&sharded, &[]), "shard(s) 2 of 2");

    // params.json that is not JSON.
    let broken = scratch.path().join("broken");
    std::fs::create_dir(&broken).unwrap();
    std::fs::write(broken.join("params.json"), b"{ not json").unwrap();
    std::fs::write(broken.join("tekken.json"), b"{}").unwrap();
    std::fs::write(broken.join("consolidated.safetensors"), [0u8; 64]).unwrap();
    assert_clean_failure(&generate(&broken, &[]), "cannot load the model");

    let Some(model) = model_dir() else { return };
    // Weights cut off in the middle.
    let truncated = scratch.path().join("truncated");
    std::fs::create_dir(&truncated).unwrap();
    std::fs::copy(model.join("params.json"), truncated.join("params.json")).unwrap();
    std::fs::copy(model.join("tekken.json"), truncated.join("tekken.json")).unwrap();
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
    assert_clean_failure(
        &generate(&untokenized, &[]),
        "is incomplete, missing: tekken.json",
    );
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
        .args(["--port", &port])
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
            .args(["--model-id", "tiny", "--backend", "reference"])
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
        if self.child.try_wait().unwrap().is_none() {
            // The process may stop between the check and the signal.
            let _ = Command::new("kill")
                .args(["-TERM", &self.child.id().to_string()])
                .status();
        }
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
    // The vendor's recommendation from the model description is the default of the server.
    let defaults = &health["defaults"];
    assert_eq!(defaults["sampling_source"]["min_p"], "model", "{health}");
    assert_eq!(defaults["min_p"], json!(0.005), "{health}");
    assert_eq!(defaults["temperature"], json!(1.0), "{health}");
    assert_eq!(
        defaults["sampling_origin"],
        "vendor recommendation for the mistral5-nano family"
    );
    assert_eq!(
        health["engine"]["backend"],
        "moe-ref (scalar CPU reference)"
    );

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
    let rows_by_depth = engine["draft_sources"][0]["rows_by_depth"]
        .as_array()
        .unwrap();
    assert_eq!(rows_by_depth.len(), 2, "{engine}");
    assert!(engine["cache"]["hits"].as_u64().unwrap() >= 1);
    assert!(engine["held_conversations"].as_u64().unwrap() >= 1);

    assert_eq!(served.terminate(), Some(0));
}

/// A predicted output over HTTP: the answer is the same, and predicted tokens are accepted.
#[test]
fn a_predicted_output_is_used_as_drafts_and_changes_nothing() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_DRAFT", "4")]);
    let request = chat(json!({"max_tokens": 48, "temperature": 0}));
    let (status, plain) = served.json("POST", "/v1/chat/completions", Some(&request));
    assert_eq!(status, 200, "{plain}");
    let content = plain["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    let before = served.engine_stats()["engine"]["draft_sources"][2].clone();
    assert_eq!(before["name"], "prediction");

    let mut predicted = request.clone();
    predicted["prediction"] = json!({"type": "content", "content": content});
    let (status, answer) = served.json("POST", "/v1/chat/completions", Some(&predicted));
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        answer["choices"][0]["message"],
        plain["choices"][0]["message"]
    );
    let after = served.engine_stats()["engine"]["draft_sources"][2].clone();
    let accepted =
        after["accepted_tokens"].as_u64().unwrap() - before["accepted_tokens"].as_u64().unwrap();
    eprintln!("prediction over HTTP: {accepted} of 48 tokens accepted from the prediction");
    assert!(accepted >= 10, "{after}");

    // Sampled with the vendor's settings, a wrong prediction changes nothing either.
    let sampled = chat(json!({"max_tokens": 24, "seed": 9}));
    let (_, plain) = served.json("POST", "/v1/chat/completions", Some(&sampled));
    let mut wrong = sampled.clone();
    wrong["prediction"] = json!({"type": "content", "content": "Something else entirely."});
    let (_, answer) = served.json("POST", "/v1/chat/completions", Some(&wrong));
    assert_eq!(
        answer["choices"][0]["message"],
        plain["choices"][0]["message"]
    );
    assert_eq!(served.terminate(), Some(0));
}

/// Two chats that share a system text, alternating over HTTP with `prompt_cache_key`: each
/// turn finds its own chat in the cache.
#[test]
fn two_chats_with_the_same_system_text_keep_their_cache_over_http() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_DRAFT", "off")]);
    let system = "You answer briefly and precisely. ".repeat(10);
    let mut histories: Vec<Vec<Value>> = (0..2)
        .map(|chat| {
            vec![
                json!({"role": "system", "content": system}),
                json!({"role": "user", "content": format!("Question number {chat}?")}),
            ]
        })
        .collect();
    for turn in 0..6 {
        let chat = turn % 2;
        let body = json!({
            "model": "tiny",
            "messages": histories[chat],
            "max_tokens": 8,
            "seed": turn,
            "temperature": 0,
            "prompt_cache_key": format!("chat-{chat}"),
        });
        let (status, answer) = served.json("POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 200, "{answer}");
        let usage = &answer["usage"];
        let prompt = usage["prompt_tokens"].as_u64().unwrap();
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        eprintln!("HTTP turn {turn}, chat {chat}: prompt {prompt} tokens, {cached} cached");
        if turn >= 2 {
            // The previous turn of the same chat was kept (the new user message and a few
            // tokens around the answer are read again).
            assert!(cached + 30 >= prompt, "turn {turn}: {cached} of {prompt}");
        }
        let message = answer["choices"][0]["message"].clone();
        let mut assistant = json!({"role": "assistant", "content": message["content"]});
        if let Some(reasoning) = message.get("reasoning_content") {
            assistant["reasoning_content"] = reasoning.clone();
        }
        histories[chat].push(assistant);
        histories[chat].push(json!({"role": "user", "content": "And then?"}));
    }
    let stats = served.engine_stats()["engine"].clone();
    eprintln!("cache counters: {}", stats["cache"]);
    assert!(
        stats["cache"]["keyed_hits"].as_u64().unwrap() >= 4,
        "{stats}"
    );
    assert!(stats["cache"]["forks"].as_u64().unwrap() <= 1, "{stats}");
    assert_eq!(served.terminate(), Some(0));
}

/// The log line of a chat request carries the engine's counters over that request: one
/// request alone, so its passes and generated tokens are its own.
#[test]
fn the_log_line_of_a_chat_names_the_engine_counters_of_the_request() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_DRAFT", "off")]);
    let body = json!({"model": "tiny", "messages": [{"role": "user", "content": "Hello there"}],
        "max_tokens": 6, "temperature": 0});
    let (status, answer) = served.json("POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200, "{answer}");
    let completion = answer["usage"]["completion_tokens"].as_u64().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let line = loop {
        let line = served
            .log
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("a chat log line");
        let entry: Value = serde_json::from_str(&line).unwrap();
        if entry["event"] == "chat" {
            break entry;
        }
    };
    assert_eq!(line["alone"], true, "{line}");
    assert_eq!(line["error"], Value::Null, "{line}");
    let delta = &line["engine_delta"];
    assert_eq!(
        delta["completion_tokens"].as_u64(),
        Some(completion),
        "{line}"
    );
    // Without drafts every generated token after the first comes from one writing pass.
    assert_eq!(delta["passes"].as_u64(), Some(completion), "{line}");
    assert!(delta["prefill_rows"].as_u64().unwrap() > 0, "{line}");
    assert_eq!(served.terminate(), Some(0));
}

/// `moe serve --plan-only` prints the memory plan from the headers and needs no device.
#[test]
fn serve_plan_only_prints_the_memory_plan() {
    let Some(model) = model_dir() else { return };
    let plan = |extra: &[&str]| -> Value {
        let output = moe()
            .args(["serve", "--model"])
            .arg(&model)
            .args([
                "--backend",
                "vulkan",
                "--tier",
                "fast-v0",
                "--max-context",
                "4096",
            ])
            .args(extra)
            .arg("--plan-only")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };
    let free = plan(&[]);
    let weights = free["weight_bytes"].as_u64().unwrap();
    let needed = free["device_bytes_needed"].as_u64().unwrap();
    assert!(needed > weights, "{free}");
    assert_eq!(free["max_context"], 4096);
    assert_eq!(free["fits_max_device_bytes"], Value::Null);
    assert!(
        free["runtime_estimate_bytes"]["kv_and_indexer_stores"]
            .as_u64()
            .unwrap()
            > 0
    );
    let tight = plan(&["--max-gpu-bytes", "1M"]);
    assert_eq!(tight["fits_max_device_bytes"], false, "{tight}");
    let wide = plan(&["--max-gpu-bytes", "64G"]);
    assert_eq!(wide["fits_max_device_bytes"], true, "{wide}");
}

/// The memory limit of the container is said before the device is opened, so before anything is
/// loaded: here there is no device, and the start ends right after it. Nothing is refused.
#[test]
fn a_limit_that_is_too_small_is_said_before_the_load() {
    let Some(model) = model_dir() else { return };
    let system = std::env::temp_dir().join(format!("moe-system-{}", std::process::id()));
    let write = |file: &str, text: &str| {
        let file = system.join(file);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    };
    write("proc/self/cgroup", "0::/\n");
    let mount = "25 30 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
    write("proc/self/mountinfo", mount);
    write("proc/meminfo", "SwapFree: 0 kB\n");
    let start = |limit: &str| -> (Value, String) {
        write("sys/fs/cgroup/memory.max", limit);
        let output = moe()
            .args(["serve", "--backend", "vulkan", "--port", "0"])
            .args(["--max-context", "4096", "--tier", "fast-v0", "--model"])
            .arg(&model)
            .env("MOE_TEST_SYSTEM", &system)
            .env("MOE_VULKAN_LIB", "/nonexistent")
            .env("MOE_ALLOW_UNAUTHENTICATED", "1")
            .output()
            .unwrap();
        let said = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success(), "{said}");
        let mut lines = said.lines();
        let limit = lines
            .by_ref()
            .find_map(|l| {
                let line: Value = serde_json::from_str(l).ok()?;
                (line["event"] == "memory_limit").then_some(line)
            })
            .unwrap_or_else(|| panic!("nothing about the limit: {said}"));
        (limit, lines.collect())
    };
    let (small, after) = start("1000\n");
    assert_eq!(
        (&small["state"], &small["level"]),
        (&"too small".into(), &"warn".into())
    );
    assert!(small["load_least_bytes"].as_u64() <= small["load_most_bytes"].as_u64());
    assert!(small["load_least_bytes"].as_u64() > Some(0));
    // It went on, up to the device.
    assert!(after.contains("cannot load the model"), "{after}");
    let (large, _) = start("8000000000\n");
    assert_eq!(
        (&large["state"], &large["level"]),
        (&"enough".into(), &Value::Null)
    );
    assert_eq!(start("max\n").0["state"], "none");
    let _ = std::fs::remove_dir_all(&system);
}

/// SIGTERM lets a running answer finish within the grace period.
#[test]
fn sigterm_lets_a_running_answer_finish() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_SHUTDOWN_GRACE_S", "60")]);
    let stream = served.send(
        "POST",
        "/v1/chat/completions",
        Some(&chat(json!({"stream": true, "max_tokens": 400}))),
    );
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    assert!(reader.read_line(&mut line).unwrap() > 0);
    let pid = served.child.id().to_string();
    let status = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
    assert!(status.success());
    let mut rest = String::new();
    reader.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("data: [DONE]"), "the answer was cut off");
    assert!(rest.contains("\"finish_reason\":\"length\""));
    assert_eq!(served.terminate(), Some(0));
}

#[test]
fn closing_the_connection_cancels_the_generation_and_sigterm_stops_the_server() {
    let Some(model) = model_dir() else { return };
    let served = Served::start(&model, &[("MOE_SHUTDOWN_GRACE_S", "1")]);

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

    // SIGTERM while a long answer is being streamed: after the grace period of one second
    // the server stops anyway.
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

/// Whether a failed run on the Vulkan backend failed only for want of a device or a shader
/// compiler (then the test cannot run here).
fn no_vulkan_here(output: &Output) -> bool {
    let err = String::from_utf8_lossy(&output.stderr);
    !output.status.success()
        && (err.contains("Vulkan device")
            || err.contains("vulkan loader")
            || err.contains("glslc")
            || err.contains("no vulkan device"))
}

#[test]
fn the_vulkan_backend_writes_the_tokens_of_the_reference() {
    let Some(model) = model_dir() else { return };
    for base in [
        &["--seed", "7", "--max-tokens", "16", "--no-draft"][..],
        &["--seed", "8", "--max-tokens", "16", "--draft", "2"][..],
        &["--seed", "9", "--max-tokens", "12", "--temperature", "0"][..],
    ] {
        let reference = generate_json(&model, &[base, &["--backend", "reference"]].concat());
        let output = generate(&model, &[base, &["--json", "--backend", "vulkan"]].concat());
        if no_vulkan_here(&output) {
            eprintln!(
                "skipped: no Vulkan device or shader compiler here ({})",
                String::from_utf8_lossy(&output.stderr).trim()
            );
            return;
        }
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let vulkan: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(
            vulkan["backend"].as_str().unwrap().starts_with("moe-vk"),
            "{}",
            vulkan["backend"]
        );
        assert_eq!(vulkan["tokens"], reference["tokens"], "{base:?}");
        assert_eq!(vulkan["text"], reference["text"], "{base:?}");
        // Without logprobs the engine reads no logit row from the device.
        assert_eq!(vulkan["engine"]["logit_rows_read"], 0, "{base:?}");
    }
    // The tier fast-v0 on both backends: the same weights, the same tokens.
    let base = ["--seed", "3", "--max-tokens", "12", "--tier", "fast-v0"];
    let reference = generate_json(&model, &[&base[..], &["--backend", "reference"]].concat());
    let vulkan = generate_json(&model, &[&base[..], &["--backend", "vulkan"]].concat());
    assert_eq!(vulkan["tokens"], reference["tokens"]);
    assert!(vulkan["backend"].as_str().unwrap().contains("fast-v0"));
    // The default picks the Vulkan backend where it can run.
    let auto = generate_json(
        &model,
        &["--seed", "7", "--max-tokens", "4", "--backend", "auto"],
    );
    assert!(auto["backend"].as_str().unwrap().starts_with("moe-vk"));
}

/// An address the server may not or cannot listen on is reported before the model is loaded,
/// which takes minutes and most of the memory of the machine.
/// Loading takes minutes, so what is wrong with the directory for conversations is said before:
/// here there is no model at all, and that is not what the server ends with.
#[cfg(unix)]
#[test]
fn a_disk_directory_that_cannot_be_used_is_reported_before_loading() {
    use std::os::unix::fs::PermissionsExt as _;
    let scratch = TempDir::new("moe-cli-disk-dir").unwrap();
    let dir = scratch.path().join("conversations");
    let serve = || {
        let output = moe()
            .args(["serve", "--backend", "vulkan", "--grow-context", "--model"])
            .arg(scratch.path().join("no-model"))
            .arg("--disk-dir")
            .arg(&dir)
            .env("MOE_PORT", "0")
            .env("MOE_TEST_NULL_DRIVER", "1")
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    std::fs::create_dir(&dir).unwrap();
    let mode = |bits: u32| std::fs::Permissions::from_mode(bits);
    std::fs::set_permissions(&dir, mode(0o755)).unwrap();
    let said = serve();
    assert!(
        said.contains("--disk-dir") && said.contains("chmod 700"),
        "{said}"
    );
    // A file in its place.
    std::fs::remove_dir(&dir).unwrap();
    std::fs::write(&dir, "").unwrap();
    let said = serve();
    assert!(said.contains("--disk-dir"), "{said}");
    // One that can be used is not in the way, and nothing is left in it.
    std::fs::remove_file(&dir).unwrap();
    let said = serve();
    assert!(
        !said.contains("--disk-dir") && said.contains("no-model"),
        "{said}"
    );
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
}

#[test]
fn a_bad_address_is_reported_before_loading() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let serve = |port: &str, host: &str| {
        let out = moe()
            .args([
                "serve",
                "--model",
                "/nonexistent/model",
                "--backend",
                "reference",
            ])
            .args(["--port", port])
            .env("MOE_HOST", host)
            .output()
            .unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let text = serve(&port, "127.0.0.1");
    assert!(
        text.contains(&format!("cannot listen on 127.0.0.1:{port}")),
        "{text}"
    );
    let text = serve("0", "0.0.0.0");
    assert!(text.contains("without a key"), "{text}");
    // A free address goes on to the model.
    let text = serve("0", "127.0.0.1");
    assert!(!text.contains("cannot listen"), "{text}");
}

/// `moe tune --long` measures what works only with `--grow-context`, and that does not go with
/// the original weights. Who asks for both is told so at once, in the words of the own call.
#[test]
fn tuning_for_long_conversations_says_that_it_needs_the_packed_weights() {
    let begun = std::time::Instant::now();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_moe"))
        .args(["tune", "--model", "/nonexistent/model", "--long"])
        .args(["--prompt-weights", "original"])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        said.contains("--long does not go with --prompt-weights original"),
        "{said}"
    );
    assert!(said.contains("Leave --prompt-weights out"), "{said}");
    assert!(begun.elapsed().as_secs() < 20);
}
