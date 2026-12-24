//! A toy OpenAI-compatible server with a known timeline.
//!
//! It generates nothing: it emits numbered filler tokens on a fixed schedule. Because the
//! schedule is known, tests can check that the measurement core reports the right numbers,
//! and anyone can try the tool without an engine (`moe-bench toy-server`).
//!
//! The toy "tokenizer" counts whitespace-separated words of all message contents.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Behaviour of the toy server.
#[derive(Debug, Clone)]
pub struct ToyConfig {
    /// Fixed delay before the first token.
    pub first_token_delay: Duration,
    /// Additional delay per uncached prompt token (`None`: no prompt-dependent delay).
    pub prefill_tok_per_s: Option<f64>,
    /// Remember the previous prompt and skip the delay for the common prefix.
    pub prefix_cache: bool,
    /// Rate of the generated tokens.
    pub tok_per_s: f64,
    /// Emit this many tokens as `reasoning_content` before the content.
    pub reasoning_tokens: u64,
    /// Generate the first token without streaming it (like a marker that opens the
    /// reasoning part and never appears as text). It still counts in `usage`.
    pub hidden_first_token: bool,
    /// Send a final chunk with `usage`.
    pub with_usage: bool,
    /// Can send the ids of the generated tokens in every chunk (`token_ids`). It does so
    /// for requests that ask with `return_token_ids: true`, like `moe-server`.
    pub with_token_ids: bool,
    /// Answer a request that carries `return_token_ids` with HTTP 400, like an endpoint
    /// that refuses fields it does not know.
    pub refuse_token_ids_field: bool,
    /// Answer every chat request with this HTTP status instead of a stream.
    pub fail_status: Option<u16>,
    /// Cut the connection after this many tokens, without a terminating event.
    pub drop_after_tokens: Option<u64>,
    /// End the stream with the terminating `[DONE]` event (some servers do not).
    pub send_done: bool,
    /// Offer `GET /health` with an `in_flight` counter.
    pub health: bool,
    /// Extra number added to `in_flight` in the health answer (simulates foreign load).
    pub foreign_in_flight: u64,
    /// Report drafting counters in `usage.draft` as an engine that commits this many tokens
    /// per forward pass would (see [`toy_draft_counts`]). The timeline does not change.
    pub draft_tokens_per_pass: Option<u64>,
    /// Say in `usage` how many prompt tokens were reused.
    pub with_cached_count: bool,
    /// Offer `GET /v1/moe/stats` with running totals that assign the tokens of every answer to
    /// draft sources in these shares.
    pub engine_counters: Option<ToyOrigin>,
    /// Say in the health answer whether context lookup is on (`engine.lookup`).
    pub lookup: Option<bool>,
    /// Put the activity counter of the health answer into an object `requests`.
    pub nested_health: bool,
}

/// How the toy server claims to have produced its tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToyOrigin {
    /// Percent of every answer accepted from the draft head.
    pub mtp_pct: u64,
    /// Percent of every answer accepted from context lookup.
    pub lookup_pct: u64,
    /// Tokens of somebody else that show up in the totals with every answer.
    pub foreign_tokens: u64,
}

/// The drafting counters the toy server reports for `completion` tokens at `per_pass`
/// tokens per pass: `(passes, proposed, accepted)`. Every pass proposes `per_pass` draft
/// tokens and commits one token of its own plus the accepted ones.
#[must_use]
pub fn toy_draft_counts(completion: u64, per_pass: u64) -> (u64, u64, u64) {
    let per_pass = per_pass.max(1);
    let passes = completion.div_ceil(per_pass).max(1);
    let accepted = completion.saturating_sub(passes);
    (passes, passes * per_pass, accepted)
}

impl Default for ToyConfig {
    fn default() -> Self {
        Self {
            first_token_delay: Duration::from_millis(50),
            prefill_tok_per_s: None,
            prefix_cache: false,
            tok_per_s: 200.0,
            reasoning_tokens: 0,
            hidden_first_token: false,
            with_usage: true,
            with_token_ids: false,
            refuse_token_ids_field: false,
            fail_status: None,
            drop_after_tokens: None,
            send_done: true,
            health: true,
            foreign_in_flight: 0,
            draft_tokens_per_pass: None,
            with_cached_count: true,
            engine_counters: None,
            lookup: None,
            nested_health: false,
        }
    }
}

/// What really happened in one finished stream. All times are seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct ToyTimeline {
    /// From the start of the server to the complete request.
    pub received_s: f64,
    /// From the complete request to the time the first token was due.
    pub due_s: f64,
    /// From the complete request to every token as sent, the first one also if it is hidden.
    pub sent_s: Vec<f64>,
}

impl ToyTimeline {
    /// When the first token was sent.
    #[must_use]
    pub fn first_s(&self) -> f64 {
        self.sent_s.first().copied().unwrap_or(0.0)
    }

    /// When the last token was sent.
    #[must_use]
    pub fn last_s(&self) -> f64 {
        self.sent_s.last().copied().unwrap_or(0.0)
    }

    /// Tokens per second after the first one, as sent.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn tok_s(&self) -> f64 {
        self.sent_s.len().saturating_sub(1) as f64 / (self.last_s() - self.first_s())
    }
}

/// Counters the tests can look at.
#[derive(Debug, Default)]
pub struct ToyStats {
    /// Chat requests received.
    pub requests: AtomicU64,
    /// Streams that ended because the client closed the connection.
    pub client_aborts: AtomicU64,
    /// Streams currently running.
    pub in_flight: AtomicU64,
    /// Highest number of simultaneous streams seen.
    pub peak_in_flight: AtomicU64,
    /// Values of the `X-Client-Request-Id` header, in order of arrival.
    pub request_ids: Mutex<Vec<String>>,
    /// What really happened, per finished stream, in the order they ended. The yardstick for
    /// the measurement tests: on a busy machine the server falls behind its own schedule.
    pub timelines: Mutex<Vec<ToyTimeline>>,
    /// Running totals: generated tokens, of those from the draft head, of those from lookup
    /// (see [`ToyConfig::engine_counters`]).
    pub origin: Mutex<(u64, u64, u64)>,
}

/// A running toy server. It stops when dropped.
#[derive(Debug)]
pub struct ToyServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    /// Counters.
    pub stats: Arc<ToyStats>,
    accept_thread: Option<thread::JoinHandle<()>>,
}

struct Shared {
    started: Instant,
    config: ToyConfig,
    stats: Arc<ToyStats>,
    last_prompt: Mutex<Vec<String>>,
}

impl ToyServer {
    /// Starts the server on the loopback interface. Port 0 picks a free port.
    ///
    /// # Errors
    /// Returns the I/O error if the port cannot be bound.
    pub fn start(config: ToyConfig, port: u16) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(ToyStats::default());
        let shared = Arc::new(Shared {
            started: Instant::now(),
            config,
            stats: Arc::clone(&stats),
            last_prompt: Mutex::default(),
        });
        let stop_flag = Arc::clone(&stop);
        let accept_thread = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                if let Ok(stream) = stream {
                    let shared = Arc::clone(&shared);
                    thread::spawn(move || {
                        // A broken connection only ends this one conversation.
                        let _ = handle(stream, &shared);
                    });
                }
            }
        });
        Ok(Self {
            addr,
            stop,
            stats,
            accept_thread: Some(accept_thread),
        })
    }

    /// Base address for a `Target`.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for ToyServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake the blocking accept call so that the thread sees the flag.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

fn send_event(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    let event = format!("data: {payload}\n\n");
    // One write call per event, so that an event is not split over several segments.
    stream.write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())?;
    stream.flush()
}

/// Waits until the deadline. A sleeping thread can wake up many milliseconds late (timer
/// coalescing, most of all for background processes), which would smear the timeline that
/// this server exists to provide. So it sleeps only while the deadline is far away and
/// yields in a loop for the rest. That costs processor time, which is fine for a toy.
fn sleep_until(deadline: Instant) {
    const COARSE: Duration = Duration::from_millis(250);
    loop {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let remaining = deadline - now;
        if remaining > COARSE {
            thread::sleep(remaining - COARSE);
        } else {
            thread::yield_now();
        }
    }
}

fn prompt_words(body: &Value) -> Vec<String> {
    let mut words = Vec::new();
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        for message in messages {
            if let Some(content) = message.get("content").and_then(Value::as_str) {
                words.extend(content.split_whitespace().map(str::to_owned));
            }
        }
    }
    words
}

fn handle(mut stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut content_length = 0_usize;
    let mut request_id = String::new();
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            if name == "content-length" {
                content_length = value.trim().parse().unwrap_or(0);
            } else if name == "x-client-request-id" {
                value.trim().clone_into(&mut request_id);
            }
        }
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let config = &shared.config;
    let stats = &shared.stats;

    if method == "GET" && path == "/health" && config.health {
        let in_flight = stats.in_flight.load(Ordering::Relaxed) + config.foreign_in_flight;
        let mut answer = json!({"status": "ok"});
        if config.nested_health {
            answer["requests"] = json!({"active": in_flight, "queued": 0});
        } else {
            answer["in_flight"] = json!(in_flight);
        }
        if let Some(lookup) = config.lookup {
            answer["engine"] = json!({"lookup": lookup});
        }
        return respond(&mut stream, "200 OK", &answer.to_string());
    }
    if method == "GET" && path == "/v1/moe/stats" && config.engine_counters.is_some() {
        let (tokens, mtp, lookup) = stats.origin.lock().map_or((0, 0, 0), |totals| *totals);
        let answer = json!({"engine": {"completion_tokens": tokens, "draft_sources": [
            {"name": "model", "accepted_tokens": mtp},
            {"name": "lookup", "accepted_tokens": lookup},
        ]}});
        return respond(&mut stream, "200 OK", &answer.to_string());
    }
    if method != "POST" || !path.ends_with("/chat/completions") {
        return respond(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
    }
    if content_length > 64 * 1024 * 1024 {
        return respond(
            &mut stream,
            "413 Payload Too Large",
            r#"{"error":"too large"}"#,
        );
    }
    let mut raw = vec![0_u8; content_length];
    reader.read_exact(&mut raw)?;
    let received = Instant::now();
    stats.requests.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut ids) = stats.request_ids.lock() {
        ids.push(request_id);
    }
    let Ok(body) = serde_json::from_slice::<Value>(&raw) else {
        return respond(&mut stream, "400 Bad Request", r#"{"error":"bad json"}"#);
    };
    if let Some(status) = config.fail_status {
        return respond(
            &mut stream,
            &format!("{status} Toy Failure"),
            r#"{"error":"toy failure"}"#,
        );
    }

    let wants_ids = body.get("return_token_ids").and_then(Value::as_bool) == Some(true);
    if config.refuse_token_ids_field && body.get("return_token_ids").is_some() {
        return respond(
            &mut stream,
            "400 Bad Request",
            r#"{"error":{"message":"unknown field","param":"return_token_ids"}}"#,
        );
    }

    let words = prompt_words(&body);
    let prompt_tokens = words.len() as u64;
    let mut cached_tokens = 0_u64;
    if config.prefix_cache
        && let Ok(mut last) = shared.last_prompt.lock()
    {
        cached_tokens = last.iter().zip(&words).take_while(|(a, b)| a == b).count() as u64;
        last.clone_from(&words);
    }
    let completion_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16)
        .max(1);

    let now_in_flight = stats.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
    stats
        .peak_in_flight
        .fetch_max(now_in_flight, Ordering::Relaxed);
    let result = stream_tokens(
        &mut stream,
        shared,
        received,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        config.with_token_ids && wants_ids,
    );
    stats.in_flight.fetch_sub(1, Ordering::Relaxed);
    if result.is_err() {
        stats.client_aborts.fetch_add(1, Ordering::Relaxed);
    }
    result
}

fn stream_tokens(
    stream: &mut TcpStream,
    shared: &Shared,
    received: Instant,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    send_ids: bool,
) -> std::io::Result<()> {
    let config = &shared.config;
    let mut sent_s = Vec::new();
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )?;
    stream.flush()?;
    #[allow(clippy::cast_precision_loss)]
    let prefill = config.prefill_tok_per_s.map_or(0.0, |rate| {
        (prompt_tokens - cached_tokens.min(prompt_tokens)) as f64 / rate
    });
    let first = received + config.first_token_delay + Duration::from_secs_f64(prefill);
    let interval = 1.0 / config.tok_per_s.max(0.001);
    for index in 0..completion_tokens {
        if config.drop_after_tokens.is_some_and(|limit| index >= limit) {
            // Simulates a crashed engine: the stream just ends.
            return stream.shutdown(std::net::Shutdown::Both);
        }
        #[allow(clippy::cast_precision_loss)]
        sleep_until(first + Duration::from_secs_f64(interval * index as f64));
        let field = if index < config.reasoning_tokens {
            "reasoning_content"
        } else {
            "content"
        };
        let delta = json!({ field: format!("w{index} ") });
        let mut choice = json!({"index": 0, "delta": delta, "finish_reason": null});
        if send_ids {
            choice["token_ids"] = json!([1000 + index]);
        }
        let event = json!({
            "id": "toy", "object": "chat.completion.chunk", "model": "toy",
            "choices": [choice],
        });
        let payload = event.to_string();
        sent_s.push(received.elapsed().as_secs_f64());
        if index == 0 && config.hidden_first_token {
            continue;
        }
        send_event(stream, &payload)?;
    }
    // Before the end of the stream: whoever sees the end also sees it in the totals.
    if let (Some(origin), Ok(mut totals)) = (config.engine_counters, shared.stats.origin.lock()) {
        totals.0 += completion_tokens + origin.foreign_tokens;
        totals.1 += completion_tokens * origin.mtp_pct / 100;
        totals.2 += completion_tokens * origin.lookup_pct / 100;
    }
    if let Ok(mut timelines) = shared.stats.timelines.lock() {
        timelines.push(ToyTimeline {
            received_s: (received - shared.started).as_secs_f64(),
            due_s: (first - received).as_secs_f64(),
            sent_s,
        });
    }
    let done = json!({
        "id": "toy", "object": "chat.completion.chunk", "model": "toy",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
    });
    send_event(stream, &done.to_string())?;
    if config.with_usage {
        let mut usage = json!({
            "id": "toy", "object": "chat.completion.chunk", "model": "toy", "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "completion_tokens_details": {
                    "reasoning_tokens": config.reasoning_tokens.min(completion_tokens)
                },
            },
        });
        if config.with_cached_count {
            usage["usage"]["prompt_tokens_details"] = json!({"cached_tokens": cached_tokens});
        }
        if let Some(per_pass) = config.draft_tokens_per_pass {
            let (passes, proposed, accepted) = toy_draft_counts(completion_tokens, per_pass);
            usage["usage"]["draft"] = json!({
                "passes": passes, "proposed_tokens": proposed, "accepted_tokens": accepted,
            });
        }
        send_event(stream, &usage.to_string())?;
    }
    if config.send_done {
        send_event(stream, "[DONE]")?;
    }
    write!(stream, "0\r\n\r\n")?;
    stream.flush()
}
