//! Measurement core: one streamed chat completion with a time stamp per chunk.
//!
//! All times come from the monotonic clock (`std::time::Instant`) and are relative to the
//! moment right before the request is handed to the HTTP client. Token counts are never
//! estimated: they come from the `usage` object of the endpoint, and a response without it
//! is reported as incomplete.

use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

/// An OpenAI-compatible endpoint. Nothing in here is ever written to a result file.
#[derive(Debug, Clone)]
pub struct Target {
    /// Base address, with or without a trailing `/v1`.
    pub base_url: String,
    /// Model name sent in the request body.
    pub model: String,
    /// Optional bearer key (read from a file by the command line, never from the environment).
    pub api_key: Option<String>,
    /// Extra fields merged into every request body (for example reasoning switches).
    pub extra_body: Map<String, Value>,
}

impl Target {
    /// Address of the chat completions route.
    #[must_use]
    pub fn chat_url(&self) -> String {
        format!("{}/v1/chat/completions", self.root())
    }

    /// Address of the health route (not part of the OpenAI interface, optional).
    #[must_use]
    pub fn health_url(&self) -> String {
        format!("{}/health", self.root())
    }

    /// Address of the statistics route (not part of the OpenAI interface, optional).
    #[must_use]
    pub fn stats_url(&self) -> String {
        format!("{}/v1/moe/stats", self.root())
    }

    fn root(&self) -> &str {
        let trimmed = self.base_url.trim_end_matches('/');
        trimmed.strip_suffix("/v1").unwrap_or(trimmed)
    }
}

/// Limits and identification of one request.
#[derive(Debug, Clone)]
pub struct RequestOptions {
    /// Value of the `X-Client-Request-Id` header.
    pub request_id: String,
    /// Hard limit for the whole request including the stream.
    pub timeout: Duration,
    /// Close the connection after this many token chunks (abort test).
    pub abort_after_chunks: Option<usize>,
}

/// Token counts as reported by the endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Tokens of the prompt.
    pub prompt_tokens: u64,
    /// Generated tokens (reasoning included).
    pub completion_tokens: u64,
    /// Prompt tokens served from a cache, if the endpoint says so.
    pub cached_tokens: Option<u64>,
    /// Reasoning tokens, if the endpoint says so.
    pub reasoning_tokens: Option<u64>,
    /// Drafting counters, if the endpoint reports them (see [`DraftCounts`]).
    pub draft: Option<DraftCounts>,
}

/// Counters of an engine that drafts tokens and verifies them in one forward pass, read from
/// the optional object `usage.draft` of the final chunk: `passes` (forward passes of the
/// model for this answer), `proposed_tokens` and `accepted_tokens` (draft tokens). Not part
/// of the OpenAI interface; an endpoint that does not send it simply has no draft statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftCounts {
    /// Forward passes of the model that produced the answer.
    pub passes: Option<u64>,
    /// Draft tokens proposed.
    pub proposed_tokens: Option<u64>,
    /// Draft tokens accepted.
    pub accepted_tokens: Option<u64>,
}

/// How a request ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The stream ended normally.
    Complete,
    /// This tool closed the connection on purpose.
    Aborted,
    /// The time limit was reached.
    TimedOut,
    /// The endpoint answered with an HTTP error status.
    HttpStatus(u16),
    /// Connection problem; the text is a category, never an address.
    Transport(&'static str),
    /// The stream ended without a terminating event or contained broken data.
    Truncated,
}

impl Outcome {
    /// Short machine-readable label.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Complete => "complete".into(),
            Self::Aborted => "aborted".into(),
            Self::TimedOut => "timeout".into(),
            Self::HttpStatus(code) => format!("http-{code}"),
            Self::Transport(kind) => format!("transport-{kind}"),
            Self::Truncated => "truncated".into(),
        }
    }
}

/// Everything measured for one streamed request. Seconds since the request was sent.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    /// How the request ended.
    pub outcome: Outcome,
    /// Response headers received.
    pub headers_s: Option<f64>,
    /// First reasoning ("thinking") token.
    pub first_reasoning_s: Option<f64>,
    /// First content token (or tool call).
    pub first_content_s: Option<f64>,
    /// Last chunk that carried reasoning text.
    pub last_reasoning_s: Option<f64>,
    /// Last chunk that carried content (or a tool call).
    pub last_content_s: Option<f64>,
    /// Last chunk that carried generated text.
    pub last_token_s: Option<f64>,
    /// Chunk that carried the finish reason.
    pub finish_s: Option<f64>,
    /// End of the stream.
    pub total_s: f64,
    /// Arrival time of every chunk that carried generated text.
    pub chunk_times_s: Vec<f64>,
    /// Token counts from the endpoint, if it sent any.
    pub usage: Option<Usage>,
    /// Finish reason of the first choice.
    pub finish_reason: Option<String>,
    /// Generated content (kept in memory for follow-up turns, hashing and counting words; written only
    /// with `--keep-texts`).
    pub text: String,
    /// Generated reasoning text (as [`Self::text`]).
    pub reasoning_text: String,
    /// Number of reasoning characters received.
    pub reasoning_chars: usize,
    /// Every event that carried content: when it came, and the length of [`Self::text`] in
    /// bytes after it.
    pub content_events: Vec<(f64, usize)>,
    /// The same for [`Self::reasoning_text`].
    pub reasoning_events: Vec<(f64, usize)>,
    /// Token ids, if the endpoint streams them.
    pub token_ids: Vec<u64>,
}

/// Fewest tokens of a phase for which a rate is reported. Below that, a rate says more about
/// how the endpoint groups its chunks than about its speed.
pub const MIN_PHASE_TOKENS: u64 = 32;

/// How the generated tokens divide into reasoning and answer, see [`StreamTiming::phases`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Phases {
    /// Reasoning tokens.
    pub reasoning_tokens: u64,
    /// All other generated tokens.
    pub answer_tokens: u64,
    /// Rate from the first to the last reasoning token.
    pub reasoning_tok_s: Option<f64>,
    /// Rate from the first to the last token of the answer.
    pub answer_tok_s: Option<f64>,
}

impl StreamTiming {
    /// A stream that ended this way before anything arrived.
    #[must_use]
    pub fn empty(outcome: Outcome, total_s: f64) -> Self {
        Self {
            outcome,
            headers_s: None,
            first_reasoning_s: None,
            first_content_s: None,
            last_reasoning_s: None,
            last_content_s: None,
            last_token_s: None,
            finish_s: None,
            total_s,
            chunk_times_s: Vec::new(),
            usage: None,
            finish_reason: None,
            text: String::new(),
            reasoning_text: String::new(),
            reasoning_chars: 0,
            content_events: Vec::new(),
            reasoning_events: Vec::new(),
            token_ids: Vec::new(),
        }
    }

    /// Time to the first generated token of any kind.
    #[must_use]
    pub fn first_token_s(&self) -> Option<f64> {
        match (self.first_reasoning_s, self.first_content_s) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// True if the endpoint generated exactly one token that never appeared as text (for
    /// example a marker that opens the reasoning part). Its time is then the arrival of the
    /// finish reason, which ends that one-token answer.
    #[must_use]
    pub fn single_token_not_visible(&self) -> bool {
        self.first_token_s().is_none()
            && self.finish_s.is_some()
            && self.usage.is_some_and(|usage| usage.completion_tokens == 1)
    }

    /// Time to the first generated token, including a single token that never appeared as
    /// text (see [`Self::single_token_not_visible`]).
    #[must_use]
    pub fn first_token_or_finish_s(&self) -> Option<f64> {
        self.first_token_s().or_else(|| {
            if self.single_token_not_visible() {
                self.finish_s
            } else {
                None
            }
        })
    }

    /// Generation rate over the stable window: tokens after the first one divided by the
    /// time from the first to the last token. `None` without `usage`.
    #[must_use]
    pub fn decode_tok_s(&self) -> Option<f64> {
        let usage = self.usage?;
        let window = self.last_token_s? - self.first_token_s()?;
        if usage.completion_tokens < 2 || window <= 0.0 {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        Some((usage.completion_tokens - 1) as f64 / window)
    }

    /// Drafting statistics of this answer, if the endpoint reported its counters:
    /// `(tokens per pass, accepted share in percent, milliseconds per pass)`, each where the
    /// counters allow it. Milliseconds per pass are taken over the generating window: the
    /// passes after the first one, from the first to the last token.
    #[must_use]
    pub fn draft_stats(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let Some(usage) = self.usage else {
            return (None, None, None);
        };
        let Some(draft) = usage.draft else {
            return (None, None, None);
        };
        #[allow(clippy::cast_precision_loss)]
        let per_pass = draft
            .passes
            .filter(|passes| *passes > 0 && usage.completion_tokens >= *passes)
            .map(|passes| usage.completion_tokens as f64 / passes as f64);
        #[allow(clippy::cast_precision_loss)]
        let accepted = match (draft.accepted_tokens, draft.proposed_tokens) {
            (Some(accepted), Some(proposed)) if proposed > 0 && accepted <= proposed => {
                Some(accepted as f64 / proposed as f64 * 100.0)
            }
            _ => None,
        };
        let window = match (self.first_token_s(), self.last_token_s) {
            (Some(first), Some(last)) if last > first => Some(last - first),
            _ => None,
        };
        #[allow(clippy::cast_precision_loss)]
        let pass_ms = match (draft.passes, window) {
            (Some(passes), Some(window)) if passes >= 2 => {
                Some(window * 1000.0 / (passes - 1) as f64)
            }
            _ => None,
        };
        (per_pass, accepted, pass_ms)
    }

    /// Reasoning and answer apart, if the endpoint reports how many tokens were reasoning.
    /// The rate of a phase is its tokens after the first one divided by the time from its
    /// first to its last token. The pause between the two phases belongs to neither. There
    /// is no rate for a phase of fewer than [`MIN_PHASE_TOKENS`] tokens, and none at all if
    /// reasoning went on after the answer had begun.
    #[must_use]
    pub fn phases(&self) -> Option<Phases> {
        let usage = self.usage?;
        let reasoning_tokens = usage.reasoning_tokens?;
        let answer_tokens = usage.completion_tokens.checked_sub(reasoning_tokens)?;
        let apart = match (self.last_reasoning_s, self.first_content_s) {
            (Some(reasoning), Some(answer)) => reasoning <= answer,
            _ => true,
        };
        let rate = |tokens: u64, first: Option<f64>, last: Option<f64>| {
            let window = last? - first?;
            #[allow(clippy::cast_precision_loss)]
            (apart && tokens >= MIN_PHASE_TOKENS && window > 0.0)
                .then(|| (tokens - 1) as f64 / window)
        };
        Some(Phases {
            reasoning_tokens,
            answer_tokens,
            reasoning_tok_s: rate(
                reasoning_tokens,
                self.first_reasoning_s,
                self.last_reasoning_s,
            ),
            answer_tok_s: rate(answer_tokens, self.first_content_s, self.last_content_s),
        })
    }

    /// Prompt tokens the endpoint really read: all but the reused ones. `None` if it does not
    /// say how many it reused.
    #[must_use]
    pub fn cold_prompt_tokens(&self) -> Option<u64> {
        let usage = self.usage?;
        Some(usage.prompt_tokens.saturating_sub(usage.cached_tokens?))
    }

    /// Cold reading rate: the prompt tokens that were really read, divided by the time to the
    /// first token. Reused tokens never count. If the endpoint does not report reused tokens,
    /// all prompt tokens count; the caller must then know that nothing could be reused.
    #[must_use]
    pub fn prefill_tok_s(&self) -> Option<f64> {
        let all = self.usage?.prompt_tokens;
        self.per_ttft(self.cold_prompt_tokens().unwrap_or(all))
    }

    /// Effective reading rate: all prompt tokens, reused ones included, divided by the time to
    /// the first token. It says how soon a prompt was ready, not how fast it was read.
    #[must_use]
    pub fn effective_prefill_tok_s(&self) -> Option<f64> {
        self.per_ttft(self.usage?.prompt_tokens)
    }

    fn per_ttft(&self, tokens: u64) -> Option<f64> {
        let ttft = self.first_token_or_finish_s()?;
        #[allow(clippy::cast_precision_loss)]
        (tokens > 0 && ttft > 0.0).then(|| tokens as f64 / ttft)
    }

    /// True if the stream ended normally.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.outcome == Outcome::Complete
    }
}

/// Builds the request body for a streamed chat completion.
#[must_use]
pub fn chat_body(
    target: &Target,
    messages: &[Value],
    max_tokens: u64,
    sampling: &Map<String, Value>,
    seed: u64,
) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(target.model));
    body.insert("messages".into(), Value::Array(messages.to_vec()));
    body.insert("max_tokens".into(), json!(max_tokens));
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({"include_usage": true}));
    body.insert("seed".into(), json!(seed));
    for (key, value) in sampling {
        body.insert(key.clone(), value.clone());
    }
    for (key, value) in &target.extra_body {
        body.insert(key.clone(), value.clone());
    }
    Value::Object(body)
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        // Explicitly no proxy: the default would read proxy settings from the environment.
        .proxy(None)
        .max_idle_connections(0)
        .build()
        .into()
}

fn classify(error: &ureq::Error) -> Outcome {
    match error {
        ureq::Error::Timeout(_) => Outcome::TimedOut,
        ureq::Error::Io(io) => classify_io(io),
        ureq::Error::ConnectionFailed => Outcome::Transport("connect"),
        ureq::Error::HostNotFound => Outcome::Transport("resolve"),
        _ => Outcome::Transport("other"),
    }
}

fn classify_io(error: &std::io::Error) -> Outcome {
    use std::io::ErrorKind as K;
    match error.kind() {
        K::TimedOut | K::WouldBlock => Outcome::TimedOut,
        K::ConnectionRefused => Outcome::Transport("refused"),
        K::ConnectionReset | K::ConnectionAborted | K::BrokenPipe | K::UnexpectedEof => {
            Outcome::Transport("closed")
        }
        _ => {
            // ureq wraps its own timeout in an io::Error while a body is being read.
            if error.to_string().contains("timeout") {
                Outcome::TimedOut
            } else {
                Outcome::Transport("io")
            }
        }
    }
}

/// Sends one streamed chat completion and records the arrival time of every chunk.
///
/// Never panics and never returns an error: every failure is an [`Outcome`], with whatever
/// was measured up to that point.
#[must_use]
pub fn stream_chat(target: &Target, body: &Value, options: &RequestOptions) -> StreamTiming {
    let payload = body.to_string();
    let mut request = agent(options.timeout)
        .post(target.chat_url())
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .header("X-Client-Request-Id", options.request_id.as_str());
    if let Some(key) = &target.api_key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let start = Instant::now();
    let response = match request.send(payload.as_str()) {
        Ok(response) => response,
        Err(error) => return StreamTiming::empty(classify(&error), start.elapsed().as_secs_f64()),
    };
    let mut timing = StreamTiming::empty(Outcome::Truncated, 0.0);
    timing.headers_s = Some(start.elapsed().as_secs_f64());
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        timing.outcome = Outcome::HttpStatus(status);
        timing.total_s = start.elapsed().as_secs_f64();
        return timing;
    }

    let mut reader = BufReader::new(response.into_body().into_reader());
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                // Some servers close the stream after the final chunk without the
                // terminating event. With a finish reason seen, that is a complete answer.
                if timing.finish_reason.is_some() {
                    timing.outcome = Outcome::Complete;
                }
                break;
            }
            Ok(_) => {}
            Err(error) => {
                timing.outcome = classify_io(&error);
                break;
            }
        }
        let now = start.elapsed().as_secs_f64();
        if now > options.timeout.as_secs_f64() {
            timing.outcome = Outcome::TimedOut;
            break;
        }
        let Some(data) = line.trim_end().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            timing.outcome = Outcome::Complete;
            break;
        }
        let Ok(event) = serde_json::from_str::<Value>(data) else {
            timing.outcome = Outcome::Truncated;
            break;
        };
        absorb_event(&event, now, &mut timing);
        if let Some(limit) = options.abort_after_chunks
            && timing.chunk_times_s.len() >= limit
        {
            timing.outcome = Outcome::Aborted;
            break;
        }
    }
    // Dropping the reader closes the connection; that is how an abort reaches the endpoint.
    drop(reader);
    timing.total_s = start.elapsed().as_secs_f64();
    timing
}

fn non_empty(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

fn absorb_ids(value: Option<&Value>, out: &mut Vec<u64>) {
    if let Some(items) = value.and_then(Value::as_array) {
        out.extend(items.iter().filter_map(Value::as_u64));
    }
}

fn absorb_event(event: &Value, now: f64, timing: &mut StreamTiming) {
    if let Some(usage) = event.get("usage").filter(|usage| usage.is_object()) {
        let number = |name: &str| usage.get(name).and_then(Value::as_u64);
        let detail = |group: &str, name: &str| {
            usage
                .get(group)
                .and_then(|details| details.get(name))
                .and_then(Value::as_u64)
        };
        if let (Some(prompt_tokens), Some(completion_tokens)) =
            (number("prompt_tokens"), number("completion_tokens"))
        {
            let draft = usage
                .get("draft")
                .filter(|draft| draft.is_object())
                .map(|_| DraftCounts {
                    passes: detail("draft", "passes"),
                    proposed_tokens: detail("draft", "proposed_tokens"),
                    accepted_tokens: detail("draft", "accepted_tokens"),
                })
                .filter(|counts| *counts != DraftCounts::default());
            timing.usage = Some(Usage {
                prompt_tokens,
                completion_tokens,
                cached_tokens: detail("prompt_tokens_details", "cached_tokens"),
                reasoning_tokens: detail("completion_tokens_details", "reasoning_tokens"),
                draft,
            });
        }
    }
    absorb_ids(event.get("token_ids"), &mut timing.token_ids);
    let Some(choice) = event.get("choices").and_then(|choices| choices.get(0)) else {
        return;
    };
    if let Some(reason) = non_empty(choice.get("finish_reason")) {
        timing.finish_reason = Some(reason.to_owned());
        timing.finish_s.get_or_insert(now);
    }
    absorb_ids(choice.get("token_ids"), &mut timing.token_ids);
    let Some(delta) = choice.get("delta") else {
        return;
    };
    absorb_ids(delta.get("token_ids"), &mut timing.token_ids);
    let reasoning =
        non_empty(delta.get("reasoning_content")).or_else(|| non_empty(delta.get("reasoning")));
    let content = non_empty(delta.get("content"));
    let tool_call = delta
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    if let Some(text) = reasoning {
        timing.first_reasoning_s.get_or_insert(now);
        timing.last_reasoning_s = Some(now);
        timing.reasoning_chars += text.chars().count();
        timing.reasoning_text.push_str(text);
        timing
            .reasoning_events
            .push((now, timing.reasoning_text.len()));
    }
    if let Some(text) = content {
        timing.first_content_s.get_or_insert(now);
        timing.text.push_str(text);
        timing.content_events.push((now, timing.text.len()));
    }
    if tool_call {
        timing.first_content_s.get_or_insert(now);
    }
    if content.is_some() || tool_call {
        timing.last_content_s = Some(now);
    }
    if reasoning.is_some() || content.is_some() || tool_call {
        timing.last_token_s = Some(now);
        timing.chunk_times_s.push(now);
    }
}

/// What the optional `/health` route says about other work on the endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    /// No health route, or it does not answer with JSON.
    Unknown,
    /// The route answers and reports no active or queued request.
    Idle,
    /// The route answers and reports this many active or queued requests.
    Busy(u64),
    /// The route answers but says nothing about activity.
    UpNoActivityInfo,
}

const ACTIVITY_FIELDS: [&str; 8] = [
    "in_flight",
    "queued",
    "active",
    "active_requests",
    "requests_processing",
    "requests_deferred",
    "slots_processing",
    "busy",
];

/// The body of a successful GET request, sent with the key of the target if it has one.
pub(crate) fn get_text(target: &Target, url: &str) -> Option<String> {
    let mut request = agent(Duration::from_secs(5)).get(url);
    if let Some(key) = &target.api_key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request.call().ok()?;
    if response.status().as_u16() != 200 {
        return None;
    }
    response.body_mut().read_to_string().ok()
}

/// Asks the health route whether the endpoint is busy with something else. The counters may
/// stand at the top of the answer or in an object `requests`.
#[must_use]
pub fn health(target: &Target) -> Health {
    let Some(text) = get_text(target, &target.health_url()) else {
        return Health::Unknown;
    };
    let Ok(Value::Object(fields)) = serde_json::from_str::<Value>(&text) else {
        return Health::UpNoActivityInfo;
    };
    let nested = fields.get("requests").and_then(Value::as_object);
    let mut known = false;
    let mut busy = 0;
    for group in [Some(&fields), nested].into_iter().flatten() {
        for name in ACTIVITY_FIELDS {
            match group.get(name) {
                Some(Value::Number(count)) => {
                    known = true;
                    busy += count.as_u64().unwrap_or(0);
                }
                Some(Value::Bool(flag)) => {
                    known = true;
                    busy += u64::from(*flag);
                }
                _ => {}
            }
        }
    }
    match (known, busy) {
        (false, _) => Health::UpNoActivityInfo,
        (true, 0) => Health::Idle,
        (true, count) => Health::Busy(count),
    }
}

/// Waits until the health route reports no foreign activity. Returns the last state seen.
#[must_use]
pub fn wait_until_idle(target: &Target, max_wait: Duration) -> Health {
    let start = Instant::now();
    loop {
        let state = health(target);
        if !matches!(state, Health::Busy(_)) || start.elapsed() >= max_wait {
            return state;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}
