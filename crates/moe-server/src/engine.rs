//! The boundary between the HTTP server and an inference engine.
//!
//! The server knows nothing about models, backends or caches. It turns a
//! request into prompt tokens and hands them to an [`Engine`], which answers
//! with a stream of [`Event`]s. Dropping the [`EventStream`] cancels the
//! generation; an engine must notice that (a failed
//! [`EventSender::send`] or [`EventSender::is_cancelled`]) and stop working.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::mpsc;

/// What an engine can do for one model; the server rejects requests that
/// need a capability the engine does not report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// The engine can draw the output under a token mask ([`GenerateRequest::mask`]). Without it `response_format` other than `text` is
    /// rejected instead of answered with possibly invalid JSON.
    pub grammar: bool,
    /// The engine can report log probabilities of the generated tokens.
    pub logprobs: bool,
    /// Largest number of alternatives per token the engine can report.
    pub max_top_logprobs: u32,
    /// How the engine cuts pictures into tokens; `None`: requests with pictures are rejected.
    pub pictures: Option<PictureShape>,
}

/// How an image encoder cuts pictures into tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureShape {
    /// Side of a patch in pixels.
    pub patch: u32,
    /// Patches along each side of a token.
    pub merge: u32,
    /// Longest side in pixels; larger pictures are scaled down to it.
    pub max_side: u32,
}

/// A preprocessed picture of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// The number that stands for its first place in the prompt; the others count up from it
    /// ([`Engine::picture_numbers`]).
    pub first: u32,
    /// Its places in the prompt.
    pub places: u32,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Normalised values `[channel, row, column]`.
    pub pixels: Arc<Vec<f32>>,
}

/// A model the engine serves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// Identifier used in the `model` field of requests.
    pub id: String,
    /// Context length in tokens (prompt plus generated tokens).
    pub context_length: u32,
    /// What the engine supports for this model.
    pub capabilities: Capabilities,
}

/// Sampling values the vendor of a model recommends, taken from the model
/// description of the engine. A field that is `None` has no recommendation;
/// the server then uses the neutral value (temperature 1.0, top_p 1.0,
/// top_k off, min_p off).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RecommendedSampling {
    /// Recommended temperature.
    pub temperature: Option<f32>,
    /// Recommended nucleus threshold.
    pub top_p: Option<f32>,
    /// Recommended `top_k` (0 = off).
    pub top_k: Option<u32>,
    /// Recommended `min_p` (0 = off).
    pub min_p: Option<f32>,
}

/// Sampling parameters of one generation, already merged with the server
/// defaults: every field has its final value.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// Temperature; `0.0` means greedy decoding.
    pub temperature: f32,
    /// Nucleus sampling threshold; `1.0` disables it.
    pub top_p: f32,
    /// Keep only the `top_k` most likely tokens; `0` disables it.
    pub top_k: u32,
    /// Drop tokens less likely than `min_p` times the most likely one; `0.0`
    /// disables it.
    pub min_p: f32,
    /// Seed of the request; `None` lets the engine choose.
    pub seed: Option<u64>,
    /// Largest number of tokens to generate; the engine ends with
    /// [`FinishReason::Length`] when it is reached.
    pub max_tokens: u32,
    /// Stop strings of the request. The server enforces them itself on the
    /// answer text and cancels the stream; an engine may ignore them.
    pub stop: Vec<String>,
}

/// Shape the output must have; only sent to engines that report
/// [`Capabilities::grammar`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Grammar {
    /// Any JSON object.
    JsonObject,
    /// JSON that follows this JSON Schema (JSON text of an object).
    JsonSchema(String),
}

/// One generation to run.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    /// [`ModelInfo::id`] of the model to use.
    pub model: String,
    /// The whole prompt as token ids; generation continues after the last.
    pub prompt: Vec<u32>,
    /// Sampling parameters.
    pub sampling: SamplingParams,
    /// Identifier of the conversation for cache placement, derived from the
    /// request field `prompt_cache_key` or, without it, from `user`; `None` if
    /// the client gave neither. The header `X-Client-Request-Id` is not used:
    /// it changes with every request.
    pub conversation: Option<u64>,
    /// Number of alternatives to report per token; `None` if the request did
    /// not ask for log probabilities.
    pub logprobs: Option<u32>,
    /// Output grammar, if the request asked for one.
    pub grammar: Option<Grammar>,
    /// The tokens the output may consist of: the mask for `grammar`, a forced tool call or
    /// strict tool arguments. An engine that cannot keep to it must refuse the request; only
    /// sent to engines that report [`Capabilities::grammar`]. It covers the whole output,
    /// reasoning and control tokens included; the end-of-sequence token is allowed where the
    /// mask may end.
    pub mask: Option<moe_sample::OutputMask>,
    /// The output the client predicted (request field `prediction`), as
    /// tokens. An engine may use it as a draft source; it must not change the
    /// output. Empty if the request had none.
    pub prediction: Vec<u32>,
    /// Texts the answer may repeat although they are not in the prompt in this form: files of
    /// this request without their line numbers ([`crate::Config::copy_numbered`]). For copied
    /// drafts only, each text for itself; they must not change the output. Usually empty.
    pub copy_texts: Vec<Vec<u32>>,
    /// The token the answer most likely begins with ([`crate::ChatCodec::opening`],
    /// [`crate::Config::expect_reasoning`]). An engine may check it as a draft; it must not
    /// change the output.
    pub opening: Option<u32>,
    /// Request field `draft`: whether to compute draft rows for this request; `None` leaves
    /// it to the engine. It must not change the output.
    pub draft: Option<bool>,
    /// Request field `pass_rule` (`limits` or `count`): how the writing requests share the
    /// rows of a pass, if all of them ask for the same. It must not change the output.
    pub pass_rule: Option<String>,
    /// Request field `service_tier: "flex"`, where the server is set to heed it
    /// ([`crate::Config::background`]): nobody waits for this answer, so the engine lets every
    /// other request go first. It must not change the output.
    pub background: bool,
    /// Request field `service_tier: "priority"` or `"fast"`, where the server is set to heed it
    /// ([`crate::Config::priority`]): somebody waits for this answer. It must not change the
    /// output.
    pub urgent: bool,
    /// The pictures of the prompt, in its order.
    pub pictures: Vec<Picture>,
}

/// Log probability of a generated token and of its alternatives, in the
/// distribution of the model: the softmax of the logits at that position,
/// before temperature, `top_p`, `top_k` and `min_p` are applied.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// Natural log of the probability of the chosen token.
    pub logprob: f32,
    /// The most likely tokens at this position with their log probabilities.
    pub top: Vec<(u32, f32)>,
}

/// Why a generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended its turn (end-of-sequence token).
    Stop,
    /// [`SamplingParams::max_tokens`] or the context length was reached.
    Length,
    /// The engine failed; the text is reported to the client.
    Error(String),
}

/// Counters and times reported at the end of a generation.
#[derive(Clone, Debug, PartialEq)]
pub struct Finish {
    /// Why the generation ended.
    pub reason: FinishReason,
    /// Number of prompt tokens.
    pub prompt_tokens: u32,
    /// How many of the prompt tokens came from a cache.
    pub cached_tokens: u32,
    /// Number of generated tokens.
    pub completion_tokens: u32,
    /// Time spent reading the prompt.
    pub prompt_time: Duration,
    /// Time spent generating.
    pub generation_time: Duration,
}

/// One step of a generation.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Progress while reading the prompt. Engines should send it at least
    /// once before the first token, so that the server knows the cache hit
    /// even if it cancels the stream early.
    PromptProgress {
        /// Prompt tokens read so far, including cached ones.
        processed: u32,
        /// Number of prompt tokens.
        total: u32,
        /// Prompt tokens taken from a cache.
        cached: u32,
    },
    /// The request waits for others and goes on by itself. Streams get a comment line, which
    /// clients skip, so that nobody takes the silence for a broken connection.
    Waiting,
    /// A generated token. The end-of-sequence token may be sent or left out.
    Token {
        /// The token id.
        id: u32,
        /// Log probabilities, if the request asked for them.
        logprob: Option<TokenLogprob>,
    },
    /// The last event of every generation that was not cancelled.
    End(Finish),
}

/// A request the engine refuses before it starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// The model id is not served by this engine.
    UnknownModel(String),
    /// The request is not valid for the engine; the text is shown to the
    /// client with HTTP 400.
    Invalid(String),
    /// The engine cannot take the request right now (HTTP 503).
    Busy(String),
    /// The engine is broken (HTTP 500).
    Internal(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::UnknownModel(m) => write!(f, "unknown model {m:?}"),
            EngineError::Invalid(m) => write!(f, "invalid request: {m}"),
            EngineError::Busy(m) => write!(f, "engine busy: {m}"),
            EngineError::Internal(m) => write!(f, "engine error: {m}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Receiving end of a generation. Dropping it cancels the generation.
#[derive(Debug)]
pub struct EventStream {
    rx: mpsc::Receiver<Event>,
    end: Arc<End>,
}

/// Sending end of a generation, held by the engine.
#[derive(Clone, Debug)]
pub struct EventSender {
    // Dropped before `tx`: with the last one the channel is still there to be counted.
    _alive: Arc<Alive>,
    tx: mpsc::Sender<Event>,
}

/// The receiver was dropped: the generation is cancelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

type AtEnd = Box<dyn FnOnce(usize) + Send>;

/// What is to be done when the engine has sent everything.
#[derive(Default)]
struct End {
    state: Mutex<(bool, Option<AtEnd>)>,
}

impl std::fmt::Debug for End {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("End")
    }
}

impl End {
    fn lock(&self) -> std::sync::MutexGuard<'_, (bool, Option<AtEnd>)> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Lives as long as the engine holds a sender.
#[derive(Debug)]
struct Alive {
    tx: mpsc::WeakSender<Event>,
    end: Arc<End>,
}

impl Drop for Alive {
    fn drop(&mut self) {
        let unread = self
            .tx
            .upgrade()
            .map_or(0, |tx| tx.max_capacity() - tx.capacity());
        let then = {
            let mut state = self.end.lock();
            state.0 = true;
            state.1.take()
        };
        if let Some(then) = then {
            then(unread);
        }
    }
}

impl EventStream {
    /// Creates a connected sender and stream. `capacity` is the number of
    /// events the engine may be ahead of the server (at least 1).
    pub fn channel(capacity: usize) -> (EventSender, EventStream) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let end = Arc::<End>::default();
        let _alive = Arc::new(Alive {
            tx: tx.downgrade(),
            end: Arc::clone(&end),
        });
        (EventSender { _alive, tx }, EventStream { rx, end })
    }

    /// The next event; `None` once the engine dropped its sender.
    pub async fn next(&mut self) -> Option<Event> {
        self.rx.recv().await
    }

    /// Calls `then` as soon as the engine has sent its last event, however much of it was read,
    /// with the number of events that were not. If the stream is dropped before, `then` is
    /// dropped with it.
    pub(crate) fn at_end(&self, then: impl FnOnce(usize) + Send + 'static) {
        let mut state = self.end.lock();
        if state.0 {
            drop(state);
            then(self.rx.len());
        } else {
            state.1 = Some(Box::new(then));
        }
    }
}

impl Drop for EventStream {
    fn drop(&mut self) {
        let then = self.end.lock().1.take();
        drop(then);
    }
}

impl EventSender {
    /// Sends an event from async code; waits while the server is behind.
    pub async fn send(&self, event: Event) -> Result<(), Cancelled> {
        self.tx.send(event).await.map_err(|_| Cancelled)
    }

    /// Sends an event from a plain thread (must not be called from async
    /// code).
    pub fn blocking_send(&self, event: Event) -> Result<(), Cancelled> {
        self.tx.blocking_send(event).map_err(|_| Cancelled)
    }

    /// Sends a sign of life, unless something lies there unread: who did not take that needs no
    /// more of them, and they must not take the room of tokens. Never waits.
    pub fn sign_of_life(&self) {
        if self.tx.capacity() == self.tx.max_capacity() {
            let _ = self.tx.try_send(Event::Waiting);
        }
    }

    /// `true` once the stream was dropped; the engine should stop.
    pub fn is_cancelled(&self) -> bool {
        self.tx.is_closed()
    }

    /// Completes when the stream is dropped.
    pub async fn cancelled(&self) {
        self.tx.closed().await;
    }
}

/// An inference engine as the server sees it.
pub trait Engine: Send + Sync + 'static {
    /// The models this engine serves; the first one is the default.
    fn models(&self) -> Vec<ModelInfo>;

    /// Starts a generation. Must return quickly: the work happens while the
    /// stream is read. The generation stops when the stream is dropped.
    fn generate(&self, request: GenerateRequest) -> Result<EventStream, EngineError>;

    /// The sampling values the vendor of `model` recommends, from the model
    /// description of the engine. The server uses them for fields a request
    /// leaves out, unless the operator set a `MOE_DEFAULT_*` variable, and
    /// shows them in `/health`. The default is "no recommendation".
    fn recommended_sampling(&self, model: &str) -> Option<RecommendedSampling> {
        let _ = model;
        None
    }

    /// Where [`Engine::recommended_sampling`] comes from, in words (for
    /// example the model family whose vendor recommends the values); shown in
    /// `/health` as `defaults.sampling_origin`. The default is `None`.
    fn recommended_sampling_origin(&self, model: &str) -> Option<String> {
        let _ = model;
        None
    }

    /// The number of the first place of a picture whose preprocessed pixels have this SHA-256
    /// digest. Two pictures must never share a number: the numbers are what tells them apart
    /// when a prompt is compared with what the engine holds. The default is `None` (the engine
    /// takes no pictures).
    fn picture_numbers(&self, digest: [u8; 32], places: u32) -> Option<u32> {
        let _ = (digest, places);
        None
    }

    /// Counters of the engine as a JSON object, shown under `engine` in
    /// `/v1/moe/stats`. Called for every request of that route, so it should
    /// be cheap. The default is `None` (no `engine` field).
    fn stats(&self) -> Option<serde_json::Value> {
        None
    }

    /// Tokens up to which conversations are answered at once, while the engine still
    /// prepares for longer ones; a longer request waits. `None`: it is ready for all.
    fn ready_up_to(&self) -> Option<u64> {
        None
    }

    /// A short self-description of the engine as a JSON object (backend,
    /// draft settings, ...), shown under `engine` in the start-up log line and
    /// in `/health`. The default is `None`.
    fn describe(&self) -> Option<serde_json::Value> {
        None
    }
}

/// What the [`ToyEngine`] does for the next requests.
#[derive(Clone, Debug)]
pub struct ToyScript {
    /// Tokens to generate, in order.
    pub tokens: Vec<u32>,
    /// Pause before every token.
    pub delay: Duration,
    /// Pause before the first token (reading the prompt).
    pub prompt_delay: Duration,
    /// Reported as cached prompt tokens (capped at the prompt length).
    pub cached_tokens: u32,
    /// End with this error instead of a normal finish.
    pub fail: Option<String>,
    /// Never send [`Event::End`]: drop the sender after the tokens.
    pub drop_without_end: bool,
}

impl Default for ToyScript {
    fn default() -> Self {
        ToyScript {
            tokens: Vec::new(),
            delay: Duration::ZERO,
            prompt_delay: Duration::ZERO,
            cached_tokens: 0,
            fail: None,
            drop_without_end: false,
        }
    }
}

/// Counters of the [`ToyEngine`], for tests.
#[derive(Debug, Default)]
pub struct ToyCounters {
    /// Generations started.
    pub started: AtomicU64,
    /// Generations that sent their `End` event.
    pub finished: AtomicU64,
    /// Generations that noticed a dropped stream.
    pub cancelled: AtomicU64,
    /// Tokens sent over all generations.
    pub tokens_sent: AtomicU64,
}

/// An engine for tests: answers every request with a scripted token
/// sequence. It needs a tokio runtime.
#[derive(Debug)]
pub struct ToyEngine {
    model: ModelInfo,
    script: Mutex<ToyScript>,
    last_request: Mutex<Option<GenerateRequest>>,
    recommended: Mutex<Option<RecommendedSampling>>,
    stats: Mutex<Option<serde_json::Value>>,
    counters: Arc<ToyCounters>,
    pictures: Mutex<Vec<[u8; 32]>>,
}

impl ToyEngine {
    /// A toy engine serving one model.
    pub fn new(model: ModelInfo, script: ToyScript) -> Self {
        ToyEngine {
            model,
            script: Mutex::new(script),
            last_request: Mutex::new(None),
            recommended: Mutex::new(None),
            stats: Mutex::new(None),
            counters: Arc::new(ToyCounters::default()),
            pictures: Mutex::default(),
        }
    }

    /// Sets what [`Engine::recommended_sampling`] answers.
    pub fn set_recommended_sampling(&self, recommended: Option<RecommendedSampling>) {
        *lock(&self.recommended) = recommended;
    }

    /// Sets what [`Engine::stats`] answers.
    pub fn set_stats(&self, stats: Option<serde_json::Value>) {
        *lock(&self.stats) = stats;
    }

    /// Replaces the script for the following requests.
    pub fn set_script(&self, script: ToyScript) {
        *lock(&self.script) = script;
    }

    /// The most recent request passed to [`Engine::generate`].
    pub fn last_request(&self) -> Option<GenerateRequest> {
        lock(&self.last_request).clone()
    }

    /// The counters.
    pub fn counters(&self) -> Arc<ToyCounters> {
        Arc::clone(&self.counters)
    }
}

/// Locks a mutex; a poisoned lock is still usable for these plain values.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Engine for ToyEngine {
    fn models(&self) -> Vec<ModelInfo> {
        vec![self.model.clone()]
    }

    fn generate(&self, request: GenerateRequest) -> Result<EventStream, EngineError> {
        if request.model != self.model.id {
            return Err(EngineError::UnknownModel(request.model));
        }
        let script = lock(&self.script).clone();
        *lock(&self.last_request) = Some(request.clone());
        let counters = Arc::clone(&self.counters);
        counters.started.fetch_add(1, Ordering::SeqCst);
        let (tx, stream) = EventStream::channel(8);
        tokio::spawn(async move {
            if run_script(&tx, &script, &request, &counters).await.is_err() {
                counters.cancelled.fetch_add(1, Ordering::SeqCst);
            }
        });
        Ok(stream)
    }

    fn recommended_sampling(&self, model: &str) -> Option<RecommendedSampling> {
        if model == self.model.id {
            *lock(&self.recommended)
        } else {
            None
        }
    }

    fn recommended_sampling_origin(&self, model: &str) -> Option<String> {
        self.recommended_sampling(model)
            .map(|_| "set by the test with ToyEngine::set_recommended_sampling".to_owned())
    }

    fn stats(&self) -> Option<serde_json::Value> {
        lock(&self.stats).clone()
    }

    fn picture_numbers(&self, digest: [u8; 32], _places: u32) -> Option<u32> {
        self.model.capabilities.pictures?;
        let mut known = lock(&self.pictures);
        let index = known.iter().position(|d| *d == digest).unwrap_or_else(|| {
            known.push(digest);
            known.len() - 1
        });
        Some((1 << 31) + ((index as u32) << 16))
    }

    fn describe(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"name": "toy", "tokens": lock(&self.script).tokens.len()}))
    }
}

/// Waits for `delay`, or returns early with `Cancelled`.
async fn pause(tx: &EventSender, delay: Duration) -> Result<(), Cancelled> {
    if delay.is_zero() {
        return if tx.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        };
    }
    tokio::select! {
        () = tx.cancelled() => Err(Cancelled),
        () = tokio::time::sleep(delay) => Ok(()),
    }
}

async fn run_script(
    tx: &EventSender,
    script: &ToyScript,
    request: &GenerateRequest,
    counters: &ToyCounters,
) -> Result<(), Cancelled> {
    let started = std::time::Instant::now();
    let total = u32::try_from(request.prompt.len()).unwrap_or(u32::MAX);
    let cached = script.cached_tokens.min(total);
    pause(tx, script.prompt_delay).await?;
    tx.send(Event::PromptProgress {
        processed: total,
        total,
        cached,
    })
    .await?;
    let prompt_time = started.elapsed();
    let generation_started = std::time::Instant::now();
    let mut sent = 0u32;
    let mut reason = FinishReason::Stop;
    for &id in &script.tokens {
        if sent >= request.sampling.max_tokens {
            reason = FinishReason::Length;
            break;
        }
        pause(tx, script.delay).await?;
        let logprob = request.logprobs.map(|top| TokenLogprob {
            logprob: -0.25,
            top: (0..top).map(|k| (id + k, -0.25 - k as f32)).collect(),
        });
        tx.send(Event::Token { id, logprob }).await?;
        counters.tokens_sent.fetch_add(1, Ordering::SeqCst);
        sent += 1;
    }
    if script.drop_without_end {
        return Ok(());
    }
    if let Some(message) = &script.fail {
        reason = FinishReason::Error(message.clone());
    }
    tx.send(Event::End(Finish {
        reason,
        prompt_tokens: total,
        cached_tokens: cached,
        completion_tokens: sent,
        prompt_time,
        generation_time: generation_started.elapsed(),
    }))
    .await?;
    counters.finished.fetch_add(1, Ordering::SeqCst);
    Ok(())
}
