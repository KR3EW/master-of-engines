//! The HTTP server: routes, limits, streaming and logging.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use moe_sample::OutputMask;
use moe_tokenizer::{ChatRequest, EncodedPrompt, Message, OutputEvent, is_function_name};
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpSocket};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::api::{ApiError, ChatParams, ParseContext, RawBody};
use crate::codec::{ChatCodec, CodecError, OutputSplitter};
use crate::config::Config;
use crate::config::Defaults;
use crate::engine::{
    Capabilities, Engine, EngineError, Event, EventStream, Finish, FinishReason, GenerateRequest,
    ModelInfo, Picture, SamplingParams,
};
use crate::messages::{self, Stop, Usage, Writer};
use crate::paced::{self, Paced};
use crate::shape::OutputShape;

/// Receives finished log lines (JSON objects without a newline).
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// How long a client has for the end of its answer if the server is to end at once.
const LAST_WORDS: Duration = Duration::from_millis(500);

/// Bodies of the largest size that are read and turned into prompts at the same time. More of
/// them wait before they are read, so that they do not take memory.
const LARGE_AT_ONCE: usize = 16;

/// A body up to this size neither waits for others nor is worth a thread of its own.
const SMALL_BODY: usize = 64 << 10;

/// Longest silence in a stream of the Messages API; clients take a longer one for a dead line.
const PING_AFTER: Duration = Duration::from_secs(5);

/// Where the Messages API lives.
const MESSAGES: &str = "/v1/messages";

/// Header a client may set to name its request; echoed as `X-Request-Id`.
const CLIENT_REQUEST_ID: &str = "x-client-request-id";

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    chat_requests: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    rejected: AtomicU64,
    busy: AtomicU64,
    errors: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    completion_tokens: AtomicU64,
}

struct Inner {
    engine: Arc<dyn Engine>,
    codec: Arc<dyn ChatCodec>,
    config: Config,
    log: LogSink,
    stats: Stats,
    slots: Arc<Semaphore>,
    /// Kilobytes left for bodies above [`SMALL_BODY`] that are not prompts yet.
    unparsed: Arc<Semaphore>,
    /// Kilobytes left for finished answers that nobody has fetched yet.
    unread: Arc<Semaphore>,
    /// The slot of the one request in the background.
    background: Arc<Semaphore>,
    queued: AtomicUsize,
    counter: AtomicU64,
    pictures: crate::pictures::Shelf,
    /// Starts and ends of chat requests, to tell whether a request ran alone.
    chat_events: AtomicU64,
    started: Instant,
    started_unix: u64,
    /// The warning about serving other machines without a key was written.
    warned_unauthenticated: std::sync::atomic::AtomicBool,
}

/// The server: an engine, a codec and a configuration.
#[derive(Clone)]
pub struct Server {
    inner: Arc<Inner>,
}

fn unix_now() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

fn millis(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 1e6).round() / 1e3
}

impl Inner {
    fn log(&self, mut line: Value) {
        if !self.config.log {
            return;
        }
        if let Some(object) = line.as_object_mut() {
            object.insert(
                "ts".to_owned(),
                json!((unix_now().as_secs_f64() * 1e3).round() / 1e3),
            );
        }
        (self.log)(&line.to_string());
    }

    /// Says loudly, once, that other machines can use the server without a key. Called
    /// from `bind` and from `serve`, because an embedding program may use only one.
    fn warn_unauthenticated(&self, address: std::net::IpAddr) {
        if address.is_loopback() || self.config.api_key.is_some() {
            return;
        }
        if self.warned_unauthenticated.swap(true, Ordering::Relaxed) {
            return;
        }
        self.log(json!({"event": "unauthenticated_bind", "level": "warn",
            "message": "MOE_ALLOW_UNAUTHENTICATED is set and there is no MOE_API_KEY: \
                every machine that can reach this address can use the server without a key"}));
    }

    fn active(&self) -> usize {
        self.config
            .max_concurrent
            .saturating_sub(self.slots.available_permits())
            + (1 - self.background.available_permits().min(1))
    }
}

impl Server {
    /// A server that logs to stderr.
    pub fn new(engine: Arc<dyn Engine>, codec: Arc<dyn ChatCodec>, config: Config) -> Self {
        Self::with_log(engine, codec, config, Arc::new(|line| eprintln!("{line}")))
    }

    /// A server that hands its log lines to `log`.
    pub fn with_log(
        engine: Arc<dyn Engine>,
        codec: Arc<dyn ChatCodec>,
        config: Config,
        log: LogSink,
    ) -> Self {
        let slots = Arc::new(Semaphore::new(config.max_concurrent));
        Server {
            inner: Arc::new(Inner {
                engine,
                codec,
                unparsed: Arc::new(Semaphore::new(
                    (kilobytes(config.max_body_bytes) as usize)
                        .saturating_mul(LARGE_AT_ONCE)
                        .min(Semaphore::MAX_PERMITS),
                )),
                unread: Arc::new(Semaphore::new(config.max_unread_bytes / 1024)),
                config,
                log,
                stats: Stats::default(),
                slots,
                background: Arc::new(Semaphore::new(1)),
                queued: AtomicUsize::new(0),
                counter: AtomicU64::new(0),
                pictures: crate::pictures::Shelf::default(),
                chat_events: AtomicU64::new(0),
                started: Instant::now(),
                started_unix: unix_now().as_secs(),
                warned_unauthenticated: std::sync::atomic::AtomicBool::new(false),
            }),
        }
    }

    /// The configuration in use.
    pub fn config(&self) -> &Config {
        &self.inner.config
    }

    /// The routes, for embedding into another axum application.
    pub fn router(&self) -> Router {
        let messages_api = if self.inner.config.messages_api {
            Router::new()
                .route(MESSAGES, post(messages_route))
                .route("/v1/messages/count_tokens", post(count_tokens))
        } else {
            Router::new()
        };
        Router::new()
            .merge(messages_api)
            .route("/v1/chat/completions", post(chat))
            .route("/v1/models", get(models))
            .route("/v1/models/{*id}", get(model))
            .route("/health", get(health))
            .route("/v1/moe/stats", get(stats))
            .fallback(not_found)
            .method_not_allowed_fallback(method_not_allowed)
            .layer(middleware::from_fn_with_state(
                Arc::clone(&self.inner),
                front_door,
            ))
            .with_state(Arc::clone(&self.inner))
    }

    /// Whether [`Server::bind`] can work with `config`: the address is allowed and
    /// free now. For programs that load a model for minutes before they bind.
    pub fn check_address(config: &Config) -> std::io::Result<()> {
        check_bind(config, config.host)?;
        std::net::TcpListener::bind((config.host, config.port)).map(drop)
    }

    /// Binds to the configured address. An address other than loopback is
    /// refused without a key, unless the configuration allows it
    /// (`MOE_ALLOW_UNAUTHENTICATED=1`).
    pub async fn bind(&self) -> std::io::Result<TcpListener> {
        check_bind(&self.inner.config, self.inner.config.host)?;
        let address = SocketAddr::new(self.inner.config.host, self.inner.config.port);
        let socket = match address {
            SocketAddr::V4(_) => TcpSocket::new_v4()?,
            SocketAddr::V6(_) => TcpSocket::new_v6()?,
        };
        // As `TcpListener::bind` does it: a new server need not wait for old connections.
        #[cfg(unix)]
        socket.set_reuseaddr(true)?;
        // Accepted connections inherit it.
        socket.set_send_buffer_size(paced::SEND_BUFFER)?;
        socket.bind(address)?;
        let listener = socket.listen(1024)?;
        self.inner.warn_unauthenticated(self.inner.config.host);
        Ok(listener)
    }

    /// Writes the start-up lines and serves until `shutdown` completes.
    ///
    /// After `shutdown` completes no new connections are accepted and idle
    /// ones are closed; running answers may finish for
    /// [`Config::shutdown_grace`], then their connections are closed (which
    /// cancels their generations). A client that takes longer than
    /// [`Config::read_timeout`] to send the head of a request loses the
    /// connection.
    pub async fn serve(
        self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        self.serve_until(listener, shutdown, std::future::pending())
            .await
    }

    /// [`Server::serve`] with an end that waits for nobody: once `at_once` completes after
    /// `shutdown`, whoever is still connected has [`LAST_WORDS`] to take what is there.
    pub async fn serve_until(
        self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
        at_once: impl Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        let inner = &self.inner;
        let config = &inner.config;
        let address = listener.local_addr()?;
        check_bind(config, address.ip())?;
        let models = inner.engine.models();
        for name in &config.unknown_env {
            inner.log(
                json!({"event": "unknown_env", "level": "warn", "name": name,
                "message": "this MOE_ variable is not known and has no effect"}),
            );
        }
        if !address.ip().is_loopback() {
            inner.log(json!({"event": "non_loopback_bind", "level": "warn",
                "auth": config.api_key.is_some(),
                "message": "the server is reachable from other machines"}));
            inner.warn_unauthenticated(address.ip());
        }
        inner.log(json!({
            "event": "start",
            "version": env!("CARGO_PKG_VERSION"),
            "bind": address.to_string(),
            "model": models.first().map(|model| model.id.clone()),
            "context_length": models.first().map(|model| model.context_length),
            "auth": config.api_key.is_some(),
            "cors_origins": config.cors_origins,
            "max_body_bytes": config.max_body_bytes,
            "max_concurrent": config.max_concurrent,
            "background": config.background,
            "priority": config.priority,
            "copy_numbered": config.copy_numbered,
            "expect_reasoning": config.expect_reasoning,
            "messages_api": config.messages_api,
            "max_queue": config.max_queue,
            "queue_timeout_s": config.queue_timeout.as_secs_f64(),
            "idle_timeout_s": config.idle_timeout.map(|d| d.as_secs_f64()),
            "read_timeout_s": config.read_timeout.map(|d| d.as_secs_f64()),
            "write_timeout_s": config.write_timeout.map(|d| d.as_secs_f64()),
            "shutdown_grace_s": config.shutdown_grace.as_secs_f64(),
            "defaults": defaults_json(inner),
            "engine": inner.engine.describe(),
        }));
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let router = self.router();
        let mut connections = tokio::task::JoinSet::new();
        let mut shutdown = std::pin::pin!(shutdown);
        loop {
            tokio::select! {
                () = &mut shutdown => break,
                accepted = listener.accept() => {
                    let stream = match accepted {
                        Ok((stream, _)) => stream,
                        // Out of file descriptors and the like: wait a moment, go on.
                        Err(_) => {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    // Small chunks must leave at once, not wait for more data.
                    let _ = stream.set_nodelay(true);
                    connections.spawn(serve_connection(
                        stream,
                        router.clone(),
                        Arc::clone(inner),
                        stop_rx.clone(),
                    ));
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
        drop(listener);
        let _ = stop_tx.send(true);
        inner.log(json!({"event": "stopping", "active": inner.active(),
            "connections": connections.len(),
            "grace_s": config.shutdown_grace.as_secs_f64()}));
        let too_long = async {
            tokio::select! {
                () = tokio::time::sleep(config.shutdown_grace) => {}
                () = async {
                    at_once.await;
                    tokio::time::sleep(LAST_WORDS).await;
                } => {}
            }
        };
        let drained = tokio::select! {
            () = async { while connections.join_next().await.is_some() {} } => true,
            () = too_long => false,
        };
        if !drained {
            inner.log(json!({"event": "shutdown_timeout", "level": "warn",
                "connections": connections.len(),
                "message": "answers still running were cut off"}));
            connections.abort_all();
            while connections.join_next().await.is_some() {}
        }
        self.inner.log(json!({"event": "stop"}));
        Ok(())
    }
}

/// Serves one connection: HTTP/1.1 with a deadline for the request head,
/// closed gracefully once `stop` turns true.
async fn serve_connection(
    stream: tokio::net::TcpStream,
    router: Router,
    inner: Arc<Inner>,
    mut stop: tokio::sync::watch::Receiver<bool>,
) {
    use tower_service::Service as _;
    let service = hyper::service::service_fn(move |request: Request<hyper::body::Incoming>| {
        let mut router = router.clone();
        async move { router.call(request.map(Body::new)).await }
    });
    let mut builder = hyper::server::conn::http1::Builder::new();
    builder.timer(hyper_util::rt::TokioTimer::new());
    builder.header_read_timeout(inner.config.read_timeout);
    let stalled = Arc::new(AtomicBool::new(false));
    let stream = Paced::new(stream, inner.config.write_timeout, Arc::clone(&stalled));
    let connection = builder.serve_connection(hyper_util::rt::TokioIo::new(stream), service);
    let mut connection = std::pin::pin!(connection);
    let mut stopping = *stop.borrow();
    if stopping {
        connection.as_mut().graceful_shutdown();
    }
    loop {
        tokio::select! {
            _ = connection.as_mut() => {
                if stalled.load(Ordering::Relaxed) {
                    let limit = inner.config.write_timeout.map(|d| d.as_secs_f64());
                    inner.log(json!({"event": "write_timeout", "level": "warn", "limit_s": limit,
                        "message": "a client took nothing of its answer for so long; its connection was closed"}));
                }
                return;
            }
            changed = stop.changed(), if !stopping => {
                if changed.is_err() || *stop.borrow() {
                    stopping = true;
                    connection.as_mut().graceful_shutdown();
                }
            }
        }
    }
}

/// Refuses an address other than loopback when there is no key and the
/// operator did not allow that explicitly.
fn check_bind(config: &Config, address: std::net::IpAddr) -> std::io::Result<()> {
    if address.is_loopback() || config.api_key.is_some() || config.allow_unauthenticated {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!(
            "refusing to serve on {address} without a key: set MOE_API_KEY, bind to loopback, \
             or set MOE_ALLOW_UNAUTHENTICATED=1 to serve other machines without a key"
        ),
    ))
}

/// Where a sampling default comes from.
const FROM_CONFIG: &str = "config";
const FROM_MODEL: &str = "model";
const FROM_NEUTRAL: &str = "neutral";

/// The sampling defaults for `model`: the configuration first, then the
/// recommendation of the model vendor from the engine, then the neutral
/// value. Every sampling field of the result is set; the second value names
/// the source of temperature, top_p, top_k and min_p.
fn resolve_defaults(inner: &Inner, model: Option<&str>) -> (Defaults, [&'static str; 4]) {
    fn pick<T: Copy>(
        config: Option<T>,
        model: Option<T>,
        neutral: T,
        valid: impl Fn(T) -> bool,
    ) -> (T, &'static str) {
        match (config, model.filter(|value| valid(*value))) {
            (Some(value), _) => (value, FROM_CONFIG),
            (None, Some(value)) => (value, FROM_MODEL),
            (None, None) => (neutral, FROM_NEUTRAL),
        }
    }
    let config = &inner.config.defaults;
    let vendor = model
        .and_then(|model| inner.engine.recommended_sampling(model))
        .unwrap_or_default();
    let (temperature, from_temperature) =
        pick(config.temperature, vendor.temperature, 1.0, |v: f32| {
            v.is_finite() && v >= 0.0
        });
    let (top_p, from_top_p) = pick(config.top_p, vendor.top_p, 1.0, |v: f32| {
        v > 0.0 && v <= 1.0
    });
    let (top_k, from_top_k) = pick(config.top_k, vendor.top_k, 0, |_| true);
    let (min_p, from_min_p) = pick(config.min_p, vendor.min_p, 0.0, |v: f32| {
        (0.0..=1.0).contains(&v)
    });
    (
        Defaults {
            temperature: Some(temperature),
            top_p: Some(top_p),
            top_k: Some(top_k),
            min_p: Some(min_p),
            max_tokens: config.max_tokens,
            reasoning_effort: config.reasoning_effort.clone(),
        },
        [from_temperature, from_top_p, from_top_k, from_min_p],
    )
}

/// The defaults of the first model, for `/health` and the start-up line.
fn defaults_json(inner: &Inner) -> Value {
    let models = inner.engine.models();
    let (defaults, sources) = resolve_defaults(inner, models.first().map(|m| m.id.as_str()));
    let supported = inner.codec.reasoning_efforts();
    let model_effort = inner.codec.default_reasoning_effort();
    // The effort a request without one really gets (a configured name the
    // model does not have is mapped, as for a request).
    let reasoning_effort = match &defaults.reasoning_effort {
        Some(name) => crate::api::map_reasoning_effort(name, &supported, model_effort.as_deref()),
        None => model_effort,
    };
    let origin = models
        .first()
        .filter(|_| sources.contains(&FROM_MODEL))
        .and_then(|model| inner.engine.recommended_sampling_origin(&model.id));
    json!({
        "temperature": defaults.temperature.map(shortest),
        "top_p": defaults.top_p.map(shortest),
        "top_k": defaults.top_k,
        "min_p": defaults.min_p.map(shortest),
        "max_tokens": defaults.max_tokens,
        "reasoning_effort": reasoning_effort,
        "sampling_source": {
            "temperature": sources[0],
            "top_p": sources[1],
            "top_k": sources[2],
            "min_p": sources[3],
        },
        "sampling_origin": origin,
    })
}

/// An `f32` as the `f64` with the same shortest decimal form, so that `0.005`
/// is shown as `0.005` and not as `0.004999999888241291`.
fn shortest(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

fn json_response(status: StatusCode, value: &Value) -> Response {
    let mut response = Response::new(Body::from(value.to_string()));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

fn error_response(error: &ApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = json_response(status, &error.to_json());
    if let Some(seconds) = error.retry_after {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(seconds));
    }
    response
}

/// Compares without an early exit, so the time does not tell how many
/// leading bytes match. `expected` must not be empty.
fn constant_time_eq(given: &[u8], expected: &[u8]) -> bool {
    if expected.is_empty() {
        return false;
    }
    let mut difference = given.len() ^ expected.len();
    for (index, &byte) in given.iter().enumerate() {
        difference |= usize::from(byte ^ expected[index % expected.len()]);
    }
    std::hint::black_box(difference) == 0
}

/// The request id: the client's, if it is short and plain, else our own.
#[derive(Clone)]
struct RequestId(String);

/// Marks a response whose log line was already written by the handler.
#[derive(Clone)]
struct Logged;

fn request_id(inner: &Inner, headers: &HeaderMap) -> String {
    let given = headers
        .get(CLIENT_REQUEST_ID)
        .and_then(|value| value.to_str().ok())
        .filter(|id| {
            (1..=128).contains(&id.len())
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
        });
    match given {
        Some(id) => id.to_owned(),
        None => format!(
            "moe-{:x}-{:x}",
            unix_now().as_millis(),
            inner.counter.fetch_add(1, Ordering::Relaxed)
        ),
    }
}

/// Headers a page may read besides those every page may.
const READABLE: &str = "x-request-id, retry-after, x-moe-ignored, x-moe-adjusted";

/// The origin of a request, if it is one of [`Config::cors_origins`].
fn listed_origin(config: &Config, headers: &HeaderMap) -> Option<HeaderValue> {
    let origin = headers.get(header::ORIGIN)?;
    let listed = config.cors_origins.iter();
    let mut listed = listed.filter(|o| o.as_bytes() == origin.as_bytes());
    listed.next().map(|_| origin.clone())
}

/// The answer to the question of a browser whether a page may send a request. It comes without the
/// key, which the browser never sends with the question; the request itself needs it.
fn preflight(headers: &HeaderMap) -> Response {
    let mut response = Response::default();
    *response.status_mut() = StatusCode::NO_CONTENT;
    let answer = response.headers_mut();
    answer.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST"),
    );
    // Client libraries send headers of their own, which the server ignores.
    if let Some(asked) = headers.get(header::ACCESS_CONTROL_REQUEST_HEADERS) {
        answer.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, asked.clone());
    }
    answer.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("600"),
    );
    response
}

/// Runs in front of every route: request id, web pages, key check, log line.
async fn front_door(State(inner): State<Arc<Inner>>, mut request: Request, next: Next) -> Response {
    let started = Instant::now();
    let id = request_id(&inner, request.headers());
    let method = request.method().as_str().to_owned();
    let path = request.uri().path().to_owned();
    inner.stats.requests.fetch_add(1, Ordering::Relaxed);
    request.extensions_mut().insert(RequestId(id.clone()));

    let origin = listed_origin(&inner.config, request.headers());
    let asks = origin.is_some()
        && request.method() == Method::OPTIONS
        && (request.headers()).contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    let messages_api = inner.config.messages_api;
    let for_messages = messages_api && path.starts_with(MESSAGES);
    let authorized = match &inner.config.api_key {
        Some(key) if path != "/health" => {
            let headers = request.headers();
            let bearer = headers
                .get(header::AUTHORIZATION)
                .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
            // Clients of the Messages API send the key in a header of its own.
            let named = headers.get("x-api-key").filter(|_| messages_api);
            [bearer, named.map(HeaderValue::as_bytes)]
                .into_iter()
                .flatten()
                .any(|given| constant_time_eq(given, key.0.as_bytes()))
        }
        _ => true,
    };
    let mut response = if asks {
        preflight(request.headers())
    } else if authorized {
        next.run(request).await
    } else {
        let error = ApiError::new(
            401,
            "authentication_error",
            "invalid_api_key",
            "Missing or wrong API key. Send it as 'Authorization: Bearer <key>'.",
        );
        let mut response = if for_messages {
            messages_error(&error, &id)
        } else {
            error_response(&error)
        };
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        response
    };
    if let Ok(value) = HeaderValue::from_str(&id) {
        if for_messages {
            // Under this name its clients look for it.
            let name = HeaderName::from_static("request-id");
            response.headers_mut().insert(name, value.clone());
        }
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-request-id"), value);
    }
    if !inner.config.cors_origins.is_empty() {
        // Whoever stores answers must not give one page what was meant for another.
        response
            .headers_mut()
            .append(header::VARY, HeaderValue::from_static("Origin"));
    }
    if let Some(origin) = origin {
        // Errors too: a page has to be able to read why.
        let headers = response.headers_mut();
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(READABLE),
        );
    }
    if response.extensions().get::<Logged>().is_none() {
        let status = response.status().as_u16();
        if status >= 500 {
            inner.stats.errors.fetch_add(1, Ordering::Relaxed);
        } else if status >= 400 {
            inner.stats.rejected.fetch_add(1, Ordering::Relaxed);
        }
        // The path is cut: it is chosen by the client.
        let path: String = path.chars().take(64).collect();
        inner.log(json!({
            "event": "request", "id": id, "method": method, "path": path,
            "status": status, "total_ms": millis(started.elapsed()),
        }));
    }
    response
}

async fn not_found(State(inner): State<Arc<Inner>>, request: Request) -> Response {
    let off = !inner.config.messages_api && request.uri().path().starts_with(MESSAGES);
    let hint = if off {
        " The Messages API is switched off; start the server with MOE_MESSAGES_API=1."
    } else if inner.config.messages_api {
        " And POST /v1/messages, POST /v1/messages/count_tokens."
    } else {
        ""
    };
    let known = "Unknown route. Available: POST /v1/chat/completions, GET /v1/models, GET /v1/models/{id}, GET /health, GET /v1/moe/stats.";
    error_response(&ApiError::new(
        404,
        "invalid_request_error",
        "unknown_route",
        format!("{known}{hint}"),
    ))
}

async fn method_not_allowed() -> Response {
    error_response(&ApiError::new(
        405,
        "invalid_request_error",
        "method_not_allowed",
        "This route does not accept the request method.",
    ))
}

/// What engine, codec and configuration can do together.
fn capabilities(inner: &Inner, model: &ModelInfo) -> Capabilities {
    let codec = inner.codec.as_ref();
    let masks = codec.masks().is_some() && codec.output_tokens().is_some();
    Capabilities {
        grammar: model.capabilities.grammar && inner.config.structured_output && masks,
        ..model.capabilities
    }
}

/// The mask of an answer that must have a form. Making it can take a while.
async fn output_mask(
    inner: &Arc<Inner>,
    shape: &OutputShape,
    prompt: &EncodedPrompt,
    chat: &ChatRequest,
) -> Result<OutputMask, ApiError> {
    // The mask begins with the answer. What the client wrote of it is not known to follow it.
    let inside = match chat.messages.last() {
        Some(Message::Assistant { tool_calls, .. }) if !prompt.ends_in_thinking => {
            shape.grammar.is_some() || shape.must_call || !tool_calls.is_empty()
        }
        _ => false,
    };
    if prompt.continues_assistant && inside {
        return Err(ApiError::unsupported(
            "continue_final_message",
            "An answer that must have a form (JSON, a forced or a strict tool call) cannot go on from one the client began.",
        ));
    }
    let shared = Arc::clone(inner);
    let shape = shape.clone();
    let in_thinking = prompt.ends_in_thinking;
    tokio::task::spawn_blocking(move || shape.mask(shared.codec.as_ref(), in_thinking))
        .await
        .map_err(|_| {
            ApiError::new(
                500,
                "server_error",
                "internal_error",
                "Preparing the form of the answer failed.",
            )
        })?
        .map_err(|e| ApiError::invalid(e.param, e.message))
}

fn model_json(inner: &Inner, model: &ModelInfo) -> Value {
    json!({
        "id": model.id,
        "object": "model",
        "created": inner.started_unix,
        "owned_by": "moe",
        "context_length": model.context_length,
        "capabilities": {
            "grammar": capabilities(inner, model).grammar,
            "logprobs": model.capabilities.logprobs,
            "max_top_logprobs": model.capabilities.max_top_logprobs,
            "pictures": model.capabilities.pictures.is_some(),
            "tools": true,
            "reasoning": true,
            "images": false,
        },
    })
}

async fn models(State(inner): State<Arc<Inner>>) -> Response {
    let data: Vec<Value> = inner
        .engine
        .models()
        .iter()
        .map(|model| model_json(&inner, model))
        .collect();
    json_response(StatusCode::OK, &json!({"object": "list", "data": data}))
}

async fn model(State(inner): State<Arc<Inner>>, Path(id): Path<String>) -> Response {
    let models = inner.engine.models();
    match models.iter().find(|model| model.id == id) {
        Some(model) => json_response(StatusCode::OK, &model_json(&inner, model)),
        None => error_response(&unknown_model(&id, &models)),
    }
}

fn unknown_model(id: &str, models: &[ModelInfo]) -> ApiError {
    let known: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
    ApiError {
        param: Some("model".to_owned()),
        ..ApiError::new(
            404,
            "invalid_request_error",
            "model_not_found",
            format!(
                "The model '{}' does not exist. Available: {}.",
                id.chars().take(80).collect::<String>(),
                known.join(", ")
            ),
        )
    }
}

async fn health(State(inner): State<Arc<Inner>>) -> Response {
    let models = inner.engine.models();
    let config = &inner.config;
    let ready = !models.is_empty();
    let body = json!({
        "status": if ready { "ok" } else { "no_model" },
        "version": env!("CARGO_PKG_VERSION"),
        "model": models.first().map(|model| model.id.clone()),
        "models": models.iter().map(|model| model_json(&inner, model)).collect::<Vec<_>>(),
        // Longer requests are taken too: they wait. So `status` is `ok` from the start.
        "ready_up_to_tokens": inner
            .engine
            .ready_up_to()
            .or(models.first().map(|model| u64::from(model.context_length))),
        "requests": {
            "active": inner.active(),
            "queued": inner.queued.load(Ordering::Relaxed),
            "max_concurrent": config.max_concurrent,
            "max_queue": config.max_queue,
        },
        "defaults": defaults_json(&inner),
        "reasoning_efforts": inner.codec.reasoning_efforts(),
        "limits": {
            "max_body_bytes": config.max_body_bytes,
            "queue_timeout_s": config.queue_timeout.as_secs_f64(),
            "idle_timeout_s": config.idle_timeout.map(|d| d.as_secs_f64()),
            "read_timeout_s": config.read_timeout.map(|d| d.as_secs_f64()),
            "write_timeout_s": config.write_timeout.map(|d| d.as_secs_f64()),
            "shutdown_grace_s": config.shutdown_grace.as_secs_f64(),
        },
        "engine": inner.engine.describe(),
        "auth": config.api_key.is_some(),
        "parameters": {
            "supported": crate::api::SUPPORTED,
            "accepted_and_ignored": crate::api::IGNORED,
            "neutral_value_only": crate::api::NEUTRAL_ONLY,
        },
        "uptime_s": inner.started.elapsed().as_secs(),
    });
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    json_response(status, &body)
}

async fn stats(State(inner): State<Arc<Inner>>) -> Response {
    let stats = &inner.stats;
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    json_response(
        StatusCode::OK,
        &json!({
            "uptime_s": inner.started.elapsed().as_secs(),
            "requests_total": load(&stats.requests),
            "chat_requests_total": load(&stats.chat_requests),
            "chat_completed_total": load(&stats.completed),
            "chat_cancelled_total": load(&stats.cancelled),
            "rejected_total": load(&stats.rejected),
            "busy_total": load(&stats.busy),
            "errors_total": load(&stats.errors),
            "prompt_tokens_total": load(&stats.prompt_tokens),
            "cached_tokens_total": load(&stats.cached_tokens),
            "completion_tokens_total": load(&stats.completion_tokens),
            "active": inner.active(),
            "queued": inner.queued.load(Ordering::Relaxed),
            "engine": inner.engine.stats(),
        }),
    )
}

/// Collects what the log line of one chat request needs and writes the line
/// when dropped, so that cancelled requests are logged too. It never holds
/// message content.
struct RequestLog {
    inner: Arc<Inner>,
    id: String,
    api: Api,
    started: Instant,
    status: u16,
    stream: bool,
    model: Option<String>,
    end: &'static str,
    code: Option<&'static str>,
    param: Option<String>,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
    reasoning_effort: Option<String>,
    queue: Duration,
    first_token: Option<Duration>,
    engine_prompt: Option<Duration>,
    engine_generation: Option<Duration>,
    ignored: Vec<String>,
    adjusted: Vec<String>,
    /// The engine's counters when the request came in.
    engine_before: Option<serde_json::Value>,
    /// `chat_events` after the start of this request.
    events_at_start: u64,
    /// The message of an engine error (the engine's own text, never request content).
    engine_error: Option<String>,
}

impl RequestLog {
    fn new(inner: Arc<Inner>, id: String) -> Self {
        inner.stats.chat_requests.fetch_add(1, Ordering::Relaxed);
        let engine_before = inner.engine.stats();
        let events_at_start = inner.chat_events.fetch_add(1, Ordering::SeqCst) + 1;
        RequestLog {
            inner,
            id,
            api: Api::Chat,
            started: Instant::now(),
            status: 0,
            stream: false,
            model: None,
            end: "cancelled",
            code: None,
            param: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            reasoning_effort: None,
            queue: Duration::ZERO,
            first_token: None,
            engine_prompt: None,
            engine_generation: None,
            ignored: Vec::new(),
            adjusted: Vec::new(),
            engine_before,
            events_at_start,
            engine_error: None,
        }
    }

    fn fail(&mut self, error: &ApiError) {
        self.status = error.status;
        if error.code == "engine_error" {
            self.engine_error = Some(error.message.chars().take(300).collect());
        }
        self.end = match error.status {
            429 | 503 => "busy",
            400..=499 => "rejected",
            _ => "error",
        };
        self.code = Some(error.code);
        // Field names come from the client: keep them short.
        self.param = error
            .param
            .as_ref()
            .map(|param| param.chars().take(80).collect());
    }
}

impl Drop for RequestLog {
    fn drop(&mut self) {
        let stats = &self.inner.stats;
        let counter = match self.end {
            "cancelled" => &stats.cancelled,
            "busy" => &stats.busy,
            "rejected" => &stats.rejected,
            "error" => &stats.errors,
            _ => &stats.completed,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        stats
            .prompt_tokens
            .fetch_add(u64::from(self.prompt_tokens), Ordering::Relaxed);
        stats
            .cached_tokens
            .fetch_add(u64::from(self.cached_tokens), Ordering::Relaxed);
        stats
            .completion_tokens
            .fetch_add(u64::from(self.completion_tokens), Ordering::Relaxed);
        let total = self.started.elapsed();
        let generation = self.engine_generation.or_else(|| {
            self.first_token
                .map(|first| total.saturating_sub(first + self.queue))
        });
        // Counters of the engine over this request; they belong to this request alone when no
        // other chat request started or ended in between.
        let alone = self.inner.chat_events.fetch_add(1, Ordering::SeqCst) == self.events_at_start;
        let engine_delta = self
            .engine_before
            .as_ref()
            .zip(self.inner.engine.stats())
            .and_then(|(before, after)| counter_delta(before, &after));
        let rate = generation
            .filter(|time| !time.is_zero() && self.completion_tokens > 0)
            .map(|time| {
                (f64::from(self.completion_tokens) / time.as_secs_f64() * 100.0).round() / 100.0
            });
        let mut line = json!({
            "event": "chat",
            "id": self.id,
            "status": self.status,
            "stream": self.stream,
            "model": self.model,
            "end": self.end,
            "code": self.code,
            "param": self.param,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "reasoning_effort": self.reasoning_effort,
            "queue_ms": millis(self.queue),
            "prompt_ms": self.engine_prompt.map(millis),
            "ttft_ms": self.first_token.map(millis),
            "gen_ms": generation.map(millis),
            "total_ms": millis(total),
            "tok_s": rate,
            "ignored": self.ignored,
            "adjusted": self.adjusted,
            "error": self.engine_error,
            "alone": alone,
            "engine_delta": engine_delta,
        });
        if self.api == Api::Messages {
            line["api"] = json!("messages");
        }
        self.inner.log(line);
    }
}

/// Fields of the engine's counters that are levels, ratios or extremes rather than sums: their
/// difference over a request means nothing, so [`counter_delta`] leaves them out.
const NOT_COUNTERS: &[&str] = &[
    "active",
    "queued",
    "running",
    "held_conversations",
    "held_tokens",
    "held_bytes",
    "max_held_bytes",
    "chunk",
    "acceptance",
    "tokens_per_s",
    "mean_s",
    "max_s",
    "last_s",
    "longest_step_s",
    "mtp_mean_confidence",
    "last_seed",
    "conversations",
    "longest_s",
    "ms_per_pass",
    "device_ms_per_pass",
    "waiting_ms_per_pass",
    "computed_tokens_per_s",
    "effective_tokens_per_s",
];

/// The change of every numeric counter between two snapshots of the engine's counters, with
/// the shape of the snapshot; unchanged counters, texts, flags and the fields named in
/// [`NOT_COUNTERS`] are left out, and so is what fell, because a counter never does. Rates are
/// those of the change ([`add_rates`]). Lists (such as the draft sources) are compared element
/// by element, passes by their number of rows. `None` if nothing changed or a snapshot is
/// missing.
fn counter_delta(
    before: &serde_json::Value,
    after: &serde_json::Value,
) -> Option<serde_json::Value> {
    use serde_json::Value;
    match (before, after) {
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64()) {
                (b > a).then(|| json!(b - a))
            } else {
                let change = ((b.as_f64()? - a.as_f64()?) * 1e6).round() / 1e6;
                (change > 0.0).then(|| json!(change))
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            let mut map: serde_json::Map<String, Value> = b
                .iter()
                .filter(|(key, _)| !NOT_COUNTERS.contains(&key.as_str()))
                .filter_map(|(key, after)| {
                    let before = a.get(key)?;
                    counter_delta(before, after).map(|d| (key.clone(), d))
                })
                .collect();
            add_rates(&mut map);
            (!map.is_empty()).then_some(Value::Object(map))
        }
        // Passes by their number of rows: a number that is new moves the others.
        (Value::Array(a), Value::Array(b)) if b.iter().any(|e| e.get("passes").is_some()) => {
            let none = json!({"passes": 0, "seconds": 0.0});
            let list: Vec<Value> = b
                .iter()
                .filter_map(|after| {
                    let rows = after.get("rows")?;
                    let before = a.iter().find(|e| e.get("rows") == Some(rows));
                    let mut change = counter_delta(before.unwrap_or(&none), after)?;
                    change["rows"] = rows.clone();
                    let (n, s) = (change.get("passes"), change.get("seconds"));
                    if let (Some(n), Some(s)) =
                        (n.and_then(Value::as_f64), s.and_then(Value::as_f64))
                    {
                        change["ms_per_pass"] = json!((s * 1e6 / n).round() / 1e3);
                    }
                    Some(change)
                })
                .collect();
            (!list.is_empty()).then_some(Value::Array(list))
        }
        (Value::Array(a), Value::Array(b)) => {
            let list: Vec<Value> = b
                .iter()
                .enumerate()
                .map(|(i, after)| {
                    a.get(i)
                        .and_then(|before| counter_delta(before, after))
                        .unwrap_or(Value::Null)
                })
                .collect();
            list.iter()
                .any(|v| !v.is_null())
                .then_some(Value::Array(list))
        }
        _ => None,
    }
}

/// Puts the rates of a change next to its sums: tokens over seconds of this change, never the
/// difference of two rates.
fn add_rates(change: &mut serde_json::Map<String, serde_json::Value>) {
    let sum = |keys: [&str; 2]| -> f64 {
        let value = |k| change.get(k).and_then(serde_json::Value::as_f64);
        keys.into_iter().filter_map(value).sum()
    };
    let rate = |of: f64, seconds: f64| {
        (of > 0.0 && seconds > 0.0).then(|| (of / seconds * 1e3).round() / 1e3)
    };
    let rates = [
        (
            "computed_tokens_per_s",
            rate(sum(["computed_tokens", ""]), sum(["computed_seconds", ""])),
        ),
        (
            "effective_tokens_per_s",
            rate(
                sum(["computed_tokens", "reused_tokens"]),
                sum(["computed_seconds", "reuse_seconds"]),
            ),
        ),
    ];
    let per_pass = |names: &[&str]| {
        let passes = change.get("passes").and_then(serde_json::Value::as_f64)?;
        let of = |k: &&str| change.get(*k).and_then(serde_json::Value::as_f64);
        let seconds: f64 = names.iter().filter_map(of).sum();
        (passes > 0.0).then(|| (seconds * 1e6 / passes).round() / 1e3)
    };
    let waits = [
        "read_seconds",
        "engine_seconds",
        "tables_seconds",
        "submit_seconds",
    ];
    let writing = change.contains_key("device_seconds");
    let rates = rates.into_iter().chain([
        (
            "device_ms_per_pass",
            per_pass(&["device_seconds"]).filter(|_| writing),
        ),
        ("waiting_ms_per_pass", per_pass(&waits).filter(|_| writing)),
    ]);
    for (key, value) in rates.collect::<Vec<_>>() {
        if let Some(value) = value {
            change.insert(key.into(), json!(value));
        }
    }
}

/// Counts a waiting request for as long as it lives.
struct Queued<'a>(&'a AtomicUsize);

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn acquire_slot(inner: &Inner, background: bool) -> Result<OwnedSemaphorePermit, ApiError> {
    let slots = if background {
        &inner.background
    } else {
        &inner.slots
    };
    if let Ok(permit) = Arc::clone(slots).try_acquire_owned() {
        return Ok(permit);
    }
    let waiting = inner.queued.fetch_add(1, Ordering::SeqCst);
    let _queued = Queued(&inner.queued);
    if waiting >= inner.config.max_queue {
        return Err(ApiError {
            retry_after: Some(1),
            ..ApiError::new(
                429,
                "rate_limit_error",
                "queue_full",
                format!(
                    "All {} slots are in use and {} requests are already waiting.",
                    inner.config.max_concurrent, inner.config.max_queue
                ),
            )
        });
    }
    let wait = Arc::clone(slots).acquire_owned();
    match tokio::time::timeout(inner.config.queue_timeout, wait).await {
        Ok(Ok(permit)) => Ok(permit),
        _ => Err(ApiError {
            retry_after: Some(1),
            ..ApiError::new(
                503,
                "server_error",
                "engine_busy",
                format!(
                    "No slot became free within {} s.",
                    inner.config.queue_timeout.as_secs_f64()
                ),
            )
        }),
    }
}

/// Kilobytes that hold `bytes`.
fn kilobytes(bytes: usize) -> u32 {
    u32::try_from(bytes / 1024 + 1).unwrap_or(u32::MAX)
}

/// Waits until there is room for a body of up to `bytes`; `None`: a small one needs none.
async fn room_for_body(
    inner: &Inner,
    bytes: usize,
) -> Result<Option<OwnedSemaphorePermit>, ApiError> {
    if bytes <= SMALL_BODY {
        return Ok(None);
    }
    let room = Arc::clone(&inner.unparsed).acquire_many_owned(kilobytes(bytes));
    match tokio::time::timeout(inner.config.queue_timeout, room).await {
        Ok(Ok(permit)) => Ok(Some(permit)),
        _ => Err(ApiError {
            retry_after: Some(1),
            ..ApiError::new(
                503,
                "server_error",
                "engine_busy",
                "Too many large requests arrive at the same time.",
            )
        }),
    }
}

/// Runs `work`, for a large request beside the threads that serve connections: they would all
/// wait for it.
async fn beside<T: Send + 'static>(
    large: bool,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ApiError> {
    if !large {
        return Ok(work());
    }
    tokio::task::spawn_blocking(work).await.map_err(|_| {
        ApiError::new(
            500,
            "server_error",
            "internal_error",
            "Reading the request failed.",
        )
    })
}

fn engine_error(error: EngineError) -> ApiError {
    match error {
        EngineError::UnknownModel(model) => ApiError {
            param: Some("model".to_owned()),
            ..ApiError::new(
                404,
                "invalid_request_error",
                "model_not_found",
                format!("The model '{model}' does not exist."),
            )
        },
        EngineError::Invalid(message) => {
            ApiError::new(400, "invalid_request_error", "invalid_request", message)
        }
        EngineError::Busy(message) => ApiError {
            retry_after: Some(1),
            ..ApiError::new(503, "server_error", "engine_busy", message)
        },
        EngineError::Internal(message) => {
            ApiError::new(500, "server_error", "engine_error", message)
        }
    }
}

/// A response body fed through a channel; dropping it (client gone) closes
/// the channel, which the generation task notices.
struct ChannelBody(mpsc::Receiver<Bytes>);

impl futures_core::Stream for ChannelBody {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|item| item.map(Ok))
    }
}

/// Everything a generation needs after the request was accepted.
struct Job {
    events: EventStream,
    params: ChatParams,
    model: String,
    chat_id: String,
    created: u64,
    prompt_tokens: u32,
    max_tokens: u32,
    ends_in_thinking: bool,
    /// The prompt offered tools. Without them a call the model writes anyway is text.
    offers_tools: bool,
    /// The answer ends after its first tool call.
    single_call: bool,
    /// The end of the context comes before the limit of the request.
    context_full: bool,
    _held: Held,
}

/// The slot of a request; once the engine is done with it, its share of [`Inner::unread`].
type Held = Arc<Mutex<Option<OwnedSemaphorePermit>>>;

/// Gives the slot back as soon as the engine is done, not when the client has fetched everything:
/// one that stopped reading would keep others out. What it has not fetched stays in the channel.
fn hold(inner: &Inner, slot: OwnedSemaphorePermit, events: &EventStream, top: u32) -> Held {
    let held = Held::default();
    let (unread, keep) = (Arc::clone(&inner.unread), Arc::clone(&held));
    let each = size_of::<Event>() + top as usize * size_of::<(u32, f32)>();
    events.at_end(move |events| {
        let kilobytes = u32::try_from(events * each / 1024 + 1).unwrap_or(u32::MAX);
        // Without room for it the slot stays taken, which limits the memory for these answers.
        let share = unread.try_acquire_many_owned(kilobytes);
        *keep.lock().unwrap_or_else(PoisonError::into_inner) = Some(share.unwrap_or(slot));
    });
    held
}

/// A piece of the answer.
enum Delta {
    Reasoning(String),
    Content(String),
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArguments {
        index: usize,
        text: String,
    },
}

/// The client went away.
struct Gone;

/// Where the pieces go: into one JSON answer or out as SSE chunks.
enum Sink {
    Collect {
        reasoning: String,
        content: String,
        tool_calls: Vec<Value>,
        logprobs: Vec<Value>,
        /// Ids of the generated tokens, if the request asked for them.
        token_ids: Option<Vec<u32>>,
    },
    Stream {
        tx: mpsc::Sender<Bytes>,
        /// `id`, `object`, `created`, `model` of every chunk.
        base: Value,
        include_usage: bool,
        /// Ids of the tokens generated since the last chunk, if the request
        /// asked for them.
        token_ids: Option<Vec<u32>>,
    },
    /// The Messages API.
    Messages {
        /// Where the events go; `None`: the answer is sent in one piece.
        tx: Option<mpsc::Sender<Bytes>>,
        writer: Writer,
        /// When something was sent last.
        last: Instant,
    },
}

impl Sink {
    /// Completes when the client is gone (never for a collected answer,
    /// whose future is dropped instead).
    async fn closed(&self) {
        match self {
            Sink::Collect { .. } | Sink::Messages { tx: None, .. } => std::future::pending().await,
            Sink::Stream { tx, .. } | Sink::Messages { tx: Some(tx), .. } => tx.closed().await,
        }
    }

    async fn send_raw(&mut self, text: String) -> Result<(), Gone> {
        let tx = match self {
            Sink::Collect { .. } | Sink::Messages { tx: None, .. } => return Ok(()),
            Sink::Stream { tx, .. } => tx,
            Sink::Messages {
                tx: Some(tx), last, ..
            } => {
                // While a block is held back there is nothing to send, and that is silence.
                if text.is_empty() {
                    return Ok(());
                }
                *last = Instant::now();
                tx
            }
        };
        tx.send(Bytes::from(text)).await.map_err(|_| Gone)
    }

    /// Completes when a stream of the Messages API was silent for too long; for the others never.
    async fn quiet(&self) {
        match self {
            Sink::Messages {
                tx: Some(_), last, ..
            } => tokio::time::sleep(PING_AFTER.saturating_sub(last.elapsed())).await,
            _ => std::future::pending().await,
        }
    }

    /// Shows a waiting client that the answer is still coming.
    async fn sign_of_life(&mut self) -> Result<(), Gone> {
        let text = match self {
            Sink::Messages { .. } => messages::ping(),
            _ => ": waiting\n\n".to_owned(),
        };
        self.send_raw(text).await
    }

    /// Remembers a generated token for the next chunk (or the answer).
    fn note_token(&mut self, id: u32) {
        if let Sink::Collect { token_ids, .. } | Sink::Stream { token_ids, .. } = self
            && let Some(ids) = token_ids
        {
            ids.push(id);
        }
    }

    async fn chunk(
        &mut self,
        delta: Value,
        finish_reason: Option<&str>,
        logprobs: &mut Vec<Value>,
    ) -> Result<(), Gone> {
        let Sink::Stream {
            base,
            include_usage,
            token_ids,
            ..
        } = self
        else {
            return Ok(());
        };
        let mut chunk = base.clone();
        let logprobs = if logprobs.is_empty() {
            Value::Null
        } else {
            json!({"content": std::mem::take(logprobs)})
        };
        let mut choice = json!({
            "index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish_reason,
        });
        if let Some(ids) = token_ids {
            choice["token_ids"] = json!(std::mem::take(ids));
        }
        chunk["choices"] = json!([choice]);
        if *include_usage {
            chunk["usage"] = Value::Null;
        }
        let line = format!("data: {chunk}\n\n");
        self.send_raw(line).await
    }

    async fn delta(&mut self, delta: Delta, pending_logprobs: &mut Vec<Value>) -> Result<(), Gone> {
        match self {
            Sink::Collect {
                reasoning,
                content,
                tool_calls,
                logprobs,
                ..
            } => {
                logprobs.append(pending_logprobs);
                match delta {
                    Delta::Reasoning(text) => reasoning.push_str(&text),
                    Delta::Content(text) => content.push_str(&text),
                    Delta::ToolStart { id, name, .. } => tool_calls.push(json!({
                        "id": id, "type": "function",
                        "function": {"name": name, "arguments": ""},
                    })),
                    Delta::ToolArguments { index, text } => {
                        if let Some(Value::String(arguments)) = tool_calls
                            .get_mut(index)
                            .map(|call| &mut call["function"]["arguments"])
                        {
                            arguments.push_str(&text);
                        }
                    }
                }
                Ok(())
            }
            Sink::Messages { writer, .. } => {
                let events = match delta {
                    Delta::Reasoning(text) => writer.thinking(&text),
                    Delta::Content(text) => writer.text(&text),
                    Delta::ToolStart { id, name, .. } => writer.call(&id, name),
                    Delta::ToolArguments { text, .. } => {
                        writer.arguments(&text);
                        return Ok(());
                    }
                };
                self.send_raw(events).await
            }
            Sink::Stream { .. } => {
                let delta = match delta {
                    Delta::Reasoning(text) => json!({"reasoning_content": text}),
                    Delta::Content(text) => json!({"content": text}),
                    Delta::ToolStart { index, id, name } => json!({"tool_calls": [{
                        "index": index, "id": id, "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }]}),
                    Delta::ToolArguments { index, text } => json!({"tool_calls": [{
                        "index": index, "function": {"arguments": text},
                    }]}),
                };
                self.chunk(delta, None, pending_logprobs).await
            }
        }
    }
}

/// How a generation ended.
enum Outcome {
    Finished {
        reason: &'static str,
        finish: Option<Finish>,
        /// The stop string that was found.
        sequence: Option<String>,
    },
    Failed(ApiError),
    Gone,
}

/// Holds back the end of the answer text while it could be the beginning of
/// a stop string.
struct StopFilter {
    stops: Vec<String>,
    held: String,
    /// The one that was found.
    found: Option<String>,
}

impl StopFilter {
    /// Adds text; returns what may be emitted and whether a stop string was
    /// found (the text before it is returned, the rest is dropped).
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        self.held.push_str(text);
        let found = self
            .stops
            .iter()
            // The search prepares the whole stop string, however little there is to search.
            .filter(|stop| stop.len() <= self.held.len())
            .filter_map(|stop| Some((self.held.find(stop.as_str())?, stop)))
            .min_by_key(|(position, _)| *position);
        if let Some((position, stop)) = found {
            self.found = Some(stop.clone());
            self.held.truncate(position);
            return (std::mem::take(&mut self.held), true);
        }
        let mut keep = 0;
        for stop in &self.stops {
            // No longer than what there is: a stop string can be as long as a request.
            for length in (1..stop.len().min(self.held.len() + 1)).rev() {
                if length > keep
                    && stop.is_char_boundary(length)
                    && self.held.ends_with(&stop[..length])
                {
                    keep = length;
                    break;
                }
            }
        }
        let cut = self.held.len() - keep;
        let rest = self.held.split_off(cut);
        (std::mem::replace(&mut self.held, rest), false)
    }
}

/// Nine letters and digits, the shape Mistral models were trained with.
fn tool_call_id(inner: &Inner) -> String {
    const ALPHABET: &[u8; 62] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    // splitmix64 over time and a counter: unique enough to pair a call
    // with its result within one conversation.
    let mut x = (unix_now().as_nanos() as u64)
        ^ inner
            .counter
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (0..9)
        .map(|_| {
            let letter = ALPHABET[(x % 62) as usize];
            x /= 62;
            char::from(letter)
        })
        .collect()
}

fn logprob_entry(codec: &dyn ChatCodec, id: u32, logprob: f32) -> Option<Value> {
    let bytes = codec.token_bytes(id)?;
    Some(json!({
        "token": String::from_utf8_lossy(&bytes),
        "logprob": logprob,
        "bytes": bytes,
    }))
}

/// Reads the engine events and feeds the sink until the generation ends.
async fn drive(inner: &Inner, job: &mut Job, sink: &mut Sink, log: &mut RequestLog) -> Outcome {
    let codec: &dyn ChatCodec = inner.codec.as_ref();
    let mut splitter: Box<dyn OutputSplitter + '_> = codec.splitter(job.ends_in_thinking);
    let mut parsed: Vec<OutputEvent> = Vec::new();
    let mut logprobs: Vec<Value> = Vec::new();
    let mut stop = StopFilter {
        stops: std::mem::take(&mut job.params.stop),
        held: String::new(),
        found: None,
    };
    let mut calls = Calls {
        offered: job.offers_tools,
        single: job.single_call,
        ..Calls::default()
    };
    let request_started = log.started;

    let (reason, finish) = loop {
        let event = {
            let wait = async {
                match inner.config.idle_timeout {
                    Some(limit) => tokio::time::timeout(limit, job.events.next()).await.ok(),
                    None => Some(job.events.next().await),
                }
            };
            let mut wait = std::pin::pin!(wait);
            loop {
                tokio::select! {
                    biased;
                    () = sink.closed() => return Outcome::Gone,
                    () = sink.quiet() => {}
                    event = &mut wait => break event,
                }
                if sink.sign_of_life().await.is_err() {
                    return Outcome::Gone;
                }
            }
        };
        let (id, logprob) = match event {
            None => {
                return Outcome::Failed(ApiError::new(
                    504,
                    "server_error",
                    "engine_timeout",
                    "The engine was silent for longer than the idle limit.",
                ));
            }
            Some(None) => {
                return Outcome::Failed(ApiError::new(
                    500,
                    "server_error",
                    "engine_error",
                    "The engine ended the generation without a result.",
                ));
            }
            Some(Some(Event::PromptProgress {
                processed,
                total,
                cached,
            })) => {
                log.cached_tokens = cached;
                if job.params.return_progress {
                    let line = format!(
                        ": prompt_progress processed={processed} total={total} cached={cached}\n\n"
                    );
                    if sink.send_raw(line).await.is_err() {
                        return Outcome::Gone;
                    }
                }
                continue;
            }
            Some(Some(Event::Waiting)) => {
                if sink.sign_of_life().await.is_err() {
                    return Outcome::Gone;
                }
                continue;
            }
            Some(Some(Event::End(finish))) => {
                let reason = match &finish.reason {
                    FinishReason::Stop => "stop",
                    FinishReason::Length => "length",
                    FinishReason::Error(message) => {
                        return Outcome::Failed(ApiError::new(
                            500,
                            "server_error",
                            "engine_error",
                            message.clone(),
                        ));
                    }
                };
                break (reason, Some(finish));
            }
            Some(Some(Event::Token { id, logprob })) => (id, logprob),
        };

        if log.completion_tokens >= job.max_tokens {
            // The engine ran past the limit; the extra token is not used.
            break ("length", None);
        }
        log.completion_tokens += 1;
        sink.note_token(id);
        if splitter.in_thinking() {
            log.reasoning_tokens += 1;
        }
        if log.first_token.is_none() {
            log.first_token = Some(request_started.elapsed());
        }
        if job.params.logprobs.is_some()
            && let Some(logprob) = logprob
            && let Some(mut entry) = logprob_entry(codec, id, logprob.logprob)
        {
            entry["top_logprobs"] = logprob
                .top
                .iter()
                .filter_map(|&(id, value)| logprob_entry(codec, id, value))
                .collect();
            logprobs.push(entry);
        }
        if let Err(error) = splitter.push(id, &mut parsed) {
            return Outcome::Failed(ApiError::new(
                500,
                "server_error",
                "engine_error",
                format!("The engine produced a token that cannot be decoded: {error}"),
            ));
        }
        match forward(
            inner,
            &mut parsed,
            sink,
            &mut stop,
            &mut logprobs,
            &mut calls,
            true,
        )
        .await
        {
            Err(Gone) => return Outcome::Gone,
            Ok(true) => break ("stop", None),
            Ok(false) => {}
        }
    };

    // A stop string cuts the answer; otherwise flush what is held back.
    let stopped_by_string = finish.is_none() && reason == "stop";
    if !stopped_by_string {
        splitter.finish(&mut parsed);
        match forward(
            inner,
            &mut parsed,
            sink,
            &mut stop,
            &mut logprobs,
            &mut calls,
            reason != "length",
        )
        .await
        {
            Err(Gone) => return Outcome::Gone,
            Ok(true) => {}
            Ok(false) => {
                let rest = std::mem::take(&mut stop.held);
                if !rest.is_empty()
                    && sink
                        .delta(Delta::Content(rest), &mut logprobs)
                        .await
                        .is_err()
                {
                    return Outcome::Gone;
                }
            }
        }
    }
    if calls.misnamed > 0 {
        log.adjusted.push(format!(
            "{} tool call(s) of the model passed on as text (not a function name)",
            calls.misnamed
        ));
    }
    let reason = if reason == "stop" && calls.count > 0 {
        "tool_calls"
    } else {
        reason
    };
    if sink
        .chunk(json!({}), Some(reason), &mut logprobs)
        .await
        .is_err()
    {
        return Outcome::Gone;
    }
    if let Sink::Collect { logprobs: all, .. } = sink {
        all.append(&mut logprobs);
    }
    Outcome::Finished {
        reason,
        finish,
        sequence: stop.found,
    }
}

/// Tool calls of an answer.
#[derive(Default)]
struct Calls {
    /// See [`Job::offers_tools`].
    offered: bool,
    /// See [`Job::single_call`].
    single: bool,
    count: usize,
    /// The current call has no arguments so far.
    blank: bool,
    /// The current call has a name no function can have, so it is text.
    nameless: bool,
    /// How many of those there were.
    misnamed: usize,
}

/// Turns parser events into deltas. `Ok(true)` means the answer ends here: a stop string, or a
/// second tool call where only one is wanted. A call that ends without arguments gets an empty
/// object, which clients can parse, unless the answer was cut off there (`whole` is `false`). A
/// call whose name no function can have is text: nobody offered that function, and a conversation
/// with such a call in it would be refused from then on.
async fn forward(
    inner: &Inner,
    parsed: &mut Vec<OutputEvent>,
    sink: &mut Sink,
    stop: &mut StopFilter,
    logprobs: &mut Vec<Value>,
    calls: &mut Calls,
    whole: bool,
) -> Result<bool, Gone> {
    for event in parsed.drain(..) {
        if let OutputEvent::ToolCallStart { name, .. } = &event {
            calls.nameless = calls.offered && !is_function_name(name.trim());
            calls.misnamed += usize::from(calls.nameless);
        }
        let as_text = !calls.offered || calls.nameless;
        let event = match event {
            OutputEvent::ToolCallStart { name, .. } if as_text => OutputEvent::Text(name),
            OutputEvent::ToolCallArguments { delta, .. } if as_text => OutputEvent::Text(delta),
            OutputEvent::ToolCallEnd { .. } if as_text => continue,
            other => other,
        };
        let delta = match event {
            OutputEvent::Thinking(text) => Delta::Reasoning(text),
            OutputEvent::Text(text) => {
                let (text, stopped) = stop.push(&text);
                if !text.is_empty() {
                    sink.delta(Delta::Content(text), logprobs).await?;
                }
                if stopped {
                    return Ok(true);
                }
                continue;
            }
            OutputEvent::ToolCallStart { .. } if calls.single && calls.count > 0 => {
                return Ok(true);
            }
            OutputEvent::ToolCallStart { name, .. } => {
                let held = std::mem::take(&mut stop.held);
                if !held.is_empty() {
                    sink.delta(Delta::Content(held), logprobs).await?;
                }
                calls.count += 1;
                calls.blank = true;
                Delta::ToolStart {
                    // Not the parser's number, which also counts calls that became text.
                    index: calls.count - 1,
                    id: tool_call_id(inner),
                    name: name.trim().to_owned(),
                }
            }
            OutputEvent::ToolCallArguments { delta, .. } => {
                calls.blank &= delta.trim().is_empty();
                Delta::ToolArguments {
                    index: calls.count - 1,
                    text: delta,
                }
            }
            OutputEvent::ToolCallEnd { .. } if calls.blank && whole => Delta::ToolArguments {
                index: calls.count - 1,
                text: "{}".to_owned(),
            },
            OutputEvent::ToolCallEnd { .. } | OutputEvent::End => continue,
        };
        let empty = matches!(&delta, Delta::Reasoning(text) | Delta::ToolArguments { text, .. } if text.is_empty());
        if !empty {
            sink.delta(delta, logprobs).await?;
        }
    }
    Ok(false)
}

/// Usage and timings of a finished generation; also fills the log.
fn usage_json(job: &Job, finish: Option<&Finish>, log: &mut RequestLog) -> (Value, Value) {
    if let Some(finish) = finish {
        log.prompt_tokens = finish.prompt_tokens;
        log.cached_tokens = finish.cached_tokens;
        log.completion_tokens = finish.completion_tokens.max(log.completion_tokens);
        log.engine_prompt = Some(finish.prompt_time);
        log.engine_generation = Some(finish.generation_time);
    } else {
        log.prompt_tokens = job.prompt_tokens;
    }
    log.cached_tokens = log.cached_tokens.min(log.prompt_tokens);
    let usage = json!({
        "prompt_tokens": log.prompt_tokens,
        "completion_tokens": log.completion_tokens,
        "total_tokens": u64::from(log.prompt_tokens) + u64::from(log.completion_tokens),
        "prompt_tokens_details": {"cached_tokens": log.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": log.reasoning_tokens},
    });
    let per_second = |tokens: u32, time: Option<Duration>| {
        time.filter(|time| !time.is_zero())
            .map(|time| f64::from(tokens) / time.as_secs_f64())
    };
    let timings = json!({
        "prompt_n": log.prompt_tokens - log.cached_tokens,
        "cache_n": log.cached_tokens,
        "predicted_n": log.completion_tokens,
        "prompt_ms": log.engine_prompt.map(millis),
        "predicted_ms": log.engine_generation.map(millis),
        // Computed tokens only; the effective rate counts the reused ones as well.
        "prompt_per_second": per_second(log.prompt_tokens - log.cached_tokens, log.engine_prompt),
        "prompt_effective_per_second": per_second(log.prompt_tokens, log.engine_prompt),
        "predicted_per_second": per_second(log.completion_tokens, log.engine_generation),
        "queue_ms": millis(log.queue),
        "ttft_ms": log.first_token.map(millis),
    });
    (usage, timings)
}

fn note_headers(response: &mut Response, log: &RequestLog) {
    for (name, values) in [
        ("x-moe-ignored", &log.ignored),
        ("x-moe-adjusted", &log.adjusted),
    ] {
        if values.is_empty() {
            continue;
        }
        // Names with characters that cannot go into a header are left out
        // of the header; they are still in the log.
        if let Ok(value) = HeaderValue::from_str(&values.join(", ")) {
            response
                .headers_mut()
                .insert(HeaderName::from_static(name), value);
        }
    }
}

/// Whose requests and answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Api {
    Chat,
    Messages,
}

fn messages_error(error: &ApiError, request_id: &str) -> Response {
    let mut response = error_response(error);
    *response.body_mut() = Body::from(messages::error_json(error, request_id).to_string());
    response
}

/// `POST /v1/chat/completions`
async fn chat(State(inner): State<Arc<Inner>>, request: Request) -> Response {
    respond(inner, request, Api::Chat).await
}

/// `POST /v1/messages`
async fn messages_route(State(inner): State<Arc<Inner>>, request: Request) -> Response {
    respond(inner, request, Api::Messages).await
}

/// `POST /v1/messages/count_tokens`
async fn count_tokens(State(inner): State<Arc<Inner>>, request: Request) -> Response {
    let id = (request.extensions().get::<RequestId>()).map_or_else(String::new, |id| id.0.clone());
    let count = async {
        let body = read_body(&inner, request).await?;
        prepare(&inner, body, Api::Messages, None).await
    };
    match count.await {
        Ok(prepared) => {
            let tokens = prepared.prompt.tokens.len();
            json_response(StatusCode::OK, &json!({"input_tokens": tokens}))
        }
        Err(error) => messages_error(&error, &id),
    }
}

async fn respond(inner: Arc<Inner>, request: Request, api: Api) -> Response {
    let id = request
        .extensions()
        .get::<RequestId>()
        .map_or_else(|| request_id(&inner, request.headers()), |id| id.0.clone());
    let mut log = RequestLog::new(Arc::clone(&inner), id);
    log.api = api;
    let mut response = match chat_inner(&inner, request, api, &mut log).await {
        Ok(Reply::Json(response)) => response,
        Ok(Reply::Stream(job, mut sink, rx)) => {
            let mut response = Response::new(Body::from_stream(ChannelBody(rx)));
            let headers = response.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            headers.insert(
                HeaderName::from_static("x-accel-buffering"),
                HeaderValue::from_static("no"),
            );
            note_headers(&mut response, &log);
            log.status = 200;
            response.extensions_mut().insert(Logged);
            let inner = Arc::clone(&inner);
            tokio::spawn(async move {
                let mut job = job;
                let mut log = log;
                stream_job(&inner, &mut job, &mut sink, &mut log).await;
            });
            return response;
        }
        Err(error) => {
            log.fail(&error);
            match api {
                Api::Chat => error_response(&error),
                Api::Messages => messages_error(&error, &log.id),
            }
        }
    };
    note_headers(&mut response, &log);
    response.extensions_mut().insert(Logged);
    response
}

enum Reply {
    Json(Response),
    Stream(Box<Job>, Sink, mpsc::Receiver<Bytes>),
}

fn messages_usage(log: &RequestLog) -> Usage {
    Usage {
        prompt: log.prompt_tokens,
        cached: log.cached_tokens,
        completion: log.completion_tokens,
        reasoning: log.reasoning_tokens,
    }
}

/// The answer of the Messages API in one piece.
fn messages_answer(
    job: &Job,
    sink: Sink,
    outcome: Outcome,
    log: &mut RequestLog,
) -> Result<Response, ApiError> {
    let (reason, finish, sequence) = match outcome {
        Outcome::Finished {
            reason,
            finish,
            sequence,
        } => (reason, finish, sequence),
        Outcome::Failed(error) => return Err(error),
        // Not reachable without a stream: its future is dropped.
        Outcome::Gone => {
            return Err(ApiError::new(
                499,
                "invalid_request_error",
                "client_closed_request",
                "The client closed the connection.",
            ));
        }
    };
    let Sink::Messages { mut writer, .. } = sink else {
        return Err(ApiError::new(500, "server_error", "internal", "wrong sink"));
    };
    writer.finish(reason != "length");
    usage_json(job, finish.as_ref(), log);
    log.adjusted.append(&mut writer.notes);
    log.status = 200;
    log.end = reason;
    let stop = Stop {
        reason,
        sequence,
        context_full: job.context_full,
    };
    let mut response = json_response(StatusCode::OK, &Value::Null);
    *response.body_mut() = Body::from(writer.answer(&stop, messages_usage(log)));
    Ok(response)
}

/// A stream of the Messages API, from its first event to its last.
async fn stream_messages(
    inner: &Inner,
    job: &mut Job,
    sink: &mut Sink,
    log: &mut RequestLog,
) -> Result<(), Gone> {
    if let Sink::Messages { writer, .. } = &*sink {
        let first = writer.start(messages_usage(log));
        sink.send_raw(first).await?;
    }
    match drive(inner, job, sink, log).await {
        Outcome::Gone => Err(Gone),
        Outcome::Failed(error) => {
            log.fail(&error);
            sink.send_raw(messages::error_event(&error, &log.id)).await
        }
        Outcome::Finished {
            reason,
            finish,
            sequence,
        } => {
            usage_json(job, finish.as_ref(), log);
            let stop = Stop {
                reason,
                sequence,
                context_full: job.context_full,
            };
            if let Sink::Messages { writer, .. } = sink {
                let mut end = writer.finish(reason != "length");
                end.push_str(&writer.stop(&stop, messages_usage(log)));
                log.adjusted.append(&mut writer.notes);
                sink.send_raw(end).await?;
            }
            log.end = reason;
            Ok(())
        }
    }
}

async fn stream_job(inner: &Inner, job: &mut Job, sink: &mut Sink, log: &mut RequestLog) {
    if log.api == Api::Messages {
        let _ = stream_messages(inner, job, sink, log).await;
        return;
    }
    let first = json!({"role": "assistant", "content": ""});
    if sink.chunk(first, None, &mut Vec::new()).await.is_err() {
        return;
    }
    match drive(inner, job, sink, log).await {
        Outcome::Gone => {}
        Outcome::Failed(error) => {
            log.fail(&error);
            // The status line is long gone; the error travels as an event.
            let _ = sink
                .send_raw(format!("data: {}\n\n", error.to_json()))
                .await;
            let _ = sink.send_raw("data: [DONE]\n\n".to_owned()).await;
        }
        Outcome::Finished { reason, finish, .. } => {
            let (usage, timings) = usage_json(job, finish.as_ref(), log);
            if let Sink::Stream {
                base,
                include_usage: true,
                ..
            } = &*sink
            {
                let mut chunk = base.clone();
                chunk["choices"] = json!([]);
                chunk["usage"] = usage;
                chunk["timings"] = timings;
                if sink.send_raw(format!("data: {chunk}\n\n")).await.is_err() {
                    return;
                }
            }
            if sink.send_raw("data: [DONE]\n\n".to_owned()).await.is_ok() {
                log.end = reason;
            }
        }
    }
}

async fn read_body(inner: &Inner, request: Request) -> Result<ReadBody, ApiError> {
    let limit = inner.config.max_body_bytes;
    let too_large = || {
        ApiError::new(
            413,
            "invalid_request_error",
            "request_too_large",
            format!("The request body is larger than the limit of {limit} bytes."),
        )
    };
    let declared = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    if declared.is_some_and(|length| length > limit as u64) {
        return Err(too_large());
    }
    // Without a length it may become as large as any.
    let expected = declared.map_or(limit, |length| length as usize);
    // The work goes on when the client hangs up, so it holds its share itself.
    let room = Arc::new(room_for_body(inner, expected).await?);
    let reading = axum::body::to_bytes(request.into_body(), limit);
    let bytes = match inner.config.read_timeout {
        Some(limit) => tokio::time::timeout(limit, reading).await.map_err(|_| {
            ApiError::new(
                408,
                "invalid_request_error",
                "request_timeout",
                format!(
                    "The request body did not arrive within {} s.",
                    limit.as_secs_f64()
                ),
            )
        })?,
        None => reading.await,
    }
    .map_err(|_| too_large())?;

    Ok(ReadBody { bytes, room })
}

/// The body of a request, and its share of the memory for large ones.
struct ReadBody {
    bytes: Bytes,
    room: Arc<Option<OwnedSemaphorePermit>>,
}

/// A request that was read and checked, up to the tokens of its prompt.
struct Prepared {
    model: ModelInfo,
    params: ChatParams,
    /// Only for the Messages API.
    options: Option<messages::Options>,
    prompt: EncodedPrompt,
    pictures: Vec<Picture>,
}

async fn prepare(
    inner: &Arc<Inner>,
    body: ReadBody,
    api: Api,
    mut log: Option<&mut RequestLog>,
) -> Result<Prepared, ApiError> {
    let ReadBody { bytes, room } = body;
    let large = bytes.len() > SMALL_BODY;
    let share = Arc::clone(&room);
    let mut raw = beside(large, move || {
        let _share = share;
        RawBody::parse(&bytes)
    })
    .await??;
    let models = inner.engine.models();
    let model = match raw.model()? {
        Some(id) => models
            .iter()
            .find(|model| model.id == id)
            .ok_or_else(|| unknown_model(&id, &models))?,
        None => models
            .first()
            .ok_or_else(|| ApiError::new(503, "server_error", "no_model", "No model is loaded."))?,
    };
    if let Some(log) = log.as_deref_mut() {
        log.model = Some(model.id.clone());
    }
    let options = match api {
        Api::Chat => None,
        Api::Messages => {
            let pictures = model.capabilities.pictures.is_some();
            let share = Arc::clone(&room);
            let options;
            (raw, options) = beside(large, move || {
                let _share = share;
                let options = messages::translate(&mut raw, pictures)?;
                Ok::<_, ApiError>((raw, options))
            })
            .await??;
            Some(options)
        }
    };

    let efforts = inner.codec.reasoning_efforts();
    let default_effort = inner.codec.default_reasoning_effort();
    let (defaults, _) = resolve_defaults(inner, Some(&model.id));
    let capabilities = capabilities(inner, model);
    let (background, priority) = (inner.config.background, inner.config.priority);
    let share = Arc::clone(&room);
    let mut params = beside(large, move || {
        let _share = share;
        raw.into_params(&ParseContext {
            capabilities,
            background,
            priority,
            reasoning_efforts: &efforts,
            default_reasoning_effort: default_effort.as_deref(),
            defaults: &defaults,
        })
    })
    .await??;
    if let Some(log) = log {
        log.stream = params.stream;
        log.ignored.clone_from(&params.ignored);
        log.adjusted.clone_from(&params.adjusted);
        log.reasoning_effort = params
            .reasoning_effort
            .clone()
            .or_else(|| inner.codec.default_reasoning_effort());
    }

    let mut pictures = Vec::new();
    if let (Some(shape), false) = (model.capabilities.pictures, params.pictures.is_empty()) {
        let files = std::mem::take(&mut params.pictures);
        let mut chat = std::mem::take(&mut params.chat);
        let shared = Arc::clone(inner);
        let work = move || {
            let numbered = shared
                .pictures
                .number(&mut chat, &files, shape, &*shared.engine);
            numbered.map(|pictures| (chat, pictures))
        };
        (params.chat, pictures) = tokio::task::spawn_blocking(work).await.map_err(|_| {
            ApiError::new(
                500,
                "server_error",
                "internal_error",
                "Reading a picture failed.",
            )
        })??;
    }

    let chat = std::mem::take(&mut params.chat);
    let shared = Arc::clone(inner);
    let (chat, prompt) = beside(large, move || {
        let _share = room;
        let prompt = shared.codec.encode_chat(&chat);
        (chat, prompt)
    })
    .await?;
    params.chat = chat;
    let prompt = prompt.map_err(|error| {
        let (status, kind, code) = match &error {
            CodecError::Invalid(_) => (400, "invalid_request_error", "invalid_conversation"),
            CodecError::Unsupported(_) => (400, "invalid_request_error", "unsupported_content"),
            CodecError::Internal(_) => (500, "server_error", "tokenizer_error"),
        };
        ApiError {
            param: (status == 400).then(|| "messages".to_owned()),
            ..ApiError::new(status, kind, code, error.to_string())
        }
    })?;
    Ok(Prepared {
        model: model.clone(),
        params,
        options,
        prompt,
        pictures,
    })
}

async fn chat_inner(
    inner: &Arc<Inner>,
    request: Request,
    api: Api,
    log: &mut RequestLog,
) -> Result<Reply, ApiError> {
    let body = read_body(inner, request).await?;
    let Prepared {
        model,
        mut params,
        options,
        prompt,
        pictures,
    } = prepare(inner, body, api, Some(log)).await?;
    let prompt_tokens = u32::try_from(prompt.tokens.len()).unwrap_or(u32::MAX);
    log.prompt_tokens = prompt_tokens;
    if prompt_tokens >= model.context_length {
        let context = model.context_length;
        let message = match api {
            Api::Chat => format!(
                "The prompt has {prompt_tokens} tokens; the context length of the model is {context} tokens, which leaves no room for an answer."
            ),
            // The words by which its clients see that they have to shorten the conversation.
            Api::Messages => {
                format!("prompt is too long: {prompt_tokens} tokens > {context} maximum")
            }
        };
        return Err(ApiError {
            param: Some("messages".to_owned()),
            ..ApiError::new(
                400,
                "invalid_request_error",
                "context_length_exceeded",
                message,
            )
        });
    }
    let room = model.context_length - prompt_tokens;
    let wanted = params.max_tokens.or(inner.config.defaults.max_tokens);
    let max_tokens = wanted.map_or(room, |wanted| wanted.min(room));
    if let Some(wanted) = params.max_tokens
        && wanted > room
    {
        log.adjusted.push(format!(
            "max_tokens lowered from {wanted} to {room} (context length)"
        ));
    }

    let mask = match &params.shape {
        None => None,
        Some(shape) => Some(output_mask(inner, shape, &prompt, &params.chat).await?),
    };

    let waiting = Instant::now();
    let mut permit = acquire_slot(inner, params.background).await?;
    log.queue = waiting.elapsed();

    let prediction = match &params.prediction {
        None => Vec::new(),
        Some(text) => match inner.codec.encode_text(text) {
            Ok(Some(tokens)) => tokens,
            Ok(None) => {
                log.ignored.push("prediction".to_owned());
                params.ignored.push("prediction".to_owned());
                Vec::new()
            }
            Err(error) => {
                return Err(ApiError::invalid(
                    "prediction",
                    format!("cannot encode the prediction: {error}"),
                ));
            }
        },
    };

    let opening = match inner.config.expect_reasoning {
        true => inner.codec.opening(&params.chat, &prompt),
        false => None,
    };
    let mut copy_texts = Vec::new();
    if inner.config.copy_numbered && params.draft != Some(false) {
        let chat = std::mem::take(&mut params.chat);
        let shared = Arc::clone(inner);
        // The slot goes along: this work runs to its end also when the client hangs up, and until
        // then nobody else may begin the same.
        let work = move || {
            let files = crate::numbered::files(&chat);
            let texts = crate::numbered::encode(&files, &*shared.codec);
            (chat, texts, permit)
        };
        (params.chat, copy_texts, permit) =
            tokio::task::spawn_blocking(work).await.map_err(|_| {
                ApiError::new(
                    500,
                    "server_error",
                    "internal_error",
                    "Looking for numbered files failed.",
                )
            })?;
    }

    let events = inner
        .engine
        .generate(GenerateRequest {
            model: model.id.clone(),
            prompt: prompt.tokens,
            sampling: SamplingParams {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k,
                min_p: params.min_p,
                seed: params.seed,
                max_tokens,
                stop: params.stop.clone(),
            },
            conversation: params.conversation,
            logprobs: params.logprobs,
            grammar: params.shape.as_ref().and_then(|s| s.grammar.clone()),
            mask,
            prediction,
            copy_texts,
            opening,
            draft: params.draft,
            pass_rule: params.pass_rule.clone(),
            background: params.background,
            urgent: params.urgent,
            pictures,
        })
        .map_err(engine_error)?;

    let held = hold(inner, permit, &events, params.logprobs.unwrap_or(0));
    let chat_id = format!("chatcmpl-{}", tool_call_id(inner));
    let created = unix_now().as_secs();
    let mut job = Job {
        events,
        model: model.id.clone(),
        chat_id,
        created,
        prompt_tokens,
        max_tokens,
        ends_in_thinking: prompt.ends_in_thinking,
        offers_tools: !params.chat.tools.is_empty(),
        single_call: options.is_some_and(|options| options.single_call),
        context_full: wanted.is_none_or(|wanted| wanted > room),
        params,
        _held: held,
    };

    if let Some(options) = options {
        let id = format!("msg_{}", tool_call_id(inner));
        let writer = Writer::new(id, model.id, options, !job.params.stream);
        if job.params.stream {
            let (tx, rx) = mpsc::channel(64);
            let sink = Sink::Messages {
                tx: Some(tx),
                writer,
                last: Instant::now(),
            };
            return Ok(Reply::Stream(Box::new(job), sink, rx));
        }
        let mut sink = Sink::Messages {
            tx: None,
            writer,
            last: Instant::now(),
        };
        let outcome = drive(inner, &mut job, &mut sink, log).await;
        return messages_answer(&job, sink, outcome, log).map(Reply::Json);
    }

    if job.params.stream {
        let (tx, rx) = mpsc::channel(64);
        let sink = Sink::Stream {
            tx,
            base: json!({
                "id": job.chat_id, "object": "chat.completion.chunk",
                "created": job.created, "model": job.model,
            }),
            include_usage: job.params.include_usage,
            token_ids: job.params.token_ids.then(Vec::new),
        };
        return Ok(Reply::Stream(Box::new(job), sink, rx));
    }

    let mut sink = Sink::Collect {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: Vec::new(),
        logprobs: Vec::new(),
        token_ids: job.params.token_ids.then(Vec::new),
    };
    match drive(inner, &mut job, &mut sink, log).await {
        // Not reachable for a collected answer: its future is dropped.
        Outcome::Gone => Err(ApiError::new(
            499,
            "invalid_request_error",
            "client_closed_request",
            "The client closed the connection.",
        )),
        Outcome::Failed(error) => Err(error),
        Outcome::Finished { reason, finish, .. } => {
            let (usage, timings) = usage_json(&job, finish.as_ref(), log);
            let Sink::Collect {
                reasoning,
                content,
                tool_calls,
                logprobs,
                token_ids,
            } = sink
            else {
                return Err(ApiError::new(500, "server_error", "internal", "wrong sink"));
            };
            let mut message = json!({"role": "assistant", "content": content});
            if !tool_calls.is_empty() {
                if content.is_empty() {
                    message["content"] = Value::Null;
                }
                message["tool_calls"] = Value::Array(tool_calls);
            }
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning);
            }
            let logprobs = if job.params.logprobs.is_some() {
                json!({"content": logprobs})
            } else {
                Value::Null
            };
            let mut choice = json!({
                "index": 0, "message": message, "logprobs": logprobs,
                "finish_reason": reason,
            });
            if let Some(ids) = token_ids {
                choice["token_ids"] = json!(ids);
            }
            let body = json!({
                "id": job.chat_id,
                "object": "chat.completion",
                "created": job.created,
                "model": job.model,
                "choices": [choice],
                "usage": usage,
                "timings": timings,
            });
            log.status = 200;
            log.end = reason;
            Ok(Reply::Json(json_response(StatusCode::OK, &body)))
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn counter_delta_keeps_only_changed_counters() {
        let before = json!({"passes": 3, "rows": 5, "name": "x", "seconds": 1.5, "held_tokens": 10,
            "cache": {"hits": 1, "forks": 0}, "flag": true,
            "sources": [{"rows": 2, "accepted": 1, "acceptance": 0.5}]});
        let after = json!({"passes": 7, "rows": 5, "name": "y", "seconds": 2.0, "held_tokens": 30,
            "cache": {"hits": 1, "forks": 1}, "flag": false,
            "sources": [{"rows": 6, "accepted": 1, "acceptance": 0.17}]});
        assert_eq!(
            counter_delta(&before, &after),
            Some(json!({"passes": 4, "seconds": 0.5, "cache": {"forks": 1},
                "sources": [{"rows": 4}]}))
        );
        assert_eq!(counter_delta(&before, &before), None);
    }

    /// The log of a request once named rates below zero: the difference of two running rates,
    /// and passes compared with those of another number of rows.
    #[test]
    fn rates_of_a_change_are_its_tokens_over_its_seconds() {
        let passes = |list: &[(u32, u32, f64)]| {
            let one = |&(rows, passes, seconds): &(u32, u32, f64)| {
                json!({"rows": rows, "passes": passes, "seconds": seconds,
                    "ms_per_pass": seconds * 1e3 / f64::from(passes)})
            };
            list.iter().map(one).collect::<Vec<_>>()
        };
        let rates = |tokens: u32, seconds: f64, reused: u32| {
            json!({"computed_tokens": tokens, "computed_seconds": seconds,
                "computed_tokens_per_s": f64::from(tokens) / seconds,
                "reused_tokens": reused, "reuse_seconds": 0.0,
                "effective_tokens_per_s": f64::from(tokens + reused) / seconds})
        };
        let before = json!({"prompt_rates": rates(8000, 4.0, 0),
            "passes_by_rows": passes(&[(1, 10, 0.2), (4, 100, 3.0)]),
            "write_times": {"passes": 100, "drafts": 0, "device_seconds": 2.0,
                "engine_seconds": 0.05, "tables_seconds": 0.04, "waiting_ms_per_pass": 0.9},
            "parked": {"conversations": 3, "bytes": 900}});
        let after = json!({"prompt_rates": rates(8100, 4.5, 900),
            "passes_by_rows": passes(&[(1, 10, 0.2), (2, 5, 0.11), (4, 120, 3.62)]),
            "write_times": {"passes": 110, "drafts": 0, "device_seconds": 2.2,
                "engine_seconds": 0.052, "tables_seconds": 0.043, "waiting_ms_per_pass": 0.86},
            "parked": {"conversations": 1, "bytes": 300}});
        assert_eq!(
            counter_delta(&before, &after),
            Some(json!({
                "prompt_rates": {"computed_tokens": 100, "computed_seconds": 0.5,
                    "computed_tokens_per_s": 200.0, "reused_tokens": 900,
                    "effective_tokens_per_s": 2000.0},
                "write_times": {"passes": 10, "device_seconds": 0.2, "engine_seconds": 0.002,
                    "tables_seconds": 0.003, "device_ms_per_pass": 20.0,
                    "waiting_ms_per_pass": 0.5},
                "passes_by_rows": [
                    {"rows": 2, "passes": 5, "seconds": 0.11, "ms_per_pass": 22.0},
                    {"rows": 4, "passes": 20, "seconds": 0.62, "ms_per_pass": 31.0}],
            }))
        );
    }
    use super::*;

    /// Runs `text` through the filter in pieces of `step` bytes (moved to
    /// character boundaries) and returns what came out and whether it
    /// stopped.
    fn filtered(stops: &[&str], text: &str, step: usize) -> (String, bool) {
        let mut filter = StopFilter {
            stops: stops.iter().map(|stop| (*stop).to_owned()).collect(),
            held: String::new(),
            found: None,
        };
        let mut out = String::new();
        let mut start = 0;
        while start < text.len() {
            let mut end = (start + step).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            let (piece, stopped) = filter.push(&text[start..end]);
            out.push_str(&piece);
            if stopped {
                return (out, true);
            }
            start = end;
        }
        out.push_str(&filter.held);
        (out, false)
    }

    #[test]
    fn stop_filter_equals_a_plain_search_for_every_piece_size() {
        let texts = [
            "Eins, zwei, drei",
            "Größe: 😀 日本語 ✓ ende",
            "aaaaab",
            "ööööö!",
            "",
            "x",
        ];
        let stop_sets: [&[&str]; 7] = [
            &[],
            &["zwei"],
            &["ö!", "日本"],
            &["aab"],
            &["😀 日", "✓"],
            &["nie da", "ende!"],
            &["x"],
        ];
        for text in texts {
            for stops in stop_sets {
                let cut = stops.iter().filter_map(|stop| text.find(stop)).min();
                let expected = (&text[..cut.unwrap_or(text.len())], cut.is_some());
                for step in 1..=text.len().max(1) {
                    let (out, stopped) = filtered(stops, text, step);
                    assert_eq!(
                        (out.as_str(), stopped),
                        expected,
                        "{text:?} {stops:?} {step}"
                    );
                }
            }
        }
    }

    #[test]
    fn key_comparison() {
        assert!(constant_time_eq(b"abc", b"abc"));
        for (given, expected) in [
            (&b"abd"[..], &b"abc"[..]),
            (b"ab", b"abc"),
            (b"abcabc", b"abc"),
            (b"", b"abc"),
            (b"", b""),
            (b"abc", b""),
        ] {
            assert!(!constant_time_eq(given, expected), "{given:?} {expected:?}");
        }
    }
    /// Looking through up to a megabyte of text would hold up every other connection: not on the
    /// thread that serves them, which here is the one of the test.
    #[tokio::test]
    async fn numbered_files_are_searched_beside_the_connections() {
        let model = crate::ModelInfo {
            id: "toy".to_owned(),
            context_length: 4096,
            capabilities: crate::Capabilities {
                grammar: false,
                logprobs: false,
                max_top_logprobs: 0,
                pictures: None,
            },
        };
        let engine = Arc::new(crate::ToyEngine::new(model, crate::ToyScript::default()));
        let config = Config {
            copy_numbered: true,
            ..Config::default()
        };
        let codec = Arc::new(crate::ToyCodec);
        let server = Server::with_log(engine.clone(), codec, config, Arc::new(|_| {}));
        let text = "1| a\n2| b\n3| c\n4| d\n";
        let body = json!({"messages": [{"role": "user", "content": text}]});
        let reply = chat(
            State(Arc::clone(&server.inner)),
            Request::new(Body::from(body.to_string())),
        )
        .await;
        assert_eq!(reply.status(), StatusCode::OK);
        assert_eq!(engine.last_request().unwrap().copy_texts.len(), 2);
        assert_eq!(crate::numbered::SEARCHES.get(), 0);
    }
}
