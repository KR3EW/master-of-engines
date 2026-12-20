//! `moe serve`: the HTTP server on top of the engine.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::any;
use axum::serve::ListenerExt as _;
use moe_engine::Engine;
use moe_server::{ChatCodec, Config, Engine as _, Server, TekkenCodec};
use serde_json::{Value, json};
use tower_service::Service as _;

use crate::model;

/// `MOE_*` variables read here or by the test tooling, not by the server itself.
const OWN_VARIABLES: &[&str] = &[
    "MOE_DRAFT",
    "MOE_TINY_MODEL_DIR",
    "MOE_TINY_X32_MODEL_DIR",
    "MOE_REQUIRE_MODELS",
];

/// Largest body of the server's own counters this command will extend.
const MAX_STATS_BYTES: usize = 1 << 20;

/// Arguments of `moe serve`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// Name the model is served under; default: the name of the directory.
    #[arg(long)]
    model_id: Option<String>,
}

/// Completes on SIGINT or SIGTERM.
async fn shutdown_signal() {
    let interrupt = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    () = interrupt => {}
                    _ = terminate.recv() => {}
                }
            }
            Err(_) => interrupt.await,
        }
    }
    #[cfg(not(unix))]
    interrupt.await;
}

#[derive(Clone)]
struct StatsState {
    server: Router,
    engine: Arc<Engine>,
}

/// `/v1/moe/stats`: the counters of the server (which also checks the API key) with the
/// counters of the engine added under `engine`.
async fn stats(State(mut state): State<StatsState>, request: Request) -> Response {
    let response = match state.server.call(request).await {
        Ok(response) => response,
        Err(never) => match never {},
    };
    if response.status() != StatusCode::OK {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, MAX_STATS_BYTES).await else {
        let mut failed = Response::new(Body::empty());
        *failed.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
        return failed;
    };
    let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(&bytes) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    object.insert("engine".to_owned(), state.engine.stats().to_json());
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, Body::from(Value::Object(object).to_string()))
}

fn log(line: &Value) {
    eprintln!("{line}");
}

pub fn run(args: &Args) -> Result<String, String> {
    let mut config = Config::from_env(OWN_VARIABLES).map_err(|e| e.to_string())?;
    let draft_text = std::env::var("MOE_DRAFT").unwrap_or_else(|_| "gate".to_owned());
    let draft = model::parse_draft(&draft_text).map_err(|e| format!("MOE_DRAFT: {e}"))?;
    let loaded = model::load(&args.model, args.model_id.as_deref())?;
    let engine_config = model::engine_config(&loaded, draft);
    let model::Loaded {
        backend, tokenizer, ..
    } = loaded;
    let codec: Arc<dyn ChatCodec> =
        Arc::new(TekkenCodec::new(tokenizer).map_err(|e| format!("prompt format: {e}"))?);
    // The engine shares passes between conversations; let the server use that unless the
    // operator set a limit.
    if std::env::var_os("MOE_MAX_CONCURRENT").is_none() {
        config.max_concurrent = engine_config.max_active;
    }
    let engine = Arc::new(
        Engine::start(backend, engine_config)
            .map_err(|e| format!("cannot start the engine: {e}"))?,
    );
    let (host, port) = (config.host, config.port);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    runtime.block_on(async {
        let server = Server::new(engine.clone(), codec, config);
        let listener = server
            .bind()
            .await
            .map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?;
        let address = listener
            .local_addr()
            .map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?;
        let config = server.config();
        for name in &config.unknown_env {
            log(
                &json!({"event": "unknown_env", "level": "warn", "name": name,
                "message": "this MOE_ variable is not known and has no effect"}),
            );
        }
        if !address.ip().is_loopback() {
            log(&json!({"event": "non_loopback_bind", "level": "warn",
                "auth": config.api_key.is_some(),
                "message": "the server is reachable from other machines"}));
        }
        let models = engine.models();
        log(&json!({
            "event": "start",
            "version": env!("CARGO_PKG_VERSION"),
            "bind": address.to_string(),
            "model": models.first().map(|model| model.id.clone()),
            "context_length": models.first().map(|model| model.context_length),
            "backend": "moe-ref (scalar CPU reference)",
            "draft": draft_text,
            "auth": config.api_key.is_some(),
            "max_concurrent": config.max_concurrent,
            "max_queue": config.max_queue,
        }));
        let state = StatsState {
            server: server.router(),
            engine: engine.clone(),
        };
        let app = Router::new()
            .route("/v1/moe/stats", any(stats))
            .with_state(state)
            .fallback_service(server.router());
        // Small chunks must leave at once, not wait for more data.
        let listener = listener.tap_io(|stream| {
            let _ = stream.set_nodelay(true);
        });
        let stopping = engine.clone();
        let shutdown = async move {
            shutdown_signal().await;
            log(&json!({"event": "stopping"}));
            // Running generations end with an error, so that open streams close and the
            // server can stop without waiting for the longest answer.
            let _ = tokio::task::spawn_blocking(move || stopping.shutdown()).await;
        };
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
            .map_err(|e| format!("server failed: {e}"))?;
        log(&json!({"event": "stop"}));
        Ok::<(), String>(())
    })?;
    engine.shutdown();
    Ok(String::new())
}
