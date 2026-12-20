//! `moe serve`: the HTTP server on top of the engine.

use std::path::PathBuf;
use std::sync::Arc;

use moe_server::{ChatCodec, Config, Server, TekkenCodec};
use serde_json::json;

use crate::model;

/// `MOE_*` variables read here or by the test tooling, not by the server itself.
const OWN_VARIABLES: &[&str] = &[
    "MOE_DRAFT",
    "MOE_TINY_MODEL_DIR",
    "MOE_TINY_X32_MODEL_DIR",
    "MOE_REQUIRE_MODELS",
];

/// Arguments of `moe serve`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// Name the model is served under; default: the name of the directory.
    #[arg(long)]
    model_id: Option<String>,
    #[command(flatten)]
    backend: model::BackendArgs,
}

/// Which signal asked the server to stop.
#[derive(Clone, Copy)]
enum Signal {
    Interrupt,
    Terminate,
}

impl Signal {
    fn name(self) -> &'static str {
        match self {
            Signal::Interrupt => "SIGINT",
            Signal::Terminate => "SIGTERM",
        }
    }
}

/// Completes on SIGINT or SIGTERM.
async fn signal() -> Signal {
    let interrupt = async {
        let _ = tokio::signal::ctrl_c().await;
        Signal::Interrupt
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    signal = interrupt => signal,
                    _ = terminate.recv() => Signal::Terminate,
                }
            }
            Err(_) => interrupt.await,
        }
    }
    #[cfg(not(unix))]
    interrupt.await
}

fn log(line: &serde_json::Value) {
    eprintln!("{line}");
}

pub fn run(args: &Args) -> Result<String, String> {
    let mut config = Config::from_env(OWN_VARIABLES).map_err(|e| e.to_string())?;
    let draft_text = std::env::var("MOE_DRAFT").unwrap_or_else(|_| "gate".to_owned());
    let draft = model::parse_draft(&draft_text).map_err(|e| format!("MOE_DRAFT: {e}"))?;
    let loaded = model::load(&args.model, args.model_id.as_deref(), &args.backend)?;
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
        backend
            .start(engine_config)
            .map_err(|e| format!("cannot start the engine: {e}"))?,
    );
    let (host, port) = (config.host, config.port);
    let grace = config.shutdown_grace;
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
        let stopping = engine.clone();
        let shutdown = async move {
            let first = signal().await;
            log(&json!({"event": "signal", "signal": first.name(),
                "message": "no new requests; running answers may finish",
                "grace_s": grace.as_secs_f64()}));
            // A second signal ends the running answers at once: the engine stops, the open
            // streams end with an error and the server returns.
            tokio::spawn(async move {
                let second = signal().await;
                log(&json!({"event": "signal", "signal": second.name(),
                    "message": "stopping now"}));
                let _ = tokio::task::spawn_blocking(move || stopping.shutdown()).await;
            });
        };
        server
            .serve(listener, shutdown)
            .await
            .map_err(|e| format!("server failed: {e}"))
    })?;
    engine.shutdown();
    Ok(String::new())
}
