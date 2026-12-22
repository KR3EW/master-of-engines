//! `moe serve`: the HTTP server on top of the engine.

use std::path::PathBuf;
use std::sync::Arc;

use moe_server::{ChatCodec, Config, Server, TekkenCodec};
use serde_json::json;

use crate::model;

/// `MOE_*` variables read here or by the test tooling, not by the server itself.
const OWN_VARIABLES: &[&str] = &[
    "MOE_DRAFT",
    "MOE_VK_MAX_ABORT_S",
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
    /// Upper limit of the memory held for finished conversations kept for prefix reuse
    /// (bytes, or with a suffix K, M, G, T; 0: no limit). Default: half of the free memory
    /// where the backend keeps them (device memory after loading on Vulkan, available host
    /// memory on the reference), named in the log.
    #[arg(long, value_parser = model::parse_bytes)]
    max_held_bytes: Option<u64>,
    /// Print the memory plan of the Vulkan backend for these settings (weights and the
    /// estimated runtime buffers, from the headers alone) as JSON and exit without loading.
    #[arg(long)]
    plan_only: bool,
    /// Optional new file for submission details. Safety checks always run.
    #[arg(long)]
    submission_trace: Option<PathBuf>,
    /// Where drafts come from: `all`, `mtp` (the draft head of the model, no lookup in the
    /// context) or `lookup` (the lookup). A `prediction` in a request is used with each of them.
    /// The answers are the same; a benchmark of plain writing needs `mtp`.
    #[arg(long, default_value = "all", value_parser = ["all", "mtp", "lookup"])]
    draft_sources: String,
    /// Draft policy: off, gate, all, or a depth.
    #[arg(long)]
    draft: Option<String>,
    /// TCP port to bind on the configured host.
    #[arg(long)]
    port: Option<u16>,
}

/// Leaves out the draft sources `--draft-sources` does not name.
fn choose_sources(config: &mut moe_engine::EngineConfig, sources: &str) {
    config.mtp = config.mtp && sources != "lookup";
    config.lookup = config.lookup && sources != "mtp";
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
    let mut backend = args.backend.clone();
    backend.resolve_profile()?;
    if args.plan_only {
        let plan = model::plan_only(&args.model, &backend)?;
        return Ok(plan.to_string());
    }
    model::first_use_limit(args.backend.abort_after, args.backend.first_use_abort_after)?;
    if !(args.backend.fence_timeout > 0. && args.backend.fence_timeout <= 0.3) {
        return Err("invalid fence timeout".into());
    }
    let mut config = Config::from_env(OWN_VARIABLES).map_err(|e| e.to_string())?;
    if let Some(port) = args.port {
        config.port = port;
    }
    // Before the model is loaded: that takes minutes and most of the memory.
    Server::check_address(&config)
        .map_err(|e| format!("cannot listen on {}:{}: {e}", config.host, config.port))?;
    let draft_text = args
        .draft
        .clone()
        .or_else(|| backend.profile.as_ref().map(|p| p.policy()))
        .or_else(|| std::env::var("MOE_DRAFT").ok())
        .unwrap_or_else(|| "gate".into());
    let draft = model::parse_draft(&draft_text).map_err(|error| {
        if args.draft.is_none() && backend.profile.is_none() {
            format!("MOE_DRAFT: {error}")
        } else {
            error
        }
    })?;
    moe_vk::audit::start_guarded(
        args.submission_trace.as_deref(),
        backend.profile.as_ref().is_some_and(|p| p.direct),
    )?;
    moe_engine::enable_audit();
    let loaded = model::load(&args.model, args.model_id.as_deref(), &backend)?;
    if let Some(plan) = &loaded.memory_plan {
        log(&json!({"event": "memory_plan", "plan": plan}));
    }
    let mut engine_config = model::engine_config(&loaded, draft);
    if backend.profile.is_some() {
        engine_config.max_active = 1;
        engine_config.max_held = crate::profile::HELD;
        config.max_concurrent = 1;
    }
    let (held_limit, held_source) = match args.max_held_bytes {
        Some(bytes) => (bytes, "command line".to_owned()),
        None => match model::free_state_memory(&loaded) {
            Some((free, from)) => (free / 2, format!("half of the {from} ({free} bytes)")),
            None => (0, "no limit: the free memory could not be read".to_owned()),
        },
    };
    engine_config.max_held_bytes = held_limit;
    choose_sources(&mut engine_config, &args.draft_sources);
    log(&json!({"event": "memory", "max_held_bytes": held_limit, "source": held_source}));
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: Args,
    }

    fn sources(value: &[&str]) -> Result<(bool, bool), clap::Error> {
        let line = [&["serve", "--model", "m"], value].concat();
        let args = Line::try_parse_from(line)?.args;
        let mut config = moe_engine::EngineConfig::default();
        choose_sources(&mut config, &args.draft_sources);
        Ok((config.mtp, config.lookup))
    }

    #[test]
    fn the_server_can_run_without_lookup() {
        assert_eq!(sources(&[]).expect("default"), (true, true));
        assert_eq!(
            sources(&["--draft-sources", "all"]).expect("all"),
            (true, true)
        );
        assert_eq!(
            sources(&["--draft-sources", "mtp"]).expect("mtp"),
            (true, false)
        );
        assert_eq!(
            sources(&["--draft-sources", "lookup"]).expect("lookup"),
            (false, true)
        );
        assert!(sources(&["--draft-sources", "none"]).is_err());
    }
}
