//! A server with the toy engine, to try the HTTP interface by hand:
//!
//! ```text
//! cargo run -p moe-server --example toy_server
//! curl -s http://127.0.0.1:8080/v1/chat/completions \
//!   -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}'
//! ```
//!
//! It answers every request with the same text. With `MOE_TOY_TEKKEN` set to
//! the path of a `tekken.json` it uses the real tokenizer and prompt format;
//! `MOE_TOY_DELAY_MS` sets the pause between two tokens. All other settings
//! are the `MOE_*` variables of the server (see `docs/server.md`).

use std::sync::Arc;
use std::time::Duration;

use moe_server::{
    Capabilities, ChatCodec, Config, ModelInfo, Server, TekkenCodec, ToyCodec, ToyEngine, ToyScript,
};

const ANSWER: &str = "This is the toy engine of moe-server. It always says the same.";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config::from_env(&["MOE_TOY_TEKKEN", "MOE_TOY_DELAY_MS", "MOE_TINY_MODEL_DIR"])?;
    let delay = match std::env::var("MOE_TOY_DELAY_MS") {
        Ok(value) => value
            .parse()
            .map_err(|_| "MOE_TOY_DELAY_MS: expected milliseconds")?,
        Err(_) => 20,
    };
    let (codec, tokens): (Arc<dyn ChatCodec>, Vec<u32>) = match std::env::var_os("MOE_TOY_TEKKEN") {
        Some(path) => {
            let codec = TekkenCodec::from_file(path)?;
            let tokenizer = codec.tokenizer();
            let mut tokens = Vec::new();
            tokens.extend(tokenizer.special_id("[THINK]"));
            tokens.extend(tokenizer.encode("Nothing to think about.")?);
            tokens.extend(tokenizer.special_id("[/THINK]"));
            tokens.extend(tokenizer.encode(ANSWER)?);
            tokens.extend(tokenizer.eos_id());
            (Arc::new(codec), tokens)
        }
        None => (Arc::new(ToyCodec), ToyCodec::text(ANSWER)),
    };
    let engine = ToyEngine::new(
        ModelInfo {
            id: "toy".to_owned(),
            context_length: 262_144,
            capabilities: Capabilities::default(),
        },
        ToyScript {
            tokens,
            delay: Duration::from_millis(delay),
            ..ToyScript::default()
        },
    );
    let server = Server::new(Arc::new(engine), codec, config);
    let listener = server.bind().await?;
    server
        .serve(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
