//! JSON answers and forced tool calls over HTTP: the server's masks in the real engine, on a
//! model that writes at random.

#[path = "../../moe-server/tests/common/json_mask.rs"]
mod json_mask;

use std::sync::Arc;

use json_mask::MaskedToyCodec;
use moe_engine::toy::ToyBackend;
use moe_engine::{Engine, EngineConfig, Policy};
use moe_server::{Config, Server, ToyCodec};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

async fn serve() -> std::net::SocketAddr {
    let engine = Engine::start(
        ToyBackend::new(512, 3).with_mtp_error(1.0),
        EngineConfig {
            model_id: "toy".into(),
            draft: Policy::FixedDepth(2),
            eos: vec![ToyCodec::EOS],
            ..EngineConfig::default()
        },
    );
    let config = Config {
        port: 0,
        max_concurrent: 4,
        structured_output: true,
        ..Config::default()
    };
    // At random it would hardly ever end its reasoning.
    let codec = Arc::new(MaskedToyCodec { thinks: false });
    let server = Server::with_log(Arc::new(engine.unwrap()), codec, config, Arc::new(|_| {}));
    let listener = server.bind().await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(server.serve(listener, std::future::pending()));
    addr
}

async fn ask(addr: std::net::SocketAddr, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{answer}");
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {answer}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_answers_have_the_form_that_was_asked_for() {
    let addr = serve().await;
    let function = |name: &str, strict: bool| {
        json!({"type": "function", "function": {"name": name, "strict": strict,
            "parameters": {"type": "object"}}})
    };
    let tools = json!([function("read", true), function("write", false)]);
    let forms = [
        json!({"response_format": {"type": "json_object"}}),
        json!({"response_format": {"type": "json_schema",
            "json_schema": {"name": "a", "schema": {"const": {"b": [1, "x"]}}}}}),
        json!({"tools": tools, "tool_choice": "required"}),
        json!({"tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "write"}}}),
    ];
    let mut running = Vec::new();
    for seed in 0..12 {
        for (form, extra) in forms.iter().enumerate() {
            let mut body = json!({"messages": [{"role": "user", "content": "x"}],
                "seed": seed, "max_tokens": 600});
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            running.push((form, tokio::spawn(ask(addr, body))));
        }
        // They come four at a time.
        if running.len() >= 4 {
            for (form, answer) in running.drain(..) {
                check(form, &answer.await.unwrap());
            }
        }
    }
}

fn check(form: usize, answer: &Value) {
    let choice = &answer["choices"][0];
    let message = &choice["message"];
    if form < 2 {
        assert_eq!(choice["finish_reason"], "stop", "{answer}");
        let json: Value = serde_json::from_str(message["content"].as_str().unwrap()).unwrap();
        assert!(json.is_object());
        assert!(form == 0 || json == json!({"b": [1, "x"]}), "{json}");
        return;
    }
    assert_eq!(choice["finish_reason"], "tool_calls", "{answer}");
    assert!(message["content"].is_null(), "{answer}");
    let calls = message["tool_calls"].as_array().unwrap();
    assert!(!calls.is_empty() && (form == 2 || calls.len() == 1));
    for call in calls {
        let name = call["function"]["name"].as_str().unwrap();
        assert!(name == "write" || form == 2 && name == "read", "{name}");
        let arguments = call["function"]["arguments"].as_str().unwrap();
        assert!(
            serde_json::from_str::<Value>(arguments)
                .unwrap()
                .is_object()
        );
    }
}
