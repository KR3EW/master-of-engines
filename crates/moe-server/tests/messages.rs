//! The Messages API (`/v1/messages`) against the real HTTP server in this process, with the toy
//! engine. One test uses the real tokenizer if `MOE_TINY_MODEL_DIR` is set.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{HttpResponse, MODEL, TestServer, capabilities, say, start, start_with, test_config};
use moe_server::{ChatCodec, Config, Secret, TekkenCodec, ToyCodec, ToyScript};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

const PATH: &str = "/v1/messages";

async fn serve(script: ToyScript) -> TestServer {
    let config = Config {
        messages_api: true,
        ..test_config()
    };
    start_with(script, config, capabilities(), Arc::new(ToyCodec)).await
}

/// Tokens in the toy form; `<think>`, `</think>`, `<call>`, `<args>` and `<end>` are control
/// tokens.
fn script(text: &str) -> ToyScript {
    let mut tokens = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let control = [
            ("<think>", ToyCodec::THINK),
            ("</think>", ToyCodec::END_THINK),
            ("<call>", ToyCodec::TOOL_CALLS),
            ("<args>", ToyCodec::ARGS),
            ("<end>", ToyCodec::EOS),
        ];
        if let Some((name, id)) = control.iter().find(|(name, _)| rest.starts_with(name)) {
            tokens.push(*id);
            rest = &rest[name.len()..];
        } else {
            let next = rest.char_indices().nth(1).map_or(rest.len(), |(i, _)| i);
            tokens.extend(ToyCodec::text(&rest[..next]));
            rest = &rest[next..];
        }
    }
    ToyScript {
        tokens,
        ..ToyScript::default()
    }
}

async fn post(server: &TestServer, body: &Value) -> HttpResponse {
    let body = body.to_string();
    server.send("POST", PATH, &[], body.as_bytes()).await
}

fn prompt(server: &TestServer) -> String {
    ToyCodec::render(&server.engine.last_request().unwrap().prompt)
}

fn ask(extra: Value) -> Value {
    let mut body = json!({"model": MODEL, "max_tokens": 1000,
        "messages": [{"role": "user", "content": "x"}]});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

fn tools() -> Value {
    json!([{"name": "wetter", "description": "d", "input_schema": {"type": "object"}}])
}

/// The events of a stream; checks that each is named after its type.
fn events(response: &HttpResponse) -> Vec<Value> {
    let read = |block: &str| {
        let (name, data) = block.split_once('\n').unwrap();
        let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(name.strip_prefix("event: ").unwrap(), data["type"]);
        data
    };
    let text = response.text();
    text.split("\n\n")
        .filter(|b| !b.is_empty())
        .map(read)
        .collect()
}

/// Puts the message together from the events, as clients do. Blocks come one after the other.
fn assemble(events: &[Value]) -> Value {
    assert_eq!(events[0]["type"], "message_start");
    let mut message = events[0]["message"].clone();
    let mut open: Option<(Value, String)> = None;
    for event in &events[1..] {
        let blocks = message["content"].as_array_mut().unwrap();
        match event["type"].as_str().unwrap() {
            "content_block_start" => {
                assert!(open.is_none());
                assert_eq!(event["index"], blocks.len());
                open = Some((event["content_block"].clone(), String::new()));
            }
            "content_block_delta" => {
                assert_eq!(event["index"], blocks.len());
                let (block, input) = open.as_mut().unwrap();
                let delta = &event["delta"];
                for key in ["text", "thinking", "signature"] {
                    if let Some(piece) = delta[key].as_str() {
                        let all = format!("{}{piece}", block[key].as_str().unwrap());
                        block[key] = json!(all);
                    }
                }
                input.push_str(delta["partial_json"].as_str().unwrap_or_default());
            }
            "content_block_stop" => {
                let (mut block, input) = open.take().unwrap();
                if block["type"] == "tool_use" {
                    block["input"] = serde_json::from_str(&input).unwrap();
                }
                blocks.push(block);
            }
            "message_delta" => {
                message["stop_reason"] = event["delta"]["stop_reason"].clone();
                message["stop_sequence"] = event["delta"]["stop_sequence"].clone();
                message["usage"] = event["usage"].clone();
            }
            "message_stop" | "ping" => {}
            other => panic!("{other}"),
        }
    }
    assert!(open.is_none());
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    message
}

/// The answer in one piece, after checking that the stream gives the same.
async fn both_ways(server: &TestServer, body: &Value) -> Value {
    let whole = post(server, body).await;
    assert_eq!(whole.status, 200, "{}", whole.text());
    let mut whole = whole.json();
    let mut body = body.clone();
    body["stream"] = json!(true);
    let response = post(server, &body).await;
    assert_eq!(response.header("content-type"), Some("text/event-stream"));
    let mut streamed = assemble(&events(&response));
    // Ids are made anew for every answer.
    for message in [&mut whole, &mut streamed] {
        assert!(message["id"].as_str().unwrap().starts_with("msg_"));
        message["id"] = json!("");
        for block in message["content"].as_array_mut().unwrap() {
            if block["type"] == "tool_use" {
                assert!(block["id"].as_str().unwrap().starts_with("toolu_"));
                block["id"] = json!("");
            }
        }
    }
    assert_eq!(whole, streamed);
    whole
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_route_is_off_unless_asked_for() {
    let server = start(say("ok")).await;
    for path in [PATH, "/v1/messages/count_tokens"] {
        let body = ask(json!({})).to_string();
        let response = server.send("POST", path, &[], body.as_bytes()).await;
        assert_eq!(response.status, 404);
        let error = &response.json()["error"];
        assert_eq!(error["code"], "unknown_route");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("MOE_MESSAGES_API=1")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reasoning_text_and_calls_become_blocks() {
    let server = serve(ToyScript {
        cached_tokens: 3,
        ..script(
            "<think>Hm.</think>Moment.<call>wetter<args>{\"z\": 1, \"a\": \"Köln\"}\
             <call>wetter<args>{}<end>",
        )
    })
    .await;
    let message = both_ways(&server, &ask(json!({"tools": tools()}))).await;
    assert_eq!(
        message["content"],
        json!([
            {"type": "thinking", "thinking": "Hm.", "signature": "moe1."},
            {"type": "text", "text": "Moment."},
            {"type": "tool_use", "id": "", "name": "wetter", "input": {"z": 1, "a": "Köln"}},
            {"type": "tool_use", "id": "", "name": "wetter", "input": {}},
        ])
    );
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert_eq!(message["model"], MODEL);
    assert_eq!(message["stop_reason"], "tool_use");
    assert_eq!(message["stop_sequence"], Value::Null);
    let read = server.engine.last_request().unwrap().prompt.len();
    let usage = &message["usage"];
    assert_eq!(usage["input_tokens"], read - 3);
    assert_eq!(usage["cache_read_input_tokens"], 3);
    assert_eq!(usage["output_tokens_details"]["thinking_tokens"], 4);
    // The keys of the input keep their order: the next prompt has to begin like this answer.
    let text = post(&server, &ask(json!({"tools": tools()}))).await.text();
    assert!(text.contains(r#""input":{"z": 1, "a": "Köln"}"#), "{text}");

    // Without a tool list there are no calls, as on the chat route.
    let message = both_ways(&server, &ask(json!({}))).await;
    assert_eq!(message["stop_reason"], "end_turn");
    assert_eq!(message["content"].as_array().unwrap().len(), 2);

    // Nothing at all is an answer too.
    server.engine.set_script(script("<end>"));
    let message = both_ways(&server, &ask(json!({}))).await;
    assert_eq!(message["content"], json!([]));
    assert_eq!(message["stop_reason"], "end_turn");
}

/// Clients parse the input while it arrives and drop the whole answer if they cannot.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_input_of_a_call_is_always_an_object() {
    let server = serve(ToyScript::default()).await;
    for wrong in [
        r#"{"ort": "Kö"#,
        "{'ort': 1}",
        r#"["ort"]"#,
        r#"{"ort": 1} und"#,
        r#"{"ort": "\ud800"}"#,
        "null",
    ] {
        let text = format!("<call>wetter<args>{wrong}<end>");
        server.engine.set_script(script(&text));
        let message = both_ways(&server, &ask(json!({"tools": tools()}))).await;
        assert_eq!(message["stop_reason"], "tool_use");
        let input = &message["content"][0]["input"];
        assert_eq!(input, &json!({"INVALID_JSON": wrong}));
    }
    // No arguments at all are none.
    server.engine.set_script(script("<call>wetter<end>"));
    let message = both_ways(&server, &ask(json!({"tools": tools()}))).await;
    assert_eq!(message["content"][0]["input"], json!({}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_cut_off_by_the_limit_is_not_handed_out() {
    let first = r#"<call>wetter<args>{"a": 1}"#;
    let server = serve(script(&format!(
        "{first}<call>wetter<args>{{\"b\": 2}}<end>"
    )))
    .await;
    // Into the second call, and to its last brace: the model has not ended it either.
    let one = 1 + "wetter".len() + 1 + r#"{"a": 1}"#.len();
    for limit in [one + 10, 2 * one] {
        let body = ask(json!({"tools": tools(), "max_tokens": limit}));
        let message = both_ways(&server, &body).await;
        assert_eq!(message["stop_reason"], "max_tokens");
        assert_eq!(message["content"].as_array().unwrap().len(), 1);
        assert_eq!(message["content"][0]["input"], json!({"a": 1}));
        assert_eq!(message["usage"]["output_tokens"], limit);
    }
    let body = ask(json!({"tools": tools(), "max_tokens": 5}));
    let response = post(&server, &body).await;
    assert_eq!(response.json()["content"], json!([]));
    let adjusted = response.header("x-moe-adjusted").unwrap();
    assert!(adjusted.contains("cut off"), "{adjusted}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_call_at_most_if_asked_for() {
    let server = serve(script(
        "<call>wetter<args>{\"a\": 1}<call>wetter<args>{\"b\": 2}<end>",
    ))
    .await;
    let choice = json!({"type": "auto", "disable_parallel_tool_use": true});
    let body = ask(json!({"tools": tools(), "tool_choice": choice}));
    let message = both_ways(&server, &body).await;
    assert_eq!(message["stop_reason"], "tool_use");
    assert_eq!(message["content"].as_array().unwrap().len(), 1);
    assert_eq!(message["content"][0]["input"], json!({"a": 1}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_end_has_its_reason() {
    let server = serve(say("eins zwei drei")).await;
    let body = ask(json!({"stop_sequences": ["drei", "zwei"]}));
    let message = both_ways(&server, &body).await;
    assert_eq!(message["stop_reason"], "stop_sequence");
    assert_eq!(message["stop_sequence"], "zwei");
    assert_eq!(message["content"][0]["text"], "eins ");

    let message = both_ways(&server, &ask(json!({"max_tokens": 4}))).await;
    assert_eq!(message["stop_reason"], "max_tokens");

    // The context has 4096 tokens.
    let long = json!([{"role": "user", "content": "x".repeat(4080)}]);
    let message = both_ways(&server, &ask(json!({"messages": long}))).await;
    assert_eq!(message["stop_reason"], "model_context_window_exceeded");
    let long = json!([{"role": "user", "content": "x".repeat(5000)}]);
    let response = post(&server, &ask(json!({"messages": long}))).await;
    assert_eq!(response.status, 400);
    let message = response.json()["error"]["message"].clone();
    let message = message.as_str().unwrap();
    assert!(message.starts_with("prompt is too long: 50"), "{message}");
    assert!(message.ends_with(" tokens > 4096 maximum"), "{message}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_conversation_becomes_the_prompt_of_the_chat_route() {
    let server = serve(say("ok")).await;
    let call = |id: &str, n: u32| json!({"type": "tool_use", "id": id, "name": "wetter", "input": {"n": n}});
    let body = json!({
        "model": MODEL, "max_tokens": 10, "tools": tools(),
        "output_config": {"effort": "low"},
        "system": [
            {"type": "text", "text": "x-client-version: v=1; id=abc;"},
            {"type": "text", "text": "S1", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "S2"},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "T", "signature": "moe1."},
                {"type": "text", "text": "A"}, call("toolu_1", 1), call("toolu_2", 2)]},
            {"role": "system", "content": "Merke."},
            {"role": "user", "content": [
                {"type": "text", "text": "dazu"},
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "R1"},
                {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true,
                 "content": [{"type": "text", "text": "R2"}]}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "", "signature": "moe1.SGFsbG8="},
                {"type": "thinking", "thinking": "fremd", "signature": "Eq"},
                {"type": "text", "text": "B"}]},
            {"role": "user", "content": "c"},
        ],
    });
    let response = post(&server, &body).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let of_messages = prompt(&server);
    assert_eq!(
        response.header("x-moe-ignored"),
        Some("cache_control, messages[].content[].is_error")
    );
    let adjusted = response.header("x-moe-adjusted").unwrap();
    for part in [
        "system[0] left out",
        "messages[2] passed on",
        "messages[4].content[1] left out",
    ] {
        assert!(adjusted.contains(part), "{adjusted}");
    }

    let tools = json!([{"type": "function", "function":
        {"name": "wetter", "description": "d", "parameters": {"type": "object"}}}]);
    let call = |id: &str, n: u32| {
        json!({"id": id, "type": "function",
            "function": {"name": "wetter", "arguments": format!("{{\"n\":{n}}}")}})
    };
    let chat = json!({
        "model": MODEL, "reasoning_effort": "low", "tools": tools, "messages": [
            {"role": "system", "content": "S1\n\nS2"},
            {"role": "user", "content": "a\n\nb"},
            {"role": "assistant", "content": "A", "reasoning_content": "T",
             "tool_calls": [call("1", 1), call("2", 2)]},
            {"role": "tool", "tool_call_id": "1", "content": "R1"},
            {"role": "tool", "tool_call_id": "2", "content": "R2"},
            {"role": "user", "content": "Merke."},
            {"role": "user", "content": "dazu"},
            {"role": "assistant", "content": "B", "reasoning_content": "Hallo"},
            {"role": "user", "content": "c"},
        ],
    });
    assert_eq!(server.post(&chat).await.status, 200);
    assert_eq!(of_messages, prompt(&server));

    // An answer begun by the client goes on; one that was empty is left out.
    let messages =
        json!([{"role": "user", "content": "x"}, {"role": "assistant", "content": "Es ist"}]);
    let response = post(&server, &ask(json!({"messages": messages}))).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert!(prompt(&server).ends_with("Es ist"));
    let messages = json!([{"role": "user", "content": "x"}, {"role": "assistant", "content": []},
        {"role": "user", "content": "y"}]);
    assert_eq!(
        post(&server, &ask(json!({"messages": messages})))
            .await
            .status,
        200
    );
}

/// Who does not want to see the reasoning gets it in the signature, so that it comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hidden_reasoning_comes_back_with_the_next_turn() {
    let server = serve(script("<think>Grüße 😀</think>A<end>")).await;
    let thinking = json!({"type": "adaptive", "display": "omitted"});
    let message = both_ways(&server, &ask(json!({"thinking": thinking}))).await;
    assert_eq!(message["content"][0]["thinking"], "");
    let messages = json!([{"role": "user", "content": "x"},
        {"role": "assistant", "content": message["content"]}, {"role": "user", "content": "y"}]);
    post(&server, &ask(json!({"messages": messages}))).await;
    let prompt = prompt(&server);
    assert!(prompt.contains("<13>Grüße 😀<14>A<2>"), "{prompt}");
}

/// What was changed or ignored is named in headers, which clients read only up to a few kilobytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn long_lists_of_changes_are_cut_short() {
    let server = serve(say("ok")).await;
    let mut messages = vec![json!({"role": "user", "content": "a"})];
    for _ in 0..2500 {
        messages.push(json!({"role": "assistant", "content": ""}));
        messages.push(json!({"role": "system", "content": "s"}));
    }
    messages.push(json!({"role": "user", "content": "b"}));
    let metadata: serde_json::Map<String, Value> =
        (0..5000).map(|i| (format!("name-{i}"), json!(1))).collect();
    let body = ask(json!({"messages": messages, "metadata": metadata}));
    let response = post(&server, &body).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let adjusted = response.header("x-moe-adjusted").unwrap();
    assert!(adjusted.contains("messages[1] left out"), "{adjusted}");
    assert!(adjusted.contains("4992 more changes"), "{adjusted}");
    let ignored = response.header("x-moe-ignored").unwrap();
    assert!(ignored.contains("metadata.name-0"), "{ignored}");
    assert!(adjusted.len() < 2000 && ignored.len() < 2000);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fields_are_used_named_or_refused() {
    let server = serve(say("ok")).await;
    let body = ask(json!({
        "temperature": 0.5, "top_p": 0.9, "top_k": 7, "metadata": {"user_id": "u", "x": 1},
        "thinking": {"type": "enabled", "budget_tokens": 2000}, "service_tier": "auto",
        "context_management": {"edits": []}, "speed": "fast", "system": "",
    }));
    let response = post(&server, &body).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(
        response.header("x-moe-ignored"),
        Some("context_management, metadata.x, service_tier, speed, thinking.budget_tokens")
    );
    let sent = server.engine.last_request().unwrap();
    assert_eq!((sent.sampling.temperature, sent.sampling.top_k), (0.5, 7));
    assert!(sent.conversation.is_some());
    let thinking = json!({"thinking": {"type": "disabled"}});
    let response = post(&server, &ask(thinking)).await;
    assert!(response.header("x-moe-adjusted").unwrap().contains("low"));

    let block = |block: Value| json!({"messages": [{"role": "user", "content": [block]}]});
    for (extra, words) in [
        (
            json!({"safeguards": {}}),
            "safeguards: Extra inputs are not permitted",
        ),
        (json!({"messages": []}), "messages"),
        (
            json!({"messages": [{"role": "user"}]}),
            "messages[0].content",
        ),
        (
            json!({"messages": [{"role": "tool", "content": "x"}]}),
            "messages[0].role",
        ),
        (json!({"stop_sequences": "x"}), "stop_sequences"),
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"thinking": {"type": "on"}}), "thinking.type"),
        (
            json!({"tool_choice": {"type": "any"}, "tools": tools()}),
            "tool_choice",
        ),
        (
            json!({"tool_choice": {"type": "tool", "name": "wetter"}, "tools": tools()}),
            "tool_choice",
        ),
        (
            json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
            "Input tag 'web_search_20250305'",
        ),
        (
            json!({"tools": [{"name": "f", "input_schema": {}, "strict": true}]}),
            "strict",
        ),
        (
            json!({"tools": [{"name": "f", "input_schema": {}, "defer_loading": true}]}),
            "tools[0].defer_loading: Extra inputs",
        ),
        (
            json!({"output_config": {"format": {"type": "json_schema", "schema": {}}}}),
            "json_schema",
        ),
        (
            block(json!({"type": "document", "source": {}})),
            "\"document\"",
        ),
        (
            block(json!({"type": "text", "text": "x", "y": 1})),
            "messages[0].content[0].y",
        ),
        (
            block(
                json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
            "data": "AAAA"}}),
            ),
            "--vision",
        ),
    ] {
        let response = post(&server, &ask(extra.clone())).await;
        assert_eq!(response.status, 400, "{extra}");
        let body = response.json();
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(response.header("request-id"), body["request_id"].as_str());
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains(words), "{extra}: {message}");
    }
    // Clients that let the server keep the conversation go on without that if it says so.
    let response = post(&server, &ask(json!({"thread": {"type": "create"}}))).await;
    assert_eq!(response.status, 400);
    let details = &response.json()["error"]["details"];
    assert_eq!(details["error_code"], "thread_unsupported_request");
    let response = post(&server, &ask(json!({"model": "other"}))).await;
    assert_eq!(response.status, 404);
    assert_eq!(response.json()["error"]["type"], "not_found_error");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tokens_are_counted_without_a_generation() {
    let server = serve(say("ok")).await;
    let body = ask(json!({"system": "S", "tools": tools()}));
    let text = body.to_string();
    let path = "/v1/messages/count_tokens";
    let count = server.send("POST", path, &[], text.as_bytes()).await;
    assert_eq!(count.status, 200);
    assert!(server.engine.last_request().is_none());
    post(&server, &body).await;
    let read = server.engine.last_request().unwrap().prompt.len();
    assert_eq!(count.json(), json!({"input_tokens": read}));
    let bad = server.send("POST", path, &[], b"{").await;
    assert_eq!((bad.status, &bad.json()["type"]), (400, &json!("error")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_key_may_come_in_the_header_of_this_api() {
    for messages_api in [true, false] {
        let config = Config {
            messages_api,
            api_key: Some(Secret("s3cret".to_owned())),
            ..test_config()
        };
        let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
        let body = ask(json!({})).to_string();
        let send = async |name: &str, value: &str| {
            let headers = [(name, value)];
            server.send("POST", PATH, &headers, body.as_bytes()).await
        };
        let found = if messages_api { 200 } else { 404 };
        assert_eq!(send("Authorization", "Bearer s3cret").await.status, found);
        let own = send("x-api-key", "s3cret").await.status;
        assert_eq!(own, if messages_api { 200 } else { 401 });
        let wrong = send("x-api-key", "s3cre").await;
        assert_eq!(wrong.status, 401);
        if messages_api {
            assert_eq!(wrong.json()["error"]["type"], "authentication_error");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failures_cancelling_and_the_log() {
    let server = serve(ToyScript {
        fail: Some("device lost".to_owned()),
        ..say("ab")
    })
    .await;
    let response = post(&server, &ask(json!({}))).await;
    assert_eq!(response.status, 500);
    assert_eq!(response.json()["error"]["type"], "api_error");
    let response = post(&server, &ask(json!({"stream": true}))).await;
    let events = events(&response);
    let last = events.last().unwrap();
    assert_eq!(last["type"], "error");
    assert_eq!(
        last["error"],
        json!({"type": "api_error", "message": "device lost"})
    );

    server.engine.set_script(ToyScript {
        delay: Duration::from_millis(20),
        ..say(&"x".repeat(1000))
    });
    let body = ask(json!({"stream": true})).to_string();
    let id = [("X-Client-Request-Id", "gone-1")];
    let mut stream = server.open("POST", PATH, &id, body.as_bytes()).await;
    let mut some = [0; 400];
    stream.read_exact(&mut some).await.unwrap();
    drop(stream);
    server.wait_cancelled(1).await;
    let line = server.chat_log("gone-1").await;
    assert_eq!(
        (&line["end"], &line["api"]),
        (&json!("cancelled"), &json!("messages"))
    );
}

/// While a call is held back nothing else would show that the answer is still coming.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_silent_stream_has_pings() {
    let server = serve(ToyScript {
        delay: Duration::from_millis(150),
        ..script("<call>wetter<args>{\"a\": \"0123456789012345678901234567890123456\"}<end>")
    })
    .await;
    let body = ask(json!({"stream": true, "tools": tools()}));
    let events = events(&post(&server, &body).await);
    assert!(events.iter().any(|event| event["type"] == "ping"));
    assert_eq!(assemble(&events)["stop_reason"], "tool_use");
    // Reasoning nobody wants to see is silence too.
    server.engine.set_script(ToyScript {
        delay: Duration::from_millis(150),
        ..script("<think>0123456789012345678901234567890123456789</think>A<end>")
    });
    let thinking = json!({"type": "adaptive", "display": "omitted"});
    let body = ask(json!({"stream": true, "thinking": thinking}));
    let events = self::events(&post(&server, &body).await);
    assert!(events.iter().any(|event| event["type"] == "ping"));
}

/// The second prompt has to begin with all of the first one and its answer, else the engine reads
/// the conversation again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_next_turn_begins_with_this_one() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let path = std::path::Path::new(&dir).join("tekken.json");
    let codec = Arc::new(TekkenCodec::from_file(path).expect("tekken.json loads"));
    let of = |text: &str| codec.encode_text(text).unwrap().unwrap();
    let control = |name: &str| vec![codec.tokenizer().special_id(name).unwrap()];
    let written = [
        control("[THINK]"),
        of("Zwei Orte 🤔."),
        control("[/THINK]"),
        of("Ich sehe nach."),
        control("[TOOL_CALLS]"),
        of("wetter"),
        control("[ARGS]"),
        of(r#"{"zone": "DE", "city": "Köln", "days": [1, 2]}"#),
        control("[TOOL_CALLS]"),
        of("wetter"),
        control("[ARGS]"),
        of("{}"),
        control("</s>"),
    ]
    .concat();
    let config = Config {
        messages_api: true,
        ..test_config()
    };
    let server = start_with(
        ToyScript {
            tokens: written.clone(),
            ..ToyScript::default()
        },
        config,
        capabilities(),
        codec,
    )
    .await;
    // As text: a value of the test would sort the keys of the input.
    let head = format!(
        r#""model": "{MODEL}", "max_tokens": 500, "system": "S", "tools": {}, "messages": [{{"role": "user", "content": "Wetter?"}}"#,
        tools()
    );
    for display in ["summarized", "omitted"] {
        let head =
            format!(r#"{{"thinking": {{"type": "adaptive", "display": "{display}"}}, {head}"#);
        let first = format!("{head}]}}");
        let answer = server.send("POST", PATH, &[], first.as_bytes()).await;
        assert_eq!(answer.status, 200, "{}", answer.text());
        let before = server.engine.last_request().unwrap().prompt;
        let blocks = answer.json();
        let id = |n: usize| blocks["content"][n]["id"].as_str().unwrap().to_owned();
        let text = answer.text();
        let from = text.find(r#""content":"#).unwrap() + r#""content":"#.len();
        let content = &text[from..text.find(r#","stop_reason""#).unwrap()];
        let second = format!(
            r#"{head}, {{"role": "assistant", "content": {content}}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "{}", "content": "Regen"}}, {{"type": "tool_result", "tool_use_id": "{}", "content": "Sonne"}}]}}]}}"#,
            id(2),
            id(3)
        );
        let answer = server.send("POST", PATH, &[], second.as_bytes()).await;
        assert_eq!(answer.status, 200, "{}", answer.text());
        let after = server.engine.last_request().unwrap().prompt;
        assert!(
            after.starts_with(&[before, written.clone()].concat()),
            "{display}"
        );
    }
}
