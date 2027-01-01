//! Integration tests against the real HTTP server in this process, with the
//! toy engine and the toy tokenizer. They need no model file.

mod common;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::json_mask::MaskedToyCodec;
use common::{MODEL, capabilities, joined, say, start, start_with, test_config};
use moe_server::{
    Capabilities, ChatCodec, CodecError, Config, Grammar, ModelInfo, OutputSplitter,
    RecommendedSampling, Secret, Server, ToyCodec, ToyEngine, ToyScript,
};
use moe_tokenizer::EncodedPrompt;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

fn user(text: &str) -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": text}]})
}

fn with(mut body: Value, extra: Value) -> Value {
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// Tokens of an answer with reasoning, text and optionally tool calls.
fn script_tokens(thinking: &str, text: &str, calls: &[(&str, &str)]) -> Vec<u32> {
    let mut tokens = Vec::new();
    if !thinking.is_empty() {
        tokens.push(ToyCodec::THINK);
        tokens.extend(ToyCodec::text(thinking));
        tokens.push(ToyCodec::END_THINK);
    }
    tokens.extend(ToyCodec::text(text));
    for (name, arguments) in calls {
        tokens.push(ToyCodec::TOOL_CALLS);
        tokens.extend(ToyCodec::text(name));
        tokens.push(ToyCodec::ARGS);
        tokens.extend(ToyCodec::text(arguments));
    }
    tokens.push(ToyCodec::EOS);
    tokens
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_answer_has_the_openai_shape() {
    let server = start(ToyScript {
        cached_tokens: 3,
        ..say("Grüße aus Köln")
    })
    .await;
    let response = server
        .send(
            "POST",
            "/v1/chat/completions",
            &[("X-Client-Request-Id", "req-42")],
            user("Hallo").to_string().as_bytes(),
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(response.header("content-type"), Some("application/json"));
    assert_eq!(response.header("x-request-id"), Some("req-42"));
    assert_eq!(response.header("x-moe-ignored"), None);
    let body = response.json();
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL);
    assert!(body["created"].as_u64().unwrap() > 1_700_000_000);
    let choice = &body["choices"][0];
    assert_eq!(body["choices"].as_array().unwrap().len(), 1);
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["logprobs"], Value::Null);
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "Grüße aus Köln");
    assert!(choice["message"].get("reasoning_content").is_none());
    assert!(choice["message"].get("tool_calls").is_none());

    let prompt = server.engine.last_request().unwrap().prompt;
    let usage = &body["usage"];
    assert_eq!(usage["prompt_tokens"], prompt.len());
    assert_eq!(usage["completion_tokens"], "Grüße aus Köln".len());
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        (prompt.len() + "Grüße aus Köln".len()) as u64
    );
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 3);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 0);
    assert_eq!(body["timings"]["cache_n"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_tokens_ends_with_length() {
    let server = start(say("abcdefghij")).await;
    for field in ["max_tokens", "max_completion_tokens"] {
        let body = server
            .post(&with(user("x"), json!({field: 4})))
            .await
            .json();
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["choices"][0]["message"]["content"], "abcd");
        assert_eq!(body["usage"]["completion_tokens"], 4);
        assert_eq!(server.engine.last_request().unwrap().sampling.max_tokens, 4);
    }
    // Equal values are fine, different values are not.
    let both = json!({"max_tokens": 4, "max_completion_tokens": 4});
    assert_eq!(server.post(&with(user("x"), both)).await.status, 200);
    let both = json!({"max_tokens": 4, "max_completion_tokens": 5});
    let response = server.post(&with(user("x"), both)).await;
    assert_eq!(response.status, 400);

    // More than the context has room for: lowered, and said so.
    let response = server
        .post(&with(user("x"), json!({"max_tokens": 1_000_000})))
        .await;
    assert_eq!(response.status, 200);
    assert!(
        response
            .header("x-moe-adjusted")
            .unwrap()
            .contains("max_tokens lowered from 1000000"),
    );
    let sent = server.engine.last_request().unwrap();
    assert_eq!(sent.sampling.max_tokens as usize + sent.prompt.len(), 4096);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_chunks_end_with_finish_usage_and_done() {
    let server = start(ToyScript {
        cached_tokens: 2,
        ..say("Hallo Welt")
    })
    .await;
    let request = with(
        user("x"),
        json!({"stream": true, "stream_options": {"include_usage": true}}),
    );
    let response = server.post(&request).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.header("content-type"), Some("text/event-stream"));
    let events = response.events();
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks = &events[..events.len() - 1];
    let id = chunks[0]["id"].as_str().unwrap();
    for chunk in chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], id);
        assert_eq!(chunk["model"], MODEL);
        assert!(chunk["created"].is_u64());
    }
    // First chunk: the role. Then text. Then the finish reason with an
    // empty delta. Then usage with no choices.
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], Value::Null);
    let (reasoning, content) = joined(chunks);
    assert_eq!(content, "Hallo Welt");
    assert_eq!(reasoning, "");
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    assert_eq!(finish["usage"], Value::Null);
    let last = &chunks[chunks.len() - 1];
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 10);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
    let reasons: Vec<&Value> = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"].get(0))
        .map(|choice| &choice["finish_reason"])
        .filter(|reason| !reason.is_null())
        .collect();
    assert_eq!(reasons.len(), 1, "exactly one chunk carries the reason");

    // Without include_usage: no usage chunk and no usage key.
    let events = server
        .post(&with(user("x"), json!({"stream": true})))
        .await
        .events();
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks = &events[..events.len() - 1];
    assert!(chunks.iter().all(|chunk| chunk.get("usage").is_none()));
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );

    // Length in a stream.
    let events = server
        .post(&with(user("x"), json!({"stream": true, "max_tokens": 3})))
        .await
        .events();
    assert_eq!(
        events[events.len() - 2]["choices"][0]["finish_reason"],
        "length"
    );
    assert_eq!(joined(&events).1, "Hal");

    // stream_options without stream is an error, as with OpenAI.
    let response = server
        .post(&with(
            user("x"),
            json!({"stream_options": {"include_usage": true}}),
        ))
        .await;
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["param"], "stream_options");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reasoning_is_separated_from_the_answer() {
    let server = start(ToyScript {
        tokens: script_tokens("Erst denken.", "Dann antworten.", &[]),
        ..ToyScript::default()
    })
    .await;
    let body = server.post(&user("x")).await.json();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Erst denken.");
    assert_eq!(message["content"], "Dann antworten.");
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        "Erst denken.".len() + 1
    );

    let events = server
        .post(&with(user("x"), json!({"stream": true})))
        .await
        .events();
    let (reasoning, content) = joined(&events);
    assert_eq!(reasoning, "Erst denken.");
    assert_eq!(content, "Dann antworten.");
    // No chunk mixes both kinds.
    for event in &events {
        let delta = &event["choices"][0]["delta"];
        assert!(
            delta.get("reasoning_content").is_none()
                || delta.get("content").is_none_or(|c| c == "")
        );
    }

    // Reasoning off: nothing in the field. The effort reaches the prompt.
    server.engine.set_script(say("Nur Antwort."));
    let body = server
        .post(&with(user("x"), json!({"reasoning_effort": "low"})))
        .await
        .json();
    assert!(
        body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<15>low<16>"), "{prompt}");
    server.post(&user("x")).await;
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<15>high<16>"), "{prompt}");

    // The nested form that some clients send means the same.
    let nested = json!({"reasoning": {"enabled": true, "effort": "max"}});
    assert_eq!(server.post(&with(user("x"), nested)).await.status, 200);
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<15>max<16>"), "{prompt}");
    for (reasoning, param) in [
        (
            json!({"effort": "low", "max_tokens": 100}),
            "reasoning.max_tokens",
        ),
        (json!("high"), "reasoning"),
        (json!({"effort": 3}), "reasoning.effort"),
        (json!({"enabled": "no"}), "reasoning.enabled"),
    ] {
        let response = server
            .post(&with(user("x"), json!({"reasoning": reasoning})))
            .await;
        assert_eq!(response.status, 400, "{reasoning}");
        assert_eq!(response.json()["error"]["param"], param, "{reasoning}");
    }
    let clash = json!({"reasoning_effort": "low", "reasoning": {"effort": "high"}});
    assert_eq!(server.post(&with(user("x"), clash)).await.status, 400);

    // An effort the model does not have (the toy model has low, high, max)
    // is not refused: it is mapped to a supported one, and the change is
    // named with the old and the new value in the header and in the log.
    for (index, (extra, used, old)) in [
        (
            json!({"reasoning_effort": "medium"}),
            "high",
            "reasoning_effort 'medium'",
        ),
        (
            json!({"reasoning_effort": "xhigh"}),
            "max",
            "reasoning_effort 'xhigh'",
        ),
        (
            json!({"reasoning_effort": "minimal"}),
            "low",
            "reasoning_effort 'minimal'",
        ),
        (
            json!({"reasoning_effort": "none"}),
            "low",
            "reasoning_effort 'none'",
        ),
        (
            json!({"reasoning_effort": "ultra"}),
            "high",
            "reasoning_effort 'ultra'",
        ),
        (
            json!({"reasoning_effort": "sehr hoch\u{e9}"}),
            "high",
            "reasoning_effort 'sehr?hoch?'",
        ),
        (
            json!({"reasoning": {"effort": "medium"}}),
            "high",
            "reasoning.effort 'medium'",
        ),
        (
            json!({"reasoning": {"enabled": true, "effort": "none"}}),
            "low",
            "reasoning.effort 'none'",
        ),
        (
            json!({"reasoning": {"enabled": false}}),
            "low",
            "reasoning.enabled false",
        ),
        (
            json!({"reasoning": {"enabled": false, "effort": "max"}}),
            "low",
            "reasoning.enabled false",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("effort-{index}");
        let response = server
            .send(
                "POST",
                "/v1/chat/completions",
                &[("X-Client-Request-Id", &id)],
                with(user("x"), extra.clone()).to_string().as_bytes(),
            )
            .await;
        assert_eq!(response.status, 200, "{extra}: {}", response.text());
        let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
        assert!(
            prompt.contains(&format!("<15>{used}<16>")),
            "{extra}: {prompt}"
        );
        let header = response
            .header("x-moe-adjusted")
            .unwrap_or_default()
            .to_owned();
        let expected = format!("{old} changed to reasoning_effort '{used}'");
        assert!(header.contains(&expected), "{extra}: {header}");
        assert!(header.contains("supported: low/high/max"), "{header}");
        let line = server.chat_log(&id).await;
        assert_eq!(line["reasoning_effort"], used, "{line}");
        assert!(
            line["adjusted"][0].as_str().unwrap().contains(&expected),
            "{line}"
        );
    }
    // A supported effort is used as it is, without a note.
    for effort in ["low", "high", "max"] {
        let response = server
            .post(&with(user("x"), json!({"reasoning_effort": effort})))
            .await;
        assert_eq!(response.status, 200);
        assert!(response.header("x-moe-adjusted").is_none());
    }

    // Cut off inside the reasoning: content is empty, reason is length.
    server.engine.set_script(ToyScript {
        tokens: script_tokens("Sehr langes Denken", "nie erreicht", &[]),
        ..ToyScript::default()
    });
    let body = server
        .post(&with(user("x"), json!({"max_tokens": 6})))
        .await
        .json();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "Sehr ");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_with_an_empty_assistant_message_is_accepted() {
    let server = start(say("ok")).await;
    for empty in [
        json!({"role": "assistant", "content": ""}),
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant"}),
        json!({"role": "assistant", "content": null, "tool_calls": null, "refusal": null}),
        json!({"role": "assistant", "content": [], "tool_calls": []}),
        json!({"role": "assistant", "content": "", "reasoning_content": "abgeschnitten"}),
    ] {
        let request = json!({"model": MODEL, "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "eins"},
            empty,
            {"role": "user", "content": "zwei"},
        ]});
        let response = server.post(&request).await;
        assert_eq!(response.status, 200, "{empty}: {}", response.text());
        let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
        assert!(
            prompt.contains("eins") && prompt.contains("zwei"),
            "{prompt}"
        );
        // A turn with nothing in it is left out, and the answer says so; a
        // turn that still has its reasoning stays in the prompt.
        let kept = empty.get("reasoning_content").is_some();
        assert_eq!(
            prompt.contains("<13>abgeschnitten<14><2>"),
            kept,
            "{prompt}"
        );
        assert_eq!(response.header("x-moe-adjusted").is_none(), kept);
    }
    // Earlier reasoning is written back into the prompt (cache reuse).
    let request = json!({"model": MODEL, "messages": [
        {"role": "user", "content": "eins"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
        {"role": "user", "content": "zwei"},
    ]});
    assert_eq!(server.post(&request).await.status, 200);
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<13>R<14>A<2>"), "{prompt}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tool_calls_round_trip() {
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "wetter",
            "description": "Wetter an einem Ort",
            "parameters": {"type": "object", "zeta": 1, "alpha": 2,
                "properties": {"ort": {"type": "string"}}, "required": ["ort"]},
        },
    }]);
    let server = start(ToyScript {
        tokens: script_tokens(
            "",
            "",
            &[
                ("wetter", r#"{"ort": "Köln"}"#),
                ("wetter", r#"{"ort": "Bonn"}"#),
            ],
        ),
        ..ToyScript::default()
    })
    .await;
    let request = with(user("Wie ist das Wetter?"), json!({"tools": tools}));
    let body = server.post(&request).await.json();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], Value::Null);
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    for (call, place) in calls.iter().zip(["Köln", "Bonn"]) {
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "wetter");
        let arguments: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({"ort": place}));
        let id = call["id"].as_str().unwrap();
        assert!(id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()));
    }
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    // The tool list is in the prompt with the key order of the request
    // (sent as text: `json!` would sort the keys before sending).
    let raw = r#"{"model":"toy-model","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","zeta":1,"alpha":2}}}]}"#;
    let response = server
        .send("POST", "/v1/chat/completions", &[], raw.as_bytes())
        .await;
    assert_eq!(response.status, 200);
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(
        prompt.contains(r#"f{"type":"object","zeta":1,"alpha":2}"#),
        "{prompt}"
    );

    // Stream: name first, then the arguments in pieces.
    let events = server
        .post(&with(request.clone(), json!({"stream": true})))
        .await
        .events();
    let mut names = Vec::new();
    let mut arguments = [String::new(), String::new()];
    for event in &events {
        let Some(deltas) = event["choices"][0]["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for delta in deltas {
            let index = delta["index"].as_u64().unwrap() as usize;
            if let Some(name) = delta["function"]["name"].as_str() {
                assert!(delta["id"].is_string());
                assert_eq!(delta["type"], "function");
                names.push((index, name.to_owned()));
            }
            arguments[index].push_str(delta["function"]["arguments"].as_str().unwrap());
        }
    }
    assert_eq!(
        names,
        vec![(0, "wetter".to_owned()), (1, "wetter".to_owned())]
    );
    assert_eq!(arguments[0], r#"{"ort": "Köln"}"#);
    assert_eq!(arguments[1], r#"{"ort": "Bonn"}"#);
    assert_eq!(
        events[events.len() - 2]["choices"][0]["finish_reason"],
        "tool_calls"
    );

    // Second turn: the calls and their results go back in.
    server.engine.set_script(say("In Köln regnet es."));
    let mut messages = vec![
        json!({"role": "user", "content": "Wie ist das Wetter?"}),
        choice["message"].clone(),
    ];
    for (call, result) in calls.iter().zip(["Regen", "Sonne"]) {
        messages.push(json!({"role": "tool", "tool_call_id": call["id"], "content": result}));
    }
    let second = json!({"model": MODEL, "messages": messages, "tools": tools});
    let response = server.post(&second).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let body = response.json();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "In Köln regnet es."
    );
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<9>Regen<10><9>Sonne<10>"), "{prompt}");
    assert!(prompt.contains("<11>wetter<12>"), "{prompt}");

    // tool_choice: none leaves the tools out, forcing is refused by name.
    server
        .post(&with(request.clone(), json!({"tool_choice": "none"})))
        .await;
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(!prompt.contains("wetter"), "{prompt}");
    for choice in [
        json!("required"),
        json!({"type": "function", "function": {"name": "wetter"}}),
    ] {
        let response = server
            .post(&with(request.clone(), json!({"tool_choice": choice})))
            .await;
        assert_eq!(response.status, 400);
        assert_eq!(response.json()["error"]["param"], "tool_choice");
    }
}

/// Text, finish reason and tool calls (name and arguments) of an answer, without and with a stream.
async fn both_ways(
    server: &common::TestServer,
    body: &Value,
) -> [(String, String, Vec<(String, String)>); 2] {
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let answer = server.post(body).await.json();
    let choice = &answer["choices"][0];
    let calls = choice["message"]["tool_calls"].as_array().map(|calls| {
        let pair = |c: &Value| {
            (
                text(&c["function"]["name"]),
                text(&c["function"]["arguments"]),
            )
        };
        calls.iter().map(pair).collect()
    });
    let collected = (
        text(&choice["message"]["content"]),
        text(&choice["finish_reason"]),
        calls.unwrap_or_default(),
    );
    let events = server
        .post(&with(body.clone(), json!({"stream": true})))
        .await
        .events();
    let mut streamed = (String::new(), String::new(), Vec::new());
    for event in &events {
        let choice = &event["choices"][0];
        streamed.0.push_str(&text(&choice["delta"]["content"]));
        streamed.1.push_str(&text(&choice["finish_reason"]));
        for delta in choice["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(name) = delta["function"]["name"].as_str() {
                streamed.2.push((name.to_owned(), String::new()));
            }
            let index = delta["index"].as_u64().unwrap() as usize;
            streamed.2[index]
                .1
                .push_str(&text(&delta["function"]["arguments"]));
        }
    }
    [collected, streamed]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_nobody_offered_a_tool_for_is_text() {
    let tools = json!([{"type": "function", "function": {"name": "wetter"}}]);
    let call = r#"{"ort": "Köln"}"#;
    let server = start(ToyScript {
        tokens: script_tokens("", "Moment. ", &[("wetter", call)]),
        ..ToyScript::default()
    })
    .await;
    for extra in [
        json!({}),
        json!({"tools": []}),
        json!({"tool_choice": "none"}),
        json!({"tools": tools, "tool_choice": "none"}),
    ] {
        for (text, reason, calls) in both_ways(&server, &with(user("x"), extra.clone())).await {
            assert_eq!(text, format!("Moment. wetter{call}"), "{extra}");
            assert_eq!(reason, "stop", "{extra}");
            assert_eq!(calls, [], "{extra}");
        }
    }
    // A stop string holds for that text too.
    let body = with(user("x"), json!({"stop": "ort"}));
    for (text, reason, calls) in both_ways(&server, &body).await {
        assert_eq!(
            (text.as_str(), reason.as_str()),
            ("Moment. wetter{\"", "stop")
        );
        assert_eq!(calls, []);
    }
    // The call ends reasoning the model did not close, as it does with tools.
    let mut tokens = vec![ToyCodec::THINK];
    tokens.extend(ToyCodec::text("Hm"));
    tokens.extend(script_tokens("", "", &[("wetter", call)]));
    server.engine.set_script(ToyScript {
        tokens,
        ..ToyScript::default()
    });
    for (text, reason, calls) in both_ways(&server, &user("x")).await {
        assert_eq!((text, reason.as_str()), (format!("wetter{call}"), "stop"));
        assert_eq!(calls, []);
    }
    // Offered, it stays a call.
    for (_, reason, calls) in both_ways(&server, &with(user("x"), json!({"tools": tools}))).await {
        assert_eq!(reason, "tool_calls");
        assert_eq!(calls, [("wetter".to_owned(), call.to_owned())]);
    }
}

/// What `Tool.from_openai` of mistral-common 1.13.1 and 2.0.0rc1 gives: no parameters, `null` and
/// `{}` are the same, everything else stays as it was sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tool_without_parameters_has_an_empty_object() {
    let server = start(ToyScript::default()).await;
    let given = r#"{"type":"object","properties":{}}"#;
    for (sent, want) in [
        ("", "{}"),
        (r#","parameters":null"#, "{}"),
        (r#","parameters":{}"#, "{}"),
        (&*format!(r#","parameters":{given}"#), given),
    ] {
        let body = format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"uhr"{sent}}}}}]}}"#
        );
        let path = "/v1/chat/completions";
        let response = server.send("POST", path, &[], body.as_bytes()).await;
        assert_eq!(response.status, 200, "{body}");
        let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
        assert!(prompt.contains(&format!("uhr{want}")), "{sent}: {prompt}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_without_arguments_has_an_empty_object() {
    let tools = json!([{"type": "function", "function": {"name": "uhr"}}]);
    let body = with(user("x"), json!({"tools": tools}));
    let named = [vec![ToyCodec::TOOL_CALLS], ToyCodec::text("uhr")].concat();
    let blank = [named.clone(), vec![ToyCodec::ARGS]].concat();
    let server = start(ToyScript::default()).await;
    let script = |tokens: Vec<u32>| ToyScript {
        tokens,
        ..ToyScript::default()
    };
    // No `[ARGS]`, `[ARGS]` with nothing behind it, two calls in a row.
    let end = [ToyCodec::EOS];
    for (tokens, count) in [
        ([&named[..], &end].concat(), 1),
        ([&blank[..], &end].concat(), 1),
        ([&named[..], &blank, &end].concat(), 2),
    ] {
        server.engine.set_script(script(tokens));
        for (_, reason, calls) in both_ways(&server, &body).await {
            assert_eq!(reason, "tool_calls");
            assert_eq!(calls, vec![("uhr".to_owned(), "{}".to_owned()); count]);
        }
    }
    // Cut off by the limit it is no whole call, and nothing is made up.
    let limit = u32::try_from(blank.len()).unwrap();
    let cut = [blank, ToyCodec::text(r#"{"a": 1}"#)].concat();
    server.engine.set_script(script(cut));
    for (_, reason, calls) in both_ways(&server, &with(body, json!({"max_tokens": limit}))).await {
        assert_eq!(reason, "length");
        assert_eq!(calls, [("uhr".to_owned(), String::new())]);
    }
}

/// Such a call cannot come back in the next turn: the prompt format refuses its name, and with it
/// the whole conversation from then on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_with_an_impossible_name_is_text() {
    let tools = json!([{"type": "function", "function": {"name": "wetter"}}]);
    let body = with(user("x"), json!({"tools": tools}));
    let ort = r#"{"ort": "Köln"}"#;
    let long = "x".repeat(65);
    let server = start(ToyScript::default()).await;
    for name in ["", "get wetter", "wetter!", long.as_str()] {
        // Alone it is no call at all; before a good one it takes no number.
        for good in [false, true] {
            let mut calls = vec![(name, ort)];
            if good {
                calls.push((" wetter\n", ort));
            }
            server.engine.set_script(ToyScript {
                tokens: script_tokens("", "Moment. ", &calls),
                ..ToyScript::default()
            });
            for (text, reason, calls) in both_ways(&server, &body).await {
                assert_eq!(text, format!("Moment. {name}{ort}"), "{name:?}");
                if good {
                    assert_eq!(reason, "tool_calls", "{name:?}");
                    assert_eq!(calls, [("wetter".to_owned(), ort.to_owned())], "{name:?}");
                } else {
                    assert_eq!((reason.as_str(), calls), ("stop", vec![]), "{name:?}");
                }
            }
        }
    }
    let response = server.post(&body).await;
    let adjusted = response.header("x-moe-adjusted").unwrap();
    assert!(adjusted.contains("passed on as text"), "{adjusted}");
}

/// The messages client libraries build from a stream carry fields of their own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answers_come_back_as_client_libraries_keep_them() {
    let server = start(say("ok")).await;
    let turn = |parsed: Value, arguments: Value, extra: Value| {
        json!({"model": MODEL, "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "refusal": null, "annotations": null,
             "audio": null, "function_call": null, "parsed": parsed, "tool_calls": [
                {"id": "abc123def", "type": "function", "index": 0, "extra": extra,
                 "function": {"name": "f", "arguments": "{}", "parsed_arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "abc123def", "content": "y"},
        ]})
    };
    let response = server
        .post(&turn(json!(null), json!(null), json!(null)))
        .await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(response.header("x-moe-ignored"), None);
    let response = server
        .post(&turn(json!({"a": 1}), json!({"b": 2}), json!(null)))
        .await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(
        response.header("x-moe-ignored"),
        Some("messages[].parsed, messages[].tool_calls[].function.parsed_arguments")
    );
    // What nobody knows is still refused by name.
    let response = server.post(&turn(json!(null), json!(null), json!(1))).await;
    assert_eq!(
        response.json()["error"]["param"],
        "messages[1].tool_calls[0].extra"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_model_can_be_asked_for() {
    let server = start(say("ok")).await;
    let one = server.get(&format!("/v1/models/{MODEL}")).await;
    assert_eq!(one.status, 200);
    assert_eq!(one.json(), server.get("/v1/models").await.json()["data"][0]);
    let none = server.get("/v1/models/some/other").await;
    assert_eq!(none.status, 404);
    assert_eq!(none.json()["error"]["code"], "model_not_found");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unknown_and_unsupported_parameters_are_named() {
    let server = start(say("ok")).await;
    let rejected = [
        (json!({"frobnicate": true}), "frobnicate"),
        (json!({"n": 2}), "n"),
        (json!({"frequency_penalty": 0.5}), "frequency_penalty"),
        (json!({"presence_penalty": -1}), "presence_penalty"),
        (json!({"repetition_penalty": 1.1}), "repetition_penalty"),
        (json!({"logit_bias": {"5": 10}}), "logit_bias"),
        (json!({"functions": []}), "functions"),
        (json!({"function_call": "auto"}), "function_call"),
        (json!({"parallel_tool_calls": false}), "parallel_tool_calls"),
        (json!({"enable_thinking": false}), "enable_thinking"),
        (json!({"modalities": ["text", "audio"]}), "modalities"),
        (json!({"audio": {"voice": "x"}}), "audio"),
        (json!({"top_logprobs": 3}), "top_logprobs"),
        (json!({"temperature": -1}), "temperature"),
        (json!({"temperature": "hot"}), "temperature"),
        (json!({"top_p": 0}), "top_p"),
        (json!({"top_k": -3}), "top_k"),
        (json!({"min_p": 2}), "min_p"),
        (json!({"seed": 1.5}), "seed"),
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"stop": [1]}), "stop[0]"),
        (json!({"stop": ""}), "stop"),
        (json!({"stream": "yes"}), "stream"),
        (
            json!({"stream": true, "stream_options": {"foo": 1}}),
            "stream_options.foo",
        ),
        (
            json!({"tools": [{"type": "retrieval", "function": {"name": "x"}}]}),
            "tools[0].type",
        ),
        (
            json!({"tools": [{"type": "function", "function": {"name": "x", "strict": true}}]}),
            "tools[0].function.strict",
        ),
        (
            json!({"tools": [{"type": "function", "function": {"name": "x"}, "extra": 1}]}),
            "tools",
        ),
    ];
    for (extra, param) in rejected {
        let response = server.post(&with(user("x"), extra.clone())).await;
        assert_eq!(response.status, 400, "{extra}");
        let error = &response.json()["error"];
        assert_eq!(error["param"], param, "{extra}");
        assert_eq!(error["type"], "invalid_request_error");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains(param.split('[').next().unwrap())
        );
        assert!(error["code"].is_string());
    }
    assert_eq!(server.engine.counters().started.load(Ordering::SeqCst), 0);

    // Message-level fields.
    for (message, param) in [
        (
            json!({"role": "user", "content": "x", "weird": 1}),
            "messages[0].weird",
        ),
        (
            json!({"role": "wizard", "content": "x"}),
            "messages[0].role",
        ),
        (json!({"role": "user", "content": 5}), "messages[0].content"),
        (json!({"content": "x"}), "messages[0].role"),
        (
            json!({"role": "user", "content": [{"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}),
            "messages[0].content[1]",
        ),
        (
            json!({"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}),
            "messages[0].content[0]",
        ),
    ] {
        let request = json!({"model": MODEL, "messages": [message]});
        let response = server.post(&request).await;
        assert_eq!(response.status, 400, "{request}");
        assert_eq!(response.json()["error"]["param"], param, "{request}");
    }
    let image = server
        .post(
            &json!({"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}),
        )
        .await
        .json();
    assert_eq!(image["error"]["code"], "unsupported_content");
    assert!(
        image["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Image input")
    );

    // Neutral values and null are fine and change nothing.
    let neutral = json!({
        "n": 1, "frequency_penalty": 0, "presence_penalty": 0.0, "repetition_penalty": 1,
        "logit_bias": {}, "parallel_tool_calls": true, "modalities": ["text"],
        "tools": null, "stop": null, "seed": null, "audio": null, "frobnicate": null,
    });
    let response = server.post(&with(user("x"), neutral)).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(response.header("x-moe-ignored"), None);

    // Harmless fields are accepted and named in a header and in the log. (`user` is used: it
    // places the cache when there is no `prompt_cache_key`.)
    let harmless = json!({"user": "u1", "metadata": {"a": "b"}, "store": false});
    let mut request = with(user("x"), harmless);
    request["messages"][0]["name"] = json!("someone");
    let response = server
        .send(
            "POST",
            "/v1/chat/completions",
            &[("X-Client-Request-Id", "ign-1")],
            request.to_string().as_bytes(),
        )
        .await;
    assert_eq!(response.status, 200);
    assert_eq!(
        response.header("x-moe-ignored"),
        Some("messages[].name, metadata, store")
    );
    let line = server.chat_log("ign-1").await;
    assert_eq!(
        line["ignored"],
        json!(["messages[].name", "metadata", "store"])
    );

    // Unknown model.
    let response = server
        .post(&json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]}))
        .await;
    assert_eq!(response.status, 404);
    assert_eq!(response.json()["error"]["code"], "model_not_found");
    // No model given: the default one.
    let response = server
        .post(&json!({"messages": [{"role": "user", "content": "x"}]}))
        .await;
    assert_eq!(response.json()["model"], MODEL);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn json_output_is_refused_without_grammar_masking() {
    let schema = json!({"type": "json_schema", "json_schema": {"name": "antwort", "strict": true,
        "schema": {"type": "object", "zeta": 1, "alpha": 2}}});
    let server = start(say("{}")).await;
    for format in [schema.clone(), json!({"type": "json_object"})] {
        let response = server
            .post(&with(user("x"), json!({"response_format": format})))
            .await;
        assert_eq!(response.status, 400);
        let error = &response.json()["error"];
        assert_eq!(error["param"], "response_format");
        assert_eq!(error["code"], "unsupported_response_format");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("grammar masking")
        );
    }
    assert_eq!(server.engine.counters().started.load(Ordering::SeqCst), 0);
    let text = json!({"response_format": {"type": "text"}});
    assert_eq!(server.post(&with(user("x"), text)).await.status, 200);
    assert_eq!(server.engine.last_request().unwrap().grammar, None);

    // Engine, codec and configuration have to agree: one alone is not enough.
    let object = json!({"response_format": {"type": "json_object"}});
    let on = Config {
        structured_output: true,
        ..test_config()
    };
    let masking = Capabilities {
        grammar: true,
        ..capabilities()
    };
    let codec = || Arc::new(MaskedToyCodec { thinks: true });
    for server in [
        start_with(say("{}"), test_config(), masking, codec()).await,
        start_with(say("{}"), on.clone(), capabilities(), codec()).await,
        start_with(say("{}"), on.clone(), masking, Arc::new(ToyCodec)).await,
    ] {
        let response = server.post(&with(user("x"), object.clone())).await;
        assert_eq!(response.status, 400);
        let models = server.get("/v1/models").await.json();
        assert_eq!(models["data"][0]["capabilities"]["grammar"], false);
    }

    // Together they give the engine the schema, in the key order of the request, and a mask.
    let server = masked_server(say("{}")).await;
    let models = server.get("/v1/models").await.json();
    assert_eq!(models["data"][0]["capabilities"]["grammar"], true);
    let raw = r#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"antwort","strict":true,"schema":{"type":"object","zeta":1,"alpha":2}}}}"#;
    let response = server
        .send("POST", "/v1/chat/completions", &[], raw.as_bytes())
        .await;
    assert_eq!(response.status, 200, "{}", response.text());
    let sent = server.engine.last_request().unwrap();
    assert_eq!(
        sent.grammar,
        Some(Grammar::JsonSchema(
            r#"{"type":"object","zeta":1,"alpha":2}"#.to_owned()
        ))
    );
    assert!(sent.mask.is_some());
    assert_eq!(server.post(&with(user("x"), object)).await.status, 200);
    assert_eq!(
        server.engine.last_request().unwrap().grammar,
        Some(Grammar::JsonObject)
    );
    let missing = json!({"response_format": {"type": "json_schema"}});
    let response = server.post(&with(user("x"), missing)).await;
    assert_eq!(response.status, 400);
    assert_eq!(
        response.json()["error"]["param"],
        "response_format.json_schema.schema"
    );
}

/// A server that holds answers to a form.
async fn masked_server(script: ToyScript) -> common::TestServer {
    let config = Config {
        structured_output: true,
        ..test_config()
    };
    let masking = Capabilities {
        grammar: true,
        ..capabilities()
    };
    let codec = Arc::new(MaskedToyCodec { thinks: true });
    start_with(script, config, masking, codec).await
}

/// Which output a request may have: whether every token of `text` is allowed in turn, and
/// whether it may end there.
fn follows(server: &common::TestServer, tokens: &[u32]) -> (bool, bool) {
    let mask = server.engine.last_request().unwrap().mask.unwrap();
    let mut output = mask.follow(512, &[ToyCodec::EOS]);
    for &token in tokens {
        if !output.allows(token) {
            assert!(output.accept(token).is_err());
            return (false, false);
        }
        output.accept(token).unwrap();
    }
    (true, output.allows(ToyCodec::EOS))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_forced_call_and_strict_arguments_become_a_mask() {
    let tools = json!([
        {"type": "function", "function": {"name": "wetter", "strict": true,
            "parameters": {"const": {"ort": "k"}}}},
        {"type": "function", "function": {"name": "wett"}},
    ]);
    let server = masked_server(say("ok")).await;
    let ask = |extra: Value| with(with(user("x"), json!({"tools": tools})), extra);
    let call = |name: &str, args: &str| {
        let mut tokens = script_tokens("", "", &[(name, args)]);
        tokens.pop();
        tokens
    };
    let think = |rest: Vec<u32>| {
        let mut all = vec![ToyCodec::THINK];
        all.extend(ToyCodec::text("Hm {"));
        all.push(ToyCodec::END_THINK);
        all.extend(rest);
        all
    };
    let (right, wrong) = (r#"{"ort":"k"}"#, r#"{"ort":"b"}"#);
    let (yes, open, no) = ((true, true), (true, false), (false, false));

    // Without strict tools `auto` has no mask at all.
    let plain = json!({"tools": [tools[1].clone()], "tool_choice": "auto"});
    assert_eq!(server.post(&with(user("x"), plain)).await.status, 200);
    assert!(server.engine.last_request().unwrap().mask.is_none());
    // Nor have strict tools nobody may call.
    let none = ask(json!({"tool_choice": "none"}));
    assert_eq!(server.post(&none).await.status, 200);
    assert!(server.engine.last_request().unwrap().mask.is_none());

    // Strict: text stays free, only the arguments of that tool are held.
    assert_eq!(server.post(&ask(json!({}))).await.status, 200);
    assert_eq!(follows(&server, &ToyCodec::text("Ja.")), yes);
    assert_eq!(follows(&server, &think(ToyCodec::text("Ja."))), yes);
    assert_eq!(follows(&server, &think(call("wetter", right))), yes);
    assert_eq!(follows(&server, &call("wetter", wrong)), no);
    assert_eq!(follows(&server, &call("wett", "irgendwas")), yes);
    assert_eq!(follows(&server, &call("wind", "{}")), no);

    // Required: a call, after reasoning if the model likes; more may follow.
    let required = ask(json!({"tool_choice": "required"}));
    assert_eq!(server.post(&required).await.status, 200);
    assert_eq!(follows(&server, &[]), open);
    assert_eq!(follows(&server, &ToyCodec::text("Ja.")), no);
    assert_eq!(follows(&server, &think(vec![])), open);
    assert_eq!(follows(&server, &think(think(vec![]))), no);
    assert_eq!(follows(&server, &think(call("wetter", right))), yes);
    assert_eq!(follows(&server, &call("wett", r#"{"a":1}"#)), yes);
    assert_eq!(follows(&server, &call("wett", r#"{"a":"#)), open);
    assert_eq!(follows(&server, &call("wett", "irgendwas")), no);
    let two = [call("wetter", right), call("wett", "{}")].concat();
    assert_eq!(follows(&server, &two), yes);

    // Named: this one, once.
    let named = json!({"type": "function", "function": {"name": "wetter"}});
    let named = ask(json!({"tool_choice": named}));
    assert_eq!(server.post(&named).await.status, 200);
    assert_eq!(follows(&server, &call("wetter", right)), yes);
    assert_eq!(follows(&server, &call("wett", "{}")), no);
    assert_eq!(
        follows(
            &server,
            &[call("wetter", right), call("wetter", right)].concat()
        ),
        no
    );
    // The model still reads of all tools.
    let prompt = ToyCodec::render(&server.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("wett{}"), "{prompt}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_form_that_cannot_be_kept_is_refused_by_name() {
    let server = masked_server(say("{}")).await;
    let tool = |parameters: Value| {
        json!([{"type": "function",
            "function": {"name": "x", "strict": true, "parameters": parameters}}])
    };
    let named = json!({"type": "function", "function": {"name": "y"}});
    let begun = json!([{"role": "user", "content": "x"}, {"role": "assistant", "content": "{"}]);
    for (extra, param) in [
        (json!({"tool_choice": "required"}), "tool_choice"),
        (
            json!({"tool_choice": named, "tools": tool(json!({}))}),
            "tool_choice",
        ),
        (json!({"tool_choice": {"type": "function"}}), "tool_choice"),
        (json!({"tool_choice": "any"}), "tool_choice"),
        (
            json!({"tools": tool(json!({"refuse": 1}))}),
            "tools[0].function.parameters",
        ),
        (
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "a", "schema": {"refuse": 1}}}}),
            "response_format.json_schema.schema",
        ),
        (
            json!({"messages": begun, "continue_final_message": true,
                "response_format": {"type": "json_object"}}),
            "continue_final_message",
        ),
    ] {
        let response = server.post(&with(user("x"), extra.clone())).await;
        assert_eq!(response.status, 400, "{extra}");
        assert_eq!(response.json()["error"]["param"], param, "{extra}");
    }
    assert_eq!(server.engine.counters().started.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sampling_values_reach_the_engine() {
    let mut config = test_config();
    config.defaults.top_k = Some(20);
    config.defaults.top_p = Some(0.95);
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
    server.post(&user("x")).await;
    let sampling = server.engine.last_request().unwrap().sampling;
    assert_eq!(sampling.temperature, 1.0);
    assert_eq!(sampling.top_p, 0.95);
    assert_eq!(sampling.top_k, 20);
    assert_eq!(sampling.min_p, 0.0);
    assert_eq!(sampling.seed, None);
    assert_eq!(server.engine.last_request().unwrap().conversation, None);

    let request = with(
        user("x"),
        json!({"temperature": 0, "top_p": 0.5, "top_k": 0, "min_p": 0.05, "seed": 7,
            "stop": ["ENDE", "\n\n"], "prompt_cache_key": "sitzung-1"}),
    );
    assert_eq!(server.post(&request).await.status, 200);
    let sent = server.engine.last_request().unwrap();
    assert_eq!(sent.sampling.temperature, 0.0);
    assert_eq!(sent.sampling.top_p, 0.5);
    assert_eq!(sent.sampling.top_k, 0);
    assert_eq!(sent.sampling.min_p, 0.05);
    assert_eq!(sent.sampling.seed, Some(7));
    assert_eq!(
        sent.sampling.stop,
        vec!["ENDE".to_owned(), "\n\n".to_owned()]
    );
    let first = sent.conversation.unwrap();
    server.post(&request).await;
    assert_eq!(
        server.engine.last_request().unwrap().conversation,
        Some(first)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_strings_cut_the_answer_and_cancel_the_engine() {
    let server = start(ToyScript {
        delay: Duration::from_millis(2),
        ..say("Eins, zwei, drei, vier, fünf, sechs, sieben, acht, neun, zehn")
    })
    .await;
    let request = with(user("x"), json!({"stop": ["vier", "zwölf"]}));
    let body = server.post(&request).await.json();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Eins, zwei, drei, "
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    server.wait_cancelled(1).await;

    let events = server
        .post(&with(
            request,
            json!({"stream": true, "stream_options": {"include_usage": true}}),
        ))
        .await
        .events();
    assert_eq!(joined(&events).1, "Eins, zwei, drei, ");
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(
        events[events.len() - 3]["choices"][0]["finish_reason"],
        "stop"
    );
    server.wait_cancelled(2).await;

    // A partial match is not lost: "zw" is held back, then released.
    let request = with(user("x"), json!({"stop": "zwölf", "stream": true}));
    let events = server.post(&request).await.events();
    assert!(joined(&events).1.ends_with("neun, zehn"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn closing_the_connection_cancels_the_generation() {
    let slow = ToyScript {
        delay: Duration::from_millis(20),
        tokens: ToyCodec::text(&"x".repeat(3000)),
        ..ToyScript::default()
    };
    let server = start(slow.clone()).await;
    let counters = server.engine.counters();

    // Stream: read the beginning, then hang up.
    let body = with(user("x"), json!({"stream": true})).to_string();
    let mut stream = server
        .open(
            "POST",
            "/v1/chat/completions",
            &[("X-Client-Request-Id", "weg-1")],
            body.as_bytes(),
        )
        .await;
    let mut seen = Vec::new();
    let mut buffer = [0u8; 1024];
    while !String::from_utf8_lossy(&seen).contains("\"content\":\"x\"") {
        let read = stream.read(&mut buffer).await.unwrap();
        assert!(read > 0, "stream ended early");
        seen.extend_from_slice(&buffer[..read]);
    }
    let hung_up = Instant::now();
    drop(stream);
    server.wait_cancelled(1).await;
    // The whole answer takes a minute.
    assert!(hung_up.elapsed() < Duration::from_secs(20));
    assert!(counters.tokens_sent.load(Ordering::SeqCst) < 2000);
    let line = server.chat_log("weg-1").await;
    assert_eq!(line["end"], "cancelled");

    // No stream: hang up while the answer is being collected.
    let stream = server
        .open(
            "POST",
            "/v1/chat/completions",
            &[],
            user("x").to_string().as_bytes(),
        )
        .await;
    while counters.started.load(Ordering::SeqCst) < 2 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(stream);
    server.wait_cancelled(2).await;

    // Hang up while the engine still reads the prompt.
    server.engine.set_script(ToyScript {
        prompt_delay: Duration::from_secs(600),
        ..slow
    });
    let stream = server
        .open("POST", "/v1/chat/completions", &[], body.as_bytes())
        .await;
    while counters.started.load(Ordering::SeqCst) < 3 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(stream);
    server.wait_cancelled(3).await;
    assert_eq!(counters.finished.load(Ordering::SeqCst), 0);

    // The slots are free again.
    let health = server.get("/health").await.json();
    assert_eq!(health["requests"]["active"], 0);
    let stats = server.get("/v1/moe/stats").await.json();
    assert_eq!(stats["chat_cancelled_total"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limits_answer_with_413_429_and_503() {
    let config = Config {
        max_body_bytes: 2000,
        max_concurrent: 1,
        max_queue: 1,
        queue_timeout: Duration::from_millis(1500),
        ..test_config()
    };
    let slow = ToyScript {
        delay: Duration::from_millis(100),
        ..say(&"y".repeat(40))
    };
    let server = Arc::new(start_with(slow, config, capabilities(), Arc::new(ToyCodec)).await);

    let big = user(&"a".repeat(5000));
    let response = server.post(&big).await;
    assert_eq!(response.status, 413);
    assert_eq!(response.json()["error"]["code"], "request_too_large");

    // One runs (4 s), one waits, the third finds the queue full.
    let first = {
        let server = Arc::clone(&server);
        tokio::spawn(async move { server.post(&user("1")).await })
    };
    while server.engine.counters().started.load(Ordering::SeqCst) < 1 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let second = {
        let server = Arc::clone(&server);
        tokio::spawn(async move { server.post(&user("2")).await })
    };
    loop {
        let health = server.get("/health").await.json();
        assert_eq!(health["requests"]["active"], 1);
        if health["requests"]["queued"] == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let third = server.post(&user("3")).await;
    assert_eq!(third.status, 429);
    assert_eq!(third.json()["error"]["code"], "queue_full");
    assert_eq!(third.json()["error"]["type"], "rate_limit_error");
    assert!(third.header("retry-after").is_some());

    // The waiting one gives up after the queue time with 503.
    let second = second.await.unwrap();
    assert_eq!(second.status, 503);
    assert_eq!(second.json()["error"]["code"], "engine_busy");
    assert_eq!(first.await.unwrap().status, 200);
    let stats = server.get("/v1/moe/stats").await.json();
    assert_eq!(stats["busy_total"], 2);
    assert_eq!(stats["chat_completed_total"], 1);
}

/// With a long queue time a client often gives up first. Its place in the queue must not stay taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn who_hangs_up_in_the_queue_leaves_it() {
    let config = Config {
        max_concurrent: 1,
        max_queue: 1,
        queue_timeout: Duration::from_secs(3600),
        ..test_config()
    };
    let slow = ToyScript {
        prompt_delay: Duration::from_secs(600),
        ..say("ok")
    };
    let server = start_with(slow, config, capabilities(), Arc::new(ToyCodec)).await;
    let open = || async {
        let body = with(user("x"), json!({"stream": true})).to_string();
        let path = "/v1/chat/completions";
        server.open("POST", path, &[], body.as_bytes()).await
    };
    let queued = |want: u64| {
        let server = &server;
        async move {
            let begun = Instant::now();
            while server.get("/health").await.json()["requests"]["queued"] != want {
                assert!(begun.elapsed() < Duration::from_secs(20), "never {want}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    };
    let _first = open().await;
    while server.engine.counters().started.load(Ordering::SeqCst) < 1 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for _ in 0..2 {
        let waiting = open().await;
        queued(1).await;
        drop(waiting);
        queued(0).await;
    }
    assert_eq!(server.engine.counters().started.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_requests_all_complete() {
    let config = Config {
        max_concurrent: 3,
        max_queue: 64,
        ..test_config()
    };
    let script = ToyScript {
        delay: Duration::from_millis(3),
        ..say("parallele Antwort")
    };
    let server = Arc::new(start_with(script, config, capabilities(), Arc::new(ToyCodec)).await);
    let mut tasks = Vec::new();
    for index in 0..24 {
        let server = Arc::clone(&server);
        tasks.push(tokio::spawn(async move {
            let stream = index % 2 == 0;
            let response = server
                .post(&with(
                    user(&format!("Frage {index}")),
                    json!({"stream": stream}),
                ))
                .await;
            assert_eq!(response.status, 200);
            if stream {
                let events = response.events();
                assert_eq!(events.last().unwrap(), "[DONE]");
                joined(&events).1
            } else {
                response.json()["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            }
        }));
    }
    let watcher = {
        let server = Arc::clone(&server);
        tokio::spawn(async move {
            let mut most = 0;
            for _ in 0..20 {
                let health = server.get("/health").await.json();
                most = most.max(health["requests"]["active"].as_u64().unwrap());
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            most
        })
    };
    for task in tasks {
        assert_eq!(task.await.unwrap(), "parallele Antwort");
    }
    let most = watcher.await.unwrap();
    assert!((1..=3).contains(&most), "active was {most}");
    let stats = server.get("/v1/moe/stats").await.json();
    assert_eq!(stats["chat_completed_total"], 24);
    assert_eq!(stats["active"], 0);
    assert_eq!(stats["queued"], 0);
    assert_eq!(
        stats["completion_tokens_total"],
        24 * "parallele Antwort".len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_health_stats_and_unknown_routes() {
    let server = start(say("ok")).await;
    let models = server.get("/v1/models").await;
    assert_eq!(models.status, 200);
    let models = models.json();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], MODEL);
    assert_eq!(models["data"][0]["object"], "model");
    assert_eq!(models["data"][0]["context_length"], 4096);
    assert_eq!(models["data"][0]["capabilities"]["grammar"], false);

    let health = server.get("/health").await;
    assert_eq!(health.status, 200);
    let health = health.json();
    assert_eq!(health["status"], "ok");
    assert_eq!(
        health["ready_up_to_tokens"],
        health["models"][0]["context_length"]
    );
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(health["model"], MODEL);
    assert_eq!(health["requests"]["active"], 0);
    assert_eq!(health["requests"]["queued"], 0);
    assert_eq!(health["requests"]["max_concurrent"], 4);
    assert_eq!(health["defaults"]["temperature"], 1.0);
    assert_eq!(health["defaults"]["reasoning_effort"], "high");
    assert_eq!(health["reasoning_efforts"], json!(["low", "high", "max"]));
    assert_eq!(health["auth"], false);
    assert!(
        health["parameters"]["supported"]
            .as_array()
            .unwrap()
            .contains(&json!("min_p"))
    );

    let stats = server.get("/v1/moe/stats").await.json();
    assert!(stats["requests_total"].as_u64().unwrap() >= 2);

    let missing = server.get("/v1/completions").await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.json()["error"]["code"], "unknown_route");
    let wrong = server.get("/v1/chat/completions").await;
    assert_eq!(wrong.status, 405);
    assert_eq!(wrong.json()["error"]["code"], "method_not_allowed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bearer_key_is_checked_and_never_logged() {
    // Put together at run time so that secret scanners do not take the
    // test value for a real key.
    let key = ["made", "up", "bearer", "value"].join("-");
    let key = key.as_str();
    let config = Config {
        api_key: Some(Secret(key.to_owned())),
        unknown_env: vec!["MOE_TYPO".to_owned()],
        ..test_config()
    };
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
    let body = user("x").to_string();
    let attempt = |authorization: Option<String>| {
        let server = &server;
        let body = body.clone();
        async move {
            let value = authorization.unwrap_or_default();
            let headers: Vec<(&str, &str)> = if value.is_empty() {
                Vec::new()
            } else {
                vec![("Authorization", value.as_str())]
            };
            server
                .send("POST", "/v1/chat/completions", &headers, body.as_bytes())
                .await
        }
    };
    for wrong in [
        None,
        Some("Bearer falsch".to_owned()),
        Some(format!("Bearer {key}x")),
        Some(format!("Bearer {}", &key[..key.len() - 1])),
        Some(format!("Basic {key}")),
        Some(key.to_owned()),
    ] {
        let response = attempt(wrong.clone()).await;
        assert_eq!(response.status, 401, "{wrong:?}");
        assert_eq!(response.json()["error"]["type"], "authentication_error");
    }
    assert_eq!(attempt(Some(format!("Bearer {key}"))).await.status, 200);
    assert_eq!(server.get("/v1/models").await.status, 401);
    assert_eq!(server.get("/health").await.status, 200);
    assert_eq!(server.get("/health").await.json()["auth"], true);

    let lines = server.log_lines();
    assert!(lines.iter().any(|line| line["event"] == "start"
        && line["auth"] == true
        && line["model"] == MODEL
        && line["max_concurrent"] == 4));
    assert!(
        lines
            .iter()
            .any(|line| line["event"] == "unknown_env" && line["name"] == "MOE_TYPO")
    );
    for line in server.logs.lock().unwrap().iter() {
        assert!(!line.contains(key) && !line.contains("falsch"), "{line}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_log_line_per_request_without_content() {
    // A marker that must not show up in any log line.
    let secret = ["PROMPT", "TEXT", "MARKER"].join("-");
    let secret = secret.as_str();
    let server = start(ToyScript {
        cached_tokens: 5,
        tokens: script_tokens(
            &format!("Denken {secret}"),
            &format!("Antwort {secret}"),
            &[("werkzeug", &format!(r#"{{"a": "{secret}"}}"#))],
        ),
        ..ToyScript::default()
    })
    .await;
    let request = json!({"model": MODEL, "user": secret, "stop": [secret.repeat(2)],
        "prompt_cache_key": secret,
        "messages": [
            {"role": "system", "content": secret},
            {"role": "user", "content": secret, "name": secret},
        ],
        "tools": [{"type": "function", "function": {"name": "werkzeug", "description": secret}}],
    });
    for (id, stream) in [("log-1", false), ("log-2", true)] {
        let response = server
            .send(
                "POST",
                "/v1/chat/completions",
                &[("X-Client-Request-Id", id)],
                with(request.clone(), json!({"stream": stream}))
                    .to_string()
                    .as_bytes(),
            )
            .await;
        assert_eq!(response.status, 200, "{}", response.text());
        assert_eq!(response.header("x-request-id"), Some(id));
        let line = server.chat_log(id).await;
        assert_eq!(line["status"], 200);
        assert_eq!(line["stream"], stream);
        assert_eq!(line["model"], MODEL);
        assert_eq!(line["end"], "tool_calls");
        assert_eq!(line["cached_tokens"], 5);
        assert!(line["prompt_tokens"].as_u64().unwrap() > 20);
        assert!(line["completion_tokens"].as_u64().unwrap() > 20);
        assert!(line["reasoning_tokens"].as_u64().unwrap() > 5);
        assert_eq!(line["reasoning_effort"], "high");
        for field in [
            "ts",
            "queue_ms",
            "total_ms",
            "ttft_ms",
            "gen_ms",
            "prompt_ms",
        ] {
            assert!(line[field].is_number(), "{field} in {line}");
        }
    }
    // Rejected requests are logged with the reason, not with the content.
    let bad = with(request.clone(), json!({secret: 1}));
    let response = server
        .send(
            "POST",
            "/v1/chat/completions",
            &[("X-Client-Request-Id", "log-3")],
            bad.to_string().as_bytes(),
        )
        .await;
    assert_eq!(response.status, 400);
    let line = server.chat_log("log-3").await;
    assert_eq!(line["end"], "rejected");
    assert_eq!(line["code"], "unsupported_parameter");
    // A request id that is not plain is replaced.
    let response = server
        .send(
            "POST",
            "/v1/chat/completions",
            &[("X-Client-Request-Id", "a b\"c")],
            request.to_string().as_bytes(),
        )
        .await;
    assert!(response.header("x-request-id").unwrap().starts_with("moe-"));
    server.get("/health").await;
    // A line may come a moment after its answer.
    let begun = Instant::now();
    let count = |event: &str| {
        let lines = server.log_lines();
        lines.iter().filter(|line| line["event"] == event).count()
    };
    while count("chat") < 4 || count("request") < 1 {
        assert!(begun.elapsed() < Duration::from_secs(20), "lines missing");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let lines = server.log_lines();
    let chats = lines.iter().filter(|line| line["event"] == "chat").count();
    assert_eq!(chats, 4, "one line per chat request");
    assert_eq!(
        lines
            .iter()
            .filter(|line| line["event"] == "request")
            .count(),
        1,
        "one line for the health request"
    );
    for line in server.logs.lock().unwrap().iter() {
        if line.contains("\"log-3\"") {
            // The unknown field name is the one thing that is reported.
            assert_eq!(line.matches(secret).count(), 1, "{line}");
        } else {
            assert!(!line.contains(secret), "{line}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_failures_become_errors() {
    let server = start(ToyScript {
        fail: Some("device lost".to_owned()),
        ..say("halb")
    })
    .await;
    let response = server.post(&user("x")).await;
    assert_eq!(response.status, 500);
    assert_eq!(response.json()["error"]["code"], "engine_error");
    assert!(
        response.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("device lost")
    );
    let events = server
        .post(&with(user("x"), json!({"stream": true})))
        .await
        .events();
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(events[events.len() - 2]["error"]["code"], "engine_error");

    server.engine.set_script(ToyScript {
        drop_without_end: true,
        ..say("halb")
    });
    let response = server.post(&user("x")).await;
    assert_eq!(response.status, 500);

    // A token outside of the vocabulary must not take the server down.
    server.engine.set_script(ToyScript {
        tokens: vec![ToyCodec::BYTE_BASE + 65, 999_999],
        ..ToyScript::default()
    });
    assert_eq!(server.post(&user("x")).await.status, 500);

    // Silence of the engine is cut off by the idle limit.
    let config = Config {
        idle_timeout: Some(Duration::from_millis(100)),
        ..test_config()
    };
    let silent = ToyScript {
        prompt_delay: Duration::from_secs(600),
        ..say("nie")
    };
    let server = start_with(silent, config, capabilities(), Arc::new(ToyCodec)).await;
    let response = server.post(&user("x")).await;
    assert_eq!(response.status, 504);
    assert_eq!(response.json()["error"]["code"], "engine_timeout");
    server.wait_cancelled(1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn logprobs_and_progress() {
    let server = start(say("ab")).await;
    let request = with(user("x"), json!({"logprobs": true, "top_logprobs": 2}));
    let body = server.post(&request).await.json();
    let entries = body["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["token"], "a");
    assert_eq!(entries[0]["bytes"], json!([97]));
    assert_eq!(entries[0]["logprob"], -0.25);
    assert_eq!(entries[0]["top_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(entries[0]["top_logprobs"][1]["token"], "b");
    assert_eq!(server.engine.last_request().unwrap().logprobs, Some(2));

    let events = server
        .post(&with(request.clone(), json!({"stream": true})))
        .await
        .events();
    let streamed: Vec<&Value> = events
        .iter()
        .filter_map(|event| event["choices"][0]["logprobs"]["content"].as_array())
        .flatten()
        .collect();
    assert_eq!(streamed.len(), 2);

    let response = server
        .post(&with(
            user("x"),
            json!({"logprobs": true, "top_logprobs": 6}),
        ))
        .await;
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["param"], "top_logprobs");
    let none = Capabilities::default();
    let plain = start_with(say("ab"), test_config(), none, Arc::new(ToyCodec)).await;
    let response = plain.post(&request).await;
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["param"], "logprobs");

    // Progress while the prompt is read: only on request, as SSE comments.
    let quiet = server.post(&with(user("x"), json!({"stream": true}))).await;
    assert!(!quiet.text().contains("prompt_progress"));
    let loud = server
        .post(&with(
            user("x"),
            json!({"stream": true, "return_progress": true}),
        ))
        .await;
    assert!(loud.text().contains(": prompt_progress processed="));
    assert_eq!(joined(&loud.events()).1, "ab");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn utf8_is_never_split_in_a_stream() {
    let text = "Größe: 😀 日本語 ✓";
    let server = start(say(text)).await;
    let response = server.post(&with(user("x"), json!({"stream": true}))).await;
    // Every chunk parsed as JSON, so no chunk held half a character.
    let events = response.events();
    assert_eq!(joined(&events).1, text);
    assert!(!response.text().contains('\u{fffd}'));
}

/// A small deterministic generator for the fuzz-like test.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broken_input_never_takes_the_server_down() {
    let config = Config {
        max_body_bytes: 300_000,
        ..test_config()
    };
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
    let valid = json!({
        "model": MODEL, "stream": false, "max_tokens": 5, "temperature": 0.7, "top_p": 0.9,
        "top_k": 20, "min_p": 0.1, "seed": 3, "stop": ["x"], "reasoning_effort": "low",
        "logprobs": true, "top_logprobs": 1, "tool_choice": "auto",
        "response_format": {"type": "text"},
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "u"}]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "abc123def", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "abc123def", "content": "r"},
        ],
    });
    assert_eq!(server.post(&valid).await.status, 200);

    let mut bodies: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"{".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\"text\"".to_vec(),
        b"{\"messages\": [}".to_vec(),
        b"{\"messages\": []}".to_vec(),
        b"{\"messages\": {}}".to_vec(),
        b"{\"messages\": [null]}".to_vec(),
        b"{\"messages\": [[]]}".to_vec(),
        b"{\"messages\": [{\"role\": \"assistant\", \"content\": \"only\"}]}".to_vec(),
        b"{\"messages\": [{\"role\": \"tool\", \"content\": \"orphan\"}]}".to_vec(),
        b"{\"messages\": [{\"role\": \"user\", \"content\": \"\\ud800\"}]}".to_vec(),
        vec![0xff, 0xfe, 0x00, 0x01],
        "{\"model\": \"toy-model\", \"messages\": [{\"role\": \"user\", \"content\": \"a\"}], \"max_tokens\": 99999999999999999999999}".into(),
        "{\"model\": \"toy-model\", \"messages\": [{\"role\": \"user\", \"content\": \"a\"}], \"temperature\": 1e999}".into(),
        "{\"model\": \"toy-model\", \"messages\": [{\"role\": \"user\", \"content\": \"a\"}], \"seed\": -1}".into(),
        format!("{}1{}", "[".repeat(5000), "]".repeat(5000)).into_bytes(),
        format!("{{\"messages\": {}1{}}}", "[".repeat(5000), "]".repeat(5000)).into_bytes(),
        format!("{{\"{}\": 1}}", "k".repeat(100_000)).into_bytes(),
        user(&"€".repeat(60_000)).to_string().into_bytes(),
        with(user("x"), json!({"stop": vec!["s"; 5000]})).to_string().into_bytes(),
        with(user("x"), json!({"model": "m".repeat(100_000)})).to_string().into_bytes(),
    ];
    // Every field with every wrong type.
    let wrong = [
        json!(null),
        json!(true),
        json!(-1),
        json!(1.5),
        json!("x"),
        json!([]),
        json!([[1]]),
        json!({}),
        json!({"type": 5}),
        json!([{"type": "function"}]),
        json!(1e300),
    ];
    for key in valid.as_object().unwrap().keys() {
        for value in &wrong {
            let mut body = valid.clone();
            body[key] = value.clone();
            bodies.push(body.to_string().into_bytes());
        }
    }
    // Random damage to a valid body: bytes changed, removed, doubled, cut.
    let text = valid.to_string().into_bytes();
    let mut random = Random(0x2026_1220);
    for _ in 0..400 {
        let mut body = text.clone();
        for _ in 0..1 + random.below(4) {
            let at = random.below(body.len());
            match random.below(5) {
                0 => body[at] = (random.next() & 0xff) as u8,
                1 => {
                    body.remove(at);
                }
                2 => body.insert(at, b"\"{}[]:,0-9 \\"[random.below(12)]),
                3 => body.truncate(at.max(1)),
                _ => {
                    let end = (at + random.below(40)).min(body.len());
                    let piece = body[at..end].to_vec();
                    body.splice(at..at, piece);
                }
            }
        }
        bodies.push(body);
    }

    let mut statuses = std::collections::BTreeMap::new();
    for body in &bodies {
        let response = server.send("POST", "/v1/chat/completions", &[], body).await;
        *statuses.entry(response.status).or_insert(0u32) += 1;
        assert!(
            [200, 400, 404, 413].contains(&response.status),
            "status {} for {:?}",
            response.status,
            String::from_utf8_lossy(&body[..body.len().min(300)])
        );
        if response.status != 200 {
            let error = &response.json()["error"];
            assert!(error["message"].is_string() && error["type"].is_string());
        }
    }
    eprintln!(
        "fuzz-like test: {} bodies, statuses {statuses:?}",
        bodies.len()
    );
    assert!(statuses[&400] > 100);

    // Odd requests on the wire.
    for raw in [
        &b"GARBAGE\r\n\r\n"[..],
        b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 999999999999\r\nConnection: close\r\n\r\n{}",
        b"GET /health HTTP/1.1\r\nHost: t\r\nX-Client-Request-Id: \xff\xfe\r\nConnection: close\r\n\r\n",
    ] {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(server.addr).await.unwrap();
        let _ = stream.write_all(raw).await;
        let mut answer = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut answer)).await;
    }

    // Still alive and nothing is stuck.
    assert_eq!(server.post(&valid).await.status, 200);
    let health = server.get("/health").await.json();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["requests"]["active"], 0);
    assert_eq!(health["requests"]["queued"], 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vendor_sampling_is_the_default_and_shown_in_health() {
    let mut config = test_config();
    config.defaults.top_k = Some(40);
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;

    // Without a recommendation: neutral values, named as such.
    let health = server.get("/health").await.json();
    assert_eq!(health["defaults"]["temperature"], 1.0);
    assert_eq!(health["defaults"]["min_p"], 0.0);
    assert_eq!(health["defaults"]["top_k"], 40);
    assert_eq!(
        health["defaults"]["sampling_source"]["temperature"],
        "neutral"
    );
    assert_eq!(health["defaults"]["sampling_source"]["top_k"], "config");

    // The recommendation of the model vendor, as the engine reports it.
    server
        .engine
        .set_recommended_sampling(Some(RecommendedSampling {
            temperature: Some(0.7),
            top_p: Some(1.0),
            top_k: Some(64),
            min_p: Some(0.005),
        }));
    let health = server.get("/health").await.json();
    let defaults = &health["defaults"];
    assert!((defaults["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-6);
    assert_eq!(defaults["top_p"], 1.0);
    // Shown as the decimal the vendor wrote, not as the nearest double of the f32.
    assert_eq!(defaults["min_p"], json!(0.005));
    assert!(
        defaults["sampling_origin"]
            .as_str()
            .unwrap()
            .contains("ToyEngine::set_recommended_sampling")
    );
    assert_eq!(defaults["sampling_source"]["temperature"], "model");
    assert_eq!(defaults["sampling_source"]["top_p"], "model");
    assert_eq!(defaults["sampling_source"]["min_p"], "model");
    // The configuration of the operator wins over the recommendation.
    assert_eq!(defaults["top_k"], 40);
    assert_eq!(defaults["sampling_source"]["top_k"], "config");

    server.post(&user("x")).await;
    let sampling = server.engine.last_request().unwrap().sampling;
    assert_eq!(sampling.temperature, 0.7);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.top_k, 40);
    assert_eq!(sampling.min_p, 0.005);

    // A value in the request wins over both.
    let request = with(
        user("x"),
        json!({"temperature": 0.2, "top_k": 5, "min_p": 0}),
    );
    server.post(&request).await;
    let sampling = server.engine.last_request().unwrap().sampling;
    assert_eq!(sampling.temperature, 0.2);
    assert_eq!(sampling.top_k, 5);
    assert_eq!(sampling.min_p, 0.0);
    assert_eq!(sampling.top_p, 1.0);

    // A configured default effort the model does not have is mapped like one in a
    // request, named in every answer, and /health shows the effort really used.
    let mut config = test_config();
    config.defaults.reasoning_effort = Some("medium".to_owned());
    let mapped = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
    let response = mapped.post(&user("x")).await;
    assert_eq!(response.status, 200);
    let note = response.header("x-moe-adjusted").unwrap_or_default();
    assert!(
        note.contains("MOE_DEFAULT_REASONING_EFFORT 'medium' changed to reasoning_effort 'high'"),
        "{note}"
    );
    let prompt = ToyCodec::render(&mapped.engine.last_request().unwrap().prompt);
    assert!(prompt.contains("<15>high<16>"), "{prompt}");
    assert_eq!(
        mapped.get("/health").await.json()["defaults"]["reasoning_effort"],
        "high"
    );
    // A request that names a supported effort is not touched by the default.
    let response = mapped
        .post(&with(user("x"), json!({"reasoning_effort": "low"})))
        .await;
    assert!(response.header("x-moe-adjusted").is_none());

    // A recommendation outside the valid range is not used.
    server
        .engine
        .set_recommended_sampling(Some(RecommendedSampling {
            temperature: Some(f32::NAN),
            top_p: Some(0.0),
            min_p: Some(2.0),
            ..RecommendedSampling::default()
        }));
    server.post(&user("x")).await;
    let sampling = server.engine.last_request().unwrap().sampling;
    assert_eq!(sampling.temperature, 1.0);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.min_p, 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn token_ids_are_sent_only_on_request() {
    // "Gr\u{fc}n" has a two-byte letter: the toy tokenizer splits it into
    // two tokens of which the first yields no text of its own.
    let script = ToyScript {
        tokens: script_tokens("Denk", "Gr\u{fc}n ok", &[]),
        ..ToyScript::default()
    };
    let expected: Vec<u64> = script.tokens.iter().map(|&id| u64::from(id)).collect();
    let server = start(script).await;

    // Not asked for: no such field anywhere.
    let plain = server.post(&with(user("x"), json!({"stream": true}))).await;
    assert!(!plain.text().contains("token_ids"));
    let plain = server.post(&user("x")).await;
    assert!(!plain.text().contains("token_ids"));

    // Stream: the ids of all chunks, in order, are the generated tokens.
    let request = with(
        user("x"),
        json!({"stream": true, "return_token_ids": true,
            "stream_options": {"include_usage": true}}),
    );
    let response = server.post(&request).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let events = response.events();
    let mut ids = Vec::new();
    for event in &events {
        let Some(choice) = event["choices"].get(0) else {
            continue;
        };
        let chunk = choice["token_ids"]
            .as_array()
            .expect("token_ids in every chunk");
        ids.extend(chunk.iter().map(|id| id.as_u64().unwrap()));
    }
    // The toy engine may leave out nothing: every scripted token arrives.
    assert_eq!(ids, expected);
    assert_eq!(
        joined(&events),
        ("Denk".to_owned(), "Gr\u{fc}n ok".to_owned())
    );
    let usage = &events[events.len() - 2]["usage"];
    assert_eq!(usage["completion_tokens"], expected.len());

    // Without a stream: one list in the choice.
    let response = server
        .post(&with(user("x"), json!({"return_token_ids": true})))
        .await;
    assert_eq!(response.status, 200);
    let body = response.json();
    let ids: Vec<u64> = body["choices"][0]["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap())
        .collect();
    assert_eq!(ids, expected);

    // The field takes a boolean only.
    let response = server
        .post(&with(user("x"), json!({"return_token_ids": "yes"})))
        .await;
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["param"], "return_token_ids");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_bind_outside_loopback_needs_a_key_or_the_explicit_switch() {
    let engine = || {
        Arc::new(ToyEngine::new(
            ModelInfo {
                id: MODEL.to_owned(),
                context_length: 4096,
                capabilities: capabilities(),
            },
            say("ok"),
        ))
    };
    let anywhere = std::net::IpAddr::from([0, 0, 0, 0]);
    let logs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let server = |config: Config| {
        let sink = Arc::clone(&logs);
        Server::with_log(
            engine(),
            Arc::new(ToyCodec),
            config,
            Arc::new(move |line: &str| sink.lock().unwrap().push(line.to_owned())),
        )
    };

    // No key, no switch: refused, and the message names both ways out.
    let refused = Config {
        host: anywhere,
        port: 0,
        ..Config::default()
    };
    let error = server(refused.clone())
        .bind()
        .await
        .expect_err("must refuse");
    assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
    let message = error.to_string();
    assert!(message.contains("MOE_API_KEY"), "{message}");
    assert!(message.contains("MOE_ALLOW_UNAUTHENTICATED=1"), "{message}");
    // A listener bound elsewhere is refused by `serve` as well.
    let listener = tokio::net::TcpListener::bind((anywhere, 0)).await.unwrap();
    let error = server(refused)
        .serve(listener, async {})
        .await
        .expect_err("must refuse");
    assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);

    // With a key it binds.
    let with_key = Config {
        host: anywhere,
        port: 0,
        api_key: Some(Secret(["k", "1"].concat())),
        ..Config::default()
    };
    assert!(server(with_key).bind().await.is_ok());

    // With the explicit switch it binds and says so loudly at start-up.
    let allowed = Config {
        host: anywhere,
        port: 0,
        allow_unauthenticated: true,
        ..Config::default()
    };
    let warnings = |logs: &std::sync::Mutex<Vec<String>>| -> Vec<Value> {
        logs.lock()
            .unwrap()
            .iter()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|line| line["event"] == "unauthenticated_bind")
            .collect()
    };
    logs.lock().unwrap().clear();
    let open = server(allowed.clone());
    let listener = open.bind().await.expect("allowed");
    // `bind` alone already says it: a program that embeds the routes never calls `serve`.
    let after_bind = warnings(&logs);
    assert_eq!(after_bind.len(), 1);
    assert_eq!(after_bind[0]["level"], "warn");
    assert!(
        after_bind[0]["message"]
            .as_str()
            .unwrap()
            .contains("MOE_ALLOW_UNAUTHENTICATED")
    );
    open.serve(listener, async {}).await.expect("serve");
    assert_eq!(warnings(&logs).len(), 1, "the warning is written once");
    // `serve` with a listener bound elsewhere says it too.
    logs.lock().unwrap().clear();
    let listener = tokio::net::TcpListener::bind((anywhere, 0)).await.unwrap();
    server(allowed)
        .serve(listener, async {})
        .await
        .expect("serve");
    assert_eq!(warnings(&logs).len(), 1);
    // With a key there is nothing to warn about.
    logs.lock().unwrap().clear();
    let keyed = server(Config {
        host: anywhere,
        port: 0,
        api_key: Some(Secret(["k", "2"].concat())),
        allow_unauthenticated: true,
        ..Config::default()
    });
    let listener = keyed.bind().await.expect("bind");
    keyed.serve(listener, async {}).await.expect("serve");
    assert!(warnings(&logs).is_empty());

    // Loopback stays open without a key, as before.
    let local = Config {
        port: 0,
        ..Config::default()
    };
    assert!(server(local).bind().await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_counters_and_description_are_shown() {
    let server = start(say("ok")).await;
    let stats = server.get("/v1/moe/stats").await.json();
    assert_eq!(stats["engine"], Value::Null);
    server
        .engine
        .set_stats(Some(json!({"passes": 3, "draft_sources": []})));
    let stats = server.get("/v1/moe/stats").await.json();
    assert_eq!(stats["engine"]["passes"], 3);
    let health = server.get("/health").await.json();
    assert_eq!(health["engine"]["name"], "toy");
    assert_eq!(health["limits"]["read_timeout_s"], 30.0);
    assert_eq!(health["limits"]["shutdown_grace_s"], 30.0);
    let start = server
        .log_lines()
        .into_iter()
        .find(|line| line["event"] == "start")
        .unwrap();
    assert_eq!(start["engine"]["name"], "toy");
    assert!(start["defaults"].is_object());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prediction_and_cache_keys_reach_the_engine() {
    let server = start(say("ok")).await;
    // A predicted output as text and as a list of text parts.
    for prediction in [
        json!({"type": "content", "content": "Hallo Welt"}),
        json!({"type": "content", "content": [{"type": "text", "text": "Hallo "},
            {"type": "text", "text": "Welt"}]}),
    ] {
        let response = server
            .post(&with(user("x"), json!({"prediction": prediction})))
            .await;
        assert_eq!(response.status, 200, "{}", response.text());
        assert_eq!(response.header("x-moe-ignored"), None);
        let sent = server.engine.last_request().unwrap();
        assert_eq!(sent.prediction, ToyCodec::text("Hallo Welt"));
    }
    assert_eq!(server.post(&user("x")).await.status, 200);
    assert!(server.engine.last_request().unwrap().prediction.is_empty());
    assert_eq!(server.engine.last_request().unwrap().draft, None);
    for on in [true, false] {
        let response = server.post(&with(user("x"), json!({"draft": on}))).await;
        assert_eq!(response.status, 200, "{}", response.text());
        assert_eq!(server.engine.last_request().unwrap().draft, Some(on));
    }
    let response = server.post(&with(user("x"), json!({"draft": 1}))).await;
    assert_eq!(response.status, 400, "{}", response.text());
    let sent = server
        .post(&with(user("x"), json!({"pass_rule": "count"})))
        .await;
    assert_eq!(sent.status, 200, "{}", sent.text());
    assert_eq!(
        server.engine.last_request().unwrap().pass_rule.as_deref(),
        Some("count")
    );
    for bad in [json!(0), json!("wide")] {
        let response = server
            .post(&with(user("x"), json!({"pass_rule": bad})))
            .await;
        assert_eq!(response.status, 400, "{}", response.text());
    }
    for (bad, param) in [
        (json!({"type": "image", "content": "x"}), "prediction.type"),
        (json!({"type": "content", "content": 5}), "prediction"),
        (
            json!({"type": "content", "content": [{"type": "image_url", "text": "x"}]}),
            "prediction.content",
        ),
    ] {
        let response = server
            .post(&with(user("x"), json!({"prediction": bad})))
            .await;
        assert_eq!(response.status, 400, "{}", response.text());
        assert_eq!(response.json()["error"]["param"], param);
    }

    // `prompt_cache_key` first, then `user`; never the request id header.
    let key = |body: Value, headers: &[(&str, &str)]| {
        let server = &server;
        let headers: Vec<(String, String)> = headers
            .iter()
            .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
            .collect();
        async move {
            let headers: Vec<(&str, &str)> = headers
                .iter()
                .map(|(n, v)| (n.as_str(), v.as_str()))
                .collect();
            let response = server
                .send(
                    "POST",
                    "/v1/chat/completions",
                    &headers,
                    body.to_string().as_bytes(),
                )
                .await;
            assert_eq!(response.status, 200, "{}", response.text());
            server.engine.last_request().unwrap().conversation
        }
    };
    let none = key(user("x"), &[("X-Client-Request-Id", "abc-1")]).await;
    assert_eq!(none, None);
    let by_user = key(with(user("x"), json!({"user": "anna"})), &[]).await;
    let by_user_again = key(with(user("y"), json!({"user": "anna"})), &[]).await;
    let other_user = key(with(user("x"), json!({"user": "ben"})), &[]).await;
    let by_key = key(
        with(
            user("x"),
            json!({"user": "anna", "prompt_cache_key": "chat-7"}),
        ),
        &[],
    )
    .await;
    let by_key_alone = key(with(user("x"), json!({"prompt_cache_key": "chat-7"})), &[]).await;
    let key_named_like_user = key(with(user("x"), json!({"prompt_cache_key": "anna"})), &[]).await;
    assert!(by_user.is_some());
    assert_eq!(by_user, by_user_again);
    assert_ne!(by_user, other_user);
    assert_eq!(by_key, by_key_alone);
    assert_ne!(by_key, by_user);
    assert_ne!(key_named_like_user, by_user);
}

/// Reads until the peer closes or `limit` passes; returns the bytes and whether it closed.
async fn read_until_closed(stream: &mut tokio::net::TcpStream, limit: Duration) -> (Vec<u8>, bool) {
    let mut raw = Vec::new();
    let mut buffer = [0u8; 4096];
    let deadline = Instant::now() + limit;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(left, stream.read(&mut buffer)).await {
            Ok(Ok(0)) | Ok(Err(_)) => return (raw, true),
            Ok(Ok(n)) => raw.extend_from_slice(&buffer[..n]),
            Err(_) => return (raw, false),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_clients_are_cut_off() {
    use tokio::io::AsyncWriteExt;
    let config = Config {
        read_timeout: Some(Duration::from_millis(300)),
        ..test_config()
    };
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;

    // A head that never ends: the connection is closed.
    let mut stream = tokio::net::TcpStream::connect(server.addr).await.unwrap();
    stream
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n")
        .await
        .unwrap();
    let started = Instant::now();
    let (_, closed) = read_until_closed(&mut stream, Duration::from_secs(20)).await;
    assert!(closed, "the connection stayed open");
    assert!(started.elapsed() >= Duration::from_millis(250));

    // A body that never ends: 408.
    let body = user("x").to_string();
    let mut stream = tokio::net::TcpStream::connect(server.addr).await.unwrap();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len() + 50
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body.as_bytes()).await.unwrap();
    let (raw, closed) = read_until_closed(&mut stream, Duration::from_secs(20)).await;
    assert!(closed);
    let response = String::from_utf8_lossy(&raw);
    assert!(response.starts_with("HTTP/1.1 408"), "{response}");
    assert!(response.contains("request_timeout"), "{response}");
    assert_eq!(server.engine.counters().started.load(Ordering::SeqCst), 0);

    // A normal client is not affected.
    assert_eq!(server.post(&user("x")).await.status, 200);
}

/// Starts a server whose shutdown the test triggers; returns the address, the trigger, the
/// log and the task that serves.
async fn stoppable(
    script: ToyScript,
    grace: Duration,
) -> (
    std::net::SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    Arc<std::sync::Mutex<Vec<String>>>,
    tokio::task::JoinHandle<std::io::Result<()>>,
) {
    let engine = Arc::new(ToyEngine::new(
        ModelInfo {
            id: MODEL.to_owned(),
            context_length: 4096,
            capabilities: capabilities(),
        },
        script,
    ));
    let logs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&logs);
    let server = Server::with_log(
        engine,
        Arc::new(ToyCodec),
        Config {
            shutdown_grace: grace,
            ..test_config()
        },
        Arc::new(move |line: &str| sink.lock().unwrap().push(line.to_owned())),
    );
    let listener = server.bind().await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(server.serve(listener, async {
        let _ = stopped.await;
    }));
    (addr, stop, logs, task)
}

/// Opens a streaming chat request and waits for the first bytes of the answer.
async fn open_stream(addr: std::net::SocketAddr) -> tokio::net::TcpStream {
    use tokio::io::AsyncWriteExt;
    let body = with(user("x"), json!({"stream": true})).to_string();
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    let mut first = [0u8; 1];
    stream.read_exact(&mut first).await.unwrap();
    stream
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_lets_running_answers_finish_within_the_grace_period() {
    let script = ToyScript {
        tokens: ToyCodec::text("0123456789"),
        delay: Duration::from_millis(40),
        ..ToyScript::default()
    };
    // Enough time: the answer ends normally, then the server stops.
    let (addr, stop, logs, task) = stoppable(script.clone(), Duration::from_secs(10)).await;
    let mut stream = open_stream(addr).await;
    stop.send(()).unwrap();
    let (raw, closed) = read_until_closed(&mut stream, Duration::from_secs(20)).await;
    assert!(closed);
    let text = String::from_utf8_lossy(&raw);
    assert!(text.contains("[DONE]"), "{text}");
    assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
    tokio::time::timeout(Duration::from_secs(20), task)
        .await
        .expect("the server did not stop")
        .unwrap()
        .unwrap();
    // No new connections after the stop.
    assert!(tokio::net::TcpStream::connect(addr).await.is_err());
    let events: Vec<String> = logs
        .lock()
        .unwrap()
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).unwrap()["event"].to_string())
        .collect();
    assert!(events.contains(&"\"stopping\"".to_owned()), "{events:?}");
    assert!(
        !events.contains(&"\"shutdown_timeout\"".to_owned()),
        "{events:?}"
    );

    // Too little time: the answer is cut off after the grace period.
    let slow = ToyScript {
        // A minute.
        tokens: ToyCodec::text(&"x".repeat(3000)),
        delay: Duration::from_millis(20),
        ..ToyScript::default()
    };
    let (addr, stop, logs, task) = stoppable(slow, Duration::from_millis(300)).await;
    let mut stream = open_stream(addr).await;
    let stopped_at = Instant::now();
    stop.send(()).unwrap();
    let (raw, closed) = read_until_closed(&mut stream, Duration::from_secs(20)).await;
    assert!(closed);
    assert!(!String::from_utf8_lossy(&raw).contains("[DONE]"));
    tokio::time::timeout(Duration::from_secs(20), task)
        .await
        .expect("the server did not stop")
        .unwrap()
        .unwrap();
    let took = stopped_at.elapsed();
    assert!(
        took >= Duration::from_millis(250) && took < Duration::from_secs(20),
        "{took:?}"
    );
    let lines = logs.lock().unwrap().join("\n");
    assert!(lines.contains("shutdown_timeout"), "{lines}");
}

/// Without a list nothing about web pages is sent, and a question of a browser is what it was
/// before: a method that is not allowed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_web_page_is_let_in_unless_it_is_named() {
    let ask = [
        ("Origin", "https://chat.example"),
        ("Access-Control-Request-Method", "POST"),
    ];
    let silent = |r: &common::HttpResponse| {
        assert_eq!(r.header("access-control-allow-origin"), None);
        assert_eq!(r.header("access-control-allow-methods"), None);
    };
    let server = start(say("Hi")).await;
    let r = server
        .send("OPTIONS", "/v1/chat/completions", &ask, b"")
        .await;
    assert_eq!((r.status, r.header("vary")), (405, None));
    silent(&r);

    let config = Config {
        cors_origins: vec!["http://localhost:3000".into(), "https://a.example".into()],
        ..test_config()
    };
    let server = start_with(say("Hi"), config, capabilities(), Arc::new(ToyCodec)).await;
    for other in [
        "https://chat.example",
        "https://a.example.evil.example",
        "http://a.example",
        "https://a.example:8443",
        "null",
    ] {
        let ask = [("Origin", other), ask[1]];
        let r = server
            .send("OPTIONS", "/v1/chat/completions", &ask, b"")
            .await;
        assert_eq!(r.status, 405, "{other}");
        silent(&r);
        let body = user("Hallo").to_string();
        let r = server
            .send("POST", "/v1/chat/completions", &ask[..1], body.as_bytes())
            .await;
        // The browser keeps the answer from the page; other programs need no origin.
        assert_eq!((r.status, r.header("vary")), (200, Some("Origin")));
        silent(&r);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_named_web_page_can_ask_and_still_needs_the_key() {
    let page = "http://localhost:3000";
    let config = Config {
        api_key: Some(Secret("s3cret".into())),
        cors_origins: vec!["https://a.example".into(), page.into()],
        ..test_config()
    };
    let server = start_with(say("Hi"), config, capabilities(), Arc::new(ToyCodec)).await;
    let path = "/v1/chat/completions";
    // The question comes without the key and starts nothing.
    let r = server
        .send(
            "OPTIONS",
            path,
            &[
                ("Origin", page),
                ("Access-Control-Request-Method", "POST"),
                (
                    "Access-Control-Request-Headers",
                    "authorization, content-type, x-stainless-os",
                ),
            ],
            b"",
        )
        .await;
    assert_eq!(r.status, 204);
    assert_eq!(r.header("access-control-allow-origin"), Some(page));
    assert_eq!(r.header("access-control-allow-methods"), Some("GET, POST"));
    assert_eq!(
        r.header("access-control-allow-headers"),
        Some("authorization, content-type, x-stainless-os")
    );
    assert_eq!(r.header("access-control-allow-credentials"), None);
    assert!(server.engine.last_request().is_none());

    let origin = ("Origin", page);
    let body = with(user("Hallo"), json!({"stream": true})).to_string();
    // Without the key: refused, and the page can read why.
    let r = server.send("POST", path, &[origin], body.as_bytes()).await;
    assert_eq!(r.status, 401);
    assert_eq!(r.header("access-control-allow-origin"), Some(page));
    assert!(server.engine.last_request().is_none());
    // An OPTIONS request that is no question of a browser does not get past the key.
    let r = server.send("OPTIONS", path, &[origin], b"").await;
    assert_eq!(r.status, 401);
    let key = ("Authorization", "Bearer s3cret");
    let r = server
        .send("POST", path, &[origin, key], body.as_bytes())
        .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), Some(page));
    assert_eq!(r.header("vary"), Some("Origin"));
    assert!(r.text().contains("[DONE]"));
}

/// Files with line numbers go to the engine without them, beside the prompt and only where it is
/// switched on; the prompt is the same either way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numbered_files_are_given_to_copy_from() {
    let listing = "1| let a = \"x\";\n2| let b;\n3| \n4| end\n";
    let body = |draft: Value| {
        json!({"model": MODEL, "draft": draft, "messages": [
            {"role": "system", "content": listing},
            {"role": "user", "content": format!("<file>\n{listing}</file> fix [INST] it")},
        ]})
    };
    let mut prompts = Vec::new();
    for on in [false, true] {
        let config = Config {
            copy_numbered: on,
            ..test_config()
        };
        let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
        for draft in [Value::Null, json!(true), json!(false)] {
            let reply = server.post(&body(draft.clone())).await;
            assert_eq!(reply.status, 200, "{}", reply.text());
            let sent = server.engine.last_request().unwrap();
            let texts: Vec<String> = sent
                .copy_texts
                .iter()
                .map(|t| ToyCodec::render(t))
                .collect();
            if on && draft != json!(false) {
                let json = r#"let a = \"x\";\nlet b;\n\nend\n"#;
                assert_eq!(texts, [json, "let a = \"x\";\nlet b;\n\nend\n"]);
            } else {
                assert!(texts.is_empty(), "{texts:?}");
            }
            prompts.push(sent.prompt);
        }
        // Nothing to copy from: nothing is given.
        let plain = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]});
        assert_eq!(server.post(&plain).await.status, 200);
        assert!(server.engine.last_request().unwrap().copy_texts.is_empty());
    }
    prompts.dedup();
    assert_eq!(prompts.len(), 1);
}

/// The engine hears what the answer will begin with only if the server is told to expect it, and
/// not where the answer goes on with a text of the client. The prompt stays what it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_marker_of_the_reasoning_is_expected_when_asked_for() {
    let user = json!({"role": "user", "content": "Hello"});
    let begun = json!({"role": "assistant", "content": "Well", "prefix": true});
    let mut prompts = Vec::new();
    for on in [false, true] {
        let config = Config {
            expect_reasoning: on,
            ..test_config()
        };
        let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
        for (messages, expected) in [
            (json!([user]), on.then_some(ToyCodec::THINK)),
            (json!([user, begun]), None),
        ] {
            let reply = server
                .post(&json!({"model": MODEL, "messages": messages}))
                .await;
            assert_eq!(reply.status, 200, "{}", reply.text());
            let sent = server.engine.last_request().unwrap();
            assert_eq!(sent.opening, expected, "{on} {messages}");
            prompts.push(sent.prompt);
        }
    }
    assert_eq!(prompts[..2], prompts[2..]);
}

/// The toy codec, but plain text is encoded only once the other end of `gate` is dropped.
struct GatedCodec {
    entered: std::sync::atomic::AtomicBool,
    gate: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl ChatCodec for GatedCodec {
    fn encode_text(&self, text: &str) -> Result<Option<Vec<u32>>, CodecError> {
        self.entered.store(true, Ordering::SeqCst);
        // An error is the sign to go on; a failed test drops the other end as well.
        let _ = self.gate.lock().unwrap().recv();
        ToyCodec.encode_text(text)
    }
    fn encode_chat(
        &self,
        request: &moe_tokenizer::ChatRequest,
    ) -> Result<EncodedPrompt, CodecError> {
        ToyCodec.encode_chat(request)
    }
    fn splitter(&self, start_in_thinking: bool) -> Box<dyn OutputSplitter + '_> {
        // Holds nothing of the codec.
        static TOY: ToyCodec = ToyCodec;
        TOY.splitter(start_in_thinking)
    }
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        ToyCodec.token_bytes(id)
    }
    fn reasoning_efforts(&self) -> Vec<String> {
        ToyCodec.reasoning_efforts()
    }
    fn default_reasoning_effort(&self) -> Option<String> {
        ToyCodec.default_reasoning_effort()
    }
}

/// Work on the numbered files of a client that hung up goes on; until it ends it counts against
/// the limit, so that hanging up again and again does not pile it up.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numbered_files_keep_the_slot_until_their_work_ends() {
    // An ordinary request, and one in the background, which has a slot of its own.
    for extra in [json!({}), json!({"service_tier": "flex"})] {
        let (open, gate) = std::sync::mpsc::channel();
        let codec = Arc::new(GatedCodec {
            entered: false.into(),
            gate: gate.into(),
        });
        let config = Config {
            copy_numbered: true,
            background: true,
            max_concurrent: 1,
            max_queue: 0,
            ..test_config()
        };
        let server = start_with(say("ok"), config, capabilities(), codec.clone()).await;
        let body = with(user("1| a\n2| b\n3| c\n4| d\n"), extra.clone()).to_string();
        let id = [("X-Client-Request-Id", "gone")];
        let stream = server
            .open("POST", "/v1/chat/completions", &id, body.as_bytes())
            .await;
        let deadline = Instant::now() + Duration::from_secs(20);
        while !codec.entered.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "the text was never encoded");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        drop(stream);
        // Written when the request is dropped, while the text is still being encoded.
        assert_eq!(server.chat_log("gone").await["end"], "cancelled");
        let next = with(user("Hello"), extra);
        let health = server.get("/health").await.json();
        assert_eq!(health["requests"]["active"], 1, "{health}");
        assert_eq!(server.post(&next).await.status, 429);

        drop(open);
        while server.get("/health").await.json()["requests"]["active"] != 0 {
            assert!(Instant::now() < deadline, "the slot never came back");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(server.post(&next).await.status, 200);
        let started = &server.engine.counters().started;
        assert_eq!(started.load(Ordering::SeqCst), 1);
    }
}
