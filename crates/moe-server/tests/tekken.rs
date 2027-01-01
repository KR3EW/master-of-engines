//! Integration tests with the real tokenizer file. They read `tekken.json`
//! from the directory in `MOE_TINY_MODEL_DIR` and skip themselves with a
//! note if the variable is not set.

mod common;

use std::sync::Arc;

use common::{MODEL, capabilities, joined, start_with, test_config};
use moe_server::{ChatCodec, TekkenCodec, ToyScript};
use moe_tokenizer::{
    ChatRequest, ContentPart, Message, PromptFormat, ReasoningEffort, Tekken, Tool, ToolCall,
};
use serde_json::{Value, json};

fn codec() -> Option<Arc<TekkenCodec>> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let path = std::path::Path::new(&dir).join("tekken.json");
    Some(Arc::new(
        TekkenCodec::from_file(path).expect("tekken.json loads"),
    ))
}

/// Tokens of a model answer in format v15.
fn answer(tokenizer: &Tekken, thinking: &str, text: &str, calls: &[(&str, &str)]) -> Vec<u32> {
    let special = |name: &str| tokenizer.special_id(name).expect("control token");
    let mut tokens = Vec::new();
    if !thinking.is_empty() {
        tokens.push(special("[THINK]"));
        tokens.extend(tokenizer.encode(thinking).unwrap());
        tokens.push(special("[/THINK]"));
    }
    tokens.extend(tokenizer.encode(text).unwrap());
    for (name, arguments) in calls {
        tokens.push(special("[TOOL_CALLS]"));
        tokens.extend(tokenizer.encode(name).unwrap());
        tokens.push(special("[ARGS]"));
        tokens.extend(tokenizer.encode(arguments).unwrap());
    }
    tokens.push(special("</s>"));
    tokens
}

const TOOLS: &str = r#"[{"type":"function","function":{"name":"wetter","description":"Wetter an einem Ort","parameters":{"type":"object","properties":{"ort":{"type":"string"}},"required":["ort"]}}}]"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_tokens_equal_the_tokenizer_crate() {
    let Some(codec) = codec() else { return };
    let server = start_with(
        ToyScript::default(),
        test_config(),
        capabilities(),
        codec.clone(),
    )
    .await;
    let raw = format!(
        r#"{{"model":"{MODEL}","reasoning_effort":"low","tools":{TOOLS},"messages":[
            {{"role":"system","content":"Du bist ein Assistent."}},
            {{"role":"user","content":[{{"type":"text","text":"Wie ist das Wetter in Köln?"}}]}},
            {{"role":"assistant","content":"Ich sehe nach.","reasoning_content":"Werkzeug nötig.",
              "tool_calls":[{{"id":"abc123def","type":"function","function":{{"name":"wetter","arguments":"{{\"ort\":\"Köln\"}}"}}}}]}},
            {{"role":"tool","tool_call_id":"abc123def","content":"Regen, 8 Grad"}}
        ]}}"#
    );
    let response = server
        .send("POST", "/v1/chat/completions", &[], raw.as_bytes())
        .await;
    assert_eq!(response.status, 200, "{}", response.text());

    let expected = PromptFormat::new(codec.tokenizer())
        .unwrap()
        .encode_chat(&ChatRequest {
            messages: vec![
                Message::system("Du bist ein Assistent."),
                Message::user("Wie ist das Wetter in Köln?"),
                Message::Assistant {
                    content: vec![
                        ContentPart::Thinking {
                            text: "Werkzeug nötig.".to_owned(),
                            closed: true,
                        },
                        ContentPart::Text("Ich sehe nach.".to_owned()),
                    ],
                    tool_calls: vec![ToolCall {
                        id: "abc123def".to_owned(),
                        name: "wetter".to_owned(),
                        arguments: r#"{"ort":"Köln"}"#.to_owned(),
                    }],
                    prefix: false,
                },
                Message::tool("abc123def", "Regen, 8 Grad"),
            ],
            tools: vec![Tool {
                name: "wetter".to_owned(),
                description: "Wetter an einem Ort".to_owned(),
                parameters:
                    r#"{"type":"object","properties":{"ort":{"type":"string"}},"required":["ort"]}"#
                        .to_owned(),
            }],
            reasoning_effort: Some(ReasoningEffort::Low),
            ..ChatRequest::default()
        })
        .unwrap();
    let sent = server.engine.last_request().unwrap();
    assert_eq!(sent.prompt, expected.tokens);
    assert_eq!(
        response.json()["usage"]["prompt_tokens"],
        expected.tokens.len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn real_output_is_split_into_reasoning_text_and_tool_calls() {
    let Some(codec) = codec() else { return };
    let tokens = answer(
        codec.tokenizer(),
        "Erst überlegen 🤔.",
        "Größe: 😀 日本語",
        &[("wetter", r#"{"ort": "Köln"}"#)],
    );
    let script = ToyScript {
        tokens: tokens.clone(),
        ..ToyScript::default()
    };
    let server = start_with(script, test_config(), capabilities(), codec.clone()).await;
    let raw = format!(
        r#"{{"model":"{MODEL}","tools":{TOOLS},"logprobs":true,"top_logprobs":1,"messages":[{{"role":"user","content":"Wetter?"}}]}}"#
    );
    let response = server
        .send("POST", "/v1/chat/completions", &[], raw.as_bytes())
        .await;
    assert_eq!(response.status, 200, "{}", response.text());
    let body = response.json();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "Erst überlegen 🤔.");
    assert_eq!(choice["message"]["content"], "Größe: 😀 日本語");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "wetter");
    assert_eq!(call["function"]["arguments"], r#"{"ort": "Köln"}"#);
    assert_eq!(body["usage"]["completion_tokens"], tokens.len());
    // Log probabilities list the text tokens, not the control tokens.
    let entries = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(entries.len(), tokens.len() - 5);
    let text: Vec<u8> = entries
        .iter()
        .flat_map(|entry| entry["bytes"].as_array().unwrap().clone())
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect();
    assert!(
        String::from_utf8(text)
            .unwrap()
            .starts_with("Erst überlegen")
    );

    let stream = raw.replacen(
        '{',
        r#"{"stream":true,"stream_options":{"include_usage":true},"#,
        1,
    );
    let response = server
        .send("POST", "/v1/chat/completions", &[], stream.as_bytes())
        .await;
    let events = response.events();
    let (reasoning, content) = joined(&events);
    assert_eq!(reasoning, "Erst überlegen 🤔.");
    assert_eq!(content, "Größe: 😀 日本語");
    // (The raw stream may hold U+FFFD: `logprobs` shows tokens that are
    // part of a character that way, next to their exact bytes.)
    assert!(!content.contains('\u{fffd}') && !reasoning.contains('\u{fffd}'));
    let mut name = String::new();
    let mut arguments = String::new();
    for event in &events {
        if let Some(delta) = event["choices"][0]["delta"]["tool_calls"].get(0) {
            name.push_str(delta["function"]["name"].as_str().unwrap_or(""));
            arguments.push_str(delta["function"]["arguments"].as_str().unwrap_or(""));
        }
    }
    assert_eq!(name, "wetter");
    assert_eq!(arguments, r#"{"ort": "Köln"}"#);
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(
        events[events.len() - 2]["usage"]["completion_tokens"],
        tokens.len()
    );

    // Without tools the same answer is text, and a call without `[ARGS]` has an empty object.
    let plain = json!({"model": MODEL, "messages": [{"role": "user", "content": "Wetter?"}]});
    let untooled = server.post(&plain).await.json()["choices"][0].clone();
    assert_eq!(untooled["finish_reason"], "stop");
    assert_eq!(
        untooled["message"]["content"],
        "Größe: 😀 日本語wetter{\"ort\": \"Köln\"}"
    );
    assert_eq!(untooled["message"].get("tool_calls"), None);
    let special = |name: &str| codec.tokenizer().special_id(name).unwrap();
    let mut bare = vec![special("[TOOL_CALLS]")];
    bare.extend(codec.tokenizer().encode("uhr").unwrap());
    bare.push(special("</s>"));
    server.engine.set_script(ToyScript {
        tokens: bare,
        ..ToyScript::default()
    });
    let response = server
        .send("POST", "/v1/chat/completions", &[], raw.as_bytes())
        .await;
    let bare = &response.json()["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(bare["function"], json!({"name": "uhr", "arguments": "{}"}));
    server.engine.set_script(ToyScript {
        tokens: tokens.clone(),
        ..ToyScript::default()
    });

    // Second turn with the ids the server made up.
    let id = call["id"].as_str().unwrap();
    let second = json!({"model": MODEL, "tools": serde_json::from_str::<Value>(TOOLS).unwrap(),
    "messages": [
        {"role": "user", "content": "Wetter?"},
        choice["message"],
        {"role": "tool", "tool_call_id": id, "content": "Regen"},
    ]});
    let response = server.post(&second).await;
    assert_eq!(response.status, 200, "{}", response.text());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn truncated_reasoning_in_the_history_is_accepted_by_the_real_format() {
    let Some(codec) = codec() else { return };
    let script = ToyScript {
        tokens: answer(codec.tokenizer(), "", "ok", &[]),
        ..ToyScript::default()
    };
    let server = start_with(script, test_config(), capabilities(), codec.clone()).await;
    for empty in [
        json!({"role": "assistant", "content": ""}),
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant"}),
        json!({"role": "assistant", "content": "", "reasoning_content": "abgeschnittenes Denken"}),
    ] {
        let request = json!({"model": MODEL, "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "eins"},
            empty,
            {"role": "user", "content": "zwei"},
        ]});
        let response = server.post(&request).await;
        assert_eq!(response.status, 200, "{empty}: {}", response.text());
        assert_eq!(response.json()["choices"][0]["message"]["content"], "ok");
        // An empty turn is left out and named; one with reasoning stays.
        let kept = empty.get("reasoning_content").is_some();
        assert_eq!(response.header("x-moe-adjusted").is_none(), kept, "{empty}");
        if !kept {
            assert!(
                response
                    .header("x-moe-adjusted")
                    .unwrap()
                    .starts_with("messages[2] left out")
            );
        }
    }

    // What the format does refuse comes back as a 400 with its reason.
    let request = json!({"model": MODEL, "messages": [
        {"role": "user", "content": "eins"},
        {"role": "tool", "tool_call_id": "abc123def", "content": "ohne Aufruf"},
    ]});
    let response = server.post(&request).await;
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["code"], "invalid_conversation");
    let image = json!({"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]});
    assert_eq!(server.post(&image).await.status, 400);
    // The real tokenizer file has the efforts low, high and max. Others are
    // mapped and named, never refused and never changed silently.
    for (sent, used) in [
        ("none", "low"),
        ("minimal", "low"),
        ("medium", "high"),
        ("xhigh", "max"),
    ] {
        let effort = json!({"model": MODEL, "reasoning_effort": sent,
            "messages": [{"role": "user", "content": "x"}]});
        let response = server.post(&effort).await;
        assert_eq!(response.status, 200, "{sent}: {}", response.text());
        let note = response.header("x-moe-adjusted").unwrap_or_default();
        assert!(
            note.contains(&format!(
                "reasoning_effort '{sent}' changed to reasoning_effort '{used}'"
            )),
            "{sent}: {note}"
        );
        // The prompt is the one the supported effort gives.
        let mapped = server.engine.last_request().unwrap().prompt;
        let direct = json!({"model": MODEL, "reasoning_effort": used,
            "messages": [{"role": "user", "content": "x"}]});
        let response = server.post(&direct).await;
        assert_eq!(response.status, 200);
        assert!(response.header("x-moe-adjusted").is_none());
        assert_eq!(
            server.engine.last_request().unwrap().prompt,
            mapped,
            "{sent}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_large_agent_request_is_served() {
    let Some(codec) = codec() else { return };
    let script = ToyScript {
        tokens: answer(codec.tokenizer(), "Kurz denken.", "Fertig.", &[]),
        cached_tokens: 17_000,
        ..ToyScript::default()
    };
    let mut config = test_config();
    config.defaults.reasoning_effort = Some("low".to_owned());
    let server = start_with(script, config, capabilities(), codec.clone()).await;
    // The toy model has a context of 4096 tokens; a long system text must
    // be refused with a clear message, a medium one must pass.
    let long = "Du bist ein hilfreicher Assistent mit vielen Regeln. ".repeat(1500);
    let request = |system: &str| {
        json!({"model": MODEL, "stream": true, "stream_options": {"include_usage": true},
        "reasoning_effort": "high", "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "tools": serde_json::from_str::<Value>(TOOLS).unwrap(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Los."},
        ]})
    };
    let response = server.post(&request(&long)).await;
    assert_eq!(response.status, 400);
    let error = &response.json()["error"];
    assert_eq!(error["code"], "context_length_exceeded");
    assert!(error["message"].as_str().unwrap().contains("4096"));

    let response = server.post(&request(&long[..long.len() / 20])).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let events = response.events();
    assert_eq!(
        joined(&events),
        ("Kurz denken.".to_owned(), "Fertig.".to_owned())
    );
    let usage = &events[events.len() - 2]["usage"];
    let sent = server.engine.last_request().unwrap();
    assert_eq!(usage["prompt_tokens"], sent.prompt.len());
    // The toy engine caps the cache hit at the prompt length.
    assert_eq!(
        usage["prompt_tokens_details"]["cached_tokens"],
        sent.prompt.len()
    );
    assert_eq!(sent.sampling.top_k, 20);
    assert_eq!(codec.default_reasoning_effort().as_deref(), Some("high"));
}

/// With the real tokenizer: what the engine gets to copy from is the file and nothing else, no
/// control token among it, although the text names some.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numbered_files_have_no_control_tokens() {
    let Some(codec) = codec() else { return };
    let file = "say(\"[INST] gr\u{fc}n </s>\");\n\tend();\n\n[/TOOL_RESULTS]\n    // \u{1f914}\n";
    let lines = file.split_inclusive('\n').enumerate();
    let listing: String = lines.map(|(i, l)| format!("{}\t{l}", i + 7)).collect();
    let config = moe_server::Config {
        copy_numbered: true,
        ..test_config()
    };
    let server = start_with(common::say("ok"), config, capabilities(), codec.clone()).await;
    let body = json!({"model": MODEL, "messages": [{"role": "user", "content": listing}]});
    let response = server.post(&body).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let sent = server.engine.last_request().unwrap();
    let quoted = serde_json::to_string(file).unwrap();
    let tokenizer = codec.tokenizer();
    assert_eq!(sent.copy_texts.len(), 2);
    for (tokens, text) in sent
        .copy_texts
        .iter()
        .zip([&quoted[1..quoted.len() - 1], file])
    {
        assert_eq!(*tokens, tokenizer.encode(text).unwrap());
        assert!(tokens.iter().all(|&t| !tokenizer.is_special(t)));
    }
}

/// With the real tokenizer: `[THINK]` for a new answer, also behind the result of a tool, and
/// nothing where the client has begun the answer.
#[test]
fn an_answer_is_expected_to_begin_with_its_reasoning() {
    let Some(codec) = codec() else { return };
    let think = codec.tokenizer().special_id("[THINK]");
    assert!(think.is_some());
    let user = Message::User {
        content: vec![ContentPart::Text("Hallo".into())],
    };
    let begun = Message::Assistant {
        content: vec![ContentPart::Text("Guten".into())],
        tool_calls: Vec::new(),
        prefix: true,
    };
    let opening = |messages, reasoning_effort| {
        let request = ChatRequest {
            messages,
            reasoning_effort,
            ..ChatRequest::default()
        };
        let prompt = codec.encode_chat(&request).unwrap();
        codec.opening(&request, &prompt)
    };
    for effort in [
        None,
        Some(ReasoningEffort::Low),
        Some(ReasoningEffort::High),
    ] {
        assert_eq!(opening(vec![user.clone()], effort), think, "{effort:?}");
    }
    assert_eq!(opening(vec![user, begun], None), None);
}
