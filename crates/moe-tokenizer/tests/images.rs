//! Prompts with pictures against the vendor's library.

use std::path::{Path, PathBuf};

use moe_tokenizer::{
    ChatRequest, ContentPart, ImageTokens, Message, PromptFormat, ReasoningEffort, Tekken, ToolCall,
};
use serde_json::Value;

const FIRST: u32 = 1 << 31;

fn parts(content: &Value, ids: bool) -> Vec<ContentPart> {
    let picture = |first, cols, rows| {
        let first = ids.then_some(first);
        ContentPart::Image(ImageTokens { first, cols, rows })
    };
    let one = |text: &str| match text {
        // 56 x 28 and 30 x 57 pixels.
        "A" => picture(FIRST, 2, 1),
        "B" => picture(FIRST + 1000, 2, 3),
        text => ContentPart::Text(text.to_owned()),
    };
    match content {
        Value::Array(list) => list.iter().map(|v| one(v.as_str().unwrap())).collect(),
        Value::String(text) if text.is_empty() => Vec::new(),
        text => vec![ContentPart::Text(text.as_str().unwrap().to_owned())],
    }
}

fn message(value: &Value, ids: bool) -> Message {
    let content = parts(&value["content"], ids);
    match value["role"].as_str().unwrap() {
        "user" => Message::User { content },
        "assistant" => Message::Assistant {
            content,
            tool_calls: value["tool_calls"].as_array().map_or(Vec::new(), |calls| {
                let text = |v: &Value| v.as_str().unwrap().to_owned();
                calls
                    .iter()
                    .map(|call| ToolCall {
                        id: text(&call["id"]),
                        name: text(&call["function"]["name"]),
                        arguments: text(&call["function"]["arguments"]),
                    })
                    .collect()
            }),
            prefix: false,
        },
        "tool" => Message::Tool {
            tool_call_id: value["tool_call_id"].as_str().unwrap().to_owned(),
            content,
        },
        role => panic!("{role}"),
    }
}

#[test]
fn prompts_with_pictures_are_the_reference_prompts() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let tokenizer = Tekken::from_file(PathBuf::from(dir).join("tekken.json")).unwrap();
    let format = PromptFormat::new(&tokenizer).unwrap();
    let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/mistral5-nano/vision/prompts.json");
    let golden: Value = serde_json::from_slice(&std::fs::read(golden).unwrap()).unwrap();
    let cases = golden["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 15);
    for (name, case) in cases {
        let encode = |ids| {
            let request = ChatRequest {
                messages: case["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| message(m, ids))
                    .collect(),
                reasoning_effort: Some(ReasoningEffort::High),
                ..ChatRequest::default()
            };
            format.encode_chat(&request).unwrap().tokens
        };
        let expected: Vec<u32> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let plain = encode(false);
        assert_eq!(plain, expected, "{name}");

        // With numbers only the places change, and each picture counts from its own first.
        let numbered = encode(true);
        assert_eq!(numbered.len(), plain.len(), "{name}");
        let mut previous = 0;
        for (n, p) in numbered.iter().zip(&plain) {
            if *p == 10 {
                let starts = *n == FIRST || *n == FIRST + 1000;
                assert!(starts || *n == previous + 1, "{name}: {n} after {previous}");
                previous = *n;
            } else {
                assert_eq!(n, p, "{name}");
            }
        }
    }
}
