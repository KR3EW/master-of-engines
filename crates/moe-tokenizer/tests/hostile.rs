//! Input made to do harm: it must not hold up the caller, take memory without bounds or pass
//! for something it is not.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use common::synthetic_tekken;
use moe_tokenizer::{ChatRequest, ContentPart, Message, PromptFormat, Tekken, Tool, ToolCall};
use serde_json::json;

fn tokenizer() -> Tekken {
    Tekken::from_slice(synthetic_tekken().to_string().as_bytes()).unwrap()
}

/// The result of `work`, which must be there soon. The work is far below a second if it grows
/// with the input and far above the limit if it grows with its square.
fn in_time<R: Send + 'static>(what: &str, work: impl FnOnce() -> R + Send + 'static) -> R {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(work());
    });
    result
        .recv_timeout(Duration::from_secs(5))
        .unwrap_or_else(|_| panic!("{what} takes too long"))
}

/// `{"k0000000": 0, ...}`
fn wide_object(keys: usize) -> String {
    let members: Vec<String> = (0..keys).map(|i| format!("\"k{i:07}\": 0")).collect();
    format!("{{{}}}", members.join(", "))
}

fn call(id: String, arguments: String) -> ToolCall {
    ToolCall {
        id,
        name: "f".to_owned(),
        arguments,
    }
}

#[test]
fn arguments_with_many_keys_take_time_in_proportion() {
    let tokens = in_time("a call with many arguments", || {
        let t = tokenizer();
        let format = PromptFormat::new(&t).unwrap();
        let request = ChatRequest {
            messages: vec![
                Message::user("a"),
                Message::assistant_tool_calls(vec![call("c1".into(), wide_object(200_000))]),
                Message::tool("c1", "r"),
            ],
            ..ChatRequest::default()
        };
        format.encode_chat(&request).unwrap().tokens.len()
    });
    assert!(tokens > 200_000);
}

#[test]
fn a_schema_with_many_keys_takes_time_in_proportion() {
    in_time("a tool with many parameters", || {
        let t = tokenizer();
        let request = ChatRequest {
            messages: vec![Message::user("a")],
            tools: vec![Tool {
                name: "f".to_owned(),
                description: String::new(),
                parameters: wide_object(200_000),
            }],
            ..ChatRequest::default()
        };
        PromptFormat::new(&t)
            .unwrap()
            .encode_chat(&request)
            .unwrap();
    });
}

/// A repeated key keeps its place and takes the last value, in small and in large objects.
#[test]
fn repeated_keys_in_large_objects() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let encode = |arguments: String| {
        let request = ChatRequest {
            messages: vec![
                Message::user("a"),
                Message::assistant_tool_calls(vec![call("c1".into(), arguments)]),
                Message::tool("c1", "r"),
            ],
            ..ChatRequest::default()
        };
        format.encode_chat(&request).unwrap().tokens
    };
    for keys in [1, 2, 15, 16, 17, 18, 33, 300] {
        let member = |i: usize, value: usize| format!("\"k{i}\": {value}");
        for again in [0, keys / 2, keys - 1] {
            let mut twice: Vec<String> = (0..keys).map(|i| member(i, 0)).collect();
            twice.push(member(again, 7));
            twice.push(member(keys, 1));
            twice.push(member(again, 8));
            let mut once: Vec<String> = (0..keys).map(|i| member(i, 0)).collect();
            once[again] = member(again, 8);
            once.push(member(keys, 1));
            assert_eq!(
                encode(format!("{{{}}}", twice.join(", "))),
                encode(format!("{{{}}}", once.join(", "))),
                "{keys} keys, {again} again"
            );
        }
    }
}

#[test]
fn many_tool_calls_take_time_in_proportion() {
    const CALLS: usize = 100_000;
    let (tokens, sorted) = in_time("a turn with many tool calls", || {
        let t = tokenizer();
        let format = PromptFormat::new(&t).unwrap();
        let id = |i: usize| format!("c{i:08}");
        let encode = |results: Vec<usize>| {
            let mut messages = vec![
                Message::user("a"),
                Message::assistant_tool_calls(
                    (0..CALLS).map(|i| call(id(i), String::new())).collect(),
                ),
            ];
            messages.extend(
                results
                    .into_iter()
                    .map(|i| Message::tool(id(i), i.to_string())),
            );
            let request = ChatRequest {
                messages,
                ..ChatRequest::default()
            };
            format.encode_chat(&request).unwrap().tokens
        };
        // Results follow the order of their calls, whatever order they come in.
        (
            encode((0..CALLS).rev().collect()),
            encode((0..CALLS).collect()),
        )
    });
    assert!(tokens == sorted);
}

/// The count of special tokens is a number in the file; the table for them is memory.
#[test]
fn a_file_cannot_ask_for_a_huge_table() {
    let mut file = synthetic_tekken();
    let listed = file["vocab"].as_array().unwrap().len();
    file["config"]["default_num_special_tokens"] = json!(3_000_000);
    file["config"]["default_vocab_size"] = json!(3_000_000 + listed);
    let error = Tekken::from_slice(file.to_string().as_bytes()).unwrap_err();
    assert!(
        error.to_string().contains("default_num_special_tokens"),
        "{error}"
    );
}

/// Names of control tokens in any text of a request are text: the control tokens of the prompt
/// are those of the same request without them.
#[test]
fn no_text_becomes_a_control_token() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let names: Vec<String> = (0..t.num_special_tokens())
        .map(|id| t.special_token(id).unwrap().text.clone())
        .collect();
    let mut state = 0x2026_1231_u64;
    let mut next = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as usize % below
    };
    for round in 0..300 {
        let texts = |plain: bool, picks: &[usize]| -> Vec<String> {
            picks
                .chunks(3)
                .map(|p| match plain {
                    true => "x".to_owned(),
                    false => p.iter().map(|&i| names[i % names.len()].as_str()).collect(),
                })
                .collect()
        };
        let picks: Vec<usize> = (0..27).map(|_| next(1 << 20)).collect();
        let shape = next(4);
        let build = |plain: bool| {
            let s = texts(plain, &picks);
            let quoted = |text: &str| json!({ text: [text] }).to_string();
            let mut messages = vec![
                Message::system(&*s[0]),
                Message::user(&*s[1]),
                Message::Assistant {
                    content: vec![
                        ContentPart::Thinking {
                            text: s[2].clone(),
                            closed: true,
                        },
                        ContentPart::Text(s[3].clone()),
                    ],
                    // The name is checked; the id is not written.
                    tool_calls: vec![call(format!("i{}", s[4]), quoted(&s[5]))],
                    prefix: false,
                },
                Message::tool(format!("i{}", s[4]), &*s[6]),
            ];
            if shape == 1 {
                messages.push(Message::user(&*s[7]));
            }
            let request = ChatRequest {
                messages,
                tools: vec![Tool {
                    name: "f".to_owned(),
                    description: s[8].clone(),
                    parameters: quoted(&s[7]),
                }],
                ..ChatRequest::default()
            };
            let tokens = format.encode_chat(&request).unwrap().tokens;
            tokens
                .into_iter()
                .filter(|&id| t.is_special(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(build(false), build(true), "round {round}");
    }
}
