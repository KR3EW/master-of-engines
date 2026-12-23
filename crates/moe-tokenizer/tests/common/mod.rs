//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::PathBuf;

use moe_tokenizer::{
    ChatRequest, ContentPart, Message, ReasoningEffort, ResponseFormat, Tool, ToolCall,
};
use serde_json::Value;

/// Reads a fixture file generated with the vendor library.
pub fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    let data = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&data).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Token ids of a fixture entry.
pub fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("ids must be a list")
        .iter()
        .map(|id| {
            u32::try_from(id.as_u64().expect("id must be a number")).expect("id must fit into u32")
        })
        .collect()
}

fn text(value: &Value) -> String {
    value.as_str().expect("expected a string").to_owned()
}

fn parts(content: &Value) -> Vec<ContentPart> {
    match content {
        Value::Null => Vec::new(),
        Value::String(content) => vec![ContentPart::Text(content.clone())],
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::String(part) => ContentPart::Text(part.clone()),
                other => ContentPart::Thinking {
                    text: text(&other["thinking"]),
                    closed: other["closed"].as_bool().expect("closed must be a boolean"),
                },
            })
            .collect(),
        other => panic!("unexpected content {other}"),
    }
}

/// Builds a request from the neutral JSON form of the fixtures.
pub fn chat_request(request: &Value) -> ChatRequest {
    let messages = request["messages"]
        .as_array()
        .expect("messages must be a list")
        .iter()
        .map(
            |message| match message["role"].as_str().expect("role must be a string") {
                "system" => Message::System {
                    content: text(&message["content"]),
                },
                "user" => Message::User {
                    content: parts(&message["content"]),
                },
                "assistant" => Message::Assistant {
                    content: parts(&message["content"]),
                    tool_calls: message["tool_calls"]
                        .as_array()
                        .map(|calls| {
                            calls
                                .iter()
                                .map(|call| ToolCall {
                                    id: text(&call["id"]),
                                    name: text(&call["name"]),
                                    arguments: text(&call["arguments"]),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    prefix: message["prefix"].as_bool().unwrap_or(false),
                },
                "tool" => Message::Tool {
                    tool_call_id: text(&message["tool_call_id"]),
                    content: vec![ContentPart::Text(text(&message["content"]))],
                },
                role => panic!("unknown role {role}"),
            },
        )
        .collect();
    let tools = request["tools"]
        .as_array()
        .expect("tools must be a list")
        .iter()
        .map(|tool| Tool {
            name: text(&tool["name"]),
            description: text(&tool["description"]),
            parameters: text(&tool["parameters"]),
        })
        .collect();
    let response_format = match &request["response_format"] {
        Value::Null => ResponseFormat::Text,
        format => match format["type"].as_str() {
            Some("json_object") => ResponseFormat::JsonObject,
            Some("json_schema") => ResponseFormat::JsonSchema(text(&format["schema"])),
            other => panic!("unknown response format {other:?}"),
        },
    };
    ChatRequest {
        messages,
        tools,
        reasoning_effort: request["reasoning_effort"]
            .as_str()
            .map(|name| ReasoningEffort::from_name(name).expect("known reasoning effort")),
        response_format,
        continue_final_message: request["continue_final_message"].as_bool().unwrap_or(false),
    }
}

/// Standard base64 with padding.
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// The pre-tokenizer pattern of the Mistral 5 tokenizer file.
pub const PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Number of special token ids in the synthetic tokenizer.
pub const SPECIALS: u32 = 40;

/// Multi-byte tokens of the synthetic tokenizer, in rank order from 256.
///
/// `"e t"` can never be produced: the pre-tokenizer cuts in front of the
/// space, and merges do not cross that cut.
pub const MERGES: [&str; 15] = [
    "th", "he", "the", " t", " the", "in", "ing", " a", "an", " an", " and", "ll", "llo", "ö",
    "e t",
];

/// Id of a multi-byte token of the synthetic tokenizer.
pub fn merge_id(token: &str) -> u32 {
    let index = MERGES
        .iter()
        .position(|merge| *merge == token)
        .expect("token is in MERGES");
    SPECIALS + 256 + index as u32
}

/// Id of a single-byte token of the synthetic tokenizer.
pub fn byte_id(byte: u8) -> u32 {
    SPECIALS + u32::from(byte)
}

/// A small tekken file in format v15: the 256 bytes, the tokens of
/// [`MERGES`], and the special tokens of the real file at their real ids
/// (the last two of the 40 are left to the automatic `<SPECIAL_n>` fill).
pub fn synthetic_tekken() -> Value {
    let mut vocab: Vec<Value> = (0..=255u8)
        .map(|byte| serde_json::json!({"rank": byte, "token_bytes": base64(&[byte]), "token_str": null}))
        .collect();
    for merge in MERGES {
        vocab.push(serde_json::json!({"rank": vocab.len(), "token_bytes": base64(merge.as_bytes()), "token_str": merge}));
    }
    let named = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[IMG]",
        "<pad>",
        "[IMG_BREAK]",
        "[IMG_END]",
        "[PREFIX]",
        "[MIDDLE]",
        "[SUFFIX]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[TOOL_CONTENT]",
    ];
    let mut special: Vec<Value> = Vec::new();
    for name in named {
        special.push(
            serde_json::json!({"rank": special.len(), "token_str": name, "is_control": true}),
        );
    }
    while special.len() < 32 {
        let rank = special.len();
        special.push(serde_json::json!({"rank": rank, "token_str": format!("<SPECIAL_{rank}>"), "is_control": true}));
    }
    for (name, is_control) in [
        ("[ARGS]", true),
        ("[CALL_ID]", true),
        ("[THINK]", false),
        ("[/THINK]", false),
        ("[MODEL_SETTINGS]", true),
        ("[/MODEL_SETTINGS]", true),
    ] {
        special.push(
            serde_json::json!({"rank": special.len(), "token_str": name, "is_control": is_control}),
        );
    }
    serde_json::json!({
        "config": {
            "pattern": PATTERN,
            "num_vocab_tokens": vocab.len() + SPECIALS as usize,
            "default_vocab_size": vocab.len() + SPECIALS as usize,
            "default_num_special_tokens": SPECIALS,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": false, "default": null},
        },
    })
}

/// Deterministic pseudo random numbers for property-style tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}
