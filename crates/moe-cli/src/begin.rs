//! `moe serve --read-first`: beginnings of chats that are read before the server opens.
//!
//! Every chat of a client starts with the same system prompt and the same tools, often many
//! thousand tokens, and the first chat after a start waits until they are read. Here they are
//! read once at the start, through the engine like any request: its prompt leaves a checkpoint
//! behind the start of the user message, and a later chat with the same beginning is copied
//! from there. Nothing else changes, so an answer has the tokens it has without this.

use std::path::{Path, PathBuf};
use std::time::Instant;

use moe_engine::{Engine, Finish, Request};
use moe_server::api::{ParseContext, RawBody};
use moe_server::{Capabilities, ChatCodec, Defaults};
use serde_json::{Value, json};

/// Largest number of files.
pub const MOST: usize = 8;

/// The beginning of a chat, as the body of a request for it.
#[derive(Debug)]
pub struct Beginning {
    file: PathBuf,
    body: Value,
}

impl Beginning {
    /// Reads a file: with the ending `.json` the body of a chat request (`messages`, `tools`,
    /// `reasoning_effort`), otherwise the text of a system prompt.
    pub fn open(file: &Path) -> Result<Beginning, String> {
        let error = |e: String| format!("--read-first {}: {e}", file.display());
        let text = std::fs::read_to_string(file).map_err(|e| error(e.to_string()))?;
        let is_json = file
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let body = if is_json {
            from_request(&text)
        } else if text.trim().is_empty() {
            Err("the file is empty".into())
        } else {
            Ok(json!({"messages": [{"role": "system", "content": text}, user()]}))
        };
        Ok(Beginning {
            file: file.to_owned(),
            body: body.map_err(error)?,
        })
    }

    /// The prompt, as the server builds it for a chat with this beginning.
    pub fn prompt(&self, codec: &dyn ChatCodec) -> Result<Vec<u32>, String> {
        let raw = RawBody::parse(self.body.to_string().as_bytes()).map_err(|e| e.message)?;
        let params = raw
            .into_params(&ParseContext {
                background: false,
                priority: false,
                capabilities: Capabilities {
                    grammar: false,
                    logprobs: false,
                    max_top_logprobs: 0,
                    pictures: None,
                },
                reasoning_efforts: &codec.reasoning_efforts(),
                default_reasoning_effort: codec.default_reasoning_effort().as_deref(),
                defaults: &Defaults {
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    min_p: None,
                    max_tokens: None,
                    reasoning_effort: None,
                },
            })
            .map_err(|e| e.message)?;
        let encoded = codec.encode_chat(&params.chat).map_err(|e| e.to_string())?;
        Ok(encoded.tokens)
    }
}

/// Stands for whatever the user will write.
fn user() -> Value {
    json!({"role": "user", "content": "."})
}

fn from_request(text: &str) -> Result<Value, String> {
    let given: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut messages = match given.get("messages") {
        None => Vec::new(),
        Some(Value::Array(list)) => list.clone(),
        Some(_) => return Err("`messages` must be a list".into()),
    };
    if messages.is_empty() && given.get("tools").is_none() {
        return Err("neither `messages` nor `tools`".into());
    }
    if messages.last().is_none_or(|m| m["role"] != "user") {
        messages.push(user());
    }
    // Only what is part of the prompt.
    let mut body = json!({"messages": messages});
    for name in ["tools", "tool_choice", "reasoning_effort"] {
        if let Some(value) = given.get(name) {
            body[name] = value.clone();
        }
    }
    Ok(body)
}

/// Reads the beginnings one after the other. What cannot be read is logged and left out: the
/// server starts all the same. The log names files and numbers, no text.
pub fn read(engine: &Engine, codec: &dyn ChatCodec, list: &[Beginning], log: impl Fn(&Value)) {
    for b in list {
        let started = Instant::now();
        let result = b.prompt(codec).and_then(|prompt| {
            let tokens = prompt.len();
            let answer = engine
                .generate(Request {
                    common: true,
                    ..Request::new(prompt, 1)
                })
                .map_err(|e| e.to_string())?
                .collect()
                .ok_or("the engine has stopped")?;
            match answer.1.finish {
                Finish::Error(e) => Err(e),
                _ => Ok((tokens, answer.1.cached_tokens)),
            }
        });
        let seconds = started.elapsed().as_secs_f64();
        log(&match result {
            Ok((tokens, cached)) => json!({"event": "read_first", "file": b.file,
                "prompt_tokens": tokens, "cached_tokens": cached, "seconds": seconds}),
            Err(why) => json!({"event": "read_first_failed", "file": b.file, "reason": why,
                "message": "The server starts without it."}),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_engine::{EngineConfig, ExactReuse, SamplerParams};
    use moe_ref::{RefBackend, RefModel, WeightMode};
    use moe_server::TekkenCodec;

    fn file(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("moe-read-first-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn a_file_is_a_system_prompt_or_a_request() {
        let text = Beginning::open(&file("a.txt", "{\"not\": json")).unwrap();
        assert_eq!(text.body["messages"][0]["content"], "{\"not\": json");
        assert_eq!(text.body["messages"][1]["role"], "user");
        let asked = r#"{"model": "m", "temperature": 7, "tools": [{"type": "function",
            "function": {"name": "f"}}], "messages": [{"role": "user", "content": "hi"}]}"#;
        let body = Beginning::open(&file("b.json", asked)).unwrap().body;
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["tools"][0]["function"]["name"], "f");
        assert!(body.get("model").is_none() && body.get("temperature").is_none());
        for (name, text) in [
            ("c.txt", "  \n"),
            ("d.json", "plain text"),
            ("e.json", "{}"),
            ("f.json", r#"{"messages": 3}"#),
        ] {
            let e = Beginning::open(&file(name, text)).unwrap_err();
            assert!(e.contains("--read-first") && e.contains(name), "{e}");
        }
        assert!(Beginning::open(Path::new("/nonexistent/x.txt")).is_err());
    }

    /// On the tiny model: chats with the beginning, with half of it and without it have the
    /// tokens of an engine that read nothing first, and only the first kind is reused whole.
    #[test]
    fn answers_do_not_depend_on_what_was_read_first() {
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from) else {
            eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let codec = TekkenCodec::from_file(dir.join("tekken.json")).unwrap();
        let id = |name: &&str| codec.tokenizer().special_id(name);
        let engine = |separate| {
            let config = EngineConfig {
                eos: codec.tokenizer().eos_id().into_iter().collect(),
                max_held: 4,
                exact_reuse: Some(ExactReuse {
                    step: 4,
                    min: 32,
                    native: false,
                    parts: ["[INST]", "[AVAILABLE_TOOLS]"]
                        .iter()
                        .filter_map(id)
                        .collect(),
                    grid: 4096,
                    slack: 8,
                }),
                separate_keys: separate,
                ..EngineConfig::default()
            };
            let model = RefModel::load(&dir, WeightMode::Fp8).unwrap();
            Engine::start(RefBackend::new(model), config).unwrap()
        };
        let system = "You are a careful assistant of a small library. ".repeat(6);
        let tools = json!([{"type": "function", "function": {"name": "find_book",
            "description": "Finds a book by its title.", "parameters": {"type": "object",
            "properties": {"title": {"type": "string"}}}}}]);
        let first = json!({"messages": [{"role": "system", "content": system}], "tools": tools});
        let first = Beginning::open(&file("first.json", &first.to_string())).unwrap();
        let chat = |system: &str, tools: Option<&Value>, text: &str| {
            let mut body = json!({"messages": [{"role": "system", "content": system},
                {"role": "user", "content": text}]});
            if let Some(t) = tools {
                body["tools"] = t.clone();
            }
            let b = Beginning::open(&file("chat.json", &body.to_string())).unwrap();
            b.prompt(&codec).unwrap()
        };
        let half = &system[..system.len() / 2];
        let prompts = [
            chat(&system, Some(&tools), "Where is the atlas?"),
            chat(
                &system,
                Some(&tools),
                "And a longer question about two other books.",
            ),
            chat(&system, None, "Without tools."),
            chat(half, Some(&tools), "Half of the text."),
        ];
        let (cold, warm) = (engine(false), engine(false));
        let logged = std::cell::RefCell::new(Vec::new());
        read(&warm, &codec, std::slice::from_ref(&first), |l| {
            logged.borrow_mut().push(l.clone());
        });
        // With separate keys it is there for every key.
        let apart = engine(true);
        read(&apart, &codec, std::slice::from_ref(&first), |_| {});
        let logged = logged.into_inner();
        assert_eq!(logged.len(), 1);
        assert_eq!(logged[0]["event"], "read_first", "{logged:?}");
        assert!(
            !logged[0].to_string().contains("library"),
            "no text in the log"
        );
        let shared = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        let beginning = first.prompt(&codec).unwrap();
        for (n, prompt) in prompts.iter().enumerate() {
            for temperature in [0.0, 0.8] {
                let request = || Request {
                    seed: Some(7 + n as u64),
                    sampler: SamplerParams {
                        temperature,
                        ..SamplerParams::default()
                    },
                    ..Request::new(prompt.clone(), 12)
                };
                let a = cold.generate(request()).unwrap().collect().unwrap();
                let b = warm.generate(request()).unwrap().collect().unwrap();
                assert_eq!(a.0, b.0, "prompt {n}, temperature {temperature}");
                let keyed = Request {
                    cache_key: Some(n as u64),
                    ..request()
                };
                let c = apart.generate(keyed).unwrap().collect().unwrap();
                assert_eq!(a.0, c.0, "prompt {n}, temperature {temperature}");
                if temperature == 0.0 && n < 2 {
                    // All but the last group of four in front of the user's words.
                    let common = shared(&beginning, prompt);
                    let cached = b.1.cached_tokens as usize;
                    assert!(cached + 4 > common, "{cached} of {common} reused");
                    let cached = c.1.cached_tokens as usize;
                    assert!(cached + 4 > common, "{cached} of {common} reused by a key");
                    assert!(n > 0 || a.1.cached_tokens == 0, "the first cold read");
                }
            }
        }
    }
}
