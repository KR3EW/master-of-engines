//! The corpus tokenized with a tekken tokenizer file (feature `tekken`).

use std::path::Path;

use moe_tokenizer::{ChatRequest, ContentPart, Message, PromptFormat, Tekken, ToolCall};

use crate::corpus::{CorpusText, Tokenizer, sha256_hex};
use crate::error::{Error, Result};

/// A tekken tokenizer as a [`Tokenizer`] of the corpus.
///
/// Texts are encoded as plain text. With `bos` the begin-of-sequence token is put in front
/// of every text, which is how a model sees the start of a conversation. With the chat
/// template ([`TekkenTokenizer::with_chat_template`]) the chats of the corpus are encoded the
/// way the model sees a conversation: prompt format v15 with its control tokens (see
/// [`encode_chat_v15`]). The identifier names the tokenizer version, the hash of the tokenizer
/// file, the BOS setting and the chat template, so two results only claim the same tokens if
/// all of them agree.
pub struct TekkenTokenizer {
    tekken: Tekken,
    file_sha256: String,
    bos: Option<u32>,
    chat_template: bool,
}

impl TekkenTokenizer {
    /// Loads `tekken.json` (or any tekken tokenizer file).
    pub fn from_file(path: &Path, bos: bool) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::io("reading the tokenizer file", e))?;
        let tekken = Tekken::from_slice(&bytes)
            .map_err(|e| Error::Corpus(format!("tokenizer file: {e}")))?;
        let bos = if bos {
            Some(tekken.bos_id().ok_or_else(|| {
                Error::Corpus("the tokenizer has no begin-of-sequence token".into())
            })?)
        } else {
            None
        };
        Ok(TekkenTokenizer {
            tekken,
            file_sha256: sha256_hex(&bytes),
            bos,
            chat_template: false,
        })
    }

    /// Encodes chats with the prompt format v15 instead of the neutral transcript. Fails if
    /// the tokenizer file does not describe that format.
    pub fn with_chat_template(mut self, on: bool) -> Result<Self> {
        if on {
            PromptFormat::new(&self.tekken)
                .map_err(|e| Error::Corpus(format!("chat template: {e}")))?;
        }
        self.chat_template = on;
        Ok(self)
    }

    /// Size of the vocabulary.
    pub fn vocab(&self) -> usize {
        self.tekken.vocab_size() as usize
    }

    /// The tokenizer itself, e.g. to map token IDs to text for the HTTP comparison.
    pub fn tekken(&self) -> &Tekken {
        &self.tekken
    }
}

impl Tokenizer for TekkenTokenizer {
    fn id(&self) -> String {
        let mut id = format!(
            "tekken-{}:{}:bos={}",
            self.tekken.version(),
            self.file_sha256,
            self.bos.is_some()
        );
        if self.chat_template {
            id.push_str(":chat=v15");
        }
        id
    }

    fn encode(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        let mut tokens: Vec<u32> = self.bos.into_iter().collect();
        self.tekken
            .encode_into(text, &mut tokens)
            .map_err(|e| e.to_string())?;
        Ok(tokens)
    }

    fn encode_text(&self, text: &CorpusText) -> std::result::Result<Vec<u32>, String> {
        if self.chat_template && text.format == "chat" {
            let format = PromptFormat::new(&self.tekken).map_err(|e| e.to_string())?;
            encode_chat_v15(&format, &text.content)
        } else {
            self.encode(&text.plain_text().map_err(|e| e.to_string())?)
        }
    }
}

fn string_field<'a>(value: &'a serde_json::Value, name: &str) -> Option<&'a str> {
    value.get(name).and_then(|v| v.as_str())
}

/// Encodes a chat document of the corpus (`{"messages": [{"role", "content", "tool_calls"?,
/// "tool_call_id"?}, ...]}`) with the prompt format v15.
///
/// The conversation is encoded as the model sees a conversation in progress: begin-of-sequence
/// token, system text, model settings (the default reasoning effort of the tokenizer file),
/// `[INST]` turns, assistant turns with their tool calls, tool results. A conversation that
/// ends with an assistant turn is a finished exchange: the turn is encoded as the start of an
/// answer and closed with the end-of-sequence token, which is what the format writes after
/// every earlier assistant turn. Tool arguments are written in the canonical JSON form of the
/// format.
pub fn encode_chat_v15(
    format: &PromptFormat<'_>,
    json: &str,
) -> std::result::Result<Vec<u32>, String> {
    let document: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let messages = document
        .get("messages")
        .and_then(|m| m.as_array())
        .ok_or("chat document has no array `messages`")?;
    let mut request = ChatRequest::default();
    for message in messages {
        let role = string_field(message, "role").ok_or("chat message has no string `role`")?;
        let content = string_field(message, "content").unwrap_or("");
        request.messages.push(match role {
            "system" => Message::system(content),
            "user" => Message::user(content),
            "tool" => Message::tool(
                string_field(message, "tool_call_id")
                    .ok_or("tool message has no `tool_call_id`")?,
                content,
            ),
            "assistant" => {
                let mut tool_calls = Vec::new();
                if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
                    for call in calls {
                        let arguments = match call.get("arguments") {
                            Some(serde_json::Value::String(text)) => text.clone(),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        tool_calls.push(ToolCall {
                            id: string_field(call, "id")
                                .ok_or("tool call has no `id`")?
                                .to_string(),
                            name: string_field(call, "name")
                                .ok_or("tool call has no `name`")?
                                .to_string(),
                            arguments,
                        });
                    }
                }
                Message::Assistant {
                    content: if content.is_empty() {
                        Vec::new()
                    } else {
                        vec![ContentPart::Text(content.to_string())]
                    },
                    tool_calls,
                    prefix: false,
                }
            }
            other => return Err(format!("unknown chat role `{other}`")),
        });
    }
    let finished = match request.messages.last_mut() {
        Some(Message::Assistant { prefix, .. }) => {
            *prefix = true;
            true
        }
        _ => false,
    };
    let mut tokens = format
        .encode_chat(&request)
        .map_err(|e| e.to_string())?
        .tokens;
    if finished {
        tokens.push(format.control_tokens().eos);
    }
    Ok(tokens)
}
