//! The tokenizer as the server sees it: chat request in, prompt tokens out,
//! and generated tokens split into reasoning, text and tool calls.
//!
//! [`TekkenCodec`] is the real one (`tekken.json`, prompt format v15).
//! [`ToyCodec`] needs no file and exists for tests.

use std::sync::Arc;

use crate::shape::{MaskSource, OutputTokens};
use moe_tokenizer::{
    ChatRequest, ContentPart, EncodedPrompt, Message, OutputEvent, OutputParser, PromptFormat,
    ReasoningEffort, ResponseFormat, Tekken,
};

/// Why a request could not be encoded or output could not be parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// The conversation is not valid for the prompt format (HTTP 400).
    Invalid(String),
    /// The request uses something that is not implemented (HTTP 400).
    Unsupported(String),
    /// Anything else (HTTP 500).
    Internal(String),
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodecError::Invalid(m) | CodecError::Unsupported(m) | CodecError::Internal(m) => {
                f.write_str(m)
            }
        }
    }
}

impl std::error::Error for CodecError {}

impl From<moe_tokenizer::Error> for CodecError {
    fn from(error: moe_tokenizer::Error) -> Self {
        match error {
            moe_tokenizer::Error::InvalidRequest(m) => CodecError::Invalid(m),
            moe_tokenizer::Error::Unsupported(m) => {
                CodecError::Unsupported(format!("{m} is not supported yet"))
            }
            other => CodecError::Internal(other.to_string()),
        }
    }
}

/// Splits generated tokens into [`OutputEvent`]s.
pub trait OutputSplitter: Send {
    /// Feeds one token and appends the events that became certain.
    fn push(&mut self, id: u32, events: &mut Vec<OutputEvent>) -> Result<(), CodecError>;
    /// Ends the output: flushes held-back text and closes an open call.
    fn finish(&mut self, events: &mut Vec<OutputEvent>);
    /// `true` while inside a reasoning block.
    fn in_thinking(&self) -> bool;
}

/// Prompt building and output parsing for one model.
pub trait ChatCodec: Send + Sync + 'static {
    /// Encodes a chat request into prompt tokens.
    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError>;
    /// A parser for the tokens generated after a prompt.
    fn splitter(&self, start_in_thinking: bool) -> Box<dyn OutputSplitter + '_>;
    /// The bytes of a token, for `logprobs`; `None` for control tokens and
    /// unknown ids.
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>>;
    /// Names of the reasoning efforts the model accepts.
    fn reasoning_efforts(&self) -> Vec<String>;
    /// The reasoning effort used when a request sets none.
    fn default_reasoning_effort(&self) -> Option<String>;
    /// The token the answer to `prompt`, the encoded `request`, most likely begins with, if one is
    /// that likely: the marker that opens the reasoning. It is only a guess for the engine to
    /// check. The default is `None`.
    fn opening(&self, request: &ChatRequest, prompt: &EncodedPrompt) -> Option<u32> {
        let _ = (request, prompt);
        None
    }
    /// Encodes plain text (no prompt format, no control tokens), for the
    /// request field `prediction`. `Ok(None)`: the codec cannot, and the
    /// prediction is reported as ignored. The default is `Ok(None)`.
    fn encode_text(&self, text: &str) -> Result<Option<Vec<u32>>, CodecError> {
        let _ = text;
        Ok(None)
    }
    /// The tokens the form of an output depends on; `None` (the default): no output can be
    /// held to a form.
    fn output_tokens(&self) -> Option<OutputTokens> {
        None
    }
    /// The text token with exactly these bytes.
    fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        let _ = bytes;
        None
    }
    /// Makes the masks for JSON; `None` (the default): there are none, and requests that need
    /// them are refused.
    fn masks(&self) -> Option<&dyn MaskSource> {
        None
    }
}

/// The real codec: a tekken tokenizer with prompt format v15.
pub struct TekkenCodec {
    tokenizer: Tekken,
    masks: Option<(OutputTokens, Arc<dyn MaskSource>)>,
}

impl std::fmt::Debug for TekkenCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TekkenCodec")
            .field("tokenizer", &self.tokenizer)
            .field("masks", &self.masks.is_some())
            .finish()
    }
}

impl TekkenCodec {
    /// Wraps a loaded tokenizer; fails if it is not usable for format v15.
    pub fn new(tokenizer: Tekken) -> Result<Self, CodecError> {
        PromptFormat::new(&tokenizer).map_err(|e| CodecError::Internal(e.to_string()))?;
        Ok(TekkenCodec {
            tokenizer,
            masks: None,
        })
    }

    /// With masks for JSON over the tokens of this tokenizer.
    pub fn with_masks(mut self, masks: Arc<dyn MaskSource>) -> Result<Self, CodecError> {
        let control = *self.format()?.control_tokens();
        let mut text = vec![0u64; self.tokenizer.vocab_size().div_ceil(64) as usize];
        for id in self.tokenizer.num_special_tokens()..self.tokenizer.vocab_size() {
            text[id as usize / 64] |= 1 << (id % 64);
        }
        let tokens = OutputTokens {
            text: text.into(),
            think: control.begin_think.zip(control.end_think),
            tool_calls: control.tool_calls,
            args: control.args,
        };
        self.masks = Some((tokens, masks));
        Ok(self)
    }

    /// Loads `tekken.json` from a file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, CodecError> {
        let tokenizer = Tekken::from_file(path).map_err(|e| CodecError::Internal(e.to_string()))?;
        Self::new(tokenizer)
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Tekken {
        &self.tokenizer
    }

    fn format(&self) -> Result<PromptFormat<'_>, CodecError> {
        PromptFormat::new(&self.tokenizer).map_err(|e| CodecError::Internal(e.to_string()))
    }
}

struct TekkenSplitter<'a> {
    /// `None` only if the format could not be built, which `new` rules out.
    parser: Option<OutputParser<'a>>,
}

impl OutputSplitter for TekkenSplitter<'_> {
    fn push(&mut self, id: u32, events: &mut Vec<OutputEvent>) -> Result<(), CodecError> {
        match &mut self.parser {
            Some(parser) => parser.push(id, events).map_err(CodecError::from),
            None => Err(CodecError::Internal("no output parser".to_owned())),
        }
    }

    fn finish(&mut self, events: &mut Vec<OutputEvent>) {
        if let Some(parser) = &mut self.parser {
            parser.finish(events);
        }
    }

    fn in_thinking(&self) -> bool {
        self.parser.as_ref().is_some_and(OutputParser::in_thinking)
    }
}

impl ChatCodec for TekkenCodec {
    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError> {
        Ok(self.format()?.encode_chat(request)?)
    }

    fn opening(&self, request: &ChatRequest, prompt: &EncodedPrompt) -> Option<u32> {
        let default = || self.format().ok()?.default_reasoning_effort();
        let effort = request.reasoning_effort.or_else(default)?;
        if prompt.continues_assistant || effort == ReasoningEffort::None {
            return None;
        }
        self.tokenizer.special_id("[THINK]")
    }

    fn encode_text(&self, text: &str) -> Result<Option<Vec<u32>>, CodecError> {
        Ok(Some(self.tokenizer.encode(text)?))
    }

    fn splitter(&self, start_in_thinking: bool) -> Box<dyn OutputSplitter + '_> {
        let parser = self
            .format()
            .ok()
            .map(|format| format.output_parser().start_in_thinking(start_in_thinking));
        Box::new(TekkenSplitter { parser })
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if self.tokenizer.is_special(id) {
            return None;
        }
        self.tokenizer.token_bytes(id).map(<[u8]>::to_vec)
    }

    fn output_tokens(&self) -> Option<OutputTokens> {
        self.masks.as_ref().map(|(tokens, _)| tokens.clone())
    }

    fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        self.tokenizer.token_id(bytes)
    }

    fn masks(&self) -> Option<&dyn MaskSource> {
        self.masks.as_ref().map(|(_, masks)| masks.as_ref())
    }

    fn reasoning_efforts(&self) -> Vec<String> {
        self.format()
            .map(|format| {
                format
                    .reasoning_efforts()
                    .into_iter()
                    .map(|effort| effort.as_str().to_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    fn default_reasoning_effort(&self) -> Option<String> {
        self.format()
            .ok()
            .and_then(|format| format.default_reasoning_effort())
            .map(|effort| effort.as_str().to_owned())
    }
}

/// A tokenizer for tests that needs no file: one token per byte plus a few
/// control tokens. The prompt layout loosely follows format v15; it is not
/// meant to be fed to a real model.
#[derive(Clone, Copy, Debug, Default)]
pub struct ToyCodec;

impl ToyCodec {
    /// Start of the prompt.
    pub const BOS: u32 = 1;
    /// End of an assistant turn.
    pub const EOS: u32 = 2;
    /// Start of a user message.
    pub const INST: u32 = 3;
    /// End of a user message.
    pub const END_INST: u32 = 4;
    /// Start of a system message.
    pub const SYSTEM: u32 = 5;
    /// End of a system message.
    pub const END_SYSTEM: u32 = 6;
    /// Start of the tool list.
    pub const TOOLS: u32 = 7;
    /// End of the tool list.
    pub const END_TOOLS: u32 = 8;
    /// Start of a tool result.
    pub const RESULTS: u32 = 9;
    /// End of a tool result.
    pub const END_RESULTS: u32 = 10;
    /// Start of a tool call (the name follows).
    pub const TOOL_CALLS: u32 = 11;
    /// Start of the arguments of a tool call.
    pub const ARGS: u32 = 12;
    /// Start of reasoning.
    pub const THINK: u32 = 13;
    /// End of reasoning.
    pub const END_THINK: u32 = 14;
    /// Start of the model settings.
    pub const SETTINGS: u32 = 15;
    /// End of the model settings.
    pub const END_SETTINGS: u32 = 16;
    /// First place of a picture without a number.
    pub const IMAGE: u32 = 1 << 20;
    /// Token id of byte 0; byte `b` is `BYTE_BASE + b`.
    pub const BYTE_BASE: u32 = 256;

    /// The tokens of a text: one per byte.
    pub fn text(text: &str) -> Vec<u32> {
        text.bytes()
            .map(|b| Self::BYTE_BASE + u32::from(b))
            .collect()
    }

    /// Decodes tokens back to text, writing control tokens as `<n>`.
    pub fn render(tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            match id.checked_sub(Self::BYTE_BASE).map(u8::try_from) {
                Some(Ok(byte)) => bytes.push(byte),
                _ => bytes.extend_from_slice(format!("<{id}>").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn push_text(tokens: &mut Vec<u32>, text: &str) {
        tokens.extend(text.bytes().map(|b| Self::BYTE_BASE + u32::from(b)));
    }

    fn push_parts(tokens: &mut Vec<u32>, parts: &[ContentPart]) -> Result<bool, CodecError> {
        let mut open_thinking = false;
        for part in parts {
            open_thinking = false;
            match part {
                ContentPart::Text(text) => Self::push_text(tokens, text),
                ContentPart::Thinking { text, closed } => {
                    tokens.push(Self::THINK);
                    Self::push_text(tokens, text);
                    if *closed {
                        tokens.push(Self::END_THINK);
                    } else {
                        open_thinking = true;
                    }
                }
                ContentPart::Image(image) => {
                    let first = image.first.unwrap_or(Self::IMAGE);
                    tokens.extend(first..first + image.cols * image.rows);
                }
                _ => {
                    return Err(CodecError::Unsupported(
                        "this kind of content part is not supported".to_owned(),
                    ));
                }
            }
        }
        Ok(open_thinking)
    }
}

impl ChatCodec for ToyCodec {
    fn opening(&self, request: &ChatRequest, prompt: &EncodedPrompt) -> Option<u32> {
        (!prompt.continues_assistant && request.reasoning_effort != Some(ReasoningEffort::None))
            .then_some(Self::THINK)
    }

    fn encode_text(&self, text: &str) -> Result<Option<Vec<u32>>, CodecError> {
        Ok(Some(Self::text(text)))
    }

    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError> {
        if request.messages.is_empty() {
            return Err(CodecError::Invalid(
                "conversation must have at least one message".to_owned(),
            ));
        }
        let effort = match request.reasoning_effort {
            Some(effort) => effort.as_str().to_owned(),
            None => "high".to_owned(),
        };
        if !self.reasoning_efforts().contains(&effort) {
            return Err(CodecError::Invalid(format!(
                "reasoning_effort {effort:?} is not supported for this model"
            )));
        }
        let mut tokens = vec![Self::BOS];
        let mut continues_assistant = false;
        let mut ends_in_thinking = false;
        let mut seen_user = false;
        let last = request.messages.len() - 1;
        for (index, message) in request.messages.iter().enumerate() {
            match message {
                Message::System { content } => {
                    tokens.push(Self::SYSTEM);
                    Self::push_text(&mut tokens, content);
                    tokens.push(Self::END_SYSTEM);
                }
                Message::User { content } => {
                    if !seen_user {
                        seen_user = true;
                        if !request.tools.is_empty() {
                            tokens.push(Self::TOOLS);
                            for tool in &request.tools {
                                Self::push_text(&mut tokens, &tool.name);
                                Self::push_text(&mut tokens, &tool.parameters);
                            }
                            tokens.push(Self::END_TOOLS);
                        }
                        tokens.push(Self::SETTINGS);
                        Self::push_text(&mut tokens, &effort);
                        match &request.response_format {
                            ResponseFormat::Text => {}
                            ResponseFormat::JsonObject => Self::push_text(&mut tokens, " json"),
                            ResponseFormat::JsonSchema(schema) => {
                                Self::push_text(&mut tokens, schema);
                            }
                        }
                        tokens.push(Self::END_SETTINGS);
                    }
                    tokens.push(Self::INST);
                    Self::push_parts(&mut tokens, content)?;
                    tokens.push(Self::END_INST);
                }
                Message::Assistant {
                    content,
                    tool_calls,
                    prefix,
                } => {
                    let open_thinking = Self::push_parts(&mut tokens, content)?;
                    for call in tool_calls {
                        tokens.push(Self::TOOL_CALLS);
                        Self::push_text(&mut tokens, &call.name);
                        tokens.push(Self::ARGS);
                        Self::push_text(&mut tokens, &call.arguments);
                    }
                    let is_prefix = index == last && (*prefix || request.continue_final_message);
                    if is_prefix {
                        continues_assistant = true;
                        ends_in_thinking = open_thinking;
                    } else if index == last {
                        return Err(CodecError::Invalid(
                            "the last message must be a user or tool message, or an assistant message with prefix"
                                .to_owned(),
                        ));
                    } else {
                        tokens.push(Self::EOS);
                    }
                }
                Message::Tool { content, .. } => {
                    tokens.push(Self::RESULTS);
                    Self::push_parts(&mut tokens, content)?;
                    tokens.push(Self::END_RESULTS);
                }
            }
        }
        Ok(EncodedPrompt {
            tokens,
            continues_assistant,
            ends_in_thinking,
        })
    }

    fn splitter(&self, start_in_thinking: bool) -> Box<dyn OutputSplitter + '_> {
        Box::new(ToySplitter {
            state: if start_in_thinking {
                ToyState::Thinking
            } else {
                ToyState::Text
            },
            bytes: Vec::new(),
            call_index: None,
        })
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let byte = u8::try_from(id.checked_sub(Self::BYTE_BASE)?).ok()?;
        Some(vec![byte])
    }

    fn output_tokens(&self) -> Option<OutputTokens> {
        // The 256 bytes from `BYTE_BASE` on.
        let word = Self::BYTE_BASE as usize / 64;
        let text: Vec<u64> = (0..word + 4)
            .map(|w| if w < word { 0 } else { u64::MAX })
            .collect();
        Some(OutputTokens {
            text: text.into(),
            think: Some((Self::THINK, Self::END_THINK)),
            tool_calls: Self::TOOL_CALLS,
            args: Self::ARGS,
        })
    }

    fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        match bytes {
            [byte] => Some(Self::BYTE_BASE + u32::from(*byte)),
            _ => None,
        }
    }

    fn reasoning_efforts(&self) -> Vec<String> {
        vec!["low".to_owned(), "high".to_owned(), "max".to_owned()]
    }

    fn default_reasoning_effort(&self) -> Option<String> {
        Some("high".to_owned())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToyState {
    Text,
    Thinking,
    ToolName,
    ToolArguments,
    Done,
}

struct ToySplitter {
    state: ToyState,
    /// Bytes of the current run that are not emitted yet.
    bytes: Vec<u8>,
    call_index: Option<usize>,
}

impl ToySplitter {
    /// Emits the held bytes; with `all` also an incomplete character.
    fn emit(&mut self, all: bool, events: &mut Vec<OutputEvent>) {
        if self.state == ToyState::ToolName {
            // The name is emitted as a whole when `[ARGS]` arrives.
            return;
        }
        let keep = if all {
            0
        } else {
            match std::str::from_utf8(&self.bytes) {
                Ok(_) => 0,
                Err(e) if e.error_len().is_none() => self.bytes.len() - e.valid_up_to(),
                Err(_) => 0,
            }
        };
        let cut = self.bytes.len() - keep;
        if cut == 0 {
            return;
        }
        let text = String::from_utf8_lossy(&self.bytes[..cut]).into_owned();
        self.bytes.drain(..cut);
        match self.state {
            ToyState::Text => events.push(OutputEvent::Text(text)),
            ToyState::Thinking => events.push(OutputEvent::Thinking(text)),
            ToyState::ToolArguments => {
                if let Some(index) = self.call_index {
                    events.push(OutputEvent::ToolCallArguments { index, delta: text });
                }
            }
            ToyState::ToolName | ToyState::Done => {}
        }
    }

    fn start_call(&mut self, events: &mut Vec<OutputEvent>) {
        let name = String::from_utf8_lossy(&self.bytes).into_owned();
        self.bytes.clear();
        let index = self.call_index.map_or(0, |index| index + 1);
        self.call_index = Some(index);
        events.push(OutputEvent::ToolCallStart { index, name });
    }

    /// As the real parser: a name without `[ARGS]` is a call without arguments.
    fn close_call(&mut self, events: &mut Vec<OutputEvent>) {
        if self.state == ToyState::ToolName {
            self.start_call(events);
        }
        if matches!(self.state, ToyState::ToolName | ToyState::ToolArguments)
            && let Some(index) = self.call_index
        {
            events.push(OutputEvent::ToolCallEnd { index });
        }
    }
}

impl OutputSplitter for ToySplitter {
    fn push(&mut self, id: u32, events: &mut Vec<OutputEvent>) -> Result<(), CodecError> {
        if self.state == ToyState::Done {
            return Ok(());
        }
        match id {
            ToyCodec::EOS => {
                self.emit(true, events);
                self.close_call(events);
                self.state = ToyState::Done;
                events.push(OutputEvent::End);
            }
            ToyCodec::THINK => {
                self.emit(true, events);
                self.close_call(events);
                self.state = ToyState::Thinking;
            }
            ToyCodec::END_THINK => {
                self.emit(true, events);
                if self.state == ToyState::Thinking {
                    self.state = ToyState::Text;
                }
            }
            ToyCodec::TOOL_CALLS => {
                self.emit(true, events);
                self.close_call(events);
                self.state = ToyState::ToolName;
            }
            ToyCodec::ARGS => {
                if self.state == ToyState::ToolName {
                    self.start_call(events);
                    self.state = ToyState::ToolArguments;
                }
            }
            _ => {
                if let Some(Ok(byte)) = id.checked_sub(ToyCodec::BYTE_BASE).map(u8::try_from) {
                    self.bytes.push(byte);
                    self.emit(false, events);
                } else if id >= ToyCodec::BYTE_BASE + 256 {
                    return Err(CodecError::Internal(format!(
                        "token id {id} is not in the vocabulary"
                    )));
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, events: &mut Vec<OutputEvent>) {
        if self.state == ToyState::Done {
            return;
        }
        self.emit(true, events);
        self.close_call(events);
        self.state = ToyState::Done;
    }

    fn in_thinking(&self) -> bool {
        self.state == ToyState::Thinking
    }
}
