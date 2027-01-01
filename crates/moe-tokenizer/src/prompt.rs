//! The Mistral prompt format v15 (Mistral 5): from a chat request to tokens.
//!
//! Layout of an encoded conversation (line breaks only for reading):
//!
//! ```text
//! <s>[SYSTEM_PROMPT]system text[/SYSTEM_PROMPT]
//! [AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//! [INST]user text[/INST]
//! [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{"arg": 1}</s>
//! [TOOL_RESULTS]result[/TOOL_RESULTS]
//! ```
//!
//! The tool list and the model settings are written once, directly in front
//! of the first user message. Text between the control tokens is encoded as
//! ordinary text, so a user cannot inject control tokens by typing them.
//!
//! Requests are normalized and validated like `mistral-common` does in its
//! default mode: neighbouring messages of one role are merged, tool results
//! are ordered like the calls they answer, and malformed conversations are
//! rejected with [`Error::InvalidRequest`].

use std::collections::{HashMap, HashSet};

use crate::error::{Error, Result};
use crate::parser::OutputParser;
use crate::pyjson::{self, Value};
use crate::tekken::{ModelSettingsSpec, Tekken};

/// Text put between the contents of merged messages of one role.
const MESSAGE_SEPARATOR: &str = "\n\n";

/// How much the model should reason before it answers.
///
/// The tokenizer file lists the values a model accepts and the default; for
/// Mistral 5 Nano these are `low`, `high` (default) and `max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    /// `none`
    None,
    /// `minimal`
    Minimal,
    /// `low`
    Low,
    /// `medium`
    Medium,
    /// `high`
    High,
    /// `xhigh`
    XHigh,
    /// `max`
    Max,
}

impl ReasoningEffort {
    /// The name used in requests and in `[MODEL_SETTINGS]`.
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::Max => "max",
        }
    }

    /// Parses a name as written in requests; `None` for unknown names.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "none" => ReasoningEffort::None,
            "minimal" => ReasoningEffort::Minimal,
            "low" => ReasoningEffort::Low,
            "medium" => ReasoningEffort::Medium,
            "high" => ReasoningEffort::High,
            "xhigh" => ReasoningEffort::XHigh,
            "max" => ReasoningEffort::Max,
            _ => return None,
        })
    }
}

/// A function the model may call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tool {
    /// Function name: 1 to 64 characters from `a-z`, `A-Z`, `0-9`, `_`, `-`.
    pub name: String,
    /// What the function does; may be empty.
    pub description: String,
    /// JSON Schema of the arguments as JSON text; must be a JSON object. Key
    /// order is preserved. The schema itself is not checked.
    pub parameters: String,
}

/// A function call made by the assistant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// Identifier that the matching tool result refers to. It pairs calls
    /// with results but is not written into the prompt.
    pub id: String,
    /// Name of the called function.
    pub name: String,
    /// Arguments as JSON text. Valid JSON is re-serialized in a canonical
    /// form; anything else is passed on as a JSON string. Empty means `{}`.
    pub arguments: String,
}

/// The tokens a picture takes in the prompt.
///
/// Written as `rows` rows of `cols` places, each row ended by `[IMG_BREAK]`, the last one by
/// `[IMG_END]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTokens {
    /// Number of the first place; the others count up from it, row by row. The numbers tell
    /// pictures apart and lie outside the vocabulary. `None` writes `[IMG]` at every place.
    pub first: Option<u32>,
    /// Places per row.
    pub cols: u32,
    /// Rows.
    pub rows: u32,
}

/// One part of a message.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentPart {
    /// Plain text.
    Text(String),
    /// Reasoning of the assistant, written as `[THINK]...[/THINK]`.
    Thinking {
        /// The reasoning text.
        text: String,
        /// `false` leaves the block open, to let the model continue it.
        closed: bool,
    },
    /// A picture, in user messages and tool results.
    Image(ImageTokens),
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    /// Instructions for the model.
    System {
        /// The system text.
        content: String,
    },
    /// Input of the user.
    User {
        /// Text and image parts, encoded one after the other.
        content: Vec<ContentPart>,
    },
    /// Output of the model, either from an earlier turn or as the start of
    /// the answer that the model should continue.
    Assistant {
        /// Text and thinking parts.
        content: Vec<ContentPart>,
        /// Function calls, written after the content.
        tool_calls: Vec<ToolCall>,
        /// `true` to let the model continue this message: no `</s>` is
        /// written. Only allowed on the last message.
        prefix: bool,
    },
    /// Result of a function call.
    Tool {
        /// [`ToolCall::id`] of the call this answers.
        tool_call_id: String,
        /// The result: text and image parts, encoded one after the other.
        content: Vec<ContentPart>,
    },
}

impl Message {
    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Message::System {
            content: content.into(),
        }
    }

    /// A user message with a single text part.
    pub fn user(content: impl Into<String>) -> Self {
        Message::User {
            content: vec![ContentPart::Text(content.into())],
        }
    }

    /// A finished assistant message with a single text part.
    pub fn assistant(content: impl Into<String>) -> Self {
        Message::Assistant {
            content: vec![ContentPart::Text(content.into())],
            tool_calls: Vec::new(),
            prefix: false,
        }
    }

    /// A finished assistant message that only calls tools.
    pub fn assistant_tool_calls(tool_calls: Vec<ToolCall>) -> Self {
        Message::Assistant {
            content: Vec::new(),
            tool_calls,
            prefix: false,
        }
    }

    /// A tool result with a single text part.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Message::Tool {
            tool_call_id: tool_call_id.into(),
            content: vec![ContentPart::Text(content.into())],
        }
    }

    fn role(&self) -> Role {
        match self {
            Message::System { .. } => Role::System,
            Message::User { .. } => Role::User,
            Message::Assistant { .. } => Role::Assistant,
            Message::Tool { .. } => Role::Tool,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Requested shape of the answer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    /// Free text (the default); nothing is added to the prompt.
    #[default]
    Text,
    /// Any JSON object or array.
    JsonObject,
    /// JSON that follows the given JSON Schema (JSON text of an object).
    JsonSchema(String),
}

/// A chat completion request.
///
/// ```
/// use moe_tokenizer::{ChatRequest, Message, ReasoningEffort};
///
/// let request = ChatRequest {
///     messages: vec![Message::system("Be brief."), Message::user("Why is the sky blue?")],
///     reasoning_effort: Some(ReasoningEffort::Low),
///     ..ChatRequest::default()
/// };
/// assert_eq!(request.messages.len(), 2);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatRequest {
    /// The conversation so far.
    pub messages: Vec<Message>,
    /// Functions the model may call.
    pub tools: Vec<Tool>,
    /// Reasoning effort; `None` uses the default of the tokenizer file.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Requested shape of the answer.
    pub response_format: ResponseFormat,
    /// Treat the last message, which must be an assistant message, as the
    /// start of the answer (same as setting its `prefix`).
    pub continue_final_message: bool,
}

/// Ids of the control tokens the prompt format uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlTokens {
    /// `<s>`
    pub bos: u32,
    /// `</s>`: ends an assistant message, and with it the generation.
    pub eos: u32,
    /// `[INST]`
    pub begin_inst: u32,
    /// `[/INST]`
    pub end_inst: u32,
    /// `[SYSTEM_PROMPT]`
    pub begin_system: u32,
    /// `[/SYSTEM_PROMPT]`
    pub end_system: u32,
    /// `[AVAILABLE_TOOLS]`
    pub begin_tools: u32,
    /// `[/AVAILABLE_TOOLS]`
    pub end_tools: u32,
    /// `[TOOL_RESULTS]`
    pub begin_tool_results: u32,
    /// `[/TOOL_RESULTS]`
    pub end_tool_results: u32,
    /// `[TOOL_CALLS]`
    pub tool_calls: u32,
    /// `[ARGS]`
    pub args: u32,
    /// `[MODEL_SETTINGS]`
    pub begin_model_settings: u32,
    /// `[/MODEL_SETTINGS]`
    pub end_model_settings: u32,
    /// `[THINK]`, if the tokenizer has it.
    pub begin_think: Option<u32>,
    /// `[/THINK]`, if the tokenizer has it.
    pub end_think: Option<u32>,
    /// `[CALL_ID]` of older formats; only recognised when parsing output.
    pub call_id: Option<u32>,
    /// `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`, if the tokenizer has them.
    pub image: Option<[u32; 3]>,
}

/// Tokens of an encoded request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedPrompt {
    /// The prompt; generation continues after the last token.
    pub tokens: Vec<u32>,
    /// `true` if the request ends with an assistant message that the model
    /// continues (`prefix`).
    pub continues_assistant: bool,
    /// `true` if the prompt ends inside an open `[THINK]` block, so the first
    /// generated tokens are reasoning. Pass it to
    /// [`OutputParser::start_in_thinking`].
    pub ends_in_thinking: bool,
}

/// A message after merging; what the encoder walks over.
enum Normalized {
    System(String),
    User(Vec<ContentPart>),
    Assistant {
        content: Vec<ContentPart>,
        tool_calls: Vec<ToolCall>,
        prefix: bool,
    },
    Tool {
        tool_call_id: String,
        content: Vec<ContentPart>,
    },
}

impl Normalized {
    fn role(&self) -> Role {
        match self {
            Normalized::System(_) => Role::System,
            Normalized::User(_) => Role::User,
            Normalized::Assistant { .. } => Role::Assistant,
            Normalized::Tool { .. } => Role::Tool,
        }
    }
}

/// The prompt format v15 on top of a [`Tekken`] tokenizer.
///
/// ```no_run
/// use moe_tokenizer::{ChatRequest, Message, PromptFormat, Tekken};
///
/// let tokenizer = Tekken::from_file("/path/to/model/tekken.json")?;
/// let format = PromptFormat::new(&tokenizer)?;
/// let request = ChatRequest { messages: vec![Message::user("Hallo!")], ..ChatRequest::default() };
/// let prompt = format.encode_chat(&request)?;
/// assert_eq!(prompt.tokens[0], format.control_tokens().bos);
/// # Ok::<(), moe_tokenizer::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PromptFormat<'a> {
    tokenizer: &'a Tekken,
    control: ControlTokens,
    settings: &'a ModelSettingsSpec,
}

impl<'a> PromptFormat<'a> {
    /// Checks that `tokenizer` is a format v15 tokenizer with all control
    /// tokens and model settings rules.
    pub fn new(tokenizer: &'a Tekken) -> Result<Self> {
        if tokenizer.version_number() != 15 {
            return Err(Error::UnsupportedTokenizer(format!(
                "prompt format v15 is implemented, the tokenizer file says {}",
                tokenizer.version()
            )));
        }
        let need = |name: &str| {
            tokenizer.special_id(name).ok_or_else(|| {
                Error::UnsupportedTokenizer(format!("control token {name} is missing"))
            })
        };
        let control = ControlTokens {
            bos: need("<s>")?,
            eos: need("</s>")?,
            begin_inst: need("[INST]")?,
            end_inst: need("[/INST]")?,
            begin_system: need("[SYSTEM_PROMPT]")?,
            end_system: need("[/SYSTEM_PROMPT]")?,
            begin_tools: need("[AVAILABLE_TOOLS]")?,
            end_tools: need("[/AVAILABLE_TOOLS]")?,
            begin_tool_results: need("[TOOL_RESULTS]")?,
            end_tool_results: need("[/TOOL_RESULTS]")?,
            tool_calls: need("[TOOL_CALLS]")?,
            args: need("[ARGS]")?,
            begin_model_settings: need("[MODEL_SETTINGS]")?,
            end_model_settings: need("[/MODEL_SETTINGS]")?,
            begin_think: tokenizer.special_id("[THINK]"),
            end_think: tokenizer.special_id("[/THINK]"),
            call_id: tokenizer.special_id("[CALL_ID]"),
            image: match ["[IMG]", "[IMG_BREAK]", "[IMG_END]"].map(|n| tokenizer.special_id(n)) {
                [Some(place), Some(end_of_row), Some(end)] => Some([place, end_of_row, end]),
                _ => None,
            },
        };
        let settings = tokenizer.model_settings().ok_or_else(|| {
            Error::UnsupportedTokenizer("the file has no model_settings_builder section".to_owned())
        })?;
        Ok(PromptFormat {
            tokenizer,
            control,
            settings,
        })
    }

    /// The tokenizer this format encodes with.
    pub fn tokenizer(&self) -> &'a Tekken {
        self.tokenizer
    }

    /// Ids of the control tokens.
    pub fn control_tokens(&self) -> &ControlTokens {
        &self.control
    }

    /// Reasoning effort used when a request does not set one, as stated in
    /// the tokenizer file. `None` if the model has no reasoning setting.
    pub fn default_reasoning_effort(&self) -> Option<ReasoningEffort> {
        self.settings
            .reasoning_effort
            .as_ref()
            .and_then(|spec| ReasoningEffort::from_name(&spec.default))
    }

    /// Reasoning efforts the model accepts, in file order.
    pub fn reasoning_efforts(&self) -> Vec<ReasoningEffort> {
        match &self.settings.reasoning_effort {
            Some(spec) => spec
                .values
                .iter()
                .filter_map(|name| ReasoningEffort::from_name(name))
                .collect(),
            None => Vec::new(),
        }
    }

    /// A parser for the tokens the model generates after a prompt.
    pub fn output_parser(&self) -> OutputParser<'a> {
        OutputParser::new(self.tokenizer, self.control)
    }

    /// Encodes a chat request into the prompt tokens.
    ///
    /// Fails with [`Error::InvalidRequest`] for conversations that the
    /// reference library rejects in its default validation mode, for example
    /// a tool result without a matching call or a final assistant message
    /// that is not marked as prefix.
    pub fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt> {
        let messages = self.normalize(request)?;
        self.validate(&messages, &request.tools)?;
        let settings = self.settings_json(request)?;
        let tools = if request.tools.is_empty() {
            None
        } else {
            Some(tools_json(&request.tools)?)
        };

        let mut tokens = vec![self.control.bos];
        let mut continues_assistant = false;
        let mut ends_in_thinking = false;
        let first_user = messages
            .iter()
            .position(|message| message.role() == Role::User);
        for (index, message) in messages.iter().enumerate() {
            match message {
                Normalized::System(content) => {
                    tokens.push(self.control.begin_system);
                    self.tokenizer.encode_into(content, &mut tokens)?;
                    tokens.push(self.control.end_system);
                }
                Normalized::User(content) => {
                    if first_user == Some(index) {
                        if let Some(tools) = &tools {
                            tokens.push(self.control.begin_tools);
                            self.tokenizer.encode_into(tools, &mut tokens)?;
                            tokens.push(self.control.end_tools);
                        }
                        if let Some(settings) = &settings {
                            tokens.push(self.control.begin_model_settings);
                            self.tokenizer.encode_into(settings, &mut tokens)?;
                            tokens.push(self.control.end_model_settings);
                        }
                    }
                    tokens.push(self.control.begin_inst);
                    self.encode_with_images(content, &mut tokens)?;
                    tokens.push(self.control.end_inst);
                }
                Normalized::Assistant {
                    content,
                    tool_calls,
                    prefix,
                } => {
                    match content.as_slice() {
                        // Only a text-only prefix loses its trailing spaces:
                        // the model continues right after the last word.
                        [ContentPart::Text(text)] if *prefix => {
                            self.tokenizer
                                .encode_into(text.trim_end_matches(' '), &mut tokens)?;
                        }
                        parts => self.encode_parts(parts, &mut tokens)?,
                    }
                    for call in tool_calls {
                        tokens.push(self.control.tool_calls);
                        self.tokenizer.encode_into(&call.name, &mut tokens)?;
                        tokens.push(self.control.args);
                        self.tokenizer
                            .encode_into(&canonical_arguments(&call.arguments), &mut tokens)?;
                    }
                    if *prefix {
                        continues_assistant = true;
                        ends_in_thinking = tool_calls.is_empty()
                            && matches!(
                                content.last(),
                                Some(ContentPart::Thinking { closed: false, .. })
                            );
                    } else {
                        tokens.push(self.control.eos);
                    }
                }
                Normalized::Tool { content, .. } => {
                    tokens.push(self.control.begin_tool_results);
                    self.encode_with_images(content, &mut tokens)?;
                    tokens.push(self.control.end_tool_results);
                }
            }
        }
        Ok(EncodedPrompt {
            tokens,
            continues_assistant,
            ends_in_thinking,
        })
    }

    /// The parts of a user message or tool result. A single picture after nothing but text is
    /// written before the text, as the model was trained; any other order stays.
    fn encode_with_images(&self, parts: &[ContentPart], tokens: &mut Vec<u32>) -> Result<()> {
        match parts {
            [text @ .., image @ ContentPart::Image(_)]
                if text.iter().all(|p| matches!(p, ContentPart::Text(_))) =>
            {
                self.encode_parts(std::slice::from_ref(image), tokens)?;
                self.encode_parts(text, tokens)
            }
            parts => self.encode_parts(parts, tokens),
        }
    }

    fn encode_image(&self, image: &ImageTokens, tokens: &mut Vec<u32>) -> Result<()> {
        let Some([place, end_of_row, end]) = self.control.image else {
            return Err(Error::UnsupportedTokenizer(
                "the tokenizer has no [IMG] tokens".to_owned(),
            ));
        };
        let count = image.cols.checked_mul(image.rows).filter(|&n| n > 0);
        let last = count.and_then(|n| image.first.unwrap_or(0).checked_add(n - 1));
        if last.is_none() {
            return Err(invalid("an image without tokens, or with too many"));
        }
        for row in 0..image.rows {
            let from = row * image.cols;
            tokens.extend((from..from + image.cols).map(|i| image.first.map_or(place, |f| f + i)));
            tokens.push(if row + 1 == image.rows {
                end
            } else {
                end_of_row
            });
        }
        Ok(())
    }

    fn encode_parts(&self, parts: &[ContentPart], tokens: &mut Vec<u32>) -> Result<()> {
        for part in parts {
            match part {
                ContentPart::Text(text) => self.tokenizer.encode_into(text, tokens)?,
                ContentPart::Thinking { text, closed } => {
                    let (Some(begin), Some(end)) =
                        (self.control.begin_think, self.control.end_think)
                    else {
                        return Err(Error::UnsupportedTokenizer(
                            "the tokenizer has no [THINK] tokens".to_owned(),
                        ));
                    };
                    tokens.push(begin);
                    self.tokenizer.encode_into(text, tokens)?;
                    if *closed {
                        tokens.push(end);
                    }
                }
                ContentPart::Image(image) => self.encode_image(image, tokens)?,
            }
        }
        Ok(())
    }

    /// Merges neighbouring messages of one role and orders tool results.
    fn normalize(&self, request: &ChatRequest) -> Result<Vec<Normalized>> {
        let messages = &request.messages;
        if request.continue_final_message
            && !matches!(messages.last(), Some(Message::Assistant { .. }))
        {
            return Err(invalid(
                "continue_final_message needs an assistant message at the end",
            ));
        }

        let mut normalized = Vec::with_capacity(messages.len());
        // Ids of the tool calls that the following tool results answer.
        let mut call_ids: Vec<String> = Vec::new();
        let mut start = 0;
        while start < messages.len() {
            let role = messages[start].role();
            let mut end = start + 1;
            while end < messages.len() && messages[end].role() == role {
                end += 1;
            }
            let run = &messages[start..end];
            match role {
                Role::System => {
                    for message in run {
                        if let Message::System { content } = message {
                            normalized.push(Normalized::System(content.clone()));
                        }
                    }
                }
                Role::User => {
                    let contents = run.iter().filter_map(|message| match message {
                        Message::User { content } => Some(content.as_slice()),
                        _ => None,
                    });
                    normalized.push(Normalized::User(merge_contents(contents)?));
                }
                Role::Assistant => {
                    let contents = run.iter().filter_map(|message| match message {
                        Message::Assistant { content, .. } => Some(content.as_slice()),
                        _ => None,
                    });
                    let content = merge_contents(contents)?;
                    let mut tool_calls = Vec::new();
                    let mut prefix = request.continue_final_message && end == messages.len();
                    for message in run {
                        if let Message::Assistant {
                            tool_calls: calls,
                            prefix: is_prefix,
                            ..
                        } = message
                        {
                            tool_calls.extend(calls.iter().cloned());
                            prefix |= *is_prefix;
                        }
                    }
                    call_ids.extend(tool_calls.iter().map(|call| call.id.clone()));
                    normalized.push(Normalized::Assistant {
                        content,
                        tool_calls,
                        prefix,
                    });
                }
                Role::Tool => {
                    let mut results: Vec<(&str, &[ContentPart])> = run
                        .iter()
                        .filter_map(|message| match message {
                            Message::Tool {
                                tool_call_id,
                                content,
                            } => Some((tool_call_id.as_str(), content.as_slice())),
                            _ => None,
                        })
                        .collect();
                    // Results follow the order of the calls; results without
                    // a call go last. Equal ids are told apart by the
                    // position of the last result with that id.
                    // Collecting keeps the last place of an id.
                    let ids = results.iter().enumerate();
                    let last_position: HashMap<&str, usize> =
                        ids.map(|(at, (id, _))| (*id, at)).collect();
                    let ids = call_ids.iter().enumerate();
                    let calls: HashMap<&str, usize> =
                        ids.map(|(at, id)| (id.as_str(), at)).collect();
                    let keys: Vec<(usize, usize)> = results
                        .iter()
                        .map(|(id, _)| {
                            let call = calls.get(id).copied().unwrap_or(usize::MAX);
                            (call, last_position[id])
                        })
                        .collect();
                    let mut order: Vec<usize> = (0..results.len()).collect();
                    order.sort_by_key(|&index| keys[index]);
                    results = order.into_iter().map(|index| results[index]).collect();
                    for (tool_call_id, content) in results {
                        normalized.push(Normalized::Tool {
                            tool_call_id: tool_call_id.to_owned(),
                            content: merge_contents(std::iter::once(content))?,
                        });
                    }
                    call_ids.clear();
                }
            }
            start = end;
        }
        Ok(normalized)
    }

    /// The structural rules of the reference validator (default mode).
    fn validate(&self, messages: &[Normalized], tools: &[Tool]) -> Result<()> {
        let Some(first) = messages.first() else {
            return Err(invalid("conversation must have at least one message"));
        };
        if first.role() == Role::Tool || (messages.len() == 1 && first.role() == Role::Assistant) {
            return Err(invalid(
                "conversation must start with a user message or system message",
            ));
        }
        if messages.len() > 1
            && matches!(
                messages.last(),
                Some(Normalized::Assistant { prefix: false, .. })
            )
        {
            return Err(invalid(
                "the last message must be a user or tool message, or an assistant message with prefix",
            ));
        }
        for pair in messages.windows(2) {
            let (previous, current) = (pair[0].role(), pair[1].role());
            let allowed = match previous {
                Role::System | Role::User => current != Role::Tool,
                Role::Assistant | Role::Tool => current != Role::System,
            };
            if !allowed {
                return Err(invalid(format!(
                    "unexpected role '{}' after role '{}'",
                    current.name(),
                    previous.name()
                )));
            }
        }

        // Tool calls and tool results pair up by id.
        let mut expected: HashSet<&str> = HashSet::new();
        let mut observed: HashSet<&str> = HashSet::new();
        for message in messages {
            match message {
                Normalized::Tool { tool_call_id, .. } => {
                    if observed.contains(&tool_call_id.as_str()) {
                        return Err(invalid("duplicate tool call id in tool results"));
                    }
                    if !expected.contains(&tool_call_id.as_str()) {
                        return Err(invalid("unexpected tool call id in tool results"));
                    }
                    observed.insert(tool_call_id);
                }
                Normalized::Assistant { tool_calls, .. } => {
                    if expected.len() != observed.len() {
                        return Err(invalid(
                            "not the same number of function calls and responses",
                        ));
                    }
                    expected.clear();
                    observed.clear();
                    for call in tool_calls {
                        if !expected.insert(&call.id) {
                            return Err(invalid("duplicate tool call id in assistant message"));
                        }
                    }
                }
                _ => {}
            }
        }

        for (index, message) in messages.iter().enumerate() {
            match message {
                Normalized::Assistant {
                    content,
                    tool_calls,
                    prefix,
                } => {
                    if content.iter().any(|p| matches!(p, ContentPart::Image(_))) {
                        return Err(invalid("assistant messages cannot contain images"));
                    }
                    if content.is_empty() && tool_calls.is_empty() {
                        return Err(invalid("assistant message must have content or tool calls"));
                    }
                    for call in tool_calls {
                        if call.id.is_empty() || call.id == "null" {
                            return Err(invalid(
                                "tool call id must be a non-empty string other than 'null'",
                            ));
                        }
                        if !is_function_name(&call.name) {
                            return Err(invalid(format!(
                                "invalid function name {:?} in tool call",
                                call.name
                            )));
                        }
                    }
                    if *prefix && index + 1 != messages.len() {
                        return Err(invalid(
                            "assistant message with prefix must be the last message",
                        ));
                    }
                }
                Normalized::Tool { tool_call_id, .. } => {
                    if tool_call_id.is_empty() || tool_call_id == "null" {
                        return Err(invalid(
                            "tool call id must be a non-empty string other than 'null'",
                        ));
                    }
                }
                Normalized::System(_) | Normalized::User(_) => {}
            }
        }

        for tool in tools {
            if !is_function_name(&tool.name) {
                return Err(invalid(format!(
                    "invalid function name {:?} in tool definition",
                    tool.name
                )));
            }
        }
        Ok(())
    }

    /// JSON text for `[MODEL_SETTINGS]`, or `None` if there is nothing to say.
    fn settings_json(&self, request: &ChatRequest) -> Result<Option<String>> {
        let effort = match (&self.settings.reasoning_effort, request.reasoning_effort) {
            (None, None) => None,
            (None, Some(_)) => {
                return Err(invalid("reasoning_effort is not supported for this model"));
            }
            (Some(spec), None) => Some(spec.default.as_str()),
            (Some(spec), Some(effort)) => {
                if !spec.values.iter().any(|value| value == effort.as_str()) {
                    return Err(invalid(format!(
                        "reasoning_effort should be one of {:?}",
                        spec.values
                    )));
                }
                Some(effort.as_str())
            }
        };
        let schema = if self.settings.json_schema {
            match &request.response_format {
                ResponseFormat::Text => None,
                ResponseFormat::JsonObject => Some(Value::Object(vec![(
                    "anyOf".to_owned(),
                    Value::Array(vec![json_type("object"), json_type("array")]),
                )])),
                ResponseFormat::JsonSchema(schema) => match pyjson::parse(schema) {
                    Some(schema @ Value::Object(_)) => Some(schema),
                    _ => return Err(invalid("the response JSON schema must be a JSON object")),
                },
            }
        } else {
            None
        };

        // Top-level keys in sorted order; the schema keeps its own order.
        let mut members = Vec::new();
        if let Some(schema) = schema {
            members.push(("json_schema".to_owned(), schema));
        }
        if let Some(effort) = effort {
            members.push(("reasoning_effort".to_owned(), Value::Str(effort.to_owned())));
        }
        if members.is_empty() {
            return Ok(None);
        }
        let mut json = String::new();
        pyjson::dump(&Value::Object(members), &mut json);
        Ok(Some(json))
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidRequest(message.into())
}

fn json_type(name: &str) -> Value {
    Value::Object(vec![("type".to_owned(), Value::Str(name.to_owned()))])
}

/// Whether a prompt can name this function, in a tool list or in a call: `^[a-zA-Z0-9_-]{1,64}$`.
pub fn is_function_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Joins the contents of neighbouring messages of one role.
///
/// Text parts are glued together, with a blank line between text of
/// different messages; other parts stay in place and separate the text
/// around them. Empty text is dropped.
fn merge_contents<'m>(
    contents: impl Iterator<Item = &'m [ContentPart]>,
) -> Result<Vec<ContentPart>> {
    let mut merged = Vec::new();
    let mut text = String::new();
    let mut has_text = false;
    for content in contents {
        let mut needs_separator = has_text;
        for part in content {
            match part {
                ContentPart::Text(part_text) => {
                    if part_text.is_empty() {
                        continue;
                    }
                    if has_text && needs_separator {
                        text.push_str(MESSAGE_SEPARATOR);
                    }
                    text.push_str(part_text);
                    has_text = true;
                    needs_separator = false;
                }
                other => {
                    if has_text {
                        merged.push(ContentPart::Text(std::mem::take(&mut text)));
                        has_text = false;
                    }
                    merged.push(other.clone());
                }
            }
        }
    }
    if has_text {
        merged.push(ContentPart::Text(text));
    }
    Ok(merged)
}

/// The JSON text written between `[AVAILABLE_TOOLS]` and `[/AVAILABLE_TOOLS]`.
fn tools_json(tools: &[Tool]) -> Result<String> {
    let mut list = Vec::with_capacity(tools.len());
    for tool in tools {
        let parameters = match pyjson::parse(&tool.parameters) {
            Some(parameters @ Value::Object(_)) => parameters,
            _ => {
                return Err(invalid(format!(
                    "parameters of tool {:?} must be a JSON object",
                    tool.name
                )));
            }
        };
        list.push(Value::Object(vec![
            ("type".to_owned(), Value::Str("function".to_owned())),
            (
                "function".to_owned(),
                Value::Object(vec![
                    ("name".to_owned(), Value::Str(tool.name.clone())),
                    (
                        "description".to_owned(),
                        Value::Str(tool.description.clone()),
                    ),
                    ("parameters".to_owned(), parameters),
                ]),
            ),
        ]));
    }
    let mut json = String::new();
    pyjson::dump(&Value::Array(list), &mut json);
    Ok(json)
}

/// Tool call arguments as they are written after `[ARGS]`.
fn canonical_arguments(arguments: &str) -> String {
    if arguments.is_empty() {
        return "{}".to_owned();
    }
    pyjson::normalize(arguments).unwrap_or_else(|| {
        // Not JSON: the reference passes the raw text on as a JSON string.
        let mut json = String::new();
        pyjson::dump_str(arguments, &mut json);
        json
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> ContentPart {
        ContentPart::Text(value.to_owned())
    }

    #[test]
    fn merging_follows_the_reference_rules() {
        let think = ContentPart::Thinking {
            text: "t".to_owned(),
            closed: true,
        };
        let merge = |contents: &[&[ContentPart]]| merge_contents(contents.iter().copied()).unwrap();
        // Parts of one message are glued, messages get a blank line.
        assert_eq!(
            merge(&[&[text("a"), text("b")], &[text("c")]]),
            [text("ab\n\nc")]
        );
        // Empty text neither separates nor counts as a message.
        assert_eq!(
            merge(&[&[text("")], &[text("a")], &[], &[text("")], &[text("b")]]),
            [text("a\n\nb")]
        );
        assert_eq!(merge(&[&[text("")]]), []);
        // A non-text part ends the text; no separator after it.
        assert_eq!(
            merge(&[&[text("a"), think.clone()], &[text("b")]]),
            [text("a"), think.clone(), text("b")]
        );
        assert_eq!(
            merge(&[&[text("a")], &[think.clone(), text("b")]]),
            [text("a"), think.clone(), text("b")]
        );
        assert_eq!(
            merge(&[&[text("a")], &[text("b"), think.clone()]]),
            [text("a\n\nb"), think]
        );
    }

    #[test]
    fn function_names() {
        assert!(is_function_name("get_weather-2"));
        assert!(is_function_name(&"a".repeat(64)));
        assert!(!is_function_name(""));
        assert!(!is_function_name(&"a".repeat(65)));
        assert!(!is_function_name("get weather"));
        assert!(!is_function_name("wetter_für"));
    }

    #[test]
    fn arguments_are_canonicalised() {
        assert_eq!(canonical_arguments(""), "{}");
        assert_eq!(
            canonical_arguments("{\"b\":1,\"a\":[1.0,2]}"),
            "{\"b\": 1, \"a\": [1.0, 2]}"
        );
        assert_eq!(canonical_arguments("not json"), "\"not json\"");
        assert_eq!(canonical_arguments("\"text\""), "\"text\"");
    }

    #[test]
    fn tools_are_written_like_python_dumps_them() {
        let tools = [Tool {
            name: "f".to_owned(),
            description: "Größe \"x\"".to_owned(),
            parameters: "{\"type\":\"object\",\"properties\":{}}".to_owned(),
        }];
        assert_eq!(
            tools_json(&tools).unwrap(),
            "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"Größe \\\"x\\\"\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {}}}}]"
        );
        let broken = [Tool {
            name: "f".to_owned(),
            description: String::new(),
            parameters: "[]".to_owned(),
        }];
        assert!(tools_json(&broken).is_err());
    }
}
