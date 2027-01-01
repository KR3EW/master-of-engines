//! The Messages API as a thin layer over the chat route, without stored state.
//!
//! [`translate`] turns the body of a request into the fields of a chat request, so that every
//! value is checked in one place, and [`Writer`] turns the pieces of an answer into content
//! blocks and events. What the prompt looks like does not depend on the route.

use std::collections::BTreeMap;

use moe_tokenizer::{ContentPart, ImageTokens, Message, ToolCall};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::api::{ApiError, Conversation, MAX_NAMED, RawBody};
use crate::pictures;

/// Begins the signature of every reasoning block. What follows is the reasoning itself (base64)
/// if the client asked not to see it: it comes back with the next turn, and nothing is stored.
const SIGNATURE: &str = "moe1.";

/// Whether a block in front of the system prompt is one line in the form of a header
/// (`x-name: value`). Some clients name themselves like that, differently in every conversation,
/// and as the first thing in the prompt it would keep them from sharing what was read of the rest.
fn is_header_line(text: &str) -> bool {
    let text = text.trim_end();
    let name = text.split_once(':').map_or("", |(name, _)| name);
    let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
    name.len() > 2 && name.starts_with("x-") && name.bytes().all(plain) && !text.contains('\n')
}

/// The code by which client libraries see that they have to send the whole conversation
/// themselves; without it they give up.
const NO_THREADS: &str = "thread_unsupported_request";

/// Put between neighbouring text blocks of a message, as between merged messages.
const SEPARATOR: &str = "\n\n";

/// Fields this route takes; the first group goes on to the chat route as it is.
const FIELDS: &[&str] = &[
    "model",
    "max_tokens",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "service_tier",
    "messages",
    "system",
    "stop_sequences",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "metadata",
    "cache_control",
    "context_management",
    "speed",
];

/// What the answer has to look like, beyond what a chat request can say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Options {
    /// End the answer after its first tool call.
    pub single_call: bool,
    /// Send the text of the reasoning.
    pub show_thinking: bool,
}

type Fields<'a> = BTreeMap<String, &'a RawValue>;

fn typed<'a, T: serde::Deserialize<'a>>(
    param: &str,
    what: &str,
    raw: &'a RawValue,
) -> Result<T, ApiError> {
    serde_json::from_str(raw.get())
        .map_err(|_| ApiError::invalid(param, format!("expected {what}")))
}

fn object<'a>(param: &str, raw: &'a RawValue) -> Result<Fields<'a>, ApiError> {
    let mut fields: Fields<'a> = typed(param, "an object", raw)?;
    fields.retain(|_, value| value.get() != "null");
    Ok(fields)
}

fn list<'a>(param: &str, raw: &'a RawValue) -> Result<Vec<&'a RawValue>, ApiError> {
    typed(param, "an array", raw)
}

fn string(param: &str, raw: &RawValue) -> Result<String, ApiError> {
    typed(param, "a string", raw)
}

fn flag(param: &str, raw: &RawValue) -> Result<bool, ApiError> {
    typed(param, "a boolean", raw)
}

fn unknown(param: String) -> ApiError {
    // The words of the vendor's service: clients look for them and ask again without the field.
    let message = format!("{param}: Extra inputs are not permitted.");
    ApiError {
        message,
        ..ApiError::unsupported(param, "")
    }
}

/// The fields of one object that are looked at one by one; what is left over is refused.
struct Taken<'a> {
    at: String,
    fields: Fields<'a>,
}

impl<'a> Taken<'a> {
    fn new(at: String, raw: &'a RawValue) -> Result<Self, ApiError> {
        let fields = object(&at, raw)?;
        Ok(Taken { at, fields })
    }

    fn param(&self, name: &str) -> String {
        format!("{}.{name}", self.at)
    }

    fn take(&mut self, name: &str) -> Option<&'a RawValue> {
        self.fields.remove(name)
    }

    fn string(&mut self, name: &str) -> Result<Option<String>, ApiError> {
        let raw = self.take(name);
        raw.map(|raw| string(&self.param(name), raw)).transpose()
    }

    fn required(&mut self, name: &str) -> Result<String, ApiError> {
        self.string(name)?
            .ok_or_else(|| ApiError::invalid(self.param(name), "the field is required"))
    }

    fn flag(&mut self, name: &str) -> Result<bool, ApiError> {
        let raw = self.take(name);
        let value = raw.map(|raw| flag(&self.param(name), raw)).transpose()?;
        Ok(value.unwrap_or(false))
    }

    /// Fields without an effect here, reported under `group`.
    fn ignore(&mut self, group: &str, names: &[&str], ignored: &mut Vec<String>) {
        for name in names {
            if self.take(name).is_some() {
                ignored.push(format!("{group}{name}"));
            }
        }
    }

    fn end(self) -> Result<(), ApiError> {
        match self.fields.keys().next() {
            Some(name) => Err(unknown(format!("{}.{name}", self.at))),
            None => Ok(()),
        }
    }
}

/// Turns the fields of a request to this route into those of a chat request. `pictures`: the
/// engine takes pictures.
pub(crate) fn translate(raw: &mut RawBody, pictures: bool) -> Result<Options, ApiError> {
    if raw.take("thread").is_some() {
        let message = "thread: This server keeps no conversations between requests. Send all \
                       messages with every request, without this field.";
        return Err(ApiError {
            param: Some("thread".to_owned()),
            ..ApiError::new(400, "invalid_request_error", NO_THREADS, message)
        });
    }
    if let Some(name) = raw.names().into_iter().find(|n| !FIELDS.contains(n)) {
        return Err(unknown(name.to_owned()));
    }
    let mut reader = Reader {
        conversation: Conversation {
            files: pictures.then(Vec::new),
            ..Conversation::default()
        },
        later: Vec::new(),
    };
    let system = raw.take("system");
    let messages = raw
        .take("messages")
        .ok_or_else(|| ApiError::invalid("messages", "the field is required"))?;
    reader.system(system.as_deref())?;
    reader.messages(&messages)?;
    let mut conversation = reader.conversation;
    let ignored = &mut conversation.ignored;

    for name in ["cache_control", "context_management", "speed"] {
        if raw.take(name).is_some() {
            ignored.push(name.to_owned());
        }
    }
    if let Some(stops) = raw.take("stop_sequences") {
        for (index, stop) in list("stop_sequences", &stops)?.into_iter().enumerate() {
            string(&format!("stop_sequences[{index}]"), stop)?;
        }
        raw.put("stop", stops.get().to_owned());
    }
    if let Some(metadata) = raw.take("metadata") {
        let mut others = 0;
        for (name, value) in object("metadata", &metadata)? {
            if name == "user_id" {
                string("metadata.user_id", value)?;
                raw.put("user", value.get().to_owned());
                continue;
            }
            others += 1;
            // The client makes up these names.
            if others <= MAX_NAMED && name.len() <= 64 {
                ignored.push(format!("metadata.{name}"));
            } else {
                ignored.push("metadata".to_owned());
            }
        }
    }
    if let Some(tools) = raw.take("tools") {
        raw.put("tools", translate_tools(&tools, ignored)?);
    }

    let mut options = Options {
        single_call: false,
        show_thinking: true,
    };
    if let Some(choice) = raw.take("tool_choice") {
        let mut choice = Taken::new("tool_choice".to_owned(), &choice)?;
        let kind = choice.required("type")?;
        options.single_call = choice.flag("disable_parallel_tool_use")?;
        let wanted = match kind.as_str() {
            "auto" | "none" => json!(kind),
            "any" => json!("required"),
            "tool" => {
                json!({"type": "function", "function": {"name": choice.required("name")?}})
            }
            _ => {
                return Err(ApiError::invalid(
                    "tool_choice.type",
                    "expected \"auto\", \"any\", \"tool\" or \"none\"",
                ));
            }
        };
        choice.end()?;
        raw.put("tool_choice", wanted.to_string());
    }
    if let Some(thinking) = raw.take("thinking") {
        let mut thinking = Taken::new("thinking".to_owned(), &thinking)?;
        match thinking.required("type")?.as_str() {
            "enabled" | "adaptive" => {}
            "disabled" => raw.put("reasoning", r#"{"enabled": false}"#.to_owned()),
            _ => {
                return Err(ApiError::invalid(
                    "thinking.type",
                    "expected \"enabled\", \"adaptive\" or \"disabled\"",
                ));
            }
        }
        match thinking.string("display")?.as_deref() {
            None | Some("summarized") => {}
            // All of these ask not to get the reasoning itself.
            Some("omitted" | "updates" | "titles") => options.show_thinking = false,
            Some(_) => {
                return Err(ApiError::invalid(
                    "thinking.display",
                    "expected \"summarized\" or \"omitted\"",
                ));
            }
        }
        thinking.ignore("thinking.", &["budget_tokens"], ignored);
        thinking.end()?;
    }
    if let Some(config) = raw.take("output_config") {
        let mut config = Taken::new("output_config".to_owned(), &config)?;
        if let Some(effort) = config.string("effort")? {
            raw.put("reasoning_effort", json!(effort).to_string());
        }
        if let Some(format) = config.take("format") {
            let mut format = Taken::new("output_config.format".to_owned(), format)?;
            let kind = format.required("type")?;
            let schema = format.take("schema").map_or("null", RawValue::get);
            raw.put(
                "response_format",
                format!(
                    r#"{{"type": {}, "json_schema": {{"schema": {schema}}}}}"#,
                    json!(kind)
                ),
            );
            format.end()?;
        }
        config.ignore("output_config.", &["task_budget"], ignored);
        config.end()?;
    }
    raw.set_conversation(conversation);
    Ok(options)
}

/// The tool list in the form of the chat route. A schema keeps its text, and with it the order of
/// its keys.
fn translate_tools(raw: &RawValue, ignored: &mut Vec<String>) -> Result<String, ApiError> {
    let mut tools = Vec::new();
    for (index, tool) in list("tools", raw)?.into_iter().enumerate() {
        let mut tool = Taken::new(format!("tools[{index}]"), tool)?;
        if let Some(kind) = tool.string("type")?
            && kind != "custom"
        {
            return Err(ApiError::unsupported(
                tool.param("type"),
                format!(
                    "Input tag '{kind}' is not supported: only tools the client describes and \
                     runs itself (type \"custom\")."
                ),
            ));
        }
        let name = tool.required("name")?;
        let description = tool.string("description")?.unwrap_or_default();
        let schema = tool.take("input_schema").map_or("{}", RawValue::get);
        let strict = tool.flag("strict")?;
        if tool.flag("defer_loading")? {
            return Err(unknown(tool.param("defer_loading")));
        }
        if let Some(callers) = tool.take("allowed_callers") {
            let callers: Vec<String> = typed(
                &tool.param("allowed_callers"),
                "an array of strings",
                callers,
            )?;
            if callers != ["direct"] {
                return Err(unknown(tool.param("allowed_callers")));
            }
        }
        tool.ignore(
            "tools[].",
            &["cache_control", "eager_input_streaming", "input_examples"],
            ignored,
        );
        tool.end()?;
        tools.push(format!(
            r#"{{"type": "function", "function": {{"name": {}, "description": {}, "parameters": {schema}, "strict": {strict}}}}}"#,
            json!(name),
            json!(description),
        ));
    }
    Ok(format!("[{}]", tools.join(", ")))
}

/// Reads system prompt and messages.
struct Reader {
    conversation: Conversation,
    /// Instructions from the middle of the conversation that have not found their place yet.
    later: Vec<ContentPart>,
}

/// Adds a text block; neighbouring ones are kept apart.
fn push_text(parts: &mut Vec<ContentPart>, text: String) {
    if text.is_empty() {
        return;
    }
    if let Some(ContentPart::Text(before)) = parts.last_mut() {
        before.push_str(SEPARATOR);
        before.push_str(&text);
    } else {
        parts.push(ContentPart::Text(text));
    }
}

impl Reader {
    /// The blocks of a `content` that may also be a plain string.
    fn blocks<'a>(
        at: &str,
        raw: &'a RawValue,
    ) -> Result<Result<String, Vec<&'a RawValue>>, ApiError> {
        if raw.get().starts_with('"') {
            return string(at, raw).map(Ok);
        }
        typed(at, "a string or an array of content blocks", raw).map(Err)
    }

    /// Text and picture blocks, for everything but answers.
    fn part(
        &mut self,
        mut block: Taken<'_>,
        kind: &str,
        parts: &mut Vec<ContentPart>,
    ) -> Result<(), ApiError> {
        let ignored = &mut self.conversation.ignored;
        block.ignore("", &["cache_control"], ignored);
        match kind {
            "text" => {
                block.ignore("messages[].content[].", &["citations"], ignored);
                push_text(parts, block.required("text")?);
            }
            "image" => {
                let at = block.param("source");
                let raw = block
                    .take("source")
                    .ok_or_else(|| ApiError::invalid(&at, "the field is required"))?;
                let mut source = Taken::new(at, raw)?;
                let url = match source.required("type")?.as_str() {
                    "base64" => format!(
                        "data:{};base64,{}",
                        source.string("media_type")?.unwrap_or_default(),
                        source.required("data")?
                    ),
                    "url" => source.required("url")?,
                    _ => return Err(unsupported_block(source.param("type"), "image source")),
                };
                let part = Map::from_iter([("image_url".to_owned(), Value::String(url))]);
                let files = &mut self.conversation.files;
                let file = pictures::from_part(&block.at, &part, files.is_some(), ignored)?;
                source.end()?;
                files.get_or_insert_default().push(file);
                // Its size is known once the file is decoded.
                parts.push(ContentPart::Image(ImageTokens {
                    first: None,
                    cols: 0,
                    rows: 0,
                }));
            }
            other => return Err(unsupported_block(block.at, other)),
        }
        block.end()
    }

    fn parts(&mut self, at: &str, raw: &RawValue) -> Result<Vec<ContentPart>, ApiError> {
        let mut parts = Vec::new();
        match Self::blocks(at, raw)? {
            Ok(text) => push_text(&mut parts, text),
            Err(blocks) => {
                for (index, block) in blocks.into_iter().enumerate() {
                    let mut block = Taken::new(format!("{at}[{index}]"), block)?;
                    let kind = block.required("type")?;
                    self.part(block, &kind, &mut parts)?;
                }
            }
        }
        Ok(parts)
    }

    fn text(&mut self, at: &str, raw: &RawValue) -> Result<String, ApiError> {
        let mut text = String::new();
        for part in self.parts(at, raw)? {
            match part {
                ContentPart::Text(piece) => text.push_str(&piece),
                _ => return Err(unsupported_block(at.to_owned(), "image")),
            }
        }
        Ok(text)
    }

    fn system(&mut self, raw: Option<&RawValue>) -> Result<(), ApiError> {
        let Some(raw) = raw else { return Ok(()) };
        let mut content = String::new();
        match Self::blocks("system", raw)? {
            Ok(text) => content = text,
            Err(blocks) => {
                for (index, block) in blocks.into_iter().enumerate() {
                    let at = format!("system[{index}]");
                    let mut fields = Taken::new(at.clone(), block)?;
                    if fields.required("type")? != "text" {
                        return Err(unsupported_block(at, "system"));
                    }
                    let text = fields.required("text")?;
                    let ignored = &mut self.conversation.ignored;
                    fields.ignore("", &["cache_control"], ignored);
                    fields.ignore("system[].", &["citations"], ignored);
                    fields.end()?;
                    if index == 0 && is_header_line(&text) {
                        let note = "system[0] left out (a header line of the client)";
                        self.conversation.adjusted.push(note.to_owned());
                        continue;
                    }
                    if !content.is_empty() && !text.is_empty() {
                        content.push_str(SEPARATOR);
                    }
                    content.push_str(&text);
                }
            }
        }
        if !content.is_empty() {
            self.conversation.messages.push(Message::System { content });
        }
        Ok(())
    }

    /// Puts what waited in [`Reader::later`] here, as a message of the user.
    fn catch_up(&mut self) {
        if !self.later.is_empty() {
            let content = std::mem::take(&mut self.later);
            self.conversation.messages.push(Message::User { content });
        }
    }

    fn messages(&mut self, raw: &RawValue) -> Result<(), ApiError> {
        let items = list("messages", raw)?;
        if items.is_empty() {
            return Err(ApiError::invalid("messages", "must not be empty"));
        }
        let last = items.len() - 1;
        for (index, item) in items.into_iter().enumerate() {
            let at = format!("messages[{index}]");
            let mut message = Taken::new(at.clone(), item)?;
            let role = message.required("role")?;
            let content_at = message.param("content");
            let content = message
                .take("content")
                .ok_or_else(|| ApiError::invalid(&content_at, "the field is required"))?;
            match role.as_str() {
                "user" => self.user(&content_at, content)?,
                "assistant" => {
                    self.catch_up();
                    self.assistant(&at, content, index == last)?;
                }
                "system" => {
                    let ignored = &mut self.conversation.ignored;
                    message.ignore("messages[].", &["output_config"], ignored);
                    let text = self.text(&content_at, content)?;
                    let began = |m: &Message| !matches!(m, Message::System { .. });
                    if text.is_empty() {
                        // Once one has begun, no system message is added any more.
                    } else if self.conversation.messages.last().is_some_and(began) {
                        // The prompt format knows no instructions behind an answer.
                        push_text(&mut self.later, text);
                        self.conversation.adjusted.push(format!(
                            "{at} passed on as a user message (system message inside the conversation)"
                        ));
                    } else {
                        let message = Message::System { content: text };
                        self.conversation.messages.push(message);
                    }
                }
                _ => {
                    return Err(ApiError::invalid(
                        format!("{at}.role"),
                        "expected user, assistant or system",
                    ));
                }
            }
            message.end()?;
        }
        self.catch_up();
        Ok(())
    }

    fn user(&mut self, at: &str, raw: &RawValue) -> Result<(), ApiError> {
        let mut parts = Vec::new();
        let mut results = Vec::new();
        match Self::blocks(at, raw)? {
            Ok(text) => push_text(&mut parts, text),
            Err(blocks) => {
                for (index, block) in blocks.into_iter().enumerate() {
                    let mut block = Taken::new(format!("{at}[{index}]"), block)?;
                    let kind = block.required("type")?;
                    if kind != "tool_result" {
                        self.part(block, &kind, &mut parts)?;
                        continue;
                    }
                    let tool_call_id = block.required("tool_use_id")?;
                    let failed = block.flag("is_error")?;
                    let mut content = match block.take("content") {
                        Some(raw) => self.parts(&block.param("content"), raw)?,
                        None => Vec::new(),
                    };
                    // The prompt format has no mark for a failed call: the text has to say it.
                    if failed && content.is_empty() {
                        content.push(ContentPart::Text("Error".to_owned()));
                    } else if failed {
                        let name = "messages[].content[].is_error";
                        self.conversation.ignored.push(name.to_owned());
                    }
                    block.ignore("", &["cache_control"], &mut self.conversation.ignored);
                    block.end()?;
                    results.push(Message::Tool {
                        tool_call_id,
                        content,
                    });
                }
            }
        }
        // Results stand directly behind the calls they answer, whatever else the message says.
        let answers = !results.is_empty();
        self.conversation.messages.append(&mut results);
        self.catch_up();
        if !parts.is_empty() || !answers {
            self.conversation
                .messages
                .push(Message::User { content: parts });
        }
        Ok(())
    }

    fn assistant(&mut self, at: &str, raw: &RawValue, last: bool) -> Result<(), ApiError> {
        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        match Self::blocks(&format!("{at}.content"), raw)? {
            Ok(text) if text.is_empty() => {}
            Ok(text) => content.push(ContentPart::Text(text)),
            Err(blocks) => {
                for (index, block) in blocks.into_iter().enumerate() {
                    let block_at = format!("{at}.content[{index}]");
                    let mut block = Taken::new(block_at.clone(), block)?;
                    let kind = block.required("type")?;
                    let ignored = &mut self.conversation.ignored;
                    block.ignore("", &["cache_control"], ignored);
                    match kind.as_str() {
                        "text" => {
                            block.ignore("messages[].content[].", &["citations"], ignored);
                            // Not kept apart: together they are what the model wrote.
                            let text = block.required("text")?;
                            if !text.is_empty() {
                                content.push(ContentPart::Text(text));
                            }
                        }
                        "thinking" => {
                            let text = block.required("thinking")?;
                            let signature = block.string("signature")?.unwrap_or_default();
                            match reasoning(text, &signature) {
                                Some(text) if text.is_empty() => {}
                                Some(text) => {
                                    content.push(ContentPart::Thinking { text, closed: true });
                                }
                                None => self.conversation.adjusted.push(format!(
                                    "{block_at} left out (reasoning of another model)"
                                )),
                            }
                        }
                        "redacted_thinking" => {
                            block.take("data");
                            self.conversation
                                .adjusted
                                .push(format!("{block_at} left out (reasoning of another model)"));
                        }
                        "tool_use" => {
                            block.ignore("messages[].content[].", &["caller"], ignored);
                            let input_at = block.param("input");
                            let input = block.take("input").map_or("{}", RawValue::get);
                            if !input.starts_with('{') {
                                return Err(ApiError::invalid(input_at, "expected an object"));
                            }
                            tool_calls.push(ToolCall {
                                id: block.required("id")?,
                                name: block.required("name")?,
                                arguments: input.to_owned(),
                            });
                        }
                        other => return Err(unsupported_block(block_at, other)),
                    }
                    block.end()?;
                }
            }
        }
        // As on the chat route: what a client holds after an answer was cut off early.
        if content.is_empty() && tool_calls.is_empty() {
            self.conversation.adjusted.push(format!(
                "{at} left out (assistant message without content or tool calls)"
            ));
            return Ok(());
        }
        self.conversation.messages.push(Message::Assistant {
            prefix: last && tool_calls.is_empty(),
            content,
            tool_calls,
        });
        Ok(())
    }
}

fn unsupported_block(param: String, kind: &str) -> ApiError {
    ApiError::unsupported(
        param,
        format!("Content blocks of type \"{kind}\" are not supported here."),
    )
    .with_code("unsupported_content")
}

/// The reasoning of an earlier answer; `None` if another model wrote it.
fn reasoning(text: String, signature: &str) -> Option<String> {
    if signature.is_empty() {
        return Some(text);
    }
    match signature.strip_prefix(SIGNATURE)? {
        "" => Some(text),
        hidden => String::from_utf8(pictures::base64(hidden)?).ok(),
    }
}

fn to_base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let at = |i: usize| u32::from(group.get(i).copied().unwrap_or(0));
        let bits = at(0) << 16 | at(1) << 8 | at(2);
        for i in 0..4 {
            out.push(if i <= group.len() {
                char::from(LETTERS[(bits >> (18 - 6 * i) & 63) as usize])
            } else {
                '='
            });
        }
    }
    out
}

/// The body of an error on this route.
pub(crate) fn error_json(error: &ApiError, request_id: &str) -> Value {
    let kind = match error.status {
        401 => "authentication_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        504 => "timeout_error",
        500.. => "api_error",
        _ => "invalid_request_error",
    };
    let mut body = json!({
        "type": "error",
        "error": {"type": kind, "message": error.message},
        "request_id": request_id,
    });
    if error.code == NO_THREADS {
        body["error"]["details"] = json!({"error_code": NO_THREADS, "unsupported": ["thread"]});
    }
    body
}

/// Token counts of an answer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Usage {
    pub prompt: u32,
    pub cached: u32,
    pub completion: u32,
    pub reasoning: u32,
}

impl Usage {
    fn json(self) -> Value {
        json!({
            // Here the tokens that were not in the cache, not all of them.
            "input_tokens": self.prompt - self.cached.min(self.prompt),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": self.cached,
            "output_tokens": self.completion,
            "output_tokens_details": {"thinking_tokens": self.reasoning},
        })
    }
}

/// Why the answer ended, in the words of this route.
#[derive(Clone, Debug)]
pub(crate) struct Stop {
    /// The reason in the words of the chat route.
    pub reason: &'static str,
    /// The stop string that was found.
    pub sequence: Option<String>,
    /// The end of the context came before the limit of the request.
    pub context_full: bool,
}

impl Stop {
    fn json(&self) -> Value {
        let reason = match self.reason {
            "tool_calls" => "tool_use",
            "length" if self.context_full => "model_context_window_exceeded",
            "length" => "max_tokens",
            _ if self.sequence.is_some() => "stop_sequence",
            _ => "end_turn",
        };
        json!({"stop_reason": reason, "stop_sequence": self.sequence})
    }
}

/// The content block being written.
#[derive(Debug)]
enum Block {
    Thinking(String),
    Text(String),
    /// Held back until it is whole.
    Call {
        id: String,
        name: String,
        arguments: String,
    },
}

/// Turns the pieces of an answer into content blocks: events for a stream, and the blocks
/// themselves for an answer in one piece.
///
/// A tool call goes out only when it is whole and its input is checked. Clients parse the input
/// while it arrives and give up on the answer at the first wrong character, and a call cut off
/// in the middle must never be run.
#[derive(Debug)]
pub(crate) struct Writer {
    id: String,
    model: String,
    show_thinking: bool,
    /// Keep the finished blocks for [`Writer::answer`].
    keep: bool,
    open: Option<Block>,
    /// Blocks finished so far.
    count: usize,
    blocks: Vec<String>,
    /// Changes to the answer, for the log.
    pub notes: Vec<String>,
}

fn event(out: &mut String, kind: &str, mut data: Value) {
    data["type"] = json!(kind);
    out.push_str(&format!("event: {kind}\ndata: {data}\n\n"));
}

/// A sign of life.
pub(crate) fn ping() -> String {
    "event: ping\ndata: {\"type\": \"ping\"}\n\n".to_owned()
}

/// An error after the answer began.
pub(crate) fn error_event(error: &ApiError, request_id: &str) -> String {
    format!("event: error\ndata: {}\n\n", error_json(error, request_id))
}

impl Writer {
    pub(crate) fn new(id: String, model: String, options: Options, keep: bool) -> Self {
        Writer {
            id,
            model,
            show_thinking: options.show_thinking,
            keep,
            open: None,
            count: 0,
            blocks: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// The first event. What came from the cache is not known yet; the last event has it.
    pub(crate) fn start(&self, usage: Usage) -> String {
        let mut out = String::new();
        let message = json!({
            "id": self.id, "type": "message", "role": "assistant", "model": self.model,
            "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage.json(),
        });
        event(&mut out, "message_start", json!({"message": message}));
        out
    }

    fn begin(&self, out: &mut String, block: Value) {
        let data = json!({"index": self.count, "content_block": block});
        event(out, "content_block_start", data);
    }

    fn delta(&self, out: &mut String, delta: Value) {
        let data = json!({"index": self.count, "delta": delta});
        event(out, "content_block_delta", data);
    }

    pub(crate) fn thinking(&mut self, text: &str) -> String {
        let mut out = String::new();
        if !matches!(self.open, Some(Block::Thinking(_))) {
            self.close(&mut out, true);
            self.open = Some(Block::Thinking(String::new()));
            let block = json!({"type": "thinking", "thinking": "", "signature": ""});
            self.begin(&mut out, block);
            if !self.show_thinking {
                self.delta(&mut out, json!({"type": "thinking_delta", "thinking": ""}));
            }
        }
        if self.show_thinking {
            let delta = json!({"type": "thinking_delta", "thinking": text});
            self.delta(&mut out, delta);
        }
        if let Some(Block::Thinking(all)) = &mut self.open
            && (self.keep || !self.show_thinking)
        {
            all.push_str(text);
        }
        out
    }

    pub(crate) fn text(&mut self, text: &str) -> String {
        let mut out = String::new();
        if !matches!(self.open, Some(Block::Text(_))) {
            self.close(&mut out, true);
            self.open = Some(Block::Text(String::new()));
            self.begin(&mut out, json!({"type": "text", "text": ""}));
        }
        self.delta(&mut out, json!({"type": "text_delta", "text": text}));
        if let Some(Block::Text(all)) = &mut self.open
            && self.keep
        {
            all.push_str(text);
        }
        out
    }

    pub(crate) fn call(&mut self, id: &str, name: String) -> String {
        let mut out = String::new();
        self.close(&mut out, true);
        self.open = Some(Block::Call {
            id: format!("toolu_{id}"),
            name,
            arguments: String::new(),
        });
        out
    }

    pub(crate) fn arguments(&mut self, text: &str) {
        if let Some(Block::Call { arguments, .. }) = &mut self.open {
            arguments.push_str(text);
        }
    }

    /// Ends the open block. `whole`: the model ended it, not a limit.
    fn close(&mut self, out: &mut String, whole: bool) {
        let block = match self.open.take() {
            None => return,
            Some(Block::Text(text)) => self
                .keep
                .then(|| json!({"type": "text", "text": text}).to_string()),
            Some(Block::Thinking(text)) => {
                let mut signature = SIGNATURE.to_owned();
                if !self.show_thinking {
                    signature.push_str(&to_base64(text.as_bytes()));
                }
                let delta = json!({"type": "signature_delta", "signature": signature});
                self.delta(out, delta);
                let shown = if self.show_thinking { &*text } else { "" };
                let block = json!({"type": "thinking", "thinking": shown, "signature": signature});
                self.keep.then(|| block.to_string())
            }
            Some(Block::Call { .. }) if !whole => {
                let note = "a tool call cut off by the limit left out";
                self.notes.push(note.to_owned());
                return;
            }
            Some(Block::Call {
                id,
                name,
                arguments,
            }) => {
                // The whole value, not only its outline: clients refuse half a surrogate pair too.
                let good = serde_json::from_str::<Map<String, Value>>(&arguments).is_ok();
                let input = if good {
                    arguments.trim().to_owned()
                } else {
                    let note = "the input of a tool call wrapped (not a JSON object)";
                    self.notes.push(note.to_owned());
                    json!({"INVALID_JSON": arguments}).to_string()
                };
                self.begin(
                    out,
                    json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                );
                let delta = json!({"type": "input_json_delta", "partial_json": input});
                self.delta(out, delta);
                // Written by hand: a value would sort the keys of the input.
                self.keep.then(|| {
                    format!(
                        r#"{{"type":"tool_use","id":{},"name":{},"input":{input}}}"#,
                        json!(id),
                        json!(name)
                    )
                })
            }
        };
        event(out, "content_block_stop", json!({"index": self.count}));
        self.count += 1;
        self.blocks.extend(block);
    }

    /// Ends the last block; nothing may follow but [`Writer::stop`] or [`Writer::answer`].
    pub(crate) fn finish(&mut self, whole: bool) -> String {
        let mut out = String::new();
        self.close(&mut out, whole);
        out
    }

    /// The last events.
    pub(crate) fn stop(&self, stop: &Stop, usage: Usage) -> String {
        let mut out = String::new();
        let data = json!({"delta": stop.json(), "usage": usage.json()});
        event(&mut out, "message_delta", data);
        event(&mut out, "message_stop", json!({}));
        out
    }

    /// The answer in one piece.
    pub(crate) fn answer(&self, stop: &Stop, usage: Usage) -> String {
        let end = stop.json();
        format!(
            r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[{}],"stop_reason":{},"stop_sequence":{},"usage":{}}}"#,
            json!(self.id),
            json!(self.model),
            self.blocks.join(","),
            end["stop_reason"],
            end["stop_sequence"],
            usage.json()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_there_and_back() {
        for text in ["", "a", "ab", "abc", "Grüße 😀", "\n\n"] {
            let coded = to_base64(text.as_bytes());
            assert_eq!(coded.len() % 4, 0);
            assert_eq!(pictures::base64(&coded).unwrap(), text.as_bytes());
        }
        assert_eq!(to_base64(b"Hallo"), "SGFsbG8=");
    }

    #[test]
    fn only_a_header_line_is_left_out() {
        assert!(is_header_line("x-client-version: v=1.2; id=abc;\n"));
        for text in [
            "",
            "x-",
            "x-: a",
            "You are x-y: z",
            "x-a: b\nBe brief.",
            "x-a b: c",
        ] {
            assert!(!is_header_line(text), "{text:?}");
        }
    }

    #[test]
    fn reasoning_is_ours_or_left_out() {
        let of = |text: &str, signature: &str| reasoning(text.to_owned(), signature);
        assert_eq!(of("a", "").as_deref(), Some("a"));
        assert_eq!(of("a", "moe1.").as_deref(), Some("a"));
        assert_eq!(of("", "moe1.SGFsbG8=").as_deref(), Some("Hallo"));
        assert_eq!(of("a", "EqQBCgIYAhIM1gbcDa9GJwZA2b"), None);
        assert_eq!(of("", "moe1.!"), None);
    }
}
