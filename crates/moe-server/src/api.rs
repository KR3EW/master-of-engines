//! Request parsing and the error format.
//!
//! Every field of a request is either used, rejected by name, or (if it is
//! harmless) accepted and listed as ignored. Nothing is dropped silently.

use std::collections::HashMap;

use moe_tokenizer::{
    ChatRequest, ContentPart, ImageTokens, Message, ReasoningEffort, ResponseFormat, Tool, ToolCall,
};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::config::Defaults;
use crate::engine::{Capabilities, Grammar};
use crate::pictures::{self, PictureFile};
use crate::shape::{OutputShape, ToolShape};

/// An error in the OpenAI format with its HTTP status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status code.
    pub status: u16,
    /// `error.type`
    pub kind: &'static str,
    /// `error.code`
    pub code: &'static str,
    /// `error.param`: the request field at fault.
    pub param: Option<String>,
    /// `error.message`
    pub message: String,
    /// Seconds for the `Retry-After` header.
    pub retry_after: Option<u32>,
}

impl ApiError {
    /// A general error.
    pub fn new(
        status: u16,
        kind: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        ApiError {
            status,
            kind,
            code,
            param: None,
            message: message.into(),
            retry_after: None,
        }
    }

    /// HTTP 400 for a field with a wrong value.
    pub fn invalid(param: impl Into<String>, message: impl Into<String>) -> Self {
        let param = param.into();
        ApiError {
            message: format!("Invalid value for '{param}': {}", message.into()),
            param: Some(param),
            ..ApiError::new(400, "invalid_request_error", "invalid_value", "")
        }
    }

    /// HTTP 400 for a field or value the server does not support.
    pub fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        let param = param.into();
        ApiError {
            message: format!("Unsupported parameter: '{param}'. {}", message.into())
                .trim_end()
                .to_owned(),
            param: Some(param),
            ..ApiError::new(400, "invalid_request_error", "unsupported_parameter", "")
        }
    }

    /// Sets the code.
    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = code;
        self
    }

    /// The JSON value of the error.
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": self.code,
            }
        })
    }
}

/// Request fields the server uses.
pub const SUPPORTED: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options.include_usage",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "reasoning_effort",
    "reasoning.effort",
    "reasoning.enabled",
    "logprobs",
    "top_logprobs",
    "tools",
    "tool_choice",
    "response_format",
    "prompt_cache_key",
    "user",
    "prediction",
    "return_progress",
    "return_token_ids",
    "draft",
    "pass_rule",
    "continue_final_message",
];

/// Request fields that are accepted without effect and reported as ignored.
pub const IGNORED: &[&str] = &[
    "metadata",
    "store",
    "service_tier",
    "safety_identifier",
    "stream_options.include_obfuscation",
    "messages[].name",
    "messages[].refusal",
    "messages[].annotations",
    "messages[].audio",
    "messages[].reasoning_details",
    "messages[].parsed",
    "messages[].tool_calls[].function.parsed_arguments",
    "messages[].content[].detail",
];

/// Request fields that are accepted only with the value that changes
/// nothing; any other value is rejected.
pub const NEUTRAL_ONLY: &[&str] = &[
    "n = 1",
    "frequency_penalty = 0",
    "presence_penalty = 0",
    "repetition_penalty = 1",
    "repeat_penalty = 1",
    "parallel_tool_calls = true",
    "logit_bias = {}",
    "modalities = [\"text\"]",
];

/// A parsed and checked chat completion request.
#[derive(Clone, Debug)]
pub struct ChatParams {
    /// The conversation for the tokenizer.
    pub chat: ChatRequest,
    /// The files of the pictures in `chat`, in its order; their places there are not known
    /// yet.
    pub pictures: Vec<PictureFile>,
    /// `stream`
    pub stream: bool,
    /// `stream_options.include_usage`
    pub include_usage: bool,
    /// `return_progress`
    pub return_progress: bool,
    /// `max_tokens` or `max_completion_tokens`
    pub max_tokens: Option<u32>,
    /// `stop`
    pub stop: Vec<String>,
    /// `seed`
    pub seed: Option<u64>,
    /// `temperature`, merged with the default
    pub temperature: f32,
    /// `top_p`, merged with the default
    pub top_p: f32,
    /// `top_k`, merged with the default
    pub top_k: u32,
    /// `min_p`, merged with the default
    pub min_p: f32,
    /// `top_logprobs` if `logprobs` is on
    pub logprobs: Option<u32>,
    /// The form the answer must have, from `response_format`, `tool_choice` and strict tools;
    /// `None`: any
    pub shape: Option<OutputShape>,
    /// Hash of `prompt_cache_key`, or of `user` without it
    pub conversation: Option<u64>,
    /// Text of `prediction` (the predicted output)
    pub prediction: Option<String>,
    /// Name of the reasoning effort in use
    pub reasoning_effort: Option<String>,
    /// `return_token_ids`: send the ids of the generated tokens along
    pub token_ids: bool,
    /// `draft`: compute draft rows for this request or not; absent: the engine decides
    pub draft: Option<bool>,
    /// `pass_rule`: how the writing requests share the rows of a pass; absent: the engine
    /// decides
    pub pass_rule: Option<String>,
    /// `service_tier: "flex"`, if the server heeds it: nobody waits for the answer
    pub background: bool,
    /// `service_tier: "priority"` or `"fast"`, if the server heeds it: somebody waits for it
    pub urgent: bool,
    /// Fields that were accepted without effect.
    pub ignored: Vec<String>,
    /// Changes the server made to the request, in words.
    pub adjusted: Vec<String>,
}

/// What parsing needs to know about the model and the server.
pub struct ParseContext<'a> {
    /// Whether `service_tier: "flex"` counts ([`crate::Config::background`]).
    pub background: bool,
    /// Whether `"priority"` and `"fast"` count there ([`crate::Config::priority`]).
    pub priority: bool,
    /// Capabilities of the selected model.
    pub capabilities: Capabilities,
    /// Reasoning efforts the model accepts.
    pub reasoning_efforts: &'a [String],
    /// The reasoning effort of the model when a request sets none.
    pub default_reasoning_effort: Option<&'a str>,
    /// Server defaults, already merged with the recommendation of the model
    /// vendor; a sampling field that is still `None` takes the neutral value.
    pub defaults: &'a Defaults,
}

/// The effort names clients send, weakest first.
const EFFORT_ORDER: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn effort_rank(name: &str) -> Option<usize> {
    EFFORT_ORDER.iter().position(|known| *known == name)
}

/// Maps a requested reasoning effort to one the model supports; `None` if
/// the model takes no reasoning effort at all.
///
/// A supported name is kept. `none` becomes the weakest supported effort
/// (unless the model supports `none` itself). Any other known name becomes
/// the next stronger supported effort, or the strongest one if there is no
/// stronger. A name outside the known order becomes the default of the
/// model.
pub fn map_reasoning_effort(
    requested: &str,
    supported: &[String],
    default: Option<&str>,
) -> Option<String> {
    if supported.is_empty() {
        return None;
    }
    if supported.iter().any(|name| name == requested) {
        return Some(requested.to_owned());
    }
    let mut ranked: Vec<(usize, &String)> = supported
        .iter()
        .filter_map(|name| Some((effort_rank(name)?, name)))
        .collect();
    ranked.sort();
    let fallback = || {
        default
            .filter(|name| supported.iter().any(|known| known == name))
            .map_or_else(|| supported[0].clone(), str::to_owned)
    };
    let (Some(rank), Some(weakest), Some(strongest)) =
        (effort_rank(requested), ranked.first(), ranked.last())
    else {
        return Some(fallback());
    };
    if rank == 0 {
        return Some(weakest.1.clone());
    }
    let next = ranked.iter().find(|(known, _)| *known > rank);
    Some(next.unwrap_or(strongest).1.clone())
}

/// A client-chosen name as it may appear in a header and in the log.
fn plain_name(name: &str) -> String {
    name.chars()
        .take(32)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// Most values in the JSON of a request body. A value of two bytes takes up to some hundred bytes
/// once it is read, so the size of the body alone does not limit the memory.
const MAX_VALUES: usize = 1 << 18;

/// Whether `body` has more than [`MAX_VALUES`] values: every one follows a bracket or a comma.
/// What stands in strings does not count.
fn has_too_many_values(body: &[u8]) -> bool {
    if body.len() <= MAX_VALUES {
        return false;
    }
    let (mut values, mut in_string, mut escaped) = (0, false, false);
    for &byte in body {
        if in_string {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b',' | b'[' | b'{' => values += 1,
                _ => {}
            }
        }
    }
    values > MAX_VALUES
}

/// Changes to messages that are named one by one; of more only the number is.
pub(crate) const MAX_NAMED: usize = 8;

/// The fields of a request body, not yet interpreted, and the conversation if another route has
/// read it already.
pub struct RawBody(HashMap<String, Box<RawValue>>, Option<Conversation>);

/// The messages of a request.
#[derive(Debug, Default)]
pub(crate) struct Conversation {
    /// The messages, as the tokenizer takes them.
    pub messages: Vec<Message>,
    /// The files of their pictures; `None`: the engine takes no pictures.
    pub files: Option<Vec<PictureFile>>,
    /// See [`ChatParams::ignored`].
    pub ignored: Vec<String>,
    /// See [`ChatParams::adjusted`].
    pub adjusted: Vec<String>,
}

/// FNV-1a, to turn `prompt_cache_key` into a stable conversation id.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn expected(param: &str, what: &str, got: &Value) -> ApiError {
    ApiError::invalid(param, format!("expected {what}, got {}", type_name(got)))
}

fn as_bool(param: &str, value: &Value) -> Result<bool, ApiError> {
    value
        .as_bool()
        .ok_or_else(|| expected(param, "a boolean", value))
}

fn as_str<'v>(param: &str, value: &'v Value) -> Result<&'v str, ApiError> {
    value
        .as_str()
        .ok_or_else(|| expected(param, "a string", value))
}

fn as_f64(param: &str, value: &Value) -> Result<f64, ApiError> {
    match value.as_f64() {
        Some(number) if number.is_finite() => Ok(number),
        _ => Err(expected(param, "a number", value)),
    }
}

fn as_u32(param: &str, value: &Value) -> Result<u32, ApiError> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .ok_or_else(|| expected(param, "a non-negative integer below 2^32", value))
}

impl RawBody {
    /// Splits a request body into its top-level fields. `null` fields count
    /// as absent.
    pub fn parse(body: &[u8]) -> Result<Self, ApiError> {
        if has_too_many_values(body) {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "too_many_values",
                format!("The request body has more than {MAX_VALUES} JSON values."),
            ));
        }
        let mut fields: HashMap<String, Box<RawValue>> =
            serde_json::from_slice(body).map_err(|e| {
                ApiError::new(
                    400,
                    "invalid_request_error",
                    "invalid_json",
                    format!("The request body is not a JSON object: {e}"),
                )
            })?;
        fields.retain(|_, raw| raw.get() != "null");
        Ok(RawBody(fields, None))
    }

    /// The names of the fields, sorted.
    pub(crate) fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.0.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Takes a field out.
    pub(crate) fn take(&mut self, name: &str) -> Option<Box<RawValue>> {
        self.0.remove(name)
    }

    /// Sets a field to a JSON text made of checked pieces.
    pub(crate) fn put(&mut self, name: &str, json: String) {
        if let Ok(value) = RawValue::from_string(json) {
            self.0.insert(name.to_owned(), value);
        }
    }

    /// Sets the messages, in place of the field `messages`.
    pub(crate) fn set_conversation(&mut self, conversation: Conversation) {
        self.1 = Some(conversation);
    }

    /// The `model` field.
    pub fn model(&self) -> Result<Option<String>, ApiError> {
        match self.value("model")? {
            Some(value) => Ok(Some(as_str("model", &value)?.to_owned())),
            None => Ok(None),
        }
    }

    fn value(&self, name: &str) -> Result<Option<Value>, ApiError> {
        match self.0.get(name) {
            Some(raw) => serde_json::from_str(raw.get())
                .map(Some)
                .map_err(|e| ApiError::invalid(name, e.to_string())),
            None => Ok(None),
        }
    }

    fn typed<'a, T: Deserialize<'a>>(&'a self, name: &str) -> Result<Option<T>, ApiError> {
        match self.0.get(name) {
            Some(raw) => serde_json::from_str(raw.get())
                .map(Some)
                .map_err(|e| ApiError::invalid(name, e.to_string())),
            None => Ok(None),
        }
    }

    /// Interprets all fields.
    pub fn into_params(mut self, context: &ParseContext<'_>) -> Result<ChatParams, ApiError> {
        let mut ignored = Vec::new();
        for name in self.names() {
            self.check_name(name, &mut ignored)?;
        }
        // Any other tier, and any other type, changes nothing and stays in the list.
        let tier = match self.value("service_tier")? {
            Some(Value::String(tier)) => tier,
            _ => String::new(),
        };
        let background = context.background && tier == "flex";
        let urgent = context.priority && matches!(tier.as_str(), "priority" | "fast");
        if background || urgent {
            ignored.retain(|name| name != "service_tier");
        }

        let mut adjusted = Vec::new();
        let mut files = context.capabilities.pictures.map(|_| Vec::new());
        let messages = if let Some(mut read) = self.1.take() {
            ignored.append(&mut read.ignored);
            adjusted = read.adjusted;
            let more = adjusted.len().saturating_sub(MAX_NAMED);
            if more > 0 {
                adjusted.truncate(MAX_NAMED);
                adjusted.push(format!("{more} more changes to messages"));
            }
            files = read.files;
            read.messages
        } else {
            let messages = self
                .value("messages")?
                .ok_or_else(|| ApiError::invalid("messages", "the field is required"))?;
            parse_messages(&messages, &mut ignored, &mut adjusted, &mut files)?
        };
        let mut chat = ChatRequest {
            messages,
            ..ChatRequest::default()
        };

        let stream = self.flag("stream")?;
        let mut include_usage = false;
        if let Some(options) = self.value("stream_options")? {
            if !stream {
                return Err(ApiError::invalid(
                    "stream_options",
                    "only allowed when 'stream' is true",
                ));
            }
            let object = options
                .as_object()
                .ok_or_else(|| expected("stream_options", "an object", &options))?;
            for (key, value) in object {
                let param = format!("stream_options.{key}");
                match key.as_str() {
                    "include_usage" => include_usage = as_bool(&param, value)?,
                    "include_obfuscation" => ignored.push(param),
                    _ => return Err(ApiError::unsupported(param, "")),
                }
            }
        }

        let mut max_tokens = None;
        for name in ["max_tokens", "max_completion_tokens"] {
            if let Some(value) = self.value(name)? {
                let number = as_u32(name, &value)?;
                if number == 0 {
                    return Err(ApiError::invalid(name, "must be at least 1"));
                }
                if max_tokens.is_some_and(|other| other != number) {
                    return Err(ApiError::invalid(
                        name,
                        "differs from 'max_tokens'; send one of the two",
                    ));
                }
                max_tokens = Some(number);
            }
        }

        let mut stop = Vec::new();
        match self.value("stop")? {
            None => {}
            Some(Value::String(text)) => stop.push(text),
            Some(Value::Array(items)) => {
                for (index, item) in items.iter().enumerate() {
                    stop.push(as_str(&format!("stop[{index}]"), item)?.to_owned());
                }
            }
            Some(other) => return Err(expected("stop", "a string or an array of strings", &other)),
        }
        if stop.len() > 16 {
            return Err(ApiError::invalid("stop", "at most 16 stop strings"));
        }
        if stop.iter().any(String::is_empty) {
            return Err(ApiError::invalid("stop", "a stop string must not be empty"));
        }

        let seed = match self.value("seed")? {
            None => None,
            Some(value) => Some(match (value.as_u64(), value.as_i64()) {
                (Some(seed), _) => seed,
                (None, Some(seed)) => seed.cast_unsigned(),
                _ => return Err(expected("seed", "an integer", &value)),
            }),
        };

        let defaults = context.defaults;
        let temperature = match self.value("temperature")? {
            None => defaults.temperature.unwrap_or(1.0),
            Some(value) => {
                let number = as_f64("temperature", &value)?;
                if !(0.0..=100.0).contains(&number) {
                    return Err(ApiError::invalid("temperature", "must be from 0 to 100"));
                }
                number as f32
            }
        };
        let top_p = match self.value("top_p")? {
            None => defaults.top_p.unwrap_or(1.0),
            Some(value) => {
                let number = as_f64("top_p", &value)?;
                if !(number > 0.0 && number <= 1.0) {
                    return Err(ApiError::invalid("top_p", "must be above 0 and at most 1"));
                }
                number as f32
            }
        };
        let top_k = match self.value("top_k")? {
            None => defaults.top_k.unwrap_or(0),
            Some(value) => as_u32("top_k", &value)?,
        };
        let min_p = match self.value("min_p")? {
            None => defaults.min_p.unwrap_or(0.0),
            Some(value) => {
                let number = as_f64("min_p", &value)?;
                if !(0.0..=1.0).contains(&number) {
                    return Err(ApiError::invalid("min_p", "must be from 0 to 1"));
                }
                number as f32
            }
        };

        let mut effort_param = "reasoning_effort";
        let mut effort_name = match self.value("reasoning_effort")? {
            Some(value) => Some(as_str("reasoning_effort", &value)?.to_owned()),
            None => None,
        };
        let mut reasoning_off = false;
        // The nested form some clients send: {"enabled": true, "effort": "high"}.
        if let Some(reasoning) = self.value("reasoning")? {
            let object = reasoning
                .as_object()
                .ok_or_else(|| expected("reasoning", "an object", &reasoning))?;
            for (key, value) in object {
                let param = format!("reasoning.{key}");
                match key.as_str() {
                    _ if value.is_null() => {}
                    "effort" => {
                        let name = as_str(&param, value)?;
                        if effort_name.as_deref().is_some_and(|other| other != name) {
                            return Err(ApiError::invalid(
                                param,
                                "differs from 'reasoning_effort'; send one of the two",
                            ));
                        }
                        effort_name = Some(name.to_owned());
                        effort_param = "reasoning.effort";
                    }
                    "enabled" => reasoning_off = !as_bool(&param, value)?,
                    _ => return Err(ApiError::unsupported(param, "")),
                }
            }
        }
        // An effort the model does not have is never refused and never
        // changed silently: it is mapped to a supported one and the change
        // is reported with the old and the new value.
        let supported = context.reasoning_efforts;
        let (wanted, wanted_label) = if reasoning_off {
            (
                Some("none".to_owned()),
                "reasoning.enabled false".to_owned(),
            )
        } else if let Some(name) = effort_name {
            let label = format!("{effort_param} '{}'", plain_name(&name));
            (Some(name), label)
        } else if let Some(name) = defaults.reasoning_effort.clone() {
            let label = format!("MOE_DEFAULT_REASONING_EFFORT '{}'", plain_name(&name));
            (Some(name), label)
        } else {
            (None, String::new())
        };
        let mut effort_name = None;
        if let Some(wanted) = wanted {
            let mapped = map_reasoning_effort(&wanted, supported, context.default_reasoning_effort);
            match &mapped {
                Some(name) if *name == wanted => {}
                Some(name) => {
                    let why = if wanted == "none" {
                        "this model cannot answer without reasoning; "
                    } else {
                        ""
                    };
                    adjusted.push(format!(
                        "{wanted_label} changed to reasoning_effort '{name}' ({why}supported: {})",
                        supported.join("/")
                    ));
                }
                None => adjusted.push(format!(
                    "{wanted_label} dropped (this model takes no reasoning effort)"
                )),
            }
            if let Some(name) = &mapped {
                // A supported name the prompt format does not know cannot
                // happen with a real tokenizer file; refuse it by name.
                let effort = ReasoningEffort::from_name(name).ok_or_else(|| {
                    ApiError::invalid(
                        effort_param,
                        format!("this model accepts {}", supported.join(", ")),
                    )
                })?;
                chat.reasoning_effort = Some(effort);
            }
            effort_name = mapped;
        }

        let logprobs_on = self.flag("logprobs")?;
        let top_logprobs = match self.value("top_logprobs")? {
            None => None,
            Some(value) => Some(as_u32("top_logprobs", &value)?),
        };
        let capabilities = context.capabilities;
        let logprobs = match (logprobs_on, top_logprobs) {
            (false, None) => None,
            (false, Some(_)) => {
                return Err(ApiError::invalid(
                    "top_logprobs",
                    "only allowed when 'logprobs' is true",
                ));
            }
            (true, top) => {
                if !capabilities.logprobs {
                    return Err(ApiError::unsupported(
                        "logprobs",
                        "The engine does not report log probabilities.",
                    ));
                }
                let top = top.unwrap_or(0);
                if top > capabilities.max_top_logprobs.min(20) {
                    return Err(ApiError::invalid(
                        "top_logprobs",
                        format!("must be at most {}", capabilities.max_top_logprobs.min(20)),
                    ));
                }
                Some(top)
            }
        };

        let mut shape = OutputShape::default();
        let masked = |param: &str, message: &str| {
            if capabilities.grammar {
                Ok(())
            } else {
                Err(ApiError::unsupported(param, message))
            }
        };
        // The one function a request asks for.
        let mut forced = None;
        let tool_choice = match self.value("tool_choice")? {
            None => "auto".to_owned(),
            Some(Value::String(choice)) => choice,
            Some(Value::Object(choice)) => {
                masked(
                    "tool_choice",
                    "Forcing a function needs grammar masking, which is not available; use \"auto\" or \"none\".",
                )?;
                let name = choice.get("function").and_then(|f| f.get("name"));
                let (Some("function"), Some(name)) = (
                    choice.get("type").and_then(Value::as_str),
                    name.and_then(Value::as_str),
                ) else {
                    return Err(ApiError::invalid(
                        "tool_choice",
                        "expected {\"type\": \"function\", \"function\": {\"name\": ...}}",
                    ));
                };
                forced = Some(name.to_owned());
                "required".to_owned()
            }
            Some(other) => return Err(expected("tool_choice", "a string or an object", &other)),
        };
        let use_tools = match tool_choice.as_str() {
            "auto" => true,
            "none" => false,
            "required" => {
                masked(
                    "tool_choice",
                    "\"required\" needs grammar masking, which is not available; use \"auto\" or \"none\".",
                )?;
                shape.must_call = true;
                true
            }
            _ => {
                return Err(ApiError::invalid(
                    "tool_choice",
                    if capabilities.grammar {
                        "expected \"auto\", \"none\", \"required\" or a function"
                    } else {
                        "expected \"auto\" or \"none\""
                    },
                ));
            }
        };
        let tools: Vec<RawTool> = self.typed("tools")?.unwrap_or_default();
        for (index, tool) in tools.into_iter().enumerate() {
            let param = format!("tools[{index}]");
            if tool.kind != "function" {
                return Err(ApiError::unsupported(
                    format!("{param}.type"),
                    "Only tools of type \"function\" are supported.",
                ));
            }
            let strict = tool.function.strict == Some(true);
            if strict {
                masked(
                    &format!("{param}.function.strict"),
                    "Strict tool arguments need grammar masking, which is not available.",
                )?;
            }
            if use_tools {
                // All tools stay in the prompt; a forced one is the only one that can be called.
                if forced
                    .as_ref()
                    .is_none_or(|name| *name == tool.function.name)
                {
                    shape.tools.push(ToolShape::new(
                        &tool.function.name,
                        strict,
                        tool.function.parameters.as_ref().map(|raw| raw.get()),
                        format!("{param}.function.parameters"),
                    ));
                }
                chat.tools.push(Tool {
                    name: tool.function.name,
                    description: tool.function.description.unwrap_or_default(),
                    // Without parameters an empty object, as Mistral's own library writes it.
                    parameters: tool
                        .function
                        .parameters
                        .map_or_else(|| "{}".to_owned(), |raw| raw.get().to_owned()),
                });
            }
        }

        if shape.must_call && shape.tools.is_empty() {
            return Err(ApiError::invalid(
                "tool_choice",
                match &forced {
                    Some(_) => "the function is not among 'tools'",
                    None => "\"required\" needs 'tools'",
                },
            ));
        }
        shape.one_call = forced.is_some();

        if let Some(format) = self.typed::<RawResponseFormat>("response_format")? {
            let no_masking = |kind: &str| {
                ApiError::unsupported(
                    "response_format",
                    format!(
                        "The engine has no grammar masking, so \"{kind}\" output cannot be guaranteed; the request is rejected instead of answered with possibly invalid JSON."
                    ),
                )
                .with_code("unsupported_response_format")
            };
            match format.kind.as_str() {
                "text" => {}
                "json_object" => {
                    if !capabilities.grammar {
                        return Err(no_masking("json_object"));
                    }
                    chat.response_format = ResponseFormat::JsonObject;
                    shape.grammar = Some(Grammar::JsonObject);
                }
                "json_schema" => {
                    if !capabilities.grammar {
                        return Err(no_masking("json_schema"));
                    }
                    let schema =
                        format
                            .json_schema
                            .and_then(|spec| spec.schema)
                            .ok_or_else(|| {
                                ApiError::invalid(
                                    "response_format.json_schema.schema",
                                    "the field is required",
                                )
                            })?;
                    if !schema.get().starts_with('{') {
                        return Err(ApiError::invalid(
                            "response_format.json_schema.schema",
                            "expected an object",
                        ));
                    }
                    chat.response_format = ResponseFormat::JsonSchema(schema.get().to_owned());
                    shape.grammar = Some(Grammar::JsonSchema(schema.get().to_owned()));
                }
                _ => {
                    return Err(ApiError::invalid(
                        "response_format.type",
                        "expected \"text\", \"json_object\" or \"json_schema\"",
                    ));
                }
            }
        }

        chat.continue_final_message = self.flag("continue_final_message")?;
        let conversation = match (self.value("prompt_cache_key")?, self.value("user")?) {
            (Some(value), _) => Some(fnv1a64(as_str("prompt_cache_key", &value)?.as_bytes())),
            // Another name space, so that a user name never collides with a cache key.
            (None, Some(value)) => {
                let user = as_str("user", &value)?;
                Some(fnv1a64(format!("user:{user}").as_bytes()))
            }
            (None, None) => None,
        };
        let prediction = match self.typed::<RawPrediction>("prediction")? {
            None => None,
            Some(prediction) => {
                if prediction.kind != "content" {
                    return Err(ApiError::invalid("prediction.type", "expected \"content\""));
                }
                Some(match prediction.content {
                    RawPredictionContent::Text(text) => text,
                    RawPredictionContent::Parts(parts) => {
                        let mut text = String::new();
                        for part in parts {
                            if part.kind != "text" {
                                return Err(ApiError::invalid(
                                    "prediction.content",
                                    "expected parts of type \"text\"",
                                ));
                            }
                            text.push_str(&part.text);
                        }
                        text
                    }
                })
            }
        };
        ignored.sort();
        ignored.dedup();

        Ok(ChatParams {
            chat,
            pictures: files.unwrap_or_default(),
            stream,
            include_usage,
            return_progress: self.flag("return_progress")?,
            max_tokens,
            stop,
            seed,
            temperature,
            top_p,
            top_k,
            min_p,
            logprobs,
            shape: (!shape.is_free()).then_some(shape),
            conversation,
            prediction,
            reasoning_effort: effort_name,
            token_ids: self.flag("return_token_ids")?,
            draft: self
                .value("draft")?
                .map(|value| as_bool("draft", &value))
                .transpose()?,
            pass_rule: self
                .value("pass_rule")?
                .map(|value| match as_str("pass_rule", &value)? {
                    rule @ ("limits" | "count" | "cost") => Ok(rule.to_owned()),
                    _ => Err(expected(
                        "pass_rule",
                        "\"limits\", \"count\" or \"cost\"",
                        &value,
                    )),
                })
                .transpose()?,
            background,
            urgent,
            ignored,
            adjusted,
        })
    }

    fn flag(&self, name: &str) -> Result<bool, ApiError> {
        match self.value(name)? {
            Some(value) => as_bool(name, &value),
            None => Ok(false),
        }
    }

    /// Sorts a top-level field into used, ignored (harmless) or rejected.
    fn check_name(&self, name: &str, ignored: &mut Vec<String>) -> Result<(), ApiError> {
        let number = |neutral: f64| -> Result<(), ApiError> {
            let value = self.value(name)?.unwrap_or(Value::Null);
            if as_f64(name, &value)? == neutral {
                Ok(())
            } else {
                Err(ApiError::unsupported(
                    name,
                    format!("Only the neutral value {neutral} is accepted."),
                ))
            }
        };
        match name {
            "model"
            | "messages"
            | "stream"
            | "stream_options"
            | "max_tokens"
            | "max_completion_tokens"
            | "stop"
            | "seed"
            | "temperature"
            | "top_p"
            | "top_k"
            | "min_p"
            | "reasoning_effort"
            | "reasoning"
            | "logprobs"
            | "top_logprobs"
            | "tools"
            | "tool_choice"
            | "response_format"
            | "prompt_cache_key"
            | "user"
            | "prediction"
            | "return_progress"
            | "return_token_ids"
            | "draft"
            | "pass_rule"
            | "continue_final_message" => Ok(()),
            "metadata" | "store" | "service_tier" | "safety_identifier" => {
                ignored.push(name.to_owned());
                Ok(())
            }
            "n" => {
                let value = self.value(name)?.unwrap_or(Value::Null);
                if as_u32(name, &value)? == 1 {
                    Ok(())
                } else {
                    Err(ApiError::unsupported(name, "Only n = 1 is supported."))
                }
            }
            "frequency_penalty" | "presence_penalty" => number(0.0),
            "repetition_penalty" | "repeat_penalty" => number(1.0),
            "parallel_tool_calls" => {
                let value = self.value(name)?.unwrap_or(Value::Null);
                if as_bool(name, &value)? {
                    Ok(())
                } else {
                    Err(ApiError::unsupported(
                        name,
                        "Limiting the answer to one tool call is not supported.",
                    ))
                }
            }
            "logit_bias" => match self.value(name)? {
                Some(Value::Object(map)) if map.is_empty() => Ok(()),
                Some(Value::Object(_)) => Err(ApiError::unsupported(
                    name,
                    "Only an empty object is accepted.",
                )),
                Some(other) => Err(expected(name, "an object", &other)),
                None => Ok(()),
            },
            "modalities" => match self.value(name)? {
                Some(Value::Array(items)) if items.iter().all(|item| item == "text") => Ok(()),
                _ => Err(ApiError::unsupported(name, "Only [\"text\"] is supported.")),
            },
            "functions" | "function_call" => Err(ApiError::unsupported(
                name,
                "Use 'tools' and 'tool_choice' instead.",
            )),
            "enable_thinking" | "max_thinking_tokens" | "thinking" => Err(ApiError::unsupported(
                name,
                "Use 'reasoning_effort' to steer reasoning.",
            )),
            _ => Err(ApiError::unsupported(name, "")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTool {
    #[serde(rename = "type")]
    kind: String,
    function: RawFunction,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFunction {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Box<RawValue>>,
    #[serde(default)]
    strict: Option<bool>,
}

/// `prediction`: `{"type": "content", "content": text or a list of text parts}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPrediction {
    #[serde(rename = "type")]
    kind: String,
    content: RawPredictionContent,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawPredictionContent {
    Text(String),
    Parts(Vec<RawTextPart>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTextPart {
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<RawJsonSchema>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawJsonSchema {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    schema: Option<Box<RawValue>>,
    #[serde(default)]
    strict: Option<bool>,
}

/// The parts of a `content` field that may be a string, `null` or a list of parts. The files of
/// pictures go to `files`; `None`: the engine takes no pictures.
fn parse_content(
    param: &str,
    value: Option<&Value>,
    ignored: &mut Vec<String>,
    files: &mut Option<Vec<PictureFile>>,
) -> Result<Vec<ContentPart>, ApiError> {
    let mut parts = Vec::new();
    match value {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => parts.push(ContentPart::Text(text.clone())),
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                let param = format!("{param}[{index}]");
                let object = item
                    .as_object()
                    .ok_or_else(|| expected(&param, "an object", item))?;
                let kind = object.get("type").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::invalid(format!("{param}.type"), "expected a string")
                })?;
                match kind {
                    "text" => {
                        let text = object.get("text").unwrap_or(&Value::Null);
                        parts.push(ContentPart::Text(
                            as_str(&format!("{param}.text"), text)?.to_owned(),
                        ));
                        if let Some(key) =
                            object.keys().find(|key| *key != "type" && *key != "text")
                        {
                            return Err(ApiError::unsupported(format!("{param}.{key}"), ""));
                        }
                    }
                    "image_url" | "input_image" => {
                        let file = pictures::from_part(&param, object, files.is_some(), ignored)?;
                        files.get_or_insert_default().push(file);
                        // Its size is known once the file is decoded.
                        parts.push(ContentPart::Image(ImageTokens {
                            first: None,
                            cols: 0,
                            rows: 0,
                        }));
                    }
                    other => {
                        return Err(ApiError::unsupported(
                            param,
                            format!("Content parts of type \"{other}\" are not supported."),
                        )
                        .with_code("unsupported_content"));
                    }
                }
            }
        }
        Some(other) => {
            return Err(expected(
                param,
                "a string, null or an array of content parts",
                other,
            ));
        }
    }
    Ok(parts)
}

fn joined_text(parts: Vec<ContentPart>) -> String {
    let mut text = String::new();
    for part in parts {
        if let ContentPart::Text(piece) = part {
            text.push_str(&piece);
        }
    }
    text
}

fn parse_messages(
    value: &Value,
    ignored: &mut Vec<String>,
    adjusted: &mut Vec<String>,
    files: &mut Option<Vec<PictureFile>>,
) -> Result<Vec<Message>, ApiError> {
    let items = value
        .as_array()
        .ok_or_else(|| expected("messages", "an array", value))?;
    if items.is_empty() {
        return Err(ApiError::invalid("messages", "must not be empty"));
    }
    let mut messages = Vec::with_capacity(items.len());
    let mut left_out = 0;
    for (index, item) in items.iter().enumerate() {
        let at = format!("messages[{index}]");
        let object = item
            .as_object()
            .ok_or_else(|| expected(&at, "an object", item))?;
        let role = object.get("role").unwrap_or(&Value::Null);
        let role = as_str(&format!("{at}.role"), role)?;
        let allowed: &[&str] = match role {
            "system" | "developer" | "user" => &[],
            "assistant" => &["tool_calls", "reasoning_content", "reasoning", "prefix"],
            "tool" => &["tool_call_id"],
            _ => {
                return Err(ApiError::invalid(
                    format!("{at}.role"),
                    "expected system, developer, user, assistant or tool",
                ));
            }
        };
        for (key, field) in object {
            match key.as_str() {
                "role" | "content" => {}
                key if allowed.contains(&key) => {}
                // Harmless: not part of the prompt format.
                "name" | "refusal" | "annotations" | "audio" | "reasoning_details" | "parsed"
                | "function_call" => {
                    if !field.is_null() {
                        if key == "function_call" {
                            return Err(ApiError::unsupported(
                                format!("{at}.function_call"),
                                "Use 'tool_calls' instead.",
                            ));
                        }
                        ignored.push(format!("messages[].{key}"));
                    }
                }
                // As in the body itself, `null` counts as absent.
                _ if field.is_null() => {}
                _ => return Err(ApiError::unsupported(format!("{at}.{key}"), "")),
            }
        }
        let content_param = format!("{at}.content");
        let content = parse_content(&content_param, object.get("content"), ignored, files)?;
        let has_picture = content.iter().any(|p| matches!(p, ContentPart::Image(_)));
        if has_picture && !matches!(role, "user" | "tool") {
            return Err(ApiError::unsupported(
                content_param,
                "Pictures can only stand in user and tool messages.",
            )
            .with_code("unsupported_content"));
        }
        let message = match role {
            "system" | "developer" => Message::System {
                content: joined_text(content),
            },
            "user" => Message::User { content },
            "tool" => {
                let id = object.get("tool_call_id").unwrap_or(&Value::Null);
                Message::Tool {
                    tool_call_id: as_str(&format!("{at}.tool_call_id"), id)?.to_owned(),
                    content,
                }
            }
            _ => {
                let mut thinking = String::new();
                for key in ["reasoning_content", "reasoning"] {
                    match object.get(key) {
                        None | Some(Value::Null) => {}
                        Some(Value::String(text)) => {
                            if thinking.is_empty() {
                                thinking.clone_from(text);
                            }
                        }
                        Some(other) => {
                            return Err(expected(&format!("{at}.{key}"), "a string", other));
                        }
                    }
                }
                let text = joined_text(content);
                let mut parts = Vec::new();
                if !thinking.is_empty() {
                    parts.push(ContentPart::Thinking {
                        text: thinking,
                        closed: true,
                    });
                }
                let tool_calls = parse_tool_calls(&at, object.get("tool_calls"), ignored)?;
                if !text.is_empty() {
                    parts.push(ContentPart::Text(text));
                }
                // An answer that was cut off inside its reasoning comes back
                // with no content at all. The prompt format has no empty
                // assistant turn and would refuse the whole conversation, so
                // the message is left out, and that is reported.
                if parts.is_empty() && tool_calls.is_empty() {
                    left_out += 1;
                    if left_out <= MAX_NAMED {
                        adjusted.push(format!(
                            "{at} left out (assistant message without content or tool calls)"
                        ));
                    }
                    continue;
                }
                let prefix = match object.get("prefix") {
                    None | Some(Value::Null) => false,
                    Some(value) => as_bool(&format!("{at}.prefix"), value)?,
                };
                Message::Assistant {
                    content: parts,
                    tool_calls,
                    prefix,
                }
            }
        };
        messages.push(message);
    }
    if left_out > MAX_NAMED {
        let more = left_out - MAX_NAMED;
        adjusted.push(format!("{more} more messages left out for the same reason"));
    }
    Ok(messages)
}

fn parse_tool_calls(
    at: &str,
    value: Option<&Value>,
    ignored: &mut Vec<String>,
) -> Result<Vec<ToolCall>, ApiError> {
    let items = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(other) => return Err(expected(&format!("{at}.tool_calls"), "an array", other)),
    };
    let mut calls = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let at = format!("{at}.tool_calls[{index}]");
        let object = item
            .as_object()
            .ok_or_else(|| expected(&at, "an object", item))?;
        let mut call = ToolCall {
            id: String::new(),
            name: String::new(),
            arguments: String::new(),
        };
        let mut has_function = false;
        for (key, field) in object {
            let param = format!("{at}.{key}");
            match key.as_str() {
                "id" => call.id = as_str(&param, field)?.to_owned(),
                "type" => {
                    if as_str(&param, field)? != "function" {
                        return Err(ApiError::invalid(param, "expected \"function\""));
                    }
                }
                "index" => {}
                "function" => {
                    has_function = true;
                    let function = field
                        .as_object()
                        .ok_or_else(|| expected(&param, "an object", field))?;
                    for (key, field) in function {
                        let param = format!("{param}.{key}");
                        match key.as_str() {
                            "name" => call.name = as_str(&param, field)?.to_owned(),
                            "arguments" => {
                                call.arguments = match field {
                                    Value::String(text) => text.clone(),
                                    Value::Object(_) => field.to_string(),
                                    Value::Null => String::new(),
                                    other => {
                                        return Err(expected(
                                            &param,
                                            "a string with JSON text",
                                            other,
                                        ));
                                    }
                                }
                            }
                            _ if field.is_null() => {}
                            // Client libraries keep the parsed arguments beside the text.
                            "parsed_arguments" => ignored.push(
                                "messages[].tool_calls[].function.parsed_arguments".to_owned(),
                            ),
                            _ => return Err(ApiError::unsupported(param, "")),
                        }
                    }
                }
                _ if field.is_null() => {}
                _ => return Err(ApiError::unsupported(param, "")),
            }
        }
        if !has_function {
            return Err(ApiError::invalid(
                format!("{at}.function"),
                "the field is required",
            ));
        }
        calls.push(call);
    }
    Ok(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(requested: &str, supported: &[&str], default: Option<&str>) -> Option<String> {
        let supported: Vec<String> = supported.iter().map(|name| (*name).to_owned()).collect();
        map_reasoning_effort(requested, &supported, default)
    }

    #[test]
    fn efforts_of_mistral_5_nano() {
        let model = ["low", "high", "max"];
        for (requested, used) in [
            ("low", "low"),
            ("high", "high"),
            ("max", "max"),
            ("none", "low"),
            ("minimal", "low"),
            ("medium", "high"),
            ("xhigh", "max"),
            // Not in the order clients use: the default of the model.
            ("ultra", "high"),
            ("", "high"),
            ("HIGH", "high"),
        ] {
            assert_eq!(
                map(requested, &model, Some("high")).as_deref(),
                Some(used),
                "{requested}"
            );
        }
    }

    #[test]
    fn other_sets_of_efforts() {
        // A model that can answer without reasoning keeps `none`.
        let with_off = ["none", "low", "medium", "high"];
        assert_eq!(
            map("none", &with_off, Some("medium")).as_deref(),
            Some("none")
        );
        assert_eq!(
            map("minimal", &with_off, Some("medium")).as_deref(),
            Some("low")
        );
        // Above the strongest: the strongest.
        assert_eq!(
            map("xhigh", &with_off, Some("medium")).as_deref(),
            Some("high")
        );
        assert_eq!(
            map("max", &with_off, Some("medium")).as_deref(),
            Some("high")
        );
        // One effort only: everything becomes it.
        for requested in ["none", "low", "max", "strange"] {
            assert_eq!(map(requested, &["high"], None).as_deref(), Some("high"));
        }
        // The order of the list does not matter.
        assert_eq!(
            map("medium", &["max", "low", "high"], None).as_deref(),
            Some("high")
        );
        assert_eq!(
            map("none", &["max", "low", "high"], None).as_deref(),
            Some("low")
        );
        // An unknown name without a usable default: the first listed effort.
        assert_eq!(
            map("strange", &["max", "low"], Some("gone")).as_deref(),
            Some("max")
        );
        // A model without reasoning efforts takes none.
        assert_eq!(map("high", &[], Some("high")), None);
        assert_eq!(map("none", &[], None), None);
    }

    #[test]
    fn client_names_are_made_plain() {
        assert_eq!(plain_name("medium"), "medium");
        assert_eq!(plain_name("a b\r\nX-Evil: 1"), "a?b??X-Evil??1");
        assert_eq!(plain_name(&"x".repeat(100)).len(), 32);
        assert_eq!(plain_name("h\u{f6}her"), "h?her");
    }
}
