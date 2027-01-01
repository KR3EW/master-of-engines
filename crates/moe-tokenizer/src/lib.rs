//! Tokenizers and prompt formats.
//!
//! This crate implements the tekken tokenizer of Mistral models and the
//! Mistral prompt format v15 (the one of Mistral 5), without any tokenizer
//! library underneath:
//!
//! * [`Tekken`] loads `tekken.json` and converts between text and token ids.
//! * [`StreamDecoder`] decodes generated tokens one at a time and holds back
//!   incomplete UTF-8 sequences.
//! * [`PromptFormat`] turns a [`ChatRequest`] (system text, user and
//!   assistant turns, tools, tool results, reasoning effort) into the prompt
//!   tokens.
//! * [`OutputParser`] splits generated tokens into reasoning, answer text and
//!   tool calls.
//!
//! Its results are checked token for token against `mistral-common`, the
//! library of the model vendor
//!
//! ```no_run
//! use moe_tokenizer::{ChatRequest, Message, PromptFormat, Tekken};
//!
//! let tokenizer = Tekken::from_file("/path/to/model/tekken.json")?;
//! let format = PromptFormat::new(&tokenizer)?;
//!
//! let request = ChatRequest {
//!     messages: vec![Message::system("You are terse."), Message::user("Name three primes.")],
//!     ..ChatRequest::default()
//! };
//! let prompt = format.encode_chat(&request)?;
//!
//! // ... run the model on `prompt.tokens`, then parse what it generates:
//! # let generated: Vec<u32> = Vec::new();
//! let output = format.output_parser().start_in_thinking(prompt.ends_in_thinking).parse(&generated)?;
//! println!("{}", output.text);
//! # Ok::<(), moe_tokenizer::Error>(())
//! ```

#![warn(missing_docs)]

mod base64;
mod bpe;
mod decode;
mod error;
mod parser;
mod pretok;
mod prompt;
mod pyjson;
mod tekken;
mod unicode;
mod unicode_tables;

pub use decode::StreamDecoder;
pub use error::{Error, Result};
pub use parser::{OutputEvent, OutputParser, ParsedOutput, ParsedToolCall};
pub use prompt::{
    ChatRequest, ContentPart, ControlTokens, EncodedPrompt, ImageTokens, Message, PromptFormat,
    ReasoningEffort, ResponseFormat, Tool, ToolCall, is_function_name,
};
pub use tekken::{
    ImageConfig, ModelSettingsSpec, ReasoningEffortSpec, SpecialToken, SpecialTokenPolicy, Tekken,
};
pub use unicode::UNICODE_VERSION;

/// `json.dumps(json.loads(text), ensure_ascii=False)` of Python, or `None`
/// if Python would reject `text`. Exposed for the tests against the
/// reference library.
#[doc(hidden)]
pub fn python_json_normalize(text: &str) -> Option<String> {
    pyjson::normalize(text)
}
