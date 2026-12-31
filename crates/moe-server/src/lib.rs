//! OpenAI-compatible HTTP interface for MoE engines.
//!
//! The server sits between a client and an [`Engine`]: it parses and checks
//! the request, builds the prompt tokens with a [`ChatCodec`], starts the
//! generation and turns the generated tokens into an answer or a stream of
//! chunks. It never drops a request field silently: a field is used,
//! rejected by name, or accepted and reported as ignored.
//!
//! See `docs/server.md` for routes, parameters and configuration.

#![warn(missing_docs)]

pub mod api;
pub mod codec;
pub mod config;
pub mod engine;
mod messages;
mod numbered;
mod paced;
pub mod pictures;
mod server;
pub mod shape;

pub use api::ApiError;
pub use codec::{ChatCodec, CodecError, OutputSplitter, TekkenCodec, ToyCodec};
pub use config::{Config, ConfigError, Defaults, Secret};
pub use engine::{
    Cancelled, Capabilities, Engine, EngineError, Event, EventSender, EventStream, Finish,
    FinishReason, GenerateRequest, Grammar, ModelInfo, Picture, PictureShape, RecommendedSampling,
    SamplingParams, TokenLogprob, ToyCounters, ToyEngine, ToyScript,
};
pub use server::{LogSink, Server};
pub use shape::{MaskSource, OutputShape, OutputTokens, ShapeError, ToolShape};
