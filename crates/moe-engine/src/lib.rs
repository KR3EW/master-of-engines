//! The engine: a backend, the sampler and the draft driver connected into one worker.
//!
//! One worker thread owns the [`moe_core::Backend`]. Requests arrive over a queue; the worker
//! reads prompts in chunks (reusing the committed prefix of a held conversation when a new
//! prompt starts with the same tokens), then writes with the driver of `moe-draft`: every pass
//! holds one mandatory row per active conversation plus the draft rows the gate chose. Tokens
//! are drawn with the keyed noise of `moe-sample`, so the output of a conversation depends only
//! on its prompt, its sampler settings and its seed; never on drafts, on the batch or on other
//! conversations.
//!
//! - [`Engine`]: the handle. [`Engine::generate`] returns a [`Generation`] to read events from;
//!   the same handle implements [`moe_server::Engine`] for the HTTP server.
//! - [`EngineConfig`], [`Request`], [`Event`], [`Summary`]: the plain data around it.
//! - [`EngineStats`]: counters (passes, rows, accepted tokens per draft source, times).
//! - [`DraftShortlist`]: the token list of a cheap draft head (frequent tokens plus those of the
//!   conversation), handed to the backend.
//! - [`toy`]: a backend without weights, for tests.

mod engine;
mod serve;
pub mod shortlist;
mod stats;
pub mod toy;
mod types;
mod worker;

pub use engine::{Engine, Generation, SubmitError};
pub use shortlist::DraftShortlist;
pub use stats::{EngineStats, SourceCounters};
pub use types::{EngineConfig, Event, Finish, Request, Summary, TokenLogprob};

pub use moe_draft::Policy;
pub use moe_sample::SamplerParams;
