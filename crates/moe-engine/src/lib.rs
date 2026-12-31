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
//!   the same handle implements `moe_server::Engine` for the HTTP server.
//! - [`EngineConfig`], [`Request`], [`Event`], [`Summary`]: the plain data around it.
//! - [`EngineStats`]: counters (passes, rows, accepted tokens per draft source, times).
//! - [`DraftShortlist`]: the token list of a cheap draft head (frequent tokens plus those of the
//!   conversation), handed to the backend.
//! - [`mod@write`]: the write path for one conversation without the worker
//!   ([`ConversationWriter`]): step by step, with a hook that sees the logits of every
//!   accepted token, and cutting back to any length. Used to measure exactly what the engine
//!   writes.
//! - [`toy`]: a backend without weights, for tests.
//!
//! Prompts are read step by step ([`moe_core::Backend::prefill_step`]) in the chunk size the
//! backend prefers; between two steps the worker runs a writing pass of the other
//! conversations, so a long prompt does not hold up their tokens. Of several prompts, the one
//! with the fewest tokens left is read first.
//!
//! The feature `server` (on by default) adds the implementation of `moe_server::Engine`.

mod again;
pub mod cost;
mod disk;
mod engine;
pub mod frequent;
mod masked;
mod pictures;
mod reuse;
#[cfg(feature = "server")]
mod serve;
pub mod shelf;
pub mod shortlist;
#[doc(hidden)]
pub mod stage;
mod stats;
pub mod toy;
mod types;
mod worker;
pub use disk::{DiskOptions, UnderWay};
pub use worker::{HOLD_ALL, LONG_PLACES, enable_audit};
pub mod write;

pub use cost::{CostChoice, DeviceCost, builtin_cost};
pub use engine::{Engine, Generation, SubmitError};
pub use frequent::{DEFAULT_BUILTIN_TOKENS, builtin_frequent};
pub use reuse::ExactReuse;
pub use shortlist::DraftShortlist;
pub use stats::{EngineStats, PassBucket, SourceCounters};
pub use types::{
    EngineConfig, Event, FIRST_TOKENS, Finish, LONG_PROMPT, PassRule, Priority, Request, Summary,
    TokenLogprob,
};
pub use write::{CheckedToken, Choose, ConversationWriter, StepReport, WriteConfig, WriteError};

pub use moe_draft::{CopyConfig, ManualClock, Policy, SharedClock};
pub use moe_sample::{OutputMask, SamplerParams};
