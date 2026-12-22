//! Plain data at the boundary of the engine.

use std::time::Duration;

use moe_draft::Policy;
use moe_sample::SamplerParams;

/// Settings of an engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineConfig {
    /// Name the model is served under.
    pub model_id: String,
    /// Name of the backend, for logs and `/health`.
    pub backend_name: String,
    /// Longest conversation in tokens (prompt plus generated tokens).
    pub context_length: u32,
    /// Tokens that end a turn.
    pub eos: Vec<u32>,
    /// How draft rows are chosen ([`Policy::Off`]: no drafts at all).
    pub draft: Policy,
    /// Draft by continuing earlier occurrences inside the conversation.
    pub lookup: bool,
    /// Draft with the MTP block of the model, if it has one.
    pub mtp: bool,
    /// Draw the MTP draft tokens with the sampler of the conversation, with the same keyed
    /// noise as the verification (coupled). `false`: draft greedily. Either way the output is
    /// the same; coupling only raises how often drafts are accepted when sampling.
    pub mtp_coupled: bool,
    /// Let the backend draw the tokens of writing rows itself ([`moe_core::Backend::forward_picked`]):
    /// no row of logits comes to the host unless log probabilities are asked for. `false`: read
    /// the logits of every row and draw here. The tokens are the same either way.
    pub backend_picks: bool,
    /// The most frequent tokens of the traffic, most frequent first, for the draft short list
    /// ([`crate::DraftShortlist`]); the tokens of each conversation are added to it. Empty: the
    /// first [`EngineConfig::shortlist_builtin`] tokens of the built-in list of the model family
    /// ([`crate::builtin_frequent`]).
    pub shortlist_frequent: Vec<u32>,
    /// Tokens taken from the built-in frequency list when `shortlist_frequent` is empty; `0`:
    /// only the conversation's tokens. Whether a backend reads its drafts from the list at all
    /// is the backend's setting; the output is the same either way.
    pub shortlist_builtin: usize,
    /// Size every short list is filled up to with further tokens of the built-in list, in their
    /// order of frequency, where a conversation has few tokens of its own; `0`: no filling.
    /// The default is the size the draft heads of the backends take.
    pub shortlist_fill: usize,
    /// Share of the generated tokens of a conversation missing from its short list above which
    /// the engine lets the backend draft from the whole vocabulary again
    /// ([`crate::DraftShortlist::pays`]). Only used where the cost profile of the device does
    /// not name the times of both draft steps ([`crate::cost::DeviceCost::shortlist_max_miss`]).
    pub shortlist_max_miss: f64,
    /// How the gate reads the confidence the backend reports for MTP draft tokens
    /// ([`moe_draft::ClaimReading`]). `Binned` (the default) plans with the acceptance measured
    /// per depth in the conversation and uses the confidence only to order the tokens: a token
    /// drawn with the same noise as the target is accepted far more often than its drawn
    /// probability says.
    pub mtp_claims: moe_draft::ClaimReading,
    /// Per-step costs at draft depths one, two and three for chained draws.
    pub mtp_chain_s: Option<[f64; 3]>,
    /// Pass times by row count the draft gate starts from ([`crate::cost`]): by default the
    /// built-in profile of the device named in `backend_name`, if there is one.
    pub cost: crate::cost::CostChoice,
    /// Upper limit of rows in a writing pass.
    pub max_rows_per_pass: usize,
    /// Prompt tokens read per chunk; `0` (the default): the backend's preference
    /// ([`moe_core::Backend::prefill_chunk`]), else 64. A prompt is read in steps
    /// ([`moe_core::Backend::prefill_step`]); between two steps the engine runs a writing pass of
    /// the other conversations, reports progress and checks for cancellation.
    pub prefill_chunk: usize,
    /// Conversations that are read or written at the same time.
    pub max_active: usize,
    /// Finished conversations kept for prefix reuse.
    pub max_held: usize,
    /// Upper limit of the bytes the backend holds for finished conversations and their
    /// checkpoints ([`moe_core::Backend::state_size`]); `0`: no limit. Storage shared between
    /// conversations counts once. Above it the least valuable idle conversations are closed
    /// (the same order as for [`EngineConfig::max_held`]); a conversation that is being read or
    /// written is never closed.
    pub max_held_bytes: u64,
    /// Requests that may wait for a free place.
    pub max_queue: usize,
    /// A held conversation is only reused if at least this many prompt tokens can be kept.
    pub min_reuse: usize,
    /// Sampler settings to recommend for the model; the HTTP server uses them for fields a
    /// request leaves out. `None`: take the vendor's recommendation from the model description
    /// of the backend ([`moe_core::ModelFamily::recommended_sampling`]).
    pub recommended_sampling: Option<SamplerParams>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            model_id: "moe".to_owned(),
            backend_name: "unnamed backend".to_owned(),
            context_length: 32_768,
            eos: Vec::new(),
            draft: Policy::Gate,
            lookup: true,
            mtp: true,
            mtp_coupled: true,
            backend_picks: true,
            shortlist_frequent: Vec::new(),
            shortlist_builtin: crate::frequent::DEFAULT_BUILTIN_TOKENS,
            shortlist_fill: crate::frequent::DEFAULT_BUILTIN_TOKENS
                + crate::shortlist::DEFAULT_CONTEXT,
            shortlist_max_miss: crate::shortlist::DEFAULT_MAX_MISS_SHARE,
            mtp_claims: moe_draft::ClaimReading::Binned,
            mtp_chain_s: None,
            cost: crate::cost::CostChoice::Builtin,
            max_rows_per_pass: 16,
            prefill_chunk: 0,
            max_active: 4,
            max_held: 4,
            max_held_bytes: 0,
            max_queue: 64,
            min_reuse: 4,
            recommended_sampling: None,
        }
    }
}

/// One generation to run.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The whole prompt; generation continues after its last token.
    pub prompt: Vec<u32>,
    /// Temperature and filters.
    pub sampler: SamplerParams,
    /// Seed of the keyed noise; `None` lets the engine choose one (reported in [`Summary`]).
    pub seed: Option<u64>,
    /// Largest number of tokens to generate.
    pub max_tokens: u32,
    /// Token sequences that end the generation once they appear in the output.
    pub stop_sequences: Vec<Vec<u32>>,
    /// Report log probabilities of the model distribution with this many alternatives.
    pub logprobs: Option<u32>,
    /// What the caller expects the output to be (for example the text being edited). It is
    /// used as a draft source only: where it is right the answer comes faster, where it is
    /// wrong nothing changes. Empty: no prediction.
    pub prediction: Vec<u32>,
    /// A key the client gave for its conversation (`prompt_cache_key`, or `user`). A held
    /// conversation last used under the same key is reused first; one under another key is
    /// never taken over, only copied. `None`: placement by the longest common prefix alone.
    pub cache_key: Option<u64>,
}

impl Request {
    /// A request with the default sampler, no seed and no stop sequences.
    pub fn new(prompt: Vec<u32>, max_tokens: u32) -> Self {
        Request {
            prompt,
            sampler: SamplerParams::default(),
            seed: None,
            max_tokens,
            stop_sequences: Vec::new(),
            logprobs: None,
            prediction: Vec::new(),
            cache_key: None,
        }
    }
}

/// Log probability of a generated token under the model distribution (softmax of the raw
/// logits), with the most likely alternatives.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// Natural log of the probability of the chosen token.
    pub logprob: f32,
    /// The most likely tokens with their log probabilities.
    pub top: Vec<(u32, f32)>,
}

/// Why a generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end token was generated (it is part of the output).
    Eos,
    /// The stop sequence with this index was completed.
    StopSequence(usize),
    /// `max_tokens` was reached.
    Length,
    /// The receiver cancelled.
    Cancelled,
    /// The engine failed.
    Error(String),
}

/// Counters and times of one generation.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// Why it ended.
    pub finish: Finish,
    /// Number of prompt tokens.
    pub prompt_tokens: u32,
    /// Prompt tokens that were not computed again because a held conversation began with them.
    pub cached_tokens: u32,
    /// Number of generated tokens.
    pub completion_tokens: u32,
    /// Time from admission until the prompt was read.
    pub prompt_time: Duration,
    /// Time spent writing.
    pub generation_time: Duration,
    /// Time from submitting the request to its first generated token; `None` without one.
    pub first_token_time: Option<Duration>,
    /// Seed that was used (the one of the request or the one the engine chose).
    pub seed: u64,
}

/// One step of a generation.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Progress while reading the prompt.
    Prompt {
        /// Prompt tokens committed so far, cached ones included.
        processed: u32,
        /// Number of prompt tokens.
        total: u32,
        /// Prompt tokens taken from a held conversation.
        cached: u32,
    },
    /// A generated token.
    Token {
        /// The token id.
        id: u32,
        /// Log probabilities, if the request asked for them.
        logprob: Option<TokenLogprob>,
    },
    /// Always the last event.
    End(Summary),
}
