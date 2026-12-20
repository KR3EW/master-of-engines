//! Counters of the engine.

use serde_json::{Value, json};

/// Counters of one draft source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceCounters {
    /// Name of the source (`model` is the MTP block).
    pub name: String,
    /// Proposals received.
    pub proposals: u64,
    /// Tokens in those proposals.
    pub proposed_tokens: u64,
    /// Rows computed for tokens of this source.
    pub rows: u64,
    /// Of those, rows whose token was accepted.
    pub accepted: u64,
}

/// Counters of an engine since its start.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineStats {
    /// Requests admitted.
    pub requests: u64,
    /// Requests that ended normally.
    pub completed: u64,
    /// Requests cancelled by their receiver.
    pub cancelled: u64,
    /// Requests that ended with an error.
    pub failed: u64,
    /// Conversations being read or written right now.
    pub active: u64,
    /// Requests waiting for a place.
    pub queued: u64,
    /// Idle conversations kept for prefix reuse.
    pub held: u64,
    /// Prompt tokens over all requests.
    pub prompt_tokens: u64,
    /// Prompt tokens taken from held conversations.
    pub cached_tokens: u64,
    /// Generated tokens.
    pub completion_tokens: u64,
    /// Reading passes.
    pub prefill_passes: u64,
    /// Rows computed while reading.
    pub prefill_rows: u64,
    /// Writing passes.
    pub passes: u64,
    /// Rows computed while writing (mandatory plus draft).
    pub rows: u64,
    /// Mandatory rows (one per active conversation and pass).
    pub mandatory_rows: u64,
    /// Draft rows computed.
    pub draft_rows: u64,
    /// Draft rows whose token was accepted.
    pub accepted_draft_rows: u64,
    /// Rows computed and thrown away.
    pub discarded_rows: u64,
    /// MTP draft calls and the draft steps they ran.
    pub mtp_calls: u64,
    /// Draft steps of the MTP block.
    pub mtp_steps: u64,
    /// MTP draft calls that failed (the generation continues without the draft).
    pub mtp_errors: u64,
    /// Seconds in reading passes.
    pub prefill_seconds: f64,
    /// Seconds in writing passes (forward and sampling).
    pub pass_seconds: f64,
    /// Seconds in MTP draft calls.
    pub mtp_seconds: f64,
    /// Seeds the engine chose itself.
    pub seeds_chosen: u64,
    /// Seed of the most recent request.
    pub last_seed: Option<u64>,
    /// Per draft source; index 0 is the MTP block of the model.
    pub sources: Vec<SourceCounters>,
}

impl EngineStats {
    /// The counters as a JSON object.
    pub fn to_json(&self) -> Value {
        let sources: Vec<Value> = self
            .sources
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "proposals": s.proposals,
                    "proposed_tokens": s.proposed_tokens,
                    "rows": s.rows,
                    "accepted_tokens": s.accepted,
                })
            })
            .collect();
        json!({
            "requests": self.requests,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "failed": self.failed,
            "active": self.active,
            "queued": self.queued,
            "held_conversations": self.held,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "prefill_passes": self.prefill_passes,
            "prefill_rows": self.prefill_rows,
            "passes": self.passes,
            "rows": self.rows,
            "mandatory_rows": self.mandatory_rows,
            "draft_rows": self.draft_rows,
            "accepted_draft_rows": self.accepted_draft_rows,
            "discarded_rows": self.discarded_rows,
            "mtp_calls": self.mtp_calls,
            "mtp_steps": self.mtp_steps,
            "mtp_errors": self.mtp_errors,
            "prefill_seconds": self.prefill_seconds,
            "pass_seconds": self.pass_seconds,
            "mtp_seconds": self.mtp_seconds,
            "seeds_chosen": self.seeds_chosen,
            "last_seed": self.last_seed,
            "draft_sources": sources,
        })
    }
}
