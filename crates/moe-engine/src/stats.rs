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
    /// Rows by draft depth (index 0 is the first token after the mandatory row).
    pub rows_by_depth: Vec<u64>,
    /// Accepted rows by draft depth.
    pub accepted_by_depth: Vec<u64>,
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
    /// Committed tokens in those conversations.
    pub held_tokens: u64,
    /// Requests that reused a held conversation (`cached_tokens` > 0).
    pub cache_hits: u64,
    /// Of those, requests placed by their cache key.
    pub keyed_hits: u64,
    /// Requests that started from a copy of the common prefix of a held conversation.
    pub forks: u64,
    /// Forks the backend refused (the request then started from nothing).
    pub fork_errors: u64,
    /// Held conversations rolled back for a request under the same key.
    pub rollbacks: u64,
    /// Idle conversations closed to stay within the limit.
    pub evictions: u64,
    /// Rows of writing passes whose full logits the engine read (only for log probabilities,
    /// or when the backend does not draw).
    pub logit_rows_read: u64,
    /// Rows of writing passes whose token the backend drew.
    pub picked_rows: u64,
    /// Of those, rows the head decided without the full row of logits.
    pub head_shortcuts: u64,
    /// Generated tokens that were on the draft short list of their conversation before they
    /// appeared, and those that were not.
    pub shortlist_coverage: (u64, u64),
    /// Draft short lists handed to the backend.
    pub shortlists_sent: u64,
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
    /// MTP draft tokens are drawn with the sampler of the conversation (coupled to the
    /// verification) rather than greedily.
    pub mtp_coupled: bool,
    /// MTP draft steps whose token the sampler picked (and that carry a probability).
    pub mtp_picked_steps: u64,
    /// Sum of the confidences claimed for MTP draft tokens (divide by `mtp_steps`).
    pub mtp_confidence_sum: f64,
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
                    "acceptance": ratio(s.accepted, s.rows),
                    "rows_by_depth": s.rows_by_depth,
                    "accepted_by_depth": s.accepted_by_depth,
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
            "held_tokens": self.held_tokens,
            "cache": {
                "hits": self.cache_hits,
                "keyed_hits": self.keyed_hits,
                "forks": self.forks,
                "fork_errors": self.fork_errors,
                "rollbacks": self.rollbacks,
                "evictions": self.evictions,
            },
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
            "mtp_coupled": self.mtp_coupled,
            "logit_rows_read": self.logit_rows_read,
            "picked_rows": self.picked_rows,
            "head_shortcuts": self.head_shortcuts,
            "draft_shortlist": {
                "hits": self.shortlist_coverage.0,
                "misses": self.shortlist_coverage.1,
                "sent": self.shortlists_sent,
            },
            "mtp_picked_steps": self.mtp_picked_steps,
            "mtp_mean_confidence": if self.mtp_steps == 0 {
                None
            } else {
                Some(self.mtp_confidence_sum / self.mtp_steps as f64)
            },
            "prefill_seconds": self.prefill_seconds,
            "pass_seconds": self.pass_seconds,
            "mtp_seconds": self.mtp_seconds,
            "seeds_chosen": self.seeds_chosen,
            "last_seed": self.last_seed,
            "draft_sources": sources,
        })
    }
}

/// `part / whole`, or `None` without a whole.
fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}
