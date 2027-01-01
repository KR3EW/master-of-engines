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
    /// Valid proposed nodes before row selection, by depth.
    pub proposed_by_depth: Vec<u64>,
    /// Rows computed for tokens of this source.
    pub rows: u64,
    /// Of those, rows whose token was accepted.
    pub accepted: u64,
    /// Rows by draft depth (index 0 is the first token after the mandatory row).
    pub rows_by_depth: Vec<u64>,
    /// Accepted rows by draft depth.
    pub accepted_by_depth: Vec<u64>,
    /// Proposed tokens whose predecessor turned out right, whether or not a row was spent on
    /// them, by draft depth; and those of them that were right.
    pub scored_by_depth: Vec<u64>,
    /// See `scored_by_depth`.
    pub scored_hits_by_depth: Vec<u64>,
    /// The same tokens by the confidence the source claimed
    /// ([`moe_draft::SourceStats::scored_by_claim`]): the calibration of the source as it was
    /// measured while writing.
    pub scored_by_claim: Vec<u64>,
    /// See `scored_by_claim`.
    pub scored_hits_by_claim: Vec<u64>,
}

/// Writing passes with one row count ([`EngineStats::passes_by_rows`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassBucket {
    /// Rows of the pass.
    pub rows: u32,
    /// Passes with that many rows.
    pub passes: u64,
    /// Their seconds.
    pub seconds: f64,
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
    /// Tokens up to which conversations may grow while longer ones are still being proven
    /// ([`moe_core::Backend::proven_len`]). `None`: the whole context.
    pub ready_up_to_tokens: Option<u64>,
    /// Committed tokens in those conversations.
    pub held_tokens: u64,
    /// Bytes the backend holds for them and their checkpoints (as far as it can tell).
    pub held_bytes: u64,
    /// The limit of [`EngineStats::held_bytes`] (`0`: none).
    pub max_held_bytes: u64,
    /// Idle conversations closed to stay within the byte limit (also counted in `evictions`).
    pub byte_evictions: u64,
    /// Idle conversations closed because the machine had no memory for more tokens.
    pub room_evictions: u64,
    /// Times an answer paused because others had been promised the rest of the memory.
    pub room_pauses: u64,
    /// Requests that gave their memory to older ones and were computed once more.
    pub room_restarts: u64,
    /// Answers that ended because even alone they had no more room.
    pub room_stops: u64,
    /// Times the buffers for reading prompts went back to make room.
    pub buffers_spared: u64,
    /// Times memory kept for the rest of the machine was opened to spare a long conversation.
    pub reserve_opened: u64,
    /// Conversations written to disk.
    pub disk_saved: u64,
    /// Pages written for them; those that were there do not count.
    pub disk_pages_written: u64,
    /// Conversations taken back from disk.
    pub disk_fetched: u64,
    /// Of these, those that were here while the request still waited for a place
    /// ([`crate::EngineConfig::fetch_ahead`]).
    pub disk_fetched_ahead: u64,
    /// Their tokens, which need not be read again.
    pub disk_fetched_tokens: u64,
    /// Writes that were given up and reads that failed.
    pub disk_errors: u64,
    /// Bytes written to disk since the start.
    pub disk_bytes_written: u64,
    /// Bytes read from it for conversations that came back.
    pub disk_bytes_read: u64,
    /// Seconds requests waited for the disk, whether or not something came, and the longest.
    pub disk_fetch_seconds: f64,
    /// See [`EngineStats::disk_fetch_seconds`].
    pub disk_fetch_longest_s: f64,
    /// Of the conversations that came back: seconds spent reading their files.
    pub disk_read_seconds: f64,
    /// Seconds spent checking and decrypting them.
    pub disk_open_seconds: f64,
    /// Requests that stopped waiting because reading their prompt was faster (or the disk hung).
    pub disk_fetch_slow: u64,
    /// Conversations found on disk that were not fetched, or not to the end, because the client
    /// that asked had left.
    pub disk_fetch_left: u64,
    /// Prompts that continued a conversation whose memory had been given away and that was not on
    /// disk, and the tokens of it that were read once more.
    pub read_again: u64,
    /// See [`EngineStats::read_again`].
    pub read_again_tokens: u64,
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
    /// Checkpoints dropped to stay within what the backend can hold (points to return to;
    /// reusing a prompt from there recomputes more, nothing else changes).
    pub checkpoints_dropped: u64,
    /// Conversations in host memory ([`crate::EngineConfig::max_parked_bytes`]).
    pub parked: u64,
    /// Host bytes they hold; what they share counts once.
    pub parked_bytes: u64,
    /// Conversations dropped from host memory for want of room.
    pub parked_dropped: u64,
    /// Conversations moved to host memory, the seconds of all and of the longest move.
    pub parks: u64,
    /// See [`EngineStats::parks`].
    pub park_seconds: f64,
    /// See [`EngineStats::parks`].
    pub park_longest_s: f64,
    /// Prompts continued from a conversation in host memory.
    pub loads: u64,
    /// Seconds spent finding, copying and loading what prompts reuse.
    pub reuse_seconds: f64,
    /// Written tokens read again as a prompt while no request was there, for the next turn.
    pub settled_tokens: u64,
    /// Seconds of that.
    pub settle_seconds: f64,
    /// Pictures the image encoder has computed.
    pub pictures_encoded: u64,
    /// Seconds of that.
    pub picture_seconds: f64,
    /// Pictures whose vectors are kept.
    pub pictures_held: u64,
    /// Generated tokens that were on the draft short list of their conversation before they
    /// appeared, and those that were not.
    pub shortlist_coverage: (u64, u64),
    /// Draft short lists handed to the backend.
    pub shortlists_sent: u64,
    /// Times a conversation's short list was switched off because too many of its tokens were
    /// missing from it ([`crate::DraftShortlist::pays`]).
    pub shortlists_off: u64,
    /// Passes with draft rows of which none was accepted.
    pub fruitless_passes: u64,
    /// Copied chains ([`crate::EngineConfig::copy`]): passes, draft rows, accepted rows and
    /// chains that ended with a wrong token. Their rows are also in `draft_rows`.
    pub copied: moe_draft::CopyStats,
    /// Expected first tokens ([`crate::Request::opening`]): rows spent on them and right ones,
    /// each of which saved its answer a pass. Their rows are also in `draft_rows`.
    pub openings: moe_draft::OpeningStats,
    /// Passes whose draft step was left out for a sure free source.
    pub sure_passes: u64,
    /// Prompt tokens over all requests.
    pub prompt_tokens: u64,
    /// Prompt tokens taken from held conversations.
    pub cached_tokens: u64,
    /// Generated tokens.
    pub completion_tokens: u64,
    /// Reading passes: prefill steps that advanced the progress of a prompt (one per chunk).
    pub prefill_passes: u64,
    /// Prompt rows committed by prefills.
    pub prefill_rows: u64,
    /// Rows per prefill chunk the engine reads prompts in.
    pub prefill_chunk: u64,
    /// Prefill steps ([`moe_core::Backend::prefill_step`]); a writing pass may run between two.
    pub prefill_steps: u64,
    /// Device submissions of those steps, as far as the backend counts them.
    pub prefill_submissions: u64,
    /// Longest prefill step (wall clock, seconds).
    pub prefill_longest_step_s: f64,
    /// Writing passes that ran while a prompt was being read.
    pub prefill_interleaved_passes: u64,
    /// Prefills ended before their prompt was in (the request was cancelled or failed).
    pub prefill_aborts: u64,
    /// Times several prompts were read together ([`crate::EngineConfig::join_prompts`]).
    pub joint_reads: u64,
    /// Prompts read that way.
    pub joint_prompts: u64,
    /// Times the prompt of a request in the background was broken off for another request.
    pub background_stops: u64,
    /// Passes only for answers that go first ([`crate::EngineConfig::priority`]).
    pub priority_passes: u64,
    /// Passes that came before a prompt that waited, for a first token
    /// ([`crate::EngineConfig::first_token_first`]).
    pub first_token_passes: u64,
    /// Times a long prompt stopped being read for another request
    /// ([`crate::EngineConfig::read_in_turns`]).
    pub read_pauses: u64,
    /// Prefills running right now.
    pub prefills_running: u64,
    /// Requests that got a first token, and the sum, largest and most recent of their times
    /// from submission to the first token (seconds).
    pub first_tokens: u64,
    /// See [`EngineStats::first_tokens`].
    pub first_token_sum_s: f64,
    /// See [`EngineStats::first_tokens`].
    pub first_token_max_s: f64,
    /// See [`EngineStats::first_tokens`].
    pub first_token_last_s: f64,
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
    /// Calls that drafted for several conversations at once
    /// ([`moe_core::Backend::mtp_draft_group`]).
    pub mtp_groups: u64,
    /// MTP draft tokens are drawn with the sampler of the conversation (coupled to the
    /// verification) rather than greedily.
    pub mtp_coupled: bool,
    /// MTP draft steps whose token the sampler picked (and that carry a probability).
    pub mtp_picked_steps: u64,
    /// Sum of the confidences claimed for MTP draft tokens (divide by `mtp_steps`).
    pub mtp_confidence_sum: f64,
    /// Seconds in prefill steps.
    pub prefill_seconds: f64,
    /// Seconds in writing passes (forward and sampling), with what the host prepares in front of
    /// them and reads behind them: the device waits in a part of this ([`Self::write_times`]).
    pub pass_seconds: f64,
    /// Seconds in MTP draft calls, counted like `pass_seconds`.
    pub mtp_seconds: f64,
    /// Where the time of writing went, by the clock of the backend.
    pub write_times: moe_core::WriteTimes,
    /// Writing passes by row count: how often and how long (the device profile of the gate
    /// can be read off these).
    pub passes_by_rows: Vec<PassBucket>,
    /// Passes that tried a width, by the rows they had; `None` without
    /// [`crate::EngineConfig::probe_widths`].
    pub width_probes: Option<Vec<moe_draft::WidthProbe>>,
    /// Passes that computed drafts to learn what so many rows take; `None` without
    /// [`crate::EngineConfig::probe_drafts`].
    pub draft_probes: Option<u64>,
    /// Name of the device profile the draft gate started from, if any.
    pub cost_profile: Option<String>,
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
                    "proposed_by_depth": s.proposed_by_depth,
                    "rows": s.rows,
                    "accepted_tokens": s.accepted,
                    "acceptance": ratio(s.accepted, s.rows),
                    "rows_by_depth": s.rows_by_depth,
                    "accepted_by_depth": s.accepted_by_depth,
                    "scored_by_depth": s.scored_by_depth,
                    "scored_hits_by_depth": s.scored_hits_by_depth,
                    "scored_by_claim": s.scored_by_claim,
                    "scored_hits_by_claim": s.scored_hits_by_claim,
                })
            })
            .collect();
        let passes_by_rows: Vec<Value> = self
            .passes_by_rows
            .iter()
            .map(|b| {
                let ms = if b.passes > 0 {
                    b.seconds * 1e3 / b.passes as f64
                } else {
                    0.0
                };
                json!({"rows": b.rows, "passes": b.passes, "seconds": b.seconds, "ms_per_pass": ms})
            })
            .collect();
        let prefill = json!({
            "chunk": self.prefill_chunk,
            "steps": self.prefill_steps,
            "submissions": self.prefill_submissions,
            "longest_step_s": self.prefill_longest_step_s,
            "tokens_per_s": if self.prefill_seconds > 0.0 {
                Some(self.prefill_rows as f64 / self.prefill_seconds)
            } else {
                None
            },
            "interleaved_write_passes": self.prefill_interleaved_passes,
            "aborted": self.prefill_aborts,
            "read_together": self.joint_prompts,
            "times_together": self.joint_reads,
            "background_stops": self.background_stops,
            "priority_passes": self.priority_passes,
            "first_token_passes": self.first_token_passes,
            "read_pauses": self.read_pauses,
            "running": self.prefills_running,
        });
        let first_token = json!({
            "requests": self.first_tokens,
            "mean_s": if self.first_tokens == 0 {
                None
            } else {
                Some(self.first_token_sum_s / self.first_tokens as f64)
            },
            "max_s": self.first_token_max_s,
            "last_s": self.first_token_last_s,
        });
        let mut value = json!({
            "requests": self.requests,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "failed": self.failed,
            "active": self.active,
            "queued": self.queued,
            "held_conversations": self.held,
            "held_tokens": self.held_tokens,
            "held_bytes": self.held_bytes,
            "max_held_bytes": self.max_held_bytes,
            "cache": {
                "hits": self.cache_hits,
                "keyed_hits": self.keyed_hits,
                "forks": self.forks,
                "fork_errors": self.fork_errors,
                "rollbacks": self.rollbacks,
                "evictions": self.evictions,
                "byte_evictions": self.byte_evictions,
                "room_evictions": self.room_evictions,
                "room_pauses": self.room_pauses,
                "room_restarts": self.room_restarts,
                "room_stops": self.room_stops,
                "buffers_spared": self.buffers_spared,
                "reserve_opened": self.reserve_opened,
                "disk_saved": self.disk_saved,
                "disk_pages_written": self.disk_pages_written,
                "disk_fetched": self.disk_fetched,
                "disk_fetched_ahead": self.disk_fetched_ahead,
                "disk_fetched_tokens": self.disk_fetched_tokens,
                "disk_errors": self.disk_errors,
                "disk_bytes_written": self.disk_bytes_written,
                "disk_bytes_read": self.disk_bytes_read,
                "disk_fetch_seconds": self.disk_fetch_seconds,
                "disk_fetch_longest_s": self.disk_fetch_longest_s,
                "disk_read_seconds": self.disk_read_seconds,
                "disk_open_seconds": self.disk_open_seconds,
                "disk_fetch_slow": self.disk_fetch_slow,
                "disk_fetch_left": self.disk_fetch_left,
                "read_again": self.read_again,
                "read_again_tokens": self.read_again_tokens,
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
            "checkpoints_dropped": self.checkpoints_dropped,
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
            "prefill": prefill,
            "first_token": first_token,
            "pass_seconds": self.pass_seconds,
            "mtp_seconds": self.mtp_seconds,
            "seeds_chosen": self.seeds_chosen,
            "last_seed": self.last_seed,
            "draft_sources": sources,
        });
        value["mtp_groups"] = json!(self.mtp_groups);
        value["ready_up_to_tokens"] = json!(self.ready_up_to_tokens);
        value["passes_by_rows"] = Value::Array(passes_by_rows);
        value["draft_shortlist"]["switched_off"] = json!(self.shortlists_off);
        value["parked"] = json!({
            "conversations": self.parked,
            "bytes": self.parked_bytes,
            "moves": self.parks,
            "seconds": self.park_seconds,
            "longest_s": self.park_longest_s,
            "loads": self.loads,
            "dropped": self.parked_dropped,
        });
        // Never one number for both: what was computed, what was not, and what a caller sees.
        let rate = |tokens: u64, seconds: f64| (seconds > 0.0).then(|| tokens as f64 / seconds);
        value["prompt_rates"] = json!({
            "computed_tokens": self.prefill_rows,
            "computed_seconds": self.prefill_seconds,
            "computed_tokens_per_s": rate(self.prefill_rows, self.prefill_seconds),
            "reused_tokens": self.cached_tokens,
            "reuse_seconds": self.reuse_seconds,
            "between_requests_tokens": self.settled_tokens,
            "between_requests_seconds": self.settle_seconds,
            "effective_tokens_per_s": rate(
                self.prefill_rows + self.cached_tokens,
                self.prefill_seconds + self.reuse_seconds,
            ),
        });
        value["write_times"] = write_times(&self.write_times);
        value["fruitless_passes"] = json!(self.fruitless_passes);
        value["pictures"] = json!({
            "encoded": self.pictures_encoded,
            "encode_seconds": self.picture_seconds,
            "held": self.pictures_held,
        });
        value["copied_chains"] = json!({
            "passes": self.copied.passes,
            "rows": self.copied.rows,
            "accepted_rows": self.copied.accepted,
            "broken": self.copied.broken,
            "text_rows": self.copied.text_rows,
            "accepted_text_rows": self.copied.text_accepted,
        });
        value["expected_openings"] = json!({
            "rows": self.openings.rows,
            "accepted_rows": self.openings.accepted,
        });
        value["draft_steps_left_out"] = json!(self.sure_passes);
        value["cost_profile"] = json!(self.cost_profile);
        if let Some(probes) = &self.width_probes {
            let probe = |p: &moe_draft::WidthProbe| json!({"rows": p.rows, "passes": p.passes, "measured": p.measured});
            value["width_probes"] = probes.iter().map(probe).collect();
        }
        if let Some(probes) = self.draft_probes {
            value["draft_probes"] = json!(probes);
        }
        value
    }
}

fn write_times(t: &moe_core::WriteTimes) -> Value {
    let per_pass = |s: f64| (t.passes > 0).then(|| s * 1e3 / t.passes as f64);
    json!({
        "passes": t.passes,
        "drafts": t.drafts,
        "submissions": t.submissions,
        "device_seconds": t.device_s,
        "read_seconds": t.read_s,
        "engine_seconds": t.engine_s,
        "tables_seconds": t.tables_s,
        "submit_seconds": t.submit_s,
        "device_ms_per_pass": per_pass(t.device_s),
        "waiting_ms_per_pass": per_pass(t.waiting_s()),
        "pauses": t.pauses,
        "tables_ahead": t.tables_ahead,
        "tables_late": t.tables_late,
        "drafts_ready": t.drafts_ready,
        "drafts_unused": t.drafts_unused,
    })
}

/// `part / whole`, or `None` without a whole.
fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}
