//! Where generated tokens came from: the draft head of the model, a lookup in the context, or
//! ordinary generation. Copied tokens cost almost nothing, so a rate means little without this.
//!
//! The source are the running totals of the engine (`/v1/moe/stats`). An endpoint without them
//! gets "not reported", never zero.

use serde_json::Value;

use crate::client::{Target, get_text};

/// Whether the engine drafts tokens by looking them up in the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupSetting {
    /// It does.
    On,
    /// It does not.
    Off,
    /// The endpoint does not say.
    NotReported,
}

impl LookupSetting {
    /// The word used in reports and result files.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::NotReported => "not-reported",
        }
    }

    /// Reads the setting from the health route (`engine.lookup`). Drafting switched off as a
    /// whole counts as off.
    #[must_use]
    pub fn read(target: &Target) -> Self {
        let engine = get_text(target, &target.health_url())
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|document| document.get("engine").cloned())
            .unwrap_or(Value::Null);
        let drafting = engine.get("draft").and_then(Value::as_str) != Some("Off");
        match engine.get("lookup").and_then(Value::as_bool) {
            Some(true) if drafting => Self::On,
            Some(_) => Self::Off,
            None => Self::NotReported,
        }
    }
}

/// Where the generated tokens of a scenario came from, summed over its counted runs.
/// `mtp + lookup + normal = generated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Origin {
    /// All generated tokens.
    pub generated: u64,
    /// Accepted tokens drafted by the model's draft head (multi-token prediction).
    pub mtp: u64,
    /// Accepted tokens copied from the context.
    pub lookup: u64,
    /// Tokens the model generated without a draft.
    pub normal: u64,
}

impl Origin {
    /// True if more than half of the tokens were copied from the context. The rate then
    /// measures copying, not writing.
    #[must_use]
    pub fn mostly_lookup(&self) -> bool {
        self.lookup * 2 > self.generated
    }
}

/// Running totals of the engine. The difference of two snapshots around a run says where its
/// tokens came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineCounters {
    /// Tokens generated in finished answers.
    pub completion_tokens: u64,
    /// Accepted tokens drafted by the model's draft head.
    pub mtp_tokens: u64,
    /// Accepted tokens copied from text the engine already had: the conversation, or a
    /// prediction sent with the request.
    pub lookup_tokens: u64,
}

impl EngineCounters {
    /// Reads the totals. `None` if the endpoint has no such route, or names a draft source this
    /// tool does not know: tokens are never assigned by guessing.
    #[must_use]
    pub fn read(target: &Target) -> Option<Self> {
        let text = get_text(target, &target.stats_url())?;
        Self::parse(&serde_json::from_str(&text).ok()?)
    }

    /// The totals in an answer of the statistics route.
    #[must_use]
    pub fn parse(document: &Value) -> Option<Self> {
        let engine = document.get("engine")?;
        let mut counters = Self {
            completion_tokens: engine.get("completion_tokens")?.as_u64()?,
            ..Self::default()
        };
        for source in engine.get("draft_sources")?.as_array()? {
            let accepted = source.get("accepted_tokens")?.as_u64()?;
            match source.get("name")?.as_str()? {
                "model" => counters.mtp_tokens += accepted,
                "lookup" | "prediction" => counters.lookup_tokens += accepted,
                _ if accepted == 0 => {}
                _ => return None,
            }
        }
        Some(counters)
    }

    /// The origin of the `generated` tokens a run received between this snapshot and `after`.
    /// `None` if the totals moved by another number of tokens: somebody else's answer is in
    /// them, or the engine restarted.
    #[must_use]
    pub fn split(&self, after: &Self, generated: u64) -> Option<Origin> {
        let all = after
            .completion_tokens
            .checked_sub(self.completion_tokens)?;
        let mtp = after.mtp_tokens.checked_sub(self.mtp_tokens)?;
        let lookup = after.lookup_tokens.checked_sub(self.lookup_tokens)?;
        let normal = generated.checked_sub(mtp)?.checked_sub(lookup)?;
        (all == generated).then_some(Origin {
            generated,
            mtp,
            lookup,
            normal,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn totals(sources: &Value) -> Option<EngineCounters> {
        EngineCounters::parse(
            &json!({"engine": {"completion_tokens": 100, "draft_sources": sources}}),
        )
    }

    #[test]
    fn sources_are_assigned_by_name_and_never_guessed() {
        let known = totals(&json!([
            {"name": "model", "accepted_tokens": 30},
            {"name": "lookup", "accepted_tokens": 20},
            {"name": "prediction", "accepted_tokens": 5},
        ]))
        .expect("known sources");
        assert_eq!((known.mtp_tokens, known.lookup_tokens), (30, 25));
        assert!(totals(&json!([{"name": "other", "accepted_tokens": 1}])).is_none());
        assert!(totals(&json!([{"name": "other", "accepted_tokens": 0}])).is_some());
        assert!(EngineCounters::parse(&json!({"engine": null})).is_none());
        assert!(EngineCounters::parse(&json!({"engine": {"completion_tokens": 1}})).is_none());
    }

    #[test]
    fn a_split_needs_exactly_the_tokens_of_the_run() {
        let before = EngineCounters {
            completion_tokens: 50,
            mtp_tokens: 10,
            lookup_tokens: 5,
        };
        let after = EngineCounters {
            completion_tokens: 150,
            mtp_tokens: 50,
            lookup_tokens: 15,
        };
        let origin = before.split(&after, 100).expect("matches");
        assert_eq!((origin.mtp, origin.lookup, origin.normal), (40, 10, 50));
        assert!(before.split(&after, 99).is_none());
        // Totals that ran backwards: the engine restarted.
        assert!(after.split(&before, 100).is_none());
    }
}
