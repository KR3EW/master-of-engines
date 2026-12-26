//! Turns measured runs into files: the detail report (everything that was measured) and the
//! leaderboard result of format 0.4 (only what that format knows, and only if complete).
//!
//! Every scenario is reported once per language of the task texts. The English series is the
//! one that is ranked; a leaderboard file needs it complete. Series in other languages are
//! additional information and are left out of the file if they are incomplete.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::Error;
use crate::client::Health;
use crate::machine::MachineInfo;
use crate::mean::writing_mean;
use crate::origin::LookupSetting;
use crate::runner::{RunConfig, RunRecord, ScenarioResult, Session, unit_of};
use crate::suite::{Kind, Lang, Suite};

/// Version of this crate.
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Commit the tool was built from, if the build could determine it.
pub const TOOL_COMMIT: Option<&str> = option_env!("MOE_BENCH_COMMIT");

/// Lower-case hexadecimal SHA-256.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// SHA-256 over the token ids as decimal numbers joined by commas (see leaderboard/README.md).
#[must_use]
pub fn sequence_sha256(token_ids: &[u64]) -> String {
    let joined = token_ids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    sha256_hex(joined.as_bytes())
}

/// Current time in UTC, truncated to the full hour, as `YYYY-MM-DDTHH:00:00Z`.
#[must_use]
pub fn created_utc_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    created_utc(seconds)
}

/// Formats seconds since the Unix epoch, truncated to the hour.
#[must_use]
pub fn created_utc(seconds: u64) -> String {
    let days = seconds / 86_400;
    let hour = (seconds % 86_400) / 3600;
    // Civil date from a day count (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:00:00Z")
}

/// SHA-256 over the generated text, as the leaderboard defines it for the determinism
/// kind `text`: the UTF-8 bytes of the reasoning text, one line feed, the answer text.
#[must_use]
pub fn text_sha256(reasoning: &str, answer: &str) -> String {
    sha256_hex(format!("{reasoning}\n{answer}").as_bytes())
}

/// Version of the leaderboard result format this tool writes.
pub const SCHEMA_VERSION: &str = "0.4";
/// Written where an endpoint does not say something. Never replaced by zero.
pub const NOT_REPORTED: &str = "not-reported";
/// Share of its prompt a cold reading scenario may find in a cache (the chat template).
const MAX_REUSED_PCT: u64 = 5;

/// Where the tokens of the counted runs came from, or that the engine does not say.
#[must_use]
pub fn origin_json(result: &ScenarioResult) -> Value {
    result.origin().map_or(json!(NOT_REPORTED), |origin| {
        json!({
            "generated": origin.generated,
            "mtp": origin.mtp,
            "lookup": origin.lookup,
            "normal": origin.normal,
        })
    })
}

/// Reasoning and answer of the counted runs apart: tokens, and the median rate if every run
/// had enough tokens for one.
#[must_use]
pub fn writing_json(result: &ScenarioResult, suite: &Suite) -> Value {
    let summaries = result.summaries(suite);
    let phase = |tokens: &str, rate: &str| {
        let mut value = json!({"tokens": result.token_sum(tokens)?});
        if let Some(rate) = summaries.get(rate) {
            value["tok_s"] = json!(rate.median);
        }
        Some(value)
    };
    phase("reasoning_tokens", "reasoning_tok_s")
        .zip(phase("answer_tokens", "answer_tok_s"))
        .map_or(
            json!(NOT_REPORTED),
            |(reasoning, answer)| json!({"reasoning": reasoning, "answer": answer}),
        )
}

/// Prompt tokens of the counted runs: all, really read, reused; and the effective rate.
#[must_use]
pub fn reading_json(result: &ScenarioResult, suite: &Suite) -> Value {
    let sums = (|| {
        Some((
            result.token_sum("prompt_tokens")?,
            result.token_sum("cold_prompt_tokens")?,
            result.token_sum("cached_tokens")?,
            result
                .summaries(suite)
                .get("effective_prefill_tok_s")?
                .median,
        ))
    })();
    sums.map_or(json!(NOT_REPORTED), |(prompt, cold, reused, effective)| {
        json!({"prompt": prompt, "cold": cold, "reused": reused, "effective_tok_s": effective})
    })
}

/// Result of the deterministic run.
#[derive(Debug, Clone)]
pub struct Determinism {
    /// Identifier of the fixed prompt.
    pub prompt_id: String,
    /// Language of the prompt (the ranked one, so that hashes of different sessions compare).
    pub language: Lang,
    /// Seed that was sent.
    pub seed: u64,
    /// Generated tokens according to the endpoint.
    pub completion_tokens: Option<u64>,
    /// SHA-256 of the generated text, see [`text_sha256`].
    pub text_sha256: String,
    /// Number of generated characters (reasoning and answer).
    pub text_chars: usize,
    /// True if the first request ran to its end.
    pub complete: bool,
    /// True if a second identical request produced the identical text.
    pub repeatable: bool,
    /// Token ids, if the endpoint streamed them.
    pub token_ids: Vec<u64>,
    /// How the two requests ended.
    pub outcome: String,
}

impl Determinism {
    fn to_report(&self) -> Value {
        json!({
            "prompt_id": self.prompt_id,
            "language": self.language.code(),
            "seed": self.seed,
            "sampler": "greedy",
            "outcome": self.outcome,
            "completion_tokens": self.completion_tokens,
            "text_sha256": self.text_sha256,
            "repeatable": self.repeatable,
            "text_chars": self.text_chars,
            "ids_streamed": self.token_ids.len(),
            "sequence_sha256": if self.token_ids.is_empty() { Value::Null } else { json!(sequence_sha256(&self.token_ids)) },
        })
    }
}

fn record_json(record: &RunRecord) -> Value {
    let metrics: Map<String, Value> = record
        .metrics
        .iter()
        .map(|(name, value)| (name.clone(), json!(crate::stats::round3(*value))))
        .collect();
    json!({"outcome": record.outcome, "flags": record.flags, "metrics": metrics})
}

fn health_label(health: Health) -> &'static str {
    match health {
        Health::Unknown => "no-health-route",
        Health::Idle => "idle",
        Health::Busy(_) => "busy",
        Health::UpNoActivityInfo => "up-no-activity-info",
    }
}

/// Everything one session produced.
#[derive(Debug)]
pub struct SessionOutput<'a> {
    /// The session (label, counters).
    pub session: &'a Session<'a>,
    /// Results per scenario.
    pub results: &'a [ScenarioResult],
    /// The deterministic run, if it was made.
    pub determinism: Option<&'a Determinism>,
    /// The machine description, if the engine runs on this machine.
    pub machine: Option<&'a MachineInfo>,
}

/// Builds the detail report: every scenario, every metric, every raw run.
#[must_use]
pub fn detail_report(
    output: &SessionOutput<'_>,
    suite: &Suite,
    config: &RunConfig,
    manifest: Option<&Manifest>,
    created: &str,
) -> Value {
    let scenarios: Vec<Value> = output
        .results
        .iter()
        .map(|result| {
            let summaries = result.summaries(suite);
            let mut flags: Vec<String> = Vec::new();
            for run in result.runs.iter().chain(&result.failed) {
                for flag in &run.flags {
                    if !flags.contains(flag) {
                        flags.push(flag.clone());
                    }
                }
            }
            let key = result.def.kind.key_metric();
            if summaries.get(key).is_some_and(|summary| summary.noisy) {
                flags.push("noisy".into());
            }
            if summaries
                .get(key)
                .is_some_and(|summary| !summary.outliers.is_empty())
            {
                flags.push("outlier-runs".into());
            }
            let metrics: Map<String, Value> = summaries
                .iter()
                .map(|(name, summary)| {
                    let mut value = serde_json::to_value(summary).unwrap_or(Value::Null);
                    if let Some(object) = value.as_object_mut() {
                        object.insert("unit".into(), json!(unit_of(name)));
                    }
                    (name.clone(), value)
                })
                .collect();
            let cold_read = result.cold_read().map_or(Value::Null, |(seconds, rate)| {
                json!({
                    "seconds": crate::stats::round3(seconds),
                    "prefill_tok_s": rate.map(crate::stats::round3),
                    "samples": 1,
                })
            });
            json!({
                "id": result.def.id,
                "kind": result.def.kind.name(),
                "language": result.lang.code(),
                "series": suite.language(result.lang).map(|l| l.series.as_str()),
                "ranked": result.lang == Lang::RANKED,
                "cold_read": cold_read,
                "status": result.status(config.runs),
                "key_metric": key,
                "nominal_prompt_tokens": result.def.prompt_tokens,
                "max_tokens": result.def.max_tokens,
                "sampling": result.def.sampling,
                "flags": flags,
                "counted_runs": result.runs.len(),
                "origin": origin_json(result),
                "writing": writing_json(result, suite),
                "written_language": crate::written::language_json(&result.runs),
                "reading": reading_json(result, suite),
                "metrics": metrics,
                "warmup": result.warmup.iter().map(record_json).collect::<Vec<_>>(),
                "raw": result.runs.iter().map(record_json).collect::<Vec<_>>(),
                "failed": result.failed.iter().map(record_json).collect::<Vec<_>>(),
            })
        })
        .collect();
    let machine = output.machine.map_or(Value::Null, |info| {
        json!({"hardware": info.hardware, "software": info.software, "idle_cpu_pct": info.idle_cpu_pct})
    });
    let calibrations = output.session.calibrations();
    let mut languages: Vec<Lang> = Vec::new();
    for result in output.results {
        if !languages.contains(&result.lang) {
            languages.push(result.lang);
        }
    }
    let sizing: Vec<Value> = calibrations
        .iter()
        .filter(|(lang, _)| languages.contains(lang))
        .map(|(lang, calibration)| {
            json!({
                "language": lang.code(),
                "chars_per_token": crate::stats::round3(calibration.chars_per_token),
                "template_tokens": crate::stats::round3(calibration.overhead_tokens),
                "calibrated": calibration.calibrated,
            })
        })
        .collect();
    let writing_means: Vec<Value> = languages
        .iter()
        .filter_map(|lang| Some((lang, writing_mean(output.results, suite, *lang)?)))
        .map(|(lang, mean)| {
            let excluded: Vec<Value> = mean
                .excluded
                .iter()
                .map(|(id, reason)| json!({"scenario": id, "reason": reason}))
                .collect();
            json!({
                "language": lang.code(),
                "tok_s": crate::stats::round3(mean.tok_s),
                "included": mean.included,
                "excluded": excluded,
                "origin_not_reported": mean.unchecked,
            })
        })
        .collect();
    let stated = |value: Option<Value>| value.unwrap_or_else(|| json!("not-stated"));
    let setting = |name: &str| stated(manifest.and_then(|m| m.settings.get(name).cloned()));
    let conditions = json!({
        "power_limit_w": stated(manifest.and_then(Manifest::power_limit)),
        "rounding_class": setting("rounding_class"),
        "computes_full_model": setting("computes_full_model"),
        "approximations": setting("approximations"),
    });
    json!({
        "format": "moe-bench-report",
        "format_version": "0.3",
        "created_utc": created,
        "tool": {"name": "moe-bench", "version": TOOL_VERSION, "commit": TOOL_COMMIT, "suite_version": suite.suite_version},
        "label": output.session.label,
        "languages": languages.iter().map(|lang| lang.code()).collect::<Vec<_>>(),
        "ranked_language": Lang::RANKED.code(),
        "run_settings": {
            "runs": config.runs,
            "warmup_runs": config.warmup_runs,
            "seed": suite.seed,
            "prompt_sizing": sizing,
            "timeout_s": config.timeout.as_secs(),
            "sampling": suite.sampling,
            "sampling_preset_forced": suite.forced_sampling,
            "extra_body_fields": output.session.target.extra_body.keys().collect::<Vec<_>>(),
        },
        "conditions": conditions,
        "context_lookup": {
            "setting": output.session.lookup.label(),
            "series_without_lookup": output.session.without_lookup(),
        },
        "writing_mean": writing_means,
        "endpoint_health": health_label(output.session.last_health),
        "foreign_load_seen": output.session.foreign_load_seen,
        "session": {"aborted_runs": output.session.aborted_runs},
        "machine": machine,
        "scenarios": scenarios,
        "determinism": output.determinism.map_or(Value::Null, Determinism::to_report),
        "accuracy": {"status": "not-measured", "reason": "accuracy is measured by the engine itself and passed in through the manifest"},
    })
}

/// The generated texts of the counted runs. Only for tasks of the suite: with other messages in
/// the request (`--extra-body`) the tool refuses `--keep-texts`.
#[must_use]
pub fn texts_document(output: &SessionOutput<'_>, suite: &Suite, created: &str) -> Value {
    let mut texts = Vec::new();
    for result in output.results {
        for (run, record) in result.runs.iter().enumerate() {
            for (request, text) in record.written.iter().enumerate() {
                texts.push(json!({
                    "scenario": result.def.id,
                    "language": result.lang.code(),
                    "run": run,
                    "request": request,
                    "reasoning": text.reasoning,
                    "answer": text.answer,
                }));
            }
        }
    }
    json!({
        "format": "moe-bench-texts",
        "format_version": "0.1",
        "created_utc": created,
        "tool": {"name": "moe-bench", "version": TOOL_VERSION, "commit": TOOL_COMMIT, "suite_version": suite.suite_version},
        "label": output.session.label,
        "texts": texts,
    })
}

/// What the tool cannot find out through an HTTP address and the submitter must state.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The `engine` object of the result format.
    pub engine: Map<String, Value>,
    /// The `model` object of the result format.
    pub model: Map<String, Value>,
    /// The `settings` object of the result format (`prompt_cache` is always written as
    /// false). It must contain `approximations`: every switch that can change the output
    /// compared with tier `exact`, as name, kind and value; an empty list only with tier
    /// `exact`. Also `computes_full_model` and `rounding_class`. `context_lookup` is written
    /// from what the endpoint reports; state it only for an endpoint that does not.
    pub settings: Map<String, Value>,
    /// Hardware class, for example `amd-strix-halo-128g`.
    pub class_id: String,
    /// Declared hardware properties merged over the detected ones (memory type, form, ...).
    #[serde(default)]
    pub hardware: Map<String, Value>,
    /// Declared software properties merged over the detected ones.
    #[serde(default)]
    pub software: Map<String, Value>,
    /// The `accuracy` object, as measured by the engine's own tooling (reference fields
    /// plus `prefill` and `decode`). Left out: the file says `not-measured`, is listed
    /// separately and can never be confirmed.
    #[serde(default)]
    pub accuracy: Option<Map<String, Value>>,
    /// The `device_profile` object of the result format: measured read bandwidth, power
    /// limit, driver. Optional; it gives the page the bandwidth bound of the device.
    #[serde(default)]
    pub device_profile: Option<Map<String, Value>>,
    /// Power limit during the session in whole watts, or `"unknown"`. May be left out if the
    /// device profile has it.
    #[serde(default)]
    pub power_limit_w: Option<Value>,
    /// Optional note.
    #[serde(default)]
    pub notes: Option<String>,
}

impl Manifest {
    /// Parses a manifest.
    ///
    /// # Errors
    /// Fails if the text is not a manifest.
    pub fn parse(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text).map_err(|error| Error::Input {
            what: "manifest",
            problem: error.to_string(),
        })
    }

    /// The stated power limit: its own field, or the one of the device profile.
    #[must_use]
    pub fn power_limit(&self) -> Option<Value> {
        self.power_limit_w.clone().or_else(|| {
            self.device_profile
                .as_ref()
                .and_then(|profile| profile.get("power_limit_w").cloned())
        })
    }

    /// What the conditions lack, in words for the submitter.
    fn missing_conditions(&self) -> Vec<String> {
        let mut missing = Vec::new();
        let limit = self.power_limit();
        if !limit.is_some_and(|w| w.as_u64().is_some_and(|w| w > 0) || w == "unknown") {
            missing.push(
                "power_limit_w in the manifest (the limit during the session in whole watts, or \"unknown\")"
                    .into(),
            );
        }
        if !self
            .settings
            .get("rounding_class")
            .is_some_and(Value::is_string)
        {
            missing.push(
                "settings.rounding_class in the manifest (as the engine names its arithmetic, or \"unknown\")"
                    .into(),
            );
        }
        let kinds: Vec<Option<&str>> = self
            .settings
            .get("approximations")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|switch| switch.get("kind").and_then(Value::as_str))
            .collect();
        if kinds.contains(&None) {
            missing.push("settings.approximations in the manifest: a kind for every switch".into());
        }
        let full = if kinds
            .iter()
            .any(|kind| matches!(kind, Some("skipped-experts" | "skipped-layers")))
        {
            json!(false)
        } else if kinds.contains(&Some("unknown")) {
            json!("unknown")
        } else {
            json!(true)
        };
        if self.settings.get("computes_full_model") != Some(&full) {
            missing.push(format!(
                "settings.computes_full_model in the manifest ({full} with the kinds of switches it lists)"
            ));
        }
        missing
    }

    /// A template with placeholders to fill in.
    #[must_use]
    pub fn template() -> Value {
        json!({
            "class_id": "vendor-chip-128g",
            "engine": {
                "name": "engine-name", "version": "0.0.0",
                "commit": "0000000000000000000000000000000000000000",
                "binary_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                "adapter": "openai-http",
                "compute_path": "kernel-generation-or-path-the-engine-reports",
                "build": {"official": false, "features": []}
            },
            "model": {
                "name": "model-name", "source_repo": "owner/name",
                "revision": "0000000000000000000000000000000000000000", "format": "safetensors",
                "files": [{"name": "model.safetensors", "bytes": 1, "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}]
            },
            "settings": {
                "tier": "fast",
                "approximations": [
                    {"name": "trunk-precision-recipe", "kind": "number-format", "value": "name of the recipe"},
                    {"name": "draft-experts", "kind": "skipped-experts", "value": "6 of 10"}
                ],
                "computes_full_model": false,
                "rounding_class": "name-the-engine-uses",
                "backend": "vulkan", "threads": 1, "context": 32768, "tuned": false, "flags": []
            },
            "power_limit_w": 120,
            "hardware": {"memory": {"type": "LPDDR5X", "speed_mts": 8000, "channels": 4, "source": "declared"}, "form": "mini-pc"},
            "device_profile": {
                "memory_read_gb_s": 200.0, "memory_read_method": "name-of-the-measuring-program",
                "power_limit_w": 120, "driver": {"name": "driver-name", "version": "1.0.0"}
            },
            "accuracy": {
                "status": "measured",
                "reference_tier": "exact", "reference_id": "reference-name",
                "reference_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                "corpus_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                "prefill": {"positions": 32768, "kld_mean": 0.0, "top1_agreement_pct": 100.0},
                "decode": {"positions": 32768, "kld_mean": 0.0, "top1_agreement_pct": 100.0}
            }
        })
    }
}

/// What the submitter passes on the command line for a leaderboard file.
#[derive(Debug, Clone)]
pub struct Submission {
    /// GitHub account name.
    pub github: String,
    /// Commit of the main branch (40 hexadecimal digits).
    pub challenge: String,
    /// Commit of the tool, if the build did not record one.
    pub tool_commit: Option<String>,
    /// Number of this attempt within the session.
    pub attempt_index: u32,
    /// True if the session was forced to run although the system was not quiet.
    pub forced: bool,
}

fn merge(base: &mut Map<String, Value>, over: &Map<String, Value>) {
    for (key, value) in over {
        match (base.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(incoming)) => merge(existing, incoming),
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

fn is_gitsha(text: &str) -> bool {
    text.len() == 40
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// One entry of the `scenarios` list of the result format, if the series is complete.
fn scenario_entry(
    result: &ScenarioResult,
    schema_id: &str,
    metric: &str,
    suite: &Suite,
    config: &RunConfig,
) -> Option<Value> {
    let summaries = result.summaries(suite);
    let summary = summaries.get(metric)?;
    if summary.runs.len() < 5 || result.status(config.runs) != "ok" {
        return None;
    }
    let mut entry = json!({
        "id": schema_id,
        "language": result.lang.code(),
        "unit": match unit_of(metric) { "tok/s" => "tok/s", "ms" => "ms", _ => "MiB" },
        "sampling_preset": result.def.sampling,
        "warmup_runs": config.warmup_runs,
        "runs": summary.runs,
        "median": summary.median,
        "min": summary.min,
        "max": summary.max,
        "cv_pct": summary.cv_pct,
    });
    let marks: Vec<&str> = ["token-not-visible", "short-window", "not-simultaneous"]
        .into_iter()
        .filter(|mark| result.flagged(mark))
        .collect();
    if !marks.is_empty() {
        entry["marks"] = json!(marks);
    }
    match metric {
        "decode_tok_s" => {
            entry["origin"] = origin_json(result);
            entry["writing"] = writing_json(result, suite);
        }
        "prefill_tok_s" => entry["reading"] = reading_json(result, suite),
        "total_tok_s" => {
            entry["origin"] = origin_json(result);
            entry["users"] = json!({
                "count": result.def.parallel,
                "all_writing_s": summaries.get("all_writing_s")?.runs,
            });
        }
        _ => {}
    }
    // Drafting statistics belong to the generation rate of one conversation.
    if metric == "decode_tok_s" {
        let mut draft = Map::new();
        for (name, field, low, high) in [
            ("draft_tokens_per_pass", "tokens_per_pass", 1.0, 64.0),
            ("draft_acceptance_pct", "acceptance_pct", 0.0, 100.0),
            ("draft_pass_ms", "pass_ms", 0.0, 1_000_000.0),
        ] {
            if let Some(value) = summaries.get(name).map(|summary| summary.median)
                && (low..=high).contains(&value)
            {
                draft.insert(field.into(), json!(crate::stats::round3(value)));
            }
        }
        if !draft.is_empty() {
            entry["draft"] = Value::Object(draft);
        }
    }
    Some(entry)
}

/// Series in languages other than English that are left out of a leaderboard file because
/// they are incomplete, as `<scenario> (<language>)`. They stay in the detail report.
#[must_use]
pub fn omitted_additional_series(
    results: &[ScenarioResult],
    suite: &Suite,
    config: &RunConfig,
) -> Vec<String> {
    let mut omitted = Vec::new();
    for result in results.iter().filter(|r| r.lang != Lang::RANKED) {
        for (schema_id, metric) in &result.def.schema {
            if scenario_entry(result, schema_id, metric, suite, config).is_none() {
                omitted.push(format!("{schema_id} ({})", result.lang.code()));
            }
        }
    }
    omitted
}

/// Builds the leaderboard result of format 0.4.
///
/// Every scenario of the leaderboard set appears once per language that was run; the
/// English series must be complete, series in other languages are added when they are
/// complete. Accuracy that is not in the manifest is written as `not-measured`; a
/// deterministic run without token ids is hashed over its text; throttling is `unknown`
/// because this tool does not measure it.
///
/// # Errors
/// Returns [`Error::Incomplete`] naming everything that is missing: a session without the
/// English series of the mandatory scenarios, the deterministic run or the list of
/// approximation switches gets no leaderboard file at all.
pub fn leaderboard_result(
    output: &SessionOutput<'_>,
    suite: &Suite,
    config: &RunConfig,
    manifest: &Manifest,
    submission: &Submission,
    created: &str,
) -> Result<Value, Error> {
    let mut missing: Vec<String> = Vec::new();
    let tool_commit = submission
        .tool_commit
        .as_deref()
        .or(TOOL_COMMIT)
        .unwrap_or("");
    if !is_gitsha(tool_commit) {
        missing.push("tool commit (pass --tool-commit)".into());
    }
    if !is_gitsha(&submission.challenge) {
        missing.push("challenge (pass --challenge with a commit of the main branch)".into());
    }
    let Some(machine) = output.machine else {
        return Err(Error::Incomplete(
            "machine description (run on the engine's machine or pass --machine-file)".into(),
        ));
    };
    let accuracy = match &manifest.accuracy {
        Some(measured) => {
            let mut accuracy = measured.clone();
            accuracy
                .entry("status".to_owned())
                .or_insert_with(|| json!("measured"));
            accuracy
        }
        None => {
            let mut accuracy = Map::new();
            accuracy.insert("status".to_owned(), json!("not-measured"));
            accuracy
        }
    };
    match manifest.settings.get("approximations") {
        Some(Value::Array(switches)) => {
            let exact = manifest.settings.get("tier").and_then(Value::as_str) == Some("exact");
            if exact != switches.is_empty() {
                missing.push(
                    "settings.approximations in the manifest (empty for tier exact and only then)"
                        .into(),
                );
            }
        }
        _ => missing.push(
            "settings.approximations in the manifest (every switch that can change the output \
             compared with tier exact, as name and value; an empty list only with tier exact)"
                .into(),
        ),
    }

    missing.extend(manifest.missing_conditions());
    let reported = output.session.lookup;
    let declared = manifest
        .settings
        .get("context_lookup")
        .and_then(Value::as_str);
    let lookup = match reported {
        // The endpoint does not say: the submitter's word counts.
        LookupSetting::NotReported if output.session.without_lookup() => "off",
        LookupSetting::NotReported => declared.unwrap_or(NOT_REPORTED),
        known => known.label(),
    };
    if declared.is_some_and(|declared| declared != lookup) {
        missing.push(format!(
            "settings.context_lookup in the manifest contradicts the session ({lookup})"
        ));
    }
    for result in output
        .results
        .iter()
        .filter(|r| r.def.kind == Kind::Prefill)
    {
        if let (Some(prompt), Some(reused)) = (
            result.token_sum("prompt_tokens"),
            result.token_sum("cached_tokens"),
        ) && reused * 100 > prompt * MAX_REUSED_PCT
        {
            missing.push(format!(
                "cold runs of {} ({reused} of {prompt} prompt tokens were reused from a cache)",
                result.def.id
            ));
        }
    }

    // English first, then the additional languages in the order they ran.
    let mut ordered: Vec<&ScenarioResult> = output
        .results
        .iter()
        .filter(|r| r.lang == Lang::RANKED)
        .collect();
    ordered.extend(output.results.iter().filter(|r| r.lang != Lang::RANKED));
    let mut scenarios = Vec::new();
    for result in ordered {
        for (schema_id, metric) in &result.def.schema {
            match scenario_entry(result, schema_id, metric, suite, config) {
                Some(entry) => scenarios.push(entry),
                None if result.lang == Lang::RANKED => missing.push(format!(
                    "scenario {schema_id} in English (needs at least five counted runs with token counts)"
                )),
                None => {}
            }
        }
    }
    for required in ["decode-short", "decode-long", "prefill-512", "prefill-8k"] {
        let present = scenarios
            .iter()
            .any(|s| s["id"] == required && s["language"] == Lang::RANKED.code());
        if !present && !missing.iter().any(|m| m.contains(required)) {
            missing.push(format!(
                "mandatory scenario {required} in English (run the set leaderboard with English \
                 among the languages)"
            ));
        }
    }
    if config.warmup_runs < 1 {
        missing.push("warm-up run".into());
    }
    // 256 token ids if the endpoint streams them; otherwise the hash of the text.
    let english = output
        .determinism
        .filter(|d| d.language == Lang::RANKED && d.prompt_id == suite.determinism.prompt_id);
    let by_ids = english.is_some_and(|d| d.token_ids.len() == 256);
    let by_text = english.is_some_and(|d| d.complete && d.token_ids.is_empty() && d.text_chars > 0);
    if !by_ids && !by_text {
        missing.push(
            "deterministic run (256 token ids from the endpoint, or a complete answer text)".into(),
        );
    }
    if !missing.is_empty() {
        return Err(Error::Incomplete(missing.join("; ")));
    }

    let mut hardware = machine.hardware.clone();
    merge(&mut hardware, &manifest.hardware);
    hardware.insert("class_id".into(), json!(manifest.class_id));
    let mut software = machine.software.clone();
    merge(&mut software, &manifest.software);
    let mut settings = manifest.settings.clone();
    settings.insert("prompt_cache".into(), json!(false));
    settings.insert("context_lookup".into(), json!(lookup));
    let determinism = output.determinism.map_or(Value::Null, |d| {
        if by_ids {
            json!({
                "prompt_id": d.prompt_id,
                "seed": d.seed,
                "sampler": "greedy",
                "n_tokens": 256,
                "kind": "token-ids",
                "sequence_sha256": sequence_sha256(&d.token_ids),
                "token_ids": d.token_ids,
            })
        } else {
            json!({
                "prompt_id": d.prompt_id,
                "seed": d.seed,
                "sampler": "greedy",
                "n_tokens": 256,
                "kind": "text",
                "sequence_sha256": d.text_sha256,
            })
        }
    });
    let quiet =
        !submission.forced && !output.session.foreign_load_seen && machine.idle_cpu_pct <= 5.0;
    let mut document = json!({
        "schema_version": SCHEMA_VERSION,
        "result_id": "000000000000",
        "created_utc": created,
        "submission": {"github": submission.github, "state": "submitted", "license": "CC0-1.0"},
        "tool": {"name": "moe-bench", "version": TOOL_VERSION, "commit": tool_commit, "suite_version": suite.suite_version},
        "challenge": {"source": "git-main-commit", "value": submission.challenge},
        "engine": manifest.engine,
        "model": manifest.model,
        "hardware": hardware,
        "software": software,
        "settings": settings,
        "conditions": {"quiet": quiet, "idle_cpu_pct": machine.idle_cpu_pct, "throttled": "unknown", "power_limit_w": manifest.power_limit()},
        "session": {"attempt_index": submission.attempt_index, "aborted_runs": output.session.aborted_runs},
        "scenarios": scenarios,
        "accuracy": accuracy,
        "determinism": determinism,
    });
    if let Some(profile) = &manifest.device_profile {
        document["device_profile"] = Value::Object(profile.clone());
    }
    if let Some(notes) = &manifest.notes {
        document["notes"] = json!(notes);
    }
    let id = result_id(&document)
        .ok_or_else(|| Error::Incomplete("manifest lacks engine or model fields".into()))?;
    document["result_id"] = json!(id);
    Ok(document)
}

/// The identifier derived from the content, as defined in leaderboard/README.md.
#[must_use]
pub fn result_id(document: &Value) -> Option<String> {
    let text = |pointer: &str| document.pointer(pointer).and_then(Value::as_str);
    let mut parts: Vec<String> = vec![
        "moe-result".into(),
        text("/schema_version")?.into(),
        text("/created_utc")?.into(),
        text("/submission/github")?.to_lowercase(),
        text("/challenge/value")?.into(),
        text("/engine/name")?.into(),
        text("/engine/version")?.into(),
        text("/engine/binary_sha256")?.into(),
    ];
    for file in document.pointer("/model/files")?.as_array()? {
        parts.push(file.get("sha256")?.as_str()?.into());
    }
    parts.push(text("/hardware/class_id")?.into());
    parts.push(text("/settings/tier")?.into());
    for switch in document.pointer("/settings/approximations")?.as_array()? {
        parts.push(format!(
            "{}={}",
            switch.get("name")?.as_str()?,
            switch.get("value")?.as_str()?
        ));
    }
    parts.push(text("/determinism/kind")?.into());
    parts.push(text("/determinism/sequence_sha256")?.into());
    // Two sessions that differ only in these give the same output.
    parts.push(text("/settings/rounding_class")?.into());
    parts.push(text("/settings/context_lookup")?.into());
    let limit = document.pointer("/conditions/power_limit_w")?;
    parts.push(
        limit
            .as_str()
            .map_or_else(|| limit.to_string(), str::to_owned),
    );
    Some(sha256_hex(parts.join("\n").as_bytes())[..12].to_owned())
}

/// File name of a leaderboard result: `<YYYYMMDD>-<result_id>.json`.
#[must_use]
pub fn result_file_name(document: &Value) -> String {
    let day: String = document["created_utc"]
        .as_str()
        .unwrap_or("")
        .chars()
        .take(10)
        .filter(|c| *c != '-')
        .collect();
    format!(
        "{day}-{}.json",
        document["result_id"].as_str().unwrap_or("unknown")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_match_the_validator_definitions() {
        // python3: hashlib.sha256(b"17,4021,9").hexdigest()
        assert_eq!(sequence_sha256(&[17, 4021, 9]), sha256_hex(b"17,4021,9"));
        // Reasoning, one line feed, answer; the line feed is there without reasoning too.
        assert_eq!(text_sha256("think", "answer"), sha256_hex(b"think\nanswer"));
        assert_eq!(text_sha256("", "answer"), sha256_hex(b"\nanswer"));
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn time_is_truncated_to_the_hour() {
        assert_eq!(created_utc(0), "1970-01-01T00:00:00Z");
        // 2026-12-20 13:47:11 UTC
        assert_eq!(created_utc(1_797_774_431), "2026-12-20T13:00:00Z");
        // 2028-02-29 23:59:59 UTC (leap day)
        assert_eq!(created_utc(1_835_481_599), "2028-02-29T23:00:00Z");
    }
}
