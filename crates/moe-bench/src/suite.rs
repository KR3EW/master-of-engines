//! Scenario definitions and task texts. Both are data under `bench/` in the repository and
//! are compiled into the binary, so that the tool measures the same thing everywhere.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Error;

const SUITE_JSON: &str = include_str!("../../../bench/suite.json");
const TASKS_JSON: &str = include_str!("../../../bench/tasks.json");
const SYSTEM_EN: &str = include_str!("../../../bench/system/agent-system.en.md");
const SYSTEM_DE: &str = include_str!("../../../bench/system/agent-system.de.md");

/// Language of the task texts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Lang {
    /// English texts.
    En,
    /// German texts.
    De,
}

impl Lang {
    /// Two-letter code.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::De => "de",
        }
    }
}

/// What a scenario does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Generation rate after a short prompt.
    Decode,
    /// Cold reading of a prompt of a given size.
    Prefill,
    /// Time to the first token of a chat prompt.
    Ttft,
    /// A task behind the long agent-style system text, as in everyday agent use.
    Agent,
    /// Several turns in one conversation (prefix cache).
    Followup,
    /// Several conversations at the same time.
    Parallel,
    /// Abort a long generation, then measure how fast the endpoint answers again.
    Abort,
}

impl Kind {
    /// Name used in reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Ttft => "ttft",
            Self::Agent => "agent",
            Self::Followup => "followup",
            Self::Parallel => "parallel",
            Self::Abort => "abort",
        }
    }

    /// The metric without which a run of this kind does not count.
    #[must_use]
    pub fn key_metric(self) -> &'static str {
        match self {
            Self::Decode | Self::Agent => "decode_tok_s",
            Self::Prefill => "prefill_tok_s",
            Self::Ttft => "ttft_ms",
            Self::Followup => "followup_ttft_ms",
            Self::Parallel => "total_tok_s",
            Self::Abort => "recover_ttft_ms",
        }
    }
}

/// One scenario as defined in `bench/suite.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDef {
    /// Identifier, also used on the command line.
    pub id: String,
    /// What it does.
    pub kind: Kind,
    /// Nominal prompt size in tokens (the real count comes from the endpoint).
    #[serde(default)]
    pub prompt_tokens: u64,
    /// Limit for the generated tokens.
    pub max_tokens: u64,
    /// Name of the sampling preset.
    pub sampling: String,
    /// Task name for `agent` scenarios.
    #[serde(default)]
    pub task: Option<String>,
    /// Number of turns for `followup` scenarios.
    #[serde(default)]
    pub turns: Option<usize>,
    /// Number of simultaneous conversations for `parallel` scenarios.
    #[serde(default)]
    pub parallel: Option<usize>,
    /// Number of chunks after which an `abort` scenario closes the connection.
    #[serde(default)]
    pub abort_after_chunks: Option<usize>,
    /// Named groups this scenario belongs to.
    pub sets: Vec<String>,
    /// Leaderboard scenario id to metric name, for scenarios the result format knows.
    #[serde(default)]
    pub schema: BTreeMap<String, String>,
}

/// Definition of the deterministic run.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeterminismDef {
    /// Identifier of the fixed prompt.
    pub prompt_id: String,
    /// Nominal size of the handbook part in the prompt.
    pub prompt_tokens: u64,
    /// Number of tokens to generate.
    pub max_tokens: u64,
}

/// The whole suite.
#[derive(Debug, Clone, Deserialize)]
pub struct Suite {
    /// Version of scenarios, texts and rules.
    pub suite_version: String,
    /// Seed sent with every request.
    pub seed: u64,
    /// Characters per token used to size prompts (nominal).
    pub chars_per_token: f64,
    /// Coefficient of variation above which a metric counts as noisy.
    pub noisy_cv_pct: f64,
    /// Distance from the median, in percent, above which a single run is marked.
    pub outlier_pct: f64,
    /// Warm-up runs per scenario.
    pub warmup_runs: u32,
    /// Counted runs per scenario.
    pub runs: u32,
    /// Sampling presets: name to request fields.
    pub sampling: BTreeMap<String, Map<String, Value>>,
    /// The deterministic run.
    pub determinism: DeterminismDef,
    /// All scenarios, in the order they run.
    pub scenarios: Vec<ScenarioDef>,
    /// Set when every scenario was switched to one sampling preset (`force_sampling`).
    /// Such a session measures something else than the suite defines: no leaderboard file.
    #[serde(skip)]
    pub forced_sampling: Option<String>,
}

impl Suite {
    /// Loads the built-in suite.
    ///
    /// # Errors
    /// Fails if the embedded definition is broken (a build defect).
    pub fn builtin() -> Result<Self, Error> {
        let suite: Self = serde_json::from_str(SUITE_JSON)
            .map_err(|error| Error::Suite(format!("suite.json: {error}")))?;
        for scenario in &suite.scenarios {
            if !suite.sampling.contains_key(&scenario.sampling) {
                return Err(Error::Suite(format!(
                    "{}: unknown sampling preset",
                    scenario.id
                )));
            }
        }
        Ok(suite)
    }

    /// Runs every scenario with the named sampling preset instead of the one it names, for
    /// example the decode scenarios with the vendor preset. The detail report shows the
    /// preset per scenario; a leaderboard file is refused for such a session.
    ///
    /// # Errors
    /// Fails if the suite has no preset of that name.
    pub fn force_sampling(&mut self, preset: &str) -> Result<(), Error> {
        if !self.sampling.contains_key(preset) {
            let known: Vec<&str> = self.sampling.keys().map(String::as_str).collect();
            return Err(Error::Suite(format!(
                "no sampling preset named {preset} (known: {})",
                known.join(", ")
            )));
        }
        for scenario in &mut self.scenarios {
            preset.clone_into(&mut scenario.sampling);
        }
        self.forced_sampling = Some(preset.to_owned());
        Ok(())
    }

    /// Picks scenarios by set name or by id (comma-separated mix allowed).
    ///
    /// # Errors
    /// Fails if a name matches neither a set nor a scenario.
    pub fn select(&self, names: &str) -> Result<Vec<ScenarioDef>, Error> {
        let mut picked: Vec<ScenarioDef> = Vec::new();
        for name in names
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            let matches: Vec<&ScenarioDef> = self
                .scenarios
                .iter()
                .filter(|scenario| {
                    scenario.id == name || scenario.sets.iter().any(|set| set == name)
                })
                .collect();
            if matches.is_empty() {
                return Err(Error::Suite(format!("no scenario or set named {name}")));
            }
            for scenario in matches {
                if !picked.iter().any(|have| have.id == scenario.id) {
                    picked.push(scenario.clone());
                }
            }
        }
        Ok(picked)
    }
}

/// Task texts and the long system text in one language.
#[derive(Debug, Clone)]
pub struct Corpus {
    /// Language of the texts.
    pub lang: Lang,
    system: &'static str,
    paragraphs: Vec<&'static str>,
    tasks: Map<String, Value>,
}

impl Corpus {
    /// Loads the built-in texts.
    ///
    /// # Errors
    /// Fails if the embedded task file is broken (a build defect).
    pub fn builtin(lang: Lang) -> Result<Self, Error> {
        let all: Value = serde_json::from_str(TASKS_JSON)
            .map_err(|error| Error::Suite(format!("tasks.json: {error}")))?;
        let tasks = all
            .get(lang.code())
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| Error::Suite("tasks.json: language missing".into()))?;
        let system = match lang {
            Lang::En => SYSTEM_EN,
            Lang::De => SYSTEM_DE,
        };
        let paragraphs = system
            .split("\n\n")
            .filter(|part| !part.trim().is_empty())
            .collect();
        Ok(Self {
            lang,
            system,
            paragraphs,
            tasks,
        })
    }

    /// The complete agent-style system text (about 18,000 tokens, nominal).
    #[must_use]
    pub fn system_text(&self) -> &'static str {
        self.system
    }

    /// A task text by name; empty if the name is unknown.
    #[must_use]
    pub fn task(&self, name: &str) -> &str {
        self.tasks.get(name).and_then(Value::as_str).unwrap_or("")
    }

    /// The user turns of the follow-up conversation.
    #[must_use]
    pub fn followups(&self) -> Vec<&str> {
        self.tasks
            .get("followups")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default()
    }

    /// A part of the handbook of roughly `tokens` tokens. The handbook is used as a ring:
    /// `rotation` moves the starting paragraph, so that consecutive runs read different
    /// ("cold") data even on an endpoint that would otherwise recognise a prefix.
    #[must_use]
    pub fn slice(&self, tokens: u64, chars_per_token: f64, rotation: usize) -> String {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let target = (tokens as f64 * chars_per_token).max(1.0) as usize;
        let mut out = String::with_capacity(target + 64);
        let count = self.paragraphs.len().max(1);
        let mut index = rotation.wrapping_mul(37) % count;
        let mut chars = 0_usize;
        while chars < target && !self.paragraphs.is_empty() {
            let paragraph = self.paragraphs[index];
            let length = paragraph.chars().count() + 2;
            if chars + length > target {
                out.extend(paragraph.chars().take(target - chars));
                break;
            }
            out.push_str(paragraph);
            out.push_str("\n\n");
            chars += length;
            index = (index + 1) % count;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_suite_and_texts_load() {
        let suite = Suite::builtin().expect("suite");
        assert_eq!(suite.suite_version, "0.1");
        for name in ["leaderboard", "everyday", "acceptance", "quick", "all"] {
            assert!(!suite.select(name).expect(name).is_empty(), "{name}");
        }
        assert_eq!(suite.select("acceptance").expect("set").len(), 3);
        assert!(suite.select("nonsense").is_err());
        for lang in [Lang::En, Lang::De] {
            let corpus = Corpus::builtin(lang).expect("corpus");
            for task in [
                "decode", "prefill", "ttft", "parallel", "prose", "code", "extract", "copy",
            ] {
                assert!(!corpus.task(task).is_empty(), "{task}");
            }
            assert!(corpus.followups().len() >= 4);
            assert!(corpus.system_text().chars().count() > 60_000);
        }
    }

    #[test]
    fn sampling_can_be_forced_for_every_scenario() {
        let mut suite = Suite::builtin().expect("suite");
        assert!(suite.forced_sampling.is_none());
        assert!(suite.force_sampling("nonsense").is_err());
        assert!(suite.forced_sampling.is_none());
        suite.force_sampling("vendor").expect("vendor preset");
        assert_eq!(suite.forced_sampling.as_deref(), Some("vendor"));
        assert!(
            suite
                .select("all")
                .expect("all")
                .iter()
                .all(|def| def.sampling == "vendor")
        );
    }

    #[test]
    fn slices_have_the_requested_size_and_rotate() {
        let corpus = Corpus::builtin(Lang::En).expect("corpus");
        let first = corpus.slice(512, 4.0, 0);
        let second = corpus.slice(512, 4.0, 1);
        assert_eq!(first.chars().count(), 2048);
        assert_eq!(second.chars().count(), 2048);
        assert_ne!(first[..200], second[..200]);
        // Larger than the handbook: the ring wraps around.
        assert_eq!(corpus.slice(30_000, 4.0, 3).chars().count(), 120_000);
    }
}
