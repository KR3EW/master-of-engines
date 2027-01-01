//! Runs scenarios against one endpoint, or against several endpoints in alternation.

use std::collections::BTreeMap;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::Error;
use crate::client::{
    Health, Outcome, RequestOptions, StreamTiming, Target, chat_body, stream_chat, wait_until_idle,
};
use crate::origin::{EngineCounters, LookupSetting, Origin};
use crate::stats::{Summary, median, summarise};
use crate::suite::{Corpus, Kind, Lang, ScenarioDef, Suite};
use crate::users::{SHORT_WINDOW_S, parallel_metrics};
use crate::visible;
use crate::written::Written;

/// Settings of a session that are not part of the suite definition.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Counted runs per scenario.
    pub runs: u32,
    /// Warm-up runs per scenario.
    pub warmup_runs: u32,
    /// Time limit per request.
    pub timeout: Duration,
    /// How long to wait for a busy endpoint before a run starts anyway.
    pub idle_wait: Duration,
    /// Characters per token used to size the prompts.
    pub chars_per_token: f64,
    /// Print one progress line per run to standard error.
    pub progress: bool,
}

/// One run of one scenario.
#[derive(Debug, Clone)]
pub struct RunRecord {
    /// True if the run counts (complete, key metric present).
    pub ok: bool,
    /// How the request ended (worst outcome for runs with several requests).
    pub outcome: String,
    /// Everything measured in this run, by metric name.
    pub metrics: BTreeMap<String, f64>,
    /// Remarks such as `no-usage` or `foreign-load-at-start`.
    pub flags: Vec<String>,
    /// What was generated, one entry per request (turn or user). Not part of the reports;
    /// they count its words. Written to a file only with `--keep-texts`.
    pub written: Vec<Written>,
}

impl RunRecord {
    /// True if the requests of this run ended well, but an answer does not count (the outcome
    /// says why). Such a run is kept apart and does not stop the session.
    #[must_use]
    pub fn not_scored(&self) -> bool {
        !self.ok && visible::REASONS.contains(&self.outcome.as_str())
    }
}

/// All runs of one scenario in one language for one endpoint.
#[derive(Debug, Clone)]
pub struct ScenarioResult {
    /// The scenario.
    pub def: ScenarioDef,
    /// Language of the task texts of this series.
    pub lang: Lang,
    /// Warm-up runs (not counted).
    pub warmup: Vec<RunRecord>,
    /// Counted runs that succeeded, in order.
    pub runs: Vec<RunRecord>,
    /// Runs that ended well but do not count, for example because the answer was too short
    /// (only `write` scenarios have them).
    pub failed: Vec<RunRecord>,
}

impl ScenarioResult {
    /// Summary per metric over the counted runs.
    #[must_use]
    pub fn summaries(&self, suite: &Suite) -> BTreeMap<String, Summary> {
        let mut values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for run in &self.runs {
            for (name, value) in &run.metrics {
                values.entry(name.clone()).or_default().push(*value);
            }
        }
        values
            .into_iter()
            .filter(|(_, runs)| runs.len() == self.runs.len())
            .map(|(name, runs)| {
                (
                    name,
                    summarise(&runs, suite.noisy_cv_pct, suite.outlier_pct),
                )
            })
            .collect()
    }

    /// For agent scenarios: the cold read of the long system text, taken from the first
    /// warm-up request. `(seconds to the first token, prompt tokens per second)`.
    #[must_use]
    pub fn cold_read(&self) -> Option<(f64, Option<f64>)> {
        if self.def.kind != Kind::Agent {
            return None;
        }
        let first = self.warmup.first().filter(|record| record.ok)?;
        let seconds = first.metrics.get("ttft_ms")? / 1000.0;
        Some((seconds, first.metrics.get("prefill_tok_s").copied()))
    }

    /// Sum of a token count over the counted runs; `None` unless every run has it.
    #[must_use]
    pub fn token_sum(&self, metric: &str) -> Option<u64> {
        if self.runs.is_empty() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        self.runs
            .iter()
            .map(|run| run.metrics.get(metric).map(|value| value.round() as u64))
            .sum()
    }

    /// Where the tokens came from, if the engine's counters covered every counted run.
    #[must_use]
    pub fn origin(&self) -> Option<Origin> {
        Some(Origin {
            generated: self.token_sum("completion_tokens")?,
            mtp: self.token_sum("origin_mtp_tokens")?,
            lookup: self.token_sum("origin_lookup_tokens")?,
            normal: self.token_sum("origin_normal_tokens")?,
        })
    }

    /// Why this scenario must not count as writing: a task that copies by design, or one
    /// whose tokens mostly came from lookup.
    #[must_use]
    pub fn copying(&self) -> Option<&'static str> {
        if self.def.copies {
            Some("copying-task")
        } else if self.origin().is_some_and(|origin| origin.mostly_lookup()) {
            Some("mostly-lookup")
        } else {
            None
        }
    }

    /// True if at least one counted run carries this flag.
    #[must_use]
    pub fn flagged(&self, name: &str) -> bool {
        self.runs
            .iter()
            .any(|run| run.flags.iter().any(|flag| flag == name))
    }

    /// True if at least one counted run timed a single token that never appeared as text.
    #[must_use]
    pub fn token_not_visible(&self) -> bool {
        self.flagged("token-not-visible")
    }

    /// `ok`, `incomplete` (fewer counted runs than asked for) or `failed` (none).
    #[must_use]
    pub fn status(&self, wanted_runs: u32) -> &'static str {
        if self.runs.is_empty() {
            "failed"
        } else if self.runs.len() < wanted_runs as usize {
            "incomplete"
        } else {
            "ok"
        }
    }
}

/// Unit of a metric, derived from its name.
#[must_use]
pub fn unit_of(metric: &str) -> &'static str {
    if metric.ends_with("_tok_s") {
        "tok/s"
    } else if metric.ends_with("_ms") {
        "ms"
    } else if metric.ends_with("_pct") {
        "%"
    } else if metric.ends_with("_tokens") {
        "tokens"
    } else if metric.ends_with("_s") {
        "s"
    } else {
        ""
    }
}

/// True if a larger value of the metric is the better one.
#[must_use]
pub fn higher_is_better(metric: &str) -> bool {
    metric.ends_with("_tok_s") || metric.ends_with("_pct")
}

/// One endpoint with everything a session needs to remember about it.
#[derive(Debug)]
pub struct Session<'a> {
    /// Name shown in tables and reports (never the address).
    pub label: String,
    /// The endpoint.
    pub target: Target,
    suite: &'a Suite,
    corpus: &'a Corpus,
    config: &'a RunConfig,
    session_id: String,
    counter: u32,
    /// Runs that failed, over the whole session.
    pub aborted_runs: u32,
    /// True if the health route ever reported foreign work right before a run.
    pub foreign_load_seen: bool,
    /// Last state of the health route.
    pub last_health: Health,
    /// Whether the engine uses context lookup, as far as the endpoint says.
    pub lookup: LookupSetting,
    /// Set for a series without lookup: a run with a token from lookup then fails.
    no_lookup: bool,
    /// False once the endpoint turned out to have no engine counters.
    has_counters: bool,
    /// Prompt tokens of a message of one token, once it was asked for.
    one_token_prompt: Option<u64>,
    /// Calibrations of the languages this session has left, to restore them on return.
    saved: Vec<(Lang, Calibration)>,
    /// Characters per token used to size prompts (nominal, or measured by `calibrate`).
    pub chars_per_token: f64,
    /// Prompt tokens the endpoint adds around the texts (chat template, role markers), if
    /// calibrated. The texts that surround the handbook part (system text, nonce, task) are
    /// counted separately for every prompt, because their length differs from task to task.
    pub overhead_tokens: f64,
    /// True after a successful calibration.
    pub calibrated: bool,
}

/// The prompt sizing of one language (characters differ per language).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibration {
    /// Characters per token.
    pub chars_per_token: f64,
    /// Tokens of chat template.
    pub overhead_tokens: f64,
    /// True if measured, false if nominal.
    pub calibrated: bool,
}

impl<'a> Session<'a> {
    /// Creates a session. `session_id` goes into the request identifiers only.
    #[must_use]
    pub fn new(
        label: &str,
        target: Target,
        suite: &'a Suite,
        corpus: &'a Corpus,
        config: &'a RunConfig,
        session_id: &str,
    ) -> Self {
        Self {
            label: label.to_owned(),
            target,
            suite,
            corpus,
            config,
            session_id: session_id.to_owned(),
            counter: 0,
            aborted_runs: 0,
            foreign_load_seen: false,
            last_health: Health::Unknown,
            lookup: LookupSetting::NotReported,
            no_lookup: false,
            has_counters: true,
            one_token_prompt: None,
            saved: Vec::new(),
            chars_per_token: config.chars_per_token,
            overhead_tokens: 0.0,
            calibrated: false,
        }
    }

    /// Asks the endpoint whether its engine uses context lookup, and remembers the answer.
    pub fn read_lookup_setting(&mut self) -> LookupSetting {
        self.lookup = LookupSetting::read(&self.target);
        self.lookup
    }

    /// Makes this a series without context lookup. The tool cannot switch lookup off itself:
    /// it refuses an endpoint that says lookup is on, and fails every run in which the
    /// engine's counters show a token from lookup.
    ///
    /// # Errors
    /// Fails if the endpoint reports that lookup is on.
    pub fn require_no_lookup(&mut self) -> Result<(), Error> {
        self.no_lookup = true;
        if self.read_lookup_setting() == LookupSetting::On {
            return Err(Error::Stopped(format!(
                "{}: this is meant to be a series without lookup, but the endpoint reports that \
                 context lookup is on; start the engine without it",
                self.label
            )));
        }
        Ok(())
    }

    /// True if this session was declared a series without lookup.
    #[must_use]
    pub fn without_lookup(&self) -> bool {
        self.no_lookup
    }

    /// The engine's totals, if the endpoint offers them. Asked outside the timed window.
    fn counters(&mut self) -> Option<EngineCounters> {
        if !self.has_counters {
            return None;
        }
        let counters = EngineCounters::read(&self.target);
        self.has_counters = counters.is_some();
        counters
    }

    /// Adds the origin of the tokens of a run: the change of the engine's totals around it.
    fn add_origin(&mut self, before: Option<EngineCounters>, record: &mut RunRecord) {
        let (Some(before), Some(tokens)) = (before, record.metrics.get("completion_tokens")) else {
            return;
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let generated = tokens.round() as u64;
        let Some(after) = self.counters() else {
            return;
        };
        let Some(origin) = before.split(&after, generated) else {
            record.flags.push("counters-mismatch".to_owned());
            return;
        };
        for (name, value) in [
            ("origin_mtp_tokens", origin.mtp),
            ("origin_lookup_tokens", origin.lookup),
            ("origin_normal_tokens", origin.normal),
        ] {
            #[allow(clippy::cast_precision_loss)]
            record.metrics.insert(name.to_owned(), value as f64);
        }
        if self.no_lookup && origin.lookup > 0 {
            record.ok = false;
            "lookup-in-use".clone_into(&mut record.outcome);
            eprintln!(
                "{}: {} tokens came from context lookup in a series without lookup",
                self.label, origin.lookup
            );
        }
    }

    /// The language of the task texts in use.
    #[must_use]
    pub fn language(&self) -> Lang {
        self.corpus.lang
    }

    /// The prompt sizing of the language in use.
    #[must_use]
    pub fn calibration(&self) -> Calibration {
        Calibration {
            chars_per_token: self.chars_per_token,
            overhead_tokens: self.overhead_tokens,
            calibrated: self.calibrated,
        }
    }

    /// The prompt sizing of every language this session has used, the current one included.
    #[must_use]
    pub fn calibrations(&self) -> Vec<(Lang, Calibration)> {
        let mut all = self.saved.clone();
        all.retain(|(lang, _)| *lang != self.corpus.lang);
        all.push((self.corpus.lang, self.calibration()));
        all.sort_by_key(|(lang, _)| *lang);
        all
    }

    /// Switches to the task texts of another language. The calibration of the language left
    /// is kept and comes back when the session returns to it; a new language starts with the
    /// nominal size. Counters, request identifiers and the health state carry on: it is one
    /// session.
    pub fn use_corpus(&mut self, corpus: &'a Corpus) {
        if corpus.lang == self.corpus.lang {
            return;
        }
        let current = (self.corpus.lang, self.calibration());
        self.saved.retain(|(lang, _)| *lang != current.0);
        self.saved.push(current);
        let restored = self
            .saved
            .iter()
            .find(|(lang, _)| *lang == corpus.lang)
            .map_or(
                Calibration {
                    chars_per_token: self.config.chars_per_token,
                    overhead_tokens: 0.0,
                    calibrated: false,
                },
                |(_, calibration)| *calibration,
            );
        self.chars_per_token = restored.chars_per_token;
        self.overhead_tokens = restored.overhead_tokens;
        self.calibrated = restored.calibrated;
        self.corpus = corpus;
    }

    /// A part of the handbook such that the whole prompt comes to about `tokens` tokens:
    /// the chat template (`overhead_tokens`) and the `surrounding_chars` characters of the
    /// other texts of the prompt are taken off first.
    fn sized_slice(&self, tokens: u64, rotation: usize, surrounding_chars: usize) -> String {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let net = (tokens as f64
            - self.overhead_tokens
            - surrounding_chars as f64 / self.chars_per_token)
            .max(1.0)
            .round() as u64;
        self.corpus.slice(net, self.chars_per_token, rotation)
    }

    /// Measures how many characters make one prompt token on this endpoint, and how many
    /// tokens the endpoint adds around the texts (chat template), with two one-token
    /// requests of different size. Afterwards prompts hit their nominal token count closely.
    /// Returns false (and changes nothing) if the endpoint reports no token counts.
    pub fn calibrate(&mut self) -> bool {
        let Some(def) = self
            .suite
            .scenarios
            .iter()
            .find(|def| def.kind == Kind::Prefill)
            .cloned()
        else {
            return false;
        };
        // Both requests start at the same place of the handbook, so the difference between
        // them is a known stretch of text. The stretch is long, because the number of
        // characters per token varies from passage to passage.
        let mut points = Vec::new();
        for nominal in [1024_u64, 8192] {
            let (options, nonce) = self.next_request("calibrate");
            let sized = ScenarioDef {
                prompt_tokens: nominal,
                ..def.clone()
            };
            let messages = self.handbook_prompt(&sized, &nonce, "prefill", 0);
            let timing = self.send(&messages, &sized, 1, &options);
            let Some(usage) = timing.usage.filter(|_| timing.is_complete()) else {
                std::process::exit(3);
            };
            #[allow(clippy::cast_precision_loss)]
            points.push((message_chars(&messages) as f64, usage.prompt_tokens as f64));
        }
        let (small, large) = (points[0], points[1]);
        if large.1 <= small.1 {
            return false;
        }
        let chars_per_token = (large.0 - small.0) / (large.1 - small.1);
        if !(0.5..=20.0).contains(&chars_per_token) {
            return false;
        }
        self.overhead_tokens = (small.1 - small.0 / chars_per_token).max(0.0);
        self.chars_per_token = chars_per_token;
        self.calibrated = true;
        true
    }

    fn next_request(&mut self, scenario: &str) -> (RequestOptions, String) {
        self.counter += 1;
        let id = format!(
            "moe-bench-{}-{}-{}",
            self.session_id, scenario, self.counter
        );
        let options = RequestOptions {
            request_id: id,
            timeout: self.config.timeout,
            abort_after_chunks: None,
        };
        // The nonce stands at the very start of the prompt, so no prefix cache can match.
        (
            options,
            format!("[run {}-{}] ", self.session_id, self.counter),
        )
    }

    fn sampling(&self, def: &ScenarioDef) -> Map<String, Value> {
        self.suite
            .sampling
            .get(&def.sampling)
            .cloned()
            .unwrap_or_default()
    }

    fn send(
        &self,
        messages: &[Value],
        def: &ScenarioDef,
        max_tokens: u64,
        options: &RequestOptions,
    ) -> StreamTiming {
        self.send_seeded(messages, def, max_tokens, options, self.suite.seed)
    }

    fn send_seeded(
        &self,
        messages: &[Value],
        def: &ScenarioDef,
        max_tokens: u64,
        options: &RequestOptions,
        seed: u64,
    ) -> StreamTiming {
        let body = chat_body(
            &self.target,
            messages,
            max_tokens,
            &self.sampling(def),
            seed,
        );
        let t = stream_chat(&self.target, &body, options);
        if !t.is_complete() && !matches!(def.kind, Kind::Abort) {
            eprintln!("failed request: {}", t.outcome.label());
            std::process::exit(3);
        }
        t
    }

    fn handbook_prompt(
        &self,
        def: &ScenarioDef,
        nonce: &str,
        task: &str,
        rotation: usize,
    ) -> Vec<Value> {
        let system = format!("{nonce}{}", self.corpus.task("system_short"));
        let task = self.corpus.task(task);
        // Everything but the handbook part, including the blank line between part and task.
        let surrounding = system.chars().count() + task.chars().count() + 2;
        let part = self.sized_slice(def.prompt_tokens, rotation, surrounding);
        vec![
            // The nonce is the very first text of the conversation: no prefix cache can match.
            json!({"role": "system", "content": system}),
            json!({"role": "user", "content": format!("{part}\n\n{task}")}),
        ]
    }

    /// Runs the scenario once. `round` numbers the requests of one scenario, warm-up
    /// included; agent scenarios read their system text cold only in round 0.
    pub fn run_once(&mut self, def: &ScenarioDef, round: u32) -> RunRecord {
        let mut flags = Vec::new();
        self.last_health = wait_until_idle(&self.target, self.config.idle_wait);
        if matches!(self.last_health, Health::Busy(_)) {
            self.foreign_load_seen = true;
            flags.push("foreign-load-at-start".to_owned());
        }
        let before = self.counters();
        let mut answers = Vec::new();
        let mut record = match def.kind {
            Kind::Decode => self.single(def, "decode", def.max_tokens),
            Kind::Prefill => self.single(def, "prefill", def.max_tokens),
            Kind::Ttft => self.single(def, "ttft", def.max_tokens),
            Kind::Agent => self.agent(def, round),
            Kind::Followup => self.followup(def),
            Kind::Parallel => self.parallel(def),
            Kind::Abort => self.abort(def),
            Kind::Write => {
                answers = self.write(def, round);
                record_of_answers(&answers)
            }
        };
        self.add_origin(before, &mut record);
        if def.kind == Kind::Write && record.ok {
            // May ask the endpoint for token counts, so only after its totals were read.
            self.score_answers(def, &answers, &mut record);
        }
        if def.kind == Kind::Ttft {
            // Its few tokens are not there to measure a generation rate.
            record.flags.retain(|flag| flag != "short-window");
        }
        record.flags.splice(0..0, flags);
        record.ok = record.ok && record.metrics.contains_key(def.kind.key_metric());
        if !record.ok && !record.not_scored() {
            self.aborted_runs += 1;
        }
        if self.config.progress {
            let key = def.kind.key_metric();
            let value = record
                .metrics
                .get(key)
                .map_or("-".to_owned(), |value| format!("{value:.2}"));
            eprintln!(
                "  {:<8} {:<16} {} {} {} {}",
                self.label,
                def.id,
                record.outcome,
                value,
                unit_of(key),
                record.flags.join(",")
            );
        }
        record
    }

    fn single(&mut self, def: &ScenarioDef, task: &str, max_tokens: u64) -> RunRecord {
        let (options, nonce) = self.next_request(&def.id);
        let messages = self.handbook_prompt(def, &nonce, task, self.counter as usize);
        let timing = self.send(&messages, def, max_tokens, &options);
        let mut record = record_of(&timing, max_tokens);
        // The prompt is sized by characters. If the endpoint counts far more or fewer tokens
        // than the scenario names, say so (and see `calibrate`).
        #[allow(clippy::cast_precision_loss)]
        if let Some(usage) = timing.usage
            && def.prompt_tokens > 0
            && (usage.prompt_tokens as f64 / def.prompt_tokens as f64 - 1.0).abs() > 0.10
        {
            record.flags.push("prompt-size-off".to_owned());
        }
        record
    }

    fn agent(&mut self, def: &ScenarioDef, round: u32) -> RunRecord {
        let (options, _) = self.next_request(&def.id);
        // One nonce per scenario and session: the warm-up reads the handbook cold, the
        // counted runs find it in the endpoint's prefix cache, as in everyday agent use.
        let system = format!(
            "[session {}-{}] {}",
            self.session_id,
            def.id,
            self.corpus.system_text()
        );
        let task = self.corpus.task(def.task.as_deref().unwrap_or("prose"));
        let messages = vec![
            json!({"role": "system", "content": system}),
            json!({"role": "user", "content": format!("{task} (request {round})")}),
        ];
        let timing = self.send(&messages, def, def.max_tokens, &options);
        let mut record = record_of(&timing, def.max_tokens);
        // Only the first request of the scenario reads the handbook cold. If the endpoint does
        // not say how much a later one reused, that request has no cold rate.
        if round > 0 && !record.metrics.contains_key("cold_prompt_tokens") {
            record.metrics.remove("prefill_tok_s");
        }
        record
    }

    /// Sends the three tasks of a `write` scenario one after the other; a warm-up sends only the
    /// first. Every counted run has a seed of its own, the same for every engine: with one seed
    /// for all, each run could repeat the text of the one before, and an engine that drafts
    /// from earlier text would copy it.
    fn write(&mut self, def: &ScenarioDef, round: u32) -> Vec<StreamTiming> {
        let warmup = round < self.config.warmup_runs;
        let number = if warmup {
            0
        } else {
            round - self.config.warmup_runs + 1
        };
        let system = if def.behind_system_text {
            format!(
                "[session {}-{}] {}",
                self.session_id,
                def.id,
                self.corpus.system_text()
            )
        } else {
            self.corpus.task("system_short").to_owned()
        };
        let texts = self.corpus.texts(def.task.as_deref().unwrap_or_default());
        let wanted = if warmup { 1 } else { texts.len() };
        let mut answers = Vec::new();
        for task in texts.into_iter().take(wanted) {
            let (options, _) = self.next_request(&def.id);
            let messages = [
                json!({"role": "system", "content": system}),
                json!({"role": "user", "content": format!("{task} (request {number})")}),
            ];
            let seed = self.suite.seed + u64::from(number);
            answers.push(self.send_seeded(&messages, def, def.max_tokens, &options, seed));
        }
        answers
    }

    /// Takes the visible answers apart from the reasoning and adds the metrics of the run.
    #[allow(clippy::cast_precision_loss)]
    fn score_answers(
        &mut self,
        def: &ScenarioDef,
        answers: &[StreamTiming],
        record: &mut RunRecord,
    ) {
        let mut flags: Vec<String> = Vec::new();
        let (mut answer, mut reasoning) = ((0, 0, 0.0), (0, 0, Some(0.0)));
        let mut code = 0.0;
        for (index, timing) in answers.iter().enumerate() {
            let scored = visible::score(
                timing,
                def.max_tokens,
                def.min_answer_tokens,
                &mut |text: &str| self.count_tokens(text),
            );
            let name = |metric: &str| format!("text_{}_{metric}", index + 1);
            if let Some(at) = scored.answer_from_s {
                record.metrics.insert(name("ttft_answer_ms"), at * 1000.0);
            }
            if let (Some(tokens), Some(thought)) = (scored.answer_tokens, scored.reasoning_tokens) {
                record.metrics.insert(name("answer_tokens"), tokens as f64);
                record
                    .metrics
                    .insert(name("reasoning_tokens"), thought as f64);
                answer.0 += tokens;
                answer.1 += tokens.saturating_sub(1);
                reasoning.0 += thought;
                reasoning.1 += thought.saturating_sub(1);
                if scored.reason.is_none() {
                    let rate = tokens.saturating_sub(1) as f64 / scored.answer_s;
                    record.metrics.insert(name("answer_tok_s"), rate);
                }
            }
            answer.2 += scored.answer_s;
            reasoning.2 = reasoning
                .2
                .zip(scored.reasoning_s)
                .map(|(sum, more)| sum + more);
            code += scored.code_pct / answers.len() as f64;
            flags.extend(scored.flags.iter().map(|flag| (*flag).to_owned()));
            if let Some(reason) = scored.reason {
                flags.push(format!("text-{}-not-scored", index + 1));
                if record.ok {
                    record.ok = false;
                    reason.clone_into(&mut record.outcome);
                }
            }
        }
        record.metrics.insert("answer_code_pct".into(), code);
        if record.ok {
            for (name, value) in [
                ("answer_tokens", answer.0 as f64),
                ("answer_s", answer.2),
                ("answer_tok_s", answer.1 as f64 / answer.2),
                ("reasoning_tokens", reasoning.0 as f64),
            ] {
                record.metrics.insert(name.to_owned(), value);
            }
            if let Some(seconds) = reasoning.2.filter(|seconds| *seconds > 0.0) {
                let rate = reasoning.1 as f64 / seconds;
                record.metrics.insert("reasoning_tok_s".into(), rate);
            }
            if answer.2 < SHORT_WINDOW_S {
                flags.push("short-window".into());
            }
            if def.task.as_deref() == Some("write_code") && code < 50.0 {
                flags.push("little-code".into());
            }
        }
        for flag in flags {
            if !record.flags.contains(&flag) {
                record.flags.push(flag);
            }
        }
    }

    /// Asks the endpoint how many tokens a text has: the prompt tokens of a message with this
    /// text, without the ones that a message of a single letter has around it.
    fn count_tokens(&mut self, text: &str) -> Option<u64> {
        if self.one_token_prompt.is_none() {
            self.one_token_prompt = self.prompt_tokens_of("x");
        }
        let around = self.one_token_prompt?.checked_sub(1)?;
        self.prompt_tokens_of(text)?.checked_sub(around)
    }

    fn prompt_tokens_of(&mut self, text: &str) -> Option<u64> {
        let (options, _) = self.next_request("count");
        let messages = [json!({"role": "user", "content": text})];
        let greedy = self.suite.sampling.get("greedy").cloned();
        let body = chat_body(
            &self.target,
            &messages,
            1,
            &greedy.unwrap_or_default(),
            self.suite.seed,
        );
        let timing = stream_chat(&self.target, &body, &options);
        timing
            .usage
            .filter(|_| timing.is_complete())
            .map(|usage| usage.prompt_tokens)
    }

    fn followup(&mut self, def: &ScenarioDef) -> RunRecord {
        let turns = def.turns.unwrap_or(4).max(2);
        let questions = self.corpus.followups();
        let (_, nonce) = self.next_request(&def.id);
        let part = self.sized_slice(
            def.prompt_tokens,
            self.counter as usize,
            nonce.chars().count(),
        );
        let mut messages = vec![json!({"role": "system", "content": format!("{nonce}{part}")})];
        let mut record = RunRecord {
            ok: true,
            outcome: "complete".into(),
            metrics: BTreeMap::new(),
            flags: vec![],
            written: vec![],
        };
        let (mut ttfts, mut cold, mut effective, mut shares) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut generated = Some(0);
        for turn in 0..turns {
            let question = questions
                .get(turn % questions.len().max(1))
                .copied()
                .unwrap_or("Continue.");
            messages.push(json!({"role": "user", "content": question}));
            let (options, _) = self.next_request(&def.id);
            let timing = self.send(&messages, def, def.max_tokens, &options);
            if !timing.is_complete() {
                record.ok = false;
                record.outcome = timing.outcome.label();
                return record;
            }
            let Some(ttft) = timing.first_token_s() else {
                record.ok = false;
                record.outcome = "no-token".into();
                return record;
            };
            if turn == 0 {
                record.metrics.insert("first_ttft_ms".into(), ttft * 1000.0);
            } else {
                ttfts.push(ttft * 1000.0);
                effective.extend(timing.effective_prefill_tok_s());
                if timing.cold_prompt_tokens().is_some() {
                    cold.extend(timing.prefill_tok_s());
                }
                if let Some(usage) = timing.usage
                    && let Some(cached) = usage.cached_tokens
                    && usage.prompt_tokens > 0
                {
                    #[allow(clippy::cast_precision_loss)]
                    shares.push(cached as f64 / usage.prompt_tokens as f64 * 100.0);
                }
            }
            generated = generated
                .zip(timing.usage)
                .map(|(sum, usage)| sum + usage.completion_tokens);
            if timing.usage.is_none() && !record.flags.iter().any(|flag| flag == "no-usage") {
                record.flags.push("no-usage".into());
            }
            record.written.push(written(&timing));
            let answer = if timing.text.is_empty() {
                ".".to_owned()
            } else {
                timing.text
            };
            messages.push(json!({"role": "assistant", "content": answer}));
        }
        record
            .metrics
            .insert("followup_ttft_ms".into(), median(&ttfts));
        for (name, rates) in [
            ("followup_prefill_tok_s", &cold),
            ("followup_effective_prefill_tok_s", &effective),
        ] {
            if rates.len() == ttfts.len() {
                record.metrics.insert(name.into(), median(rates));
            }
        }
        if let Some(tokens) = generated {
            #[allow(clippy::cast_precision_loss)]
            record
                .metrics
                .insert("completion_tokens".into(), tokens as f64);
        }
        if shares.len() == ttfts.len() {
            record
                .metrics
                .insert("cached_share_pct".into(), median(&shares));
        } else {
            record.flags.push("no-cache-info".into());
        }
        record
    }

    fn parallel(&mut self, def: &ScenarioDef) -> RunRecord {
        let count = def.parallel.unwrap_or(4).max(1);
        let mut jobs = Vec::with_capacity(count);
        for index in 0..count {
            let (options, nonce) = self.next_request(&def.id);
            let messages =
                self.handbook_prompt(def, &nonce, "parallel", self.counter as usize + index);
            let body = chat_body(
                &self.target,
                &messages,
                def.max_tokens,
                &self.sampling(def),
                self.suite.seed,
            );
            jobs.push((options, body));
        }
        let barrier = Barrier::new(count);
        let epoch = Instant::now();
        let target = &self.target;
        let results: Vec<(f64, StreamTiming)> = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .iter()
                .map(|(options, body)| {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        let started = epoch.elapsed().as_secs_f64();
                        (started, stream_chat(target, body, options))
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().ok())
                .collect()
        });
        let mut record = RunRecord {
            ok: true,
            outcome: "complete".into(),
            metrics: BTreeMap::new(),
            flags: vec![],
            written: vec![],
        };
        if results.len() != count {
            record.ok = false;
            record.outcome = "thread-failed".into();
            return record;
        }
        if let Some((_, bad)) = results.iter().find(|(_, timing)| !timing.is_complete()) {
            record.ok = false;
            record.outcome = bad.outcome.label();
            return record;
        }
        (record.metrics, record.flags) = parallel_metrics(&results);
        record.written = results.iter().map(|(_, timing)| written(timing)).collect();
        record
    }

    fn abort(&mut self, def: &ScenarioDef) -> RunRecord {
        let (mut options, nonce) = self.next_request(&def.id);
        options.abort_after_chunks = Some(def.abort_after_chunks.unwrap_or(32));
        let messages = self.handbook_prompt(def, &nonce, "abort", self.counter as usize);
        let aborted = self.send(&messages, def, def.max_tokens, &options);
        let mut record = RunRecord {
            ok: true,
            outcome: "complete".into(),
            metrics: BTreeMap::new(),
            flags: vec![],
            written: vec![],
        };
        if aborted.outcome != Outcome::Aborted {
            record.ok = false;
            record.outcome = format!("abort-{}", aborted.outcome.label());
            return record;
        }
        record
            .metrics
            .insert("abort_after_s".into(), aborted.total_s);
        let (options, nonce) = self.next_request(&def.id);
        let messages = vec![
            json!({"role": "user", "content": format!("{nonce}{}", self.corpus.task("after_abort"))}),
        ];
        let next = self.send(&messages, def, 8, &options);
        match (next.is_complete(), next.first_token_s()) {
            (true, Some(ttft)) => {
                record
                    .metrics
                    .insert("recover_ttft_ms".into(), ttft * 1000.0);
            }
            _ => {
                record.ok = false;
                record.outcome = format!("after-abort-{}", next.outcome.label());
            }
        }
        record
    }
}

impl Session<'_> {
    /// The deterministic run: fixed prompt plus challenge, greedy sampling, fixed seed. The
    /// request is sent twice to see whether the endpoint repeats itself. It uses the task
    /// texts in use; a leaderboard file accepts it only in the ranked language (English),
    /// so switch to the English texts first with [`Session::use_corpus`].
    pub fn determinism(&mut self, challenge: &str) -> crate::report::Determinism {
        let def = self.suite.determinism.clone();
        let task = self
            .corpus
            .task("determinism")
            .replace("{challenge}", challenge);
        let system = self.corpus.task("system_short");
        let surrounding = system.chars().count() + task.chars().count() + 2;
        let part = self.sized_slice(def.prompt_tokens, 0, surrounding);
        let messages = vec![
            json!({"role": "system", "content": system}),
            json!({"role": "user", "content": format!("{part}\n\n{task}")}),
        ];
        let sampling = self
            .suite
            .sampling
            .get("greedy")
            .cloned()
            .unwrap_or_default();
        let body = chat_body(
            &self.target,
            &messages,
            def.max_tokens,
            &sampling,
            self.suite.seed,
        );
        // Ask for the token ids (`moe-server` sends them on request). An endpoint that
        // refuses the field is asked again without it; the hash is then over the text.
        let mut with_ids = body.clone();
        with_ids["return_token_ids"] = json!(true);
        let (options, _) = self.next_request("determinism");
        let mut first = stream_chat(&self.target, &with_ids, &options);
        let mut ids_refused = false;
        if matches!(
            first.outcome,
            crate::client::Outcome::HttpStatus(400 | 404 | 422 | 501)
        ) {
            ids_refused = true;
            let (options, _) = self.next_request("determinism");
            first = stream_chat(&self.target, &body, &options);
        }
        let (options, _) = self.next_request("determinism");
        let second = stream_chat(
            &self.target,
            if ids_refused { &body } else { &with_ids },
            &options,
        );
        let outcome = if first.is_complete() {
            second.outcome.label()
        } else {
            first.outcome.label()
        };
        let complete = first.is_complete();
        crate::report::Determinism {
            prompt_id: def.prompt_id,
            language: self.corpus.lang,
            seed: self.suite.seed,
            completion_tokens: first.usage.map(|usage| usage.completion_tokens),
            text_sha256: crate::report::text_sha256(&first.reasoning_text, &first.text),
            text_chars: first.reasoning_text.chars().count() + first.text.chars().count(),
            complete,
            repeatable: complete
                && second.is_complete()
                && first.text == second.text
                && first.reasoning_text == second.reasoning_text
                && first.token_ids == second.token_ids,
            token_ids: first.token_ids,
            outcome,
        }
    }
}

/// Characters of all text contents of a message list (what the chat template wraps).
fn message_chars(messages: &[Value]) -> usize {
    messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_str))
        .map(|text| text.chars().count())
        .sum()
}

/// Turns one stream into a run record with the common metrics.
#[must_use]
pub fn record_of(timing: &StreamTiming, max_tokens: u64) -> RunRecord {
    let mut metrics = BTreeMap::new();
    let mut flags = Vec::new();
    if let Some(ttft) = timing.first_token_or_finish_s() {
        metrics.insert("ttft_ms".to_owned(), ttft * 1000.0);
    }
    if timing.single_token_not_visible() {
        flags.push("token-not-visible".to_owned());
    }
    if let Some(first) = timing.first_reasoning_s {
        metrics.insert("ttft_reasoning_ms".to_owned(), first * 1000.0);
    }
    if let Some(first) = timing.first_content_s {
        metrics.insert("ttft_content_ms".to_owned(), first * 1000.0);
    }
    metrics.insert("total_s".to_owned(), timing.total_s);
    match timing.usage {
        Some(usage) => {
            #[allow(clippy::cast_precision_loss)]
            {
                metrics.insert("prompt_tokens".to_owned(), usage.prompt_tokens as f64);
                metrics.insert(
                    "completion_tokens".to_owned(),
                    usage.completion_tokens as f64,
                );
                if let Some(cached) = usage.cached_tokens {
                    metrics.insert("cached_tokens".to_owned(), cached as f64);
                }
            }
            if usage.completion_tokens < max_tokens {
                flags.push("short-output".to_owned());
            }
        }
        None => flags.push("no-usage".to_owned()),
    }
    if let Some(rate) = timing.decode_tok_s() {
        metrics.insert("decode_tok_s".to_owned(), rate);
        if let (Some(first), Some(last)) = (timing.first_token_s(), timing.last_token_s)
            && last - first < SHORT_WINDOW_S
        {
            flags.push("short-window".to_owned());
        }
    }
    if let Some(phases) = timing.phases() {
        #[allow(clippy::cast_precision_loss)]
        for (name, value) in [
            ("reasoning_tokens", Some(phases.reasoning_tokens as f64)),
            ("answer_tokens", Some(phases.answer_tokens as f64)),
            ("reasoning_tok_s", phases.reasoning_tok_s),
            ("answer_tok_s", phases.answer_tok_s),
        ] {
            if let Some(value) = value {
                metrics.insert(name.to_owned(), value);
            }
        }
    }
    if let Some(tokens) = timing.cold_prompt_tokens() {
        #[allow(clippy::cast_precision_loss)]
        metrics.insert("cold_prompt_tokens".to_owned(), tokens as f64);
    } else if timing.usage.is_some() {
        flags.push("cache-not-reported".to_owned());
    }
    if let Some(rate) = timing.prefill_tok_s() {
        metrics.insert("prefill_tok_s".to_owned(), rate);
    }
    if let Some(rate) = timing.effective_prefill_tok_s() {
        metrics.insert("effective_prefill_tok_s".to_owned(), rate);
    }
    let (per_pass, accepted, pass_ms) = timing.draft_stats();
    for (name, value) in [
        ("draft_tokens_per_pass", per_pass),
        ("draft_acceptance_pct", accepted),
        ("draft_pass_ms", pass_ms),
    ] {
        if let Some(value) = value {
            metrics.insert(name.to_owned(), value);
        }
    }
    RunRecord {
        ok: timing.is_complete(),
        outcome: timing.outcome.label(),
        metrics,
        flags,
        written: vec![written(timing)],
    }
}

/// The record of several answers before they are scored: the texts, and the tokens if every
/// answer has a count.
fn record_of_answers(answers: &[StreamTiming]) -> RunRecord {
    let mut metrics = BTreeMap::new();
    let usages: Option<Vec<_>> = answers.iter().map(|timing| timing.usage).collect();
    if let Some(usages) = usages {
        #[allow(clippy::cast_precision_loss)]
        for (name, sum) in [
            (
                "completion_tokens",
                usages
                    .iter()
                    .map(|usage| usage.completion_tokens)
                    .sum::<u64>(),
            ),
            (
                "prompt_tokens",
                usages.iter().map(|usage| usage.prompt_tokens).sum(),
            ),
        ] {
            metrics.insert(name.to_owned(), sum as f64);
        }
    }
    RunRecord {
        ok: !answers.is_empty(),
        outcome: "complete".into(),
        metrics,
        flags: vec![],
        written: answers.iter().map(written).collect(),
    }
}

fn written(timing: &StreamTiming) -> Written {
    Written {
        reasoning: timing.reasoning_text.clone(),
        answer: timing.text.clone(),
    }
}

/// Runs every scenario in every language, English first: all scenarios in one language, then
/// all in the next, each language with its own prompt calibration (when `calibrate` is set).
/// `corpora` lists the languages in the order given; the ranked one is moved to the front.
pub fn run_languages<'a>(
    sessions: &mut [Session<'a>],
    corpora: &'a [Corpus],
    scenarios: &[ScenarioDef],
    config: &RunConfig,
    calibrate: &mut dyn FnMut(&mut [Session<'a>]),
) -> Vec<Vec<ScenarioResult>> {
    let order = Lang::ranked_first(&corpora.iter().map(|c| c.lang).collect::<Vec<_>>());
    let mut all: Vec<Vec<ScenarioResult>> = sessions.iter().map(|_| Vec::new()).collect();
    for lang in order {
        let Some(corpus) = corpora.iter().find(|c| c.lang == lang) else {
            continue;
        };
        for session in sessions.iter_mut() {
            session.use_corpus(corpus);
        }
        calibrate(sessions);
        let results = run_interleaved(sessions, scenarios, config);
        for (list, mut more) in all.iter_mut().zip(results) {
            list.append(&mut more);
        }
    }
    all
}

/// Runs every scenario on every session, alternating between the sessions run by run
/// (A B A B ...), so that drift and disturbances hit all of them alike. With one session
/// this is the ordinary sequence: warm-up, then the counted runs.
///
/// Any failure is terminal, including warm-up. A run that ended well but does not count (see
/// [`RunRecord::not_scored`]) is no failure: it is kept in `failed`, and the session goes on.
pub fn run_interleaved(
    sessions: &mut [Session<'_>],
    scenarios: &[ScenarioDef],
    config: &RunConfig,
) -> Vec<Vec<ScenarioResult>> {
    let mut all: Vec<Vec<ScenarioResult>> = sessions.iter().map(|_| Vec::new()).collect();
    for def in scenarios {
        let mut results: Vec<ScenarioResult> = sessions
            .iter()
            .map(|session| ScenarioResult {
                def: def.clone(),
                lang: session.language(),
                warmup: vec![],
                runs: vec![],
                failed: vec![],
            })
            .collect();
        for round in 0..config.warmup_runs {
            for (session, result) in sessions.iter_mut().zip(&mut results) {
                let warm = session.run_once(def, round);
                if !warm.ok && !warm.not_scored() {
                    eprintln!("failed warmup");
                    std::process::exit(3);
                }
                result.warmup.push(warm);
            }
        }
        for round in 0..config.runs {
            for (session, result) in sessions.iter_mut().zip(&mut results) {
                let measured = session.run_once(def, config.warmup_runs + round);
                if measured.ok {
                    result.runs.push(measured);
                } else if measured.not_scored() {
                    result.failed.push(measured);
                } else {
                    std::process::exit(3);
                }
            }
        }
        for (list, result) in all.iter_mut().zip(results) {
            list.push(result);
        }
    }
    all
}
