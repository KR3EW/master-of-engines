//! Command line of the benchmark tool.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use serde_json::{Map, Value, json};

use moe_bench::Error;
use moe_bench::client::{Health, RequestOptions, Target, chat_body, health, stream_chat};
use moe_bench::machine::{CaptureOptions, MachineInfo, capture};
use moe_bench::mean::writing_mean;
use moe_bench::privacy::{OwnNames, ensure_clean};
use moe_bench::report::{
    Determinism, Manifest, SessionOutput, Submission, created_utc_now, detail_report,
    leaderboard_result, omitted_additional_series, result_file_name, sha256_hex, texts_document,
};
use moe_bench::runner::{
    RunConfig, ScenarioResult, Session, higher_is_better, run_languages, unit_of,
};
use moe_bench::suite::{Corpus, Kind, Lang, Suite};
use moe_bench::toy::{ToyConfig, ToyOrigin, ToyServer};

const ABOUT: &str = "Measures any OpenAI-compatible endpoint: generation rate, prompt reading rate, time to \
first token, follow-up turns, parallel conversations, with the same tasks in English and, on request, \
German. Writes a detail report and, when everything the leaderboard asks for is present, a result file of \
format 0.4 (ranked on the English series only).";

const AFTER: &str = "\
WHAT IS MEASURED (per request, monotonic clock, one time stamp per stream chunk)
  ttft_ms            request sent -> first generated token (reasoning or content)
  ttft_reasoning_ms  ... -> first reasoning token;  ttft_content_ms: ... -> first content token
  decode_tok_s       (completion tokens - 1) / (first token -> last token); reasoning counts
  reasoning_tok_s, answer_tok_s   the same for each of the two phases on its own. In the
                     write-* scenarios answer_tok_s is the value that counts: only the visible
                     answer, from its first to its last token, over three tasks
  origin_*_tokens    tokens accepted from the draft head (mtp), copied from the context
                     (lookup), and generated without a draft (normal); from the engine's
                     counters. An endpoint without them is `not-reported`, never zero
  prefill_tok_s      prompt tokens really read / time to first token (cold)
  effective_prefill_tok_s   all prompt tokens, reused ones included / time to first token
  followup_*         turns 2..n of one conversation, where a prefix cache can help
  N simultaneous conversations:
  total_tok_s        all tokens / (first request sent -> last token), reading included
  write_total_tok_s  all tokens but the first / (first token of any -> last token of any)
  stream_tok_s, stream_min_tok_s   median user and slowest user;  ttft_p95_ms
  all_writing_s      how long all users wrote at the same time
  Token counts come from the endpoint's `usage`. Without it the rates are missing and the
  run is flagged `no-usage`; nothing is estimated. A one-token answer whose token never
  appears as text (a reasoning marker) is timed at its finish reason, flag `token-not-visible`.

LANGUAGES (--languages en,de)
  Every scenario runs once per language: all of English first, then all of German, each with
  its own prompt calibration. Rankings and comparisons with other engines use the English
  series only; German is an additional, named series in the detail report and the result file.
  Engines that draft tokens are faster on text that is easy to predict, so the tasks are the
  same for every engine. The deterministic run always uses the English prompt.

WITHOUT LOOKUP (--without-lookup)
  A series of its own for an engine that was started without context lookup. The tool cannot
  switch it off: it refuses an endpoint that says lookup is on, and a run with a token from
  lookup fails. The label gets the suffix `-no-lookup`.

RULES
  Per scenario: wait until /health reports no foreign request (if the endpoint offers it),
  one warm-up, five counted runs, median with all raw values, fixed seed, sampling fixed per
  scenario (greedy or the vendor preset). A spread above 5 % marks a metric `noisy`; single
  runs far from the median are marked `outlier-runs`; a rate taken over less than a second is
  marked `short-window`. Tasks that copy stay out of the mean of the writing tasks.
  The first failed run stops the session.

VISIBLE ANSWERS (write-prose, write-code, and both behind the 18k-token system text)
  The other tasks stop while most models still reason. These leave room for the answer, and a
  run counts only if all three answers are complete and have at least 400 tokens. Otherwise it
  is kept with the reason and the session goes on: answer-cut-off, answer-too-short, no-answer,
  reasoning-near-limit (the engine may have ended it), reasoning-in-answer, answer-in-pieces,
  answer-not-countable, no-usage. If the endpoint does not say how many tokens were reasoning,
  the tool sends it the visible text once more, outside the timed window, and reads the prompt
  tokens: `answer-recounted`.

SCENARIO SETS (--scenarios takes sets and ids, comma-separated; see `moe-bench list`)
  quick        short check of all kinds
  leaderboard  everything the result format 0.4 knows
  everyday     agent-style: tasks behind an 18k-token system text, copying, follow-ups, abort
  acceptance   the three tasks prose, code, extract (for comparing two engines)
  parallel     2, 4, 8 and 16 simultaneous conversations
  writing      visible prose and code, after a short prompt and behind the system text
  all          everything

FILES (written to --out-dir; only file names are printed, never directories)
  moe-bench-report-<label>.json   everything that was measured
                                  Of the generated text it has the number of words and of
                                  common English and German ones, for reasoning and answer
                                  apart (`written_language`). The language of a series is
                                  that of its tasks, not of what was written
  moe-bench-texts-<label>.json    the generated texts, only with --keep-texts
  <YYYYMMDD>-<result_id>.json     leaderboard result (format 0.4); only with --manifest,
                                  --github-user, --challenge and the leaderboard set in
                                  English (German series are added if complete). The
                                  manifest must list every approximation switch. Accuracy
                                  that is not in the manifest is written as not-measured
                                  (own table, never confirmed). The deterministic run is
                                  hashed over token ids if the endpoint sends them on
                                  `return_token_ids`, else over the text. Throttling is
                                  written as unknown: this tool does not measure it.

PRIVACY
  Never written, printed or sent: addresses of the endpoint, host name, user name, paths,
  network data, serial numbers, environment variables. `moe-bench machine` shows what is
  captured and from which source. Before anything is written, every string is checked against
  private address ranges, home and system paths, local host names, MAC and mail addresses,
  URLs and the host and user name of this machine; on a match the tool stops and names the
  field. For that one comparison the tool reads the host name and the user name of this
  machine. They stay in memory, are never stored, printed or sent, and are gone when the
  tool exits. The only network connection is the one to the --url you give.

EXAMPLES
  moe-bench run --url http://<server-ip>:8080 --model <name> --label my-engine --scenarios quick --remote
      (--remote: the engine runs on another machine, so this one is neither described nor checked for load)
  moe-bench compare --a-url http://<a> --a-model <m> --a-label moe --b-url http://<b> --b-model <m> \\
      --b-label other --scenarios acceptance --languages en,de
  moe-bench run --toy --scenarios quick          (built-in toy server, no engine needed)
  python3 leaderboard/tools/validate.py <YYYYMMDD>-<result_id>.json";

#[derive(Parser)]
#[command(name = "moe-bench", version, about = ABOUT, after_long_help = AFTER)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Measure one endpoint.
    Run(RunArgs),
    /// Measure two endpoints in alternation (A B A B) and print a comparison table.
    Compare(CompareArgs),
    /// Show what would be recorded about this machine, with the source of every value.
    Machine(MachineArgs),
    /// List scenarios and sets.
    List,
    /// Print a manifest template (engine, model, settings, accuracy) to fill in.
    ManifestTemplate,
    /// Print name, size and SHA-256 of files, in the form the manifest needs (no directories).
    Hash {
        /// Files to hash (model files, the engine binary).
        files: Vec<PathBuf>,
    },
    /// Measure the time until an endpoint that is starting up answers a one-token request.
    Ready(ReadyArgs),
    /// Run the built-in toy server (known timeline, generates filler) for trying the tool.
    ToyServer(ToyArgs),
}

#[derive(Args, Clone)]
struct EndpointArgs {
    /// Base address of the endpoint, with or without /v1.
    #[arg(long)]
    url: Option<String>,
    /// Model name sent in the request.
    #[arg(long, default_value = "default")]
    model: String,
    /// Name of the engine in tables and reports (lower case, digits, . _ -).
    #[arg(long, default_value = "endpoint")]
    label: String,
    /// JSON object merged into every request body, for example reasoning switches.
    #[arg(long)]
    extra_body: Option<String>,
    /// Manifest with engine, model, settings and accuracy (needed for a leaderboard file).
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// The engine runs without context lookup: measure a series of its own, and stop if the
    /// endpoint says or shows otherwise.
    #[arg(long)]
    without_lookup: bool,
}

#[derive(Args, Clone)]
struct CommonArgs {
    /// Sets and scenario ids, comma-separated.
    #[arg(long, default_value = "quick")]
    scenarios: String,
    /// Languages of the task texts, comma-separated, for example `en,de`. English always runs
    /// first and is the only ranked series; other languages are additional series.
    #[arg(
        long = "languages",
        visible_alias = "lang",
        value_enum,
        value_delimiter = ',',
        default_value = "en"
    )]
    languages: Vec<Lang>,
    /// Counted runs per scenario (the leaderboard needs at least 5).
    #[arg(long)]
    runs: Option<u32>,
    /// Warm-up runs per scenario.
    #[arg(long)]
    warmup: Option<u32>,
    /// Time limit per request in seconds.
    #[arg(long, default_value_t = 900)]
    timeout_s: u64,
    /// How long to wait for a busy endpoint before a run, in seconds.
    #[arg(long, default_value_t = 120)]
    idle_wait_s: u64,
    /// Characters per token used to size prompts; the real token count comes from the endpoint.
    #[arg(long)]
    chars_per_token: Option<f64>,
    /// Replace the vendor sampling preset, as a JSON object of request fields, for example
    /// {"temperature":1.0,"top_p":1.0,"min_p":0.005}. Recorded in the detail report.
    #[arg(long)]
    vendor_sampling: Option<String>,
    /// Run every scenario with this sampling preset of the suite (for example `vendor` or
    /// `greedy`) instead of the preset the scenario names. Shown per scenario in the detail
    /// report; a session with this switch gets no leaderboard file.
    #[arg(long)]
    sampling_preset: Option<String>,
    /// Measure characters per token with two one-token requests first, so that prompts hit
    /// their nominal token count (recommended for leaderboard runs).
    #[arg(long)]
    calibrate: bool,
    /// File with a bearer key for the endpoint (the key is never stored or printed).
    #[arg(long)]
    api_key_file: Option<PathBuf>,
    /// Directory for the output files.
    #[arg(long, default_value = ".")]
    out_dir: PathBuf,
    /// The engine runs on another machine: do not describe this one.
    #[arg(long)]
    remote: bool,
    /// Machine description written by `moe-bench machine --out` on the engine's machine.
    #[arg(long)]
    machine_file: Option<PathBuf>,
    /// Leave out the product or board model name.
    #[arg(long)]
    no_board: bool,
    /// Seconds the base load of this machine is observed before the session.
    #[arg(long, default_value_t = 10)]
    idle_seconds: u64,
    /// Continue although this machine is not quiet (the result can then never be confirmed).
    #[arg(long)]
    force: bool,
    /// GitHub account of the submitter (the only personal identifier in a result file).
    #[arg(long)]
    github_user: Option<String>,
    /// Current commit of the main branch (40 hex digits); get it with `git ls-remote`.
    #[arg(long)]
    challenge: Option<String>,
    /// Commit this tool was built from, if the build could not record it.
    #[arg(long)]
    tool_commit: Option<String>,
    /// Number of this attempt within the session.
    #[arg(long, default_value_t = 1)]
    attempt: u32,
    /// Skip the deterministic run.
    #[arg(long)]
    no_determinism: bool,
    /// Send nothing and write nothing: show the plan and what would be recorded.
    #[arg(long)]
    dry_run: bool,
    /// Also write what the engine generated in the counted runs to a file of its own. It stays
    /// with you: no other file has the text, and the leaderboard does not take it. Only for the
    /// tasks of this suite, so not with `messages` in the extra request fields.
    #[arg(long)]
    keep_texts: bool,
    /// No progress lines.
    #[arg(long)]
    quiet: bool,
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    endpoint: EndpointArgs,
    /// Measure the built-in toy server instead of --url (numbers are not measurements of anything).
    #[arg(long)]
    toy: bool,
    /// Generation rate of the toy server.
    #[arg(long, default_value_t = 400.0)]
    toy_tok_per_s: f64,
    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args)]
struct CompareArgs {
    /// Address of endpoint A.
    #[arg(long)]
    a_url: String,
    /// Model name for A.
    #[arg(long, default_value = "default")]
    a_model: String,
    /// Label of A.
    #[arg(long, default_value = "a")]
    a_label: String,
    /// Extra request fields for A (JSON object).
    #[arg(long)]
    a_extra_body: Option<String>,
    /// A runs without context lookup (see `run --without-lookup`).
    #[arg(long)]
    a_without_lookup: bool,
    /// B runs without context lookup.
    #[arg(long)]
    b_without_lookup: bool,
    /// Manifest for A.
    #[arg(long)]
    a_manifest: Option<PathBuf>,
    /// Address of endpoint B.
    #[arg(long)]
    b_url: String,
    /// Model name for B.
    #[arg(long, default_value = "default")]
    b_model: String,
    /// Label of B.
    #[arg(long, default_value = "b")]
    b_label: String,
    /// Extra request fields for B (JSON object).
    #[arg(long)]
    b_extra_body: Option<String>,
    /// Manifest for B.
    #[arg(long)]
    b_manifest: Option<PathBuf>,
    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args)]
struct MachineArgs {
    /// Write the description to this file (for --machine-file on another machine).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Leave out the product or board model name.
    #[arg(long)]
    no_board: bool,
    /// Seconds the base load is observed.
    #[arg(long, default_value_t = 10)]
    idle_seconds: u64,
}

#[derive(Args)]
struct ReadyArgs {
    /// Base address of the endpoint.
    #[arg(long)]
    url: String,
    /// Model name.
    #[arg(long, default_value = "default")]
    model: String,
    /// Give up after this many seconds.
    #[arg(long, default_value_t = 600)]
    timeout_s: u64,
}

#[derive(Args)]
struct ToyArgs {
    /// Port on the loopback interface.
    #[arg(long, default_value_t = 8089)]
    port: u16,
    /// Generation rate.
    #[arg(long, default_value_t = 50.0)]
    tok_per_s: f64,
    /// Fixed delay before the first token, in milliseconds.
    #[arg(long, default_value_t = 100)]
    first_token_ms: u64,
    /// Prompt reading rate (delay per uncached prompt token).
    #[arg(long)]
    prefill_tok_per_s: Option<f64>,
    /// Emit this many reasoning tokens before the content.
    #[arg(long, default_value_t = 0)]
    reasoning_tokens: u64,
    /// Do not send `usage`.
    #[arg(long)]
    no_usage: bool,
    /// Stream token ids.
    #[arg(long)]
    token_ids: bool,
}

fn io_error(what: &'static str) -> impl Fn(std::io::Error) -> Error {
    move |error| Error::Io {
        what,
        kind: error.kind(),
    }
}

fn read_text(path: &Path, what: &'static str) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(io_error(what))
}

/// The extra request fields of an endpoint. With `keep_texts` they must not replace the task.
fn extra_fields(text: Option<&str>, keep_texts: bool) -> Result<Map<String, Value>, Error> {
    let fields = parse_extra(text)?;
    if keep_texts && fields.contains_key("messages") {
        return Err(Error::Input {
            what: "extra body",
            problem: "--keep-texts is for the tasks of the suite only, not for other messages"
                .into(),
        });
    }
    Ok(fields)
}

fn parse_extra(text: Option<&str>) -> Result<Map<String, Value>, Error> {
    match text {
        None => Ok(Map::new()),
        Some(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(fields)) => Ok(fields),
            _ => Err(Error::Input {
                what: "extra body",
                problem: "must be a JSON object".into(),
            }),
        },
    }
}

fn session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    sha256_hex(format!("{nanos}-{}", std::process::id()).as_bytes())[..6].to_owned()
}

fn write_document(
    dir: &Path,
    name: &str,
    document: &Value,
    own: &OwnNames,
    exempt: &[&str],
) -> Result<(), Error> {
    ensure_clean(document, own, exempt)?;
    write_file(dir, name, document)
}

fn write_file(dir: &Path, name: &str, document: &Value) -> Result<(), Error> {
    let text = serde_json::to_string_pretty(document).map_err(|error| Error::Input {
        what: "document",
        problem: error.to_string(),
    })?;
    std::fs::create_dir_all(dir).map_err(io_error("output directory"))?;
    std::fs::write(dir.join(name), text + "\n").map_err(io_error("output file"))?;
    println!("wrote {name}");
    Ok(())
}

fn machine_document(info: &MachineInfo) -> Value {
    json!({"hardware": info.hardware, "software": info.software, "idle_cpu_pct": info.idle_cpu_pct})
}

fn machine_from_file(path: &Path) -> Result<MachineInfo, Error> {
    let bad = |problem: &str| Error::Input {
        what: "machine file",
        problem: problem.into(),
    };
    let value: Value = serde_json::from_str(&read_text(path, "machine file")?)
        .map_err(|error| bad(&error.to_string()))?;
    let object = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| bad("field missing"))
    };
    Ok(MachineInfo {
        hardware: object("hardware")?,
        software: object("software")?,
        idle_cpu_pct: value
            .get("idle_cpu_pct")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        captured: Vec::new(),
    })
}

fn print_captured(info: &MachineInfo) {
    println!("Recorded about this machine (value <- source):");
    for item in &info.captured {
        println!("  {:<28} {:<44} <- {}", item.field, item.value, item.source);
    }
    println!(
        "Never read: host name, user name, addresses, serial numbers, environment variables, process list."
    );
}

fn summary_line(result: &ScenarioResult, suite: &Suite, runs: u32) -> String {
    let key = result.def.kind.key_metric();
    let summaries = result.summaries(suite);
    match summaries.get(key) {
        Some(s) => format!(
            "{:<19} {:<22} median {:>10.2} {:<5} ({} runs, min {:.2}, max {:.2}, cv {:.1} %){}{}",
            series_label(result),
            key,
            s.median,
            unit_of(key),
            s.runs.len(),
            s.min,
            s.max,
            s.cv_pct,
            if s.noisy { "  NOISY" } else { "" },
            if result.status(runs) == "ok" {
                ""
            } else {
                "  INCOMPLETE"
            },
        ),
        None => format!(
            "{:<19} {:<22} no counted run ({})",
            series_label(result),
            key,
            result
                .failed
                .first()
                .map_or("-", |record| record.outcome.as_str())
        ),
    }
}

struct Prepared {
    suite: Suite,
    /// Task texts per language, in the order the languages run (English first).
    corpora: Vec<Corpus>,
    /// English texts for the deterministic run, whatever languages were chosen.
    english: Corpus,
    config: RunConfig,
    machine: Option<MachineInfo>,
    own: OwnNames,
    api_key: Option<String>,
}

fn prepare(common: &CommonArgs) -> Result<Prepared, Error> {
    let mut suite = Suite::builtin()?;
    if let Some(text) = &common.vendor_sampling {
        suite
            .sampling
            .insert("vendor".to_owned(), parse_extra(Some(text))?);
    }
    if let Some(preset) = &common.sampling_preset {
        suite.force_sampling(preset)?;
    }
    let mut corpora = Vec::new();
    for lang in Lang::ranked_first(&common.languages) {
        corpora.push(Corpus::builtin(lang)?);
    }
    let english = Corpus::builtin(Lang::RANKED)?;
    let config = RunConfig {
        runs: common.runs.unwrap_or(suite.runs),
        warmup_runs: common.warmup.unwrap_or(suite.warmup_runs),
        timeout: Duration::from_secs(common.timeout_s),
        idle_wait: Duration::from_secs(common.idle_wait_s),
        chars_per_token: common.chars_per_token.unwrap_or(suite.chars_per_token),
        progress: !common.quiet,
    };
    let machine = if let Some(path) = &common.machine_file {
        Some(machine_from_file(path)?)
    } else if common.remote {
        None
    } else {
        Some(capture(CaptureOptions {
            no_board: common.no_board,
            idle_window: Duration::from_secs(common.idle_seconds),
        }))
    };
    let api_key = match &common.api_key_file {
        Some(path) => Some(read_text(path, "key file")?.trim().to_owned()),
        None => None,
    };
    Ok(Prepared {
        suite,
        corpora,
        english,
        config,
        machine,
        own: OwnNames::detect(),
        api_key,
    })
}

fn dry_run(prepared: &Prepared, common: &CommonArgs) -> Result<(), Error> {
    println!("Dry run: nothing is sent, nothing is written.\n");
    println!(
        "Plan ({} warm-up, {} counted runs per scenario), languages in this order: {}",
        prepared.config.warmup_runs,
        prepared.config.runs,
        prepared
            .corpora
            .iter()
            .map(|corpus| {
                let series = prepared
                    .suite
                    .language(corpus.lang)
                    .map_or("", |l| l.series.as_str());
                format!("{} ({series})", corpus.lang.code())
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    for def in prepared.suite.select(&common.scenarios)? {
        println!(
            "  {:<16} {:<9} prompt ~{:>6} tokens, up to {:>5} generated, sampling {}",
            def.id,
            def.kind.name(),
            def.prompt_tokens,
            def.max_tokens,
            def.sampling
        );
    }
    println!();
    match &prepared.machine {
        Some(info) => {
            print_captured(info);
            let document = machine_document(info);
            ensure_clean(&document, &prepared.own, &[])?;
            println!(
                "\nAs it would appear in a file:\n{}",
                serde_json::to_string_pretty(&document).unwrap_or_default()
            );
        }
        None => println!(
            "Machine description: none (--remote). A leaderboard file needs --machine-file."
        ),
    }
    println!(
        "\nPer run the report keeps: outcome, flags and the metrics listed under --help. No prompt, no output text (only counts of its words), no address."
    );
    if common.keep_texts {
        println!("The output text goes to a file of its own (--keep-texts).");
    }
    Ok(())
}

struct Finished {
    results: Vec<ScenarioResult>,
    determinism: Option<Determinism>,
}

fn write_outputs(
    prepared: &Prepared,
    common: &CommonArgs,
    session: &Session<'_>,
    finished: &Finished,
    manifest_path: Option<&PathBuf>,
    created: &str,
) -> Result<(), Error> {
    let output = SessionOutput {
        session,
        results: &finished.results,
        determinism: finished.determinism.as_ref(),
        machine: prepared.machine.as_ref(),
    };
    // A broken manifest must not cost the report; it is reported right after.
    let manifest = manifest_path
        .map(|path| read_text(path, "manifest").and_then(|text| Manifest::parse(&text)));
    let report = detail_report(
        &output,
        &prepared.suite,
        &prepared.config,
        manifest.as_ref().and_then(|parsed| parsed.as_ref().ok()),
        created,
    );
    let name = format!("moe-bench-report-{}.json", session.label);
    write_document(&common.out_dir, &name, &report, &prepared.own, &[])?;
    if common.keep_texts {
        // Without the check for private data: an answer about networks or files has addresses
        // and paths of its own.
        let name = format!("moe-bench-texts-{}.json", session.label);
        let texts = texts_document(&output, &prepared.suite, created);
        write_file(&common.out_dir, &name, &texts)?;
    }
    let Some(manifest) = manifest else {
        println!(
            "no leaderboard file for {}: no --manifest given",
            session.label
        );
        return Ok(());
    };
    let manifest = manifest?;
    if let Some(preset) = &prepared.suite.forced_sampling {
        return Err(Error::Incomplete(format!(
            "no leaderboard file for {}: --sampling-preset {preset} changes what the scenarios measure",
            session.label
        )));
    }
    let submission = Submission {
        github: common.github_user.clone().unwrap_or_default(),
        challenge: common.challenge.clone().unwrap_or_default(),
        tool_commit: common.tool_commit.clone(),
        attempt_index: common.attempt,
        forced: common.force,
    };
    if submission.github.is_empty() {
        return Err(Error::Incomplete("--github-user is missing".into()));
    }
    let document = leaderboard_result(
        &output,
        &prepared.suite,
        &prepared.config,
        &manifest,
        &submission,
        created,
    )?;
    let omitted = omitted_additional_series(&finished.results, &prepared.suite, &prepared.config);
    if !omitted.is_empty() {
        println!(
            "left out of the leaderboard file for {} (incomplete additional series, kept in the detail report): {}",
            session.label,
            omitted.join(", ")
        );
    }
    write_document(
        &common.out_dir,
        &result_file_name(&document),
        &document,
        &prepared.own,
        &["/submission/github"],
    )
}

fn check_quiet(prepared: &Prepared, common: &CommonArgs) -> Result<(), Error> {
    if let Some(info) = &prepared.machine
        && info.idle_cpu_pct > 5.0
        && !common.force
    {
        return Err(Error::Stopped(format!(
            "not measuring: this machine is not quiet (base load {:.1} %, limit 5 %). Close other programs, or pass --force (the result can then never be confirmed), or --remote if the engine runs elsewhere",
            info.idle_cpu_pct
        )));
    }
    Ok(())
}

fn calibrate(sessions: &mut [Session<'_>], common: &CommonArgs) {
    if !common.calibrate {
        return;
    }
    for session in sessions {
        let lang = session.language().code();
        if session.calibrate() {
            println!(
                "{} ({lang}): prompt size calibrated, {:.2} characters per token, {:.0} tokens of chat template",
                session.label, session.chars_per_token, session.overhead_tokens
            );
        } else {
            println!(
                "{} ({lang}): calibration not possible (no token counts), prompt sizes stay nominal",
                session.label
            );
        }
    }
}

/// Every language in turn (English first), then the deterministic run on the English texts.
fn measure<'a>(
    sessions: &mut [Session<'a>],
    prepared: &'a Prepared,
    scenarios: &[moe_bench::suite::ScenarioDef],
    common: &CommonArgs,
) -> Vec<Finished> {
    let mut all = run_languages(
        sessions,
        &prepared.corpora,
        scenarios,
        &prepared.config,
        &mut |sessions: &mut [Session<'a>]| calibrate(sessions, common),
    );
    let challenge = common.challenge.as_deref().unwrap_or("none");
    let mut finished = Vec::new();
    for (session, results) in sessions.iter_mut().zip(all.drain(..)) {
        let determinism = if common.no_determinism {
            None
        } else {
            session.use_corpus(&prepared.english);
            Some(session.determinism(challenge))
        };
        finished.push(Finished {
            results,
            determinism,
        });
    }
    finished
}

/// After the files are written: a session with scenarios that did not get all their counted
/// runs ends with a failure status, so that scripts notice.
fn check_complete(results: &[&[ScenarioResult]], runs: u32) -> Result<(), Error> {
    let total: usize = results.iter().map(|list| list.len()).sum();
    let bad = results
        .iter()
        .flat_map(|list| list.iter())
        .filter(|result| result.status(runs) != "ok")
        .count();
    if bad == 0 {
        Ok(())
    } else {
        Err(Error::Stopped(format!(
            "{bad} of {total} scenarios did not get all their counted runs; see the detail report"
        )))
    }
}

fn label_of(text: &str, without_lookup: bool) -> String {
    let mut label = moe_bench::machine::clean_slug(text);
    if label.is_empty() {
        label.push_str("endpoint");
    }
    if without_lookup {
        label.push_str("-no-lookup");
    }
    label
}

/// Reads whether the endpoint uses context lookup, and holds it to a series without.
fn settle_lookup(session: &mut Session<'_>, without_lookup: bool) -> Result<(), Error> {
    if without_lookup {
        session.require_no_lookup()?;
    } else {
        session.read_lookup_setting();
    }
    println!(
        "{}: context lookup {} (as the endpoint reports it)",
        session.label,
        session.lookup.label()
    );
    Ok(())
}

/// What stands behind the rates of a scenario, one line each.
fn detail_lines(result: &ScenarioResult, suite: &Suite) -> Vec<String> {
    let mut lines = Vec::new();
    let summaries = result.summaries(suite);
    let rate = |name: &str| {
        summaries
            .get(name)
            .map_or("no rate".to_owned(), |s| format!("{:.2} tok/s", s.median))
    };
    if matches!(
        result.def.kind,
        Kind::Decode | Kind::Agent | Kind::Parallel | Kind::Write
    ) {
        lines.push(result.origin().map_or(
            "tokens: origin not reported by the endpoint".to_owned(),
            |o| {
                format!(
                    "tokens: {} generated, {} from the draft head, {} from lookup, {} without a draft",
                    o.generated, o.mtp, o.lookup, o.normal
                )
            },
        ));
    }
    if matches!(result.def.kind, Kind::Decode | Kind::Agent | Kind::Write) {
        lines.push(
            match (
                result.token_sum("reasoning_tokens"),
                result.token_sum("answer_tokens"),
            ) {
                (Some(reasoning), Some(answer)) => format!(
                    "reasoning: {reasoning} tokens, {}; answer: {answer} tokens, {}",
                    rate("reasoning_tok_s"),
                    rate("answer_tok_s")
                ),
                _ => "reasoning and answer: not reported by the endpoint".to_owned(),
            },
        );
        let (reasoning, answer) = moe_bench::written::words(&result.runs);
        lines.push(format!(
            "language written: reasoning {} ({} words), answer {} ({} words)",
            reasoning.language(),
            reasoning.all,
            answer.language(),
            answer.all
        ));
    }
    if matches!(result.def.kind, Kind::Prefill | Kind::Agent) {
        lines.push(
            match (
                result.token_sum("cold_prompt_tokens"),
                result.token_sum("cached_tokens"),
            ) {
                (Some(cold), Some(reused)) => format!(
                    "prompt: {cold} tokens read, {}; {reused} reused; effective {}",
                    rate("prefill_tok_s"),
                    rate("effective_prefill_tok_s")
                ),
                _ => "prompt: reused tokens not reported by the endpoint".to_owned(),
            },
        );
    }
    for run in &result.failed {
        lines.push(format!(
            "not counted: {} ({})",
            run.outcome,
            run.flags.join(", ")
        ));
    }
    if result.def.kind == Kind::Parallel
        && let Some(window) = summaries.get("all_writing_s")
    {
        lines.push(format!(
            "users: writing only {}, median user {}, slowest {}; all wrote together for {:.2} s",
            rate("write_total_tok_s"),
            rate("stream_tok_s"),
            rate("stream_min_tok_s"),
            window.median
        ));
    }
    lines
}

fn mean_line(results: &[ScenarioResult], suite: &Suite, lang: Lang) -> Option<String> {
    let mean = writing_mean(results, suite, lang)?;
    let mut line = format!(
        "mean of the writing tasks ({}): {:.2} tok/s over {}",
        lang.code(),
        mean.tok_s,
        mean.included.join(", ")
    );
    for (id, reason) in &mean.excluded {
        line.push_str(&format!("; left out: {id} ({reason})"));
    }
    if !mean.unchecked.is_empty() {
        line.push_str("; share of copied tokens not reported by the endpoint");
    }
    Some(line)
}

fn run(args: &RunArgs) -> Result<(), Error> {
    let common = &args.common;
    let prepared = prepare(common)?;
    if common.dry_run {
        return dry_run(&prepared, common);
    }
    check_quiet(&prepared, common)?;
    let toy = if args.toy {
        let config = ToyConfig {
            prefill_tok_per_s: Some(20_000.0),
            prefix_cache: true,
            tok_per_s: args.toy_tok_per_s,
            with_token_ids: true,
            draft_tokens_per_pass: Some(2),
            engine_counters: Some(ToyOrigin {
                mtp_pct: 40,
                lookup_pct: 10,
                foreign_tokens: 0,
            }),
            lookup: Some(true),
            // More than any scenario asks for that wants the answer to go on to its limit.
            answer_tokens: Some(2100),
            ..ToyConfig::default()
        };
        Some(ToyServer::start(config, 0).map_err(io_error("toy server"))?)
    } else {
        None
    };
    let base_url = match (&toy, &args.endpoint.url) {
        (Some(server), _) => server.base_url(),
        (None, Some(url)) => url.clone(),
        (None, None) => {
            return Err(Error::Input {
                what: "endpoint",
                problem: "pass --url or --toy".into(),
            });
        }
    };
    let target = Target {
        base_url,
        model: args.endpoint.model.clone(),
        api_key: prepared.api_key.clone(),
        extra_body: extra_fields(args.endpoint.extra_body.as_deref(), common.keep_texts)?,
    };
    let scenarios = prepared.suite.select(&common.scenarios)?;
    let created = created_utc_now();
    let without_lookup = args.endpoint.without_lookup;
    let label = label_of(
        if args.toy {
            "toy"
        } else {
            &args.endpoint.label
        },
        without_lookup,
    );
    let first = prepared.corpora.first().unwrap_or(&prepared.english);
    let mut sessions = vec![Session::new(
        &label,
        target,
        &prepared.suite,
        first,
        &prepared.config,
        &session_id(),
    )];
    settle_lookup(&mut sessions[0], without_lookup)?;
    let finished = measure(&mut sessions, &prepared, &scenarios, common)
        .pop()
        .unwrap_or(Finished {
            results: Vec::new(),
            determinism: None,
        });
    println!();
    for result in &finished.results {
        println!(
            "{}",
            summary_line(result, &prepared.suite, prepared.config.runs)
        );
        for line in detail_lines(result, &prepared.suite) {
            println!("    {line}");
        }
    }
    for corpus in &prepared.corpora {
        if let Some(line) = mean_line(&finished.results, &prepared.suite, corpus.lang) {
            println!("{line}");
        }
    }
    if let Some(d) = &finished.determinism {
        println!(
            "deterministic run: {}, repeatable: {}, token ids streamed: {} (hash over {})",
            d.outcome,
            d.repeatable,
            d.token_ids.len(),
            if d.token_ids.is_empty() {
                "the text"
            } else {
                "token ids"
            }
        );
    }
    println!(
        "accuracy: not measured by this tool (comes from the engine, through the manifest; \
         without it a leaderboard file says not-measured)\n"
    );
    write_outputs(
        &prepared,
        common,
        &sessions[0],
        &finished,
        args.endpoint.manifest.as_ref(),
        &created,
    )?;
    check_complete(&[&finished.results], prepared.config.runs)
}

fn compare(args: &CompareArgs) -> Result<(), Error> {
    let common = &args.common;
    let prepared = prepare(common)?;
    if common.dry_run {
        return dry_run(&prepared, common);
    }
    check_quiet(&prepared, common)?;
    let scenarios = prepared.suite.select(&common.scenarios)?;
    let created = created_utc_now();
    let id = session_id();
    let target = |url: &str, model: &str, extra: Option<&str>| -> Result<Target, Error> {
        Ok(Target {
            base_url: url.to_owned(),
            model: model.to_owned(),
            api_key: prepared.api_key.clone(),
            extra_body: extra_fields(extra, common.keep_texts)?,
        })
    };
    let (label_a, mut label_b) = (
        label_of(&args.a_label, args.a_without_lookup),
        label_of(&args.b_label, args.b_without_lookup),
    );
    if label_a == label_b {
        label_b.push_str("-b");
    }
    let first = prepared.corpora.first().unwrap_or(&prepared.english);
    let mut sessions = vec![
        Session::new(
            &label_a,
            target(&args.a_url, &args.a_model, args.a_extra_body.as_deref())?,
            &prepared.suite,
            first,
            &prepared.config,
            &format!("{id}a"),
        ),
        Session::new(
            &label_b,
            target(&args.b_url, &args.b_model, args.b_extra_body.as_deref())?,
            &prepared.suite,
            first,
            &prepared.config,
            &format!("{id}b"),
        ),
    ];
    settle_lookup(&mut sessions[0], args.a_without_lookup)?;
    settle_lookup(&mut sessions[1], args.b_without_lookup)?;
    let mut finished = measure(&mut sessions, &prepared, &scenarios, common);
    let empty = || Finished {
        results: Vec::new(),
        determinism: None,
    };
    let finished_b = finished.pop().unwrap_or_else(empty);
    let finished_a = finished.pop().unwrap_or_else(empty);

    let (table, rows) = comparison(
        &finished_a.results,
        &finished_b.results,
        &prepared.suite,
        &label_a,
        &label_b,
    );
    println!("\n{table}\n");
    let document = json!({
        "format": "moe-bench-comparison", "format_version": "0.1", "created_utc": created,
        "order": "alternating, run by run", "a": label_a, "b": label_b, "rows": rows,
    });
    write_document(
        &common.out_dir,
        "moe-bench-comparison.json",
        &document,
        &prepared.own,
        &[],
    )?;
    let first = write_outputs(
        &prepared,
        common,
        &sessions[0],
        &finished_a,
        args.a_manifest.as_ref(),
        &created,
    );
    let second = write_outputs(
        &prepared,
        common,
        &sessions[1],
        &finished_b,
        args.b_manifest.as_ref(),
        &created,
    );
    first.and(second)?;
    check_complete(
        &[&finished_a.results, &finished_b.results],
        prepared.config.runs,
    )
}

fn series_label(result: &ScenarioResult) -> String {
    format!("{}/{}", result.def.id, result.lang.code())
}

/// True if this metric is taken from the time to the first token and one of the two has a run
/// in which that token never appeared as text. Its time is the end of the answer then, which
/// cannot be compared with the arrival of text. The reading rates of `prefill-*` still count:
/// one token is all those scenarios ask for.
fn first_token_not_visible(metric: &str, a: &ScenarioResult, b: &ScenarioResult) -> bool {
    let affected = match metric {
        "ttft_ms" => true,
        "prefill_tok_s" | "effective_prefill_tok_s" => a.def.kind != Kind::Prefill,
        _ => false,
    };
    affected && (a.token_not_visible() || b.token_not_visible())
}

fn comparison(
    a: &[ScenarioResult],
    b: &[ScenarioResult],
    suite: &Suite,
    label_a: &str,
    label_b: &str,
) -> (String, Vec<Value>) {
    let mut lines = vec![
        format!(
            "Comparison, runs alternating {label_a} / {label_b}. Median (min .. max) of the counted runs."
        ),
        format!(
            "{:<18} {:<26} {:>32} {:>32} {:>7}  better",
            "scenario/language", "metric", label_a, label_b, "A/B"
        ),
    ];
    let mut rows = Vec::new();
    for (result_a, result_b) in a.iter().zip(b) {
        let (sum_a, sum_b) = (result_a.summaries(suite), result_b.summaries(suite));
        let key = result_a.def.kind.key_metric();
        let mut metrics = vec![key];
        for extra in [
            "ttft_ms",
            "reasoning_tok_s",
            "answer_tok_s",
            "prefill_tok_s",
            "effective_prefill_tok_s",
            "write_total_tok_s",
            "stream_tok_s",
            "stream_min_tok_s",
            "ttft_p95_ms",
            "first_ttft_ms",
        ] {
            if extra != key && sum_a.contains_key(extra) && sum_b.contains_key(extra) {
                metrics.push(extra);
            }
        }
        if let (Some((read_a, rate_a)), Some((read_b, rate_b))) =
            (result_a.cold_read(), result_b.cold_read())
        {
            let ratio = if read_b > 0.0 {
                Some(read_a / read_b)
            } else {
                None
            };
            let better = match ratio {
                Some(r) if r < 1.0 => label_a,
                Some(r) if r > 1.0 => label_b,
                _ => "-",
            };
            lines.push(format!(
                "{:<18} {:<26} {:>32} {:>32} {:>7}  {} (one cold read each)",
                series_label(result_a),
                "cold_read_s [s]",
                format!("{read_a:.3}"),
                format!("{read_b:.3}"),
                ratio.map_or("-".to_owned(), |r| format!("{r:.3}")),
                better
            ));
            rows.push(json!({
                "scenario": result_a.def.id, "language": result_a.lang.code(), "metric": "cold_read_s", "unit": "s",
                "a": {"runs": [moe_bench::stats::round3(read_a)], "prefill_tok_s": rate_a.map(moe_bench::stats::round3)},
                "b": {"runs": [moe_bench::stats::round3(read_b)], "prefill_tok_s": rate_b.map(moe_bench::stats::round3)},
                "ratio_a_over_b": ratio.map(moe_bench::stats::round3), "better": better,
            }));
        }
        for metric in metrics {
            let cell = |summary: Option<&moe_bench::stats::Summary>, result: &ScenarioResult| {
                let none = || {
                    result.failed.first().map_or_else(
                        || "no counted run".to_owned(),
                        |run| format!("none: {}", run.outcome),
                    )
                };
                summary.map_or_else(none, |s| {
                    format!(
                        "{:.2} ({:.2} .. {:.2}){}",
                        s.median,
                        s.min,
                        s.max,
                        if s.noisy { " ~" } else { "" }
                    )
                })
            };
            let (one, two) = (sum_a.get(metric), sum_b.get(metric));
            let not_visible = first_token_not_visible(metric, result_a, result_b);
            let (ratio, better) = match (one, two) {
                _ if not_visible => (None, "-".to_owned()),
                (Some(x), Some(y)) if y.median > 0.0 && x.median > 0.0 => {
                    let ratio = x.median / y.median;
                    let a_wins = if higher_is_better(metric) {
                        ratio > 1.0
                    } else {
                        ratio < 1.0
                    };
                    let overlap = x.min <= y.max && y.min <= x.max;
                    let name = if (ratio - 1.0).abs() < 1e-9 {
                        "tie"
                    } else if a_wins {
                        label_a
                    } else {
                        label_b
                    };
                    (
                        Some(ratio),
                        format!("{name}{}", if overlap { " (ranges overlap)" } else { "" }),
                    )
                }
                _ => (None, "-".to_owned()),
            };
            lines.push(format!(
                "{:<18} {:<26} {:>32} {:>32} {:>7}  {}",
                series_label(result_a),
                format!("{metric} [{}]", unit_of(metric)),
                cell(one, result_a),
                cell(two, result_b),
                ratio.map_or("-".to_owned(), |r| format!("{r:.3}")),
                if not_visible {
                    "- (token-not-visible)"
                } else {
                    &better
                }
            ));
            rows.push(json!({
                "scenario": result_a.def.id, "language": result_a.lang.code(), "metric": metric, "unit": unit_of(metric),
                "a": one, "b": two, "ratio_a_over_b": ratio.map(moe_bench::stats::round3), "better": better,
            }));
        }
    }
    lines.push("~ marks a metric whose spread is above the noise limit.".into());
    // The verdict compares the English series only; other languages are shown above. A task
    // that one of the two mostly copied says nothing about writing and stays out. So does a
    // time to the first token that is really the end of an answer without text.
    let (mut compared, mut a_better, mut a_clear) = (0, 0, 0);
    for (result_a, result_b) in a
        .iter()
        .zip(b)
        .filter(|(result_a, _)| result_a.lang == Lang::RANKED)
    {
        let key = result_a.def.kind.key_metric();
        let not_visible = first_token_not_visible(key, result_a, result_b);
        if let Some(reason) = result_a
            .copying()
            .or_else(|| result_b.copying())
            .or(not_visible.then_some("token-not-visible"))
        {
            lines.push(format!(
                "{} is not in the verdict ({reason}).",
                result_a.def.id
            ));
            continue;
        }
        let (sum_a, sum_b) = (result_a.summaries(suite), result_b.summaries(suite));
        if let (Some(x), Some(y)) = (sum_a.get(key), sum_b.get(key)) {
            compared += 1;
            let higher = higher_is_better(key);
            if (higher && x.median > y.median) || (!higher && x.median < y.median) {
                a_better += 1;
            }
            if (higher && x.min > y.max) || (!higher && x.max < y.min) {
                a_clear += 1;
            }
        }
    }
    lines.push(format!(
        "Key metric, English series: {label_a} is better in {a_better} of {compared} scenarios; in {a_clear} of them every run of {label_a} beats every run of {label_b}."
    ));
    rows.push(json!({
        "summary": {"language": Lang::RANKED.code(), "scenarios_compared": compared, "a_better": a_better, "a_better_in_every_run": a_clear},
    }));
    (lines.join("\n"), rows)
}

fn machine(args: &MachineArgs) -> Result<(), Error> {
    let info = capture(CaptureOptions {
        no_board: args.no_board,
        idle_window: Duration::from_secs(args.idle_seconds),
    });
    print_captured(&info);
    let document = machine_document(&info);
    let own = OwnNames::detect();
    ensure_clean(&document, &own, &[])?;
    match &args.out {
        Some(path) => {
            let text = serde_json::to_string_pretty(&document).unwrap_or_default();
            std::fs::write(path, text + "\n").map_err(io_error("machine file"))?;
            println!("wrote the machine description");
        }
        None => println!(
            "\n{}",
            serde_json::to_string_pretty(&document).unwrap_or_default()
        ),
    }
    Ok(())
}

fn hash(files: &[PathBuf]) -> Result<(), Error> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut entries = Vec::new();
    for path in files {
        let mut file = std::fs::File::open(path).map_err(io_error("file to hash"))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0_u8; 1 << 20];
        let mut bytes = 0_u64;
        loop {
            let read = file.read(&mut buffer).map_err(io_error("file to hash"))?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
            bytes += read as u64;
        }
        let digest: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        entries.push(json!({"name": name, "bytes": bytes, "sha256": digest}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Value::Array(entries)).unwrap_or_default()
    );
    Ok(())
}

fn ready(args: &ReadyArgs) -> Result<(), Error> {
    let target = Target {
        base_url: args.url.clone(),
        model: args.model.clone(),
        api_key: None,
        extra_body: Map::new(),
    };
    let start = Instant::now();
    let limit = Duration::from_secs(args.timeout_s);
    let mut health_at = None;
    while start.elapsed() < limit {
        if health_at.is_none() && health(&target) != Health::Unknown {
            health_at = Some(start.elapsed());
        }
        let body = chat_body(
            &target,
            &[json!({"role": "user", "content": "Say: ready"})],
            1,
            &Map::new(),
            1,
        );
        let options = RequestOptions {
            request_id: format!("moe-bench-ready-{}", session_id()),
            timeout: Duration::from_secs(60),
            abort_after_chunks: None,
        };
        if stream_chat(&target, &body, &options)
            .first_token_or_finish_s()
            .is_some()
        {
            if let Some(at) = health_at {
                println!(
                    "health route answered after {:.0} ms",
                    at.as_secs_f64() * 1000.0
                );
            }
            println!(
                "first one-token answer after {:.0} ms (counted from the start of this command)",
                start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(Error::Stopped(
        "the endpoint did not answer within the time limit".into(),
    ))
}

fn toy_server(args: &ToyArgs) -> Result<(), Error> {
    let config = ToyConfig {
        first_token_delay: Duration::from_millis(args.first_token_ms),
        prefill_tok_per_s: args.prefill_tok_per_s,
        prefix_cache: true,
        tok_per_s: args.tok_per_s,
        reasoning_tokens: args.reasoning_tokens,
        with_usage: !args.no_usage,
        with_token_ids: args.token_ids,
        ..ToyConfig::default()
    };
    let _server = ToyServer::start(config, args.port).map_err(io_error("toy server"))?;
    println!(
        "toy server listening on the loopback interface, port {}. Stop with Ctrl-C.",
        args.port
    );
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

fn list() -> Result<(), Error> {
    let suite = Suite::builtin()?;
    println!(
        "suite {} (seed {}, {} warm-up, {} runs)",
        suite.suite_version, suite.seed, suite.warmup_runs, suite.runs
    );
    for def in &suite.scenarios {
        let schema: Vec<&str> = def.schema.keys().map(String::as_str).collect();
        println!(
            "  {:<16} {:<9} prompt ~{:>6} tok, max {:>5} tok, {:<7} sets: {:<32} leaderboard: {}",
            def.id,
            def.kind.name(),
            def.prompt_tokens,
            def.max_tokens,
            def.sampling,
            def.sets.join(","),
            if schema.is_empty() {
                "-".to_owned()
            } else {
                schema.join(",")
            }
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let outcome = match &cli.command {
        Command::Run(args) => run(args),
        Command::Compare(args) => compare(args),
        Command::Machine(args) => machine(args),
        Command::List => list(),
        Command::ManifestTemplate => {
            println!(
                "{}",
                serde_json::to_string_pretty(&Manifest::template()).unwrap_or_default()
            );
            Ok(())
        }
        Command::Hash { files } => hash(files),
        Command::Ready(args) => ready(args),
        Command::ToyServer(args) => toy_server(args),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("moe-bench: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use moe_bench::client::{Outcome, StreamTiming, Usage};
    use moe_bench::runner::record_of;

    /// An answer that ended at `finish_s`, with its first text at `text_s`, if it had any.
    fn answer(text_s: Option<f64>, finish_s: f64) -> StreamTiming {
        let mut timing = StreamTiming::empty(Outcome::Complete, finish_s);
        timing.first_content_s = text_s;
        timing.last_content_s = text_s;
        timing.last_token_s = text_s;
        timing.finish_s = Some(finish_s);
        timing.usage = Some(Usage {
            prompt_tokens: 1000,
            completion_tokens: 1,
            cached_tokens: Some(0),
            reasoning_tokens: None,
            draft: None,
        });
        timing
    }

    fn series(suite: &Suite, id: &str, answers: &[StreamTiming]) -> ScenarioResult {
        let def = suite.select(id).expect("scenario").remove(0);
        let runs = answers
            .iter()
            .map(|timing| record_of(timing, def.max_tokens))
            .collect();
        ScenarioResult {
            def,
            lang: Lang::En,
            warmup: vec![],
            runs,
            failed: vec![],
        }
    }

    /// Table and JSON rows of `moe-bench compare` for one scenario.
    fn compared(id: &str, a: &[StreamTiming], b: &[StreamTiming]) -> (String, Vec<Value>) {
        let suite = Suite::builtin().expect("suite");
        let (a, b) = (series(&suite, id, a), series(&suite, id, b));
        comparison(&[a], &[b], &suite, "left", "right")
    }

    fn row<'a>(rows: &'a [Value], metric: &str) -> &'a Value {
        rows.iter()
            .find(|row| row["metric"] == metric)
            .expect("metric row")
    }

    fn assert_no_first_token_winner(table: &str, rows: &[Value]) {
        for metric in ["ttft_ms", "prefill_tok_s", "effective_prefill_tok_s"] {
            let row = row(rows, metric);
            assert_eq!(row["better"], "-", "{metric}\n{table}");
            assert!(row["ratio_a_over_b"].is_null(), "{metric}\n{table}");
            let name = format!(" {metric} [");
            let line = table.lines().find(|line| line.contains(&name));
            assert!(
                line.is_some_and(|line| line.ends_with(" -  - (token-not-visible)")),
                "{metric}\n{table}"
            );
        }
        let summary = &rows.last().expect("summary")["summary"];
        assert_eq!(summary["scenarios_compared"], 0, "{table}");
        assert_eq!(summary["a_better"], 0, "{table}");
        assert_eq!(summary["a_better_in_every_run"], 0, "{table}");
        assert!(
            table.contains("ttft-chat is not in the verdict (token-not-visible)."),
            "{table}"
        );
    }

    #[test]
    fn the_end_of_an_answer_without_text_never_wins_the_first_token() {
        let (end, text) = (answer(None, 1.0), answer(Some(1.015), 1.02));
        for (a, b) in [(&end, &text), (&text, &end), (&end, &end)] {
            let (table, rows) = compared("ttft-chat", from_ref(a), from_ref(b));
            assert_no_first_token_winner(&table, &rows);
        }
        // The measured values stay in the table and in the file.
        let (table, rows) = compared("ttft-chat", &[end], &[text]);
        assert!(table.contains("1000.00") && table.contains("1015.00"));
        assert_eq!(row(&rows, "ttft_ms")["a"]["median"], 1000.0);
        assert_eq!(row(&rows, "ttft_ms")["b"]["median"], 1015.0);
        assert_eq!(table.matches("985.22 (985.22 .. 985.22)").count(), 2);
        for metric in ["prefill_tok_s", "effective_prefill_tok_s"] {
            assert_eq!(row(&rows, metric)["a"]["median"], 1000.0);
            assert_eq!(row(&rows, metric)["b"]["median"], 985.222);
        }
    }

    #[test]
    fn one_answer_without_text_takes_the_whole_series_out() {
        let text = |first: f64| answer(Some(first), first + 0.01);
        let mixed = [text(1.0), answer(None, 1.0), text(1.0)];
        let visible = [text(1.1), text(1.1), text(1.1)];
        for (a, b) in [(&mixed, &visible), (&visible, &mixed)] {
            let (table, rows) = compared("ttft-chat", a, b);
            assert_no_first_token_winner(&table, &rows);
        }
    }

    #[test]
    fn text_that_arrives_with_the_end_of_the_answer_still_wins() {
        let (table, rows) = compared(
            "ttft-chat",
            &[answer(Some(1.0), 1.0)],
            &[answer(Some(1.015), 1.02)],
        );
        for (metric, ratio) in [
            ("ttft_ms", 0.985),
            ("prefill_tok_s", 1.015),
            ("effective_prefill_tok_s", 1.015),
        ] {
            assert_eq!(row(&rows, metric)["better"], "left", "{metric}\n{table}");
            assert_eq!(row(&rows, metric)["ratio_a_over_b"], ratio, "{table}");
        }
        assert!(table.contains("left is better in 1 of 1 scenarios"));
        assert!(!table.contains("token-not-visible"), "{table}");
    }

    #[test]
    fn an_answer_that_does_not_count_gives_no_winner_and_says_why() {
        let suite = Suite::builtin().expect("suite");
        let result = |ok: bool| {
            let run = moe_bench::runner::RunRecord {
                ok,
                outcome: if ok { "complete" } else { "answer-too-short" }.into(),
                metrics: [("answer_tok_s".to_owned(), 80.0)].into(),
                flags: vec![],
                written: vec![],
            };
            let (runs, failed) = if ok {
                (vec![run], vec![])
            } else {
                (vec![], vec![run])
            };
            ScenarioResult {
                def: suite.select("write-code").expect("scenario").remove(0),
                lang: Lang::En,
                warmup: vec![],
                runs,
                failed,
            }
        };
        let (table, rows) = comparison(&[result(true)], &[result(false)], &suite, "left", "right");
        assert!(table.contains("none: answer-too-short"), "{table}");
        assert_eq!(row(&rows, "answer_tok_s")["better"], "-");
        assert!(
            table.contains("left is better in 0 of 0 scenarios"),
            "{table}"
        );
        let line = summary_line(&result(false), &suite, 1);
        assert!(line.contains("no counted run (answer-too-short)"), "{line}");
        assert!(
            detail_lines(&result(false), &suite)
                .iter()
                .any(|line| line.starts_with("not counted: answer-too-short"))
        );
    }

    #[test]
    fn a_reading_rate_from_a_token_without_text_still_counts() {
        for (first, ttft_winner) in [(None, "-"), (Some(1.0), "left")] {
            for id in ["prefill-512", "prefill-2k", "prefill-8k", "prefill-18k"] {
                let (table, rows) =
                    compared(id, &[answer(first, 1.0)], &[answer(Some(1.015), 1.02)]);
                for metric in ["prefill_tok_s", "effective_prefill_tok_s"] {
                    assert_eq!(row(&rows, metric)["better"], "left", "{table}");
                    assert_eq!(row(&rows, metric)["ratio_a_over_b"], 1.015, "{table}");
                }
                assert!(table.contains("left is better in 1 of 1 scenarios"));
                assert_eq!(row(&rows, "ttft_ms")["better"], ttft_winner, "{table}");
            }
        }
    }
}
