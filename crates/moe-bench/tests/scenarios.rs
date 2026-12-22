//! Scenario logic against the toy server: parallel conversations, follow-up turns with a
//! prefix cache, foreign load, missing usage, abort and recovery.

use std::sync::atomic::Ordering;
use std::time::Duration;

use moe_bench::client::Target;
use moe_bench::runner::{RunConfig, Session, run_interleaved, run_languages};
use moe_bench::suite::{Corpus, Lang, ScenarioDef, Suite};
use moe_bench::toy::{ToyConfig, ToyServer, toy_draft_counts};
use serde_json::{Map, json};

/// Timing tests share the processor with each other when they run at the same time, and the
/// toy server keeps its schedule by spinning. One at a time keeps them honest on small machines.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn config(runs: u32) -> RunConfig {
    RunConfig {
        runs,
        warmup_runs: 1,
        timeout: Duration::from_secs(30),
        idle_wait: Duration::from_millis(300),
        chars_per_token: 4.0,
        progress: false,
    }
}

fn target(server: &ToyServer) -> Target {
    Target {
        base_url: server.base_url(),
        model: "toy".into(),
        api_key: None,
        extra_body: Map::new(),
    }
}

fn scenario(value: serde_json::Value) -> ScenarioDef {
    serde_json::from_value(value).expect("scenario definition")
}

fn within(measured: f64, expected: f64, tolerance_pct: f64) -> bool {
    (measured - expected).abs() / expected * 100.0 <= tolerance_pct
}

#[test]
fn parallel_conversations_report_total_per_stream_and_p95() {
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            first_token_delay: Duration::from_millis(100),
            tok_per_s: 100.0,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(2),
    );
    let def = scenario(
        json!({"id": "parallel-4", "kind": "parallel", "prompt_tokens": 64, "max_tokens": 51,
        "parallel": 4, "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t1",
    )];
    let results = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    assert_eq!(results.runs.len(), 2);
    assert_eq!(server.stats.peak_in_flight.load(Ordering::Relaxed), 4);
    let summaries = results.summaries(&suite);
    // Each stream: 50 tokens after the first in 0.5 s. Together: 204 tokens in 0.1 s + 0.5 s.
    assert!(
        within(summaries["stream_tok_s"].median, 100.0, 8.0),
        "{:?}",
        summaries["stream_tok_s"]
    );
    assert!(
        within(summaries["total_tok_s"].median, 204.0 / 0.6, 10.0),
        "{:?}",
        summaries["total_tok_s"]
    );
    assert!(
        within(summaries["ttft_p95_ms"].median, 100.0, 30.0),
        "{:?}",
        summaries["ttft_p95_ms"]
    );
}

#[test]
fn followup_turns_use_the_prefix_cache_and_cold_runs_do_not() {
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            first_token_delay: Duration::from_millis(10),
            prefill_tok_per_s: Some(2000.0),
            prefix_cache: true,
            tok_per_s: 500.0,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::De).expect("corpus"),
        config(2),
    );
    let followup = scenario(
        json!({"id": "followup", "kind": "followup", "prompt_tokens": 600, "max_tokens": 10,
        "turns": 3, "sampling": "greedy", "sets": []}),
    );
    let prefill = scenario(
        json!({"id": "prefill", "kind": "prefill", "prompt_tokens": 600, "max_tokens": 1,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t2",
    )];
    let mut results = run_interleaved(&mut sessions, &[followup, prefill], &config).remove(0);
    let cold = results.remove(1).summaries(&suite);
    let warm = results.remove(0).summaries(&suite);
    // Follow-up turns find almost everything cached; the first turn and cold runs do not.
    assert!(
        warm["cached_share_pct"].median > 85.0,
        "{:?}",
        warm["cached_share_pct"]
    );
    assert!(
        warm["first_ttft_ms"].median > 4.0 * warm["followup_ttft_ms"].median,
        "{warm:?}"
    );
    // Cold reading: the nonce at the start defeats the cache in every run, warm-up included.
    let tokens = cold["prompt_tokens"].median;
    let expected = tokens / (0.010 + tokens / 2000.0);
    assert!(
        within(cold["prefill_tok_s"].median, expected, 12.0),
        "{:?} vs {expected}",
        cold["prefill_tok_s"]
    );
    assert!(
        cold["cached_tokens"].max <= 8.0,
        "{:?}",
        cold["cached_tokens"]
    );
}

#[test]
fn foreign_load_and_missing_usage_are_flagged_not_hidden() {
    let _serial = serial();
    let busy = ToyServer::start(
        ToyConfig {
            foreign_in_flight: 1,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(1),
    );
    let ttft = scenario(
        json!({"id": "ttft", "kind": "ttft", "prompt_tokens": 64, "max_tokens": 4,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "busy",
        target(&busy),
        &suite,
        &corpus,
        &config,
        "t3",
    )];
    let result = run_interleaved(&mut sessions, std::slice::from_ref(&ttft), &config)
        .remove(0)
        .remove(0);
    assert!(sessions[0].foreign_load_seen);
    assert!(
        result.runs[0]
            .flags
            .iter()
            .any(|flag| flag == "foreign-load-at-start")
    );

    let silent = ToyServer::start(
        ToyConfig {
            with_usage: false,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let decode = scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 64, "max_tokens": 20,
        "sampling": "greedy", "sets": []}),
    );
    let mut session = Session::new("silent", target(&silent), &suite, &corpus, &config, "t4");
    // Time to first token needs no token count; a rate does, and is not estimated.
    assert!(session.run_once(&ttft, 0).ok);
    let run = session.run_once(&decode, 0);
    assert!(!run.ok);
    assert!(run.flags.iter().any(|flag| flag == "no-usage"));
    assert_eq!(session.aborted_runs, 1);

    // Exercise the terminal failure in a child, not in the test harness.
    for extra in [&["--warmup", "0"][..], &["--warmup", "1"], &["--calibrate"]] {
        let before = silent.stats.requests.load(Ordering::Relaxed);
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_moe-bench"))
            .args([
                "run",
                "--url",
                &silent.base_url(),
                "--model",
                "toy",
                "--label",
                "silent",
                "--scenarios",
                "decode-short,decode-long",
                "--languages",
                "en",
                "--runs",
                "1",
                "--remote",
                "--no-determinism",
                "--out-dir",
                env!("CARGO_TARGET_TMPDIR"),
            ])
            .args(extra)
            .output()
            .expect("run benchmark");
        assert_eq!(output.status.code(), Some(3), "{output:?}");
        assert_eq!(silent.stats.requests.load(Ordering::Relaxed), before + 1);
    }
}

#[test]
fn abort_scenario_measures_recovery() {
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            tok_per_s: 200.0,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(1),
    );
    let def = scenario(
        json!({"id": "abort", "kind": "abort", "prompt_tokens": 64, "max_tokens": 2000,
        "abort_after_chunks": 10, "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t5",
    )];
    let result = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    assert_eq!(result.runs.len(), 1, "{:?}", result.failed);
    let metrics = &result.runs[0].metrics;
    assert!(
        (45.0..500.0).contains(&metrics["recover_ttft_ms"]),
        "{metrics:?}"
    );
    assert!(metrics["abort_after_s"] < 1.0, "{metrics:?}");
    assert_eq!(
        server.stats.client_aborts.load(Ordering::Relaxed),
        2,
        "warm-up and counted run"
    );
}

#[test]
fn calibration_makes_prompts_hit_their_nominal_token_count() {
    let _serial = serial();
    let server = ToyServer::start(ToyConfig::default(), 0).expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::De).expect("corpus"),
        config(1),
    );
    let def = scenario(
        json!({"id": "prefill", "kind": "prefill", "prompt_tokens": 512, "max_tokens": 1,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t6",
    )];
    // Nominal sizing: the toy counts words, and a word is much longer than four characters.
    let nominal = run_interleaved(&mut sessions, std::slice::from_ref(&def), &config)
        .remove(0)
        .remove(0);
    let before = nominal.runs[0].metrics["prompt_tokens"];
    assert!(before < 450.0, "{before}");
    assert!(sessions[0].calibrate());
    assert!(
        sessions[0].chars_per_token > 5.0,
        "{}",
        sessions[0].chars_per_token
    );
    let calibrated = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    let after = calibrated.runs[0].metrics["prompt_tokens"];
    // Text density varies from passage to passage, so a single prompt is close, not exact.
    assert!(within(after, 512.0, 10.0), "{after}");
    let flagged = |result: &moe_bench::runner::ScenarioResult| {
        result.runs[0]
            .flags
            .iter()
            .any(|flag| flag == "prompt-size-off")
    };
    assert!(flagged(&nominal));
    assert!(!flagged(&calibrated));

    // The CLI failure test covers missing usage during calibration.
}

#[test]
fn a_single_token_that_never_appears_as_text_still_gives_a_reading_rate() {
    // Some endpoints open every answer with a reasoning marker that is generated but not
    // streamed as text. With one token allowed, the finish reason is the only sign of it.
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            hidden_first_token: true,
            first_token_delay: Duration::from_millis(20),
            prefill_tok_per_s: Some(2000.0),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(2),
    );
    let def = scenario(
        json!({"id": "prefill", "kind": "prefill", "prompt_tokens": 512,
        "max_tokens": 1, "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t8",
    )];
    let result = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    assert_eq!(result.runs.len(), 2, "{:?}", result.failed);
    for run in &result.runs {
        assert!(run.flags.iter().any(|flag| flag == "token-not-visible"));
        let tokens = run.metrics["prompt_tokens"];
        // Truth: the toy generates the token after its delay plus the prompt at 2000 tok/s.
        let truth_s = 0.020 + tokens / 2000.0;
        let ttft_s = run.metrics["ttft_ms"] / 1000.0;
        assert!(
            ttft_s >= truth_s && ttft_s < truth_s + 0.1,
            "{ttft_s} {truth_s}"
        );
        assert!(run.metrics["prefill_tok_s"] > 0.0);
        assert!(!run.metrics.contains_key("decode_tok_s"));
    }
}

#[test]
fn calibrated_prompts_hit_their_size_also_with_a_long_task_text() {
    // The calibration runs with the short reading task. A scenario with a longer task text
    // must still hit its nominal size: the task is counted, not hidden in the overhead.
    let _serial = serial();
    let server = ToyServer::start(ToyConfig::default(), 0).expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::De).expect("corpus"),
        config(3),
    );
    let def = scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 160,
        "max_tokens": 2, "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t9",
    )];
    assert!(sessions[0].calibrate());
    let result = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    for run in &result.runs {
        let tokens = run.metrics["prompt_tokens"];
        assert!(within(tokens, 160.0, 10.0), "{tokens}");
    }
}

#[test]
fn both_languages_run_one_after_the_other_english_first() {
    let _serial = serial();
    let server = ToyServer::start(ToyConfig::default(), 0).expect("toy");
    let suite = Suite::builtin().expect("suite");
    let config = config(2);
    // Given German first on purpose: English still runs first.
    let corpora = [
        Corpus::builtin(Lang::De).expect("de"),
        Corpus::builtin(Lang::En).expect("en"),
    ];
    let english = Corpus::builtin(Lang::En).expect("en");
    let decode = scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 160, "max_tokens": 4,
        "sampling": "greedy", "sets": []}),
    );
    let prefill = scenario(
        json!({"id": "prefill", "kind": "prefill", "prompt_tokens": 512, "max_tokens": 1,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpora[0],
        &config,
        "t10",
    )];
    let mut calibrated = Vec::new();
    let results = run_languages(
        &mut sessions,
        &corpora,
        &[decode, prefill],
        &config,
        &mut |sessions: &mut [Session<'_>]| {
            for session in sessions {
                assert!(session.calibrate());
                calibrated.push((session.language(), session.chars_per_token));
            }
        },
    )
    .remove(0);
    let order: Vec<(String, Lang)> = results
        .iter()
        .map(|result| (result.def.id.clone(), result.lang))
        .collect();
    assert_eq!(
        order,
        [
            ("decode".to_owned(), Lang::En),
            ("prefill".to_owned(), Lang::En),
            ("decode".to_owned(), Lang::De),
            ("prefill".to_owned(), Lang::De),
        ]
    );
    assert!(results.iter().all(|result| result.runs.len() == 2));
    // Every language is calibrated on its own texts, and both hit the nominal size.
    assert_eq!(
        calibrated.iter().map(|(lang, _)| *lang).collect::<Vec<_>>(),
        [Lang::En, Lang::De]
    );
    for result in results.iter().filter(|result| result.def.id == "prefill") {
        for run in &result.runs {
            let tokens = run.metrics["prompt_tokens"];
            assert!(within(tokens, 512.0, 10.0), "{:?} {tokens}", result.lang);
        }
    }
    // Returning to English restores its calibration (the deterministic run relies on it).
    let session = &mut sessions[0];
    assert_eq!(session.language(), Lang::De);
    session.use_corpus(&english);
    assert_eq!(session.language(), Lang::En);
    assert!(session.calibrated);
    assert!((session.chars_per_token - calibrated[0].1).abs() < 1e-12);
    assert_eq!(session.calibrations().len(), 2);
    let determinism = session.determinism("none");
    assert_eq!(determinism.language, Lang::En);
}

#[test]
fn draft_counters_of_the_endpoint_become_draft_statistics() {
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            first_token_delay: Duration::from_millis(20),
            tok_per_s: 400.0,
            draft_tokens_per_pass: Some(4),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(2),
    );
    let def = scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 64, "max_tokens": 128,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "t11",
    )];
    let result = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    let (passes, proposed, accepted) = toy_draft_counts(128, 4);
    assert_eq!((passes, proposed, accepted), (32, 128, 96));
    for run in &result.runs {
        assert!((run.metrics["draft_tokens_per_pass"] - 4.0).abs() < 1e-9);
        assert!((run.metrics["draft_acceptance_pct"] - 75.0).abs() < 1e-9);
        // 127 tokens after the first at 400 tok/s, spread over 31 passes.
        let expected_ms = 127.0 / 400.0 * 1000.0 / 31.0;
        assert!(
            within(run.metrics["draft_pass_ms"], expected_ms, 15.0),
            "{}",
            run.metrics["draft_pass_ms"]
        );
    }
    // An endpoint without the counters has no draft statistics, and nothing is guessed.
    let plain = ToyServer::start(ToyConfig::default(), 0).expect("toy");
    let def = scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 64, "max_tokens": 16,
        "sampling": "greedy", "sets": []}),
    );
    let mut sessions = vec![Session::new(
        "plain",
        target(&plain),
        &suite,
        &corpus,
        &config,
        "t12",
    )];
    let result = run_interleaved(&mut sessions, &[def], &config)
        .remove(0)
        .remove(0);
    assert!(
        result
            .runs
            .iter()
            .all(|run| run.metrics.keys().all(|name| !name.starts_with("draft_")))
    );
}
