//! Scenario logic against the toy server: parallel conversations, follow-up turns with a
//! prefix cache, foreign load, missing usage, abort and recovery.

use std::sync::atomic::Ordering;
use std::time::Duration;

use moe_bench::client::Target;
use moe_bench::runner::{RunConfig, Session, run_interleaved};
use moe_bench::suite::{Corpus, Lang, ScenarioDef, Suite};
use moe_bench::toy::{ToyConfig, ToyServer};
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
    let mut sessions = vec![Session::new(
        "silent",
        target(&silent),
        &suite,
        &corpus,
        &config,
        "t4",
    )];
    let mut results = run_interleaved(&mut sessions, &[decode, ttft], &config).remove(0);
    // Time to first token needs no token count; a rate does, and is not estimated.
    assert_eq!(results.remove(1).runs.len(), 1);
    let decode = results.remove(0);
    assert!(decode.runs.is_empty());
    assert_eq!(decode.status(1), "failed");
    assert_eq!(decode.failed.len(), 2, "one attempt and one repetition");
    assert!(decode.failed[0].flags.iter().any(|flag| flag == "no-usage"));
    assert_eq!(
        sessions[0].aborted_runs, 3,
        "warm-up, attempt and repetition"
    );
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

    // Without token counts there is nothing to calibrate with, and nothing is guessed.
    let silent = ToyServer::start(
        ToyConfig {
            with_usage: false,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let mut session = Session::new("silent", target(&silent), &suite, &corpus, &config, "t7");
    assert!(!session.calibrate());
    assert!(!session.calibrated);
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
