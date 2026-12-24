//! Scenario logic against the toy server: parallel conversations, follow-up turns with a
//! prefix cache, foreign load, missing usage, abort and recovery.

mod truth;

use std::sync::atomic::Ordering;
use std::time::Duration;

use moe_bench::client::Target;
use moe_bench::runner::{RunConfig, Session, run_interleaved, run_languages};
use moe_bench::suite::{Corpus, Lang, ScenarioDef, Suite};
use moe_bench::toy::{ToyConfig, ToyServer, ToyTimeline, toy_draft_counts};
use serde_json::{Map, json};
use truth::{Timed, settle};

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

/// What the server really sent, stream by stream. A busy machine makes it late against its own
/// schedule, so measurements are compared with this and never with the schedule.
fn sent(server: &ToyServer) -> Vec<ToyTimeline> {
    server.stats.timelines.lock().expect("timelines").clone()
}

fn middle(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        (values[half - 1] + values[half]) / 2.0
    }
}

#[test]
fn parallel_conversations_report_total_per_stream_and_p95() {
    let _serial = serial();
    settle(|| {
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
        let sent = sent(&server);
        // The warm-up, then the two counted runs, four streams of 51 tokens each.
        assert_eq!(sent.len(), 12);
        assert!(
            sent.iter()
                .all(|s| s.sent_s.len() == 51 && s.first_s() >= 0.1)
        );
        let mut timed = Vec::new();
        for (run, sent) in results.runs.iter().zip(sent.chunks(4).skip(1)) {
            // The 95th percentile of four is the slowest.
            let slowest = sent.iter().map(ToyTimeline::first_s).fold(0.0, f64::max);
            let ttft = run.metrics["ttft_p95_ms"] / 1000.0;
            timed.push(Timed::arrival("slowest first token", ttft, slowest));
            // From the first request to the last token of anybody.
            let from = sent.iter().map(|s| s.received_s);
            let from = from.fold(f64::INFINITY, f64::min);
            let to = sent.iter().map(|s| s.received_s + s.last_s());
            let to = to.fold(0.0, f64::max);
            let all = 204.0 / run.metrics["total_tok_s"];
            timed.push(Timed::arrival("all tokens", all, to - from));
            // The middle one of four writes 50 tokens after its first. No first token was later
            // than this against its sending, so no stream can seem faster than that explains.
            let earliest = sent.iter().map(ToyTimeline::first_s);
            let late = ttft - earliest.fold(f64::INFINITY, f64::min);
            let writing = |late: f64| {
                let rate = |s: &ToyTimeline| 50.0 / (s.last_s() - s.first_s() - late).max(1e-9);
                50.0 / middle(sent.iter().map(rate).collect())
            };
            let middle_one = 50.0 / run.metrics["stream_tok_s"];
            timed.push(
                Timed::since_first("middle stream", middle_one, late, writing(0.0))
                    .at_least(writing(late) + late),
            );
        }
        timed
    });
}

#[test]
fn followup_turns_use_the_prefix_cache_and_cold_runs_do_not() {
    let _serial = serial();
    settle(|| {
        let server = ToyServer::start(
            ToyConfig {
                first_token_delay: Duration::from_millis(30),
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
        let cold = results.remove(1);
        let (cold_runs, cold) = (&cold.runs, cold.summaries(&suite));
        let warm = results.remove(0);
        let (warm_runs, warm) = (&warm.runs, warm.summaries(&suite));
        // Follow-up turns find almost everything cached; the first turn and cold runs do not.
        assert!(
            warm["cached_share_pct"].median > 85.0,
            "{:?}",
            warm["cached_share_pct"]
        );
        // The warm-up and two runs of three turns, then the warm-up and two runs of cold reading.
        let sent = sent(&server);
        assert_eq!(sent.len(), 12);
        let mut timed = Vec::new();
        for (run, turns) in warm_runs.iter().zip(sent[3..9].chunks(3)) {
            let later = middle(turns[1..].iter().map(ToyTimeline::first_s).collect());
            // By its schedule the server is ready much earlier in a later turn.
            assert!(turns[1..].iter().all(|t| turns[0].due_s > 4.0 * t.due_s));
            for (name, sent) in [
                ("first_ttft_ms", turns[0].first_s()),
                ("followup_ttft_ms", later),
            ] {
                timed.push(Timed::arrival(name, run.metrics[name] / 1000.0, sent));
            }
        }
        // Cold reading: the nonce at the start defeats the cache in every run, warm-up included.
        for (run, sent) in cold_runs.iter().zip(&sent[10..]) {
            let reading = run.metrics["prompt_tokens"] / run.metrics["prefill_tok_s"];
            timed.push(Timed::arrival("cold reading", reading, sent.first_s()));
        }
        assert!(
            cold["cached_tokens"].max <= 8.0,
            "{:?}",
            cold["cached_tokens"]
        );
        timed
    });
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
    settle(|| {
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
        // Aborted streams leave no timeline: the last one is the request after the abort.
        let sent = sent(&server);
        let after = sent.last().expect("a finished stream").first_s();
        assert_eq!(
            server.stats.client_aborts.load(Ordering::Relaxed),
            2,
            "warm-up and counted run"
        );
        vec![
            Timed::arrival(
                "after the abort",
                metrics["recover_ttft_ms"] / 1000.0,
                after,
            ),
            // Ten tokens at 200 per second, the first one after 50 ms.
            Timed::arrival("abort", metrics["abort_after_s"], 0.050 + 9.0 / 200.0),
        ]
    });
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
    settle(|| {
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
        let mut timed = Vec::new();
        for (run, sent) in result.runs.iter().zip(&sent(&server)[1..]) {
            assert!(run.flags.iter().any(|flag| flag == "token-not-visible"));
            let tokens = run.metrics["prompt_tokens"];
            // The toy generates the token after its delay plus the prompt at 2000 tok/s.
            assert!((sent.due_s - (0.020 + tokens / 2000.0)).abs() < 1e-6);
            let ttft = run.metrics["ttft_ms"] / 1000.0;
            timed.push(Timed::arrival("first token", ttft, sent.first_s()));
            let reading = tokens / run.metrics["prefill_tok_s"];
            timed.push(Timed::arrival("reading", reading, sent.first_s()));
            assert!(!run.metrics.contains_key("decode_tok_s"));
        }
        timed
    });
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
    let (suite, corpus, config) = (
        Suite::builtin().expect("suite"),
        Corpus::builtin(Lang::En).expect("corpus"),
        config(2),
    );
    settle(|| {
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
        let mut timed = Vec::new();
        for (run, sent) in result.runs.iter().zip(&sent(&server)[1..]) {
            assert!((run.metrics["draft_tokens_per_pass"] - 4.0).abs() < 1e-9);
            assert!((run.metrics["draft_acceptance_pct"] - 75.0).abs() < 1e-9);
            // The time after the first token, spread over 31 passes.
            let passes = run.metrics["draft_pass_ms"] * 31.0 / 1000.0;
            let late = run.metrics["ttft_ms"] / 1000.0 - sent.first_s();
            let truth = sent.last_s() - sent.first_s();
            timed.push(Timed::since_first("passes", passes, late, truth));
        }
        timed
    });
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
