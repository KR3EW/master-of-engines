//! The `write-*` scenarios from the request to the report, against the toy server: what counts
//! is the visible answer, however an engine sends its reasoning.

mod truth;

use std::time::Duration;

use moe_bench::client::Target;
use moe_bench::runner::{RunConfig, ScenarioResult, Session, run_interleaved};
use moe_bench::suite::{Corpus, Lang, ScenarioDef, Suite};
use moe_bench::toy::{ToyConfig, ToyOrigin, ToyServer, ToyTimeline};
use serde_json::{Map, Value, json};
use truth::{Timed, settle};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn built_in(id: &str) -> ScenarioDef {
    let suite = Suite::builtin().expect("suite");
    suite.select(id).expect("scenario").remove(0)
}

/// Results of these scenarios, one warm-up and `runs` counted runs each.
fn measure(server: &ToyServer, runs: u32, defs: &[ScenarioDef]) -> Vec<ScenarioResult> {
    let suite = Suite::builtin().expect("suite");
    let corpus = Corpus::builtin(Lang::En).expect("corpus");
    let config = RunConfig {
        runs,
        warmup_runs: 1,
        timeout: Duration::from_secs(60),
        idle_wait: Duration::from_millis(100),
        chars_per_token: 4.0,
        progress: false,
    };
    let target = Target {
        base_url: server.base_url(),
        model: "toy".into(),
        api_key: None,
        extra_body: Map::new(),
    };
    let mut sessions = vec![Session::new("toy", target, &suite, &corpus, &config, "w")];
    let results = run_interleaved(&mut sessions, defs, &config).remove(0);
    assert_eq!(sessions[0].aborted_runs, 0);
    results
}

/// One counted run of a scenario. A machine that stands still for a moment gets many tokens at
/// once, and such an answer rightly does not count: then it is measured again.
fn counted(toy: &ToyConfig, id: &str) -> (ToyServer, ScenarioResult) {
    for _ in 0..10 {
        let server = ToyServer::start(toy.clone(), 0).expect("toy");
        let result = measure(&server, 1, &[built_in(id)]).remove(0);
        match result.failed.first() {
            None => return (server, result),
            Some(run) => assert_eq!(run.outcome, "answer-in-pieces"),
        }
    }
    panic!("the answers came in pieces every time");
}

/// Reasons three times as fast as it answers.
fn thinker() -> ToyConfig {
    ToyConfig {
        first_token_delay: Duration::from_millis(20),
        tok_per_s: 1500.0,
        reasoning_tokens: 600,
        answer_tokens: Some(450),
        answer_tok_per_s: Some(500.0),
        ..ToyConfig::default()
    }
}

#[test]
fn every_way_to_send_the_reasoning_gives_the_rate_of_the_answer() {
    let _serial = serial();
    let shapes = [
        // A field and a count.
        thinker(),
        // A field, no count, and one event for several tokens.
        ToyConfig {
            with_reasoning_count: false,
            tokens_per_event: 3,
            ..thinker()
        },
        // Tags in the text; the closing one comes in one event with the end and the beginning.
        ToyConfig {
            with_reasoning_count: false,
            reasoning_in_text: true,
            tokens_per_event: 7,
            ..thinker()
        },
    ];
    for shape in shapes {
        settle(|| {
            let (server, result) = counted(&shape, "write-prose");
            let metrics = &result.runs[0].metrics;
            assert!(
                (metrics["answer_tokens"] - 1350.0).abs() < 1e-9,
                "{metrics:?}"
            );
            assert!((metrics["reasoning_tokens"] - 1800.0).abs() < 1e-9);
            // Counting requests have one token and are no answers.
            let sent = server.stats.timelines.lock().expect("timelines").clone();
            let sent: Vec<&ToyTimeline> = sent.iter().filter(|s| s.sent_s.len() > 1).collect();
            assert_eq!(sent.len(), 4, "the warm-up and three tasks");
            let mut timed = Vec::new();
            for (index, sent) in sent[1..].iter().enumerate() {
                let metric = |name: &str| metrics[&format!("text_{}_{name}", index + 1)];
                let first = sent.sent_s[600];
                let late = metric("ttft_answer_ms") / 1000.0 - first;
                timed.push(Timed::since_first(
                    "answer",
                    449.0 / metric("answer_tok_s"),
                    late,
                    sent.last_s() - first,
                ));
            }
            // The run is the three together: between the slowest and the fastest of them.
            let rates: Vec<f64> = (1..=3)
                .map(|i| metrics[&format!("text_{i}_answer_tok_s")])
                .collect();
            let low = rates.iter().copied().fold(f64::INFINITY, f64::min);
            let high = rates.iter().copied().fold(0.0, f64::max);
            let whole = metrics["answer_tok_s"];
            assert!(low - 1e-6 <= whole && whole <= high + 1e-6, "{metrics:?}");
            timed
        });
    }
}

#[test]
fn an_answer_that_does_not_count_says_why_and_the_session_goes_on() {
    let _serial = serial();
    let fast = ToyConfig {
        tok_per_s: 20_000.0,
        answer_tok_per_s: None,
        ..thinker()
    };
    let cases = [
        (
            "answer-too-short",
            ToyConfig {
                answer_tokens: Some(100),
                ..fast.clone()
            },
        ),
        // It writes on until the limit.
        (
            "answer-cut-off",
            ToyConfig {
                answer_tokens: None,
                ..fast.clone()
            },
        ),
        // The engine ends the reasoning to leave room for an answer, with a sentence of its own.
        (
            "reasoning-near-limit",
            ToyConfig {
                reasoning_tokens: 9000,
                reasoning_cap_pct: Some(75),
                inserted_tokens: 24,
                ..fast.clone()
            },
        ),
        (
            "no-answer",
            ToyConfig {
                reasoning_tokens: 9000,
                ..fast.clone()
            },
        ),
        (
            "no-usage",
            ToyConfig {
                with_usage: false,
                ..fast
            },
        ),
    ];
    let ttft: ScenarioDef = serde_json::from_value(
        json!({"id": "after", "kind": "ttft", "prompt_tokens": 64, "max_tokens": 4,
        "sampling": "greedy", "sets": []}),
    )
    .expect("definition");
    for (reason, toy) in cases {
        let server = ToyServer::start(toy, 0).expect("toy");
        let results = measure(&server, 2, &[built_in("write-code"), ttft.clone()]);
        let writing = &results[0];
        assert!(writing.runs.is_empty(), "{reason}");
        assert_eq!(writing.status(2), "failed");
        assert_eq!(writing.failed.len(), 2, "{reason}");
        for run in &writing.failed {
            assert_eq!(run.outcome, reason);
            assert!(run.flags.iter().any(|flag| flag == "text-1-not-scored"));
            assert!(!run.metrics.contains_key("answer_tok_s"), "{reason}");
        }
        assert_eq!(results[1].runs.len(), 2, "{reason}");
    }
}

#[test]
fn counting_the_answer_does_not_disturb_the_counters_of_the_engine() {
    let _serial = serial();
    let toy = ToyConfig {
        with_reasoning_count: false,
        engine_counters: Some(ToyOrigin {
            mtp_pct: 50,
            lookup_pct: 0,
            foreign_tokens: 0,
        }),
        answer_tok_per_s: Some(1000.0),
        ..thinker()
    };
    let (_server, result) = counted(&toy, "write-prose");
    assert!(result.flagged("answer-recounted"));
    assert_eq!(result.origin().expect("reported").generated, 3 * 1050);
}

#[test]
fn every_engine_gets_the_same_requests_and_no_text_twice() {
    let _serial = serial();
    let toy = ToyConfig {
        tok_per_s: 20_000.0,
        reasoning_tokens: 0,
        answer_tok_per_s: None,
        ..thinker()
    };
    let server = ToyServer::start(toy, 0).expect("toy");
    let defs = [built_in("write-code"), built_in("write-code-18k")];
    measure(&server, 2, &defs);
    let bodies = server.stats.bodies.lock().expect("bodies").clone();
    // One task to warm up and two runs of three, for each scenario.
    assert_eq!(bodies.len(), 14);
    let suite = Suite::builtin().expect("suite");
    let text = |body: &Value, index: usize| {
        let content = body["messages"][index]["content"].as_str();
        content.expect("text").to_owned()
    };
    let mut tasks = Vec::new();
    for (index, body) in bodies.iter().enumerate() {
        assert_eq!(body["max_tokens"], 6144);
        for (field, value) in &suite.sampling["vendor"] {
            assert_eq!(&body[field], value);
        }
        // Warm-up, first run, second run: a seed of its own each, the same in every session.
        let run = (index as u64 % 7).div_ceil(3);
        assert_eq!(body["seed"], suite.seed + run);
        assert_eq!(text(body, 0).chars().count() > 60_000, index >= 7);
        tasks.push(text(body, 1));
    }
    assert_eq!(tasks[..7], tasks[7..]);
    tasks.truncate(7);
    tasks.sort();
    tasks.dedup();
    assert_eq!(tasks.len(), 7);
}
