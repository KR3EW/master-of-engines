//! What must never be mixed: drafted, copied and normally generated tokens, reasoning and
//! answer, cold and reused prompt tokens, one user and the sum of several.

use std::time::Duration;

use moe_bench::client::{Health, Outcome, StreamTiming, Target, Usage, health};
use moe_bench::mean::writing_mean;
use moe_bench::origin::LookupSetting;
use moe_bench::runner::{RunConfig, ScenarioResult, Session, record_of, run_interleaved};
use moe_bench::suite::{Corpus, Lang, ScenarioDef, Suite};
use moe_bench::toy::{ToyConfig, ToyOrigin, ToyServer};
use moe_bench::users::parallel_metrics;
use serde_json::{Map, json};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn config() -> RunConfig {
    RunConfig {
        runs: 2,
        warmup_runs: 1,
        timeout: Duration::from_secs(30),
        idle_wait: Duration::from_millis(100),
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

fn decode(max_tokens: u64) -> ScenarioDef {
    scenario(
        json!({"id": "decode", "kind": "decode", "prompt_tokens": 64, "max_tokens": max_tokens,
        "sampling": "greedy", "sets": []}),
    )
}

/// Runs scenarios against a toy server with this behaviour.
fn measure(toy: ToyConfig, defs: &[ScenarioDef]) -> Vec<ScenarioResult> {
    let server = ToyServer::start(toy, 0).expect("toy");
    let suite = Suite::builtin().expect("suite");
    let corpus = Corpus::builtin(Lang::En).expect("corpus");
    let config = config();
    let mut sessions = vec![Session::new(
        "toy",
        target(&server),
        &suite,
        &corpus,
        &config,
        "s",
    )];
    run_interleaved(&mut sessions, defs, &config).remove(0)
}

fn close(measured: f64, expected: f64) -> bool {
    (measured - expected).abs() < 1e-6
}

/// A finished stream: first and last token of the reasoning and of the answer.
fn stream(
    reasoning: Option<(f64, f64)>,
    answer: Option<(f64, f64)>,
    tokens: u64,
    reasoning_tokens: Option<u64>,
) -> StreamTiming {
    let mut timing = StreamTiming::empty(Outcome::Complete, 10.0);
    timing.first_reasoning_s = reasoning.map(|r| r.0);
    timing.last_reasoning_s = reasoning.map(|r| r.1);
    timing.first_content_s = answer.map(|a| a.0);
    timing.last_content_s = answer.map(|a| a.1);
    timing.last_token_s = answer.or(reasoning).map(|part| part.1);
    timing.usage = Some(Usage {
        prompt_tokens: 100,
        completion_tokens: tokens,
        reasoning_tokens,
        ..Usage::default()
    });
    timing
}

#[test]
fn accepted_tokens_are_split_by_their_source() {
    let _serial = serial();
    let result = measure(
        ToyConfig {
            tok_per_s: 2000.0,
            engine_counters: Some(ToyOrigin {
                mtp_pct: 50,
                lookup_pct: 25,
                foreign_tokens: 0,
            }),
            ..ToyConfig::default()
        },
        &[decode(200)],
    )
    .remove(0);
    for run in &result.runs {
        assert!(close(run.metrics["origin_mtp_tokens"], 100.0));
        assert!(close(run.metrics["origin_lookup_tokens"], 50.0));
        assert!(close(run.metrics["origin_normal_tokens"], 50.0));
    }
    let origin = result.origin().expect("reported");
    // Sums over the two counted runs; the warm-up does not count.
    assert_eq!(
        (origin.generated, origin.mtp, origin.lookup, origin.normal),
        (400, 200, 100, 100)
    );
}

#[test]
fn several_users_share_one_split() {
    let _serial = serial();
    let result = measure(
        ToyConfig {
            tok_per_s: 2000.0,
            engine_counters: Some(ToyOrigin {
                mtp_pct: 50,
                lookup_pct: 0,
                foreign_tokens: 0,
            }),
            ..ToyConfig::default()
        },
        &[scenario(
            json!({"id": "parallel-2", "kind": "parallel", "prompt_tokens": 64, "max_tokens": 100,
            "parallel": 2, "sampling": "greedy", "sets": []}),
        )],
    )
    .remove(0);
    let origin = result.origin().expect("reported");
    assert_eq!(
        (origin.generated, origin.mtp, origin.lookup, origin.normal),
        (400, 200, 0, 200)
    );
}

#[test]
fn an_endpoint_without_counters_is_not_reported_instead_of_zero() {
    let _serial = serial();
    let result = measure(ToyConfig::default(), &[decode(20)]).remove(0);
    assert!(result.origin().is_none());
    assert!(
        result.runs[0]
            .metrics
            .keys()
            .all(|name| !name.starts_with("origin_"))
    );
}

#[test]
fn counters_that_cover_foreign_tokens_are_not_used() {
    let _serial = serial();
    let result = measure(
        ToyConfig {
            engine_counters: Some(ToyOrigin {
                mtp_pct: 50,
                lookup_pct: 0,
                foreign_tokens: 7,
            }),
            ..ToyConfig::default()
        },
        &[decode(20)],
    )
    .remove(0);
    assert!(result.origin().is_none());
    assert!(
        result.runs[0]
            .flags
            .iter()
            .any(|flag| flag == "counters-mismatch")
    );
}

#[test]
fn reasoning_and_answer_have_rates_of_their_own() {
    // 101 reasoning tokens in 2 s, 201 answer tokens in 2 s, half a second between them.
    let timing = stream(Some((1.0, 3.0)), Some((3.5, 5.5)), 302, Some(101));
    let record = record_of(&timing, 302);
    assert!(close(record.metrics["reasoning_tok_s"], 50.0));
    assert!(close(record.metrics["answer_tok_s"], 100.0));
    assert!(close(record.metrics["decode_tok_s"], 301.0 / 4.5));
    assert!(close(record.metrics["reasoning_tokens"], 101.0));
    assert!(close(record.metrics["answer_tokens"], 201.0));
}

#[test]
fn phases_without_a_count_or_too_short_get_no_rate() {
    // The endpoint does not say how many tokens were reasoning.
    let record = record_of(&stream(Some((1.0, 3.0)), Some((3.5, 5.5)), 302, None), 302);
    for name in [
        "reasoning_tokens",
        "answer_tokens",
        "reasoning_tok_s",
        "answer_tok_s",
    ] {
        assert!(!record.metrics.contains_key(name), "{name}");
    }
    // Ten answer tokens are no measurement of a rate; their number is still reported.
    let record = record_of(
        &stream(Some((1.0, 3.0)), Some((3.5, 3.6)), 111, Some(101)),
        111,
    );
    assert!(record.metrics.contains_key("reasoning_tok_s"));
    assert!(!record.metrics.contains_key("answer_tok_s"));
    assert!(close(record.metrics["answer_tokens"], 10.0));
    // Reasoning that starts again after the answer began: the windows overlap.
    let record = record_of(
        &stream(Some((1.0, 5.0)), Some((3.0, 5.5)), 302, Some(101)),
        302,
    );
    assert!(!record.metrics.contains_key("reasoning_tok_s"));
    assert!(!record.metrics.contains_key("answer_tok_s"));
}

#[test]
fn reused_prompt_tokens_never_enter_the_cold_rate() {
    let mut timing = stream(None, Some((2.0, 3.0)), 11, Some(0));
    if let Some(usage) = &mut timing.usage {
        usage.prompt_tokens = 1000;
        usage.cached_tokens = Some(600);
    }
    let record = record_of(&timing, 11);
    assert!(close(record.metrics["cold_prompt_tokens"], 400.0));
    assert!(close(record.metrics["cached_tokens"], 600.0));
    assert!(close(record.metrics["prefill_tok_s"], 200.0));
    assert!(close(record.metrics["effective_prefill_tok_s"], 500.0));
    // Not reported: no split, and a remark. The prompt of a cold scenario still counts.
    if let Some(usage) = &mut timing.usage {
        usage.cached_tokens = None;
    }
    let record = record_of(&timing, 11);
    assert!(!record.metrics.contains_key("cold_prompt_tokens"));
    assert!(record.flags.iter().any(|flag| flag == "cache-not-reported"));
}

#[test]
fn a_warm_agent_run_has_a_cold_rate_only_for_what_it_read() {
    let _serial = serial();
    let agent = scenario(
        json!({"id": "agent", "kind": "agent", "task": "prose", "prompt_tokens": 18000,
        "max_tokens": 8, "sampling": "greedy", "sets": []}),
    );
    let toy = ToyConfig {
        prefix_cache: true,
        prefill_tok_per_s: Some(100_000.0),
        tok_per_s: 2000.0,
        ..ToyConfig::default()
    };
    let result = measure(toy.clone(), std::slice::from_ref(&agent)).remove(0);
    for run in &result.runs {
        let metrics = &run.metrics;
        assert!(metrics["cached_tokens"] > 0.9 * metrics["prompt_tokens"]);
        assert!(metrics["prefill_tok_s"] < 0.1 * metrics["effective_prefill_tok_s"]);
    }
    // Without the count nobody knows what was read cold: no cold rate at all.
    let silent = measure(
        ToyConfig {
            with_cached_count: false,
            ..toy
        },
        &[agent],
    )
    .remove(0);
    for run in &silent.runs {
        assert!(!run.metrics.contains_key("prefill_tok_s"));
        assert!(run.metrics.contains_key("effective_prefill_tok_s"));
    }
}

#[test]
fn users_are_reported_as_sum_median_slowest_and_common_window() {
    let user = |first: f64, last: f64, tokens: u64| stream(None, Some((first, last)), tokens, None);
    // Three users; the second one is sent 0.5 s later.
    let results = vec![
        (0.0, user(1.0, 5.0, 101)), // 25 tok/s, writes from 1.0 to 5.0
        (0.5, user(1.5, 5.5, 41)),  // 10 tok/s, writes from 2.0 to 6.0
        (0.0, user(1.0, 6.0, 101)), // 20 tok/s, writes from 1.0 to 6.0
    ];
    let (metrics, flags) = parallel_metrics(&results);
    assert!(close(metrics["stream_tok_s"], 20.0));
    assert!(close(metrics["stream_min_tok_s"], 10.0));
    // With reading: from the first request to the last token.
    assert!(close(metrics["total_tok_s"], 243.0 / 6.0));
    // Writing only: from the first token of any user to the last token of any user.
    assert!(close(metrics["write_total_tok_s"], 242.0 / 5.0));
    // All three write from 2.0 to 5.0.
    assert!(close(metrics["all_writing_s"], 3.0));
    assert!(flags.is_empty(), "{flags:?}");
}

#[test]
fn users_that_never_write_together_are_flagged() {
    let user = |first: f64, last: f64| stream(None, Some((first, last)), 51, None);
    let (metrics, flags) = parallel_metrics(&[(0.0, user(1.0, 3.0)), (0.0, user(4.0, 6.0))]);
    assert!(close(metrics["all_writing_s"], 0.0));
    assert_eq!(flags, ["not-simultaneous"]);
    let (metrics, flags) = parallel_metrics(&[(0.0, user(1.0, 3.0)), (0.0, user(2.5, 6.0))]);
    assert!(close(metrics["all_writing_s"], 0.5));
    assert_eq!(flags, ["short-window"]);
}

#[test]
fn a_generation_rate_over_less_than_a_second_is_marked() {
    let short = record_of(&stream(None, Some((1.0, 1.5)), 51, None), 51);
    assert!(short.flags.iter().any(|flag| flag == "short-window"));
    let long = record_of(&stream(None, Some((1.0, 2.5)), 51, None), 51);
    assert!(!long.flags.iter().any(|flag| flag == "short-window"));
}

#[test]
fn copying_tasks_stay_out_of_the_mean() {
    let _serial = serial();
    let suite = Suite::builtin().expect("suite");
    let agent = |id: &str, copies: bool| {
        scenario(
            json!({"id": id, "kind": "agent", "task": "prose", "max_tokens": 40, "copies": copies,
            "sampling": "greedy", "sets": []}),
        )
    };
    let toy = |lookup_pct| ToyConfig {
        tok_per_s: 1000.0,
        engine_counters: Some(ToyOrigin {
            mtp_pct: 10,
            lookup_pct,
            foreign_tokens: 0,
        }),
        ..ToyConfig::default()
    };
    // One ordinary task, one named as copying, one that turned out to be copied.
    let mut results = measure(toy(20), &[agent("prose", false), agent("copy", true)]);
    results.extend(measure(toy(60), &[agent("quotes", false)]));
    let mean = writing_mean(&results, &suite, Lang::En).expect("mean");
    assert_eq!(mean.included, ["prose"]);
    assert_eq!(
        mean.excluded,
        [
            ("copy".to_owned(), "copying-task"),
            ("quotes".to_owned(), "mostly-lookup")
        ]
    );
    assert!(mean.unchecked.is_empty());
    let prose = results[0].summaries(&suite)["decode_tok_s"].median;
    assert!((mean.tok_s - prose).abs() < 1e-3);
    // Without counters the check is not possible, and the mean says so.
    let blind = measure(ToyConfig::default(), &[agent("prose", false)]);
    let mean = writing_mean(&blind, &suite, Lang::En).expect("mean");
    assert_eq!(mean.unchecked, ["prose"]);
}

#[test]
fn the_endpoint_says_whether_lookup_is_on() {
    let _serial = serial();
    let suite = Suite::builtin().expect("suite");
    let corpus = Corpus::builtin(Lang::En).expect("corpus");
    let config = config();
    for (reported, expected) in [
        (Some(true), LookupSetting::On),
        (Some(false), LookupSetting::Off),
        (None, LookupSetting::NotReported),
    ] {
        let server = ToyServer::start(
            ToyConfig {
                lookup: reported,
                ..ToyConfig::default()
            },
            0,
        )
        .expect("toy");
        let mut session = Session::new("toy", target(&server), &suite, &corpus, &config, "l");
        assert_eq!(session.read_lookup_setting(), expected);
        let refused = session.require_no_lookup().is_err();
        assert_eq!(refused, expected == LookupSetting::On);
    }
}

#[test]
fn a_run_without_lookup_fails_if_tokens_came_from_lookup() {
    let _serial = serial();
    let server = ToyServer::start(
        ToyConfig {
            engine_counters: Some(ToyOrigin {
                mtp_pct: 10,
                lookup_pct: 20,
                foreign_tokens: 0,
            }),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    let suite = Suite::builtin().expect("suite");
    let corpus = Corpus::builtin(Lang::En).expect("corpus");
    let config = config();
    let mut session = Session::new("toy", target(&server), &suite, &corpus, &config, "n");
    session.require_no_lookup().expect("not known beforehand");
    let run = session.run_once(&decode(20), 0);
    assert!(!run.ok);
    assert_eq!(run.outcome, "lookup-in-use");
}

#[test]
fn nested_request_counters_of_the_health_route_show_foreign_load() {
    let server = ToyServer::start(
        ToyConfig {
            foreign_in_flight: 2,
            nested_health: true,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy");
    assert_eq!(health(&target(&server)), Health::Busy(2));
}

#[test]
fn the_suite_measures_two_four_and_eight_users() {
    let suite = Suite::builtin().expect("suite");
    for users in [2_usize, 4, 8] {
        let def = suite
            .select(&format!("parallel-{users}"))
            .expect("scenario")
            .remove(0);
        assert_eq!(def.parallel, Some(users));
        for (suffix, metric) in [
            ("total", "total_tok_s"),
            ("writing", "write_total_tok_s"),
            ("stream", "stream_tok_s"),
            ("slowest", "stream_min_tok_s"),
            ("ttft-p95", "ttft_p95_ms"),
        ] {
            assert_eq!(def.schema[&format!("parallel-{users}-{suffix}")], metric);
        }
    }
    let copying: Vec<String> = suite
        .scenarios
        .iter()
        .filter(|def| def.copies)
        .map(|def| def.id.clone())
        .collect();
    assert_eq!(copying, ["agent-copy"]);
}
