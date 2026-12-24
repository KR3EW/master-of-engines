//! The measurement core against the toy server: known timeline in, measured numbers out.

mod truth;

use std::sync::atomic::Ordering;
use std::time::Duration;

use moe_bench::client::{
    Health, Outcome, RequestOptions, StreamTiming, Target, chat_body, health, stream_chat,
    wait_until_idle,
};
use moe_bench::toy::{ToyConfig, ToyServer, ToyTimeline};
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

fn target(server: &ToyServer) -> Target {
    Target {
        base_url: server.base_url(),
        model: "toy".into(),
        api_key: None,
        extra_body: Map::new(),
    }
}

fn options(id: &str) -> RequestOptions {
    RequestOptions {
        request_id: id.into(),
        timeout: Duration::from_secs(20),
        abort_after_chunks: None,
    }
}

fn body(target: &Target, prompt: &str, max_tokens: u64) -> serde_json::Value {
    chat_body(
        target,
        &[json!({"role": "user", "content": prompt})],
        max_tokens,
        &Map::new(),
        7,
    )
}

/// Every token arrives after it was sent, however late that is.
fn arrives_after_sending(timing: &StreamTiming, sent: &ToyTimeline) -> bool {
    let mut pairs = timing.chunk_times_s.iter().zip(&sent.sent_s);
    timing.chunk_times_s.len() == sent.sent_s.len() && pairs.all(|(got, sent)| got >= sent)
}

/// What the server really did for its most recent finished stream. On a busy machine it falls
/// behind its schedule, so the measurement is compared with this and never with the schedule.
fn truth(server: &ToyServer) -> ToyTimeline {
    server
        .stats
        .timelines
        .lock()
        .expect("timelines")
        .last()
        .expect("one stream")
        .clone()
}

/// No token leaves before its time, however late a busy machine makes it.
fn keeps_its_schedule(sent: &ToyTimeline, tok_per_s: f64) -> bool {
    let due = |index: usize| sent.due_s + index as f64 / tok_per_s;
    let mut tokens = sent.sent_s.iter().enumerate();
    tokens.all(|(index, at)| *at >= due(index) - 1e-6)
}

#[test]
fn measures_ttft_and_decode_rate_within_a_few_percent() {
    let _serial = serial();
    settle(|| {
        let config = ToyConfig {
            first_token_delay: Duration::from_millis(300),
            tok_per_s: 100.0,
            ..ToyConfig::default()
        };
        let server = ToyServer::start(config, 0).expect("toy server");
        let target = target(&server);
        let timing = stream_chat(
            &target,
            &body(&target, "one two three four", 101),
            &options("t-1"),
        );
        assert_eq!(timing.outcome, Outcome::Complete);
        let usage = timing.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 4);
        assert_eq!(usage.completion_tokens, 101);
        let sent = truth(&server);
        let true_first = sent.first_s();
        let ttft = timing.first_token_s().expect("ttft");
        assert!(ttft >= 0.300, "ttft {ttft} is below the configured delay");
        assert!(arrives_after_sending(&timing, &sent), "{timing:?} {sent:?}");
        let rate = timing.decode_tok_s().expect("rate");
        assert!((sent.due_s - 0.300).abs() < 1e-9, "due {}", sent.due_s);
        assert_eq!(sent.sent_s.len(), 101);
        assert!(keeps_its_schedule(&sent, 100.0), "{sent:?}");
        assert!(timing.first_reasoning_s.is_none());
        assert_eq!(timing.chunk_times_s.len(), 101);
        assert!(timing.total_s >= timing.last_token_s.expect("last"));
        assert_eq!(
            server.stats.request_ids.lock().expect("ids").as_slice(),
            ["t-1"]
        );
        let late = ttft - true_first;
        let writing = sent.last_s() - true_first;
        vec![
            Timed::arrival("first token", ttft, true_first),
            Timed::since_first("writing", 100.0 / rate, late, writing).within(3.0),
        ]
    });
}

#[test]
fn separates_reasoning_and_content_and_measures_prefill() {
    let _serial = serial();
    settle(|| {
        let config = ToyConfig {
            first_token_delay: Duration::from_millis(20),
            prefill_tok_per_s: Some(2000.0),
            tok_per_s: 200.0,
            reasoning_tokens: 40,
            ..ToyConfig::default()
        };
        let server = ToyServer::start(config, 0).expect("toy server");
        let target = target(&server);
        let prompt = vec!["word"; 800].join(" ");
        let timing = stream_chat(&target, &body(&target, &prompt, 80), &options("t-2"));
        assert_eq!(timing.outcome, Outcome::Complete);
        // 800 tokens at 2000 tok/s = 0.4 s, plus 20 ms fixed delay.
        let sent = truth(&server);
        let true_first = sent.first_s();
        assert!((sent.due_s - 0.420).abs() < 1e-9, "due {}", sent.due_s);
        assert!(keeps_its_schedule(&sent, 200.0), "{sent:?}");
        let first_reasoning = timing.first_reasoning_s.expect("reasoning");
        assert!(first_reasoning >= 0.420, "{first_reasoning}");
        assert!(arrives_after_sending(&timing, &sent), "{timing:?} {sent:?}");
        // 40 reasoning tokens: the content starts with the 41st token.
        let first_content = timing.first_content_s.expect("content");
        let gap = first_content - first_reasoning;
        let true_gap = sent.sent_s[40] - true_first;
        let prefill = timing.prefill_tok_s().expect("prefill");
        assert_eq!(timing.usage.expect("usage").reasoning_tokens, Some(40));
        let rate = timing.decode_tok_s().expect("rate");
        let late = first_reasoning - true_first;
        let writing = sent.last_s() - true_first;
        vec![
            Timed::arrival("first token", first_reasoning, true_first),
            Timed::arrival("reading", 800.0 / prefill, true_first),
            Timed::since_first("reasoning", gap, late, true_gap),
            Timed::since_first("writing", 79.0 / rate, late, writing).within(3.0),
        ]
    });
}

#[test]
fn missing_usage_gives_no_rate_instead_of_an_estimate() {
    let _serial = serial();
    let config = ToyConfig {
        with_usage: false,
        ..ToyConfig::default()
    };
    let server = ToyServer::start(config, 0).expect("toy server");
    let target = target(&server);
    let timing = stream_chat(&target, &body(&target, "a b c", 20), &options("t-3"));
    assert_eq!(timing.outcome, Outcome::Complete);
    assert!(timing.usage.is_none());
    assert!(timing.decode_tok_s().is_none());
    assert!(timing.prefill_tok_s().is_none());
    assert!(timing.first_token_s().is_some());
}

#[test]
fn reports_http_errors_and_truncated_streams() {
    let _serial = serial();
    let failing = ToyServer::start(
        ToyConfig {
            fail_status: Some(503),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy server");
    let target_failing = target(&failing);
    let timing = stream_chat(
        &target_failing,
        &body(&target_failing, "a", 5),
        &options("t-4"),
    );
    assert_eq!(timing.outcome, Outcome::HttpStatus(503));

    let dropping = ToyServer::start(
        ToyConfig {
            drop_after_tokens: Some(5),
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy server");
    let target_dropping = target(&dropping);
    let timing = stream_chat(
        &target_dropping,
        &body(&target_dropping, "a", 50),
        &options("t-5"),
    );
    assert!(
        matches!(timing.outcome, Outcome::Truncated | Outcome::Transport(_)),
        "{:?}",
        timing.outcome
    );
    assert_eq!(timing.chunk_times_s.len(), 5);
    assert!(timing.usage.is_none());
}

#[test]
fn refused_connection_is_a_transport_outcome() {
    let _serial = serial();
    // Bind and drop to get a port nobody listens on.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("port")
        .port();
    let target = Target {
        base_url: format!("http://127.0.0.1:{port}"),
        model: "none".into(),
        api_key: None,
        extra_body: Map::new(),
    };
    let timing = stream_chat(&target, &body(&target, "a", 5), &options("t-6"));
    assert!(
        matches!(timing.outcome, Outcome::Transport(_)),
        "{:?}",
        timing.outcome
    );
    assert_eq!(health(&target), Health::Unknown);
}

#[test]
fn abort_closes_the_connection_and_time_limit_stops_the_request() {
    let _serial = serial();
    let config = ToyConfig {
        tok_per_s: 50.0,
        ..ToyConfig::default()
    };
    let server = ToyServer::start(config, 0).expect("toy server");
    let target = target(&server);
    let mut abort = options("t-7");
    abort.abort_after_chunks = Some(10);
    let timing = stream_chat(&target, &body(&target, "a", 500), &abort);
    assert_eq!(timing.outcome, Outcome::Aborted);
    assert_eq!(timing.chunk_times_s.len(), 10);
    // The server notices on one of its next writes.
    let mut noticed = false;
    for _ in 0..100 {
        if server.stats.client_aborts.load(Ordering::Relaxed) == 1 {
            noticed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(noticed, "server did not see the abort");
    assert_eq!(
        wait_until_idle(&target, Duration::from_secs(5)),
        Health::Idle
    );

    let mut limited = options("t-8");
    limited.timeout = Duration::from_millis(600);
    let timing = stream_chat(&target, &body(&target, "a", 500), &limited);
    assert_eq!(timing.outcome, Outcome::TimedOut);
    assert!(timing.total_s < 2.0, "{}", timing.total_s);
}

#[test]
fn health_reports_foreign_load() {
    let _serial = serial();
    let busy = ToyServer::start(
        ToyConfig {
            foreign_in_flight: 2,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy server");
    assert_eq!(health(&target(&busy)), Health::Busy(2));
    let silent = ToyServer::start(
        ToyConfig {
            health: false,
            ..ToyConfig::default()
        },
        0,
    )
    .expect("toy server");
    assert_eq!(health(&target(&silent)), Health::Unknown);
}

#[test]
fn stream_without_terminating_event_counts_if_a_finish_reason_was_seen() {
    let _serial = serial();
    let config = ToyConfig {
        send_done: false,
        ..ToyConfig::default()
    };
    let server = ToyServer::start(config, 0).expect("toy server");
    let target = target(&server);
    let timing = stream_chat(&target, &body(&target, "a b", 12), &options("t-9"));
    assert_eq!(timing.outcome, Outcome::Complete);
    assert_eq!(timing.finish_reason.as_deref(), Some("length"));
    assert_eq!(timing.usage.expect("usage").completion_tokens, 12);
}

/// The checks themselves: what a delay explains passes, what it does not is refused.
#[test]
fn delays_are_forgiven_and_wrong_values_are_not() {
    let ok = |all: &[Timed]| truth::judge(all).map(|open| open.is_empty());
    let first = |measured| Timed::arrival("first", measured, 1.0);
    let window = |measured, late| Timed::since_first("window", measured, late, 1.0);
    // Late once or twice, close once.
    assert_eq!(ok(&[first(1.4), first(1.01), first(2.0)]), Ok(true));
    // Always a tenth too long, or never close.
    assert_eq!(ok(&[first(1.1), first(1.1), first(1.5)]), Ok(false));
    // Too short once is enough, whatever the others say.
    assert!(ok(&[first(1.0), first(0.99), first(1.0)]).is_err());
    // The first token came late, so the time after it seems short; that alone says nothing.
    assert_eq!(ok(&[window(0.7, 0.3)]), Ok(false));
    assert_eq!(ok(&[window(0.7, 0.3), window(1.0, 0.001)]), Ok(true));
    // Shorter than the delay explains.
    assert!(ok(&[window(0.9, 0.001), window(1.0, 0.001)]).is_err());
}
