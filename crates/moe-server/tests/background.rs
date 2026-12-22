//! `service_tier: "flex"`: a request nobody waits for, with one place in the server.

mod common;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use common::{MODEL, capabilities, say, start_with, test_config};
use moe_server::{Config, ToyCodec, ToyScript};
use serde_json::{Value, json};

fn user(text: &str) -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": text}]})
}

fn flex(tier: Value) -> Value {
    let mut body = user("summary");
    body["service_tier"] = tier;
    body
}

/// A summary of 1.2 s runs, a question comes: its status, and the fields ignored in both.
async fn question_beside(background: bool, tier: &str) -> (u16, Option<String>) {
    let config = Config {
        max_concurrent: 1,
        background,
        queue_timeout: Duration::from_millis(200),
        ..test_config()
    };
    let slow = ToyScript {
        delay: Duration::from_millis(30),
        ..say(&"y".repeat(40))
    };
    let server = Arc::new(start_with(slow, config, capabilities(), Arc::new(ToyCodec)).await);
    let summary = {
        let (server, body) = (Arc::clone(&server), flex(json!(tier)));
        tokio::spawn(async move { server.post(&body).await })
    };
    while server.engine.counters().started.load(Ordering::SeqCst) < 1 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        server.engine.last_request().unwrap().background,
        background && tier == "flex"
    );
    let question = server.post(&user("question")).await;
    let summary = summary.await.unwrap();
    assert_eq!(summary.status, 200, "{}", summary.text());
    (
        question.status,
        summary.header("x-moe-ignored").map(str::to_owned),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_beside_a_summary_is_turned_away_without_the_switch() {
    let (status, ignored) = question_beside(false, "flex").await;
    assert_eq!((status, ignored.as_deref()), (503, Some("service_tier")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn with_the_switch_the_summary_takes_no_place_of_others() {
    let (status, ignored) = question_beside(true, "flex").await;
    assert_eq!((status, ignored), (200, None));
    // Other tiers are requests like any other.
    let (status, ignored) = question_beside(true, "default").await;
    assert_eq!((status, ignored.as_deref()), (503, Some("service_tier")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tier_of_another_type_changes_nothing() {
    let config = Config {
        background: true,
        ..test_config()
    };
    let server = start_with(say("x"), config, capabilities(), Arc::new(ToyCodec)).await;
    for tier in [json!(null), json!(1), json!("FLEX"), json!({"a": 1})] {
        assert_eq!(server.post(&flex(tier)).await.status, 200);
        assert!(!server.engine.last_request().unwrap().background);
    }
}
