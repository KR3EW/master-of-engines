//! Held conversations within a byte limit: the engine closes the least valuable idle
//! conversations once the bytes the backend reports for them exceed the limit, and never one
//! that is being read or written.

use std::time::Duration;

use moe_engine::toy::ToyBackend;
use moe_engine::{Engine, EngineConfig, Event, Policy, Request, SamplerParams};

const VOCAB: usize = 50;

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) >> 7) % VOCAB as u32)
        .collect()
}

fn request(prompt: &[u32], max_tokens: u32) -> Request {
    Request {
        seed: Some(1),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt.to_vec(), max_tokens)
    }
}

fn engine(max_held_bytes: u64) -> Engine {
    Engine::start(
        ToyBackend::new(VOCAB, 0)
            .with_state_bytes(100)
            .with_pass_delay(Duration::from_millis(1)),
        EngineConfig {
            draft: Policy::Off,
            max_held: 100,
            max_held_bytes,
            ..EngineConfig::default()
        },
    )
    .unwrap()
}

#[test]
fn idle_conversations_stay_within_the_byte_limit() {
    // A conversation of 200 prompt tokens and 4 written ones holds 203 committed tokens:
    // 20,300 bytes plus a few checkpoints of 8 bytes. Two fit into 45,000 bytes, three do not.
    let limited = engine(45_000);
    for seed in 0..3 {
        let (_, summary) = limited
            .generate(request(&prompt(seed, 200), 4))
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(summary.cached_tokens, 0);
    }
    let stats = limited.stats();
    assert_eq!(stats.held, 2);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.byte_evictions, 1);
    assert!(
        stats.held_bytes <= 45_000,
        "{} bytes held",
        stats.held_bytes
    );
    assert!(stats.held_bytes > 40_000, "{} bytes held", stats.held_bytes);
    assert_eq!(stats.max_held_bytes, 45_000);
    // The oldest one went: the most recent prompt is still cached.
    let (_, again) = limited
        .generate(request(&prompt(2, 200), 4))
        .unwrap()
        .collect()
        .unwrap();
    assert!(again.cached_tokens >= 199);
    let (_, first) = limited
        .generate(request(&prompt(0, 200), 4))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(first.cached_tokens, 0);

    // Without a limit all stay.
    let free = engine(0);
    for seed in 0..3 {
        free.generate(request(&prompt(seed, 200), 4))
            .unwrap()
            .collect()
            .unwrap();
    }
    let stats = free.stats();
    assert_eq!((stats.held, stats.evictions), (3, 0));
    assert!(stats.held_bytes > 60_000);
}

#[test]
fn a_conversation_that_is_written_is_never_closed() {
    // A limit below one conversation: every idle conversation goes, the active one stays.
    let tight = engine(1_000);
    let long = tight.generate(request(&prompt(7, 300), 400)).unwrap();
    // Wait until it writes.
    loop {
        if let Some(Event::Token { .. }) = long.recv() {
            break;
        }
    }
    for seed in 10..13 {
        tight
            .generate(request(&prompt(seed, 100), 2))
            .unwrap()
            .collect()
            .unwrap();
        let stats = tight.stats();
        assert_eq!(stats.held, 0, "an idle conversation above the limit stayed");
        assert_eq!(stats.active, 1);
    }
    let (tokens, summary) = long.collect().unwrap();
    assert_eq!(tokens.len() + 1, 400);
    assert_eq!(summary.completion_tokens, 400);
    assert_eq!(tight.stats().held, 0);
}
