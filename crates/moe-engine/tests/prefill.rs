//! Reading prompts step by step: writing conversations keep getting tokens while a long prompt
//! is read, a short prompt is not held up by a long one, a cancelled prompt keeps what was read,
//! and the counters show it. The toy backend reads with the default implementation of the
//! backend interface (one chunk per step).

use std::sync::mpsc;
use std::time::{Duration, Instant};

use moe_engine::toy::ToyBackend;
use moe_engine::{Engine, EngineConfig, Event, Finish, Policy, Request, SamplerParams, Summary};

const VOCAB: usize = 50;

fn request(prompt: &[u32], max_tokens: u32, sampler: SamplerParams, seed: u64) -> Request {
    Request {
        seed: Some(seed),
        sampler,
        ..Request::new(prompt.to_vec(), max_tokens)
    }
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) >> 7) % VOCAB as u32)
        .collect()
}

fn slow_engine(chunk: usize, draft: Policy) -> Engine {
    Engine::start(
        ToyBackend::new(VOCAB, 3).with_pass_delay(Duration::from_millis(2)),
        EngineConfig {
            prefill_chunk: chunk,
            draft,
            ..EngineConfig::default()
        },
    )
    .unwrap()
}

fn alone(prompt: &[u32], max_tokens: u32, seed: u64) -> Vec<u32> {
    let engine = Engine::start(ToyBackend::new(VOCAB, 3), EngineConfig::default()).unwrap();
    engine
        .generate(request(prompt, max_tokens, SamplerParams::default(), seed))
        .unwrap()
        .collect()
        .unwrap()
        .0
}

/// Events of one generation with the time they arrived.
fn timed(generation: moe_engine::Generation) -> mpsc::Receiver<(Instant, Event)> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        while let Some(event) = generation.recv() {
            let end = matches!(event, Event::End(_));
            if tx.send((Instant::now(), event)).is_err() || end {
                break;
            }
        }
    });
    rx
}

fn split(events: &[(Instant, Event)]) -> (Vec<u32>, Summary) {
    let tokens = events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::Token { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let summary = events
        .iter()
        .find_map(|(_, e)| match e {
            Event::End(s) => Some(s.clone()),
            _ => None,
        })
        .expect("an end event");
    (tokens, summary)
}

#[test]
fn a_writing_conversation_gets_tokens_while_a_long_prompt_is_read() {
    let engine = slow_engine(64, Policy::Off);
    let writer_prompt = prompt(1, 12);
    let reader_prompt = prompt(2, 2000);
    let writer = timed(
        engine
            .generate(request(&writer_prompt, 400, SamplerParams::default(), 5))
            .unwrap(),
    );
    // Let the writer start writing first.
    let first = writer.recv().unwrap();
    assert!(matches!(first.1, Event::Prompt { .. }));
    let mut writer_events = vec![first];
    loop {
        let event = writer.recv().unwrap();
        let token = matches!(event.1, Event::Token { .. });
        writer_events.push(event);
        if token {
            break;
        }
    }
    let reader = timed(
        engine
            .generate(request(&reader_prompt, 8, SamplerParams::default(), 6))
            .unwrap(),
    );
    let reader_events: Vec<_> = reader.iter().collect();
    writer_events.extend(writer.iter());
    let (reader_tokens, reader_summary) = split(&reader_events);
    let (writer_tokens, writer_summary) = split(&writer_events);
    assert_eq!(reader_summary.finish, Finish::Length);
    assert_eq!(writer_summary.finish, Finish::Length);
    // When the reader's prompt was in.
    let read_at = reader_events
        .iter()
        .find_map(|(at, e)| match e {
            Event::Prompt { processed, .. } if *processed == 1999 => Some(*at),
            _ => None,
        })
        .expect("progress up to the end of the prompt");
    let started_at = reader_events[0].0;
    let during = writer_events
        .iter()
        .filter(|(at, e)| matches!(e, Event::Token { .. }) && *at > started_at && *at < read_at)
        .count();
    let stats = engine.stats();
    println!(
        "writer tokens while the prompt of 2000 was read: {during}; interleaved passes {}, steps {}",
        stats.prefill_interleaved_passes, stats.prefill_steps
    );
    assert!(during >= 10, "{during} tokens while reading");
    assert!(stats.prefill_interleaved_passes >= 10);
    assert_eq!(stats.prefill_chunk, 64);
    assert!(stats.prefill_steps >= 2000 / 64);
    assert_eq!(stats.prefill_aborts, 0);
    assert_eq!(stats.first_tokens, 2);
    assert!(writer_summary.first_token_time.is_some());
    // Both as if alone.
    assert_eq!(writer_tokens, alone(&writer_prompt, 400, 5));
    assert_eq!(reader_tokens, alone(&reader_prompt, 8, 6));
    let json = stats.to_json();
    assert!(
        json["prefill"]["interleaved_write_passes"]
            .as_u64()
            .unwrap()
            >= 10
    );
    assert!(json["prefill"]["tokens_per_s"].as_f64().unwrap() > 0.0);
    assert!(json["first_token"]["mean_s"].as_f64().is_some());
}

#[test]
fn a_short_prompt_is_not_held_up_by_a_long_one() {
    let engine = slow_engine(64, Policy::Gate);
    let long = prompt(3, 3000);
    let short = prompt(4, 20);
    let reader = timed(
        engine
            .generate(request(&long, 4, SamplerParams::default(), 1))
            .unwrap(),
    );
    // Wait until the long prompt is being read.
    loop {
        let (_, event) = reader.recv().unwrap();
        if let Event::Prompt { processed, .. } = event
            && processed > 0
        {
            break;
        }
    }
    let quick = engine
        .generate(request(&short, 3, SamplerParams::default(), 2))
        .unwrap()
        .collect()
        .unwrap();
    let quick_done = Instant::now();
    let rest: Vec<_> = reader.iter().collect();
    let long_first_token = rest
        .iter()
        .find_map(|(at, e)| matches!(e, Event::Token { .. }).then_some(*at))
        .expect("the long prompt writes");
    assert!(
        quick_done < long_first_token,
        "the short request waited for the long prompt"
    );
    assert_eq!(quick.0, alone(&short, 3, 2));
    assert_eq!(split(&rest).0, alone(&long, 4, 1));
    let summary = &quick.1;
    assert!(summary.first_token_time.unwrap() < Duration::from_secs(5));
}

#[test]
fn a_cancelled_prompt_keeps_what_was_read_and_continues_alike() {
    for chunk in [64, 100] {
        let engine = slow_engine(chunk, Policy::Gate);
        let long = prompt(5, 1500);
        let generation = engine
            .generate(request(&long, 12, SamplerParams::default(), 9))
            .unwrap();
        // Cancel once a few chunks are in.
        loop {
            match generation.recv().unwrap() {
                Event::Prompt { processed, .. } if processed as usize >= 4 * chunk => break,
                Event::Prompt { .. } => {}
                other => panic!("unexpected event {other:?}"),
            }
        }
        generation.cancel();
        let summary = loop {
            if let Event::End(summary) = generation.recv().unwrap() {
                break summary;
            }
        };
        assert_eq!(summary.finish, Finish::Cancelled);
        let stats = engine.stats();
        assert_eq!(stats.prefill_aborts, 1);
        assert_eq!(stats.held, 1);
        let kept = stats.held_tokens;
        assert!(
            kept >= 4 * chunk as u64 && kept < 1499,
            "{kept} tokens kept"
        );
        // The same request again continues from there and writes the same tokens.
        let (tokens, again) = engine
            .generate(request(&long, 12, SamplerParams::default(), 9))
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(u64::from(again.cached_tokens), kept);
        assert_eq!(tokens, alone(&long, 12, 9), "chunk {chunk}");
    }
}

#[test]
fn the_chunk_comes_from_the_configuration_or_the_backend() {
    let engine = Engine::start(ToyBackend::new(VOCAB, 0), EngineConfig::default()).unwrap();
    assert_eq!(engine.prefill_chunk(), moe_core::DEFAULT_PREFILL_CHUNK);
    let engine = Engine::start(
        ToyBackend::new(VOCAB, 0),
        EngineConfig {
            prefill_chunk: 7,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(engine.prefill_chunk(), 7);
    let p = prompt(6, 50);
    let (tokens, _) = engine
        .generate(request(&p, 5, SamplerParams::default(), 3))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(tokens, alone(&p, 5, 3));
    // 49 prompt rows in chunks of 7.
    let stats = engine.stats();
    assert_eq!((stats.prefill_steps, stats.prefill_rows), (7, 49));
}
