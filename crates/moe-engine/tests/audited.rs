//! The engine as `moe serve` runs it: with the audit on, which ends the process at the first
//! error of the backend. The switch holds for the whole process, so these tests have their own.

use std::time::{Duration, Instant};

use moe_engine::toy::ToyBackend;
use moe_engine::{Engine, EngineConfig, Event, Finish, Policy, Request, SamplerParams};
use moe_server::{GenerateRequest, SamplingParams};

const VOCAB: usize = 50;

fn engine() -> Engine {
    moe_engine::enable_audit();
    let backend = ToyBackend::new(VOCAB, 0).with_pass_delay(Duration::from_micros(200));
    let config = EngineConfig {
        context_length: 65_536,
        draft: Policy::FixedDepth(1),
        prefill_chunk: 64,
        ..EngineConfig::default()
    };
    Engine::start(backend, config).unwrap()
}

fn text(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i * i + seed * 7 + i / 3) % 40)
        .collect()
}

fn ask(prompt: Vec<u32>, max_tokens: u32) -> Request {
    Request {
        sampler: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        ..Request::new(prompt, max_tokens)
    }
}

/// Whoever stops an answer, or ends it with a stop string, goes on where it was: nothing of
/// the conversation is read again.
#[test]
fn a_stopped_answer_keeps_the_conversation() {
    let e = engine();
    let mut talk = text(1, 5000);
    let (answer, _) = e.generate(ask(talk.clone(), 4)).unwrap().collect().unwrap();
    talk.extend(answer);
    // The next turn takes the conversation over and is stopped after a few tokens.
    talk.extend(text(2, 40));
    let running = e.generate(ask(talk.clone(), 20_000)).unwrap();
    let mut said = Vec::new();
    let summary = loop {
        match running.recv().unwrap() {
            Event::Token { id, .. } => {
                said.push(id);
                if said.len() == 5 {
                    running.cancel();
                }
            }
            Event::End(summary) => break summary,
            Event::Prompt { .. } => {}
        }
    };
    assert_eq!(summary.finish, Finish::Cancelled);
    let read = talk.len() as u32 - 1;
    talk.extend(&said[..5]);
    talk.extend(text(3, 40));
    let (tokens, summary) = e.generate(ask(talk.clone(), 8)).unwrap().collect().unwrap();
    assert!(
        summary.cached_tokens >= read,
        "{} of {read} tokens kept",
        summary.cached_tokens
    );
    // And the answer is that of an engine that reads all of it.
    let cold = engine()
        .generate(ask(talk, 8))
        .unwrap()
        .collect()
        .unwrap()
        .0;
    assert_eq!(tokens, cold);
}

/// A client that no longer reads its answer does not hold up the others.
#[test]
fn a_client_that_does_not_read_holds_up_nobody() {
    let e = engine();
    let request = |seed, max_tokens| GenerateRequest {
        model: e.config().model_id.clone(),
        prompt: text(seed, 20),
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(1),
            max_tokens,
            stop: Vec::new(),
        },
        conversation: None,
        logprobs: None,
        grammar: None,
        prediction: Vec::new(),
        copy_texts: Vec::new(),
        opening: None,
        draft: None,
        pass_rule: None,
        background: false,
        urgent: false,
        pictures: Vec::new(),
        mask: None,
    };
    let unread = moe_server::Engine::generate(&e, request(1, 3000)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while e.stats().completed == 0 {
        assert!(
            Instant::now() < deadline,
            "the engine waits for a client that does not read"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(unread);
}

/// `moe serve` with a device profile holds two finished conversations. A chat that is stopped
/// after longer ones goes on without reading its prompt again, and the latest of the longer
/// ones is still there afterwards.
#[test]
fn a_stopped_chat_is_kept_beside_longer_ones() {
    moe_engine::enable_audit();
    let backend = ToyBackend::new(VOCAB, 0).with_pass_delay(Duration::from_micros(200));
    let config = EngineConfig {
        context_length: 65_536,
        max_active: 1,
        max_held: 2,
        prefill_chunk: 10_240,
        ..EngineConfig::default()
    };
    let e = Engine::start(backend, config).unwrap();
    let reused = |prompt: &[u32]| {
        let running = e.generate(ask(prompt.to_vec(), 4)).unwrap();
        running.collect().unwrap().1.cached_tokens
    };
    let (longest, long) = (text(8, 30_000), text(9, 17_967));
    assert_eq!((reused(&longest), reused(&long)), (0, 0));
    let prompt = text(1, 3272);
    let running = e.generate(ask(prompt.clone(), 3000)).unwrap();
    let mut said = 0;
    while said < 12 {
        said += usize::from(matches!(running.recv(), Some(Event::Token { .. })));
    }
    drop(running);
    // The client leaves the thoughts out: the next prompt parts right behind the last one.
    let mut next = prompt.clone();
    next.extend(text(5, 12));
    assert_eq!(reused(&next), 3271);
    assert!(reused(&longest) > 0 || reused(&long) > 0);
}
