//! The engine on the toy backend: no model file needed.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use moe_engine::stage::Stage;
use moe_engine::toy::ToyBackend;
use moe_engine::{
    Engine, EngineConfig, Event, Finish, PassRule, Policy, Priority, Request, SamplerParams,
    SubmitError, Summary,
};

const VOCAB: usize = 50;

fn config(draft: Policy) -> EngineConfig {
    EngineConfig {
        draft,
        ..EngineConfig::default()
    }
}

fn engine(draft: Policy) -> Engine {
    Engine::start(ToyBackend::new(VOCAB, 3), config(draft)).unwrap()
}

fn request(prompt: &[u32], max_tokens: u32, sampler: SamplerParams, seed: u64) -> Request {
    Request {
        prompt: prompt.to_vec(),
        sampler,
        seed: Some(seed),
        max_tokens,
        stop_sequences: Vec::new(),
        logprobs: None,
        prediction: Vec::new(),
        copy_texts: Vec::new(),
        opening: None,
        cache_key: None,
        common: false,
        draft: None,
        pass_rule: None,
        background: false,
        urgent: false,
        pictures: Vec::new(),
        mask: None,
    }
}

fn run(engine: &Engine, request: Request) -> (Vec<u32>, Summary) {
    engine.generate(request).unwrap().collect().unwrap()
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) >> 7) % VOCAB as u32)
        .collect()
}

fn samplers() -> Vec<SamplerParams> {
    vec![
        SamplerParams::greedy(),
        SamplerParams::default(),
        SamplerParams::temperature(0.7),
        SamplerParams {
            temperature: 1.3,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            logit_bias: Vec::new(),
        },
    ]
}

#[test]
fn same_seed_gives_the_same_tokens_and_another_seed_does_not() {
    let p = prompt(1, 12);
    let a = run(
        &engine(Policy::Gate),
        request(&p, 60, SamplerParams::default(), 7),
    );
    let b = run(
        &engine(Policy::Gate),
        request(&p, 60, SamplerParams::default(), 7),
    );
    let c = run(
        &engine(Policy::Gate),
        request(&p, 60, SamplerParams::default(), 8),
    );
    assert_eq!(a.0.len(), 60);
    assert_eq!(a.0, b.0);
    assert_ne!(a.0, c.0);
    assert_eq!(a.1.finish, Finish::Length);
    assert_eq!(a.1.seed, 7);
    assert_eq!(a.1.prompt_tokens, 12);
    assert_eq!(a.1.completion_tokens, 60);
}

#[test]
fn drafts_never_change_the_output() {
    let policies = [
        Policy::Gate,
        Policy::All,
        Policy::OneOrTwo,
        Policy::FixedDepth(1),
        Policy::FixedDepth(3),
        Policy::FixedDepth(8),
    ];
    let mut accepted = 0;
    let mut discarded = 0;
    for (case, sampler) in samplers().into_iter().enumerate() {
        let p = prompt(case as u32 + 3, 9 + case * 5);
        let plain_engine = engine(Policy::Off);
        let plain = run(&plain_engine, request(&p, 120, sampler.clone(), 42));
        let stats = plain_engine.stats();
        assert_eq!(stats.passes, 120);
        assert_eq!(stats.draft_rows, 0);
        for policy in policies {
            for (lookup, mtp) in [(true, true), (true, false), (false, true)] {
                // A perfect draft head for greedy decoding; a poor one when sampling, so that
                // drafts are also thrown away.
                let error = if sampler.temperature == 0.0 { 0.0 } else { 1.5 };
                let drafting = Engine::start(
                    ToyBackend::new(VOCAB, 3).with_mtp_error(error),
                    EngineConfig {
                        draft: policy,
                        lookup,
                        mtp,
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                let drafted = run(&drafting, request(&p, 120, sampler.clone(), 42));
                assert_eq!(
                    drafted.0, plain.0,
                    "sampler {case}, {policy:?}, lookup {lookup}, mtp {mtp}"
                );
                assert_eq!(drafted.1.finish, plain.1.finish);
                let stats = drafting.stats();
                assert_eq!(stats.completion_tokens, 120);
                assert_eq!(stats.rows, stats.mandatory_rows + stats.draft_rows);
                accepted += stats.accepted_draft_rows;
                discarded += stats.discarded_rows;
                if policy != Policy::Gate && mtp {
                    assert!(stats.draft_rows > 0, "{policy:?} computed no draft rows");
                }
                if sampler.temperature == 0.0 && mtp && policy == Policy::FixedDepth(3) {
                    // The toy MTP block drafts the greedy continuation: every draft is right.
                    assert!(stats.passes <= 40, "{} passes", stats.passes);
                    assert!(stats.sources[0].accepted > 60);
                }
            }
        }
    }
    // The comparison only means something if drafts were both taken and thrown away.
    assert!(accepted > 500, "{accepted} accepted draft rows");
    assert!(discarded > 500, "{discarded} discarded rows");
}

#[test]
fn a_prediction_speeds_up_and_never_changes_the_output() {
    let p = prompt(8, 30);
    for sampler in samplers() {
        let plain_engine = engine(Policy::Off);
        let (plain, _) = run(&plain_engine, request(&p, 150, sampler.clone(), 77));
        // Right, partly wrong, completely wrong, too short, with tokens outside the vocabulary.
        let mut partly = plain.clone();
        for token in partly.iter_mut().skip(20).step_by(23) {
            *token = (*token + 1) % VOCAB as u32;
        }
        let wrong: Vec<u32> = plain.iter().map(|t| (t + 7) % VOCAB as u32).collect();
        let mut outside = plain.clone();
        outside[40] = 1_000_000;
        let predictions = [plain.clone(), partly, wrong, plain[..60].to_vec(), outside];
        for (case, prediction) in predictions.iter().enumerate() {
            for policy in [Policy::Gate, Policy::FixedDepth(5), Policy::All] {
                let e = Engine::start(
                    ToyBackend::new(VOCAB, 0),
                    EngineConfig {
                        draft: policy,
                        lookup: false,
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                let mut predicted = request(&p, 150, sampler.clone(), 77);
                predicted.prediction = prediction.clone();
                let (tokens, _) = run(&e, predicted);
                assert_eq!(tokens, plain, "prediction {case}, {policy:?}");
                let stats = e.stats();
                let source = stats.sources.last().unwrap();
                assert_eq!(source.name, "prediction");
                // The gate decides from measured pass times; only fixed policies are counted.
                assert_eq!(stats.passes + stats.accepted_draft_rows, 150);
                match (case, policy) {
                    (2, _) => assert_eq!(source.accepted, 0),
                    (_, Policy::Gate) => {}
                    (0, _) => assert!(stats.passes <= 40, "{} passes", stats.passes),
                    _ => assert!(source.accepted > 30, "{} accepted", source.accepted),
                }
            }
        }
    }
}

#[test]
fn conversations_at_the_same_time_give_the_same_tokens_as_alone() {
    for policy in [Policy::Off, Policy::Gate, Policy::FixedDepth(2)] {
        let requests: Vec<Request> = (0..5)
            .map(|i| {
                request(
                    &prompt(i + 20, 6 + i as usize * 40),
                    30 + i * 9,
                    samplers()[i as usize % 4].clone(),
                    u64::from(i) + 100,
                )
            })
            .collect();
        let alone: Vec<Vec<u32>> = requests
            .iter()
            .map(|r| run(&engine(policy), r.clone()).0)
            .collect();
        let shared = engine(policy);
        let running: Vec<_> = requests
            .iter()
            .map(|r| shared.generate(r.clone()).unwrap())
            .collect();
        for (generation, alone) in running.into_iter().zip(&alone) {
            let (tokens, summary) = generation.collect().unwrap();
            assert_eq!(&tokens, alone, "{policy:?}");
            assert_eq!(summary.finish, Finish::Length);
        }
        let stats = shared.stats();
        assert_eq!(stats.completed, 5);
        if policy == Policy::Off {
            // 30 + 39 + 48 + 57 + 66 = 240 tokens; with shared passes far fewer passes.
            assert_eq!(stats.rows, 240);
            assert!(stats.passes < 160, "{} passes", stats.passes);
        }
    }
}

#[test]
fn a_shared_prefix_is_not_read_again() {
    let backend = ToyBackend::new(VOCAB, 3);
    let counters = backend.counters();
    let held = Engine::start(backend, config(Policy::Gate)).unwrap();
    let first_prompt = prompt(5, 150);
    let (first, summary) = run(
        &held,
        request(&first_prompt, 30, SamplerParams::default(), 1),
    );
    assert_eq!(summary.cached_tokens, 0);
    assert_eq!(counters.rows_without_logits.load(Ordering::Relaxed), 149);

    // The next turn: the old prompt, the answer, a new message.
    let mut second_prompt = first_prompt.clone();
    second_prompt.extend_from_slice(&first);
    second_prompt.extend_from_slice(&[7, 8, 9, 10]);
    let (second, summary) = run(
        &held,
        request(&second_prompt, 30, SamplerParams::default(), 2),
    );
    // Everything but the last generated token was committed.
    assert_eq!(summary.cached_tokens, 150 + 30 - 1);
    assert_eq!(summary.prompt_tokens, 184);
    assert_eq!(counters.rollbacks.load(Ordering::Relaxed), 0);
    let fresh = run(
        &engine(Policy::Gate),
        request(&second_prompt, 30, SamplerParams::default(), 2),
    );
    assert_eq!(second, fresh.0);
    assert_eq!(fresh.1.cached_tokens, 0);

    // A prompt that leaves the held conversation in the middle of the first answer: back to
    // the checkpoint at the end of the first prompt.
    let mut third_prompt = first_prompt.clone();
    third_prompt.extend_from_slice(&first[..5]);
    third_prompt.extend_from_slice(&[1, 2, 3]);
    let (third, summary) = run(
        &held,
        request(&third_prompt, 30, SamplerParams::default(), 3),
    );
    // Without a cache key the held conversation is not rolled back (its owner may continue
    // it): the common part is copied into a new conversation.
    assert_eq!(summary.cached_tokens, 149);
    assert_eq!(counters.rollbacks.load(Ordering::Relaxed), 0);
    assert_eq!(counters.forks.load(Ordering::Relaxed), 1);
    let fresh = run(
        &engine(Policy::Gate),
        request(&third_prompt, 30, SamplerParams::default(), 3),
    );
    assert_eq!(third, fresh.0);

    // The same prompt again: only its last token is fed again.
    let (again, summary) = run(
        &held,
        request(&third_prompt, 30, SamplerParams::default(), 3),
    );
    assert_eq!(again, third);
    assert_eq!(summary.cached_tokens, third_prompt.len() as u32 - 1);

    // Something unrelated opens a new conversation and leaves the old one alone.
    let other = prompt(9, 40);
    let (_, summary) = run(&held, request(&other, 5, SamplerParams::default(), 4));
    assert_eq!(summary.cached_tokens, 0);
    // The repeated prompt was copied too (its first copy may still be continued by its
    // owner): four conversations are held.
    let stats = held.stats();
    assert_eq!(stats.held, 4);
    assert_eq!(
        stats.cached_tokens,
        179 + 149 + third_prompt.len() as u64 - 1
    );
    assert_eq!(stats.requests, 5);
    assert_eq!((stats.cache_hits, stats.forks, stats.rollbacks), (3, 2, 0));

    // The first conversation kept its whole state through all of this.
    let mut fourth_prompt = second_prompt.clone();
    fourth_prompt.extend_from_slice(&second);
    fourth_prompt.extend_from_slice(&[4, 4]);
    let (_, summary) = run(
        &held,
        request(&fourth_prompt, 5, SamplerParams::default(), 5),
    );
    assert_eq!(summary.cached_tokens as usize, 184 + 30 - 1);
}

#[test]
fn held_conversations_are_limited() {
    let held = Engine::start(
        ToyBackend::new(VOCAB, 0),
        EngineConfig {
            max_held: 2,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    for i in 0..6 {
        run(
            &held,
            request(&prompt(i + 50, 30), 4, SamplerParams::greedy(), 1),
        );
    }
    assert_eq!(held.stats().held, 2);
    // The most recent one is still there, the first one is gone.
    let (_, summary) = run(
        &held,
        request(&prompt(55, 30), 4, SamplerParams::greedy(), 1),
    );
    assert_eq!(summary.cached_tokens, 29);
    let (_, summary) = run(
        &held,
        request(&prompt(50, 30), 4, SamplerParams::greedy(), 1),
    );
    assert_eq!(summary.cached_tokens, 0);
}

#[test]
fn prompt_progress_is_reported_per_chunk() {
    let backend = ToyBackend::new(VOCAB, 0);
    let counters = backend.counters();
    let chunked = Engine::start(
        backend,
        EngineConfig {
            prefill_chunk: 64,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let generation = chunked
        .generate(request(&prompt(2, 200), 3, SamplerParams::greedy(), 1))
        .unwrap();
    let mut progress = Vec::new();
    let mut tokens = 0;
    while let Some(event) = generation.recv() {
        match event {
            Event::Prompt {
                processed,
                total,
                cached,
            } => {
                assert_eq!(tokens, 0, "progress after the first token");
                assert_eq!((total, cached), (200, 0));
                progress.push(processed);
            }
            Event::Token { .. } => tokens += 1,
            Event::End(summary) => {
                assert_eq!(summary.finish, Finish::Length);
                break;
            }
        }
    }
    assert_eq!(progress, [0, 64, 128, 192, 199]);
    assert_eq!(tokens, 3);
    assert_eq!(counters.rows_without_logits.load(Ordering::Relaxed), 199);
    let stats = chunked.stats();
    assert_eq!((stats.prefill_passes, stats.prefill_rows), (4, 199));
}

#[test]
fn stop_rules_end_the_generation_where_they_should() {
    let p = prompt(11, 10);
    let (free, _) = run(
        &engine(Policy::Off),
        request(&p, 50, SamplerParams::default(), 5),
    );

    // End token: the first token that did not occur before position 10.
    let (cut, &eos) = free
        .iter()
        .enumerate()
        .skip(10)
        .find(|(i, t)| !free[..*i].contains(t))
        .expect("a token that occurs first after position 10");
    for policy in [Policy::Off, Policy::Gate, Policy::FixedDepth(4)] {
        let with_eos = Engine::start(
            ToyBackend::new(VOCAB, 3),
            EngineConfig {
                eos: vec![eos],
                draft: policy,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, summary) = run(&with_eos, request(&p, 50, SamplerParams::default(), 5));
        assert_eq!(tokens, free[..=cut], "{policy:?}");
        assert_eq!(summary.finish, Finish::Eos);

        // Stop sequence of two tokens.
        let mut stopping = request(&p, 50, SamplerParams::default(), 5);
        stopping.stop_sequences = vec![vec![49, 49, 49], free[cut - 1..=cut].to_vec()];
        let first_hit = (1..free.len())
            .find(|&i| free[i - 1..=i] == free[cut - 1..=cut])
            .unwrap();
        let (tokens, summary) = run(&engine(policy), stopping);
        assert_eq!(tokens, free[..=first_hit], "{policy:?}");
        assert_eq!(summary.finish, Finish::StopSequence(1));

        // Length.
        let (tokens, summary) = run(
            &engine(policy),
            request(&p, 17, SamplerParams::default(), 5),
        );
        assert_eq!(tokens, free[..17]);
        assert_eq!(summary.finish, Finish::Length);
    }

    // Nothing to write.
    let (tokens, summary) = run(
        &engine(Policy::Gate),
        request(&p, 0, SamplerParams::default(), 5),
    );
    assert!(tokens.is_empty());
    assert_eq!(summary.finish, Finish::Length);
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn cancelling_stops_the_work_and_keeps_the_engine_usable() {
    let backend = ToyBackend::new(VOCAB, 0).with_pass_delay(Duration::from_millis(2));
    let counters = backend.counters();
    let slow = Engine::start(backend, config(Policy::Off)).unwrap();

    // Cancel while writing.
    let generation = slow
        .generate(request(&prompt(1, 8), 20_000, SamplerParams::default(), 1))
        .unwrap();
    let (mut seen, mut at_cancel) = (0, 0);
    let summary = loop {
        match generation
            .recv()
            .expect("the generation ends with an event")
        {
            Event::Token { .. } => {
                seen += 1;
                if seen == 5 {
                    generation.cancel();
                    // Of the engine: this thread may hear of the fifth token late.
                    at_cancel = counters.passes.load(Ordering::Relaxed);
                }
            }
            Event::End(summary) => break summary,
            Event::Prompt { .. } => {}
        }
    };
    assert_eq!(summary.finish, Finish::Cancelled);
    // The pass that is under way ends, and one more may have begun meanwhile.
    let passes = counters.passes.load(Ordering::Relaxed) - at_cancel;
    assert!(passes <= 2, "{passes} passes after cancelling");

    // Cancel while reading: the prompt is long, the handle is dropped at once.
    let long = prompt(3, 20_000);
    let generation = slow
        .generate(request(&long, 10, SamplerParams::default(), 1))
        .unwrap();
    assert!(matches!(generation.recv(), Some(Event::Prompt { .. })));
    // Cancel once two chunks are read, so that a resuming point exists (the prompt is
    // read step by step; a handle dropped before the first step leaves nothing to keep).
    wait_until("two chunks of the prompt to be read", || {
        slow.stats().prefill_rows >= 128
    });
    drop(generation);
    wait_until("the cancelled prompt to leave", || {
        slow.stats().cancelled == 2
    });
    let stats = slow.stats();
    assert_eq!(stats.active, 0);
    assert!(
        stats.prefill_rows < 19_999,
        "the whole prompt was read after the cancellation"
    );
    let passes = counters.passes.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(
        counters.passes.load(Ordering::Relaxed),
        passes,
        "work after cancellation"
    );

    // The engine still answers, and the half-read prompt is reused.
    let (tokens, summary) = run(&slow, request(&long, 4, SamplerParams::default(), 1));
    assert_eq!(tokens.len(), 4);
    assert!(summary.cached_tokens > 0);
    let fresh = run(
        &engine(Policy::Off),
        request(&long, 4, SamplerParams::default(), 1),
    );
    assert_eq!(tokens, fresh.0);
}

#[test]
fn a_failing_backend_ends_the_generation_with_an_error() {
    let failing = Engine::start(
        ToyBackend::new(VOCAB, 0).failing_after(6),
        config(Policy::Off),
    )
    .unwrap();
    let (tokens, summary) = run(
        &failing,
        request(&prompt(1, 8), 50, SamplerParams::default(), 1),
    );
    // One reading pass, five writing passes, then the failure.
    assert_eq!(tokens.len(), 5);
    assert!(
        matches!(&summary.finish, Finish::Error(message) if message.contains("injected failure")),
        "{:?}",
        summary.finish
    );
    let stats = failing.stats();
    assert_eq!((stats.failed, stats.active, stats.held), (1, 0, 0));
}

#[test]
fn invalid_requests_are_refused_before_they_start() {
    let e = engine(Policy::Gate);
    let invalid = |r: Request| match e.generate(r) {
        Err(SubmitError::Invalid(message)) => message,
        other => panic!("expected an invalid request, got {other:?}"),
    };
    assert!(invalid(request(&[], 5, SamplerParams::default(), 1)).contains("empty"));
    assert!(invalid(request(&[1, 50], 5, SamplerParams::default(), 1)).contains("vocabulary"));
    assert!(!invalid(request(&[1], 5, SamplerParams::temperature(-1.0), 1)).is_empty());
    assert!(!invalid(request(&[1], 5, SamplerParams::temperature(f32::NAN), 1)).is_empty());
    let bad_top_p = SamplerParams {
        top_p: 0.0,
        ..SamplerParams::default()
    };
    assert!(!invalid(request(&[1], 5, bad_top_p, 1)).is_empty());
    let mut bad_stop = request(&[1], 5, SamplerParams::default(), 1);
    bad_stop.stop_sequences = vec![vec![3, 99]];
    assert!(invalid(bad_stop).contains("vocabulary"));

    let small = Engine::start(
        ToyBackend::new(VOCAB, 0),
        EngineConfig {
            context_length: 16,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    assert!(matches!(
        small.generate(request(&prompt(1, 16), 5, SamplerParams::default(), 1)),
        Err(SubmitError::Invalid(_))
    ));
    // The context caps the number of new tokens.
    let (tokens, summary) = run(
        &small,
        request(&prompt(1, 10), 500, SamplerParams::default(), 1),
    );
    assert_eq!(tokens.len(), 6);
    assert_eq!(summary.finish, Finish::Length);
    assert_eq!(e.stats().requests, 0);
}

#[test]
fn the_engine_chooses_and_reports_a_seed() {
    let e = engine(Policy::Gate);
    let mut unseeded = request(&prompt(4, 10), 40, SamplerParams::default(), 0);
    unseeded.seed = None;
    let (first, summary) = run(&e, unseeded.clone());
    let (second, other) = run(&e, unseeded.clone());
    assert_ne!(summary.seed, other.seed);
    assert!(summary.seed < 1 << 53 && other.seed < 1 << 53);
    assert_ne!(first, second);
    let stats = e.stats();
    assert_eq!(stats.seeds_chosen, 2);
    assert_eq!(stats.last_seed, Some(other.seed));
    // The reported seed reproduces the output.
    let mut seeded = unseeded;
    seeded.seed = Some(summary.seed);
    assert_eq!(run(&engine(Policy::Off), seeded).0, first);
}

#[test]
fn logprobs_are_those_of_the_model_distribution() {
    let p = prompt(6, 10);
    let mut outputs = Vec::new();
    for policy in [Policy::Off, Policy::FixedDepth(3), Policy::All] {
        let e = engine(policy);
        let mut wanted = request(&p, 25, SamplerParams::temperature(0.5), 9);
        wanted.logprobs = Some(3);
        let generation = e.generate(wanted).unwrap();
        let mut context = p.clone();
        let mut seen = Vec::new();
        while let Some(event) = generation.recv() {
            match event {
                Event::Token { id, logprob } => {
                    let logprob = logprob.expect("a log probability for every token");
                    // Softmax of the raw logits: independent of temperature and filters.
                    let logits = ToyBackend::logits_after(VOCAB, &context);
                    let sum: f64 = logits.iter().map(|&l| f64::from(l).exp()).sum();
                    let expected = f64::from(logits[id as usize]) - sum.ln();
                    assert!((f64::from(logprob.logprob) - expected).abs() < 1e-4);
                    assert_eq!(logprob.top.len(), 3);
                    assert!(logprob.top[0].1 >= logprob.top[1].1);
                    assert!(logprob.top[0].1 >= logprob.logprob);
                    context.push(id);
                    seen.push((id, logprob));
                }
                Event::End(_) => break,
                Event::Prompt { .. } => {}
            }
        }
        assert_eq!(seen.len(), 25);
        outputs.push(seen);
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[0], outputs[2]);
}

#[test]
fn counters_as_json() {
    let e = engine(Policy::FixedDepth(2));
    run(&e, request(&prompt(1, 20), 30, SamplerParams::greedy(), 3));
    let json = e.stats().to_json();
    assert_eq!(json["requests"], 1);
    assert_eq!(json["completed"], 1);
    assert_eq!(json["completion_tokens"], 30);
    assert_eq!(json["prompt_tokens"], 20);
    assert_eq!(json["last_seed"], 3);
    assert_eq!(json["draft_sources"][0]["name"], "model");
    assert_eq!(json["draft_sources"][1]["name"], "lookup");
    assert!(
        json["draft_sources"][0]["accepted_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(json["passes"].as_u64().unwrap() < 30);
    assert!(json["pass_seconds"].as_f64().unwrap() > 0.0);
}

#[test]
fn shutting_down_ends_running_generations() {
    let e = Engine::start(
        ToyBackend::new(VOCAB, 0).with_pass_delay(Duration::from_millis(2)),
        config(Policy::Off),
    )
    .unwrap();
    let generation = e
        .generate(request(&prompt(1, 8), 20_000, SamplerParams::default(), 1))
        .unwrap();
    assert!(matches!(generation.recv(), Some(Event::Prompt { .. })));
    e.shutdown();
    let (_, summary) = generation.collect().unwrap();
    assert!(matches!(summary.finish, Finish::Error(_)));
    assert!(matches!(
        e.generate(request(&[1], 1, SamplerParams::default(), 1)),
        Err(SubmitError::Stopped)
    ));
}

fn keyed(mut request: Request, key: u64) -> Request {
    request.cache_key = Some(key);
    request
}

/// The next turn the way the engine sees it: the previous prompt, the answer, a new message.
fn next_turn(prompt: &[u32], answer: &[u32], message: &[u32]) -> Vec<u32> {
    let mut next = prompt.to_vec();
    next.extend_from_slice(answer);
    next.extend_from_slice(message);
    next
}

/// Two chats that share a long system text, alternating, with and without cache keys: each
/// keeps its own state, and every turn reuses everything but the last generated token.
#[test]
fn two_chats_with_the_same_system_text_keep_their_cache() {
    let system = prompt(77, 100);
    for keys in [false, true] {
        let held = Engine::start(ToyBackend::new(VOCAB, 3), config(Policy::Gate)).unwrap();
        let mut chats: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
        for (turn, chat) in [0usize, 1, 0, 1, 0, 1].into_iter().enumerate() {
            let message = [10 + chat as u32, 20 + turn as u32, 30, 31];
            let prompt = match chats.get(chat) {
                Some((last_prompt, last_answer)) => next_turn(last_prompt, last_answer, &message),
                None => next_turn(&system, &[], &message),
            };
            let mut request = request(&prompt, 12, SamplerParams::default(), turn as u64);
            if keys {
                request = keyed(request, 1000 + chat as u64);
            }
            let (answer, summary) = run(&held, request.clone());
            // Same tokens as a fresh engine.
            let fresh = run(&engine(Policy::Gate), request);
            assert_eq!(answer, fresh.0, "keys {keys}, turn {turn}");
            let expected = match chats.get(chat) {
                Some((last_prompt, last_answer)) => last_prompt.len() + last_answer.len() - 1,
                // The first chat reads everything; the second one starts from a copy of the
                // first at its last checkpoint inside the system text (a chunk boundary).
                None if chat == 0 => 0,
                None => 64,
            };
            assert_eq!(
                summary.cached_tokens as usize, expected,
                "keys {keys}, turn {turn}"
            );
            if chat < chats.len() {
                chats[chat] = (prompt, answer);
            } else {
                chats.push((prompt, answer));
            }
        }
        let stats = held.stats();
        assert_eq!(stats.forks, 1, "keys {keys}");
        assert_eq!(stats.rollbacks, 0, "keys {keys}");
        assert_eq!(stats.held, 2, "keys {keys}");
        assert_eq!(stats.cache_hits, 5, "keys {keys}");
        assert_eq!(stats.keyed_hits, if keys { 4 } else { 0 }, "keys {keys}");
    }
}

/// The same key with a prompt that leaves the held conversation (an edited turn, or another
/// chat under the same `user`): the common part is copied, the held one stays. Only a backend
/// that cannot copy rolls the conversation of the same key back in place; one of another key
/// is never taken.
#[test]
fn the_same_key_copies_and_rolls_back_only_without_fork() {
    for failing in [false, true] {
        let backend = if failing {
            ToyBackend::new(VOCAB, 3).with_failing_fork()
        } else {
            ToyBackend::new(VOCAB, 3)
        };
        let counters = backend.counters();
        let held = Engine::start(backend, config(Policy::Gate)).unwrap();
        let first_prompt = prompt(6, 150);
        let (first, _) = run(
            &held,
            keyed(request(&first_prompt, 20, SamplerParams::default(), 1), 9),
        );
        let edited = next_turn(&first_prompt, &first[..3], &[5, 5]);
        let (again, summary) = run(
            &held,
            keyed(request(&edited, 20, SamplerParams::default(), 2), 9),
        );
        assert_eq!(summary.cached_tokens, 149, "failing fork {failing}");
        let fresh = run(
            &engine(Policy::Gate),
            request(&edited, 20, SamplerParams::default(), 2),
        );
        assert_eq!(again, fresh.0);
        let stats = held.stats();
        if failing {
            assert_eq!(counters.rollbacks.load(Ordering::Relaxed), 1);
            assert_eq!(
                (
                    stats.held,
                    stats.keyed_hits,
                    stats.rollbacks,
                    stats.fork_errors
                ),
                (1, 1, 1, 1)
            );
            // Another key finds nothing it may take: it reads from the start.
            let (_, summary) = run(
                &held,
                keyed(request(&edited, 5, SamplerParams::default(), 3), 10),
            );
            assert_eq!(summary.cached_tokens, 0);
        } else {
            assert_eq!(counters.rollbacks.load(Ordering::Relaxed), 0);
            assert_eq!(counters.forks.load(Ordering::Relaxed), 1);
            assert_eq!((stats.held, stats.keyed_hits, stats.forks), (2, 1, 1));
        }
    }
}

/// A held conversation under another key is never taken over, even if the new prompt
/// continues all of it: it is copied, and its owner finds it unchanged.
#[test]
fn a_conversation_of_another_key_is_copied_not_taken() {
    let held = Engine::start(ToyBackend::new(VOCAB, 3), config(Policy::Off)).unwrap();
    let base = prompt(8, 90);
    let (answer, _) = run(
        &held,
        keyed(request(&base, 10, SamplerParams::default(), 1), 1),
    );
    let theirs = next_turn(&base, &answer, &[3, 3, 3]);
    let (_, summary) = run(
        &held,
        keyed(request(&theirs, 10, SamplerParams::default(), 2), 2),
    );
    assert_eq!(summary.cached_tokens as usize, 90 + 10 - 1);
    let mine = next_turn(&base, &answer, &[4, 4, 4]);
    let (_, summary) = run(
        &held,
        keyed(request(&mine, 10, SamplerParams::default(), 3), 1),
    );
    assert_eq!(summary.cached_tokens as usize, 90 + 10 - 1);
    let stats = held.stats();
    assert_eq!((stats.forks, stats.keyed_hits, stats.held), (1, 1, 2));
}

/// Over the limit the least valuable idle conversation goes: a long one outlives a short one
/// that was used later. Nothing is dropped for being idle.
#[test]
fn eviction_weighs_size_against_age_and_never_happens_in_idle_time() {
    let held = Engine::start(
        ToyBackend::new(VOCAB, 0),
        EngineConfig {
            max_held: 2,
            ..config(Policy::Off)
        },
    )
    .unwrap();
    let long = prompt(60, 300);
    let short_a = prompt(61, 20);
    let short_b = prompt(62, 20);
    for p in [&long, &short_a, &short_b] {
        run(&held, request(p, 4, SamplerParams::greedy(), 1));
    }
    let stats = held.stats();
    assert_eq!((stats.held, stats.evictions), (2, 1));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(held.stats().held, 2);
    let (_, summary) = run(&held, request(&long, 4, SamplerParams::greedy(), 1));
    assert_eq!(
        summary.cached_tokens, 299,
        "the long conversation was dropped"
    );
    let (_, summary) = run(&held, request(&short_a, 4, SamplerParams::greedy(), 1));
    assert_eq!(
        summary.cached_tokens, 0,
        "the older short conversation was kept"
    );
}

/// Mean acceptance of the MTP draft rows (source 0) of an engine.
fn mtp_acceptance(engine: &Engine) -> (u64, u64) {
    let stats = engine.stats();
    let source = &stats.sources[0];
    assert_eq!(source.name, "model");
    (source.accepted, source.rows)
}

/// A draft head that matches the model well: drawn with the same keyed noise as the
/// verification it is accepted almost always, also at temperature 1; drawn greedily only when
/// the target happens to draw its most likely token. The output is the same either way.
#[test]
fn coupled_mtp_drafts_are_accepted_far_more_often_when_sampling() {
    let vocab = 64;
    let run_with = |coupled: Option<bool>, sampler: &SamplerParams, seed: u64, p: &[u32]| {
        let engine = Engine::start(
            ToyBackend::new(vocab, 3).with_mtp_error(0.25),
            EngineConfig {
                draft: if coupled.is_some() {
                    Policy::FixedDepth(3)
                } else {
                    Policy::Off
                },
                lookup: false,
                mtp_coupled: coupled.unwrap_or(true),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, _) = run(&engine, request(p, 150, sampler.clone(), seed));
        let counts = if coupled.is_some() {
            mtp_acceptance(&engine)
        } else {
            (0, 0)
        };
        (tokens, counts, engine.stats())
    };
    // A draft head identical to the target: every coupled draft is accepted, also at T 1.0.
    let exact = Engine::start(
        ToyBackend::new(vocab, 3),
        EngineConfig {
            draft: Policy::FixedDepth(3),
            lookup: false,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let p: Vec<u32> = prompt(95, 12).iter().map(|t| t % vocab as u32).collect();
    run(&exact, request(&p, 150, SamplerParams::default(), 1));
    let (accepted, rows) = mtp_acceptance(&exact);
    assert!(rows > 100);
    assert_eq!(accepted, rows, "identical draft head");
    for sampler in [SamplerParams::default(), SamplerParams::greedy()] {
        let mut coupled_total = (0, 0);
        let mut greedy_total = (0, 0);
        for seed in 0..4u64 {
            let p: Vec<u32> = prompt(seed as u32 + 90, 12)
                .iter()
                .map(|t| t % vocab as u32)
                .collect();
            let (plain, _, _) = run_with(None, &sampler, seed, &p);
            let (coupled, counts, stats) = run_with(Some(true), &sampler, seed, &p);
            assert_eq!(coupled, plain, "coupled, seed {seed}");
            assert!(stats.mtp_coupled);
            assert_eq!(stats.mtp_picked_steps, stats.mtp_steps);
            coupled_total = (coupled_total.0 + counts.0, coupled_total.1 + counts.1);
            let (greedy, counts, stats) = run_with(Some(false), &sampler, seed, &p);
            assert_eq!(greedy, plain, "greedy draft, seed {seed}");
            assert_eq!(stats.mtp_picked_steps, 0);
            greedy_total = (greedy_total.0 + counts.0, greedy_total.1 + counts.1);
        }
        let rate = |(accepted, rows): (u64, u64)| accepted as f64 / rows.max(1) as f64;
        eprintln!(
            "toy, MTP error 0.25, temperature {}: coupled {}/{} = {:.3}, greedy {}/{} = {:.3}",
            sampler.temperature,
            coupled_total.0,
            coupled_total.1,
            rate(coupled_total),
            greedy_total.0,
            greedy_total.1,
            rate(greedy_total)
        );
        if sampler.temperature == 0.0 {
            // Greedy decoding: both ways draft the argmax of the draft logits.
            assert_eq!(coupled_total, greedy_total);
            assert!(rate(coupled_total) > 0.2);
        } else {
            assert!(rate(coupled_total) > 0.6, "coupled {coupled_total:?}");
            assert!(rate(greedy_total) < 0.4, "greedy {greedy_total:?}");
            assert!(rate(coupled_total) > 2.0 * rate(greedy_total));
        }
    }
}

/// A pass is announced to the backend only as it will be asked for. With log probabilities it
/// hands out its logits, and one computed ahead without them would be computed for nothing.
#[test]
fn no_pass_is_announced_that_will_ask_for_logits() {
    for (backend_picks, logprobs, announced) in [
        (true, None, true),
        (true, Some(2), false),
        (false, None, false),
    ] {
        let backend = ToyBackend::new(VOCAB, 1);
        let counters = backend.counters();
        let engine = Engine::start(
            backend,
            EngineConfig {
                draft: Policy::FixedDepth(1),
                lookup: false,
                backend_picks,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let mut r = request(&prompt(7, 20), 40, SamplerParams::greedy(), 3);
        r.logprobs = logprobs;
        run(&engine, r);
        let pairs = counters.pairs.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            pairs > 0,
            announced,
            "{backend_picks}, {logprobs:?}: {pairs}"
        );
    }
}

/// Drawing in the backend: without log probabilities no row of logits reaches the engine, and
/// the tokens are those of reading the logits and drawing in the engine (every sampler, every
/// policy).
#[test]
fn the_engine_reads_no_logits_without_logprobs() {
    for (case, sampler) in samplers().into_iter().enumerate() {
        let p = prompt(case as u32 + 40, 20);
        for policy in [
            Policy::Off,
            Policy::Gate,
            Policy::OneOrTwo,
            Policy::FixedDepth(1),
            Policy::FixedDepth(3),
            Policy::All,
        ] {
            let run_with = |backend_picks: bool, logprobs: Option<u32>| {
                let backend = ToyBackend::new(VOCAB, 3).with_mtp_error(0.5);
                let counters = backend.counters();
                let engine = Engine::start(
                    backend,
                    EngineConfig {
                        draft: policy,
                        backend_picks,
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                let mut r = request(&p, 80, sampler.clone(), 3);
                r.logprobs = logprobs;
                let (tokens, _) = run(&engine, r);
                (tokens, engine.stats(), counters)
            };
            let (host, host_stats, _) = run_with(false, None);
            assert_eq!(host_stats.logit_rows_read, host_stats.rows);
            assert_eq!(host_stats.picked_rows, 0);
            let (drawn, stats, counters) = run_with(true, None);
            assert_eq!(drawn, host, "sampler {case}, {policy:?}");
            assert_eq!(stats.logit_rows_read, 0, "sampler {case}, {policy:?}");
            assert_eq!(counters.logit_rows_returned.load(Ordering::Relaxed), 0);
            assert_eq!(stats.picked_rows, stats.rows);
            assert_eq!(counters.rows_drawn.load(Ordering::Relaxed), stats.rows);
            // With log probabilities the rows come back, and the answer is still the same.
            let (with_logprobs, stats, counters) = run_with(true, Some(2));
            assert_eq!(with_logprobs, host);
            assert_eq!(stats.logit_rows_read, stats.rows);
            assert_eq!(
                counters.logit_rows_returned.load(Ordering::Relaxed),
                stats.rows
            );
        }
    }
}

/// The tokens are those of a plain loop that reads the logits and samples them, without the
/// engine: the result before the backend drew tokens itself.
#[test]
fn drawn_tokens_equal_a_plain_sampling_loop() {
    for (case, sampler) in samplers().into_iter().enumerate() {
        let p = prompt(case as u32 + 60, 15);
        let mut context = p.clone();
        let mut expected = Vec::new();
        for _ in 0..50 {
            let logits = ToyBackend::logits_after(VOCAB, &context);
            let position = context.len() as u64;
            let token = moe_sample::sample(&logits, &sampler, 5, position)
                .unwrap()
                .token;
            expected.push(token);
            context.push(token);
        }
        for policy in [Policy::Off, Policy::Gate, Policy::FixedDepth(3)] {
            let (tokens, _) = run(&engine(policy), request(&p, 50, sampler.clone(), 5));
            assert_eq!(tokens, expected, "sampler {case}, {policy:?}");
        }
    }
}

/// A backend that implements only the required methods: the default implementations of
/// `forward_picked` (logits on the host side of the trait), `mtp_draft_with` (greedy) and
/// `fork` (export and import, which the toy does not have) are used.
struct OnlyRequired(ToyBackend);

impl moe_core::Backend for OnlyRequired {
    type Error = moe_engine::toy::ToyError;
    type Checkpoint = usize;

    fn desc(&self) -> &moe_core::ModelDesc {
        self.0.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Self::Error> {
        self.0.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), Self::Error> {
        self.0.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.0.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[moe_core::RowRequest],
        options: &moe_core::PassOptions,
    ) -> Result<moe_core::PassOutput, Self::Error> {
        self.0.forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        self.0.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<usize, Self::Error> {
        self.0.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, checkpoint: &usize) -> Result<(), Self::Error> {
        self.0.rollback(c, checkpoint)
    }
    fn export_state(&self, c: u64) -> Result<moe_core::ConversationState, Self::Error> {
        self.0.export_state(c)
    }
    fn import_state(
        &mut self,
        c: u64,
        state: moe_core::ConversationState,
    ) -> Result<(), Self::Error> {
        self.0.import_state(c, state)
    }
    fn mtp_draft(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
    ) -> Result<moe_core::MtpDraft, Self::Error> {
        self.0.mtp_draft(c, first, steps)
    }
}

#[test]
fn a_backend_with_only_the_required_methods_gives_the_same_tokens() {
    use moe_core::Backend as _;
    for (case, sampler) in samplers().into_iter().enumerate() {
        let p = prompt(case as u32 + 70, 20);
        let native = run(
            &engine(Policy::FixedDepth(2)),
            request(&p, 60, sampler.clone(), 8),
        );
        let backend = ToyBackend::new(VOCAB, 3);
        let counters = backend.counters();
        let plain = Engine::start(OnlyRequired(backend), config(Policy::FixedDepth(2))).unwrap();
        let (tokens, _) = run(&plain, request(&p, 60, sampler.clone(), 8));
        assert_eq!(tokens, native.0, "sampler {case}");
        let stats = plain.stats();
        // The default implementation reads the logits inside the trait, not in the engine.
        assert_eq!(stats.logit_rows_read, 0);
        assert_eq!(stats.picked_rows, stats.rows);
        assert_eq!(
            counters.logit_rows_returned.load(Ordering::Relaxed),
            stats.rows
        );
        // Greedy drafts without probabilities.
        assert!(stats.mtp_steps > 0);
        assert_eq!(stats.mtp_picked_steps, 0);
        // The default fork needs export and import, which the toy lacks: a prompt that leaves a
        // held conversation starts from nothing instead of taking it.
        let mut edited = p[..19].to_vec();
        edited.push((p[19] + 1) % VOCAB as u32);
        let (_, summary) = run(&plain, request(&edited, 4, sampler.clone(), 1));
        assert_eq!(summary.cached_tokens, 0);
        assert_eq!(plain.stats().fork_errors, 1);
    }
    // The defaults are really the trait's: the toy itself overrides them.
    let mut toy = OnlyRequired(ToyBackend::new(VOCAB, 3));
    toy.open(1).unwrap();
    assert!(toy.fork(1, 2, None).is_err());
}

#[test]
fn the_draft_shortlist_reaches_the_backend_and_its_coverage_is_counted() {
    let backend = ToyBackend::new(VOCAB, 3);
    let counters = backend.counters();
    let engine = Engine::start(
        backend,
        EngineConfig {
            shortlist_frequent: vec![1, 2, 3, 2],
            ..config(Policy::Gate)
        },
    )
    .unwrap();
    let p = prompt(80, 30);
    let (tokens, _) = run(&engine, request(&p, 40, SamplerParams::default(), 2));
    let stats = engine.stats();
    let (hits, misses) = stats.shortlist_coverage;
    assert_eq!(hits + misses, tokens.len() as u64);
    // The toy vocabulary is small and the conversation soon repeats itself.
    assert!(hits > misses, "{hits} hits, {misses} misses");
    assert!(stats.shortlists_sent > 0);
    assert_eq!(
        counters.shortlists.load(Ordering::Relaxed),
        stats.shortlists_sent
    );
    let distinct: std::collections::BTreeSet<u32> =
        p.iter().chain(&tokens).copied().chain([1, 2, 3]).collect();
    assert!(counters.shortlist_len.load(Ordering::Relaxed) as usize <= distinct.len());
    assert!(counters.shortlist_len.load(Ordering::Relaxed) >= 3);
}

/// The engine switches a short list off for a conversation whose tokens are missing from it too
/// often, and on again never without cause; the output is the same whatever it does.
#[test]
fn a_short_list_that_misses_too_often_is_switched_off_and_the_output_stays() {
    let p = prompt(80, 30);
    let (plain, _) = run(
        &engine(Policy::Off),
        request(&p, 200, SamplerParams::default(), 2),
    );
    for (max_miss, keep, off) in [(0.0, false, true), (1.0, false, false), (0.0, true, false)] {
        let backend = ToyBackend::new(VOCAB, 3);
        let counters = backend.counters();
        let engine = Engine::start(
            backend,
            EngineConfig {
                shortlist_frequent: vec![1, 2, 3],
                shortlist_max_miss: max_miss,
                shortlist_keep: keep,
                ..config(Policy::Gate)
            },
        )
        .unwrap();
        let (tokens, _) = run(&engine, request(&p, 200, SamplerParams::default(), 2));
        assert_eq!(tokens, plain, "limit {max_miss}");
        let stats = engine.stats();
        let (hits, misses) = stats.shortlist_coverage;
        assert_eq!(hits + misses, 200);
        assert!(misses > 0);
        assert_eq!(stats.shortlists_off > 0, off, "limit {max_miss}: {stats:?}");
        if off {
            // The last list the backend got is the empty one: it drafts from everything.
            assert_eq!(counters.shortlist_len.load(Ordering::Relaxed), 0);
            assert_eq!(stats.shortlists_off, 1);
        } else {
            assert!(counters.shortlist_len.load(Ordering::Relaxed) >= 3);
        }
        assert_eq!(
            counters.shortlists.load(Ordering::Relaxed),
            stats.shortlists_sent + stats.shortlists_off
        );
        let json = stats.to_json();
        assert_eq!(
            json["draft_shortlist"]["switched_off"],
            stats.shortlists_off
        );
        assert!(json["fruitless_passes"].as_u64().is_some());
        assert!(json["draft_sources"][0]["scored_by_claim"].is_array());
    }
}

/// Coupling with the same keyed noise, on synthetic rows: a draft identical to the target
/// always agrees; a disturbed one agrees about as often as the coupling theory says, between
/// (1 - TV) / (1 + TV) and 1 - TV (TV: total variation distance of the two sampling
/// distributions).
#[test]
fn coupled_drawing_agrees_within_the_bounds_of_the_theory() {
    use moe_sample::LogprobSpace;
    let vocab = 64;
    let params = SamplerParams::default();
    let probabilities = |logits: &[f32]| -> Vec<f64> {
        let all = moe_sample::logprobs(logits, &params, 0, vocab, LogprobSpace::Sampling).unwrap();
        let mut p = vec![0.0; vocab];
        for t in all.top {
            p[t.token as usize] = t.logprob.exp();
        }
        p
    };
    for scale in [0.0f32, 0.1, 0.5, 1.0, 2.0] {
        let (mut agree, mut low, mut high) = (0.0, 0.0, 0.0);
        let positions = 3000u64;
        for position in 0..positions {
            let target = ToyBackend::logits_after(vocab, &[position as u32, 7]);
            let noise = ToyBackend::logits_after(vocab, &[position as u32, 8]);
            let draft: Vec<f32> = target
                .iter()
                .zip(&noise)
                .map(|(t, n)| t + scale * n / 4.0)
                .collect();
            let a = moe_sample::sample(&target, &params, 11, position)
                .unwrap()
                .token;
            let b = moe_sample::sample(&draft, &params, 11, position)
                .unwrap()
                .token;
            agree += f64::from(u8::from(a == b));
            let (p, q) = (probabilities(&target), probabilities(&draft));
            let tv = 0.5 * p.iter().zip(&q).map(|(x, y)| (x - y).abs()).sum::<f64>();
            low += (1.0 - tv) / (1.0 + tv);
            high += 1.0 - tv;
        }
        let n = positions as f64;
        let (agree, low, high) = (agree / n, low / n, high / n);
        eprintln!("disturbance {scale}: agreement {agree:.3}, bounds {low:.3} to {high:.3}");
        if scale == 0.0 {
            assert_eq!(agree, 1.0);
        } else {
            // Three standard errors of a rate from 3000 positions.
            assert!(
                agree >= low - 0.03 && agree <= high + 0.03,
                "{scale}: {agree} {low} {high}"
            );
        }
    }
}

/// A toy backend with the costs of a device on a clock of its own, and that clock for the
/// engine: a pass costs `pass` whatever its rows (as on a device that computes a pass in
/// row stages), a step of the draft head a thirtieth of it. Nothing sleeps, so what the gate
/// learns is the same on every machine.
fn with_cost(backend: ToyBackend, pass: Duration) -> (ToyBackend, moe_engine::SharedClock) {
    let clock = std::sync::Arc::new(moe_engine::ManualClock::new());
    let backend = backend.with_given_cost(
        std::sync::Arc::clone(&clock),
        pass,
        Duration::ZERO,
        pass / 30,
    );
    (backend, clock)
}

/// Coupled MTP drafts claim the probability they were drawn with, which says little about
/// whether the target draws the same token. Read through bins, the gate plans with the
/// acceptance it measured and computes the rows; the output stays that of plain writing.
///
/// The gate has no device profile here and learns the cost of a pass from the passes it
/// measures. That must work whatever the speed of the backend: with passes far shorter
/// than the gate's planning table says (shorter than its price of a single row), about as
/// long, and far longer.
#[test]
fn the_gate_plans_coupled_drafts_with_their_measured_acceptance() {
    let vocab = 64;
    for pass in [
        Duration::from_micros(100),
        Duration::from_millis(3),
        Duration::from_millis(20),
        Duration::from_millis(900),
    ] {
        let mut totals = Vec::new();
        for claims in [
            moe_draft::ClaimReading::Scaled,
            moe_draft::ClaimReading::Binned,
        ] {
            let mut total = (0u64, 0u64);
            for seed in 0..3u64 {
                let p: Vec<u32> = prompt(seed as u32 + 40, 12)
                    .iter()
                    .map(|t| t % vocab as u32)
                    .collect();
                let plain = Engine::start(
                    ToyBackend::new(vocab, 3).with_mtp_error(0.25),
                    config(Policy::Off),
                )
                .unwrap();
                let (plain, _) = run(&plain, request(&p, 150, SamplerParams::default(), seed));
                let (backend, clock) =
                    with_cost(ToyBackend::new(vocab, 3).with_mtp_error(0.25), pass);
                let engine = Engine::start_with_clock(
                    backend,
                    EngineConfig {
                        draft: Policy::Gate,
                        lookup: false,
                        mtp_claims: claims,
                        ..EngineConfig::default()
                    },
                    clock,
                )
                .unwrap();
                let (tokens, _) = run(&engine, request(&p, 150, SamplerParams::default(), seed));
                assert_eq!(tokens, plain, "{claims:?}, seed {seed}, pass {pass:?}");
                let (accepted, rows) = mtp_acceptance(&engine);
                total = (total.0 + accepted, total.1 + rows);
            }
            eprintln!(
                "toy, gate, a pass of {pass:?}, MTP claims read {claims:?}: accepted {}/{}",
                total.0, total.1
            );
            totals.push(total);
        }
        // Binned: the drafts are computed and mostly accepted.
        assert!(totals[1].0 >= 100, "{pass:?}: binned {:?}", totals[1]);
        assert!(
            totals[1].0 * 2 > totals[1].1,
            "{pass:?}: binned {:?}",
            totals[1]
        );
    }
}

/// Copying from the conversation and the MTP block side by side. With a small vocabulary the
/// toy model's greedy output soon repeats itself, which the lookup copies; both sources get
/// rows accepted, and the output is that of plain writing.
#[test]
fn lookup_and_mtp_drafts_work_side_by_side() {
    let vocab = 8;
    let segment: Vec<u32> = prompt(77, 20).iter().map(|t| t % vocab as u32).collect();
    let mut p = Vec::new();
    for _ in 0..4 {
        p.extend_from_slice(&segment);
    }
    for sampler in [SamplerParams::greedy(), SamplerParams::default()] {
        let plain = Engine::start(
            ToyBackend::new(vocab, 3).with_mtp_error(0.25),
            config(Policy::Off),
        )
        .unwrap();
        let (plain, _) = run(&plain, request(&p, 160, sampler.clone(), 5));
        // The cost of a pass is given, not slept (see `with_cost`).
        let (backend, clock) = with_cost(
            ToyBackend::new(vocab, 3).with_mtp_error(0.25),
            Duration::from_millis(3),
        );
        let engine = Engine::start_with_clock(backend, config(Policy::Gate), clock).unwrap();
        let (tokens, _) = run(&engine, request(&p, 160, sampler.clone(), 5));
        assert_eq!(tokens, plain, "temperature {}", sampler.temperature);
        let stats = engine.stats();
        let by_name = |name: &str| {
            stats
                .sources
                .iter()
                .find(|s| s.name == name)
                .map_or(0, |s| s.accepted)
        };
        eprintln!(
            "toy, temperature {}: model {} and lookup {} draft tokens accepted, {} passes for 160 tokens",
            sampler.temperature,
            by_name("model"),
            by_name("lookup"),
            stats.passes
        );
        assert!(by_name("model") > 0);
        if sampler.temperature == 0.0 {
            assert!(by_name("lookup") > 0, "a repeating greedy text is copied");
        }
        assert!(stats.passes < 160);
    }
}

/// A device profile in which passes of more than two rows are dear: the gate never computes
/// more than two rows, the output stays that of plain writing, and the engine counts its
/// passes by row count.
#[test]
fn a_device_profile_keeps_passes_in_the_cheap_row_stages() {
    let vocab = 8;
    let segment: Vec<u32> = prompt(77, 20).iter().map(|t| t % vocab as u32).collect();
    let mut p = Vec::new();
    for _ in 0..4 {
        p.extend_from_slice(&segment);
    }
    let profile = moe_draft::CostProfile::new(
        [2.0, 2.2, 60.0, 60.0, 90.0, 90.0, 90.0, 90.0]
            .iter()
            .map(|ms| ms / 1000.0)
            .collect(),
    )
    .unwrap();
    let plain = Engine::start(ToyBackend::new(vocab, 3), config(Policy::Off)).unwrap();
    let (plain, _) = run(&plain, request(&p, 160, SamplerParams::greedy(), 5));
    for (cost, limited) in [
        (moe_engine::CostChoice::Off, false),
        (
            moe_engine::CostChoice::Given(moe_engine::DeviceCost {
                name: "test".into(),
                profile: profile.clone(),
                draft_step_s: 0.0005,
                draft_step_list_s: None,
                max_rows: None,
            }),
            true,
        ),
    ] {
        let engine = Engine::start(
            ToyBackend::new(vocab, 3).with_pass_delay(Duration::from_millis(2)),
            EngineConfig {
                draft: Policy::Gate,
                cost,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, _) = run(&engine, request(&p, 160, SamplerParams::greedy(), 5));
        assert_eq!(tokens, plain);
        let stats = engine.stats();
        let largest = stats.passes_by_rows.iter().map(|b| b.rows).max().unwrap();
        let passes: u64 = stats.passes_by_rows.iter().map(|b| b.passes).sum();
        assert_eq!(passes, stats.passes);
        eprintln!(
            "toy, profile {}: {} passes, largest {largest} rows",
            limited, stats.passes
        );
        if limited {
            assert!(largest <= 2, "{:?}", stats.passes_by_rows);
            assert_eq!(stats.cost_profile.as_deref(), Some("test"));
            assert!(stats.to_json()["passes_by_rows"].is_array());
        } else {
            assert!(largest > 2);
            assert_eq!(stats.cost_profile, None);
        }
    }
}

/// The MTP block's drafts are accepted as often with the lookup source present as without it
/// (on a text that rarely repeats, so the lookup proposes little).
#[test]
fn mtp_acceptance_does_not_depend_on_the_lookup_source() {
    let vocab = 64;
    for sampler in [SamplerParams::greedy(), SamplerParams::default()] {
        let mut rates = Vec::new();
        for lookup in [false, true] {
            let mut total = (0u64, 0u64);
            for seed in 0..3u64 {
                let p: Vec<u32> = prompt(seed as u32 + 60, 12)
                    .iter()
                    .map(|t| t % vocab as u32)
                    .collect();
                let engine = Engine::start(
                    ToyBackend::new(vocab, 3).with_mtp_error(0.25),
                    EngineConfig {
                        draft: Policy::FixedDepth(3),
                        lookup,
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                run(&engine, request(&p, 150, sampler.clone(), seed));
                let (a, r) = mtp_acceptance(&engine);
                total = (total.0 + a, total.1 + r);
            }
            let rate = total.0 as f64 / total.1.max(1) as f64;
            eprintln!(
                "toy, temperature {}, lookup {lookup}: MTP {}/{} = {rate:.3}",
                sampler.temperature, total.0, total.1
            );
            rates.push(rate);
        }
        assert!(rates[1] > 0.8 * rates[0], "{rates:?}");
    }
}

/// The profile's limit of rows per pass holds for every policy, even where
/// the pass times alone would ask for more rows.
#[test]
fn the_profiles_row_limit_holds() {
    let vocab = 64;
    let p = prompt(11, 40);
    let flat = moe_draft::CostProfile::new(vec![0.002; 8]).unwrap();
    let plain = Engine::start(ToyBackend::new(vocab, 3), config(Policy::Off)).unwrap();
    let (plain, _) = run(&plain, request(&p, 120, SamplerParams::greedy(), 5));
    for draft in [Policy::Gate, Policy::All, Policy::FixedDepth(7)] {
        let engine = Engine::start(
            ToyBackend::new(vocab, 3),
            EngineConfig {
                draft,
                cost: moe_engine::CostChoice::Given(moe_engine::DeviceCost {
                    name: "flat".into(),
                    profile: flat.clone(),
                    draft_step_s: 0.0001,
                    draft_step_list_s: None,
                    max_rows: Some(4),
                }),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, _) = run(&engine, request(&p, 120, SamplerParams::greedy(), 5));
        assert_eq!(tokens, plain);
        let stats = engine.stats();
        let largest = stats.passes_by_rows.iter().map(|b| b.rows).max().unwrap();
        assert!(largest <= 4, "{draft:?}: {:?}", stats.passes_by_rows);
    }
}

/// Three tasks on one long system text, as the agent tasks of the benchmark: the second
/// reads from the last checkpoint the first left before the common end, and keeps a
/// checkpoint where the two part; the third starts there and reads only its own task.
#[test]
fn tasks_on_one_system_text_reuse_it_up_to_where_they_part() {
    let held = engine(Policy::Off);
    let system = prompt(5, 700);
    let task = |marker: u32| {
        let mut p = system.clone();
        p.push(marker);
        p.extend(prompt(marker, 20));
        p
    };
    let (_, first) = run(&held, request(&task(11), 4, SamplerParams::default(), 1));
    assert_eq!(first.cached_tokens, 0);
    let (_, second) = run(&held, request(&task(12), 4, SamplerParams::default(), 2));
    assert!(
        second.cached_tokens > 0 && second.cached_tokens < 700,
        "{second:?}"
    );
    let (_, third) = run(&held, request(&task(13), 4, SamplerParams::default(), 3));
    assert_eq!(third.cached_tokens, 700, "{third:?}");
}

/// A checkpoint of [`Limited`]: counted while it lives.
struct LimitedCheckpoint {
    inner: usize,
    live: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for LimitedCheckpoint {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A backend that holds at most `capacity` checkpoints at once (like the state pool of the
/// Vulkan backend) and refuses one more.
struct Limited {
    toy: ToyBackend,
    capacity: usize,
    live: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    most: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl moe_core::Backend for Limited {
    type Error = moe_engine::toy::ToyError;
    type Checkpoint = std::sync::Arc<LimitedCheckpoint>;

    fn desc(&self) -> &moe_core::ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Self::Error> {
        self.toy.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), Self::Error> {
        self.toy.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.toy.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[moe_core::RowRequest],
        options: &moe_core::PassOptions,
    ) -> Result<moe_core::PassOutput, Self::Error> {
        self.toy.forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        self.toy.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<Self::Checkpoint, Self::Error> {
        let live = self.live.load(Ordering::Relaxed);
        assert!(
            live < self.capacity,
            "checkpoint {} of at most {}",
            live + 1,
            self.capacity
        );
        let inner = self.toy.checkpoint(c)?;
        self.live.fetch_add(1, Ordering::Relaxed);
        self.most.fetch_max(live + 1, Ordering::Relaxed);
        Ok(std::sync::Arc::new(LimitedCheckpoint {
            inner,
            live: self.live.clone(),
        }))
    }
    fn rollback(&mut self, c: u64, checkpoint: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.toy.rollback(c, &checkpoint.inner)
    }
    fn export_state(&self, c: u64) -> Result<moe_core::ConversationState, Self::Error> {
        self.toy.export_state(c)
    }
    fn import_state(
        &mut self,
        c: u64,
        state: moe_core::ConversationState,
    ) -> Result<(), Self::Error> {
        self.toy.import_state(c, state)
    }
    fn mtp_draft(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
    ) -> Result<moe_core::MtpDraft, Self::Error> {
        self.toy.mtp_draft(c, first, steps)
    }
    fn checkpoint_capacity(&self) -> Option<usize> {
        Some(self.capacity)
    }
}

/// Long prompts read in chunks of a few rows (as a backend reads them through its write
/// passes) and many held conversations never ask the backend for more checkpoints than it can
/// hold: the engine drops checkpoints of idle conversations first, and a long prompt gets
/// resuming points far apart. The tokens stay those of an engine without the limit.
#[test]
fn the_engine_keeps_the_checkpoints_within_what_the_backend_holds() {
    let live = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let most = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let config = EngineConfig {
        prefill_chunk: 4,
        max_held: 8,
        ..EngineConfig::default()
    };
    let limited = Engine::start(
        Limited {
            toy: ToyBackend::new(VOCAB, 3),
            capacity: 6,
            live: live.clone(),
            most: most.clone(),
        },
        config.clone(),
    )
    .unwrap();
    let free = Engine::start(ToyBackend::new(VOCAB, 3), config).unwrap();
    let shared = prompt(90, 2500);
    for i in 0..10u32 {
        let mut p = if i % 2 == 0 {
            shared.clone()
        } else {
            prompt(91 + i, 300)
        };
        p.extend_from_slice(&prompt(100 + i, 20));
        let r = || request(&p, 8, SamplerParams::greedy(), 1);
        let (got, summary) = run(&limited, r());
        let (want, _) = run(&free, r());
        assert_eq!(got, want, "request {i}");
        assert_eq!(summary.finish, Finish::Length, "request {i}");
    }
    assert!(most.load(Ordering::Relaxed) <= 6);
    assert!(limited.stats().checkpoints_dropped > 0);
}

/// Several users: one row each while more write than the draft limit allows, the request can
/// ask for drafts, prompts are read in the order of arrival, and nobody's tokens change when
/// others join, leave early or cancel.
#[test]
fn users_share_passes_and_keep_their_tokens() {
    let users: Vec<Request> = (0..8)
        .map(|i| {
            request(
                &prompt(i + 50, 300 - 30 * i as usize),
                40 + i * 11,
                SamplerParams::greedy(),
                7,
            )
        })
        .collect();
    let settings = EngineConfig {
        draft: Policy::FixedDepth(1),
        max_active: 8,
        max_draft_rows: Some(8),
        conversations_per_pass: 4,
        draft_conversations: 1,
        serial_prompts: true,
        prefill_chunk: 16,
        // The context would cut the request that has to last until it is dropped.
        context_length: u32::MAX,
        ..EngineConfig::default()
    };
    let alone: Vec<Vec<u32>> = users
        .iter()
        .map(|r| run(&engine(Policy::Off), r.clone()).0)
        .collect();
    for (n, draft, pass_rule, pause) in [
        (2, None, None, 0),
        (2, Some(true), None, 5),
        (4, Some(true), None, 0),
        (4, None, None, 200),
        (8, None, None, 0),
        (3, None, Some(PassRule::Count), 5),
        (5, None, Some(PassRule::Count), 0),
        (8, None, Some(PassRule::Count), 200),
        (2, None, Some(PassRule::Cost), 0),
        (4, None, Some(PassRule::Cost), 5),
        (6, Some(true), Some(PassRule::Cost), 0),
        (8, None, Some(PassRule::Cost), 200),
    ] {
        let settings = EngineConfig {
            read_pause: Duration::from_millis(pause),
            read_pause_long: Duration::from_millis(pause / 2),
            ..settings.clone()
        };
        let shared = Engine::start(ToyBackend::new(VOCAB, 3), settings).unwrap();
        let gone = shared
            // Never ends by itself, however late this thread gets to drop it.
            .generate(request(
                &prompt(99, 200),
                u32::MAX,
                SamplerParams::greedy(),
                1,
            ))
            .unwrap();
        let running: Vec<_> = users[..n - 1]
            .iter()
            .map(|r| {
                let r = r.clone();
                shared
                    .generate(Request {
                        draft,
                        pass_rule,
                        ..r
                    })
                    .unwrap()
            })
            .collect();
        // One user leaves in the middle, another one comes late.
        while !matches!(gone.recv(), Some(Event::Token { .. })) {}
        drop(gone);
        let late = shared
            .generate(Request {
                draft,
                pass_rule,
                ..users[n - 1].clone()
            })
            .unwrap();
        for (i, generation) in running.into_iter().chain([late]).enumerate() {
            assert_eq!(generation.collect().unwrap().0, alone[i], "{n} users, {i}");
        }
        let stats = shared.stats();
        assert_eq!((stats.completed, stats.cancelled), (n as u64, 1));
        let most = stats.passes_by_rows.iter().map(|b| b.rows).max().unwrap();
        assert!(most <= 8, "{:?}", stats.passes_by_rows);
    }
}

/// Drafts asked for together. While such a call is under way one user leaves and another one
/// comes: nobody else gets another token than alone.
#[test]
fn users_come_and_go_in_the_middle_of_a_draft_for_several() {
    let sampler = |i: usize| samplers()[i % 4].clone();
    let users: Vec<Request> = (0..5)
        .map(|i| request(&prompt(60 + i, 20 + i as usize), 90, sampler(i as usize), 5))
        .collect();
    let alone: Vec<Vec<u32>> = users
        .iter()
        .map(|r| run(&engine(Policy::Off), r.clone()).0)
        .collect();
    for (n, together, rule, depth) in [
        (2usize, 2usize, PassRule::Count, 1),
        (2, 4, PassRule::Count, 2),
        (3, 4, PassRule::Limits, 1),
        (4, 4, PassRule::Limits, 1),
        (4, 3, PassRule::Limits, 1),
        (4, 2, PassRule::Limits, 1),
    ] {
        for group in [0, 7] {
            let barriers = Arc::new([Barrier::new(2), Barrier::new(2)]);
            let backend = ToyBackend::new(VOCAB, 3)
                .with_mtp_error(1.0)
                .with_drafts_together(together)
                .halting_in_group(group, Arc::clone(&barriers));
            let counters = backend.counters();
            let settings = EngineConfig {
                draft: Policy::FixedDepth(depth),
                lookup: false,
                max_active: 8,
                max_draft_rows: Some(8),
                conversations_per_pass: 4,
                draft_conversations: 4,
                pass_rule: rule,
                context_length: u32::MAX,
                ..EngineConfig::default()
            };
            let shared = Engine::start(backend, settings).unwrap();
            let endless = request(&prompt(99, 30), u32::MAX, SamplerParams::greedy(), 1);
            let gone = shared.generate(endless).unwrap();
            let running: Vec<_> = users[..n - 1]
                .iter()
                .map(|r| shared.generate(r.clone()).unwrap())
                .collect();
            barriers[0].wait();
            // Here the first draft of a group is computed and the others are not.
            drop(gone);
            let late = shared.generate(users[n - 1].clone()).unwrap();
            barriers[1].wait();
            for (i, generation) in running.into_iter().chain([late]).enumerate() {
                let tokens = generation.collect().unwrap().0;
                assert_eq!(
                    tokens, alone[i],
                    "{n} users, {together}, {rule:?}, user {i}"
                );
            }
            let stats = shared.stats();
            assert_eq!((stats.completed, stats.cancelled), (n as u64, 1));
            assert_eq!(stats.mtp_errors, 0);
            let calls = counters.draft_groups.load(Ordering::Relaxed);
            assert!(calls > group && stats.mtp_groups == calls, "{calls} calls");
        }
    }
}

/// With a pause allowed, prompts are read in larger pieces between the passes of the others,
/// who still get tokens meanwhile, and one request alone cannot change how the passes are shared.
#[test]
fn reading_goes_on_until_the_writers_have_waited() {
    let passes_between = |pause: u64| {
        let engine = Engine::start(
            ToyBackend::new(VOCAB, 3).with_pass_delay(Duration::from_millis(2)),
            EngineConfig {
                draft: Policy::Off,
                max_active: 8,
                conversations_per_pass: 4,
                serial_prompts: true,
                prefill_chunk: 16,
                read_pause: Duration::from_millis(pause),
                read_pause_long: Duration::from_millis(pause),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let writer = engine
            .generate(request(&prompt(1, 20), 400, SamplerParams::greedy(), 1))
            .unwrap();
        while !matches!(writer.recv(), Some(Event::Token { .. })) {}
        let readers: Vec<_> = (0..5)
            .map(|i| {
                let r = request(&prompt(i + 2, 321), 3, SamplerParams::greedy(), 1);
                let pass_rule = (i == 0).then_some(PassRule::Count);
                engine.generate(Request { pass_rule, ..r }).unwrap()
            })
            .collect();
        for r in readers {
            r.collect().unwrap();
        }
        let stats = engine.stats();
        drop(writer);
        assert!(stats.passes_by_rows.iter().any(|b| b.rows > 1));
        stats.prefill_interleaved_passes
    };
    // A pass after every step of the five prompts, then only after several steps.
    let every = passes_between(0);
    assert!(every >= 40, "{every}");
    let fewer = passes_between(100);
    assert!(fewer >= 1 && fewer * 2 <= every, "{fewer} of {every}");
    // Without a limit the five are read in one go.
    assert_eq!(passes_between(600_000), 0);
}

/// An answer that takes long has a row in every pass, whoever else writes, and nobody's tokens
/// change. A finished one gives the place to the next.
#[test]
fn a_long_answer_is_not_slowed_down_by_the_others() {
    let users: Vec<Request> = (0..8)
        .map(|i| {
            request(
                &prompt(120 + i, 30),
                4000,
                SamplerParams::greedy(),
                i as u64,
            )
        })
        .collect();
    let settings = EngineConfig {
        draft: Policy::Off,
        max_active: 8,
        conversations_per_pass: 8,
        serial_prompts: true,
        ..EngineConfig::default()
    };
    let alone: Vec<Vec<u32>> = users
        .iter()
        .map(|r| run(&engine(Policy::Off), r.clone()).0)
        .collect();
    for (after, rule) in [
        (Duration::ZERO, PassRule::Limits),
        (Duration::from_nanos(1), PassRule::Limits),
        (Duration::from_nanos(1), PassRule::Count),
    ] {
        let shared = Engine::start(
            ToyBackend::new(VOCAB, 3),
            EngineConfig {
                long_answer_after: after,
                pass_rule: rule,
                ..settings.clone()
            },
        )
        .unwrap();
        let mut running: Vec<_> = users
            .iter()
            .map(|r| shared.generate(r.clone()).unwrap())
            .collect();
        // The first one ends; how far are the others?
        let first = running.remove(0);
        let count = std::sync::atomic::AtomicUsize::new(0);
        let (done, rest) = std::thread::scope(|scope| {
            let readers: Vec<_> = running
                .into_iter()
                .map(|g| {
                    let count = &count;
                    scope.spawn(move || {
                        let mut got = Vec::new();
                        while let Some(event) = g.recv() {
                            if let Event::Token { id, .. } = event {
                                got.push(id);
                                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        got
                    })
                })
                .collect();
            assert_eq!(first.collect().unwrap().0, alone[0]);
            let done = count.load(std::sync::atomic::Ordering::Relaxed);
            let rest: Vec<Vec<u32>> = readers.into_iter().map(|r| r.join().unwrap()).collect();
            (done, rest)
        });
        if after.is_zero() {
            assert!(done > 7 * 3000, "all at the same pace: {done}");
        } else {
            assert!(done < 7 * 2600, "three places for seven: {done}");
        }
        for (i, got) in rest.iter().enumerate() {
            assert_eq!(got, &alone[i + 1], "user {}", i + 1);
        }
    }
}

/// The answers of all of them, written at the same time, and the stats.
fn beside(config: EngineConfig, users: &[Request]) -> (Vec<Vec<u32>>, moe_engine::EngineStats) {
    let shared = Engine::start(ToyBackend::new(VOCAB, 3), config).unwrap();
    let running: Vec<_> = users
        .iter()
        .map(|r| shared.generate(r.clone()).unwrap())
        .collect();
    let got = running
        .into_iter()
        .map(|g| g.collect().unwrap().0)
        .collect();
    (got, shared.stats())
}

/// [`beside`], with the clock and the arrivals in the hands of the test: every round of the worker
/// takes `each`, and the others come `later` rounds after the first one. Also how many tokens the
/// first one had when the last one had its first thousand.
fn beside_on_stage(
    config: EngineConfig,
    users: &[Request],
    each: Duration,
    later: u32,
) -> (Vec<Vec<u32>>, moe_engine::EngineStats, usize) {
    let stage = Arc::new(Stage::default());
    let rounds = stage.rounds();
    let engine = Engine::start_on_stage(ToyBackend::new(VOCAB, 3), config, stage).unwrap();
    // Goes before the engine does.
    let mut rounds = rounds;
    let mut running = vec![engine.generate(users[0].clone()).unwrap()];
    for _ in 0..later {
        rounds.go(each);
    }
    running.extend(
        users[1..]
            .iter()
            .map(|r| engine.generate(r.clone()).unwrap()),
    );
    let mut got = vec![Vec::new(); users.len()];
    let mut open = users.len();
    let mut first_had = None;
    while open > 0 {
        rounds.go(each);
        for (answer, got) in running.iter().zip(&mut got) {
            while let Ok(event) = answer.try_recv() {
                match event {
                    Event::Token { id, .. } => got.push(id),
                    Event::Prompt { .. } => {}
                    Event::End(_) => open -= 1,
                }
            }
        }
        if first_had.is_none() && got[users.len() - 1].len() >= 1000 {
            first_had = Some(got[0].len());
        }
    }
    (got, engine.stats(), first_had.unwrap())
}

/// Somebody waits for one answer beside three others: it is written faster at the beginning, all
/// of them have the tokens they have alone, and the others never stop. How often it goes first
/// depends on how long a pass takes and on who came when, so the test sets both.
#[test]
fn an_answer_somebody_waits_for_begins_sooner() {
    let users = |urgent: fn(u32) -> bool| -> Vec<Request> {
        (0..4)
            .map(|i| Request {
                urgent: urgent(i),
                ..request(
                    &prompt(160 + i, 30),
                    3000,
                    SamplerParams::greedy(),
                    u64::from(i),
                )
            })
            .collect()
    };
    let (nobody, last, all) = (users(|_| false), users(|i| i == 3), users(|_| true));
    let alone: Vec<Vec<u32>> = nobody
        .iter()
        .map(|r| run(&engine(Policy::Off), r.clone()).0)
        .collect();
    let (off, asked, auto) = (Priority::Off, Priority::Asked, Priority::Auto);
    // Who asks, the milliseconds of a round, and how many rounds the others come after the first;
    // then the passes for those that go first, and the tokens the first one has by the time the
    // last one has a thousand.
    for (what, priority, users, each, later, passes, first_has) in [
        ("switched off", off, &last, 1, 0, 0..=0, 995..=1005),
        // Two passes for itself and one for all, for the first thousand tokens and no more.
        ("asked", asked, &last, 1, 0, 664..=668, 330..=340),
        ("auto", auto, &last, 1, 0, 664..=668, 330..=340),
        // Nobody is left out for more than a quarter of a second: slow passes, more for all.
        ("slow", asked, &last, 200, 0, 498..=502, 495..=505),
        ("very slow", asked, &last, 300, 0, 0..=0, 995..=1005),
        // Nobody asks, or everybody: the same pace for all.
        ("nobody", asked, &nobody, 1, 0, 0..=0, 995..=1005),
        ("everybody", asked, &all, 1, 0, 0..=5, 995..=1005),
        // Who came sooner has its thousand sooner, and then the others go first until they have
        // theirs: two passes of three while they write the three hundred they are behind.
        (
            "nobody, one sooner",
            asked,
            &nobody,
            1,
            300,
            0..=0,
            1295..=1305,
        ),
        (
            "everybody, one sooner",
            asked,
            &all,
            1,
            300,
            198..=205,
            1095..=1105,
        ),
    ] {
        let config = EngineConfig {
            draft: Policy::Off,
            max_active: 4,
            conversations_per_pass: 8,
            serial_prompts: true,
            priority,
            ..EngineConfig::default()
        };
        let each = Duration::from_millis(each);
        let (got, stats, had) = beside_on_stage(config, users, each, later);
        println!("{what}: {} passes, {had} tokens", stats.priority_passes);
        assert_eq!(got, alone, "{what}");
        assert!(
            passes.contains(&stats.priority_passes),
            "{what}: {} passes",
            stats.priority_passes
        );
        assert!(first_has.contains(&had), "{what}: {had} tokens");
    }
}

/// With drafts, sampling, an answer that has a row in every pass, and one nobody waits for: each
/// has its place, and all have the tokens they have alone.
#[test]
fn the_three_rules_go_together() {
    for (seed, sampler) in samplers().into_iter().enumerate() {
        let users: Vec<Request> = (0..5)
            .map(|i| Request {
                urgent: i == 2,
                background: i == 4,
                ..request(
                    &prompt(200 + i, 40),
                    700,
                    sampler.clone(),
                    seed as u64 * 10 + u64::from(i),
                )
            })
            .collect();
        let alone: Vec<Vec<u32>> = users
            .iter()
            .map(|r| run(&engine(Policy::Off), r.clone()).0)
            .collect();
        for rule in [PassRule::Count, PassRule::Limits, PassRule::Cost] {
            let config = EngineConfig {
                draft: Policy::OneOrTwo,
                max_active: 4,
                max_held: 4,
                conversations_per_pass: 8,
                serial_prompts: true,
                pass_rule: rule,
                background: true,
                background_pass_after: Duration::from_millis(1),
                long_answer_after: Duration::from_nanos(1),
                priority: Priority::Auto,
                ..EngineConfig::default()
            };
            let (got, stats) = beside(config, &users);
            assert_eq!(got, alone, "{rule:?} {seed}");
            assert_eq!(stats.failed, 0);
        }
    }
}

/// `auto` also helps a short conversation beside one of 100,000 tokens, `asked` does not. The test
/// sets how long a round takes and who comes when, as the one above.
#[test]
fn a_short_conversation_goes_before_a_very_long_one() {
    let users = |long: usize, short: usize| {
        [
            request(&prompt(1, long), 2500, SamplerParams::greedy(), 1),
            request(&prompt(2, short), 2500, SamplerParams::greedy(), 2),
        ]
    };
    let config = |priority| EngineConfig {
        draft: Policy::Off,
        max_active: 2,
        serial_prompts: true,
        context_length: 131_072,
        priority,
        ..EngineConfig::default()
    };
    let (off, asked, auto) = (Priority::Off, Priority::Asked, Priority::Auto);
    let with_alone = |users: [Request; 2]| {
        let alone = users.each_ref().map(|r| {
            let engine = Engine::start(ToyBackend::new(VOCAB, 3), config(off)).unwrap();
            run(&engine, r.clone()).0
        });
        (users, alone)
    };
    let very_long = with_alone(users(100_000, 300));
    let long = with_alone(users(90_000, 300));
    let both_long = with_alone(users(100_000, 30_000));
    // Whose tokens, the milliseconds of a round, and how many rounds the short one comes later;
    // then the passes for it, and the tokens the long one has by the time it has a thousand.
    for (what, priority, (users, alone), each, later, passes, long_has) in [
        ("switched off", off, &very_long, 1, 0, 0..=0, 1000..=1010),
        ("nobody asks", asked, &very_long, 1, 0, 0..=0, 1000..=1010),
        // Two passes for itself and one for both, for the first thousand tokens and no more.
        ("auto", auto, &very_long, 1, 0, 664..=668, 333..=343),
        // The long one is not left out for more than a quarter of a second.
        ("slow", auto, &very_long, 200, 0, 498..=502, 500..=510),
        ("very slow", auto, &very_long, 300, 0, 0..=0, 1000..=1010),
        // The long one writes already, or is done before the short one has its thousand.
        ("later", auto, &very_long, 1, 2000, 664..=668, 770..=780),
        (
            "much later",
            auto,
            &very_long,
            1,
            4000,
            111..=121,
            2500..=2500,
        ),
        // It has to be very long, and the other one at most a quarter of it. The long one writes
        // while 30,000 tokens are read.
        ("not so long", auto, &long, 1, 0, 0..=0, 1000..=1010),
        ("not so short", auto, &both_long, 1, 0, 0..=0, 1460..=1480),
    ] {
        let each = Duration::from_millis(each);
        let (got, stats, had) = beside_on_stage(config(priority), users, each, later);
        println!("{what}: {} passes, {had} tokens", stats.priority_passes);
        assert_eq!(&got, alone, "{what}");
        assert!(
            passes.contains(&stats.priority_passes),
            "{what}: {} passes",
            stats.priority_passes
        );
        assert!(long_has.contains(&had), "{what}: {had} tokens");
    }
}
