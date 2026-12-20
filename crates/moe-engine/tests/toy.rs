//! The engine on the toy backend: no model file needed.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use moe_engine::toy::ToyBackend;
use moe_engine::{
    Engine, EngineConfig, Event, Finish, Policy, Request, SamplerParams, SubmitError, Summary,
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
                let drafting = Engine::start(
                    ToyBackend::new(VOCAB, 3),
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
    assert_eq!(summary.cached_tokens, 149);
    assert_eq!(counters.rollbacks.load(Ordering::Relaxed), 1);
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
    let stats = held.stats();
    assert_eq!(stats.held, 2);
    assert_eq!(
        stats.cached_tokens,
        179 + 149 + third_prompt.len() as u64 - 1
    );
    assert_eq!(stats.requests, 5);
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
    let mut seen = 0;
    let summary = loop {
        match generation
            .recv()
            .expect("the generation ends with an event")
        {
            Event::Token { .. } => {
                seen += 1;
                if seen == 5 {
                    generation.cancel();
                }
            }
            Event::End(summary) => break summary,
            Event::Prompt { .. } => {}
        }
    };
    assert_eq!(summary.finish, Finish::Cancelled);
    assert!(seen < 200, "{seen} tokens after cancelling at 5");

    // Cancel while reading: the prompt is long, the handle is dropped at once.
    let long = prompt(3, 20_000);
    let generation = slow
        .generate(request(&long, 10, SamplerParams::default(), 1))
        .unwrap();
    assert!(matches!(generation.recv(), Some(Event::Prompt { .. })));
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
