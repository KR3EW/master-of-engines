//! End to end on the public tiny checkpoint with the scalar reference backend.
//!
//! Needs `MOE_TINY_MODEL_DIR` (directory with `params.json`, `consolidated.safetensors` and
//! `tekken.json`); every test skips itself with a note if it is not set. The weights are
//! random, so the text is noise, but every step of the path runs.

use std::path::PathBuf;

use moe_engine::{Engine, EngineConfig, Finish, Policy, Request, SamplerParams, Summary};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_tokenizer::{ChatRequest, Message, PromptFormat, Tekken};

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("MOE_TINY_MODEL_DIR") {
        Some(dir) => Some(PathBuf::from(dir)),
        None => {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            None
        }
    }
}

struct Tiny {
    dir: PathBuf,
    tokenizer: Tekken,
}

impl Tiny {
    fn open() -> Option<Tiny> {
        let dir = model_dir()?;
        let tokenizer = Tekken::from_file(dir.join("tekken.json")).unwrap();
        Some(Tiny { dir, tokenizer })
    }

    fn engine(&self, config: EngineConfig) -> Engine {
        let model = RefModel::load(&self.dir, WeightMode::Fp8).unwrap();
        Engine::start(
            RefBackend::new(model),
            EngineConfig {
                eos: self.tokenizer.eos_id().into_iter().collect(),
                ..config
            },
        )
        .unwrap()
    }

    fn drafting(&self, draft: Policy) -> Engine {
        self.engine(EngineConfig {
            draft,
            ..EngineConfig::default()
        })
    }

    fn prompt(&self, messages: Vec<Message>) -> Vec<u32> {
        PromptFormat::new(&self.tokenizer)
            .unwrap()
            .encode_chat(&ChatRequest {
                messages,
                ..ChatRequest::default()
            })
            .unwrap()
            .tokens
    }

    fn user(&self, text: &str) -> Vec<u32> {
        self.prompt(vec![Message::user(text)])
    }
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
    let (tokens, summary) = engine.generate(request).unwrap().collect().unwrap();
    assert!(
        !matches!(summary.finish, Finish::Error(_) | Finish::Cancelled),
        "{:?}",
        summary.finish
    );
    (tokens, summary)
}

const REPETITIVE: &str = "eins zwei drei vier. eins zwei drei vier. eins zwei drei vier. \
    eins zwei drei vier. eins zwei drei vier. eins zwei drei vier. eins zwei drei";

fn samplers() -> Vec<SamplerParams> {
    vec![
        SamplerParams::default(),
        SamplerParams::greedy(),
        SamplerParams {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            logit_bias: Vec::new(),
        },
    ]
}

#[test]
fn a_fixed_seed_gives_the_same_tokens_in_every_run() {
    let Some(tiny) = Tiny::open() else { return };
    let prompt = tiny.user("Hello, who are you?");
    let first = run(
        &tiny.drafting(Policy::Gate),
        request(&prompt, 48, SamplerParams::default(), 7),
    );
    let second = run(
        &tiny.drafting(Policy::Gate),
        request(&prompt, 48, SamplerParams::default(), 7),
    );
    let other = run(
        &tiny.drafting(Policy::Gate),
        request(&prompt, 48, SamplerParams::default(), 8),
    );
    assert_eq!(first.0, second.0);
    assert_ne!(first.0, other.0);
    assert_eq!(first.1.completion_tokens as usize, first.0.len());
    assert!(!first.0.is_empty());
}

#[test]
fn drafts_give_exactly_the_tokens_of_plain_writing() {
    let Some(tiny) = Tiny::open() else { return };
    let prompts = [tiny.user("Hello, who are you?"), tiny.user(REPETITIVE)];
    let mut draft_rows = 0;
    let mut accepted = 0;
    let mut mtp_steps = 0;
    for (case, sampler) in samplers().into_iter().enumerate() {
        for prompt in &prompts {
            let plain_engine = tiny.drafting(Policy::Off);
            let plain = run(&plain_engine, request(prompt, 40, sampler.clone(), 11));
            assert_eq!(plain_engine.stats().draft_rows, 0);
            let settings = [
                (Policy::Gate, true, true),
                (Policy::FixedDepth(1), true, true),
                (Policy::FixedDepth(3), true, true),
                (Policy::FixedDepth(3), false, true),
                (Policy::FixedDepth(3), true, false),
                (Policy::All, true, true),
            ];
            for (draft, lookup, mtp) in settings {
                let engine = tiny.engine(EngineConfig {
                    draft,
                    lookup,
                    mtp,
                    ..EngineConfig::default()
                });
                let drafted = run(&engine, request(prompt, 40, sampler.clone(), 11));
                assert_eq!(
                    drafted.0, plain.0,
                    "sampler {case}, {draft:?}, lookup {lookup}, mtp {mtp}"
                );
                assert_eq!(drafted.1.finish, plain.1.finish);
                let stats = engine.stats();
                assert_eq!(stats.mtp_errors, 0);
                if mtp && draft != Policy::Gate {
                    assert!(
                        stats.mtp_steps > 0,
                        "{draft:?}: the MTP block was not asked"
                    );
                    assert!(stats.draft_rows > 0, "{draft:?}: no draft rows");
                }
                draft_rows += stats.draft_rows;
                accepted += stats.accepted_draft_rows;
                mtp_steps += stats.mtp_steps;
            }
        }
    }
    eprintln!(
        "tiny model: {draft_rows} draft rows computed, {accepted} accepted, {mtp_steps} MTP steps"
    );
    assert!(draft_rows > 100);
}

/// The weights are random, so neither the MTP block nor the lookup ever guesses right. A
/// prediction of the output does: this is the test in which draft rows are *accepted* on the
/// real forward pass, several per pass, with and without the MTP context.
#[test]
fn accepted_drafts_give_exactly_the_tokens_of_plain_writing() {
    let Some(tiny) = Tiny::open() else { return };
    let prompt = tiny.user("Hello, who are you?");
    let mut accepted = 0;
    for (case, sampler) in samplers().into_iter().enumerate() {
        let (plain, plain_summary) = run(
            &tiny.drafting(Policy::Off),
            request(&prompt, 64, sampler.clone(), 31),
        );
        // Wrong in every 13th place: the draft is cut there and picked up again.
        let mut prediction = plain.clone();
        for token in prediction.iter_mut().skip(9).step_by(13) {
            *token = (*token + 1) % 1000 + 1000;
        }
        for (draft, mtp) in [
            (Policy::Gate, true),
            (Policy::FixedDepth(4), true),
            (Policy::FixedDepth(4), false),
            (Policy::All, true),
            (Policy::All, false),
        ] {
            let engine = tiny.engine(EngineConfig {
                draft,
                mtp,
                ..EngineConfig::default()
            });
            let mut predicted = request(&prompt, 64, sampler.clone(), 31);
            predicted.prediction = prediction.clone();
            let (tokens, summary) = run(&engine, predicted);
            assert_eq!(tokens, plain, "sampler {case}, {draft:?}, mtp {mtp}");
            assert_eq!(summary.finish, plain_summary.finish);
            let stats = engine.stats();
            let source = stats.sources.last().unwrap();
            assert_eq!(source.name, "prediction");
            // The gate decides from measured pass times, so its counts vary from run to run.
            let least = if draft == Policy::Gate { 1 } else { 20 };
            assert!(
                source.accepted >= least,
                "sampler {case}, {draft:?}, mtp {mtp}: {} accepted",
                source.accepted
            );
            assert_eq!(stats.passes + stats.accepted_draft_rows, 64);
            accepted += source.accepted;
        }
    }
    eprintln!("tiny model: {accepted} predicted tokens accepted");
}

#[test]
fn two_conversations_at_once_give_the_tokens_of_each_alone() {
    let Some(tiny) = Tiny::open() else { return };
    let requests = [
        request(
            &tiny.user("Hello, who are you?"),
            40,
            SamplerParams::default(),
            3,
        ),
        request(&tiny.user(REPETITIVE), 28, SamplerParams::greedy(), 4),
        request(
            &tiny.user("Write a haiku about rust."),
            33,
            samplers()[2].clone(),
            5,
        ),
    ];
    for draft in [Policy::Off, Policy::FixedDepth(2)] {
        let alone: Vec<Vec<u32>> = requests
            .iter()
            .map(|r| run(&tiny.drafting(draft), r.clone()).0)
            .collect();
        let shared = tiny.drafting(draft);
        let running: Vec<_> = requests
            .iter()
            .map(|r| shared.generate(r.clone()).unwrap())
            .collect();
        for (generation, alone) in running.into_iter().zip(&alone) {
            let (tokens, summary) = generation.collect().unwrap();
            assert_eq!(&tokens, alone, "{draft:?}");
            assert!(!matches!(summary.finish, Finish::Error(_)));
        }
        let stats = shared.stats();
        let tokens: u64 = alone.iter().map(|t| t.len() as u64).sum();
        assert_eq!(stats.completion_tokens, tokens);
        if draft == Policy::Off {
            assert!(
                stats.passes < tokens,
                "{} passes for {tokens} tokens: no pass was shared",
                stats.passes
            );
        }
    }
}

#[test]
fn continuing_with_a_shared_prefix_gives_the_tokens_of_a_fresh_read() {
    let Some(tiny) = Tiny::open() else { return };
    for draft in [Policy::Off, Policy::Gate] {
        let held = tiny.drafting(draft);
        let first_prompt = tiny.user("Tell me about the weather in a long sentence, please.");
        let (first, summary) = run(
            &held,
            request(&first_prompt, 24, SamplerParams::default(), 21),
        );
        assert_eq!(summary.cached_tokens, 0);

        // Second turn the way a client sends it: the whole history again.
        let answer = tiny
            .tokenizer
            .decode(&first, moe_tokenizer::SpecialTokenPolicy::Ignore)
            .unwrap();
        let second_prompt = tiny.prompt(vec![
            Message::user("Tell me about the weather in a long sentence, please."),
            Message::assistant(answer.as_str()),
            Message::user("And tomorrow?"),
        ]);
        let (second, summary) = run(
            &held,
            request(&second_prompt, 24, SamplerParams::default(), 22),
        );
        assert!(
            summary.cached_tokens as usize >= first_prompt.len() - 1,
            "{} cached tokens, the first prompt had {}",
            summary.cached_tokens,
            first_prompt.len()
        );
        assert!((summary.cached_tokens as usize) < second_prompt.len());
        let fresh = run(
            &tiny.drafting(draft),
            request(&second_prompt, 24, SamplerParams::default(), 22),
        );
        assert_eq!(fresh.1.cached_tokens, 0);
        assert_eq!(second, fresh.0, "{draft:?}");

        // Raw continuation: prompt plus generated tokens plus more, token for token.
        let mut third_prompt = second_prompt.clone();
        third_prompt.extend_from_slice(&second);
        third_prompt.extend(tiny.tokenizer.encode(" and then?").unwrap());
        let (third, summary) = run(
            &held,
            request(&third_prompt, 16, SamplerParams::greedy(), 23),
        );
        assert_eq!(
            summary.cached_tokens as usize,
            second_prompt.len() + second.len() - 1
        );
        let fresh = run(
            &tiny.drafting(draft),
            request(&third_prompt, 16, SamplerParams::greedy(), 23),
        );
        assert_eq!(third, fresh.0, "{draft:?}");
        assert!(held.stats().cached_tokens > 0);
    }
}
