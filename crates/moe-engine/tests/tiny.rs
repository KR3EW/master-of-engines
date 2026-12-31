//! End to end on the public tiny checkpoint with the scalar reference backend.
//!
//! Needs `MOE_TINY_MODEL_DIR` (directory with `params.json`, `consolidated.safetensors` and
//! `tekken.json`); every test skips itself with a note if it is not set. The weights are
//! random, so the text is noise, but every step of the path runs.

#[path = "../../moe-ref/tests/common/mod.rs"]
mod refcommon;

use std::path::{Path, PathBuf};

use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest};
use moe_engine::{
    CopyConfig, Engine, EngineConfig, Finish, Policy, Request, SamplerParams, Summary,
};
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
        self.engine_from(&self.dir, config)
    }

    /// An engine on the checkpoint in `dir` (the tiny one or its rescaled variant; both use
    /// the tokenizer of the tiny one).
    fn engine_from(&self, dir: &Path, config: EngineConfig) -> Engine {
        let model = RefModel::load(dir, WeightMode::Fp8).unwrap();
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

/// Two and four users, their drafts asked for together: the tokens each gets alone.
#[test]
fn drafts_for_several_users_at_once_change_no_token() {
    let Some(tiny) = Tiny::open() else { return };
    let prompts = [
        "Hello, who are you?",
        REPETITIVE,
        "Zähle bis zehn.",
        "fn main() {",
    ];
    let prompts = prompts.map(|p| tiny.user(p));
    for (case, sampler) in samplers().into_iter().enumerate() {
        let alone: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                let engine = tiny.drafting(Policy::Off);
                run(&engine, request(p, 24, sampler.clone(), 11)).0
            })
            .collect();
        for (users, depth, together) in [(2, 1, 1), (2, 1, 2), (2, 3, 4), (4, 1, 4)] {
            let model = RefModel::load(&tiny.dir, WeightMode::Fp8).unwrap();
            let mut backend = RefBackend::new(model);
            backend.set_drafts_together(together);
            let engine = Engine::start(
                backend,
                EngineConfig {
                    eos: tiny.tokenizer.eos_id().into_iter().collect(),
                    draft: Policy::FixedDepth(depth),
                    lookup: false,
                    max_active: 4,
                    max_draft_rows: Some(8),
                    pass_rule: moe_engine::PassRule::Limits,
                    conversations_per_pass: 4,
                    draft_conversations: 4,
                    ..EngineConfig::default()
                },
            )
            .unwrap();
            let streams: Vec<_> = prompts[..users]
                .iter()
                .map(|p| {
                    engine
                        .generate(request(p, 24, sampler.clone(), 11))
                        .unwrap()
                })
                .collect();
            let tokens: Vec<Vec<u32>> = streams
                .into_iter()
                .map(|s| s.collect().unwrap().0)
                .collect();
            assert_eq!(
                tokens,
                alone[..users],
                "sampler {case}, {users} users, {depth}"
            );
            let stats = engine.stats();
            assert_eq!(stats.mtp_errors, 0);
            assert_eq!(stats.mtp_groups > 0, together > 1, "{}", stats.mtp_groups);
        }
    }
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
            // At temperature 1 the coupled MTP drafts of this model are always right (its
            // logits are nearly flat, so the shared noise decides); the gate then gives rows to
            // them that would otherwise go to the prediction. Count the accepted drafts of both.
            let all: u64 = stats.sources.iter().map(|s| s.accepted).sum();
            // Without the MTP source the prediction alone must carry the old count.
            let from_prediction = if mtp { 1 } else { least };
            assert!(
                source.accepted >= from_prediction && all >= least,
                "sampler {case}, {draft:?}, mtp {mtp}: {} of {all} accepted from the prediction",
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

/// MTP drafts drawn with the conversation's sampler (coupled) against greedy drafts, on both
/// tiny checkpoints: the same tokens as writing without drafts, and the acceptance of the
/// draft rows for both ways. The weights are random, so the numbers say little about a real
/// model; they are printed for the record (`--nocapture`).
#[test]
fn coupled_mtp_drafts_give_the_same_tokens_and_report_their_acceptance() {
    let Some(tiny) = Tiny::open() else { return };
    let Some(x32) = refcommon::Checkpoint::TinyX32.dir() else {
        return;
    };
    let prompts = [tiny.user("Hello, who are you?"), tiny.user(REPETITIVE)];
    for (name, dir) in [("tiny", tiny.dir.clone()), ("tiny-x32", x32)] {
        for sampler in [SamplerParams::default(), SamplerParams::greedy()] {
            let mut totals = [(0u64, 0u64); 2];
            let mut confidence = [0.0f64; 2];
            let mut steps = [0u64; 2];
            for (index, prompt) in prompts.iter().enumerate() {
                let seed = 40 + index as u64;
                let plain_engine = tiny.engine_from(
                    &dir,
                    EngineConfig {
                        draft: Policy::Off,
                        ..EngineConfig::default()
                    },
                );
                let plain = run(&plain_engine, request(prompt, 48, sampler.clone(), seed));
                for (way, coupled) in [true, false].into_iter().enumerate() {
                    let engine = tiny.engine_from(
                        &dir,
                        EngineConfig {
                            draft: Policy::FixedDepth(3),
                            lookup: false,
                            mtp_coupled: coupled,
                            ..EngineConfig::default()
                        },
                    );
                    let drafted = run(&engine, request(prompt, 48, sampler.clone(), seed));
                    assert_eq!(drafted.0, plain.0, "{name}, coupled {coupled}");
                    let stats = engine.stats();
                    assert_eq!(stats.mtp_errors, 0);
                    assert!(stats.mtp_steps > 0);
                    assert_eq!(
                        stats.mtp_picked_steps,
                        if coupled { stats.mtp_steps } else { 0 }
                    );
                    let source = &stats.sources[0];
                    totals[way].0 += source.accepted;
                    totals[way].1 += source.rows;
                    confidence[way] += stats.mtp_confidence_sum;
                    steps[way] += stats.mtp_steps;
                }
            }
            let rate = |(accepted, rows): (u64, u64)| accepted as f64 / rows.max(1) as f64;
            eprintln!(
                "{name}, temperature {}: coupled {}/{} = {:.3} (mean confidence {:.3}), \
                 greedy {}/{} = {:.3}",
                sampler.temperature,
                totals[0].0,
                totals[0].1,
                rate(totals[0]),
                confidence[0] / steps[0].max(1) as f64,
                totals[1].0,
                totals[1].1,
                rate(totals[1]),
            );
            if sampler.temperature == 0.0 {
                // Greedy decoding: both ways draft the argmax of the draft logits.
                assert_eq!(totals[0], totals[1], "{name}");
            }
        }
    }
}

/// The reference backend with a simpler proposal: drafts are drawn without the nucleus filter of
/// the request and from the first `listed` tokens only, as a head with a short list draws them.
/// Everything the engine checks them with is the reference as it is.
struct FreeDrafts {
    inner: RefBackend,
    listed: usize,
}

struct FreePicker {
    params: SamplerParams,
    seed: u64,
    listed: usize,
}

impl moe_core::DraftPicker for FreePicker {
    fn pick(&mut self, _: u64, position: u64, logits: &[f32]) -> Option<moe_core::DraftPick> {
        let logits = &logits[..self.listed.min(logits.len())];
        let choice = moe_sample::sample(logits, &self.params, self.seed, position).ok()?;
        Some(moe_core::DraftPick {
            token: choice.token,
            probability: 0.5,
        })
    }
}

impl Backend for FreeDrafts {
    type Error = <RefBackend as Backend>::Error;
    type Checkpoint = <RefBackend as Backend>::Checkpoint;

    fn desc(&self) -> &moe_core::ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Self::Error> {
        self.inner.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), Self::Error> {
        self.inner.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.inner.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<moe_core::PassOutput, Self::Error> {
        self.inner.forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        self.inner.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<Self::Checkpoint, Self::Error> {
        self.inner.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, point: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.inner.rollback(c, point)
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, Self::Error> {
        self.inner.export_state(c)
    }
    fn import_state(&mut self, c: u64, state: ConversationState) -> Result<(), Self::Error> {
        self.inner.import_state(c, state)
    }
    fn mtp_draft(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
    ) -> Result<moe_core::MtpDraft, Self::Error> {
        self.inner.mtp_draft(c, first, steps)
    }
    fn mtp_draft_with(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
        picker: &mut dyn moe_core::DraftPicker,
    ) -> Result<moe_core::PickedDraft, Self::Error> {
        let (params, seed) = picker.sampling(c).expect("the engine names its sampler");
        let mut free = FreePicker {
            params: SamplerParams {
                top_p: 1.0,
                ..params
            },
            seed,
            listed: self.listed,
        };
        self.inner.mtp_draft_with(c, first, steps, &mut free)
    }
}

/// A proposal without the nucleus filter changes no token, whether its drafts are taken, refused
/// at the first or at a later row, and whatever the seed; the next request goes on from the same
/// state.
#[test]
fn drafts_without_the_nucleus_filter_change_no_token() {
    let Some(tiny) = Tiny::open() else { return };
    let Some(x32) = refcommon::Checkpoint::TinyX32.dir() else {
        return;
    };
    let prompt = tiny.user("Hello, who are you?");
    let (mut taken, mut rows) = (0, 0);
    for (dir, temperature, top_p, top_k) in [
        (&tiny.dir, 1.0, 0.95, 0),
        (&x32, 1.0, 0.95, 0),
        (&x32, 1.0, 0.8, 0),
        (&x32, 0.7, 0.9, 40),
    ] {
        let sampler = SamplerParams {
            temperature,
            top_p,
            top_k,
            ..SamplerParams::default()
        };
        for seed in [3, 4] {
            // The answer, and one that goes on behind it.
            let both = |engine: &Engine| {
                let first = run(engine, request(&prompt, 40, sampler.clone(), seed)).0;
                let mut more = prompt.clone();
                more.extend(&first);
                more.extend(tiny.tokenizer.encode(" And more, please.").unwrap());
                let second = run(engine, request(&more, 16, sampler.clone(), seed + 9)).0;
                (first, second)
            };
            let plain = both(&tiny.engine_from(
                dir,
                EngineConfig {
                    draft: Policy::Off,
                    ..EngineConfig::default()
                },
            ));
            for (depth, listed) in [(1, usize::MAX), (3, usize::MAX), (2, 131_072)] {
                let engine = Engine::start(
                    FreeDrafts {
                        inner: RefBackend::new(RefModel::load(dir, WeightMode::Fp8).unwrap()),
                        listed,
                    },
                    EngineConfig {
                        eos: tiny.tokenizer.eos_id().into_iter().collect(),
                        draft: Policy::FixedDepth(depth),
                        lookup: false,
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    both(&engine),
                    plain,
                    "top_p {top_p}, depth {depth}, seed {seed}"
                );
                let stats = engine.stats();
                assert_eq!(stats.mtp_errors, 0);
                taken += stats.sources[0].accepted;
                rows += stats.sources[0].rows;
            }
        }
    }
    println!("{taken} of {rows} drafted rows taken");
    assert!(taken > 50 && rows - taken > 50, "{taken} of {rows}");
}

/// Two chats that share a long system text, alternating over three turns each, on the real
/// forward pass: each keeps its own state (every later turn reuses everything but the last
/// generated token), and the second chat starts from a copy of the shared prefix.
#[test]
fn two_chats_with_the_same_system_text_keep_their_cache() {
    let Some(tiny) = Tiny::open() else { return };
    let system = "You are a careful assistant. ".repeat(12);
    let first_message = |chat: usize| {
        tiny.prompt(vec![
            Message::system(system.as_str()),
            Message::user(if chat == 0 {
                "Tell me about rivers."
            } else {
                "Tell me about mountains."
            }),
        ])
    };
    for keys in [false, true] {
        let engine = tiny.drafting(Policy::Off);
        let mut chats: Vec<(Vec<u32>, Vec<u32>, u64)> = Vec::new();
        for (turn, chat) in [0usize, 1, 0, 1, 0, 1].into_iter().enumerate() {
            let prompt = match chats.get(chat) {
                Some((last_prompt, last_answer, _)) => {
                    let mut next = last_prompt.clone();
                    next.extend_from_slice(last_answer);
                    next.extend(tiny.tokenizer.encode(" And more, please.").unwrap());
                    next
                }
                None => first_message(chat),
            };
            let mut request = request(&prompt, 12, SamplerParams::default(), turn as u64);
            if keys {
                request.cache_key = Some(500 + chat as u64);
            }
            let (answer, summary) = run(&engine, request);
            let expected = chats
                .get(chat)
                .map(|(last_prompt, last_answer, _)| last_prompt.len() + last_answer.len() - 1);
            match expected {
                Some(expected) => assert_eq!(
                    summary.cached_tokens as usize,
                    expected,
                    "keys {keys}, turn {turn}: prompt {} tokens",
                    prompt.len()
                ),
                None if chat == 1 => assert!(
                    summary.cached_tokens >= 64,
                    "the second chat did not start from the shared system text"
                ),
                None => assert_eq!(summary.cached_tokens, 0),
            }
            eprintln!(
                "keys {keys}, turn {turn}, chat {chat}: prompt {} tokens, {} cached",
                prompt.len(),
                summary.cached_tokens
            );
            if chat < chats.len() {
                chats[chat] = (prompt, answer, turn as u64);
            } else {
                chats.push((prompt, answer, turn as u64));
            }
        }
        let stats = engine.stats();
        assert_eq!((stats.forks, stats.rollbacks, stats.held), (1, 0, 2));
        // The last turn of each chat gives the tokens of a fresh read.
        for (prompt, answer, seed) in &chats {
            let fresh = run(
                &tiny.drafting(Policy::Off),
                request(prompt, 12, SamplerParams::default(), *seed),
            );
            assert_eq!(&fresh.0, answer, "keys {keys}");
        }
    }
}

/// The reference backend draws the tokens itself: the same tokens as reading the logits and
/// drawing in the engine, for three samplers and every policy, and no logit row is read without
/// log probabilities.
#[test]
fn backend_drawn_tokens_equal_host_drawn_tokens() {
    let Some(tiny) = Tiny::open() else { return };
    let prompts = [tiny.user("Hello, who are you?"), tiny.user(REPETITIVE)];
    for (case, sampler) in samplers().into_iter().enumerate() {
        for prompt in &prompts {
            for draft in [
                Policy::Off,
                Policy::Gate,
                Policy::FixedDepth(2),
                Policy::All,
            ] {
                let run_with = |backend_picks: bool| {
                    let engine = tiny.engine(EngineConfig {
                        draft,
                        backend_picks,
                        ..EngineConfig::default()
                    });
                    let (tokens, _) = run(&engine, request(prompt, 32, sampler.clone(), 13));
                    (tokens, engine.stats())
                };
                let (host, host_stats) = run_with(false);
                let (drawn, stats) = run_with(true);
                assert_eq!(drawn, host, "sampler {case}, {draft:?}");
                assert_eq!(host_stats.logit_rows_read, host_stats.rows);
                assert_eq!(stats.logit_rows_read, 0);
                assert_eq!(stats.picked_rows, stats.rows);
            }
        }
    }
}

/// Exact reuse on the reference: turns, a second chat on the same system text, an edited turn
/// and a repeated prompt answer like a fresh engine, and only whole groups of tokens are kept.
#[test]
fn exact_reuse_gives_the_tokens_of_a_fresh_read() {
    let Some(tiny) = Tiny::open() else { return };
    let config = || EngineConfig {
        draft: Policy::Gate,
        max_active: 1,
        max_held: 2,
        exact_reuse: Some(moe_engine::ExactReuse {
            step: 4,
            min: 32,
            native: false,
            parts: tiny.tokenizer.special_id("[INST]").into_iter().collect(),
            grid: 4096,
            slack: 0,
        }),
        ..EngineConfig::default()
    };
    let system =
        "You keep the logbook of a lighthouse. Answer briefly and name the hour. ".repeat(6);
    let chat = |rest: &[(&str, &str)], last: &str| {
        let mut messages = vec![Message::system(system.as_str())];
        for (question, answer) in rest {
            messages.push(Message::user(*question));
            messages.push(Message::assistant(*answer));
        }
        messages.push(Message::user(last));
        tiny.prompt(messages)
    };
    let prompts = [
        chat(&[], "Who came by today, and when?"),
        chat(&[], "Is the lamp lit?"),
        chat(
            &[("Who came by today, and when?", "The baker, at nine.")],
            "And then?",
        ),
        chat(
            &[("Who came by today, and when?", "The baker, at ten.")],
            "And then?",
        ),
        chat(&[("Is the lamp lit?", "Since six.")], "Until when?"),
        chat(&[], "Is the lamp lit?"),
    ];
    let warm = tiny.engine(config());
    for (i, prompt) in prompts.iter().enumerate() {
        let r = || request(prompt, 16, SamplerParams::default(), 40 + i as u64);
        let (tokens, summary) = run(&warm, r());
        let (fresh, cold) = run(&tiny.engine(config()), r());
        assert_eq!(cold.cached_tokens, 0);
        assert_eq!(
            tokens, fresh,
            "prompt {i}, {} reused",
            summary.cached_tokens
        );
        assert_eq!(summary.cached_tokens % 4, 0);
        assert_eq!(summary.cached_tokens > 0, i > 0, "prompt {i}");
    }
}

/// Long chains copied from the conversation give the same tokens as plain writing (greedy
/// output of this model runs into repetitions). Chains that break: the test below and the
/// random models of `moe-draft`.
#[test]
fn copied_chains_give_exactly_the_tokens_of_plain_writing() {
    let Some(tiny) = Tiny::open() else { return };
    let (mut rows, mut accepted) = (0, 0);
    for (case, text) in ["Hello, who are you?", REPETITIVE].into_iter().enumerate() {
        let prompt = tiny.user(text);
        for (s, sampler) in samplers().into_iter().take(2).enumerate() {
            let ask = || request(&prompt, 120, sampler.clone(), 31);
            let (plain, plain_summary) = run(&tiny.drafting(Policy::Off), ask());
            for (max_rows, start, min_match, wide_rows) in
                [(8, 8, 3, 0), (128, 1, 1, 0), (4, 8, 3, 8)]
            {
                let engine = tiny.engine(EngineConfig {
                    draft: Policy::FixedDepth(1),
                    copy: CopyConfig {
                        max_rows,
                        wide_rows,
                        start,
                        min_match,
                        resume: 2,
                        edits: wide_rows > 0,
                        blocks: if wide_rows > 0 { 128 } else { 0 },
                    },
                    max_rows_per_pass: 128,
                    ..EngineConfig::default()
                });
                let (tokens, summary) = run(&engine, ask());
                let what =
                    format!("text {case}, sampler {s}, {max_rows}/{wide_rows} rows from {start}");
                assert_eq!(tokens, plain, "{what}");
                assert_eq!(summary.finish, plain_summary.finish, "{what}");
                let stats = engine.stats();
                assert_eq!(
                    stats.passes + stats.accepted_draft_rows,
                    tokens.len() as u64,
                    "{what}"
                );
                rows += stats.copied.rows;
                accepted += stats.copied.accepted;
            }
        }
    }
    eprintln!("tiny model: {accepted} of {rows} copied rows accepted");
    assert!(accepted > 0);
}

/// Taking back the end of a long chain leaves the state of a conversation that never saw it.
#[test]
fn the_end_of_a_long_chain_is_taken_back() {
    let Some(tiny) = Tiny::open() else { return };
    let mut backend = RefBackend::new(RefModel::load(&tiny.dir, WeightMode::Fp8).unwrap());
    let options = PassOptions { mtp_context: true };
    let tokens: Vec<u32> = tiny
        .user(REPETITIVE)
        .into_iter()
        .cycle()
        .take(180)
        .collect();
    let chain = |c: u64, at: usize, n: usize| -> Vec<RowRequest> {
        (0..n)
            .map(|i| RowRequest {
                row: Row {
                    conversation: c,
                    position: (at + i) as u64,
                    parent: i.checked_sub(1).map(|p| p as u32),
                },
                token: tokens[at + i],
                logits: true,
            })
            .collect()
    };
    let prefix = 40;
    let mut state = |keep: usize, rows: usize| -> (ConversationState, Vec<u32>) {
        let c = 1;
        backend.open(c).unwrap();
        backend.forward(&chain(c, 0, prefix), &options).unwrap();
        backend
            .commit(&(0..prefix as u32).collect::<Vec<_>>())
            .unwrap();
        let mut at = prefix;
        while at < prefix + keep {
            backend.forward(&chain(c, at, rows), &options).unwrap();
            let n = rows.min(prefix + keep - at);
            backend.commit(&(0..n as u32).collect::<Vec<_>>()).unwrap();
            at += n;
        }
        let state = backend.export_state(c).unwrap();
        let next = backend.forward(&chain(c, at, 1), &options).unwrap();
        let bits = next
            .logits(0)
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        backend.close(c).unwrap();
        (state, bits)
    };
    for keep in [1, 7, 33, 64] {
        let single = state(keep, 1);
        for rows in [8, 64, 128] {
            assert!(state(keep, rows) == single, "{keep} of {rows} rows kept");
        }
    }
}

/// The reference backend with the limit of a write path: long chains only while `takes`.
struct Blocks {
    inner: RefBackend,
    takes: bool,
    prompt: u64,
    longest: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Backend for Blocks {
    type Error = <RefBackend as Backend>::Error;
    type Checkpoint = <RefBackend as Backend>::Checkpoint;

    fn desc(&self) -> &moe_core::ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Self::Error> {
        self.inner.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), Self::Error> {
        self.inner.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.inner.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<moe_core::PassOutput, Self::Error> {
        if rows[0].row.position >= self.prompt {
            let order = std::sync::atomic::Ordering::Relaxed;
            self.longest.fetch_max(rows.len(), order);
        }
        self.inner.forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        self.inner.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<Self::Checkpoint, Self::Error> {
        self.inner.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, point: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.inner.rollback(c, point)
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, Self::Error> {
        self.inner.export_state(c)
    }
    fn import_state(&mut self, c: u64, state: ConversationState) -> Result<(), Self::Error> {
        self.inner.import_state(c, state)
    }
    fn mtp_draft(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
    ) -> Result<moe_core::MtpDraft, Self::Error> {
        self.inner.mtp_draft(c, first, steps)
    }
    fn takes_chain(&mut self, _: usize) -> Result<bool, Self::Error> {
        Ok(self.takes)
    }
}

/// Where the backend cannot take a block now, no pass has more rows than the usual chains, and
/// the tokens stay the same.
#[test]
fn a_block_waits_for_a_backend_that_takes_it() {
    let Some(tiny) = Tiny::open() else { return };
    let prompt = tiny.user(REPETITIVE);
    let mut all = Vec::new();
    for takes in [false, true] {
        let longest = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model = RefModel::load(&tiny.dir, WeightMode::Fp8).unwrap();
        let engine = Engine::start(
            Blocks {
                inner: RefBackend::new(model),
                takes,
                prompt: prompt.len() as u64,
                longest: longest.clone(),
            },
            EngineConfig {
                draft: Policy::FixedDepth(1),
                copy: CopyConfig {
                    blocks: 128,
                    ..CopyConfig::up_to(8)
                },
                ..EngineConfig::default()
            },
        )
        .unwrap();
        // Long enough that a block may be lost.
        let ask = request(&prompt, 1200, SamplerParams::greedy(), 31);
        let (tokens, _) = run(&engine, ask);
        let rows = longest.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            if takes { rows >= 32 } else { rows <= 8 },
            "{takes}: {rows} rows, {:?}, {} tokens",
            engine.stats().copied,
            tokens.len()
        );
        all.push(tokens);
    }
    assert_eq!(all[0], all[1]);
}

/// Where a row was computed, and the most likely token after it.
type Computed = std::collections::BTreeMap<u64, (bool, u32)>;

/// `--prompt-weights original` with `--copy-blocks`: chains of 32 rows and more, those of prompts
/// and the blocks of an answer, are computed with other weights than single rows. Both go on in one
/// conversation.
struct TwoWeights {
    written: RefBackend,
    prompts: RefBackend,
    /// The rows of the pass under way: conversation, whether by `prompts`, position and best token.
    pass: (u64, bool, Vec<(u64, u32)>),
    kept: std::sync::Arc<std::sync::Mutex<Computed>>,
}

impl Backend for TwoWeights {
    type Error = <RefBackend as Backend>::Error;
    type Checkpoint = <RefBackend as Backend>::Checkpoint;

    fn desc(&self) -> &moe_core::ModelDesc {
        self.written.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Self::Error> {
        self.prompts.open(c)?;
        self.written.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), Self::Error> {
        self.prompts.close(c)?;
        self.written.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.written.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<moe_core::PassOutput, Self::Error> {
        let c = rows[0].row.conversation;
        let long = rows.len() >= 32;
        // The tokens of every row are wanted here, also where the engine does not ask.
        let all: Vec<RowRequest> = rows
            .iter()
            .map(|r| RowRequest { logits: true, ..*r })
            .collect();
        let out = if long {
            self.prompts
                .import_state(c, self.written.export_state(c)?)?;
            self.prompts.forward(&all, options)?
        } else {
            self.written.forward(&all, options)?
        };
        let best = |i: usize| {
            let l = out.logits(i).unwrap();
            (0..l.len()).fold(0, |b, t| if l[t] > l[b] { t } else { b }) as u32
        };
        let seen = rows.iter().enumerate();
        self.pass = (
            c,
            long,
            seen.map(|(i, r)| (r.row.position, best(i))).collect(),
        );
        Ok(out)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        let (c, long, seen) = &self.pass;
        if *long {
            self.prompts.commit(rows)?;
            self.written
                .import_state(*c, self.prompts.export_state(*c)?)?;
        } else {
            self.written.commit(rows)?;
        }
        let mut kept = self.kept.lock().unwrap();
        for r in rows {
            let (position, best) = seen[*r as usize];
            kept.insert(position, (*long, best));
        }
        Ok(())
    }
    fn checkpoint(&mut self, c: u64) -> Result<Self::Checkpoint, Self::Error> {
        self.written.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, point: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.written.rollback(c, point)
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, Self::Error> {
        self.written.export_state(c)
    }
    fn import_state(&mut self, c: u64, state: ConversationState) -> Result<(), Self::Error> {
        self.written.import_state(c, state)
    }
    fn mtp_draft(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
    ) -> Result<moe_core::MtpDraft, Self::Error> {
        self.written.mtp_draft(c, first, steps)
    }
    fn takes_chain(&mut self, _: usize) -> Result<bool, Self::Error> {
        Ok(true)
    }
}

/// Prompts read with other weights than those that write, and long copied passages checked where
/// prompts are read: every token is the best one of the row before it, whichever weights computed
/// that row; without blocks no row of the answer is computed with the weights for prompts; and the
/// same request gives the same answer.
#[test]
fn blocks_are_checked_with_the_weights_that_read_prompts() {
    let Some(tiny) = Tiny::open() else { return };
    let prompt = tiny.user(REPETITIVE);
    let answer = |blocks: usize| {
        let kept = std::sync::Arc::new(std::sync::Mutex::new(Computed::new()));
        let load = |mode| RefBackend::new(RefModel::load(&tiny.dir, mode).unwrap());
        let engine = Engine::start(
            TwoWeights {
                written: load(WeightMode::Bf16),
                prompts: load(WeightMode::Fp8),
                pass: Default::default(),
                kept: kept.clone(),
            },
            EngineConfig {
                draft: Policy::FixedDepth(1),
                copy: CopyConfig {
                    blocks,
                    ..CopyConfig::up_to(8)
                },
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let ask = request(&prompt, 1200, SamplerParams::greedy(), 31);
        let (tokens, _) = run(&engine, ask);
        drop(engine);
        let kept = kept.lock().unwrap().clone();
        (tokens, kept)
    };
    let last = prompt.len() as u64 - 1;
    for blocks in [0, 128] {
        let (tokens, rows) = answer(blocks);
        for (i, t) in tokens.iter().enumerate() {
            let (_, best) = rows[&(last + i as u64)];
            assert_eq!(*t, best, "{blocks}: token {i}");
        }
        let long = |from: u64, to: u64| rows.range(from..to).filter(|(_, r)| r.0).count();
        assert!(long(0, last) >= 32, "the prompt was read by the other path");
        let checked = long(last + 1, u64::MAX);
        assert_eq!(checked > 0, blocks > 0, "{checked} rows in blocks");
        eprintln!("blocks {blocks}: {checked} of {} rows", tokens.len());
        // Which rows are computed where must not depend on how fast the passes were.
        for _ in 0..3 {
            let again = answer(blocks);
            assert!(
                tokens == again.0 && rows == again.1,
                "{blocks}: not repeatable"
            );
        }
    }
}
