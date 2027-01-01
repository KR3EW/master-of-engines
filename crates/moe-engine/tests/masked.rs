//! Answers under a token mask on the toy backend: the grammar is always kept, drafts change
//! nothing, and who has no mask does not notice those who have one.

#[path = "../../moe-server/tests/common/json_mask.rs"]
mod json_mask;

use std::time::Duration;

use json_mask::{ByteJson, MaskedToyCodec};
use moe_engine::toy::ToyBackend;
use moe_engine::{
    CopyConfig, Engine, EngineConfig, Finish, OutputMask, Policy, Request, SamplerParams,
    SubmitError, Summary,
};
use moe_grammar::{MaskError, TokenMask};
use moe_server::{Grammar, OutputShape, ToolShape, ToyCodec};

const VOCAB: usize = 512;
const EOS: u32 = ToyCodec::EOS;

fn config(draft: Policy) -> EngineConfig {
    EngineConfig {
        draft,
        eos: vec![EOS],
        ..EngineConfig::default()
    }
}

fn toy(error: f32) -> ToyBackend {
    ToyBackend::new(VOCAB, 3).with_mtp_error(error)
}

/// The model likes to end its reasoning, and everything else too early.
fn samplers() -> Vec<SamplerParams> {
    let bias = [
        (EOS, 3.0),
        (ToyCodec::END_THINK, 4.5),
        (ToyCodec::TOOL_CALLS, 2.0),
    ];
    let filtered = SamplerParams {
        temperature: 1.2,
        top_k: 30,
        top_p: 0.9,
        min_p: 0.02,
        logit_bias: Vec::new(),
    };
    [SamplerParams::greedy(), SamplerParams::default(), filtered]
        .map(|p| p.with_logit_bias(bias))
        .to_vec()
}

fn json_shape() -> OutputShape {
    OutputShape {
        grammar: Some(Grammar::JsonObject),
        ..OutputShape::default()
    }
}

fn tool(name: &str, strict: bool) -> ToolShape {
    ToolShape::new(name, strict, Some("{}"), "tools".to_owned())
}

fn shapes() -> Vec<(&'static str, OutputShape)> {
    let tools = vec![
        tool("read", true),
        tool("readme", false),
        tool("write", true),
    ];
    let required = OutputShape {
        tools: tools.clone(),
        must_call: true,
        ..OutputShape::default()
    };
    let named = OutputShape {
        tools: tools[1..2].to_vec(),
        one_call: true,
        ..required.clone()
    };
    let strict = OutputShape {
        tools: tools.clone(),
        ..OutputShape::default()
    };
    let either = OutputShape {
        tools,
        ..json_shape()
    };
    vec![
        ("json", json_shape()),
        ("required", required),
        ("named", named),
        ("strict", strict),
        ("either", either),
    ]
}

fn mask(shape: &OutputShape) -> OutputMask {
    shape.mask(&MaskedToyCodec { thinks: true }, false).unwrap()
}

fn request(user: u32, sampler: &SamplerParams, seed: u64, mask: Option<OutputMask>) -> Request {
    let text = format!("{{\"a\":1,\"b\":{user}}} and again {{\"a\":1,\"b\":{user}}}");
    Request {
        sampler: sampler.clone(),
        seed: Some(seed),
        mask,
        ..Request::new(ToyCodec::text(&text), 400)
    }
}

fn run(engine: &Engine, request: Request) -> (Vec<u32>, Summary) {
    engine.generate(request).unwrap().collect().unwrap()
}

/// The answer token by token, from the definition: no engine, no drafts.
fn by_hand(request: &Request) -> Vec<u32> {
    let mut output = request.mask.as_ref().unwrap().follow(VOCAB, &[EOS]);
    let mut all = request.prompt.clone();
    let mut answer = Vec::new();
    while answer.len() < request.max_tokens as usize {
        let logits = ToyBackend::logits_after(VOCAB, &all);
        let (params, seed) = (&request.sampler, request.seed.unwrap());
        let token = output.draw(&logits, params, seed, all.len() as u64);
        let token = token.unwrap().token;
        all.push(token);
        answer.push(token);
        if token == EOS {
            break;
        }
        output.accept(token).unwrap();
    }
    answer
}

/// Checks the form of an answer with nothing of the mask: control tokens, names and JSON.
fn check(kind: &str, answer: &[u32], finish: &Finish) {
    let text = ToyCodec::render(answer);
    if *finish != Finish::Eos {
        assert_eq!(*finish, Finish::Length, "{kind}: {text}");
        assert_eq!(answer.len(), 400);
        return;
    }
    let answer = &answer[..answer.len() - 1];
    assert!(!answer.contains(&EOS));
    let rest = match answer.iter().position(|&t| t == ToyCodec::END_THINK) {
        Some(end) if kind != "strict" => {
            assert_eq!(answer[0], ToyCodec::THINK, "{kind}: {text}");
            assert!(answer[1..end].iter().all(|&t| t >= 256), "{kind}: {text}");
            &answer[end + 1..]
        }
        _ => answer,
    };
    let object = |tokens: &[u32]| {
        let json: serde_json::Value = serde_json::from_str(&ToyCodec::render(tokens))
            .unwrap_or_else(|e| panic!("{kind}: {e}: {text}"));
        assert!(json.is_object());
    };
    let mut parts = rest.split(|&t| t == ToyCodec::TOOL_CALLS);
    let before = parts.next().unwrap();
    let calls: Vec<_> = parts.collect();
    match kind {
        "json" => assert!(calls.is_empty()),
        "required" => assert!(before.is_empty() && !calls.is_empty(), "{text}"),
        "named" => assert!(before.is_empty() && calls.len() == 1, "{text}"),
        "either" => assert!(before.is_empty() != calls.is_empty(), "{text}"),
        _ => {}
    }
    if kind != "strict" && !before.is_empty() {
        object(before);
    }
    for call in calls {
        let args = call.iter().position(|&t| t == ToyCodec::ARGS);
        let args = args.unwrap_or_else(|| panic!("{kind}: no arguments: {text}"));
        let name = ToyCodec::render(&call[..args]);
        let known: &[&str] = match kind {
            "named" => &["readme"],
            _ => &["read", "readme", "write"],
        };
        assert!(known.contains(&name.as_str()), "{kind}: {name}");
        if kind != "strict" || name != "readme" {
            object(&call[args + 1..]);
        }
    }
}

/// Every way to draft, on the device and on the host, with copied chains and blocks: the
/// answer is the one drawn token by token.
#[test]
fn drafts_never_change_a_masked_answer() {
    let copy = CopyConfig {
        blocks: 64,
        ..CopyConfig::up_to(8)
    };
    let ways = [
        (Policy::Off, true, CopyConfig::default()),
        (Policy::Gate, true, CopyConfig::default()),
        (Policy::All, true, copy),
        (Policy::OneOrTwo, true, copy),
        (Policy::FixedDepth(3), true, CopyConfig::default()),
        (Policy::FixedDepth(3), false, copy),
        (Policy::Off, false, CopyConfig::default()),
    ];
    let mut ended = 0;
    let (mut accepted, mut discarded) = (0, 0);
    let mut openings = (0, 0);
    for (draft, backend_picks, copy) in ways {
        let engine = Engine::start(
            toy(1.5),
            EngineConfig {
                backend_picks,
                copy,
                ..config(draft)
            },
        )
        .unwrap();
        for (kind, shape) in shapes() {
            for sampler in samplers() {
                for seed in 0..6 {
                    // Nothing expected, the marker of the reasoning, or what the form may forbid.
                    let expected = [None, Some(ToyCodec::THINK), Some(u32::from(b'}'))];
                    let r = Request {
                        opening: expected[seed as usize % 3],
                        ..request(seed as u32, &sampler, seed, Some(mask(&shape)))
                    };
                    let want = by_hand(&r);
                    let (got, summary) = run(&engine, r);
                    let what = format!("{kind} {draft:?} {backend_picks} {seed}");
                    assert_eq!(ToyCodec::render(&got), ToyCodec::render(&want), "{what}");
                    check(kind, &got, &summary.finish);
                    ended += u32::from(summary.finish == Finish::Eos);
                }
            }
        }
        let stats = engine.stats();
        accepted += stats.accepted_draft_rows;
        discarded += stats.discarded_rows;
        openings.0 += stats.openings.rows;
        openings.1 += stats.openings.accepted;
    }
    assert!(openings.1 > 0 && openings.0 > openings.1, "{openings:?}");
    assert!(ended > 300, "{ended}");
    assert!(
        accepted > 1000 && discarded > 1000,
        "{accepted} {discarded}"
    );
}

/// Masked and free answers in the same passes: each is what it is alone.
#[test]
fn users_with_and_without_a_mask_share_passes() {
    for draft in [Policy::Off, Policy::FixedDepth(2), Policy::OneOrTwo] {
        let shapes = shapes();
        let samplers = samplers();
        let requests: Vec<Request> = (0..12u32)
            .map(|i| {
                let sampler = &samplers[i as usize % 3];
                let mask = (i % 2 == 0).then(|| mask(&shapes[i as usize / 2 % 5].1));
                let mut r = request(i, sampler, u64::from(i), mask);
                if r.mask.is_none() {
                    // It writes on beside the others.
                    r.sampler = r.sampler.with_logit_bias([(EOS, f32::NEG_INFINITY)]);
                }
                r.logprobs = (i % 3 == 0).then_some(2);
                r
            })
            .collect();
        let alone: Vec<Vec<u32>> = requests
            .iter()
            .map(|r| run(&Engine::start(toy(1.5), config(draft)).unwrap(), r.clone()).0)
            .collect();
        let engine = Engine::start(
            toy(1.5)
                .with_pass_delay(Duration::from_millis(1))
                .with_drafts_together(4),
            EngineConfig {
                max_active: 6,
                ..config(draft)
            },
        )
        .unwrap();
        let running: Vec<_> = requests
            .into_iter()
            .map(|r| engine.generate(r).unwrap())
            .collect();
        for (i, (running, alone)) in running.into_iter().zip(alone).enumerate() {
            assert_eq!(running.collect().unwrap().0, alone, "{draft:?} user {i}");
        }
        let stats = engine.stats();
        assert!(stats.rows > 2 * stats.passes, "nobody shared a pass");
    }
}

/// A mask that allows everything, and one that calls all of it free, change no token.
#[test]
fn a_mask_that_allows_everything_changes_nothing() {
    #[derive(Clone)]
    struct All;
    impl TokenMask for All {
        fn fill(&mut self, allowed: &mut [u64]) {
            allowed.fill(u64::MAX);
        }
        fn accept(&mut self, _: u32) -> Result<(), MaskError> {
            Ok(())
        }
        fn rollback(&mut self, _: usize) -> Result<(), MaskError> {
            Ok(())
        }
        fn may_end(&self) -> bool {
            true
        }
        fn clone_box(&self) -> Box<dyn TokenMask> {
            Box::new(self.clone())
        }
    }
    let engine = Engine::start(toy(1.0), config(Policy::FixedDepth(2))).unwrap();
    for sampler in samplers() {
        for seed in 0..10 {
            let ask = |mask| {
                let r = request(1, &sampler, seed, mask);
                run(
                    &engine,
                    Request {
                        logprobs: Some(3),
                        ..r
                    },
                )
            };
            let plain = ask(None);
            for free in [false, true] {
                let mask = OutputMask::new(Box::new(All)).with_free(free, &[], &[]);
                let masked = ask(Some(mask));
                assert_eq!(masked.0, plain.0);
                assert_eq!(masked.1.finish, plain.1.finish);
            }
        }
    }
}

/// Everything up to the token 300, even tokens after it.
#[derive(Clone, Default)]
struct EvenBehind(Vec<u32>);

impl EvenBehind {
    fn begun(&self) -> bool {
        self.0.contains(&300)
    }
}

impl TokenMask for EvenBehind {
    fn fill(&mut self, allowed: &mut [u64]) {
        let every_other = 0x5555_5555_5555_5555;
        allowed.fill(if self.begun() { every_other } else { u64::MAX });
    }
    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        if self.begun() && !token.is_multiple_of(2) {
            return Err(MaskError::Rejected { token });
        }
        self.0.push(token);
        Ok(())
    }
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        self.0.truncate(self.0.len() - tokens);
        Ok(())
    }
    fn may_end(&self) -> bool {
        self.0.len() > 40
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

/// With `top_k` an allowed token can win among all tokens and another one among the allowed
/// ones. Which draw counts changes inside a pass, behind the draft token that ends the free
/// stretch.
#[test]
fn a_free_stretch_can_end_inside_a_pass() {
    let mask = OutputMask::new(Box::new(EvenBehind::default())).with_free(true, &[], &[300]);
    let sampler = SamplerParams {
        top_k: 4,
        min_p: 0.0,
        ..SamplerParams::default()
    }
    .with_logit_bias([(300, 3.0)]);
    for draft in [Policy::Off, Policy::All] {
        let engine = Engine::start(toy(0.0), config(draft)).unwrap();
        for seed in 0..60 {
            let r = Request {
                max_tokens: 60,
                ..request(seed as u32, &sampler, seed, Some(mask.clone()))
            };
            assert_eq!(run(&engine, r.clone()).0, by_hand(&r), "{draft:?} {seed}");
        }
        let accepted = engine.stats().accepted_draft_rows;
        assert_eq!(accepted > 100, draft == Policy::All, "{accepted}");
    }
}

/// In free text no row brings its logits to the host.
#[test]
fn free_text_is_drawn_where_it_was_before() {
    let backend = toy(1.0);
    let counters = backend.counters();
    let engine = Engine::start(backend, config(Policy::FixedDepth(2))).unwrap();
    let (_, shape) = shapes().remove(3);
    let quiet = SamplerParams::default().with_logit_bias([
        (EOS, f32::NEG_INFINITY),
        (ToyCodec::TOOL_CALLS, f32::NEG_INFINITY),
    ]);
    let plain = run(&engine, request(1, &quiet, 3, None)).0;
    let masked = run(&engine, request(1, &quiet, 3, Some(mask(&shape)))).0;
    assert_eq!(plain, masked);
    assert_eq!(plain.len(), 400);
    let read = &counters.logit_rows_returned;
    assert_eq!(read.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// Allows one text and then neither a token nor the end.
#[derive(Clone)]
struct DeadEnd(ByteJson);

impl TokenMask for DeadEnd {
    fn fill(&mut self, allowed: &mut [u64]) {
        self.0.fill(allowed);
    }
    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        self.0.accept(token)
    }
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        self.0.rollback(tokens)
    }
    fn may_end(&self) -> bool {
        false
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

#[test]
fn a_mask_without_a_way_on_ends_its_own_answer_only() {
    for draft in [Policy::Off, Policy::All] {
        let engine = Engine::start(
            toy(0.0).with_pass_delay(Duration::from_millis(2)),
            config(draft),
        )
        .unwrap();
        let sampler = SamplerParams::default().with_logit_bias([(EOS, f32::NEG_INFINITY)]);
        let alone = run(&engine, request(1, &sampler, 1, None)).0;
        let beside = engine.generate(request(1, &sampler, 1, None)).unwrap();
        let dead = OutputMask::new(Box::new(DeadEnd(ByteJson::exactly("[1]"))));
        let (tokens, summary) = run(&engine, request(2, &samplers()[1], 2, Some(dead)));
        assert_eq!(ToyCodec::render(&tokens), "[1]");
        let Finish::Error(message) = summary.finish else {
            panic!("{:?}", summary.finish);
        };
        assert!(message.contains("output format"), "{message}");
        assert_eq!(beside.collect().unwrap().0, alone);
        // The engine goes on, and so does the conversation.
        let r = request(2, &samplers()[1], 2, Some(mask(&json_shape())));
        assert_eq!(run(&engine, r.clone()).0, by_hand(&r));
    }
}

#[test]
fn a_mask_needs_an_end_token() {
    let without = EngineConfig {
        eos: Vec::new(),
        ..config(Policy::Off)
    };
    let engine = Engine::start(toy(0.0), without).unwrap();
    let r = request(1, &SamplerParams::greedy(), 1, Some(mask(&json_shape())));
    assert!(matches!(engine.generate(r), Err(SubmitError::Invalid(_))));
}
