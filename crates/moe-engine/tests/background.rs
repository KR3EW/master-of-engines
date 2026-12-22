//! A request in the background (a client that prepares its summary) beside one a person waits for,
//! with one conversation at a time as `moe serve` runs for one user.
//!
//! Needs `MOE_TINY_MODEL_DIR` like `tiny.rs`; every test skips itself with a note without it.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use moe_engine::{Engine, EngineConfig, Event, Finish, Generation, Policy, Request, SamplerParams};
use moe_ref::{RefBackend, RefModel, WeightMode};

/// Tokens the summary writes, and those of the question beside it.
const LONG: u32 = 160;
const SHORT: u32 = 6;

fn config(background: bool) -> Option<(PathBuf, EngineConfig)> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let config = EngineConfig {
        draft: Policy::Gate,
        max_active: 1,
        prefill_chunk: 16,
        background,
        ..EngineConfig::default()
    };
    Some((dir, config))
}

fn start((dir, config): (PathBuf, EngineConfig)) -> Engine {
    let model = RefModel::load(&dir, WeightMode::Fp8).unwrap();
    Engine::start(RefBackend::new(model), config).unwrap()
}

fn engine(background: bool) -> Option<Engine> {
    config(background).map(start)
}

fn text(seed: u32, len: u32) -> Vec<u32> {
    (0..len)
        .map(|i| 100 + (seed.wrapping_mul(7919).wrapping_add(i * i * 31 + i * 17)) % 400)
        .collect()
}

fn request(prompt: Vec<u32>, max_tokens: u32, background: bool) -> Request {
    Request {
        seed: Some(11),
        sampler: SamplerParams::default(),
        background,
        ..Request::new(prompt, max_tokens)
    }
}

fn summary() -> Request {
    request(text(1, 200), LONG, true)
}

fn question() -> Request {
    request(text(2, 40), SHORT, false)
}

fn alone(request: Request, background: bool) -> Vec<u32> {
    let (tokens, end) = engine(background)
        .unwrap()
        .generate(request)
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(end.finish, Finish::Length);
    tokens
}

/// Where the summary is when the question comes.
#[derive(Clone, Copy, Debug)]
enum At {
    Reading,
    Written(usize),
}

struct Beside {
    summary: Vec<u32>,
    question: Vec<u32>,
    /// Whether the summary was over when the question had its answer.
    summary_first: bool,
    waited: Duration,
}

fn rest(generation: &Generation, mut tokens: Vec<u32>) -> (Vec<u32>, Instant) {
    loop {
        match generation.recv().expect("the engine is gone") {
            Event::Prompt { .. } => {}
            Event::Token { id, .. } => tokens.push(id),
            Event::End(end) => {
                assert_eq!(end.finish, Finish::Length);
                return (tokens, Instant::now());
            }
        }
    }
}

fn beside(engine: &Engine, at: At) -> Beside {
    let long = engine.generate(summary()).unwrap();
    let mut begun = Vec::new();
    loop {
        let event = long.recv().expect("the engine is gone");
        match (at, event) {
            (
                At::Reading,
                Event::Prompt {
                    processed, total, ..
                },
            ) if processed > 0 && processed < total - 1 => {
                break;
            }
            (_, Event::Token { id, .. }) => begun.push(id),
            (_, Event::End(end)) => panic!("over too early: {:?}", end.finish),
            _ => {}
        }
        if matches!(at, At::Written(n) if begun.len() >= n) {
            break;
        }
    }
    let asked = Instant::now();
    let short = engine.generate(question()).unwrap();
    std::thread::scope(|s| {
        let long = s.spawn(move || rest(&long, begun));
        let (question, answered) = rest(&short, Vec::new());
        let (summary, over) = long.join().unwrap();
        Beside {
            summary,
            question,
            summary_first: over < answered,
            waited: answered - asked,
        }
    })
}

const PLACES: [At; 4] = [
    At::Reading,
    At::Written(1),
    At::Written(40),
    At::Written(120),
];

/// What happens without the switch: the question waits for the whole summary.
#[test]
fn without_the_switch_a_question_waits_for_the_whole_summary() {
    let Some(engine) = engine(false) else { return };
    let (want, answer) = (alone(summary(), false), alone(question(), false));
    let start = Instant::now();
    let (_, end) = engine.generate(question()).unwrap().collect().unwrap();
    let quiet = start.elapsed();
    assert_eq!(end.finish, Finish::Length);
    for at in PLACES {
        let got = beside(&engine, at);
        println!(
            "{at:?}: alone {quiet:.1?}, beside the summary {:.1?}",
            got.waited
        );
        assert!(got.summary_first, "{at:?}: the question did not wait");
        assert_eq!(
            (got.summary, got.question),
            (want.clone(), answer.clone()),
            "{at:?}"
        );
    }
}

/// With it the summary stops for the question and goes on afterwards, with the same tokens.
#[test]
fn a_summary_in_the_background_gives_way_and_keeps_its_tokens() {
    let Some(engine) = engine(true) else { return };
    let (want, answer) = (alone(summary(), true), alone(question(), true));
    for at in PLACES {
        let got = beside(&engine, at);
        println!("{at:?}: beside the summary {:.1?}", got.waited);
        assert!(
            !got.summary_first,
            "{at:?}: the question waited for the summary"
        );
        assert_eq!(
            (got.summary, got.question),
            (want.clone(), answer.clone()),
            "{at:?}"
        );
    }
}

/// A question that takes long: the summary still gets a token now and then, on its own.
#[test]
fn a_summary_does_not_fall_silent_beside_a_long_answer() {
    let Some(mut config) = config(true) else {
        return;
    };
    config.1.background_pass_after = Duration::from_millis(20);
    let engine = start(config);
    let long = engine.generate(request(text(1, 60), 40, true)).unwrap();
    while !matches!(long.recv(), Some(Event::Token { .. })) {}
    let short = engine.generate(request(text(2, 40), 200, false)).unwrap();
    std::thread::scope(|s| {
        let long = s.spawn(move || rest(&long, Vec::new()));
        let (question, answered) = rest(&short, Vec::new());
        let (summary, over) = long.join().unwrap();
        assert_eq!((question.len(), summary.len()), (200, 39));
        assert!(answered < over || summary.len() == 39);
        let mut want = alone(request(text(1, 60), 40, true), true);
        want.remove(0);
        assert_eq!(summary, want);
        assert_eq!(question, alone(request(text(2, 40), 200, false), true));
    });
}

/// A summary the client gives up while it waits ends; questions go on.
#[test]
fn a_summary_can_be_cancelled_while_it_waits() {
    let Some(engine) = engine(true) else { return };
    let long = engine.generate(summary()).unwrap();
    while !matches!(long.recv(), Some(Event::Token { .. })) {}
    let short = engine.generate(request(text(2, 40), 60, false)).unwrap();
    long.cancel();
    assert_eq!(long.collect().unwrap().1.finish, Finish::Cancelled);
    assert_eq!(short.collect().unwrap().0.len(), 60);
    assert_eq!(alone(question(), true), {
        engine.generate(question()).unwrap().collect().unwrap().0
    });
}
