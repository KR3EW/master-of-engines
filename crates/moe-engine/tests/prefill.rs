//! Reading prompts step by step: writing conversations keep getting tokens while a long prompt
//! is read, a short prompt is not held up by a long one, a cancelled prompt keeps what was read,
//! and the counters show it. The toy backend reads with the default implementation of the
//! backend interface (one chunk per step).

use std::sync::Arc;
use std::time::Duration;

use moe_engine::stage::{Rounds, Stage};
use moe_engine::toy::ToyBackend;
use moe_engine::{
    Engine, EngineConfig, Event, Finish, Generation, Policy, Request, SamplerParams, Summary,
};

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

/// An engine that does one round when it is told to, so that what happens beside what does not
/// depend on how soon a thread of the test wakes up.
struct Played {
    // Goes before the engine does.
    rounds: Rounds,
    engine: Engine,
}

fn played(chunk: usize, draft: Policy) -> Played {
    let stage = Arc::new(Stage::default());
    let config = EngineConfig {
        prefill_chunk: chunk,
        draft,
        ..EngineConfig::default()
    };
    Played {
        rounds: stage.rounds(),
        engine: Engine::start_on_stage(ToyBackend::new(VOCAB, 3), config, stage).unwrap(),
    }
}

impl Played {
    fn begin(&self, prompt: &[u32], max_tokens: u32, seed: u64) -> Heard {
        let request = request(prompt, max_tokens, SamplerParams::default(), seed);
        Heard {
            generation: self.engine.generate(request).unwrap(),
            read: 0,
            tokens: Vec::new(),
            end: None,
        }
    }

    /// Rounds until it is so; all of `heard` listen after every one.
    fn until(
        &mut self,
        what: &str,
        heard: &mut [&mut Heard],
        done: impl Fn(&[&mut Heard]) -> bool,
    ) {
        for _ in 0..10_000 {
            if done(heard) {
                return;
            }
            self.rounds.go(Duration::from_millis(2));
            heard.iter_mut().for_each(|h| h.listen());
        }
        panic!("{what}: {:?}", self.engine.stats());
    }
}

/// What has come of one generation.
struct Heard {
    generation: Generation,
    /// Prompt tokens read.
    read: u32,
    tokens: Vec<u32>,
    end: Option<Summary>,
}

impl Heard {
    fn listen(&mut self) {
        while let Ok(event) = self.generation.try_recv() {
            match event {
                Event::Prompt { processed, .. } => self.read = processed,
                Event::Token { id, .. } => self.tokens.push(id),
                Event::End(summary) => self.end = Some(summary),
            }
        }
    }

    fn finish(&self) -> Option<&Finish> {
        self.end.as_ref().map(|end| &end.finish)
    }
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

#[test]
fn a_writing_conversation_gets_tokens_while_a_long_prompt_is_read() {
    let mut p = played(64, Policy::Off);
    let writer_prompt = prompt(1, 12);
    let reader_prompt = prompt(2, 2000);
    let mut writer = p.begin(&writer_prompt, 400, 5);
    // Let the writer start writing first.
    p.until("it writes", &mut [&mut writer], |h| !h[0].tokens.is_empty());
    let mut reader = p.begin(&reader_prompt, 8, 6);
    let both = &mut [&mut writer, &mut reader];
    p.until("the prompt is begun", both, |h| h[1].read > 0);
    let before = both[0].tokens.len();
    p.until("the prompt is read", both, |h| h[1].read == 1999);
    let during = both[0].tokens.len() - before;
    p.until("both are done", both, |h| h.iter().all(|h| h.end.is_some()));
    assert_eq!(reader.finish(), Some(&Finish::Length));
    assert_eq!(writer.finish(), Some(&Finish::Length));
    let stats = p.engine.stats();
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
    assert!(writer.end.unwrap().first_token_time.is_some());
    // Both as if alone.
    assert_eq!(writer.tokens, alone(&writer_prompt, 400, 5));
    assert_eq!(reader.tokens, alone(&reader_prompt, 8, 6));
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
    let mut p = played(64, Policy::Gate);
    let long = prompt(3, 3000);
    let short = prompt(4, 20);
    let mut reader = p.begin(&long, 4, 1);
    p.until("the long one is read", &mut [&mut reader], |h| {
        h[0].read > 0
    });
    let mut quick = p.begin(&short, 3, 2);
    let both = &mut [&mut reader, &mut quick];
    p.until("the short one is done", both, |h| h[1].end.is_some());
    assert!(
        both[0].tokens.is_empty() && both[0].read < 2999,
        "the short request waited for the long prompt"
    );
    p.until("the long one is done", both, |h| h[0].end.is_some());
    assert_eq!(quick.tokens, alone(&short, 3, 2));
    assert_eq!(reader.tokens, alone(&long, 4, 1));
    // On the clock of the stage, two milliseconds a round.
    let first = quick.end.unwrap().first_token_time.unwrap();
    assert!(first < Duration::from_millis(40), "{first:?}");
}

#[test]
fn a_cancelled_prompt_keeps_what_was_read_and_continues_alike() {
    for chunk in [64, 100] {
        let mut p = played(chunk, Policy::Gate);
        let long = prompt(5, 1500);
        let mut first = p.begin(&long, 12, 9);
        // Cancel once a few chunks are in.
        let some = 4 * chunk as u32;
        p.until("some is read", &mut [&mut first], |h| h[0].read >= some);
        first.generation.cancel();
        p.until("it ends", &mut [&mut first], |h| h[0].end.is_some());
        assert_eq!(first.finish(), Some(&Finish::Cancelled));
        let stats = p.engine.stats();
        assert_eq!(stats.prefill_aborts, 1);
        assert_eq!(stats.held, 1);
        let kept = stats.held_tokens;
        // At most the chunk that was under way comes on top.
        assert!(
            kept >= u64::from(some) && kept <= u64::from(first.read) + chunk as u64,
            "{kept} tokens kept, {} read",
            first.read
        );
        // The same request again continues from there and writes the same tokens.
        let mut again = p.begin(&long, 12, 9);
        p.until("it is done", &mut [&mut again], |h| h[0].end.is_some());
        let summary = again.end.unwrap();
        assert_eq!(u64::from(summary.cached_tokens), kept);
        assert_eq!(again.tokens, alone(&long, 12, 9), "chunk {chunk}");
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
