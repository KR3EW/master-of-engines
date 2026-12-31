//! Conversations with pictures on the public tiny checkpoint and the scalar reference: what is
//! computed again, and that the tokens are those of a fresh read.
//!
//! Needs `MOE_TINY_MODEL_DIR`; every test skips itself with a note if it is not set.

use std::path::PathBuf;
use std::sync::Arc;

use moe_core::Picture;
use moe_engine::{Engine, EngineConfig, ExactReuse, Finish, Request, SamplerParams, Summary};
use moe_image::{Geometry, Rgb8, preprocess, testing};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_tokenizer::{ChatRequest, ContentPart, ImageTokens, Message, PromptFormat, Tekken};

struct Tiny {
    dir: PathBuf,
    tokenizer: Tekken,
}

enum Part {
    Text(String),
    Picture(Rgb8),
}

fn text(t: &str) -> Part {
    Part::Text(t.to_owned())
}

/// A test picture of 3 x 2 tokens, and the same one brighter.
fn cat() -> Part {
    Part::Picture(testing::picture(80, 50))
}

fn dog() -> Part {
    let data = testing::picture(80, 50)
        .data()
        .iter()
        .map(|v| v / 2 + 90)
        .collect();
    Part::Picture(Rgb8::new(80, 50, data).unwrap())
}

impl Tiny {
    fn open() -> Option<Tiny> {
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from) else {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            return None;
        };
        let tokenizer = Tekken::from_file(dir.join("tekken.json")).unwrap();
        Some(Tiny { dir, tokenizer })
    }

    fn engine(&self) -> Engine {
        let model = RefModel::load(&self.dir, WeightMode::Fp8).unwrap();
        let config = EngineConfig {
            eos: Vec::new(),
            pictures: true,
            max_active: 1,
            max_held: 4,
            exact_reuse: Some(ExactReuse {
                step: 4,
                min: 16,
                native: false,
                parts: self.tokenizer.special_id("[INST]").into_iter().collect(),
                grid: 4096,
                slack: 0,
            }),
            ..EngineConfig::default()
        };
        Engine::start(RefBackend::new(model), config).unwrap()
    }

    /// The request of a chat: system text, then user and assistant turns.
    fn request(&self, engine: &Engine, system: &str, turns: &[(Vec<Part>, &str)]) -> Request {
        let shape = engine.picture_shape().unwrap();
        let geometry = Geometry {
            patch: shape.patch,
            merge: shape.merge,
            max_side: shape.max_side,
        };
        let mut pictures = Vec::new();
        let mut messages = vec![Message::system(system)];
        for (question, answer) in turns {
            let content = question.iter().map(|part| match part {
                Part::Text(t) => ContentPart::Text(t.clone()),
                Part::Picture(image) => {
                    let p = preprocess(image, geometry).unwrap();
                    let places = p.grid.image_tokens() as u32;
                    let first = engine.picture_numbers(p.digest(), places).unwrap();
                    pictures.push(Picture {
                        first,
                        places,
                        width: p.width as usize,
                        height: p.height as usize,
                        pixels: Arc::new(p.data),
                    });
                    ContentPart::Image(ImageTokens {
                        first: Some(first),
                        cols: p.grid.cols,
                        rows: p.grid.rows,
                    })
                }
            });
            messages.push(Message::User {
                content: content.collect(),
            });
            if !answer.is_empty() {
                messages.push(Message::assistant(*answer));
            }
        }
        let chat = ChatRequest {
            messages,
            ..ChatRequest::default()
        };
        let format = PromptFormat::new(&self.tokenizer).unwrap();
        Request {
            sampler: SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            pictures,
            ..Request::new(format.encode_chat(&chat).unwrap().tokens, 12)
        }
    }
}

fn run(engine: &Engine, request: Request) -> (Vec<u32>, Summary) {
    let (tokens, summary) = engine.generate(request).unwrap().collect().unwrap();
    assert!(!matches!(summary.finish, Finish::Error(_)), "{summary:?}");
    (tokens, summary)
}

const SYSTEM: &str = "You keep the logbook of a lighthouse. Answer briefly and name the hour.";

/// Places of the first picture in a prompt.
fn picture_at(request: &Request) -> std::ops::Range<usize> {
    let place = |t: &u32| request.pictures[0].numbers().contains(t);
    let start = request.prompt.iter().position(place).unwrap();
    let end = request.prompt.iter().rposition(place).unwrap() + 1;
    start..end
}

#[test]
fn a_next_turn_does_not_compute_its_picture_again() {
    let Some(tiny) = Tiny::open() else { return };
    let engine = tiny.engine();
    let ask = |e: &Engine, picture: Part, more: bool| {
        let mut turns = vec![(vec![text("What is this?"), picture], "")];
        if more {
            turns[0].1 = "A lamp.";
            turns.push((
                vec![text("Who lit it, and when was that, by the logbook?")],
                "",
            ));
        }
        tiny.request(e, SYSTEM, &turns)
    };
    run(&engine, ask(&engine, cat(), false));
    assert_eq!(engine.stats().pictures_encoded, 1);

    let next = ask(&engine, cat(), true);
    let place = picture_at(&next);
    let (tokens, summary) = run(&engine, next);
    assert!(summary.cached_tokens as usize >= place.end, "{summary:?}");
    assert_eq!(engine.stats().pictures_encoded, 1);
    let fresh = tiny.engine();
    assert_eq!(tokens, run(&fresh, ask(&fresh, cat(), true)).0);

    // Somebody else asks the same about another picture of the same size: nothing from the
    // picture on may come from the first conversation.
    let other = ask(&engine, dog(), true);
    let place = picture_at(&other);
    let (tokens, summary) = run(&engine, other);
    assert!(summary.cached_tokens as usize <= place.start, "{summary:?}");
    assert_eq!(engine.stats().pictures_encoded, 2);
    let fresh = tiny.engine();
    assert_eq!(tokens, run(&fresh, ask(&fresh, dog(), true)).0);
}

/// A client shortens a long chat: the beginning stays, a summary takes the place of the middle.
/// With the picture in the beginning everything up to the summary is reused. With the picture
/// behind the summary its text is read again, but the picture itself is not computed again.
#[test]
fn a_shortened_chat_keeps_its_picture() {
    let Some(tiny) = Tiny::open() else { return };
    let engine = tiny.engine();
    let middle = "The wind turned at four and the lamp was trimmed twice before dawn. ".repeat(4);
    let first = |p: Part| (vec![text("Remember this chart."), p], "I will.");
    let late = |p: Part| (vec![text("And this one?"), p], "A second chart.");
    let last = || {
        (
            vec![text("Which of them is brighter, and at what hour?")],
            "",
        )
    };
    let talk = || (vec![text(&middle)], "Noted.");
    let summary = || (vec![text("Summary: wind at four, lamp trimmed.")], "Good.");

    let long = [first(cat()), talk(), talk(), late(dog()), last()];
    run(&engine, tiny.request(&engine, SYSTEM, &long));
    assert_eq!(engine.stats().pictures_encoded, 2);

    let short = [first(cat()), summary(), late(dog()), last()];
    let request = tiny.request(&engine, SYSTEM, &short);
    let start = picture_at(&request);
    let (tokens, done) = run(&engine, request);
    assert!(done.cached_tokens as usize >= start.end, "{done:?}");
    assert_eq!(
        engine.stats().pictures_encoded,
        2,
        "the later one moved, no more"
    );
    let fresh = tiny.engine();
    assert_eq!(tokens, run(&fresh, tiny.request(&fresh, SYSTEM, &short)).0);

    // The client leaves the first picture out, as some do with all but the latest.
    let without = [
        (vec![text("Remember this chart.")], "I will."),
        summary(),
        late(dog()),
        last(),
    ];
    let (tokens, _) = run(&engine, tiny.request(&engine, SYSTEM, &without));
    assert_eq!(engine.stats().pictures_encoded, 2);
    let fresh = tiny.engine();
    assert_eq!(
        tokens,
        run(&fresh, tiny.request(&fresh, SYSTEM, &without)).0
    );
}

#[test]
fn pictures_need_the_switch() {
    let Some(tiny) = Tiny::open() else { return };
    let seeing = tiny.engine();
    let request = tiny.request(&seeing, SYSTEM, &[(vec![cat()], "")]);
    let model = RefModel::load(&tiny.dir, WeightMode::Fp8).unwrap();
    let blind = Engine::start(RefBackend::new(model), EngineConfig::default()).unwrap();
    assert!(blind.picture_shape().is_none());
    // A shorter side than the encoder's, never a longer one.
    for (wanted, side) in [(1024, 1024), (9000, 1540), (1, 28)] {
        let model = RefModel::load(&tiny.dir, WeightMode::Fp8).unwrap();
        let config = EngineConfig {
            pictures: true,
            picture_side: Some(wanted),
            ..EngineConfig::default()
        };
        let engine = Engine::start(RefBackend::new(model), config).unwrap();
        assert_eq!(engine.picture_shape().unwrap().max_side, side);
    }
    assert!(blind.generate(request.clone()).is_err());
    // Numbers without the picture they stand for.
    let bare = Request {
        pictures: Vec::new(),
        mask: None,
        ..request
    };
    assert!(seeing.generate(bare).is_err());
}
