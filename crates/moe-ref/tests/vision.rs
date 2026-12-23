//! The image branch against the golden values, on both tiny checkpoints.

mod common;

use std::path::Path;

use common::{Checkpoint, Report};
use moe_core::{Backend, PICTURE_TOKENS, PassOptions, PictureIds, Row, RowRequest};
use moe_format::MistralCheckpoint;
use moe_image::testing::picture;
use moe_image::{Geometry, Pixels, preprocess};
use moe_ref::{RefBackend, VisionTower, WeightMode};

const NANO: Geometry = Geometry {
    patch: 14,
    merge: 2,
    max_side: 1540,
};

/// The small picture agrees to 6e-6; a wrong GELU moves it by 9e-5 only.
const SMALL: f64 = 2e-5;

fn words<T>(name: &str, read: impl Fn([u8; 4]) -> T) -> Vec<T> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/mistral5-nano/vision")
        .join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
    bytes.as_chunks::<4>().0.iter().map(|b| read(*b)).collect()
}

fn floats(name: &str) -> Vec<f32> {
    words(&format!("{name}.f32"), f32::from_le_bytes)
}

fn pixels(width: u32, height: u32) -> Pixels {
    preprocess(&picture(width, height), NANO).unwrap()
}

fn encode(tower: &VisionTower<'_>, p: &Pixels) -> Vec<f32> {
    tower
        .encode(&p.data, p.width as usize, p.height as usize)
        .unwrap()
}

#[test]
fn every_stage_matches_on_a_small_picture() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = checkpoint.dir() else { return };
        let name = checkpoint.name();
        let checkpoint = MistralCheckpoint::open(dir).unwrap();
        let tower = VisionTower::new(&checkpoint).unwrap();
        let p = pixels(84, 56);
        let mut report = Report::default();
        let mut compared = 0;
        let (width, height) = (p.width as usize, p.height as usize);
        tower
            .encode_traced(&p.data, width, height, &mut |stage, values| {
                // The state between attention and feed-forward has no golden file.
                if !stage.starts_with("after_attention") {
                    let golden = floats(&format!("{name}.84x56.{stage}"));
                    report.floats_with(stage, "stages", values, &golden, SMALL, f64::INFINITY);
                    compared += 1;
                }
            })
            .unwrap();
        assert_eq!(compared, 7);
        report.finish(&format!("{name}, 84 x 56"));
    }
}

#[test]
fn real_picture_sizes_match_from_the_picture_to_the_vectors() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = checkpoint.dir() else { return };
        let name = checkpoint.name();
        let checkpoint = MistralCheckpoint::open(dir).unwrap();
        let tower = VisionTower::new(&checkpoint).unwrap();
        let mut report = Report::default();
        for (width, height, tokens) in [
            (640, 480, 414),
            (1024, 768, 1036),
            (1920, 1080, 1705),
            (1540, 1540, 3025),
        ] {
            let p = pixels(width, height);
            assert_eq!(p.grid.image_tokens(), tokens);
            let out = encode(&tower, &p);
            let d = out.len() / tokens;
            let size = format!("{name}.{width}x{height}");
            let kept: Vec<f32> = words(&format!("{size}.rows.i32"), i32::from_le_bytes)
                .into_iter()
                .flat_map(|r| out[r as usize * d..][..d].to_vec())
                .collect();
            report.floats(&size, "vectors", &kept, &floats(&format!("{size}.out")));
        }
        report.finish(name);
    }
}

/// A backend that holds the two pictures of the golden prompt, and the prompt with numbers.
fn prompt(checkpoint: Checkpoint) -> Option<(RefBackend, Vec<u32>)> {
    let mut backend = RefBackend::new(checkpoint.load(WeightMode::Fp8)?);
    let mut ids = PictureIds::default();
    let mut places = Vec::new();
    for (width, height) in [(84, 56), (30, 57)] {
        let p = pixels(width, height);
        let numbers = ids.of(p.digest(), p.grid.image_tokens() as u32).unwrap();
        let encoder = backend.pictures().expect("the tiny model has an encoder");
        let vectors = encoder
            .encode_picture(&p.data, p.width as usize, p.height as usize)
            .unwrap();
        encoder.hold_picture(numbers.start, vectors).unwrap();
        places.extend(numbers);
    }
    let mut places = places.into_iter();
    let name = format!("{}.prompt.tokens.i32", checkpoint.name());
    let tokens = words(&name, u32::from_le_bytes)
        .into_iter()
        .map(|t| if t == 10 { places.next().unwrap() } else { t })
        .collect();
    assert_eq!(places.next(), None);
    Some((backend, tokens))
}

fn rows(conversation: u64, tokens: &[u32]) -> Vec<RowRequest> {
    let row = |i: usize| Row {
        conversation,
        position: i as u64,
        parent: (i > 0).then(|| i as u32 - 1),
    };
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: row(i),
            token,
            logits: false,
        })
        .collect()
}

#[test]
fn a_prompt_with_two_pictures_matches_in_the_model_and_the_draft_block() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some((mut backend, tokens)) = prompt(checkpoint) else {
            return;
        };
        backend.open(1).unwrap();
        let options = PassOptions { mtp_context: true };
        let out = backend.forward(&rows(1, &tokens), &options).unwrap();
        let hidden: Vec<f32> = (0..tokens.len())
            .flat_map(|i| out.hidden(i).to_vec())
            .collect();
        let mtp: Vec<f32> = (1..tokens.len())
            .flat_map(|i| out.mtp_hidden(i).unwrap().to_vec())
            .collect();
        let name = checkpoint.name();
        let mut report = Report::default();
        let golden = |what| floats(&format!("{name}.prompt.{what}"));
        report.floats("hidden", "text model", &hidden, &golden("hidden"));
        report.floats("mtp", "draft block", &mtp, &golden("mtp_hidden"));
        report.finish(&format!("{name}, prompt with pictures"));
    }
}

#[test]
fn numbers_without_a_picture_are_refused() {
    let Some((mut backend, tokens)) = prompt(Checkpoint::Tiny) else {
        return;
    };
    backend.open(1).unwrap();
    let options = PassOptions::default();
    let pass = |backend: &mut RefBackend, token| backend.forward(&rows(1, &[token]), &options);
    let first = tokens[3];
    assert_eq!(first, PICTURE_TOKENS);
    assert!(pass(&mut backend, first + 11).is_ok());
    assert!(pass(&mut backend, first + 12).is_err());
    let d = backend.desc().dim;
    let encoder = backend.pictures().unwrap();
    assert!(encoder.hold_picture(first + 11, vec![0.0; d]).is_err());
    assert!(encoder.hold_picture(first - 1, vec![0.0; d]).is_err());
    assert!(encoder.hold_picture(first + 12, vec![0.0; d + 1]).is_err());
    assert!(encoder.hold_picture(first + 12, Vec::new()).is_err());
    assert!(encoder.hold_picture(u32::MAX, vec![0.0; 2 * d]).is_err());
    assert!(encoder.encode_picture(&[0.0; 3 * 28 * 27], 28, 27).is_err());
    assert!(encoder.encode_picture(&[0.0; 5], 28, 28).is_err());
    encoder.release_picture(first);
    assert!(pass(&mut backend, first).is_err());
    assert!(pass(&mut backend, first + 6).is_ok());
}
