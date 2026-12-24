//! The whole way of a picture file on the scalar reference: decode, scale, prompt, encoder and,
//! for a small model, the text model. Writes what a comparison with another implementation needs.
//!
//! ```text
//! picture_way tower <model directory> <tokenizer> <output directory> <image>...
//! picture_way model <model directory> <tokenizer> <output directory> <image>...
//! ```
//!
//! `<name>.moe.tokens.i32` (the prompt, places of the picture as token 10), `.pixels.f32` and,
//! with `tower`, `.vectors.f32`. With `model`: `<name>.<model>.moe.argmax.i32` (best token at
//! every position), `.hidden.f32` and `.answer.i32` (greedy).

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use moe_core::{Backend, PICTURE_TOKENS, PassOptions, Pictures, Row, RowRequest};
use moe_format::MistralCheckpoint;
use moe_image::{Geometry, Limits, Pixels, decode, preprocess};
use moe_ref::{RefBackend, RefModel, VisionTower, WeightMode};
use moe_tokenizer::{
    ChatRequest, ContentPart, ImageTokens, Message, PromptFormat, ReasoningEffort, Tekken,
};

const QUESTION: &str = "Was ist auf dem Bild zu sehen?";
const IMAGE: u32 = 10;
/// Tokens of an answer.
const ANSWER: usize = 24;

fn write<T: Copy, const N: usize>(
    path: &Path,
    name: &str,
    values: &[T],
    bytes: impl Fn(T) -> [u8; N],
) -> Result<(), Box<dyn Error>> {
    let data: Vec<u8> = values.iter().flat_map(|v| bytes(*v)).collect();
    Ok(std::fs::write(path.join(name), data)?)
}

fn best(logits: &[f32]) -> u32 {
    let better = |a: usize, b: usize| if logits[b] > logits[a] { b } else { a };
    (0..logits.len()).reduce(better).unwrap_or(0) as u32
}

/// Runs `tokens` after what conversation 1 holds: hidden state and best token of every row.
fn read(b: &mut RefBackend, tokens: &[u32]) -> Result<(Vec<f32>, Vec<u32>), Box<dyn Error>> {
    let base = b.committed_len(1).unwrap_or(0);
    let row = |(i, &token): (usize, &u32)| RowRequest {
        row: Row {
            conversation: 1,
            position: base + i as u64,
            parent: (i > 0).then(|| i as u32 - 1),
        },
        token,
        logits: true,
    };
    let rows: Vec<RowRequest> = tokens.iter().enumerate().map(row).collect();
    let out = b.forward(&rows, &PassOptions::default())?;
    let hidden = (0..rows.len()).flat_map(|i| out.hidden(i).to_vec());
    let hidden: Vec<f32> = hidden.collect();
    let tops = (0..rows.len()).filter_map(|i| out.logits(i).map(best));
    let tops: Vec<u32> = tops.collect();
    b.commit(&(0..rows.len() as u32).collect::<Vec<_>>())?;
    Ok((hidden, tops))
}

fn model(
    dir: &str,
    name: &str,
    out: &Path,
    tokens: &[u32],
    p: &Pixels,
) -> Result<(), Box<dyn Error>> {
    let mut b = RefBackend::new(RefModel::load(dir, WeightMode::Fp8)?);
    let vectors = b.encode_picture(&p.data, p.width as usize, p.height as usize)?;
    b.hold_picture(PICTURE_TOKENS, vectors)?;
    let mut place = PICTURE_TOKENS..;
    let numbered = |t: &u32| {
        if *t == IMAGE {
            place.next().unwrap_or(*t)
        } else {
            *t
        }
    };
    let prompt: Vec<u32> = tokens.iter().map(numbered).collect();
    // `PICTURE_WAY_CHOICES`: what every row chose, experts and positions, to find the place
    // where two implementations part.
    let choices = std::env::var_os("PICTURE_WAY_CHOICES").is_some();
    b.set_trace(choices);
    b.open(1)?;
    let (mut hidden, mut tops) = (Vec::new(), Vec::new());
    for part in prompt.chunks(64) {
        let (h, t) = read(&mut b, part)?;
        hidden.extend(h);
        tops.extend(t);
    }
    let trace = b.take_trace();
    b.set_trace(false);
    let mut answer = vec![tops[tops.len() - 1]];
    while answer.len() < ANSWER {
        let (_, t) = read(&mut b, &answer[answer.len() - 1..])?;
        answer.extend(t);
    }
    let of = Path::new(dir).file_name().unwrap_or_default();
    let of = of.to_string_lossy();
    let file = |what: &str| format!("{name}.{of}.moe.{what}");
    for (what, values) in &trace.ints {
        if what.starts_with("router_topk") || what.starts_with("indexer_excluded") {
            write(out, &file(&format!("{what}.i32")), values, i32::to_le_bytes)?;
        }
    }
    for (what, values) in &trace.floats {
        if what.starts_with("router_keys") {
            write(out, &file(&format!("{what}.f32")), values, f32::to_le_bytes)?;
        }
    }
    write(out, &file("hidden.f32"), &hidden, f32::to_le_bytes)?;
    write(out, &file("argmax.i32"), &tops, u32::to_le_bytes)?;
    write(out, &file("answer.i32"), &answer, u32::to_le_bytes)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, dir, tokenizer, out, files @ ..] = args.as_slice() else {
        return Err(
            "usage: picture_way tower|model <model> <tokenizer> <output> <image>...".into(),
        );
    };
    let out = Path::new(out);
    let tokenizer = Tekken::from_file(tokenizer)?;
    let format = PromptFormat::new(&tokenizer)?;
    let geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };
    for file in files {
        let name = Path::new(file).file_stem().unwrap_or_default();
        let name = name.to_string_lossy();
        let start = Instant::now();
        let p = preprocess(
            &decode(&std::fs::read(file)?, &Limits::default())?,
            geometry,
        )?;
        let prepared = start.elapsed().as_secs_f64();
        let chat = ChatRequest {
            messages: vec![Message::User {
                content: vec![
                    ContentPart::Image(ImageTokens {
                        first: None,
                        cols: p.grid.cols,
                        rows: p.grid.rows,
                    }),
                    ContentPart::Text(QUESTION.to_owned()),
                ],
            }],
            reasoning_effort: Some(ReasoningEffort::Low),
            ..ChatRequest::default()
        };
        let tokens = format.encode_chat(&chat)?.tokens;
        write(
            out,
            &format!("{name}.moe.tokens.i32"),
            &tokens,
            u32::to_le_bytes,
        )?;
        write(
            out,
            &format!("{name}.moe.pixels.f32"),
            &p.data,
            f32::to_le_bytes,
        )?;
        if kind == "tower" {
            let checkpoint = MistralCheckpoint::open(dir)?;
            let tower = VisionTower::new(&checkpoint)?;
            let vectors = tower.encode(&p.data, p.width as usize, p.height as usize)?;
            write(
                out,
                &format!("{name}.moe.vectors.f32"),
                &vectors,
                f32::to_le_bytes,
            )?;
        } else {
            model(dir, &name, out, &tokens, &p)?;
        }
        println!(
            "{name}: {} x {} tokens, prepared in {prepared:.2} s, all in {:.1} s",
            p.grid.cols,
            p.grid.rows,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
