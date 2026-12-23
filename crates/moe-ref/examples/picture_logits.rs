//! What a change of the picture vectors does to the words of the model, on the scalar reference.
//!
//! ```text
//! picture_logits <model directory> <cases.json> <output file>
//! ```
//!
//! A case names a prompt (`tokens`, places of the picture as token 10) and files with the picture
//! vectors: `reference`, and `others` by name. The reference writes `answer` tokens greedily;
//! every other file reads the same prompt and the same answer, and its distribution at every
//! step is compared with the reference's. One JSON object per line.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::Write as _;

use moe_core::{Backend, PICTURE_TOKENS, PassOptions, Pictures, Row, RowRequest, TokenId};
use moe_ref::{RefBackend, RefModel, WeightMode};
use serde_json::{Value, json};

const IMAGE: TokenId = 10;
/// Rows of a pass.
const CHUNK: usize = 32;

fn vectors(path: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let words = bytes.as_chunks::<4>().0;
    Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Log probabilities of a row of logits.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let shifted = logits.iter().map(|v| f64::from(*v) - f64::from(top));
    let sum: f64 = shifted.clone().map(f64::exp).sum();
    shifted.map(|v| v - sum.ln()).collect()
}

fn best(p: &[f64]) -> usize {
    let better = |a: usize, b: usize| if p[b] > p[a] { b } else { a };
    (0..p.len()).reduce(better).unwrap_or(0)
}

/// Reads `tokens` after the end of the conversation; the distribution after each row asked for.
fn read(
    backend: &mut RefBackend,
    conversation: u64,
    tokens: &[TokenId],
    wanted: impl Fn(usize) -> bool,
) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
    let mut out = Vec::new();
    for (chunk, part) in tokens.chunks(CHUNK).enumerate() {
        let base = backend.committed_len(conversation).unwrap_or(0);
        let rows: Vec<RowRequest> = part
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation,
                    position: base + i as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token,
                logits: wanted(chunk * CHUNK + i),
            })
            .collect();
        let pass = backend.forward(&rows, &PassOptions::default())?;
        out.extend((0..rows.len()).filter_map(|i| pass.logits(i).map(log_softmax)));
        backend.commit(&(0..rows.len() as u32).collect::<Vec<_>>())?;
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, cases, target] = args.as_slice() else {
        return Err("usage: picture_logits <model directory> <cases.json> <output file>".into());
    };
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let mut out = std::fs::File::create(target)?;
    let mut backend = RefBackend::new(RefModel::load(model, WeightMode::Fp8)?);
    for case in &cases {
        let text = |key: &str| case[key].as_str().ok_or(format!("case without `{key}`"));
        let name = text("name")?;
        let mut place = PICTURE_TOKENS..;
        let prompt: Vec<TokenId> = case["tokens"]
            .as_array()
            .ok_or("case without tokens")?
            .iter()
            .filter_map(Value::as_u64)
            .map(|t| t as TokenId)
            .map(|t| {
                if t == IMAGE {
                    place.next().unwrap_or(t)
                } else {
                    t
                }
            })
            .collect();
        let steps = case["answer"].as_u64().unwrap_or(48) as usize;

        backend.hold_picture(PICTURE_TOKENS, vectors(text("reference")?)?)?;
        backend.open(1)?;
        let last = prompt.len() - 1;
        let mut want = read(&mut backend, 1, &prompt, |i| i == last)?;
        let mut answer: Vec<TokenId> = Vec::new();
        for _ in 1..steps {
            let token = best(&want[want.len() - 1]) as TokenId;
            answer.push(token);
            want.extend(read(&mut backend, 1, &[token], |_| true)?);
        }
        backend.close(1)?;
        backend.release_picture(PICTURE_TOKENS);
        let line = json!({"case": name, "answer": answer, "prompt_tokens": prompt.len()});
        writeln!(out, "{line}")?;

        let others: BTreeMap<String, String> = serde_json::from_value(case["others"].clone())?;
        for (form, path) in others {
            backend.hold_picture(PICTURE_TOKENS, vectors(&path)?)?;
            backend.open(1)?;
            let all: Vec<TokenId> = prompt.iter().chain(&answer).copied().collect();
            let got = read(&mut backend, 1, &all, |i| i >= last)?;
            backend.close(1)?;
            backend.release_picture(PICTURE_TOKENS);
            let kl: Vec<f64> = want
                .iter()
                .zip(&got)
                .map(|(p, q)| p.iter().zip(q).map(|(p, q)| p.exp() * (p - q)).sum())
                .collect();
            let same = want
                .iter()
                .zip(&got)
                .filter(|(p, q)| best(p) == best(q))
                .count();
            let line = json!({
                "case": name,
                "form": form,
                "mean_kl": kl.iter().sum::<f64>() / kl.len() as f64,
                "max_kl": kl.iter().copied().fold(0.0, f64::max),
                "same_best": same,
                "positions": kl.len(),
            });
            writeln!(out, "{line}")?;
            out.flush()?;
            println!("{line}");
        }
    }
    Ok(())
}
