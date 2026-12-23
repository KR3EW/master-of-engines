//! `--calibrate`: the trunk packed with error feedback, once, on this machine.
//!
//! What an engine rounds while packing is lost; which part of it hurts depends on what the
//! matrices read. The texts below go through the exact model on the CPU, and every matrix is
//! packed for the inputs it really gets (`moe_ref::calibrate`). The result is an ordinary pack
//! cache: the same bytes per token, the same kernels, and later starts only read the file.
//! The texts were written for this purpose (CC0) and are not part of the evaluation corpus:
//! accuracy is never measured on a text that shaped the weights.

use std::path::Path;
use std::time::Instant;

use moe_format::MistralCheckpoint;
use moe_pack::{CacheKey, FingerprintMode, PackCache, Recipe, ScaleSearch};
use moe_tokenizer::{ChatRequest, ContentPart, Message, PromptFormat, Tekken, Tool, ToolCall};
use serde_json::{Value, json};

macro_rules! texts {
    ($($file:literal),* $(,)?) => {
        &[$(($file, include_str!(concat!("../../../eval/calibration/", $file)))),*]
    };
}

/// English, German, code and tool calls in equal parts. Another text, order or length gives
/// other weights: raise the number in `ScaleSearch::Feedback` then.
const TEXTS: &[(&str, &str)] = texts![
    "en-1-harbour.txt",
    "de-1-werft.txt",
    "code-1-queue.rs",
    "tools-1-en.json",
    "en-2-heat.txt",
    "de-2-strom.txt",
    "code-2-intervals.py",
    "tools-2-de.json",
    "en-3-review.txt",
    "de-3-bescheid.txt",
    "code-3-table.js",
    "tools-3-en.json",
    "en-4-letter.txt",
    "de-4-gespraech.txt",
    "code-4-stock.sql",
    "tools-4-json.txt",
];
/// Tokens read of each text at most.
const TOKENS: usize = 384;

/// A conversation in the format of the chat API.
fn conversation(text: &str) -> Result<ChatRequest, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let word = |v: &Value, name: &str| v[name].as_str().unwrap_or_default().to_owned();
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let tools = list(&v["tools"])
        .iter()
        .map(|t| Tool {
            name: word(&t["function"], "name"),
            description: word(&t["function"], "description"),
            parameters: t["function"]["parameters"].to_string(),
        })
        .collect();
    let messages: Vec<Message> = list(&v["messages"])
        .iter()
        .map(|m| {
            let content = word(m, "content");
            Ok(match word(m, "role").as_str() {
                "system" => Message::system(content),
                "user" => Message::user(content),
                "tool" => Message::Tool {
                    tool_call_id: word(m, "tool_call_id"),
                    content: vec![ContentPart::Text(content)],
                },
                "assistant" => Message::Assistant {
                    content: if content.is_empty() {
                        Vec::new()
                    } else {
                        vec![ContentPart::Text(content)]
                    },
                    tool_calls: list(&m["tool_calls"])
                        .iter()
                        .map(|c| ToolCall {
                            id: word(c, "id"),
                            name: word(&c["function"], "name"),
                            arguments: word(&c["function"], "arguments"),
                        })
                        .collect(),
                    prefix: false,
                },
                other => return Err(format!("role `{other}`")),
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(ChatRequest {
        continue_final_message: matches!(messages.last(), Some(Message::Assistant { .. })),
        messages,
        tools,
        ..ChatRequest::default()
    })
}

/// The tokens of the texts.
pub fn sequences(tokenizer: &Tekken) -> Result<Vec<Vec<u32>>, String> {
    let format = PromptFormat::new(tokenizer).map_err(|e| e.to_string())?;
    TEXTS
        .iter()
        .map(|(name, text)| {
            let mut tokens = if name.ends_with(".json") {
                format
                    .encode_chat(&conversation(text)?)
                    .map_err(|e| format!("{name}: {e}"))?
                    .tokens
            } else {
                let mut tokens: Vec<u32> = tokenizer.bos_id().into_iter().collect();
                tokens.extend(tokenizer.encode(text).map_err(|e| e.to_string())?);
                tokens
            };
            tokens.truncate(TOKENS);
            Ok(tokens)
        })
        .collect()
}

/// The recipe to load with: `recipe` with feedback if its cache is in `dir` or could be made
/// there now, else `None`: pack as without the option. A start never fails because of this.
pub fn recipe(model: &Path, recipe: &Recipe, dir: &Path) -> Option<Recipe> {
    let wanted = Recipe {
        scale_search: ScaleSearch::Feedback,
        ..recipe.clone()
    };
    let clock = Instant::now();
    match prepare(model, &wanted, dir, &clock) {
        Ok(()) => Some(wanted),
        Err(why) => {
            eprintln!(
                "{}",
                json!({"event": "calibration_failed", "reason": why, "seconds": clock.elapsed().as_secs_f64(),
                    "message": "the weights are packed as without --calibrate: the answers are right, but a little further from the original model. The next start tries again"})
            );
            None
        }
    }
}

fn prepare(model: &Path, recipe: &Recipe, dir: &Path, clock: &Instant) -> Result<(), String> {
    let checkpoint = MistralCheckpoint::open(model).map_err(|e| e.to_string())?;
    let key = CacheKey::for_checkpoint(&checkpoint, recipe, FingerprintMode::Quick)
        .map_err(|e| e.to_string())?;
    let found = PackCache::find(dir, recipe, &key).and_then(|cache| {
        cache.as_ref().map_or(Ok(()), PackCache::read_and_verify)?;
        Ok(cache.is_some())
    });
    let why = match found {
        Ok(true) => return Ok(()),
        Ok(false) => "first start with this checkpoint and recipe".to_owned(),
        Err(e) => e.to_string(),
    };
    eprintln!(
        "{}",
        json!({"event": "calibration", "reason": why, "directory": dir,
            "message": "packing the weights for this model once; this takes a few minutes, later starts read the file"})
    );
    // Known before the work, not after it.
    let probe = dir.join(format!(".calibrate-{}", std::process::id()));
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&probe, b""))
        .and_then(|()| std::fs::remove_file(&probe))
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    let tokenizer = Tekken::from_file(model.join("tekken.json")).map_err(|e| e.to_string())?;
    let texts = sequences(&tokenizer)?;
    let made =
        moe_ref::calibrate::pack_with_texts(&checkpoint, recipe, dir, &texts, &mut |done, all| {
            if done % 8 == 0 || done == all {
                eprintln!(
                    "{}",
                    json!({"event": "calibration", "blocks": done, "of": all,
                        "seconds": clock.elapsed().as_secs_f64()})
                );
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    eprintln!(
        "{}",
        json!({"event": "calibrated", "files": made.files, "bytes": made.report.packed_bytes,
            "tokens": texts.iter().map(Vec::len).sum::<usize>(),
            "seconds": clock.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whoever changes a text changes the weights of everybody: the revision has to follow.
    #[test]
    fn the_texts_belong_to_the_revision() {
        let all: String = TEXTS.iter().map(|(n, t)| format!("{n}\n{t}\n")).collect();
        let digest = moe_pack::Digest::of(format!("{TOKENS}\n{all}").as_bytes()).to_string();
        assert_eq!(ScaleSearch::Feedback.label(), "feedback-1");
        assert_eq!(&digest[..16], "3ef0b96d03d66bb1", "raise the revision");
    }

    #[test]
    fn the_texts_are_balanced() {
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let tokenizer = Tekken::from_file(Path::new(&dir).join("tekken.json")).unwrap();
        let tokens = sequences(&tokenizer).unwrap();
        let mut kinds = std::collections::BTreeMap::<&str, usize>::new();
        for ((name, _), t) in TEXTS.iter().zip(&tokens) {
            *kinds.entry(name.split('-').next().unwrap()).or_default() += t.len();
        }
        if let Some(file) = std::env::var_os("MOE_WRITE_CALIBRATION") {
            std::fs::write(file, json!(tokens).to_string()).unwrap();
        }
        let (least, most) = (kinds.values().min().unwrap(), kinds.values().max().unwrap());
        assert!(kinds.len() == 4 && most * 3 <= least * 4, "{kinds:?}");
    }
}
