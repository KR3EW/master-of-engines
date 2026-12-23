//! `--calibrate`: the trunk packed with error feedback, once, on this machine.
//!
//! What an engine rounds while packing is lost; which part of it hurts depends on what the
//! matrices read. The texts below go through the exact model on the CPU, and every matrix is
//! packed for the inputs it really gets (`moe_ref::calibrate`). The result is an ordinary pack
//! cache: the same bytes per token, the same kernels, and later starts only read the file.
//! The texts were written for this purpose (CC0) and are not part of the evaluation corpus:
//! accuracy is never measured on a text that shaped the weights.

use std::path::{Path, PathBuf};
use std::time::Instant;

use moe_format::MistralCheckpoint;
use moe_pack::{CacheKey, FingerprintMode, PackCache, Recipe, ScaleSearch};
use moe_tokenizer::{
    ChatRequest, ContentPart, Message, PromptFormat, ReasoningEffort, Tekken, Tool, ToolCall,
};
use moe_vk::backend::VkBackend;
use moe_vk::spare::{self, SpareWork};
use serde_json::{Value, json};

use crate::prepare::Screen;

macro_rules! texts {
    ($($file:literal),* $(,)?) => {
        &[$(($file, include_str!(concat!("../../../eval/calibration/", $file)))),*]
    };
}

/// English, German, code and tool calls in equal parts, then conversations as clients send them,
/// with a system message, reasoning and tool results. Another text, order or length gives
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
    "chat-1-en.json",
    "chat-2-de.json",
    "chat-3-en-code.json",
    "chat-4-de-code.json",
    "chat-5-en-tools.json",
    "chat-6-de-tools.json",
    "chat-7-en.json",
    "chat-8-de.json",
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
                    content: [
                        m["reasoning"].as_str().map(|t| ContentPart::Thinking {
                            text: t.to_owned(),
                            closed: true,
                        }),
                        (!content.is_empty()).then_some(ContentPart::Text(content)),
                    ]
                    .into_iter()
                    .flatten()
                    .collect(),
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
        reasoning_effort: v["effort"].as_str().and_then(ReasoningEffort::from_name),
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

/// Whether the file of `recipe` is there and whole. `Ok(false)`: there is none; an error: it is
/// damaged and has to be made again.
fn stored(checkpoint: &MistralCheckpoint, recipe: &Recipe, dir: &Path) -> Result<bool, String> {
    let key = CacheKey::for_checkpoint(checkpoint, recipe, FingerprintMode::Quick)
        .map_err(|e| e.to_string())?;
    PackCache::find(dir, recipe, &key)
        .and_then(|cache| {
            cache.as_ref().map_or(Ok(()), PackCache::read_and_verify)?;
            Ok(cache.is_some())
        })
        .map_err(|e| e.to_string())
}

/// Known before the work, not after it.
fn writable(dir: &Path) -> Result<(), String> {
    let probe = dir.join(format!(".calibrate-{}", std::process::id()));
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&probe, b""))
        .and_then(|()| std::fs::remove_file(&probe))
        .map_err(|e| format!("{}: {e}", dir.display()))
}

fn prepare(model: &Path, recipe: &Recipe, dir: &Path, clock: &Instant) -> Result<(), String> {
    let checkpoint = MistralCheckpoint::open(model).map_err(|e| e.to_string())?;
    let why = match stored(&checkpoint, recipe, dir) {
        Ok(true) => return Ok(()),
        Ok(false) => "first start with this checkpoint and recipe".to_owned(),
        Err(e) => e,
    };
    eprintln!(
        "{}",
        json!({"event": "calibration", "reason": why, "directory": dir,
            "message": "packing the weights for this model once; this takes a few minutes, later starts read the file"})
    );
    writable(dir)?;
    make(model, &checkpoint, recipe, dir, clock, 100).map(|_| ())
}

/// Computes and stores the file; the final states of the texts. `share`: the part of the whole
/// work this is, in percent.
fn make(
    model: &Path,
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    dir: &Path,
    clock: &Instant,
    share: usize,
) -> Result<Vec<f32>, String> {
    let tokenizer = Tekken::from_file(model.join("tekken.json")).map_err(|e| e.to_string())?;
    let texts = sequences(&tokenizer)?;
    let mut progress = |done: usize, all: usize| {
        if done.is_multiple_of(8) || done == all {
            eprintln!(
                "{}",
                json!({"event": "calibration", "blocks": done, "of": all,
                    "percent": done * share / all, "seconds": clock.elapsed().as_secs_f64()})
            );
        }
        Ok(())
    };
    let (made, states) =
        moe_ref::calibrate::pack_with_texts(checkpoint, recipe, dir, &texts, &mut progress)
            .map_err(|e| e.to_string())?;
    eprintln!(
        "{}",
        json!({"event": "calibrated", "files": made.files, "bytes": made.report.packed_bytes,
            "tokens": texts.iter().map(Vec::len).sum::<usize>(),
            "seconds": clock.elapsed().as_secs_f64()})
    );
    Ok(states)
}

/// What a server does with `--calibrate` at its start.
pub enum AtStart {
    /// The file is there: load with this recipe from this directory.
    Ready(Recipe, PathBuf),
    /// Start as without the option and make the file when nobody asks for anything.
    Later(Box<Calibration>),
}

/// The file that is missing.
pub struct Calibration {
    model: PathBuf,
    recipe: Recipe,
    dir: PathBuf,
    /// Made from the final states of the same pass.
    screen: Option<Screen>,
    why: String,
}

/// Looks for the file. An error: there is no use in trying; the server starts without it.
pub fn at_start(model: &Path, recipe: &Recipe, dir: PathBuf) -> Result<AtStart, String> {
    let recipe = Recipe {
        scale_search: ScaleSearch::Feedback,
        ..recipe.clone()
    };
    let checkpoint = MistralCheckpoint::open(model).map_err(|e| e.to_string())?;
    let why = match stored(&checkpoint, &recipe, &dir) {
        Ok(true) => return Ok(AtStart::Ready(recipe, dir)),
        Ok(false) => "first start with this checkpoint and recipe".to_owned(),
        Err(e) => e,
    };
    writable(&dir)?;
    Ok(AtStart::Later(Box::new(Calibration {
        model: model.to_owned(),
        recipe,
        dir,
        screen: None,
        why,
    })))
}

/// Host memory the work takes at most, with room for the rest of the machine.
const HOST_BYTES: u64 = 8_000_000_000;

impl Calibration {
    /// The work for idle time. One pass over the texts makes this file and that of
    /// `--head-screen`, if `screen` is given.
    pub fn work(mut self, screen: Option<Screen>) -> Box<dyn SpareWork> {
        self.screen = screen;
        eprintln!(
            "{}",
            json!({"event": "calibration", "state": "waiting", "reason": self.why,
                "directory": self.dir, "head_screen": self.screen.is_some(),
                "message": "The server is ready. When it is idle it packs the weights again, closer \
                    to the original model (--calibrate): some minutes of idle time, once for this \
                    model, 3 GB on the disk. Requests go first. It is used from the next start on; \
                    until then the answers are those of a server without the option."})
        );
        Box::new(Waiting(Some(self)))
    }

    /// On a thread of its own; [`spare::turn`] holds it while a request is served.
    fn run(self) -> Result<(), String> {
        let clock = Instant::now();
        let checkpoint = MistralCheckpoint::open(&self.model).map_err(|e| e.to_string())?;
        let share = if self.screen.is_some() { 80 } else { 100 };
        let states =
            moe_ref::calibrate::on_cores(crate::prepare::CORES, crate::prepare::step_back, || {
                make(
                    &self.model,
                    &checkpoint,
                    &self.recipe,
                    &self.dir,
                    &clock,
                    share,
                )
            })
            .map_err(|e| e.to_string())??;
        if let Some(screen) = &self.screen {
            screen.make_and_tell(&self.model, &states);
        }
        Ok(())
    }
}

fn room() -> Result<(), String> {
    match crate::model::host_available() {
        Some(free) if free < HOST_BYTES => {
            Err(format!("only {} MB of memory are free", free / 1_000_000))
        }
        _ => Ok(()),
    }
}

/// Nothing of this work needs the device: the first step hands it to a thread.
struct Waiting(Option<Calibration>);

impl SpareWork for Waiting {
    fn step(&mut self, _: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        let Some(work) = self.0.take() else {
            return Ok(true);
        };
        spare::set_cores(crate::prepare::CORES);
        moe_pack::lanes::set_turn(spare::turn);
        let started = std::thread::Builder::new()
            .name("moe-calibrate".into())
            .spawn(move || {
                crate::prepare::step_back();
                if let Err(why) = room().and_then(|()| work.run()) {
                    failed(&why);
                }
            });
        if let Err(e) = started {
            failed(&e.to_string());
        }
        Ok(true)
    }

    fn stop(&mut self, _: &mut VkBackend) -> Result<(), moe_vk::Error> {
        Ok(())
    }
}

fn failed(why: &str) {
    eprintln!(
        "{}",
        json!({"event": "calibration_failed", "reason": why,
            "message": "The server goes on as without --calibrate; the next start tries again."})
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whoever changes a text changes the weights of everybody: the revision has to follow.
    #[test]
    fn the_texts_belong_to_the_revision() {
        let all: String = TEXTS.iter().map(|(n, t)| format!("{n}\n{t}\n")).collect();
        let digest = moe_pack::Digest::of(format!("{TOKENS}\n{all}").as_bytes()).to_string();
        assert_eq!(ScaleSearch::Feedback.label(), "feedback-2");
        assert_eq!(&digest[..16], "c4c2bb455dc2d00d", "raise the revision");
    }

    /// Beside a server: it stands still while a request is served, and what comes out is the
    /// file a start of its own would make.
    #[test]
    fn a_request_holds_the_work_and_the_file_is_the_same() {
        let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from) else {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let base = std::env::temp_dir().join(format!("moe-calibrate-{}", std::process::id()));
        let bytes = |dir: &Path| -> Option<Vec<u8>> {
            let file = std::fs::read_dir(dir).ok()?.flatten().find(|f| {
                let name = f.file_name().into_string().unwrap_or_default();
                name.ends_with(".moepack") && !name.starts_with('.')
            })?;
            std::fs::read(file.path()).ok()
        };
        let plain = Recipe::fast_v0();
        let wanted = recipe(&model, &plain, &base.join("first")).unwrap();
        let AtStart::Later(work) = at_start(&model, &plain, base.join("idle")).unwrap() else {
            panic!("there is no file yet");
        };
        spare::set_cores(crate::prepare::CORES);
        moe_pack::lanes::set_turn(spare::turn);
        spare::set_busy(true);
        let thread = std::thread::spawn(move || work.run());
        std::thread::sleep(std::time::Duration::from_secs(4));
        assert!(!thread.is_finished() && bytes(&base.join("idle")).is_none());
        spare::set_busy(false);
        thread.join().unwrap().unwrap();
        spare::set_cores(0);
        assert_eq!(bytes(&base.join("idle")), bytes(&base.join("first")));
        // The next start finds it.
        let AtStart::Ready(found, _) = at_start(&model, &plain, base.join("idle")).unwrap() else {
            panic!("the file is there");
        };
        assert_eq!(found, wanted);
        std::fs::remove_dir_all(&base).unwrap();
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
        let chat = kinds.remove("chat").unwrap_or_default();
        let (least, most) = (kinds.values().min().unwrap(), kinds.values().max().unwrap());
        assert!(kinds.len() == 4 && most * 3 <= least * 4, "{kinds:?}");
        assert!(
            chat * 5 >= kinds.values().sum::<usize>() * 2,
            "{chat} {kinds:?}"
        );
    }
}
