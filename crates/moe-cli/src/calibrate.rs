//! `--accuracy`: which weights a start computes with, and the trunk packed with error feedback,
//! once, on this machine.
//!
//! What an engine rounds while packing is lost; which part of it hurts depends on what the
//! matrices read. The texts below go through the exact model on the CPU, and every matrix is
//! packed for the inputs it really gets (`moe_ref::calibrate`). The result is an ordinary pack
//! cache, and later starts only read the file.
//! The texts were written for this purpose (CC0) and are not part of the evaluation corpus:
//! accuracy is never measured on a text that shaped the weights.
//!
//! No start depends on the file. Whatever is wrong with it, missing, cut short, damaged, made by
//! another version or for another model, the start takes the next best weights and says so.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use moe_format::MistralCheckpoint;
use moe_pack::{CacheKey, FingerprintMode, PackCache, Recipe, ScaleSearch};
use moe_tokenizer::{
    ChatRequest, ContentPart, Message, PromptFormat, ReasoningEffort, Tekken, Tool, ToolCall,
};
use moe_vk::backend::VkBackend;
use moe_vk::spare::{self, SpareWork};
use serde_json::{Value, json};

use crate::model::{BackendArgs, BackendKind};
use crate::prepare::Screen;

/// `--accuracy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Accuracy {
    /// About the bytes and the speed of the usual weights: rounded for the inputs they get, with
    /// more bits for the two small matrices around the experts.
    Fast,
    /// More bits where rounding hurts most: about an eighth more bytes per token.
    Close,
    /// The weights as they are packed without texts, as in 0.2.0.
    Plain,
}

/// What a device profile has without the option. Without a profile the tier says it all.
const DEFAULT: Accuracy = Accuracy::Plain;

/// Weights packed for their inputs.
#[derive(Clone, Debug)]
pub struct Packed {
    pub recipe: Recipe,
    /// The checked file; `None` where nothing is loaded: for a memory plan and for a walk.
    pub cache: Option<Arc<PackCache>>,
}

/// What a command line asks for.
struct Wanted {
    recipe: Recipe,
    /// What may stand in for it if its file is there.
    instead: Option<Recipe>,
    /// Asked for on the command line: only then a command that cannot do it later makes the file
    /// first.
    named: bool,
}

/// The accuracy of a command line, and whether it names it.
fn chosen(args: &BackendArgs, default: Accuracy) -> Option<(Accuracy, bool)> {
    match args.accuracy {
        Some(a) => Some((a, true)),
        None => args.profile.is_some().then_some((default, false)),
    }
}

/// The recipe with error feedback.
fn for_inputs(recipe: Recipe) -> Recipe {
    Recipe {
        scale_search: ScaleSearch::Feedback,
        ..recipe
    }
}

fn wanted(args: &BackendArgs) -> Result<Option<Wanted>, String> {
    if args.calibrate {
        let recipe = crate::model::recipe(&args.tier)?.ok_or("--calibrate needs a packed tier")?;
        return Ok(Some(Wanted {
            recipe: for_inputs(recipe),
            instead: None,
            named: true,
        }));
    }
    let fast = for_inputs(Recipe::builtin("fast-v1").ok_or("no recipe fast-v1")?);
    let Some((accuracy, named)) = chosen(args, DEFAULT) else {
        return Ok(None);
    };
    Ok(match accuracy {
        Accuracy::Plain => None,
        Accuracy::Fast => Some(Wanted {
            recipe: fast,
            instead: None,
            named,
        }),
        Accuracy::Close => Some(Wanted {
            recipe: for_inputs(Recipe::builtin("close-v0").ok_or("no recipe close-v0")?),
            instead: Some(fast),
            named,
        }),
    })
}

/// The weights a memory plan or a walk is for: those asked for, whether the file exists or not.
pub fn planned(args: &BackendArgs) -> Result<Option<Packed>, String> {
    Ok(wanted(args)?.map(|w| Packed {
        recipe: w.recipe,
        cache: None,
    }))
}

fn directory(args: &BackendArgs) -> Result<PathBuf, String> {
    match &args.pack_cache {
        Some(dir) => Ok(dir.clone()),
        None => crate::model::own_cache_dir(),
    }
}

fn say(event: &Value) {
    eprintln!("{event}");
}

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

/// The file of `recipe` if it is there and whole. `Ok(None)`: there is none; an error: it is
/// damaged and has to be made again.
fn open(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    dir: &Path,
) -> Result<Option<Arc<PackCache>>, String> {
    let key = CacheKey::for_checkpoint(checkpoint, recipe, FingerprintMode::Quick)
        .map_err(|e| e.to_string())?;
    let found = PackCache::find(dir, recipe, &key).map_err(|e| e.to_string())?;
    let Some(cache) = found else {
        return Ok(None);
    };
    cache.read_and_verify().map_err(|e| e.to_string())?;
    cache.tidy_others(moe_pack::tidy::KEEP_BYTES);
    Ok(Some(Arc::new(cache)))
}

/// Whether the directory has what 0.2.1-rc.1 made for `--accuracy fast`. It is not used: its
/// weights are others. It goes when the files of all recipes become too large ([`moe_pack::tidy`]).
fn earlier(checkpoint: &MistralCheckpoint, dir: &Path) -> bool {
    let recipe = for_inputs(Recipe::fast_v0());
    CacheKey::for_checkpoint(checkpoint, &recipe, FingerprintMode::Quick)
        .and_then(|key| PackCache::find(dir, &recipe, &key))
        .is_ok_and(|found| found.is_some())
}

/// Known before the work, not after it: whether the file can be written and has room.
fn writable(checkpoint: &MistralCheckpoint, recipe: &Recipe, dir: &Path) -> Result<(), String> {
    let probe = dir.join(format!(".calibrate-{}", std::process::id()));
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&probe, b""))
        .and_then(|()| std::fs::remove_file(&probe))
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    moe_pack::tidy::remove_abandoned(dir);
    let key = CacheKey::for_checkpoint(checkpoint, recipe, FingerprintMode::Quick)
        .map_err(|e| e.to_string())?;
    let options = moe_pack::PackOptions::default();
    let bytes = moe_pack::PackPlan::new(checkpoint, recipe, key, options.max_part_bytes)
        .map_err(|e| e.to_string())?
        .file_bytes();
    has_room(crate::prepare::free_bytes(dir), bytes).map_err(|e| format!("{}: {e}", dir.display()))
}

fn has_room(free: Option<u64>, bytes: u64) -> Result<(), String> {
    match free {
        Some(free) if free < bytes.saturating_add(crate::prepare::SPARE_BYTES) => Err(format!(
            "only {} MB are free on the disk, {} MB are needed",
            free / 1_000_000,
            bytes.saturating_add(crate::prepare::SPARE_BYTES) / 1_000_000
        )),
        _ => Ok(()),
    }
}

/// Chooses the weights of this start: `args.packed`, or none for the usual packing. A server
/// that can work in idle time gets the work for the file that is missing; other commands make it
/// first. Never an error of the start: every reason is a line in
/// the log. Only a command line that contradicts itself is one.
pub fn choose(
    model: &Path,
    args: &mut BackendArgs,
    idle: bool,
) -> Result<Option<Box<Calibration>>, String> {
    let mut wanted = wanted(args)?;
    args.calibrate = false;
    args.accuracy = Some(Accuracy::Plain);
    let Some(mut wanted) = wanted.take() else {
        return Ok(None);
    };
    crate::model::check_dir(model)?;
    if args.cache_walk.is_some() {
        args.packed = Some(Packed {
            recipe: wanted.recipe,
            cache: None,
        });
        return Ok(None);
    }
    if let Some(fast) = wanted
        .instead
        .take_if(|_| !fits(model, args, &wanted.recipe, idle))
    {
        say(
            &json!({"event": "accuracy", "state": "skipped", "wanted": wanted.recipe.name,
            "reason": "its memory plan is above the limit of the profile",
            "message": "With these users and this context there is no room for the closer weights, so this start goes on with --accuracy fast."}),
        );
        wanted.recipe = fast;
    }
    let name = wanted.recipe.name.clone();
    let checked = MistralCheckpoint::open(model)
        .map_err(|e| e.to_string())
        .and_then(|c| Ok((c, directory(args)?)));
    let (checkpoint, dir) = match checked {
        Ok(v) => v,
        // What is wrong with the model the load says better.
        Err(why) => {
            say(&json!({"event": "accuracy", "state": "skipped", "reason": why}));
            return Ok(None);
        }
    };
    let why = match open(&checkpoint, &wanted.recipe, &dir) {
        Ok(Some(cache)) => {
            args.packed = Some(Packed {
                recipe: wanted.recipe,
                cache: Some(cache),
            });
            say(
                &json!({"event": "accuracy", "state": "used", "weights": name, "directory": dir,
                "message": "The weights are rounded for the inputs they get."}),
            );
            return Ok(None);
        }
        Ok(None) if name == "fast-v1" && earlier(&checkpoint, &dir) => {
            "the file here is that of an earlier `--accuracy fast`, which had other weights"
                .to_owned()
        }
        Ok(None) => "there is no file for this checkpoint, recipe and version yet".to_owned(),
        Err(e) => e,
    };
    let ready = writable(&checkpoint, &wanted.recipe, &dir);
    if ready.is_ok() && !idle && wanted.named {
        let clock = Instant::now();
        say(
            &json!({"event": "accuracy", "state": "packing", "weights": name, "reason": why,
            "directory": dir,
            "message": "Packing the weights for this model once; this takes some minutes, later starts read the file."}),
        );
        let made = make(model, &checkpoint, &wanted.recipe, &dir, &clock, 100)
            .and_then(|_| open(&checkpoint, &wanted.recipe, &dir));
        match made {
            Ok(Some(cache)) => {
                args.packed = Some(Packed {
                    recipe: wanted.recipe,
                    cache: Some(cache),
                });
                return Ok(None);
            }
            Ok(None) => failed("the file is gone"),
            Err(e) => failed(&e),
        }
    }
    // The next best weights that are there.
    if let Some(recipe) = wanted.instead
        && let Ok(Some(cache)) = open(&checkpoint, &recipe, &dir)
    {
        args.packed = Some(Packed {
            recipe,
            cache: Some(cache),
        });
    }
    let now = args
        .packed
        .as_ref()
        .map_or("fast-v0, usual packing", |p| &p.recipe.name);
    match ready {
        Err(e) => {
            say(
                &json!({"event": "accuracy", "state": "skipped", "weights": now, "wanted": name,
                "reason": why, "not_made": e,
                "message": "The file with the better rounded weights cannot be made here, so this start goes on without it."}),
            );
            Ok(None)
        }
        Ok(()) if idle => {
            say(
                &json!({"event": "accuracy", "state": "waiting", "weights": now, "wanted": name,
                "reason": why, "directory": dir, "message": LATER}),
            );
            Ok(Some(Box::new(Calibration {
                model: model.to_owned(),
                recipe: wanted.recipe,
                dir,
                screen: None,
            })))
        }
        Ok(()) => {
            // Otherwise the attempt above failed and said so.
            if !wanted.named {
                say(
                    &json!({"event": "accuracy", "state": "skipped", "weights": now, "wanted": name,
                    "reason": why,
                    "message": "This run uses the usual packing; `moe serve` makes the better file while it is idle, and --accuracy fast makes it before a run."}),
                );
            }
            Ok(None)
        }
    }
}

/// Whether a start with the weights of `recipe` is within the memory limit, with the fewest
/// finished conversations a server can hold. What else is wrong the load says better.
fn fits(model: &Path, args: &BackendArgs, recipe: &Recipe, server: bool) -> bool {
    let sized = BackendArgs {
        packed: Some(Packed {
            recipe: recipe.clone(),
            cache: None,
        }),
        hold: server.then_some(1).or(args.hold),
        ..args.clone()
    };
    crate::model::plan_only(model, &sized)
        .map_or(true, |plan| plan["fits_max_device_bytes"] != false)
}

/// What a server says when it starts without the file.
const LATER: &str = "The server starts with the weights it has; while nobody asks for anything it \
    packs closer ones, once, in some tens of minutes, and the next start uses them.";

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
                json!({"event": "accuracy", "state": "packing", "blocks": done, "of": all,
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
        json!({"event": "accuracy", "state": "done", "files": made.files, "bytes": made.report.packed_bytes,
            "tokens": texts.iter().map(Vec::len).sum::<usize>(),
            "seconds": clock.elapsed().as_secs_f64()})
    );
    Ok(states)
}

/// The file that is missing.
pub struct Calibration {
    model: PathBuf,
    recipe: Recipe,
    dir: PathBuf,
    /// Made from the final states of the same pass.
    screen: Option<Screen>,
}

/// Host memory the work takes at most, with room for the rest of the machine.
const HOST_BYTES: u64 = 8_000_000_000;

impl Calibration {
    /// The work for idle time. One pass over the texts makes this file and that of
    /// `--head-screen`, if `screen` is given.
    pub fn work(mut self, screen: Option<Screen>) -> Box<dyn SpareWork> {
        self.screen = screen;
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
    say(
        &json!({"event": "accuracy", "state": "failed", "reason": why,
        "message": "Nothing else changes: the weights in use stay, and the next start tries again."}),
    );
}

/// Whether a server on this backend has idle time for the work.
pub fn has_idle_time(args: &BackendArgs) -> bool {
    args.backend != BackendKind::Reference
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

    fn args(dir: &Path, more: &[&str]) -> BackendArgs {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let line = [
            "moe",
            "--backend",
            "vulkan",
            "--tier",
            "fast-v0",
            "--pack-cache",
        ];
        let line = line.into_iter().chain([dir.to_str().unwrap()]);
        Line::try_parse_from(line.chain(more.iter().copied()))
            .unwrap()
            .backend
    }

    /// The default is one constant: it counts with a profile only, and never makes a command
    /// pack before it runs.
    #[test]
    fn the_default_counts_with_a_profile_and_is_not_a_wish() {
        assert_eq!(chosen(&args(Path::new("x"), &[]), Accuracy::Fast), None);
        let line = [
            "--device-profile",
            crate::profile::NAME,
            "--max-context",
            "24576",
        ];
        let mut a = args(
            Path::new("x"),
            &[&line[..], &["--max-pass-rows", "32"]].concat(),
        );
        a.resolve_profile().unwrap();
        assert_eq!(chosen(&a, Accuracy::Fast), Some((Accuracy::Fast, false)));
        assert_eq!(chosen(&a, DEFAULT), Some((Accuracy::Plain, false)));
        a.accuracy = Some(Accuracy::Close);
        assert_eq!(chosen(&a, DEFAULT), Some((Accuracy::Close, true)));
    }

    fn tiny() -> Option<PathBuf> {
        let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
        if dir.is_none() {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        }
        dir
    }

    fn cache_file(dir: &Path) -> Option<PathBuf> {
        let files = std::fs::read_dir(dir).ok()?.flatten().map(|f| f.path());
        files.into_iter().find(|f| {
            let name = f.file_name().unwrap().to_str().unwrap();
            name.ends_with(".moepack") && !name.starts_with('.')
        })
    }

    /// Beside a server: it stands still while a request is served, and what comes out is the
    /// file a run of its own would make. No state of the directory keeps a server from starting.
    #[test]
    fn a_request_holds_the_work_and_no_file_stops_a_start() {
        let Some(model) = tiny() else { return };
        let base = moe_format::testing::TempDir::new("moe-accuracy").unwrap();
        let (first, idle) = (base.path().join("first"), base.path().join("idle"));
        let mut run = args(&first, &["--calibrate"]);
        assert!(choose(&model, &mut run, false).unwrap().is_none());
        assert!(run.packed.unwrap().cache.is_some());
        let good = std::fs::read(cache_file(&first).unwrap()).unwrap();

        let mut start = args(&idle, &["--calibrate"]);
        let work = choose(&model, &mut start, true).unwrap().unwrap();
        assert!(start.packed.is_none());
        spare::set_cores(crate::prepare::CORES);
        moe_pack::lanes::set_turn(spare::turn);
        spare::set_busy(true);
        let thread = std::thread::spawn(move || work.run());
        std::thread::sleep(std::time::Duration::from_secs(4));
        assert!(!thread.is_finished() && cache_file(&idle).is_none());
        spare::set_busy(false);
        thread.join().unwrap().unwrap();
        spare::set_cores(0);
        let file = cache_file(&idle).unwrap();
        assert!(std::fs::read(&file).unwrap() == good);

        // The next start finds it. A file that is cut short, has a wrong bit, belongs to
        // another recipe or is empty is as good as none, and is made again.
        let state = |bytes: &[u8]| {
            std::fs::write(&file, bytes).unwrap();
            let mut start = args(&idle, &["--calibrate"]);
            let work = choose(&model, &mut start, true).unwrap();
            assert_eq!(start.packed.is_some(), work.is_none());
            work.is_none()
        };
        assert!(state(&good));
        let mut bit = good.clone();
        let last = bit.len() - 1;
        bit[last - 4096] ^= 1;
        let other = base.path().join("other");
        let mut plain = args(&other, &["--calibrate"]);
        plain.tier = "dense8-v0".into();
        choose(&model, &mut plain, false).unwrap();
        let other = std::fs::read(cache_file(&other).unwrap()).unwrap();
        for bytes in [&good[..good.len() / 2], &good[..64], &[], &bit, &other] {
            assert!(!state(bytes));
        }
        assert!(state(&good));

        // A directory that is none.
        let mut start = args(&file, &["--calibrate"]);
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert!(start.packed.is_none());
    }

    #[test]
    fn without_the_option_the_default_decides_and_only_with_a_profile() {
        let dir = Path::new("nowhere");
        for more in [&[][..], &["--device-profile", "radeon-8060s"]] {
            let mut a = args(dir, more);
            a.resolve_profile().unwrap();
            let packed = a.profile.is_some() && DEFAULT != Accuracy::Plain;
            assert_eq!(wanted(&a).unwrap().is_some(), packed);
        }
        assert!(
            wanted(&args(dir, &["--accuracy", "fast"]))
                .unwrap()
                .is_some()
        );
    }

    /// `close` takes the place of nothing until its file is there: until then a start uses the
    /// file of `fast` if there is one, else the usual packing.
    #[test]
    fn close_waits_and_fast_stands_in() {
        let Some(model) = tiny() else { return };
        let base = moe_format::testing::TempDir::new("moe-close").unwrap();
        let name = |a: &BackendArgs| a.packed.as_ref().map(|p| p.recipe.name.clone());
        let mut start = args(base.path(), &["--accuracy", "close"]);
        assert!(choose(&model, &mut start, true).unwrap().is_some());
        assert_eq!(name(&start), None);
        let mut run = args(base.path(), &["--accuracy", "fast"]);
        choose(&model, &mut run, false).unwrap();
        assert_eq!(name(&run).as_deref(), Some("fast-v1"));
        let mut start = args(base.path(), &["--accuracy", "close"]);
        let work = choose(&model, &mut start, true).unwrap().unwrap();
        assert_eq!(name(&start).as_deref(), Some("fast-v1"));
        work.run().unwrap();
        let mut start = args(base.path(), &["--accuracy", "close"]);
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert_eq!(name(&start).as_deref(), Some("close-v0"));
        // Both files stay, and `plain` looks at neither.
        let mut start = args(base.path(), &["--accuracy", "fast"]);
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert_eq!(name(&start).as_deref(), Some("fast-v1"));
        let mut start = args(base.path(), &["--accuracy", "plain"]);
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert_eq!(name(&start), None);
        // The memory limit of a device: with none to spare `close` is not even begun.
        let mut start = args(
            base.path(),
            &["--accuracy", "close", "--max-gpu-bytes", "1M"],
        );
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert_eq!(name(&start).as_deref(), Some("fast-v1"));
    }

    /// The file of 0.2.1-rc.1 is known as such, not used, and a new one is made beside it.
    #[test]
    fn the_file_of_an_earlier_fast_is_made_anew() {
        let Some(model) = tiny() else { return };
        let base = moe_format::testing::TempDir::new("moe-earlier").unwrap();
        let checkpoint = MistralCheckpoint::open(&model).unwrap();
        assert!(!earlier(&checkpoint, base.path()));
        let old = for_inputs(Recipe::fast_v0());
        make(&model, &checkpoint, &old, base.path(), &Instant::now(), 100).unwrap();
        assert!(earlier(&checkpoint, base.path()));
        let mut start = args(base.path(), &["--accuracy", "fast"]);
        let work = choose(&model, &mut start, true).unwrap().unwrap();
        assert!(start.packed.is_none());
        work.run().unwrap();
        let mut start = args(base.path(), &["--accuracy", "fast"]);
        assert!(choose(&model, &mut start, true).unwrap().is_none());
        assert_eq!(start.packed.unwrap().recipe.name, "fast-v1");
    }

    #[test]
    fn a_disk_without_room_is_known_before_the_work() {
        let spare = crate::prepare::SPARE_BYTES;
        assert!(has_room(Some(3_000_000_000 + spare), 3_000_000_000).is_ok());
        assert!(has_room(None, 3_000_000_000).is_ok());
        let e = has_room(Some(3_000_000_000), 3_000_000_000).unwrap_err();
        assert!(
            e.contains("only 3000 MB are free") && e.contains("4000 MB are needed"),
            "{e}"
        );
    }

    /// The bounds of `--head-screen` belong to one output matrix: all choices share it.
    #[test]
    fn every_accuracy_has_the_same_output_matrix() {
        let head = |r: Recipe| {
            r.format_for(&moe_pack::recipe::TensorTraits {
                name: "output.weight",
                class: moe_pack::TensorClass::OutputHead,
                has_fp8_scales: false,
            })
        };
        let close = Recipe::builtin("close-v0").unwrap();
        assert_eq!(head(close), head(Recipe::fast_v0()));
        let fast = Recipe::builtin("fast-v1").unwrap();
        assert_eq!(head(fast), head(Recipe::fast_v0()));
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
