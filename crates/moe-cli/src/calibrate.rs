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
    /// Between `fast` and `close`: more bits in the recurrent layers, with all switches of the
    /// profile. About a tenth more bytes per token.
    Near,
    /// More bits where rounding hurts most: about an eighth more bytes per token.
    Close,
    /// The weights as they are packed without texts, as in 0.2.0.
    Plain,
}

/// What a device profile has without the option. Without a profile the tier says it all.
const DEFAULT: Accuracy = Accuracy::Fast;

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
        None => args.device_profile.is_some().then_some((default, false)),
    }
}

/// The accuracy a start has, named or not: which kernels its profile needs. `None` without a
/// profile.
pub fn effective(args: &BackendArgs) -> Option<Accuracy> {
    chosen(args, DEFAULT).map(|(accuracy, _)| accuracy)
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
    let Some((accuracy, named)) = chosen(args, DEFAULT) else {
        return Ok(None);
    };
    let builtin = |name: &str| {
        Recipe::builtin(name)
            .map(for_inputs)
            .ok_or_else(|| format!("no recipe {name}"))
    };
    let fast = builtin("fast-v1")?;
    Ok(match accuracy {
        Accuracy::Plain => None,
        Accuracy::Fast => Some(Wanted {
            recipe: fast,
            instead: None,
            named,
        }),
        Accuracy::Near => Some(Wanted {
            recipe: builtin("near-v0")?,
            instead: Some(fast),
            named,
        }),
        Accuracy::Close => Some(Wanted {
            recipe: builtin("close-v0")?,
            instead: Some(fast),
            named,
        }),
    })
}

/// Whether nobody asked for these weights and there is no room for them where the usual ones may
/// still have some: then the default must not be what keeps a server from starting.
fn too_large(model: &Path, args: &BackendArgs, wanted: &Wanted, server: bool) -> bool {
    !wanted.named && !fits(model, args, &wanted.recipe, server)
}

/// [`planned`] for a server with this model: what [`choose`] takes once the files are there.
pub fn planned_for(model: &Path, args: &BackendArgs) -> Result<Option<Packed>, String> {
    let Some(mut w) = wanted(args)? else {
        return Ok(None);
    };
    if too_large(model, args, &w, true) {
        no_room(&w.recipe.name);
        return Ok(None);
    }
    give_way(model, args, &mut w, true);
    Ok(Some(Packed {
        recipe: w.recipe,
        cache: None,
    }))
}

/// Takes what may stand in for the weights asked for where only that has room, and says so.
fn give_way(model: &Path, args: &BackendArgs, wanted: &mut Wanted, server: bool) {
    let recipe = &wanted.recipe;
    let small = |_: &mut Recipe| !fits(model, args, recipe, server);
    if let Some(fast) = wanted.instead.take_if(small) {
        say(
            &json!({"event": "accuracy", "state": "skipped", "wanted": wanted.recipe.name,
            "reason": "its memory plan is above the limit of the profile",
            "message": "With these users and this context there is no room for the closer weights, so this start goes on as with --accuracy fast."}),
        );
        wanted.recipe = fast;
    }
}

fn no_room(name: &str) {
    say(
        &json!({"event": "accuracy", "state": "skipped", "weights": "fast-v0, usual packing",
        "wanted": name, "reason": "its memory plan is above the limit of the profile",
        "message": "With these users, this context and these switches there is no room for the closer weights, so this start uses those of --accuracy plain."}),
    );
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

/// Says before weight files are read once more why, and how much: a start never takes longer
/// without a word.
fn reading(name: &str) -> impl FnMut(&str, u64) {
    move |why, bytes| {
        say(
            &json!({"event": "accuracy", "state": "checking", "weights": name, "reason": why,
            "bytes": bytes,
            "message": "Reading the weights these were packed from once more, to know whether they are still the same. If not, they are packed again."}),
        );
    }
}

/// The file of `recipe` if it is there, whole and made from these weights. `Ok(None)`: there is
/// none; an error: it has to be made again.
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
    cache
        .check_sources(checkpoint, &mut reading(&recipe.name))
        .and_then(|_| cache.read_and_verify())
        .map_err(|e| e.to_string())?;
    for (file, bytes) in cache.tidy_others(moe_pack::tidy::KEEP_BYTES) {
        crate::prepare::removed(&file, bytes);
    }
    Ok(Some(Arc::new(cache)))
}

fn rejected(name: &str, why: &str) {
    say(&json!({"event": "accuracy", "state": "rejected", "weights": name, "reason": why}));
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
    let bytes = file_bytes(checkpoint, recipe)?;
    has_room(crate::prepare::free_bytes(dir), bytes).map_err(|e| format!("{}: {e}", dir.display()))
}

/// Size of the file of `recipe`.
fn file_bytes(checkpoint: &MistralCheckpoint, recipe: &Recipe) -> Result<u64, String> {
    let key = CacheKey::for_checkpoint(checkpoint, recipe, FingerprintMode::Quick)
        .map_err(|e| e.to_string())?;
    let options = moe_pack::PackOptions::default();
    let plan = moe_pack::PackPlan::new(checkpoint, recipe, key, options.max_part_bytes);
    Ok(plan.map_err(|e| e.to_string())?.file_bytes())
}

pub(crate) fn has_room(free: Option<u64>, bytes: u64) -> Result<(), String> {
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
    if too_large(model, args, &wanted, idle) {
        no_room(&wanted.recipe.name);
        return Ok(None);
    }
    if args.cache_walk.is_some() {
        args.packed = Some(Packed {
            recipe: wanted.recipe,
            cache: None,
        });
        return Ok(None);
    }
    give_way(model, args, &mut wanted, idle);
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
    let mut failure = None;
    if ready.is_ok()
        && !idle
        && wanted.named
        && let Err(why) = enough_memory()
    {
        failure = Some(why);
    } else if ready.is_ok() && !idle && wanted.named {
        let clock = Instant::now();
        say(
            &json!({"event": "accuracy", "state": "packing", "weights": name, "reason": why,
            "directory": dir,
            "message": "Packing the weights for this model once; this takes some minutes, later starts read the file."}),
        );
        let made = make(model, &checkpoint, &wanted.recipe, &dir, &clock)
            .and_then(|_| open(&checkpoint, &wanted.recipe, &dir));
        match made {
            Ok(Some(cache)) => {
                args.packed = Some(Packed {
                    recipe: wanted.recipe,
                    cache: Some(cache),
                });
                return Ok(None);
            }
            Ok(None) => failure = Some("the file is gone".to_owned()),
            Err(e) => failure = Some(e),
        }
    }
    // The next best weights that are there.
    if let Some(recipe) = wanted.instead {
        match open(&checkpoint, &recipe, &dir) {
            Ok(Some(cache)) => {
                args.packed = Some(Packed {
                    recipe,
                    cache: Some(cache),
                });
            }
            Ok(None) => {}
            Err(e) => rejected(&recipe.name, &e),
        }
    }
    let now = args
        .packed
        .as_ref()
        .map_or("fast-v0, usual packing", |p| &p.recipe.name);
    if let Some(why) = failure {
        say(
            &json!({"event": "accuracy", "state": "failed", "weights": now, "wanted": name,
            "reason": why,
            "message": "This run goes on with other weights than those asked for: the ones named here. The next one tries again."}),
        );
        return Ok(None);
    }
    match ready {
        Err(e) => {
            say(
                &json!({"event": "accuracy", "state": "skipped", "weights": now, "wanted": name,
                "reason": why, "not_made": e,
                "message": "The file with the better rounded weights cannot be made here, so this start and the next ones go on without it. --pack-cache names another directory; --accuracy plain does without the file for good."}),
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
            say(
                &json!({"event": "accuracy", "state": "skipped", "weights": now, "wanted": name,
                "reason": why,
                "message": "This run uses the usual packing, so its answers are those of --accuracy plain. `moe prepare` makes the better file, and so does `moe serve` while it is idle."}),
            );
            Ok(None)
        }
    }
}

/// [`choose`] for a measurement: the weights a server has once its files are there, made first if
/// they are missing. An error instead of others in their place.
pub fn choose_exactly(model: &Path, args: &mut BackendArgs) -> Result<(), String> {
    let wanted = wanted(args)?.map(|w| w.recipe);
    if !args.calibrate {
        args.accuracy = effective(args);
    }
    choose(model, args, false)?;
    let got = args.packed.as_ref().map(|p| &p.recipe);
    if got.map(Recipe::hash) == wanted.as_ref().map(Recipe::hash) {
        return Ok(());
    }
    let name = wanted.map_or_else(|| "the usual packing".to_owned(), |r| r.name);
    Err(format!(
        "the weights `{name}` are not there and could not be made (see above); nothing is measured \
         with others. `moe prepare` makes them beforehand"
    ))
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
const LATER: &str = "The server starts with the weights it has. While nobody asks for anything it \
    packs closer ones, once, in some tens of minutes; the next start uses them, this one never \
    changes its weights. `moe prepare` does the same before a start, with all cores.";

/// How far the work is, for the log: every fourth block, with a guess of what is left.
fn progress(clock: Instant) -> impl FnMut(usize, usize) -> Result<(), String> {
    move |done, all| {
        if done == 1 || done.is_multiple_of(4) || done == all {
            let seconds = clock.elapsed().as_secs_f64();
            let left = seconds / done.max(1) as f64 * (all - done) as f64;
            say(
                &json!({"event": "accuracy", "state": "packing", "blocks": done, "of": all,
                "percent": done * 100 / all, "seconds": seconds,
                "minutes_left": (left / 60.0).ceil()}),
            );
        }
        Ok(())
    }
}

/// Computes and stores the file; the final states of the texts.
fn make(
    model: &Path,
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    dir: &Path,
    clock: &Instant,
) -> Result<Vec<f32>, String> {
    let tokenizer = Tekken::from_file(model.join("tekken.json")).map_err(|e| e.to_string())?;
    let texts = sequences(&tokenizer)?;
    let (made, states) =
        moe_ref::calibrate::pack_with_texts(checkpoint, recipe, dir, &texts, &mut progress(*clock))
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
    /// The work for idle time.
    pub fn work(self) -> Box<dyn SpareWork> {
        Box::new(Waiting(Some(self)))
    }

    /// Makes the file of `--head-screen` too, from the states of the same pass.
    pub fn with(mut self, screen: Screen) -> Self {
        self.screen = Some(screen);
        self
    }

    /// The whole work, on a thread for it; says how it went. `earlier`: whether what was to be
    /// made before it is there.
    pub fn run_and_tell(self, earlier: bool) {
        match room().and_then(|()| self.run()) {
            Ok(()) if earlier => say(&json!({"event": "preparation", "state": "ready",
                "message": "Everything is prepared. Restart the server when it suits you: from then on its answers are closer to the original model. Until then nothing changes."})),
            Ok(()) => {}
            Err(why) => failed(&why),
        }
    }

    /// On a thread of its own; [`spare::turn`] holds it while a request is served.
    fn run(self) -> Result<(), String> {
        let clock = Instant::now();
        let checkpoint = MistralCheckpoint::open(&self.model).map_err(|e| e.to_string())?;
        let states =
            moe_ref::calibrate::on_cores(crate::prepare::CORES, crate::prepare::step_back, || {
                make(&self.model, &checkpoint, &self.recipe, &self.dir, &clock)
            })
            .map_err(|e| e.to_string())??;
        if let Some(screen) = &self.screen {
            screen.make_and_tell(&self.model, &states);
        }
        Ok(())
    }
}

/// [`room`] for a command that makes the file first. The small model of the unit tests needs next
/// to nothing, and their machine may have little.
fn enough_memory() -> Result<(), String> {
    if cfg!(test) { Ok(()) } else { room() }
}

fn room() -> Result<(), String> {
    match crate::model::host_available() {
        Some(free) if free < HOST_BYTES => Err(format!(
            "only {} MB of memory are free, {} MB are needed; without a server beside it \
                 `moe prepare` has more",
            free / 1_000_000,
            HOST_BYTES / 1_000_000
        )),
        _ => Ok(()),
    }
}

/// From now on the work on the processor takes few cores and waits while a request is served.
pub fn beside_a_server() {
    spare::set_cores(crate::prepare::CORES);
    moe_pack::lanes::set_turn(spare::turn);
}

/// Makes what is missing of the files a start with `args` reads, without a device and with all
/// cores: for `moe prepare`. What was there and what was made.
pub fn make_all(model: &Path, args: &mut BackendArgs) -> Result<Value, String> {
    let clock = Instant::now();
    let checkpoint = MistralCheckpoint::open(model).map_err(|e| e.to_string())?;
    args.packed = planned(args)?;
    let mut out = json!({"event": "prepared"});
    let weights = match &args.packed {
        None => None,
        Some(p) => {
            let dir = directory(args)?;
            let there = match open(&checkpoint, &p.recipe, &dir) {
                Ok(Some(cache)) => {
                    // Nobody waits for a server here.
                    if !cache.has_record() {
                        record(&checkpoint, &cache);
                    }
                    true
                }
                Ok(None) => false,
                Err(why) => {
                    rejected(&p.recipe.name, &why);
                    false
                }
            };
            out["weights"] = json!({"name": p.recipe.name, "directory": dir, "made": !there});
            (!there).then(|| (p.recipe.clone(), dir))
        }
    };
    let screen = match args.head_screen {
        None => None,
        Some(_) => {
            let screen = Screen::of(model, args)?;
            let there = !screen.is_earlier() && screen.open().is_ok();
            out["head_screen"] = json!({"file": screen.file(), "made": !there});
            (!there).then_some(screen)
        }
    };
    // Everything that can be wrong before the work, not after half an hour of it.
    if let Some(screen) = &screen {
        screen.has_room(0)?;
    }
    if let Some((recipe, dir)) = &weights {
        writable(&checkpoint, recipe, dir)?;
    }
    if let (Some(screen), Some((recipe, dir))) = (&screen, &weights)
        && screen.is_beside(dir)
    {
        screen.has_room(file_bytes(&checkpoint, recipe)?)?;
    }
    if weights.is_some() || screen.is_some() {
        room()?;
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let states =
            moe_ref::calibrate::on_cores(cores, crate::prepare::step_back, || match &weights {
                Some((recipe, dir)) => make(model, &checkpoint, recipe, dir, &clock),
                None => {
                    let tokenizer =
                        Tekken::from_file(model.join("tekken.json")).map_err(|e| e.to_string())?;
                    let texts = sequences(&tokenizer)?;
                    moe_ref::calibrate::final_states(&checkpoint, &texts, &mut progress(clock))
                        .map_err(|e| e.to_string())
                }
            })
            .map_err(|e| e.to_string())??;
        // Read back as a start does it: only then it is done.
        if let Some((recipe, dir)) = &weights {
            open(&checkpoint, recipe, dir)?.ok_or("the file of the weights is gone")?;
        }
        if let Some(screen) = &screen {
            let made = screen.make(model, &states).and_then(|_| screen.open());
            made.map_err(|e| {
                let rest = if args.packed.is_some() {
                    "; the weights are there, and the next start uses them"
                } else {
                    ""
                };
                format!("the file of --head-screen: {e}{rest}")
            })?;
        }
    }
    out["seconds"] = clock.elapsed().as_secs_f64().into();
    Ok(out)
}

/// Gives a file of an earlier version the record of what it was made from.
fn record(checkpoint: &MistralCheckpoint, cache: &PackCache) {
    let name = &cache.recipe().name;
    let mut reading = |why: &str, bytes: u64| {
        say(
            &json!({"event": "accuracy", "state": "recording", "weights": name, "reason": why,
            "bytes": bytes,
            "message": "Reading the weights these were packed from once. From then on a copy of the model needs no new packing."}),
        );
    };
    match cache.record_sources(checkpoint, &mut reading) {
        Ok(()) => say(&json!({"event": "accuracy", "state": "recorded", "weights": name})),
        Err(e) => say(
            &json!({"event": "accuracy", "state": "not_recorded", "weights": name,
            "reason": e.to_string(), "message": "The next start tries again."}),
        ),
    }
}

/// [`record`] beside a server that runs already, on a few cores and not while it computes. No
/// start waits for this. `first`: the first part of the file its weights came from.
pub fn record_later(model: &Path, first: &Path) {
    let unrecorded = |c: &PackCache| !c.has_record();
    let Some(cache) = PackCache::open_path(first).ok().filter(unrecorded) else {
        return;
    };
    beside_a_server();
    let model = model.to_owned();
    let work = move || match MistralCheckpoint::open(&model) {
        Ok(checkpoint) => record(&checkpoint, &cache),
        Err(e) => failed(&e.to_string()),
    };
    let started = std::thread::Builder::new()
        .name("moe-record".into())
        .spawn(move || {
            crate::prepare::step_back();
            moe_ref::calibrate::on_cores(crate::prepare::CORES, crate::prepare::step_back, work)
        });
    if let Err(e) = started {
        failed(&e.to_string());
    }
}

/// Nothing of this work needs the device: the first step hands it to a thread.
struct Waiting(Option<Calibration>);

impl SpareWork for Waiting {
    fn step(&mut self, _: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        let Some(work) = self.0.take() else {
            return Ok(true);
        };
        beside_a_server();
        let started = std::thread::Builder::new()
            .name("moe-calibrate".into())
            .spawn(move || {
                crate::prepare::step_back();
                work.run_and_tell(true);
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
        assert_eq!(chosen(&a, Accuracy::Plain), Some((Accuracy::Plain, false)));
        assert_eq!(chosen(&a, DEFAULT), Some((Accuracy::Fast, false)));
        assert_eq!(effective(&a), Some(Accuracy::Fast));
        assert_eq!(effective(&args(Path::new("x"), &[])), None);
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
            assert_eq!(wanted(&a).unwrap().is_some(), a.profile.is_some());
        }
        let mut a = args(
            dir,
            &["--device-profile", "radeon-8060s", "--accuracy", "plain"],
        );
        a.resolve_profile().unwrap();
        assert!(wanted(&a).unwrap().is_none() && planned(&a).unwrap().is_none());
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

    /// The default never keeps a server from starting: without room for it the start has the usual
    /// weights, also in its plan. Who asks for it by name hears that it does not fit.
    #[test]
    fn a_default_without_room_gives_way() {
        let Some(model) = tiny() else { return };
        // A memory plan needs the shapes of the real model; the weights are a hole.
        let shapes = moe_format::testing::TempDir::new("moe-room-model").unwrap();
        let (tekken, model) = (model.join("tekken.json"), shapes.path().join("model"));
        crate::kernels::write_headers(&model).unwrap();
        std::fs::copy(tekken, model.join("tekken.json")).unwrap();
        let base = moe_format::testing::TempDir::new("moe-room").unwrap();
        let start = |more: &[&str]| {
            let line = [&["--device-profile", "radeon-8060s"], more].concat();
            let mut a = args(base.path(), &line);
            a.resolve_profile().unwrap();
            a
        };
        let small = ["--max-gpu-bytes", "1M"];
        let mut a = start(&small);
        assert!(planned_for(&model, &a).unwrap().is_none());
        assert!(choose(&model, &mut a, true).unwrap().is_none());
        assert!(a.packed.is_none());
        let mut a = start(&[&small[..], &["--accuracy", "fast"]].concat());
        assert!(planned_for(&model, &a).unwrap().is_some());
        assert!(choose(&model, &mut a, true).unwrap().is_some());
        // With room it waits for idle time, and other commands go on without it.
        for idle in [true, false] {
            let mut a = start(&[]);
            assert!(planned_for(&model, &a).unwrap().is_some());
            assert_eq!(choose(&model, &mut a, idle).unwrap().is_some(), idle);
            assert!(a.packed.is_none());
            assert_eq!(std::fs::read_dir(base.path()).unwrap().count(), 0);
        }
    }

    /// Going from one accuracy to the next and back packs nothing anew: the files of all of them
    /// stay, and those of `--head-screen` beside them.
    #[test]
    fn the_files_of_every_accuracy_have_room_together() {
        let base = moe_format::testing::TempDir::new("moe-all-files").unwrap();
        let model = base.path().join("model");
        crate::kernels::write_headers(&model).unwrap();
        let checkpoint = MistralCheckpoint::open(&model).unwrap();
        let all: u64 = ["fast-v1", "near-v0", "close-v0"]
            .iter()
            .map(|name| for_inputs(Recipe::builtin(name).unwrap()))
            .map(|recipe| file_bytes(&checkpoint, &recipe).unwrap())
            .sum();
        assert!(all > 9_000_000_000, "{all}");
        assert!(all <= moe_pack::tidy::KEEP_BYTES, "{all}");
        // That of this version and of the one before.
        let screens = 2 * crate::prepare::FILE_BYTES;
        assert!(all + screens <= crate::prepare::KEEP_BYTES, "{all}");
    }

    /// The plan is for the weights a start takes: `near` and `close` give way to `fast` where only
    /// that has room.
    #[test]
    fn a_plan_gives_way_as_a_start_does() {
        let Some(tiny) = tiny() else { return };
        let base = moe_format::testing::TempDir::new("moe-plan-room").unwrap();
        let model = base.path().join("model");
        crate::kernels::write_headers(&model).unwrap();
        std::fs::copy(tiny.join("tekken.json"), model.join("tekken.json")).unwrap();
        let needed = |name: &str| {
            let a = BackendArgs {
                packed: Some(Packed {
                    recipe: for_inputs(Recipe::builtin(name).unwrap()),
                    cache: None,
                }),
                hold: Some(1),
                ..args(base.path(), &["--max-context", "8192"])
            };
            let plan = crate::model::plan_only(&model, &a).unwrap();
            plan["device_bytes_needed"].as_u64().unwrap()
        };
        let fast = needed("fast-v1");
        for (option, name) in [("near", "near-v0"), ("close", "close-v0")] {
            let more = needed(name);
            assert!(more > fast);
            for (limit, want) in [(more, name), (more - 1, "fast-v1"), (fast - 1, "fast-v1")] {
                let limit = limit.to_string();
                let line = ["--accuracy", option, "--max-context", "8192"];
                let mut a = args(
                    base.path(),
                    &[&line[..], &["--max-gpu-bytes", &limit]].concat(),
                );
                let plan = planned_for(&model, &a).unwrap().unwrap();
                assert_eq!(plan.recipe.name, want, "{option}, {limit}");
                // And says which.
                let named = BackendArgs {
                    packed: Some(plan),
                    ..a.clone()
                };
                let said = crate::model::plan_only(&model, &named).unwrap();
                assert_eq!(said["weights"], format!("{want} feedback-2"));
                let start = choose(&model, &mut a, true).unwrap().unwrap();
                assert_eq!(start.recipe.name, want, "{option}, {limit}");
            }
        }
    }

    /// The same profile can now leave room for a different recipe. Compare kernels with a
    /// fixed recipe, not just the same command line and number of users.
    #[test]
    fn compact_experts_can_make_room_for_closer_weights() {
        let Some(model) = tiny() else { return };
        let dir = moe_format::testing::TempDir::new("moe-compact-room").unwrap();
        let shapes = dir.path().join("model");
        crate::kernels::write_headers(&shapes).unwrap();
        std::fs::copy(model.join("tekken.json"), shapes.join("tekken.json")).unwrap();
        let path = dir.path().join("profile.json");
        for compact in [false, true] {
            let mut profile = crate::profile::preset().unwrap();
            profile["prefill"]["compact_experts"] = compact.into();
            std::fs::write(&path, profile.to_string()).unwrap();
            let mut a = args(
                dir.path(),
                &[
                    "--device-profile",
                    path.to_str().unwrap(),
                    "--users",
                    "8",
                    "--max-context",
                    "65536",
                    "--prefill-chunk",
                    "12288",
                ],
            );
            a.resolve_profile().unwrap();
            let plan = planned_for(&shapes, &a).unwrap();
            assert_eq!(
                plan.as_ref().map(|p| p.recipe.name.as_str()),
                compact.then_some("fast-v1")
            );
            a.accuracy = Some(Accuracy::Plain);
            assert!(planned_for(&shapes, &a).unwrap().is_none());
            a.accuracy = Some(Accuracy::Near);
            let near = wanted(&a).unwrap().unwrap();
            assert_eq!(fits(&shapes, &a, &near.recipe, true), compact);
        }
    }

    /// The file of 0.2.1-rc.1 is known as such, not used, and a new one is made beside it.
    #[test]
    fn the_file_of_an_earlier_fast_is_made_anew() {
        let Some(model) = tiny() else { return };
        let base = moe_format::testing::TempDir::new("moe-earlier").unwrap();
        let checkpoint = MistralCheckpoint::open(&model).unwrap();
        assert!(!earlier(&checkpoint, base.path()));
        let old = for_inputs(Recipe::fast_v0());
        make(&model, &checkpoint, &old, base.path(), &Instant::now()).unwrap();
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
        for name in ["fast-v1", "near-v0", "close-v0"] {
            let recipe = Recipe::builtin(name).unwrap();
            assert_eq!(head(recipe), head(Recipe::fast_v0()), "{name}");
        }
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
