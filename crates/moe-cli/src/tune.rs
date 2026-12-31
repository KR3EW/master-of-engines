//! `moe tune`: measures on this machine the switches of the device profile that nobody has
//! measured yet, and writes down which make it faster, for `moe serve --tuned`.
//!
//! The weights are loaded once. Between two measurements only kernels and options change
//! ([`moe_vk::backend::VkBackend::switch_to`]), with the same proof of every new kernel as at the
//! start of a server: alone twice, then bundled, every submission within the same limits. Each
//! switch is measured without, with, with, without; what counts as a gain is in
//! [`crate::tune_rules`], the file in [`crate::tuned`].
//!
//! After every switch the state is written, so a run can stop at any time and go on later. A
//! switch that was being measured when the program ended without a word is not tried again.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use moe_engine::{Event, Finish, Request, SamplerParams, Summary};
use moe_tokenizer::{ChatRequest, Message, PromptFormat};
use moe_vk::selfcheck;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::batch::{Shared, digest};
use crate::model::{self, BackendArgs, Changed, Reproof};
use crate::serve::{Sharing, share_passes};
use crate::tune_rules::{self as rules, Block, Likeness, Part, Reading, Set, Switch, Verdict};
use crate::tuned::{self, Found, Key, Tuned};

#[path = "tune_long.rs"]
mod long;
#[path = "tune_mixed.rs"]
mod mixed;
#[cfg(test)]
#[path = "tune_sim.rs"]
mod sim;

/// Arguments of `moe tune`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// Directory of the kernel cache, as for `moe serve`.
    #[arg(long)]
    kernel_cache: Option<PathBuf>,
    /// Only the most promising switches: three for prompts and three for writing.
    #[arg(long)]
    quick: bool,
    /// Measure what matters with this many users at the same time (2, 4 or 8) instead of
    /// prompts and writing with one user.
    #[arg(long, default_value_t = 1, value_parser = model::parse_users)]
    users: u32,
    /// Measure instead what helps only requests with `top_p` or `top_k`, by writing with `top_p`
    /// 0.95 and with `top_k` 20. For one user; what earlier calls found stays.
    #[arg(long, conflicts_with_all = ["users", "quick"])]
    sampling: bool,
    /// Measure instead what helps only very long conversations (`index_sieve`): one text is read
    /// up to 500,000 tokens, and answers are written at 250,000 and there. Takes about a quarter
    /// of an hour. For one user and `--grow-context` with `f32`, so not with
    /// `--prompt-weights original`; what earlier calls found stays.
    #[arg(long, conflicts_with_all = ["users", "quick", "sampling", "allow_rounding"])]
    long: bool,
    /// A text of yours for `--long`, at best of 500,000 tokens (2 MB). Without it texts of this
    /// program are read in changing order. They repeat, which the switch helps less with.
    #[arg(long, requires = "long", value_name = "FILE")]
    long_text: Option<PathBuf>,
    /// Begin nothing new that would not be done after this many minutes, loading included.
    /// Default: 45, with --quick 15, with --mixed 60. The next call goes on with what is left.
    #[arg(long, value_parser = clap::value_parser!(u32).range(5..=600))]
    minutes: Option<u32>,
    /// Also measure and switch on what is faster but rounds differently: `copy_blocks`,
    /// `mul_add` (alone and with `gdp_waves`), `small_experts` (everywhere and only in short
    /// prompts), `half_gdp`, `half_streams` and `half_experts`. Answers may then have other words
    /// than without --tuned, where two words are nearly equally likely.
    /// With `copy_blocks`, changes in load can move block boundaries and change the answer.
    #[arg(long)]
    allow_rounding: bool,
    /// Weights that read prompts, as for `moe serve`. What is found holds for both; every switch
    /// can be measured with either.
    #[arg(long, value_enum, default_value = "packed")]
    prompt_weights: model::PromptWeights,
    /// Measure every winner a second time before it counts. Takes about two minutes for each. Of twenty switches without any
    /// effect one wins by chance; hardly any does so twice.
    #[arg(long, conflicts_with = "long")]
    repeat: bool,
    /// With `--users 8`: measure several switches at once, in 24 fixed rows, which finds smaller
    /// gains in the same time. The winners are then measured as one set, and only that is on; so
    /// there is no `--repeat` here. Default: 60 minutes; the next call goes on, and a stop costs one
    /// row at most.
    #[arg(long, conflicts_with_all = ["quick", "sampling", "long", "repeat", "allow_rounding"])]
    mixed: bool,
    /// Forget what earlier calls measured for this number of users.
    #[arg(long)]
    fresh: bool,
}

/// Why a run ended early.
enum End {
    /// Ctrl-C or a signal.
    Asked,
    /// The machine is no longer the one of the key. Nothing is wrong with what was measured.
    Changed(String),
    Broken(String),
}
impl From<String> for End {
    fn from(e: String) -> End {
        End::Broken(e)
    }
}

/// What is measured so far, for the next call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Progress {
    checks: BTreeMap<String, String>,
    users: BTreeMap<u32, Work>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Work {
    blocks: BTreeMap<String, Block>,
    /// Not to be tried again, and why.
    left_out: BTreeMap<String, String>,
    /// Being measured. Still there at the next start: it ended the program.
    trying: Option<Vec<String>>,
    /// The last set of winners, joined by `+`, that was good together, and its measurements.
    together: Option<(String, Block)>,
    /// Sets of winners that were not.
    not_together: Vec<String>,
    /// The switches for writing that did not win alone, joined by `+`, measured as one.
    #[serde(default)]
    small: Option<(String, Block)>,
    /// Of `--long`, by length.
    #[serde(default)]
    long: BTreeMap<u32, Block>,
    /// Winners that were measured a second time (`--repeat`).
    #[serde(default)]
    again: BTreeMap<String, Block>,
    /// What was being measured when somebody ended the program. That is tried once more.
    #[serde(default)]
    ended: BTreeSet<String>,
    /// Of `--mixed`.
    #[serde(default)]
    mixed: mixed::Mixed,
}

impl Progress {
    fn file(dir: &Path, key: &Key) -> PathBuf {
        Tuned::path(dir, key).with_extension("progress")
    }
    /// There while a signal ends the program: what is being measured then did not end it.
    fn asked(dir: &Path, key: &Key) -> PathBuf {
        Tuned::path(dir, key).with_extension("asked")
    }
    /// Whether a signal had come when the last call ended without a word. Asked once.
    fn was_asked(dir: &Path, key: &Key) -> bool {
        std::fs::remove_file(Progress::asked(dir, key)).is_ok()
    }
    /// What is there for this key; a damaged file counts as none, but it is kept and said.
    fn open(dir: &Path, key: &Key) -> Progress {
        let file = Progress::file(dir, key);
        let read = match std::fs::read_to_string(&file) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| e.to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Progress::default()),
            Err(e) => Err(e.to_string()),
        };
        let mut progress: Progress = read.unwrap_or_else(|why| {
            let aside = file.with_extension("damaged");
            let kept = match std::fs::rename(&file, &aside) {
                Ok(()) => format!("it is kept as {}", aside.display()),
                Err(e) => format!("it cannot be kept: {e}"),
            };
            say(&format!(
                "the file with the measurements so far cannot be read ({why}); {kept}. Everything \
                 is measured again, also what ended the program before"
            ));
            Progress::default()
        });
        let old = progress.forget_uncounted();
        if old > 0 {
            say(&format!(
                "{old} measurements of an earlier version do not say how many rows the passes \
                 had; they are taken again"
            ));
        }
        progress
    }
    /// Takes out what was measured before the rows of the passes were counted: without them
    /// nobody knows whether wide passes occurred or a gain came from other rows. How many.
    fn forget_uncounted(&mut self) -> usize {
        let mut old = 0;
        let mut keep = |stays: bool| {
            old += usize::from(!stays);
            stays
        };
        for work in self.users.values_mut() {
            // Reading prompts has no such rows, and `--long` does not count them.
            let prompts = |n: &str| rules::find(n).is_some_and(|s| s.part == Part::Prompts);
            work.blocks.retain(|n, b| keep(b.counted() || prompts(n)));
            work.again.retain(|n, b| b.counted() || prompts(n));
            for set in [&mut work.together, &mut work.small] {
                *set = set.take().filter(|(_, b)| keep(b.counted()));
            }
        }
        old
    }
    fn save(&self, dir: &Path, key: &Key) -> Result<(), String> {
        // Thousands of simulated runs keep nothing.
        #[cfg(test)]
        if dir.as_os_str().is_empty() {
            return Ok(());
        }
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        tuned::write(&Progress::file(dir, key), &text)
    }

    /// What the measurements of this number of users say.
    fn verdicts(&self, users: u32, rounding: bool) -> BTreeMap<String, Verdict> {
        let none = Work::default();
        let work = self.users.get(&users).unwrap_or(&none);
        let blocks: Vec<&Block> = work.all();
        let mut out = BTreeMap::new();
        let sampled = if users == 1 {
            let long = rules::SWITCHES.iter().filter(|s| s.part == Part::Long);
            sampling().into_iter().chain(long).collect()
        } else {
            Vec::new()
        };
        let list = candidates(users, false, rounding, &|s| rules::possible(s, users));
        for s in list.into_iter().chain(sampled) {
            let here = rules::here(s, users);
            let rule = work.rule(&out);
            let verdict = match (work.blocks.get(s.name), work.left_out.get(s.name)) {
                _ if !rules::occurs(s, users, rule) => Verdict::NotMeasured(match rule {
                    None => {
                        "it changes only passes that pass_rule makes, and that has not won".into()
                    }
                    Some(_) => "with pass_rule there were too few of the passes it changes".into(),
                }),
                (_, Some(why)) => Verdict::NotMeasured(why.clone()),
                (Some(b), _) if b.upon != rules::won(&here, &out) => {
                    Verdict::NotMeasured("not yet beside the switches that have won".into())
                }
                (Some(b), _) => match work.second(s.name) {
                    Some(again) => rules::judge_again(&here, b, again, &blocks, rounding),
                    None => rules::judge(&here, b, &blocks, rounding),
                },
                (None, None) if s.part == Part::Long => {
                    let long = long::verdict(work).map(|(v, _)| v);
                    long.unwrap_or_else(|| Verdict::NotMeasured("only with --long".into()))
                }
                (None, None) if s.part == Part::Sampling => {
                    Verdict::NotMeasured("only with --sampling".into())
                }
                (None, None) => Verdict::NotMeasured("not yet".into()),
            };
            out.insert(s.name.to_owned(), verdict);
        }
        out
    }
    /// The switches of a call as far as they occur by what is known now. A list without the rule
    /// stays as it is.
    fn possible_now(&self, call: Call, list: &[&'static Switch]) -> Vec<&'static Switch> {
        if !list.iter().any(|s| s.name == "pass_rule") {
            return list.to_vec();
        }
        let verdicts = self.verdicts(call.users, call.rounding);
        let rule = self.users.get(&call.users);
        let rule = rule.and_then(|w| w.rule(&verdicts));
        let occur = |s: &Switch| rules::occurs(s, call.users, rule);
        candidates(call.users, call.quick, call.rounding, &occur)
    }

    /// What is left of this list, in the order it is measured, each with the switches that are on
    /// beside it: first what never was measured, then what was on top of other switches than have
    /// won by now. But what others stand on comes before them.
    fn left(
        &self,
        call: Call,
        list: &[&'static Switch],
    ) -> Vec<(&'static Switch, Vec<&'static str>)> {
        let none = Work::default();
        let work = self.users.get(&call.users).unwrap_or(&none);
        let verdicts = self.verdicts(call.users, call.rounding);
        let (mut new, mut again) = (Vec::new(), Vec::new());
        for s in self.possible_now(call, list) {
            let here = rules::here(s, call.users);
            let upon = rules::won(&here, &verdicts);
            match work.blocks.get(s.name) {
                _ if work.left_out.contains_key(s.name) => {}
                None => new.push((s, upon)),
                Some(b) if b.upon != upon => again.push((s, upon)),
                Some(_) => {}
            }
        }
        let beneath = |s: &Switch| {
            let stands = |(n, _): &(&Switch, _)| rules::here(n, call.users).upon.contains(&s.name);
            new.iter().any(stands)
        };
        let (first, last): (Vec<_>, Vec<_>) = again.into_iter().partition(|(s, _)| beneath(s));
        first.into_iter().chain(new).chain(last).collect()
    }
}

/// What a call was asked for.
#[derive(Clone, Copy)]
struct Call {
    users: u32,
    quick: bool,
    rounding: bool,
}

impl Work {
    /// Every measurement of a single switch, for the spread.
    fn all(&self) -> Vec<&Block> {
        self.blocks.values().chain(self.again.values()).collect()
    }

    /// The second measurement of a switch, if it has the same beneath it as the first.
    fn second(&self, name: &str) -> Option<&Block> {
        let first = self.blocks.get(name)?;
        self.again.get(name).filter(|b| b.upon == first.upon)
    }

    /// The measurement of `pass_rule`, if that has won.
    fn rule(&self, verdicts: &BTreeMap<String, Verdict>) -> Option<&Block> {
        let won = matches!(verdicts.get("pass_rule"), Some(Verdict::Faster(_)));
        self.blocks.get("pass_rule").filter(|_| won)
    }

    /// Locks what was being tried when the program ended without a word. After a signal
    /// (`asked`) it was somebody who ended it, or whoever stops services and does not wait: then
    /// it is tried again, but only once, because it may also hang.
    fn after_a_crash(&mut self, asked: bool) -> Option<String> {
        if let Some(row) = self.mixed.after_a_crash(asked, &mut self.ended) {
            return Some(row);
        }
        let names = self.trying.take()?;
        let list = names.join("+");
        if asked && !names.is_empty() && self.ended.insert(list.clone()) {
            return Some(format!(
                "{list} was being measured when the last call was ended; it is measured again"
            ));
        }
        match &*names {
            [] => {}
            [one] => {
                self.left_out.insert(
                    one.clone(),
                    "the program ended while it was measured; --fresh tries it again".into(),
                );
            }
            _ => self.not_together.push(list.clone()),
        }
        (!names.is_empty()).then(|| format!("{list} ended the last call and is left out"))
    }
}

/// What `--allow-rounding` permits, said before anything is measured.
fn say_what_can_change(users: u32) {
    say(
        "--allow-rounding: switches that round differently are measured too. With one of them on, \
         an answer can have another word than without it where two words are nearly equally \
         likely, and from there on it can be another answer. With copy_blocks, changes in load \
         can move block boundaries and change the answer. This command does not measure how \
         close the answers are to the original model. What each switch changes:",
    );
    for (name, what) in rules::ASKED_FOR {
        let together = rules::find(name).is_some_and(|s| s.part == Part::Together);
        if together == (users > 1) {
            say(&format!("  {name}: {what}"));
        }
    }
    if users == 1 {
        say("  small_experts: short groups of rows of a prompt go through other expert kernels");
    }
}

fn say(text: &str) {
    eprintln!("tune: {text}");
}

/// Length of the conversations: the longest prompt here and room to write.
const CONTEXT: u32 = 16384;
/// Longest prefix the proofs go through; nothing measured here is longer.
const PROVEN: usize = 9216;
/// Prompt lengths and how often each is read.
const PROMPTS: [(&str, usize, usize); 3] = [
    (rules::READ_SHORT, 533, 4),
    (rules::READ_MIDDLE, 1058, 3),
    (rules::READ_LONG, 8000, 2),
];
/// Tokens of the prompt a measure is about.
#[cfg(test)]
pub fn prompt_tokens(measure: &str) -> Option<usize> {
    let of = |(m, tokens, _): &(&str, usize, usize)| (*m == measure).then_some(*tokens);
    PROMPTS.iter().find_map(of)
}
const WRITE_TOKENS: u32 = 256;
/// Tokens of each user in the round before a measurement with `--pass-rule cost`.
const LEARN_TOKENS: u32 = 64;
/// Enough for the whole of a file that is given back.
const FILE_TOKENS: u32 = 1000;

/// The settings of a server for this command.
fn backend_args(users: u32, cache: Option<&Path>) -> Result<BackendArgs, String> {
    backend_args_with(users, cache, CONTEXT, &[])
}

fn backend_args_with(
    users: u32,
    cache: Option<&Path>,
    context: u32,
    more: &[&str],
) -> Result<BackendArgs, String> {
    use clap::Parser as _;
    #[derive(clap::Parser)]
    struct Line {
        #[command(flatten)]
        backend: BackendArgs,
    }
    let (context, users) = (context.to_string(), users.to_string());
    let mut line: Vec<&std::ffi::OsStr> = [
        "tune",
        "--device-profile",
        crate::profile::NAME,
        "--max-context",
        &context,
        "--users",
        &users,
    ]
    .map(AsRef::as_ref)
    .to_vec();
    line.extend(more.iter().map(|m| std::ffi::OsStr::new(*m)));
    if let Some(dir) = cache {
        line.extend(["--kernel-cache".as_ref(), dir.as_os_str()]);
    }
    Ok(Line::try_parse_from(line)
        .map_err(|e| e.to_string())?
        .backend)
}

/// The settings with these switches. `line`: before the profile was resolved.
fn with(line: &BackendArgs, loaded: &BackendArgs, names: &[&str]) -> Result<BackendArgs, String> {
    let mut profile = crate::profile::preset()?;
    rules::apply(&mut profile, names);
    let mut args = line.clone();
    args.tuned = Some(profile.to_string());
    args.resolve_profile()?;
    args.hold = loaded.hold;
    args.screen = loaded.screen.clone();
    args.head_screen = loaded.head_screen.clone();
    args.packed = loaded.packed.clone();
    args.cache_walk = loaded.cache_walk.clone();
    args.kernel_access = loaded.kernel_access.clone();
    Ok(args)
}

/// The loaded model and the switches that are on.
struct Machine {
    shared: Shared,
    line: BackendArgs,
    args: BackendArgs,
    now: Vec<&'static str>,
    /// Sets of kernels that ran alone twice.
    proven: BTreeSet<Vec<&'static str>>,
    /// The write passes are folded for the kernels that are on.
    folded: bool,
    config: moe_engine::EngineConfig,
    users: usize,
    context: usize,
}

/// Whether a switch changes kernels, so that a proof has to follow.
fn new_kernels(s: &Switch) -> bool {
    matches!(s.set, Set::Write(..) | Set::Writes(_) | Set::Top("join", _)) || for_prompts(s)
}

/// Whether a switch changes the kernels that read prompts, and no others.
fn for_prompts(s: &Switch) -> bool {
    matches!(s.set, Set::Prefill(_) | Set::PrefillRows(..))
}

impl Machine {
    /// Switches these on and all others off. `writing`: write passes will be measured.
    fn set(&mut self, names: &[&'static str], writing: bool) -> Result<(), String> {
        let differs = |s: &&Switch| names.contains(&s.name) != self.now.contains(&s.name);
        let changed: Vec<&Switch> = rules::SWITCHES.iter().filter(differs).collect();
        let prompts = changed.iter().any(|s| for_prompts(s));
        let passes = changed.iter().any(|s| new_kernels(s) && !for_prompts(s));
        let args = with(&self.line, &self.args, names)?;
        let options = model::vulkan_options(&args, args.max_context)?;
        let mut vk = self.shared.lock();
        let text = |e: moe_vk::Error| format!("{}: {e}", names.join("+"));
        let mut copies = false;
        if prompts || passes {
            copies = vk.switch_to(&options).map_err(text)?;
        }
        if let Some(p) = &args.profile {
            vk.set_draft_chain(p.chain);
            vk.set_join(p.join);
            vk.set_final_stretch(p.final_stretch());
        }
        let kernels = |n: &&&'static str| rules::find(n).is_some_and(new_kernels);
        let mut set: Vec<&'static str> = names.iter().filter(kernels).copied().collect();
        set.sort_unstable();
        let new = self.proven.insert(set);
        let proof = Reproof::new(&args)?;
        if prompts {
            proof.run(&mut vk, Changed::Prompts(copies), new, self.context)?;
            self.folded = false;
        }
        if passes || writing && !self.folded {
            proof.run(&mut vk, Changed::Writing, new, self.context)?;
            self.folded = true;
        }
        self.now = names.to_vec();
        Ok(())
    }

    fn engine(&self) -> Result<moe_engine::Engine, String> {
        let mut config = self.config.clone();
        // The memory for long chains is there in every measurement, their use only with it.
        if !self.now.contains(&"copy_blocks") {
            config.copy.blocks = 0;
        }
        share_passes(&mut config, &Sharing::of(&self.now), self.users)?;
        // Nothing is read that was read before.
        config.max_held = 1;
        config.min_reuse = usize::MAX;
        moe_engine::Engine::start(self.shared.clone(), config)
            .map_err(|e| format!("cannot start the engine: {e}"))
    }

    /// Ends an engine. A lost device ends everything.
    fn finish(&self, engine: moe_engine::Engine) -> Result<(), String> {
        engine.shutdown();
        drop(engine);
        self.shared.close_all()?;
        if self.shared.lock().gpu().is_lost() {
            return Err("the device was lost".into());
        }
        Ok(())
    }
}

/// An answer: its tokens, when each came, and what the engine says about it.
struct Answer {
    tokens: Vec<u32>,
    at: Vec<Instant>,
    /// With [`Draw::BestAndList`], for every token.
    lists: Vec<Vec<(u32, f32)>>,
    summary: Summary,
}

/// Words in a list of [`Draw::BestAndList`].
const LISTED: u32 = 20;
/// Distance of a word that is not among them.
const NOT_LISTED: f64 = 99.0;

/// Prompt and tokens of every answer of a reading, by its name.
type Texts = BTreeMap<String, (Vec<u32>, Vec<u32>)>;

/// How far the less likely of two words lies behind the most likely one.
fn distance(list: &[(u32, f32)], words: [u32; 2]) -> f64 {
    let all = list.iter().map(|(_, l)| f64::from(*l));
    let best = all.fold(f64::MIN, f64::max);
    let behind = |word: u32| {
        let of = list.iter().find(|(t, _)| *t == word);
        of.map_or(NOT_LISTED, |(_, l)| best - f64::from(*l))
    };
    behind(words[0]).max(behind(words[1]))
}

/// How an answer is written.
#[derive(Clone, Copy, PartialEq)]
enum Draw {
    /// As a server does by default.
    Usual,
    /// Always the most likely word. Where rounding changes one of these, two words were nearly
    /// equal; with chance in the draw that is harder to tell.
    Best,
    /// The same, with the log probabilities of the best [`LISTED`].
    BestAndList,
    /// With chance, from a nucleus of 0.95 or the best 20 tokens.
    TopP,
    TopK,
}

fn answer(
    engine: &moe_engine::Engine,
    prompt: Vec<u32>,
    most: u32,
    draw: Draw,
    stop: &AtomicBool,
) -> Result<Answer, End> {
    let usual = engine.recommended_sampling().cloned();
    let usual = usual.unwrap_or_else(SamplerParams::default);
    let narrow = |top_p, top_k| SamplerParams {
        temperature: 1.0,
        top_p,
        top_k,
        ..usual.clone()
    };
    let sampler = match draw {
        Draw::Usual => usual,
        Draw::TopP => narrow(0.95, 0),
        Draw::TopK => narrow(1.0, 20),
        Draw::Best | Draw::BestAndList => SamplerParams::greedy(),
    };
    let generation = engine
        .generate(Request {
            prompt,
            sampler,
            seed: Some(20261224),
            max_tokens: most,
            stop_sequences: Vec::new(),
            logprobs: (draw == Draw::BestAndList).then_some(LISTED),
            prediction: Vec::new(),
            copy_texts: Vec::new(),
            opening: None,
            cache_key: None,
            common: false,
            draft: None,
            pass_rule: None,
            background: false,
            urgent: false,
            pictures: Vec::new(),
            mask: None,
        })
        .map_err(|e| e.to_string())?;
    let (mut tokens, mut at, mut lists) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(event) = generation.recv() {
        if stop.load(Ordering::Relaxed) {
            generation.cancel();
        }
        match event {
            Event::Prompt { .. } => {}
            Event::Token { id, logprob } => {
                tokens.push(id);
                lists.extend(logprob.map(|l| l.top));
                at.push(Instant::now());
            }
            Event::End(summary) => {
                return match &summary.finish {
                    Finish::Error(e) => Err(End::Broken(e.clone())),
                    Finish::Cancelled => Err(End::Asked),
                    _ => Ok(Answer {
                        tokens,
                        at,
                        lists,
                        summary,
                    }),
                };
            }
        }
    }
    Err(End::Broken("the engine stopped".into()))
}

/// The prompts, the same in every run.
struct Prompts {
    /// Measure, name and tokens.
    read: Vec<(&'static str, String, Vec<u32>)>,
    write: Vec<(&'static str, String, Vec<u32>)>,
    /// The tasks of [`Part::Rounding`], each with its most tokens.
    round: Vec<(&'static str, Vec<u32>, u32)>,
    /// Several users at the same time: measure and the prompt of each.
    users: Vec<(&'static str, Vec<Vec<u32>>)>,
    /// With `--long`: the text that is read.
    long: Vec<u32>,
}

/// Asked in the chat format, so most of what is measured is reasoning.
const QUESTION: &str = "Write a Python class for a priority queue with a method that changes the \
                        priority of an entry, and explain why each step is correct.";
/// Prose of one language that the model goes on writing. Asked in the chat format it would still
/// be reasoning after [`WRITE_TOKENS`], and mostly in English.
const PROSE: [(&str, &[&str]); 2] = [
    (rules::PROSE_EN, crate::prepare::ENGLISH),
    (rules::PROSE_DE, crate::prepare::GERMAN),
];
/// Tokens of such a text that are read first.
const PROSE_READ: usize = 500;
const EDIT: &str = "Rename the main type in this file to `Line` and give back the whole file \
                    without any other change:\n\n";
/// The same for a longer file and for a German text, for [`Part::Rounding`].
const FILES: [(&str, &str, &str); 2] = [
    (
        rules::FILE_EN,
        EDIT,
        include_str!("../../../eval/corpus/code/01-ring-buffer.rs"),
    ),
    (
        rules::FILE_DE,
        "Ersetze in diesem Text überall „Datensicherung“ durch „Sicherungskopie“ und gib den \
         ganzen Text sonst unverändert zurück:\n\n",
        include_str!("../../../eval/corpus/technical/02-datensicherung.txt"),
    ),
];
const CODE: &str = include_str!("../../../eval/calibration/code-1-queue.rs");

impl Prompts {
    fn new(tokenizer: &moe_tokenizer::Tekken, users: usize) -> Result<Prompts, String> {
        let format = PromptFormat::new(tokenizer).map_err(|e| format!("prompt format: {e}"))?;
        let chat = |text: String| {
            let request = ChatRequest {
                messages: vec![Message::user(text)],
                ..ChatRequest::default()
            };
            let encoded = format.encode_chat(&request).map_err(|e| e.to_string())?;
            Ok::<_, String>(encoded.tokens)
        };
        // One long text; every prompt begins at another place of it.
        let text = crate::prepare::TEXTS.join("\n\n");
        let text = tokenizer.encode(&text).map_err(|e| e.to_string())?;
        if text.is_empty() {
            return Err("no tokens".into());
        }
        let mut at = 0;
        let mut piece = |n: usize| {
            let tokens = text.iter().cycle().skip(at).take(n).copied().collect();
            // Not a divisor of the length, so that a second time around begins elsewhere.
            at = (at + n + 101) % text.len();
            tokens
        };
        let mut read = Vec::new();
        for (measure, length, times) in PROMPTS {
            for i in 0..times {
                read.push((measure, format!("{measure}-{i}"), piece(length)));
            }
        }
        // The beginning of a text for each of `users`, every one from another place of it.
        let begun = |texts: &[&str], users: usize| -> Result<Vec<Vec<u32>>, String> {
            let text = tokenizer.encode(&texts.join("\n\n"));
            let text = text.map_err(|e| e.to_string())?;
            let from = |u: usize| u * text.len() / users.max(1);
            let prompt = |u| text.iter().cycle().skip(from(u)).take(PROSE_READ).copied();
            Ok((0..users).map(|u| prompt(u).collect()).collect())
        };
        let mut prose = Vec::new();
        for (measure, texts) in PROSE {
            prose.push((measure, begun(texts, 1)?.remove(0)));
        }
        let mut write = Vec::new();
        let asked = [chat(QUESTION.to_owned())?];
        for (i, p) in prose.iter().map(|p| &p.1).chain(&asked).enumerate() {
            write.push((rules::WRITE, format!("write-{i}"), p.clone()));
        }
        write.push((rules::EDIT, "edit".into(), chat(format!("{EDIT}{CODE}"))?));
        let mut round = Vec::new();
        for (measure, ask, file) in FILES {
            round.push((measure, chat(format!("{ask}{file}"))?, FILE_TOKENS));
        }
        for (measure, prompt) in prose {
            round.push((measure, prompt, WRITE_TOKENS));
        }
        // All users write one language, then all the other. Every prompt begins elsewhere.
        let mut together = Vec::new();
        for (measure, texts) in [
            (rules::TOGETHER_EN, crate::prepare::ENGLISH),
            (rules::TOGETHER_DE, crate::prepare::GERMAN),
        ] {
            together.push((measure, begun(texts, users)?));
        }
        let users = together;
        Ok(Prompts {
            read,
            write,
            round,
            users,
            long: Vec::new(),
        })
    }
}

/// Which work a reading goes through.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Task {
    Prompts,
    Writing,
    Rounding,
    Sampling,
    /// Prompts and writing, and the tasks for other rounding and for `--sampling` where one of
    /// the switches needs them.
    Both {
        rounding: bool,
        sampling: bool,
    },
    Together,
    /// The same, but only once in each language.
    TogetherOnce,
    /// As [`Task::Together`] with `--pass-rule cost`: that rule learns the times of the passes first, in a round
    /// that is not measured.
    ByCost,
}

impl Machine {
    /// The measurements of a task, and what was written.
    fn reading(
        &self,
        task: Task,
        p: &Prompts,
        how: (Draw, &AtomicBool),
    ) -> Result<(Reading, Texts), End> {
        let engine = self.engine()?;
        let (mut out, mut texts) = (Reading::default(), Texts::new());
        let mut learnt = Vec::new();
        let measured: Result<(), End> = (|| {
            if task == Task::ByCost {
                self.learn(&engine, p, how)?;
                learnt = engine.stats().passes_by_rows;
            }
            let both = matches!(task, Task::Both { .. });
            if both || task == Task::Prompts {
                self.read(&engine, p, how, &mut out, &mut texts)?;
            }
            if both || task == Task::Writing {
                self.write(&engine, p, how, &mut out, &mut texts)?;
            }
            if matches!(task, Task::Rounding | Task::Both { rounding: true, .. }) {
                self.round(&engine, p, how, &mut out, &mut texts)?;
            }
            if matches!(task, Task::Sampling | Task::Both { sampling: true, .. }) {
                self.sampled(&engine, p, how.1, &mut out)?;
            }
            if matches!(task, Task::Together | Task::TogetherOnce | Task::ByCost) {
                let times = if task == Task::TogetherOnce { 1 } else { 2 };
                self.together(&engine, (p, times), how, &mut out, &mut texts)?;
            }
            Ok(())
        })();
        let stats = engine.stats();
        let ended = self.finish(engine);
        measured?;
        ended?;
        // Several users write at the same time, so their times do not add up.
        let whole = out.whole.take().filter(|_| self.users == 1);
        if task != Task::Prompts {
            let ms = |v: f64| (v * 1e4).round() / 1e4;
            out.whole = whole.map(|w| rules::Whole {
                wall: ms(w.wall),
                drafts: ms(stats.mtp_seconds * 1e3),
            });
            out.rows = passes(&stats.passes_by_rows, &learnt);
            for (measure, rows) in rules::PASS {
                if let Some((_, ms)) = out.rows.get(&rows).filter(|r| r.0 >= rules::ENOUGH) {
                    let ms = *ms;
                    out.put(measure, ms);
                }
            }
        }
        Ok((out, texts))
    }

    /// Where the answers `with` a switch part from those `without`, asked of the settings that
    /// are on now: how likely each of the two words was there.
    fn likeness(&self, without: &Texts, with: &Texts, stop: &AtomicBool) -> Result<Likeness, End> {
        let engine = self.engine()?;
        let asked = without
            .iter()
            .try_fold(Likeness::default(), |mut out, (name, text)| {
                let (prompt, a) = text;
                let Some((_, b)) = with.get(name) else {
                    return Err(End::Broken(format!("{name}: no answer")));
                };
                out.answers += 1;
                let same = a.iter().zip(b).take_while(|(a, b)| a == b).count();
                out.compared += same;
                if same == a.len() && same == b.len() {
                    return Ok(out);
                }
                out.compared += 1;
                // The end of an answer is a word as well, so both have one here.
                let gap = match (a.get(same), b.get(same)) {
                    (Some(x), Some(y)) => {
                        let text = prompt.iter().chain(&a[..same]).copied().collect();
                        let next = answer(&engine, text, 1, Draw::BestAndList, stop)?;
                        distance(next.lists.first().map_or(&[][..], |l| l), [*x, *y])
                    }
                    _ => NOT_LISTED,
                };
                out.gaps.push((gap * 1e4).round() / 1e4);
                Ok(out)
            });
        let ended = self.finish(engine);
        let out = asked?;
        ended?;
        Ok(out)
    }

    fn read(
        &self,
        engine: &moe_engine::Engine,
        p: &Prompts,
        (draw, stop): (Draw, &AtomicBool),
        out: &mut Reading,
        texts: &mut Texts,
    ) -> Result<(), End> {
        let mut times: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for (measure, name, prompt) in &p.read {
            let a = answer(engine, prompt.clone(), 8, draw, stop)?;
            if a.summary.cached_tokens > 0 {
                return Err(End::Broken("a prompt was not read as a whole".into()));
            }
            wrote(out, &a);
            let ms = a.summary.prompt_time.as_secs_f64() * 1e3;
            times.entry(measure).or_default().push(ms);
            out.answers.insert(name.clone(), digest(&a.tokens));
            texts.insert(name.clone(), (prompt.clone(), a.tokens));
        }
        for (measure, list) in times {
            let mean = list.iter().sum::<f64>() / list.len() as f64;
            out.put(measure, mean);
        }
        Ok(())
    }

    fn write(
        &self,
        engine: &moe_engine::Engine,
        p: &Prompts,
        (draw, stop): (Draw, &AtomicBool),
        out: &mut Reading,
        texts: &mut Texts,
    ) -> Result<(), End> {
        let mut sums: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
        for (measure, name, prompt) in &p.write {
            let a = answer(engine, prompt.clone(), WRITE_TOKENS, draw, stop)?;
            wrote(out, &a);
            let sum = sums.entry(measure).or_default();
            sum.0 += a.tokens.len() as f64;
            sum.1 += a.summary.generation_time.as_secs_f64();
            out.answers.insert(name.clone(), digest(&a.tokens));
            texts.insert(name.clone(), (prompt.clone(), a.tokens));
        }
        for (measure, (tokens, seconds)) in sums {
            if seconds > 0.0 {
                out.put(measure, tokens / seconds);
            }
        }
        Ok(())
    }

    /// The prose and the question with a nucleus, then with the best 20 tokens. Always with chance, so these
    /// answers have to repeat, but where they part from others says nothing ([`Texts`]).
    fn sampled(
        &self,
        engine: &moe_engine::Engine,
        p: &Prompts,
        stop: &AtomicBool,
        out: &mut Reading,
    ) -> Result<(), End> {
        for (measure, draw) in [(rules::TOP_P, Draw::TopP), (rules::TOP_K, Draw::TopK)] {
            let (mut tokens, mut seconds) = (0.0, 0.0);
            for (_, name, prompt) in p.write.iter().filter(|w| w.0 == rules::WRITE) {
                let a = answer(engine, prompt.clone(), WRITE_TOKENS, draw, stop)?;
                wrote(out, &a);
                tokens += a.tokens.len() as f64;
                seconds += a.summary.generation_time.as_secs_f64();
                let name = format!("{name}-{measure}");
                out.answers.insert(name, digest(&a.tokens));
            }
            if seconds > 0.0 {
                out.put(measure, tokens / seconds);
            }
        }
        Ok(())
    }

    /// Each task by itself, so that none can lose behind the gain of another.
    fn round(
        &self,
        engine: &moe_engine::Engine,
        p: &Prompts,
        (draw, stop): (Draw, &AtomicBool),
        out: &mut Reading,
        texts: &mut Texts,
    ) -> Result<(), End> {
        let mut files = Vec::new();
        for (measure, prompt, most) in &p.round {
            let a = answer(engine, prompt.clone(), *most, draw, stop)?;
            wrote(out, &a);
            let seconds = a.summary.generation_time.as_secs_f64();
            if seconds > 0.0 {
                let rate = a.tokens.len() as f64 / seconds;
                out.put(measure, rate);
                if [rules::FILE_EN, rules::FILE_DE].contains(measure) {
                    files.push(rate);
                }
            }
            out.answers.insert((*measure).into(), digest(&a.tokens));
            texts.insert((*measure).into(), (prompt.clone(), a.tokens));
        }
        if !files.is_empty() {
            let mean = files.iter().sum::<f64>() / files.len() as f64;
            out.put(rules::FILES, mean);
        }
        Ok(())
    }

    /// All users write a little, some in one language and some in the other. `--pass-rule cost`
    /// decides by the times of the passes so far, and an engine begins with those of a table:
    /// what it does until it knows better belongs to no switch.
    fn learn(
        &self,
        engine: &moe_engine::Engine,
        p: &Prompts,
        (draw, stop): (Draw, &AtomicBool),
    ) -> Result<(), End> {
        let users = 0..self.users;
        let texts = users.zip(p.users.iter().cycle());
        let prompts: Vec<_> = texts.filter_map(|(u, (_, of))| of.get(u)).collect();
        std::thread::scope(|scope| {
            let write = |prompt: &Vec<u32>| {
                let prompt = prompt.clone();
                scope.spawn(move || answer(engine, prompt, LEARN_TOKENS, draw, stop).map(drop))
            };
            let all: Vec<_> = prompts.into_iter().map(write).collect();
            let ended = |_| Err(End::Broken("a thread ended".into()));
            let all: Vec<_> = all
                .into_iter()
                .map(|t| t.join().unwrap_or_else(ended))
                .collect();
            all.into_iter().collect()
        })
    }

    /// All users ask at the same moment, so many `times` in each language.
    fn together(
        &self,
        engine: &moe_engine::Engine,
        (p, times): (&Prompts, usize),
        (draw, stop): (Draw, &AtomicBool),
        out: &mut Reading,
        texts: &mut Texts,
    ) -> Result<(), End> {
        let mut sums: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
        let mut last_first = Vec::new();
        let rounds = (0..times).flat_map(|t| p.users.iter().map(move |u| (t, u)));
        for (time, (measure, prompts)) in rounds {
            let asked = Instant::now();
            let answers: Vec<Result<Answer, End>> = std::thread::scope(|scope| {
                let all: Vec<_> = prompts
                    .iter()
                    .map(|prompt| {
                        scope.spawn(|| answer(engine, prompt.clone(), WRITE_TOKENS, draw, stop))
                    })
                    .collect();
                let ended = |_| Err(End::Broken("a thread ended".into()));
                all.into_iter()
                    .map(|t| t.join().unwrap_or_else(ended))
                    .collect()
            });
            let answers = answers.into_iter().collect::<Result<Vec<_>, End>>()?;
            // While everybody writes: from the last first token to the first end.
            let from = answers.iter().filter_map(|a| a.at.first()).max();
            let to = answers.iter().filter_map(|a| a.at.last()).min();
            if let (Some(from), Some(to)) = (from, to)
                && to > from
            {
                let within = |t: &&Instant| *t > from && *t <= to;
                let count = answers.iter().flat_map(|a| &a.at).filter(within).count();
                let sum = sums.entry(measure).or_default();
                sum.0 += count as f64;
                sum.1 += (*to - *from).as_secs_f64();
                last_first.push((*from - asked).as_secs_f64() * 1e3);
            }
            for (i, a) in answers.into_iter().enumerate() {
                let name = format!("{measure}-user-{i}-{time}");
                out.answers.insert(name.clone(), digest(&a.tokens));
                texts.insert(name, (prompts[i].clone(), a.tokens));
            }
        }
        for (measure, (tokens, seconds)) in sums {
            out.put(measure, tokens / seconds);
        }
        if !last_first.is_empty() {
            let mean = last_first.iter().sum::<f64>() / last_first.len() as f64;
            out.put(rules::LAST_FIRST, mean);
        }
        Ok(())
    }
}

/// Adds the time an answer took to write.
fn wrote(out: &mut Reading, a: &Answer) {
    out.whole.get_or_insert_default().wall += a.summary.generation_time.as_secs_f64() * 1e3;
}

/// Power and clock every second, only written down.
struct Watch {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<(Vec<f64>, Vec<f64>)>>,
}

impl Watch {
    fn start(sys: &Path) -> Watch {
        let stop = Arc::new(AtomicBool::new(false));
        let (ended, dir) = (stop.clone(), tuned::sensors(sys));
        let thread = std::thread::Builder::new().spawn(move || {
            let (mut watts, mut clocks) = (Vec::new(), Vec::new());
            let Some(dir) = dir else {
                return (watts, clocks);
            };
            while !ended.load(Ordering::Relaxed) {
                let power = tuned::number(&dir.join("power1_average"))
                    .or_else(|| tuned::number(&dir.join("power1_input")));
                watts.extend(power.map(|p| p / 1e6));
                clocks.extend(tuned::number(&dir.join("freq1_input")).map(|f| f / 1e6));
                std::thread::sleep(Duration::from_secs(1));
            }
            (watts, clocks)
        });
        Watch {
            stop,
            thread: thread.ok(),
        }
    }

    fn medians(mut self) -> (Option<f64>, Option<f64>) {
        self.stop.store(true, Ordering::Relaxed);
        let middle = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied()
        };
        let lists = self.thread.take().and_then(|t| t.join().ok());
        lists.map_or((None, None), |(w, c)| (middle(w), middle(c)))
    }
}

/// Sets the flag at the first signal; the second one ends the program. `asked`: a file that says
/// so to the next call, should this one not come to its end ([`Progress::asked`]).
fn listen(stop: Arc<AtomicBool>, asked: PathBuf) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    let wait = move || {
        runtime.block_on(async {
            crate::serve::signal().await;
            stop.store(true, Ordering::Relaxed);
            // Without it the next call only leaves out more than it has to.
            let _ = std::fs::write(&asked, "");
            say("stopping after the work on the device; what is measured stays");
            crate::serve::signal().await;
            std::process::exit(130);
        });
    };
    std::thread::Builder::new()
        .spawn(wait)
        .map(drop)
        .map_err(|e| e.to_string())
}

/// The kernels no Vulkan driver of the CI can run, against known numbers, before the weights are
/// loaded.
fn check_device(cache: Option<PathBuf>) -> Result<BTreeMap<String, String>, String> {
    let mut kernels = moe_vk::Kernels::new(cache);
    kernels
        .compiler
        .pin_replay(crate::profile::KEYS)
        .map_err(crate::profile::open_error)?;
    let mut gpu = moe_vk::Gpu::new(selfcheck::device()).map_err(|e| e.to_string())?;
    let mut out = BTreeMap::new();
    for (name, result) in [
        (
            tuned::MATRIX,
            selfcheck::matrix_instruction(&mut gpu, &mut kernels, 32),
        ),
        (
            tuned::FP8_WAVES,
            selfcheck::waves_of_fp8(&mut gpu, &mut kernels),
        ),
    ] {
        // A check that could not run is no pass.
        let text = match result {
            Ok(None) => tuned::PASSED.to_owned(),
            Ok(Some(wrong)) => format!("wrong: {wrong}"),
            Err(e) => format!("did not run: {e}"),
        };
        say(&format!("check {name}: {text}"));
        out.insert(name.to_owned(), text);
        if gpu.is_lost() {
            return Err("the device was lost in a check".into());
        }
    }
    Ok(out)
}

/// The switches of a call, in order, as long as `--pass-rule cost` has not won.
fn chosen(users: u32, quick: bool, rounding: bool) -> Vec<&'static Switch> {
    candidates(users, quick, rounding, &|s| rules::occurs(s, users, None))
}

/// The switches of a call that `occur`, in order.
fn candidates(
    users: u32,
    quick: bool,
    rounding: bool,
    occur: &dyn Fn(&Switch) -> bool,
) -> Vec<&'static Switch> {
    let here = |s: &&Switch| {
        !matches!(s.part, Part::Sampling | Part::Long)
            && (s.part == Part::Together) == (users > 1)
            && (s.quick || !quick)
            && rules::asked_for(s.name, rounding)
            && occur(s)
    };
    let mut list: Vec<&Switch> = rules::SWITCHES.iter().filter(here).collect();
    // What promises most comes first, because the time may be up after it. Then prompts and
    // writing apart: the time limit costs the least promising of each, and neighbours share the
    // measurement without. For the same reason those that need the rule are neighbours.
    let first = most_promising(users);
    let place = |s: &Switch| first.iter().position(|n| *n == s.name);
    list.sort_by_key(|s| {
        let last = rules::needs_rule(s.name, users);
        (!s.quick, place(s).unwrap_or(first.len()), last, s.part)
    });
    // But what a switch stands on comes before it: verdicts are made in this order, and one made
    // too early takes a measurement on top of a later winner for an old one.
    let mut out = Vec::new();
    while !list.is_empty() {
        let waits = |s: &Switch| {
            let upon = rules::here(s, users).upon;
            list.iter().any(|o| upon.contains(&o.name))
        };
        let next = list.iter().position(|s| !waits(s)).unwrap_or(0);
        out.push(list.remove(next));
    }
    out
}

/// The switches with the largest computed gain for this number of users, in their order; none is
/// measured. The others follow in the order of [`rules::SWITCHES`].
fn most_promising(users: u32) -> &'static [&'static str] {
    match users {
        // Files a third faster; the rest promises a few percent.
        1 => &["copy_blocks"],
        // Between 10 and 4 percent.
        2 => &[
            "draft_group_together",
            "pass_rule",
            "join_prompts",
            "draft_group_kept",
        ],
        // 19 percent; 25 and 6 with eight users.
        4 => &["join_prompts"],
        _ => &["join_prompts", "eight_rows_quad8"],
    }
}

/// Nothing new begins without this many times the longest switch left: the winners together take
/// about twice as long as one.
const TIME_LEFT: u32 = 3;
/// What [`Run::longest`] is before anything was measured.
const LONGEST: Duration = Duration::from_secs(60);

/// About how many seconds one reading of a task takes, from the speed of 0.2.0.
fn seconds_of(task: Task, users: u32) -> f64 {
    let read = |tokens: usize| 0.275 + 0.000_58 * tokens as f64;
    let write = |tokens: u32| f64::from(tokens) / 72.0;
    let question = read(60) + write(WRITE_TOKENS);
    let prose = read(PROSE_READ) + write(WRITE_TOKENS);
    match task {
        Task::Prompts => {
            let each = PROMPTS.iter();
            each.map(|(_, tokens, times)| *times as f64 * (read(*tokens) + write(8)))
                .sum()
        }
        Task::Writing => 4.0 * (read(400) + write(WRITE_TOKENS)),
        Task::Rounding => 2.0 * (read(900) + 0.8 * f64::from(FILE_TOKENS) / 130.0 + prose),
        Task::Sampling => 2.0 * (2.0 * prose + question),
        Task::Both { .. } => seconds_of(Task::Prompts, users) + seconds_of(Task::Writing, users),
        Task::Together | Task::TogetherOnce | Task::ByCost => {
            // From one word of a user to the next one of the same user.
            let word = match users {
                2 => 0.020,
                4 => 0.026,
                _ => 0.053,
            };
            let round =
                |tokens: u32| f64::from(users) * read(PROSE_READ) + f64::from(tokens) * word;
            let learn = match task {
                Task::ByCost => round(LEARN_TOKENS),
                _ => 0.0,
            };
            let rounds = if task == Task::TogetherOnce { 2.0 } else { 4.0 };
            learn + rounds * round(WRITE_TOKENS)
        }
    }
}

/// How many of these a call of so many minutes has time for, by the rule of [`Run::switches`].
/// Computed: nobody has seen `moe tune` run on a device.
fn fit(users: u32, list: &[&Switch], minutes: u32) -> usize {
    const LOADING: f64 = 150.0;
    // New kernels take three rounds of proof, and going back takes one.
    const PROOF: f64 = 4.0 * 12.0;
    let limit = f64::from(minutes) * 60.0;
    let (mut now, mut longest) = (LOADING, LONGEST.as_secs_f64());
    let mut base = None;
    // With the rule on, if it has won already.
    let won = list.iter().any(|s| rules::needs_rule(s.name, users));
    for (i, s) in list.iter().enumerate() {
        if now + longest * f64::from(TIME_LEFT) > limit {
            return i;
        }
        let by_rule = won && rules::here(s, users).upon.contains(&"pass_rule");
        let task = task_upon(s, if by_rule { &["pass_rule"] } else { &[] }, users);
        let shared = base == Some((task, by_rule)) && !s.rounds;
        let mut takes = seconds_of(task, users) * if shared { 3.0 } else { 4.0 };
        if new_kernels(s) {
            takes += PROOF;
        }
        if s.rounds {
            // The question where two answers part.
            takes += 3.0 * f64::from(users);
        }
        now += takes;
        longest = longest.max(takes);
        base = (!s.rounds).then_some((task, by_rule));
    }
    list.len()
}

fn names_of(list: &[&Switch]) -> String {
    let names: Vec<&str> = list.iter().map(|s| s.name).collect();
    names.join(", ")
}

/// Said before the model is loaded: what there is time for, and what has to wait.
fn outlook(users: u32, list: &[&Switch], minutes: u32, quick: bool) -> String {
    if list.is_empty() {
        return "every switch of this call is measured already".into();
    }
    let more = |s: &&Switch| rules::needs_rule(s.name, users) && (s.quick || !quick);
    let more: Vec<&Switch> = rules::SWITCHES.iter().filter(more).collect();
    let open = list.iter().any(|s| s.name == "pass_rule") && !more.is_empty();
    let more = if open {
        format!(
            ". If pass_rule wins, this follows, now or in the next call: {}",
            names_of(&more)
        )
    } else {
        String::new()
    };
    outlook_of(users, list, minutes, quick) + &more
}

fn outlook_of(users: u32, list: &[&Switch], minutes: u32, quick: bool) -> String {
    let (now, waiting) = list.split_at(fit(users, list, minutes));
    if waiting.is_empty() {
        let all = names_of(now);
        return format!("computed, not measured: {minutes} minutes are enough for {all}");
    }
    let has = match now {
        [] => "there is no time for any switch".to_owned(),
        [one] => format!("there is time for one switch only, {}", one.name),
        _ => format!("there is time for {}: {}", now.len(), names_of(now)),
    };
    let more = if quick {
        "Start without --quick to measure everything"
    } else {
        "The next call goes on with them; --minutes gives this one more time"
    };
    format!(
        "computed, not measured: in {minutes} minutes {has}. Waiting: {}. {more}",
        names_of(waiting)
    )
}

/// Said at the end: what no call has measured yet. `here`: of the switches of this call, `all`: of
/// those of a call without `--quick`.
fn still_open(here: &[&'static Switch], all: &[&'static Switch]) -> Option<String> {
    let in_call = |s: &&&'static Switch| here.iter().any(|l| l.name == s.name);
    let rest: Vec<&Switch> = all.iter().filter(|s| !in_call(s)).copied().collect();
    let mut out = Vec::new();
    if !here.is_empty() {
        out.push(format!(
            "not measured yet: {}; the same command goes on with them",
            names_of(here)
        ));
    }
    if !rest.is_empty() {
        out.push(format!("only without --quick: {}", names_of(&rest)));
    }
    (!out.is_empty()).then(|| out.join(". "))
}

/// The passes of an engine by their rows, without those `before`, and their mean milliseconds.
fn passes(
    all: &[moe_engine::PassBucket],
    before: &[moe_engine::PassBucket],
) -> BTreeMap<u64, (u64, f64)> {
    let mean = |b: &moe_engine::PassBucket| {
        let old = before.iter().find(|o| o.rows == b.rows);
        let (n, s) = old.map_or((0, 0.0), |o| (o.passes, o.seconds));
        let passes = b.passes.saturating_sub(n);
        let ms = (b.seconds - s) * 1e3 / passes.max(1) as f64;
        (passes > 0).then(|| (b.rows.into(), (passes, (ms * 1e4).round() / 1e4)))
    };
    all.iter().filter_map(mean).collect()
}

/// The switches of `--sampling`.
fn sampling() -> Vec<&'static Switch> {
    let here = |s: &&Switch| s.part == Part::Sampling;
    rules::SWITCHES.iter().filter(here).collect()
}

fn task(s: &Switch) -> Task {
    match s.part {
        Part::Prompts => Task::Prompts,
        // `--long` has a way of its own ([`long`]).
        Part::Writing | Part::Long => Task::Writing,
        Part::Rounding => Task::Rounding,
        Part::Sampling => Task::Sampling,
        Part::Together => Task::Together,
    }
}

/// What a switch is measured with on top of others.
fn task_upon(s: &Switch, upon: &[&'static str], users: u32) -> Task {
    match task(s) {
        Task::Together => task_of_all(users, &[upon, &[s.name]].concat()),
        other => other,
    }
}

/// What all winners together are measured with.
fn task_of_all(users: u32, names: &[&str]) -> Task {
    if users > 1 {
        // With eight users the rule hardly has a choice: passes are full without drafts.
        if users < 8 && names.contains(&"pass_rule") {
            return Task::ByCost;
        }
        Task::Together
    } else {
        Task::Both {
            rounding: round_differently(names),
            sampling: sampling().iter().any(|s| names.contains(&s.name)),
        }
    }
}

/// Whether one of these switches rounds differently.
fn round_differently(names: &[&str]) -> bool {
    let mut list = names.iter().filter_map(|n| rules::find(n));
    list.any(|s| s.rounds)
}

/// What takes the four readings of a [`Block`]: the machine, or numbers in a test.
trait Measure {
    fn block(
        &mut self,
        run: &Run,
        names: &[&'static str],
        upon: &[&'static str],
        task: Task,
        base: Option<Reading>,
    ) -> Result<Block, End>;

    /// One reading with these switches on, a row of `--mixed`.
    fn row(&mut self, run: &Run, names: &[&'static str]) -> Result<Reading, End>;
}

impl Measure for Machine {
    /// Without, with, with, without. `base`: the measurement without that was just taken.
    fn block(
        &mut self,
        run: &Run,
        names: &[&'static str],
        upon: &[&'static str],
        task: Task,
        base: Option<Reading>,
    ) -> Result<Block, End> {
        let writing = task != Task::Prompts;
        let rounding = round_differently(names);
        let draw = if rounding { Draw::Best } else { Draw::Usual };
        let reading = |m: &Machine| match run.stop.load(Ordering::Relaxed) {
            true => Err(End::Asked),
            false => m.reading(task, &run.prompts, (draw, run.stop)),
        };
        // The measurement before was drawn with chance; these are not.
        let before = match base.filter(|_| !rounding) {
            Some(r) => r,
            None => {
                self.set(upon, writing)?;
                reading(self)?.0
            }
        };
        self.set(&[upon, names].concat(), writing)?;
        let (first, with) = reading(self)?;
        let (second, _) = reading(self)?;
        self.set(upon, writing)?;
        let (after, without) = reading(self)?;
        let likeness = match rounding {
            true => Some(self.likeness(&without, &with, run.stop)?),
            false => None,
        };
        Ok(Block {
            before,
            first,
            second,
            after,
            likeness,
            upon: upon.iter().map(|n| (*n).to_owned()).collect(),
        })
    }

    fn row(&mut self, run: &Run, names: &[&'static str]) -> Result<Reading, End> {
        self.set(names, true)?;
        match run.stop.load(Ordering::Relaxed) {
            true => Err(End::Asked),
            false => {
                let how = (Draw::Usual, run.stop);
                Ok(self.reading(Task::TogetherOnce, &run.prompts, how)?.0)
            }
        }
    }
}

/// Everything one call needs beside the machine.
struct Run<'a> {
    prompts: Prompts,
    stop: &'a AtomicBool,
    deadline: Instant,
    dir: PathBuf,
    key: Key,
    progress: Progress,
    users: u32,
    allow_rounding: bool,
    quick: bool,
    repeat: bool,
    /// The longest time one switch took.
    longest: Duration,
    /// The clock.
    now: &'a dyn Fn() -> Instant,
    /// The power setting now.
    power: &'a dyn Fn() -> String,
}

/// Whether the results still belong to the key: a file says for which power setting it holds.
fn same_power(key: &Key, now: &str) -> Result<(), End> {
    if key.power == now {
        return Ok(());
    }
    Err(End::Changed(format!(
        "the power setting changed from `{}` to `{now}` while something was measured",
        key.power
    )))
}

impl Run<'_> {
    fn work(&mut self) -> &mut Work {
        self.progress.users.entry(self.users).or_default()
    }

    /// [`Measure::block`], with a note on disk that says what is being tried.
    fn tried(
        &mut self,
        m: &mut impl Measure,
        names: &[&'static str],
        upon: &[&'static str],
        task: Task,
        base: Option<Reading>,
    ) -> Result<Block, End> {
        self.work().trying = Some(names.iter().map(|n| (*n).to_owned()).collect());
        self.progress.save(&self.dir, &self.key)?;
        let block = m.block(self, names, upon, task, base);
        let block = block.and_then(|b| same_power(&self.key, &(self.power)()).map(|()| b));
        // Kept only if the device or a rule ended it: the next call must not walk into it again.
        if !matches!(block, Err(End::Broken(_))) {
            self.work().trying = None;
            self.progress.save(&self.dir, &self.key)?;
        }
        block
    }

    fn verdicts(&self) -> BTreeMap<String, Verdict> {
        self.verdicts_of(self.users)
    }

    fn verdicts_of(&self, users: u32) -> BTreeMap<String, Verdict> {
        self.progress.verdicts(users, self.allow_rounding)
    }

    /// Said at the end.
    fn open(&self, list: &[&'static Switch]) -> Option<String> {
        let left = |call: Call, list: &[&'static Switch]| -> Vec<&'static Switch> {
            let left = self.progress.left(call, list);
            left.into_iter().map(|(s, _)| s).collect()
        };
        let call = self.call();
        let sampled = list.iter().any(|s| s.part == Part::Sampling);
        let all = match sampled {
            true => Vec::new(),
            false => chosen(self.users, false, self.allow_rounding),
        };
        let whole = Call {
            quick: false,
            ..call
        };
        still_open(&left(call, list), &left(whole, &all))
    }

    fn call(&self) -> Call {
        Call {
            users: self.users,
            quick: self.quick,
            rounding: self.allow_rounding,
        }
    }

    /// Every switch that is left, as far as the time goes. Whether `pass_rule` wins decides what
    /// comes after it. Nothing is measured twice in one call.
    fn switches(&mut self, m: &mut impl Measure, list: &[&'static Switch]) -> Result<(), End> {
        let mut base: Option<(Task, Vec<&'static str>, Reading)> = None;
        let mut done = BTreeSet::new();
        loop {
            let left = self.progress.left(self.call(), list);
            let next = left.into_iter().find(|(s, _)| !done.contains(s.name));
            let Some((s, upon)) = next else {
                break;
            };
            done.insert(s.name);
            if !self.has_time() {
                say("the time is used up; the next call goes on with what is left");
                break;
            }
            let (from, task) = ((self.now)(), task_upon(s, &upon, self.users));
            let same = |(t, u, _): &(_, Vec<_>, _)| *t == task && *u == upon;
            let before = base.take().filter(same).map(|(_, _, r)| r);
            let beside = if upon.is_empty() { "" } else { " on top of " };
            say(&format!("measuring {}{beside}{}", s.name, upon.join("+")));
            let block = self.tried(m, &[s.name], &upon, task, before)?;
            self.longest = self.longest.max((self.now)() - from);
            base = (!s.rounds).then(|| (task, upon, block.after.clone()));
            if let Some(l) = &block.likeness {
                say(&format!("{}: {}", s.name, l.text()));
            }
            let rows = block.rows_text();
            self.work().blocks.insert(s.name.into(), block);
            self.progress.save(&self.dir, &self.key)?;
            let verdict = &self.verdicts()[s.name];
            let seconds = ((self.now)() - from).as_secs();
            say(&format!("{}: {} ({seconds} s)", s.name, verdict.text()));
            if let Some(rows) = rows.filter(|_| !matches!(verdict, Verdict::OtherRows(_))) {
                say(&format!("{}: rows of the passes: {rows}", s.name));
            }
        }
        Ok(())
    }

    /// Whether there is time for one more switch and the winners together.
    fn has_time(&self) -> bool {
        (self.now)() + self.longest * TIME_LEFT <= self.deadline
    }

    /// The winners that were measured only once.
    fn once(&self) -> Vec<&'static str> {
        let mut verdicts = self.verdicts();
        verdicts.retain(|n, _| rules::find(n).is_some_and(|s| s.part != Part::Long));
        let work = self.progress.users.get(&self.users);
        let again = |n: &&str| work.is_some_and(|w| w.second(n).is_none());
        rules::together(&verdicts)
            .into_iter()
            .filter(again)
            .collect()
    }

    /// With `--repeat`: every winner a second time. Without a gain it is none.
    fn repeat(&mut self, m: &mut impl Measure) -> Result<(), End> {
        while let Some(name) = self.once().first().copied().filter(|_| self.repeat) {
            if !self.has_time() {
                say(&format!(
                    "no time left to measure again: {}; the next call with --repeat goes on",
                    self.once().join(", ")
                ));
                break;
            }
            let Some(s) = rules::find(name) else { break };
            let first = self.work().blocks.get(name);
            let beneath = first.map(|b| b.upon.clone()).unwrap_or_default();
            let beneath = beneath.iter().filter_map(|n| rules::find(n));
            let upon: Vec<&'static str> = beneath.map(|s| s.name).collect();
            let task = task_upon(s, &upon, self.users);
            say(&format!("measuring {name} again"));
            let from = (self.now)();
            let block = self.tried(m, &[name], &upon, task, None)?;
            self.longest = self.longest.max((self.now)() - from);
            self.work().again.insert(name.into(), block);
            self.progress.save(&self.dir, &self.key)?;
            say(&format!("{name}: {}", self.verdicts()[name].text()));
        }
        Ok(())
    }

    /// With several users: the switches for prompts that won with one user. They are part of the
    /// set that is measured, because the server would have them on as well.
    fn prompts_won_alone(&self) -> Vec<&'static str> {
        if self.users == 1 {
            return Vec::new();
        }
        let file = Tuned::find(&self.dir, &self.key).ok();
        let one = file.and_then(|t| t.users.get(&1).map(|f| f.switches.clone()));
        let left_out = |n: &str| {
            let work = self.progress.users.get(&self.users);
            work.is_some_and(|w| w.left_out.contains_key(n))
        };
        one.iter()
            .flatten()
            .filter_map(|n| rules::find(n))
            .filter(|s| s.part == Part::Prompts && !left_out(s.name))
            .map(|s| s.name)
            .collect()
    }

    /// The switches for writing that are too small to win alone, if they win as one. They get a
    /// single measurement, once every switch for writing has its own: with another try for every
    /// set of them, chance would win more often.
    fn small_ones(&mut self, m: &mut impl Measure) -> Result<Vec<&'static str>, End> {
        let work = self.progress.users.get(&self.users);
        let done = |s: &&Switch| {
            work.is_some_and(|w| w.blocks.contains_key(s.name) || w.left_out.contains_key(s.name))
        };
        let writing = chosen(self.users, false, self.allow_rounding);
        let mut writing = writing.iter().filter(|s| s.part == Part::Writing);
        if self.quick || self.users > 1 || !writing.all(done) {
            return Ok(Vec::new());
        }
        let verdicts = self.verdicts();
        let names = rules::small(&self.work().blocks, &verdicts);
        self.measure_small(m, names)
    }

    fn measure_small(
        &mut self,
        m: &mut impl Measure,
        names: Vec<&'static str>,
    ) -> Result<Vec<&'static str>, End> {
        let list = names.join("+");
        let work = self.work();
        if names.is_empty() || work.not_together.contains(&list) {
            return Ok(Vec::new());
        }
        if work.small.is_none() {
            // The winners together come after it.
            if (self.now)() + self.longest * 4 > self.deadline {
                say("no time left to measure the small gains together; the next call goes on");
                return Ok(Vec::new());
            }
            say(&format!("too small alone, now together: {list}"));
            let from = (self.now)();
            // Its own measurement without: the last one had a part in choosing them.
            let block = self.tried(m, &names, &[], Task::Writing, None)?;
            self.longest = self.longest.max((self.now)() - from);
            self.work().small = Some((list.clone(), block));
            self.progress.save(&self.dir, &self.key)?;
            if let Some((_, verdict)) = self.small_verdict() {
                say(&format!("{list}: {}", verdict.text()));
            }
        }
        Ok(match self.small_verdict() {
            Some((of, Verdict::Faster(_))) if of == list => names,
            _ => Vec::new(),
        })
    }

    /// The set that was measured as one, and what came out.
    fn small_verdict(&self) -> Option<(String, Verdict)> {
        let work = self.progress.users.get(&self.users)?;
        let (list, block) = work.small.as_ref()?;
        let blocks: Vec<&Block> = work.all().into_iter().chain([block]).collect();
        let verdict = rules::judge(&rules::SMALL, block, &blocks, false);
        Some((list.clone(), verdict))
    }

    /// All winners at once; without the weakest if they are not good together. Only a set that
    /// was measured as a whole is returned.
    fn winners(&mut self, m: &mut impl Measure) -> Result<(Vec<&'static str>, Option<Block>), End> {
        self.repeat(m)?;
        let mut verdicts = self.verdicts_of(1);
        verdicts.extend(self.verdicts());
        let mut names = self.prompts_won_alone();
        // Of what is measured only on request with long conversations, nothing shows here.
        let mut here = self.verdicts();
        here.retain(|n, _| rules::find(n).is_some_and(|s| s.part != Part::Long));
        names.extend(rules::together(&here));
        let small = self.small_ones(m)?;
        names.extend(&small);
        let of_small = match self.small_verdict() {
            Some((_, Verdict::Faster(g))) => g,
            _ => 0.0,
        };
        let gain = |n: &str| match verdicts.get(n) {
            Some(Verdict::Faster(g)) => *g,
            _ if small.contains(&n) => of_small,
            _ => 0.0,
        };
        while !names.is_empty() {
            let list = names.join("+");
            // One alone was measured against nothing else already.
            let alone = self.work().blocks.get(&list).cloned();
            let alone = alone.filter(|b| b.upon.is_empty());
            if alone.is_some() {
                return Ok((names, alone));
            }
            let work = self.work();
            let known = [&work.together, &work.small];
            let known = known.into_iter().flatten().find(|(l, _)| *l == list);
            let known = known.cloned();
            if let Some((_, block)) = known {
                return Ok((names, Some(block)));
            }
            if !self.work().not_together.contains(&list) {
                if (self.now)() + self.longest * 2 > self.deadline {
                    // What an earlier call measured as a whole is better than one of it.
                    let best = names.iter().map(|n| gain(n)).fold(0.0, f64::max);
                    let set = self.work().together.clone().filter(|(l, _)| {
                        let of: Vec<&str> = l.split('+').collect();
                        of.iter().all(|n| names.contains(n))
                            && of.iter().map(|n| gain(n)).sum::<f64>() >= best
                    });
                    if let Some((list, block)) = set {
                        say(&format!(
                            "no time left to measure the winners together: those that were \
                             measured together before stay on, {list}; the next call goes on"
                        ));
                        names.retain(|n| list.split('+').any(|o| o == *n));
                        return Ok((names, Some(block)));
                    }
                    say(
                        "no time left to measure the winners together: only the best one is on; \
                         the next call goes on",
                    );
                    let blocks = &self.work().blocks;
                    names.retain(|n| blocks.get(*n).is_some_and(|b| b.upon.is_empty()));
                    names.sort_by(|a, b| gain(b).total_cmp(&gain(a)));
                    names.truncate(1);
                    let block = names.first().and_then(|n| blocks.get(*n).cloned());
                    return Ok((names, block));
                }
                say(&format!("all winners together: {list}"));
                let from = (self.now)();
                let block = self.tried(m, &names, &[], task_of_all(self.users, &names), None)?;
                self.longest = self.longest.max((self.now)() - from);
                let work = self.work();
                let mut blocks = work.all();
                blocks.push(&block);
                let good = rules::judge_together(&block, &blocks, &names, &work.blocks);
                match &good {
                    Ok(()) => work.together = Some((list, block.clone())),
                    Err(_) => work.not_together.push(list),
                }
                self.progress.save(&self.dir, &self.key)?;
                match good {
                    Ok(()) => return Ok((names, Some(block))),
                    Err(why) => say(&format!("not together: {why}")),
                }
            }
            let weakest = names
                .iter()
                .copied()
                .min_by(|a, b| gain(a).total_cmp(&gain(b)));
            // The small ones won as one and go as one.
            let goes = |n: &&str| {
                Some(*n) == weakest
                    || small.contains(n) && weakest.is_some_and(|w| small.contains(&w))
            };
            names.retain(|n| !goes(n));
            if let Some(weakest) = weakest {
                names = rules::without(&names, weakest, self.users);
            }
        }
        Ok((names, None))
    }

    /// Puts what was found into the file of this machine.
    fn found(
        &self,
        names: &[&'static str],
        block: Option<&Block>,
        (watts, clock_mhz): (Option<f64>, Option<f64>),
    ) -> Tuned {
        let old = Tuned::find(&self.dir, &self.key).ok();
        let mut t = old.unwrap_or_else(|| Tuned::new(self.key.clone()));
        t.checks = self.progress.checks.clone();
        let blocks = self.progress.users.get(&self.users).map(|w| &w.blocks);
        let mut measured = BTreeMap::new();
        for (name, verdict) in self.verdicts() {
            let block = blocks.and_then(|b| b.get(&name));
            let gains = block.map(rules::table);
            let mut entry = json!({"verdict": verdict.text(), "gains": gains});
            let work = self.progress.users.get(&self.users);
            if let Some(b) = work.and_then(|w| w.second(&name)) {
                entry["again"] = rules::table(b);
            }
            if let Some(b) = block.filter(|b| !b.upon.is_empty()) {
                entry["on_top_of"] = json!(b.upon);
            }
            if let Some(rows) = block.and_then(Block::rows_text) {
                entry["rows"] = rows.into();
            }
            if let Some(l) = blocks.and_then(|b| b.get(&name)?.likeness.as_ref()) {
                entry["verdict"] = format!("{}; {}", verdict.text(), l.text()).into();
                entry["likeness"] = json!(l);
            }
            measured.insert(name, entry);
        }
        if let Some((list, verdict)) = self.small_verdict() {
            let work = self.progress.users.get(&self.users);
            let gains = work
                .and_then(|w| w.small.as_ref())
                .map(|(_, b)| rules::table(b));
            let entry = json!({"verdict": verdict.text(), "gains": gains});
            measured.insert(list, entry);
        }
        for (name, _) in rules::ASKED_FOR.iter().filter(|_| !self.allow_rounding) {
            let together = rules::find(name).is_some_and(|s| s.part == Part::Together);
            if together == (self.users > 1) {
                let why = "left alone: rounds differently, so answers may have other words \
                           (--allow-rounding measures it)";
                measured.insert((*name).into(), json!({"verdict": why, "gains": null}));
            }
        }
        let found = Found {
            switches: names.iter().map(|n| (*n).to_owned()).collect(),
            settings: tuned::settings(names),
            together: block.map_or(json!({}), rules::table),
            measured,
            watts,
            clock_mhz,
        };
        let mut found = found;
        if let Some(work) = self.progress.users.get(&1).filter(|_| self.users == 1) {
            long::enter(work, &mut found);
        }
        t.users.insert(self.users, found);
        t
    }
}

/// Loads the model as a server does. `Ok(None)`: the file of `--head-screen` was missing and is
/// made now, and the weights have to be loaded with it.
fn load(args: &Args, line: &BackendArgs) -> Result<Option<(Machine, Prompts)>, String> {
    let mut backend = line.clone();
    // Decided when the model is opened: the memory for it is there in every measurement.
    backend.copy_blocks = args.allow_rounding && args.users == 1 && !args.long;
    backend.half_buffers = true;
    backend.resolve_profile()?;
    // What is measured is what a server has later, so the weights are made first if they are missing,
    // and nothing is measured without them.
    crate::calibrate::choose_exactly(&args.model, &mut backend)?;
    let users = args.users;
    let screen = match backend.head_screen {
        None => None,
        Some(_) => Some(crate::prepare::Screen::of(&args.model, &backend)?),
    };
    let mut missing = None;
    if let Some(screen) = screen {
        match screen.open_and_tidy() {
            Ok(data) => backend.screen = Some(data),
            Err(why) => {
                backend.head_screen = None;
                missing = Some((screen, why));
            }
        }
    }
    // Conversations that grow stay as long as there is memory.
    if !backend.grow_context {
        let free = model::free_for_a_load();
        let least = Some(model::proof_places(users) as u32 + 2);
        backend.hold = Some(model::held_that_fit(&args.model, &backend, least, free)?);
    }
    moe_vk::audit::start_guarded(None, backend.profile.as_ref().is_some_and(|p| p.direct))?;
    moe_engine::enable_audit();
    let mut loaded = model::load(&args.model, None, &backend)?;
    let config = config(&loaded, &backend)?;
    let model::AnyBackend::Vulkan(vk) = &mut loaded.backend else {
        return Err("moe tune needs the Vulkan backend".into());
    };
    if let Some((screen, why)) = missing {
        say("a file that makes writing faster is missing; making it takes some minutes, once");
        let mut work = screen
            .later(&args.model, &loaded.tokenizer, &why, None)
            .ok_or("the file of --head-screen cannot be made (see above)")?;
        while !work.step(vk).map_err(|e| e.to_string())? {}
        let from = Instant::now();
        let screen = {
            let mut again = line.clone();
            again.resolve_profile()?;
            crate::prepare::Screen::of(&args.model, &again)?
        };
        while !screen.is_there() {
            if from.elapsed() > Duration::from_secs(1200) {
                return Err("the file of --head-screen was not made (see above)".into());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        return Ok(None);
    }
    let mut prompts = Prompts::new(&loaded.tokenizer, users as usize)?;
    if args.long {
        prompts.long = long::text(&loaded.tokenizer, args.long_text.as_deref(), 500_000)?;
    }
    let model::AnyBackend::Vulkan(vk) = loaded.backend else {
        return Err("moe tune needs the Vulkan backend".into());
    };
    Ok(Some((machine(*vk, line, backend, config, PROVEN), prompts)))
}

fn config(
    loaded: &model::Loaded,
    backend: &BackendArgs,
) -> Result<moe_engine::EngineConfig, String> {
    let policy = backend.profile.as_ref().map(|p| p.policy());
    let draft = model::parse_draft(&policy.ok_or("no device profile")?)?;
    let mut config = model::engine_config(loaded, draft);
    if backend.grow_context {
        config.exact_reuse = Some(model::exact_reuse(loaded));
    }
    Ok(config)
}

fn machine(
    vk: moe_vk::backend::VkBackend,
    line: &BackendArgs,
    args: BackendArgs,
    config: moe_engine::EngineConfig,
    context: usize,
) -> Machine {
    Machine {
        shared: Shared::new(vk),
        line: line.clone(),
        users: args.users.unwrap_or(1) as usize,
        args,
        now: Vec::new(),
        proven: [Vec::new()].into(),
        folded: true,
        config,
        context,
    }
}

/// Starts this program again in place of itself, with the same arguments. The device and the
/// weights are given back by then.
fn again() -> Result<String, String> {
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut command = std::process::Command::new(program);
    command.args(std::env::args_os().skip(1));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        Err(format!("cannot start again: {}", command.exec()))
    }
    #[cfg(not(unix))]
    {
        let status = command.status().map_err(|e| e.to_string())?;
        if status.success() {
            Ok(String::new())
        } else {
            Err("the second start failed".into())
        }
    }
}

pub fn run(args: &Args) -> Result<String, String> {
    if args.long {
        return long::run(args);
    }
    if args.mixed {
        mixed::goes_with(args.users)?;
    }
    let begun = Instant::now();
    let usual = match (args.quick, args.mixed) {
        (true, _) => 15,
        (_, true) => 60,
        _ => 45,
    };
    let minutes = args.minutes.unwrap_or(usual);
    let deadline = begun + Duration::from_secs(u64::from(minutes) * 60);
    let dir = model::own_cache_dir()?;
    let key = Key::here()?;
    let mut progress = Progress::open(&dir, &key);
    if args.fresh {
        progress.users.remove(&args.users);
        progress.checks.clear();
    }
    let asked = Progress::was_asked(&dir, &key);
    let work = progress.users.entry(args.users).or_default();
    if let Some(what) = work.after_a_crash(asked) {
        say(&what);
    }
    if !work.blocks.is_empty() {
        let n = work.blocks.len();
        say(&format!("going on: {n} switches are measured already"));
    }
    // Written now, so that a directory that cannot be used is known before minutes of loading.
    progress.save(&dir, &key)?;
    let mut line = backend_args(args.users, args.kernel_cache.as_deref())?;
    line.prompt_weights = args.prompt_weights;
    if progress.checks.is_empty() {
        progress.checks = check_device(line.kernel_cache_dir())?;
        progress.save(&dir, &key)?;
    }
    if progress.checks.get(tuned::MATRIX).map(String::as_str) != Some(tuned::PASSED) {
        // The profile reads prompts with this instruction, whatever is switched on.
        return Err(
            "the matrix instruction of this driver does not work as the device profile needs \
                    it; nothing was measured, and `moe serve` should run without --device-profile"
                .into(),
        );
    }
    if args.allow_rounding {
        say_what_can_change(args.users);
    }
    let list = if args.sampling {
        sampling()
    } else {
        chosen(args.users, args.quick, args.allow_rounding)
    };
    let call = Call {
        users: args.users,
        quick: args.quick,
        rounding: args.allow_rounding,
    };
    let left = progress.left(call, &list);
    let left: Vec<&Switch> = left.into_iter().map(|(s, _)| s).collect();
    say(&match args.mixed {
        true => mixed::outlook(minutes),
        false => outlook(args.users, &left, minutes, args.quick),
    });
    say("loading the model; this takes minutes");
    let Some((mut machine, prompts)) = load(args, &line)? else {
        return again();
    };
    let stop = Arc::new(AtomicBool::new(false));
    listen(stop.clone(), Progress::asked(&dir, &key))?;
    let mut run = Run {
        prompts,
        stop: &stop,
        deadline,
        dir,
        key,
        progress,
        users: args.users,
        allow_rounding: args.allow_rounding,
        quick: args.quick,
        repeat: args.repeat,
        longest: LONGEST,
        now: &Instant::now,
        power: &tuned::power_now,
    };
    let watch = Watch::start(Path::new("/sys"));
    let done = if args.mixed {
        run.mixed(&mut machine)
    } else {
        let done = run.switches(&mut machine, &list);
        done.and_then(|()| run.winners(&mut machine)).map(Some)
    };
    let sensors = watch.medians();
    // This call came to its end, so nobody has to know that it was asked to.
    Progress::was_asked(&run.dir, &run.key);
    if !matches!(done, Err(End::Broken(_)))
        && let Some(open) = match args.mixed {
            true => run.not_in_rows(),
            false => run.open(&list),
        }
    {
        say(&open);
    }
    match done {
        Ok(None) => {
            say("not done yet, so the file for --tuned is as before");
            Ok(String::new())
        }
        Ok(Some((names, block))) => {
            let mut t = run.found(&names, block.as_ref(), sensors);
            if args.mixed {
                run.enter_mixed(&mut t);
            }
            let file = t.save(&run.dir)?;
            say(&format!("written: {}", file.display()));
            if let Some(l) = block.as_ref().and_then(|b| b.likeness.as_ref()) {
                say(&format!(
                    "a switch that rounds differently is on; with all of them, {}. If copy_blocks \
                     is on, a change in load can change the answer. A call without \
                     --allow-rounding takes them out again",
                    l.text()
                ));
            }
            let users = if args.users > 1 {
                format!(" --users {}", args.users)
            } else {
                String::new()
            };
            let prompts = match args.prompt_weights {
                model::PromptWeights::Packed => "",
                model::PromptWeights::Original => " --prompt-weights original",
            };
            say(&format!(
                "use it with: moe serve --device-profile {}{users}{prompts} --tuned",
                crate::profile::NAME
            ));
            say(
                "the text below names the device, the driver, power, clock and gains, nothing else. \
                 Nothing was sent; you may post it as an issue",
            );
            Ok(t.text_to_share())
        }
        Err(End::Asked) => {
            say("stopped; the same command goes on from here. The file for --tuned is as before");
            Ok(String::new())
        }
        Err(End::Changed(e)) => Err(format!(
            "stopped: {e}. That measurement does not count, the others stay for the setting before. \
             Set it back, or start again to measure with the new one"
        )),
        Err(End::Broken(e)) => Err(format!(
            "stopped: {e}. What was being measured is left out from now on; the same command goes \
             on with the rest"
        )),
    }
}

/// The switches [`rehearse`] goes through: every one with kernels of its own, then all that can be
/// on together, from both sides of every choice.
fn rehearsed_sets(users: u32) -> Vec<Vec<&'static str>> {
    let here = |s: &&Switch| {
        new_kernels(s) && s.part != Part::Long && (s.part == Part::Together) == (users > 1)
    };
    let list: Vec<&Switch> = rules::SWITCHES.iter().filter(here).collect();
    let mut sets: Vec<Vec<&'static str>> = list.iter().map(|s| vec![s.name]).collect();
    for first in [true, false] {
        let verdicts = list.iter().zip(1..).map(|(s, i)| {
            let gain = if first {
                f64::from(i)
            } else {
                100.0 - f64::from(i)
            };
            (s.name.to_owned(), Verdict::Faster(gain))
        });
        sets.push(rules::together(&verdicts.collect()));
    }
    sets
}

/// What comes after the sets: [`rehearse_steps`].
const STEPS: &str = "measuring, stopping, going on";
/// With one user: [`long::rehearse`].
const LONG: &str = "long conversations";

/// Everything [`rehearse`] goes through, by name and in this order.
pub fn rehearsed(users: u32) -> Vec<String> {
    let sets = rehearsed_sets(users);
    let names = sets.iter().map(|s| s.join("+"));
    let long = (users == 1).then(|| LONG.to_owned());
    names.chain([STEPS.to_owned()]).chain(long).collect()
}

/// For `moe rehearse --tune`: goes through all switches on a driver that computes nothing. After
/// each change the kernels in use have to be exactly those of a fresh start with that switch,
/// each proven alone twice, and all of them in the list of the profile. With `part` only through
/// this piece of [`rehearsed`]; between two sets everything is off again, as at the beginning.
pub fn rehearse(
    model: &Path,
    users: u32,
    prompt_weights: model::PromptWeights,
    part: Option<crate::kernels::Part>,
) -> Result<String, String> {
    let sets = rehearsed_sets(users);
    let in_all = sets.len() + 1 + usize::from(users == 1);
    let piece = part.map_or(0..in_all, |p| p.piece(in_all));
    if piece.is_empty() {
        return Err("--part: nothing in this piece".into());
    }
    let blank = Arc::new(moe_vk::head::screen::ScreenData::blank(
        crate::prepare::vocab(model)?,
    ));
    // With it the check for missing barriers sees what every kernel reads and writes.
    let access = moe_vk::cache_list::parse_access(crate::profile::ACCESS);
    let access = Arc::new(access.map_err(|e| e.to_string())?);
    let ready = |base: &mut BackendArgs| -> Result<(), String> {
        base.kernel_cache = None;
        base.resolve_profile()?;
        base.packed = crate::calibrate::planned(base)?;
        base.head_screen = None;
        base.all_rounds = true;
        base.half_buffers = true;
        base.hold = Some(model::proof_places(users) as u32 + 2);
        base.screen = Some(blank.clone());
        base.cache_walk = Some(moe_vk::device::WalkDevice::Named(
            moe_vk::device::WALK_DEVICES[0].name.to_owned(),
        ));
        base.kernel_access = access.clone();
        Ok(())
    };
    let long = if users == 1 && piece.contains(&(sets.len() + 1)) {
        match long::goes_with(prompt_weights) {
            Ok(()) => long::rehearse(model, ready)?,
            // That is all a user gets there.
            Err(why) => json!({"refused": why}),
        }
    } else {
        serde_json::Value::Null
    };
    if piece.start > sets.len() {
        return Ok(
            json!({"event": "rehearsed_tune", "users": users, "sets": [], "steps": null,
            "long": long, "done": [sets.len() + 1], "in_all": in_all})
            .to_string(),
        );
    }
    let mut line = backend_args(users, None)?;
    // As `--allow-rounding` opens the model.
    line.copy_blocks = users == 1;
    line.prompt_weights = prompt_weights;
    let mut base = line.clone();
    ready(&mut base)?;
    let known: BTreeSet<&str> = crate::profile::KEYS.split_whitespace().collect();
    let fresh = |names: &[&str]| -> Result<BTreeSet<String>, String> {
        let mut args = with(&line, &base, names)?;
        args.all_rounds = true;
        let (vk, _) = model::load_vulkan(model, &args, CONTEXT)?;
        Ok(vk.modules_of_round(2))
    };
    let loaded = model::load(model, None, &base)?;
    let config = config(&loaded, &base)?;
    let prompts = Prompts::new(&loaded.tokenizer, users as usize)?;
    let model::AnyBackend::Vulkan(vk) = loaded.backend else {
        return Err("no Vulkan backend".into());
    };
    let plain = vk.modules_of_round(2);
    if plain.is_empty() {
        return Err("no kernels were recorded".into());
    }
    let mut m = machine(*vk, &line, base.clone(), config, CONTEXT as usize);
    let mut out = Vec::new();
    // What was gone through, noted when it is done.
    let mut done = Vec::new();
    for (i, names) in sets.iter().enumerate().filter(|(i, _)| piece.contains(i)) {
        for (names, want) in [(&names[..], fresh(names)?), (&[][..], plain.clone())] {
            let before = {
                let mut vk = m.shared.lock();
                vk.forget_walk_rounds();
                (vk.reordered(), vk.early_blocks(), vk.early_prompt_layers())
            };
            // Kernels that ran before go through the bundled round only; for this check all
            // rounds, so that there is evidence of the whole set.
            m.proven.clear();
            m.folded = false;
            m.set(names, true)?;
            let vk = m.shared.lock();
            let what = format!("{users} users, `{}`", names.join("+"));
            let round = model::REPROOF_ROUND;
            model::proven_alone(&vk, &what, round + 2, &[round])?;
            let got = vk.modules_of_round(round + 2);
            // These change the order as well, or nothing else.
            let after = (vk.reordered(), vk.early_blocks());
            let more = vk.early_prompt_layers() > before.2;
            if more != names.contains(&"experts_beside") {
                return Err(format!(
                    "{what}: the order of `experts_beside` is on: {more}"
                ));
            }
            for (name, more) in [
                ("draft_order", after.0.0 > before.0.0),
                ("moe_up", after.0.1 > before.0.1),
                ("expert_start", after.1 > before.1),
            ] {
                if more != names.iter().any(|n| rules::writes(n, name)) {
                    return Err(format!("{what}: the order of `{name}` is on: {more}"));
                }
            }
            if got != want {
                let more: Vec<_> = got.difference(&want).collect();
                let less: Vec<_> = want.difference(&got).collect();
                return Err(format!(
                    "{what}: not the kernels of a fresh start: more {more:?}, missing {less:?}"
                ));
            }
            let listed = |k: &&String| {
                known.contains(k.as_str()) || known.contains(format!("{k}.spv").as_str())
            };
            if let Some(k) = got.iter().find(|k| !listed(k)) {
                return Err(format!("{what}: {k} is not in the list of the profile"));
            }
            if let Some(k) = got.iter().find(|k| !base.kernel_access.contains_key(*k)) {
                return Err(format!("{what}: nothing says what {k} reads and writes"));
            }
            if !names.is_empty() {
                let new = got.difference(&plain).count();
                out.push(json!({"with": names, "kernels": got.len(), "other_kernels": new}));
            }
        }
        done.push(i);
    }
    let steps = if piece.contains(&sets.len()) {
        let steps = rehearse_steps(&mut m, prompts, users)?;
        done.push(sets.len());
        steps
    } else {
        serde_json::Value::Null
    };
    if !long.is_null() {
        done.push(sets.len() + 1);
    }
    Ok(
        json!({"event": "rehearsed_tune", "users": users, "sets": out, "steps": steps,
        "long": long, "done": done, "in_all": in_all})
        .to_string(),
    )
}

/// Measuring, stopping, going on and writing the file, with two switches. The times are those of
/// a driver that computes nothing.
fn rehearse_steps(
    m: &mut Machine,
    prompts: Prompts,
    users: u32,
) -> Result<serde_json::Value, String> {
    let text = |e: End| match e {
        End::Asked => "stopped".to_owned(),
        End::Changed(e) | End::Broken(e) => e,
    };
    let scratch = crate::kernels::Scratch::new("moe-tune-steps");
    let stop = AtomicBool::new(false);
    let mut run = Run {
        prompts,
        stop: &stop,
        deadline: Instant::now() + Duration::from_secs(3600),
        dir: scratch.0.clone(),
        key: Key::here()?,
        progress: Progress::default(),
        users,
        allow_rounding: true,
        quick: false,
        repeat: false,
        longest: Duration::ZERO,
        now: &Instant::now,
        power: &tuned::power_now,
    };
    let two = if users > 1 {
        ["join_prompts", "mtp_context"]
    } else {
        ["gdp_beside", "join"]
    };
    let list: Vec<&'static Switch> = two.iter().filter_map(|n| rules::find(n)).collect();
    run.switches(m, &list[..1]).map_err(text)?;
    // Asked to stop: nothing new is measured, and nothing is locked by that.
    stop.store(true, Ordering::Relaxed);
    if !matches!(run.switches(m, &list), Err(End::Asked)) {
        return Err("a signal did not stop it".into());
    }
    stop.store(false, Ordering::Relaxed);
    let back = Progress::open(&run.dir, &run.key);
    let work = back.users.get(&users).ok_or("nothing was written")?;
    if back != run.progress || work.blocks.len() != 1 || work.trying.is_some() {
        return Err("the state on disk is not the state of the run".into());
    }
    let first = work.blocks.clone();
    // No time left: nothing new begins.
    run.deadline = Instant::now();
    run.switches(m, &list).map_err(text)?;
    if run.work().blocks != first {
        return Err("something was measured after the end of the time".into());
    }
    run.deadline = Instant::now() + Duration::from_secs(3600);
    run.switches(m, &list).map_err(text)?;
    let blocks = run.work().blocks.clone();
    if blocks.len() != 2 || first.iter().any(|(n, b)| blocks.get(n) != Some(b)) {
        return Err("going on measured something again".into());
    }
    let rows = if users > 1 {
        rehearse_rule(m, &run).map_err(text)?
    } else {
        serde_json::Value::Null
    };
    let all = m.block(&run, &two, &[], task_of_all(users, &two), None);
    let all = all.map_err(text)?;
    if users == 1 {
        // The part that is measured only on request, and its winner beside others.
        for names in [
            &["head_rank"][..],
            &["draft_filter"],
            &["join", "head_rank"],
            &["head_rank", "mul_add"],
        ] {
            let task = match names {
                [_] => Task::Sampling,
                _ => task_of_all(1, names),
            };
            let b = m.block(&run, names, &[], task, None).map_err(text)?;
            let values = &b.first.values;
            let both = [rules::TOP_P, rules::TOP_K].map(|m| values.contains_key(m));
            if both != [true, true] || values.contains_key(rules::WRITE) != (names.len() > 1) {
                return Err(format!("{names:?}: measured {:?}", values.keys()));
            }
            if values.contains_key(rules::FILES) != names.contains(&"mul_add") {
                return Err(format!("{names:?}: measured {:?}", values.keys()));
            }
        }
    }
    // The same with other rounding, and the question where two answers part. What this driver
    // draws means nothing, so one word is changed here as well.
    let other = if users > 1 {
        "mul_add_users"
    } else {
        "copy_blocks"
    };
    let task = rules::find(other).map(task).ok_or("no such switch")?;
    let rounded = m.block(&run, &[other], &[], task, None).map_err(text)?;
    let like = rounded.likeness.as_ref().ok_or("nothing was compared")?;
    if like.answers == 0 || like.compared == 0 || like.gaps.len() > like.answers {
        return Err(format!("{other}: {}", like.text()));
    }
    let how = (Draw::Best, &stop);
    let (_, texts) = m.reading(task, &run.prompts, how).map_err(text)?;
    let mut changed = texts.clone();
    if let Some((_, words)) = changed.values_mut().next() {
        let last = words.last_mut().ok_or("an empty answer")?;
        *last = last.wrapping_add(1);
    }
    let like = m.likeness(&texts, &changed, &stop).map_err(text)?;
    if like.gaps.len() != 1 || like.answers != texts.len() {
        return Err("a changed word was not found".into());
    }
    for b in blocks.values().chain([&all, &rounded]) {
        let equal = b.before.answers == b.after.answers && b.first.answers == b.second.answers;
        if !equal || b.before.answers.is_empty() || b.before.values.is_empty() {
            return Err("a measurement is empty or not repeatable".into());
        }
    }
    if users == 1 {
        // Not every switch for writing is measured: the small ones have to wait.
        if !run.small_ones(m).map_err(text)?.is_empty() || run.work().small.is_some() {
            return Err("the small ones were measured before all switches".into());
        }
        // One measurement and no other, whatever it says.
        run.measure_small(m, vec!["join", "moe_up"]).map_err(text)?;
        let once = run.work().small.clone();
        let again = run.measure_small(m, vec!["head_scan", "moe_up"]);
        if once.is_none() || !again.map_err(text)?.is_empty() || run.work().small != once {
            return Err("the small ones were not measured exactly once".into());
        }
        if Progress::open(&run.dir, &run.key) != run.progress {
            return Err("the small ones are not in the state on disk".into());
        }
    }
    // The row of `--mixed` with the most switches.
    if let Some(names) = mixed::widest(users) {
        let [a, b] = [m.row(&run, &names), m.row(&run, &names)];
        let (a, b) = (a.map_err(text)?, b.map_err(text)?);
        if a.answers != b.answers || a.answers.is_empty() || a.values.is_empty() {
            return Err(format!(
                "{}: a row is empty or not repeatable",
                names.join("+")
            ));
        }
    }
    let (names, block) = run.winners(m).map_err(text)?;
    let t = run.found(&names, block.as_ref(), (None, None));
    let file = t.save(&run.dir)?;
    if Tuned::find(&run.dir, &run.key)? != t {
        return Err(format!("{} does not read back", file.display()));
    }
    let measures = |b: &Block| b.before.values.keys().cloned().collect::<Vec<_>>();
    Ok(
        json!({"measured": blocks.iter().map(|(n, b)| (n.clone(), measures(b))).collect::<BTreeMap<_, _>>(),
        "together": measures(&all), "rounded": measures(&rounded), "rows": rows}),
    )
}

/// The rule is on where it is said to be, and makes the passes that the switches measured with it
/// need: without it no pass has more than four rows with two or four users, with it only four
/// users have wider ones.
fn rehearse_rule(m: &mut Machine, run: &Run) -> Result<serde_json::Value, End> {
    let users = run.users;
    let rule = ["pass_rule"];
    let block = m.block(run, &rule, &[], task_of_all(users, &rule), None)?;
    let widest = |r: &Reading| r.rows.keys().max().copied().unwrap_or(0);
    let wide = [&block.before, &block.first, &block.second, &block.after].map(widest);
    let want = match users {
        2 => [4, 4, 4, 4],
        4 => [4, 8, 8, 4],
        _ => [8, 8, 8, 8],
    };
    if wide != want {
        return Err(End::Broken(format!(
            "{users} users: at most {wide:?} rows in a pass instead of {want:?}"
        )));
    }
    let wide = rules::find("eight_rows_quad8").ok_or("no such switch".to_owned())?;
    if rules::occurs(wide, users, Some(&block)) != (users > 2) {
        return Err(End::Broken(format!("{users} users: passes for eight rows")));
    }
    if users == 4 {
        let names = [wide.name];
        let on = m.block(run, &names, &rule, task_upon(wide, &rule, users), None)?;
        if rules::table(&on).get(rules::WIDE).is_none() || on.upon != rule {
            return Err(End::Broken("the wide passes were not measured".into()));
        }
    }
    Ok(json!({"without": block.before.rows, "with": block.first.rows}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checks before the load keep the limits of a server.
    #[test]
    fn the_checks_keep_the_limit() {
        let d = selfcheck::device();
        assert!(d.submission_guard && d.abort_s <= 0.3 && d.fence_timeout_s <= 0.3);
        assert!(d.max_abort_s.is_some_and(|s| s <= 0.3) && d.budget_s <= 0.1);
        let args = backend_args(1, None).unwrap();
        assert!(args.abort_after <= 0.3 && args.fence_timeout <= 0.3);
    }

    /// A server has the weights of its accuracy once their file is there. Where it cannot be made,
    /// nothing is measured with others.
    #[test]
    fn no_other_weights_are_measured() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            args: Args,
        }
        let Some(tiny) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
            eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let base = moe_format::testing::TempDir::new("moe-tune-weights").unwrap();
        let model = base.path().join("model");
        crate::kernels::write_headers(&model).unwrap();
        let tekken = Path::new(&tiny).join("tekken.json");
        std::fs::copy(tekken, model.join("tekken.json")).unwrap();
        let blocked = base.path().join("file");
        std::fs::write(&blocked, b"no directory").unwrap();
        let mut line = backend_args(1, None).unwrap();
        line.pack_cache = Some(blocked);
        line.head_screen = Some("off".into());
        let args = Line::try_parse_from(["tune", "--model", model.to_str().unwrap()]);
        let said = load(&args.unwrap().args, &line).err().unwrap();
        assert!(
            said.contains("fast-v1") && said.contains("moe prepare"),
            "{said}"
        );
    }

    #[test]
    fn quick_takes_three_for_each_part() {
        let of = |users, quick, rounding| -> Vec<&str> {
            let list = chosen(users, quick, rounding);
            list.into_iter().map(|s| s.name).collect()
        };
        let names = |users, quick| of(users, quick, false);
        let part = |p: Part| {
            let list = chosen(1, true, false);
            list.iter().filter(|s| s.part == p).count()
        };
        assert_eq!((part(Part::Prompts), part(Part::Writing)), (3, 3));
        assert_eq!(names(1, false).len(), 23);
        // The promising ones come first in a long run too.
        assert_eq!(names(1, false)[..6], names(1, true));
        assert_eq!(names(8, false).len(), 12);
        assert_eq!(
            names(4, false),
            [
                "join_prompts",
                "pass_rule",
                "expert_start_all_users",
                "attn_fetch_users",
                "attn_uniform_users",
                "weight_loads_users",
                "final_stretch_users",
                "small_ones_users",
                "gdp_waves_users",
                "mtp_context"
            ]
        );
        assert_eq!(names(8, false)[3], "expert_start");
        assert_eq!(names(8, true).len(), 3);
        let drafts = ["draft_group_together", "draft_group_kept"];
        assert!(drafts.iter().all(|n| names(2, true).contains(n)));
        assert!(names(2, true).contains(&"pass_rule"));
        // What needs its own work is in none of these.
        let own: Vec<&str> = sampling().iter().map(|s| s.name).collect();
        assert_eq!(own, ["head_rank", "draft_filter"]);
        assert!(
            [1, 4, 8]
                .iter()
                .all(|u| own.iter().all(|n| !names(*u, false).contains(n)))
        );
        let both = |rounding, sampling| Task::Both { rounding, sampling };
        assert!(task_of_all(1, &["join"]) == both(false, false));
        assert!(task_of_all(1, &["join", "head_rank"]) == both(false, true));
        assert!(task_of_all(1, &["half_gdp", "head_rank"]) == both(true, true));
        assert!(task_of_all(8, &["mul_add_users"]) == Task::Together);
        // What rounds differently is measured when asked for only, and then in a short run too.
        for users in [1, 2, 4, 8] {
            for quick in [false, true] {
                let more: &[&str] = match (users, quick) {
                    (1, true) => &["copy_blocks", "mul_add"],
                    (1, false) => &[
                        "copy_blocks",
                        "mul_add",
                        "mul_add_waves",
                        "small_experts_768",
                        "small_experts_3072",
                        "half_gdp",
                        "half_streams",
                        "half_experts",
                    ],
                    (_, true) => &["mul_add_users"],
                    (_, false) => &["mul_add_users", "mul_add_waves_users"],
                };
                let (without, with) = (names(users, quick), of(users, quick, true));
                assert_eq!(with.len(), without.len() + more.len());
                assert!(
                    more.iter()
                        .all(|n| with.contains(n) && !without.contains(n))
                );
            }
        }
    }

    /// The time may be up after the first switch, so that has to be the one that promises most.
    #[test]
    fn the_most_promising_switch_is_measured_first() {
        for (users, rounding, first) in [
            (1, true, "copy_blocks"),
            (2, false, "draft_group_together"),
            (2, true, "draft_group_together"),
            (4, false, "join_prompts"),
            (4, true, "join_prompts"),
            (8, false, "join_prompts"),
            (8, true, "join_prompts"),
        ] {
            for quick in [true, false] {
                let list = chosen(users, quick, rounding);
                assert_eq!(list[0].name, first, "{users} users, {rounding}, {quick}");
            }
        }
        for users in [1, 2, 4, 8] {
            let list = chosen(users, true, true);
            for n in most_promising(users) {
                assert!(list.iter().any(|s| s.name == *n), "{users} users, {n}");
            }
        }
    }

    /// What a switch is measured on top of has its verdict by then.
    #[test]
    fn what_fills_the_same_gap_is_measured_in_order() {
        for quick in [true, false] {
            let list = chosen(1, quick, true);
            let place = |n: &str| list.iter().position(|s| s.name == n);
            for s in &list {
                for u in s.upon {
                    assert!(
                        place(u).is_some_and(|p| Some(p) < place(s.name)),
                        "{}",
                        s.name
                    );
                }
            }
        }
        let won = |names: &[&str]| {
            let verdicts = names
                .iter()
                .map(|n| ((*n).to_owned(), Verdict::Faster(2.0)));
            rules::won(rules::find("moe_beside").unwrap(), &verdicts.collect())
        };
        assert!(won(&["join"]).is_empty());
        assert_eq!(won(&["experts_beside", "join"]), ["experts_beside"]);
        let mut b: Block = serde_json::from_value(json!({"before": {"values": {}, "answers": {}},
            "first": {"values": {}, "answers": {}}, "second": {"values": {}, "answers": {}},
            "after": {"values": {}, "answers": {}}}))
        .unwrap();
        // A state of an earlier version has no such field, and a new one keeps it.
        assert!(b.upon.is_empty());
        b.upon.push("gdp_beside".into());
        assert_eq!(serde_json::from_value::<Block>(json!(b)).unwrap(), b);
    }

    #[test]
    fn a_call_says_what_it_has_time_for() {
        let of = |users, quick, rounding| {
            let list = chosen(users, quick, rounding);
            let minutes = if quick { 15 } else { 45 };
            let waiting = list[fit(users, &list, minutes)..].iter().map(|s| s.name);
            let waiting: Vec<&str> = waiting.collect();
            let text = outlook(users, &list, minutes, quick);
            println!("{users} users: {text}");
            (waiting, text)
        };
        for rounding in [false, true] {
            let (waiting, text) = of(8, true, rounding);
            assert_eq!(waiting.len(), if rounding { 3 } else { 2 });
            assert!(text.contains("one switch only, join_prompts. Waiting: eight_rows_quad8"));
            assert!(text.ends_with("Start without --quick to measure everything"));
        }
        for users in [1, 2, 4] {
            // The promising one at least.
            assert!(of(users, true, true).0.len() < chosen(users, true, true).len());
        }
        // 21 of the 31 with those that round fit; a second call takes the others.
        assert_eq!(of(1, false, true).0.len(), 10);
        // What docs/tuning.md says.
        for users in [1, 2, 4] {
            let (waiting, text) = of(users, false, false);
            assert!(waiting.is_empty() && text.contains("45 minutes are enough"));
        }
        let (waiting, text) = of(8, false, false);
        let late = [
            "final_stretch_users",
            "small_ones_users",
            "eight_rows_quad4",
        ];
        assert_eq!(waiting[..3], late);
        assert_eq!(waiting[3..], ["gdp_waves_users", "mtp_context"]);
        assert!(text.contains("The next call goes on"));
        assert!(of(8, false, true).0.contains(&"mul_add_waves_users"));
        let list = chosen(8, true, false);
        assert_eq!(fit(8, &list, 5), 0);
        assert!(outlook(8, &list, 5, true).contains("no time for any"));
        assert!(outlook(8, &[], 15, true).contains("already"));
    }

    #[test]
    fn the_end_says_what_is_still_open() {
        let (list, all) = (chosen(8, true, false), chosen(8, false, false));
        let still_open = |work: &Work| {
            let progress = Progress {
                users: [(8, work.clone())].into(),
                ..Progress::default()
            };
            let left = |quick, list: &[&'static Switch]| -> Vec<&Switch> {
                let call = Call {
                    users: 8,
                    quick,
                    rounding: false,
                };
                let left = progress.left(call, list);
                left.into_iter().map(|(s, _)| s).collect()
            };
            super::still_open(&left(true, &list), &left(false, &all))
        };
        let mut work = Work::default();
        let block = Block {
            before: Reading::default(),
            first: Reading::default(),
            second: Reading::default(),
            after: Reading::default(),
            likeness: None,
            upon: Vec::new(),
        };
        work.blocks.insert("join_prompts".into(), block.clone());
        work.left_out.insert("mtp_context".into(), "why".into());
        let text = still_open(&work).unwrap();
        assert!(text.starts_with("not measured yet: eight_rows_quad8, pass_rule; the same"));
        assert!(text.contains("only without --quick: expert_start, attn_fetch_users"));
        assert!(!text.contains("mtp_context") && !text.contains("join_prompts"));
        for s in &all {
            work.blocks.insert(s.name.into(), block.clone());
        }
        assert_eq!(still_open(&work), None);
    }

    /// A measurement of a [`Bench`]: the switches, those beneath them, and the task.
    type Done = (String, String, Task);

    /// A machine of numbers: what each switch gains, and how long a measurement takes.
    struct Bench<'a> {
        gains: &'a [(&'static str, f64)],
        /// Passes of eight rows with `--pass-rule cost`, of 1000.
        wide: u64,
        /// Seconds of one measurement, and the clock it moves.
        seconds: u64,
        clock: &'a std::cell::Cell<Instant>,
        /// Ends the program in the measurement of this switch.
        breaks: Option<&'static str>,
        /// Whose measurements differ so much that they hide the gain of others.
        noisy: Option<&'static str>,
        /// These two together make everybody wait.
        clash: [&'static str; 2],
        done: Vec<Done>,
    }

    impl Measure for Bench<'_> {
        fn block(
            &mut self,
            _: &Run,
            names: &[&'static str],
            upon: &[&'static str],
            task: Task,
            _: Option<Reading>,
        ) -> Result<Block, End> {
            self.done.push((names.join("+"), upon.join("+"), task));
            let time = Duration::from_secs(self.seconds);
            self.clock.set(self.clock.get() + time);
            if self.breaks.is_some_and(|b| names.contains(&b)) {
                return Err(End::Broken("the device was lost".into()));
            }
            let reading = |on: &[&str], more: f64| {
                let has = |n: &str| on.contains(&n);
                let gain = |n: &&str| self.gains.iter().find(|g| g.0 == *n).map(|g| g.1);
                let factor: f64 = on
                    .iter()
                    .filter_map(gain)
                    .map(|g| 1.0 + g / 100.0)
                    .product();
                let mut r = Reading::default();
                for m in [rules::TOGETHER_EN, rules::TOGETHER_DE] {
                    r.put(m, 100.0 * factor + more);
                }
                let wait = if self.clash.iter().all(|n| has(n)) {
                    2.0
                } else {
                    1.0
                };
                r.put(rules::LAST_FIRST, wait * 1000.0 / factor + more);
                let wide = if has("pass_rule") { self.wide } else { 0 };
                let ms = |v: f64| (v / factor * 1e4).round() / 1e4;
                r.rows.insert(4, (1000 - wide, ms(26.0)));
                r.put(rules::PASS[2].0, 26.0 / factor);
                if wide > 0 {
                    r.rows.insert(8, (wide, ms(48.0)));
                }
                r.answers.insert("a".into(), "t".into());
                r
            };
            let with = [upon, names].concat();
            let noise = if names == self.noisy.as_slice() {
                40.0
            } else {
                0.01
            };
            Ok(Block {
                before: reading(upon, 0.0),
                first: reading(&with, 0.01),
                second: reading(&with, 0.0),
                after: reading(upon, noise),
                likeness: None,
                upon: upon.iter().map(|n| (*n).to_owned()).collect(),
            })
        }

        fn row(&mut self, _: &Run, _: &[&'static str]) -> Result<Reading, End> {
            unreachable!("only with --mixed")
        }
    }

    /// One call of `moe tune` on a [`Bench`], with the state of the calls before. `minutes`: what
    /// is left after loading.
    struct Calls {
        users: u32,
        quick: bool,
        minutes: u64,
        noisy: Option<&'static str>,
        clash: [&'static str; 2],
        repeat: bool,
        /// The power setting after this many measurements is another one.
        power_until: usize,
        scratch: crate::kernels::Scratch,
        progress: Progress,
    }

    impl Calls {
        fn new(users: u32, minutes: u64) -> Calls {
            let name = format!("moe-tune-calls-{:?}", std::thread::current().id());
            Calls {
                users,
                quick: false,
                minutes,
                noisy: None,
                clash: ["none"; 2],
                repeat: false,
                power_until: usize::MAX,
                scratch: crate::kernels::Scratch::new(&name),
                progress: Progress::default(),
            }
        }

        /// What was measured, in this order, and what is on in the end.
        fn call(
            &mut self,
            gains: &[(&'static str, f64)],
            wide: u64,
            breaks: Option<&'static str>,
        ) -> (Vec<Done>, Vec<&'static str>, Option<String>) {
            let clock = std::cell::Cell::new(Instant::now());
            let now = || clock.get();
            let mut m = Bench {
                gains,
                wide,
                seconds: 150,
                clock: &clock,
                breaks,
                noisy: self.noisy,
                clash: self.clash,
                done: Vec::new(),
            };
            let stop = AtomicBool::new(false);
            let work = self.progress.users.entry(self.users).or_default();
            work.after_a_crash(false);
            let begun = clock.get();
            let until = Duration::from_secs(150) * u32::try_from(self.power_until).unwrap_or(9999);
            let power = || match clock.get() - begun > until {
                true => "saver".to_owned(),
                false => Key::sample().power,
            };
            let mut run = Run {
                prompts: Prompts {
                    read: Vec::new(),
                    write: Vec::new(),
                    round: Vec::new(),
                    users: Vec::new(),
                    long: Vec::new(),
                },
                stop: &stop,
                deadline: clock.get() + Duration::from_secs(60 * self.minutes),
                dir: self.scratch.0.clone(),
                key: Key::sample(),
                progress: self.progress.clone(),
                users: self.users,
                allow_rounding: false,
                quick: self.quick,
                repeat: self.repeat,
                longest: LONGEST,
                now: &now,
                power: &power,
            };
            run.progress.save(&run.dir, &run.key).unwrap();
            let list = chosen(self.users, self.quick, false);
            let done = run.switches(&mut m, &list);
            let on = done.and_then(|()| run.winners(&mut m));
            let on = on.map_or(Vec::new(), |(names, _)| names);
            assert!(clock.get() <= run.deadline, "the time was used up");
            let open = run.open(&list);
            // As the next call finds it.
            self.progress = Progress::open(&run.dir, &run.key);
            assert!(self.progress == run.progress, "not as written");
            (m.done, on, open)
        }
    }

    const RULE_ONLY: [&str; 6] = [
        "draft_group_together",
        "draft_group_kept",
        "eight_rows_quad8",
        "eight_rows_quad4",
        "expert_start",
        "draft_order_users",
    ];

    fn upon<'a>(done: &'a [Done], name: &str) -> Vec<&'a str> {
        let of = done.iter().filter(|d| d.0 == name);
        of.map(|d| &d.1[..]).collect()
    }

    /// What only passes of `--pass-rule cost` use is measured with it, once it has won and those
    /// passes were seen, and never else.
    #[test]
    fn wide_switches_are_measured_with_the_rule_that_won() {
        let (done, on, open) = Calls::new(4, 600).call(&[("pass_rule", 5.0)], 500, None);
        for n in RULE_ONLY {
            assert_eq!(upon(&done, n), ["pass_rule"], "{n}: {done:?}");
        }
        // Each once, none left, and the rule itself against nothing.
        let names: BTreeSet<&str> = done.iter().map(|d| &d.0[..]).collect();
        assert_eq!(names.len(), done.len(), "{done:?}");
        assert_eq!(upon(&done, "pass_rule"), [""]);
        assert_eq!((on, open), (vec!["pass_rule"], None));
        // The old ones have their turn first, but for those that promise more.
        let place = |n: &str| done.iter().position(|d| d.0 == n).unwrap();
        assert!(place("pass_rule") < place("eight_rows_quad8"));
        assert!(place("mtp_context") < place("eight_rows_quad4"));
        for (gains, wide) in [
            (&[][..], 500),
            (&[("pass_rule", 5.0)], 0),
            (&[("pass_rule", 5.0)], 19),
        ] {
            let mut calls = Calls::new(4, 600);
            let (done, _, open) = calls.call(gains, wide, None);
            assert!(
                !done.iter().any(|d| RULE_ONLY.contains(&&d.0[..])),
                "{done:?}"
            );
            assert_eq!(open, None);
            let verdict = calls.progress.verdicts(4, false)["eight_rows_quad8"].text();
            assert!(verdict.contains("pass_rule"), "{verdict}");
        }
        // Two users: at most four rows, so no kernels for more.
        let (done, ..) = Calls::new(2, 600).call(&[("pass_rule", 5.0)], 0, None);
        let wide = ["eight_rows_quad8", "eight_rows_quad4", "expert_start"];
        assert!(!done.iter().any(|d| wide.contains(&&d.0[..])), "{done:?}");
        assert_eq!(upon(&done, "draft_order_users"), ["pass_rule"]);
    }

    /// Two that shorten the same work are measured one on top of the other.
    #[test]
    fn no_gain_is_counted_twice() {
        let gains = [
            ("pass_rule", 5.0),
            ("eight_rows_quad8", 4.0),
            ("expert_start", 3.0),
        ];
        let (done, on, _) = Calls::new(4, 600).call(&gains, 500, None);
        assert_eq!(
            upon(&done, "gdp_waves_users"),
            ["pass_rule+eight_rows_quad8"]
        );
        assert_eq!(upon(&done, "expert_start_all_users"), ["pass_rule"]);
        assert_eq!(on, ["pass_rule", "eight_rows_quad8", "expert_start"]);
        let gains = [("draft_group_together", 8.0), ("pass_rule", 5.0)];
        let (done, on, _) = Calls::new(2, 600).call(&gains, 0, None);
        assert_eq!(upon(&done, "pass_rule"), ["draft_group_together"]);
        assert_eq!(on, ["pass_rule", "draft_group_together"]);
        assert_eq!(
            upon(&done, "draft_order_users"),
            ["pass_rule+draft_group_together"]
        );
    }

    /// With little time every call gets on, measures nothing twice, and the last one is done.
    #[test]
    fn short_calls_come_to_an_end() {
        let gains = [("pass_rule", 5.0), ("eight_rows_quad8", 4.0)];
        let all = Calls::new(4, 600).call(&gains, 500, None).0;
        let all: BTreeSet<String> = all.into_iter().map(|d| d.0).collect();
        let mut calls = Calls::new(4, 13);
        let mut seen = Vec::new();
        for i in 0..20 {
            let (done, on, open) = calls.call(&gains, 500, None);
            let sets = |d: &&Done| !d.0.contains('+');
            let new: Vec<String> = done.iter().filter(sets).map(|d| d.0.clone()).collect();
            assert!(new.iter().all(|n| !seen.contains(n)), "call {i}: {done:?}");
            if new.is_empty() {
                assert_eq!(open, None, "call {i}");
                assert_eq!(on, ["pass_rule", "eight_rows_quad8"]);
                break;
            }
            // Said as long as something is left.
            seen.extend(new);
            let left = all.iter().filter(|n| !n.contains('+') && !seen.contains(n));
            let left = left.count();
            assert_eq!(open.is_some(), left > 0, "call {i}: {open:?}");
        }
        let seen: BTreeSet<String> = seen.into_iter().collect();
        let all: BTreeSet<String> = all.into_iter().filter(|n| !n.contains('+')).collect();
        assert_eq!(seen, all);
        // The next `--quick` call has the wide ones too.
        let mut calls = Calls::new(4, 12);
        calls.quick = true;
        let first = calls.call(&gains, 500, None);
        assert!(first.2.unwrap().contains("eight_rows_quad8"));
        let second = calls.call(&gains, 500, None).0;
        assert!(second[0].1 == "pass_rule", "{second:?}");
    }

    /// Something that has to be measured again waits for what never was, and is itself no gain.
    #[test]
    fn what_stands_on_another_choice_is_open_again() {
        let gains = [("pass_rule", 5.0), ("eight_rows_quad8", 4.0)];
        let mut calls = Calls::new(4, 600);
        calls.call(&gains, 500, None);
        let work = calls.progress.users.get_mut(&4).unwrap();
        work.blocks.remove("mtp_context");
        work.blocks.get_mut("gdp_waves_users").unwrap().upon.clear();
        let verdict = &calls.progress.verdicts(4, false)["gdp_waves_users"];
        assert!(matches!(verdict, Verdict::NotMeasured(_)), "{verdict:?}");
        let done = calls.call(&gains, 500, None).0;
        let names: Vec<&str> = done.iter().map(|d| &d.0[..]).collect();
        assert_eq!(names, ["mtp_context", "gdp_waves_users"]);
        // It ends the program when it is measured again: the old numbers do not bring it back.
        let mut broken = Calls::new(4, 600);
        let gains_all = [("gdp_waves_users", 9.0), ("eight_rows_quad8", 4.0)];
        broken.call(&gains_all, 0, None);
        let work = broken.progress.users.get_mut(&4).unwrap();
        assert!(work.blocks["gdp_waves_users"].upon.is_empty());
        work.trying = Some(vec!["gdp_waves_users".into()]);
        let on = broken.call(&gains_all, 0, None).1;
        assert!(on.is_empty(), "{on:?}");
        // A later measurement hides the gain of the rule: what stood on it waits for the next
        // call, or two could take turns until the time is up.
        let mut hidden = Calls::new(4, 600);
        hidden.noisy = Some("mtp_context");
        let done = hidden.call(&gains, 500, None).0;
        let once: BTreeSet<&str> = done.iter().map(|d| &d.0[..]).collect();
        assert_eq!(once.len(), done.len(), "{done:?}");
        assert_eq!(upon(&done, "expert_start_all_users"), ["pass_rule"]);
        let done = hidden.call(&gains, 500, None).0;
        assert_eq!(upon(&done, "expert_start_all_users"), [""]);
        // The rule lost after all: what was measured with it counts for nothing.
        let work = calls.progress.users.get_mut(&4).unwrap();
        let rule = work.blocks.get_mut("pass_rule").unwrap();
        (rule.first, rule.second) = (rule.before.clone(), rule.after.clone());
        let verdicts = calls.progress.verdicts(4, false);
        assert!(!matches!(verdicts["eight_rows_quad8"], Verdict::Faster(_)));
        let (_, on, open) = calls.call(&gains, 500, None);
        assert!(on.is_empty() && open.is_none(), "{on:?} {open:?}");
    }

    /// Verdicts are made in the order of the list, so what a switch stands on has to come before
    /// it, whatever a call asks for.
    #[test]
    fn what_a_switch_stands_on_comes_before_it() {
        for users in [1, 2, 4, 8] {
            for (quick, rounding) in [(false, false), (false, true), (true, false), (true, true)] {
                let list = candidates(users, quick, rounding, &|s| rules::possible(s, users));
                let place = |n: &str| list.iter().position(|s| s.name == n);
                for (i, s) in list.iter().enumerate() {
                    for u in rules::here(s, users).upon {
                        let what = format!("{users} users, {quick}, {rounding}: {} on {u}", s.name);
                        let known = rules::find(u).unwrap();
                        match place(u) {
                            Some(p) => assert!(p < i, "{what}"),
                            None => assert!(
                                quick && !known.quick || !rules::possible(known, users),
                                "{what}"
                            ),
                        }
                    }
                }
            }
        }
    }

    /// The other value of `eight_rows` wins, alone or as the better one: what stands on it is
    /// measured on top of it, and its gain is still there in the calls after that.
    #[test]
    fn a_gain_on_top_of_a_late_winner_stays() {
        let beneath = "pass_rule+eight_rows_quad4";
        let on = ["pass_rule", "eight_rows_quad4", "gdp_waves_users"];
        for quad8 in [0.0, 3.0] {
            let gains = [
                ("pass_rule", 5.0),
                ("eight_rows_quad8", quad8),
                ("eight_rows_quad4", 6.0),
                ("gdp_waves_users", 4.0),
            ];
            let mut calls = Calls::new(4, 600);
            // Of each call: on top of what it was measured, whether it is faster, and the rest.
            let seen = [1, 2, 3].map(|_| {
                let (done, now, open) = calls.call(&gains, 500, None);
                let of: Vec<String> = upon(&done, "gdp_waves_users")
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                let verdict = calls.progress.verdicts(4, false)["gdp_waves_users"].text();
                (of.join(", "), verdict, now, open)
            });
            let want = |of: &str| {
                (
                    of.to_owned(),
                    "faster by 3.8 %".to_owned(),
                    on.to_vec(),
                    None,
                )
            };
            assert_eq!(seen, [want(beneath), want(""), want("")]);
            // A state from before, in which it was measured too early.
            let work = calls.progress.users.get_mut(&4).unwrap();
            let block = work.blocks.get_mut("gdp_waves_users").unwrap();
            block.upon = vec!["pass_rule".into()];
            let done = calls.call(&gains, 500, None).0;
            assert_eq!(upon(&done, "gdp_waves_users"), [beneath]);
            let verdict = &calls.progress.verdicts(4, false)["gdp_waves_users"];
            assert!(matches!(verdict, Verdict::Faster(_)), "{verdict:?}");
        }
    }

    /// A wide switch that ended the program is left out, and the others go on.
    #[test]
    fn a_wide_switch_that_ended_the_program_is_left_out() {
        let gains = [("pass_rule", 5.0)];
        let mut calls = Calls::new(4, 600);
        let (done, ..) = calls.call(&gains, 500, Some("eight_rows_quad8"));
        assert_eq!(done.last().unwrap().0, "eight_rows_quad8");
        let (done, _, open) = calls.call(&gains, 500, Some("eight_rows_quad8"));
        assert!(upon(&done, "eight_rows_quad8").is_empty() && open.is_none());
        assert_eq!(upon(&done, "eight_rows_quad4"), ["pass_rule"]);
    }

    /// Without the rule the kernels for its passes do nothing, so they go with it.
    #[test]
    fn what_needs_the_rule_goes_with_it() {
        let names = [
            "join_prompts",
            "pass_rule",
            "eight_rows_quad8",
            "attn_fetch_users",
        ];
        let without = |users, goes| rules::without(&names, goes, users);
        assert_eq!(
            without(4, "pass_rule"),
            ["join_prompts", "attn_fetch_users"]
        );
        assert_eq!(without(8, "pass_rule").len(), 3);
        assert_eq!(without(4, "join_prompts").len(), 3);
        let mut calls = Calls::new(4, 600);
        calls.clash = ["join_prompts", "pass_rule"];
        let gains = [
            ("join_prompts", 6.0),
            ("pass_rule", 2.5),
            ("eight_rows_quad8", 4.0),
        ];
        let (done, on, _) = calls.call(&gains, 500, None);
        assert_eq!(on, ["join_prompts"], "{done:?}");
        assert!(!done.iter().any(|d| d.0 == "join_prompts+eight_rows_quad8"));
    }

    /// The rule learns in a round of its own, in every reading of a measurement with it, and that
    /// round is in none of the numbers.
    #[test]
    fn learning_the_times_is_not_measured() {
        let (done, ..) = Calls::new(4, 600).call(&[("pass_rule", 5.0)], 500, None);
        for (name, upon, task) in &done {
            let rule = name.contains("pass_rule") || upon.contains("pass_rule");
            assert_eq!(*task == Task::ByCost, rule, "{name}");
        }
        assert!(task_of_all(4, &["pass_rule", "join_prompts"]) == Task::ByCost);
        assert!(task_of_all(4, &["join_prompts"]) == Task::Together);
        // Eight users as before.
        assert!(task_of_all(8, &["pass_rule"]) == Task::Together);
        let bucket = |rows, passes, seconds| moe_engine::PassBucket {
            rows,
            passes,
            seconds,
        };
        let learnt = [bucket(4, 40, 4.0), bucket(8, 30, 9.0)];
        let all = [bucket(3, 2, 0.05), bucket(4, 140, 6.6), bucket(8, 30, 9.0)];
        let rows = passes(&all, &learnt);
        assert_eq!(rows, [(3, (2, 25.0)), (4, (100, 26.0))].into());
        assert_eq!(passes(&all, &[])[&8], (30, 300.0));
    }

    /// The time that is said counts the readings that are taken, and says what may follow.
    #[test]
    fn a_call_says_that_more_may_follow() {
        let list = chosen(4, false, false);
        let text = outlook(4, &list, 45, false);
        assert!(text.contains("45 minutes are enough"), "{text}");
        assert!(
            text.contains("If pass_rule wins") && text.contains("eight_rows_quad8"),
            "{text}"
        );
        assert!(!outlook(8, &chosen(8, false, false), 45, false).contains("If pass_rule"));
        let more = seconds_of(Task::ByCost, 4) - seconds_of(Task::Together, 4);
        assert!((2.0..8.0).contains(&more), "{more}");
    }

    /// The less likely of the two words counts, and one that is not in the list is far away.
    #[test]
    fn the_distance_of_two_words() {
        let list = [(5, -0.5), (9, -0.75), (7, -3.0)];
        assert_eq!(distance(&list, [5, 9]), 0.25);
        assert_eq!(distance(&list, [9, 7]), 2.5);
        assert_eq!(distance(&list, [5, 8]), NOT_LISTED);
        assert_eq!(distance(&[], [1, 2]), NOT_LISTED);
    }

    #[test]
    fn a_state_of_an_earlier_version_can_be_read() {
        let old = r#"{"checks":{},"users":{"1":{"blocks":{},"left_out":{},"trying":null,
            "together":null,"not_together":["join+moe_up"]}}}"#;
        let p: Progress = serde_json::from_str(old).unwrap();
        assert_eq!(p.users[&1].not_together, ["join+moe_up"]);
        assert!(p.users[&1].small.is_none());
    }

    /// A state from before the rows were counted says nothing about wide passes: what it has of
    /// writing is measured again, and nobody reads that the passes were too few.
    #[test]
    fn measurements_without_rows_are_taken_again() {
        let gains = [("pass_rule", 5.0), ("eight_rows_quad8", 4.0)];
        let mut calls = Calls::new(4, 600);
        let (first, on, _) = calls.call(&gains, 500, None);
        let (dir, key) = (calls.scratch.0.clone(), Key::sample());
        let strip = |b: &mut Block| {
            for r in [&mut b.before, &mut b.first, &mut b.second, &mut b.after] {
                r.rows.clear();
            }
        };
        let work = calls.progress.users.get_mut(&4).unwrap();
        work.left_out.insert("mtp_context".into(), "why".into());
        let whole = work.blocks["join_prompts"].clone();
        work.blocks.values_mut().for_each(strip);
        work.blocks.insert("join_prompts".into(), whole.clone());
        work.together.iter_mut().for_each(|(_, b)| strip(b));
        assert!(work.together.is_some());
        // Passes that read prompts have no such rows, and `--long` counts none.
        let mut bare = whole.clone();
        strip(&mut bare);
        let one = calls.progress.users.entry(1).or_default();
        for n in ["gdp_beside", "join"] {
            one.blocks.insert(n.into(), bare.clone());
        }
        one.small = Some(("join+moe_up".into(), bare.clone()));
        one.long.insert(250_000, bare.clone());
        calls.progress.save(&dir, &key).unwrap();

        calls.progress = Progress::open(&dir, &key);
        let one = &calls.progress.users[&1];
        assert_eq!(one.blocks.keys().collect::<Vec<_>>(), ["gdp_beside"]);
        assert!(one.small.is_none() && one.long.len() == 1);
        let work = &calls.progress.users[&4];
        assert_eq!(work.blocks, [("join_prompts".to_owned(), whole)].into());
        assert!(work.together.is_none() && work.left_out.len() == 1);
        for (name, verdict) in calls.progress.verdicts(4, false) {
            assert!(!verdict.text().contains("too few"), "{name}: {verdict:?}");
        }
        let (again, now, open) = calls.call(&gains, 500, None);
        assert_eq!((now, open), (on, None));
        assert_eq!(again.len(), first.len() - 2, "{again:?}");
        assert_eq!(upon(&again, "eight_rows_quad8"), ["pass_rule"]);
    }

    #[test]
    fn what_ended_the_program_is_not_tried_again() {
        let dir = std::env::temp_dir().join(format!("moe-tune-{}", std::process::id()));
        let key = Key::sample();
        assert_eq!(Progress::open(&dir, &key), Progress::default());
        let mut p = Progress::default();
        let work = p.users.entry(1).or_default();
        work.trying = Some(vec!["join".into()]);
        p.save(&dir, &key).unwrap();
        let mut back = Progress::open(&dir, &key);
        assert_eq!(back, p);
        let work = back.users.get_mut(&1).unwrap();
        assert!(work.after_a_crash(false).unwrap().contains("join ended"));
        assert!(work.left_out.contains_key("join"));
        assert_eq!(work.after_a_crash(false), None);
        work.trying = Some(vec!["join".into(), "moe_up".into()]);
        work.after_a_crash(false);
        assert_eq!(work.not_together, ["join+moe_up"]);
        // Half a file counts as none, but nobody writes over it.
        std::fs::write(Progress::file(&dir, &key), "{\"users\":").unwrap();
        assert_eq!(Progress::open(&dir, &key), Progress::default());
        Progress::default().save(&dir, &key).unwrap();
        let kept = Progress::file(&dir, &key).with_extension("damaged");
        assert_eq!(std::fs::read_to_string(kept).unwrap(), "{\"users\":");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Somebody who ends the program with a second signal, or a service manager that does not
    /// wait, says nothing against the switch. But one that hangs is not tried for ever.
    #[test]
    fn a_signal_locks_nothing_the_first_time() {
        for names in [
            vec!["join".to_owned()],
            vec!["join".into(), "moe_up".into()],
        ] {
            let mut work = Work {
                trying: Some(names.clone()),
                ..Work::default()
            };
            assert!(work.after_a_crash(true).unwrap().contains("again"));
            assert!(work.left_out.is_empty() && work.not_together.is_empty());
            let text = serde_json::to_string(&work).unwrap();
            let mut work: Work = serde_json::from_str(&text).unwrap();
            work.trying = Some(names);
            work.after_a_crash(true);
            assert_eq!(work.left_out.len() + work.not_together.len(), 1);
        }
        let scratch = crate::kernels::Scratch::new("moe-tune-asked");
        let key = Key::sample();
        assert!(!Progress::was_asked(&scratch.0, &key));
        std::fs::create_dir_all(&scratch.0).unwrap();
        std::fs::write(Progress::asked(&scratch.0, &key), "").unwrap();
        assert!(Progress::was_asked(&scratch.0, &key) && !Progress::was_asked(&scratch.0, &key));
    }

    /// A later winner and no time for all of them: what was good together stays on.
    #[test]
    fn a_short_call_does_not_take_back_a_set() {
        let set = ["pass_rule", "eight_rows_quad8"];
        let gains = [("pass_rule", 5.0), (set[1], 4.0), ("mtp_context", 4.0)];
        let mut calls = Calls::new(4, 600);
        assert_eq!(calls.call(&gains[..2], 500, None).1, set);
        let work = calls.progress.users.get_mut(&4).unwrap();
        work.blocks.remove("mtp_context");
        calls.minutes = 5;
        let (done, on, _) = calls.call(&gains, 500, None);
        assert_eq!(done.len(), 1, "{done:?}");
        assert_eq!(on, set);
        calls.minutes = 600;
        assert_eq!(calls.call(&gains, 500, None).1.len(), 3);
    }

    /// What was measured with another power setting does not get into the file of this one, and
    /// the switch is not locked for it.
    #[test]
    fn another_power_setting_ends_the_run() {
        let mut calls = Calls::new(4, 600);
        calls.power_until = 2;
        let (done, on, _) = calls.call(&[("pass_rule", 5.0)], 500, None);
        assert_eq!((done.len(), on.len()), (3, 0));
        let work = &calls.progress.users[&4];
        assert!(work.blocks.len() == 2 && work.trying.is_none() && work.left_out.is_empty());
    }

    /// With `--repeat` every winner is measured twice, in this call or the next, and never more.
    #[test]
    fn winners_are_measured_again_once() {
        let gains = [("pass_rule", 5.0), ("eight_rows_quad8", 4.0)];
        for minutes in [600, 13] {
            let mut calls = Calls::new(4, minutes);
            calls.repeat = true;
            let (mut all, mut last) = (Vec::new(), Vec::new());
            for _ in 0..20 {
                let (done, on, _) = calls.call(&gains, 500, None);
                last = on;
                if done.is_empty() {
                    break;
                }
                all.extend(done);
            }
            assert_eq!(last, ["pass_rule", "eight_rows_quad8"]);
            assert_eq!(upon(&all, "pass_rule"), ["", ""], "{all:?}");
            assert_eq!(upon(&all, "eight_rows_quad8"), ["pass_rule"; 2]);
            assert_eq!(upon(&all, "mtp_context"), [""]);
            let set = all.iter().filter(|d| d.0.contains('+'));
            assert_eq!(set.count(), 1);
        }
    }

    /// Conversations on disk go on only with prompts read by the same sums. The kernels that write
    /// and the long chains are told apart elsewhere.
    #[test]
    fn saved_conversations_know_what_rounded_their_prompts() {
        let line = backend_args(1, None).unwrap();
        let of = |names: &[&str]| crate::serve::prompts_of(&with(&line, &line, names).unwrap());
        assert_eq!(of(&[]), "");
        let mut seen = BTreeSet::new();
        for s in rules::SWITCHES {
            if for_prompts(s) {
                assert_eq!(s.rounds, !of(&[s.name]).is_empty(), "{}", s.name);
                assert!(!s.rounds || seen.insert(of(&[s.name])), "{}", s.name);
            }
        }
        assert_eq!(seen.len(), 6);
        assert!(seen.insert(of(&["half_gdp", "half_streams"])));
    }

    /// What the profile refuses, and two values of one setting, must be known to the rules: the
    /// winners are switched on at once.
    #[test]
    fn two_winners_can_be_on_together_or_are_known_not_to() {
        let line = backend_args(1, None).unwrap();
        for (i, a) in rules::SWITCHES.iter().enumerate() {
            for b in &rules::SWITCHES[i + 1..] {
                let two_values = match (a.set, b.set) {
                    (Set::Write(k, v), Set::Write(l, w)) => k == l && v != w,
                    (Set::PrefillRows(k, v), Set::PrefillRows(l, w)) => k == l && v != w,
                    _ => false,
                };
                // One of them is the other and more, for the same number of users.
                let part_of = |a: &Switch, b: &Switch| {
                    matches!((a.set, b.set), (Set::Writes(l), Set::Write(k, v)) if l.contains(&(k, v)))
                        && (a.part == Part::Together) == (b.part == Part::Together)
                };
                let refused = with(&line, &line, &[a.name, b.name]).is_err();
                assert_eq!(
                    refused || two_values || part_of(a, b) || part_of(b, a),
                    rules::exclude_each_other(a.name, b.name),
                    "{} and {}",
                    a.name,
                    b.name
                );
            }
        }
    }

    #[test]
    fn the_settings_of_every_switch_can_be_made() {
        let line = backend_args(1, None).unwrap();
        for s in rules::SWITCHES {
            let args = with(&line, &line, &[s.name]).unwrap();
            assert!(
                model::vulkan_options(&args, CONTEXT)
                    .unwrap()
                    .kernels
                    .is_some()
            );
        }
        assert!(backend_args(3, None).is_err());
    }
}
