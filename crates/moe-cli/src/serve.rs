//! `moe serve`: the HTTP server on top of the engine.

use std::path::PathBuf;
use std::sync::Arc;

use moe_server::{ChatCodec, Config, Server, TekkenCodec};
use serde_json::json;

use crate::model;

/// `MOE_*` variables read here or by the test tooling, not by the server itself.
const OWN_VARIABLES: &[&str] = &[
    "MOE_DRAFT",
    "MOE_VK_MAX_ABORT_S",
    "MOE_TINY_MODEL_DIR",
    "MOE_TINY_X32_MODEL_DIR",
    "MOE_REQUIRE_MODELS",
];

/// Conversations on disk. Without a directory nothing of a conversation is ever written.
#[derive(Clone, clap::Args)]
struct DiskArgs {
    /// Write finished conversations to this directory when nothing else is to do, and take
    /// them back from there when their memory was needed: seconds instead of minutes of
    /// reading. The files are encrypted and readable by you only. Needs --grow-context.
    #[arg(long, value_name = "DIR", requires = "grow_context")]
    disk_dir: Option<PathBuf>,
    /// How long the files are of use. `run`: until the server stops; the key is never
    /// written, and the next start removes the files. `restarts`: over restarts; the key lies
    /// in the directory, so whoever can read your files can read the conversations.
    #[arg(long, value_name = "KEEP", default_value = "run", value_parser = ["run", "restarts"], requires = "disk_dir")]
    disk_keep: String,
    /// Most bytes on disk (suffix K, M, G, T). Files of another version or driver go first, then
    /// what was used longest ago.
    #[arg(long, value_name = "BYTES", value_parser = model::parse_bytes, default_value = "100G", requires = "disk_dir")]
    disk_bytes: u64,
    /// Most bytes written per day (UTC), to spare the disk; above it nothing more is written
    /// until the next day.
    #[arg(long, value_name = "BYTES", value_parser = model::parse_bytes, default_value = "200G", requires = "disk_dir")]
    disk_bytes_per_day: u64,
    /// Bytes of that disk that stay free for everything else (suffix K, M, G, T). If less would be
    /// left nothing more is written, whoever filled it, until there is room again. 0: not looked at.
    #[arg(long, value_name = "BYTES", value_parser = model::parse_bytes, default_value = "0", requires = "disk_dir")]
    disk_keep_free: u64,
    /// Conversations with fewer tokens are read again instead.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1024..), default_value_t = 8192, requires = "disk_dir")]
    disk_min_tokens: u32,
    /// With --disk-keep restarts: seconds after the signal to stop in which conversations that are
    /// not on disk yet are still written, those first that save most reading. Give the server
    /// longer than that before it is killed (`docker stop` waits 10 s). 0: none.
    #[arg(long, value_name = "SECONDS", value_parser = clap::value_parser!(u32).range(..=3600), default_value_t = 7, requires = "disk_dir")]
    save_on_stop: u32,
    /// `on`: while all --users write, the conversation of the request that is next comes back from
    /// disk already, if there is memory for it beside the others. The order stays, and the answers
    /// are the same. `off` (default): it is fetched when it is its turn, and that place waits.
    #[arg(long, default_value = "off", value_parser = ["on", "off"], requires = "disk_dir")]
    fetch_ahead: String,
}

impl DiskArgs {
    /// The directory and its limits.
    fn shelf(&self, origin: String) -> Option<moe_engine::shelf::ShelfConfig> {
        use moe_engine::shelf::{Keep, ShelfConfig};
        Some(ShelfConfig {
            dir: self.disk_dir.clone()?,
            keep: if self.disk_keep == "restarts" {
                Keep::Restarts
            } else {
                Keep::Run
            },
            max_bytes: self.disk_bytes,
            max_bytes_per_day: self.disk_bytes_per_day,
            keep_free: self.disk_keep_free,
            page: 1,
            origin,
        })
    }

    /// Whether the directory can be used, if there is one.
    fn check(&self) -> Result<(), String> {
        self.shelf(String::new()).map_or(Ok(()), |shelf| {
            moe_engine::shelf::Shelf::check_dir(&shelf).map_err(|e| format!("--disk-dir: {e}"))
        })
    }

    /// The options for the engine. The directory is looked at once more, so that one that cannot
    /// be used is an error before anything is served.
    fn options(&self, origin: String) -> Result<Option<moe_engine::DiskOptions>, String> {
        self.check()?;
        let Some(shelf) = self.shelf(origin) else {
            return Ok(None);
        };
        Ok(Some(moe_engine::DiskOptions {
            shelf,
            min_tokens: self.disk_min_tokens as usize,
            rest: DISK_REST,
            under_way: moe_engine::UnderWay::default(),
        }))
    }
}

/// How long a conversation rests before it is written although its memory is not needed. Agents go
/// on within seconds, and every state written before that is 32 MB for nothing.
const DISK_REST: std::time::Duration = std::time::Duration::from_secs(120);

/// What a person with several agents was counted to need (a client's log of three and a half busy
/// days, numbers only): conversations in use within an hour, and how often a day the length of one
/// is read and written.
const KEPT_PER_USER: u64 = 10;
const LENGTHS_PER_DAY: u64 = 60;

/// `bytes` in whole GB or TB, rounded up, as the options take them.
fn round_up(bytes: u64) -> String {
    let gb = bytes.div_ceil(1_000_000_000).next_multiple_of(10);
    if gb >= 1000 {
        format!("{}T", gb.div_ceil(1000))
    } else {
        format!("{gb}G")
    }
}

/// A line for the start log about the limits of `--disk-dir`: what they are enough for with
/// conversations of `context` tokens at `per_token` bytes. All of it is computed. The second value:
/// whether a limit is tight.
fn disk_message(
    max_bytes: u64,
    per_day: u64,
    users: u32,
    context: u32,
    per_token: u64,
) -> (serde_json::Value, bool) {
    let each = (u64::from(context) * per_token).max(1);
    let users = u64::from(users.max(1));
    let (space, day) = (KEPT_PER_USER * users * each, LENGTHS_PER_DAY * users * each);
    let (kept, written) = (max_bytes / each, per_day / each);
    let gb = |b: u64| b.div_ceil(1_000_000_000);
    let mut text = format!(
        "A conversation of {context} tokens takes {} GB on disk. --disk-bytes holds {kept} of them, \
         --disk-bytes-per-day is enough to write {written} a day (computed).",
        gb(each)
    );
    let mut options = Vec::new();
    if max_bytes < space {
        options.push(format!("--disk-bytes {}", round_up(space)));
    }
    if per_day < day {
        options.push(format!("--disk-bytes-per-day {}", round_up(day)));
    }
    if !options.is_empty() {
        let who = match users {
            1 => "one user goes".to_owned(),
            n => format!("each of {n} users goes"),
        };
        text.push_str(&format!(
            " That is tight if {who} back and forth between \
             {KEPT_PER_USER} conversations of this length all day: what finds no room is read again \
             from its text, which takes minutes. For that use {}. A hard disk is fast enough for it \
             (computed, not measured) and does not wear out by writing as an SSD does.",
            options.join(" ")
        ));
    }
    let line = json!({"event": "disk_room", "bytes_each": each, "conversations": kept,
        "written_per_day": written, "tokens": context, "users": users, "message": text});
    (line, !options.is_empty())
}

/// How prompts are read, for [`disk_origin`]: rows read with the original weights, or with kernels
/// that round differently, never go on with others. The kernels that write are in the plan.
pub(crate) fn prompts_of(args: &model::BackendArgs) -> String {
    let mut out = String::new();
    if args.prompt_weights == model::PromptWeights::Original {
        out.push_str("\nprompts: original weights");
    }
    for name in args.profile.iter().flat_map(|p| p.rounding_prompts()) {
        out.push_str("\nprompts: ");
        out.push_str(&name);
    }
    out
}

/// The weights in use, for [`disk_origin`]: every bit of a packed matrix follows from its recipe
/// and the weight files.
fn weights_of(args: &model::BackendArgs) -> String {
    match &args.packed {
        Some(p) => format!("\n{}", p.recipe.hash()),
        // A file can be edited under its name.
        None if args.tier.ends_with(".json") => match model::recipe(&args.tier) {
            Ok(recipe) => format!("\n{:?}", recipe.map(|r| r.hash())),
            Err(e) => format!("\n{e}"),
        },
        None => format!("\n{}", args.tier),
    }
}

/// The way of long chains in answers, for [`disk_origin`]: with `--copy-blocks` they are computed
/// on the path of prompts, which rounds differently.
fn chains_of(args: &model::BackendArgs) -> &'static str {
    if model::copy_blocks(args) {
        "\nanswers: long chains as prompts"
    } else {
        ""
    }
}

/// The driver, for [`disk_origin`]: it makes the machine code of the kernels, so another build can
/// round differently. A conversation saved without this line (before 0.2.3) counts as one of
/// another driver.
pub(crate) fn driver_of(backend: &model::AnyBackend) -> String {
    match backend {
        model::AnyBackend::Reference(_) => driver_line(None),
        model::AnyBackend::Vulkan(vk) => driver_line(Some(&vk.gpu().caps().driver())),
    }
}

fn driver_line(driver: Option<&moe_vk::drivers::Driver>) -> String {
    match driver {
        Some(driver) => format!("\ndriver: {driver}"),
        None => "\ndriver: none".into(),
    }
}

/// What the rows of a conversation depend on besides its tokens: this version, the weight
/// files, the kernels and how they are used.
fn disk_origin(
    model: &std::path::Path,
    plan: Option<&serde_json::Value>,
) -> Result<String, String> {
    let mut files: Vec<String> = std::fs::read_dir(model)
        .and_then(|list| {
            list.map(|f| {
                let f = f?;
                let bytes = std::fs::metadata(f.path())?.len();
                Ok(format!("{} {bytes}", f.file_name().to_string_lossy()))
            })
            .collect()
        })
        .map_err(|e| format!("{}: {e}", model.display()))?;
    files.sort();
    let part = |name: &str| plan.map(|p| p[name].to_string()).unwrap_or_default();
    Ok(format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        env!("CARGO_PKG_VERSION"),
        files.join("\n"),
        model::identity(model)?,
        part("kernels"),
        part("profile_startup"),
        crate::profile::KEYS
    ))
}

/// Arguments of `moe serve`.
#[derive(Clone, clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// Name the model is served under; default: the name of the directory.
    #[arg(long)]
    model_id: Option<String>,
    #[command(flatten)]
    pub(crate) backend: model::BackendArgs,
    #[command(flatten)]
    disk: DiskArgs,
    /// Upper limit of the memory held for finished conversations kept for prefix reuse
    /// (bytes, or with a suffix K, M, G, T; 0: no limit). Default: half of the free memory
    /// where the backend keeps them (device memory after loading on Vulkan, available host
    /// memory on the reference), named in the log.
    #[arg(long, value_parser = model::parse_bytes)]
    max_held_bytes: Option<u64>,
    /// Hold at most this many finished conversations. They stay until their place is needed,
    /// the one used longest ago goes first, and no time ends one. An answer has the tokens of
    /// a cold read whatever is reused. Default with --device-profile: as many as fit the
    /// memory plan and the free memory of the machine; without a profile: off.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=i64::from(model::MAX_HELD)))]
    hold: Option<u32>,
    /// Open the server as soon as conversations of up to this many tokens are proven on the
    /// device. Longer ones are proven when no request is there; a request that needs one
    /// waits for it, and so do the others meanwhile. `/health` says how far the server is
    /// (`ready_up_to_tokens`). Needs --device-profile; with --grow-context only 24576 goes.
    /// Default: everything is proven before the server opens.
    #[arg(long, value_name = "TOKENS")]
    open_at: Option<u32>,
    /// If the memory of the machine runs out, let the system end this server before other
    /// programs. Linux does not count GPU memory, so it would end something else.
    #[arg(long, value_name = "WHEN", default_value = "on", value_parser = ["on", "off"])]
    oom_first: String,
    /// With --hold: host memory for conversations that leave the device (bytes, or with a
    /// suffix K, M, G, T; 0: none). A later prompt takes them back without reading.
    #[arg(long, value_parser = model::parse_bytes, default_value = "0")]
    park_bytes: u64,
    /// With --hold: milliseconds without a request before a finished answer is read again as a
    /// prompt, so that a later turn finds it read. A very large number: never.
    #[arg(long, default_value_t = 300)]
    reread_after_ms: u64,
    /// Read the beginning of chats before the server opens, so that the first chat with it
    /// does not wait: a text file is a system prompt, a `.json` file the body of a chat
    /// request with `messages`, `tools` and `reasoning_effort`. It must be what the client
    /// sends, to the letter. The start takes as long as reading it; the answers are the same.
    /// May be given up to eight times. Needs room for finished conversations.
    #[arg(long, value_name = "FILE")]
    read_first: Vec<PathBuf>,
    /// Reuse what was read only for requests with the same `prompt_cache_key` (or `user`), so
    /// that nobody learns from `cached_tokens` or from the time to the first word what others
    /// have asked. A request without a key reads its whole prompt every time. What --read-first
    /// reads is shared by all. Keys must be hard to guess. Off: every common beginning is shared.
    /// Not with --vision.
    #[arg(long)]
    separate_keys: bool,
    /// With --device-profile radeon-8060s: switch on what `moe tune` found faster on this
    /// machine. Results of another device, driver, version of moe or power setting are not
    /// used, and the log says so.
    #[arg(long)]
    tuned: bool,
    /// `on`: switches that no device has measured yet, but that keep every token and need no kernel
    /// the built-in profile does not use anyway: `--join-prompts 8` and `draft_group` = `kept`
    /// (docs/device-profile.md). How much faster they are is calculated only, and the first of
    /// several answers that are asked for at once begins later. Results of `--tuned` and options you name win. `off` (default): the
    /// profile as it is.
    #[arg(long, value_parser = ["on", "off"])]
    pub(crate) ready_switches: Option<String>,
    /// Print the memory plan of the Vulkan backend for these settings (weights and the
    /// estimated runtime buffers, from the headers alone) as JSON and exit without loading.
    #[arg(long)]
    plan_only: bool,
    /// Optional new file for submission details. Safety checks always run.
    #[arg(long)]
    submission_trace: Option<PathBuf>,
    /// Where drafts come from: `all`, `mtp` (the draft head of the model, no lookup in the
    /// context) or `lookup` (the lookup). A `prediction` in a request is used with each of them.
    /// The answers are the same; a benchmark of plain writing needs `mtp`.
    #[arg(long, default_value = "all", value_parser = ["all", "mtp", "lookup"])]
    draft_sources: String,
    /// Draft policy: off, gate, all, or a depth.
    #[arg(long)]
    draft: Option<String>,
    /// How several writing users share a pass: `count` (default) by their number: up to two
    /// with a draft each, three with one draft in turn, from four on without drafts, up to six
    /// with at most four per pass in turn, from seven on all in one pass. `limits`: by
    /// `--pass-users` and `--draft-users`. `cost`: by the pass times measured so far, a draft
    /// only where it pays. `pass_rule` in all requests at once overrides it.
    #[arg(long, value_parser = ["count", "limits", "cost"])]
    pass_rule: Option<String>,
    /// With `--pass-rule cost`: try passes of all writing users now and then, even where the times
    /// known so far speak for fewer. Only the full width is retried after a slowdown. At most
    /// one pass in 16, at most 16 per width, none while a prompt waits or is read. Off by default. The
    /// measured times decide, so users may write in wider passes than without it. With
    /// `--copy-blocks`, changes in scheduling can change individual tokens.
    #[arg(long)]
    probe_widths: bool,
    /// With `--pass-rule cost`, while two to four users write: compute drafts now and then even
    /// where the times known so far speak against them, and decide for all users together who
    /// drafts. Otherwise a starting estimate that is too high can keep drafts out until the
    /// restart. First after four passes, then at most one in 16, none while a prompt of one of the
    /// `--users` waits or is read. One whose drafts are seldom right can write slower than without
    /// drafts. Off by default. With `--copy-blocks`, changes in scheduling can change individual tokens.
    #[arg(long)]
    probe_drafts: bool,
    /// Rule `limits`: most writing users with whom drafts are computed (default 1); with
    /// more, every user gets one row per pass. All drafting users get the same depth, as far
    /// as eight rows allow. A request overrides it with `draft: true` or `false`.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=4))]
    draft_users: Option<u32>,
    /// Rule `limits`: most users in one write pass (default 4); with more, they take turns.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8))]
    pass_users: Option<u32>,
    /// Seconds after which an answer that is still being written gets a token in every pass
    /// (default 0: never), so that a client with a time limit gets a long answer while others
    /// write. With more than four writing users the others get about a fifth less meanwhile.
    #[arg(long, value_name = "SECONDS")]
    long_answer_after: Option<u32>,
    /// Milliseconds the writing users wait at most while prompts are read, before everybody
    /// gets a token (default 200). More: a shorter time to the first token for those who
    /// wait, longer gaps for those who write. While a prompt above 2,048 tokens is read it is
    /// half of that. 0: one submission of the prompt, then one pass.
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=2000))]
    read_pause_ms: Option<u32>,
    /// Read up to this many prompts together that wait at the same time and have at most 1,024
    /// tokens left to read (default 1: one after the other). They get their first tokens
    /// together: later than the first one or two would alone, much earlier than the last. The
    /// tokens are the same. When nothing runs, a request waits 4 ms for others.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8))]
    join_prompts: Option<u32>,
    /// `on`: when nobody writes yet and several prompts wait, the first one that is read gets its
    /// first token at once, before the next prompt is read. That one waits for one pass more.
    /// While somebody writes, or a request with `--priority` waits, nothing changes. The tokens
    /// are the same. `off` (default): up to `--read-pause-ms` of the next prompts are read before.
    #[arg(long, default_value = "off", value_parser = ["on", "off"])]
    first_token_first: String,
    /// What a request with `service_tier: "flex"` means: `off` (default): nothing, the field is
    /// ignored. `auto`: nobody waits for its answer, for example the summary a client prepares
    /// while its user goes on; it runs beside the others and gives way to them. The answers
    /// are the same either way.
    #[arg(long, default_value = "off", value_parser = ["off", "auto"])]
    background: String,
    /// With several users: a long prompt lets requests pass that have at most a quarter of its
    /// tokens left to read, so that nobody waits minutes for one that reads hundreds of thousands
    /// of tokens. It stops at the end of a chunk, goes on from there, and ends about a fifth
    /// later. The answers are the same. `off`: one prompt after the other, to the end.
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    read_in_turns: String,
    /// Whose answer begins sooner while others write: `off` (default): nobody's. `asked`: requests
    /// with `service_tier: "priority"` (or `"fast"`), for the one a person waits for beside agents.
    /// `auto`: these, and short conversations beside one of 100,000 tokens or more. It counts for
    /// the first 1,000 tokens, thinking included; the others go on, a little slower. The answers
    /// are the same either way.
    #[arg(long, default_value = "off", value_parser = ["off", "asked", "auto"])]
    priority: String,
    /// Copy files with line numbers also without them: where a message of the user or the result
    /// of a tool has at least four lines `12| text`, `12|text`, `12: text`, `12<tab>text` or
    /// `12→text` that count up, an answer that writes the file again finds it as plain text and
    /// within JSON. A message that is JSON as a whole is looked through, JSON in the middle of other
    /// text is not. Without `--copy-blocks` the answers are the same as without the switch and with
    /// otherwise the same settings. Goes together with `--copy-blocks`: then long passages of such a
    /// file are checked in blocks too, and since blocks round differently, single tokens can differ
    /// from those with `--copy-blocks` alone. Needs copied rows and drafts (not `--draft off`).
    #[arg(long)]
    copy_numbered: bool,
    /// `on`: a chat model opens its reasoning with a marker nobody sees. Expect it, and check it in
    /// the first writing pass together with what comes behind it: the first visible text comes a
    /// pass sooner, and beside prompts that wait also up to `--read-pause-ms`. Where the answer
    /// begins otherwise it costs one row. The tokens are the same, except that with
    /// `--copy-blocks` changes in scheduling can change individual ones. Needs drafts (not
    /// `--draft off`). `off` (default): nothing is expected.
    #[arg(long, default_value = "off", value_parser = ["on", "off"])]
    expect_reasoning: String,
    /// With --vision: longest side a picture is read with, in pixels (default 1540, the most the
    /// model takes). A photo of 4032 x 3024 takes 2352 tokens at 1540 and 1064 at 1024, and the
    /// encoder about a third of the time; small print may become unreadable.
    #[arg(long, value_name = "PIXELS", requires = "vision",
          value_parser = clap::value_parser!(u32).range(28..=1540))]
    vision_side: Option<u32>,
    /// TCP port to bind on the configured host.
    #[arg(long)]
    port: Option<u16>,
}

/// Largest request body with `--vision`: a chat sends all its pictures with every turn.
const PICTURE_BODY_BYTES: usize = 128 << 20;

/// Leaves out the draft sources `--draft-sources` does not name.
fn choose_sources(config: &mut moe_engine::EngineConfig, sources: &str) {
    config.mtp = config.mtp && sources != "lookup";
    config.lookup = config.lookup && sources != "mtp";
}

/// Which signal asked the server to stop.
#[derive(Clone, Copy)]
pub(crate) enum Signal {
    Interrupt,
    Terminate,
}

impl Signal {
    fn name(self) -> &'static str {
        match self {
            Signal::Interrupt => "SIGINT",
            Signal::Terminate => "SIGTERM",
        }
    }
}

/// Completes on SIGINT or SIGTERM.
pub(crate) async fn signal() -> Signal {
    let interrupt = async {
        let _ = tokio::signal::ctrl_c().await;
        Signal::Interrupt
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    signal = interrupt => signal,
                    _ = terminate.recv() => Signal::Terminate,
                }
            }
            Err(_) => interrupt.await,
        }
    }
    #[cfg(not(unix))]
    interrupt.await
}

fn log(line: &serde_json::Value) {
    eprintln!("{line}");
}

impl Args {
    pub(crate) fn model(&self) -> &std::path::Path {
        &self.model
    }

    fn shares_passes(&self) -> bool {
        self.sharing() != Sharing::default()
    }

    pub(crate) fn sharing(&self) -> Sharing {
        Sharing {
            pass_rule: self.pass_rule.clone(),
            probe_widths: self.probe_widths,
            probe_drafts: self.probe_drafts,
            pass_users: self.pass_users,
            draft_users: self.draft_users,
            read_pause_ms: self.read_pause_ms,
            join_prompts: self.join_prompts,
            long_answer_after: self.long_answer_after,
            first_token_first: self.first_token_first == "on",
        }
    }

    /// Takes the options among the switches of `moe tune`. What the command line names stays.
    /// Returns the switches that stay off because of it.
    pub(crate) fn take_options(&mut self, switches: &[&'static str]) -> Vec<&'static str> {
        let found = Sharing::of(switches);
        let mut stay = Vec::new();
        if found.join_prompts.is_some() {
            match self.join_prompts {
                None => self.join_prompts = found.join_prompts,
                Some(_) => stay.push("join_prompts"),
            }
        }
        if found.pass_rule.is_some() {
            // Limits given on the command line are a rule of their own.
            let named = self.pass_rule.is_some() || self.pass_users.is_some();
            if named || self.draft_users.is_some() {
                stay.push("pass_rule");
            } else {
                self.pass_rule = found.pass_rule;
            }
        }
        stay
    }
}

/// The options about several users.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Sharing {
    pass_rule: Option<String>,
    probe_widths: bool,
    probe_drafts: bool,
    pass_users: Option<u32>,
    draft_users: Option<u32>,
    read_pause_ms: Option<u32>,
    join_prompts: Option<u32>,
    long_answer_after: Option<u32>,
    first_token_first: bool,
}

impl Sharing {
    fn rule(&self) -> Result<moe_engine::PassRule, String> {
        use moe_engine::PassRule;
        let limited = self.pass_users.is_some() || self.draft_users.is_some();
        let rule = match self.pass_rule.as_deref().map(PassRule::from_name) {
            Some(Some(PassRule::Count | PassRule::Cost)) if limited => {
                return Err("--pass-users and --draft-users belong to --pass-rule limits".into());
            }
            Some(rule) => rule.ok_or("unknown --pass-rule")?,
            None if limited => PassRule::Limits,
            None => PassRule::Count,
        };
        if self.probe_widths && rule != PassRule::Cost {
            return Err("--probe-widths belongs to --pass-rule cost".into());
        }
        if self.probe_drafts && rule != PassRule::Cost {
            return Err("--probe-drafts belongs to --pass-rule cost".into());
        }
        Ok(rule)
    }

    /// With these switches of `moe tune`.
    pub(crate) fn of(switches: &[&str]) -> Sharing {
        let mut out = Sharing::default();
        for s in switches.iter().filter_map(|n| crate::tune_rules::find(n)) {
            match s.set {
                crate::tune_rules::Set::Option("join_prompts", n) => {
                    out.join_prompts = n.parse().ok();
                }
                crate::tune_rules::Set::Option("pass_rule", rule) => {
                    out.pass_rule = Some(rule.into());
                }
                _ => {}
            }
        }
        out
    }
}

/// An answer that gave its memory to others is computed once more and has to come out the same;
/// long copied chains are rounded differently beside other users.
fn grows_with_blocks(backend: &model::BackendArgs) -> Result<(), String> {
    if backend.grow_context && backend.users.unwrap_or(1) > 1 && model::copy_blocks(backend) {
        return Err("--copy-blocks does not go with --grow-context for several users".into());
    }
    Ok(())
}

/// `--draft`, else what the device profile says, else `variable` (`MOE_DRAFT`).
fn draft_policy(
    args: &Args,
    backend: &model::BackendArgs,
    variable: Option<&str>,
) -> Result<moe_engine::Policy, String> {
    let text = args
        .draft
        .clone()
        .or_else(|| backend.profile.as_ref().map(|p| p.policy()))
        .or_else(|| variable.map(str::to_owned))
        .unwrap_or_else(|| "gate".into());
    model::parse_draft(&text).map_err(|error| {
        if args.draft.is_none() && backend.profile.is_none() {
            format!("MOE_DRAFT: {error}")
        } else {
            error
        }
    })
}

/// `--copy-numbered`, which is of use only where chains are copied at all. It goes with blocks: with
/// more to copy from, more of an answer is rounded their way, which whoever asks for them accepts.
fn copies_numbered(
    args: &Args,
    backend: &model::BackendArgs,
    variable: Option<&str>,
) -> Result<bool, String> {
    if !args.copy_numbered {
        return Ok(false);
    }
    if model::copy_rows(backend) == 0 {
        return Err("--copy-numbered needs --copy-rows or --device-profile".into());
    }
    if draft_policy(args, backend, variable)? == moe_engine::Policy::Off {
        return Err(
            "--copy-numbered needs drafts, nothing is copied without them: leave out --draft off \
             or MOE_DRAFT=off"
                .into(),
        );
    }
    Ok(true)
}

/// `--expect-reasoning`, a draft like any other: without drafts nothing is checked.
fn expects_reasoning(
    args: &Args,
    backend: &model::BackendArgs,
    variable: Option<&str>,
) -> Result<bool, String> {
    if args.expect_reasoning != "on" {
        return Ok(false);
    }
    if draft_policy(args, backend, variable)? == moe_engine::Policy::Off {
        return Err(
            "--expect-reasoning needs drafts: leave out --draft off or MOE_DRAFT=off".into(),
        );
    }
    Ok(true)
}

/// One sentence for the start log: what the free memory is enough for.
fn room_message(
    room: moe_vk::backend::memory::ConversationRoom,
    users: u32,
    context: u32,
    format: &str,
) -> String {
    let n = room.conversations;
    let many = |n: u64| {
        if n == 1 {
            "conversation"
        } else {
            "conversations"
        }
    };
    if n >= u64::from(users) {
        return format!(
            "The free memory holds {n} {} of {context} tokens at the same time ({format}).",
            many(n)
        );
    }
    let instead = match (room.tokens_each, users) {
        (0, _) => "close other programs, use fewer users or a smaller format".to_owned(),
        (each, 1) => format!("a conversation can have up to {each} tokens"),
        (each, users) => format!("{users} fit with up to {each} tokens each"),
    };
    format!(
        "The free memory is not enough for {users} {} of {context} tokens at the same time \
         ({format}): {n} of them fit, or {instead}.",
        many(users.into())
    )
}

/// What to know without `--disk-dir` if fewer conversations stay in memory than a person with
/// several agents goes back and forth between. `None`: enough of them do, or not even one, which a
/// disk does not change.
fn no_disk_message(conversations: u64, context: u32, format: &str) -> Option<String> {
    if conversations == 0 || conversations >= KEPT_PER_USER {
        return None;
    }
    let stay = match conversations {
        1 => format!("Only one conversation of {context} tokens stays"),
        n => format!("Only {n} conversations of {context} tokens stay"),
    };
    Some(format!(
        "{stay} in memory ({format}). Any other one is read again from its text when you go back to \
         it, which takes minutes. With --disk-dir DIR they are kept on disk instead; a hard disk is \
         enough (computed, not measured)."
    ))
}

/// Requests the server hands to the engine at once: those it computes and, with `--fetch-ahead on`,
/// the next one, whose conversation it cannot fetch before it knows of it.
fn handed_over(config: &moe_engine::EngineConfig) -> usize {
    config.max_active + usize::from(config.fetch_ahead)
}

/// How `users` conversations share the passes and the reading of prompts.
pub(crate) fn share_passes(
    config: &mut moe_engine::EngineConfig,
    args: &Sharing,
    users: usize,
) -> Result<(), String> {
    use moe_engine::PassRule;
    config.pass_rule = args.rule()?;
    config.probe_widths = args.probe_widths;
    config.probe_drafts = args.probe_drafts;
    config.max_active = users;
    config.max_held = crate::profile::HELD;
    config.serial_prompts = true;
    config.join_prompts = args.join_prompts.unwrap_or(1).min(users as u32) as usize;
    config.join_wait = std::time::Duration::from_millis(4);
    config.long_answer_after =
        std::time::Duration::from_secs(args.long_answer_after.unwrap_or(0).into());
    config.conversations_per_pass = args.pass_users.unwrap_or(4) as usize;
    config.draft_conversations = args.draft_users.unwrap_or(1) as usize;
    if users > 1
        && matches!(
            config.draft,
            moe_engine::Policy::FixedDepth(_) | moe_engine::Policy::OneOrTwo
        )
    {
        // By number no pass with drafts has more than four rows; with limits every user can
        // have two rows, for up to four users. By cost the engine sets its own limit.
        config.max_draft_rows = Some(if config.pass_rule == PassRule::Limits {
            8
        } else {
            4
        });
    }
    config.read_pause = std::time::Duration::from_millis(args.read_pause_ms.unwrap_or(200).into());
    config.read_pause_long = config.read_pause / 2;
    config.first_token_first = args.first_token_first;
    Ok(())
}

/// How many finished conversations fit beside the users, for the weights of this start.
fn count_places(args: &Args, backend: &mut model::BackendArgs) -> Result<(), String> {
    backend.park_bytes = args.park_bytes;
    if backend.profile.is_some() || args.hold.is_some() {
        // A plan is made for the memory of the profile, a start for what is free now as well.
        let real = !args.plan_only;
        let free = real.then(model::free_for_a_load).flatten();
        backend.hold = Some(model::held_that_fit(&args.model, backend, args.hold, free)?);
        backend.open_at = args.open_at;
        model::check_open_at(backend)?;
        // The later rounds take places of finished conversations, and two must be left.
        let needed = model::proof_places(backend.users.unwrap_or(1)) as u32 + 2;
        if let (Some(_), Some(held)) = (backend.open_at, backend.hold)
            // Memory that grows holds what fits, not a number of conversations.
            && !backend.grow_context
            && held < needed
        {
            log(
                &json!({"event": "open_at", "off": format!("room for {held} finished conversations, {needed} needed")}),
            );
            backend.open_at = None;
        }
    } else if args.open_at.is_some() {
        return Err("--open-at needs --device-profile".into());
    } else if args.park_bytes > 0 {
        return Err("--park-bytes needs --hold or --device-profile".into());
    }
    Ok(())
}

pub fn run(args: &Args) -> Result<String, String> {
    let mut chosen = args.clone();
    if args.tuned {
        log(&crate::tuned::use_in(&mut chosen)?);
    }
    if let Some(line) = crate::ready::use_in(&mut chosen)? {
        log(&line);
    }
    let args = &chosen;
    let mut backend = args.backend.clone();
    // Tests serve with a driver that computes nothing; a released program does not look.
    #[cfg(debug_assertions)]
    if std::env::var_os("MOE_TEST_NULL_DRIVER").is_some() {
        let device = moe_vk::device::WALK_DEVICES[0];
        moe_vk::null_driver::enable(device);
        backend.cache_walk = Some(moe_vk::device::WalkDevice::Named(device.name.to_owned()));
    }
    if backend.accuracy == Some(crate::calibrate::Accuracy::Close) && !backend.rehearsal {
        crate::tuned::allow_close()?;
    }
    backend.resolve_profile()?;
    if let Some(why) = backend.index_select_unused() {
        log(&json!({"event": "index_select", "used": false, "reason": why}));
    }
    // Older plans ignore scheduling options. Only validate them for a start or a new probe.
    if !args.plan_only || args.probe_widths || args.probe_drafts {
        if backend.profile.is_some() || backend.users.is_some() {
            args.sharing().rule()?;
        } else if args.shares_passes() {
            return Err(
                "--pass-rule, --probe-widths, --probe-drafts, --pass-users, --draft-users, --read-pause-ms, \
                 --join-prompts and --first-token-first need --users or --device-profile"
                    .into(),
            );
        }
    }
    grows_with_blocks(&backend)?;
    let draft_variable = std::env::var("MOE_DRAFT").ok();
    let copy_numbered = copies_numbered(args, &backend, draft_variable.as_deref())?;
    let expect_reasoning = expects_reasoning(args, &backend, draft_variable.as_deref())?;
    if backend.profile.is_some() && backend.vision.is_some() && !backend.rehearsal {
        // Known now, not after minutes of loading.
        return Err(
            "--vision does not go with --device-profile yet: the kernels for pictures have not run \
             on the device and are not in its kernel cache"
                .into(),
        );
    }
    if args.plan_only {
        // For the weights asked for, also before their file is made.
        backend.packed = crate::calibrate::planned_for(&args.model, &backend)?;
        count_places(args, &mut backend)?;
        let plan = model::plan_only(&args.model, &backend)?;
        return Ok(plan.to_string());
    }
    if backend.profile.is_some()
        && !backend.rehearsal
        && let Some(warning) = crate::doctor::warning_here()
    {
        log(&json!({"event": "linux", "warning": warning}));
    }
    // Before the model is loaded, like everything that can be wrong with the arguments.
    if args.separate_keys && backend.vision.is_some() {
        return Err("--separate-keys does not go with --vision: a picture is computed once for all who send it".into());
    }
    if args.read_first.len() > crate::begin::MOST {
        return Err(format!(
            "--read-first: at most {} files",
            crate::begin::MOST
        ));
    }
    let beginnings = args
        .read_first
        .iter()
        .map(|file| crate::begin::Beginning::open(file))
        .collect::<Result<Vec<_>, _>>()?;
    model::first_use_limit(args.backend.abort_after, args.backend.first_use_abort_after)?;
    if !(args.backend.fence_timeout > 0. && args.backend.fence_timeout <= 0.3) {
        return Err("invalid fence timeout".into());
    }
    let mut config = Config::from_env(OWN_VARIABLES).map_err(|e| e.to_string())?;
    if let Some(port) = args.port {
        config.port = port;
    }
    // Before the model is loaded: that takes minutes and most of the memory.
    if !backend.rehearsal {
        Server::check_address(&config)
            .map_err(|e| format!("cannot listen on {}:{}: {e}", config.host, config.port))?;
        args.disk.check()?;
    }
    let draft = draft_policy(args, &backend, draft_variable.as_deref())?;
    // Without the file the server starts all the same and makes it when it is idle.
    let mut missing = None;
    if backend.rehearsal && backend.head_screen.take().is_some() {
        // As from the second start on, when the file is there.
        let vocab = crate::prepare::vocab(&args.model)?;
        backend.screen = Some(Arc::new(moe_vk::head::screen::ScreenData::blank(vocab)));
    }
    if backend.head_screen.is_some() {
        match crate::prepare::Screen::of(&args.model, &backend) {
            Ok(screen) => match screen.open_and_tidy() {
                Ok(data) => {
                    backend.screen = Some(data);
                    // Good for this start; the texts of this version give a better one.
                    if screen.is_earlier() {
                        missing = Some((screen, "it is from an earlier version".into()));
                    }
                }
                Err(why) => missing = Some((screen, why)),
            },
            Err(why) => log(&json!({"event": "preparation", "state": "skipped", "reason": why})),
        }
        if backend.screen.is_none() {
            backend.head_screen = None;
        }
    }
    // The same with the weights of --accuracy: a start never waits for them.
    let idle = crate::calibrate::has_idle_time(&backend);
    // Only a rehearsal has no files; the driver for tests computes nothing beside real ones.
    let walk = backend.cache_walk.take_if(|_| !backend.rehearsal);
    let calibration = crate::calibrate::choose(&args.model, &mut backend, idle)?;
    backend.cache_walk = walk.or(backend.cache_walk);
    if calibration.is_some() && args.disk.disk_keep == "restarts" {
        log(
            &json!({"event": "accuracy", "state": "note", "message": "The start that takes the closer \
                weights cannot go on with rows of the present ones: conversations saved until then are \
                read once more from their text. `moe prepare` before the first start avoids that."}),
        );
    }
    count_places(args, &mut backend)?;
    moe_vk::audit::start_guarded(
        args.submission_trace.as_deref(),
        backend.profile.as_ref().is_some_and(|p| p.direct),
    )?;
    moe_engine::enable_audit();
    // Before the model takes the memory. Said once it is there: who mistyped its path wants to read
    // that and nothing else.
    let oom = (!backend.rehearsal && args.oom_first == "on")
        .then(|| crate::oom::go_first(std::path::Path::new(crate::oom::FILE)));
    // What the process may take besides what it holds when the model is there; the rest is memory
    // of the GPU.
    let way = args
        .disk
        .disk_dir
        .as_ref()
        .map(|_| moe_engine::UnderWay::default());
    let planned = [
        ("--park-bytes", args.park_bytes),
        ("answers nobody has fetched", config.max_unread_bytes as u64),
        (
            "the way to and from the disk",
            way.map_or(0, |w| w.back + w.away),
        ),
    ];
    backend.process_bytes = Some(planned.iter().map(|p| p.1).sum());
    let mut loaded = model::load_once(&args.model, args.model_id.as_deref(), &mut backend)?;
    if let Some(line) = &oom {
        log(line);
    }
    if let model::AnyBackend::Vulkan(vk) = &mut loaded.backend {
        let work = match (calibration, missing) {
            // Both files in one idle time, the quick one first.
            (weights, Some((screen, why))) => {
                screen.later(&args.model, &loaded.tokenizer, &why, weights)
            }
            (Some(weights), None) => Some(weights.work()),
            (None, None) => None,
        };
        if let Some(work) = work {
            vk.set_spare_work(work);
        }
        if let Some(first) = &vk.model().report.pack_cache {
            crate::calibrate::record_later(&args.model, first);
        }
    }
    if let Some(plan) = &loaded.memory_plan {
        log(&json!({"event": "memory_plan", "plan": plan}));
    }
    if let Some(c) = moe_vk::null_driver::counted_memory() {
        log(
            &json!({"event": "counted_memory", "peak": c.peak, "expected": c.expected,
            "at_peak": c.at_peak}),
        );
    }
    let mut engine_config = model::engine_config(&loaded, draft);
    if backend.profile.is_some() || backend.users.is_some() {
        let users = backend.users.unwrap_or(1) as usize;
        share_passes(&mut engine_config, &args.sharing(), users)?;
        config.max_concurrent = users;
    }
    if let Some(held) = backend.hold {
        log(&json!({"event": "held_conversations", "most": held, "limit": args.hold}));
        engine_config.max_active = backend.users.unwrap_or(1) as usize;
        engine_config.max_held = held as usize;
        engine_config.max_parked_bytes = args.park_bytes;
        engine_config.settle_after = std::time::Duration::from_millis(args.reread_after_ms);
        engine_config.exact_reuse = Some(model::exact_reuse(&loaded));
        config.max_concurrent = engine_config.max_active;
    }
    if backend.grow_context {
        // As many at a time as were asked for, whatever the engine would take.
        engine_config.max_active = backend.users.unwrap_or(1) as usize;
        config.max_concurrent = engine_config.max_active;
        // Every conversation stays until its memory is needed.
        engine_config.max_held = moe_engine::HOLD_ALL;
        engine_config.exact_reuse = Some(model::exact_reuse(&loaded));
    }
    if args.disk.disk_dir.is_some() {
        let mut origin = disk_origin(&args.model, loaded.memory_plan.as_ref())?;
        origin.push_str(backend.conversation_format());
        origin.push_str(&prompts_of(&backend));
        // Rows computed with other weights are other rows.
        origin.push_str(&weights_of(&backend));
        origin.push_str(chains_of(&backend));
        origin.push_str(&driver_of(&loaded.backend));
        engine_config.disk = args.disk.options(origin)?;
        engine_config.fetch_ahead = args.disk.fetch_ahead == "on";
    }
    let (held_limit, held_source) = match args.max_held_bytes {
        Some(bytes) => (bytes, "command line".to_owned()),
        None if backend.hold.is_some() => (0, "no limit: every place has its memory".to_owned()),
        None if backend.grow_context => (0, "the reserve of the machine".to_owned()),
        None => match model::free_state_memory(&loaded) {
            Some((free, from)) => (free / 2, format!("half of the {from} ({free} bytes)")),
            None => (0, "no limit: the free memory could not be read".to_owned()),
        },
    };
    engine_config.max_held_bytes = held_limit;
    engine_config.background = args.background == "auto";
    config.background = engine_config.background;
    engine_config.priority = match args.priority.as_str() {
        "asked" => moe_engine::Priority::Asked,
        "auto" => moe_engine::Priority::Auto,
        _ => moe_engine::Priority::Off,
    };
    config.priority = engine_config.priority != moe_engine::Priority::Off;
    config.copy_numbered = copy_numbered;
    config.expect_reasoning = expect_reasoning;
    engine_config.read_in_turns = args.read_in_turns == "on";
    if engine_config.background && engine_config.max_held < 2 {
        return Err(
            "--background auto needs room for two finished conversations (--hold 2 or more)".into(),
        );
    }
    choose_sources(&mut engine_config, &args.draft_sources);
    engine_config.separate_keys = args.separate_keys;
    engine_config.pictures = backend.vision.is_some();
    engine_config.picture_side = args.vision_side;
    if engine_config.pictures && std::env::var_os("MOE_MAX_BODY_BYTES").is_none() {
        config.max_body_bytes = PICTURE_BODY_BYTES;
    }
    log(&json!({"event": "memory", "max_held_bytes": held_limit, "source": held_source}));
    let limit = crate::limit::read(&crate::limit::root());
    // Without one it was said before the load, which only this backend does.
    let new = matches!(limit, crate::limit::Limit::Of(_)) || !loaded.vulkan;
    if !backend.rehearsal && new {
        let now = crate::limit::own_bytes(&crate::limit::root());
        let linux = crate::doctor::linux_here();
        log(&crate::limit::line(&limit, now, &planned, linux));
    }
    if let model::AnyBackend::Vulkan(vk) = &loaded.backend {
        let users = backend.users.unwrap_or(1);
        let context = backend.max_context;
        if let Some(room) = vk.conversation_room(users, context) {
            let format = backend.conversation_format();
            let mut line = json!({"event": "conversation_room", "conversations": room.conversations,
                "tokens": context, "users": users, "tokens_each": room.tokens_each,
                "format": format, "message": room_message(room, users, context, format)});
            if args.disk.disk_dir.is_none()
                && let Some(more) = no_disk_message(room.conversations, context, format)
            {
                line["level"] = "warn".into();
                let message = room_message(room, users, context, format);
                line["message"] = format!("{message} {more}").into();
            }
            log(&line);
        }
        if args.disk.disk_dir.is_some()
            && let Some(per_token) = vk.conversation_bytes_per_token()
        {
            let (bytes, per_day) = (args.disk.disk_bytes, args.disk.disk_bytes_per_day);
            let (mut line, tight) = disk_message(bytes, per_day, users, context, per_token);
            if tight {
                line["level"] = "warn".into();
            }
            log(&line);
        }
    }
    let rehearsal = backend.rehearsal;
    if rehearsal
        && backend.grow_context
        && !moe_vk::null_driver::counts_memory()
        && let model::AnyBackend::Vulkan(vk) = &mut loaded.backend
    {
        let users = backend.users.unwrap_or(1) as usize;
        let format = moe_vk::kvstore::StorePrecision::from_name(backend.conversation_format())
            .ok_or("--conversation-format: f32, f16 or fp8")?;
        let done = model::rehearse_long(vk, users, format)
            .map_err(|e| format!("long conversations of {users} users: {e}"))?;
        log(&done);
    }
    let model::Loaded {
        backend, tokenizer, ..
    } = loaded;
    let mut codec = TekkenCodec::new(tokenizer).map_err(|e| format!("prompt format: {e}"))?;
    if config.structured_output {
        let masks = crate::masks::JsonMasks::new(codec.tokenizer())
            .map_err(|e| format!("structured output: {e}"))?;
        codec = codec
            .with_masks(Arc::new(masks))
            .map_err(|e| format!("structured output: {e}"))?;
    }
    let codec: Arc<dyn ChatCodec> = Arc::new(codec);
    // The engine shares passes between conversations; let the server use that unless the
    // operator set a limit.
    if std::env::var_os("MOE_MAX_CONCURRENT").is_none() {
        config.max_concurrent = handed_over(&engine_config);
    }
    let with_pictures = engine_config.pictures;
    let engine = Arc::new(
        backend
            .start(engine_config)
            .map_err(|e| format!("cannot start the engine: {e}"))?,
    );
    if with_pictures && engine.picture_shape().is_none() {
        return Err("--vision: this model has no image encoder".into());
    }
    if engine.config().max_held < beginnings.len() {
        log(&json!({"event": "read_first_failed",
            "reason": format!("room for {} finished conversations", engine.config().max_held)}));
    } else {
        crate::begin::read(&engine, codec.as_ref(), &beginnings, log);
    }
    if rehearsal {
        engine.shutdown();
        return Ok(String::new());
    }
    let (host, port) = (config.host, config.port);
    let grace = config.shutdown_grace;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    runtime.block_on(async {
        let server = Server::new(engine.clone(), codec, config);
        let listener = server
            .bind()
            .await
            .map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?;
        let stopping = engine.clone();
        let save = std::time::Duration::from_secs(args.disk.save_on_stop.into());
        let (stopped, at_once) = tokio::sync::oneshot::channel::<()>();
        let shutdown = async move {
            let first = signal().await;
            stopping.save_until(std::time::Instant::now() + save);
            log(&json!({"event": "signal", "signal": first.name(),
                "message": "no new requests; running answers may finish",
                "grace_s": grace.as_secs_f64()}));
            // A second signal ends the running answers at once: the engine stops, the open
            // streams end with an error and the server returns, whoever still reads. What the
            // engine was writing to disk is whole by then, or not there.
            tokio::spawn(async move {
                let second = signal().await;
                log(&json!({"event": "signal", "signal": second.name(),
                    "message": "stopping now"}));
                stopping.save_until(std::time::Instant::now());
                let _ = tokio::task::spawn_blocking(move || stopping.shutdown()).await;
                let _ = stopped.send(());
            });
        };
        server
            .serve_until(listener, shutdown, async {
                if at_once.await.is_err() {
                    // Nobody will say it any more.
                    std::future::pending::<()>().await;
                }
            })
            .await
            .map_err(|e| format!("server failed: {e}"))
    })?;
    engine.shutdown();
    Ok(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Saved conversations hold rows of the weights their prompts were read with, whatever else
    /// they depend on.
    #[test]
    fn original_weights_for_prompts_are_another_origin() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: model::BackendArgs,
        }
        let of = |line: &[&str]| {
            let args = Line::try_parse_from(line).unwrap().backend;
            (prompts_of(&args), weights_of(&args))
        };
        let (usual, original) = (of(&["moe"]), of(&["moe", "--prompt-weights", "original"]));
        // Conversations saved before the option existed stay valid.
        assert_eq!(usual.0, "");
        assert_ne!(original.0, "");
        assert_eq!(usual.1, original.1);
    }

    /// The engine can only fetch for a request it has. Off by default, and nothing without a disk.
    #[test]
    fn with_fetch_ahead_the_engine_gets_one_request_more() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[arg(long)]
            grow_context: bool,
            #[command(flatten)]
            disk: DiskArgs,
        }
        let disk = ["moe", "--grow-context", "--disk-dir", "x"];
        let usual = Line::try_parse_from(disk).unwrap();
        assert!(usual.grow_context);
        assert_eq!(usual.disk.fetch_ahead, "off");
        let on = disk.iter().chain(&["--fetch-ahead", "on"]);
        assert_eq!(Line::try_parse_from(on).unwrap().disk.fetch_ahead, "on");
        assert!(Line::try_parse_from(["moe", "--fetch-ahead", "on"]).is_err());
        let mut config = moe_engine::EngineConfig {
            max_active: 2,
            ..Default::default()
        };
        assert_eq!(handed_over(&config), 2);
        config.fetch_ahead = true;
        assert_eq!(handed_over(&config), 3);
    }

    /// Without a disk the ones that do not stay are read again, and nobody would know why.
    #[test]
    fn few_long_conversations_without_a_disk_are_a_warning() {
        let text = no_disk_message(2, 524_288, "f32").unwrap();
        assert!(text.starts_with("Only 2 conversations of 524288 tokens stay in memory (f32)."));
        assert!(text.contains("--disk-dir") && text.contains("computed, not measured"));
        let one = no_disk_message(1, 1_048_576, "f32").unwrap();
        assert!(one.starts_with("Only one conversation of 1048576 tokens stays in memory"));
        assert!(no_disk_message(9, 524_288, "fp8").is_some());
        // Enough of them, or not even one.
        assert!(no_disk_message(10, 524_288, "fp8").is_none());
        assert!(no_disk_message(0, 1_048_576, "f32").is_none());
    }

    /// The limits stay as they are; who needs more is told, with numbers to use.
    #[test]
    fn tight_disk_limits_are_named_with_what_would_do() {
        let gb = 1_000_000_000;
        // 524288 tokens of 23040 bytes: 12.1 GB each.
        let (line, tight) = disk_message(100 * gb, 200 * gb, 1, 524_288, 23_040);
        let text = line["message"].as_str().unwrap();
        assert!(tight, "{text}");
        assert_eq!(
            (&line["conversations"], &line["written_per_day"]),
            (&8.into(), &16.into())
        );
        for part in [
            "13 GB",
            "--disk-bytes 130G",
            "--disk-bytes-per-day 730G",
            "hard disk",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
        // The options that are named are enough, for every count of users.
        for users in [1, 2, 4, 8] {
            let (line, _) = disk_message(gb, gb, users, 524_288, 23_040);
            let text = line["message"].as_str().unwrap();
            let value = |option: &str| {
                let rest = text
                    .split(option)
                    .nth(2)
                    .unwrap_or(text.split(option).last().unwrap());
                let word: String = rest
                    .trim()
                    .chars()
                    .take_while(|c| c.is_alphanumeric())
                    .collect();
                model::parse_bytes(&word).unwrap()
            };
            let (bytes, day) = (value("--disk-bytes "), value("--disk-bytes-per-day "));
            assert!(
                !disk_message(bytes, day, users, 524_288, 23_040).1,
                "{text}"
            );
        }
        // Short conversations: the defaults do.
        assert!(!disk_message(100 * gb, 200 * gb, 4, 32_768, 23_040).1);
    }

    /// A conversation on disk goes on with the driver that computed it, and with no other.
    #[test]
    fn a_saved_conversation_belongs_to_its_driver() {
        use moe_engine::shelf::{Keep, Shelf, ShelfConfig};
        let driver = |info: &str, build: &str| moe_vk::drivers::Driver {
            name: "radv".into(),
            info: info.into(),
            build: build.into(),
        };
        let made = driver("Mesa 26.3.2", "00aa");
        let line = |d: &moe_vk::drivers::Driver| driver_line(Some(d));
        let tokens = [1u32, 2, 3, 4];
        let dir = std::env::temp_dir().join(format!("moe-origin-{}", std::process::id()));
        let shelf = |origin: &str| {
            Shelf::open(ShelfConfig {
                dir: dir.clone(),
                keep: Keep::Restarts,
                max_bytes: 1 << 20,
                max_bytes_per_day: 1 << 20,
                keep_free: 0,
                page: 1,
                origin: format!("everything else{origin}"),
            })
            .unwrap()
        };
        for (saved, now, found) in [
            (line(&made), line(&made), true),
            (line(&made), line(&driver("Mesa 26.3.3", "00aa")), false),
            // Another package of the same version.
            (line(&made), line(&driver("Mesa 26.3.2", "00bb")), false),
            (line(&made), driver_line(None), false),
            // From before the driver was written down.
            (String::new(), line(&made), false),
        ] {
            let mut s = shelf(&saved);
            let point = s.point(&tokens);
            for name in &point.pages {
                s.put_page(name, &tokens).unwrap();
            }
            s.put_point(&point, &tokens).unwrap();
            drop(s);
            let s = shelf(&now);
            let there = s.best(&tokens, tokens.len()).is_some();
            assert_eq!(there, found, "{saved:?} then, {now:?} now");
            drop(s);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn the_limits_of_the_disk_reach_the_shelf() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            disk: DiskArgs,
            #[arg(long)]
            grow_context: bool,
        }
        let dir = std::env::temp_dir().join(format!("moe-limits-{}", std::process::id()));
        let limits = |more: &[&str]| {
            let mut words = vec!["moe", "--grow-context", "--disk-dir", dir.to_str().unwrap()];
            words.extend(more);
            let cli = Cli::parse_from(words);
            assert!(cli.grow_context);
            let shelf = cli.disk.options(String::new()).unwrap().unwrap().shelf;
            (shelf.max_bytes, shelf.max_bytes_per_day, shelf.keep_free)
        };
        let gb = 1 << 30;
        assert_eq!(limits(&[]), (100 * gb, 200 * gb, 0));
        let named = [
            "--disk-bytes=30G",
            "--disk-bytes-per-day=60G",
            "--disk-keep-free=20G",
        ];
        assert_eq!(limits(&named), (30 * gb, 60 * gb, 20 * gb));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Another model under the same names and with the same sizes, as after fine-tuning: rows of the
    /// old weights must not go on with the new ones, wherever the difference is and whatever the
    /// time of the last change says.
    #[test]
    fn weights_of_the_same_size_are_another_origin() {
        use std::io::{Seek as _, SeekFrom, Write as _};
        let base = moe_format::testing::TempDir::new("moe-replaced").unwrap();
        let model = base.path().join("model");
        crate::kernels::write_headers(&model).unwrap();
        let of = || moe_pack::Digest::of(disk_origin(&model, None).unwrap().as_bytes());
        let first = of();
        assert_eq!(first, of());
        let mut files = std::fs::read_dir(&model)
            .unwrap()
            .map(|f| f.unwrap().path());
        let weights = files
            .find(|f| f.extension().is_some_and(|e| e == "safetensors"))
            .unwrap();
        let before = std::fs::metadata(&weights).unwrap();
        let write = |at: u64| {
            let mut file = std::fs::File::options().write(true).open(&weights).unwrap();
            file.seek(SeekFrom::Start(at)).unwrap();
            file.write_all(&[7; 64]).unwrap();
            // As a copy that keeps the times.
            file.set_modified(before.modified().unwrap()).unwrap();
            drop(file);
            let now = std::fs::metadata(&weights).unwrap();
            assert_eq!(now.len(), before.len());
            assert_eq!(now.modified().unwrap(), before.modified().unwrap());
        };
        write(before.len() - 64);
        let second = of();
        assert_ne!(first, second);
        // Between the places a fingerprint reads. Only the system knows of it.
        #[cfg(unix)]
        {
            write(before.len() / 2 + (1 << 20));
            assert_ne!(second, of());
        }
    }

    /// A recipe file can be edited under its name.
    #[test]
    fn an_edited_recipe_is_another_origin() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: model::BackendArgs,
        }
        let base = moe_format::testing::TempDir::new("moe-recipe").unwrap();
        let file = base.path().join("mine.json");
        let line = ["moe", "--tier", file.to_str().unwrap()];
        let args = Line::try_parse_from(line).unwrap().backend;
        let of = |recipe: moe_pack::Recipe| {
            std::fs::write(&file, serde_json::to_string(&recipe).unwrap()).unwrap();
            weights_of(&args)
        };
        assert_ne!(
            of(moe_pack::Recipe::fast_v0()),
            of(moe_pack::Recipe::dense8_v0())
        );
    }

    /// Saved conversations hold rows of the weights they were computed with.
    #[test]
    fn other_weights_are_another_origin() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: model::BackendArgs,
        }
        let mut args = Line::try_parse_from(["moe", "--tier", "fast-v0"])
            .unwrap()
            .backend;
        let mut seen = vec![weights_of(&args)];
        for name in ["fast-v0", "close-v0"] {
            args.packed = Some(crate::calibrate::Packed {
                recipe: moe_pack::Recipe {
                    scale_search: moe_pack::ScaleSearch::Feedback,
                    ..moe_pack::Recipe::builtin(name).unwrap()
                },
                cache: None,
            });
            seen.push(weights_of(&args));
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 3);
        assert_eq!(chains_of(&args), "");
        args.copy_blocks = true;
        // Without copied chains there are no blocks.
        assert_eq!(chains_of(&args), "");
        args.copy_rows = Some(8);
        assert_ne!(chains_of(&args), "");
    }
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: Args,
    }

    fn sources(value: &[&str]) -> Result<(bool, bool), clap::Error> {
        let line = [&["serve", "--model", "m"], value].concat();
        let args = Line::try_parse_from(line)?.args;
        let mut config = moe_engine::EngineConfig::default();
        choose_sources(&mut config, &args.draft_sources);
        Ok((config.mtp, config.lookup))
    }

    #[test]
    fn the_server_can_run_without_lookup() {
        assert_eq!(sources(&[]).expect("default"), (true, true));
        assert_eq!(
            sources(&["--draft-sources", "all"]).expect("all"),
            (true, true)
        );
        assert_eq!(
            sources(&["--draft-sources", "mtp"]).expect("mtp"),
            (true, false)
        );
        assert_eq!(
            sources(&["--draft-sources", "lookup"]).expect("lookup"),
            (false, true)
        );
        assert!(sources(&["--draft-sources", "none"]).is_err());
    }

    #[test]
    fn numbered_files_are_copied_when_asked_for() {
        let on = |more: &[&str]| {
            let line = [&["serve", "--model", "m"], more].concat();
            let args = Line::try_parse_from(line).map_err(|e| e.to_string())?.args;
            copies_numbered(&args, &args.backend, None)
        };
        assert_eq!(on(&[]), Ok(false));
        assert_eq!(on(&["--copy-rows", "8"]), Ok(false));
        assert_eq!(on(&["--copy-rows", "8", "--copy-numbered"]), Ok(true));
        for none in [
            &["--copy-numbered"][..],
            &["--copy-numbered", "--copy-rows", "0"],
        ] {
            let e = on(none).unwrap_err();
            assert!(e.contains("--copy-rows"), "{e}");
        }
    }

    /// Off unless asked for, and refused where nothing is drafted.
    #[test]
    fn the_marker_of_the_reasoning_is_expected_when_asked_for() {
        let on = |more: &[&str], variable| {
            let line = [&["serve", "--model", "m"], more].concat();
            let args = Line::try_parse_from(line).map_err(|e| e.to_string())?.args;
            expects_reasoning(&args, &args.backend, variable)
        };
        assert_eq!(on(&[], None), Ok(false));
        assert_eq!(on(&["--expect-reasoning", "off"], Some("off")), Ok(false));
        assert_eq!(on(&["--expect-reasoning", "on"], None), Ok(true));
        assert!(on(&["--expect-reasoning", "maybe"], None).is_err());
        for e in [
            on(&["--expect-reasoning", "on", "--draft", "off"], None),
            on(&["--expect-reasoning", "on"], Some("off")),
        ] {
            let e = e.unwrap_err();
            assert!(e.contains("--expect-reasoning needs drafts"), "{e}");
        }
    }

    /// The arguments of a start with `--copy-numbered` for a model that does not exist: what is
    /// refused before the load does not name the model.
    fn numbered_start(more: &[&str]) -> Args {
        let line = ["serve", "--model", "/nonexistent/model", "--copy-numbered"];
        Line::try_parse_from([&line[..], more].concat())
            .unwrap()
            .args
    }

    /// Blocks check what is copied without the numbers as well, whoever switched them on.
    #[test]
    fn numbered_files_go_with_blocks() {
        let both = |args: &Args| {
            assert!(model::copy_blocks(&args.backend));
            copies_numbered(args, &args.backend, None)
        };
        let named = numbered_start(&["--copy-rows", "8", "--copy-blocks"]);
        assert_eq!(both(&named), Ok(true));
        // The start goes on to the model, which is not there.
        let e = run(&named).unwrap_err();
        assert!(e.contains("/nonexistent/model"), "{e}");

        // What `--tuned` puts there, with and without the switch among the measured ones.
        let tuned = |switches: &[&'static str], more: &[&str]| {
            let named = ["--device-profile", crate::profile::NAME];
            let mut args = numbered_start(&[&named[..], more].concat());
            let mut profile = crate::profile::preset().unwrap();
            crate::tune_rules::apply(&mut profile, switches);
            args.backend.tuned = Some(profile.to_string());
            args
        };
        let mut with = tuned(&["copy_blocks"], &[]);
        with.backend.resolve_profile().unwrap();
        assert_eq!(both(&with), Ok(true));
        let mut without = tuned(&["join"], &[]);
        without.backend.resolve_profile().unwrap();
        assert!(!model::copy_blocks(&without.backend));
        assert_eq!(copies_numbered(&without, &without.backend, None), Ok(true));

        // Without copied rows there are no blocks either, and nothing to copy.
        let e = run(&tuned(&["copy_blocks"], &["--copy-rows", "0"])).unwrap_err();
        assert!(e.contains("needs --copy-rows"), "{e}");
    }

    /// `scripts/serve.sh` asks the help whether this version takes both.
    #[test]
    fn the_help_says_that_numbered_files_go_with_blocks() {
        use clap::CommandFactory;
        let help = Line::command().render_long_help().to_string();
        let words: Vec<&str> = help.split_whitespace().collect();
        assert!(
            words
                .join(" ")
                .contains("Goes together with `--copy-blocks`")
        );
    }

    /// Without drafts no chain is copied. What counts is what the start would use.
    #[test]
    fn numbered_files_need_drafts() {
        for off in ["off", "0"] {
            let e = run(&numbered_start(&["--copy-rows", "8", "--draft", off])).unwrap_err();
            assert!(e.contains("--copy-numbered needs drafts"), "{e}");
        }
        let with = |more: &[&str], variable| {
            let mut args = numbered_start(more);
            args.backend.resolve_profile().unwrap();
            copies_numbered(&args, &args.backend, variable)
        };
        let rows = ["--copy-rows", "8"];
        let e = with(&rows, Some("off")).unwrap_err();
        assert!(e.contains("MOE_DRAFT"), "{e}");
        assert_eq!(with(&rows, None), Ok(true));
        assert_eq!(with(&rows, Some("2")), Ok(true));
        // The command line and the profile win over the variable.
        let named = [&rows[..], &["--draft", "gate"]].concat();
        assert_eq!(with(&named, Some("off")), Ok(true));
        let profile = ["--device-profile", crate::profile::NAME];
        assert_eq!(with(&profile, Some("off")), Ok(true));
        // Chains do not come from the draft sources.
        let sources = [&rows[..], &["--draft-sources", "mtp"]].concat();
        assert_eq!(with(&sources, None), Ok(true));
        // Without the switch nothing changes.
        let line = ["serve", "--model", "m", "--draft", "off", "--copy-blocks"];
        let args = Line::try_parse_from(line).unwrap().args;
        assert_eq!(copies_numbered(&args, &args.backend, None), Ok(false));
    }

    #[test]
    fn growing_memory_goes_with_several_users_but_not_with_blocks() {
        let check = |more: &[&str]| {
            let line = [&["serve", "--model", "m", "--grow-context"], more].concat();
            let args = Line::try_parse_from(line).unwrap().args;
            grows_with_blocks(&args.backend)
        };
        for users in ["1", "2", "4", "8"] {
            assert!(check(&["--users", users]).is_ok());
        }
        let blocks = ["--copy-rows", "8", "--copy-blocks"];
        assert!(check(&blocks).is_ok());
        let e = check(&[&blocks[..], &["--users", "2"]].concat()).unwrap_err();
        assert!(e.contains("--copy-blocks"), "{e}");
    }

    /// Reading together is off unless asked for, and never for more prompts than users.
    #[test]
    fn prompts_are_read_together_when_asked_for() {
        let joined = |more: &[&str], users| {
            let args = Line::try_parse_from([&["serve", "--model", "m"], more].concat());
            let mut config = moe_engine::EngineConfig::default();
            share_passes(
                &mut config,
                &args.map_err(|e| e.to_string())?.args.sharing(),
                users,
            )?;
            Ok::<_, String>(config.join_prompts)
        };
        assert_eq!(joined(&[], 8), Ok(1));
        assert_eq!(joined(&["--join-prompts", "8"], 8), Ok(8));
        assert_eq!(joined(&["--join-prompts", "8"], 2), Ok(2));
        assert!(joined(&["--join-prompts", "9"], 8).is_err());
    }

    /// The first token before the next prompt is off unless asked for, and means nothing without
    /// several users.
    #[test]
    fn the_first_token_goes_first_when_asked_for() {
        let args = |more: &[&str]| {
            let args = Line::try_parse_from([&["serve", "--model", "m"], more].concat());
            args.map(|a| a.args).map_err(|e| e.to_string())
        };
        let first = |more: &[&str]| {
            let mut config = moe_engine::EngineConfig::default();
            share_passes(&mut config, &args(more)?.sharing(), 4)?;
            Ok::<_, String>(config.first_token_first)
        };
        assert_eq!(first(&[]), Ok(false));
        assert_eq!(first(&["--first-token-first", "off"]), Ok(false));
        assert_eq!(first(&["--first-token-first", "on"]), Ok(true));
        assert!(first(&["--first-token-first", "maybe"]).is_err());
        assert!(!args(&[]).unwrap().shares_passes());
        assert!(
            args(&["--first-token-first", "on"])
                .unwrap()
                .shares_passes()
        );
    }

    #[test]
    fn long_conversations_have_a_format_of_their_own() {
        let format = |more: &[&str]| {
            let line = [&["serve", "--model", "m"], more].concat();
            let mut args = Line::try_parse_from(line).unwrap().args.backend;
            args.resolve_profile().unwrap();
            args.conversation_format().to_owned()
        };
        assert_eq!(format(&[]), "f32");
        assert_eq!(
            format(&["--grow-context", "--conversation-format", "fp8"]),
            "fp8"
        );
        let profile = [
            "--device-profile",
            "radeon-8060s",
            "--max-context",
            "524288",
        ];
        let with = |more: &[&str]| format(&[&profile[..], &["--grow-context"], more].concat());
        // Whatever the profile has, each can be asked for.
        for f in moe_vk::kvstore::StorePrecision::NAMES {
            assert_eq!(with(&["--conversation-format", f]), f);
        }
        let bad = ["serve", "--model", "m", "--conversation-format", "fp8"];
        assert!(
            Line::try_parse_from(bad).is_err(),
            "only with --grow-context"
        );
    }

    #[test]
    fn the_start_says_in_a_sentence_what_fits() {
        let say = |conversations, tokens_each, users| {
            let room = moe_vk::backend::memory::ConversationRoom {
                conversations,
                tokens_each,
            };
            room_message(room, users, 524_288, "fp8")
        };
        assert_eq!(
            say(9, 524_288, 8),
            "The free memory holds 9 conversations of 524288 tokens at the same time (fp8)."
        );
        assert_eq!(
            say(2, 131_000, 8),
            "The free memory is not enough for 8 conversations of 524288 tokens at the same \
             time (fp8): 2 of them fit, or 8 fit with up to 131000 tokens each."
        );
        assert!(say(0, 300_000, 1).ends_with("a conversation can have up to 300000 tokens."));
        assert!(say(0, 0, 4).contains("fewer users"));
    }

    #[test]
    fn users_share_passes_by_their_number() {
        use moe_engine::PassRule::{Cost, Count, Limits};
        let shared = |more: &[&str]| {
            let line = [&["serve", "--model", "m"], more].concat();
            let args = Line::try_parse_from(line).map_err(|e| e.to_string())?.args;
            let mut config = moe_engine::EngineConfig {
                draft: moe_engine::Policy::FixedDepth(1),
                ..Default::default()
            };
            share_passes(&mut config, &args.sharing(), 8)?;
            Ok::<_, String>((
                config.pass_rule,
                config.conversations_per_pass,
                config.draft_conversations,
                config.read_pause.as_millis(),
                config.read_pause_long.as_millis(),
            ))
        };
        assert_eq!(shared(&[]).unwrap(), (Count, 4, 1, 200, 100));
        // A limit alone asks for the rule it belongs to.
        assert_eq!(
            shared(&["--pass-users", "3"]).unwrap(),
            (Limits, 3, 1, 200, 100)
        );
        assert_eq!(
            shared(&["--draft-users", "2", "--read-pause-ms", "0"]).unwrap(),
            (Limits, 4, 2, 0, 0)
        );
        assert_eq!(shared(&["--pass-rule", "limits"]).unwrap().0, Limits);
        assert_eq!(shared(&["--pass-rule", "cost"]).unwrap().0, Cost);
        for bad in [
            &["--pass-rule", "count", "--pass-users", "3"][..],
            &["--pass-rule", "cost", "--draft-users", "2"],
            &["--pass-rule", "wide"],
            &["--read-pause-ms", "2001"],
        ] {
            assert!(shared(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn planning_without_probes_still_ignores_scheduling_options() {
        let plan = |extra: &[&str]| {
            let line = [&["serve", "--model", "missing", "--plan-only"], extra].concat();
            run(&Line::try_parse_from(line).unwrap().args).unwrap_err()
        };
        // Both reach the same model check as before, not a scheduler error.
        assert_eq!(plan(&["--join-prompts", "4"]), plan(&[]));
        assert_eq!(
            plan(&["--users", "4", "--pass-rule", "count", "--pass-users", "3"]),
            plan(&["--users", "4"])
        );
    }

    #[test]
    fn a_plan_rejects_width_probes_without_cost_before_reading_the_model() {
        let line = [
            "serve",
            "--model",
            "missing",
            "--users",
            "8",
            "--plan-only",
            "--probe-widths",
        ];
        let args = Line::try_parse_from(line).unwrap().args;
        let error = run(&args).unwrap_err();
        assert!(
            error.contains("--probe-widths belongs to --pass-rule cost"),
            "{error}"
        );
    }

    #[test]
    fn widths_are_probed_when_asked_for_and_only_by_cost() {
        let probes = |more: &[&str]| {
            let line = [&["serve", "--model", "m"], more].concat();
            let args = Line::try_parse_from(line).map_err(|e| e.to_string())?.args;
            assert_eq!(args.shares_passes(), !more.is_empty());
            let mut config = moe_engine::EngineConfig::default();
            share_passes(&mut config, &args.sharing(), 8)?;
            Ok::<_, String>(config.probe_widths)
        };
        assert_eq!(probes(&[]), Ok(false));
        assert_eq!(probes(&["--pass-rule", "cost"]), Ok(false));
        assert_eq!(probes(&["--pass-rule", "cost", "--probe-widths"]), Ok(true));
        for other in [
            &["--probe-widths"][..],
            &["--probe-widths", "--pass-rule", "count"],
            &["--probe-widths", "--pass-rule", "limits"],
            &["--probe-widths", "--pass-users", "3"],
        ] {
            let said = probes(other).unwrap_err();
            assert!(said.contains("--pass-rule cost"), "{said}");
        }
        // What `moe tune` found never brings it, but the rule may come from there.
        let every: Vec<_> = crate::tune_rules::SWITCHES.iter().map(|s| s.name).collect();
        assert!(!Sharing::of(&every).probe_widths);
        let line = ["serve", "--model", "m", "--probe-widths"];
        let mut args = Line::try_parse_from(line).unwrap().args;
        args.take_options(&["pass_rule"]);
        let mut config = moe_engine::EngineConfig::default();
        share_passes(&mut config, &args.sharing(), 8).unwrap();
        assert!(config.probe_widths);
    }

    #[test]
    fn drafts_are_probed_when_asked_for_and_only_by_cost() {
        let probes = |more: &[&str]| {
            let line = [&["serve", "--model", "m"], more].concat();
            let args = Line::try_parse_from(line).map_err(|e| e.to_string())?.args;
            assert_eq!(args.shares_passes(), !more.is_empty());
            let mut config = moe_engine::EngineConfig::default();
            share_passes(&mut config, &args.sharing(), 4)?;
            Ok::<_, String>((config.probe_drafts, config.probe_widths))
        };
        assert_eq!(probes(&[]), Ok((false, false)));
        assert_eq!(probes(&["--pass-rule", "cost"]), Ok((false, false)));
        let on = probes(&["--pass-rule", "cost", "--probe-drafts"]);
        assert_eq!(on, Ok((true, false)));
        for other in [
            &["--probe-drafts"][..],
            &["--probe-drafts", "--pass-rule", "count"],
            &["--probe-drafts", "--pass-rule", "limits"],
            &["--probe-drafts", "--pass-users", "3"],
        ] {
            let said = probes(other).unwrap_err();
            assert!(
                said.contains("--probe-drafts belongs to --pass-rule cost"),
                "{said}"
            );
        }
        let every: Vec<_> = crate::tune_rules::SWITCHES.iter().map(|s| s.name).collect();
        assert!(!Sharing::of(&every).probe_drafts);
        // A plan says so before it reads the model.
        let line = "serve --model missing --users 4 --plan-only --probe-drafts";
        let args = Line::try_parse_from(line.split(' ')).unwrap().args;
        let error = run(&args).unwrap_err();
        assert!(error.contains("--probe-drafts belongs to"), "{error}");
    }
}
