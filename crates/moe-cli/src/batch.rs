//! `moe batch`: load a model once and answer a list of prompts with different draft settings.
//!
//! Each run gets an engine of its own on the same backend (the weights and the compiled
//! programs stay); the conversations of a run are closed when it ends, so runs do not share
//! state. After every run one JSON line goes to the output file, so a stop costs only the
//! run in progress.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use moe_core::{
    Backend, ConversationId, ConversationState, DraftPicker, ModelDesc, MtpDraft, PassOptions,
    PassOutput, PickSpec, PickedDraft, PickedPass, Position, PrefillRequest, PrefillStep,
    PrefillTask, RowRequest, StateSize, TokenId,
};
use moe_engine::{EngineConfig, Event, Finish, Policy, Request, SamplerParams};
use moe_tokenizer::{ChatRequest, Message, PromptFormat};
use moe_vk::backend::VkBackend;
use serde_json::{Value, json};

use crate::model;
fn encode(format: &PromptFormat, r: &Run) -> Result<Vec<u32>, String> {
    let mut messages = Vec::new();
    if let Some(system) = &r.system {
        messages.push(Message::system(system.as_str()));
    }
    messages.push(Message::user(r.prompt.as_str()));
    let tokens = format
        .encode_chat(&ChatRequest {
            messages,
            reasoning_effort: r.effort,
            ..ChatRequest::default()
        })
        .map_err(|e| format!("cannot encode the prompt: {e}"))?
        .tokens;
    if r.expected.is_some_and(|n| n != tokens.len() as u64) {
        return Err(format!("{}: prompt length {}", r.name, tokens.len()));
    }
    Ok(tokens)
}

pub(crate) fn digest(tokens: &[u32]) -> String {
    let bytes: Vec<_> = tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    moe_pack::Digest::of(&bytes).to_string()
}

/// Arguments of `moe batch`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// The runs: a JSON file `{"runs": [{"name", "prompt" | "prompt_file", "max_tokens",
    /// "seed", "temperature", "draft", "draft_sources", "copy_rows", "copy_edits", "copy_blocks", "sure_source", "keep_shortlist", "final_stretch_us",
    /// "draft_shortlist",
    /// "draft_shortlist_in_step", "kernel_tuning", "time_limit_s"}, ...]}` (all but `name` and
    /// the prompt optional).
    #[arg(long)]
    runs: PathBuf,
    /// File that gets one JSON line per finished run (appended).
    #[arg(long)]
    out: PathBuf,
    /// Only the runs whose names contain this text.
    #[arg(long)]
    only: Option<String>,
    /// Do not compute: walk the kernel cache (`--kernel-cache`) for the runs. The model is
    /// loaded and every run goes through its programs, so that each kernel the runs need is
    /// looked up in the cache and, where a shader compiler is there, compiled into it; no
    /// kernel runs and no result is written (the output file gets one line per run that says
    /// so, and the list of the kernels at the end). `this`: for the device of this machine.
    /// A device name (`radeon-8060s-radv`): for that device, whose identity the backend
    /// reports so that it chooses the kernels that device would. Without a shader compiler
    /// the walk is a check: it lists the kernels the cache lacks and fails if there are any.
    #[arg(long, value_name = "DEVICE")]
    kernel_cache_for: Option<String>,
    /// Trace each guarded submission to a new file. Safety checks always run.
    #[arg(long)]
    submission_trace: Option<PathBuf>,
    /// Check the profile cache without opening Vulkan or loading weights.
    #[arg(long)]
    verify_cache_only: bool,
    #[command(flatten)]
    backend: model::BackendArgs,
}

/// The backend shared by the engines of the runs, one at a time.
pub(crate) struct Shared<B = VkBackend> {
    inner: Arc<Mutex<B>>,
    desc: ModelDesc,
    /// Conversations opened and not closed (closed at the end of a run).
    open: Arc<Mutex<BTreeSet<ConversationId>>>,
}

impl<B> Clone for Shared<B> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            desc: self.desc.clone(),
            open: self.open.clone(),
        }
    }
}
impl<B: Backend> Shared<B> {
    pub(crate) fn new(backend: B) -> Self {
        Shared {
            desc: backend.desc().clone(),
            inner: Arc::new(Mutex::new(backend)),
            open: Arc::new(Mutex::new(BTreeSet::new())),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, B> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn mark(&self, conversation: ConversationId, open: bool) {
        let mut set = match self.open.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if open {
            set.insert(conversation);
        } else {
            set.remove(&conversation);
        }
    }

    /// Closes what the last run left open.
    pub(crate) fn close_all(&self) -> Result<Vec<ConversationId>, String> {
        let left: Vec<ConversationId> = match self.open.lock() {
            Ok(mut g) => std::mem::take(&mut *g).into_iter().collect(),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner())
                .into_iter()
                .collect(),
        };
        let mut b = self.lock();
        for c in &left {
            b.close(*c).map_err(|e| e.to_string())?;
        }
        Ok(left)
    }
}

impl<B: Backend> Backend for Shared<B> {
    type Error = B::Error;
    type Checkpoint = B::Checkpoint;

    fn desc(&self) -> &ModelDesc {
        &self.desc
    }
    fn open(&mut self, conversation: ConversationId) -> Result<(), Self::Error> {
        self.lock().open(conversation)?;
        self.mark(conversation, true);
        Ok(())
    }
    fn close(&mut self, conversation: ConversationId) -> Result<(), Self::Error> {
        let r = self.lock().close(conversation);
        self.mark(conversation, false);
        r
    }
    fn committed_len(&self, conversation: ConversationId) -> Option<Position> {
        self.lock().committed_len(conversation)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<PassOutput, Self::Error> {
        self.lock().forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Self::Error> {
        self.lock().commit(rows)
    }
    fn checkpoint(
        &mut self,
        conversation: ConversationId,
    ) -> Result<Self::Checkpoint, Self::Error> {
        self.lock().checkpoint(conversation)
    }
    fn rollback(
        &mut self,
        conversation: ConversationId,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(), Self::Error> {
        self.lock().rollback(conversation, checkpoint)
    }
    fn export_state(&self, conversation: ConversationId) -> Result<ConversationState, Self::Error> {
        self.lock().export_state(conversation)
    }
    fn import_state(
        &mut self,
        conversation: ConversationId,
        state: ConversationState,
    ) -> Result<(), Self::Error> {
        self.lock().import_state(conversation, state)?;
        self.mark(conversation, true);
        Ok(())
    }
    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, Self::Error> {
        self.lock().mtp_draft(conversation, first_token, steps)
    }
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass, Self::Error> {
        self.lock().forward_picked(rows, specs, options)
    }
    fn expect_pair(&mut self, next: bool) {
        self.lock().expect_pair(next);
    }
    fn ahead_seconds(&self) -> f64 {
        self.lock().ahead_seconds()
    }
    fn behind_seconds(&self) -> f64 {
        self.lock().behind_seconds()
    }
    fn write_times(&self) -> moe_core::WriteTimes {
        self.lock().write_times()
    }
    fn set_draft_shortlist(&mut self, conversation: ConversationId, tokens: &[TokenId]) {
        self.lock().set_draft_shortlist(conversation, tokens);
    }
    fn mtp_draft_with(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, Self::Error> {
        self.lock()
            .mtp_draft_with(conversation, first_token, steps, picker)
    }
    fn drafts_together(&self) -> usize {
        self.lock().drafts_together()
    }
    fn mtp_draft_group(
        &mut self,
        asks: &[moe_core::DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>, Self::Error> {
        self.lock().mtp_draft_group(asks, picker)
    }
    fn prefill_chunk(&self) -> Option<usize> {
        self.lock().prefill_chunk()
    }
    fn takes_chain(&mut self, rows: usize) -> Result<bool, Self::Error> {
        self.lock().takes_chain(rows)
    }
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask, Self::Error> {
        let conversation = request.conversation;
        let task = self.lock().prefill_begin(request)?;
        self.mark(conversation, true);
        Ok(task)
    }
    fn prefill_step(
        &mut self,
        task: &mut PrefillTask,
    ) -> Result<PrefillStep<Self::Checkpoint>, Self::Error> {
        self.lock().prefill_step(task)
    }
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<Position, Self::Error> {
        self.lock().prefill_abort(task)
    }
    fn state_size(&self, conversation: ConversationId) -> Option<StateSize> {
        self.lock().state_size(conversation)
    }
    fn checkpoint_capacity(&self) -> Option<usize> {
        self.lock().checkpoint_capacity()
    }
    fn checkpoint_bytes(&self, checkpoint: &Self::Checkpoint) -> Option<u64> {
        self.lock().checkpoint_bytes(checkpoint)
    }
    fn save_image(
        &mut self,
        conversation: ConversationId,
        points: &[&Self::Checkpoint],
        known: &[&moe_core::StateImage],
    ) -> Result<Option<moe_core::StateImage>, Self::Error> {
        self.lock().save_image(conversation, points, known)
    }
    fn load_image(
        &mut self,
        conversation: ConversationId,
        image: &moe_core::StateImage,
        point: usize,
    ) -> Result<bool, Self::Error> {
        let loaded = self.lock().load_image(conversation, image, point)?;
        self.mark(conversation, loaded);
        Ok(loaded)
    }
    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        checkpoint: Option<&Self::Checkpoint>,
    ) -> Result<(), Self::Error> {
        self.lock().fork(from, to, checkpoint)?;
        self.mark(to, true);
        Ok(())
    }
}

/// One run of the list.
struct Run {
    system: Option<String>,
    effort: Option<moe_tokenizer::ReasoningEffort>,
    expected: Option<u64>,
    name: String,
    prompt: String,
    max_tokens: u32,
    seed: Option<u64>,
    temperature: Option<f32>,
    draft: Policy,
    sources: String,
    /// `--copy-rows` for this run (default: the one of the command line).
    copy_rows: Option<usize>,
    /// `--copy-edits` for this run (default: the one of the command line).
    copy_edits: Option<bool>,
    /// Blocks for this run, where the command line or the profile has them on.
    copy_blocks: Option<bool>,
    /// `--sure-source` for this run.
    sure_source: Option<bool>,
    /// `--keep-shortlist` for this run.
    keep_shortlist: Option<bool>,
    /// `final_stretch_us` of the device profile for this run.
    final_stretch_us: Option<u32>,
    chain: bool,
    /// `join_draft`: a draft of one step goes in one submission with its pass (default: the
    /// profile's; only with a profile that has it, the start proves its kernel).
    join: Option<bool>,
    shortlist: bool,
    /// Draw from the short list inside the submission of the draft step (the default).
    shortlist_in_step: bool,
    tuning: Option<String>,
    time_limit_s: Option<f64>,
}

fn runs_of(path: &PathBuf, profile: Option<&crate::profile::Profile>) -> Result<Vec<Run>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if let Some(p) = profile {
        for run in v["runs"].as_array_mut().ok_or("expected runs array")? {
            if !run.is_object()
                || run.get("kernel_tuning").is_some()
                || run.get("draft_shortlist").is_some_and(|x| x != true)
                || run
                    .get("draft_shortlist_in_step")
                    .is_some_and(|x| x != true)
            {
                return Err("incompatible profile run".into());
            }
            if run.get("draft").is_none() {
                run["draft"] = json!(p.policy());
            }
            if run.get("draft_shortlist").is_none() {
                run["draft_shortlist"] = json!(true);
            }
        }
    }
    let base = path.parent().map(PathBuf::from).unwrap_or_default();
    parse_runs(&v, &base)
}
fn parse_runs(v: &Value, base: &std::path::Path) -> Result<Vec<Run>, String> {
    let list = v["runs"]
        .as_array()
        .ok_or_else(|| "the run file needs a list `runs`".to_owned())?;
    let mut out = Vec::new();
    for (i, r) in list.iter().enumerate() {
        let name = r["name"]
            .as_str()
            .ok_or_else(|| format!("run {i}: no name"))?
            .to_owned();
        let prompt = match (r["prompt"].as_str(), r["prompt_file"].as_str()) {
            (Some(p), _) => p.to_owned(),
            (None, Some(f)) => {
                let p = base.join(f);
                std::fs::read_to_string(&p)
                    .map_err(|e| format!("run {name}: {}: {e}", p.display()))?
                    .trim()
                    .to_owned()
            }
            (None, None) => return Err(format!("run {name}: no prompt")),
        };
        let draft = model::parse_draft(r["draft"].as_str().unwrap_or("gate"))?;
        let sources = r["draft_sources"].as_str().unwrap_or("all").to_owned();
        if !["all", "mtp", "lookup"].contains(&sources.as_str()) {
            return Err(format!("run {name}: draft_sources {sources:?}"));
        }
        let copy_rows = match r.get("copy_rows") {
            None => None,
            Some(v) => Some(model::parse_copy_rows(&v.to_string())?),
        };
        if r.get("draft_chain").is_some() || r.get("series").is_some() {
            return Err("select chained drafts through the profile".into());
        }
        out.push(Run {
            system: r["system"].as_str().map(String::from),
            effort: match r["effort"].as_str() {
                None => None,
                Some("low") => Some(moe_tokenizer::ReasoningEffort::Low),
                Some("max") => Some(moe_tokenizer::ReasoningEffort::Max),
                _ => return Err("invalid effort".into()),
            },
            expected: r["expected_prompt_tokens"].as_u64(),
            name,
            prompt,
            max_tokens: u32::try_from(r["max_tokens"].as_u64().unwrap_or(256))
                .map_err(|e| e.to_string())?,
            seed: r["seed"].as_u64(),
            temperature: r["temperature"].as_f64().map(|t| t as f32),
            draft,
            sources,
            copy_rows,
            copy_edits: r["copy_edits"].as_bool(),
            copy_blocks: r["copy_blocks"].as_bool(),
            sure_source: r["sure_source"].as_bool(),
            keep_shortlist: r["keep_shortlist"].as_bool(),
            final_stretch_us: match &r["final_stretch_us"] {
                Value::Null => None,
                v => Some(
                    v.as_u64()
                        .and_then(|us| u32::try_from(us).ok())
                        .filter(|us| *us <= crate::profile::MAX_STRETCH_US)
                        .ok_or("final_stretch_us: 0 to 5000")?,
                ),
            },
            chain: false,
            join: r.get("join_draft").and_then(Value::as_bool),
            shortlist: r["draft_shortlist"].as_bool().unwrap_or(false),
            shortlist_in_step: r["draft_shortlist_in_step"].as_bool().unwrap_or(true),
            // A tuning file relative to the run file, like the prompt files
            // (the names `device`, `standard`, ... and absolute paths as they are).
            tuning: r["kernel_tuning"].as_str().map(|t| {
                if t.ends_with(".json") && !std::path::Path::new(t).is_absolute() {
                    base.join(t).display().to_string()
                } else {
                    t.to_owned()
                }
            }),
            time_limit_s: r["time_limit_s"].as_f64(),
        });
    }
    Ok(out)
}

pub fn run(args: &Args) -> Result<String, String> {
    let mut backend_args = args.backend.clone();
    backend_args.resolve_profile()?;
    if args.verify_cache_only {
        let n = moe_vk::compile::Compiler::new(backend_args.kernel_cache_dir())
            .pin_replay(crate::profile::KEYS)
            .map_err(crate::profile::open_error)?;
        return Ok(format!("profile cache: {n} verified"));
    }
    if backend_args.users.is_some_and(|n| n > 1) {
        return Err("--users: batch runs write one conversation at a time".into());
    }
    let mut runs = runs_of(&args.runs, backend_args.profile.as_ref())?;
    let stretch = backend_args.profile.as_ref().map(|p| p.final_stretch());
    for r in &mut runs {
        r.final_stretch_us = r.final_stretch_us.or(stretch);
    }
    let t_load = Instant::now();
    if let Some(device) = &args.kernel_cache_for {
        backend_args.cache_walk =
            Some(moe_vk::device::WalkDevice::from_name(device).map_err(|e| e.to_string())?);
        // A walk is a matter of the Vulkan backend; never fall back to the reference.
        backend_args.backend = model::BackendKind::Vulkan;
    }
    let walking = backend_args.cache_walk.is_some();
    if let Some(p) = &backend_args.profile {
        for r in &mut runs {
            r.chain = p.chain;
            if r.join == Some(true) && !p.join {
                return Err(format!("{}: join_draft needs a profile with join", r.name));
            }
            r.join = Some(r.join.unwrap_or(p.join));
        }
    }
    if !walking {
        moe_vk::audit::start_guarded(
            args.submission_trace.as_deref(),
            backend_args.profile.as_ref().is_some_and(|p| p.direct),
        )?;
        moe_engine::enable_audit();
    }
    let loaded = model::load(&args.model, None, &backend_args)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mut base = model::engine_config(&loaded, Policy::Gate);
    if backend_args.profile.is_some() {
        base.max_active = 1;
        base.max_held = 1;
    }
    let model::Loaded {
        backend, tokenizer, ..
    } = loaded;
    let model::AnyBackend::Vulkan(vk) = backend else {
        return Err("batch runs need the Vulkan backend".to_owned());
    };
    let shared = Shared::new(*vk);
    let format = PromptFormat::new(&tokenizer).map_err(|e| format!("prompt format: {e}"))?;
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .map_err(|e| format!("{}: {e}", args.out.display()))?;
    let mut line = |v: &Value| -> Result<(), String> {
        writeln!(out, "{v}")
            .and_then(|()| out.flush())
            .map_err(|e| format!("{}: {e}", args.out.display()))
    };
    let setup = &loaded.memory_plan;
    line(&json!({
        "setup":setup,
        "batch": args.runs.display().to_string(),
        "backend": base.backend_name,
        "load_seconds": load_s,
        "runs": runs.len(),
    }))?;
    let first_tuning = shared.lock().kernel_tuning().clone();
    let mut done = 0usize;
    let mut failed = 0usize;
    for r in &runs {
        if args.only.as_deref().is_some_and(|o| !r.name.contains(o)) {
            continue;
        }
        let tokens = encode(&format, r)?;
        let result = one(&shared, &base, tokens, r, &first_tuning);
        let left = shared.close_all()?;
        let lost = shared.lock().gpu().is_lost();
        let mut v = match result {
            // A walk computes nothing: what the run returned is void and not written.
            Ok(_) if walking => json!({
                "name": r.name,
                "kernel_cache_walk": "the programs of this run were walked; nothing was computed",
            }),
            Ok(v) => v,
            Err(e) => {
                failed += 1;
                json!({ "name": r.name, "error": e })
            }
        };
        v["conversations_closed_after"] = json!(left);
        line(&v)?;
        done += 1;
        if lost {
            return Err(format!(
                "the device was lost in run {}; the batch stops ({done} runs written)",
                r.name
            ));
        }
    }
    if let Some(walk) = shared.lock().kernel_cache_walk() {
        let report = walk.to_json();
        line(&json!({ "kernel_cache_walk": report }))?;
        eprintln!(
            "batch: walked {done} runs for the kernel cache of `{}`: {} kernels from the cache, {} compiled, {} missing, {} not created on this device; nothing was computed",
            walk.device,
            walk.from_cache,
            walk.compiled.len(),
            walk.missing.len(),
            walk.not_created.len()
        );
        for (hash, id) in &walk.missing {
            eprintln!("batch: missing in the kernel cache: {hash}.spv ({id})");
        }
        if !walk.missing.is_empty() {
            return Err(format!(
                "{} kernels are missing in the kernel cache (listed in {})",
                walk.missing.len(),
                args.out.display()
            ));
        }
        if failed > 0 {
            return Err(format!(
                "{failed} runs ended with an error: the walk did not reach all of their kernels (see {})",
                args.out.display()
            ));
        }
        return Ok(String::new());
    }
    eprintln!("batch: {done} runs, results in {}", args.out.display());
    Ok(String::new())
}

fn one(
    shared: &Shared,
    base: &EngineConfig,
    prompt: Vec<u32>,
    r: &Run,
    first_tuning: &moe_vk::kernel_choice::KernelTuning,
) -> Result<Value, String> {
    {
        let mut b = shared.lock();
        b.set_draft_chain(r.chain);
        b.set_join(r.join.unwrap_or(false));
        b.set_final_stretch(r.final_stretch_us.unwrap_or(0));
        b.set_draft_shortlist_enabled(r.shortlist);
        b.set_draft_shortlist_in_step(r.shortlist_in_step);
        let tuning = match &r.tuning {
            Some(t) => moe_vk::kernel_choice::KernelTuning::from_arg(t)
                .map_err(|e| e.to_string())?
                .unwrap_or_else(|| first_tuning.clone()),
            None => first_tuning.clone(),
        };
        if *b.kernel_tuning() != tuning {
            b.set_kernel_tuning(tuning).map_err(|e| e.to_string())?;
        }
    }
    let mut config = base.clone();
    config.draft = r.draft;

    match r.sources.as_str() {
        "mtp" => config.lookup = false,
        "lookup" => config.mtp = false,
        _ => {}
    }
    if let Some(rows) = r.copy_rows {
        config.copy = moe_engine::CopyConfig {
            edits: config.copy.edits,
            blocks: if rows > 0 { config.copy.blocks } else { 0 },
            ..moe_engine::CopyConfig::up_to(rows)
        };
    }
    if let Some(on) = r.copy_edits {
        config.copy.edits = on;
    }
    if r.copy_blocks == Some(false) {
        config.copy.blocks = 0;
    }
    if let Some(on) = r.sure_source {
        config.sure_source = if on { model::SURE } else { 0.0 };
    }
    if let Some(on) = r.keep_shortlist {
        config.shortlist_keep = on;
    }

    let before = shared.lock().chain_steps();
    let joined = shared.lock().joined_passes();
    let gpu_before = shared.lock().gpu_totals().clone();
    let engine = moe_engine::Engine::start(shared.clone(), config)
        .map_err(|e| format!("cannot start the engine: {e}"))?;
    let mut sampler = engine
        .recommended_sampling()
        .cloned()
        .unwrap_or_else(SamplerParams::default);
    if let Some(t) = r.temperature {
        sampler.temperature = t;
    }

    let started = Instant::now();
    let generation = engine
        .generate(Request {
            prompt,
            sampler: sampler.clone(),
            seed: r.seed,
            max_tokens: r.max_tokens,
            stop_sequences: Vec::new(),
            logprobs: None,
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
    let mut tokens = Vec::new();
    let mut summary = None;
    let mut timed_out = false;
    while let Some(event) = generation.recv() {
        match event {
            Event::Prompt { .. } => {}
            Event::Token { id, .. } => {
                tokens.push(id);
                if !timed_out
                    && r.time_limit_s
                        .is_some_and(|l| started.elapsed().as_secs_f64() > l)
                {
                    timed_out = true;
                    generation.cancel();
                }
            }
            Event::End(end) => {
                summary = Some(end);
                break;
            }
        }
    }
    let summary = summary.ok_or("the engine stopped before the generation ended")?;
    let finish = match &summary.finish {
        Finish::Eos | Finish::StopSequence(_) => "stop".to_owned(),
        Finish::Length => "length".to_owned(),
        Finish::Cancelled => "cancelled".to_owned(),
        Finish::Error(message) => format!("error: {message}"),
    };
    let stats = engine.stats();
    let backend_name = engine.backend_name().to_owned();
    engine.shutdown();
    drop(engine);

    let after = shared.lock().chain_steps();
    let (pairs, missed) = shared.lock().joined_passes();
    let gpu_after = shared.lock().gpu_totals().clone();
    let gpu: BTreeMap<String, f64> = gpu_after
        .iter()
        .map(|(k, v)| (k.clone(), v - gpu_before.get(k).copied().unwrap_or(0.0)))
        .filter(|(_, v)| *v > 0.0)
        .collect();
    let seconds = summary.generation_time.as_secs_f64();
    let passes = stats.passes.max(1) as f64;
    Ok(json!({
        "name": r.name,
        "backend": backend_name,
        "draft": format!("{:?}", r.draft),
        "draft_sources": r.sources,
        "copy_rows": r.copy_rows,
        "copy_edits": r.copy_edits,
        "copy_blocks": r.copy_blocks,
        "sure_source": r.sure_source,
        "keep_shortlist": r.keep_shortlist,
        "final_stretch_us": r.final_stretch_us,
        "draft_chain":r.chain,"chain_steps":after-before,
        "joined_passes":pairs-joined.0,"joined_missed":missed-joined.1,
        "draft_shortlist": r.shortlist,
        "draft_shortlist_in_step": r.shortlist_in_step,
        "kernels": shared.lock().kernel_tuning().name,
        "tokens": tokens,
        "tokens_sha256_le":digest(&tokens),
        "finish_reason": finish,
        "time_limit_reached": timed_out,
        "seed": summary.seed,
        "temperature": f64::from(sampler.temperature),
        "usage": {
            "prompt_tokens": summary.prompt_tokens,
            "completion_tokens": summary.completion_tokens,
        },
        "timings": {
            "prompt_s": summary.prompt_time.as_secs_f64(),
            "generation_s": seconds,
            "tokens_per_second": if seconds > 0.0 { f64::from(summary.completion_tokens) / seconds } else { 0.0 },
        },
        "tokens_per_pass": f64::from(summary.completion_tokens) / passes,
        "engine": stats.to_json(),
        "gpu_seconds": gpu,
    }))
}
