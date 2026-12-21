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
use moe_vk::backend::{VkBackend, VkCheckpoint};
use serde_json::{Value, json};

use crate::model;

/// The limits of the first pass of a run, when the caller gave first uses an abort limit of
/// their own (`--first-use-abort-after`): which limits to set for it and which to go back to.
/// The limits to go back to are remembered once and stay remembered until they are set again,
/// so a run that ends before its first pass (an error while opening or reading the prompt)
/// cannot leave the raised limit to the runs after it.
#[derive(Debug, Default, PartialEq)]
struct FirstPass {
    /// Budget and abort limit to go back to, while the first-pass limit is set.
    back: Option<(f64, f64)>,
}

impl FirstPass {
    /// Before a run. `now` are budget and abort limit of the backend, `first_use` the abort
    /// limit of first uses. Returns the limits to set, if any.
    fn begin(&mut self, now: (f64, f64), first_use: f64) -> Option<(f64, f64)> {
        // A run before this one may have ended without a pass: its limit is still set, and
        // the limits to go back to are the remembered ones, not `now`.
        let (budget, abort) = *self.back.get_or_insert(now);
        if first_use > abort {
            Some((budget, first_use))
        } else {
            self.back = None;
            None
        }
    }

    /// After a pass, and when a run ended whatever way: the limits to go back to, if the
    /// first-pass limit is set.
    fn end(&mut self) -> Option<(f64, f64)> {
        self.back.take()
    }
}

/// Arguments of `moe batch`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// The runs: a JSON file `{"runs": [{"name", "prompt" | "prompt_file", "max_tokens",
    /// "seed", "temperature", "draft", "draft_sources", "draft_shortlist", "kernel_tuning",
    /// "time_limit_s"}, ...]}` (all but `name` and the prompt optional).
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
    #[command(flatten)]
    backend: model::BackendArgs,
}

/// The backend shared by the engines of the runs, one at a time.
#[derive(Clone)]
struct Shared {
    inner: Arc<Mutex<VkBackend>>,
    desc: ModelDesc,
    /// Conversations opened and not closed (closed at the end of a run).
    open: Arc<Mutex<BTreeSet<ConversationId>>>,
    /// The limits of the first pass of a run ([`FirstPass`]).
    cold: Arc<Mutex<FirstPass>>,
    /// The abort limit of first uses (`--abort-after`, or `--first-use-abort-after`).
    first_use_abort_s: f64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, VkBackend> {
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

    /// Before a run: its first pass (a fresh conversation, programs used for the first time
    /// in this engine) runs under the abort limit the caller gave first uses, if it gave
    /// one. Without `--first-use-abort-after` no limit changes.
    fn cold_start(&self) {
        let mut b = self.lock();
        let mut cold = match self.cold.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some((budget, abort)) = cold.begin(b.submission_limits(), self.first_use_abort_s) {
            b.set_submission_limits(budget, abort);
        }
    }

    /// After a pass, and at the end of a run: the limits of before the cold start.
    fn warm(&self, b: &mut VkBackend) {
        let mut cold = match self.cold.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some((budget, abort)) = cold.end() {
            b.set_submission_limits(budget, abort);
        }
    }

    /// Closes what the last run left open.
    fn close_all(&self) -> Vec<ConversationId> {
        let left: Vec<ConversationId> = match self.open.lock() {
            Ok(mut g) => std::mem::take(&mut *g).into_iter().collect(),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner())
                .into_iter()
                .collect(),
        };
        let mut b = self.lock();
        for c in &left {
            let _ = b.close(*c);
        }
        // A run that ended before its first pass still has the first-pass limit.
        self.warm(&mut b);
        left
    }
}

impl Backend for Shared {
    type Error = moe_vk::Error;
    type Checkpoint = VkCheckpoint;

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
        let mut b = self.lock();
        let r = b.forward(rows, options);
        self.warm(&mut b);
        r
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
        let mut b = self.lock();
        let r = b.forward_picked(rows, specs, options);
        self.warm(&mut b);
        r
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
    fn prefill_chunk(&self) -> Option<usize> {
        self.lock().prefill_chunk()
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
        let mut b = self.lock();
        let r = b.prefill_step(task);
        self.warm(&mut b);
        r
    }
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<Position, Self::Error> {
        self.lock().prefill_abort(task)
    }
    fn state_size(&self, conversation: ConversationId) -> Option<StateSize> {
        self.lock().state_size(conversation)
    }
    fn checkpoint_bytes(&self, checkpoint: &Self::Checkpoint) -> Option<u64> {
        self.lock().checkpoint_bytes(checkpoint)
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
    name: String,
    prompt: String,
    max_tokens: u32,
    seed: Option<u64>,
    temperature: Option<f32>,
    draft: Policy,
    sources: String,
    shortlist: bool,
    tuning: Option<String>,
    time_limit_s: Option<f64>,
}

fn runs_of(path: &PathBuf) -> Result<Vec<Run>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().map(PathBuf::from).unwrap_or_default();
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
        out.push(Run {
            name,
            prompt,
            max_tokens: u32::try_from(r["max_tokens"].as_u64().unwrap_or(256))
                .map_err(|e| e.to_string())?,
            seed: r["seed"].as_u64(),
            temperature: r["temperature"].as_f64().map(|t| t as f32),
            draft,
            sources,
            shortlist: r["draft_shortlist"].as_bool().unwrap_or(false),
            tuning: r["kernel_tuning"].as_str().map(str::to_owned),
            time_limit_s: r["time_limit_s"].as_f64(),
        });
    }
    Ok(out)
}

pub fn run(args: &Args) -> Result<String, String> {
    let runs = runs_of(&args.runs)?;
    let t_load = Instant::now();
    let mut backend_args = args.backend.clone();
    if let Some(device) = &args.kernel_cache_for {
        backend_args.cache_walk =
            Some(moe_vk::device::WalkDevice::from_name(device).map_err(|e| e.to_string())?);
        // A walk is a matter of the Vulkan backend; never fall back to the reference.
        backend_args.backend = model::BackendKind::Vulkan;
    }
    let walking = backend_args.cache_walk.is_some();
    let loaded = model::load(&args.model, None, &backend_args)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let base = model::engine_config(&loaded, Policy::Gate);
    let model::Loaded {
        backend, tokenizer, ..
    } = loaded;
    let model::AnyBackend::Vulkan(vk) = backend else {
        return Err("batch runs need the Vulkan backend".to_owned());
    };
    let desc = vk.desc().clone();
    let shared = Shared {
        inner: Arc::new(Mutex::new(*vk)),
        desc,
        open: Arc::new(Mutex::new(BTreeSet::new())),
        cold: Arc::new(Mutex::new(FirstPass::default())),
        first_use_abort_s: model::first_use_limit(
            backend_args.abort_after,
            backend_args.first_use_abort_after,
        )?,
    };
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
    line(&json!({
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
        let result = one(&shared, &base, &format, r, &first_tuning);
        let left = shared.close_all();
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
    format: &PromptFormat,
    r: &Run,
    first_tuning: &moe_vk::kernel_choice::KernelTuning,
) -> Result<Value, String> {
    {
        let mut b = shared.lock();
        b.set_draft_shortlist_enabled(r.shortlist);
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
    let gpu_before = shared.lock().gpu_totals().clone();
    shared.cold_start();
    let engine = moe_engine::Engine::start(shared.clone(), config)
        .map_err(|e| format!("cannot start the engine: {e}"))?;
    let mut sampler = engine
        .recommended_sampling()
        .cloned()
        .unwrap_or_else(SamplerParams::default);
    if let Some(t) = r.temperature {
        sampler.temperature = t;
    }
    let prompt = format
        .encode_chat(&ChatRequest {
            messages: vec![Message::user(r.prompt.as_str())],
            ..ChatRequest::default()
        })
        .map_err(|e| format!("cannot encode the prompt: {e}"))?;
    let started = Instant::now();
    let generation = engine
        .generate(Request {
            prompt: prompt.tokens,
            sampler: sampler.clone(),
            seed: r.seed,
            max_tokens: r.max_tokens,
            stop_sequences: Vec::new(),
            logprobs: None,
            prediction: Vec::new(),
            cache_key: None,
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
        "draft_shortlist": r.shortlist,
        "kernels": shared.lock().kernel_tuning().name,
        "tokens": tokens,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The limits a batch was started with.
    const SET: (f64, f64) = (0.2, 0.3);

    #[test]
    fn without_a_limit_for_first_uses_no_limit_changes() {
        let mut first = FirstPass::default();
        // `--abort-after` is the limit of first uses too.
        assert_eq!(first.begin(SET, SET.1), None);
        assert_eq!(first.end(), None);
        assert_eq!(first, FirstPass::default());
    }

    #[test]
    fn the_first_pass_gets_its_limit_and_the_run_goes_back() {
        let mut first = FirstPass::default();
        assert_eq!(first.begin(SET, 30.0), Some((0.2, 30.0)));
        assert_eq!(first.end(), Some(SET), "after the first pass");
        assert_eq!(first.end(), None, "only once");
    }

    /// A run that ends before any pass (it failed while opening its conversation or reading
    /// its prompt) leaves the first-pass limit on the backend. The next run must not take
    /// that for the limit to go back to.
    #[test]
    fn a_run_without_a_pass_does_not_leave_its_limit_to_the_next() {
        let mut first = FirstPass::default();
        assert_eq!(first.begin(SET, 30.0), Some((0.2, 30.0)));
        // No pass, no end: the backend still has (0.2, 30.0) when the next run begins.
        assert_eq!(first.begin((0.2, 30.0), 30.0), Some((0.2, 30.0)));
        assert_eq!(first.end(), Some(SET));
        // And when the end of the run is noted, the next run starts from the set limits.
        assert_eq!(first.begin(SET, 30.0), Some((0.2, 30.0)));
        assert_eq!(first.end(), Some(SET));
        assert_eq!(first.begin(SET, 30.0), Some((0.2, 30.0)));
        assert_eq!(first.end(), Some(SET));
    }
}
