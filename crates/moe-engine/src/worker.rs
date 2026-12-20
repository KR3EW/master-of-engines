//! The worker thread: queue, conversations, reading in chunks, writing with the draft driver.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_draft::{
    CostTable, DraftRequest, DraftSource, DraftToken, Driver, DriverConfig, FinishReason,
    LookupConfig, LookupSource, ModelDraft, Policy, Proposal, RowModel, StopRules, TokenPicker,
};
use moe_sample::{LogprobSpace, SamplerParams};

use crate::stats::{EngineStats, SourceCounters};
use crate::types::{EngineConfig, Event, Finish, Request, Summary, TokenLogprob};

/// Where the events of one generation go.
pub(crate) trait Sink: Send {
    /// Hands an event over; `false` if nobody listens any more.
    fn send(&mut self, event: Event) -> bool;
    /// `true` once the receiver asked to stop or went away.
    fn cancelled(&self) -> bool;
}

/// What the handle sends to the worker.
pub(crate) enum Command {
    Generate(Request, Box<dyn Sink>),
    Shutdown,
}

/// Checkpoints kept per conversation.
const MAX_CHECKPOINTS: usize = 8;

/// Acceptance the MTP block claims for each of its tokens. The backend returns greedy draft
/// tokens without probabilities; the gate corrects this claim from what it observes.
const MTP_CONFIDENCE: f32 = 0.5;

/// A conversation the backend holds.
struct ConvRec<C> {
    /// The committed tokens; always as long as the backend's committed length.
    tokens: Vec<u32>,
    /// Checkpoints by committed length, ascending.
    checkpoints: Vec<(usize, C)>,
    /// A request is reading or writing it.
    busy: bool,
    /// Logical time of the last use.
    last_used: u64,
}

#[derive(Default)]
struct Counters {
    prefill_passes: u64,
    prefill_rows: u64,
    mtp_calls: u64,
    mtp_steps: u64,
    mtp_errors: u64,
    prefill_seconds: f64,
    pass_seconds: f64,
    mtp_seconds: f64,
}

/// The backend and everything that mirrors its state.
struct Core<B: Backend> {
    backend: B,
    convs: HashMap<u64, ConvRec<B::Checkpoint>>,
    options: PassOptions,
    /// Rows and chosen tokens of the most recent writing pass.
    rows: Vec<moe_draft::Row>,
    picked: Vec<u32>,
    counters: Counters,
    /// (steps, seconds) of MTP draft calls the gate has not seen yet.
    mtp_observed: Vec<(usize, f64)>,
}

/// Sampler settings of one conversation.
struct PickEntry {
    params: SamplerParams,
    seed: u64,
    logprobs: Option<u32>,
}

/// State shared between the picker, the adapter and the worker (one thread).
#[derive(Default)]
struct Shared {
    picks: RefCell<HashMap<u64, PickEntry>>,
    /// Log probabilities of the rows of the running pass, in the order of the picker calls.
    row_logprobs: RefCell<Vec<Option<TokenLogprob>>>,
    /// Log probabilities of committed tokens by (conversation, position of the token).
    logprobs: RefCell<HashMap<(u64, u64), TokenLogprob>>,
    /// First failure of the picker in the running pass.
    error: RefCell<Option<String>>,
    /// Predicted outputs by conversation: (prompt length, predicted tokens).
    predictions: RefCell<HashMap<u64, (usize, Vec<u32>)>>,
}

/// Acceptance the prediction source claims for its tokens; the gate corrects it.
const PREDICTION_CONFIDENCE: f32 = 0.9;

/// Tokens that must agree with the prediction before it is proposed further.
const PREDICTION_ANCHOR: usize = 8;

/// Draft source: the output the caller predicted, for as long as the real output follows it.
struct PredictionSource(Rc<Shared>);

impl DraftSource for PredictionSource {
    fn name(&self) -> &str {
        "prediction"
    }

    fn propose(&mut self, conversation: u64, history: &[u32], max_len: usize, out: &mut Proposal) {
        let predictions = self.0.predictions.borrow();
        let Some((prompt_len, tokens)) = predictions.get(&conversation) else {
            return;
        };
        let Some(done) = history.len().checked_sub(*prompt_len) else {
            return;
        };
        if done >= tokens.len() {
            return;
        }
        let anchor = done.min(PREDICTION_ANCHOR);
        if history[history.len() - anchor..] != tokens[done - anchor..done] {
            return;
        }
        for &token in tokens[done..].iter().take(max_len) {
            out.push_chain(token, PREDICTION_CONFIDENCE);
        }
    }
}

/// The sampler of `moe-sample` with seed and filters per conversation.
struct Picker(Rc<Shared>);

impl Picker {
    fn fail(&self, message: String) -> u32 {
        self.0.error.borrow_mut().get_or_insert(message);
        self.0.row_logprobs.borrow_mut().push(None);
        0
    }
}

impl TokenPicker for Picker {
    fn pick(&self, conversation: u64, position: u64, logits: &[f32]) -> u32 {
        let picks = self.0.picks.borrow();
        let Some(entry) = picks.get(&conversation) else {
            return self.fail(format!("conversation {conversation} has no sampler"));
        };
        let choice = match moe_sample::sample(logits, &entry.params, entry.seed, position) {
            Ok(choice) => choice,
            Err(error) => return self.fail(format!("sampling failed: {error}")),
        };
        let logprob = match entry.logprobs {
            None => None,
            Some(top) => {
                match moe_sample::logprobs(
                    logits,
                    &entry.params,
                    choice.token,
                    top as usize,
                    LogprobSpace::Model,
                ) {
                    Ok(l) => Some(TokenLogprob {
                        logprob: l.chosen.logprob as f32,
                        top: l.top.iter().map(|t| (t.token, t.logprob as f32)).collect(),
                    }),
                    Err(error) => return self.fail(format!("log probabilities failed: {error}")),
                }
            }
        };
        self.0.row_logprobs.borrow_mut().push(logprob);
        choice.token
    }
}

/// What the adapter can fail with.
#[derive(Debug)]
enum ModelError {
    Backend(String),
    Sample(String),
    State(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Backend(m) => write!(f, "backend: {m}"),
            ModelError::Sample(m) => write!(f, "{m}"),
            ModelError::State(m) => write!(f, "engine state: {m}"),
        }
    }
}

fn backend_error(error: impl std::fmt::Display) -> ModelError {
    ModelError::Backend(error.to_string())
}

/// [`RowModel`] of `moe-draft` on a [`Backend`] of `moe-core`. The row of `moe-draft` carries
/// its input token, the row of `moe-core` does not; this is the place where they meet.
struct Adapter<B: Backend> {
    core: Rc<RefCell<Core<B>>>,
    shared: Rc<Shared>,
    vocab: u32,
    mtp_depth: u32,
}

impl<B: Backend> RowModel for Adapter<B> {
    type Error = ModelError;

    fn vocab_size(&self) -> u32 {
        self.vocab
    }

    fn prefill(&mut self, conversation: u64, tokens: &[u32]) -> Result<(), ModelError> {
        // The worker has read the prompt in chunks already; only check that it did.
        let core = self.core.borrow();
        match core.convs.get(&conversation) {
            Some(rec) if rec.tokens == tokens => Ok(()),
            Some(rec) => Err(ModelError::State(format!(
                "conversation {conversation} holds {} tokens, the prompt needs {}",
                rec.tokens.len(),
                tokens.len()
            ))),
            None => Err(ModelError::State(format!(
                "conversation {conversation} is not open"
            ))),
        }
    }

    fn run_pass(
        &mut self,
        rows: &[moe_draft::Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<u32>,
    ) -> Result<(), ModelError> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let requests: Vec<RowRequest> = rows
            .iter()
            .map(|r| RowRequest {
                row: Row {
                    conversation: r.conversation,
                    position: r.position,
                    parent: r.parent,
                },
                token: r.token,
                logits: true,
            })
            .collect();
        let started = Instant::now();
        let output = core
            .backend
            .forward(&requests, &core.options)
            .map_err(backend_error)?;
        self.shared.row_logprobs.borrow_mut().clear();
        self.shared.error.borrow_mut().take();
        picked.clear();
        for (index, row) in rows.iter().enumerate() {
            let logits = output.logits(index).ok_or_else(|| {
                ModelError::Backend(format!("the pass returned no logits for row {index}"))
            })?;
            picked.push(picker.pick(row.conversation, row.position + 1, logits));
        }
        if let Some(message) = self.shared.error.borrow_mut().take() {
            return Err(ModelError::Sample(message));
        }
        core.counters.pass_seconds += started.elapsed().as_secs_f64();
        core.rows.clear();
        core.rows.extend_from_slice(rows);
        core.picked.clone_from(picked);
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), ModelError> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        core.backend.commit(accepted).map_err(backend_error)?;
        let mut row_logprobs = self.shared.row_logprobs.borrow_mut();
        for &index in accepted {
            let row = core
                .rows
                .get(index as usize)
                .ok_or_else(|| ModelError::State(format!("row {index} is not in the pass")))?;
            let rec = core.convs.get_mut(&row.conversation).ok_or_else(|| {
                ModelError::State(format!("conversation {} is not open", row.conversation))
            })?;
            rec.tokens.push(row.token);
            if let Some(logprob) = row_logprobs.get_mut(index as usize).and_then(Option::take) {
                self.shared
                    .logprobs
                    .borrow_mut()
                    .insert((row.conversation, row.position + 1), logprob);
            }
        }
        for request in requests {
            if self.mtp_depth == 0 || request.depth == 0 {
                continue;
            }
            let (Some(row), Some(&first)) = (
                core.rows.get(request.row as usize).copied(),
                core.picked.get(request.row as usize),
            ) else {
                continue;
            };
            // The MTP block drafts from the committed end of the conversation.
            let at_end = core
                .convs
                .get(&row.conversation)
                .is_some_and(|rec| rec.tokens.len() as u64 == row.position + 1);
            if !at_end {
                continue;
            }
            let steps = request.depth.min(self.mtp_depth) as usize;
            let started = Instant::now();
            match core.backend.mtp_draft(row.conversation, first, steps) {
                Ok(draft) => {
                    let seconds = started.elapsed().as_secs_f64();
                    core.counters.mtp_calls += 1;
                    core.counters.mtp_steps += draft.tokens.len() as u64;
                    core.counters.mtp_seconds += seconds;
                    core.mtp_observed.push((draft.tokens.len(), seconds));
                    drafts.push(ModelDraft {
                        row: request.row,
                        tokens: draft
                            .tokens
                            .iter()
                            .map(|&token| DraftToken {
                                token,
                                confidence: MTP_CONFIDENCE,
                            })
                            .collect(),
                    });
                }
                // A failed draft costs speed, not correctness: write on without it.
                Err(_) => core.counters.mtp_errors += 1,
            }
        }
        Ok(())
    }

    fn max_draft_depth(&self) -> u32 {
        self.mtp_depth
    }

    fn draft_step_cost_s(&self) -> f64 {
        if self.mtp_depth > 0 {
            CostTable::PLANNING_MODEL_DRAFT_STEP_S
        } else {
            0.0
        }
    }

    fn release(&mut self, _conversation: u64) {
        // The worker decides when a conversation leaves the backend: finished conversations
        // are held for prefix reuse.
    }
}

/// A request that was admitted.
struct Job {
    conv: u64,
    request: Request,
    sink: Box<dyn Sink>,
    seed: u64,
    cached: u32,
    admitted: Instant,
    prompt_time: Duration,
    /// Set once the prompt is read and the driver has the conversation.
    writing_since: Option<Instant>,
    sent: u32,
}

#[derive(Default)]
struct Totals {
    requests: u64,
    completed: u64,
    cancelled: u64,
    failed: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    seeds_chosen: u64,
    last_seed: Option<u64>,
}

struct Worker<B: Backend> {
    config: EngineConfig,
    core: Rc<RefCell<Core<B>>>,
    shared: Rc<Shared>,
    driver: Driver<Adapter<B>, Picker>,
    waiting: VecDeque<(Request, Box<dyn Sink>)>,
    jobs: Vec<Job>,
    next_conv: u64,
    clock: u64,
    totals: Totals,
    stats: Arc<Mutex<EngineStats>>,
    queued: Arc<AtomicUsize>,
}

/// A seed for a request that brought none. 53 bits, so that it survives JSON clients that
/// keep numbers as doubles and can be sent back to reproduce the output.
fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.write_u128(nanos);
    hasher.finish() >> 11
}

/// Saves a checkpoint at the committed length `position`, keeping at most
/// [`MAX_CHECKPOINTS`] spread over the conversation.
fn save_checkpoint<B: Backend>(
    backend: &mut B,
    conversation: u64,
    rec: &mut ConvRec<B::Checkpoint>,
    position: usize,
) -> Result<(), String> {
    if position == 0 || rec.checkpoints.last().is_some_and(|(p, _)| *p == position) {
        return Ok(());
    }
    let checkpoint = backend
        .checkpoint(conversation)
        .map_err(|e| e.to_string())?;
    rec.checkpoints.push((position, checkpoint));
    if rec.checkpoints.len() > MAX_CHECKPOINTS {
        // Drop the inner checkpoint whose neighbours are closest together.
        let drop = (1..rec.checkpoints.len() - 1)
            .min_by_key(|&i| rec.checkpoints[i + 1].0 - rec.checkpoints[i - 1].0)
            .unwrap_or(0);
        rec.checkpoints.remove(drop);
    }
    Ok(())
}

/// Closes idle conversations, least recently used first, until at most `keep` are left.
fn evict<B: Backend>(core: &mut Core<B>, keep: usize) {
    loop {
        let idle = core.convs.values().filter(|rec| !rec.busy).count();
        if idle <= keep {
            return;
        }
        let Some(oldest) = core
            .convs
            .iter()
            .filter(|(_, rec)| !rec.busy)
            .min_by_key(|(_, rec)| rec.last_used)
            .map(|(&id, _)| id)
        else {
            return;
        };
        core.convs.remove(&oldest);
        let _ = core.backend.close(oldest);
    }
}

impl<B: Backend> Worker<B> {
    fn new(
        backend: B,
        config: EngineConfig,
        stats: Arc<Mutex<EngineStats>>,
        queued: Arc<AtomicUsize>,
    ) -> Self {
        let desc = backend.desc();
        let vocab = u32::try_from(desc.vocab).unwrap_or(u32::MAX);
        let drafting = config.draft != Policy::Off;
        let mtp_depth = match (&desc.mtp, drafting && config.mtp) {
            (Some(mtp), true) => u32::try_from(mtp.depth).unwrap_or(u32::MAX),
            _ => 0,
        };
        let core = Rc::new(RefCell::new(Core {
            backend,
            convs: HashMap::new(),
            options: PassOptions {
                mtp_context: mtp_depth > 0,
            },
            rows: Vec::new(),
            picked: Vec::new(),
            counters: Counters::default(),
            mtp_observed: Vec::new(),
        }));
        let shared = Rc::new(Shared::default());
        let adapter = Adapter {
            core: Rc::clone(&core),
            shared: Rc::clone(&shared),
            vocab,
            mtp_depth,
        };
        let mut driver = Driver::new(
            adapter,
            Picker(Rc::clone(&shared)),
            DriverConfig {
                policy: config.draft,
                max_rows_per_pass: config.max_rows_per_pass.max(1),
                measure_pass_time: true,
                ..DriverConfig::default()
            },
        );
        if drafting {
            // Cannot fail: the driver takes far more sources than these.
            if config.lookup {
                let _ = driver.add_source(Box::new(LookupSource::new(LookupConfig::default())));
            }
            let _ = driver.add_source(Box::new(PredictionSource(Rc::clone(&shared))));
        }
        Worker {
            config,
            core,
            shared,
            driver,
            waiting: VecDeque::new(),
            jobs: Vec::new(),
            next_conv: 1,
            clock: 0,
            totals: Totals::default(),
            stats,
            queued,
        }
    }

    fn idle(&self) -> bool {
        self.jobs.is_empty() && self.waiting.is_empty()
    }

    /// Finds the conversation a prompt is read into: the idle conversation that shares the
    /// longest reusable prefix with it, or a new one. Returns the conversation and the number
    /// of prompt tokens that are already committed.
    fn place(&mut self, prompt: &[u32]) -> Result<(u64, usize), String> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        // The last prompt token is the input of the first writing row.
        let limit = prompt.len() - 1;
        let mut best: Option<(u64, usize, Option<usize>)> = None;
        for (&id, rec) in &core.convs {
            if rec.busy {
                continue;
            }
            let common = rec
                .tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
                .min(limit);
            let (reuse, checkpoint) = if common == rec.tokens.len() {
                (common, None)
            } else {
                match rec.checkpoints.iter().rposition(|(p, _)| *p <= common) {
                    Some(i) => (rec.checkpoints[i].0, Some(i)),
                    None => continue,
                }
            };
            if reuse < self.config.min_reuse.max(1) {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_id, best_reuse, _)) => {
                    reuse > best_reuse || (reuse == best_reuse && id < best_id)
                }
            };
            if better {
                best = Some((id, reuse, checkpoint));
            }
        }
        self.clock += 1;
        if let Some((id, reuse, checkpoint)) = best
            && let Some(rec) = core.convs.get_mut(&id)
        {
            let rolled_back = match checkpoint {
                None => true,
                Some(i) => {
                    let ok = core.backend.rollback(id, &rec.checkpoints[i].1).is_ok();
                    if ok {
                        rec.tokens.truncate(reuse);
                        rec.checkpoints.truncate(i + 1);
                    }
                    ok
                }
            };
            if rolled_back {
                rec.busy = true;
                rec.last_used = self.clock;
                return Ok((id, reuse));
            }
            // The state of this conversation is unknown now: drop it and start fresh.
            core.convs.remove(&id);
            let _ = core.backend.close(id);
        }
        let id = self.next_conv;
        self.next_conv += 1;
        core.backend.open(id).map_err(|e| e.to_string())?;
        core.convs.insert(
            id,
            ConvRec {
                tokens: Vec::new(),
                checkpoints: Vec::new(),
                busy: true,
                last_used: self.clock,
            },
        );
        Ok((id, 0))
    }

    /// Moves waiting requests into free places.
    fn admit(&mut self) {
        while self.jobs.len() < self.config.max_active.max(1) {
            let Some((request, mut sink)) = self.waiting.pop_front() else {
                break;
            };
            self.queued.fetch_sub(1, Ordering::Relaxed);
            self.totals.requests += 1;
            if sink.cancelled() {
                self.totals.cancelled += 1;
                continue;
            }
            let seed = match request.seed {
                Some(seed) => seed,
                None => {
                    self.totals.seeds_chosen += 1;
                    fresh_seed()
                }
            };
            self.totals.last_seed = Some(seed);
            let total = u32::try_from(request.prompt.len()).unwrap_or(u32::MAX);
            self.totals.prompt_tokens += u64::from(total);
            match self.place(&request.prompt) {
                Ok((conv, reuse)) => {
                    let cached = u32::try_from(reuse).unwrap_or(u32::MAX);
                    self.totals.cached_tokens += u64::from(cached);
                    sink.send(Event::Prompt {
                        processed: cached,
                        total,
                        cached,
                    });
                    self.jobs.push(Job {
                        conv,
                        request,
                        sink,
                        seed,
                        cached,
                        admitted: Instant::now(),
                        prompt_time: Duration::ZERO,
                        writing_since: None,
                        sent: 0,
                    });
                }
                Err(message) => {
                    self.totals.failed += 1;
                    self.publish();
                    sink.send(Event::End(Summary {
                        finish: Finish::Error(message),
                        prompt_tokens: total,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        prompt_time: Duration::ZERO,
                        generation_time: Duration::ZERO,
                        seed,
                    }));
                }
            }
        }
    }

    /// Ends the job at `index`. With `keep_state` the conversation stays in the backend for
    /// prefix reuse; without, it is closed (after a failure its state is unknown).
    fn finish(&mut self, index: usize, finish: Finish, keep_state: bool) {
        let mut job = self.jobs.remove(index);
        self.driver.remove(job.conv);
        self.shared.picks.borrow_mut().remove(&job.conv);
        self.shared.predictions.borrow_mut().remove(&job.conv);
        self.clock += 1;
        {
            let mut guard = self.core.borrow_mut();
            let core = &mut *guard;
            if keep_state {
                if let Some(rec) = core.convs.get_mut(&job.conv) {
                    rec.busy = false;
                    rec.last_used = self.clock;
                }
                evict(core, self.config.max_held);
            } else {
                core.convs.remove(&job.conv);
                let _ = core.backend.close(job.conv);
            }
        }
        match finish {
            Finish::Cancelled => self.totals.cancelled += 1,
            Finish::Error(_) => self.totals.failed += 1,
            _ => self.totals.completed += 1,
        }
        self.totals.completion_tokens += u64::from(job.sent);
        let (prompt_time, generation_time) = match job.writing_since {
            Some(since) => (job.prompt_time, since.elapsed()),
            None => (job.admitted.elapsed(), Duration::ZERO),
        };
        // Whoever sees the end of a generation also sees it in the counters.
        self.publish();
        job.sink.send(Event::End(Summary {
            finish,
            prompt_tokens: u32::try_from(job.request.prompt.len()).unwrap_or(u32::MAX),
            cached_tokens: job.cached,
            completion_tokens: job.sent,
            prompt_time,
            generation_time,
            seed: job.seed,
        }));
    }

    /// Ends every job whose receiver asked to stop or went away.
    fn drop_cancelled(&mut self) {
        for index in (0..self.jobs.len()).rev() {
            if self.jobs[index].sink.cancelled() {
                self.finish(index, Finish::Cancelled, true);
            }
        }
    }

    /// Reads one chunk of the oldest prompt that is not read yet; hands the conversation to
    /// the driver once the prompt is in.
    fn prefill_one(&mut self) {
        let Some(index) = self.jobs.iter().position(|j| j.writing_since.is_none()) else {
            return;
        };
        match self.prefill_step(index) {
            Ok(None) => {}
            Ok(Some(reason)) => self.finish(index, finish_of(reason), true),
            Err(message) => self.finish(index, Finish::Error(message), false),
        }
    }

    fn prefill_step(&mut self, index: usize) -> Result<Option<FinishReason>, String> {
        let Worker {
            jobs,
            core,
            shared,
            driver,
            config,
            ..
        } = self;
        let job = &mut jobs[index];
        let prompt = &job.request.prompt;
        let target = prompt.len() - 1;
        let total = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
        {
            let mut guard = core.borrow_mut();
            let core = &mut *guard;
            let rec = core
                .convs
                .get_mut(&job.conv)
                .ok_or_else(|| format!("conversation {} is not open", job.conv))?;
            let done = rec.tokens.len();
            if done < target {
                let end = (done + config.prefill_chunk.max(1)).min(target);
                let rows: Vec<RowRequest> = (done..end)
                    .enumerate()
                    .map(|(i, position)| RowRequest {
                        row: Row {
                            conversation: job.conv,
                            position: position as u64,
                            parent: i.checked_sub(1).map(|p| p as u32),
                        },
                        token: prompt[position],
                        logits: false,
                    })
                    .collect();
                let started = Instant::now();
                core.backend
                    .forward(&rows, &core.options)
                    .map_err(|e| e.to_string())?;
                let all: Vec<u32> = (0..rows.len() as u32).collect();
                core.backend.commit(&all).map_err(|e| e.to_string())?;
                core.counters.prefill_seconds += started.elapsed().as_secs_f64();
                core.counters.prefill_passes += 1;
                core.counters.prefill_rows += rows.len() as u64;
                rec.tokens.extend_from_slice(&prompt[done..end]);
                save_checkpoint(&mut core.backend, job.conv, rec, end)?;
                job.sink.send(Event::Prompt {
                    processed: u32::try_from(end).unwrap_or(u32::MAX),
                    total,
                    cached: job.cached,
                });
                if end < target {
                    return Ok(None);
                }
            } else {
                // Fully cached: make sure the start of the answer can be returned to.
                save_checkpoint(&mut core.backend, job.conv, rec, target)?;
            }
        }
        shared.picks.borrow_mut().insert(
            job.conv,
            PickEntry {
                params: job.request.sampler.clone(),
                seed: job.seed,
                logprobs: job.request.logprobs,
            },
        );
        if !job.request.prediction.is_empty() {
            shared
                .predictions
                .borrow_mut()
                .insert(job.conv, (prompt.len(), job.request.prediction.clone()));
        }
        let rules = StopRules {
            eos: config.eos.clone(),
            max_new_tokens: u64::from(job.request.max_tokens),
            stop_sequences: job.request.stop_sequences.clone(),
            hook: None,
        };
        driver
            .start(job.conv, prompt, rules)
            .map_err(|e| e.to_string())?;
        job.prompt_time = job.admitted.elapsed();
        job.writing_since = Some(Instant::now());
        // Only with `max_tokens` 0: the driver ends the conversation before the first pass.
        Ok(driver.finish_reason(job.conv))
    }

    /// One writing pass over all conversations the driver holds.
    fn write_one(&mut self) {
        if self.driver.active() == 0 {
            return;
        }
        let result = self
            .driver
            .step()
            .map(|report| (report.tokens.clone(), report.finished.clone()))
            .map_err(|e| e.to_string());
        let (tokens, finished) = match result {
            Ok(parts) => parts,
            Err(message) => {
                // The pass is lost for every conversation in it.
                for index in (0..self.jobs.len()).rev() {
                    if self.jobs[index].writing_since.is_some() {
                        self.finish(index, Finish::Error(message.clone()), false);
                    }
                }
                return;
            }
        };
        for (conv, token) in tokens {
            let Some(job) = self
                .jobs
                .iter_mut()
                .find(|j| j.conv == conv && j.writing_since.is_some())
            else {
                continue;
            };
            let position = job.request.prompt.len() as u64 + u64::from(job.sent);
            let logprob = self.shared.logprobs.borrow_mut().remove(&(conv, position));
            job.sent += 1;
            job.sink.send(Event::Token { id: token, logprob });
        }
        self.shared.logprobs.borrow_mut().clear();
        for (conv, reason) in finished {
            if let Some(index) = self.jobs.iter().position(|j| j.conv == conv) {
                self.finish(index, finish_of(reason), true);
            }
        }
        let observed = std::mem::take(&mut self.core.borrow_mut().mtp_observed);
        for (steps, seconds) in observed {
            self.driver.gate_mut().observe_draft(0, steps, seconds);
        }
    }

    /// Ends everything; used when the engine stops.
    fn abort_all(&mut self, message: &str) {
        for index in (0..self.jobs.len()).rev() {
            self.finish(index, Finish::Error(message.to_owned()), false);
        }
        while let Some((request, mut sink)) = self.waiting.pop_front() {
            self.queued.fetch_sub(1, Ordering::Relaxed);
            sink.send(Event::End(Summary {
                finish: Finish::Error(message.to_owned()),
                prompt_tokens: u32::try_from(request.prompt.len()).unwrap_or(u32::MAX),
                cached_tokens: 0,
                completion_tokens: 0,
                prompt_time: Duration::ZERO,
                generation_time: Duration::ZERO,
                seed: request.seed.unwrap_or(0),
            }));
        }
    }

    /// Copies the counters to where the handle reads them.
    fn publish(&self) {
        let core = self.core.borrow();
        let driver = self.driver.stats();
        let snapshot = EngineStats {
            requests: self.totals.requests,
            completed: self.totals.completed,
            cancelled: self.totals.cancelled,
            failed: self.totals.failed,
            active: self.jobs.len() as u64,
            queued: self.waiting.len() as u64,
            held: core.convs.values().filter(|rec| !rec.busy).count() as u64,
            prompt_tokens: self.totals.prompt_tokens,
            cached_tokens: self.totals.cached_tokens,
            completion_tokens: self.totals.completion_tokens,
            prefill_passes: core.counters.prefill_passes,
            prefill_rows: core.counters.prefill_rows,
            passes: driver.passes,
            rows: driver.rows,
            mandatory_rows: driver.mandatory_rows,
            draft_rows: driver.draft_rows,
            accepted_draft_rows: driver.accepted_draft_rows,
            discarded_rows: driver.discarded_rows,
            mtp_calls: core.counters.mtp_calls,
            mtp_steps: core.counters.mtp_steps,
            mtp_errors: core.counters.mtp_errors,
            prefill_seconds: core.counters.prefill_seconds,
            pass_seconds: core.counters.pass_seconds,
            mtp_seconds: core.counters.mtp_seconds,
            seeds_chosen: self.totals.seeds_chosen,
            last_seed: self.totals.last_seed,
            sources: driver
                .sources
                .iter()
                .map(|s| SourceCounters {
                    name: s.name.clone(),
                    proposals: s.proposals,
                    proposed_tokens: s.proposed_tokens,
                    rows: s.rows(),
                    accepted: s.accepted(),
                })
                .collect(),
        };
        match self.stats.lock() {
            Ok(mut guard) => *guard = snapshot,
            Err(poisoned) => *poisoned.into_inner() = snapshot,
        }
    }
}

fn finish_of(reason: FinishReason) -> Finish {
    match reason {
        FinishReason::Eos(_) | FinishReason::Hook => Finish::Eos,
        FinishReason::StopSequence(index) => Finish::StopSequence(index),
        FinishReason::Length => Finish::Length,
    }
}

/// The body of the worker thread.
pub(crate) fn run<B: Backend>(
    backend: B,
    config: EngineConfig,
    rx: Receiver<Command>,
    stats: Arc<Mutex<EngineStats>>,
    queued: Arc<AtomicUsize>,
) {
    let mut worker = Worker::new(backend, config, stats, queued);
    worker.publish();
    'serve: loop {
        if worker.idle() {
            match rx.recv() {
                Ok(Command::Generate(request, sink)) => worker.waiting.push_back((request, sink)),
                Ok(Command::Shutdown) | Err(_) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(Command::Generate(request, sink)) => worker.waiting.push_back((request, sink)),
                Ok(Command::Shutdown) | Err(TryRecvError::Disconnected) => break 'serve,
                Err(TryRecvError::Empty) => break,
            }
        }
        worker.admit();
        worker.drop_cancelled();
        worker.prefill_one();
        worker.write_one();
        worker.publish();
    }
    worker.abort_all("the engine was shut down");
    worker.publish();
}
