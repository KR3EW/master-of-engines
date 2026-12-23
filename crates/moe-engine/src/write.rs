//! Writing one conversation step by step on a backend, the way the engine writes.
//!
//! [`ConversationWriter`] is the write path of the engine for a caller that drives one
//! conversation itself, without the worker thread and its queue: the same adapter between the
//! draft driver of `moe-draft` and the backend, the same draft sources (context lookup, the
//! model's MTP block), the same acceptance rule, the same prompt reading in steps. Every token
//! is chosen on the host by a [`Choose`] from the full row of logits of its position, and every
//! accepted token is handed to a hook together with that row, so that a caller can compare it
//! with another backend or a reference ([`ConversationWriter::step`]).
//!
//! The conversation can be cut back to any committed length ([`ConversationWriter::truncate`]):
//! the writer returns to the nearest checkpoint before it and reads the rest again, which gives
//! the same state as never having gone further.
//!
//! ```text
//! let mut writer = ConversationWriter::new(backend, chooser, WriteConfig::default());
//! writer.begin(&prompt, 64)?;                        // reads all but the last prompt token
//! while !writer.finished() {
//!     writer.step(&mut |t| compare(t.position, t.token, t.logits))?;
//! }
//! writer.truncate(prompt.len() + 10)?;               // back to ten written tokens
//! ```

use std::cell::RefCell;
use std::rc::Rc;

use moe_core::{Backend, ConversationId, PassOptions, PrefillRequest};
use moe_draft::{
    CostTable, DraftSource, Driver, DriverConfig, FinishReason, LookupConfig, LookupSource, Policy,
    Stats, StopRules, TokenPicker,
};

use crate::worker::{
    Adapter, ConvRec, Core, MAX_CHECKPOINTS, ModelError, Shared, keep_checkpoint, save_checkpoint,
    settle_checkpoints,
};

/// Picks the token of a row from its logits; the position is that of the chosen token. A pure
/// function of its inputs (as `moe_sample::sample` with a fixed seed), so that the output does
/// not depend on which rows are drafted.
pub trait Choose {
    /// The token, or why none could be chosen.
    fn choose(&self, logits: &[f32], position: u64) -> Result<u32, String>;
}

impl<F: Fn(&[f32], u64) -> Result<u32, String>> Choose for F {
    fn choose(&self, logits: &[f32], position: u64) -> Result<u32, String> {
        self(logits, position)
    }
}

/// How a [`ConversationWriter`] writes.
#[derive(Clone, Debug, PartialEq)]
pub struct WriteConfig {
    /// The conversation ID on the backend.
    pub conversation: ConversationId,
    /// How draft rows are chosen ([`Policy::Off`]: none).
    pub draft: Policy,
    /// Draft from earlier occurrences in the context.
    pub lookup: bool,
    /// Draft with the model's MTP block, if it has one (greedy drafts; every draft token claims
    /// the confidence the engine gives greedy MTP drafts).
    pub mtp: bool,
    /// Largest number of rows of a writing pass.
    pub max_rows_per_pass: usize,
    /// Prompt tokens per prefill chunk; `0`: the backend's preference.
    pub prefill_chunk: usize,
    /// The cost table the draft gate decides from. `None`: the engine's default, corrected by
    /// measured pass times (as in a server). A fixed table makes the number of passes
    /// independent of the machine; the tokens never depend on it.
    pub cost: Option<CostTable>,
}

impl Default for WriteConfig {
    /// The engine's settings with a measured cost table.
    fn default() -> Self {
        WriteConfig {
            conversation: 1,
            draft: Policy::Gate,
            lookup: true,
            mtp: true,
            max_rows_per_pass: 16,
            prefill_chunk: 0,
            cost: None,
        }
    }
}

/// What can go wrong while writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriteError {
    /// The backend failed.
    Backend(String),
    /// The [`Choose`] failed.
    Choose(String),
    /// The writer was used in a way it does not support (with what was wrong).
    Usage(String),
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::Backend(m) => write!(f, "backend: {m}"),
            WriteError::Choose(m) => write!(f, "choosing a token failed: {m}"),
            WriteError::Usage(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for WriteError {}

fn from_model(error: ModelError) -> WriteError {
    match error {
        ModelError::Sample(m) => WriteError::Choose(m),
        other => WriteError::Backend(other.to_string()),
    }
}

fn from_driver(error: moe_draft::Error<ModelError>) -> WriteError {
    match error {
        moe_draft::Error::Model(inner) => from_model(inner),
        other => WriteError::Usage(other.to_string()),
    }
}

/// An accepted token with the row of logits it was chosen from (the distribution the
/// verification checked at its position).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CheckedToken<'a> {
    /// Position of the token in the conversation.
    pub position: u64,
    /// The token.
    pub token: u32,
    /// Logits of the row before it (`V` values).
    pub logits: &'a [f32],
}

/// What one [`ConversationWriter::step`] wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// The tokens it delivered, in order (at least one unless the generation had ended).
    pub tokens: Vec<u32>,
    /// Why the generation ended in this step, if it did.
    pub finished: Option<FinishReason>,
}

/// The token picker of the driver on a [`Choose`]; a failure ends the pass with an error.
struct ChoosePicker<C> {
    chooser: C,
    shared: Rc<Shared>,
}

impl<C: Choose> TokenPicker for ChoosePicker<C> {
    fn pick(&self, _conversation: u64, position: u64, logits: &[f32]) -> u32 {
        self.shared.row_logprobs.borrow_mut().push(None);
        match self.chooser.choose(logits, position) {
            Ok(token) => token,
            Err(message) => {
                self.shared.error.borrow_mut().get_or_insert(message);
                0
            }
        }
    }
}

/// Writes one conversation on a backend the way the engine writes (see the module
/// documentation).
pub struct ConversationWriter<B: Backend, C: Choose> {
    core: Rc<RefCell<Core<B>>>,
    driver: Driver<Adapter<B>, ChoosePicker<C>>,
    conversation: ConversationId,
    prefill_chunk: usize,
    /// The driver writes the conversation.
    writing: bool,
    measure: bool,
    mtp_depth: u32,
}

impl<B: Backend, C: Choose> ConversationWriter<B, C> {
    /// A writer on `backend` that chooses tokens with `chooser`.
    pub fn new(backend: B, chooser: C, config: WriteConfig) -> Self {
        let desc = backend.desc();
        let vocab = u32::try_from(desc.vocab).unwrap_or(u32::MAX);
        let drafting = config.draft != Policy::Off;
        let mtp_depth = match (&desc.mtp, drafting && config.mtp) {
            (Some(mtp), true) => u32::try_from(mtp.depth).unwrap_or(u32::MAX),
            _ => 0,
        };
        let prefill_chunk = match config.prefill_chunk {
            0 => backend
                .prefill_chunk()
                .unwrap_or(moe_core::DEFAULT_PREFILL_CHUNK),
            n => n,
        }
        .max(1);
        let mut core = Core::new(
            backend,
            PassOptions {
                mtp_context: mtp_depth > 0,
            },
        );
        core.keep_logits = true;
        let core = Rc::new(RefCell::new(core));
        let shared = Rc::new(Shared::new(&[]));
        let adapter = Adapter {
            core: Rc::clone(&core),
            shared: Rc::clone(&shared),
            vocab,
            mtp_depth,
            mtp_coupled: false,
            backend_picks: false,
            clock: moe_draft::MonotonicClock::shared(),
            ahead_s: 0.0,
        };
        let measure = config.cost.is_none();
        let mut driver = Driver::new(
            adapter,
            ChoosePicker { chooser, shared },
            DriverConfig {
                policy: config.draft,
                max_rows_per_pass: config.max_rows_per_pass.max(1),
                measure_pass_time: measure,
                cost: config.cost.unwrap_or_default(),
                ..DriverConfig::default()
            },
        );
        if drafting && config.lookup {
            // Cannot fail: the driver takes far more sources than one.
            let _ = driver.add_source(Box::new(LookupSource::new(LookupConfig::default())));
        }
        ConversationWriter {
            core,
            driver,
            conversation: config.conversation,
            prefill_chunk,
            writing: false,
            measure,
            mtp_depth,
        }
    }

    /// Adds a draft source (before the first [`ConversationWriter::begin`]).
    ///
    /// # Errors
    /// If the driver takes no more sources.
    pub fn add_source(&mut self, source: Box<dyn DraftSource>) -> Result<(), WriteError> {
        self.driver
            .add_source(source)
            .map(|_| ())
            .map_err(from_driver)
    }

    /// Depth of the MTP drafts (0: none).
    pub fn mtp_depth(&self) -> u32 {
        self.mtp_depth
    }

    /// Rows per prefill chunk.
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Counters of the driver (passes, rows, accepted drafts per source and depth).
    pub fn stats(&self) -> &Stats {
        self.driver.stats()
    }

    /// Prompt rows read so far (prefill, also after [`ConversationWriter::truncate`]).
    pub fn prefill_rows(&self) -> u64 {
        self.core.borrow().counters.prefill_rows
    }

    /// The committed tokens of the conversation.
    pub fn tokens(&self) -> Vec<u32> {
        self.core
            .borrow()
            .convs
            .get(&self.conversation)
            .map(|rec| rec.tokens.clone())
            .unwrap_or_default()
    }

    /// Whether the generation started with [`ConversationWriter::begin`] has ended.
    pub fn finished(&self) -> bool {
        !self.writing || self.driver.finish_reason(self.conversation).is_some()
    }

    /// Runs `f` on the backend.
    pub fn with_backend<R>(&self, f: impl FnOnce(&B) -> R) -> R {
        f(&self.core.borrow().backend)
    }

    /// Brings the committed state of the conversation to exactly `tokens`: keeps the common
    /// prefix of what it holds, goes back to the nearest checkpoint before the first
    /// difference (or starts over) and reads the rest in prefill steps. Ends a running
    /// generation.
    ///
    /// # Errors
    /// If the backend fails; the conversation is then closed.
    pub fn read(&mut self, tokens: &[u32]) -> Result<(), WriteError> {
        self.stop_writing();
        let conversation = self.conversation;
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let result = (|| -> Result<(), String> {
            if !core.convs.contains_key(&conversation) {
                core.backend.open(conversation).map_err(|e| e.to_string())?;
                core.convs.insert(conversation, ConvRec::new(None, 0));
            }
            core.make_checkpoint_room(conversation, MAX_CHECKPOINTS + 2);
            let rec = core
                .convs
                .get_mut(&conversation)
                .ok_or("the conversation is not open")?;
            let common = rec
                .tokens
                .iter()
                .zip(tokens)
                .take_while(|(a, b)| a == b)
                .count();
            if rec.tokens.len() > common {
                match rec.checkpoints.iter().rposition(|(p, _)| *p <= common) {
                    Some(i) => {
                        core.backend
                            .rollback(conversation, &rec.checkpoints[i].1)
                            .map_err(|e| e.to_string())?;
                        rec.tokens.truncate(rec.checkpoints[i].0);
                        rec.checkpoints.truncate(i + 1);
                    }
                    None => {
                        core.backend
                            .close(conversation)
                            .map_err(|e| e.to_string())?;
                        core.backend.open(conversation).map_err(|e| e.to_string())?;
                        rec.tokens.clear();
                        rec.checkpoints.clear();
                    }
                }
                core.counters.rollbacks += 1;
            }
            let done = rec.tokens.len();
            if done == tokens.len() {
                return Ok(());
            }
            let chunk = self.prefill_chunk;
            let checkpoints_at: Vec<u64> = (done + chunk..tokens.len())
                .step_by(chunk)
                .chain(std::iter::once(tokens.len()))
                .map(|p| p as u64)
                .collect();
            let mut task = core
                .backend
                .prefill_begin(PrefillRequest {
                    conversation,
                    tokens: tokens[done..].to_vec(),
                    checkpoints_at,
                    outputs: Vec::new(),
                    options: core.options,
                    chunk,
                })
                .map_err(|e| e.to_string())?;
            loop {
                let step = match core.backend.prefill_step(&mut task) {
                    Ok(step) => step,
                    Err(e) => {
                        let _ = core.backend.prefill_abort(task);
                        return Err(e.to_string());
                    }
                };
                let committed = usize::try_from(step.committed).unwrap_or(usize::MAX);
                if committed > tokens.len() {
                    return Err("the prefill committed more than the prompt".to_owned());
                }
                if committed > rec.tokens.len() {
                    core.counters.prefill_rows += (committed - rec.tokens.len()) as u64;
                    rec.tokens
                        .extend_from_slice(&tokens[rec.tokens.len()..committed]);
                }
                // The checkpoints of earlier chunks first: they lie before those of this one.
                settle_checkpoints(rec, false);
                for (position, checkpoint) in step.checkpoints {
                    keep_checkpoint(
                        rec,
                        usize::try_from(position).unwrap_or(usize::MAX),
                        checkpoint,
                    );
                }
                settle_checkpoints(rec, step.done);
                core.counters.prefill_steps += 1;
                if step.done {
                    break;
                }
            }
            if rec.tokens != tokens {
                return Err("the prefill did not end at the prompt".to_owned());
            }
            Ok(())
        })();
        if let Err(message) = result {
            core.convs.remove(&conversation);
            let _ = core.backend.close(conversation);
            return Err(WriteError::Backend(message));
        }
        Ok(())
    }

    /// Cuts the conversation back to its first `len` committed tokens (see
    /// [`ConversationWriter::read`]). Ends a running generation.
    ///
    /// # Errors
    /// If `len` is beyond the committed end, or the backend fails.
    pub fn truncate(&mut self, len: usize) -> Result<(), WriteError> {
        let tokens = self.tokens();
        if len > tokens.len() {
            return Err(WriteError::Usage(format!(
                "cannot cut {} tokens to {len}",
                tokens.len()
            )));
        }
        self.read(&tokens[..len])
    }

    /// Starts writing after `text` (at least one token): reads all but its last token (reusing
    /// what the conversation holds, see [`ConversationWriter::read`]) and lets the driver write
    /// at most `max_new_tokens` tokens.
    ///
    /// # Errors
    /// If `text` is empty or the backend fails.
    pub fn begin(&mut self, text: &[u32], max_new_tokens: u64) -> Result<(), WriteError> {
        if text.is_empty() {
            return Err(WriteError::Usage(
                "writing needs at least one token to start from".to_owned(),
            ));
        }
        self.read(&text[..text.len() - 1])?;
        {
            let mut core = self.core.borrow_mut();
            let conversation = self.conversation;
            let core = &mut *core;
            if let Some(rec) = core.convs.get_mut(&conversation) {
                let at = rec.tokens.len();
                save_checkpoint(&mut core.backend, conversation, rec, at)
                    .map_err(WriteError::Backend)?;
            }
        }
        self.driver
            .start(
                self.conversation,
                text,
                StopRules::max_new_tokens(max_new_tokens),
            )
            .map_err(from_driver)?;
        self.writing = true;
        Ok(())
    }

    /// One writing pass. Calls `hook` for every accepted token, in order, with the logits it
    /// was chosen from; a checkpoint is taken at the committed end before the pass, so that a
    /// later [`ConversationWriter::truncate`] into this pass reads little again.
    ///
    /// # Errors
    /// If no generation runs, the chooser or the backend fails.
    pub fn step(
        &mut self,
        hook: &mut dyn FnMut(CheckedToken<'_>),
    ) -> Result<StepReport, WriteError> {
        if !self.writing {
            return Err(WriteError::Usage("no generation runs".to_owned()));
        }
        if let Some(reason) = self.driver.finish_reason(self.conversation) {
            return Ok(StepReport {
                tokens: Vec::new(),
                finished: Some(reason),
            });
        }
        {
            let mut guard = self.core.borrow_mut();
            let core = &mut *guard;
            let conversation = self.conversation;
            core.accepted.clear();
            if let Some(rec) = core.convs.get_mut(&conversation) {
                let at = rec.tokens.len();
                save_checkpoint(&mut core.backend, conversation, rec, at)
                    .map_err(WriteError::Backend)?;
            }
        }
        let report = self.driver.step().map_err(from_driver)?;
        let tokens: Vec<u32> = report
            .tokens
            .iter()
            .filter(|(c, _)| *c == self.conversation)
            .map(|&(_, t)| t)
            .collect();
        let finished = report
            .finished
            .iter()
            .find(|(c, _)| *c == self.conversation)
            .map(|&(_, r)| r);
        let accepted = std::mem::take(&mut self.core.borrow_mut().accepted);
        for (position, token, logits) in &accepted {
            hook(CheckedToken {
                position: *position,
                token: *token,
                logits,
            });
        }
        if self.measure {
            let observed = std::mem::take(&mut self.core.borrow_mut().mtp_observed);
            for (steps, seconds) in observed {
                self.driver.gate_mut().observe_draft(0, steps, seconds);
            }
        } else {
            self.core.borrow_mut().mtp_observed.clear();
        }
        Ok(StepReport { tokens, finished })
    }

    fn stop_writing(&mut self) {
        if self.writing {
            self.driver.remove(self.conversation);
            self.writing = false;
        }
    }
}
