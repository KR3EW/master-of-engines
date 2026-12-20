//! The write path the way the engine writes: the draft driver of `moe-draft` on a backend.
//!
//! [`DriverWriter`] puts the [`moe_draft::Driver`] (proposals from the context lookup and the
//! model's own multi-token-prediction head, the cost gate, the exact acceptance rule) on top
//! of any [`Backend`] and hands every delivered token to the comparison together with the
//! logits it was chosen from. This is the loop the engine runs per conversation; the engine's
//! own adapter is private to it, so the few lines that connect the driver to a backend are
//! repeated here.
//!
//! Two deliberate differences from a live server, both without influence on the tokens:
//!
//! - The gate decides from a fixed cost table instead of measured pass times
//!   ([`DraftSettings::cost`]). The tokens do not depend on the gate (drafts are verified
//!   exactly), but the number of rounds would depend on the speed of the machine; with a fixed
//!   table the whole result file is reproducible.
//! - After a mismatch the comparison forces the reference token. The writer then returns to
//!   the checkpoint taken at the start of the round, feeds the kept tokens again and restarts
//!   the conversation in the driver, which drops the draft of the model head for that round.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use moe_core::{Backend, ConversationId, PassOptions, Row, RowRequest};
use moe_draft::{
    CostTable, DraftRequest, DraftToken, Driver, DriverConfig, LookupConfig, LookupSource,
    ModelDraft, Policy, RowModel, Stats, StopRules, TokenPicker,
};

use crate::read::EVAL_CONVERSATION;
use crate::write::{Chooser, Writer, WriterError};

/// Acceptance the model head claims for each of its draft tokens; the gate corrects it from
/// what it observes (the engine uses the same value).
const MTP_CONFIDENCE: f32 = 0.5;

/// How the candidate drafts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftSettings {
    /// How rows are chosen.
    pub policy: Policy,
    /// Draft from earlier occurrences in the context.
    pub lookup: bool,
    /// Draft with the model's own multi-token-prediction head, if it has one.
    pub mtp: bool,
    /// Largest number of rows per pass.
    pub max_rows_per_pass: usize,
    /// Rows per pass when a prompt is read.
    pub prefill_chunk: usize,
    /// The cost table the gate decides from.
    pub cost: CostTable,
}

impl Default for DraftSettings {
    /// The defaults of the engine, with the planning cost table.
    fn default() -> Self {
        DraftSettings {
            policy: Policy::Gate,
            lookup: true,
            mtp: true,
            max_rows_per_pass: 16,
            prefill_chunk: 64,
            cost: CostTable::planning_baseline(),
        }
    }
}

impl DraftSettings {
    /// A description for the result file.
    pub fn describe(&self, mtp_depth: usize) -> String {
        let policy = match self.policy {
            Policy::Gate => String::from("gate"),
            Policy::FixedDepth(depth) => format!("fixed-depth-{depth}"),
            Policy::All => String::from("all"),
            Policy::Off => String::from("off"),
        };
        format!(
            "moe-draft driver: policy {policy}, lookup {}, mtp depth {mtp_depth}, up to {} rows per pass, fixed cost table ({} s per pass + {} s per row)",
            if self.lookup { "on" } else { "off" },
            self.max_rows_per_pass,
            self.cost.pass_base_s,
            self.cost.row_s,
        )
    }
}

/// The backend side shared by the driver's model and the writer.
struct Inner<B: Backend> {
    backend: B,
    options: PassOptions,
    prefill_chunk: usize,
    /// Tokens the backend holds as committed state of the conversation.
    held: Vec<u32>,
    /// Checkpoint at the start of the most recent round: (committed length, checkpoint).
    round_start: Option<(usize, B::Checkpoint)>,
    /// Rows and logits of the most recent pass.
    rows: Vec<moe_draft::Row>,
    picked: Vec<u32>,
    pass_logits: Vec<f32>,
    /// Logits of the accepted rows since the writer last collected them, in order.
    accepted_logits: Vec<f32>,
    /// Rows read while placing prompts (prefill), for the counters.
    prefill_rows: u64,
}

fn backend_error(error: impl fmt::Display) -> WriterError {
    WriterError::Backend(error.to_string())
}

fn driver_error(error: moe_draft::Error<WriterError>) -> WriterError {
    match error {
        moe_draft::Error::Model(inner) => inner,
        other => WriterError::Backend(other.to_string()),
    }
}

impl<B: Backend> Inner<B> {
    fn vocab(&self) -> usize {
        self.backend.desc().vocab
    }

    /// Brings the committed state to exactly `tokens`, reusing what the backend holds.
    fn place(&mut self, tokens: &[u32]) -> Result<(), WriterError> {
        let conversation = EVAL_CONVERSATION;
        let common = self
            .held
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let open = self.backend.committed_len(conversation).is_some();
        if !open {
            self.backend.open(conversation).map_err(backend_error)?;
            self.held.clear();
            self.round_start = None;
        } else if self.held.len() > common {
            match &self.round_start {
                Some((length, checkpoint)) if *length <= common => {
                    self.backend
                        .rollback(conversation, checkpoint)
                        .map_err(backend_error)?;
                    self.held.truncate(*length);
                }
                _ => {
                    self.backend.close(conversation).map_err(backend_error)?;
                    self.backend.open(conversation).map_err(backend_error)?;
                    self.held.clear();
                    self.round_start = None;
                }
            }
        }
        let mut requests = Vec::with_capacity(self.prefill_chunk);
        while self.held.len() < tokens.len() {
            let start = self.held.len();
            let end = (start + self.prefill_chunk.max(1)).min(tokens.len());
            requests.clear();
            for (index, position) in (start..end).enumerate() {
                requests.push(RowRequest {
                    row: Row {
                        conversation,
                        position: position as u64,
                        parent: index.checked_sub(1).map(|p| p as u32),
                    },
                    token: tokens[position],
                    logits: false,
                });
            }
            self.backend
                .forward(&requests, &self.options)
                .map_err(backend_error)?;
            let all: Vec<u32> = (0..requests.len() as u32).collect();
            self.backend.commit(&all).map_err(backend_error)?;
            self.held.extend_from_slice(&tokens[start..end]);
            self.prefill_rows += requests.len() as u64;
        }
        Ok(())
    }
}

/// [`RowModel`] of `moe-draft` on a [`Backend`] of `moe-core` that keeps the logits of every
/// accepted row.
struct EvalModel<B: Backend> {
    inner: Rc<RefCell<Inner<B>>>,
    /// First failure of the chooser in the running pass (shared with the picker).
    chooser_error: Rc<RefCell<Option<String>>>,
    vocab: u32,
    mtp_depth: u32,
}

impl<B: Backend> RowModel for EvalModel<B> {
    type Error = WriterError;

    fn vocab_size(&self) -> u32 {
        self.vocab
    }

    fn prefill(&mut self, _conversation: u64, tokens: &[u32]) -> Result<(), WriterError> {
        self.inner.borrow_mut().place(tokens)
    }

    fn run_pass(
        &mut self,
        rows: &[moe_draft::Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<u32>,
    ) -> Result<(), WriterError> {
        let mut guard = self.inner.borrow_mut();
        let inner = &mut *guard;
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
        let output = inner
            .backend
            .forward(&requests, &inner.options)
            .map_err(backend_error)?;
        let vocab = inner.vocab();
        inner.pass_logits.clear();
        self.chooser_error.borrow_mut().take();
        picked.clear();
        for (index, row) in rows.iter().enumerate() {
            let logits = output.logits(index).ok_or_else(|| {
                WriterError::Backend(format!("the pass returned no logits for row {index}"))
            })?;
            if logits.len() != vocab {
                return Err(WriterError::Backend(format!(
                    "row {index} has {} logits, the vocabulary {vocab}",
                    logits.len()
                )));
            }
            inner.pass_logits.extend_from_slice(logits);
            picked.push(picker.pick(row.conversation, row.position + 1, logits));
        }
        if let Some(message) = self.chooser_error.borrow_mut().take() {
            return Err(WriterError::Chooser(message));
        }
        inner.rows.clear();
        inner.rows.extend_from_slice(rows);
        inner.picked.clone_from(picked);
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), WriterError> {
        let mut guard = self.inner.borrow_mut();
        let inner = &mut *guard;
        inner.backend.commit(accepted).map_err(backend_error)?;
        let vocab = inner.vocab();
        for &index in accepted {
            let row = *inner
                .rows
                .get(index as usize)
                .ok_or(WriterError::Unsupported("accepted row outside the pass"))?;
            inner.held.push(row.token);
            let at = index as usize * vocab;
            let logits = inner
                .pass_logits
                .get(at..at + vocab)
                .ok_or(WriterError::Unsupported("accepted row without logits"))?;
            inner.accepted_logits.extend_from_slice(logits);
        }
        for request in requests {
            if self.mtp_depth == 0 || request.depth == 0 {
                continue;
            }
            let (Some(row), Some(&first)) = (
                inner.rows.get(request.row as usize).copied(),
                inner.picked.get(request.row as usize),
            ) else {
                continue;
            };
            // The head drafts from the committed end of the conversation.
            if inner.held.len() as u64 != row.position + 1 {
                continue;
            }
            let steps = request.depth.min(self.mtp_depth) as usize;
            let draft = inner
                .backend
                .mtp_draft(row.conversation, first, steps)
                .map_err(backend_error)?;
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
        // The writer decides when the backend lets go of the conversation: a forced token
        // continues from the state held here.
    }
}

/// A [`Chooser`] as the token picker of the driver. A failure is kept and reported after the
/// pass, because the picker itself cannot fail.
struct EvalPicker<C: Chooser> {
    chooser: C,
    error: Rc<RefCell<Option<String>>>,
}

impl<C: Chooser> TokenPicker for EvalPicker<C> {
    fn pick(&self, _conversation: u64, position: u64, logits: &[f32]) -> u32 {
        match self.chooser.choose(logits, position) {
            Ok(token) => token,
            Err(message) => {
                self.error.borrow_mut().get_or_insert(message);
                0
            }
        }
    }
}

/// Writes with the draft driver of `moe-draft`, the way the engine writes.
pub struct DriverWriter<B: Backend, C: Chooser> {
    driver: Driver<EvalModel<B>, EvalPicker<C>>,
    inner: Rc<RefCell<Inner<B>>>,
    conversation: ConversationId,
    prompt: Vec<u32>,
    written: Vec<u32>,
    /// Tokens the driver may still deliver in its current conversation.
    remaining: usize,
    /// The driver's conversation has to be (re)started before the next round.
    restart: bool,
    description: String,
}

impl<B: Backend, C: Chooser> DriverWriter<B, C> {
    /// Wraps a backend. The model head drafts only if `settings.mtp` is set and the model
    /// has one.
    pub fn new(backend: B, chooser: C, settings: DraftSettings) -> Self {
        let desc = backend.desc();
        let vocab = u32::try_from(desc.vocab).unwrap_or(u32::MAX);
        let drafting = settings.policy != Policy::Off;
        let mtp_depth = match (&desc.mtp, drafting && settings.mtp) {
            (Some(mtp), true) => u32::try_from(mtp.depth).unwrap_or(u32::MAX),
            _ => 0,
        };
        let inner = Rc::new(RefCell::new(Inner {
            backend,
            options: PassOptions {
                mtp_context: mtp_depth > 0,
            },
            prefill_chunk: settings.prefill_chunk.max(1),
            held: Vec::new(),
            round_start: None,
            rows: Vec::new(),
            picked: Vec::new(),
            pass_logits: Vec::new(),
            accepted_logits: Vec::new(),
            prefill_rows: 0,
        }));
        let chooser_error = Rc::new(RefCell::new(None));
        let model = EvalModel {
            inner: Rc::clone(&inner),
            chooser_error: Rc::clone(&chooser_error),
            vocab,
            mtp_depth,
        };
        let picker = EvalPicker {
            chooser,
            error: chooser_error,
        };
        let mut driver = Driver::new(
            model,
            picker,
            DriverConfig {
                policy: settings.policy,
                max_rows_per_pass: settings.max_rows_per_pass.max(1),
                measure_pass_time: false,
                cost: settings.cost,
                ..DriverConfig::default()
            },
        );
        if drafting && settings.lookup {
            // Cannot fail: the driver takes far more sources than one.
            let _ = driver.add_source(Box::new(LookupSource::new(LookupConfig::default())));
        }
        DriverWriter {
            driver,
            inner,
            conversation: EVAL_CONVERSATION,
            prompt: Vec::new(),
            written: Vec::new(),
            remaining: 0,
            restart: true,
            description: settings.describe(mtp_depth as usize),
        }
    }

    /// What the writer does, for the result file.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Adds a further draft source (the engine adds, for example, the output a caller
    /// predicted). Add sources before the first prompt.
    pub fn add_source(
        &mut self,
        source: Box<dyn moe_draft::DraftSource>,
    ) -> Result<(), WriterError> {
        self.driver
            .add_source(source)
            .map(|_| ())
            .map_err(driver_error)
    }

    /// Counters of the driver (passes, rows, accepted drafts per source and depth).
    pub fn stats(&self) -> &Stats {
        self.driver.stats()
    }

    /// Rows read while placing prompts and forced tokens.
    pub fn prefill_rows(&self) -> u64 {
        self.inner.borrow().prefill_rows
    }

    fn restart_conversation(&mut self, budget: usize) -> Result<(), WriterError> {
        self.driver.remove(self.conversation);
        let mut text = self.prompt.clone();
        text.extend_from_slice(&self.written);
        self.driver
            .start(
                self.conversation,
                &text,
                StopRules::max_new_tokens(budget as u64),
            )
            .map_err(driver_error)?;
        self.remaining = budget;
        self.restart = false;
        Ok(())
    }
}

impl<B: Backend, C: Chooser> Writer for DriverWriter<B, C> {
    type Error = WriterError;

    fn vocab(&self) -> usize {
        self.inner.borrow().vocab()
    }

    fn start(&mut self, prompt: &[u32]) -> Result<(), WriterError> {
        if prompt.is_empty() {
            return Err(WriterError::Unsupported(
                "the prompt needs at least one token",
            ));
        }
        self.driver.remove(self.conversation);
        self.prompt = prompt.to_vec();
        self.written.clear();
        self.restart = true;
        // Read the prompt now, so that a round only writes.
        self.inner.borrow_mut().place(&prompt[..prompt.len() - 1])
    }

    fn round(
        &mut self,
        max: usize,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<f32>,
    ) -> Result<(), WriterError> {
        if max == 0 {
            return Err(WriterError::Unsupported("a round needs room for one token"));
        }
        if self.prompt.is_empty() {
            return Err(WriterError::Unsupported("round before start"));
        }
        if self.restart || self.remaining != max {
            self.restart_conversation(max)?;
        }
        {
            let mut inner = self.inner.borrow_mut();
            let length = inner.held.len();
            let checkpoint = inner
                .backend
                .checkpoint(self.conversation)
                .map_err(backend_error)?;
            inner.round_start = Some((length, checkpoint));
            inner.accepted_logits.clear();
        }
        let report = self.driver.step().map_err(driver_error)?;
        let first = tokens.len();
        tokens.extend(
            report
                .tokens
                .iter()
                .filter(|(c, _)| *c == self.conversation)
                .map(|&(_, t)| t),
        );
        let got = tokens.len() - first;
        let mut inner = self.inner.borrow_mut();
        let vocab = inner.vocab();
        if got == 0 || inner.accepted_logits.len() != got * vocab {
            return Err(WriterError::Backend(format!(
                "the driver delivered {got} tokens and {} logits",
                inner.accepted_logits.len()
            )));
        }
        logits.extend_from_slice(&inner.accepted_logits);
        inner.accepted_logits.clear();
        self.written.extend_from_slice(&tokens[first..]);
        self.remaining = self.remaining.saturating_sub(got);
        Ok(())
    }

    fn force(&mut self, keep: usize, token: u32) -> Result<(), WriterError> {
        let written = self.written.len();
        if keep >= written {
            return Err(WriterError::Unsupported("force outside the written text"));
        }
        // What the driver could still deliver after the cut.
        let budget = self.remaining + (written - keep - 1);
        self.written.truncate(keep);
        self.written.push(token);
        self.driver.remove(self.conversation);
        // The backend keeps its state; the restart places it on the new text, returning to
        // the checkpoint of the round where needed.
        let mut text = self.prompt.clone();
        text.extend_from_slice(&self.written);
        self.inner.borrow_mut().place(&text[..text.len() - 1])?;
        self.remaining = budget;
        self.restart = true;
        Ok(())
    }
}
