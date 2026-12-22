//! The write path the way the engine writes: the engine's own write path
//! ([`moe_engine::ConversationWriter`]) as a [`Writer`].
//!
//! [`DriverWriter`] runs the draft driver of `moe-draft` (proposals from the context lookup and
//! the model's own multi-token-prediction head, the cost gate, the exact acceptance rule) on
//! top of any [`Backend`] through the engine's adapter, and hands every delivered token to the
//! comparison together with the logits it was chosen from. The code that writes is the
//! engine's; only the bookkeeping of the comparison is here.
//!
//! Two deliberate differences from a live server, both without influence on the tokens:
//!
//! - The gate decides from a fixed cost table instead of measured pass times
//!   ([`DraftSettings::cost`]). The tokens do not depend on the gate (drafts are verified
//!   exactly), but the number of rounds would depend on the speed of the machine; with a fixed
//!   table the whole result file is reproducible.
//! - After a mismatch the comparison forces the reference token. The writer then cuts the
//!   conversation back to the kept tokens (to the checkpoint taken at the start of the round,
//!   reading the kept tokens again) and restarts the conversation in the driver, which drops
//!   the draft of the model head for that round.

use moe_core::Backend;
use moe_draft::{CostTable, Policy, Stats};
use moe_engine::{Choose, ConversationWriter, WriteConfig, WriteError};

use crate::read::EVAL_CONVERSATION;
use crate::write::{Chooser, Writer, WriterError};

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
            Policy::OneOrTwo => "one-or-two".to_owned(),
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

/// A [`Chooser`] as the token choice of the engine's write path.
struct ChooseWith<C>(C);

impl<C: Chooser> Choose for ChooseWith<C> {
    fn choose(&self, logits: &[f32], position: u64) -> Result<u32, String> {
        self.0.choose(logits, position)
    }
}

fn writer_error(error: WriteError) -> WriterError {
    match error {
        WriteError::Choose(message) => WriterError::Chooser(message),
        WriteError::Backend(message) | WriteError::Usage(message) => WriterError::Backend(message),
    }
}

/// Writes with the draft driver of `moe-draft`, through the engine's write path.
pub struct DriverWriter<B: Backend, C: Chooser> {
    writer: ConversationWriter<B, ChooseWith<C>>,
    vocab: usize,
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
        let vocab = backend.desc().vocab;
        let writer = ConversationWriter::new(
            backend,
            ChooseWith(chooser),
            WriteConfig {
                conversation: EVAL_CONVERSATION,
                draft: settings.policy,
                lookup: settings.lookup,
                mtp: settings.mtp,
                max_rows_per_pass: settings.max_rows_per_pass.max(1),
                prefill_chunk: settings.prefill_chunk.max(1),
                cost: Some(settings.cost),
            },
        );
        let description = settings.describe(writer.mtp_depth() as usize);
        DriverWriter {
            writer,
            vocab,
            prompt: Vec::new(),
            written: Vec::new(),
            remaining: 0,
            restart: true,
            description,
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
        self.writer.add_source(source).map_err(writer_error)
    }

    /// Counters of the driver (passes, rows, accepted drafts per source and depth).
    pub fn stats(&self) -> &Stats {
        self.writer.stats()
    }

    /// Rows read while placing prompts and forced tokens.
    pub fn prefill_rows(&self) -> u64 {
        self.writer.prefill_rows()
    }

    /// The prompt and the written tokens.
    fn text(&self) -> Vec<u32> {
        let mut text = self.prompt.clone();
        text.extend_from_slice(&self.written);
        text
    }
}

impl<B: Backend, C: Chooser> Writer for DriverWriter<B, C> {
    type Error = WriterError;

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn start(&mut self, prompt: &[u32]) -> Result<(), WriterError> {
        if prompt.is_empty() {
            return Err(WriterError::Unsupported(
                "the prompt needs at least one token",
            ));
        }
        self.prompt = prompt.to_vec();
        self.written.clear();
        self.restart = true;
        // Read the prompt now, so that a round only writes.
        self.writer
            .read(&prompt[..prompt.len() - 1])
            .map_err(writer_error)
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
            let text = self.text();
            self.writer.begin(&text, max as u64).map_err(writer_error)?;
            self.remaining = max;
            self.restart = false;
        }
        let first = logits.len();
        let mut accepted = 0usize;
        let report = self
            .writer
            .step(&mut |checked| {
                accepted += 1;
                logits.extend_from_slice(checked.logits);
            })
            .map_err(writer_error)?;
        let got = report.tokens.len();
        if got == 0 || accepted != got || logits.len() - first != got * self.vocab {
            return Err(WriterError::Backend(format!(
                "the driver delivered {got} tokens and {} rows of logits",
                accepted
            )));
        }
        tokens.extend_from_slice(&report.tokens);
        self.written.extend_from_slice(&report.tokens);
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
        // The backend keeps its state; the cut returns to the checkpoint of the round where
        // needed, and the next round restarts the driver on the new text.
        let text = self.text();
        self.writer
            .read(&text[..text.len() - 1])
            .map_err(writer_error)?;
        self.remaining = budget;
        self.restart = true;
        Ok(())
    }
}
