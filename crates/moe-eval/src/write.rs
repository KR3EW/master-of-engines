//! The write path: the tokens a candidate actually writes, compared with the reference.
//!
//! Teacher forcing measures what a backend computes when it *reads*. An engine can be more
//! accurate there than when it *writes*: it may verify drafts with fewer experts, write with
//! a coarser copy of the weights than it reads with, or bundle rows in a way that changes the
//! arithmetic. The write path therefore lets the candidate write the way it does in
//! production and compares what comes out.
//!
//! # Procedure
//!
//! For every prompt:
//!
//! 1. The **reference** writes `N` tokens after the prompt, one position at a time, choosing
//!    every token with a [`Chooser`] (greedy, or sampling with noise that is a function of
//!    seed, position and token). This text is the reference text `y_1 … y_N`; the logits the
//!    reference chose from are kept for the positions that are being compared.
//! 2. The **candidate** gets the same prompt and the same chooser and writes in **rounds**,
//!    exactly as in production: a round may deliver several tokens (an accepted draft). For
//!    every delivered token it also delivers the logits it chose that token from.
//! 3. The tokens of a round are compared with the reference text in order. As long as they
//!    are equal, each position is recorded as a *match* together with the distance between
//!    the two rows of logits. At the first token that differs, the position is recorded as a
//!    *mismatch*, the rest of the round is discarded (it was written after a prefix the
//!    reference never produced) and the candidate is **forced**: its text is cut back to that
//!    position and the reference token `y_t` is put there instead. Then the next round starts.
//!
//! Every position `1 … N` is thereby compared exactly once, and always under the reference
//! prefix, although the texts of two inexact systems would drift apart after the first
//! difference. What is reported:
//!
//! - the **token mismatch rate**: the share of positions where the candidate, given the
//!   reference prefix, wrote another token than the reference;
//! - the KL divergence and the other distribution metrics at **all** positions, and the mean
//!   divergence **at the mismatching positions**;
//! - how many texts came out **identical** (no mismatch at all).
//!
//! With the same chooser, seed and position-keyed noise, a backend that computes the same
//! logits as the reference in every bundle must deliver identical texts: zero mismatches and
//! zero divergence. Anything else is either a deliberate approximation or a bug.
//!
//! The candidate is forced after every mismatch, so a round after a mismatch starts from a
//! fresh state (a new draft, a new bundle). The measurement therefore sees the candidate in
//! its production mode but restarts its drafting more often than production would when the
//! mismatch rate is high; the mismatch rate itself is not affected by this.

use std::collections::VecDeque;
use std::fmt;

use moe_core::{Backend, ConversationId, PassOptions, Row, RowRequest};
use serde::{Deserialize, Serialize};

use crate::corpus::TokenizedText;
use crate::error::{Error, Result, Side};
use crate::metrics::{MetricConfig, PositionMetrics, Scratch, compare_rows, top_k};
use crate::read::EVAL_CONVERSATION;
use crate::stats::{BootstrapConfig, Interval, Summary, bootstrap_interval, summarize};

/// Chooses the token of a position from its logits.
///
/// Must be a pure function of the logits and the position (no running state), so that the
/// reference and the candidate, and a single row and a bundle, choose alike. The production
/// sampler of `moe-sample` has this form; plug it in with [`ChooseFn`].
pub trait Chooser {
    /// A description for the result file, e.g. `greedy` or `sample(T=1,min_p=0.005,seed=7)`.
    fn id(&self) -> String;

    /// The token for `position` (index of the token in the conversation, the prompt included).
    fn choose(&self, logits: &[f32], position: u64) -> std::result::Result<u32, String>;
}

/// The most likely token, ties broken by the smaller ID.
#[derive(Clone, Copy, Debug, Default)]
pub struct Greedy;

impl Chooser for Greedy {
    fn id(&self) -> String {
        String::from("greedy")
    }

    fn choose(&self, logits: &[f32], _position: u64) -> std::result::Result<u32, String> {
        let mut top = Vec::with_capacity(1);
        top_k(logits, 1, &mut top);
        top.first()
            .map(|&(_, token)| token)
            .ok_or_else(|| String::from("empty row of logits"))
    }
}

/// A chooser from a closure.
pub struct ChooseFn<F> {
    /// Description for the result file.
    pub id: String,
    /// The choice: `(logits, position) -> token`.
    pub choose: F,
}

impl<F: Fn(&[f32], u64) -> std::result::Result<u32, String>> Chooser for ChooseFn<F> {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn choose(&self, logits: &[f32], position: u64) -> std::result::Result<u32, String> {
        (self.choose)(logits, position)
    }
}

impl<T: Chooser + ?Sized> Chooser for &T {
    fn id(&self) -> String {
        (**self).id()
    }

    fn choose(&self, logits: &[f32], position: u64) -> std::result::Result<u32, String> {
        (**self).choose(logits, position)
    }
}

/// Something that writes text after a prompt, in rounds.
pub trait Writer {
    /// Error type of the writer.
    type Error: std::error::Error;

    /// Size of the vocabulary.
    fn vocab(&self) -> usize;

    /// Starts a new text with the given prompt (at least one token) and forgets the previous
    /// one.
    fn start(&mut self, prompt: &[u32]) -> std::result::Result<(), Self::Error>;

    /// One round of writing as in production. Appends at least one and at most `max` tokens
    /// to `tokens`, and for each of them the row of logits it was chosen from to `logits`
    /// (`vocab` values per token).
    fn round(
        &mut self,
        max: usize,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<f32>,
    ) -> std::result::Result<(), Self::Error>;

    /// Cuts the written text back to its first `keep` tokens (the prompt not counted) and
    /// appends `token`. The comparison only ever calls this with a `keep` inside the most
    /// recent round.
    fn force(&mut self, keep: usize, token: u32) -> std::result::Result<(), Self::Error>;
}

/// Errors of the writers in this module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriterError {
    /// The backend failed.
    Backend(String),
    /// The chooser failed.
    Chooser(String),
    /// The writer was used in a way it does not support.
    Unsupported(&'static str),
}

impl fmt::Display for WriterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WriterError::Backend(message) => write!(f, "backend: {message}"),
            WriterError::Chooser(message) => write!(f, "chooser: {message}"),
            WriterError::Unsupported(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for WriterError {}

fn backend_error(error: impl fmt::Display) -> WriterError {
    WriterError::Backend(error.to_string())
}

/// The shared core of the two writers: a conversation whose last token is not fed yet.
///
/// Keeping the newest token unfed makes replacing it free, which is the common case of
/// [`Writer::force`].
struct Tail<B: Backend> {
    backend: B,
    conversation: ConversationId,
    /// Tokens written after the prompt.
    written: Vec<u32>,
    /// The newest token of the conversation, not yet given to the backend.
    unfed: Option<u32>,
    requests: Vec<RowRequest>,
}

impl<B: Backend> Tail<B> {
    fn new(backend: B) -> Self {
        Tail {
            backend,
            conversation: EVAL_CONVERSATION,
            written: Vec::new(),
            unfed: None,
            requests: Vec::new(),
        }
    }

    fn committed(&self) -> std::result::Result<u64, WriterError> {
        self.backend
            .committed_len(self.conversation)
            .ok_or(WriterError::Unsupported("round or force before start"))
    }

    /// Computes a chain of rows after the committed end without committing it.
    fn chain(
        &mut self,
        tokens: &[u32],
        logits: bool,
    ) -> std::result::Result<moe_core::PassOutput, WriterError> {
        let base = self.committed()?;
        self.requests.clear();
        for (index, &token) in tokens.iter().enumerate() {
            self.requests.push(RowRequest {
                row: Row {
                    conversation: self.conversation,
                    position: base + index as u64,
                    parent: index.checked_sub(1).map(|p| p as u32),
                },
                token,
                logits,
            });
        }
        self.backend
            .forward(&self.requests, &PassOptions::default())
            .map_err(backend_error)
    }

    fn commit_first(&mut self, rows: usize) -> std::result::Result<(), WriterError> {
        let rows: Vec<u32> = (0..rows as u32).collect();
        self.backend.commit(&rows).map_err(backend_error)
    }

    fn start(&mut self, prompt: &[u32]) -> std::result::Result<(), WriterError> {
        let Some((&last, head)) = prompt.split_last() else {
            return Err(WriterError::Unsupported(
                "the prompt needs at least one token",
            ));
        };
        if self.backend.committed_len(self.conversation).is_some() {
            self.backend
                .close(self.conversation)
                .map_err(backend_error)?;
        }
        self.backend
            .open(self.conversation)
            .map_err(backend_error)?;
        // Prefill in pieces so that no pass grows with the prompt.
        for piece in head.chunks(64) {
            self.chain(piece, false)?;
            self.commit_first(piece.len())?;
        }
        self.written.clear();
        self.unfed = Some(last);
        Ok(())
    }
}

/// Writes one token per round on top of any backend: the plain decoding loop. This is how
/// the reference writes, and the simplest possible candidate.
pub struct StepWriter<B: Backend, C: Chooser> {
    tail: Tail<B>,
    chooser: C,
}

impl<B: Backend, C: Chooser> StepWriter<B, C> {
    /// Wraps a backend.
    pub fn new(backend: B, chooser: C) -> Self {
        StepWriter {
            tail: Tail::new(backend),
            chooser,
        }
    }

    /// Gives the backend back.
    pub fn into_backend(self) -> B {
        self.tail.backend
    }
}

impl<B: Backend, C: Chooser> Writer for StepWriter<B, C> {
    type Error = WriterError;

    fn vocab(&self) -> usize {
        self.tail.backend.desc().vocab
    }

    fn start(&mut self, prompt: &[u32]) -> std::result::Result<(), WriterError> {
        self.tail.start(prompt)
    }

    fn round(
        &mut self,
        max: usize,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<f32>,
    ) -> std::result::Result<(), WriterError> {
        if max == 0 {
            return Err(WriterError::Unsupported("a round needs room for one token"));
        }
        let unfed = self
            .tail
            .unfed
            .ok_or(WriterError::Unsupported("round before start"))?;
        let output = self.tail.chain(&[unfed], true)?;
        self.tail.commit_first(1)?;
        let row = output.logits(0).ok_or(WriterError::Backend(
            "no logits for a row that asked for them".into(),
        ))?;
        let position = self.tail.committed()?;
        let token = self
            .chooser
            .choose(row, position)
            .map_err(WriterError::Chooser)?;
        tokens.push(token);
        logits.extend_from_slice(row);
        self.tail.written.push(token);
        self.tail.unfed = Some(token);
        Ok(())
    }

    fn force(&mut self, keep: usize, token: u32) -> std::result::Result<(), WriterError> {
        if keep + 1 != self.tail.written.len() {
            return Err(WriterError::Unsupported(
                "a step writer can only replace its newest token",
            ));
        }
        self.tail.written[keep] = token;
        self.tail.unfed = Some(token);
        Ok(())
    }
}

/// Proposes the next tokens of a text: the draft source of [`DraftWriter`].
pub trait DraftSource {
    /// Up to `max` proposed tokens that follow `text` (prompt plus everything written).
    fn draft(&mut self, text: &[u32], max: usize) -> Vec<u32>;
}

impl<F: FnMut(&[u32], usize) -> Vec<u32>> DraftSource for F {
    fn draft(&mut self, text: &[u32], max: usize) -> Vec<u32> {
        self(text, max)
    }
}

/// A minimal draft-and-verify writer on top of any backend.
///
/// A round asks the draft source for up to `depth − 1` tokens, computes the newest token and
/// the draft as one chain of rows in a single pass, and accepts the draft for as long as the
/// chooser, applied to the verified logits, picks the drafted token; the first token it
/// picks differently is delivered too and ends the round. A round thus delivers between 1
/// and `depth` tokens, each chosen from logits the backend computed for it in a bundle.
///
/// This is the smallest loop that writes "bundled, with drafts". It exists to test the
/// comparison and to show how a production writer plugs in; the production loop with its
/// cost gate lives in `moe-draft`.
pub struct DraftWriter<B: Backend, C: Chooser, D: DraftSource> {
    tail: Tail<B>,
    chooser: C,
    drafts: D,
    depth: usize,
    prompt: Vec<u32>,
    /// State at the start of the most recent round, for [`Writer::force`].
    round_start: Option<(B::Checkpoint, usize, u32)>,
    /// Rounds run so far.
    pub rounds: u64,
    /// Drafted tokens that were verified and rejected.
    pub rejected: u64,
}

impl<B: Backend, C: Chooser, D: DraftSource> DraftWriter<B, C, D> {
    /// Wraps a backend. `depth` is the largest number of tokens per round (at least 1).
    pub fn new(backend: B, chooser: C, drafts: D, depth: usize) -> Self {
        DraftWriter {
            tail: Tail::new(backend),
            chooser,
            drafts,
            depth: depth.max(1),
            prompt: Vec::new(),
            round_start: None,
            rounds: 0,
            rejected: 0,
        }
    }
}

impl<B: Backend, C: Chooser, D: DraftSource> Writer for DraftWriter<B, C, D> {
    type Error = WriterError;

    fn vocab(&self) -> usize {
        self.tail.backend.desc().vocab
    }

    fn start(&mut self, prompt: &[u32]) -> std::result::Result<(), WriterError> {
        self.round_start = None;
        self.prompt.clear();
        self.prompt.extend_from_slice(prompt);
        self.tail.start(prompt)
    }

    fn round(
        &mut self,
        max: usize,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<f32>,
    ) -> std::result::Result<(), WriterError> {
        if max == 0 {
            return Err(WriterError::Unsupported("a round needs room for one token"));
        }
        let unfed = self
            .tail
            .unfed
            .ok_or(WriterError::Unsupported("round before start"))?;
        let checkpoint = self
            .tail
            .backend
            .checkpoint(self.tail.conversation)
            .map_err(backend_error)?;
        self.round_start = Some((checkpoint, self.tail.written.len(), unfed));

        let vocab = self.vocab();
        let room = max.min(self.depth);
        let mut text = self.prompt.clone();
        text.extend_from_slice(&self.tail.written);
        let mut chain = vec![unfed];
        let mut draft = self.drafts.draft(&text, room - 1);
        draft.truncate(room - 1);
        draft.retain(|&token| (token as usize) < vocab);
        chain.extend_from_slice(&draft);

        let base = self.tail.committed()?;
        let output = self.tail.chain(&chain, true)?;
        let mut accepted = 0usize;
        for index in 0..chain.len() {
            let row = output.logits(index).ok_or(WriterError::Backend(
                "no logits for a row that asked for them".into(),
            ))?;
            let position = base + index as u64 + 1;
            let token = self
                .chooser
                .choose(row, position)
                .map_err(WriterError::Chooser)?;
            tokens.push(token);
            logits.extend_from_slice(row);
            self.tail.written.push(token);
            self.tail.unfed = Some(token);
            // Row `index + 1` was computed after the drafted token; it is only valid if the
            // chooser picked exactly that token.
            if chain.get(index + 1) == Some(&token) {
                accepted += 1;
            } else {
                break;
            }
        }
        self.rejected += (draft.len() - accepted) as u64;
        self.rounds += 1;
        // The newest token stays unfed; the rows before it are part of the text now.
        self.tail.commit_first(accepted + 1)
    }

    fn force(&mut self, keep: usize, token: u32) -> std::result::Result<(), WriterError> {
        let written = self.tail.written.len();
        if keep >= written {
            return Err(WriterError::Unsupported("force outside the written text"));
        }
        if keep + 1 < written {
            // Tokens after `keep` were already given to the backend: return to the start of
            // the round and feed again what stays.
            let (checkpoint, start, unfed) = self.round_start.take().ok_or(
                WriterError::Unsupported("force outside the most recent round"),
            )?;
            if keep < start {
                return Err(WriterError::Unsupported(
                    "force outside the most recent round",
                ));
            }
            self.tail
                .backend
                .rollback(self.tail.conversation, &checkpoint)
                .map_err(backend_error)?;
            let mut refeed = vec![unfed];
            refeed.extend_from_slice(&self.tail.written[start..keep]);
            self.tail.chain(&refeed, false)?;
            self.tail.commit_first(refeed.len())?;
            self.tail.written.truncate(keep + 1);
        }
        self.tail.written[keep] = token;
        self.tail.unfed = Some(token);
        self.round_start = None;
        Ok(())
    }
}

/// Settings of a write-path comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteConfig {
    /// Per-position settings.
    pub metric: MetricConfig,
    /// Bootstrap over texts; `None` for no confidence intervals.
    pub bootstrap: Option<BootstrapConfig>,
    /// Number of tokens written after every prompt.
    pub new_tokens: usize,
}

impl Default for WriteConfig {
    fn default() -> Self {
        WriteConfig {
            metric: MetricConfig::default(),
            bootstrap: Some(BootstrapConfig::default()),
            new_tokens: 128,
        }
    }
}

/// The numbers of one written text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WriteTextResult {
    /// Identifier of the prompt.
    pub id: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of compared positions.
    pub positions: usize,
    /// Positions where the candidate wrote another token than the reference.
    pub mismatches: usize,
    /// Index (0 is the first written token) of the first mismatch, if any.
    pub first_mismatch: Option<usize>,
    /// Mean KL divergence over the positions of the text (nats).
    pub kl_mean: f64,
    /// SHA-256 over the reference text (tokens as little-endian `u32`).
    pub reference_text_sha256: String,
}

/// The result of a write-path comparison.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WriteReport {
    /// How tokens were chosen, on both sides.
    pub chooser: String,
    /// Number of tokens written per prompt.
    pub new_tokens: usize,
    /// The distribution metrics over all compared positions. The target token of the
    /// perplexities is the token the reference wrote.
    pub summary: Summary,
    /// Positions where the candidate wrote another token than the reference, given the
    /// reference prefix.
    pub token_mismatches: usize,
    /// `token_mismatches / positions`.
    pub token_mismatch_rate: f64,
    /// Bootstrap interval of the mismatch rate over texts.
    pub token_mismatch_rate_ci: Option<Interval>,
    /// Mean KL divergence at the mismatching positions.
    pub kl_at_mismatch_mean: Option<f64>,
    /// Largest KL divergence at a mismatching position.
    pub kl_at_mismatch_max: Option<f64>,
    /// Mean KL divergence at the matching positions.
    pub kl_at_match_mean: Option<f64>,
    /// Mismatches at positions where the reference itself was a near-tie.
    pub mismatches_near_tie: usize,
    /// Texts the candidate reproduced token for token.
    pub identical_texts: usize,
    /// Rounds the candidate needed.
    pub candidate_rounds: usize,
    /// Tokens the candidate delivered per round, on average (the discarded ones included).
    pub candidate_tokens_per_round: f64,
    /// Tokens the candidate delivered after a mismatch within the same round; they were
    /// discarded without comparison.
    pub candidate_tokens_discarded: usize,
    /// The numbers per text.
    pub per_text: Vec<WriteTextResult>,
}

fn writer_error(side: Side, error: impl fmt::Display) -> Error {
    Error::backend(side, error)
}

/// What [`write_text`] measured on one prompt: the unit of work of [`compare_write`].
#[derive(Clone, Debug, PartialEq)]
pub struct WriteTextOutcome {
    /// The metrics of every compared position, in order.
    pub positions: Vec<PositionMetrics>,
    /// Whether the candidate wrote the reference token at each position.
    pub matched: Vec<bool>,
    /// Rounds the candidate needed.
    pub rounds: usize,
    /// Tokens the candidate delivered (the discarded ones included).
    pub delivered: usize,
    /// Tokens delivered after a mismatch within the same round.
    pub discarded: usize,
    /// The numbers of the text for the report.
    pub result: WriteTextResult,
}

fn check_write_config(config: &WriteConfig) -> Result<()> {
    config.metric.validate()?;
    if let Some(bootstrap) = &config.bootstrap {
        bootstrap.validate()?;
    }
    if config.new_tokens == 0 {
        return Err(Error::Config("new_tokens must be at least 1".into()));
    }
    Ok(())
}

/// Lets both writers write after one prompt and compares every position (see the module
/// documentation).
pub fn write_text<R: Writer, C: Writer>(
    reference: &mut R,
    candidate: &mut C,
    prompt: &TokenizedText,
    config: &WriteConfig,
    scratch: &mut Scratch,
) -> Result<WriteTextOutcome> {
    check_write_config(config)?;
    let vocab = reference.vocab();
    if vocab == 0 || vocab != candidate.vocab() {
        return Err(Error::RowLength {
            reference: vocab,
            candidate: candidate.vocab(),
        });
    }
    let n = config.new_tokens;
    let (mut rounds, mut delivered, mut discarded) = (0usize, 0usize, 0usize);
    let mut cand_tokens: Vec<u32> = Vec::new();
    let mut cand_rows: Vec<f32> = Vec::new();
    let mut ref_new: Vec<u32> = Vec::new();
    let mut ref_new_rows: Vec<f32> = Vec::new();

    if prompt.tokens.is_empty() {
        return Err(Error::Config(format!("{}: empty prompt", prompt.id)));
    }
    reference
        .start(&prompt.tokens)
        .map_err(|e| writer_error(Side::Reference, e))?;
    candidate
        .start(&prompt.tokens)
        .map_err(|e| writer_error(Side::Candidate, e))?;
    let mut ref_tokens: Vec<u32> = Vec::with_capacity(n);
    // Reference rows of the positions that are not compared yet; the front is `compared`.
    let mut ref_rows: VecDeque<Vec<f32>> = VecDeque::new();
    let mut positions: Vec<PositionMetrics> = Vec::with_capacity(n);
    let mut matched: Vec<bool> = Vec::with_capacity(n);
    let mut compared = 0usize;

    while compared < n {
        cand_tokens.clear();
        cand_rows.clear();
        candidate
            .round(n - compared, &mut cand_tokens, &mut cand_rows)
            .map_err(|e| writer_error(Side::Candidate, e))?;
        let got = cand_tokens.len();
        if got == 0 || got > n - compared || cand_rows.len() != got * vocab {
            return Err(Error::Protocol(format!(
                "{}: candidate round delivered {got} tokens and {} logits (room for {})",
                prompt.id,
                cand_rows.len(),
                n - compared
            )));
        }
        rounds += 1;
        delivered += got;

        while ref_tokens.len() < compared + got {
            ref_new.clear();
            ref_new_rows.clear();
            reference
                .round(n - ref_tokens.len(), &mut ref_new, &mut ref_new_rows)
                .map_err(|e| writer_error(Side::Reference, e))?;
            let fresh = ref_new.len();
            if fresh == 0 || fresh > n - ref_tokens.len() || ref_new_rows.len() != fresh * vocab {
                return Err(Error::Protocol(format!(
                    "{}: reference round delivered {fresh} tokens and {} logits",
                    prompt.id,
                    ref_new_rows.len()
                )));
            }
            ref_tokens.extend_from_slice(&ref_new);
            ref_rows.extend(ref_new_rows.chunks_exact(vocab).map(<[f32]>::to_vec));
        }

        for (index, &token) in cand_tokens.iter().enumerate() {
            let position = compared;
            let ref_row = ref_rows
                .pop_front()
                .ok_or_else(|| Error::Protocol("reference rows ran out".into()))?;
            let wanted = ref_tokens[position];
            positions.push(compare_rows(
                &ref_row,
                &cand_rows[index * vocab..(index + 1) * vocab],
                Some(wanted),
                &config.metric,
                scratch,
            )?);
            matched.push(token == wanted);
            compared += 1;
            if token != wanted {
                discarded += got - index - 1;
                candidate
                    .force(position, wanted)
                    .map_err(|e| writer_error(Side::Candidate, e))?;
                break;
            }
        }
    }

    let mismatches = matched.iter().filter(|&&m| !m).count();
    let reference_text = TokenizedText {
        id: prompt.id.clone(),
        tokens: ref_tokens,
    };
    let result = WriteTextResult {
        id: prompt.id.clone(),
        prompt_tokens: prompt.tokens.len(),
        positions: positions.len(),
        mismatches,
        first_mismatch: matched.iter().position(|&m| !m),
        kl_mean: positions.iter().map(|m| m.kl).sum::<f64>() / positions.len() as f64,
        reference_text_sha256: reference_text.token_sha256(),
    };
    Ok(WriteTextOutcome {
        positions,
        matched,
        rounds,
        delivered,
        discarded,
        result,
    })
}

impl WriteReport {
    /// The report from the per-text outcomes of [`write_text`], in prompt order.
    pub fn from_texts(
        chooser: &str,
        outcomes: &[WriteTextOutcome],
        config: &WriteConfig,
    ) -> Result<WriteReport> {
        check_write_config(config)?;
        let n = config.new_tokens;
        let all: Vec<Vec<PositionMetrics>> = outcomes.iter().map(|o| o.positions.clone()).collect();
        let matches: Vec<&Vec<bool>> = outcomes.iter().map(|o| &o.matched).collect();
        let rounds: usize = outcomes.iter().map(|o| o.rounds).sum();
        let delivered: usize = outcomes.iter().map(|o| o.delivered).sum();
        let discarded: usize = outcomes.iter().map(|o| o.discarded).sum();
        let per_text: Vec<WriteTextResult> = outcomes.iter().map(|o| o.result.clone()).collect();

        let summary = summarize(&all, &config.metric, config.bootstrap.as_ref())?;
        let flat = || {
            all.iter()
                .flatten()
                .zip(matches.iter().flat_map(|m| m.iter()))
        };
        let mean_where = |want: bool| {
            let (sum, count) = flat()
                .filter(|&(_, &m)| m == want)
                .fold((0.0, 0usize), |(s, c), (p, _)| (s + p.kl, c + 1));
            (count > 0).then(|| sum / count as f64)
        };
        let token_mismatches = flat().filter(|&(_, &m)| !m).count();
        let per_text_counts: Vec<(usize, usize)> = matches
            .iter()
            .map(|m| (m.iter().filter(|&&x| !x).count(), m.len()))
            .collect();
        let token_mismatch_rate_ci = config.bootstrap.as_ref().and_then(|bootstrap| {
            bootstrap_interval(outcomes.len(), bootstrap, |draw| {
                let (bad, total) = draw.iter().fold((0usize, 0usize), |(b, t), &i| {
                    (b + per_text_counts[i].0, t + per_text_counts[i].1)
                });
                (total > 0).then(|| bad as f64 / total as f64)
            })
        });

        Ok(WriteReport {
            chooser: chooser.to_string(),
            new_tokens: n,
            token_mismatches,
            token_mismatch_rate: token_mismatches as f64 / summary.positions as f64,
            token_mismatch_rate_ci,
            kl_at_mismatch_mean: mean_where(false),
            kl_at_mismatch_max: flat()
                .filter(|&(_, &m)| !m)
                .map(|(p, _)| p.kl)
                .reduce(f64::max),
            kl_at_match_mean: mean_where(true),
            mismatches_near_tie: flat()
                .filter(|&(p, &m)| !m && p.near_tie(config.metric.near_tie_margin))
                .count(),
            identical_texts: per_text.iter().filter(|t| t.mismatches == 0).count(),
            candidate_rounds: rounds,
            candidate_tokens_per_round: delivered as f64 / rounds.max(1) as f64,
            candidate_tokens_discarded: discarded,
            summary,
            per_text,
        })
    }
}

/// Compares a candidate writer with a reference writer (see the module documentation).
///
/// `prompts` are the token sequences the texts start from. Both writers must use the same
/// chooser; its description goes into the report as `chooser`.
pub fn compare_write<R: Writer, C: Writer>(
    reference: &mut R,
    candidate: &mut C,
    prompts: &[TokenizedText],
    chooser: &str,
    config: &WriteConfig,
) -> Result<WriteReport> {
    check_write_config(config)?;
    let vocab = reference.vocab();
    if vocab == 0 || vocab != candidate.vocab() {
        return Err(Error::RowLength {
            reference: vocab,
            candidate: candidate.vocab(),
        });
    }
    let mut scratch = Scratch::default();
    let mut outcomes = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        outcomes.push(write_text(
            reference,
            candidate,
            prompt,
            config,
            &mut scratch,
        )?);
    }
    WriteReport::from_texts(chooser, &outcomes, config)
}

/// The first `prompt_tokens` tokens of every text as prompts for the write path. Texts that
/// are shorter are used whole.
pub fn prompts_from(texts: &[TokenizedText], prompt_tokens: usize) -> Vec<TokenizedText> {
    texts
        .iter()
        .map(|text| TokenizedText {
            id: text.id.clone(),
            tokens: text.tokens[..prompt_tokens.clamp(1, text.tokens.len())].to_vec(),
        })
        .collect()
}
