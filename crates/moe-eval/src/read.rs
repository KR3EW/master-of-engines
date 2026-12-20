//! The read path: both sides read the same tokens (teacher forcing) and the distributions at
//! every scored position are compared.
//!
//! # Memory
//!
//! A row of logits for Mistral 5 Nano is 262,144 values, 1 MiB as `f32`. The logits of a
//! whole corpus do not fit into memory, so nothing here keeps them: the texts are fed in
//! chunks of [`ReadConfig::chunk`] rows, the two sides are evaluated **in step**, each scored
//! row is reduced to its [`PositionMetrics`] (about 100 bytes) and dropped. Peak memory is
//! two chunks of logits plus what the backends need themselves.
//!
//! The same loop works when one side is a file: a [`RowSource`] is either a live backend
//! ([`BackendSource`]) or a reference pack ([`crate::pack::PackSource`]).

use moe_core::{Backend, ConversationId, PassOptions, Row, RowRequest};
use serde::{Deserialize, Serialize};

use crate::corpus::TokenizedText;
use crate::error::{Error, Result, Side};
use crate::metrics::{MetricConfig, PositionMetrics, Scratch, compare_rows};
use crate::stats::{BootstrapConfig, Summary, summarize};

/// Which positions of a text are scored.
///
/// Position `p` (0 is the first token) is scored if `p % stride == offset`. Every token is
/// still read; a stride only reduces how many rows of logits are computed, compared and
/// stored in a reference pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PositionSelect {
    /// Distance between scored positions (at least 1).
    pub stride: usize,
    /// Residue of the scored positions (below `stride`).
    pub offset: usize,
}

impl Default for PositionSelect {
    fn default() -> Self {
        PositionSelect {
            stride: 1,
            offset: 0,
        }
    }
}

impl PositionSelect {
    /// Checks the ranges.
    pub fn validate(&self) -> Result<()> {
        if self.stride == 0 || self.offset >= self.stride {
            return Err(Error::Config(format!(
                "position selection needs stride >= 1 and offset < stride, found {}/{}",
                self.stride, self.offset
            )));
        }
        Ok(())
    }

    /// Whether a position is scored.
    pub fn selects(&self, position: usize) -> bool {
        position % self.stride == self.offset
    }

    /// Number of scored positions in a text of `tokens` tokens.
    pub fn count(&self, tokens: usize) -> usize {
        if tokens <= self.offset {
            0
        } else {
            (tokens - self.offset).div_ceil(self.stride)
        }
    }
}

/// Settings of a read-path comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadConfig {
    /// Per-position settings.
    pub metric: MetricConfig,
    /// Bootstrap over texts; `None` for no confidence intervals.
    pub bootstrap: Option<BootstrapConfig>,
    /// Rows per pass. Bounds memory: two times `chunk` rows of logits are alive at once.
    pub chunk: usize,
    /// Which positions are scored.
    pub select: PositionSelect,
}

impl Default for ReadConfig {
    fn default() -> Self {
        ReadConfig {
            metric: MetricConfig::default(),
            bootstrap: Some(BootstrapConfig::default()),
            chunk: 16,
            select: PositionSelect::default(),
        }
    }
}

impl ReadConfig {
    /// Checks the ranges.
    pub fn validate(&self) -> Result<()> {
        self.metric.validate()?;
        self.select.validate()?;
        if let Some(bootstrap) = &self.bootstrap {
            bootstrap.validate()?;
        }
        if self.chunk == 0 || self.chunk > 4096 {
            return Err(Error::Config(format!(
                "chunk must be between 1 and 4096, found {}",
                self.chunk
            )));
        }
        Ok(())
    }
}

/// Something that produces rows of logits for the positions of a text, in order.
pub trait RowSource {
    /// Size of the vocabulary.
    fn vocab(&self) -> usize;

    /// Starts a text. Sources that carry their own tokens check them against `text`.
    fn begin_text(&mut self, text: &TokenizedText) -> Result<()>;

    /// Reads the tokens `text.tokens[start..start + want.len()]` and appends the logits of
    /// the positions with `want[i]` to `out` (`vocab` values each, in order).
    fn rows(
        &mut self,
        text: &TokenizedText,
        start: usize,
        want: &[bool],
        out: &mut Vec<f32>,
    ) -> Result<()>;

    /// Ends the current text.
    fn end_text(&mut self) -> Result<()>;
}

/// The conversation ID the comparison uses on a backend.
pub const EVAL_CONVERSATION: ConversationId = 0x6D6F_655F_6576_616C;

/// A live backend as a source of rows: reads the text in chunks and commits every chunk.
pub struct BackendSource<'a, B: Backend> {
    backend: &'a mut B,
    side: Side,
    conversation: ConversationId,
    requests: Vec<RowRequest>,
}

impl<'a, B: Backend> BackendSource<'a, B> {
    /// Wraps a backend. `side` only labels error messages.
    pub fn new(backend: &'a mut B, side: Side) -> Self {
        BackendSource {
            backend,
            side,
            conversation: EVAL_CONVERSATION,
            requests: Vec::new(),
        }
    }
}

impl<B: Backend> RowSource for BackendSource<'_, B> {
    fn vocab(&self) -> usize {
        self.backend.desc().vocab
    }

    fn begin_text(&mut self, _text: &TokenizedText) -> Result<()> {
        if self.backend.committed_len(self.conversation).is_some() {
            self.backend
                .close(self.conversation)
                .map_err(|e| Error::backend(self.side, e))?;
        }
        self.backend
            .open(self.conversation)
            .map_err(|e| Error::backend(self.side, e))
    }

    fn rows(
        &mut self,
        text: &TokenizedText,
        start: usize,
        want: &[bool],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let tokens = text
            .tokens
            .get(start..start + want.len())
            .ok_or_else(|| Error::Protocol(format!("{}: chunk outside the text", text.id)))?;
        self.requests.clear();
        for (index, (&token, &logits)) in tokens.iter().zip(want).enumerate() {
            self.requests.push(RowRequest {
                row: Row {
                    conversation: self.conversation,
                    position: (start + index) as u64,
                    parent: index.checked_sub(1).map(|p| p as u32),
                },
                token,
                logits,
            });
        }
        let output = self
            .backend
            .forward(&self.requests, &PassOptions::default())
            .map_err(|e| Error::backend(self.side, e))?;
        for (index, &wanted) in want.iter().enumerate() {
            if wanted {
                let row = output.logits(index).ok_or_else(|| {
                    Error::Protocol(format!(
                        "{} backend returned no logits for a row that asked for them",
                        self.side
                    ))
                })?;
                out.extend_from_slice(row);
            }
        }
        let all: Vec<u32> = (0..want.len() as u32).collect();
        self.backend
            .commit(&all)
            .map_err(|e| Error::backend(self.side, e))
    }

    fn end_text(&mut self) -> Result<()> {
        self.backend
            .close(self.conversation)
            .map_err(|e| Error::backend(self.side, e))
    }
}

/// The numbers of one text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextResult {
    /// Identifier of the text.
    pub id: String,
    /// Number of tokens read.
    pub tokens: usize,
    /// Number of scored positions.
    pub positions: usize,
    /// Mean KL divergence of the text (nats).
    pub kl_mean: f64,
    /// Largest KL divergence of the text (nats).
    pub kl_max: f64,
    /// Top-1 agreement of the text.
    pub top1_agreement: f64,
}

impl TextResult {
    pub(crate) fn of(id: &str, tokens: usize, positions: &[PositionMetrics]) -> Self {
        let n = positions.len().max(1) as f64;
        TextResult {
            id: id.to_string(),
            tokens,
            positions: positions.len(),
            kl_mean: positions.iter().map(|m| m.kl).sum::<f64>() / n,
            kl_max: positions.iter().map(|m| m.kl).fold(0.0, f64::max),
            top1_agreement: positions.iter().filter(|m| m.top1_match()).count() as f64 / n,
        }
    }
}

/// The result of a read-path comparison.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReadReport {
    /// The numbers over all texts.
    pub summary: Summary,
    /// Which positions were scored.
    pub select: PositionSelect,
    /// Number of tokens read per side.
    pub tokens: usize,
    /// The numbers per text, in corpus order.
    pub per_text: Vec<TextResult>,
}

/// Compares one text on two sources of rows and returns the metrics of its scored positions,
/// in order.
///
/// This is the unit of work of [`compare_sources`]: a long measurement can keep the result of
/// every finished text and resume after an interruption, then build the report with
/// [`ReadReport::from_texts`].
pub fn compare_text(
    reference: &mut dyn RowSource,
    candidate: &mut dyn RowSource,
    text: &TokenizedText,
    config: &ReadConfig,
    scratch: &mut Scratch,
) -> Result<Vec<PositionMetrics>> {
    config.validate()?;
    let vocab = reference.vocab();
    if vocab == 0 || vocab != candidate.vocab() {
        return Err(Error::RowLength {
            reference: vocab,
            candidate: candidate.vocab(),
        });
    }
    if let Some(&token) = text.tokens.iter().find(|&&t| t as usize >= vocab) {
        return Err(Error::TargetOutOfRange {
            target: token,
            vocab,
        });
    }
    let mut ref_rows: Vec<f32> = Vec::new();
    let mut cand_rows: Vec<f32> = Vec::new();
    let mut want: Vec<bool> = Vec::new();
    reference.begin_text(text)?;
    candidate.begin_text(text)?;
    let mut positions = Vec::with_capacity(config.select.count(text.tokens.len()));
    for start in (0..text.tokens.len()).step_by(config.chunk) {
        let end = (start + config.chunk).min(text.tokens.len());
        want.clear();
        want.extend((start..end).map(|p| config.select.selects(p)));
        ref_rows.clear();
        cand_rows.clear();
        reference.rows(text, start, &want, &mut ref_rows)?;
        candidate.rows(text, start, &want, &mut cand_rows)?;
        let wanted = want.iter().filter(|&&w| w).count();
        if ref_rows.len() != wanted * vocab || cand_rows.len() != wanted * vocab {
            return Err(Error::Protocol(format!(
                "{}: a source returned the wrong number of rows",
                text.id
            )));
        }
        let scored = (start..end).filter(|&p| config.select.selects(p));
        for (slot, position) in scored.enumerate() {
            positions.push(compare_rows(
                &ref_rows[slot * vocab..(slot + 1) * vocab],
                &cand_rows[slot * vocab..(slot + 1) * vocab],
                text.tokens.get(position + 1).copied(),
                &config.metric,
                scratch,
            )?);
        }
    }
    reference.end_text()?;
    candidate.end_text()?;
    Ok(positions)
}

impl ReadReport {
    /// The report from the per-text results of [`compare_text`]; `positions[i]` belongs to
    /// `texts[i]`.
    pub fn from_texts(
        texts: &[TokenizedText],
        positions: &[Vec<PositionMetrics>],
        config: &ReadConfig,
    ) -> Result<ReadReport> {
        if texts.len() != positions.len() {
            return Err(Error::Protocol(format!(
                "{} texts but {} results",
                texts.len(),
                positions.len()
            )));
        }
        Ok(ReadReport {
            summary: summarize(positions, &config.metric, config.bootstrap.as_ref())?,
            select: config.select,
            tokens: texts.iter().map(|t| t.tokens.len()).sum(),
            per_text: texts
                .iter()
                .zip(positions)
                .map(|(text, p)| TextResult::of(&text.id, text.tokens.len(), p))
                .collect(),
        })
    }
}

/// Compares two sources of rows over a list of texts.
pub fn compare_sources(
    reference: &mut dyn RowSource,
    candidate: &mut dyn RowSource,
    texts: &[TokenizedText],
    config: &ReadConfig,
) -> Result<ReadReport> {
    config.validate()?;
    let vocab = reference.vocab();
    if vocab == 0 || vocab != candidate.vocab() {
        return Err(Error::RowLength {
            reference: vocab,
            candidate: candidate.vocab(),
        });
    }
    let mut scratch = Scratch::default();
    let mut all: Vec<Vec<PositionMetrics>> = Vec::with_capacity(texts.len());
    for text in texts {
        all.push(compare_text(
            reference,
            candidate,
            text,
            config,
            &mut scratch,
        )?);
    }
    ReadReport::from_texts(texts, &all, config)
}

/// Compares two live backends on the read path, in step.
pub fn compare_read<R: Backend, C: Backend>(
    reference: &mut R,
    candidate: &mut C,
    texts: &[TokenizedText],
    config: &ReadConfig,
) -> Result<ReadReport> {
    compare_sources(
        &mut BackendSource::new(reference, Side::Reference),
        &mut BackendSource::new(candidate, Side::Candidate),
        texts,
        config,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_counts() {
        let all = PositionSelect::default();
        assert_eq!(all.count(0), 0);
        assert_eq!(all.count(7), 7);
        let fourth = PositionSelect {
            stride: 4,
            offset: 3,
        };
        assert_eq!(fourth.count(3), 0);
        assert_eq!(fourth.count(4), 1);
        assert_eq!(fourth.count(11), 2);
        assert_eq!(fourth.count(12), 3);
        for tokens in 0..40 {
            assert_eq!(
                fourth.count(tokens),
                (0..tokens).filter(|&p| fourth.selects(p)).count()
            );
        }
        assert!(
            PositionSelect {
                stride: 0,
                offset: 0
            }
            .validate()
            .is_err()
        );
        assert!(
            PositionSelect {
                stride: 2,
                offset: 2
            }
            .validate()
            .is_err()
        );
    }
}
