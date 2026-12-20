//! Accuracy measurement for MoE: how far is one backend or precision tier from another?
//!
//! Speed without accuracy is not a result. This crate produces the number that goes next to
//! every speed figure: the deviation of a *candidate* (a faster tier, another backend, another
//! engine) from a *reference* (tier `exact`) on a fixed corpus, separately for
//!
//! - the **read path** (teacher forcing: both sides read the same tokens, the distributions
//!   at every position are compared), and
//! - the **write path** (the candidate writes the way it does in production, with drafts and
//!   bundles; every written position is compared under the reference prefix).
//!
//! What is measured and how to read it is described in `docs/accuracy.md`.
//!
//! Modules:
//!
//! - [`metrics`]: per-position numbers from two rows of logits (KL divergence, top-1, top-k,
//!   logit error, negative log-likelihood);
//! - [`stats`]: aggregation over positions and texts, bootstrap confidence intervals;
//! - [`corpus`]: the evaluation corpus with its manifest and integrity checks;
//! - [`pack`]: reference packs, the stored logits of the reference for reuse by others;
//! - [`describe`]: records that say what was compared (model files, sides, corpus);
//! - [`read`]: the read-path comparison of two backends, in step and with bounded memory;
//! - [`mod@write`]: the write-path comparison under the forced reference prefix;
//! - [`manifest`]: the result file with everything above, and the mapping to the leaderboard;
//! - [`http`]: an approximate comparison of other engines through reported top
//!   log-probabilities, labelled as such;
//! - `tekken` (feature `tekken`): the corpus tokenized with a tekken tokenizer file;
//! - [`toy`]: a deterministic toy backend and a disturbed copy, for tests and the example;
//! - [`choose`]: the production sampler of `moe-sample` as the token choice of both sides;
//! - [`draft`]: the write path of the engine, the draft driver of `moe-draft` on a backend;
//! - `reference` (feature `reference`): the scalar reference backend with a weight source
//!   (checkpoint, precision recipe, pack cache) as one side of a comparison;
//! - `run` (feature `reference`): the measurements of the program `moe-eval`, resumable
//!   text by text;
//! - [`error`]: the error type of the crate.

pub mod choose;
pub mod corpus;
pub mod describe;
pub mod draft;
pub mod error;
pub mod http;
pub mod manifest;
pub mod metrics;
pub mod pack;
pub mod read;
#[cfg(feature = "reference")]
pub mod reference;
#[cfg(feature = "reference")]
pub mod run;
pub mod stats;
#[cfg(feature = "tekken")]
pub mod tekken;
pub mod toy;
pub mod write;

pub use choose::SampleChooser;
pub use corpus::{
    ByteTokenizer, CorpusManifest, CorpusSet, CorpusText, TokenizedText, Tokenizer, load_corpus,
};
pub use describe::{Approximation, CorpusInfo, FileRef, ModelInfo, SideInfo};
pub use draft::{DraftSettings, DriverWriter};
pub use error::{Error, Result, Side};
pub use manifest::{AccuracyManifest, WriteSection};
pub use metrics::{MetricConfig, PositionMetrics, Scratch, compare_rows};
pub use pack::{
    Encoding, PackBuilder, PackHeader, PackInfo, PackMeta, PackSource, ReplayWriter, WritePackInfo,
    compare_read_pack, write_reference_pack,
};
pub use read::{
    BackendSource, PositionSelect, ReadConfig, ReadReport, RowSource, TextResult, compare_read,
    compare_sources, compare_text,
};
pub use stats::{BootstrapConfig, ConfidenceIntervals, Interval, Summary, summarize};
pub use write::{
    ChooseFn, Chooser, DraftSource, DraftWriter, Greedy, StepWriter, WriteConfig, WriteReport,
    WriteTextOutcome, Writer, WriterError, compare_write, prompts_from, write_text,
};
