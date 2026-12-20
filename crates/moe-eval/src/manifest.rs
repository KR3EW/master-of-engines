//! The accuracy manifest: the result of a measurement as one JSON file.
//!
//! A manifest says what was compared (model files, both sides with tier, recipe and every
//! approximation switch, the corpus set with its digest) and carries the numbers of the read
//! path and of the write path separately, each with confidence intervals. It is
//! self-contained: the benchmark tool copies what the leaderboard schema asks for from it
//! (see [`AccuracyManifest::leaderboard_accuracy`] and `docs/accuracy.md`).
//!
//! A manifest holds no time stamp and no host name: the same measurement gives the same file.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::describe::{CorpusInfo, ModelInfo, SideInfo};
use crate::error::{Error, Result};
use crate::http::HttpReport;
use crate::pack::{Encoding, PackHeader, pack_key};
use crate::read::ReadReport;
use crate::stats::Summary;
use crate::write::WriteReport;

/// The `schema` field of a manifest.
pub const MANIFEST_SCHEMA: &str = "moe-accuracy-manifest";
/// The `version` field of a manifest.
pub const MANIFEST_VERSION: &str = "0.1";

/// The tool that wrote a manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolInfo {
    /// Name of the tool.
    pub name: String,
    /// Its version.
    pub version: String,
}

/// The reference pack a read-path comparison used, if it used one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferencePackRef {
    /// Content hash of the pack file.
    pub content_sha256: String,
    /// Key of the pack (model files, corpus, tier, selection).
    pub key_sha256: String,
    /// Encoding of its rows.
    pub encoding: Encoding,
}

/// The write-path part of a manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WriteSection {
    /// Number of tokens of every text that served as its prompt.
    pub prompt_tokens: usize,
    /// The comparison.
    #[serde(flatten)]
    pub report: WriteReport,
}

/// The result of an accuracy measurement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccuracyManifest {
    /// Always [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Always [`MANIFEST_VERSION`].
    pub version: String,
    /// The tool that measured.
    pub tool: ToolInfo,
    /// The model with the hashes of its files.
    pub model: ModelInfo,
    /// Size of the vocabulary: values per row of logits.
    pub vocab: usize,
    /// The reference side.
    pub reference: SideInfo,
    /// The candidate side, with every approximation switch that was on.
    pub candidate: SideInfo,
    /// The corpus set and tokenizer.
    pub corpus: CorpusInfo,
    /// The reference pack of the read path; `None` if both sides were computed in step.
    pub reference_pack: Option<ReferencePackRef>,
    /// Read path (teacher forcing) with full logits on both sides.
    pub read: Option<ReadReport>,
    /// Write path under the forced reference prefix.
    pub write: Option<WriteSection>,
    /// Approximate comparison of a remote engine through reported top log-probabilities.
    /// Not comparable with `read`; see `docs/accuracy.md`.
    pub http: Option<HttpReport>,
    /// Free remarks.
    pub notes: Vec<String>,
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl AccuracyManifest {
    /// A manifest without results yet.
    pub fn new(
        model: ModelInfo,
        vocab: usize,
        reference: SideInfo,
        candidate: SideInfo,
        corpus: CorpusInfo,
    ) -> Self {
        AccuracyManifest {
            schema: MANIFEST_SCHEMA.to_string(),
            version: MANIFEST_VERSION.to_string(),
            tool: ToolInfo {
                name: env!("CARGO_PKG_NAME").to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            model,
            vocab,
            reference,
            candidate,
            corpus,
            reference_pack: None,
            read: None,
            write: None,
            http: None,
            notes: Vec::new(),
        }
    }

    /// Records the reference pack that was used.
    pub fn set_reference_pack(&mut self, header: &PackHeader, content_sha256: &str) {
        self.reference_pack = Some(ReferencePackRef {
            content_sha256: content_sha256.to_string(),
            key_sha256: header.key_sha256.clone(),
            encoding: header.encoding,
        });
    }

    /// Checks that the manifest is complete enough to be published.
    pub fn validate(&self) -> Result<()> {
        let fail = |message: &str| Err(Error::Config(format!("accuracy manifest: {message}")));
        if self.schema != MANIFEST_SCHEMA || self.version != MANIFEST_VERSION {
            return fail("unknown schema or version");
        }
        if self.read.is_none() && self.write.is_none() && self.http.is_none() {
            return fail("no results");
        }
        if !is_sha256(&self.corpus.sha256) {
            return fail("corpus digest is not a SHA-256");
        }
        if self.model.files.iter().any(|f| !is_sha256(&f.sha256)) {
            return fail("a model file hash is not a SHA-256");
        }
        if self.reference.tier.is_empty() || self.candidate.tier.is_empty() {
            return fail("both sides must name their tier");
        }
        if self.reference.engine.is_empty() || self.candidate.engine.is_empty() {
            return fail("both sides must name their engine");
        }
        Ok(())
    }

    /// The manifest as indented JSON with a final line break.
    pub fn to_json(&self) -> Result<String> {
        let mut json =
            serde_json::to_string_pretty(self).map_err(|e| Error::json("accuracy manifest", e))?;
        json.push('\n');
        Ok(json)
    }

    /// Validates and writes the manifest.
    pub fn write(&self, path: &Path) -> Result<()> {
        self.validate()?;
        fs::write(path, self.to_json()?).map_err(|e| Error::io("writing accuracy manifest", e))
    }

    /// Reads and validates a manifest.
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| Error::io("reading accuracy manifest", e))?;
        let manifest: AccuracyManifest =
            serde_json::from_slice(&bytes).map_err(|e| Error::json("accuracy manifest", e))?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn reference_sha256(&self, select: crate::read::PositionSelect) -> String {
        match &self.reference_pack {
            Some(pack) => pack.content_sha256.clone(),
            None => pack_key(
                &self.model,
                &self.reference,
                &self.corpus,
                self.vocab,
                select,
            ),
        }
    }

    fn require_exact_reference(&self) -> Result<()> {
        if self.reference.tier != "exact" {
            return Err(Error::Config(format!(
                "the leaderboard compares against tier `exact`, this reference is `{}`",
                self.reference.tier
            )));
        }
        Ok(())
    }

    /// The `accuracy` object of a leaderboard result file, schema 0.2: `prefill` from the
    /// read path, `decode` from the write path.
    ///
    /// `reference_id` is the leaderboard's name for the reference. `reference_sha256` is the
    /// content hash of the reference pack if one was used, otherwise the pack *key* (the hash
    /// over model files, corpus, tokens, tier and selection that a pack of this reference
    /// carries). Fails if a path is missing or the reference tier is not `exact`. The list
    /// for `settings.approximations` of that schema is [`SideInfo::approximations`] of the
    /// candidate.
    pub fn leaderboard_accuracy(&self, reference_id: &str) -> Result<serde_json::Value> {
        self.require_exact_reference()?;
        let (Some(read), Some(write)) = (&self.read, &self.write) else {
            return Err(Error::Config(
                "leaderboard accuracy needs the read path and the write path".into(),
            ));
        };
        Ok(serde_json::json!({
            "status": "measured",
            "reference_tier": "exact",
            "reference_id": reference_id,
            "reference_sha256": self.reference_sha256(read.select),
            "corpus_sha256": self.corpus.sha256,
            "prefill": path_accuracy(&read.summary),
            "decode": path_accuracy(&write.report.summary),
        }))
    }

    /// The `accuracy` object of schema 0.1, which knows the read path only.
    pub fn leaderboard_accuracy_0_1(&self, reference_id: &str) -> Result<serde_json::Value> {
        self.require_exact_reference()?;
        let read = self
            .read
            .as_ref()
            .ok_or_else(|| Error::Config("accuracy manifest has no read-path result".into()))?;
        let mut accuracy = path_accuracy(&read.summary);
        if let Some(object) = accuracy.as_object_mut() {
            object.insert("reference_tier".into(), "exact".into());
            object.insert("reference_id".into(), reference_id.into());
            object.insert(
                "reference_sha256".into(),
                self.reference_sha256(read.select).into(),
            );
            object.insert("corpus_sha256".into(), self.corpus.sha256.clone().into());
        }
        Ok(accuracy)
    }
}

/// The `path_accuracy` object of the leaderboard schema from a summary.
fn path_accuracy(summary: &Summary) -> serde_json::Value {
    let mut value = serde_json::json!({
        "positions": summary.positions,
        "kld_mean": summary.kl_mean,
        "kld_p99": summary.kl_p99,
        "top1_agreement_pct": summary.top1_agreement * 100.0,
    });
    if let (Some(ratio), Some(object)) = (summary.ppl_ratio, value.as_object_mut()) {
        object.insert("ppl_ratio".to_string(), serde_json::json!(ratio));
    }
    value
}
