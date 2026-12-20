//! Descriptions of what was compared: model files, the two sides, the corpus.
//!
//! These records are plain data. They appear in the accuracy manifest and in the header of a
//! reference pack, so that a number can always be traced back to the files, the tier and the
//! switches it was measured with.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::corpus::{CorpusSet, TokenizedText, hex};
use crate::error::{Error, Result};

/// A file identified by name, size and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRef {
    /// File name without directory.
    pub name: String,
    /// Size in bytes.
    pub bytes: u64,
    /// SHA-256 of the content.
    pub sha256: String,
}

impl FileRef {
    /// Hashes a file in pieces (model files are tens of gigabytes).
    pub fn of_file(path: &Path) -> Result<Self> {
        let context = || format!("hashing {}", path.display());
        let mut file = File::open(path).map_err(|e| Error::io(context(), e))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        let mut bytes = 0u64;
        loop {
            let got = file
                .read(&mut buffer)
                .map_err(|e| Error::io(context(), e))?;
            if got == 0 {
                break;
            }
            hasher.update(&buffer[..got]);
            bytes += got as u64;
        }
        Ok(FileRef {
            name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            bytes,
            sha256: hex(&hasher.finalize()),
        })
    }
}

/// The model both sides computed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Name of the model, e.g. `mistral5-nano`.
    pub id: String,
    /// The model files (weights, parameters, tokenizer) with their hashes.
    pub files: Vec<FileRef>,
}

/// One side of a comparison: which engine computed, at which tier, with which switches.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideInfo {
    /// Name of the engine, e.g. `moe`.
    pub engine: String,
    /// Version of the engine (release or commit).
    pub engine_version: String,
    /// The backend that computed, e.g. `ref-scalar`, `vulkan`.
    pub backend: String,
    /// Precision tier, e.g. `exact`, `fast`.
    pub tier: String,
    /// The precision recipe (name or hash of the per-tensor formats); empty if the tier says
    /// it all.
    pub recipe: String,
    /// Every switch that was set and can change the output compared with tier `exact`, with
    /// its value. Empty means: none.
    pub approximations: Vec<Approximation>,
}

/// One approximation switch, e.g. `draft-verify-experts` = `6`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Approximation {
    /// Name of the switch.
    pub name: String,
    /// Its value.
    pub value: String,
}

/// The texts a comparison ran on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusInfo {
    /// Name of the corpus.
    pub name: String,
    /// Revision of the corpus.
    pub revision: String,
    /// Name of the set.
    pub set: String,
    /// The set digest.
    pub sha256: String,
    /// Identifier of the tokenizer and its settings.
    pub tokenizer: String,
    /// Number of texts.
    pub texts: usize,
    /// Number of tokens over all texts.
    pub tokens: usize,
    /// SHA-256 over the token hashes of all texts, in order: two runs compared the same
    /// tokens exactly if this value is equal.
    pub tokens_sha256: String,
}

impl CorpusInfo {
    /// Describes a tokenized corpus set.
    pub fn of(set: &CorpusSet, tokenizer: &str, texts: &[TokenizedText]) -> Self {
        CorpusInfo {
            name: set.corpus.clone(),
            revision: set.revision.clone(),
            set: set.set.clone(),
            sha256: set.sha256.clone(),
            tokenizer: tokenizer.to_string(),
            texts: texts.len(),
            tokens: texts.iter().map(|t| t.tokens.len()).sum(),
            tokens_sha256: tokens_digest(texts),
        }
    }
}

/// SHA-256 over the lines `<token hash>  <text id>\n` of the texts, in order.
pub fn tokens_digest(texts: &[TokenizedText]) -> String {
    let mut hasher = Sha256::new();
    for text in texts {
        hasher.update(text.token_sha256().as_bytes());
        hasher.update(b"  ");
        hasher.update(text.id.as_bytes());
        hasher.update(b"\n");
    }
    hex(&hasher.finalize())
}
