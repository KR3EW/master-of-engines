//! The corpus tokenized with a tekken tokenizer file (feature `tekken`).

use std::path::Path;

use moe_tokenizer::Tekken;

use crate::corpus::{Tokenizer, sha256_hex};
use crate::error::{Error, Result};

/// A tekken tokenizer as a [`Tokenizer`] of the corpus.
///
/// Texts are encoded as plain text. With `bos` the begin-of-sequence token is put in front
/// of every text, which is how a model sees the start of a conversation. The identifier names
/// the tokenizer version, the hash of the tokenizer file and the BOS setting, so two results
/// only claim the same tokens if all three agree.
pub struct TekkenTokenizer {
    tekken: Tekken,
    file_sha256: String,
    bos: Option<u32>,
}

impl TekkenTokenizer {
    /// Loads `tekken.json` (or any tekken tokenizer file).
    pub fn from_file(path: &Path, bos: bool) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::io("reading the tokenizer file", e))?;
        let tekken = Tekken::from_slice(&bytes)
            .map_err(|e| Error::Corpus(format!("tokenizer file: {e}")))?;
        let bos = if bos {
            Some(tekken.bos_id().ok_or_else(|| {
                Error::Corpus("the tokenizer has no begin-of-sequence token".into())
            })?)
        } else {
            None
        };
        Ok(TekkenTokenizer {
            tekken,
            file_sha256: sha256_hex(&bytes),
            bos,
        })
    }

    /// Size of the vocabulary.
    pub fn vocab(&self) -> usize {
        self.tekken.vocab_size() as usize
    }

    /// The tokenizer itself, e.g. to map token IDs to text for the HTTP comparison.
    pub fn tekken(&self) -> &Tekken {
        &self.tekken
    }
}

impl Tokenizer for TekkenTokenizer {
    fn id(&self) -> String {
        format!(
            "tekken-{}:{}:bos={}",
            self.tekken.version(),
            self.file_sha256,
            self.bos.is_some()
        )
    }

    fn encode(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        let mut tokens: Vec<u32> = self.bos.into_iter().collect();
        self.tekken
            .encode_into(text, &mut tokens)
            .map_err(|e| e.to_string())?;
        Ok(tokens)
    }
}
