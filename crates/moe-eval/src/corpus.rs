//! The evaluation corpus: manifest, integrity checks, sets, tokenisation.
//!
//! The corpus lives in `eval/corpus/` of the repository: plain files plus a `manifest.json`
//! that lists every file with its size and SHA-256 and assigns it to the sets `small` and
//! `full`. A set is identified by its **set digest**: the SHA-256 over the lines
//! `<sha256 of file>  <path>\n` of its files in manifest order. That digest is the
//! `corpus_sha256` of every result measured on the set.
//!
//! Loading verifies everything: a file whose size or hash differs from the manifest is an
//! error, never a warning, because a changed corpus silently changes every number.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Name of the manifest file inside the corpus directory.
pub const MANIFEST_NAME: &str = "manifest.json";
/// The `format` field of a corpus manifest.
pub const MANIFEST_FORMAT: &str = "moe-eval-corpus";
/// Largest corpus file that is accepted (the repository allows no file of 1 MB or more).
pub const MAX_FILE_BYTES: u64 = 1_000_000;

/// Lower-case hexadecimal SHA-256 of a byte string.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[usize::from(byte >> 4)] as char);
        out.push(DIGITS[usize::from(byte & 15)] as char);
    }
    out
}

/// One file of the corpus as listed in the manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    /// Stable identifier, e.g. `prose-de/01-faehre`.
    pub id: String,
    /// Path relative to the corpus directory, with `/` as separator.
    pub path: String,
    /// Category (first directory), e.g. `code`.
    pub category: String,
    /// Main natural language: `de`, `en` or `mixed`.
    pub language: String,
    /// What the file is: `text`, `markdown`, `chat`, `json`, `jsonl`, `rust`, `python`, `c`,
    /// `typescript`.
    pub format: String,
    /// Size in bytes.
    pub bytes: u64,
    /// Number of white-space separated words.
    pub words: u64,
    /// SHA-256 of the file.
    pub sha256: String,
    /// The sets the file belongs to.
    pub sets: Vec<String>,
}

/// Totals and digest of one set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetInfo {
    /// Number of files.
    pub files: usize,
    /// Sum of the file sizes.
    pub bytes: u64,
    /// Sum of the word counts.
    pub words: u64,
    /// The set digest (see the module documentation).
    pub sha256: String,
}

/// The manifest of the corpus.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusManifest {
    /// Always [`MANIFEST_FORMAT`].
    pub format: String,
    /// Version of the manifest layout.
    pub version: u32,
    /// Name of the corpus.
    pub name: String,
    /// Revision of the content (a date).
    pub revision: String,
    /// Licence of the texts (SPDX identifier).
    pub license: String,
    /// The sets with their totals and digests.
    pub sets: BTreeMap<String, SetInfo>,
    /// Every file, ordered by path.
    pub files: Vec<ManifestFile>,
}

/// One text of the corpus, loaded and verified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusText {
    /// Identifier from the manifest.
    pub id: String,
    /// Category from the manifest.
    pub category: String,
    /// Language from the manifest.
    pub language: String,
    /// Format from the manifest.
    pub format: String,
    /// SHA-256 of the file.
    pub sha256: String,
    /// The file content.
    pub content: String,
}

impl CorpusText {
    /// The text as it is fed to a tokenizer.
    ///
    /// Everything except chats is used as stored. A chat (`format == "chat"`) is a JSON
    /// document; it is flattened by [`render_chat`] into a neutral transcript. A tokenizer
    /// that knows the chat template of its model encodes [`CorpusText::content`] with it
    /// instead ([`Tokenizer::encode_text`]; for tekken files the prompt format v15).
    pub fn plain_text(&self) -> Result<String> {
        if self.format == "chat" {
            render_chat(&self.content).map_err(|e| Error::Corpus(format!("{}: {e}", self.id)))
        } else {
            Ok(self.content.clone())
        }
    }
}

/// Flattens a chat document (`{"messages": [{"role", "content", "tool_calls"?}, ...]}`) into
/// a neutral transcript: one block per message, `<role>` on its own line, then the content,
/// then one line of compact JSON per tool call, then a blank line.
pub fn render_chat(json: &str) -> std::result::Result<String, String> {
    let document: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let messages = document
        .get("messages")
        .and_then(|m| m.as_array())
        .ok_or("chat document has no array `messages`")?;
    let mut out = String::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(|r| r.as_str())
            .ok_or("chat message has no string `role`")?;
        out.push('<');
        out.push_str(role);
        out.push_str(">\n");
        if let Some(content) = message.get("content").and_then(|c| c.as_str()) {
            out.push_str(content);
            out.push('\n');
        }
        if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
            for call in calls {
                out.push_str(&call.to_string());
                out.push('\n');
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// A verified set of the corpus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusSet {
    /// Name of the corpus.
    pub corpus: String,
    /// Revision of the corpus.
    pub revision: String,
    /// Name of the set (`small`, `full`).
    pub set: String,
    /// The set digest.
    pub sha256: String,
    /// The texts in manifest order.
    pub texts: Vec<CorpusText>,
}

/// Turns text into token IDs. Implemented by the caller for the tokenizer of the model.
pub trait Tokenizer {
    /// A name that identifies the tokenizer and its settings in results (for a real model:
    /// name plus hash of the tokenizer file, plus whether a BOS token is prepended).
    fn id(&self) -> String;

    /// Encodes a text. The error is a plain message.
    fn encode(&self, text: &str) -> std::result::Result<Vec<u32>, String>;

    /// Encodes a text of the corpus. The default encodes [`CorpusText::plain_text`]; a
    /// tokenizer that knows the chat template of its model encodes chats with it.
    fn encode_text(&self, text: &CorpusText) -> std::result::Result<Vec<u32>, String> {
        self.encode(&text.plain_text().map_err(|e| e.to_string())?)
    }
}

/// One token per UTF-8 byte (IDs 0 to 255). For tests and the toy backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn id(&self) -> String {
        String::from("bytes-256")
    }

    fn encode(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }
}

/// A text as token IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedText {
    /// Identifier of the text.
    pub id: String,
    /// The tokens.
    pub tokens: Vec<u32>,
}

impl TokenizedText {
    /// SHA-256 over the tokens as little-endian `u32`.
    pub fn token_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        for token in &self.tokens {
            hasher.update(token.to_le_bytes());
        }
        hex(&hasher.finalize())
    }
}

impl CorpusSet {
    /// Tokenizes every text. `max_tokens` cuts each text after that many tokens (for slow
    /// references); texts that end up with fewer than two tokens are an error.
    pub fn tokenize(
        &self,
        tokenizer: &dyn Tokenizer,
        max_tokens: Option<usize>,
    ) -> Result<Vec<TokenizedText>> {
        self.texts
            .iter()
            .map(|text| {
                let mut tokens = tokenizer
                    .encode_text(text)
                    .map_err(|e| Error::Corpus(format!("{}: tokenizer: {e}", text.id)))?;
                if let Some(max) = max_tokens {
                    tokens.truncate(max);
                }
                if tokens.len() < 2 {
                    return Err(Error::Corpus(format!(
                        "{}: fewer than two tokens after tokenisation",
                        text.id
                    )));
                }
                Ok(TokenizedText {
                    id: text.id.clone(),
                    tokens,
                })
            })
            .collect()
    }
}

/// The set digest of a list of `(sha256, path)` pairs.
pub fn set_digest<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut hasher = Sha256::new();
    for (sha256, path) in files {
        hasher.update(sha256.as_bytes());
        hasher.update(b"  ");
        hasher.update(path.as_bytes());
        hasher.update(b"\n");
    }
    hex(&hasher.finalize())
}

/// Resolves a manifest path inside the corpus directory; refuses anything that could leave it.
fn safe_join(dir: &Path, relative: &str) -> Result<PathBuf> {
    let path = Path::new(relative);
    let plain = !relative.is_empty()
        && !relative.contains('\\')
        && path.components().all(|c| matches!(c, Component::Normal(_)));
    if !plain {
        return Err(Error::Corpus(format!(
            "manifest path `{relative}` is not a plain relative path"
        )));
    }
    Ok(dir.join(path))
}

fn read_checked(dir: &Path, relative: &str) -> Result<Vec<u8>> {
    let path = safe_join(dir, relative)?;
    let size = fs::metadata(&path)
        .map_err(|e| Error::io(format!("corpus file {relative}"), e))?
        .len();
    if size >= MAX_FILE_BYTES {
        return Err(Error::Corpus(format!(
            "{relative}: {size} bytes, the limit is {MAX_FILE_BYTES}"
        )));
    }
    fs::read(&path).map_err(|e| Error::io(format!("corpus file {relative}"), e))
}

impl CorpusManifest {
    /// Reads `manifest.json` from a corpus directory and checks its own consistency (format,
    /// unique IDs and paths, set totals and digests). Does not read the text files.
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(MANIFEST_NAME);
        let bytes = fs::read(&path).map_err(|e| Error::io("corpus manifest", e))?;
        let manifest: CorpusManifest =
            serde_json::from_slice(&bytes).map_err(|e| Error::json("corpus manifest", e))?;
        manifest.check()?;
        Ok(manifest)
    }

    fn files_of<'a>(&'a self, set: &'a str) -> impl Iterator<Item = &'a ManifestFile> {
        self.files
            .iter()
            .filter(move |file| file.sets.iter().any(|s| s == set))
    }

    fn info_of(&self, set: &str) -> SetInfo {
        SetInfo {
            files: self.files_of(set).count(),
            bytes: self.files_of(set).map(|f| f.bytes).sum(),
            words: self.files_of(set).map(|f| f.words).sum(),
            sha256: set_digest(
                self.files_of(set)
                    .map(|f| (f.sha256.as_str(), f.path.as_str())),
            ),
        }
    }

    /// Checks the manifest against itself.
    pub fn check(&self) -> Result<()> {
        if self.format != MANIFEST_FORMAT || self.version != 1 {
            return Err(Error::Corpus(format!(
                "unsupported manifest `{}` version {}",
                self.format, self.version
            )));
        }
        for (index, file) in self.files.iter().enumerate() {
            let valid_hash = file.sha256.len() == 64
                && file
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if !valid_hash {
                return Err(Error::Corpus(format!("{}: malformed sha256", file.path)));
            }
            if let Some(previous) = index.checked_sub(1).map(|i| &self.files[i])
                && previous.path >= file.path
            {
                return Err(Error::Corpus(format!(
                    "files must be listed in ascending path order without repeats ({})",
                    file.path
                )));
            }
            if self.files[..index].iter().any(|other| other.id == file.id) {
                return Err(Error::Corpus(format!("duplicate id `{}`", file.id)));
            }
            for set in &file.sets {
                if !self.sets.contains_key(set) {
                    return Err(Error::Corpus(format!(
                        "{}: set `{set}` is not declared",
                        file.path
                    )));
                }
            }
        }
        for (name, declared) in &self.sets {
            if *declared != self.info_of(name) {
                return Err(Error::Corpus(format!(
                    "totals or digest of set `{name}` do not match its files"
                )));
            }
        }
        Ok(())
    }

    /// Loads one set and verifies size and SHA-256 of every file in it.
    pub fn load_set(&self, dir: &Path, set: &str) -> Result<CorpusSet> {
        let info = self
            .sets
            .get(set)
            .ok_or_else(|| Error::Corpus(format!("no set `{set}` in the manifest")))?;
        let mut texts = Vec::with_capacity(info.files);
        for file in self.files_of(set) {
            let bytes = read_checked(dir, &file.path)?;
            if bytes.len() as u64 != file.bytes || sha256_hex(&bytes) != file.sha256 {
                return Err(Error::Corpus(format!(
                    "{} differs from the manifest (size or SHA-256)",
                    file.path
                )));
            }
            let content = String::from_utf8(bytes)
                .map_err(|_| Error::Corpus(format!("{} is not valid UTF-8", file.path)))?;
            texts.push(CorpusText {
                id: file.id.clone(),
                category: file.category.clone(),
                language: file.language.clone(),
                format: file.format.clone(),
                sha256: file.sha256.clone(),
                content,
            });
        }
        Ok(CorpusSet {
            corpus: self.name.clone(),
            revision: self.revision.clone(),
            set: set.to_string(),
            sha256: info.sha256.clone(),
            texts,
        })
    }

    /// Recomputes sizes, word counts, hashes and set totals from the files on disk. Used by
    /// the maintenance example `corpus_manifest` after a text was changed on purpose.
    pub fn refresh(&mut self, dir: &Path) -> Result<()> {
        for file in &mut self.files {
            let bytes = read_checked(dir, &file.path)?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| Error::Corpus(format!("{} is not valid UTF-8", file.path)))?;
            file.bytes = bytes.len() as u64;
            file.words = text.split_whitespace().count() as u64;
            file.sha256 = sha256_hex(&bytes);
        }
        self.files.sort_by(|a, b| a.path.cmp(&b.path));
        let names: Vec<String> = self.sets.keys().cloned().collect();
        for name in names {
            let info = self.info_of(&name);
            self.sets.insert(name, info);
        }
        self.check()
    }

    /// Writes the manifest back to its directory.
    pub fn write(&self, dir: &Path) -> Result<()> {
        let mut json =
            serde_json::to_string_pretty(self).map_err(|e| Error::json("corpus manifest", e))?;
        json.push('\n');
        fs::write(dir.join(MANIFEST_NAME), json).map_err(|e| Error::io("corpus manifest", e))
    }
}

/// Loads and verifies a set of the corpus in one call.
pub fn load_corpus(dir: &Path, set: &str) -> Result<CorpusSet> {
    CorpusManifest::read(dir)?.load_set(dir, set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_known_input() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn chat_is_flattened() {
        let json = r#"{"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "assistant", "content": null, "tool_calls": [{"name": "f", "arguments": {"a": 1}}]},
            {"role": "tool", "content": "42"}
        ]}"#;
        assert_eq!(
            render_chat(json).unwrap(),
            "<system>\nBe brief.\n\n<assistant>\n{\"arguments\":{\"a\":1},\"name\":\"f\"}\n\n<tool>\n42\n\n"
        );
        assert!(render_chat("{}").is_err());
        assert!(render_chat("not json").is_err());
        assert!(render_chat(r#"{"messages": [{"content": "x"}]}"#).is_err());
    }

    #[test]
    fn unsafe_paths_are_refused() {
        let dir = Path::new("corpus");
        assert!(safe_join(dir, "a/b.txt").is_ok());
        for bad in ["../x", "/etc/passwd", "a/../../x", "", "a\\b", "./a"] {
            assert!(safe_join(dir, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn byte_tokenizer_and_token_hash() {
        let tokens = ByteTokenizer.encode("aä").unwrap();
        assert_eq!(tokens, vec![0x61, 0xC3, 0xA4]);
        let text = TokenizedText {
            id: "t".into(),
            tokens,
        };
        // SHA-256 of the 12 bytes 61 00 00 00 c3 00 00 00 a4 00 00 00.
        assert_eq!(
            text.token_sha256(),
            sha256_hex(&[0x61, 0, 0, 0, 0xC3, 0, 0, 0, 0xA4, 0, 0, 0])
        );
    }
}
