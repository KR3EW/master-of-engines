//! Reference packs: the logits of the reference on a corpus set, stored once and reused.
//!
//! Computing the reference is the slow part of every measurement (a scalar CPU pass over the
//! real model). A reference pack stores its result so that anyone with the same model files
//! can measure a candidate without running the reference again.
//!
//! # Why full rows
//!
//! The KL divergence needs the reference probability of *every* token: a pack that kept only
//! the most likely tokens plus the rest mass could bound the divergence but not compute it.
//! A pack therefore stores complete rows, in one of two encodings:
//!
//! - `f32-logits`: the logits as computed, 4 bytes per value. Bit-exact; comparing against
//!   the pack gives the same numbers as comparing against the live reference.
//! - `f16-logprobs`: the log-probabilities `ln p_i` rounded to IEEE half precision, 2 bytes
//!   per value. Log-probabilities instead of logits because half precision is densest near
//!   zero, which is where the tokens that carry the probability mass are. The rounding moves
//!   the reference distribution by a KL divergence of 1e-7 to a few 1e-6 nats (more for flat
//!   distributions); divergences measured against such a pack carry that noise floor. Use
//!   `f32-logits` to compare backends that are meant to be exact.
//!
//! The number of rows is what makes a pack large (`vocab × 2` or `× 4` bytes each), so the
//! scored positions can be thinned with [`PositionSelect`]; every token is still read.
//!
//! # File layout (version 1, all integers little-endian)
//!
//! ```text
//! offset 0   8 bytes   magic "MOEREFPK"
//!        8   u32       layout version (1)
//!       12   u32       H = length of the header in bytes
//!       16   H bytes   header: UTF-8 JSON, see `PackHeader`
//!            0-7 bytes zero padding to a multiple of 8
//!            body      for every text of the header, in order:
//!                        tokens      u32 × tokens
//!                        rows        (f32 | f16) × vocab × rows, positions ascending
//!            8 bytes   magic "MOEREFEN"
//!            32 bytes  SHA-256 over every byte before this field (the content hash)
//! ```
//!
//! The header names the model files with their hashes, the reference side (engine, tier,
//! recipe), the corpus set with its digest, the tokenizer, the selection of positions and,
//! per text, the token count, the row count and a hash of the tokens. Its `key_sha256` is a
//! hash over exactly the things that determine the content: model file hashes, corpus digest,
//! tokenizer, token hashes, tier, recipe and selection. Two packs with the same key hold the
//! same reference, whoever computed them and in whichever encoding.
//!
//! The content hash identifies the bytes of one pack; it is what a result quotes as
//! `reference_sha256`.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use moe_core::Backend;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::corpus::{TokenizedText, hex, sha256_hex};
use crate::describe::{CorpusInfo, ModelInfo, SideInfo};
use crate::error::{Error, Result, Side};
use crate::metrics::log_sum_exp;
use crate::read::{
    BackendSource, PositionSelect, ReadConfig, ReadReport, RowSource, compare_sources,
};
use crate::write::{Writer, WriterError};

const MAGIC: &[u8; 8] = b"MOEREFPK";
const END_MAGIC: &[u8; 8] = b"MOEREFEN";
const LAYOUT_VERSION: u32 = 1;
const MAX_HEADER_BYTES: u32 = 16 << 20;
const MAX_VOCAB: usize = 1 << 24;
/// The `format` field of a pack header.
pub const PACK_FORMAT: &str = "moe-reference-pack";

/// How the rows of a pack are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    /// Logits as `f32`: exact.
    #[serde(rename = "f32-logits")]
    F32Logits,
    /// Log-probabilities as IEEE half precision: half the size, noise floor around 1e-6 nats.
    #[serde(rename = "f16-logprobs")]
    F16Logprobs,
}

impl Encoding {
    /// Bytes per stored value.
    pub fn bytes_per_value(self) -> usize {
        match self {
            Encoding::F32Logits => 4,
            Encoding::F16Logprobs => 2,
        }
    }
}

/// One text of a pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackText {
    /// Identifier of the text.
    pub id: String,
    /// Number of tokens.
    pub tokens: usize,
    /// Number of stored rows.
    pub rows: usize,
    /// SHA-256 over the tokens as little-endian `u32`.
    pub token_sha256: String,
    /// First position that can have a row (absent: 0). Used by write packs, which hold rows
    /// only for the written part of a text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_from: Option<usize>,
    /// End of the positions that can have a row (absent: the number of tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_to: Option<usize>,
}

impl PackText {
    /// The positions `[from, to)` that can have a row.
    pub fn row_range(&self) -> (usize, usize) {
        (
            self.rows_from.unwrap_or(0),
            self.rows_to.unwrap_or(self.tokens),
        )
    }

    /// Whether position `p` has a row under `select`.
    pub fn has_row(&self, select: &PositionSelect, p: usize) -> bool {
        let (from, to) = self.row_range();
        p >= from && p < to && select.selects(p)
    }

    /// Number of rows under `select`.
    pub fn row_count(&self, select: &PositionSelect) -> usize {
        let (from, to) = self.row_range();
        select.count(to).saturating_sub(select.count(from))
    }
}

/// What a write pack says about how its texts were written.
///
/// A write pack holds, per prompt, the text the reference wrote after it (prompt plus
/// written tokens) and the rows of logits each written token was chosen from. It replaces the
/// reference on the write path ([`ReplayWriter`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WritePackInfo {
    /// How tokens were chosen (the [`crate::write::Chooser::id`]).
    pub chooser: String,
    /// Tokens of every text that served as its prompt (texts that are shorter are used
    /// whole).
    pub prompt_tokens: usize,
    /// Tokens written after every prompt.
    pub new_tokens: usize,
}

/// The header of a reference pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackHeader {
    /// Always [`PACK_FORMAT`].
    pub format: String,
    /// Layout version.
    pub version: u32,
    /// Size of the vocabulary: values per row.
    pub vocab: usize,
    /// Encoding of the rows.
    pub encoding: Encoding,
    /// The model with the hashes of its files.
    pub model: ModelInfo,
    /// The side that computed the rows.
    pub reference: SideInfo,
    /// The corpus set and tokenizer.
    pub corpus: CorpusInfo,
    /// Which positions have a row.
    pub select: PositionSelect,
    /// The texts in body order.
    pub texts: Vec<PackText>,
    /// Present in a write pack: how the texts were written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write: Option<WritePackInfo>,
    /// Hash over what determines the content (see the module documentation).
    pub key_sha256: String,
}

impl PackHeader {
    /// The key of this header's content (see [`pack_key`]); what `key_sha256` must hold.
    pub fn computed_key(&self) -> String {
        let mut key = pack_key(
            &self.model,
            &self.reference,
            &self.corpus,
            self.vocab,
            self.select,
        );
        let ranges: Vec<String> = self
            .texts
            .iter()
            .filter(|t| t.rows_from.is_some() || t.rows_to.is_some())
            .map(|t| {
                let (from, to) = t.row_range();
                format!("{}:{from}-{to}", t.id)
            })
            .collect();
        if !ranges.is_empty() || self.write.is_some() {
            // Only packs that use the newer fields get the longer key, so the keys of all
            // earlier packs stay valid.
            let mut text = format!("{key}\nranges {}\n", ranges.join(","));
            if let Some(write) = &self.write {
                text.push_str(&format!(
                    "write {} {} {}\n",
                    write.chooser, write.prompt_tokens, write.new_tokens
                ));
            }
            key = sha256_hex(text.as_bytes());
        }
        key
    }
}

/// What a caller says about a pack it is about to write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackMeta {
    /// The model with the hashes of its files.
    pub model: ModelInfo,
    /// The side that computes the rows.
    pub reference: SideInfo,
    /// The corpus set and tokenizer.
    pub corpus: CorpusInfo,
}

/// The key of a pack: a hash over everything that determines its content.
pub fn pack_key(
    model: &ModelInfo,
    reference: &SideInfo,
    corpus: &CorpusInfo,
    vocab: usize,
    select: PositionSelect,
) -> String {
    let mut files: Vec<String> = model
        .files
        .iter()
        .map(|f| format!("{}:{}", f.name, f.sha256))
        .collect();
    files.sort();
    let text = format!(
        "moe-reference-pack-key-1\nmodel {}\nfiles {}\ntier {}\nrecipe {}\ncorpus {}\ntokenizer {}\ntokens {}\nvocab {}\nselect {}/{}\n",
        model.id,
        files.join(","),
        reference.tier,
        reference.recipe,
        corpus.sha256,
        corpus.tokenizer,
        corpus.tokens_sha256,
        vocab,
        select.stride,
        select.offset,
    );
    sha256_hex(text.as_bytes())
}

/// Size in bytes of a pack with the given shape (header JSON not counted).
pub fn pack_body_bytes(vocab: usize, tokens: u64, rows: u64, encoding: Encoding) -> u64 {
    tokens * 4 + rows * vocab as u64 * encoding.bytes_per_value() as u64
}

/// Converts to IEEE half precision, round to nearest, ties to even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    if exponent == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1F {
        return sign | 0x7C00;
    }
    let round = |kept: u32, rest: u32, halfway: u32| {
        if rest > halfway || (rest == halfway && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        }
    };
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let kept = full >> shift;
        let rest = full & ((1u32 << shift) - 1);
        return sign | round(kept, rest, 1u32 << (shift - 1)) as u16;
    }
    let kept = ((half_exponent as u32) << 10) | (mantissa >> 13);
    // A carry out of the mantissa moves into the exponent, which is the correct result.
    sign | round(kept, mantissa & 0x1FFF, 0x1000) as u16
}

/// Converts from IEEE half precision (exact).
pub fn f16_to_f32(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 0x1F;
    let mantissa = u32::from(bits & 0x03FF);
    let magnitude = match exponent {
        0 => mantissa as f32 * (1.0 / 16_777_216.0),
        0x1F if mantissa == 0 => f32::INFINITY,
        0x1F => f32::NAN,
        _ => f32::from_bits(((u32::from(exponent) + 112) << 23) | (mantissa << 13)),
    };
    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn encode_row(row: &[f32], encoding: Encoding, out: &mut Vec<u8>) {
    out.clear();
    match encoding {
        Encoding::F32Logits => {
            for value in row {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        Encoding::F16Logprobs => {
            let lse = log_sum_exp(row);
            for &value in row {
                let logprob = (f64::from(value) - lse) as f32;
                out.extend_from_slice(&f32_to_f16(logprob).to_le_bytes());
            }
        }
    }
}

fn decode_row(bytes: &[u8], encoding: Encoding, out: &mut Vec<f32>) {
    match encoding {
        Encoding::F32Logits => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk)),
        ),
        Encoding::F16Logprobs => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| f16_to_f32(u16::from_le_bytes(chunk))),
        ),
    }
}

/// What [`write_reference_pack`] reports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackInfo {
    /// SHA-256 over the file up to the hash field: the identity of this pack.
    pub content_sha256: String,
    /// The key of the pack.
    pub key_sha256: String,
    /// Encoding of the rows.
    pub encoding: Encoding,
    /// Size of the file in bytes.
    pub bytes: u64,
    /// Number of stored rows.
    pub rows: u64,
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner
            .write_all(bytes)
            .map_err(|e| Error::io("writing reference pack", e))?;
        self.hasher.update(bytes);
        self.written += bytes.len() as u64;
        Ok(())
    }
}

/// Computes the reference rows of a list of texts and writes them as a pack.
///
/// The backend reads every text in chunks of `chunk` rows; one chunk of logits is alive at a
/// time.
pub fn write_reference_pack<B: Backend>(
    backend: &mut B,
    texts: &[TokenizedText],
    meta: &PackMeta,
    encoding: Encoding,
    select: PositionSelect,
    chunk: usize,
    path: &Path,
) -> Result<PackInfo> {
    select.validate()?;
    if chunk == 0 {
        return Err(Error::Config("chunk must be at least 1".into()));
    }
    let vocab = backend.desc().vocab;
    if vocab == 0 || vocab > MAX_VOCAB {
        return Err(Error::Pack(format!("unsupported vocabulary size {vocab}")));
    }
    let key = pack_key(&meta.model, &meta.reference, &meta.corpus, vocab, select);
    let header = PackHeader {
        format: PACK_FORMAT.to_string(),
        version: LAYOUT_VERSION,
        vocab,
        encoding,
        model: meta.model.clone(),
        reference: meta.reference.clone(),
        corpus: meta.corpus.clone(),
        select,
        texts: texts
            .iter()
            .map(|text| PackText {
                id: text.id.clone(),
                tokens: text.tokens.len(),
                rows: select.count(text.tokens.len()),
                token_sha256: text.token_sha256(),
                rows_from: None,
                rows_to: None,
            })
            .collect(),
        write: None,
        key_sha256: key.clone(),
    };
    let json = serde_json::to_vec(&header).map_err(|e| Error::json("pack header", e))?;
    let header_len = u32::try_from(json.len())
        .ok()
        .filter(|&n| n <= MAX_HEADER_BYTES)
        .ok_or_else(|| Error::Pack("header too large".into()))?;

    let file = File::create(path).map_err(|e| Error::io("creating reference pack", e))?;
    let mut out = HashingWriter {
        inner: BufWriter::with_capacity(1 << 20, file),
        hasher: Sha256::new(),
        written: 0,
    };
    out.put(MAGIC)?;
    out.put(&LAYOUT_VERSION.to_le_bytes())?;
    out.put(&header_len.to_le_bytes())?;
    out.put(&json)?;
    out.put(&[0u8; 8][..(8 - json.len() % 8) % 8])?;

    let mut source = BackendSource::new(backend, Side::Reference);
    let mut rows: Vec<f32> = Vec::new();
    let mut want: Vec<bool> = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    let mut stored = 0u64;
    for text in texts {
        if let Some(&token) = text.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::TargetOutOfRange {
                target: token,
                vocab,
            });
        }
        bytes.clear();
        for token in &text.tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        out.put(&bytes)?;
        source.begin_text(text)?;
        for start in (0..text.tokens.len()).step_by(chunk) {
            let end = (start + chunk).min(text.tokens.len());
            want.clear();
            want.extend((start..end).map(|p| select.selects(p)));
            rows.clear();
            source.rows(text, start, &want, &mut rows)?;
            for row in rows.chunks_exact(vocab) {
                if let Some(index) = row.iter().position(|v| !v.is_finite()) {
                    return Err(Error::NonFinite {
                        side: Side::Reference,
                        index,
                    });
                }
                encode_row(row, encoding, &mut bytes);
                out.put(&bytes)?;
                stored += 1;
            }
        }
        source.end_text()?;
    }
    out.put(END_MAGIC)?;
    let content = out.hasher.clone().finalize();
    out.inner
        .write_all(&content)
        .and_then(|()| out.inner.flush())
        .map_err(|e| Error::io("writing reference pack", e))?;
    Ok(PackInfo {
        content_sha256: hex(&content),
        key_sha256: key,
        encoding,
        bytes: out.written + 32,
        rows: stored,
    })
}

/// A reference pack opened for reading; a [`RowSource`] for [`compare_sources`].
pub struct PackSource {
    reader: BufReader<File>,
    hasher: Sha256,
    header: PackHeader,
    next_text: usize,
    rows_left: usize,
    position: usize,
    bytes: Vec<u8>,
}

impl PackSource {
    /// Opens a pack and reads and checks its header. Damaged or truncated files are refused
    /// here, before any row is read.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::io("opening reference pack", e))?;
        let file_len = file
            .metadata()
            .map_err(|e| Error::io("opening reference pack", e))?
            .len();
        let mut source = PackSource {
            reader: BufReader::with_capacity(1 << 20, file),
            hasher: Sha256::new(),
            header: PackHeader {
                format: String::new(),
                version: 0,
                vocab: 0,
                encoding: Encoding::F32Logits,
                model: ModelInfo::default(),
                reference: SideInfo::default(),
                corpus: CorpusInfo::default(),
                select: PositionSelect::default(),
                texts: Vec::new(),
                write: None,
                key_sha256: String::new(),
            },
            next_text: 0,
            rows_left: 0,
            position: 0,
            bytes: Vec::new(),
        };
        let mut fixed = [0u8; 16];
        source.take(&mut fixed)?;
        if &fixed[..8] != MAGIC {
            return Err(Error::Pack("not a reference pack (wrong magic)".into()));
        }
        let version = u32::from_le_bytes([fixed[8], fixed[9], fixed[10], fixed[11]]);
        let header_len = u32::from_le_bytes([fixed[12], fixed[13], fixed[14], fixed[15]]);
        if version != LAYOUT_VERSION {
            return Err(Error::Pack(format!("unsupported layout version {version}")));
        }
        if header_len > MAX_HEADER_BYTES || u64::from(header_len) + 16 > file_len {
            return Err(Error::Pack("header length is not plausible".into()));
        }
        let mut json = vec![0u8; header_len as usize];
        source.take(&mut json)?;
        let mut padding = [0u8; 8];
        let pad = (8 - header_len as usize % 8) % 8;
        source.take(&mut padding[..pad])?;
        let header: PackHeader =
            serde_json::from_slice(&json).map_err(|e| Error::json("pack header", e))?;
        if header.format != PACK_FORMAT || header.version != LAYOUT_VERSION {
            return Err(Error::Pack(
                "header does not describe a version 1 pack".into(),
            ));
        }
        if header.vocab == 0 || header.vocab > MAX_VOCAB {
            return Err(Error::Pack(format!(
                "unsupported vocabulary size {}",
                header.vocab
            )));
        }
        header
            .select
            .validate()
            .map_err(|_| Error::Pack("invalid position selection".into()))?;
        let mut body = 0u64;
        for text in &header.texts {
            let (from, to) = text.row_range();
            if from > to || to > text.tokens || text.rows != text.row_count(&header.select) {
                return Err(Error::Pack(format!("{}: row count does not fit", text.id)));
            }
            body = u64::try_from(text.tokens)
                .ok()
                .and_then(|t| t.checked_mul(4))
                .and_then(|t| {
                    let row = (header.vocab * header.encoding.bytes_per_value()) as u64;
                    (text.rows as u64).checked_mul(row)?.checked_add(t)
                })
                .and_then(|t| body.checked_add(t))
                .ok_or_else(|| Error::Pack("sizes in the header overflow".into()))?;
        }
        let expected = 16 + u64::from(header_len) + pad as u64 + body + 40;
        if expected != file_len {
            return Err(Error::Pack(format!(
                "file has {file_len} bytes, the header describes {expected} (truncated or damaged)"
            )));
        }
        if header.computed_key() != header.key_sha256 {
            return Err(Error::Pack(
                "key does not match the header it sits in".into(),
            ));
        }
        source.header = header;
        Ok(source)
    }

    /// The header of the pack.
    pub fn header(&self) -> &PackHeader {
        &self.header
    }

    /// Starts the next text of the pack and returns its entry and its stored tokens. The
    /// rows follow through [`RowSource::rows`] with the text's ID.
    pub fn begin_stored_text(&mut self) -> Result<(PackText, Vec<u32>)> {
        let (entry, bytes) = self.read_stored_tokens()?;
        if sha256_hex(&bytes) != entry.token_sha256 {
            return Err(Error::Pack(format!(
                "{}: stored tokens do not match their hash",
                entry.id
            )));
        }
        let tokens = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk))
            .collect();
        Ok((entry, tokens))
    }

    /// Reads the token bytes of the next text and moves to its rows.
    fn read_stored_tokens(&mut self) -> Result<(PackText, Vec<u8>)> {
        if self.rows_left != 0 {
            return Err(Error::Pack("previous text was not read to its end".into()));
        }
        let entry = self
            .header
            .texts
            .get(self.next_text)
            .ok_or_else(|| Error::Pack("the pack has no further text".into()))?
            .clone();
        let mut bytes = vec![0u8; entry.tokens * 4];
        self.take(&mut bytes)?;
        self.next_text += 1;
        self.rows_left = entry.rows;
        self.position = 0;
        Ok((entry, bytes))
    }

    /// Reads the next text without using it (its bytes still count for the content hash).
    /// Returns its ID.
    pub fn skip_text(&mut self) -> Result<String> {
        let (entry, _) = self.begin_stored_text()?;
        let row_bytes = self.header.vocab * self.header.encoding.bytes_per_value();
        let mut buffer = std::mem::take(&mut self.bytes);
        buffer.resize(row_bytes, 0);
        while self.rows_left > 0 {
            self.take(&mut buffer)?;
            self.rows_left -= 1;
        }
        self.bytes = buffer;
        self.position = entry.tokens;
        Ok(entry.id)
    }

    fn take(&mut self, buffer: &mut [u8]) -> Result<()> {
        self.reader
            .read_exact(buffer)
            .map_err(|e| Error::io("reading reference pack", e))?;
        self.hasher.update(&*buffer);
        Ok(())
    }

    /// Checks the end marker and the content hash and returns the hash. Call after the last
    /// text; a pack that was not read to its end is an error.
    pub fn finish(mut self) -> Result<String> {
        if self.next_text != self.header.texts.len() || self.rows_left != 0 {
            return Err(Error::Pack(
                "the pack holds more texts than were compared".into(),
            ));
        }
        let mut magic = [0u8; 8];
        self.take(&mut magic)?;
        if &magic != END_MAGIC {
            return Err(Error::Pack("end marker missing".into()));
        }
        let computed = hex(&self.hasher.clone().finalize());
        let mut stored = [0u8; 32];
        self.reader
            .read_exact(&mut stored)
            .map_err(|e| Error::io("reading reference pack", e))?;
        if hex(&stored) != computed {
            return Err(Error::Pack(
                "content hash does not match: the pack is damaged".into(),
            ));
        }
        Ok(computed)
    }
}

impl RowSource for PackSource {
    fn vocab(&self) -> usize {
        self.header.vocab
    }

    fn begin_text(&mut self, text: &TokenizedText) -> Result<()> {
        if self.rows_left != 0 {
            return Err(Error::Pack("previous text was not read to its end".into()));
        }
        let entry = self
            .header
            .texts
            .get(self.next_text)
            .ok_or_else(|| Error::Pack(format!("{}: the pack has no further text", text.id)))?;
        if entry.id != text.id {
            return Err(Error::Pack(format!(
                "texts out of order: the pack continues with `{}`, the corpus with `{}`",
                entry.id, text.id
            )));
        }
        let (entry, bytes) = self.read_stored_tokens()?;
        let same = entry.tokens == text.tokens.len()
            && bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(&text.tokens)
                .all(|(&chunk, &token)| u32::from_le_bytes(chunk) == token);
        if !same || sha256_hex(&bytes) != entry.token_sha256 {
            return Err(Error::Pack(format!(
                "{}: tokens differ from the pack (another tokenizer, prompt format or corpus revision)",
                text.id
            )));
        }
        Ok(())
    }

    fn rows(
        &mut self,
        text: &TokenizedText,
        start: usize,
        want: &[bool],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        if start != self.position {
            return Err(Error::Pack(format!(
                "{}: rows requested out of order",
                text.id
            )));
        }
        let row_bytes = self.header.vocab * self.header.encoding.bytes_per_value();
        let entry = self
            .next_text
            .checked_sub(1)
            .and_then(|i| self.header.texts.get(i))
            .ok_or_else(|| Error::Pack("rows requested before a text was begun".into()))?
            .clone();
        let mut buffer = std::mem::take(&mut self.bytes);
        buffer.resize(row_bytes, 0);
        for (index, &wanted) in want.iter().enumerate() {
            if wanted != entry.has_row(&self.header.select, start + index) {
                return Err(Error::Pack(
                    "the requested positions are not the positions the pack stores".into(),
                ));
            }
            if wanted {
                if self.rows_left == 0 {
                    return Err(Error::Pack(format!(
                        "{}: more rows requested than stored",
                        text.id
                    )));
                }
                self.take(&mut buffer)?;
                decode_row(&buffer, self.header.encoding, out);
                self.rows_left -= 1;
            }
        }
        self.bytes = buffer;
        self.position = start + want.len();
        Ok(())
    }

    fn end_text(&mut self) -> Result<()> {
        if self.rows_left != 0 {
            return Err(Error::Pack(
                "text ended before all of its rows were read".into(),
            ));
        }
        Ok(())
    }
}

/// Compares a candidate backend against a reference pack on the read path.
///
/// `texts` must be the texts of the pack, in order and with identical tokens. The positions
/// that are scored are those the pack stores; `config.select` is ignored. Returns the report
/// together with the header and the verified content hash of the pack.
pub fn compare_read_pack<C: Backend>(
    pack: &Path,
    candidate: &mut C,
    texts: &[TokenizedText],
    config: &ReadConfig,
) -> Result<(ReadReport, PackHeader, String)> {
    let mut source = PackSource::open(pack)?;
    if source.header.texts.len() != texts.len() {
        return Err(Error::Pack(format!(
            "the pack holds {} texts, the corpus {}",
            source.header.texts.len(),
            texts.len()
        )));
    }
    let config = ReadConfig {
        select: source.header.select,
        ..*config
    };
    let report = compare_sources(
        &mut source,
        &mut BackendSource::new(candidate, Side::Candidate),
        texts,
        &config,
    )?;
    let header = source.header.clone();
    let content = source.finish()?;
    Ok((report, header, content))
}

/// Identity of a pack under construction; a resumed build must have the same.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct BuildPlan {
    format: String,
    vocab: usize,
    encoding: Encoding,
    model: ModelInfo,
    reference: SideInfo,
    corpus: CorpusInfo,
    select: PositionSelect,
    write: Option<WritePackInfo>,
}

/// Writes a reference pack text by text, so that a long computation survives an interruption.
///
/// Every finished text is kept as a part file in the directory `<pack>.parts/` beside the
/// pack. Opening a builder for the same pack again finds the parts and continues after the
/// last finished text (the plan, i.e. model files, reference side, corpus, encoding and
/// selection, must be the same). [`PackBuilder::finish`] writes the pack from the parts in one
/// sequential pass and removes the part directory.
///
/// The corpus record of the finished pack (number of texts and tokens, token digest) is
/// computed from the texts that were actually stored; for a write pack these are the prompts
/// with what the reference wrote after them.
pub struct PackBuilder {
    path: std::path::PathBuf,
    parts: std::path::PathBuf,
    plan: BuildPlan,
    done: Vec<PackText>,
}

/// One text being written by a [`PackBuilder`].
pub struct TextPart<'a> {
    builder: &'a mut PackBuilder,
    entry: PackText,
    file: BufWriter<File>,
    temp: std::path::PathBuf,
    expected_rows: usize,
    rows: usize,
    bytes: Vec<u8>,
}

/// The directory in which a [`PackBuilder`] keeps the finished texts of `pack`.
pub fn parts_dir(pack: &Path) -> std::path::PathBuf {
    let mut name = pack.as_os_str().to_owned();
    name.push(".parts");
    std::path::PathBuf::from(name)
}

fn part_name(index: usize) -> String {
    format!("text-{index:05}")
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let temp = path.with_extension("tmp");
    std::fs::write(&temp, bytes).map_err(|e| Error::io("writing pack part", e))?;
    std::fs::rename(&temp, path).map_err(|e| Error::io("writing pack part", e))
}

impl PackBuilder {
    /// Starts a pack, or resumes one whose part directory already exists.
    pub fn open(
        path: &Path,
        vocab: usize,
        encoding: Encoding,
        meta: &PackMeta,
        select: PositionSelect,
        write: Option<WritePackInfo>,
    ) -> Result<Self> {
        select.validate()?;
        if vocab == 0 || vocab > MAX_VOCAB {
            return Err(Error::Pack(format!("unsupported vocabulary size {vocab}")));
        }
        let parts = parts_dir(path);
        let plan = BuildPlan {
            format: PACK_FORMAT.to_string(),
            vocab,
            encoding,
            model: meta.model.clone(),
            reference: meta.reference.clone(),
            corpus: meta.corpus.clone(),
            select,
            write,
        };
        let plan_path = parts.join("plan.json");
        let mut done = Vec::new();
        if plan_path.exists() {
            let bytes = std::fs::read(&plan_path).map_err(|e| Error::io("reading pack plan", e))?;
            let found: BuildPlan =
                serde_json::from_slice(&bytes).map_err(|e| Error::json("pack plan", e))?;
            if found != plan {
                return Err(Error::Pack(format!(
                    "{} belongs to another pack (model, reference, corpus, encoding or selection differ); move it away to start over",
                    parts.display()
                )));
            }
            loop {
                let entry_path = parts.join(format!("{}.json", part_name(done.len())));
                if !entry_path.exists() {
                    break;
                }
                let bytes =
                    std::fs::read(&entry_path).map_err(|e| Error::io("reading pack part", e))?;
                let entry: PackText =
                    serde_json::from_slice(&bytes).map_err(|e| Error::json("pack part", e))?;
                let data = parts.join(format!("{}.bin", part_name(done.len())));
                let expected =
                    pack_body_bytes(vocab, entry.tokens as u64, entry.rows as u64, encoding);
                let found = std::fs::metadata(&data)
                    .map_err(|e| Error::io("reading pack part", e))?
                    .len();
                if found != expected {
                    return Err(Error::Pack(format!(
                        "{}: {found} bytes, expected {expected}",
                        data.display()
                    )));
                }
                done.push(entry);
            }
        } else {
            std::fs::create_dir_all(&parts).map_err(|e| Error::io("creating pack parts", e))?;
            let json = serde_json::to_vec_pretty(&plan).map_err(|e| Error::json("pack plan", e))?;
            write_atomic(&plan_path, &json)?;
        }
        Ok(PackBuilder {
            path: path.to_path_buf(),
            parts,
            plan,
            done,
        })
    }

    /// The texts that are finished, in order.
    pub fn done(&self) -> &[PackText] {
        &self.done
    }

    /// Size of the vocabulary: values per row.
    pub fn vocab(&self) -> usize {
        self.plan.vocab
    }

    /// Starts the next text. `rows_from` and `rows_to` limit the positions that get a row
    /// (`None`: from the start, to the end).
    pub fn begin_text(
        &mut self,
        id: &str,
        tokens: &[u32],
        rows_from: Option<usize>,
        rows_to: Option<usize>,
    ) -> Result<TextPart<'_>> {
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= self.plan.vocab) {
            return Err(Error::TargetOutOfRange {
                target: token,
                vocab: self.plan.vocab,
            });
        }
        let mut entry = PackText {
            id: id.to_string(),
            tokens: tokens.len(),
            rows: 0,
            token_sha256: TokenizedText {
                id: id.to_string(),
                tokens: tokens.to_vec(),
            }
            .token_sha256(),
            rows_from,
            rows_to,
        };
        let (from, to) = entry.row_range();
        if from > to || to > tokens.len() {
            return Err(Error::Pack(format!(
                "{id}: row range {from}..{to} is outside the text"
            )));
        }
        entry.rows = entry.row_count(&self.plan.select);
        let temp = self
            .parts
            .join(format!("{}.bin.tmp", part_name(self.done.len())));
        let file = File::create(&temp).map_err(|e| Error::io("creating pack part", e))?;
        let mut file = BufWriter::with_capacity(1 << 20, file);
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for token in tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        file.write_all(&bytes)
            .map_err(|e| Error::io("writing pack part", e))?;
        let expected_rows = entry.rows;
        Ok(TextPart {
            builder: self,
            entry,
            file,
            temp,
            expected_rows,
            rows: 0,
            bytes,
        })
    }

    /// Writes the pack from its parts and removes the part directory.
    pub fn finish(self) -> Result<PackInfo> {
        let texts: Vec<TokenizedTextRef<'_>> = self
            .done
            .iter()
            .map(|t| TokenizedTextRef {
                id: &t.id,
                token_sha256: &t.token_sha256,
            })
            .collect();
        let mut corpus = self.plan.corpus.clone();
        corpus.texts = self.done.len();
        corpus.tokens = self.done.iter().map(|t| t.tokens).sum();
        corpus.tokens_sha256 = digest_of_refs(&texts);
        let mut header = PackHeader {
            format: PACK_FORMAT.to_string(),
            version: LAYOUT_VERSION,
            vocab: self.plan.vocab,
            encoding: self.plan.encoding,
            model: self.plan.model.clone(),
            reference: self.plan.reference.clone(),
            corpus,
            select: self.plan.select,
            texts: self.done.clone(),
            write: self.plan.write.clone(),
            key_sha256: String::new(),
        };
        header.key_sha256 = header.computed_key();
        let json = serde_json::to_vec(&header).map_err(|e| Error::json("pack header", e))?;
        let header_len = u32::try_from(json.len())
            .ok()
            .filter(|&n| n <= MAX_HEADER_BYTES)
            .ok_or_else(|| Error::Pack("header too large".into()))?;
        let temp = self.path.with_extension("refpack.tmp");
        let file = File::create(&temp).map_err(|e| Error::io("creating reference pack", e))?;
        let mut out = HashingWriter {
            inner: BufWriter::with_capacity(1 << 20, file),
            hasher: Sha256::new(),
            written: 0,
        };
        out.put(MAGIC)?;
        out.put(&LAYOUT_VERSION.to_le_bytes())?;
        out.put(&header_len.to_le_bytes())?;
        out.put(&json)?;
        out.put(&[0u8; 8][..(8 - json.len() % 8) % 8])?;
        let mut buffer = vec![0u8; 1 << 20];
        let mut rows = 0u64;
        for (index, entry) in self.done.iter().enumerate() {
            let data = self.parts.join(format!("{}.bin", part_name(index)));
            let mut part = File::open(&data).map_err(|e| Error::io("reading pack part", e))?;
            loop {
                let got = part
                    .read(&mut buffer)
                    .map_err(|e| Error::io("reading pack part", e))?;
                if got == 0 {
                    break;
                }
                out.put(&buffer[..got])?;
            }
            rows += entry.rows as u64;
        }
        out.put(END_MAGIC)?;
        let content = out.hasher.clone().finalize();
        out.inner
            .write_all(&content)
            .and_then(|()| out.inner.flush())
            .map_err(|e| Error::io("writing reference pack", e))?;
        drop(out.inner);
        std::fs::rename(&temp, &self.path).map_err(|e| Error::io("writing reference pack", e))?;
        std::fs::remove_dir_all(&self.parts).map_err(|e| Error::io("removing pack parts", e))?;
        Ok(PackInfo {
            content_sha256: hex(&content),
            key_sha256: header.key_sha256,
            encoding: self.plan.encoding,
            bytes: out.written + 32,
            rows,
        })
    }
}

struct TokenizedTextRef<'a> {
    id: &'a str,
    token_sha256: &'a str,
}

/// The token digest of [`crate::describe::tokens_digest`] from stored hashes.
fn digest_of_refs(texts: &[TokenizedTextRef<'_>]) -> String {
    let mut hasher = Sha256::new();
    for text in texts {
        hasher.update(text.token_sha256.as_bytes());
        hasher.update(b"  ");
        hasher.update(text.id.as_bytes());
        hasher.update(b"\n");
    }
    hex(&hasher.finalize())
}

impl TextPart<'_> {
    /// Number of rows the text needs.
    pub fn expected_rows(&self) -> usize {
        self.expected_rows
    }

    /// Whether position `p` gets a row.
    pub fn wants(&self, p: usize) -> bool {
        self.entry.has_row(&self.builder.plan.select, p)
    }

    /// Appends the row of the next position that has one.
    pub fn push_row(&mut self, row: &[f32]) -> Result<()> {
        if row.len() != self.builder.plan.vocab {
            return Err(Error::RowLength {
                reference: self.builder.plan.vocab,
                candidate: row.len(),
            });
        }
        if self.rows >= self.expected_rows {
            return Err(Error::Pack(format!(
                "{}: more rows than positions",
                self.entry.id
            )));
        }
        if let Some(index) = row.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFinite {
                side: Side::Reference,
                index,
            });
        }
        encode_row(row, self.builder.plan.encoding, &mut self.bytes);
        self.file
            .write_all(&self.bytes)
            .map_err(|e| Error::io("writing pack part", e))?;
        self.rows += 1;
        Ok(())
    }

    /// Ends the text; from now on it counts as done, also for a resumed build.
    pub fn finish(mut self) -> Result<()> {
        if self.rows != self.expected_rows {
            return Err(Error::Pack(format!(
                "{}: {} rows written, {} expected",
                self.entry.id, self.rows, self.expected_rows
            )));
        }
        self.file
            .flush()
            .map_err(|e| Error::io("writing pack part", e))?;
        self.file
            .get_ref()
            .sync_all()
            .map_err(|e| Error::io("writing pack part", e))?;
        let index = self.builder.done.len();
        let data = self.builder.parts.join(format!("{}.bin", part_name(index)));
        std::fs::rename(&self.temp, &data).map_err(|e| Error::io("writing pack part", e))?;
        let json =
            serde_json::to_vec_pretty(&self.entry).map_err(|e| Error::json("pack part", e))?;
        write_atomic(
            &self
                .builder
                .parts
                .join(format!("{}.json", part_name(index))),
            &json,
        )?;
        self.builder.done.push(self.entry.clone());
        Ok(())
    }
}

/// The reference on the write path, replayed from a write pack (see [`WritePackInfo`]).
///
/// Prompts must come in the order of the pack. A replayed reference delivers one token per
/// round, with the row it was chosen from, and is never forced.
pub struct ReplayWriter {
    source: PackSource,
    info: WritePackInfo,
    current: Option<Replay>,
}

struct Replay {
    text: TokenizedText,
    next: usize,
    end: usize,
}

impl ReplayWriter {
    /// Opens a write pack.
    pub fn open(path: &Path) -> Result<Self> {
        let source = PackSource::open(path)?;
        let info = source.header().write.clone().ok_or_else(|| {
            Error::Pack(format!(
                "{} is a read pack, not a write pack",
                path.display()
            ))
        })?;
        Ok(ReplayWriter {
            source,
            info,
            current: None,
        })
    }

    /// The header of the pack.
    pub fn header(&self) -> &PackHeader {
        self.source.header()
    }

    /// How the pack was written.
    pub fn info(&self) -> &WritePackInfo {
        &self.info
    }

    fn end_current(&mut self) -> Result<()> {
        if let Some(replay) = self.current.take() {
            // Rows a comparison did not ask for still count for the content hash.
            let mut rest = Vec::new();
            let remaining = replay.end - replay.next;
            if remaining > 0 {
                let want = vec![true; remaining];
                self.source
                    .rows(&replay.text, replay.next, &want, &mut rest)?;
            }
            self.source.end_text()?;
        }
        Ok(())
    }

    /// Skips the next text of the pack (for a resumed comparison).
    pub fn skip(&mut self) -> Result<()> {
        self.end_current()?;
        self.source.skip_text().map(|_| ())
    }

    /// Checks the end of the pack and its content hash; returns the hash.
    pub fn finish(mut self) -> Result<String> {
        self.end_current()?;
        self.source.finish()
    }

    fn start_text(&mut self, prompt: &[u32]) -> Result<()> {
        self.end_current()?;
        let (entry, tokens) = self.source.begin_stored_text()?;
        let (from, to) = entry.row_range();
        let select = self.source.header().select;
        if prompt.is_empty()
            || tokens.len() < prompt.len()
            || tokens[..prompt.len()] != *prompt
            || from + 1 != prompt.len()
            || select.stride != 1
        {
            return Err(Error::Pack(format!(
                "{}: the write pack does not continue this prompt",
                entry.id
            )));
        }
        let text = TokenizedText {
            id: entry.id.clone(),
            tokens,
        };
        // Move to the first row without reading anything.
        let skip = vec![false; from];
        let mut none = Vec::new();
        self.source.rows(&text, 0, &skip, &mut none)?;
        self.current = Some(Replay {
            text,
            next: from,
            end: to,
        });
        Ok(())
    }
}

impl Writer for ReplayWriter {
    type Error = WriterError;

    fn vocab(&self) -> usize {
        self.source.header().vocab
    }

    fn start(&mut self, prompt: &[u32]) -> std::result::Result<(), WriterError> {
        self.start_text(prompt)
            .map_err(|e| WriterError::Backend(e.to_string()))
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
        let replay = self
            .current
            .as_mut()
            .ok_or(WriterError::Unsupported("round before start"))?;
        if replay.next >= replay.end {
            return Err(WriterError::Unsupported(
                "the write pack holds fewer written tokens than asked for",
            ));
        }
        self.source
            .rows(&replay.text, replay.next, &[true], logits)
            .map_err(|e| WriterError::Backend(e.to_string()))?;
        tokens.push(replay.text.tokens[replay.next + 1]);
        replay.next += 1;
        Ok(())
    }

    fn force(&mut self, _keep: usize, _token: u32) -> std::result::Result<(), WriterError> {
        Err(WriterError::Unsupported(
            "a replayed reference is never forced",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_known_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00); // halfway to 65536 rounds to infinity
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16(0.1), 0x2E66);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Smallest subnormal 2^-24 and the tie below it (2^-25 rounds to even, zero).
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001);
        assert_eq!(f32_to_f16(2.980_232_2e-8), 0x0000);
        assert_eq!(f32_to_f16(2.980_232_6e-8), 0x0001);
        // Ties to even in the normal range: 1 + 2^-11 lies halfway between 0x3C00 and 0x3C01.
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
    }

    #[test]
    fn half_precision_round_trips_every_value() {
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(value), bits, "{bits:#06x}");
        }
    }

    #[test]
    fn half_precision_rounds_to_nearest() {
        // Every f32 between two neighbouring halves maps to the nearer one.
        let mut rng = crate::stats::SplitMix64::new(3);
        for _ in 0..200_000 {
            let bits = rng.below(0x7C00) as u16;
            let lo = f16_to_f32(bits);
            let hi = f16_to_f32(bits + 1);
            if !hi.is_finite() {
                continue;
            }
            let t = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            let value = lo + (hi - lo) * t;
            let rounded = f16_to_f32(f32_to_f16(value));
            assert!(rounded == lo || rounded == hi);
            let nearest = if (value - lo) <= (hi - value) { lo } else { hi };
            if (value - lo) != (hi - value) {
                assert_eq!(rounded, nearest, "{value}");
            }
        }
    }

    #[test]
    fn body_size_formula() {
        assert_eq!(
            pack_body_bytes(262_144, 1000, 1000, Encoding::F32Logits),
            4000 + 1000 * 1_048_576
        );
        assert_eq!(
            pack_body_bytes(262_144, 1000, 250, Encoding::F16Logprobs),
            4000 + 250 * 524_288
        );
    }
}
