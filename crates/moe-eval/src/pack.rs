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
    /// Hash over what determines the content (see the module documentation).
    pub key_sha256: String,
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
            })
            .collect(),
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
            if text.rows != header.select.count(text.tokens) {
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
        let key = pack_key(
            &header.model,
            &header.reference,
            &header.corpus,
            header.vocab,
            header.select,
        );
        if key != header.key_sha256 {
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
            .ok_or_else(|| Error::Pack(format!("{}: the pack has no further text", text.id)))?
            .clone();
        if entry.id != text.id {
            return Err(Error::Pack(format!(
                "texts out of order: the pack continues with `{}`, the corpus with `{}`",
                entry.id, text.id
            )));
        }
        let mut bytes = vec![0u8; entry.tokens * 4];
        self.take(&mut bytes)?;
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
        self.next_text += 1;
        self.rows_left = entry.rows;
        self.position = 0;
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
        let mut buffer = std::mem::take(&mut self.bytes);
        buffer.resize(row_bytes, 0);
        for (index, &wanted) in want.iter().enumerate() {
            if wanted != self.header.select.selects(start + index) {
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
