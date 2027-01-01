//! The tekken tokenizer: loading `tekken.json`, encoding and decoding.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, SeqAccess, Visitor};

use crate::base64;
use crate::bpe::{Scratch, Vocab};
use crate::decode::StreamDecoder;
use crate::error::{Error, Result};
use crate::pretok::Splitter;

/// Prompt format versions that the reference library knows.
const KNOWN_VERSIONS: [(&str, u32); 7] = [
    ("v1", 1),
    ("v2", 2),
    ("v3", 3),
    ("v7", 7),
    ("v11", 11),
    ("v13", 13),
    ("v15", 15),
];

/// Most special tokens a file may ask for. Published files have about a thousand; the table is
/// filled up to the number in the file, whatever the file lists.
const MAX_SPECIAL_TOKENS: u32 = 1 << 16;

/// Special tokens of files up to format v7 that do not list their own.
const LEGACY_SPECIAL_TOKENS: [&str; 20] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

/// What [`Tekken::decode`] does with special tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecialTokenPolicy {
    /// Leave special tokens out of the text (the default).
    #[default]
    Ignore,
    /// Insert the name of the special token, for example `[INST]`.
    Keep,
    /// Fail with [`Error::UnexpectedSpecialToken`].
    Raise,
}

/// One entry of the special token table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecialToken {
    /// Name of the token as written in prompts, for example `[INST]`.
    pub text: String,
    /// `true` for control tokens. In the Mistral 5 file only `[THINK]` and
    /// `[/THINK]` are not control tokens.
    pub is_control: bool,
}

/// Image settings from the tokenizer file (kept for the upcoming image input).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct ImageConfig {
    /// Edge length of one image patch in pixels.
    pub image_patch_size: u32,
    /// Largest image edge in pixels.
    pub max_image_size: u32,
    /// Patches merged per axis; missing in old files, then 1.
    #[serde(default = "one")]
    pub spatial_merge_size: u32,
}

fn one() -> u32 {
    1
}

/// Reasoning effort rule of a tokenizer file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningEffortSpec {
    /// Value used when a request does not set the reasoning effort.
    pub default: String,
    /// Values the model accepts, in file order.
    pub values: Vec<String>,
}

/// The `model_settings_builder` section of a tokenizer file (format v15).
///
/// It states which settings a request may carry in `[MODEL_SETTINGS]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelSettingsSpec {
    /// Present if the model takes a reasoning effort.
    pub reasoning_effort: Option<ReasoningEffortSpec>,
    /// `true` if a JSON schema for the answer may be passed in the settings.
    pub json_schema: bool,
}

#[derive(Deserialize)]
struct RawConfig {
    pattern: String,
    default_vocab_size: u64,
    default_num_special_tokens: u64,
    version: String,
}

#[derive(Deserialize)]
struct RawEntry<'a> {
    rank: u64,
    #[serde(borrow)]
    token_bytes: Cow<'a, str>,
    #[serde(default)]
    #[allow(dead_code)]
    token_str: IgnoredAny,
}

#[derive(Deserialize)]
struct RawSpecial {
    rank: u64,
    token_str: String,
    #[serde(default = "yes")]
    is_control: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct RawReasoningEffort {
    #[serde(default)]
    default: Option<String>,
    #[serde(default)]
    values: Vec<String>,
}

#[derive(Deserialize)]
struct RawSettings {
    #[serde(default)]
    reasoning_effort: Option<RawReasoningEffort>,
    #[serde(default)]
    json_schema: Option<IgnoredAny>,
}

/// Token bytes in rank order, decoded while the JSON is parsed.
struct RawVocab {
    blob: Vec<u8>,
    offsets: Vec<u32>,
}

impl<'de> Deserialize<'de> for RawVocab {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct VocabVisitor;

        impl<'de> Visitor<'de> for VocabVisitor {
            type Value = RawVocab;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a list of vocabulary entries")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<RawVocab, A::Error> {
                use serde::de::Error as _;
                let mut blob = Vec::new();
                let mut offsets = vec![0u32];
                while let Some(entry) = seq.next_element::<RawEntry<'_>>()? {
                    let index = offsets.len() - 1;
                    if entry.rank != index as u64 {
                        return Err(A::Error::custom(format!(
                            "vocabulary entry {index} has rank {}",
                            entry.rank
                        )));
                    }
                    if !base64::decode_into(entry.token_bytes.as_bytes(), &mut blob) {
                        return Err(A::Error::custom(format!(
                            "vocabulary entry {index} is not valid base64"
                        )));
                    }
                    let end = u32::try_from(blob.len())
                        .map_err(|_| A::Error::custom("vocabulary is too large"))?;
                    offsets.push(end);
                }
                Ok(RawVocab { blob, offsets })
            }
        }

        deserializer.deserialize_seq(VocabVisitor)
    }
}

#[derive(Deserialize)]
struct RawFile {
    config: RawConfig,
    vocab: RawVocab,
    #[serde(default)]
    special_tokens: Option<Vec<RawSpecial>>,
    #[serde(default)]
    image: Option<ImageConfig>,
    /// Name of the image section in files up to format v11.
    #[serde(default)]
    multimodal: Option<ImageConfig>,
    #[serde(default)]
    audio: Option<IgnoredAny>,
    #[serde(default)]
    model_settings_builder: Option<RawSettings>,
}

/// A tekken tokenizer: byte-level BPE with a regex pre-tokenizer and a block
/// of special tokens in front of the vocabulary.
///
/// Token ids `0..num_special_tokens()` are special tokens; the id of an
/// ordinary token is `num_special_tokens() + rank`.
///
/// [`encode`](Self::encode) never produces special tokens, even if the text
/// spells one out (`"[INST]"` is encoded like any other text). Prompts with
/// special tokens are built by [`PromptFormat`](crate::PromptFormat).
///
/// ```no_run
/// use moe_tokenizer::{SpecialTokenPolicy, Tekken};
///
/// let tokenizer = Tekken::from_file("/path/to/model/tekken.json")?;
/// let ids = tokenizer.encode("Grüße aus Köln")?;
/// assert_eq!(tokenizer.decode(&ids, SpecialTokenPolicy::Ignore)?, "Grüße aus Köln");
/// # Ok::<(), moe_tokenizer::Error>(())
/// ```
pub struct Tekken {
    vocab: Vocab,
    splitter: Splitter,
    pattern: String,
    version: String,
    version_number: u32,
    special: Vec<SpecialToken>,
    special_ids: HashMap<String, u32>,
    num_special: u32,
    vocab_size: u32,
    image: Option<ImageConfig>,
    has_audio: bool,
    model_settings: Option<ModelSettingsSpec>,
}

impl fmt::Debug for Tekken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tekken")
            .field("version", &self.version)
            .field("vocab_size", &self.vocab_size)
            .field("num_special_tokens", &self.num_special)
            .field("builtin_pretokenizer", &self.splitter.is_builtin())
            .finish_non_exhaustive()
    }
}

impl Tekken {
    /// Loads a tokenizer from a `tekken.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_slice(&data)
    }

    /// Loads a tokenizer from the bytes of a `tekken.json` file.
    ///
    /// Broken input is rejected with an error; it never panics.
    pub fn from_slice(json: &[u8]) -> Result<Self> {
        let raw: RawFile = serde_json::from_slice(json)?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawFile) -> Result<Self> {
        let invalid = |message: String| Error::InvalidTokenizer(message);
        let RawFile {
            config,
            vocab,
            special_tokens,
            image,
            multimodal,
            audio,
            model_settings_builder,
        } = raw;

        let version_number = KNOWN_VERSIONS
            .iter()
            .find(|(name, _)| *name == config.version)
            .map(|&(_, number)| number)
            .ok_or_else(|| invalid(format!("unknown tokenizer version {:?}", config.version)))?;

        let num_special = u32::try_from(config.default_num_special_tokens)
            .ok()
            .filter(|&n| n <= MAX_SPECIAL_TOKENS)
            .ok_or_else(|| invalid("default_num_special_tokens is out of range".to_owned()))?;
        let vocab_size = u32::try_from(config.default_vocab_size)
            .map_err(|_| invalid("default_vocab_size is out of range".to_owned()))?;
        let listed = vocab.offsets.len() - 1;
        let inner = vocab_size.checked_sub(num_special).ok_or_else(|| {
            invalid("default_vocab_size is smaller than default_num_special_tokens".to_owned())
        })? as usize;
        if inner > listed {
            return Err(invalid(format!(
                "default_vocab_size needs {inner} vocabulary entries but the file has {listed}"
            )));
        }

        // Files may list more entries than the model uses.
        let RawVocab {
            mut blob,
            mut offsets,
        } = vocab;
        offsets.truncate(inner + 1);
        blob.truncate(offsets[inner] as usize);
        let vocab = Vocab::new(blob, offsets)?;

        let special = Self::special_tokens(special_tokens, version_number, num_special)?;
        let mut special_ids = HashMap::with_capacity(special.len());
        for (id, token) in special.iter().enumerate() {
            if special_ids.insert(token.text.clone(), id as u32).is_some() {
                return Err(invalid(format!(
                    "special token {:?} is listed twice",
                    token.text
                )));
            }
        }

        let image = match (image, multimodal) {
            (_, Some(_)) if version_number > 11 => {
                return Err(invalid(
                    "the image section must be called `image` in this tokenizer version".to_owned(),
                ));
            }
            (Some(image), _) | (None, Some(image)) => Some(image),
            (None, None) => None,
        };

        let model_settings = match model_settings_builder {
            Some(_) if version_number < 15 => {
                return Err(invalid(
                    "model_settings_builder needs tokenizer version v15 or newer".to_owned(),
                ));
            }
            Some(raw) => {
                let reasoning_effort = match raw.reasoning_effort {
                    None => None,
                    Some(effort) => {
                        let default = effort.default.ok_or_else(|| {
                            invalid("reasoning_effort must declare a default".to_owned())
                        })?;
                        if !effort.values.contains(&default) {
                            return Err(invalid(
                                "reasoning_effort default is not one of its values".to_owned(),
                            ));
                        }
                        Some(ReasoningEffortSpec {
                            default,
                            values: effort.values,
                        })
                    }
                };
                Some(ModelSettingsSpec {
                    reasoning_effort,
                    json_schema: raw.json_schema.is_some(),
                })
            }
            None => None,
        };

        Ok(Tekken {
            vocab,
            splitter: Splitter::for_pattern(&config.pattern)?,
            pattern: config.pattern,
            version: config.version,
            version_number,
            special,
            special_ids,
            num_special,
            vocab_size,
            image,
            has_audio: audio.is_some(),
            model_settings,
        })
    }

    fn special_tokens(
        listed: Option<Vec<RawSpecial>>,
        version_number: u32,
        num_special: u32,
    ) -> Result<Vec<SpecialToken>> {
        let invalid = |message: String| Error::InvalidTokenizer(message);
        let mut special: Vec<SpecialToken> = match listed {
            Some(listed) => {
                let mut special = Vec::with_capacity(num_special as usize);
                for (index, token) in listed.into_iter().enumerate() {
                    if token.rank != index as u64 {
                        return Err(invalid(format!(
                            "special token {index} has rank {}",
                            token.rank
                        )));
                    }
                    special.push(SpecialToken {
                        text: token.token_str,
                        is_control: token.is_control,
                    });
                }
                special
            }
            None if version_number > 7 => {
                return Err(invalid(
                    "the file does not list its special tokens".to_owned(),
                ));
            }
            None => LEGACY_SPECIAL_TOKENS
                .iter()
                .map(|text| SpecialToken {
                    text: (*text).to_owned(),
                    is_control: true,
                })
                .collect(),
        };
        if special.len() > num_special as usize {
            return Err(invalid(format!(
                "{} special tokens listed but default_num_special_tokens is {num_special}",
                special.len()
            )));
        }
        for id in special.len()..num_special as usize {
            special.push(SpecialToken {
                text: format!("<SPECIAL_{id}>"),
                is_control: true,
            });
        }
        Ok(special)
    }

    /// Encodes text into token ids, without any special tokens.
    ///
    /// With the built-in pre-tokenizer (all Mistral files so far) this only
    /// fails for a single input above 4 GiB. Files with an unknown pattern
    /// run on a backtracking regex engine, which can give up on extreme input.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    /// Like [`encode`](Self::encode), appending to `ids`. On an error `ids`
    /// keeps its original content.
    pub fn encode_into(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        let original_len = ids.len();
        let mut scratch = Scratch::default();
        let result = self.splitter.split(text, |piece| {
            self.vocab
                .encode_piece(piece, self.num_special, &mut scratch, ids)
        });
        if result.is_err() {
            ids.truncate(original_len);
        }
        result
    }

    /// Encodes bytes that are meant to be UTF-8. Invalid sequences are
    /// replaced by U+FFFD first, exactly like `String::from_utf8_lossy`.
    pub fn encode_bytes_lossy(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        self.encode(&String::from_utf8_lossy(bytes))
    }

    /// Decodes token ids into the raw bytes of the text.
    ///
    /// Token boundaries need not be character boundaries, so the result may
    /// not be valid UTF-8. Special tokens are handled according to `policy`;
    /// ids outside of the vocabulary give [`Error::UnknownToken`].
    pub fn decode_bytes(&self, ids: &[u32], policy: SpecialTokenPolicy) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.push_token_bytes(id, policy, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Decodes token ids into text.
    ///
    /// Invalid UTF-8 becomes U+FFFD. Like the reference library, every run of
    /// ordinary tokens between two special tokens is converted on its own, so
    /// a character that is cut by a special token is not glued back together.
    pub fn decode(&self, ids: &[u32], policy: SpecialTokenPolicy) -> Result<String> {
        let mut text = String::with_capacity(ids.len() * 4);
        let mut run = Vec::new();
        for &id in ids {
            if id < self.num_special {
                if !run.is_empty() {
                    text.push_str(&String::from_utf8_lossy(&run));
                    run.clear();
                }
                match policy {
                    SpecialTokenPolicy::Ignore => {}
                    SpecialTokenPolicy::Keep => text.push_str(&self.special[id as usize].text),
                    SpecialTokenPolicy::Raise => return Err(Error::UnexpectedSpecialToken(id)),
                }
            } else {
                run.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownToken(id))?);
            }
        }
        if !run.is_empty() {
            text.push_str(&String::from_utf8_lossy(&run));
        }
        Ok(text)
    }

    fn push_token_bytes(
        &self,
        id: u32,
        policy: SpecialTokenPolicy,
        bytes: &mut Vec<u8>,
    ) -> Result<()> {
        if id < self.num_special {
            match policy {
                SpecialTokenPolicy::Ignore => {}
                SpecialTokenPolicy::Keep => {
                    bytes.extend_from_slice(self.special[id as usize].text.as_bytes())
                }
                SpecialTokenPolicy::Raise => return Err(Error::UnexpectedSpecialToken(id)),
            }
        } else {
            bytes.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownToken(id))?);
        }
        Ok(())
    }

    /// Starts an incremental decoder for streaming output; see [`StreamDecoder`].
    pub fn stream_decoder(&self, policy: SpecialTokenPolicy) -> StreamDecoder<'_> {
        StreamDecoder::new(self, policy)
    }

    /// Bytes of an ordinary token; `None` for special tokens and unknown ids.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.bytes(id.checked_sub(self.num_special)?)
    }

    /// Id of the ordinary token with exactly these bytes, if there is one.
    pub fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        self.vocab
            .rank_of(bytes)
            .map(|rank| rank + self.num_special)
    }

    /// Entry of a special token; `None` for ordinary tokens and unknown ids.
    pub fn special_token(&self, id: u32) -> Option<&SpecialToken> {
        self.special.get(id as usize)
    }

    /// Id of the special token with this name, for example `"[INST]"`.
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_ids.get(name).copied()
    }

    /// `true` if `id` is a special token.
    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special
    }

    /// `true` if `id` is a special token that is marked as control token.
    pub fn is_control(&self, id: u32) -> bool {
        self.special
            .get(id as usize)
            .is_some_and(|token| token.is_control)
    }

    /// Total number of token ids (special plus ordinary tokens).
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Number of special token ids at the start of the id range.
    pub fn num_special_tokens(&self) -> u32 {
        self.num_special
    }

    /// Id of `<s>`, if the file has it.
    pub fn bos_id(&self) -> Option<u32> {
        self.special_id("<s>")
    }

    /// Id of `</s>`, if the file has it.
    pub fn eos_id(&self) -> Option<u32> {
        self.special_id("</s>")
    }

    /// Id of `<pad>`, if the file has it.
    pub fn pad_id(&self) -> Option<u32> {
        self.special_id("<pad>")
    }

    /// Id of `<unk>`, if the file has it.
    pub fn unk_id(&self) -> Option<u32> {
        self.special_id("<unk>")
    }

    /// Prompt format version of the file, for example `"v15"`.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Numeric part of [`version`](Self::version), for example `15`.
    pub fn version_number(&self) -> u32 {
        self.version_number
    }

    /// The pre-tokenizer regex of the file.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// `true` if the pattern runs on the built-in scanner instead of the
    /// regex engine.
    pub fn uses_builtin_pretokenizer(&self) -> bool {
        self.splitter.is_builtin()
    }

    /// Image settings of the file, if any.
    pub fn image_config(&self) -> Option<&ImageConfig> {
        self.image.as_ref()
    }

    /// `true` if the file has an audio section (audio input is not supported).
    pub fn has_audio_config(&self) -> bool {
        self.has_audio
    }

    /// The model settings rules of the file (format v15), if any.
    pub fn model_settings(&self) -> Option<&ModelSettingsSpec> {
        self.model_settings.as_ref()
    }

    /// Number of pieces the pre-tokenizer cuts `text` into. Only meant for
    /// measurements.
    #[doc(hidden)]
    pub fn count_pieces(&self, text: &str) -> Result<usize> {
        let mut count = 0;
        self.splitter.split(text, |_| {
            count += 1;
            Ok(())
        })?;
        Ok(count)
    }

    /// Switches the pre-tokenizer to the regex engine even though the
    /// pattern is built in. Only meant for tests and measurements that compare
    /// the two implementations.
    #[doc(hidden)]
    pub fn with_regex_pretokenizer(mut self) -> Result<Self> {
        self.splitter = Splitter::regex(&self.pattern)?;
        Ok(self)
    }
}
