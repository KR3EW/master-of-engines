//! The measurements of the program `moe-eval` (feature `reference`).
//!
//! Every measurement works text by text and keeps the result of each finished text in a
//! directory beside its output (`<out>.partial/`). A run that is interrupted (a long run on the
//! real model takes hours) continues after the last finished text when it is started again
//! with the same arguments; the result file is the same as from an uninterrupted run. The
//! texts are processed in corpus order, and the numbers do not depend on the number of
//! threads: the reference backend sums every value in a fixed order whatever the thread
//! count, and the metrics are computed on one thread.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::choose::SampleChooser;
use crate::corpus::{CorpusSet, TokenizedText, Tokenizer, load_corpus};
use crate::describe::{CorpusInfo, ModelInfo, SideInfo};
use crate::draft::{DraftSettings, DriverWriter};
use crate::error::Side;
use crate::error::{Error, Result};
use crate::manifest::{AccuracyManifest, WriteSection};
use crate::metrics::{PositionMetrics, Scratch};
use crate::pack::{Encoding, PackBuilder, PackMeta, PackSource, ReplayWriter, WritePackInfo};
use crate::read::{BackendSource, PositionSelect, ReadConfig, ReadReport, RowSource, compare_text};
use crate::reference::{LoadedSide, WeightSpec, load_side, model_info};
use crate::stats::BootstrapConfig;
use crate::tekken::TekkenTokenizer;
use crate::write::{
    Chooser, StepWriter, WriteConfig, WriteReport, WriteTextOutcome, WriteTextResult, Writer,
    prompts_from, write_text,
};

/// Which paths a run measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Paths {
    /// Only the read path.
    Read,
    /// Only the write path.
    Write,
    /// Both.
    Both,
}

impl Paths {
    /// Parses `read`, `write` or `both`.
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "read" => Ok(Paths::Read),
            "write" => Ok(Paths::Write),
            "both" => Ok(Paths::Both),
            other => Err(Error::Config(format!(
                "--path must be read, write or both, found `{other}`"
            ))),
        }
    }

    /// Whether the read path is measured.
    pub fn read(self) -> bool {
        self != Paths::Write
    }

    /// Whether the write path is measured.
    pub fn write(self) -> bool {
        self != Paths::Read
    }
}

/// How tokens are chosen on the write path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChooserSpec {
    /// The most likely token.
    Greedy,
    /// The sampling settings of the model vendor with a fixed seed.
    Vendor(u64),
}

impl ChooserSpec {
    /// Parses `greedy` or `sample:<seed>`.
    pub fn parse(text: &str) -> Result<Self> {
        if text == "greedy" {
            return Ok(ChooserSpec::Greedy);
        }
        text.strip_prefix("sample:")
            .and_then(|seed| seed.parse().ok())
            .map(ChooserSpec::Vendor)
            .ok_or_else(|| {
                Error::Config(format!(
                    "--chooser must be `greedy` or `sample:<seed>`, found `{text}`"
                ))
            })
    }

    /// The chooser.
    pub fn chooser(self) -> SampleChooser {
        match self {
            ChooserSpec::Greedy => SampleChooser::greedy(),
            ChooserSpec::Vendor(seed) => SampleChooser::vendor(seed),
        }
    }
}

/// What every command needs: model, corpus, which positions.
#[derive(Clone, Debug)]
pub struct Common {
    /// The model directory (`params.json`, `tekken.json`, `*.safetensors`).
    pub model: PathBuf,
    /// Name of the model in result files.
    pub model_id: String,
    /// The corpus directory (`eval/corpus`).
    pub corpus: PathBuf,
    /// The corpus set: `small` or `full`.
    pub set: String,
    /// Cut every text after this many tokens.
    pub max_tokens: Option<usize>,
    /// Encode chats with the prompt format of the model (otherwise a neutral transcript).
    pub chat_template: bool,
    /// Which paths.
    pub paths: Paths,
    /// Score every `stride`-th position on the read path.
    pub stride: usize,
    /// Tokens of every text that serve as its prompt on the write path.
    pub prompt_tokens: usize,
    /// Tokens written after every prompt.
    pub new_tokens: usize,
    /// Token choice on the write path.
    pub chooser: ChooserSpec,
    /// Rows per pass on the read path.
    pub chunk: usize,
}

impl Common {
    /// Defaults for a model and a corpus.
    pub fn new(model: PathBuf, corpus: PathBuf) -> Self {
        let model_id = model
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("model"));
        Common {
            model,
            model_id,
            corpus,
            set: String::from("small"),
            max_tokens: None,
            chat_template: true,
            paths: Paths::Both,
            stride: 1,
            prompt_tokens: 64,
            new_tokens: 96,
            chooser: ChooserSpec::Vendor(20_261_220),
            chunk: 16,
        }
    }

    fn select(&self) -> PositionSelect {
        PositionSelect {
            stride: self.stride.max(1),
            offset: 0,
        }
    }
}

/// Arguments of `moe-eval compare`.
#[derive(Clone, Debug)]
pub struct CompareArgs {
    /// Model, corpus, paths.
    pub common: Common,
    /// Weights of the reference (normally `exact`).
    pub reference: String,
    /// Weights of the candidate.
    pub candidate: String,
    /// A read pack that replaces the reference on the read path.
    pub reference_pack: Option<PathBuf>,
    /// A write pack that replaces the reference on the write path.
    pub write_pack: Option<PathBuf>,
    /// How the candidate drafts on the write path.
    pub draft: DraftSettings,
    /// Where the accuracy manifest goes.
    pub out: PathBuf,
}

/// Arguments of `moe-eval reference-pack`.
#[derive(Clone, Debug)]
pub struct PackArgs {
    /// Model, corpus, paths.
    pub common: Common,
    /// Weights of the reference (normally `exact`).
    pub reference: String,
    /// Encoding of the rows.
    pub encoding: Encoding,
    /// The read pack to write (with the read path).
    pub out_read: Option<PathBuf>,
    /// The write pack to write (with the write path).
    pub out_write: Option<PathBuf>,
}

/// Where progress goes (the program prints it to stderr).
pub type Progress<'a> = &'a mut dyn FnMut(&str);

/// The corpus as tokens, with its record.
pub struct Prepared {
    /// The verified set.
    pub set: CorpusSet,
    /// The tokenizer's identifier.
    pub tokenizer: String,
    /// The texts of the read path.
    pub texts: Vec<TokenizedText>,
    /// The prompts of the write path.
    pub prompts: Vec<TokenizedText>,
    /// The record of the read-path texts.
    pub corpus: CorpusInfo,
    /// The files of the model with their hashes.
    pub model: ModelInfo,
    /// Size of the vocabulary (`params.json`).
    pub vocab: usize,
    /// Draft steps of the model's multi-token-prediction head (`params.json`; 0 without).
    pub mtp_depth: usize,
}

fn read_params(model: &Path) -> Result<(usize, usize)> {
    let bytes = std::fs::read(model.join("params.json"))
        .map_err(|e| Error::io("reading params.json", e))?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| Error::json("params.json", e))?;
    let vocab = value
        .get("vocab_size")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::Config("params.json has no vocab_size".into()))?;
    let mtp_depth = value
        .get("mtp")
        .and_then(|m| m.get("depth"))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    Ok((vocab, mtp_depth))
}

/// Loads, verifies and tokenizes the corpus and hashes the model files.
pub fn prepare(common: &Common, progress: Progress<'_>) -> Result<Prepared> {
    let set = load_corpus(&common.corpus, &common.set)?;
    let tokenizer = TekkenTokenizer::from_file(&common.model.join("tekken.json"), true)?
        .with_chat_template(common.chat_template)?;
    let texts = set.tokenize(&tokenizer, common.max_tokens)?;
    let prompts = prompts_from(&texts, common.prompt_tokens);
    let corpus = CorpusInfo::of(&set, &tokenizer.id(), &texts);
    progress(&format!(
        "corpus {} set {}: {} texts, {} tokens; hashing the model files",
        corpus.name, corpus.set, corpus.texts, corpus.tokens
    ));
    let (vocab, mtp_depth) = read_params(&common.model)?;
    let model = model_info(&common.model, &common.model_id)?;
    Ok(Prepared {
        set,
        tokenizer: tokenizer.id(),
        texts,
        prompts,
        corpus,
        model,
        vocab,
        mtp_depth,
    })
}

// ---------------------------------------------------------------------------------------
// Keeping finished texts
// ---------------------------------------------------------------------------------------

/// The directory that keeps the finished texts of a run.
pub fn partial_dir(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".partial");
    PathBuf::from(name)
}

fn bits(value: f64) -> Value {
    json!(value.to_bits())
}

fn unbits(value: &Value) -> Option<f64> {
    value.as_u64().map(f64::from_bits)
}

/// A position's metrics as exact JSON (floating-point numbers as their bit patterns, so that
/// infinities and the last bit survive).
fn metrics_to_json(m: &PositionMetrics) -> Value {
    json!([
        bits(m.kl),
        m.ref_top1,
        m.cand_top1,
        bits(m.ref_margin),
        bits(m.topk_overlap),
        bits(m.logit_err_max),
        bits(m.logit_err_mean),
        bits(m.logit_err_centered_max),
        m.ref_nll.map(bits),
        m.cand_nll.map(bits),
    ])
}

fn metrics_from_json(value: &Value) -> Option<PositionMetrics> {
    let a = value.as_array()?;
    if a.len() != 10 {
        return None;
    }
    let opt = |v: &Value| -> Option<Option<f64>> {
        if v.is_null() {
            Some(None)
        } else {
            unbits(v).map(Some)
        }
    };
    Some(PositionMetrics {
        kl: unbits(&a[0])?,
        ref_top1: u32::try_from(a[1].as_u64()?).ok()?,
        cand_top1: u32::try_from(a[2].as_u64()?).ok()?,
        ref_margin: unbits(&a[3])?,
        topk_overlap: unbits(&a[4])?,
        logit_err_max: unbits(&a[5])?,
        logit_err_mean: unbits(&a[6])?,
        logit_err_centered_max: unbits(&a[7])?,
        ref_nll: opt(&a[8])?,
        cand_nll: opt(&a[9])?,
    })
}

struct Partial {
    dir: PathBuf,
}

impl Partial {
    /// Opens the directory of a run; refuses one that belongs to other settings.
    fn open(out: &Path, identity: &Value) -> Result<Partial> {
        let dir = partial_dir(out);
        let path = dir.join("run.json");
        if path.exists() {
            let found: Value = serde_json::from_slice(
                &std::fs::read(&path).map_err(|e| Error::io("reading run state", e))?,
            )
            .map_err(|e| Error::json("run state", e))?;
            if &found != identity {
                return Err(Error::Config(format!(
                    "{} belongs to a run with other settings or files; move it away to start over",
                    dir.display()
                )));
            }
        } else {
            std::fs::create_dir_all(&dir).map_err(|e| Error::io("creating run state", e))?;
            write_atomic(&path, &to_pretty(identity)?)?;
        }
        Ok(Partial { dir })
    }

    fn file(&self, path: &str, index: usize) -> PathBuf {
        self.dir.join(format!("{path}-{index:05}.json"))
    }

    fn load(&self, path: &str, index: usize) -> Result<Option<Value>> {
        let file = self.file(path, index);
        if !file.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&file).map_err(|e| Error::io("reading run state", e))?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| Error::json("run state", e))
    }

    fn save(&self, path: &str, index: usize, value: &Value) -> Result<()> {
        write_atomic(&self.file(path, index), &to_pretty(value)?)
    }

    fn remove(self) -> Result<()> {
        std::fs::remove_dir_all(&self.dir).map_err(|e| Error::io("removing run state", e))
    }
}

fn to_pretty(value: &Value) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(value).map_err(|e| Error::json("run state", e))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let temp = path.with_extension("tmp");
    std::fs::write(&temp, bytes).map_err(|e| Error::io("writing run state", e))?;
    std::fs::rename(&temp, path).map_err(|e| Error::io("writing run state", e))
}

fn bad_state(what: &str) -> Error {
    Error::Config(format!(
        "run state: {what} is damaged; move the .partial directory away"
    ))
}

fn read_text_to_json(id: &str, positions: &[PositionMetrics]) -> Value {
    json!({
        "id": id,
        "positions": positions.iter().map(metrics_to_json).collect::<Vec<_>>(),
    })
}

fn read_text_from_json(id: &str, value: &Value) -> Result<Vec<PositionMetrics>> {
    if value.get("id").and_then(Value::as_str) != Some(id) {
        return Err(bad_state(id));
    }
    value
        .get("positions")
        .and_then(Value::as_array)
        .ok_or_else(|| bad_state(id))?
        .iter()
        .map(|p| metrics_from_json(p).ok_or_else(|| bad_state(id)))
        .collect()
}

fn write_text_to_json(outcome: &WriteTextOutcome) -> Result<Value> {
    Ok(json!({
        "id": outcome.result.id,
        "positions": outcome.positions.iter().map(metrics_to_json).collect::<Vec<_>>(),
        "matched": outcome.matched,
        "rounds": outcome.rounds,
        "delivered": outcome.delivered,
        "discarded": outcome.discarded,
        "kl_mean_bits": outcome.result.kl_mean.to_bits(),
        "result": serde_json::to_value(&outcome.result).map_err(|e| Error::json("run state", e))?,
    }))
}

fn write_text_from_json(id: &str, value: &Value) -> Result<WriteTextOutcome> {
    let bad = || bad_state(id);
    let positions = read_text_from_json(id, value)?;
    let matched: Vec<bool> = value
        .get("matched")
        .and_then(Value::as_array)
        .ok_or_else(bad)?
        .iter()
        .map(|m| m.as_bool().ok_or_else(bad))
        .collect::<Result<_>>()?;
    let number = |name: &str| -> Result<usize> {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(bad)
    };
    let mut result: WriteTextResult =
        serde_json::from_value(value.get("result").cloned().ok_or_else(bad)?).map_err(|_| bad())?;
    result.kl_mean = f64::from_bits(
        value
            .get("kl_mean_bits")
            .and_then(Value::as_u64)
            .ok_or_else(bad)?,
    );
    if matched.len() != positions.len() || result.id != id {
        return Err(bad());
    }
    Ok(WriteTextOutcome {
        positions,
        matched,
        rounds: number("rounds")?,
        delivered: number("delivered")?,
        discarded: number("discarded")?,
        result,
    })
}

// ---------------------------------------------------------------------------------------
// compare
// ---------------------------------------------------------------------------------------

fn load(
    common: &Common,
    spec: &WeightSpec,
    what: &str,
    progress: Progress<'_>,
) -> Result<LoadedSide> {
    let started = Instant::now();
    progress(&format!(
        "loading the {what} ({})",
        match spec {
            WeightSpec::Recipe(r) => format!("recipe {}", r.name),
            WeightSpec::Cache(p) => format!("pack cache {}", p.display()),
        }
    ));
    let side = load_side(&common.model, spec)?;
    progress(&format!(
        "{what} loaded in {:.1} s, {:.2} GiB of dense weights",
        started.elapsed().as_secs_f64(),
        side.heap_weight_bytes as f64 / f64::from(1u32 << 30)
    ));
    Ok(side)
}

fn check_pack_matches(
    header: &crate::pack::PackHeader,
    model: &ModelInfo,
    set_sha256: &str,
    tokenizer: &str,
    what: &str,
) -> Result<()> {
    if header.reference.tier != "exact" {
        return Err(Error::Config(format!(
            "the {what} was computed with tier `{}`, not `exact`",
            header.reference.tier
        )));
    }
    let names = |m: &ModelInfo| {
        let mut v: Vec<(String, String)> = m
            .files
            .iter()
            .map(|f| (f.name.clone(), f.sha256.clone()))
            .collect();
        v.sort();
        v
    };
    if names(&header.model) != names(model) {
        return Err(Error::Config(format!(
            "the {what} belongs to other model files"
        )));
    }
    if header.corpus.sha256 != set_sha256 || header.corpus.tokenizer != tokenizer {
        return Err(Error::Config(format!(
            "the {what} belongs to another corpus set or tokenizer"
        )));
    }
    Ok(())
}

fn elapsed(started: Instant) -> String {
    format!("{:.1} s", started.elapsed().as_secs_f64())
}

/// Runs `moe-eval compare` and writes the manifest.
pub fn compare(args: &CompareArgs, progress: Progress<'_>) -> Result<AccuracyManifest> {
    let common = &args.common;
    let run_started = Instant::now();
    let prepared = prepare(common, progress)?;
    let reference_spec = WeightSpec::parse(&args.reference)?;
    let candidate_spec = WeightSpec::parse(&args.candidate)?;
    if !reference_spec.is_exact() {
        progress(
            "note: the reference is not tier `exact`; the leaderboard will not take this result",
        );
    }
    let chooser = common.chooser.chooser();
    let read_config = ReadConfig {
        chunk: common.chunk,
        select: common.select(),
        bootstrap: Some(BootstrapConfig::default()),
        ..ReadConfig::default()
    };
    let write_config = WriteConfig {
        new_tokens: common.new_tokens,
        bootstrap: Some(BootstrapConfig::default()),
        ..WriteConfig::default()
    };
    let read_pack = match (&args.reference_pack, common.paths.read()) {
        (Some(path), true) => {
            let source = PackSource::open(path)?;
            check_pack_matches(
                source.header(),
                &prepared.model,
                &prepared.corpus.sha256,
                &prepared.tokenizer,
                "read pack",
            )?;
            if source.header().select != common.select() || source.header().write.is_some() {
                return Err(Error::Config(
                    "the read pack stores other positions (stride) or is a write pack".into(),
                ));
            }
            Some(source)
        }
        _ => None,
    };
    let replay = match (&args.write_pack, common.paths.write()) {
        (Some(path), true) => {
            let replay = ReplayWriter::open(path)?;
            check_pack_matches(
                replay.header(),
                &prepared.model,
                &prepared.corpus.sha256,
                &prepared.tokenizer,
                "write pack",
            )?;
            let info = replay.info();
            if info.chooser != chooser.id()
                || info.prompt_tokens != common.prompt_tokens
                || info.new_tokens != common.new_tokens
            {
                return Err(Error::Config(format!(
                    "the write pack was written with chooser `{}`, {} prompt and {} new tokens",
                    info.chooser, info.prompt_tokens, info.new_tokens
                )));
            }
            Some(replay)
        }
        _ => None,
    };
    let reference_info = match (&read_pack, &replay) {
        (Some(pack), _) => pack.header().reference.clone(),
        (None, Some(replay)) => replay.header().reference.clone(),
        (None, None) => side_info_of(&reference_spec)?,
    };
    let candidate_info = side_info_of(&candidate_spec)?;
    let identity = json!({
        "tool": "moe-eval compare",
        "model": prepared.model,
        "reference": reference_info,
        "candidate": candidate_info,
        "corpus": prepared.corpus,
        "paths": common.paths,
        "select": common.select(),
        "chunk": common.chunk,
        "prompt_tokens": common.prompt_tokens,
        "new_tokens": common.new_tokens,
        "chooser": chooser.id(),
        "draft": args.draft.describe(0),
        "read_pack": read_pack.as_ref().map(|p| p.header().key_sha256.clone()),
        "write_pack": replay.as_ref().map(|r| r.header().key_sha256.clone()),
    });
    let partial = Partial::open(&args.out, &identity)?;

    let mut reference: Option<LoadedSide> = None;
    let mut candidate: Option<LoadedSide> = None;
    let mut scratch = Scratch::default();
    let mut manifest_reference_pack = None;
    let mut notes = vec![
        format!(
            "chats encoded with {}",
            if common.chat_template {
                "the prompt format v15 of the tokenizer"
            } else {
                "a neutral transcript"
            }
        ),
        format!(
            "read path: every {} position, {} rows per pass; texts cut after {} tokens",
            common.stride,
            common.chunk,
            common
                .max_tokens
                .map_or_else(|| String::from("no limit of"), |n| n.to_string())
        ),
    ];

    // Read path.
    let read_report = if common.paths.read() {
        let texts = &prepared.texts;
        let mut results: Vec<Option<Vec<PositionMetrics>>> = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            results.push(match partial.load("read", index)? {
                Some(value) => Some(read_text_from_json(&text.id, &value)?),
                None => None,
            });
        }
        let missing = results.iter().filter(|r| r.is_none()).count();
        progress(&format!(
            "read path: {} of {} texts done earlier",
            texts.len() - missing,
            texts.len()
        ));
        let mut pack = read_pack;
        if missing > 0 || pack.is_some() {
            if pack.is_none() && reference.is_none() {
                reference = Some(load(common, &reference_spec, "reference", progress)?);
            }
            if missing > 0 && candidate.is_none() {
                candidate = Some(load(common, &candidate_spec, "candidate", progress)?);
            }
        }
        for (index, text) in texts.iter().enumerate() {
            if results[index].is_some() {
                if let Some(pack) = pack.as_mut() {
                    pack.skip_text()?;
                }
                continue;
            }
            let started = Instant::now();
            let cand = candidate
                .as_mut()
                .ok_or_else(|| Error::Protocol("candidate not loaded".into()))?;
            let mut cand_source = BackendSource::new(&mut cand.backend, Side::Candidate);
            let positions = match pack.as_mut() {
                Some(pack) => {
                    compare_text(pack, &mut cand_source, text, &read_config, &mut scratch)?
                }
                None => {
                    let refs = reference
                        .as_mut()
                        .ok_or_else(|| Error::Protocol("reference not loaded".into()))?;
                    let mut ref_source = BackendSource::new(&mut refs.backend, Side::Reference);
                    compare_text(
                        &mut ref_source as &mut dyn RowSource,
                        &mut cand_source,
                        text,
                        &read_config,
                        &mut scratch,
                    )?
                }
            };
            partial.save("read", index, &read_text_to_json(&text.id, &positions))?;
            let kl = positions.iter().map(|m| m.kl).sum::<f64>() / positions.len().max(1) as f64;
            progress(&format!(
                "read {}/{} {}: {} tokens, {} positions, mean KL {:.3e}, {} (total {})",
                index + 1,
                texts.len(),
                text.id,
                text.tokens.len(),
                positions.len(),
                kl,
                elapsed(started),
                elapsed(run_started)
            ));
            results[index] = Some(positions);
        }
        if let Some(pack) = pack {
            let header = pack.header().clone();
            let content = pack.finish()?;
            progress(&format!("read pack verified, content hash {content}"));
            manifest_reference_pack = Some((header, content));
        }
        let all: Vec<Vec<PositionMetrics>> =
            results.into_iter().map(Option::unwrap_or_default).collect();
        Some(ReadReport::from_texts(texts, &all, &read_config)?)
    } else {
        None
    };

    // Write path.
    let write_report = if common.paths.write() {
        let prompts = &prepared.prompts;
        let mut outcomes: Vec<Option<WriteTextOutcome>> = Vec::with_capacity(prompts.len());
        for (index, prompt) in prompts.iter().enumerate() {
            outcomes.push(match partial.load("write", index)? {
                Some(value) => Some(write_text_from_json(&prompt.id, &value)?),
                None => None,
            });
        }
        let missing = outcomes.iter().filter(|r| r.is_none()).count();
        progress(&format!(
            "write path: {} of {} prompts done earlier",
            prompts.len() - missing,
            prompts.len()
        ));
        let mut replay = replay;
        if missing > 0 {
            if replay.is_none() && reference.is_none() {
                reference = Some(load(common, &reference_spec, "reference", progress)?);
            }
            if candidate.is_none() {
                candidate = Some(load(common, &candidate_spec, "candidate", progress)?);
            }
        }
        let mut cand_writer = candidate
            .take()
            .map(|side| DriverWriter::new(side.backend, chooser.clone(), args.draft));
        let mut step_writer = match &replay {
            Some(_) => None,
            None => reference
                .take()
                .map(|side| StepWriter::new(side.backend, chooser.clone())),
        };
        let mtp_depth = if args.draft.mtp && args.draft.policy != moe_draft::Policy::Off {
            prepared.mtp_depth
        } else {
            0
        };
        notes.push(format!(
            "write path, candidate: {}",
            args.draft.describe(mtp_depth)
        ));
        for (index, prompt) in prompts.iter().enumerate() {
            if outcomes[index].is_some() {
                if let Some(replay) = replay.as_mut() {
                    replay.skip()?;
                }
                continue;
            }
            let started = Instant::now();
            let cand = cand_writer
                .as_mut()
                .ok_or_else(|| Error::Protocol("candidate not loaded".into()))?;
            let outcome = match (replay.as_mut(), step_writer.as_mut()) {
                (Some(replay), _) => write_text(replay, cand, prompt, &write_config, &mut scratch)?,
                (None, Some(step)) => write_text(step, cand, prompt, &write_config, &mut scratch)?,
                (None, None) => return Err(Error::Protocol("reference not loaded".into())),
            };
            partial.save("write", index, &write_text_to_json(&outcome)?)?;
            progress(&format!(
                "write {}/{} {}: {} prompt + {} written tokens, {} mismatches, {} rounds, mean KL {:.3e}, {} (total {})",
                index + 1,
                prompts.len(),
                prompt.id,
                prompt.tokens.len(),
                outcome.positions.len(),
                outcome.result.mismatches,
                outcome.rounds,
                outcome.result.kl_mean,
                elapsed(started),
                elapsed(run_started)
            ));
            outcomes[index] = Some(outcome);
        }
        if let Some(writer) = &cand_writer {
            let stats = writer.stats();
            progress(&format!(
                "candidate driver (this session): {} passes, {} rows, {} accepted draft rows, {} discarded rows, {} prompt rows",
                stats.passes,
                stats.rows,
                stats.accepted_draft_rows,
                stats.discarded_rows,
                writer.prefill_rows()
            ));
        }
        if let Some(replay) = replay {
            let content = replay.finish()?;
            progress(&format!("write pack verified, content hash {content}"));
            notes.push(format!(
                "write path, reference: replayed from a write pack, content SHA-256 {content}"
            ));
        } else {
            notes.push(String::from("write path, reference: one token per pass"));
        }
        let outcomes: Vec<WriteTextOutcome> = outcomes
            .into_iter()
            .map(|o| o.ok_or_else(|| Error::Protocol("a prompt has no result".into())))
            .collect::<Result<_>>()?;
        Some(WriteSection {
            prompt_tokens: common.prompt_tokens,
            report: WriteReport::from_texts(&chooser.id(), &outcomes, &write_config)?,
        })
    } else {
        None
    };

    if let Some((header, _)) = &manifest_reference_pack
        && header.vocab != prepared.vocab
    {
        return Err(Error::Config(
            "the read pack has another vocabulary than the model".into(),
        ));
    }
    let mut manifest = AccuracyManifest::new(
        prepared.model.clone(),
        prepared.vocab,
        reference_info,
        candidate_info,
        prepared.corpus.clone(),
    );
    if let Some((header, content)) = &manifest_reference_pack {
        manifest.set_reference_pack(header, content);
    }
    manifest.read = read_report;
    manifest.write = write_report;
    manifest.notes = notes;
    manifest.write(&args.out)?;
    partial.remove()?;
    progress(&format!(
        "wrote {} (total {})",
        args.out.display(),
        elapsed(run_started)
    ));
    Ok(manifest)
}

fn side_info_of(spec: &WeightSpec) -> Result<SideInfo> {
    match spec {
        WeightSpec::Recipe(recipe) => Ok(crate::reference::side_info(recipe, false)),
        // The recipe of a cache is in its header; opening it maps the file, nothing more.
        WeightSpec::Cache(path) => moe_pack::PackCache::open_path(path)
            .map(|cache| crate::reference::side_info(cache.recipe(), true))
            .map_err(|e| Error::Config(format!("pack cache {}: {e}", path.display()))),
    }
}

// ---------------------------------------------------------------------------------------
// reference-pack
// ---------------------------------------------------------------------------------------

/// What `moe-eval reference-pack` wrote.
#[derive(Clone, Debug)]
pub struct PackOutcome {
    /// The read pack, if one was written.
    pub read: Option<(PathBuf, crate::pack::PackInfo)>,
    /// The write pack, if one was written.
    pub write: Option<(PathBuf, crate::pack::PackInfo)>,
}

/// Runs `moe-eval reference-pack`: computes the reference once and stores it, text by text
/// (an interrupted run continues where it stopped).
pub fn reference_pack(args: &PackArgs, progress: Progress<'_>) -> Result<PackOutcome> {
    let common = &args.common;
    let run_started = Instant::now();
    if args.out_read.is_none() && args.out_write.is_none() {
        return Err(Error::Config("give --out-read, --out-write or both".into()));
    }
    // A pack that is complete (its file exists, its part directory is gone) is kept as it is.
    let finished = |path: &Option<PathBuf>| {
        path.as_ref()
            .is_some_and(|p| p.is_file() && !crate::pack::parts_dir(p).exists())
    };
    let out_read = if finished(&args.out_read) {
        progress("the read pack exists already; kept");
        None
    } else {
        args.out_read.clone()
    };
    let out_write = if finished(&args.out_write) {
        progress("the write pack exists already; kept");
        None
    } else {
        args.out_write.clone()
    };
    let prepared = prepare(common, progress)?;
    let spec = WeightSpec::parse(&args.reference)?;
    if !spec.is_exact() {
        progress(
            "note: the reference is not tier `exact`; the leaderboard will not take packs of it",
        );
    }
    let info = side_info_of(&spec)?;
    let chooser = common.chooser.chooser();
    let read_meta = PackMeta {
        model: prepared.model.clone(),
        reference: info.clone(),
        corpus: prepared.corpus.clone(),
    };
    let mut read_builder = match &out_read {
        Some(path) => Some(PackBuilder::open(
            path,
            prepared.vocab,
            args.encoding,
            &read_meta,
            common.select(),
            None,
        )?),
        None => None,
    };
    let write_meta = PackMeta {
        model: prepared.model.clone(),
        reference: info,
        corpus: CorpusInfo::of(&prepared.set, &prepared.tokenizer, &prepared.prompts),
    };
    let mut write_builder = match &out_write {
        Some(path) => Some(PackBuilder::open(
            path,
            prepared.vocab,
            args.encoding,
            &write_meta,
            PositionSelect::default(),
            Some(WritePackInfo {
                chooser: chooser.id(),
                prompt_tokens: common.prompt_tokens,
                new_tokens: common.new_tokens,
            }),
        )?),
        None => None,
    };
    let read_left = read_builder.as_ref().map_or(0, |b| {
        prepared.texts.len() - b.done().len().min(prepared.texts.len())
    });
    let write_left = write_builder.as_ref().map_or(0, |b| {
        prepared.prompts.len() - b.done().len().min(prepared.prompts.len())
    });
    progress(&format!(
        "texts left: {read_left} for the read pack, {write_left} for the write pack"
    ));
    let mut side = if read_left + write_left > 0 {
        Some(load(common, &spec, "reference", progress)?)
    } else {
        None
    };

    let mut outcome = PackOutcome {
        read: None,
        write: None,
    };
    if let (Some(mut builder), Some(path)) = (read_builder.take(), out_read.as_ref()) {
        let select = common.select();
        for index in builder.done().len()..prepared.texts.len() {
            let text = &prepared.texts[index];
            let started = Instant::now();
            let loaded = side
                .as_mut()
                .ok_or_else(|| Error::Protocol("reference not loaded".into()))?;
            let mut source = BackendSource::new(&mut loaded.backend, Side::Reference);
            let mut part = builder.begin_text(&text.id, &text.tokens, None, None)?;
            source.begin_text(text)?;
            let mut rows: Vec<f32> = Vec::new();
            let mut want: Vec<bool> = Vec::new();
            for start in (0..text.tokens.len()).step_by(common.chunk.max(1)) {
                let end = (start + common.chunk.max(1)).min(text.tokens.len());
                want.clear();
                want.extend((start..end).map(|p| select.selects(p)));
                rows.clear();
                source.rows(text, start, &want, &mut rows)?;
                for row in rows.chunks_exact(prepared.vocab) {
                    part.push_row(row)?;
                }
            }
            source.end_text()?;
            part.finish()?;
            progress(&format!(
                "read pack {}/{} {}: {} tokens, {} (total {})",
                index + 1,
                prepared.texts.len(),
                text.id,
                text.tokens.len(),
                elapsed(started),
                elapsed(run_started)
            ));
        }
        let info = builder.finish()?;
        progress(&format!(
            "wrote {}: {} rows, {} bytes, content hash {}",
            path.display(),
            info.rows,
            info.bytes,
            info.content_sha256
        ));
        outcome.read = Some((path.clone(), info));
    }
    if let (Some(mut builder), Some(path)) = (write_builder.take(), out_write.as_ref()) {
        let mut writer = side
            .take()
            .map(|loaded| StepWriter::new(loaded.backend, chooser.clone()));
        for index in builder.done().len()..prepared.prompts.len() {
            let prompt = &prepared.prompts[index];
            let started = Instant::now();
            let writer = writer
                .as_mut()
                .ok_or_else(|| Error::Protocol("reference not loaded".into()))?;
            writer
                .start(&prompt.tokens)
                .map_err(|e| Error::backend(Side::Reference, e))?;
            let mut tokens = prompt.tokens.clone();
            let mut rows: Vec<f32> = Vec::with_capacity(common.new_tokens * prepared.vocab);
            let mut fresh = Vec::new();
            while tokens.len() < prompt.tokens.len() + common.new_tokens {
                fresh.clear();
                writer
                    .round(1, &mut fresh, &mut rows)
                    .map_err(|e| Error::backend(Side::Reference, e))?;
                tokens.extend_from_slice(&fresh);
            }
            let from = prompt.tokens.len() - 1;
            let mut part = builder.begin_text(
                &prompt.id,
                &tokens,
                Some(from),
                Some(from + common.new_tokens),
            )?;
            for row in rows.chunks_exact(prepared.vocab) {
                part.push_row(row)?;
            }
            part.finish()?;
            progress(&format!(
                "write pack {}/{} {}: {} prompt + {} written tokens, {} (total {})",
                index + 1,
                prepared.prompts.len(),
                prompt.id,
                prompt.tokens.len(),
                common.new_tokens,
                elapsed(started),
                elapsed(run_started)
            ));
        }
        let info = builder.finish()?;
        progress(&format!(
            "wrote {}: {} rows, {} bytes, content hash {}",
            path.display(),
            info.rows,
            info.bytes,
            info.content_sha256
        ));
        outcome.write = Some((path.clone(), info));
    }
    Ok(outcome)
}

// ---------------------------------------------------------------------------------------
// check
// ---------------------------------------------------------------------------------------

fn summary_lines(title: &str, s: &crate::stats::Summary, out: &mut Vec<String>) {
    out.push(format!(
        "{title}: {} texts, {} positions",
        s.texts, s.positions
    ));
    out.push(format!(
        "  KL mean {:.6e}  median {:.6e}  p99 {:.6e}  max {:.6e}",
        s.kl_mean, s.kl_median, s.kl_p99, s.kl_max
    ));
    out.push(format!(
        "  top-1 {:.4} %  (decided {}, near-ties {:.2} % of positions)",
        s.top1_agreement * 100.0,
        s.top1_agreement_decided
            .map_or_else(|| String::from("n/a"), |v| format!("{:.4} %", v * 100.0)),
        s.near_tie_share * 100.0
    ));
    if let Some(ratio) = s.ppl_ratio {
        out.push(format!("  perplexity ratio {ratio:.6}"));
    }
    out.push(format!(
        "  logit error max {:.4e}, centred max {:.4e}",
        s.logit_err_max, s.logit_err_centered_max
    ));
}

/// Runs `moe-eval check`: reads and validates a manifest, returns a summary and, if the
/// manifest has both paths against tier `exact`, the leaderboard's `accuracy` object for
/// `reference_id`.
pub fn check(path: &Path, reference_id: &str) -> Result<(Vec<String>, Option<Value>)> {
    let manifest = AccuracyManifest::read(path)?;
    let mut out = vec![
        format!(
            "{}: valid accuracy manifest {}",
            path.display(),
            manifest.version
        ),
        format!(
            "model {} ({} files), vocabulary {}",
            manifest.model.id,
            manifest.model.files.len(),
            manifest.vocab
        ),
        format!(
            "reference: {} {} tier {} recipe {}",
            manifest.reference.engine,
            manifest.reference.backend,
            manifest.reference.tier,
            manifest.reference.recipe
        ),
        format!(
            "candidate: {} {} tier {} recipe {}",
            manifest.candidate.engine,
            manifest.candidate.backend,
            manifest.candidate.tier,
            manifest.candidate.recipe
        ),
        format!(
            "corpus {} set {} ({} texts, {} tokens), digest {}",
            manifest.corpus.name,
            manifest.corpus.set,
            manifest.corpus.texts,
            manifest.corpus.tokens,
            manifest.corpus.sha256
        ),
    ];
    if let Some(read) = &manifest.read {
        summary_lines("read path", &read.summary, &mut out);
    }
    if let Some(write) = &manifest.write {
        summary_lines("write path", &write.report.summary, &mut out);
        out.push(format!(
            "  chooser {}; token mismatches {} ({:.4} %), identical texts {}/{}, {:.2} tokens per round",
            write.report.chooser,
            write.report.token_mismatches,
            write.report.token_mismatch_rate * 100.0,
            write.report.identical_texts,
            write.report.per_text.len(),
            write.report.candidate_tokens_per_round
        ));
    }
    let accuracy = manifest.leaderboard_accuracy(reference_id).ok();
    Ok((out, accuracy))
}
