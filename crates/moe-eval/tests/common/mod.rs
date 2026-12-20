//! Model directories for the tests with the reference backend.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use moe_format::numeric::bf16;
use moe_format::{Dtype, SafetensorsFile};

/// SHA-256 of the derived `tiny-x32` checkpoint (the same derivation as in the tests of the
/// reference backend; the golden files of `tests/golden` name this hash).
pub const TINY_X32_SHA256: &str =
    "45418834fe3608d5a3240c643edbaf9b1ab1c75de273e5b1a43a9ff64af81f5a";

/// The two test checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// The published tiny checkpoint (`MOE_TINY_MODEL_DIR`).
    Tiny,
    /// The rescaled variant (`MOE_TINY_X32_MODEL_DIR`, or derived from the tiny one).
    TinyX32,
}

impl Checkpoint {
    pub fn name(self) -> &'static str {
        match self {
            Checkpoint::Tiny => "tiny",
            Checkpoint::TinyX32 => "tiny-x32",
        }
    }

    /// The checkpoint directory with `tekken.json`, or `None` (with a note on stderr) if the
    /// environment does not provide it.
    pub fn dir(self) -> Option<PathBuf> {
        let tiny = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
        match self {
            Checkpoint::Tiny => {
                if tiny.is_none() {
                    eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
                }
                tiny
            }
            Checkpoint::TinyX32 => {
                let Some(tiny) = tiny else {
                    eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
                    return None;
                };
                if let Some(dir) = std::env::var_os("MOE_TINY_X32_MODEL_DIR") {
                    let dir = PathBuf::from(dir);
                    if dir.join("tekken.json").exists() {
                        return Some(dir);
                    }
                }
                static DERIVED: OnceLock<PathBuf> = OnceLock::new();
                Some(DERIVED.get_or_init(|| derive_x32(&tiny)).clone())
            }
        }
    }
}

const NORM_GAIN_SUFFIXES: [&str; 4] = [
    "norm.weight",
    "norm_e.weight",
    "norm_h.weight",
    "ln_pre.weight",
];

/// The rule of the rescaled variant for one tensor.
fn stress_transform(name: &str, dtype: Dtype, raw: &[u8]) -> Vec<u8> {
    match dtype {
        Dtype::U8 if name.ends_with(".weight_scale") => raw
            .iter()
            .map(|e| e.checked_add(5).expect("MXFP4 exponent overflow"))
            .collect(),
        Dtype::U8 => raw.to_vec(),
        Dtype::F32 => {
            let factor = if name.ends_with("router_biases") {
                8.0
            } else {
                32.0
            };
            let quads = raw.as_chunks::<4>().0;
            quads
                .iter()
                .flat_map(|b| (f32::from_le_bytes(*b) * factor).to_le_bytes())
                .collect()
        }
        Dtype::Bf16 => {
            if name.ends_with("decay.A_log") || name.ends_with("decay.dt_bias") {
                return raw.to_vec();
            }
            let gain = NORM_GAIN_SUFFIXES.iter().any(|s| name.ends_with(s));
            let pairs = raw.as_chunks::<2>().0;
            pairs
                .iter()
                .flat_map(|b| {
                    let value = bf16::to_f32(u16::from_le_bytes(*b));
                    let new = if gain { 1.0 + value } else { value * 32.0 };
                    bf16::from_f32(new).to_le_bytes()
                })
                .collect()
        }
        other => panic!("unexpected dtype {other:?} for {name}"),
    }
}

/// Derives `tiny-x32` from the tiny checkpoint into the test temp directory (once; later runs
/// reuse the files), with the tokenizer file of the tiny model beside it.
fn derive_x32(tiny: &Path) -> PathBuf {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tiny-x32-eval");
    let source = tiny.join("consolidated.safetensors");
    let bytes = std::fs::read(&source).expect("read tiny checkpoint");
    let done = target.join("consolidated.safetensors");
    if std::fs::metadata(&done).is_ok_and(|m| m.len() == bytes.len() as u64)
        && target.join("params.json").exists()
        && target.join("tekken.json").exists()
    {
        return target;
    }
    let file = SafetensorsFile::open(&source).expect("open tiny checkpoint");
    let base = (file.file_len() - file.data_len()) as usize;
    let mut out = bytes.clone();
    for info in file.tensors() {
        let range = base + info.begin as usize..base + info.end as usize;
        let new = stress_transform(&info.name, info.dtype, &bytes[range.clone()]);
        assert_eq!(new.len(), range.len());
        out[range].copy_from_slice(&new);
    }
    // Write beside the target and rename, so that test binaries running at the same time
    // never see a half-written directory.
    let staging = target.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    std::fs::write(staging.join("consolidated.safetensors"), &out).expect("write tiny-x32");
    for name in ["params.json", "tekken.json"] {
        std::fs::copy(tiny.join(name), staging.join(name)).expect("copy model file");
    }
    if std::fs::rename(&staging, &target).is_err() && !target.join("tekken.json").exists() {
        std::fs::create_dir_all(&target).expect("create target directory");
        for name in ["params.json", "tekken.json", "consolidated.safetensors"] {
            std::fs::copy(staging.join(name), target.join(name)).expect("copy");
        }
    }
    target
}

/// The corpus of the repository.
pub fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus")
}

/// A fresh scratch directory for one test.
pub fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("moe-eval-reference")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}
