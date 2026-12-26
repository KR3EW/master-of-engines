//! Support of the backend tests: model directories, the derived `tiny-x32`
//! checkpoint, golden files, the comparison report, opening a backend.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use moe_format::numeric::bf16;
use moe_format::{Dtype, SafetensorsFile};

/// The two test checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// The published tiny checkpoint (`MOE_TINY_MODEL_DIR`).
    Tiny,
    /// The rescaled variant (`MOE_TINY_X32_MODEL_DIR`, or derived from the tiny one).
    TinyX32,
    /// The rescaled variant with experts of the shape of the real model, derived from the tiny one.
    RealExperts,
}

impl Checkpoint {
    pub fn name(self) -> &'static str {
        match self {
            Checkpoint::Tiny => "tiny",
            Checkpoint::TinyX32 => "tiny-x32",
            Checkpoint::RealExperts => "real-experts",
        }
    }

    /// The checkpoint directory, or `None` (with a note on stderr) if the environment does not
    /// provide it.
    pub fn dir(self) -> Option<PathBuf> {
        let tiny = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
        match self {
            Checkpoint::Tiny => {
                if tiny.is_none() {
                    eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
                }
                tiny
            }
            Checkpoint::TinyX32 => {
                if let Some(dir) = std::env::var_os("MOE_TINY_X32_MODEL_DIR") {
                    return Some(PathBuf::from(dir));
                }
                let Some(tiny) = tiny else {
                    eprintln!("SKIP: neither MOE_TINY_X32_MODEL_DIR nor MOE_TINY_MODEL_DIR is set");
                    return None;
                };
                static DERIVED: OnceLock<PathBuf> = OnceLock::new();
                Some(DERIVED.get_or_init(|| derive_x32(&tiny)).clone())
            }
            Checkpoint::RealExperts => {
                let Some(tiny) = tiny else {
                    eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
                    return None;
                };
                static DERIVED: OnceLock<PathBuf> = OnceLock::new();
                Some(DERIVED.get_or_init(|| derive_real_experts(&tiny)).clone())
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
/// reuse the files).
fn derive_x32(tiny: &Path) -> PathBuf {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vk-tiny-x32");
    let source = tiny.join("consolidated.safetensors");
    let bytes = std::fs::read(&source).expect("read tiny checkpoint");
    let done = target.join("consolidated.safetensors");
    if std::fs::metadata(&done).is_ok_and(|m| m.len() == bytes.len() as u64)
        && target.join("params.json").exists()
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
    // never see a half-written file.
    let staging = target.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    std::fs::write(staging.join("consolidated.safetensors"), &out).expect("write tiny-x32");
    std::fs::copy(tiny.join("params.json"), staging.join("params.json")).expect("copy params");
    if std::fs::rename(&staging, &target).is_err() {
        // Another process was faster (or an older, incomplete directory is in the way).
        if !done.exists() {
            std::fs::create_dir_all(&target).expect("create target directory");
            std::fs::copy(staging.join("params.json"), target.join("params.json")).expect("copy");
            std::fs::copy(staging.join("consolidated.safetensors"), &done).expect("copy");
        }
    }
    target
}

/// Latent and inner values of the experts of the real model.
const REAL_EXPERT: [usize; 2] = [768, 4096];

/// The shape a tensor has with experts of the real shape. Bytes hold two weights of an expert, and
/// scales belong to 32 of them.
fn real_expert_shape(name: &str, shape: &[usize]) -> Vec<usize> {
    let [latent, hidden] = REAL_EXPERT;
    let routed = name.contains(".experts.");
    let dim = |i: usize| shape[i];
    if routed && name.ends_with("w1.weight") {
        vec![hidden, latent / 2]
    } else if routed && name.ends_with("w1.weight_scale") {
        vec![hidden, latent / 32]
    } else if routed && name.ends_with("w2.weight") {
        vec![latent, hidden / 2]
    } else if routed && name.ends_with("w2.weight_scale") {
        vec![latent, hidden / 32]
    } else if name.contains("shared_experts.w1.") {
        vec![hidden, dim(1)]
    } else if name.ends_with("shared_experts.w2.weight") {
        vec![dim(0), hidden]
    } else if name.ends_with("shared_experts.w2.qscale_weight") {
        vec![dim(0), hidden / 32]
    } else if name.ends_with("routed_expert_down_proj.weight") {
        vec![latent, dim(1)]
    } else if name.ends_with("routed_expert_up_proj.weight") {
        vec![dim(0), latent]
    } else if name.ends_with("routed_expert_norm.weight") {
        vec![latent]
    } else {
        shape.to_vec()
    }
}

/// Derives a checkpoint from the tiny one whose experts have the shape of the real model (once;
/// later runs reuse the files). Values are those of the rescaled variant; a larger tensor draws
/// its values from them.
fn derive_real_experts(tiny: &Path) -> PathBuf {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vk-real-experts-1");
    if target.join("params.json").exists() {
        return target;
    }
    let source = tiny.join("consolidated.safetensors");
    let file = SafetensorsFile::open(&source).expect("open tiny checkpoint");
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    let mut rng = moe_vk::synth::Rng(1);
    for info in file.tensors() {
        let old = stress_transform(&info.name, info.dtype, file.data(info));
        let shape = real_expert_shape(&info.name, &info.shape);
        let begin = data.len();
        if shape == info.shape {
            data.extend_from_slice(&old);
        } else {
            let size = info.dtype.size();
            for _ in 0..shape.iter().product::<usize>() {
                let at = rng.below((old.len() / size) as u64) as usize * size;
                data.extend_from_slice(&old[at..at + size]);
            }
        }
        let entry = serde_json::json!({"dtype": info.dtype.name(), "shape": shape,
            "data_offsets": [begin, data.len()]});
        header.insert(info.name.clone(), entry);
    }
    let mut head = serde_json::to_vec(&header).expect("header");
    head.resize(head.len().next_multiple_of(8), b' ');
    let text = std::fs::read_to_string(tiny.join("params.json")).expect("read params");
    let mut params: serde_json::Value = serde_json::from_str(&text).expect("params.json");
    params["moe"]["expert_latent_dim"] = REAL_EXPERT[0].into();
    params["moe"]["expert_hidden_dim"] = REAL_EXPERT[1].into();
    let staging = target.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    let out = [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat();
    std::fs::write(staging.join("consolidated.safetensors"), out).expect("write checkpoint");
    std::fs::write(staging.join("params.json"), params.to_string()).expect("write params");
    // Another process may have been faster; its files are the same.
    if std::fs::rename(&staging, &target).is_err() {
        assert!(target.join("params.json").exists(), "{}", target.display());
    }
    target
}

/// One golden array.
pub enum Array {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

/// The golden values of one checkpoint.
pub struct Golden {
    dir: PathBuf,
    files: BTreeMap<String, (String, String, usize)>,
    pub index: serde_json::Value,
    used: BTreeSet<String>,
}

impl Golden {
    pub fn open(checkpoint: Checkpoint) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/golden/mistral5-nano")
            .join(checkpoint.name());
        let text = std::fs::read_to_string(dir.join("index.json")).expect("index.json");
        let index: serde_json::Value = serde_json::from_str(&text).expect("index.json");
        let mut files = BTreeMap::new();
        for entry in index["files"].as_array().expect("files") {
            let count: usize = entry["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|v| v.as_u64().expect("dimension") as usize)
                .product();
            files.insert(
                entry["name"].as_str().expect("name").to_string(),
                (
                    entry["file"].as_str().expect("file").to_string(),
                    entry["dtype"].as_str().expect("dtype").to_string(),
                    count,
                ),
            );
        }
        Golden {
            dir,
            files,
            index,
            used: BTreeSet::new(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.files.contains_key(name)
    }

    fn bytes(&mut self, name: &str, dtype: &str) -> Vec<u8> {
        let (file, found, count) = self
            .files
            .get(name)
            .unwrap_or_else(|| panic!("no golden file {name}"));
        assert_eq!(found, dtype, "{name}");
        let bytes = std::fs::read(self.dir.join(file)).expect("golden file");
        assert_eq!(
            bytes.len(),
            count * 4,
            "{name}: size differs from index.json"
        );
        self.used.insert(name.to_string());
        bytes
    }

    pub fn f32(&mut self, name: &str) -> Vec<f32> {
        let bytes = self.bytes(name, "f32");
        let quads = bytes.as_chunks::<4>().0;
        quads.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    pub fn i32(&mut self, name: &str) -> Vec<i32> {
        let bytes = self.bytes(name, "i32");
        let quads = bytes.as_chunks::<4>().0;
        quads.iter().map(|b| i32::from_le_bytes(*b)).collect()
    }

    pub fn tokens(&mut self, sequence: &str) -> Vec<u32> {
        self.i32(&format!("{sequence}.tokens"))
            .into_iter()
            .map(|t| t as u32)
            .collect()
    }

    /// Golden files that no comparison has read.
    pub fn unused(&self) -> Vec<String> {
        self.files
            .keys()
            .filter(|name| !self.used.contains(*name))
            .cloned()
            .collect()
    }
}

/// One comparison.
pub struct Line {
    pub name: String,
    pub stage: &'static str,
    pub ok: bool,
    /// Largest absolute difference (floats) or number of mismatches (integers).
    pub max_abs: f64,
    /// `max_abs / rms(golden)` for floats, 0 for integers.
    pub scaled: f64,
}

/// Collects comparisons and prints the largest deviation per stage.
#[derive(Default)]
pub struct Report {
    pub lines: Vec<Line>,
}

/// Relative bound (to the RMS of the golden values) for every float golden file.
pub const TOLERANCE: f64 = 2e-4;

impl Report {
    /// `max|x − golden| / rms(golden) ≤ tolerance`.
    pub fn floats(&mut self, name: &str, stage: &'static str, mine: &[f32], golden: &[f32]) {
        self.floats_with(name, stage, mine, golden, TOLERANCE, f64::INFINITY);
    }

    pub fn floats_with(
        &mut self,
        name: &str,
        stage: &'static str,
        mine: &[f32],
        golden: &[f32],
        relative: f64,
        absolute: f64,
    ) {
        if mine.len() != golden.len() {
            eprintln!("{name}: {} values, golden has {}", mine.len(), golden.len());
            self.lines.push(Line {
                name: name.to_string(),
                stage,
                ok: false,
                max_abs: f64::NAN,
                scaled: f64::NAN,
            });
            return;
        }
        let mut max_abs = 0f64;
        let mut square = 0f64;
        for (a, b) in mine.iter().zip(golden) {
            let diff = (*a as f64 - *b as f64).abs();
            // A NaN on either side must fail.
            max_abs = if diff.is_nan() {
                f64::NAN
            } else {
                max_abs.max(diff)
            };
            square += *b as f64 * *b as f64;
        }
        let rms = (square / golden.len().max(1) as f64).sqrt();
        let scaled = if rms > 0.0 { max_abs / rms } else { max_abs };
        self.lines.push(Line {
            name: name.to_string(),
            stage,
            ok: scaled <= relative && max_abs <= absolute,
            max_abs,
            scaled,
        });
    }

    /// Integer quantities must be equal.
    pub fn ints(&mut self, name: &str, stage: &'static str, mine: &[i32], golden: &[i32]) {
        let mismatches = if mine.len() == golden.len() {
            mine.iter().zip(golden).filter(|(a, b)| a != b).count()
        } else {
            mine.len().max(golden.len())
        };
        self.lines.push(Line {
            name: name.to_string(),
            stage,
            ok: mismatches == 0,
            max_abs: mismatches as f64,
            scaled: 0.0,
        });
    }

    /// A check with its own measure.
    pub fn custom(&mut self, name: &str, stage: &'static str, ok: bool, value: f64) {
        self.lines.push(Line {
            name: name.to_string(),
            stage,
            ok,
            max_abs: value,
            scaled: 0.0,
        });
    }

    /// Prints a table per stage and panics if a comparison failed.
    pub fn finish(&self, title: &str) {
        let mut stages: Vec<&'static str> = Vec::new();
        for line in &self.lines {
            if !stages.contains(&line.stage) {
                stages.push(line.stage);
            }
        }
        let mut text = format!("\n== {title}: {} comparisons\n", self.lines.len());
        text += &format!(
            "{:<52} {:>5} {:>6} {:>11} {:>11}\n",
            "stage", "files", "failed", "max abs", "max scaled"
        );
        for stage in stages {
            let lines: Vec<&Line> = self.lines.iter().filter(|l| l.stage == stage).collect();
            let fold = |f: fn(&Line) -> f64| lines.iter().map(|l| f(l)).fold(0.0, f64::max);
            text += &format!(
                "{:<52} {:>5} {:>6} {:>11.3e} {:>11.3e}\n",
                stage,
                lines.len(),
                lines.iter().filter(|l| !l.ok).count(),
                fold(|l| l.max_abs),
                fold(|l| l.scaled),
            );
        }
        let failed: Vec<&Line> = self.lines.iter().filter(|l| !l.ok).collect();
        for line in &failed {
            text += &format!(
                "FAILED {} ({}): max abs {:.3e}, scaled {:.3e}\n",
                line.name, line.stage, line.max_abs, line.scaled
            );
        }
        println!("{text}");
        assert!(
            failed.is_empty(),
            "{title}: {} comparisons failed",
            failed.len()
        );
    }
}

/// Whether time limits mean something on this device: not on a device that
/// is a CPU (software Vulkan). Tests check their results everywhere and
/// their timings only where this holds.
pub fn timings_count(gpu: &moe_vk::Gpu) -> bool {
    gpu.caps().device_type != "CPU"
}

/// Largest buffer a backend on a tiny test checkpoint needs of a device;
/// real models need [`moe_vk::device::MIN_BUFFER_BYTES`].
pub const TINY_MIN_BUFFER_BYTES: u64 = 64 << 20;

/// The device configuration of a backend test: `given` with the buffer
/// minimum of the tiny checkpoints and the limits of
/// [`moe_vk::DeviceConfig::for_test`] where those are larger.
pub fn test_device(given: &moe_vk::DeviceConfig) -> moe_vk::DeviceConfig {
    let test = moe_vk::DeviceConfig::for_test(TINY_MIN_BUFFER_BYTES);
    moe_vk::DeviceConfig {
        min_buffer_bytes: given.min_buffer_bytes.min(test.min_buffer_bytes),
        abort_s: given.abort_s.max(test.abort_s),
        fence_timeout_s: given.fence_timeout_s.max(test.fence_timeout_s),
        ..given.clone()
    }
}

/// Opens a backend on the checkpoint, or `None` (with a SKIP line) if there
/// is no device, no shader compiler or no checkpoint.
pub fn backend(
    checkpoint: Checkpoint,
    test: &str,
    opts: moe_vk::backend::VkOptions,
) -> Option<moe_vk::backend::VkBackend> {
    backend_with(checkpoint, test, opts, false)
}

/// [`backend`], with the trunk's small kernels built from their keys when
/// `plain_trunk` is set (`moe_vk::Kernels::plain_trunk`).
#[allow(dead_code)]
pub fn backend_with(
    checkpoint: Checkpoint,
    test: &str,
    opts: moe_vk::backend::VkOptions,
    plain_trunk: bool,
) -> Option<moe_vk::backend::VkBackend> {
    let dir = checkpoint.dir()?;
    // `MOE_VK_KERNEL_TUNING` runs a test with other kernel variants
    // (`standard`, `radeon-8060s`, a tuning file); tests that choose their
    // own keep theirs.
    let mut opts = opts;
    if opts.kernels.is_none()
        && let Some(arg) = std::env::var_os("MOE_VK_KERNEL_TUNING").filter(|v| !v.is_empty())
    {
        let arg = arg.to_string_lossy().into_owned();
        opts.kernels = moe_vk::kernel_choice::KernelTuning::from_arg(&arg)
            .unwrap_or_else(|e| panic!("MOE_VK_KERNEL_TUNING: {e}"));
    }
    let gpu = match moe_vk::Gpu::new(test_device(&opts.device)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return None;
        }
    };
    let given = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty());
    let cache = given
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    let mut kernels = moe_vk::Kernels::new(Some(cache));
    kernels.plain_trunk = plain_trunk;
    if !kernels.compiler.glslc_available() && given.is_none() {
        eprintln!("SKIP {test}: no `glslc` (install shaderc) and no MOE_VK_CACHE_DIR");
        return None;
    }
    let mut gpu = gpu;
    let mut load = opts.load.clone();
    load.expert_layout = opts
        .kernels
        .clone()
        .unwrap_or_else(|| moe_vk::kernel_choice::KernelTuning::for_device(&gpu.caps().device_name))
        .expert_layout()
        .unwrap_or_else(|e| panic!("kernel tuning: {e}"));
    let model = moe_vk::model::DeviceModel::load(&mut gpu, &mut kernels, &dir, &load)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    Some(
        moe_vk::backend::VkBackend::with_model(gpu, kernels, model, opts)
            .unwrap_or_else(|e| panic!("backend: {e}")),
    )
}
