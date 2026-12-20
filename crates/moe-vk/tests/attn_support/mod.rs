//! Support for the tests against the tiny checkpoints: model directories,
//! the derived rescaled variant, golden files, and the weights packed for
//! the device kernels.

#![allow(dead_code)]

use moe_core::weights::{AttnWeights as CoreAttn, MixerWeights};
use moe_core::{ModelDesc, ModelWeights};
use moe_format::numeric::bf16;
use moe_format::{Dtype, MistralCheckpoint, SafetensorsFile};
use moe_vk::attn::{AttnShape, AttnViews, AttnWeights, matrix_from_view};
use moe_vk::expert_ref::ExpertWeights;
use moe_vk::kernelgen::ExpertShape;
use moe_vk::mtp::{MtpShape, MtpWeights};
use moe_vk::pack::PackedMatrix;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The two test checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// The published tiny checkpoint (`MOE_TINY_MODEL_DIR`).
    Tiny,
    /// Its rescaled variant (`MOE_TINY_X32_MODEL_DIR`, or derived).
    TinyX32,
}

impl Checkpoint {
    pub fn name(self) -> &'static str {
        match self {
            Checkpoint::Tiny => "tiny",
            Checkpoint::TinyX32 => "tiny-x32",
        }
    }

    /// The checkpoint directory, or `None` with a note if the environment
    /// does not provide it.
    pub fn dir(self, test: &str) -> Option<PathBuf> {
        let tiny = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
        let Some(tiny) = tiny else {
            eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
            return None;
        };
        match self {
            Checkpoint::Tiny => Some(tiny),
            Checkpoint::TinyX32 => {
                if let Some(dir) = std::env::var_os("MOE_TINY_X32_MODEL_DIR") {
                    return Some(PathBuf::from(dir));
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

/// The rescaling rule of the second golden set: norm gains `1 + w`, router
/// biases `8 w`, MXFP4 exponents plus 5, other floats `32 w`; the GDP decay
/// parameters stay.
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
            raw.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|b| (f32::from_le_bytes(*b) * factor).to_le_bytes())
                .collect()
        }
        Dtype::Bf16 => {
            if name.ends_with("decay.A_log") || name.ends_with("decay.dt_bias") {
                return raw.to_vec();
            }
            let gain = NORM_GAIN_SUFFIXES.iter().any(|s| name.ends_with(s));
            raw.as_chunks::<2>()
                .0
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

fn derive_x32(tiny: &Path) -> PathBuf {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tiny-x32");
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
    // Written beside the target and renamed, so that test binaries running
    // at the same time never see a half-written file.
    let staging = target.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    std::fs::write(staging.join("consolidated.safetensors"), &out).expect("write variant");
    std::fs::copy(tiny.join("params.json"), staging.join("params.json")).expect("copy params");
    if std::fs::rename(&staging, &target).is_err() && !done.exists() {
        std::fs::create_dir_all(&target).expect("create target directory");
        std::fs::copy(staging.join("params.json"), target.join("params.json")).expect("copy");
        std::fs::copy(staging.join("consolidated.safetensors"), &done).expect("copy");
    }
    target
}

/// The golden values of one checkpoint.
pub struct Golden {
    dir: PathBuf,
    files: BTreeMap<String, (String, String, usize)>,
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
        Golden { dir, files }
    }

    fn bytes(&self, name: &str, dtype: &str) -> Vec<u8> {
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
        bytes
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        self.bytes(name, "f32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    pub fn i32(&self, name: &str) -> Vec<i32> {
        self.bytes(name, "i32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    pub fn tokens(&self, sequence: &str) -> Vec<u32> {
        self.i32(&format!("{sequence}.tokens"))
            .into_iter()
            .map(|t| t as u32)
            .collect()
    }
}

/// Largest `|mine - golden| / rms(golden)`.
pub fn deviation(mine: &[f32], golden: &[f32]) -> f64 {
    assert_eq!(mine.len(), golden.len());
    let rms = (golden.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / golden.len() as f64)
        .sqrt()
        .max(1e-30);
    mine.iter()
        .zip(golden)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
        / rms
}

/// Tolerance of the comparisons with golden values.
pub const TOLERANCE: f64 = 2e-4;

/// The parts of a tiny checkpoint the attention, head and MTP kernels need.
pub struct Model {
    pub desc: ModelDesc,
    /// Pattern position of the (only) attention sublayer of the trunk.
    pub attn_position: usize,
    pub attn_shape: AttnShape,
    pub attn: AttnWeights,
    pub embedding: PackedMatrix,
    pub head: PackedMatrix,
    pub mtp_shape: MtpShape,
    pub mtp_attn_shape: AttnShape,
    pub mtp: MtpWeights,
}

fn attn_views<'a>(w: &CoreAttn<'a>) -> AttnViews<'a> {
    AttnViews {
        wq: w.wq.clone(),
        wk: w.wk.clone(),
        wv: w.wv.clone(),
        wo: w.wo.clone(),
        indexer_wq: w.indexer_wq.clone(),
        indexer_wk: w.indexer_wk.clone(),
        weights_proj: w.weights_proj.clone(),
        norms: [
            w.q_norm_weight.clone(),
            w.q_norm_bias.clone(),
            w.k_norm_weight.clone(),
            w.k_norm_bias.clone(),
        ],
    }
}

fn shape_of(desc: &ModelDesc, a: &moe_core::desc::AttnDesc) -> AttnShape {
    AttnShape {
        dim: desc.dim as u32,
        heads: a.heads as u32,
        head_dim: a.head_dim as u32,
        idx_heads: a.indexer_heads as u32,
        idx_dim: a.indexer_dim as u32,
        topk: a.topk as u32,
        idx_eps: a.indexer_eps,
    }
}

impl Model {
    pub fn load(dir: &Path) -> Model {
        let checkpoint = MistralCheckpoint::open(dir).expect("open checkpoint");
        let desc = ModelDesc::from_params(checkpoint.params()).expect("model description");
        let weights = ModelWeights::bind(&checkpoint, &desc).expect("bind weights");
        let (attn_position, attn) = weights
            .blocks
            .iter()
            .find_map(|b| match &b.mixer {
                MixerWeights::Attention(w) => Some((
                    b.mixer_position,
                    AttnWeights::from_views(&attn_views(w), false).expect("attention weights"),
                )),
                MixerWeights::Gdp(_) => None,
            })
            .expect("an attention sublayer");
        let m = weights.mtp.as_ref().expect("MTP block");
        let md = desc.mtp.expect("MTP description");
        let moe = &m.moe;
        let shape = ExpertShape {
            latent: desc.moe.latent as u32,
            hidden: desc.moe.hidden as u32,
            top_k: desc.moe.top_k as u32,
        };
        let experts = moe
            .expert_w1
            .iter()
            .zip(&moe.expert_w2)
            .map(|(w1, w2)| {
                ExpertWeights::from_shipped(
                    shape,
                    w1.raw(),
                    w1.scales().expect("w1 scales").raw(),
                    w2.raw(),
                    w2.scales().expect("w2 scales").raw(),
                )
                .expect("expert")
            })
            .collect();
        let mut gains = Vec::new();
        for v in [
            &m.norm_e,
            &m.norm_h,
            &m.attention_norm,
            &moe.shortcut_norm,
            &m.ffn_norm,
            &moe.norm,
            &m.norm,
        ] {
            gains.extend(v.decode_f32().expect("gain"));
        }
        let pack = |v| matrix_from_view(v, false).expect("matrix");
        let mtp = MtpWeights {
            linear: pack(&m.linear),
            gate: pack(&moe.gate),
            down: pack(&moe.down),
            up: pack(&moe.up),
            shared_w1: pack(&moe.shared_w1),
            shared_w2: pack(&moe.shared_w2),
            gains,
            router_bias: moe.router_bias.decode_f32().expect("router bias"),
            attn: AttnWeights::from_views(&attn_views(&m.attn), false).expect("MTP attention"),
            experts,
        };
        Model {
            attn_position,
            attn_shape: shape_of(&desc, &desc.attn),
            attn,
            embedding: pack(&weights.embedding),
            head: pack(&weights.output),
            mtp_shape: MtpShape {
                dim: desc.dim as u32,
                experts: desc.moe.experts as u32,
                top_k: desc.moe.top_k as u32,
                latent: desc.moe.latent as u32,
                expert_hidden: desc.moe.hidden as u32,
                shared_hidden: desc.moe.shared_hidden as u32,
                routed_scale: desc.moe.routed_scale,
                eps: desc.norm_eps,
                clamp: desc.act_clamp,
            },
            mtp_attn_shape: shape_of(&desc, &md.attn),
            mtp,
            desc,
        }
    }
}
