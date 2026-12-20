//! Shared test support: a synthetic checkpoint that follows `params.json` exactly.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use moe_format::mistral::{ExpertProj, LayerPart, Stack, TensorKey, expected_keys, expected_shape};
use moe_format::numeric::{bf16, e8m0, fp8, mxfp4};
use moe_format::params::{MixerKind, ModelParams};
use moe_format::safetensors::Dtype;
use moe_format::testing::SafetensorsBuilder;

/// `params.json` of the public tiny checkpoint of the architecture.
pub const TINY_PARAMS: &str = include_str!("../data/tiny-params.json");

/// `params.json` of the published Mistral 5 Nano checkpoint.
pub const NANO_PARAMS: &str = include_str!("../data/nano-params.json");

/// The directory named by an environment variable, for tests that need external files.
///
/// If the variable is not set the test should return early; the hint goes straight to standard
/// error so that it is visible even though the test harness captures the output of passing tests.
pub fn env_dir(variable: &str) -> Option<PathBuf> {
    match std::env::var_os(variable) {
        Some(dir) if !dir.is_empty() => Some(PathBuf::from(dir)),
        _ => {
            use std::io::Write as _;
            let test = std::thread::current().name().unwrap_or("test").to_string();
            let _ = writeln!(std::io::stderr(), "skipped {test}: {variable} is not set");
            None
        }
    }
}

/// Small deterministic generator.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One stored tensor of a synthetic checkpoint.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// The tiny `params.json` with a small vocabulary, so that synthetic checkpoints stay small.
pub fn mini_params_json() -> String {
    let mut value: serde_json::Value = serde_json::from_str(TINY_PARAMS).unwrap();
    value["vocab_size"] = serde_json::json!(96);
    serde_json::to_string_pretty(&value).unwrap()
}

/// `true` for the weights that ship with `F32` block scales (an FP8 grid) in the real layout.
pub fn has_fp8_scales(key: &TensorKey, params: &ModelParams) -> bool {
    match *key {
        TensorKey::MtpLinear => true,
        TensorKey::Layer { stack, index, part } => {
            let sparse = match stack {
                Stack::Mtp => true,
                Stack::Main => {
                    params.layer_plan().mixer_kind(index) == Some(MixerKind::SparseAttention)
                }
            };
            match part {
                LayerPart::MixerWq
                | LayerPart::MixerWk
                | LayerPart::MixerWv
                | LayerPart::MixerWo => sparse,
                LayerPart::IndexerWqB
                | LayerPart::DenseFfnW1
                | LayerPart::DenseFfnW2
                | LayerPart::SharedExpertW1
                | LayerPart::SharedExpertW2 => true,
                _ => false,
            }
        }
        _ => false,
    }
}

/// Generates every tensor a checkpoint with these parameters must contain, with the stored
/// formats of the real layout:
///
/// - routed experts as packed MXFP4 with E8M0 scales (values exactly on the MXFP4 grid),
/// - weights with an FP8 grid as `BF16` plus `F32` power-of-two scales (values exactly on the
///   grid),
/// - router biases as `F32`, everything else as `BF16`.
///
/// Also returns the decoded values of every weight for comparison.
pub fn synthetic_entries(params: &ModelParams) -> (Vec<Entry>, Vec<(String, Vec<f32>)>) {
    let mut random = Lcg(42);
    let mut entries = Vec::new();
    let mut values_by_name = Vec::new();
    let block = params.quantization.block_size_in;
    for key in expected_keys(params) {
        let name = key.name();
        let shape = expected_shape(&key, params).expect("expected keys have shapes");
        let count: usize = shape.iter().product();
        if matches!(key, TensorKey::Expert { .. }) {
            let cols = *shape.last().unwrap();
            let blocks = count / mxfp4::BLOCK;
            let scales: Vec<u8> = (0..blocks).map(|_| 112 + random.below(12) as u8).collect();
            let values: Vec<f32> = (0..count)
                .map(|i| mxfp4::element_to_f32(random.below(16) as u8, scales[i / mxfp4::BLOCK]))
                .collect();
            let packed = mxfp4::encode_with_scales(&values, &scales).unwrap();
            let mut stored = shape.clone();
            *stored.last_mut().unwrap() = cols / 2;
            let mut scale_shape = shape.clone();
            *scale_shape.last_mut().unwrap() = cols / mxfp4::BLOCK;
            entries.push(Entry {
                name: name.clone(),
                dtype: Dtype::U8,
                shape: stored,
                bytes: packed,
            });
            entries.push(Entry {
                name: format!("{}.weight_scale", name.strip_suffix(".weight").unwrap()),
                dtype: Dtype::U8,
                shape: scale_shape,
                bytes: scales,
            });
            values_by_name.push((name, values));
        } else if has_fp8_scales(&key, params) {
            let cols = *shape.last().unwrap();
            let blocks = count / block;
            let scales: Vec<f32> = (0..blocks)
                .map(|_| e8m0::to_f32(110 + random.below(10) as u8))
                .collect();
            let values: Vec<f32> = (0..count)
                .map(|i| {
                    // Any E4M3 code except the NaN codes.
                    let mut code = random.below(256) as u8;
                    if fp8::e4m3_is_nan(code) {
                        code = 0x38;
                    }
                    fp8::e4m3_to_f32(code) * scales[i / block]
                })
                .collect();
            let mut scale_shape = shape.clone();
            *scale_shape.last_mut().unwrap() = cols / block;
            entries.push(Entry {
                name: name.clone(),
                dtype: Dtype::Bf16,
                shape: shape.clone(),
                bytes: bf16::encode(&values),
            });
            entries.push(Entry {
                name: format!("{}.qscale_weight", name.strip_suffix(".weight").unwrap()),
                dtype: Dtype::F32,
                shape: scale_shape,
                bytes: scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
            });
            values_by_name.push((name, values));
        } else {
            // Values that are exact in BF16: small integers over 64.
            let values: Vec<f32> = (0..count)
                .map(|_| (random.below(255) as f32 - 127.0) / 64.0)
                .collect();
            let is_f32 = matches!(
                key,
                TensorKey::Layer {
                    part: LayerPart::RouterBias,
                    ..
                }
            );
            entries.push(Entry {
                name: name.clone(),
                dtype: if is_f32 { Dtype::F32 } else { Dtype::Bf16 },
                shape,
                bytes: if is_f32 {
                    values.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    bf16::encode(&values)
                },
            });
            values_by_name.push((name, values));
        }
    }
    (entries, values_by_name)
}

/// Writes `params.json` and the entries, split over `shards` weight files, into `dir`.
pub fn write_checkpoint(dir: &Path, params_json: &str, entries: &[Entry], shards: usize) {
    std::fs::write(dir.join("params.json"), params_json).unwrap();
    let shards = shards.max(1);
    for index in 0..shards {
        let chunk = &entries[index * entries.len() / shards..(index + 1) * entries.len() / shards];
        let mut builder = SafetensorsBuilder::new();
        builder.metadata("format", "pt");
        for entry in chunk {
            builder.tensor(&entry.name, entry.dtype, &entry.shape, entry.bytes.clone());
        }
        let name = if shards <= 1 {
            "consolidated.safetensors".to_string()
        } else {
            format!("consolidated-{:05}-of-{:05}.safetensors", index + 1, shards)
        };
        builder.write(dir.join(name)).unwrap();
    }
}

/// Convenience for tests that look at one expert matrix.
pub fn first_expert_key(params: &ModelParams) -> TensorKey {
    let layer = params.layer_plan().moe_layers().next().unwrap();
    TensorKey::expert(layer, 0, ExpertProj::W1)
}
