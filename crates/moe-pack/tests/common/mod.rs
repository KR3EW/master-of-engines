//! Shared test support: a small synthetic checkpoint in the storage formats of the real model.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use moe_format::MistralCheckpoint;
use moe_format::numeric::bf16;
use moe_format::testing::{SafetensorsBuilder, TempDir};

/// `params.json` of the public tiny checkpoint (pattern `M-M*EMEM-`), shared with `moe-format`.
pub const TINY_PARAMS: &str = include_str!("../../../moe-format/tests/data/tiny-params.json");

/// The directory named by an environment variable, for tests that need external files. If the
/// variable is not set the test should return early; the hint goes straight to standard error.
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

/// Small deterministic generator (xorshift64*).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Approximately normal, as BF16 bits.
    pub fn weight_bits(&mut self, sigma: f32) -> u16 {
        let sum: f64 = (0..12).map(|_| self.unit()).sum();
        bf16::from_f32((sum - 6.0) as f32 * sigma)
    }
}

/// The dense tensors of the synthetic checkpoint: `(name, shape, has FP8 scales)`.
pub const DENSE: &[(&str, &[usize], bool)] = &[
    ("layers.0.attention.wq.weight", &[8, 64], false),
    ("layers.0.attention.wo.weight", &[6, 100], false),
    ("layers.0.attention.w_decay.weight", &[2, 32], false),
    ("layers.1.ffn.ffn.w1.weight", &[16, 64], true),
    ("layers.1.ffn.ffn.w2.weight", &[32, 96], true),
    ("layers.2.attention.wk.weight", &[300, 512], false),
    ("layers.3.attention.wq.weight", &[4, 32], true),
    ("layers.3.attention.indexer.wk.weight", &[4, 32], false),
    ("layers.3.gate.weight", &[16, 32], false),
    ("layers.3.routed_expert_down_proj.weight", &[32, 32], false),
    ("layers.3.shared_experts.w1.weight", &[8, 32], true),
    ("mtp_linear.weight", &[32, 64], true),
    ("output.weight", &[40, 32], false),
];

/// Writes `params.json` and `consolidated.safetensors` of a synthetic checkpoint into `dir`.
///
/// Dense matrices are BF16 with a per-row magnitude; the ones marked in [`DENSE`] get F32 block
/// scales that are powers of two. Even rows use the vendor rule (`ceil`, no value above 448),
/// odd rows the rule of the public tiny checkpoint (`round`, values up to 632 that saturate).
/// One routed expert in MXFP4, a norm gain and the router biases complete the picture.
pub fn write_checkpoint(dir: &Path, seed: u64) {
    write_checkpoint_with(dir, seed, false);
}

/// Like [`write_checkpoint`]; with `nan_in_head` the first value of `output.weight` is NaN.
pub fn write_checkpoint_with(dir: &Path, seed: u64, nan_in_head: bool) {
    let mut rng = Rng::new(seed);
    let mut builder = SafetensorsBuilder::new();
    for &(name, shape, with_scales) in DENSE {
        let (rows, cols) = (shape[0], shape[1]);
        let mut bits = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            let sigma = 2f32.powf((rng.unit() * 6.0 - 7.0) as f32);
            for _ in 0..cols {
                bits.push(rng.weight_bits(sigma));
            }
        }
        if nan_in_head && name == "output.weight" {
            bits[0] = 0x7FC0;
        }
        builder.bf16_bits(name, shape, &bits);
        if with_scales {
            let mut scales = Vec::with_capacity(rows * cols / 32);
            for (index, block) in bits.chunks(32).enumerate() {
                let max = block
                    .iter()
                    .fold(0f32, |m, &b| m.max(bf16::to_f32(b).abs()))
                    .max(1e-20);
                let exponent = (max / 448.0).log2();
                let row = index / (cols / 32);
                let exponent = if row % 2 == 0 {
                    exponent.ceil()
                } else {
                    exponent.round()
                };
                scales.push(2f32.powi(exponent as i32));
            }
            let scale_name = name.replace(".weight", ".qscale_weight");
            builder.f32(scale_name, &[rows, cols / 32], &scales);
        }
    }
    let nibbles: Vec<u8> = (0..4 * 16).map(|_| rng.next_u64() as u8).collect();
    builder.u8("layers.3.experts.0.w1.weight", &[4, 16], &nibbles);
    builder.u8(
        "layers.3.experts.0.w1.weight_scale",
        &[4, 1],
        &[120, 121, 122, 123],
    );
    let gains: Vec<u16> = (0..32).map(|_| rng.weight_bits(0.02)).collect();
    builder.bf16_bits("norm.weight", &[32], &gains);
    let biases: Vec<f32> = (0..16).map(|i| i as f32 * 0.01).collect();
    builder.f32("layers.3.router_biases", &[16], &biases);

    builder
        .write(dir.join("consolidated.safetensors"))
        .expect("write safetensors");
    std::fs::write(dir.join("params.json"), TINY_PARAMS).expect("write params.json");
}

/// A fresh directory with a synthetic checkpoint, opened.
pub fn checkpoint(seed: u64) -> (TempDir, MistralCheckpoint) {
    let dir = TempDir::new("moe-pack-test").expect("temp dir");
    write_checkpoint(dir.path(), seed);
    let checkpoint = MistralCheckpoint::open(dir.path()).expect("open synthetic checkpoint");
    (dir, checkpoint)
}

/// Names of the regular files in a directory, sorted.
pub fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}
