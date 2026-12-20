//! Writes a synthetic checkpoint in the real form of a model from the
//! headers of its checkpoint: every tensor keeps the name, the storage
//! format and the shape of the original, but only a few blocks are kept and
//! the values are deterministic random numbers of a plausible size.
//!
//! The headers can come from the real files or from sparse placeholders that
//! carry the real headers and no data (only the headers are read).
//!
//! ```text
//! cargo run --release -p moe-vk --example nano_synth -- <headers-dir> <out-dir> \
//!     [--pattern M-M*EME] [--files 3] [--seed 1] [--tokenizer tekken.json] [--no-mtp]
//! ```
//!
//! * `--pattern`: the block pattern of the synthetic model. Every block takes
//!   its tensors from the first block of the original with the same mixer and
//!   feed-forward kinds (renumbered to its new position).
//! * `--files`: number of weight files; tensors keep the order of the
//!   original and are cut by size, so a block can span two files.
//! * `--tokenizer`: a tokenizer file copied as `tekken.json`.
//!
//! The vision tensors are left out (the language model does not read them).
//! The result is a complete model directory (`params.json`, weight files,
//! `SHA256`-free manifest `synth.json` with the seed and the pattern).

use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use moe_format::catalog::Catalog;
use moe_format::params::{FfnKind, LayerPlan};
use moe_format::safetensors::Dtype;
use serde_json::{Value, json};

struct Args {
    headers: PathBuf,
    out: PathBuf,
    pattern: String,
    files: usize,
    seed: u64,
    tokenizer: Option<PathBuf>,
    mtp: bool,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let usage = "usage: nano_synth <headers-dir> <out-dir> [--pattern P] [--files N] [--seed S] [--tokenizer FILE] [--no-mtp]";
    let headers = PathBuf::from(it.next().ok_or(usage)?);
    let out = PathBuf::from(it.next().ok_or(usage)?);
    let mut a = Args {
        headers,
        out,
        pattern: "M-M*EME".into(),
        files: 3,
        seed: 1,
        tokenizer: None,
        mtp: true,
    };
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--pattern" => a.pattern = val("--pattern")?,
            "--files" => {
                a.files = val("--files")?
                    .parse()
                    .map_err(|e| format!("--files: {e}"))?
            }
            "--seed" => a.seed = val("--seed")?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--tokenizer" => a.tokenizer = Some(PathBuf::from(val("--tokenizer")?)),
            "--no-mtp" => a.mtp = false,
            other => return Err(format!("unknown option {other}\n{usage}")),
        }
    }
    if a.files == 0 {
        return Err("--files must be at least 1".into());
    }
    Ok(a)
}

/// xorshift64* stream keyed by a name.
struct Rng(u64);

impl Rng {
    fn new(seed: u64, name: &str) -> Rng {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for b in name.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Rng(h | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    /// Roughly normal with unit variance (sum of three uniforms).
    fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit()) * 1.0
    }
}

fn bf16(v: f32) -> [u8; 2] {
    // Round to nearest even; the values here are finite.
    let b = v.to_bits();
    let r = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
    ((r >> 16) as u16).to_le_bytes()
}

fn bf16_value(bytes: [u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16)
}

/// How the values of a tensor are made.
enum Kind {
    /// Gain of a norm: `1 + 0.05 n`.
    Gain,
    /// Small values: `scale * n`.
    Normal(f32),
    /// Uniform in `[lo, hi)`.
    Uniform(f32, f32),
    /// Block scales of FP8 weights: derived from the weight they belong to.
    Fp8Scale,
    /// Packed E2M1 nibbles.
    Nibbles,
    /// E8M0 exponent bytes around `center`.
    Exponent(u8),
}

fn kind_of(name: &str, shape: &[usize]) -> Kind {
    let last = name.rsplit('.').next().unwrap_or("");
    if name.ends_with("qscale_weight") {
        return Kind::Fp8Scale;
    }
    if name.contains(".experts.") {
        if name.ends_with("weight_scale") {
            // w1 has 768 inputs, w2 4096: keep the products near unit size.
            return Kind::Exponent(if name.contains(".w1.") { 121 } else { 120 });
        }
        return Kind::Nibbles;
    }
    if name.ends_with("read_logit") || name.ends_with("write_logit") {
        return Kind::Uniform(-1.0, 1.0);
    }
    if name.ends_with("retention_logit") {
        return Kind::Uniform(3.0, 6.0);
    }
    if name.ends_with("A_log") {
        return Kind::Uniform(0.0, 2.5);
    }
    if name.ends_with("dt_bias") {
        return Kind::Uniform(-3.0, -1.0);
    }
    if name.ends_with("router_biases") {
        return Kind::Normal(0.01);
    }
    if last == "bias" {
        return Kind::Normal(0.02);
    }
    if name.contains("conv1d") {
        return Kind::Normal(0.3);
    }
    if shape.len() == 1 {
        return Kind::Gain;
    }
    if name.starts_with("tok_embeddings") {
        return Kind::Normal(0.05);
    }
    // A matrix: keep the products near unit size.
    let cols = *shape.last().unwrap_or(&1) as f32;
    Kind::Normal(0.6 / cols.sqrt())
}

struct Entry {
    old: String,
    new: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: u64,
    order: (usize, u64),
}

/// Values of a bf16 or f32 tensor (as f32), for tensors that need them twice.
fn float_values(seed: u64, name: &str, kind: &Kind, n: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed, name);
    (0..n)
        .map(|_| match kind {
            Kind::Gain => 1.0 + 0.05 * rng.normal(),
            Kind::Normal(s) => s * rng.normal(),
            Kind::Uniform(lo, hi) => lo + (hi - lo) * 0.5 * (rng.unit() + 1.0),
            _ => 0.0,
        })
        .collect()
}

fn write_tensor(
    w: &mut impl Write,
    e: &Entry,
    seed: u64,
    scale_of: &HashMap<String, Vec<f32>>,
) -> Result<(), String> {
    let n: usize = e.shape.iter().product();
    let kind = kind_of(&e.new, &e.shape);
    let io = |err: std::io::Error| format!("write `{}`: {err}", e.new);
    match (e.dtype, kind) {
        (Dtype::U8, Kind::Nibbles) => {
            let mut rng = Rng::new(seed, &e.new);
            let mut buf = vec![0u8; 1 << 20];
            let mut left = n;
            while left > 0 {
                let k = left.min(buf.len());
                for c in buf[..k].chunks_mut(8) {
                    let r = rng.next().to_le_bytes();
                    c.copy_from_slice(&r[..c.len()]);
                }
                w.write_all(&buf[..k]).map_err(io)?;
                left -= k;
            }
        }
        (Dtype::U8, Kind::Exponent(center)) => {
            let mut rng = Rng::new(seed, &e.new);
            let v: Vec<u8> = (0..n)
                .map(|_| center.wrapping_add((rng.next() % 3) as u8).wrapping_sub(1))
                .collect();
            w.write_all(&v).map_err(io)?;
        }
        (Dtype::F32, Kind::Fp8Scale) => {
            let s = scale_of
                .get(&e.new)
                .ok_or_else(|| format!("no weight for `{}`", e.new))?;
            if s.len() != n {
                return Err(format!("`{}`: {} scales for {n}", e.new, s.len()));
            }
            for v in s {
                w.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        }
        (Dtype::F32, kind) => {
            for v in float_values(seed, &e.new, &kind, n) {
                w.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        }
        (Dtype::Bf16, kind) => {
            let mut rng = Rng::new(seed, &e.new);
            let mut buf = Vec::with_capacity(1 << 21);
            let mut left = n;
            while left > 0 {
                let k = left.min(1 << 20);
                buf.clear();
                for _ in 0..k {
                    let v = match kind {
                        Kind::Gain => 1.0 + 0.05 * rng.normal(),
                        Kind::Normal(s) => s * rng.normal(),
                        Kind::Uniform(lo, hi) => lo + (hi - lo) * 0.5 * (rng.unit() + 1.0),
                        _ => 0.0,
                    };
                    buf.extend_from_slice(&bf16(v));
                }
                w.write_all(&buf).map_err(io)?;
                left -= k;
            }
        }
        (dt, _) => return Err(format!("`{}`: no generator for {dt:?}", e.new)),
    }
    Ok(())
}

/// The FP8 block scales of a bf16 weight: the power of two that maps the
/// largest magnitude of each block of 32 into the E4M3 range.
fn fp8_scales(seed: u64, weight: &Entry) -> Vec<f32> {
    let n: usize = weight.shape.iter().product();
    let kind = kind_of(&weight.new, &weight.shape);
    let mut rng = Rng::new(seed, &weight.new);
    let mut out = Vec::with_capacity(n / 32);
    let mut peak = 0f32;
    for i in 0..n {
        let v = match kind {
            Kind::Normal(s) => s * rng.normal(),
            Kind::Gain => 1.0 + 0.05 * rng.normal(),
            Kind::Uniform(lo, hi) => lo + (hi - lo) * 0.5 * (rng.unit() + 1.0),
            _ => 0.0,
        };
        peak = peak.max(bf16_value(bf16(v)).abs());
        if i % 32 == 31 {
            let s = if peak > 0.0 {
                (peak / 448.0).log2().ceil().exp2()
            } else {
                1.0
            };
            out.push(s);
            peak = 0.0;
        }
    }
    out
}

fn run(a: &Args) -> Result<Value, String> {
    let catalog = Catalog::open_dir(&a.headers).map_err(|e| format!("headers: {e}"))?;
    let params_text = std::fs::read_to_string(a.headers.join("params.json"))
        .map_err(|e| format!("params.json: {e}"))?;
    let mut params: Value =
        serde_json::from_str(&params_text).map_err(|e| format!("params.json: {e}"))?;
    let old_pattern = params["hybrid_layer_pattern"]
        .as_str()
        .ok_or("params.json: no hybrid_layer_pattern")?
        .to_string();
    let old_plan = LayerPlan::parse(&old_pattern)?;
    let new_plan = LayerPlan::parse(&a.pattern)?;
    // (old index, new index) of the tensor name prefixes; several new blocks
    // may copy the same old one.
    let mut sources: Vec<(usize, usize)> = Vec::new();
    for b in new_plan.blocks() {
        let found = old_plan
            .blocks()
            .iter()
            .find(|o| {
                o.mixer == b.mixer
                    && std::mem::discriminant(&o.ffn) == std::mem::discriminant(&b.ffn)
            })
            .ok_or_else(|| {
                format!(
                    "the original has no block like the one at {}",
                    b.mixer_index
                )
            })?;
        sources.push((found.mixer_index, b.mixer_index));
        if let (FfnKind::Dense { index: o }, FfnKind::Dense { index: n }) = (found.ffn, b.ffn) {
            sources.push((o, n));
        }
    }
    let skip = |name: &str| {
        name.starts_with("vision_encoder.")
            || name.starts_with("vision_language_adapter.")
            || name.starts_with("patch_merger.")
            || name.starts_with("pre_mm_projector_norm.")
            || (!a.mtp && (name.starts_with("mtp_") || name.starts_with("mtp.")))
    };
    let mut entries: Vec<Entry> = Vec::new();
    for (fi, file) in catalog.files().iter().enumerate() {
        for info in file.tensors() {
            let name = &info.name;
            if skip(name) {
                continue;
            }
            let mut push = |new: String| {
                entries.push(Entry {
                    old: name.clone(),
                    new,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    bytes: info.byte_len(),
                    order: (fi, info.begin),
                });
            };
            if let Some(rest) = name.strip_prefix("layers.") {
                let (idx, tail) = rest.split_once('.').ok_or("bad layer name")?;
                let idx: usize = idx.parse().map_err(|_| format!("bad layer name {name}"))?;
                for (o, n) in &sources {
                    if *o == idx {
                        push(format!("layers.{n}.{tail}"));
                    }
                }
            } else {
                push(name.clone());
            }
        }
    }
    entries.sort_by_key(|e| e.order);
    // FP8 scales are derived from their weights.
    let mut scale_of: HashMap<String, Vec<f32>> = HashMap::new();
    for e in &entries {
        if let Some(base) = e.new.strip_suffix(".qscale_weight") {
            let w = entries
                .iter()
                .find(|x| x.new == format!("{base}.weight"))
                .ok_or_else(|| format!("no weight for {}", e.new))?;
            scale_of.insert(e.new.clone(), fp8_scales(a.seed, w));
        }
    }
    // Cut into files by size.
    let total: u64 = entries.iter().map(|e| e.bytes).sum();
    let per = total.div_ceil(a.files as u64);
    let mut shards: Vec<Vec<&Entry>> = vec![Vec::new(); a.files];
    let mut acc = 0u64;
    for e in &entries {
        let i = ((acc / per.max(1)) as usize).min(a.files - 1);
        shards[i].push(e);
        acc += e.bytes;
    }
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    let n_files = shards.iter().filter(|s| !s.is_empty()).count();
    let mut written = Vec::new();
    for (i, shard) in shards.iter().filter(|s| !s.is_empty()).enumerate() {
        let file = a.out.join(format!(
            "consolidated-{:05}-of-{:05}.safetensors",
            i + 1,
            n_files
        ));
        write_shard(&file, shard, a.seed, &scale_of)?;
        written.push(json!({
            "file": file.file_name().map(|f| f.to_string_lossy().to_string()),
            "tensors": shard.len(),
            "bytes": shard.iter().map(|e| e.bytes).sum::<u64>(),
        }));
    }
    // params.json: the new pattern, the matching layer count and sharing list.
    params["hybrid_layer_pattern"] = json!(a.pattern);
    params["n_layers"] = json!(a.pattern.chars().count());
    let sharing: Vec<&str> = a
        .pattern
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect();
    params["dsa"]["sharing"] = json!(sharing.join(","));
    if let Some(o) = params.as_object_mut() {
        o.remove("vision_encoder");
        if !a.mtp {
            o.remove("mtp");
        }
    }
    let text = serde_json::to_string_pretty(&params).map_err(|e| e.to_string())?;
    std::fs::write(a.out.join("params.json"), text).map_err(|e| format!("params.json: {e}"))?;
    if let Some(t) = &a.tokenizer {
        std::fs::copy(t, a.out.join("tekken.json")).map_err(|e| format!("tokenizer: {e}"))?;
    }
    let report = json!({
        "tool": "moe-vk nano_synth",
        "pattern": a.pattern,
        "seed": a.seed,
        "mtp": a.mtp,
        "tensors": entries.len(),
        "bytes": total,
        "files": written,
        "renamed_from": sources.iter().map(|(o, n)| json!([o, n])).collect::<Vec<_>>(),
        "kept_from_original": entries.iter().filter(|e| e.old == e.new).count(),
    });
    std::fs::write(
        a.out.join("synth.json"),
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("synth.json: {e}"))?;
    Ok(report)
}

fn write_shard(
    path: &Path,
    shard: &[&Entry],
    seed: u64,
    scale_of: &HashMap<String, Vec<f32>>,
) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for e in shard {
        header.insert(
            e.new.clone(),
            json!({
                "dtype": e.dtype.name(),
                "shape": e.shape,
                "data_offsets": [at, at + e.bytes],
            }),
        );
        at += e.bytes;
    }
    let mut text = serde_json::to_string(&Value::Object(header)).map_err(|e| e.to_string())?;
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 << 20, f);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    w.write_all(&(text.len() as u64).to_le_bytes())
        .map_err(io)?;
    w.write_all(text.as_bytes()).map_err(io)?;
    for e in shard {
        write_tensor(&mut w, e, seed, scale_of)?;
    }
    w.flush().map_err(io)?;
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let t = std::time::Instant::now();
    match run(&args) {
        Ok(mut r) => {
            r["seconds"] = json!(t.elapsed().as_secs_f64());
            println!("{r:#}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("nano_synth: {e}");
            ExitCode::from(1)
        }
    }
}
