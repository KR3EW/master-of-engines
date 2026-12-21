//! The prefill path against the write path on a synthetic model with the
//! real sizes of Mistral 5 Nano and a few sublayers: pattern `M-*EM` (GDP
//! mixer with dense feed-forward, attention with the latent MoE of 512
//! experts, GDP mixer), width 3072, three residual streams, GDP with 24
//! heads, attention with 16 heads of 256 and the indexer of the model,
//! experts 768 x 4096 in MXFP4. Random weights in realistic magnitudes; the
//! vocabulary is small (the head is not part of the prefill).
//!
//! The checkpoint (about 2.3 GB) is written once into the test's temporary
//! directory. Needs a Vulkan device and `glslc` (or a filled
//! `MOE_VK_CACHE_DIR`); skips itself otherwise. Run with `--nocapture` for
//! the counters of every chunk.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use moe_core::{Backend, PassOptions, Row, RowRequest, SublayerKind};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::gdp::GdpStatePool;
use moe_vk::kvstore::{KvStore, StorePrecision, StoreShape};
use moe_vk::model::{DeviceModel, LoadOptions};
use moe_vk::prefill::gdpconv::{ConvKernel, ConvParPlan};
use moe_vk::prefill::plan::Interruption;
use moe_vk::prefill::run::{Prefill, PrefillOptions};
use moe_vk::{DeviceConfig, Gpu, Kernels};

const D: usize = 3072;
const S: usize = 3;
const F: usize = 12288;
const VOCAB: usize = 1024;
const GH: usize = 24;
const DK: usize = 128;
const DV: usize = 64;
const J: usize = 3;
const K: usize = 4;
const A: usize = 16;
const DA: usize = 256;
const IH: usize = 4;
const DI: usize = 128;
const E: usize = 512;
const L: usize = 768;
const M: usize = 4096;
const PATTERN: &str = "M-*EM";
const VERSION: &str = "prefill-nano-v1";

struct Rng(u64);

impl Rng {
    fn new(name: &str) -> Rng {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in name.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Rng(h | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

#[derive(Clone, Copy)]
enum Fill {
    /// bfloat16, uniform in `[lo, hi]`.
    Bf16(f32, f32),
    /// `f32`, uniform.
    F32(f32, f32),
    /// `f32` constant (FP8 block scales).
    F32Const(f32),
    /// Random bytes (MXFP4 codes).
    Bytes,
    /// A constant byte (MXFP4 scales).
    Byte(u8),
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    fill: Fill,
}

impl Tensor {
    fn dtype(&self) -> &'static str {
        match self.fill {
            Fill::Bf16(..) => "BF16",
            Fill::F32(..) | Fill::F32Const(_) => "F32",
            Fill::Bytes | Fill::Byte(_) => "U8",
        }
    }
    fn bytes(&self) -> usize {
        let n: usize = self.shape.iter().product();
        n * match self.fill {
            Fill::Bf16(..) => 2,
            Fill::F32(..) | Fill::F32Const(_) => 4,
            _ => 1,
        }
    }
}

fn t(name: impl Into<String>, shape: &[usize], fill: Fill) -> Tensor {
    Tensor {
        name: name.into(),
        shape: shape.to_vec(),
        fill,
    }
}

/// A linear weight with FP8 block scales.
fn fp8(out: &mut Vec<Tensor>, name: &str, rows: usize, cols: usize, a: f32) {
    out.push(t(
        format!("{name}.weight"),
        &[rows, cols],
        Fill::Bf16(-a, a),
    ));
    // Powers of two such that |W / s| stays well inside the FP8 range.
    let s = 2f32.powi((a / 200.0).log2().ceil() as i32);
    out.push(t(
        format!("{name}.qscale_weight"),
        &[rows, cols / 32],
        Fill::F32Const(s),
    ));
}

fn connection(out: &mut Vec<Tensor>, prefix: &str) {
    out.push(t(
        format!("{prefix}.reader.read_logit"),
        &[S],
        Fill::Bf16(-1.0, 1.0),
    ));
    out.push(t(
        format!("{prefix}.writer.write_logit"),
        &[S],
        Fill::Bf16(-1.0, 1.0),
    ));
    out.push(t(
        format!("{prefix}.writer.discount.retention_logit"),
        &[S],
        Fill::Bf16(1.0, 4.0),
    ));
}

fn gdp(out: &mut Vec<Tensor>, p: usize) {
    let a = format!("layers.{p}.attention");
    let w = 0.03;
    out.push(t(
        format!("{a}.wq.weight"),
        &[GH * DK, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.wk.weight"),
        &[GH * J * DK, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.wv.weight"),
        &[GH * J * DV, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.wo_gate.weight"),
        &[GH * DV, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.w_decay.weight"),
        &[GH, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.w_beta.weight"),
        &[GH * J, D],
        Fill::Bf16(-w, w),
    ));
    out.push(t(
        format!("{a}.q_conv1d.weight"),
        &[GH * DK, K],
        Fill::Bf16(-0.5, 0.5),
    ));
    out.push(t(
        format!("{a}.k_conv1d.weight"),
        &[GH * J * DK, K],
        Fill::Bf16(-0.5, 0.5),
    ));
    out.push(t(
        format!("{a}.v_conv1d.weight"),
        &[GH * J * DV, K],
        Fill::Bf16(-0.5, 0.5),
    ));
    out.push(t(format!("{a}.decay.A_log"), &[GH], Fill::Bf16(0.0, 1.0)));
    out.push(t(
        format!("{a}.decay.dt_bias"),
        &[GH],
        Fill::Bf16(-1.0, 0.0),
    ));
    out.push(t(
        format!("{a}.o_norm.weight"),
        &[GH * DV],
        Fill::Bf16(0.9, 1.1),
    ));
    out.push(t(
        format!("{a}.wo.weight"),
        &[D, GH * DV],
        Fill::Bf16(-0.04, 0.04),
    ));
    out.push(t(
        format!("layers.{p}.attention_norm.weight"),
        &[D],
        Fill::Bf16(0.9, 1.1),
    ));
    connection(out, &format!("layers.{p}.attention_connection"));
}

#[allow(clippy::vec_init_then_push)]
fn tensors() -> Vec<Tensor> {
    let mut v = Vec::new();
    v.push(t(
        "tok_embeddings.weight",
        &[VOCAB, D],
        Fill::Bf16(-0.5, 0.5),
    ));
    v.push(t("output.weight", &[VOCAB, D], Fill::Bf16(-0.03, 0.03)));
    v.push(t("norm.weight", &[D], Fill::Bf16(0.9, 1.1)));
    v.push(t(
        "wide_residual_readout.read_logit",
        &[S],
        Fill::Bf16(-1.0, 1.0),
    ));
    // 0: GDP, 1: dense feed-forward.
    gdp(&mut v, 0);
    fp8(&mut v, "layers.1.ffn.ffn.w1", F, D, 0.03);
    fp8(&mut v, "layers.1.ffn.ffn.w2", D, F, 0.015);
    v.push(t("layers.1.ffn_norm.weight", &[D], Fill::Bf16(0.9, 1.1)));
    connection(&mut v, "layers.1.ffn_connection");
    // 2: attention, 3: MoE (tensors under layers.2).
    let a = "layers.2.attention";
    fp8(&mut v, &format!("{a}.wq"), A * DA, D, 0.03);
    fp8(&mut v, &format!("{a}.wk"), DA, D, 0.03);
    fp8(&mut v, &format!("{a}.wv"), DA, D, 0.03);
    fp8(&mut v, &format!("{a}.wo"), D, A * DA, 0.027);
    fp8(&mut v, &format!("{a}.indexer.wq_b"), IH * DI, D, 0.03);
    v.push(t(
        format!("{a}.indexer.q_input_norm.weight"),
        &[D],
        Fill::Bf16(0.9, 1.1),
    ));
    v.push(t(
        format!("{a}.indexer.q_input_norm.bias"),
        &[D],
        Fill::Bf16(-0.1, 0.1),
    ));
    v.push(t(
        format!("{a}.indexer.wk.weight"),
        &[DI, D],
        Fill::Bf16(-0.03, 0.03),
    ));
    v.push(t(
        format!("{a}.indexer.k_norm.weight"),
        &[DI],
        Fill::Bf16(0.9, 1.1),
    ));
    v.push(t(
        format!("{a}.indexer.k_norm.bias"),
        &[DI],
        Fill::Bf16(-0.1, 0.1),
    ));
    v.push(t(
        format!("{a}.indexer.weights_proj.weight"),
        &[IH, D],
        Fill::Bf16(-0.03, 0.03),
    ));
    v.push(t(
        "layers.2.attention_norm.weight",
        &[D],
        Fill::Bf16(0.9, 1.1),
    ));
    connection(&mut v, "layers.2.attention_connection");
    let m = "layers.2";
    v.push(t(
        format!("{m}.ffn_norm.weight"),
        &[D],
        Fill::Bf16(0.9, 1.1),
    ));
    connection(&mut v, &format!("{m}.ffn_connection"));
    v.push(t(
        format!("{m}.shortcut_moe_reader.read_logit"),
        &[S],
        Fill::Bf16(-1.0, 1.0),
    ));
    v.push(t(
        format!("{m}.shortcut_moe_pre_norm.weight"),
        &[D],
        Fill::Bf16(0.9, 1.1),
    ));
    v.push(t(
        format!("{m}.gate.weight"),
        &[E, D],
        Fill::Bf16(-0.03, 0.03),
    ));
    v.push(t(
        format!("{m}.router_biases"),
        &[E],
        Fill::F32(-0.01, 0.01),
    ));
    v.push(t(
        format!("{m}.routed_expert_down_proj.weight"),
        &[L, D],
        Fill::Bf16(-0.03, 0.03),
    ));
    v.push(t(
        format!("{m}.routed_expert_norm.weight"),
        &[L],
        Fill::Bf16(0.9, 1.1),
    ));
    v.push(t(
        format!("{m}.routed_expert_up_proj.weight"),
        &[D, L],
        Fill::Bf16(-0.06, 0.06),
    ));
    fp8(&mut v, &format!("{m}.shared_experts.w1"), M, D, 0.03);
    fp8(&mut v, &format!("{m}.shared_experts.w2"), D, M, 0.027);
    for e in 0..E {
        v.push(t(
            format!("{m}.experts.{e}.w1.weight"),
            &[M, L / 2],
            Fill::Bytes,
        ));
        v.push(t(
            format!("{m}.experts.{e}.w1.weight_scale"),
            &[M, L / 32],
            Fill::Byte(120),
        ));
        v.push(t(
            format!("{m}.experts.{e}.w2.weight"),
            &[L, M / 2],
            Fill::Bytes,
        ));
        v.push(t(
            format!("{m}.experts.{e}.w2.weight_scale"),
            &[L, M / 32],
            Fill::Byte(119),
        ));
    }
    // 4: GDP without feed-forward.
    gdp(&mut v, 4);
    v
}

fn params_json() -> String {
    let sharing = "off,off,full,off,off";
    format!(
        r#"{{"dim":{D},"n_layers":5,"head_dim":{DA},"hidden_dim":{F},"n_heads":{A},"n_kv_heads":1,
"rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":{VOCAB},"tied_embeddings":false,
"max_position_embeddings":1048576,"nope":"nope","ssmax_scaling":false,"lerope":false,
"dsa":{{"topk":2048,"n_heads":{IH},"head_dim":{DI},"rope_head_dim":0,"match_nope":true,
"ssmax_scaling":false,"norm_eps":1e-06,"sharing":"{sharing}","fp8_indexer":true,"fp8_kv_cache":true}},
"moe":{{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,
"num_experts":{E},"num_experts_per_tok":10,"num_expert_groups":1,"num_expert_groups_per_tok":1,
"routed_scale":3.16,"expert_hidden_dim":{M},"num_shared_experts":1,"expert_latent_dim":{L},
"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4",
"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"}},
"hybrid_layer_pattern":"{PATTERN}","layer_naming_convention":"megatron","ffn_type":"squared_relu",
"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
"gdp":{{"n_qk_heads":{GH},"n_v_heads":{GH},"qk_head_dim":{DK},"v_head_dim":{DV},"conv_kernel_size":{K},
"output_gate":"mamba2","decay":{{"activation":"softplus","lower_bound":null}},"num_householder":{J}}},
"residual":{{"residual_discount":null,"wide_residual":{{"num_residuals":{S},"wide_embedding":false,
"write_init_scale":0.01,"retention":{{"init":0.999,"max_forget":0.1}}}}}},
"quantization":{{"qscheme_act":"BLOCK","qformat_weight":"fp8_e4m3","qdynamic_act":true,
"qscheme_weight":"BLOCK","use_ue8m0_for_qscales":true,"block_size_out":1,"block_size_in":32,
"quantize_kv_a":false,"qformat_act":"fp8_e4m3","quantize_attn_projections":true,
"quantize_indexer_q_projection":true}}}}"#
    )
}

fn bf16(v: f32) -> u16 {
    // Round to nearest even.
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Writes the checkpoint once; returns its directory.
fn checkpoint() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(VERSION);
    let done = dir.join("done");
    if done.exists() {
        return dir;
    }
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(dir.join("params.json"), params_json()).expect("params");
    let ts = tensors();
    let mut header = String::from("{");
    let mut at = 0usize;
    for (i, x) in ts.iter().enumerate() {
        let n = x.bytes();
        if i > 0 {
            header.push(',');
        }
        let shape: Vec<String> = x.shape.iter().map(|s| s.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            x.name,
            x.dtype(),
            shape.join(","),
            at + n
        ));
        at += n;
    }
    header.push('}');
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let tmp = dir.join("consolidated.safetensors.tmp");
    let mut f =
        std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(&tmp).expect("file"));
    f.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write");
    f.write_all(header.as_bytes()).expect("write");
    let mut buf = Vec::with_capacity(1 << 24);
    for x in &ts {
        let mut rng = Rng::new(&x.name);
        let n: usize = x.shape.iter().product();
        buf.clear();
        match x.fill {
            Fill::Bf16(lo, hi) => {
                for _ in 0..n {
                    buf.extend_from_slice(&bf16(rng.uniform(lo, hi)).to_le_bytes());
                }
            }
            Fill::F32(lo, hi) => {
                for _ in 0..n {
                    buf.extend_from_slice(&rng.uniform(lo, hi).to_le_bytes());
                }
            }
            Fill::F32Const(c) => {
                for _ in 0..n {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            Fill::Bytes => {
                for _ in 0..n.div_ceil(8) {
                    buf.extend_from_slice(&rng.next().to_le_bytes());
                }
                buf.truncate(n);
            }
            Fill::Byte(b) => buf.resize(n, b),
        }
        f.write_all(&buf).expect("write");
    }
    f.flush().expect("flush");
    drop(f);
    std::fs::rename(&tmp, dir.join("consolidated.safetensors")).expect("rename");
    std::fs::write(&done, VERSION).expect("done");
    dir
}

fn device(test: &str) -> Option<(Gpu, Kernels)> {
    let gpu = match Gpu::new(DeviceConfig::default()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return None;
        }
    };
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    let kernels = Kernels::new(Some(cache));
    let given = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty());
    if !kernels.compiler.glslc_available() && given.is_none() {
        eprintln!("SKIP {test}: no `glslc` and no MOE_VK_CACHE_DIR");
        return None;
    }
    Some((gpu, kernels))
}

/// Bytes of every dense matrix of the model (each once).
fn dense_bytes(model: &DeviceModel, selecting: bool) -> u64 {
    use moe_vk::model::{DeviceFfn, DeviceMixer};
    let row = |format: moe_vk::kernelgen::WeightFormat, rows: u32, cols: u32| {
        u64::from(rows) * u64::from(format.row_words(cols)) * 4
    };
    let mut total = 0u64;
    for b in &model.blocks {
        match &b.mixer {
            DeviceMixer::Gdp { proj, wo, .. } => total += proj.bytes() + wo.bytes(),
            DeviceMixer::Attention { at, .. } => {
                for m in [at.qkv, at.idx_kw, at.wo] {
                    total += row(m.format, m.rows, m.cols);
                }
                if selecting {
                    total += row(at.idx_q.format, at.idx_q.rows, at.idx_q.cols);
                }
            }
        }
        match &b.ffn {
            Some((_, DeviceFfn::Dense { w1, w2, .. })) => total += w1.bytes() + w2.bytes(),
            Some((_, DeviceFfn::Moe { mats, .. })) => {
                total += mats.gate.bytes()
                    + mats.down.map_or(0, |d| d.bytes())
                    + mats.up.bytes()
                    + mats.shared_w1.bytes()
                    + mats.shared_w2.bytes();
            }
            None => {}
        }
    }
    total
}

fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| !(x.to_bits() == y.to_bits() || (**x == 0.0 && **y == 0.0)))
        .count()
}

struct Out {
    streams: BTreeMap<String, Vec<f32>>,
    hidden: Vec<f32>,
    gdp: Vec<(Vec<f32>, Vec<f32>)>,
    attn: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

#[test]
fn nano_shape_prefill_equals_the_write_path() {
    let test = "nano_shape_prefill_equals_the_write_path";
    if device(test).is_none() {
        return;
    }
    let dir = checkpoint();
    let mut rng = Rng::new("tokens");
    let tokens: Vec<u32> = (0..2304)
        .map(|_| (rng.next() % VOCAB as u64) as u32)
        .collect();
    let sizes = [64usize, 512, 2304];
    // Prefill: one chunk per size.
    let mut prefilled: Vec<Out> = Vec::new();
    {
        let (mut gpu, mut kernels) = device(test).expect("device");
        let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &LoadOptions::default())
            .unwrap_or_else(|e| panic!("load: {e}"));
        let desc = model.desc.clone();
        let mut pf = Prefill::new(
            &mut gpu,
            &model,
            PrefillOptions {
                max_rows: 2304,
                max_context: 4096,
                capture_streams: true,
                // The row-parallel convolution in the real shape (the
                // default on a device without profile is the row kernel).
                gdp_conv: ConvKernel::Par(ConvParPlan::DEFAULT),
                ..PrefillOptions::default()
            },
        )
        .expect("prefill");
        let gdp_layers = desc.count(SublayerKind::Gdp) as u32;
        let pool = GdpStatePool::new(&mut gpu, model.gdp, gdp_layers, 2).expect("pool");
        let shape = StoreShape {
            key_dim: desc.attn.head_dim as u32,
            idx_dim: desc.attn.indexer_dim as u32,
            page_tokens: 256,
            pages_per_buffer: 64,
            max_rows: 8,
            precision: StorePrecision::F32,
        };
        for (ci, &n) in sizes.iter().enumerate() {
            pool.zero(&mut gpu, 0).expect("zero");
            let mut stores: Vec<KvStore> = (0..desc.count(SublayerKind::Attention))
                .map(|_| {
                    let mut s = KvStore::new(&mut gpu, shape).expect("store");
                    s.open(1).expect("open");
                    s
                })
                .collect();
            let mut hook = |_: &mut Gpu, _: &Interruption| -> moe_vk::Result<()> { Ok(()) };
            let reports = pf
                .run_prompt(
                    &mut gpu,
                    &mut kernels,
                    &model,
                    &pool,
                    0,
                    1,
                    &[],
                    &mut stores,
                    1,
                    0,
                    &tokens[..n],
                    n as u32,
                    &mut hook,
                )
                .unwrap_or_else(|e| panic!("prefill {n}: {e}"));
            for r in &reports {
                println!("nano prefill {n}: {}", r.to_json());
                for ((label, stages), (est, got)) in
                    r.labels.iter().zip(r.estimates.iter().zip(&r.run.seconds))
                {
                    println!(
                        "  submission {label}: {stages} stages, estimated {est:.4} s, measured {got:.4} s"
                    );
                }
                // Every dense matrix once per chunk; the indexer query only
                // when a row selects.
                let selecting = n > 2048;
                assert_eq!(r.trunk_bytes, dense_bytes(&model, selecting), "trunk bytes");
                assert!(r.experts_used.iter().all(|e| *e as usize <= E));
                assert_eq!(
                    r.expert_bytes,
                    r.experts_used.iter().map(|e| u64::from(*e)).sum::<u64>()
                        * u64::from(model.moe.experts_shape().record_words())
                        * 4
                );
                assert!(
                    r.run.longest_s < 0.3,
                    "longest submission {}",
                    r.run.longest_s
                );
                let f = pf.calibrate(r);
                println!("nano prefill {n}: measured / estimated (worst submission) {f:.2}");
            }
            let stride = pf.regions().streams.1 as usize;
            let mut streams = BTreeMap::new();
            for (i, p) in pf.capture_positions().iter().enumerate() {
                let all = pf.captured_streams(&gpu, i, n as u32).expect("capture");
                let mut v = Vec::with_capacity(n * S * D);
                for row in all.chunks(stride) {
                    v.extend_from_slice(&row[..S * D]);
                }
                streams.insert(format!("streams.{p}"), v);
            }
            let hidden = pf.hidden(&gpu, n as u32).expect("hidden");
            let gdp = pool
                .export(&gpu, 1)
                .expect("export")
                .into_iter()
                .map(|l| (l.z, l.window))
                .collect();
            let attn = stores
                .iter()
                .map(|s| {
                    let e = s.export(&gpu, 1).expect("export");
                    (e.k, e.v, e.ki)
                })
                .collect();
            for s in stores {
                s.free(&mut gpu);
            }
            prefilled.push(Out {
                streams,
                hidden,
                gdp,
                attn,
            });
            let _ = ci;
        }
        pool.free(&mut gpu);
        pf.free(&mut gpu);
        model.free(&mut gpu);
    }
    // The write path, token by token, one conversation per size.
    let (mut gpu, mut kernels) = device(test).expect("device");
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("load: {e}"));
    let mut b = VkBackend::with_model(
        gpu,
        kernels,
        model,
        VkOptions {
            max_context: 4096,
            max_pass_rows: 128,
            ..VkOptions::default()
        },
    )
    .expect("backend");
    for (ci, &n) in sizes.iter().enumerate() {
        let conv = 10 + ci as u64;
        b.set_trace(true);
        b.open(conv).expect("open");
        let mut hidden = Vec::new();
        for (k, chunk) in tokens[..n].chunks(128).enumerate() {
            let rows: Vec<RowRequest> = chunk
                .iter()
                .enumerate()
                .map(|(i, &token)| RowRequest {
                    row: Row {
                        conversation: conv,
                        position: (k * 128 + i) as u64,
                        parent: (i > 0).then(|| i as u32 - 1),
                    },
                    token,
                    logits: false,
                })
                .collect();
            let out = b.forward(&rows, &PassOptions::default()).expect("forward");
            for r in 0..rows.len() {
                hidden.extend_from_slice(out.hidden(r));
            }
            let all: Vec<u32> = (0..rows.len() as u32).collect();
            b.commit(&all).expect("commit");
        }
        let trace = b.take_trace();
        b.set_trace(false);
        let state = b.export_state(conv).expect("export");
        let mine = &prefilled[ci];
        let mut failures = Vec::new();
        let mut compared = 0usize;
        for (name, v) in &mine.streams {
            let want = trace
                .floats
                .get(name)
                .unwrap_or_else(|| panic!("no trace {name}"));
            compared += v.len();
            let d = diff(v, want);
            if d > 0 {
                failures.push(format!("{name}: {d} of {} differ", v.len()));
            }
        }
        compared += mine.hidden.len();
        let d = diff(&mine.hidden, &hidden);
        if d > 0 {
            failures.push(format!("hidden: {d} differ"));
        }
        for (i, (z, w)) in mine.gdp.iter().enumerate() {
            compared += z.len() + w.len();
            let dz = diff(z, &state.gdp[i].z);
            let dw = diff(w, &state.gdp[i].window);
            if dz + dw > 0 {
                failures.push(format!("gdp {i}: {dz} + {dw} differ"));
            }
        }
        for (i, (k, v, ki)) in mine.attn.iter().enumerate() {
            compared += k.len() + v.len() + ki.len();
            let a = &state.attn[i];
            let dd = diff(k, &a.k) + diff(v, &a.v) + diff(ki, &a.ki);
            if dd > 0 {
                failures.push(format!("attention {i}: {dd} differ"));
            }
        }
        println!("nano {n}: {compared} values compared, failures {failures:?}");
        assert!(failures.is_empty(), "nano {n}: {failures:#?}");
        b.close(conv).expect("close");
    }
}

/// The expert kernel generation of the built-in profile G-slice-128 (`t64+dg2`:
/// down-projection in slices of 128 columns, records in the T64 up layout
/// with column groups of two), behind the backend: a prompt through the
/// prefill path leaves the bits of the write kernels of that profile token
/// by token (hidden states of every row, logits of the last, GDP state,
/// keys, values, indexer keys).
#[test]
fn nano_shape_g_slice_128_prefill_equals_the_write_path() {
    let test = "nano_shape_g_slice_128_prefill_equals_the_write_path";
    let Some((gpu, mut kernels)) = device(test) else {
        return;
    };
    let dir = checkpoint();
    let tuning = moe_vk::kernel_choice::KernelTuning::radeon_8060s_g128();
    let load = LoadOptions {
        expert_layout: tuning.expert_layout().expect("layout"),
        ..LoadOptions::default()
    };
    let mut gpu = gpu;
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &load)
        .unwrap_or_else(|e| panic!("load: {e}"));
    let mut b = VkBackend::with_model(
        gpu,
        kernels,
        model,
        VkOptions {
            max_context: 4096,
            max_pass_rows: 128,
            prefill_chunk: 1024,
            kernels: Some(tuning),
            ..VkOptions::default()
        },
    )
    .expect("backend");
    let mut rng = Rng::new("tokens-g128");
    let tokens: Vec<u32> = (0..1100)
        .map(|_| (rng.next() % VOCAB as u64) as u32)
        .collect();
    let read = |b: &mut VkBackend, conv: u64, pass: usize| {
        b.open(conv).expect("open");
        let mut hidden = Vec::new();
        let mut logits = Vec::new();
        let mut prefill_rows = 0u32;
        let parts = tokens.len().div_ceil(pass);
        for (k, chunk) in tokens.chunks(pass).enumerate() {
            let last = k + 1 == parts;
            let rows: Vec<RowRequest> = chunk
                .iter()
                .enumerate()
                .map(|(i, &token)| RowRequest {
                    row: Row {
                        conversation: conv,
                        position: (k * pass + i) as u64,
                        parent: (i > 0).then(|| i as u32 - 1),
                    },
                    token,
                    logits: last && i + 1 == chunk.len(),
                })
                .collect();
            let out = b.forward(&rows, &PassOptions::default()).expect("forward");
            prefill_rows += b.last.prefill_rows;
            for r in 0..rows.len() {
                hidden.extend_from_slice(out.hidden(r));
            }
            if last {
                logits = out.logits(rows.len() - 1).expect("logits").to_vec();
            }
            let all: Vec<u32> = (0..rows.len() as u32).collect();
            b.commit(&all).expect("commit");
        }
        let state = b.export_state(conv).expect("export");
        b.close(conv).expect("close");
        (hidden, logits, state, prefill_rows)
    };
    b.set_prefill_threshold(0);
    let (h0, l0, s0, p0) = read(&mut b, 1, 128);
    assert_eq!(p0, 0);
    b.set_prefill_threshold(32);
    let (h1, l1, s1, p1) = read(&mut b, 2, tokens.len());
    assert_eq!(p1 as usize, tokens.len(), "rows through the prefill path");
    let mut failures = Vec::new();
    let dh = diff(&h1, &h0);
    if dh > 0 {
        failures.push(format!("hidden: {dh} of {} differ", h0.len()));
    }
    let dl = diff(&l1, &l0);
    if dl > 0 {
        failures.push(format!("logits: {dl} differ"));
    }
    for (i, (x, y)) in s1.gdp.iter().zip(&s0.gdp).enumerate() {
        let d = diff(&x.z, &y.z) + diff(&x.window, &y.window);
        if d > 0 {
            failures.push(format!("gdp {i}: {d} differ"));
        }
    }
    for (i, (x, y)) in s1.attn.iter().zip(&s0.attn).enumerate() {
        let d = diff(&x.k, &y.k) + diff(&x.v, &y.v) + diff(&x.ki, &y.ki);
        if d > 0 {
            failures.push(format!("attention {i}: {d} differ"));
        }
    }
    println!(
        "nano g-slice-128 t64+dg2, {} tokens: {} hidden values compared, failures {failures:?}",
        tokens.len(),
        h0.len()
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
