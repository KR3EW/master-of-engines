//! The planner of the prefill path on a model with the real sizes of
//! Mistral 5 Nano and a few sublayers (the synthetic model of
//! `prefill_nano`, same checkpoint): a chunk of 2,048 tokens, planned from
//! rates near the machine's, runs in a few dozen submissions, none reaching
//! the 0.3 s limit; planned from a start rate a tenth of that (as a cautious
//! constant would give), the re-planning inside the chunk still needs fewer
//! submissions than the first plan alone.
//!
//! Needs a Vulkan device and `glslc` (or a filled `MOE_VK_CACHE_DIR`);
//! skips itself otherwise. `--nocapture` prints the submissions.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use moe_core::SublayerKind;
use moe_vk::gdp::GdpStatePool;
use moe_vk::kvstore::{KvStore, StorePrecision, StoreShape};
use moe_vk::model::{DeviceModel, LoadOptions};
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

/// One chunk of `n` tokens; returns the chunk's report.
fn chunk(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    model: &DeviceModel,
    opts: PrefillOptions,
    tokens: &[u32],
) -> moe_vk::prefill::run::ChunkReport {
    let desc = model.desc.clone();
    let n = tokens.len();
    let pf = Prefill::new(gpu, model, opts).expect("prefill");
    let gdp_layers = desc.count(SublayerKind::Gdp) as u32;
    let pool = GdpStatePool::new(gpu, model.gdp, gdp_layers, 2).expect("pool");
    pool.zero(gpu, 0).expect("zero");
    let shape = StoreShape {
        key_dim: desc.attn.head_dim as u32,
        idx_dim: desc.attn.indexer_dim as u32,
        page_tokens: 256,
        pages_per_buffer: 64,
        max_rows: 8,
        precision: StorePrecision::F32,
    };
    let mut stores: Vec<KvStore> = (0..desc.count(SublayerKind::Attention))
        .map(|_| {
            let mut s = KvStore::new(gpu, shape).expect("store");
            s.open(1).expect("open");
            s
        })
        .collect();
    let mut hook = |_: &mut Gpu, _: &Interruption| -> moe_vk::Result<()> { Ok(()) };
    let mut reports = pf
        .run_prompt(
            gpu,
            kernels,
            model,
            &pool,
            0,
            1,
            &[],
            &mut stores,
            1,
            0,
            tokens,
            n as u32,
            &mut hook,
        )
        .unwrap_or_else(|e| panic!("prefill {n}: {e}"));
    assert_eq!(reports.len(), 1);
    let r = reports.remove(0);
    for ((label, stages), (est, got)) in r.labels.iter().zip(r.estimates.iter().zip(&r.run.seconds))
    {
        println!("  {label}: {stages} stages, estimated {est:.4} s, measured {got:.4} s");
    }
    for s in stores {
        s.free(gpu);
    }
    pool.free(gpu);
    pf.free(gpu);
    r
}

#[test]
fn a_chunk_of_2048_runs_in_a_few_dozen_submissions() {
    let test = "a_chunk_of_2048_runs_in_a_few_dozen_submissions";
    let Some((mut gpu, mut kernels)) = device(test) else {
        return;
    };
    let dir = checkpoint();
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("load: {e}"));
    let mut rng = Rng::new("planner tokens");
    let tokens: Vec<u32> = (0..2048)
        .map(|_| (rng.next() % VOCAB as u64) as u32)
        .collect();
    // Rates near what the kernels reach on this machine (orientation), and a
    // start a tenth of that, as a cautious constant would give.
    let realistic = moe_vk::prefill::ops::PfCost {
        flops_per_s: 0.15e12,
        bytes_per_s: 15e9,
        gdp_row_s: 70e-6,
        ..moe_vk::prefill::ops::PfCost::default()
    };
    let cautious = moe_vk::prefill::ops::PfCost {
        flops_per_s: 0.03e12,
        bytes_per_s: 3e9,
        ..moe_vk::prefill::ops::PfCost::default()
    };
    let base = PrefillOptions {
        max_rows: 2048,
        max_context: 4096,
        cost: realistic,
        cost_from_device: false,
        ..PrefillOptions::default()
    };
    // Warm-up: kernels built and in the driver's cache.
    let _ = chunk(&mut gpu, &mut kernels, &model, base.clone(), &tokens[..256]);
    println!(
        "realistic start, re-planned, at most {} submissions:",
        base.max_submissions
    );
    let adapted = chunk(&mut gpu, &mut kernels, &model, base.clone(), &tokens);
    println!("cautious start, re-planned:");
    let cautious_adapted = chunk(
        &mut gpu,
        &mut kernels,
        &model,
        PrefillOptions {
            cost: cautious,
            ..base.clone()
        },
        &tokens,
    );
    println!("cautious start, first plan only (the planner before):");
    let fixed = chunk(
        &mut gpu,
        &mut kernels,
        &model,
        PrefillOptions {
            cost: cautious,
            adapt: false,
            max_submissions: 0,
            ..base.clone()
        },
        &tokens,
    );
    let a = &adapted.run;
    let c = &cautious_adapted.run;
    let f = &fixed.run;
    let sum = |v: &[f64]| v.iter().sum::<f64>();
    println!(
        "2048 tokens: realistic start {} submissions ({:.2} s, longest {:.3} s); cautious start {} ({:.2} s, longest {:.3} s); first plan only {} ({:.2} s, longest {:.3} s)",
        a.submissions,
        sum(&a.seconds),
        a.longest_s,
        c.submissions,
        sum(&c.seconds),
        c.longest_s,
        f.submissions,
        sum(&f.seconds),
        f.longest_s
    );
    // The limit of submissions holds unless the work itself needs more: at
    // half the planner's largest target ([`HARD_SHARE`] of the limit) per
    // submission (packing stops before a stage would cross the target, and
    // the scales keep a margin). On a busy machine the measured rate, and
    // with it the need, changes from run to run.
    let need =
        (sum(&a.seconds) / (0.5 * moe_vk::prefill::run::adapt::HARD_SHARE * 0.3)).ceil() as u32;
    // Slack: the GDP path runs four stages per layer (pack or norms, state,
    // read-out norm, convolution), each a cut the packing may end at.
    let allowed = base.max_submissions.max(need + 16);
    assert!(
        a.submissions <= allowed,
        "{} submissions, at most {allowed}",
        a.submissions
    );
    assert!(a.longest_s < 0.3, "longest submission {:.3} s", a.longest_s);
    assert!(c.longest_s < 0.3, "longest submission {:.3} s", c.longest_s);
    assert!(c.submissions < f.submissions);
}
