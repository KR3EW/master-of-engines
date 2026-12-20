//! Runs the `moe` binary on a small generated checkpoint.

use std::path::Path;
use std::process::Command;

use moe_format::mistral::{TensorKey, expected_keys, expected_shape};
use moe_format::params::ModelParams;
use moe_format::safetensors::Dtype;
use moe_format::testing::{SafetensorsBuilder, TempDir};

/// A small `params.json` of the Mistral 5 layout: two blocks, one of them with a mixture of
/// experts, no MTP head and no image encoder.
const PARAMS: &str = r#"{
  "dim": 32, "n_layers": 3, "head_dim": 32, "hidden_dim": 64, "n_heads": 2, "n_kv_heads": 1,
  "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": 50, "tied_embeddings": false,
  "max_position_embeddings": 1024, "nope": "nope", "ssmax_scaling": false, "lerope": false,
  "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0, "match_nope": true,
          "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": "off,full,off",
          "fp8_indexer": true, "fp8_kv_cache": true},
  "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
          "first_k_dense_replace": 0, "num_experts": 4, "num_experts_per_tok": 2,
          "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
          "expert_hidden_dim": 64, "num_shared_experts": 1, "expert_latent_dim": 32,
          "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
          "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
          "use_load_balancing_bias": true, "router_bias_space": "score"},
  "hybrid_layer_pattern": "M*E", "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 32, "v_head_dim": 32,
          "conv_kernel_size": 4, "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 2},
  "residual": {"residual_discount": null,
               "wide_residual": {"num_residuals": 3, "wide_embedding": false,
                                 "write_init_scale": 0.01,
                                 "retention": {"init": 0.999, "max_forget": 0.1}}},
  "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true,
                   "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true,
                   "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": false,
                   "qformat_act": "fp8_e4m3", "quantize_attn_projections": true,
                   "quantize_indexer_q_projection": true}
}"#;

/// Writes a checkpoint with zero weights: routed experts as MXFP4, everything else as BF16.
fn write_checkpoint(dir: &Path) -> (usize, u64) {
    let params = ModelParams::from_json(PARAMS).unwrap();
    let mut builder = SafetensorsBuilder::new();
    let mut tensors = 0;
    let mut parameters = 0u64;
    for key in expected_keys(&params) {
        let name = key.name();
        let shape = expected_shape(&key, &params).unwrap();
        let count: usize = shape.iter().product();
        parameters += count as u64;
        if matches!(key, TensorKey::Expert { .. }) {
            let (rows, cols) = (shape[0], shape[1]);
            builder.tensor(&name, Dtype::U8, &[rows, cols / 2], vec![0u8; count / 2]);
            let scale_name = format!("{}.weight_scale", name.strip_suffix(".weight").unwrap());
            builder.tensor(
                scale_name,
                Dtype::U8,
                &[rows, cols / 32],
                vec![127u8; count / 32],
            );
            tensors += 2;
        } else {
            builder.tensor(&name, Dtype::Bf16, &shape, vec![0u8; count * 2]);
            tensors += 1;
        }
    }
    builder.write(dir.join("consolidated.safetensors")).unwrap();
    std::fs::write(dir.join("params.json"), PARAMS).unwrap();
    (tensors, parameters)
}

fn moe() -> Command {
    Command::new(env!("CARGO_BIN_EXE_moe"))
}

#[test]
fn inspect_prints_text_and_json() {
    let dir = TempDir::new("moe-cli-inspect").unwrap();
    let (tensors, parameters) = write_checkpoint(dir.path());

    let output = moe().arg("inspect").arg(dir.path()).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains(&format!("Tensors      {tensors}")), "{text}");
    assert!(text.contains("consolidated.safetensors"), "{text}");
    assert!(text.contains("mxfp4"), "{text}");
    assert!(text.contains("MoE routed experts"), "{text}");
    assert!(
        text.contains("routed experts, top-2 in 1 sublayers"),
        "{text}"
    );
    assert!(text.contains("Layout       ok"), "{text}");

    let output = moe()
        .arg("inspect")
        .arg(dir.path())
        .arg("--json")
        .output()
        .unwrap();
    assert!(output.status.success());
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["tensors"], tensors);
    assert_eq!(json["parameters"], parameters);
    assert_eq!(json["text_parameters"], parameters);
    assert_eq!(json["files"][0]["name"], "consolidated.safetensors");
    assert_eq!(json["layout_issue_count"], 0);
    assert!(json["open_ms"].as_f64().unwrap() >= 0.0);
    // 4 experts of 2 * 64 * 32 weights at 4.25 bits; top-2 are read per token.
    let experts = json["by_group"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["group"] == "routed_experts")
        .unwrap();
    assert_eq!(experts["parameters"], 4 * 2 * 64 * 32);
    assert_eq!(experts["bytes"], 4 * (2048 + 128));
    assert_eq!(json["per_token"]["expert_bytes"], 2 * (2048 + 128));
    assert_eq!(json["per_token"]["embedding_row_bytes"], 64);
    assert!(json["per_token"]["mtp_step"].is_null());
}

#[test]
fn inspect_reports_layout_deviations() {
    let dir = TempDir::new("moe-cli-deviation").unwrap();
    write_checkpoint(dir.path());
    // A second weight file with a tensor nobody asked for.
    std::fs::rename(
        dir.join("consolidated.safetensors"),
        dir.join("consolidated-00001-of-00002.safetensors"),
    )
    .unwrap();
    SafetensorsBuilder::new()
        .u8("surprise", &[1], &[1])
        .write(dir.join("consolidated-00002-of-00002.safetensors"))
        .unwrap();
    let output = moe().arg("inspect").arg(dir.path()).output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("1 deviation(s)"), "{text}");
    assert!(text.contains("unexpected tensor surprise"), "{text}");
}

#[test]
fn inspect_fails_cleanly_on_bad_input() {
    let dir = TempDir::new("moe-cli-bad").unwrap();

    // Missing directory.
    let output = moe().arg("inspect").arg(dir.join("nope")).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.starts_with("moe: ") && stderr.contains("params.json"),
        "{stderr}"
    );

    // Truncated weight file.
    write_checkpoint(dir.path());
    let path = dir.join("consolidated.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 100]).unwrap();
    let output = moe().arg("inspect").arg(dir.path()).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid safetensors file"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");

    // No subcommand and unknown flags are usage errors.
    assert_eq!(moe().output().unwrap().status.code(), Some(2));
    let output = moe()
        .arg("inspect")
        .arg(dir.path())
        .arg("--nope")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(moe().arg("--version").output().unwrap().status.success());
}
