//! Binding the tiny checkpoint: every tensor is found and checked before anything is computed,
//! and a checkpoint that does not fit its `params.json` is refused with the tensor named.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips itself without it.

use std::path::{Path, PathBuf};

use moe_core::weights::{FfnWeights, MixerWeights};
use moe_core::{Error, ModelDesc, ModelWeights, SublayerKind};
use moe_format::MistralCheckpoint;

fn tiny_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

/// A copy of the tiny checkpoint whose `params.json` has one text replaced.
fn variant(tiny: &Path, tag: &str, from: &str, to: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bind-{tag}"));
    std::fs::create_dir_all(&dir).expect("create directory");
    let params = std::fs::read_to_string(tiny.join("params.json")).expect("params.json");
    let changed = params.replace(from, to);
    assert_ne!(params, changed, "{from} not found in params.json");
    std::fs::write(dir.join("params.json"), changed).expect("write params.json");
    let weights = dir.join("consolidated.safetensors");
    if !weights.exists() {
        let source = tiny.join("consolidated.safetensors");
        // A link is enough and saves 35 MB per variant; copy where links are not available.
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&source, &weights).is_ok();
        #[cfg(not(unix))]
        let linked = false;
        if !linked {
            std::fs::copy(&source, &weights).expect("copy weights");
        }
    }
    dir
}

fn bind_error(dir: &Path) -> Error {
    let checkpoint = MistralCheckpoint::open(dir).expect("open");
    let desc = match ModelDesc::from_params(checkpoint.params()) {
        Ok(desc) => desc,
        Err(error) => return error,
    };
    match ModelWeights::bind(&checkpoint, &desc) {
        Ok(_) => panic!("{} was accepted", dir.display()),
        Err(error) => error,
    }
}

#[test]
fn tiny_checkpoint_binds() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).expect("open");
    let desc = ModelDesc::from_params(checkpoint.params()).expect("description");
    assert_eq!(desc.sublayers.len(), 9);
    let weights = ModelWeights::bind(&checkpoint, &desc).expect("bind");
    assert_eq!(weights.blocks.len(), 5);
    assert_eq!(weights.embedding.shape(), [desc.vocab, desc.dim]);
    let kinds: Vec<(bool, Option<bool>)> = weights
        .blocks
        .iter()
        .map(|block| {
            (
                matches!(block.mixer, MixerWeights::Gdp(_)),
                block
                    .ffn
                    .as_ref()
                    .map(|(_, _, ffn)| matches!(ffn, FfnWeights::Moe(_))),
            )
        })
        .collect();
    // M- M *E ME M-
    assert_eq!(
        kinds,
        [
            (true, Some(false)),
            (true, None),
            (false, Some(true)),
            (true, Some(true)),
            (true, Some(false))
        ]
    );
    for block in &weights.blocks {
        if let Some((position, _, FfnWeights::Moe(moe))) = &block.ffn {
            assert_eq!(desc.sublayers[*position].kind, SublayerKind::Moe);
            assert_eq!(moe.expert_w1.len(), desc.moe.experts);
            assert_eq!(moe.expert_w1[0].shape(), [desc.moe.hidden, desc.moe.latent]);
            // The MoE tensors live under the index of the mixer in front.
            assert!(
                moe.gate
                    .name()
                    .starts_with(&format!("layers.{}.", position - 1))
            );
        }
    }
    let mtp = weights.mtp.expect("MTP block");
    assert_eq!(mtp.linear.shape(), [desc.dim, 2 * desc.dim]);
    assert!(mtp.moe.shortcut_read_logit.is_none());
}

#[test]
fn mismatching_checkpoints_are_refused_before_computing() {
    let Some(tiny) = tiny_dir() else { return };
    // (tag, replacement in params.json, tensor the error must name)
    let cases = [
        (
            "ffn",
            "\"hidden_dim\": 64",
            "\"hidden_dim\": 96",
            "layers.1.ffn.ffn.w1.weight",
        ),
        (
            "heads",
            "\"n_heads\": 2,\n  \"n_kv",
            "\"n_heads\": 3,\n  \"n_kv",
            "layers.3.attention.wq.weight",
        ),
        (
            "gdp",
            "\"qk_head_dim\": 128",
            "\"qk_head_dim\": 64",
            "layers.0.attention.wq.weight",
        ),
        (
            "kernel",
            "\"conv_kernel_size\": 4",
            "\"conv_kernel_size\": 3",
            "layers.0.attention.q_conv1d.weight",
        ),
        (
            "latent",
            "\"expert_latent_dim\": 32",
            "\"expert_latent_dim\": 64",
            "layers.3.experts.0.w1.weight",
        ),
        (
            "streams",
            "\"num_residuals\": 3",
            "\"num_residuals\": 4",
            "layers.1.ffn_connection.reader.read_logit",
        ),
    ];
    for (tag, from, to, tensor) in cases {
        let dir = variant(&tiny, tag, from, to);
        match bind_error(&dir) {
            Error::Shape {
                name,
                expected,
                found,
            } => {
                assert_eq!(name, tensor, "{tag}");
                assert_ne!(expected, found, "{tag}");
            }
            other => panic!("{tag}: expected a shape error, got {other}"),
        }
    }
    // More experts than the file holds: a missing tensor.
    let dir = variant(
        &tiny,
        "experts",
        "\"num_experts\": 16",
        "\"num_experts\": 17",
    );
    let error = bind_error(&dir);
    assert!(
        matches!(&error, Error::Shape { .. } | Error::Format(_)),
        "{error}"
    );
    // A setting outside the specification is refused by the description already.
    let dir = variant(&tiny, "ffn-type", "\"squared_relu\"", "\"swiglu\"");
    assert!(matches!(bind_error(&dir), Error::Unsupported { .. }));
}
