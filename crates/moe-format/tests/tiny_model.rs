//! Tests against the public tiny checkpoint of the Mistral 5 architecture
//! (`tiny-random/nemochonk-nano-95b-a7b-preview`, 34.6 MB).
//!
//! Set `MOE_TINY_MODEL_DIR` to a directory with its `params.json` and
//! `consolidated.safetensors`. Without the variable the tests skip themselves.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use moe_format::mistral::{
    Group, MistralCheckpoint, Stack, TensorKey, TensorKind, classify, expected_keys, expected_shape,
};
use moe_format::numeric::mxfp4;
use moe_format::safetensors::Dtype;
use moe_format::summary::Summary;
use moe_format::weights::{ScaleKind, WeightFormat};

fn tiny_dir() -> Option<PathBuf> {
    common::env_dir("MOE_TINY_MODEL_DIR")
}

#[test]
fn header_and_params_facts() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let catalog = checkpoint.catalog();
    assert_eq!(catalog.files().len(), 1);
    let file = &catalog.files()[0];
    assert_eq!(file.file_len(), 34_625_436);
    assert_eq!(file.header_len(), 39_488);
    assert_eq!(file.metadata().unwrap()["format"], "pt");
    assert_eq!(catalog.len(), 387);
    assert_eq!(catalog.data_bytes(), 34_585_940);

    // The shipped params.json is the one the unit tests embed.
    let on_disk: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("params.json")).unwrap()).unwrap();
    let embedded: serde_json::Value = serde_json::from_str(common::TINY_PARAMS).unwrap();
    assert_eq!(on_disk, embedded);
    assert_eq!(serde_json::to_value(checkpoint.params()).unwrap(), on_disk);

    let issues = checkpoint.check_layout();
    assert!(issues.is_empty(), "{issues:?}");
}

#[test]
fn every_tensor_is_readable_and_decodes_to_finite_values() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let params = checkpoint.params();

    // Touch every stored byte through the mapping.
    let mut total = 0u64;
    let mut checksum = 0u64;
    for tensor in checkpoint.catalog().iter() {
        assert_eq!(
            tensor.data().len(),
            tensor.shape().iter().product::<usize>() * tensor.dtype().size()
        );
        total += tensor.data().len() as u64;
        checksum = tensor.data().iter().fold(checksum, |sum, &byte| {
            sum.wrapping_mul(31).wrapping_add(byte as u64)
        });
        let Some((_, kind)) = classify(tensor.name()) else {
            panic!("{} is outside the naming scheme", tensor.name());
        };
        match kind {
            TensorKind::Weight => {}
            TensorKind::Mxfp4Scale => assert_eq!(tensor.dtype(), Dtype::U8),
            TensorKind::Fp8Scale => assert_eq!(tensor.dtype(), Dtype::F32),
        }
    }
    assert_eq!(total, 34_585_940);
    assert_ne!(checksum, 0);

    // Decode every weight; shapes must be the ones params.json implies.
    let keys = expected_keys(params);
    let mut formats: BTreeMap<String, usize> = BTreeMap::new();
    let mut decoded_elements = 0usize;
    for key in &keys {
        let view = checkpoint.weight(key).unwrap();
        assert_eq!(
            view.shape(),
            expected_shape(key, params).unwrap(),
            "{}",
            key.name()
        );
        let values = view.decode_f32().unwrap();
        assert_eq!(values.len(), view.num_elements());
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{} has non-finite values",
            key.name()
        );
        // Random initialisation in [-0.02, 0.02]; MXFP4 rounding can exceed it slightly.
        let largest = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            largest <= 0.03,
            "{}: largest magnitude {largest}",
            key.name()
        );
        assert!(largest > 0.0, "{} is all zero", key.name());
        *formats.entry(view.format().label()).or_default() += 1;
        decoded_elements += values.len();
    }
    assert_eq!(
        decoded_elements as u64,
        Summary::new(&checkpoint).parameters
    );
    assert_eq!(formats["mxfp4"], 3 * 16 * 2);
    assert_eq!(formats["f32"], 3);
    assert_eq!(formats["bf16+fp8-scales"], 21);
    assert_eq!(formats["bf16"], 150);
    assert_eq!(formats.len(), 4);
}

#[test]
fn row_access_matches_full_decode() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let dim = checkpoint.params().dim;
    let vocab = checkpoint.params().vocab_size;
    let embedding = checkpoint.weight(&TensorKey::TokenEmbedding).unwrap();
    assert_eq!(embedding.shape(), [vocab, dim]);
    let all = embedding.decode_f32().unwrap();
    let mut rows = vec![0f32; 3 * dim];
    for first in [0, 1, 4711, vocab - 3] {
        embedding.decode_rows_into(first, 3, &mut rows).unwrap();
        assert_eq!(rows, all[first * dim..(first + 3) * dim]);
    }
}

#[test]
fn mxfp4_experts_have_the_documented_layout() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let params = checkpoint.params();
    let (hidden, latent) = (params.moe.expert_hidden_dim, params.moe.expert_latent_dim);
    let mut scale_codes: BTreeMap<u8, usize> = BTreeMap::new();
    let mut code_counts = [0usize; 16];
    let mut stacks = 0;
    let layers: Vec<(Stack, usize)> = checkpoint
        .plan()
        .moe_layers()
        .map(|layer| (Stack::Main, layer))
        .chain([(Stack::Mtp, 0)])
        .collect();
    for (stack, layer) in layers {
        let experts = checkpoint.expert_stack(stack, layer).unwrap();
        assert_eq!(experts.len(), params.moe.num_experts);
        stacks += 1;
        for (w1, w2) in experts.w1.iter().zip(&experts.w2) {
            assert_eq!(w1.format(), WeightFormat::Mxfp4);
            assert_eq!(w1.shape(), [hidden, latent]);
            assert_eq!(w1.stored_shape(), [hidden, latent / 2]);
            assert_eq!(w2.shape(), [latent, hidden]);
            assert_eq!(w2.stored_shape(), [latent, hidden / 2]);
            for view in [w1, w2] {
                let scales = view.scales().unwrap();
                assert_eq!(scales.kind(), ScaleKind::E8m0);
                assert_eq!(scales.block(), mxfp4::BLOCK);
                let mut scale_shape = view.shape().to_vec();
                *scale_shape.last_mut().unwrap() /= mxfp4::BLOCK;
                assert_eq!(scales.shape(), scale_shape);
                assert_eq!(
                    view.raw().len(),
                    mxfp4::BYTES_PER_BLOCK * scales.raw().len()
                );
                for &code in scales.raw() {
                    *scale_codes.entry(code).or_default() += 1;
                }
                let blocks = view.raw().as_chunks::<{ mxfp4::BYTES_PER_BLOCK }>().0;
                for (block, bytes) in blocks.iter().enumerate() {
                    let mut largest = 0u8;
                    for &byte in bytes {
                        let (even, odd) = mxfp4::unpack(byte);
                        code_counts[even as usize] += 1;
                        code_counts[odd as usize] += 1;
                        largest = largest.max(even & 7).max(odd & 7);
                    }
                    // The generator of this checkpoint scales every block so that its largest
                    // magnitude lands in the upper codes. A plausibility check that a block is
                    // 16 consecutive stored bytes; it cannot tell the nibble order.
                    assert!(
                        largest >= 5,
                        "{} block {block}: largest code {largest}",
                        view.name()
                    );
                }
            }
        }
    }
    assert_eq!(stacks, 3);
    // Weights of magnitude up to 0.02 need scales around 2^-8 = 2^(119 - 127).
    assert!(
        scale_codes.keys().all(|code| (117..=120).contains(code)),
        "scale codes {scale_codes:?}"
    );
    // Both signs and all non-zero magnitudes occur. (Exact zeros are not expected: the generator
    // of this checkpoint maps every non-zero value to a non-zero code.)
    assert!(
        (1..8).chain(9..16).all(|code| code_counts[code] > 0),
        "{code_counts:?}"
    );
    eprintln!("tiny checkpoint: E2M1 code counts {code_counts:?}, scale codes {scale_codes:?}");
}

#[test]
fn fp8_scales_describe_blocks_of_32_along_the_last_axis() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let params = checkpoint.params();
    let mut checked_blocks = 0usize;
    let mut off_grid = 0usize;
    let mut elements = 0usize;
    for key in expected_keys(params) {
        let view = checkpoint.weight(&key).unwrap();
        let WeightFormat::Bf16Fp8Grid { block } = view.format() else {
            continue;
        };
        assert_eq!(block, params.quantization.block_size_in, "{}", key.name());
        let scales = view.scales().unwrap();
        assert_eq!(scales.kind(), ScaleKind::F32);
        let mut scale_shape = view.shape().to_vec();
        *scale_shape.last_mut().unwrap() /= block;
        assert_eq!(scales.shape(), scale_shape);

        // The tiny checkpoint derives each scale from the largest magnitude of its block:
        // scale = 2^round(log2(max / 448)). Check that relation block by block; it only holds if
        // blocks are 32 consecutive elements of a row, in row-major order.
        let values = view.decode_f32().unwrap();
        let scale_values = scales.decode_f32();
        for (chunk, &scale) in values.chunks_exact(block).zip(&scale_values) {
            assert!(scale > 0.0 && scale.is_finite());
            let exponent = (scale as f64).log2();
            assert_eq!(
                exponent,
                exponent.round(),
                "scale {scale} is not a power of two"
            );
            let largest = chunk.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            let ideal = (largest / 448.0).log2();
            assert!(
                (ideal - exponent).abs() <= 0.5 + 1e-4,
                "{}: block maximum {largest} does not fit scale 2^{exponent}",
                key.name()
            );
            checked_blocks += 1;
        }

        // Conversion to FP8 codes runs; the random BF16 values of this checkpoint are not on the
        // grid, so it is lossy here.
        let converted = view.to_fp8().unwrap();
        assert_eq!(converted.codes.len(), values.len());
        assert_eq!(converted.scales.len(), scale_values.len());
        off_grid += converted.off_grid;
        elements += values.len();
    }
    assert_eq!(elements, 153_600);
    assert_eq!(checked_blocks, 153_600 / 32);
    eprintln!("tiny checkpoint: {off_grid} of {elements} FP8-grid weights are off the grid");
}

#[test]
fn statistics() {
    let Some(dir) = tiny_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let summary = Summary::new(&checkpoint);
    assert_eq!(summary.tensors, 387);
    assert_eq!(summary.data_bytes, 34_585_940);
    assert_eq!(summary.parameters, 17_427_706);
    assert_eq!(summary.layout_issue_count, 0);
    let group = |g: Group| summary.group(g).unwrap();
    // 16 experts of 2 * 64 * 32 weights in 2 trunk sublayers, 4.25 bits per weight.
    assert_eq!(group(Group::RoutedExperts).parameters, 2 * 16 * 4096);
    assert_eq!(group(Group::RoutedExperts).bytes, 2 * 16 * (2048 + 128));
    assert_eq!(group(Group::MtpExperts).parameters, 16 * 4096);
    assert_eq!(group(Group::Embedding).bytes, 262_144 * 32 * 2);
    assert_eq!(group(Group::OutputHead).bytes, 262_144 * 32 * 2);
    assert_eq!(summary.per_token.expert_bytes, 2 * 10 * (2048 + 128));
    assert_eq!(summary.per_token.embedding_row_bytes, 64);
    assert_eq!(summary.per_token.moe_layers, 2);
    assert_eq!(
        summary.by_group.iter().map(|g| g.bytes).sum::<u64>(),
        summary.data_bytes
    );
}
