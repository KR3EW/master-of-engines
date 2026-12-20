//! A complete synthetic checkpoint: layout check, weight views, decoding and statistics.
//!
//! The checkpoint is generated from `params.json` of the tiny public model (with a smaller
//! vocabulary) and uses the stored formats of the real layout, so these tests exercise the same
//! code paths as a real checkpoint without needing one.

mod common;

use common::{Entry, mini_params_json, synthetic_entries, write_checkpoint};
use moe_format::error::Error;
use moe_format::mistral::{
    ExpertProj, Group, LayerPart, LayoutIssue, MistralCheckpoint, Stack, TensorKey, classify,
    expected_keys, expected_shape,
};
use moe_format::numeric::{e8m0, fp8, mxfp4};
use moe_format::params::ModelParams;
use moe_format::safetensors::Dtype;
use moe_format::summary::Summary;
use moe_format::testing::TempDir;
use moe_format::weights::{ScaleKind, WeightFormat, WeightView};

fn open_synthetic(shards: usize) -> (TempDir, MistralCheckpoint, Vec<(String, Vec<f32>)>) {
    let json = mini_params_json();
    let params = ModelParams::from_json(&json).unwrap();
    let (entries, values) = synthetic_entries(&params);
    let dir = TempDir::new("moe-format-synthetic").unwrap();
    write_checkpoint(dir.path(), &json, &entries, shards);
    let checkpoint = MistralCheckpoint::open(dir.path()).unwrap();
    (dir, checkpoint, values)
}

fn open_modified(
    edit: impl FnOnce(&mut Vec<Entry>),
) -> (TempDir, moe_format::Result<MistralCheckpoint>) {
    let json = mini_params_json();
    let params = ModelParams::from_json(&json).unwrap();
    let (mut entries, _) = synthetic_entries(&params);
    edit(&mut entries);
    let dir = TempDir::new("moe-format-modified").unwrap();
    write_checkpoint(dir.path(), &json, &entries, 1);
    let checkpoint = MistralCheckpoint::open(dir.path());
    (dir, checkpoint)
}

#[test]
fn synthetic_checkpoint_matches_its_params() {
    for shards in [1, 3] {
        let (_dir, checkpoint, values) = open_synthetic(shards);
        assert_eq!(checkpoint.catalog().files().len(), shards);
        let issues = checkpoint.check_layout();
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!(checkpoint.plan().blocks().len(), 5);

        // Every stored tensor has a place in the naming scheme and names round-trip.
        for tensor in checkpoint.catalog().iter() {
            let Some((key, _)) = classify(tensor.name()) else {
                panic!("{} is outside the naming scheme", tensor.name());
            };
            assert!(checkpoint.contains(&key));
        }
        // Every weight decodes to exactly the generated values.
        assert_eq!(values.len(), expected_keys(checkpoint.params()).len());
        for (name, expected) in &values {
            let view = checkpoint.weight_by_name(name).unwrap();
            let decoded = view.decode_f32().unwrap();
            assert_eq!(decoded.len(), expected.len(), "{name}");
            for (a, b) in decoded.iter().zip(expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "{name}");
            }
            let key = TensorKey::parse(name).unwrap();
            assert_eq!(
                view.shape(),
                expected_shape(&key, checkpoint.params()).unwrap()
            );
            assert_eq!(view.num_elements(), expected.len());
        }
    }
}

#[test]
fn weight_views_by_role() {
    let (_dir, checkpoint, _) = open_synthetic(1);
    let params = checkpoint.params();
    let (dim, experts) = (params.dim, params.moe.num_experts);

    // Plain BF16.
    let embedding = checkpoint.weight(&TensorKey::TokenEmbedding).unwrap();
    assert_eq!(embedding.format(), WeightFormat::Bf16);
    assert_eq!(embedding.shape(), [params.vocab_size, dim]);
    assert_eq!(embedding.stored_dtype(), Dtype::Bf16);
    assert!(embedding.scales().is_none());
    assert_eq!(embedding.raw().len(), params.vocab_size * dim * 2);
    assert_eq!(embedding.stored_bytes(), embedding.raw().len());
    assert_eq!(embedding.name(), "tok_embeddings.weight");

    // Rows.
    let all = embedding.decode_f32().unwrap();
    let mut rows = vec![0f32; 2 * dim];
    embedding.decode_rows_into(5, 2, &mut rows).unwrap();
    assert_eq!(rows, all[5 * dim..7 * dim]);
    embedding
        .decode_rows_into(params.vocab_size - 2, 2, &mut rows)
        .unwrap();
    assert_eq!(rows, all[(params.vocab_size - 2) * dim..]);
    assert!(
        embedding
            .decode_rows_into(params.vocab_size - 1, 2, &mut rows)
            .is_err()
    );
    assert!(
        embedding
            .decode_rows_into(usize::MAX, 2, &mut rows)
            .is_err()
    );
    assert!(embedding.decode_rows_into(0, 2, &mut rows[..dim]).is_err());
    embedding.decode_rows_into(3, 0, &mut []).unwrap();
    let mut wrong = vec![0f32; all.len() - 1];
    assert!(embedding.decode_f32_into(&mut wrong).is_err());

    // F32.
    let moe_layer = checkpoint.plan().moe_layers().next().unwrap();
    let bias = checkpoint.layer(moe_layer, LayerPart::RouterBias).unwrap();
    assert_eq!(
        (bias.format(), bias.shape()),
        (WeightFormat::F32, &[experts][..])
    );
    assert_eq!(bias.decode_f32().unwrap().len(), experts);

    // BF16 on an FP8 grid.
    let shared = checkpoint
        .layer(moe_layer, LayerPart::SharedExpertW1)
        .unwrap();
    assert_eq!(shared.format(), WeightFormat::Bf16Fp8Grid { block: 32 });
    assert_eq!(shared.shape(), [params.moe.expert_hidden_dim, dim]);
    let scales = shared.scales().unwrap();
    assert_eq!((scales.kind(), scales.block()), (ScaleKind::F32, 32));
    assert_eq!(scales.shape(), [params.moe.expert_hidden_dim, dim / 32]);
    assert_eq!(
        scales.name(),
        format!("layers.{moe_layer}.shared_experts.w1.qscale_weight")
    );
    assert_eq!(
        shared.stored_bytes(),
        shared.raw().len() + scales.raw().len()
    );
    let fp8_weights = shared.to_fp8().unwrap();
    assert_eq!(fp8_weights.off_grid, 0);
    assert_eq!(fp8_weights.block, 32);
    assert_eq!(fp8_weights.codes.len(), shared.num_elements());
    assert_eq!(fp8_weights.scales.len(), shared.num_elements() / 32);
    // Codes and E8M0 scales reproduce the stored values bit for bit.
    let stored = shared.decode_f32().unwrap();
    let scale_values: Vec<f32> = fp8_weights
        .scales
        .iter()
        .map(|&s| e8m0::to_f32(s))
        .collect();
    assert_eq!(scale_values, scales.decode_f32());
    let mut back = vec![0f32; stored.len()];
    fp8::decode_blocks(&fp8_weights.codes, &scale_values, 32, &mut back).unwrap();
    for (a, b) in stored.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(embedding.to_fp8().is_err());

    // Packed MXFP4.
    let w1 = checkpoint
        .expert(Stack::Main, moe_layer, 3, ExpertProj::W1)
        .unwrap();
    let (hidden, latent) = (params.moe.expert_hidden_dim, params.moe.expert_latent_dim);
    assert_eq!(w1.format(), WeightFormat::Mxfp4);
    assert_eq!(w1.shape(), [hidden, latent]);
    assert_eq!(w1.stored_shape(), [hidden, latent / 2]);
    assert_eq!(w1.stored_dtype(), Dtype::U8);
    assert_eq!(w1.num_elements(), hidden * latent);
    let scales = w1.scales().unwrap();
    assert_eq!((scales.kind(), scales.block()), (ScaleKind::E8m0, 32));
    assert_eq!(scales.shape(), [hidden, latent / 32]);
    assert_eq!(w1.raw().len(), 16 * scales.raw().len());
    // Decoding by hand from the raw bytes gives the same as the view.
    let decoded = w1.decode_f32().unwrap();
    for (index, value) in decoded.iter().enumerate() {
        let byte = w1.raw()[index / 2];
        let code = if index % 2 == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        let by_hand = mxfp4::E2M1_VALUES[code as usize] * e8m0::to_f32(scales.raw()[index / 32]);
        assert_eq!(value.to_bits(), by_hand.to_bits(), "element {index}");
    }
    let mut row = vec![0f32; latent];
    w1.decode_rows_into(hidden - 1, 1, &mut row).unwrap();
    assert_eq!(row, decoded[(hidden - 1) * latent..]);
    assert!(w1.to_fp8().is_err());

    let stack = checkpoint.expert_stack(Stack::Main, moe_layer).unwrap();
    assert_eq!(stack.len(), experts);
    assert!(!stack.is_empty());
    assert_eq!(stack.w1[3].name(), w1.name());
    assert_eq!(stack.w2[experts - 1].shape(), [latent, hidden]);
    assert_eq!(
        checkpoint.expert_stack(Stack::Mtp, 0).unwrap().len(),
        experts
    );
    // Sublayer 0 has no experts.
    assert!(matches!(
        checkpoint.expert_stack(Stack::Main, 0),
        Err(Error::TensorNotFound { .. })
    ));
    assert!(checkpoint.weight_by_name("no.such.tensor").is_err());
    assert!(!checkpoint.contains(&TensorKey::layer(0, LayerPart::RouterGate)));
}

#[test]
fn summary_of_the_synthetic_checkpoint() {
    let (_dir, checkpoint, values) = open_synthetic(2);
    let params = checkpoint.params();
    let summary = Summary::new(&checkpoint);

    assert_eq!(summary.files.len(), 2);
    assert_eq!(summary.tensors, checkpoint.catalog().len());
    assert_eq!(
        summary.data_bytes,
        summary.files.iter().map(|f| f.data_bytes).sum::<u64>()
    );
    assert_eq!(
        summary.file_bytes,
        summary.files.iter().map(|f| f.file_bytes).sum::<u64>()
    );
    assert_eq!(summary.layout_issue_count, 0);
    assert!(summary.layout_issues.is_empty());

    // Parameters: the generated values, counted independently.
    let total: u64 = values.iter().map(|(_, v)| v.len() as u64).sum();
    assert_eq!(summary.parameters, total);
    assert_eq!(
        summary.by_group.iter().map(|g| g.parameters).sum::<u64>(),
        total
    );
    assert_eq!(
        summary.by_format.iter().map(|f| f.parameters).sum::<u64>(),
        total
    );
    assert_eq!(
        summary.by_group.iter().map(|g| g.bytes).sum::<u64>(),
        summary.data_bytes
    );
    assert_eq!(
        summary
            .by_format
            .iter()
            .map(|f| f.weight_bytes + f.scale_bytes)
            .sum::<u64>(),
        summary.data_bytes
    );
    assert_eq!(
        summary.by_dtype.iter().map(|d| d.bytes).sum::<u64>(),
        summary.data_bytes
    );
    assert_eq!(
        summary.by_group.iter().map(|g| g.tensors).sum::<usize>(),
        summary.tensors
    );
    assert_eq!(
        summary.by_format.iter().map(|f| f.tensors).sum::<usize>(),
        summary.tensors
    );
    assert_eq!(
        summary.by_dtype.iter().map(|d| d.tensors).sum::<usize>(),
        summary.tensors
    );
    assert!(summary.group(Group::Unknown).is_none());

    // Routed experts: 2 MoE sublayers in the trunk, 16 experts each.
    let (hidden, latent) = (
        params.moe.expert_hidden_dim as u64,
        params.moe.expert_latent_dim as u64,
    );
    let one_expert_parameters = 2 * hidden * latent;
    let one_expert_bytes = one_expert_parameters / 2 + one_expert_parameters / 32;
    let experts = summary.group(Group::RoutedExperts).unwrap();
    assert_eq!(experts.parameters, 2 * 16 * one_expert_parameters);
    assert_eq!(experts.bytes, 2 * 16 * one_expert_bytes);
    assert_eq!(experts.scale_bytes, 2 * 16 * one_expert_parameters / 32);
    assert_eq!(experts.tensors, 2 * 16 * 4);
    let mtp_experts = summary.group(Group::MtpExperts).unwrap();
    assert_eq!(mtp_experts.parameters, 16 * one_expert_parameters);

    let mxfp4 = summary
        .by_format
        .iter()
        .find(|f| f.format == "mxfp4")
        .unwrap();
    assert_eq!(mxfp4.parameters, 3 * 16 * one_expert_parameters);
    assert_eq!(mxfp4.weight_bytes, mxfp4.parameters / 2);
    assert_eq!(mxfp4.scale_bytes, mxfp4.parameters / 32);
    let grid = summary
        .by_format
        .iter()
        .find(|f| f.format == "bf16+fp8-scales")
        .unwrap();
    assert_eq!(grid.weight_bytes, grid.parameters * 2);
    assert_eq!(grid.scale_bytes, grid.parameters / 32 * 4);
    let f32_format = summary
        .by_format
        .iter()
        .find(|f| f.format == "f32")
        .unwrap();
    assert_eq!(f32_format.parameters, 3 * 16); // router biases of 2 trunk sublayers and MTP

    let dim = params.dim as u64;
    let vocab = params.vocab_size as u64;
    assert_eq!(
        summary.group(Group::Embedding).unwrap().parameters,
        vocab * dim
    );
    assert_eq!(
        summary.group(Group::OutputHead).unwrap().bytes,
        vocab * dim * 2
    );
    assert!(summary.text_parameters < summary.parameters);

    // Bytes per token.
    let per_token = &summary.per_token;
    assert_eq!(per_token.experts_per_token, 10);
    assert_eq!(per_token.moe_layers, 2);
    assert_eq!(per_token.expert_bytes, 2 * 10 * one_expert_bytes);
    assert_eq!(per_token.head_bytes, vocab * dim * 2);
    assert_eq!(per_token.embedding_row_bytes, dim * 2);
    let dense_groups = [
        Group::GdpMixer,
        Group::SparseAttention,
        Group::DenseFfn,
        Group::MoeRouter,
        Group::SharedExperts,
        Group::NormsResidual,
    ];
    let trunk: u64 = dense_groups
        .iter()
        .map(|g| summary.group(*g).unwrap().weight_bytes)
        .sum();
    let trunk_scales: u64 = dense_groups
        .iter()
        .map(|g| summary.group(*g).unwrap().scale_bytes)
        .sum();
    let trunk_parameters: u64 = dense_groups
        .iter()
        .map(|g| summary.group(*g).unwrap().parameters)
        .sum();
    assert_eq!(per_token.trunk_bytes, trunk);
    assert_eq!(per_token.trunk_scale_bytes, trunk_scales);
    assert_eq!(
        per_token.total_bytes,
        per_token.expert_bytes + trunk + per_token.head_bytes + per_token.embedding_row_bytes
    );
    assert_eq!(
        per_token.parameters_read,
        trunk_parameters + vocab * dim + 2 * 10 * one_expert_parameters
    );
    // FP8 variant: every weight with scales shrinks from 2 bytes to 1 byte plus 1/32 byte.
    let trunk_grid_parameters = trunk_scales / 4 * 32;
    assert_eq!(
        per_token.trunk_bytes_fp8,
        trunk - 2 * trunk_grid_parameters + trunk_grid_parameters + trunk_grid_parameters / 32
    );
    assert_eq!(
        per_token.total_bytes_fp8,
        per_token.total_bytes - trunk + per_token.trunk_bytes_fp8
    );
    let mtp = per_token.mtp_step.as_ref().unwrap();
    assert_eq!(mtp.expert_bytes, 10 * one_expert_bytes);
    assert_eq!(
        mtp.dense_bytes,
        summary.group(Group::MtpDense).unwrap().weight_bytes
    );
    assert_eq!(
        mtp.total_bytes,
        mtp.dense_bytes + mtp.expert_bytes + mtp.head_bytes
    );

    // The summary serialises to JSON.
    let json = serde_json::to_value(&summary).unwrap();
    assert_eq!(json["tensors"], summary.tensors);
    assert_eq!(json["by_group"][0]["group"], "embedding");
    assert_eq!(json["by_dtype"][0]["dtype"], "U8");
    assert_eq!(json["per_token"]["experts_per_token"], 10);
}

fn remove(entries: &mut Vec<Entry>, name: &str) -> Entry {
    let position = entries.iter().position(|e| e.name == name).expect(name);
    entries.remove(position)
}

#[test]
fn layout_deviations_are_reported() {
    // A missing weight.
    let (_dir, checkpoint) = open_modified(|entries| {
        remove(entries, "layers.0.attention.wq.weight");
    });
    assert_eq!(
        checkpoint.unwrap().check_layout(),
        [LayoutIssue::Missing {
            name: "layers.0.attention.wq.weight".into()
        }]
    );

    // Tensors outside the scheme, and a known name on the wrong sublayer.
    let (_dir, checkpoint) = open_modified(|entries| {
        entries.push(Entry {
            name: "mystery".into(),
            dtype: Dtype::U8,
            shape: vec![1],
            bytes: vec![0],
        });
        entries.push(Entry {
            name: "layers.1.gate.weight".into(),
            dtype: Dtype::Bf16,
            shape: vec![1],
            bytes: vec![0, 0],
        });
    });
    let checkpoint = checkpoint.unwrap();
    // Reported in the order of the file header, which the test writer sorts by name.
    assert_eq!(
        checkpoint.check_layout(),
        [
            LayoutIssue::Unexpected {
                name: "layers.1.gate.weight".into()
            },
            LayoutIssue::Unexpected {
                name: "mystery".into()
            },
        ]
    );
    let summary = Summary::new(&checkpoint);
    assert_eq!(summary.layout_issue_count, 2);
    assert_eq!(summary.group(Group::Unknown).unwrap().tensors, 1);
    assert_eq!(summary.layout_issues[1], "unexpected tensor mystery");

    // A scale tensor whose weight is gone.
    let (_dir, checkpoint) = open_modified(|entries| {
        remove(entries, "layers.3.experts.0.w1.weight");
    });
    let issues = checkpoint.unwrap().check_layout();
    assert_eq!(
        issues,
        [
            LayoutIssue::Missing {
                name: "layers.3.experts.0.w1.weight".into()
            },
            LayoutIssue::OrphanScale {
                name: "layers.3.experts.0.w1.weight_scale".into()
            },
        ]
    );
    assert!(issues[1].to_string().contains("has no weight"));

    // An expert without its scales is not MXFP4.
    let (_dir, checkpoint) = open_modified(|entries| {
        remove(entries, "layers.3.experts.1.w2.weight_scale");
    });
    let issues = checkpoint.unwrap().check_layout();
    assert!(issues.contains(&LayoutIssue::ExpertFormat {
        name: "layers.3.experts.1.w2.weight".into(),
        found: "raw-u8".into()
    }));
    // Without scales the stored (packed) shape counts, which is not the logical shape.
    assert!(issues.iter().any(
        |i| matches!(i, LayoutIssue::Shape { name, .. } if name == "layers.3.experts.1.w2.weight")
    ));

    // A wrong shape.
    let (_dir, checkpoint) = open_modified(|entries| {
        let norm = entries
            .iter_mut()
            .find(|e| e.name == "norm.weight")
            .unwrap();
        norm.shape = vec![2, 16];
    });
    assert_eq!(
        checkpoint.unwrap().check_layout(),
        [LayoutIssue::Shape {
            name: "norm.weight".into(),
            found: vec![2, 16],
            expected: vec![32]
        }]
    );

    // Scales that do not fit their weight.
    let (_dir, checkpoint) = open_modified(|entries| {
        let scale = entries
            .iter_mut()
            .find(|e| e.name == "layers.1.ffn.ffn.w2.qscale_weight")
            .unwrap();
        // [32, 2] F32 becomes [1, 64] F32: same bytes, wrong leading dimension.
        scale.shape = vec![1, 64];
    });
    let checkpoint = checkpoint.unwrap();
    let issues = checkpoint.check_layout();
    assert!(
        matches!(&issues[..], [LayoutIssue::BadWeight { name, .. }] if name == "layers.1.ffn.ffn.w2.weight"),
        "{issues:?}"
    );
    assert!(matches!(
        checkpoint.layer(1, LayerPart::DenseFfnW2),
        Err(Error::Weight { .. })
    ));
    // The statistics still count the tensor.
    assert_eq!(
        Summary::new(&checkpoint).tensors,
        checkpoint.catalog().len()
    );

    // A block size other than the one in params.json.
    let (_dir, checkpoint) = open_modified(|entries| {
        let scale = entries
            .iter_mut()
            .find(|e| e.name == "layers.1.ffn.ffn.w2.qscale_weight")
            .unwrap();
        // One scale per 64 columns instead of per 32.
        scale.shape = vec![32, 1];
        scale.bytes.truncate(32 * 4);
    });
    assert_eq!(
        checkpoint.unwrap().check_layout(),
        [LayoutIssue::BlockSize {
            name: "layers.1.ffn.ffn.w2.weight".into(),
            found: 64,
            expected: 32
        }]
    );
}

#[test]
fn weight_view_rejects_mismatched_companions() {
    use moe_format::catalog::Catalog;
    use moe_format::testing::SafetensorsBuilder;
    let dir = TempDir::new("moe-format-weights").unwrap();
    let path = dir.join("w.safetensors");
    let mut builder = SafetensorsBuilder::new();
    builder
        // Both kinds of scales at once.
        .u8("both.weight", &[1, 16], &[0; 16])
        .u8("both.weight_scale", &[1, 1], &[127])
        .f32("both.qscale_weight", &[1, 1], &[1.0])
        // MXFP4 with the wrong dtype.
        .bf16_bits("dtype.weight", &[1, 16], &[0; 16])
        .u8("dtype.weight_scale", &[1, 1], &[127])
        // MXFP4 with the wrong ratio.
        .u8("ratio.weight", &[1, 16], &[0; 16])
        .u8("ratio.weight_scale", &[1, 2], &[127, 127])
        // MXFP4 with the wrong rank.
        .u8("rank.weight", &[2, 16], &[0; 32])
        .u8("rank.weight_scale", &[2], &[127, 127])
        // FP8 grid on an F32 weight.
        .f32("grid.weight", &[1, 2], &[0.0, 0.0])
        .f32("grid.qscale_weight", &[1, 1], &[1.0])
        // FP8 grid that does not divide.
        .bf16_bits("divide.weight", &[1, 3], &[0; 3])
        .f32("divide.qscale_weight", &[1, 2], &[1.0, 1.0])
        // FP8 grid with scales that are not powers of two.
        .bf16_bits("pow.weight", &[1, 2], &[0x3F80, 0x3F80])
        .f32("pow.qscale_weight", &[1, 1], &[3.0])
        // Fine: 1-D MXFP4 and an off-grid FP8 weight.
        .u8("flat.weight", &[16], &[0x21; 16])
        .u8("flat.weight_scale", &[1], &[128])
        .bf16_bits("off.weight", &[1, 2], &[0x3F80, 0x3F81])
        .f32("off.qscale_weight", &[1, 1], &[0.125])
        // Other dtypes have raw access only.
        .tensor("ints", Dtype::I32, &[2], vec![0u8; 8])
        .tensor(
            "half.weight",
            Dtype::F16,
            &[2],
            vec![0x00, 0x3C, 0x00, 0xC0],
        );
    builder.write(&path).unwrap();
    let catalog = Catalog::open(&[&path]).unwrap();

    for name in ["both", "dtype", "ratio", "rank", "grid", "divide"] {
        let error = WeightView::new(&catalog, &format!("{name}.weight")).unwrap_err();
        assert!(matches!(error, Error::Weight { .. }), "{name}: {error}");
        assert!(error.to_string().contains(name));
    }
    let pow = WeightView::new(&catalog, "pow.weight").unwrap();
    assert!(matches!(pow.to_fp8(), Err(Error::Format(_))));

    let flat = WeightView::new(&catalog, "flat.weight").unwrap();
    assert_eq!(
        (flat.format(), flat.shape()),
        (WeightFormat::Mxfp4, &[32][..])
    );
    // 0x21: even element code 1 (0.5), odd element code 2 (1.0); scale 2.
    assert_eq!(flat.decode_f32().unwrap()[..4], [1.0, 2.0, 1.0, 2.0]);
    let mut out = [0f32; 1];
    assert!(flat.decode_rows_into(0, 1, &mut out).is_err());

    let off = WeightView::new(&catalog, "off.weight").unwrap();
    assert_eq!(off.format(), WeightFormat::Bf16Fp8Grid { block: 2 });
    let converted = off.to_fp8().unwrap();
    // 1.0 / 0.125 = 8 is on the grid; (1 + 1/128) / 0.125 is not.
    assert_eq!(converted.off_grid, 1);
    assert_eq!(converted.codes, [0x50, 0x50]);
    assert_eq!(converted.scales, [124]);

    let ints = WeightView::new(&catalog, "ints").unwrap();
    assert_eq!(ints.format(), WeightFormat::Other(Dtype::I32));
    assert_eq!(ints.format().label(), "raw-i32");
    assert_eq!(ints.raw().len(), 8);
    assert!(matches!(ints.decode_f32(), Err(Error::Weight { .. })));
    let half = WeightView::new(&catalog, "half.weight").unwrap();
    assert_eq!(half.format(), WeightFormat::F16);
    assert_eq!(half.decode_f32().unwrap(), [1.0, -2.0]);
    assert!(matches!(
        WeightView::new(&catalog, "nope"),
        Err(Error::TensorNotFound { .. })
    ));
}

#[test]
fn opening_a_directory_reports_what_is_missing() {
    let dir = TempDir::new("moe-format-open").unwrap();
    // No params.json.
    let error = MistralCheckpoint::open(dir.path()).unwrap_err();
    assert!(matches!(error, Error::Io { .. }));
    assert!(error.to_string().contains("params.json"));
    // params.json but no weights.
    std::fs::write(dir.join("params.json"), mini_params_json()).unwrap();
    let error = MistralCheckpoint::open(dir.path()).unwrap_err();
    assert!(matches!(error, Error::Layout { .. }), "{error}");
    // Broken params.json.
    std::fs::write(dir.join("params.json"), "{\"dim\": 1}").unwrap();
    let error = MistralCheckpoint::open(dir.path()).unwrap_err();
    assert!(matches!(error, Error::Params { .. }));
    assert!(error.to_string().contains("missing field"));
}
