//! Tests against the headers of the published Mistral 5 Nano checkpoint
//! (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB), without its weights.
//!
//! Create header-only placeholders with
//!
//! ```text
//! cargo run -p moe-format --example header_placeholders -- --out /path/to/placeholders
//! ```
//!
//! and set `MOE_NANO_HEADERS_DIR` to that directory. Without the variable the tests skip
//! themselves. The expected numbers were taken from the headers as published on 2026-12-18
//! (revision `8b1fcd46`) and cross-checked with an independent script.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use moe_format::mistral::{
    ExpertProj, Group, LayerPart, MistralCheckpoint, Stack, TensorKey, TensorKind, classify,
    expected_keys,
};
use moe_format::safetensors::Dtype;
use moe_format::summary::Summary;
use moe_format::weights::{WeightFormat, WeightView};

fn headers_dir() -> Option<PathBuf> {
    common::env_dir("MOE_NANO_HEADERS_DIR")
}

#[test]
fn catalog_totals() {
    let Some(dir) = headers_dir() else { return };
    let start = std::time::Instant::now();
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    eprintln!("opened in {:?}", start.elapsed());
    let catalog = checkpoint.catalog();

    assert_eq!(catalog.len(), 60_861);
    assert_eq!(catalog.data_bytes(), 63_283_851_710);
    let files: Vec<(u64, u64, usize)> = catalog
        .files()
        .iter()
        .map(|f| (f.file_len(), f.header_len(), f.tensors().len()))
        .collect();
    assert_eq!(
        files,
        [
            (19_998_636_842, 2_132_120, 19_285),
            (19_978_548_978, 2_489_560, 22_578),
            (19_998_712_196, 1_880_672, 16_962),
            (3_314_684_526, 228_448, 2_036),
        ]
    );
    // The published files carry no __metadata__.
    assert!(catalog.files().iter().all(|f| f.metadata().is_none()));
    // params.json on disk is the one the unit tests embed.
    let on_disk: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("params.json")).unwrap()).unwrap();
    assert_eq!(
        on_disk,
        serde_json::from_str::<serde_json::Value>(common::NANO_PARAMS).unwrap()
    );

    // Every tensor starts at an offset that is aligned for its dtype.
    for file in catalog.files() {
        let data_start = 8 + file.header_len();
        assert_eq!(data_start % 8, 0);
        for info in file.tensors() {
            assert_eq!(
                (data_start + info.begin) % info.dtype.size() as u64,
                0,
                "{}",
                info.name
            );
        }
    }
}

#[test]
fn every_name_fits_the_scheme_and_the_layout_matches_params() {
    let Some(dir) = headers_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let catalog = checkpoint.catalog();

    let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    for tensor in catalog.iter() {
        let Some((key, kind)) = classify(tensor.name()) else {
            panic!("{} is outside the naming scheme", tensor.name());
        };
        let label = match kind {
            TensorKind::Weight => {
                assert_eq!(key.name(), tensor.name());
                "weight"
            }
            TensorKind::Mxfp4Scale => {
                assert_eq!(tensor.dtype(), Dtype::U8);
                "mxfp4 scale"
            }
            TensorKind::Fp8Scale => {
                assert_eq!(tensor.dtype(), Dtype::F32);
                "fp8 scale"
            }
        };
        *kinds.entry(label).or_default() += 1;
    }
    // 29 sublayers with 512 experts of two matrices each have MXFP4 scales; 112 weights have an
    // FP8 grid: 8 sparse attentions with 5, 4 dense FFN with 2, 28 shared experts with 2, and in
    // the MTP head 5 + 2 + 1.
    assert_eq!(kinds["mxfp4 scale"], 29 * 512 * 2);
    assert_eq!(kinds["fp8 scale"], 8 * 5 + 4 * 2 + 28 * 2 + 8);
    assert_eq!(kinds["weight"], 60_861 - 29_696 - 112);
    assert_eq!(expected_keys(checkpoint.params()).len(), kinds["weight"]);

    // Presence, shapes, scale block sizes and expert formats, for all 60,861 tensors.
    let issues = checkpoint.check_layout();
    assert!(
        issues.is_empty(),
        "{} issues, first: {:?}",
        issues.len(),
        issues.first()
    );
}

#[test]
fn formats_and_shapes_of_selected_weights() {
    let Some(dir) = headers_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();

    let w1 = checkpoint
        .expert(Stack::Main, 5, 0, ExpertProj::W1)
        .unwrap();
    assert_eq!(w1.format(), WeightFormat::Mxfp4);
    assert_eq!(w1.shape(), [4096, 768]);
    assert_eq!(w1.stored_shape(), [4096, 384]);
    assert_eq!(w1.scales().unwrap().shape(), [4096, 24]);
    let w2 = checkpoint
        .expert(Stack::Main, 66, 511, ExpertProj::W2)
        .unwrap();
    assert_eq!(w2.shape(), [768, 4096]);
    assert_eq!(w2.stored_shape(), [768, 2048]);
    assert_eq!(w2.scales().unwrap().shape(), [768, 128]);
    // One expert: 2 * 4096 * 768 weights in 3,342,336 bytes (4.25 bits per weight).
    assert_eq!(w1.stored_bytes() + w2.stored_bytes(), 3_342_336);
    assert_eq!(w1.num_elements() + w2.num_elements(), 6_291_456);

    let dense = checkpoint.layer(1, LayerPart::DenseFfnW1).unwrap();
    assert_eq!(dense.format(), WeightFormat::Bf16Fp8Grid { block: 32 });
    assert_eq!(dense.shape(), [12288, 3072]);
    assert_eq!(dense.scales().unwrap().shape(), [12288, 96]);

    // Same name, two kinds of mixer.
    let gdp = checkpoint.layer(0, LayerPart::MixerWk).unwrap();
    assert_eq!(
        (gdp.format(), gdp.shape()),
        (WeightFormat::Bf16, &[9216, 3072][..])
    );
    let sparse = checkpoint.layer(5, LayerPart::MixerWk).unwrap();
    assert_eq!(sparse.format(), WeightFormat::Bf16Fp8Grid { block: 32 });
    assert_eq!(sparse.shape(), [256, 3072]);

    let bias = checkpoint.layer(5, LayerPart::RouterBias).unwrap();
    assert_eq!(
        (bias.format(), bias.shape()),
        (WeightFormat::F32, &[512][..])
    );
    let embedding = checkpoint.weight(&TensorKey::TokenEmbedding).unwrap();
    assert_eq!(
        (embedding.format(), embedding.shape()),
        (WeightFormat::Bf16, &[262144, 3072][..])
    );
    let mtp = checkpoint.weight(&TensorKey::MtpLinear).unwrap();
    assert_eq!(mtp.shape(), [3072, 6144]);
    assert_eq!(mtp.scales().unwrap().shape(), [3072, 192]);

    // Placeholder data reads as zeros, through the same path as real data.
    let mut row = vec![1f32; 3072];
    embedding.decode_rows_into(262_143, 1, &mut row).unwrap();
    assert!(row.iter().all(|&v| v == 0.0));
}

/// How the routed experts of a sublayer lie in the files. Facts a loader has to cope with.
#[test]
fn expert_storage_order() {
    let Some(dir) = headers_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let catalog = checkpoint.catalog();
    let mut split_layers = Vec::new();
    for (stack, layer) in checkpoint
        .plan()
        .moe_layers()
        .map(|layer| (Stack::Main, layer))
        .chain([(Stack::Mtp, 0)])
    {
        let experts = checkpoint.expert_stack(stack, layer).unwrap();
        assert_eq!(experts.len(), 512);
        let mut files = std::collections::BTreeSet::new();
        for expert in 0..512 {
            let w1 = experts.w1[expert].tensor();
            let w2 = experts.w2[expert].tensor();
            let s1 = experts.w1[expert].scales().unwrap().tensor();
            let s2 = experts.w2[expert].scales().unwrap().tensor();
            files.insert(w1.file_index());
            // Within one expert: w1, w1 scales, w2, w2 scales, back to back in one file.
            assert!(
                [s1, w2, s2]
                    .iter()
                    .all(|t| t.file_index() == w1.file_index())
            );
            assert_eq!(w1.info().end, s1.info().begin);
            assert_eq!(s1.info().end, w2.info().begin);
            assert_eq!(w2.info().end, s2.info().begin);
        }
        // Experts follow each other in lexicographic name order (0, 1, 10, 100, 101, ...), not
        // in numeric order.
        let zero = experts.w2[0].scales().unwrap().tensor();
        let one = experts.w1[1].tensor();
        let ten = experts.w1[10].tensor();
        let one_end = experts.w2[1].scales().unwrap().tensor();
        assert_eq!(zero.info().end, one.info().begin);
        assert_eq!(one_end.info().end, ten.info().begin);
        if files.len() > 1 {
            split_layers.push((stack, layer));
        }
    }
    // Two sublayers are split across shard files.
    assert_eq!(split_layers, [(Stack::Main, 32), (Stack::Mtp, 0)]);
    assert_eq!(catalog.files().len(), 4);
}

/// The balance of report section A.3.2: parameters and bytes per group.
#[test]
fn balance_by_group() {
    let Some(dir) = headers_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let start = std::time::Instant::now();
    let summary = Summary::new(&checkpoint);
    eprintln!("summary in {:?}", start.elapsed());

    // (group, tensors, parameters, bytes, of which scales)
    let expected: [(Group, usize, u64, u64, u64); 12] = [
        (Group::Embedding, 1, 805_306_368, 1_610_612_736, 0),
        (Group::OutputHead, 1, 805_306_368, 1_610_612_736, 0),
        (Group::GdpMixer, 416, 1_974_584_832, 3_949_169_664, 0),
        (
            Group::SparseAttention,
            128,
            229_787_648,
            487_886_848,
            28_311_552,
        ),
        (Group::DenseFfn, 16, 301_989_888, 641_728_512, 37_748_736),
        (Group::MoeRouter, 196, 176_282_708, 352_594_088, 0),
        (
            Group::SharedExperts,
            112,
            704_643_072,
            1_497_366_528,
            88_080_384,
        ),
        (
            Group::RoutedExperts,
            57_344,
            90_194_313_216,
            47_915_728_896,
            2_818_572_288,
        ),
        (Group::NormsResidual, 290, 224_907, 449_814, 0),
        (Group::MtpDense, 33, 79_074_816, 167_194_624, 9_043_968),
        (
            Group::MtpExperts,
            2_048,
            3_221_225_472,
            1_711_276_032,
            100_663_296,
        ),
        (Group::Vision, 276, 1_669_615_616, 3_339_231_232, 0),
    ];
    assert_eq!(summary.by_group.len(), expected.len());
    for (group, tensors, parameters, bytes, scale_bytes) in expected {
        let found = summary.group(group).unwrap();
        assert_eq!(
            (
                found.tensors,
                found.parameters,
                found.bytes,
                found.scale_bytes
            ),
            (tensors, parameters, bytes, scale_bytes),
            "{group:?}"
        );
    }
    assert_eq!(summary.tensors, 60_861);
    assert_eq!(summary.data_bytes, 63_283_851_710);
    assert_eq!(summary.parameters, 100_162_354_911);
    assert_eq!(summary.text_parameters, 95_192_439_007);
    assert_eq!(summary.layout_issue_count, 0);

    let dtype = |d: Dtype| summary.by_dtype.iter().find(|row| row.dtype == d).unwrap();
    assert_eq!(
        (dtype(Dtype::Bf16).tensors, dtype(Dtype::Bf16).elements),
        (1_328, 6_746_801_375)
    );
    assert_eq!(
        (dtype(Dtype::F32).tensors, dtype(Dtype::F32).elements),
        (141, 40_811_008)
    );
    assert_eq!(
        (dtype(Dtype::U8).tensors, dtype(Dtype::U8).elements),
        (59_392, 49_627_004_928)
    );
    assert_eq!(summary.by_dtype.len(), 3);

    let format = |label: &str| {
        summary
            .by_format
            .iter()
            .find(|row| row.format == label)
            .unwrap()
    };
    assert_eq!(format("mxfp4").parameters, 93_415_538_688);
    assert_eq!(
        format("mxfp4").weight_bytes + format("mxfp4").scale_bytes,
        49_627_004_928
    );
    assert_eq!(format("bf16+fp8-scales").parameters, 1_305_477_120);
    assert_eq!(format("bf16+fp8-scales").scale_bytes, 163_184_640);
    assert_eq!(format("bf16").parameters, 5_441_324_255);
    assert_eq!(format("f32").parameters, 29 * 512);

    // Bytes per token.
    let per_token = &summary.per_token;
    assert_eq!(
        (per_token.experts_per_token, per_token.moe_layers),
        (10, 28)
    );
    assert_eq!(per_token.expert_bytes, 280 * 3_342_336);
    assert_eq!(per_token.trunk_bytes, 6_775_054_782);
    assert_eq!(per_token.trunk_scale_bytes, 154_140_672);
    assert_eq!(per_token.head_bytes, 1_610_612_736);
    assert_eq!(per_token.embedding_row_bytes, 6_144);
    assert_eq!(per_token.total_bytes, 9_321_527_742);
    assert_eq!(per_token.parameters_read, 5_954_427_103);
    // 1,233,125,376 trunk weights have an FP8 grid: one byte each plus 1/32 byte of scales.
    assert_eq!(
        per_token.total_bytes_fp8,
        9_321_527_742 - 1_233_125_376 + 38_535_168
    );
    let mtp = per_token.mtp_step.as_ref().unwrap();
    assert_eq!(mtp.expert_bytes, 10 * 3_342_336);
    assert_eq!(mtp.dense_bytes, 167_194_624 - 9_043_968);
    assert_eq!(
        mtp.total_bytes,
        mtp.dense_bytes + mtp.expert_bytes + 1_610_612_736
    );
}

#[test]
fn weight_views_for_all_tensors_are_cheap() {
    let Some(dir) = headers_dir() else { return };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let keys = expected_keys(checkpoint.params());
    let start = std::time::Instant::now();
    let mut bytes = 0u64;
    for key in &keys {
        bytes += WeightView::new(checkpoint.catalog(), &key.name())
            .unwrap()
            .stored_bytes() as u64;
    }
    eprintln!("{} weight views in {:?}", keys.len(), start.elapsed());
    assert_eq!(bytes, 63_283_851_710);
}
