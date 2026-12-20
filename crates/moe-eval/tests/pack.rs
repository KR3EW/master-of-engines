//! Reference packs with the toy backend.

use std::path::PathBuf;

use moe_eval::corpus::{ByteTokenizer, TokenizedText, Tokenizer};
use moe_eval::describe::{CorpusInfo, FileRef, ModelInfo, SideInfo};
use moe_eval::pack::{
    Encoding, PackMeta, PackSource, compare_read_pack, pack_body_bytes, write_reference_pack,
};
use moe_eval::read::{PositionSelect, ReadConfig, compare_read};
use moe_eval::toy::{Perturbation, ToyBackend};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packs");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn texts() -> Vec<TokenizedText> {
    [
        "Entry 001. 2 January, 07:30. Seven Bells, berth 4, 80 t of fertiliser.",
        "Die Bohnen sind aufgegangen, alle bis auf die Reihe am Zaun.",
        "{\"status\": \"ok\", \"reserved\": [{\"leg\": 2, \"coach\": 2, \"seats\": [14, 15, 16]}]}",
    ]
    .iter()
    .enumerate()
    .map(|(i, source)| TokenizedText {
        id: format!("text-{i}"),
        tokens: ByteTokenizer.encode(&source.repeat(2)).unwrap(),
    })
    .collect()
}

fn meta(texts: &[TokenizedText]) -> PackMeta {
    PackMeta {
        model: ModelInfo {
            id: "toy".into(),
            files: vec![FileRef {
                name: "weights.bin".into(),
                bytes: 1,
                sha256: "0".repeat(64),
            }],
        },
        reference: SideInfo {
            engine: "moe-eval-toy".into(),
            engine_version: "0".into(),
            backend: "toy".into(),
            tier: "exact".into(),
            recipe: String::new(),
            approximations: Vec::new(),
        },
        corpus: CorpusInfo {
            name: "test".into(),
            revision: "1".into(),
            set: "unit".into(),
            sha256: "1".repeat(64),
            tokenizer: ByteTokenizer.id(),
            texts: texts.len(),
            tokens: texts.iter().map(|t| t.tokens.len()).sum(),
            tokens_sha256: moe_eval::describe::tokens_digest(texts),
        },
    }
}

fn reference() -> ToyBackend {
    ToyBackend::new(300, 16, 77)
}

fn candidate() -> ToyBackend {
    reference().perturbed(Perturbation::LogitNoise {
        sigma: 0.1,
        seed: 1,
    })
}

#[test]
fn f32_pack_reproduces_the_live_comparison_exactly() {
    let texts = texts();
    let path = scratch("exact.refpack");
    let info = write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F32Logits,
        PositionSelect::default(),
        5,
        &path,
    )
    .unwrap();
    let tokens: u64 = texts.iter().map(|t| t.tokens.len() as u64).sum();
    assert_eq!(info.rows, tokens);
    assert_eq!(info.bytes, std::fs::metadata(&path).unwrap().len());
    assert!(info.bytes > pack_body_bytes(300, tokens, tokens, Encoding::F32Logits));

    let config = ReadConfig::default();
    let live = compare_read(&mut reference(), &mut candidate(), &texts, &config).unwrap();
    let (packed, header, content) =
        compare_read_pack(&path, &mut candidate(), &texts, &config).unwrap();
    assert_eq!(packed, live);
    assert_eq!(content, info.content_sha256);
    assert_eq!(header.key_sha256, info.key_sha256);
    assert_eq!(header.reference.tier, "exact");

    // Identical candidate: exact zero through the file as well.
    let (zero, _, _) = compare_read_pack(&path, &mut reference(), &texts, &config).unwrap();
    assert_eq!(zero.summary.kl_max, 0.0);
    assert_eq!(zero.summary.logit_err_max, 0.0);

    // Writing again gives the same bytes.
    let again = scratch("exact-again.refpack");
    let second = write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F32Logits,
        PositionSelect::default(),
        16,
        &again,
    )
    .unwrap();
    assert_eq!(second, info);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        std::fs::read(&again).unwrap()
    );
}

#[test]
fn f16_pack_is_half_the_size_and_close() {
    let texts = texts();
    let path = scratch("half.refpack");
    let select = PositionSelect {
        stride: 2,
        offset: 1,
    };
    let info = write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F16Logprobs,
        select,
        8,
        &path,
    )
    .unwrap();
    let rows: u64 = texts
        .iter()
        .map(|t| select.count(t.tokens.len()) as u64)
        .sum();
    assert_eq!(info.rows, rows);

    // The key does not depend on the encoding, the content hash does.
    let exact_path = scratch("half-exact.refpack");
    let exact = write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F32Logits,
        select,
        8,
        &exact_path,
    )
    .unwrap();
    assert_eq!(exact.key_sha256, info.key_sha256);
    assert_ne!(exact.content_sha256, info.content_sha256);
    assert!(info.bytes * 2 > exact.bytes && info.bytes < exact.bytes * 6 / 10);

    let config = ReadConfig {
        select,
        ..ReadConfig::default()
    };
    // Noise floor: the reference against its own half-precision copy.
    let (floor, _, _) = compare_read_pack(&path, &mut reference(), &texts, &config).unwrap();
    assert!(floor.summary.kl_mean < 1e-6, "{}", floor.summary.kl_mean);
    assert!(floor.summary.kl_max < 1e-5, "{}", floor.summary.kl_max);
    assert_eq!(floor.summary.top1_agreement_decided, Some(1.0));

    // A real deviation is measured to within the noise floor.
    let live = compare_read(&mut reference(), &mut candidate(), &texts, &config).unwrap();
    let (packed, _, _) = compare_read_pack(&path, &mut candidate(), &texts, &config).unwrap();
    assert_eq!(packed.summary.positions, live.summary.positions);
    let relative = (packed.summary.kl_mean - live.summary.kl_mean).abs() / live.summary.kl_mean;
    assert!(relative < 0.01, "{relative}");
    assert!((packed.summary.top1_agreement - live.summary.top1_agreement).abs() < 0.02);
}

#[test]
fn the_selection_of_the_pack_wins() {
    let texts = texts();
    let path = scratch("stride.refpack");
    let select = PositionSelect {
        stride: 3,
        offset: 0,
    };
    write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F32Logits,
        select,
        4,
        &path,
    )
    .unwrap();
    // The caller's config asks for every position; the pack's selection is used instead.
    let (report, _, _) =
        compare_read_pack(&path, &mut candidate(), &texts, &ReadConfig::default()).unwrap();
    assert_eq!(report.select, select);
    let live_config = ReadConfig {
        select,
        ..ReadConfig::default()
    };
    let live = compare_read(&mut reference(), &mut candidate(), &texts, &live_config).unwrap();
    assert_eq!(report, live);
}

#[test]
fn wrong_use_and_damage_are_detected() {
    let texts = texts();
    let path = scratch("damage.refpack");
    write_reference_pack(
        &mut reference(),
        &texts,
        &meta(&texts),
        Encoding::F32Logits,
        PositionSelect::default(),
        8,
        &path,
    )
    .unwrap();
    let config = ReadConfig::default();
    let message = |result: moe_eval::Result<_>| -> String {
        match result {
            Ok::<(moe_eval::ReadReport, _, _), _>(_) => panic!("expected an error"),
            Err(error) => error.to_string(),
        }
    };

    // Another tokenization of the same text.
    let mut other = texts.clone();
    other[1].tokens[3] ^= 1;
    let error = message(compare_read_pack(&path, &mut candidate(), &other, &config));
    assert!(error.contains("tokens differ"), "{error}");

    // Texts in another order, a text missing.
    let mut swapped = texts.clone();
    swapped.swap(0, 1);
    let error = message(compare_read_pack(
        &path,
        &mut candidate(),
        &swapped,
        &config,
    ));
    assert!(error.contains("out of order"), "{error}");
    let error = message(compare_read_pack(
        &path,
        &mut candidate(),
        &texts[..2],
        &config,
    ));
    assert!(error.contains("holds 3 texts"), "{error}");

    // Another vocabulary.
    let mut wide = ToyBackend::new(301, 16, 77);
    assert!(compare_read_pack(&path, &mut wide, &texts, &config).is_err());

    // A flipped bit in a row: found by the content hash at the end.
    let original = std::fs::read(&path).unwrap();
    let mut damaged = original.clone();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 0x10;
    let damaged_path = scratch("damage-bit.refpack");
    std::fs::write(&damaged_path, &damaged).unwrap();
    let error = message(compare_read_pack(
        &damaged_path,
        &mut candidate(),
        &texts,
        &config,
    ));
    assert!(
        error.contains("damaged") || error.contains("not finite"),
        "{error}"
    );

    // Truncated, wrong magic, nonsense, empty: refused when opening, without panic.
    for (name, bytes) in [
        ("truncated", original[..original.len() - 100].to_vec()),
        ("short", original[..10].to_vec()),
        ("empty", Vec::new()),
        ("magic", [b"NOTAPACK".as_slice(), &original[8..]].concat()),
        ("garbage", vec![0xFFu8; 4096]),
        ("version", {
            let mut v = original.clone();
            v[8] = 9;
            v
        }),
        ("header-len", {
            let mut v = original.clone();
            v[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
            v
        }),
        ("header-json", {
            let mut v = original.clone();
            v[20] = b'!';
            v
        }),
    ] {
        let bad = scratch(&format!("damage-{name}.refpack"));
        std::fs::write(&bad, &bytes).unwrap();
        assert!(PackSource::open(&bad).is_err(), "{name}");
    }
    assert!(PackSource::open(&scratch("does-not-exist.refpack")).is_err());

    // A header that was edited (another tier) no longer matches its key.
    let header_len = u32::from_le_bytes(original[12..16].try_into().unwrap()) as usize;
    let json = String::from_utf8(original[16..16 + header_len].to_vec()).unwrap();
    let edited = json.replace("\"tier\":\"exact\"", "\"tier\":\"fast!\"");
    assert_eq!(edited.len(), json.len());
    let mut forged = original.clone();
    forged[16..16 + header_len].copy_from_slice(edited.as_bytes());
    let forged_path = scratch("damage-forged.refpack");
    std::fs::write(&forged_path, &forged).unwrap();
    let error = PackSource::open(&forged_path).err().unwrap().to_string();
    assert!(error.contains("key does not match"), "{error}");
}
