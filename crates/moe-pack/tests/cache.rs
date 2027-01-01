//! Packing a synthetic checkpoint, reading the cache back, and everything that must be rejected.

mod common;

use std::path::Path;

use common::{DENSE, Rng, checkpoint, file_names, write_checkpoint};
use moe_format::numeric::fp8;
use moe_format::testing::TempDir;
use moe_format::{MistralCheckpoint, WeightView};
use moe_pack::cache::{Header, PREAMBLE_LEN, encode_part, parse_part};
use moe_pack::codec::{decode_tensor, encode_tensor};
use moe_pack::key::cache_file_name;
use moe_pack::sources::Sources;
use moe_pack::{
    CacheError, CacheKey, Error, FingerprintMode, Layout, PackCache, PackFormat, PackOptions,
    PackPlan, Recipe, pack_checkpoint,
};

fn options() -> PackOptions {
    PackOptions {
        // Small chunks, so that the larger matrices are packed in many parallel pieces.
        chunk_elements: 2048,
        ..PackOptions::default()
    }
}

/// The normative weight of the model specification: FP8 rounding where block scales exist.
fn normative(checkpoint: &MistralCheckpoint, name: &str) -> Vec<f32> {
    let weight = WeightView::new(checkpoint.catalog(), name).unwrap();
    let stored = weight.decode_f32().unwrap();
    match weight.scales() {
        Some(scales) => {
            let grid = scales.decode_f32();
            let codes = fp8::encode_blocks(&stored, &grid, scales.block()).unwrap();
            let mut effective = vec![0f32; stored.len()];
            fp8::decode_blocks(&codes, &grid, scales.block(), &mut effective).unwrap();
            effective
        }
        None => stored,
    }
}

#[test]
fn exact_packs_the_fp8_grid_and_nothing_else() {
    let (dir, checkpoint) = checkpoint(1);
    let recipe = Recipe::exact();
    let outcome = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    assert_eq!(outcome.files.len(), 1);
    assert_eq!(
        outcome.files[0].file_name().unwrap().to_str().unwrap(),
        cache_file_name("exact", &outcome.key.id(), 0)
    );

    let cache = PackCache::open(dir.path(), &recipe, &outcome.key).unwrap();
    cache.verify().unwrap();
    let with_scales: Vec<&str> = DENSE.iter().filter(|t| t.2).map(|t| t.0).collect();
    assert_eq!(cache.len(), with_scales.len());
    assert_eq!(cache.recipe(), &recipe);
    assert_eq!(cache.key(), &outcome.key);
    assert_eq!(cache.part_count(), 1);
    assert_eq!(cache.file_bytes(), outcome.report.file_bytes);
    assert_eq!(
        cache.file_bytes(),
        std::fs::metadata(&outcome.files[0]).unwrap().len()
    );

    let mut saturated = 0;
    for name in with_scales {
        let tensor = cache.tensor(name).unwrap();
        assert_eq!(tensor.format(), PackFormat::Fp8E4m3);
        let weight = WeightView::new(checkpoint.catalog(), name).unwrap();
        assert_eq!(tensor.shape(), weight.shape());
        // Same values as the FP8 rounding of moe-format, element for element.
        let expected = normative(&checkpoint, name);
        assert_eq!(tensor.decode_f32().unwrap(), expected, "{name}");
        // Same codes and exponents as `WeightView::to_fp8`.
        let reference = weight.to_fp8().unwrap();
        let layout = tensor.layout();
        for row in 0..layout.rows {
            let codes = &tensor.codes()[row * layout.code_row_stride..][..layout.cols];
            assert_eq!(codes, &reference.codes[row * layout.cols..][..layout.cols]);
            let scales = &tensor.scales()[row * layout.scale_row_stride..][..layout.blocks_per_row];
            assert_eq!(
                scales,
                &reference.scales[row * layout.blocks_per_row..][..layout.blocks_per_row]
            );
        }
        saturated += reference
            .codes
            .iter()
            .filter(|&&c| c & 0x7F == 0x7E)
            .count();
        // Planes are aligned for direct use.
        let base = cache.part_data(0).unwrap().as_ptr() as usize;
        assert_eq!((tensor.codes().as_ptr() as usize - base) % 4096, 0);
        assert_eq!((tensor.scales().as_ptr() as usize - base) % 4096, 0);
        assert_eq!(layout.code_row_stride % 64, 0);
        // Row-wise decoding gives the same values.
        let mut rows = vec![0f32; layout.cols * 2];
        tensor
            .decode_rows_into(layout.rows - 2, 2, &mut rows)
            .unwrap();
        assert_eq!(rows, expected[(layout.rows - 2) * layout.cols..]);
        assert!(
            tensor
                .decode_rows_into(layout.rows - 1, 2, &mut rows)
                .is_err()
        );
    }
    assert!(
        saturated > 0,
        "the synthetic checkpoint must exercise the clamp at 448"
    );
    assert!(cache.tensor("output.weight").is_none());
    assert!(cache.tensor("layers.3.experts.0.w1.weight").is_none());

    // The report: every packed tensor changed (the stored values are not on the grid), and the
    // deviation from the normative weights is zero by definition.
    let report = &outcome.report;
    assert_eq!(report.tensors.len(), cache.len());
    let (vs_stored, vs_normative) = report.totals();
    assert!(vs_stored.changed_fraction() > 0.5);
    assert!(vs_stored.relative_sq_error() > 0.0);
    assert_eq!(vs_normative.changed, 0);
    assert_eq!(vs_normative.relative_sq_error(), 0.0);
    assert_eq!(
        vs_stored.elements,
        report.tensors.iter().map(|t| t.elements).sum::<u64>()
    );
}

#[test]
fn fast_matches_the_single_threaded_codec_and_reports_errors() {
    let (dir, checkpoint) = checkpoint(2);
    let recipe = Recipe::fast_v0();
    let outcome = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    let cache = PackCache::open(dir.path(), &recipe, &outcome.key).unwrap();
    cache.verify().unwrap();
    // Every dense matrix of the synthetic checkpoint has a class that `fast-v0` repacks.
    assert_eq!(cache.len(), DENSE.len());

    let expected_formats = [
        ("layers.0.attention.wq.weight", PackFormat::Int4),
        ("layers.0.attention.wo.weight", PackFormat::Int6),
        ("layers.1.ffn.ffn.w1.weight", PackFormat::Int5),
        ("layers.3.attention.wq.weight", PackFormat::Int6),
        ("layers.3.attention.indexer.wk.weight", PackFormat::Int8),
        ("layers.3.gate.weight", PackFormat::Int8),
        ("layers.3.routed_expert_down_proj.weight", PackFormat::Int5),
        ("layers.3.shared_experts.w1.weight", PackFormat::Int5),
        ("mtp_linear.weight", PackFormat::Int8),
        ("output.weight", PackFormat::Int6),
    ];
    for (name, format) in expected_formats {
        assert_eq!(cache.tensor(name).unwrap().format(), format, "{name}");
    }

    for tensor in cache.tensors() {
        // Chunked, parallel packing gives the bytes of one pass over the whole tensor, and the
        // target is the normative weight.
        let target = normative(&checkpoint, tensor.name());
        // The exponent offset of the block scales follows from the largest target magnitude.
        let layout = Layout::new(tensor.format(), tensor.shape())
            .unwrap()
            .fitted(&target);
        assert_eq!(&layout, tensor.layout());
        assert_eq!(tensor.entry().scale_exp, layout.scale_exp);
        let (codes, scales) = encode_tensor(&layout, &target, None, recipe.scale_search).unwrap();
        assert_eq!(tensor.codes(), codes, "{}", tensor.name());
        assert_eq!(tensor.scales(), scales, "{}", tensor.name());
        let decoded = tensor.decode_f32().unwrap();
        assert_eq!(decoded, decode_tensor(&layout, &codes, &scales).unwrap());

        // The report agrees with an independent computation.
        let report = outcome
            .report
            .tensors
            .iter()
            .find(|t| t.name == tensor.name())
            .unwrap();
        let error: f64 = target
            .iter()
            .zip(&decoded)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum();
        let energy: f64 = target.iter().map(|&a| (a as f64).powi(2)).sum();
        let relative = report.vs_normative.relative_sq_error();
        assert!(
            (relative - error / energy).abs() <= 1e-9 * relative.max(1e-30),
            "{}",
            tensor.name()
        );
        assert_eq!(report.elements as usize, target.len());
        assert_eq!(report.packed_bytes, (codes.len() + scales.len()) as u64);
        // Bounds per bit width for well-behaved (near normal) rows.
        let bound = match tensor.format() {
            PackFormat::Int8 => 2e-4,
            PackFormat::Int6 => 3e-3,
            PackFormat::Int5 => 1e-2,
            _ => 4e-2,
        };
        assert!(
            relative > 0.0 && relative < bound,
            "{}: {relative}",
            tensor.name()
        );
        assert!(report.vs_normative.changed_fraction() > 0.5);
    }

    let classes = outcome.report.by_class();
    assert!(classes.len() >= 8);
    assert_eq!(
        classes.iter().map(|c| c.tensors).sum::<u64>() as usize,
        cache.len()
    );
    assert!(outcome.report.seconds > 0.0);
    assert!(outcome.report.source_gb_per_second() > 0.0);
    assert!(outcome.report.packed_bytes < outcome.report.source_bytes / 2);
}

#[test]
fn packing_is_deterministic_and_replaces_an_existing_cache() {
    let (dir, checkpoint) = checkpoint(3);
    let other = TempDir::new("moe-pack-out").unwrap();
    let recipe = Recipe::fast_v0();
    let first = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    let coarse = PackOptions {
        chunk_elements: 1 << 20,
        measure: false,
        ..PackOptions::default()
    };
    let second = pack_checkpoint(&checkpoint, &recipe, other.path(), &coarse).unwrap();
    assert_eq!(first.key, second.key);
    let bytes = std::fs::read(&first.files[0]).unwrap();
    assert_eq!(bytes, std::fs::read(&second.files[0]).unwrap());
    assert!(!second.report.measured);
    assert_eq!(second.report.totals().0.elements, 0);

    // Packing again into the same directory replaces the file; no temporary files stay behind.
    let again = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    assert_eq!(bytes, std::fs::read(&again.files[0]).unwrap());
    let names = file_names(dir.path());
    assert_eq!(
        names,
        [
            "consolidated.safetensors".to_string(),
            cache_file_name("fast-v0", &first.key.id(), 0),
            format!("fast-v0-{}.sources.json", first.key.id().short()),
            "params.json".to_string(),
        ]
    );
    assert_eq!(file_names(other.path()).len(), 2);
}

#[test]
fn plan_matches_the_written_files() {
    let (dir, checkpoint) = checkpoint(4);
    for name in Recipe::BUILTIN {
        let recipe = Recipe::builtin(name).unwrap();
        let key = CacheKey::for_checkpoint(&checkpoint, &recipe, FingerprintMode::Quick).unwrap();
        let plan = PackPlan::new(&checkpoint, &recipe, key, 4 << 30).unwrap();
        let outcome = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
        assert_eq!(plan.key, outcome.key);
        assert_eq!(
            plan.file_bytes(),
            std::fs::metadata(&outcome.files[0]).unwrap().len()
        );
        assert_eq!(plan.packed_bytes(), outcome.report.packed_bytes);
        assert_eq!(plan.source_bytes(), outcome.report.source_bytes);
        // The sizes cover every weight of the checkpoint exactly once.
        let weights = DENSE.len() as u64 + 3;
        assert_eq!(plan.sizes.iter().map(|s| s.tensors).sum::<u64>(), weights);
        let kept: u64 = plan
            .sizes
            .iter()
            .filter(|s| s.format == PackFormat::Keep)
            .map(|s| s.tensors)
            .sum();
        assert_eq!(kept + plan.tensors.len() as u64, weights);
        let cache = PackCache::open(dir.path(), &recipe, &outcome.key).unwrap();
        for planned in &plan.tensors {
            let tensor = cache.tensor(&planned.name).unwrap();
            assert_eq!(tensor.entry().code_offset, planned.code_offset);
            assert_eq!(tensor.entry().scale_offset, planned.scale_offset);
        }
    }
}

#[test]
fn several_parts() {
    let (dir, checkpoint) = checkpoint(5);
    let recipe = Recipe::fast_v0();
    let single = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    let whole = PackCache::open(dir.path(), &recipe, &single.key).unwrap();

    let out = TempDir::new("moe-pack-parts").unwrap();
    let limit = 96 * 1024;
    let small = PackOptions {
        max_part_bytes: limit,
        ..options()
    };
    let outcome = pack_checkpoint(&checkpoint, &recipe, out.path(), &small).unwrap();
    assert!(outcome.files.len() >= 3, "{} parts", outcome.files.len());
    for file in &outcome.files {
        assert!(std::fs::metadata(file).unwrap().len() <= limit);
    }
    let cache = PackCache::open(out.path(), &recipe, &outcome.key).unwrap();
    cache.verify().unwrap();
    assert_eq!(cache.part_count(), outcome.files.len());
    assert_eq!(cache.len(), whole.len());
    let mut used_parts = std::collections::BTreeSet::new();
    for tensor in whole.tensors() {
        let split = cache.tensor(tensor.name()).unwrap();
        assert_eq!(split.codes(), tensor.codes());
        assert_eq!(split.scales(), tensor.scales());
        assert_eq!(split.entry().sha256, tensor.entry().sha256);
        used_parts.insert(split.part());
    }
    assert_eq!(used_parts.len(), outcome.files.len());

    // Opening anything but the first part is refused.
    let error = PackCache::open_path(&outcome.files[1]).unwrap_err();
    assert!(
        matches!(error.cache_error(), Some(CacheError::Part(_))),
        "{error}"
    );

    // A missing part.
    let last = outcome.files.last().unwrap();
    let hidden = out.join("hidden");
    std::fs::rename(last, &hidden).unwrap();
    let error = PackCache::open(out.path(), &recipe, &outcome.key).unwrap_err();
    assert!(matches!(error, Error::Io { .. }), "{error}");
    // A part in the wrong place.
    std::fs::copy(&outcome.files[1], last).unwrap();
    let error = PackCache::open(out.path(), &recipe, &outcome.key).unwrap_err();
    assert!(
        matches!(error.cache_error(), Some(CacheError::Part(_))),
        "{error}"
    );
    std::fs::rename(&hidden, last).unwrap();
    PackCache::open(out.path(), &recipe, &outcome.key).unwrap();

    // A limit below the largest tensor is an error, and nothing is left behind.
    let empty = TempDir::new("moe-pack-none").unwrap();
    let tiny = PackOptions {
        max_part_bytes: 32 * 1024,
        ..options()
    };
    let error = pack_checkpoint(&checkpoint, &recipe, empty.path(), &tiny).unwrap_err();
    assert!(matches!(error, Error::Recipe(_)), "{error}");
    assert!(file_names(empty.path()).is_empty());
}

#[test]
fn key_changes_are_detected() {
    let (dir, checkpoint) = checkpoint(6);
    let exact = Recipe::exact();
    let outcome = pack_checkpoint(&checkpoint, &exact, dir.path(), &options()).unwrap();
    let cache = PackCache::open(dir.path(), &exact, &outcome.key).unwrap();
    let mismatch = |key: &CacheKey| match cache.check_key(key).unwrap_err().cache_error() {
        Some(CacheError::KeyMismatch { field, .. }) => *field,
        other => panic!("expected a key mismatch, got {other:?}"),
    };

    // Another recipe: no cache under that key, and the existing file says why it does not fit.
    let fast = Recipe::fast_v0();
    let fast_key = CacheKey::for_checkpoint(&checkpoint, &fast, FingerprintMode::Quick).unwrap();
    assert!(
        PackCache::find(dir.path(), &fast, &fast_key)
            .unwrap()
            .is_none()
    );
    assert_eq!(mismatch(&fast_key), "recipe");
    // The same rules under another name are the same cache content, but another file name.
    let mut renamed = exact.clone();
    renamed.name = "exact-copy".to_string();
    let renamed_key =
        CacheKey::for_checkpoint(&checkpoint, &renamed, FingerprintMode::Quick).unwrap();
    assert_eq!(renamed_key, outcome.key);
    cache.check_key(&renamed_key).unwrap();

    // Another fingerprint mode.
    let full = CacheKey::for_checkpoint(&checkpoint, &exact, FingerprintMode::Full).unwrap();
    assert_eq!(mismatch(&full), "fingerprint mode");
    // Other revisions.
    let mut key = outcome.key.clone();
    key.codec_revision += 1;
    assert_eq!(mismatch(&key), "codec revision");
    let mut key = outcome.key.clone();
    key.format_version += 1;
    assert_eq!(mismatch(&key), "format version");

    // A file renamed to the name of another key is rejected with a clear message.
    let wrong = dir.join(&cache_file_name(&fast.name, &fast_key.id(), 0));
    std::fs::copy(&outcome.files[0], &wrong).unwrap();
    let error = PackCache::open(dir.path(), &fast, &fast_key).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("different recipe"), "{text}");
    std::fs::rename(&wrong, dir.join("moved-away")).unwrap();

    // Changed source files: one weight byte, the weight file length, params.json.
    let weights = dir.join("consolidated.safetensors");
    let original = std::fs::read(&weights).unwrap();
    for change in ["flip", "append", "params"] {
        let mut bytes = original.clone();
        let params = common::TINY_PARAMS.to_string();
        match change {
            "flip" => {
                let last = bytes.len() - 1;
                bytes[last] ^= 1;
            }
            "append" => bytes.extend_from_slice(&[0; 8]),
            _ => {}
        }
        // A fresh directory per variant: the old mapping stays valid.
        let variant = TempDir::new("moe-pack-variant").unwrap();
        std::fs::write(variant.join("consolidated.safetensors"), &bytes).unwrap();
        let params = if change == "params" {
            params.replace("\"dim\": 32", "\"dim\":  32")
        } else {
            params
        };
        std::fs::write(variant.join("params.json"), params).unwrap();
        let opened = moe_format::safetensors::SafetensorsFile::open_with(
            variant.join("consolidated.safetensors"),
            &moe_format::safetensors::ReadOptions {
                allow_gaps: true,
                ..Default::default()
            },
        );
        let Ok(file) = opened else {
            panic!("variant {change} must stay readable");
        };
        let catalog = moe_format::Catalog::from_files(vec![file]).unwrap();
        let params = moe_format::ModelParams::load(variant.join("params.json")).unwrap();
        let changed = MistralCheckpoint::from_parts(variant.path(), params, catalog);
        let key = CacheKey::for_checkpoint(&changed, &exact, FingerprintMode::Quick).unwrap();
        assert_ne!(key.id(), outcome.key.id(), "{change}");
        assert_eq!(mismatch(&key), "source file", "{change}");
        assert!(PackCache::find(dir.path(), &exact, &key).unwrap().is_none());
    }
}

fn expect_rejected(bytes: &[u8], what: &str) -> CacheError {
    match parse_part(bytes) {
        Ok(_) => panic!("{what}: accepted"),
        Err(error) => {
            assert!(!error.to_string().is_empty());
            error
        }
    }
}

#[test]
fn damaged_files_are_rejected_without_panic() {
    let (dir, checkpoint) = checkpoint(7);
    let recipe = Recipe::fast_v0();
    let outcome = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    let path = &outcome.files[0];
    let good = std::fs::read(path).unwrap();
    let parsed = parse_part(&good).unwrap();
    let data_offset = parsed.data_offset;
    let header_end = PREAMBLE_LEN + (u64::from_le_bytes(good[16..24].try_into().unwrap()) as usize);

    // Every truncation.
    let mut lengths: Vec<usize> = (0..300).collect();
    lengths.extend((300..good.len()).step_by(997));
    lengths.push(good.len() - 1);
    for len in lengths {
        let error = expect_rejected(&good[..len], "truncation");
        if len >= PREAMBLE_LEN {
            assert!(
                matches!(error, CacheError::Truncated { .. }),
                "{len}: {error}"
            );
        }
    }
    // Extra bytes at the end.
    let mut longer = good.clone();
    longer.push(0);
    assert!(matches!(
        expect_rejected(&longer, "extra byte"),
        CacheError::Preamble(_)
    ));

    // Every single bit flip in preamble and header is detected.
    for position in 0..header_end {
        let mut bytes = good.clone();
        bytes[position] ^= 1 << (position % 8);
        let error = expect_rejected(&bytes, "bit flip");
        match position {
            0..8 => assert_eq!(error, CacheError::BadMagic),
            8..12 => assert!(matches!(error, CacheError::UnsupportedVersion(_))),
            40..72 => assert_eq!(error, CacheError::HeaderChecksum),
            p if p >= PREAMBLE_LEN => assert_eq!(error, CacheError::HeaderChecksum),
            _ => {}
        }
    }
    // Flips in the data region pass the header checks and are found by `verify`.
    let mut rng = Rng::new(7);
    let mut detected = 0;
    for round in 0..40 {
        let position = data_offset + rng.below((good.len() - data_offset) as u64) as usize;
        let mut bytes = good.clone();
        bytes[position] ^= 0x10;
        let damaged = dir.join(&format!("damaged-{round}.moepack"));
        std::fs::write(&damaged, &bytes).unwrap();
        let cache = PackCache::open_path(&damaged).unwrap();
        match cache.verify() {
            Ok(()) => {
                // Row padding is inside the planes and therefore inside the checksums. Only
                // the padding between planes is not covered: the byte must lie there.
                let inside = cache.tensors().any(|t| {
                    let base =
                        cache.part_data(0).unwrap().as_ptr() as usize + position - data_offset;
                    let within = |plane: &[u8]| {
                        let start = plane.as_ptr() as usize;
                        (start..start + plane.len()).contains(&base)
                    };
                    within(t.codes()) || within(t.scales())
                });
                assert!(!inside, "undetected flip inside a plane at {position}");
            }
            Err(error) => {
                assert!(
                    matches!(error.cache_error(), Some(CacheError::DataChecksum { .. })),
                    "{error}"
                );
                detected += 1;
            }
        }
    }
    assert!(detected > 0);

    // Random garbage, with and without the magic.
    for round in 0..2000 {
        let len = rng.below(600) as usize;
        let mut bytes: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        if round % 2 == 0 && len >= 12 {
            bytes[..8].copy_from_slice(b"MOEPACK\0");
            bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        }
        expect_rejected(&bytes, "garbage");
    }
    // Random overwrites of the preamble fields of a good file.
    for _ in 0..2000 {
        let mut bytes = good.clone();
        let at = 12 + rng.below(28) as usize;
        bytes[at] = rng.next_u64() as u8;
        if bytes != good {
            expect_rejected(&bytes, "preamble overwrite");
        }
    }

    // Files on disk: empty, short, not a cache at all.
    for (name, content) in [
        ("empty.moepack", &b""[..]),
        ("short.moepack", &b"MOEPACK\0"[..]),
        (
            "text.moepack",
            &b"this is not a pack cache file, it is a text\n"[..],
        ),
    ] {
        let file = dir.join(name);
        std::fs::write(&file, content).unwrap();
        let error = PackCache::open_path(&file).unwrap_err();
        assert!(error.cache_error().is_some(), "{name}: {error}");
        assert!(error.to_string().contains(name));
    }
    let error = PackCache::open_path(dir.join("missing.moepack")).unwrap_err();
    assert!(matches!(error, Error::Io { .. }));
}

/// Headers that are well-formed JSON with a valid checksum but describe impossible tables.
#[test]
fn inconsistent_tables_are_rejected() {
    let (dir, checkpoint) = checkpoint(8);
    let recipe = Recipe::fast_v0();
    let outcome = pack_checkpoint(&checkpoint, &recipe, dir.path(), &options()).unwrap();
    let good = std::fs::read(&outcome.files[0]).unwrap();
    let parsed = parse_part(&good).unwrap();
    let data = &good[parsed.data_offset..];
    let rebuild = |edit: &dyn Fn(&mut Header)| {
        let mut header = parsed.header.clone();
        edit(&mut header);
        encode_part(&header, data).unwrap()
    };
    // The unchanged header round-trips.
    let same = rebuild(&|_| {});
    assert_eq!(parse_part(&same).unwrap().header, parsed.header);

    type Edit = Box<dyn Fn(&mut Header)>;
    let table_edits: Vec<(&str, Edit)> = vec![
        (
            "offset beyond the file",
            Box::new(|h| h.tensors[0].code_offset = 1 << 40),
        ),
        (
            "offset overflow",
            Box::new(|h| h.tensors[0].code_offset = u64::MAX - 4095),
        ),
        (
            "unaligned offset",
            Box::new(|h| h.tensors[1].scale_offset += 64),
        ),
        ("wrong length", Box::new(|h| h.tensors[0].code_length -= 64)),
        (
            "wrong scale length",
            Box::new(|h| h.tensors[0].scale_length += 64),
        ),
        (
            "wrong stride",
            Box::new(|h| h.tensors[0].code_row_stride = 32),
        ),
        (
            "wrong scale stride",
            Box::new(|h| h.tensors[0].scale_row_stride = 0),
        ),
        (
            "scale exponent out of range",
            Box::new(|h| h.tensors[0].scale_exp = 109),
        ),
        (
            "scale exponent far out of range",
            Box::new(|h| h.tensors[0].scale_exp = i32::MIN),
        ),
        (
            "overlap",
            Box::new(|h| h.tensors[1].code_offset = h.tensors[0].code_offset),
        ),
        (
            "scale on code",
            Box::new(|h| h.tensors[0].scale_offset = h.tensors[0].code_offset),
        ),
        (
            "duplicate name",
            Box::new(|h| h.tensors[1].name = h.tensors[0].name.clone()),
        ),
        (
            "keep format",
            Box::new(|h| h.tensors[0].format = PackFormat::Keep),
        ),
        (
            "other format",
            Box::new(|h| {
                // A format with another row size than the one the lengths belong to.
                let wide = h
                    .tensors
                    .iter_mut()
                    .find(|t| t.shape == [300, 512])
                    .unwrap();
                wide.format = PackFormat::Int8;
            }),
        ),
        ("other shape", Box::new(|h| h.tensors[0].shape[0] += 1)),
        (
            "huge shape",
            Box::new(|h| h.tensors[0].shape = vec![usize::MAX, usize::MAX]),
        ),
    ];
    for (what, edit) in &table_edits {
        let error = expect_rejected(&rebuild(edit.as_ref()), what);
        assert!(matches!(error, CacheError::Table(_)), "{what}: {error}");
    }
    let header_edits: Vec<(&str, Edit)> = vec![
        ("part index", Box::new(|h| h.part_index = 1)),
        ("part count", Box::new(|h| h.part_count = 0)),
        ("key id", Box::new(|h| h.key_id.0[0] ^= 1)),
        ("recipe swapped", Box::new(|h| h.recipe = Recipe::exact())),
        ("recipe hash", Box::new(|h| h.key.recipe_hash.0[5] ^= 1)),
        ("format version", Box::new(|h| h.key.format_version += 1)),
    ];
    for (what, edit) in &header_edits {
        let error = expect_rejected(&rebuild(edit.as_ref()), what);
        assert!(
            matches!(error, CacheError::HeaderJson(_)),
            "{what}: {error}"
        );
    }
    // Invalid JSON with a correct checksum.
    let mut header = parsed.header.clone();
    header.tensors.clear();
    let mut bytes = encode_part(&header, &[]).unwrap();
    parse_part(&bytes).unwrap();
    let json_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    bytes[PREAMBLE_LEN] = b'[';
    let digest = moe_pack::Digest::of(&bytes[PREAMBLE_LEN..PREAMBLE_LEN + json_len]);
    bytes[40..72].copy_from_slice(&digest.0);
    assert!(matches!(
        expect_rejected(&bytes, "bad json"),
        CacheError::HeaderJson(_)
    ));
}

#[test]
fn bad_sources_and_recipes_fail_cleanly() {
    let dir = TempDir::new("moe-pack-bad").unwrap();
    write_checkpoint(dir.path(), 9);
    let out = TempDir::new("moe-pack-bad-out").unwrap();
    let checkpoint = MistralCheckpoint::open(dir.path()).unwrap();
    let pack = |json: &str| {
        let recipe = Recipe::from_json(json).unwrap();
        pack_checkpoint(&checkpoint, &recipe, out.path(), &options()).map(|_| ())
    };
    // The vendor grid needs block scales.
    let error =
        pack(r#"{"name": "a", "rules": [{"select": "any", "format": "fp8-e4m3"}]}"#).unwrap_err();
    assert!(error.to_string().contains("no FP8 block scales"), "{error}");
    // Routed experts are never repacked.
    let error = pack(
        r#"{"name": "b", "rules": [{"select": {"class": "routed-expert"}, "format": "int4"}]}"#,
    )
    .unwrap_err();
    assert!(error.to_string().contains("never repacked"), "{error}");
    // Small vectors and F32 tensors can be packed if a recipe insists.
    pack(r#"{"name": "c", "rules": [{"select": {"class": "small"}, "format": "int8"}]}"#).unwrap();
    assert_eq!(file_names(out.path()).len(), 2);

    // A NaN in a weight is an error, and nothing is left behind.
    let poisoned = TempDir::new("moe-pack-nan").unwrap();
    common::write_checkpoint_with(poisoned.path(), 9, true);
    let checkpoint = MistralCheckpoint::open(poisoned.path()).unwrap();
    let error =
        pack_checkpoint(&checkpoint, &Recipe::fast_v0(), poisoned.path(), &options()).unwrap_err();
    assert!(error.to_string().contains("not finite"), "{error}");
    assert_eq!(file_names(poisoned.path()).len(), 2);
    assert!(Path::new(&poisoned.join("params.json")).exists());
}

/// In a container every program has the same process number, and one that was killed leaves its
/// parts: their names must neither stop another writer nor be taken for its own.
#[test]
fn parts_of_another_writer_are_left_alone() {
    let (dir, checkpoint) = checkpoint(7);
    let recipe = Recipe::fast_v0();
    let key = CacheKey::for_checkpoint(&checkpoint, &recipe, FingerprintMode::Quick).unwrap();
    let name = cache_file_name(&recipe.name, &key.id(), 0);
    let out = TempDir::new("moe-pack-others").unwrap();
    let pid = std::process::id();
    let theirs: Vec<_> = (0..200)
        .map(|n| out.join(&format!(".{name}.tmp-{pid}-{n}")))
        .collect();
    for file in &theirs {
        std::fs::write(file, b"theirs").unwrap();
    }
    pack_checkpoint(&checkpoint, &recipe, out.path(), &options()).unwrap();
    PackCache::open(out.path(), &recipe, &key)
        .unwrap()
        .verify()
        .unwrap();
    for file in &theirs {
        assert_eq!(std::fs::read(file).unwrap(), b"theirs");
    }
    drop(dir);
}

/// The time of a file says when it was used last, and whoever clears up looks at every file by
/// itself: a part with an old time would go from a cache that is in use.
#[test]
fn every_part_is_marked_as_used() {
    let (dir, checkpoint) = checkpoint(8);
    let recipe = Recipe::fast_v0();
    let small = PackOptions {
        max_part_bytes: 96 * 1024,
        ..options()
    };
    let made = pack_checkpoint(&checkpoint, &recipe, dir.path(), &small).unwrap();
    assert!(made.files.len() >= 3);
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(90 * 24 * 3600);
    for file in &made.files {
        let file = std::fs::File::options().append(true).open(file).unwrap();
        file.set_modified(old).unwrap();
    }
    let cache = PackCache::open(dir.path(), &recipe, &made.key).unwrap();
    cache.tidy_others(u64::MAX);
    for file in &made.files {
        let used = std::fs::metadata(file).unwrap().modified().unwrap();
        let age = used.elapsed().unwrap_or_default();
        assert!(age.as_secs() < 3600, "{}: {age:?}", file.display());
    }
}

const WEIGHTS: &str = "consolidated.safetensors";

/// [`PackCache::check_sources`], and how often it read.
fn check(cache: &PackCache, dir: &Path) -> (moe_pack::Result<Sources>, usize) {
    let checkpoint = MistralCheckpoint::open(dir).unwrap();
    let mut read = 0;
    let found = cache.check_sources(&checkpoint, &mut |why, bytes| {
        assert!(why.contains(WEIGHTS) && bytes > 0, "{why}, {bytes}");
        read += 1;
    });
    (found, read)
}

fn copy_of(dir: &Path) -> TempDir {
    let copy = TempDir::new("moe-pack-copy").unwrap();
    for name in ["params.json", WEIGHTS] {
        std::fs::write(copy.join(name), std::fs::read(dir.join(name)).unwrap()).unwrap();
    }
    copy
}

fn is_foreign(found: moe_pack::Result<Sources>) -> bool {
    let error = found.unwrap_err();
    matches!(error.cache_error(), Some(CacheError::Sources(_)))
}

/// The checksum taken while packing is that of reading, with scales and in several parts. A copy
/// is read once and then known; one with a changed matrix is another model, with the same key.
#[test]
fn a_copy_keeps_its_cache_and_another_model_does_not() {
    let (dir, checkpoint) = checkpoint(10);
    let out = TempDir::new("moe-pack-sources").unwrap();
    let recipe = Recipe::dense8_v0();
    let small = PackOptions {
        max_part_bytes: 200 * 1024,
        ..options()
    };
    let made = pack_checkpoint(&checkpoint, &recipe, out.path(), &small).unwrap();
    assert!(made.files.len() >= 2);
    let cache = PackCache::open(out.path(), &recipe, &made.key).unwrap();
    let known = |dir: &Path, reads: usize| {
        let (found, read) = check(&cache, dir);
        assert_eq!((found.unwrap(), read), (Sources::Recorded, reads));
    };
    known(dir.path(), 0);
    let copy = copy_of(dir.path());
    known(copy.path(), 1);
    known(copy.path(), 0);

    // One byte of a packed matrix where the fingerprint does not look.
    let weight = checkpoint
        .weight_by_name("layers.2.attention.wk.weight")
        .unwrap();
    let file = &checkpoint.catalog().files()[0];
    let header = file.file_len() - file.data_len();
    let from = header + weight.tensor().info().begin;
    let sampled = |at: u64| {
        (0..16).any(|i| {
            let sample = header + (file.data_len() - 4096) * i / 15;
            (sample..sample + 4096).contains(&at)
        })
    };
    let at = (from..from + weight.raw().len() as u64).find(|at| !sampled(*at));
    let mut bytes = std::fs::read(copy.join(WEIGHTS)).unwrap();
    bytes[at.unwrap() as usize] ^= 1;
    std::fs::write(copy.join(WEIGHTS), bytes).unwrap();
    let changed = MistralCheckpoint::open(copy.path()).unwrap();
    let key = CacheKey::for_checkpoint(&changed, &recipe, FingerprintMode::Quick).unwrap();
    assert_eq!(key, made.key);
    let (found, read) = check(&cache, copy.path());
    assert!(is_foreign(found));
    assert_eq!(read, 1);
}

/// Last change of a file, its content or itself.
fn last_change(path: &Path) -> std::time::SystemTime {
    let meta = std::fs::metadata(path).unwrap();
    let modified = meta.modified().unwrap();
    #[cfg(unix)]
    let modified = {
        use std::os::unix::fs::MetadataExt as _;
        let since = std::time::Duration::new(
            meta.ctime().try_into().unwrap(),
            meta.ctime_nsec().try_into().unwrap(),
        );
        modified.max(std::time::UNIX_EPOCH + since)
    };
    modified
}

/// Waits until a file made in `dir` is younger than `path`. Linux can give two files the same time
/// if only milliseconds lie between them.
fn let_time_pass(path: &Path, dir: &Path) {
    let probe = dir.join("time");
    loop {
        std::fs::write(&probe, "").unwrap();
        let made = std::fs::metadata(&probe).unwrap().created();
        std::fs::remove_file(&probe).unwrap();
        if made.map_or(true, |made| made > last_change(path)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Without a usable record only the time tells, and that of the last use does not count.
#[test]
fn without_a_record_only_a_younger_cache_is_used() {
    let (dir, checkpoint) = checkpoint(11);
    let out = TempDir::new("moe-pack-no-record").unwrap();
    let_time_pass(&dir.join(WEIGHTS), out.path());
    let recipe = Recipe::fast_v0();
    let made = pack_checkpoint(&checkpoint, &recipe, out.path(), &options()).unwrap();
    let cache = PackCache::open(out.path(), &recipe, &made.key).unwrap();
    if std::fs::metadata(&made.files[0])
        .unwrap()
        .created()
        .is_err()
    {
        eprintln!("skipped: this file system does not tell when a file was made");
        return;
    }
    let record = out.join(&format!("fast-v0-{}.sources.json", made.key.id().short()));
    let good = std::fs::read_to_string(&record).unwrap();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
    let file = std::fs::File::options()
        .append(true)
        .open(&made.files[0])
        .unwrap();
    file.set_modified(later).unwrap();
    let copy = copy_of(dir.path());
    let id = "\"cache\": \"";
    let at = good.find(id).unwrap() + id.len();
    let other = if &good[at..=at] == "0" { "1" } else { "0" };
    let of_another = format!("{}{other}{}", &good[..at], &good[at + 1..]);
    for bad in [
        None,
        Some(""),
        Some(&good[..good.len() / 2]),
        Some(&of_another),
    ] {
        let _ = std::fs::remove_file(&record);
        if let Some(bad) = bad {
            std::fs::write(&record, bad).unwrap();
        }
        assert!(!cache.has_record());
        assert_eq!(check(&cache, dir.path()).0.unwrap(), Sources::Younger);
        let (found, read) = check(&cache, copy.path());
        assert!(is_foreign(found));
        assert_eq!(read, 0);
    }
    // It gets the record it would have had.
    let mut read = 0;
    cache
        .record_sources(&checkpoint, &mut |_, _| read += 1)
        .unwrap();
    assert_eq!(read, 1);
    assert_eq!(std::fs::read_to_string(&record).unwrap(), good);
    assert_eq!(check(&cache, copy.path()).0.unwrap(), Sources::Recorded);
    // The same time is not younger: nobody can tell which one was first. Last, because macOS moves
    // the time a file was made with it.
    std::fs::remove_file(&record).unwrap();
    file.set_modified(last_change(&dir.join(WEIGHTS))).unwrap();
    assert!(is_foreign(check(&cache, dir.path()).0));
}

/// Weights that change while they are packed: nobody knows what the cache holds.
#[test]
fn weights_that_change_under_the_work_are_not_kept() {
    let (dir, checkpoint) = checkpoint(12);
    let out = TempDir::new("moe-pack-changed").unwrap();
    let file = dir.join(WEIGHTS);
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    std::fs::write(&file, bytes).unwrap();
    let error =
        pack_checkpoint(&checkpoint, &Recipe::fast_v0(), out.path(), &options()).unwrap_err();
    assert!(error.to_string().contains("changed or replaced"), "{error}");
    assert!(file_names(out.path()).is_empty());
}

/// A record goes with its cache; one that is left over goes too, unless it may be new.
#[test]
fn records_go_with_their_cache() {
    let (_dir, checkpoint) = checkpoint(13);
    let out = TempDir::new("moe-pack-records").unwrap();
    let pack = |recipe: &Recipe| {
        let made = pack_checkpoint(&checkpoint, recipe, out.path(), &options()).unwrap();
        PackCache::open(out.path(), recipe, &made.key).unwrap()
    };
    drop(pack(&Recipe::fast_v0()));
    let cache = pack(&Recipe::dense8_v0());
    let id = "0123456789abcdef";
    let old = [
        format!("a-{id}.sources.json"),
        format!(".b-{id}.sources.json.tmp-1-0-1"),
    ];
    let kept = [
        format!("c-{id}.sources.json"),
        "my.sources.json".to_string(),
    ];
    for name in old.iter().chain(&kept) {
        std::fs::write(out.join(name), "x").unwrap();
    }
    let hours = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
    for name in old.iter().chain(&kept[1..]) {
        let file = std::fs::File::options().append(true).open(out.join(name));
        file.unwrap().set_modified(hours).unwrap();
    }
    cache.tidy_others(u64::MAX);
    let names = file_names(out.path());
    assert!(old.iter().all(|n| !names.contains(n)), "{names:?}");
    assert_eq!(names.len(), 6, "{names:?}");
    let removed = cache.tidy_others(0);
    assert_eq!(removed.len(), 1);
    let names = file_names(out.path());
    assert!(!names.iter().any(|n| n.starts_with("fast-v0")), "{names:?}");
    assert!(cache.has_record() && kept.iter().all(|n| names.contains(n)));
}
