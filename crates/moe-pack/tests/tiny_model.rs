//! Tests on the public tiny checkpoint and its rescaled variant `tiny-x32`.
//!
//! - `MOE_TINY_MODEL_DIR`: directory of `tiny-random/nemochonk-nano-95b-a7b-preview`;
//! - `MOE_TINY_X32_MODEL_DIR`: the rescaled variant of the tiny checkpoint (see
//!   `tests/golden/README.md`);
//! - `MOE_REFPY_PYTHON`: a Python with NumPy; if set, the reference is also run live.
//!
//! Tests skip themselves with a hint when their variable is not set.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use common::{env_dir, file_names};
use moe_format::testing::TempDir;
use moe_format::{MistralCheckpoint, WeightView};
use moe_pack::{
    Digest, PackCache, PackFormat, PackOptions, Recipe, SourceFingerprint, pack_checkpoint,
};
use serde::Deserialize;

/// Digests of the FP8-rounded weights as computed by an independent recomputation.
const FIXTURE: &str = include_str!("data/refpy-fp8.json");

#[derive(Deserialize, PartialEq, Debug)]
struct FixtureTensor {
    shape: Vec<usize>,
    sha256: Digest,
}

#[derive(Deserialize, PartialEq, Debug)]
struct Fixture {
    models: BTreeMap<String, BTreeMap<String, FixtureTensor>>,
}

/// SHA-256 of the values as little-endian `f32`, negative zero normalised to zero: the same
/// recipe as in the fixture.
fn value_digest(values: &[f32]) -> Digest {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| (v + 0.0).to_le_bytes())
        .collect();
    Digest::of(&bytes)
}

/// Packs with `exact` and compares every packed tensor with the reference re-computation.
fn exact_matches_refpy(dir: &Path) {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let source = SourceFingerprint::full(&dir.join("consolidated.safetensors")).unwrap();
    let expected = fixture
        .models
        .get(&source.digest.to_string())
        .unwrap_or_else(|| {
            panic!(
                "no reference digests for the checkpoint with SHA-256 {}; regenerate \
             tests/data/refpy-fp8.json",
                source.digest
            )
        });

    let checkpoint = MistralCheckpoint::open(dir).unwrap();
    let out = TempDir::new("moe-pack-tiny").unwrap();
    let recipe = Recipe::exact();
    let before = file_names(dir);
    let outcome =
        pack_checkpoint(&checkpoint, &recipe, out.path(), &PackOptions::default()).unwrap();
    assert_eq!(
        file_names(dir),
        before,
        "the model directory must stay untouched"
    );
    let cache = PackCache::open(out.path(), &recipe, &outcome.key).unwrap();
    cache.verify().unwrap();

    // Exactly the tensors with a qscale sidecar are packed, and each decodes to the weights
    // the reference computes with.
    assert_eq!(cache.len(), expected.len());
    assert_eq!(expected.len(), 21);
    let mut elements = 0;
    for (name, reference) in expected {
        let tensor = cache
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} is not in the cache"));
        assert_eq!(tensor.format(), PackFormat::Fp8E4m3);
        assert_eq!(tensor.shape(), reference.shape, "{name}");
        let decoded = tensor.decode_f32().unwrap();
        assert_eq!(value_digest(&decoded), reference.sha256, "{name}");
        elements += decoded.len();

        // The rounding is not a no-op on these checkpoints: the stored values are off the grid.
        let stored = WeightView::new(checkpoint.catalog(), name)
            .unwrap()
            .decode_f32()
            .unwrap();
        assert_ne!(value_digest(&stored), reference.sha256, "{name}");
    }
    assert_eq!(elements, 153_600);
    let (vs_stored, vs_normative) = outcome.report.totals();
    assert_eq!(vs_stored.elements, 153_600);
    // 144,578 of 153,600 stored values are off the grid (report of moe-format); rounding
    // changes exactly those.
    assert_eq!(vs_stored.changed, 144_578);
    assert_eq!(vs_normative.changed, 0);
}

#[test]
fn tiny_exact_matches_refpy() {
    let Some(dir) = env_dir("MOE_TINY_MODEL_DIR") else {
        return;
    };
    exact_matches_refpy(&dir);
}

#[test]
fn tiny_x32_exact_matches_refpy() {
    let Some(dir) = env_dir("MOE_TINY_X32_MODEL_DIR") else {
        return;
    };
    exact_matches_refpy(&dir);
}

/// Runs the reference live and compares its output with the stored fixture.
#[test]
fn fixture_is_what_refpy_computes() {
    let Some(python) = env_dir("MOE_REFPY_PYTHON") else {
        return;
    };
    let Some(dir) = env_dir("MOE_TINY_MODEL_DIR") else {
        return;
    };
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/make_refpy_fp8_fixture.py");
    let mut command = std::process::Command::new(python);
    command.arg(script).arg(&dir);
    if let Some(x32) = std::env::var_os("MOE_TINY_X32_MODEL_DIR").filter(|v| !v.is_empty()) {
        command.arg(x32);
    }
    let output = command.output().expect("run python");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let live: Fixture = serde_json::from_slice(&output.stdout).unwrap();
    let stored: Fixture = serde_json::from_str(FIXTURE).unwrap();
    for (model, tensors) in &live.models {
        assert_eq!(stored.models.get(model), Some(tensors), "model {model}");
    }
}

#[test]
fn tiny_fast_packs_reads_and_reports() {
    let Some(dir) = env_dir("MOE_TINY_MODEL_DIR") else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let out = TempDir::new("moe-pack-tiny-fast").unwrap();
    let recipe = Recipe::fast_v0();
    let outcome =
        pack_checkpoint(&checkpoint, &recipe, out.path(), &PackOptions::default()).unwrap();
    let cache = PackCache::open(out.path(), &recipe, &outcome.key).unwrap();
    cache.verify().unwrap();
    assert_eq!(cache.len(), outcome.report.tensors.len());
    assert_eq!(cache.len(), 63);
    assert!(cache.tensor("output.weight").is_some());
    assert!(cache.tensor("tok_embeddings.weight").is_none());
    assert!(cache.tensor("layers.3.experts.0.w1.weight").is_none());

    for class in outcome.report.by_class() {
        let relative = class.vs_normative.relative_sq_error();
        // Uniform random weights in ±0.02: errors of a uniform quantiser with max scaling.
        let bound = match class.format {
            PackFormat::Int8 => 5e-5,
            PackFormat::Int6 => 1e-3,
            PackFormat::Int5 => 4e-3,
            _ => 2e-2,
        };
        assert!(
            relative > 0.0 && relative < bound,
            "{}: {relative}",
            class.class
        );
        assert!(
            class.worst_tensor_relative_sq_error < bound * 2.0,
            "{}",
            class.class
        );
    }
    // Row-wise decoding of the head equals the whole decode.
    let head = cache.tensor("output.weight").unwrap();
    let all = head.decode_f32().unwrap();
    let mut rows = vec![0f32; 3 * 32];
    head.decode_rows_into(1000, 3, &mut rows).unwrap();
    assert_eq!(rows, all[1000 * 32..1003 * 32]);
}
