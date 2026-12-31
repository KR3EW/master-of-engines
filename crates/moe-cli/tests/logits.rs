//! `moe logits` seen from outside, on the reference backend: the files hold the bits the model
//! gives, however they were made.
//!
//! Needs `MOE_TINY_MODEL_DIR`.

use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use moe_core::{Backend as _, PassOptions, Row, RowRequest};
use moe_format::testing::TempDir;
use moe_pack::Recipe;
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};
use serde_json::{Value, json};

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

/// Tokens without a pattern a cache could hide behind.
fn ids(n: u32, seed: u32) -> Vec<u32> {
    (0..n)
        .map(|i| (i * 7919 + seed * 104_729) % 30_000 + 100)
        .collect()
}

/// A long sequence with gaps between the places, one whose places begin at once, a short one.
fn sequences() -> Vec<(Vec<u32>, Vec<usize>)> {
    vec![
        (ids(150, 1), vec![70, 71, 72, 90, 149, 150]),
        (ids(12, 2), vec![1, 2, 11]),
        (ids(5, 3), (1..=5).collect()),
    ]
}

fn write_input(dir: &Path) -> PathBuf {
    let file = dir.join("input.jsonl");
    let lines = sequences().into_iter().map(|(ids, positions)| {
        // The places of the last one are the default.
        match ids.len() {
            5 => json!({"ids": ids}).to_string(),
            _ => json!({"w": 1, "ids": ids, "positions": positions}).to_string(),
        }
    });
    std::fs::write(&file, lines.collect::<Vec<_>>().join("\n")).unwrap();
    file
}

fn command(model: &Path, input: &Path, out: &Path, more: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_moe"));
    c.args(["logits", "--backend", "reference", "--model"])
        .arg(model)
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(out)
        .args(more);
    c
}

fn run(model: &Path, input: &Path, out: &Path, more: &[&str]) -> (Output, String) {
    let done = command(model, input, out, more).output().unwrap();
    let log = String::from_utf8_lossy(&done.stderr).into_owned();
    (done, log)
}

fn files(out: &Path) -> Vec<Vec<u8>> {
    (0..sequences().len())
        .map(|i| std::fs::read(out.join(format!("window-{i:03}.f32"))).unwrap())
        .collect()
}

/// The rows of a sequence computed in one pass over all of its tokens, without any prompt path,
/// state between passes or file.
fn at_once(backend: &mut RefBackend, ids: &[u32], positions: &[usize]) -> Vec<u8> {
    backend.open(1).unwrap();
    let rows: Vec<RowRequest> = (0u32..)
        .zip(ids)
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: u64::from(i),
                parent: i.checked_sub(1),
            },
            token,
            logits: true,
        })
        .collect();
    let out = backend.forward(&rows, &PassOptions::default()).unwrap();
    let wanted = positions.iter().flat_map(|p| out.logits(p - 1).unwrap());
    let bytes = wanted.flat_map(|v| v.to_le_bytes()).collect();
    backend.close(1).unwrap();
    bytes
}

#[test]
fn the_files_hold_the_bits_of_the_model() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-logits").unwrap();
    let input = write_input(base.path());
    let recipe = Recipe::fast_v0();
    let mut seen = Vec::new();
    for (tier, source) in [
        ("exact", WeightSource::Checkpoint(WeightMode::Fp8)),
        ("fast-v0", WeightSource::Recipe(&recipe)),
    ] {
        let mut backend = RefBackend::new(RefModel::load_from(&model, source).unwrap());
        let want: Vec<Vec<u8>> = sequences()
            .iter()
            .map(|(ids, positions)| at_once(&mut backend, ids, positions))
            .collect();
        for rows in ["1", "3", "8"] {
            let out = base.path().join(format!("{tier}-{rows}"));
            let (done, log) = run(&model, &input, &out, &["--tier", tier, "--rows", rows]);
            assert!(done.status.success(), "{log}");
            assert!(files(&out) == want, "{tier}, {rows} tokens per pass");
            let manifest = std::fs::read(out.join("manifest.json")).unwrap();
            let manifest: Value = serde_json::from_slice(&manifest).unwrap();
            assert_eq!(manifest["complete"], true);
            let vocab = manifest["settings"]["vocab"].as_u64().unwrap() as usize;
            for ((entry, bytes), (_, positions)) in manifest["windows"]
                .as_array()
                .unwrap()
                .iter()
                .zip(&want)
                .zip(sequences())
            {
                assert_eq!(bytes.len(), positions.len() * vocab * 4);
                assert_eq!(entry["positions"], json!(positions));
                assert_eq!(
                    entry["sha256"],
                    moe_pack::Digest::of(bytes).to_string().as_str()
                );
            }
        }
        // Weights that make no difference would prove nothing.
        assert!(!seen.contains(&want));
        seen.push(want);
    }
}

#[test]
fn an_interrupted_run_goes_on_and_never_mixes_two_measurements() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-logits-again").unwrap();
    let input = write_input(base.path());
    let whole = base.path().join("whole");
    let (done, log) = run(&model, &input, &whole, &["--tier", "exact"]);
    assert!(done.status.success(), "{log}");
    let (want, manifest) = (files(&whole), std::fs::read(whole.join("manifest.json")));
    let manifest = manifest.unwrap();

    // Killed when the first file is there.
    let out = base.path().join("killed");
    let mut child = command(&model, &input, &out, &["--tier", "exact"])
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let mut log = BufReader::new(child.stderr.take().unwrap())
        .lines()
        .map_while(Result::ok);
    assert!(log.any(|l| l.contains("window-000.f32")));
    child.kill().unwrap();
    child.wait().unwrap();
    // What a write in progress leaves, and a file that was damaged since.
    std::fs::write(out.join("window-002.part"), b"half").unwrap();
    let (done, log) = run(&model, &input, &out, &["--tier", "exact"]);
    assert!(done.status.success(), "{log}");
    assert!(!log.contains("window-000.f32"), "computed again: {log}");
    assert!(files(&out) == want);
    assert!(std::fs::read(out.join("manifest.json")).unwrap() == manifest);
    assert!(!out.join("window-002.part").exists());

    let mut bad = want[1].clone();
    bad[100] ^= 1;
    std::fs::write(out.join("window-001.f32"), &bad).unwrap();
    let (done, log) = run(&model, &input, &out, &["--tier", "exact"]);
    assert!(done.status.success(), "{log}");
    let again: Value = serde_json::from_slice(&done.stdout).unwrap();
    assert_eq!(again["computed_rows"], 3);
    assert!(files(&out) == want);

    // Other weights, another way through the same directory: refused, and nothing changes.
    for (more, why) in [
        (&["--tier", "fast-v0"][..], "weights"),
        (&["--tier", "exact", "--rows", "2"], "tokens_per_pass"),
    ] {
        let (done, log) = run(&model, &input, &out, more);
        assert!(!done.status.success());
        assert!(
            log.contains("another measurement") && log.contains(why),
            "{log}"
        );
        assert!(files(&out) == want);
    }
}

/// A server takes the usual weights where the better ones cannot be made. A measurement would then
/// name the wrong ones.
#[test]
fn no_other_weights_stand_in() {
    let Some(model) = model_dir() else { return };
    let base = TempDir::new("moe-logits-weights").unwrap();
    let input = write_input(base.path());
    let blocked = input.join("no-directory");
    let blocked = blocked.to_str().unwrap();
    let out = base.path().join("out");
    let more = ["--tier", "fast-v0", "--calibrate", "--pack-cache", blocked];
    let (done, log) = run(&model, &input, &out, &more);
    assert!(!done.status.success());
    assert!(log.contains("nothing is measured with others"), "{log}");
    assert!(!out.join("manifest.json").exists());
}

/// Another model under the same names and with the same sizes, and a recipe file that was edited:
/// what is finished belongs to the old one.
#[test]
fn a_replaced_model_or_recipe_is_another_measurement() {
    use std::io::{Seek as _, SeekFrom, Write as _};
    let Some(tiny) = model_dir() else { return };
    let base = TempDir::new("moe-logits-replaced").unwrap();
    let input = write_input(base.path());
    let model = base.path().join("model");
    std::fs::create_dir(&model).unwrap();
    let mut weights = PathBuf::new();
    for name in ["params.json", "tekken.json", "consolidated.safetensors"] {
        weights = model.join(name);
        std::fs::copy(tiny.join(name), &weights).unwrap();
    }
    let refused = |out: &Path, more: &[&str], what: &str| {
        std::fs::remove_file(out.join("window-001.f32")).unwrap();
        let (done, log) = run(&model, &input, out, more);
        assert!(!done.status.success(), "{log}");
        assert!(
            log.contains("another measurement") && log.contains(what),
            "{log}"
        );
        assert!(!out.join("window-001.f32").exists());
    };

    let recipe = base.path().join("mine.json");
    let write = |r: &Recipe| std::fs::write(&recipe, serde_json::to_string(r).unwrap()).unwrap();
    write(&Recipe::fast_v0());
    let tier = ["--tier", recipe.to_str().unwrap()];
    let out = base.path().join("recipe");
    let (done, log) = run(&model, &input, &out, &tier);
    assert!(done.status.success(), "{log}");
    write(&Recipe::dense8_v0());
    refused(&out, &tier, "weights");

    let out = base.path().join("model-files");
    let (done, log) = run(&model, &input, &out, &["--tier", "exact"]);
    assert!(done.status.success(), "{log}");
    let bytes = std::fs::metadata(&weights).unwrap().len();
    let mut file = std::fs::File::options().write(true).open(&weights).unwrap();
    file.seek(SeekFrom::Start(bytes - 4096)).unwrap();
    file.write_all(&[1; 4096]).unwrap();
    drop(file);
    assert_eq!(std::fs::metadata(&weights).unwrap().len(), bytes);
    refused(&out, &["--tier", "exact"], "model");
}
