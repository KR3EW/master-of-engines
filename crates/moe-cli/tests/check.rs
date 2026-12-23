//! `moe check` on a copy of the tiny model: fine, fine again, and damaged.

use std::path::Path;
use std::process::Command;

use moe_format::testing::TempDir;

fn check(model: &Path, keep: &Path) -> (bool, String) {
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .arg("check")
        .arg(model)
        .arg("--keep")
        .arg(keep)
        .output()
        .unwrap();
    let text = [done.stdout, done.stderr].concat();
    (
        done.status.success(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[test]
fn a_damaged_model_is_named() {
    let Some(tiny) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let dir = TempDir::new("moe-check").unwrap();
    let (model, keep) = (dir.join("model"), dir.join("keep"));
    std::fs::create_dir(&model).unwrap();
    let mut weights = None;
    for entry in std::fs::read_dir(tiny).unwrap() {
        let path = entry.unwrap().path();
        if !path.is_file() {
            continue;
        }
        let to = model.join(path.file_name().unwrap());
        std::fs::write(&to, std::fs::read(&path).unwrap()).unwrap();
        if to.extension().is_some_and(|e| e == "safetensors") {
            weights = Some(to);
        }
    }
    let weights = weights.unwrap();
    let (fine, text) = check(&model, &keep);
    assert!(fine && text.contains("\"first_seen\":1"), "{text}");
    let (fine, text) = check(&model, &keep);
    assert!(fine && text.contains("\"first_seen\":0"), "{text}");
    // One bit in the middle, with the times of before.
    let modified = std::fs::metadata(&weights).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(&weights).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&weights, bytes).unwrap();
    let file = std::fs::File::options().write(true).open(&weights).unwrap();
    file.set_modified(modified).unwrap();
    let (fine, text) = check(&model, &keep);
    assert!(!fine && text.contains("damaged weight file"), "{text}");
}
