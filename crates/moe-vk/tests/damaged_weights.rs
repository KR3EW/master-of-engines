//! A load that compares the weight files with their checksums ends with the name of the damaged
//! file, and one that finds none has the same model as ever.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise.

use std::path::Path;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_format::testing::TempDir;
use moe_vk::backend::{VkBackend, VkOptions};

fn open(dir: &Path, keep: Option<&Path>) -> moe_vk::Result<VkBackend> {
    let mut options = VkOptions {
        max_context: 256,
        max_pass_rows: 8,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    options.load.check_weights = keep.map(Path::to_path_buf);
    VkBackend::open(dir, options)
}

fn logits(b: &mut VkBackend) -> Vec<f32> {
    b.open(1).unwrap();
    let row = Row {
        conversation: 1,
        position: 0,
        parent: None,
    };
    let rows = [RowRequest {
        row,
        token: 1005,
        logits: true,
    }];
    let out = b.forward(&rows, &PassOptions::default()).unwrap();
    out.logits(0).unwrap().to_vec()
}

#[test]
fn a_damaged_file_ends_the_load() {
    let Some(tiny) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP damaged_weights: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let mut plain = match open(Path::new(&tiny), None) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP damaged_weights: no usable Vulkan backend ({e})");
            return;
        }
    };
    let dir = TempDir::new("damaged").unwrap();
    let (model, keep) = (dir.join("model"), dir.join("keep"));
    std::fs::create_dir(&model).unwrap();
    for entry in std::fs::read_dir(&tiny).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let to = model.join(path.file_name().unwrap());
            std::fs::write(to, std::fs::read(&path).unwrap()).unwrap();
        }
    }
    let mut first = open(&model, Some(&keep)).unwrap();
    assert_eq!(first.model().report.checked.as_ref().unwrap().new_files, 1);
    assert_eq!(logits(&mut first), logits(&mut plain));
    drop(first);
    let again = open(&model, Some(&keep)).unwrap();
    let checked = again.model().report.checked.clone().unwrap();
    assert!(checked.new_files == 0 && checked.compared_bytes > 0);
    drop(again);
    let weights = model.join("consolidated.safetensors");
    let modified = std::fs::metadata(&weights).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(&weights).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&weights, bytes).unwrap();
    let file = std::fs::File::options().write(true).open(&weights).unwrap();
    file.set_modified(modified).unwrap();
    match open(&model, Some(&keep)) {
        Err(moe_vk::Error::Damaged(m)) => assert!(m.contains("consolidated"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("a damaged file was loaded"),
    }
}
