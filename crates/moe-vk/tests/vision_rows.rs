//! Places in pictures on the way into the text model: if the vectors of a picture are the
//! embedding rows of some tokens, a prompt with the picture gives the bits of the prompt with
//! those tokens, on the write path, on the prompt path and in the MTP block.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PICTURE_TOKENS, PassOptions, Row, RowRequest};
use moe_format::{MistralCheckpoint, TensorKey};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::vision::VisionOptions;
use moe_vk::{DeviceConfig, Gpu};

/// Logits of the last row and MTP drafts after it, as bits.
fn read(b: &mut impl Backend, conversation: u64, tokens: &[u32]) -> (Vec<u32>, Vec<u32>) {
    b.open(conversation).unwrap();
    let n = tokens.len();
    let rows: Vec<RowRequest> = tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation,
                position: i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: i + 1 == n,
        })
        .collect();
    // Drafts need the MTP block to read every row from the first one on.
    let options = PassOptions { mtp_context: true };
    let pass = b.forward(&rows, &options).unwrap();
    let logits = pass
        .logits(n - 1)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    b.commit(&(0..n as u32).collect::<Vec<_>>()).unwrap();
    let drafts = b.mtp_draft(conversation, 77, 2).unwrap().tokens;
    b.close(conversation).unwrap();
    (logits, drafts)
}

#[test]
fn vectors_equal_to_table_rows_give_the_same_bits() {
    let name = "vectors_equal_to_table_rows_give_the_same_bits";
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    // Through the way `moe serve` takes: `backend_support::backend` builds the backend around
    // the text model alone and would leave the encoder out.
    let options = VkOptions {
        device: backend_support::test_device(&DeviceConfig::default()),
        cache_dir: Some(std::env::temp_dir().join("moe-vk-test-cache")),
        max_context: 4096,
        vision: Some(VisionOptions {
            matrix: false,
            ..VisionOptions::default()
        }),
        ..VkOptions::default()
    };
    if let Err(e) = Gpu::new(options.device.clone()) {
        eprintln!("SKIP {name}: no usable Vulkan device ({e})");
        return;
    }
    let mut b = VkBackend::open(&dir, options).unwrap();
    let checkpoint = MistralCheckpoint::open(dir).unwrap();
    let table = checkpoint.weight(&TensorKey::TokenEmbedding).unwrap();
    let table = table.decode_f32().unwrap();
    let d = b.desc().dim;
    // Six words stand for the picture, in the middle of a prompt.
    let words: Vec<u32> = (0..40).map(|i| 1000 + 37 * i).collect();
    let picture = 9..15;
    let vectors = words[picture.clone()]
        .iter()
        .flat_map(|&t| table[t as usize * d..][..d].to_vec())
        .collect();
    let first = PICTURE_TOKENS + 500;
    let mut places = words.clone();
    places[picture]
        .iter_mut()
        .zip(first..)
        .for_each(|(t, n)| *t = n);

    let encoder = b.pictures().expect("the encoder is loaded");
    encoder.hold_picture(first, vectors).unwrap();
    // The write path, then the prompt path from the first row on.
    for (conversation, threshold) in [(1, u32::MAX), (3, 1)] {
        b.set_prefill_threshold(threshold);
        let want = read(&mut b, conversation, &words);
        let got = read(&mut b, conversation + 1, &places);
        assert_eq!(got, want, "threshold {threshold}");
    }
    b.pictures().unwrap().release_picture(first);
    b.open(9).unwrap();
    let row = RowRequest {
        row: Row {
            conversation: 9,
            position: 0,
            parent: None,
        },
        token: first,
        logits: true,
    };
    assert!(b.forward(&[row], &PassOptions::default()).is_err());
}
