//! A commit for which the memory runs out in a later one of several stores. Needs
//! `MOE_TINY_MODEL_DIR` and no device: the driver that computes nothing.

use moe_core::prefill::PrefillRequest;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::null_driver;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

fn write(vk: &mut VkBackend, token: u32) {
    let row = Row {
        conversation: 1,
        position: vk.committed_len(1).unwrap(),
        parent: None,
    };
    let request = RowRequest {
        row,
        token,
        logits: false,
    };
    vk.forward(&[request], &OPTIONS).unwrap();
}

fn read(vk: &mut VkBackend, conversation: u64, tokens: u32) {
    let mut task = vk
        .prefill_begin(PrefillRequest {
            conversation,
            tokens: (0..tokens).map(|i| 1000 + i).collect(),
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            options: OPTIONS,
            chunk: 1024,
        })
        .unwrap();
    while !vk.prefill_step(&mut task).unwrap().done {}
}

/// The conversation keeps its length, and the states of the pass go back every time: far more
/// failures than there are places for states, then the same token is written.
#[test]
fn a_commit_without_memory_leaves_nothing_behind() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    null_driver::enable(WALK_DEVICES[0]);
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 2,
        prefill_chunk: 1024,
        page_tokens: 256,
        pages_per_buffer: 1,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut vk = VkBackend::open(std::path::Path::new(&dir), options).unwrap();
    vk.open(1).unwrap();
    // The store of the MTP block is one row behind: its next row needs a new page, the one of
    // the layer before it does not and is written first.
    read(&mut vk, 1, 257);
    let rows = |vk: &mut VkBackend| {
        let state = vk.export_state(1).unwrap();
        state.attn.iter().map(|a| a.k.len()).collect::<Vec<_>>()
    };
    let before = rows(&mut vk);
    // More failures than there are places for states.
    for _ in 0..200 {
        write(&mut vk, 5000);
        // A page is two buffers.
        null_driver::let_memory_run_out_after(1);
        let failed = vk.commit(&[0]).is_err();
        null_driver::let_memory_run_out_after(u64::MAX);
        assert!(failed);
        assert_eq!(vk.committed_len(1), Some(257));
        assert_eq!(rows(&mut vk), before);
    }
    write(&mut vk, 5000);
    vk.commit(&[0]).unwrap();
    assert_eq!(vk.committed_len(1), Some(258));
    assert!(rows(&mut vk)[0] > before[0]);
}
