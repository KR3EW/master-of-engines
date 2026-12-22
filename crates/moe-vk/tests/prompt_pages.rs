//! A prompt that goes on from a shared beginning reads its own pages only, whatever other
//! conversations do between two submissions of a chunk.
//!
//! Needs `MOE_TINY_MODEL_DIR` and no device: the driver that computes nothing. The bits are
//! compared in `prompt_bits.rs`.

use moe_core::prefill::PrefillRequest;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};

const MTP: PassOptions = PassOptions { mtp_context: true };

fn text(seed: u32, n: u32) -> Vec<u32> {
    (0..n)
        .map(|i| 1000 + (seed * 7919 + i * 104_729) % 100_000)
        .collect()
}

fn request(conversation: u64, tokens: Vec<u32>) -> PrefillRequest {
    PrefillRequest {
        conversation,
        tokens,
        checkpoints_at: Vec::new(),
        outputs: Vec::new(),
        options: MTP,
        chunk: 1024,
    }
}

fn read(vk: &mut VkBackend, c: u64, tokens: Vec<u32>) {
    let mut task = vk.prefill_begin(request(c, tokens)).unwrap();
    while !vk.prefill_step(&mut task).unwrap().done {}
}

fn write(vk: &mut VkBackend, c: u64, token: u32) {
    let row = Row {
        conversation: c,
        position: vk.committed_len(c).unwrap(),
        parent: None,
    };
    let row = RowRequest {
        row,
        token,
        logits: false,
    };
    vk.forward(&[row], &MTP).unwrap();
    vk.commit(&[0]).unwrap();
}

#[test]
fn a_chunk_reads_no_page_that_another_conversation_can_get() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 6,
        prefill_chunk: 1024,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut vk = VkBackend::open(std::path::Path::new(&dir), options).unwrap();
    for closed in [true, false] {
        // A held conversation, and somebody who writes and fills a page with the next token.
        vk.open(1).unwrap();
        read(&mut vk, 1, text(1, 256));
        let earlier = vk.checkpoint(1).unwrap();
        read(&mut vk, 1, text(4, 44));
        vk.open(3).unwrap();
        read(&mut vk, 3, text(3, 255));
        // A prompt with the same beginning: the pages are shared, the last one is begun.
        vk.fork(1, 2, None).unwrap();
        let mut task = vk.prefill_begin(request(2, text(2, 400))).unwrap();
        let step = vk.prefill_step(&mut task).unwrap();
        assert!(!step.done && task.is_native());
        let begun = vk.prompt_reads_beside_its_own();
        // Between two submissions the held one goes, or goes back, and the writer takes a page.
        if closed {
            vk.close(1).unwrap();
        } else {
            vk.rollback(1, &earlier).unwrap();
        }
        write(&mut vk, 3, 5000);
        write(&mut vk, 3, 5001);
        let later = vk.prompt_reads_beside_its_own();
        println!("closed {closed}: pages not its own {begun:?}, after the others {later:?}");
        assert_eq!(later, (0, Vec::new()));
        while !vk.prefill_step(&mut task).unwrap().done {}
        assert_eq!(vk.committed_len(2), Some(700));
        for c in [1, 2, 3] {
            let _ = vk.close(c);
        }
    }
}
