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

fn open() -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return None;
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
    Some(VkBackend::open(std::path::Path::new(&dir), options).unwrap())
}

#[test]
fn a_chunk_reads_no_page_that_another_conversation_can_get() {
    let Some(mut vk) = open() else {
        return;
    };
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

/// Several prompts in one chunk: all of them end together, giving up leaves every conversation
/// as it was, nobody else may touch them meanwhile, and no state slot is lost.
#[test]
fn prompts_that_share_a_chunk_end_or_go_back_together() {
    let Some(mut vk) = open() else {
        return;
    };
    vk.open(1).unwrap();
    read(&mut vk, 1, text(1, 300));
    vk.fork(1, 2, None).unwrap();
    for c in [3, 4, 5] {
        vk.open(c).unwrap();
    }
    read(&mut vk, 5, text(5, 60));
    let ask = |c: u64, n: u32| PrefillRequest {
        checkpoints_at: vec![if c == 2 { 304 } else { 32 }],
        ..request(c, text(10 + c as u32, n))
    };
    let requests = [ask(2, 40), ask(3, 270), ask(4, 33)];
    // Enough rounds to use up every slot if one got lost.
    for round in 0..60 {
        let mut tasks = vk
            .prefill_begin_joint(&requests)
            .unwrap()
            .expect("one chunk");
        assert!(
            vk.prefill_begin_joint(&requests).unwrap().is_none(),
            "one at a time"
        );
        // Recording is a step of its own.
        assert!(!vk.prefill_step_joint(&mut tasks).unwrap()[0].done);
        assert!(vk.close(3).is_err() && vk.fork(2, 9, None).is_err());
        write(&mut vk, 5, 5000);
        if round % 2 == 0 {
            // One gives up: all go back.
            let lens = tasks.into_iter().map(|t| vk.prefill_abort(t).unwrap());
            assert_eq!(lens.collect::<Vec<_>>(), [300, 0, 0]);
            continue;
        }
        let steps = loop {
            let steps = vk.prefill_step_joint(&mut tasks).unwrap();
            if steps[0].done {
                break steps;
            }
        };
        let committed: Vec<_> = steps
            .iter()
            .map(|s| (s.committed, s.checkpoints.len()))
            .collect();
        assert_eq!(committed, [(340, 1), (270, 1), (33, 1)]);
        assert!(tasks.iter().all(|t| t.is_finished()));
        drop(steps);
        for c in [2, 3, 4] {
            vk.close(c).unwrap();
        }
        vk.fork(1, 2, None).unwrap();
        vk.open(3).unwrap();
        vk.open(4).unwrap();
    }
    // Not for one alone, a long one, or the same conversation twice.
    for refused in [
        vec![ask(3, 200)],
        vec![ask(3, 200), ask(4, 1025)],
        vec![ask(3, 50), ask(3, 50)],
    ] {
        assert!(vk.prefill_begin_joint(&refused).unwrap().is_none());
    }
}
