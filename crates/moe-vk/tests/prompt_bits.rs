//! A prompt that goes on from a shared beginning gets the bits of a cold read, even when the
//! page it shared is written by somebody else while its first chunk runs. The pages alone are
//! followed in `prompt_pages.rs`.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise.

use moe_core::prefill::PrefillRequest;
use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkCheckpoint, VkOptions};

const MTP: PassOptions = PassOptions { mtp_context: true };

fn open(test: &str) -> Option<VkBackend> {
    open_with(test, false)
}

fn open_with(test: &str, blocks: bool) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let options = VkOptions {
        max_context: 4096,
        max_conversations: 3,
        prefill_chunk: 1024,
        blocks,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    VkBackend::open(std::path::Path::new(&dir), options)
        .map_err(|e| eprintln!("SKIP {test}: no usable Vulkan backend ({e})"))
        .ok()
}

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            1000 + (s % 100_000) as u32
        })
        .collect()
}

/// Reads `tokens` after what the conversation holds; the checkpoints asked for.
fn read(vk: &mut VkBackend, c: u64, tokens: &[u32], at: &[u64]) -> Vec<VkCheckpoint> {
    let mut task = vk
        .prefill_begin(PrefillRequest {
            conversation: c,
            tokens: tokens.to_vec(),
            checkpoints_at: at.to_vec(),
            outputs: Vec::new(),
            options: MTP,
            chunk: 1024,
        })
        .unwrap();
    assert!(task.is_native());
    let mut points = Vec::new();
    loop {
        let step = vk.prefill_step(&mut task).unwrap();
        points.extend(step.checkpoints.into_iter().map(|(_, p)| p));
        if step.done {
            return points;
        }
    }
}

/// Values whose bits differ.
fn differ(a: &ConversationState, b: &ConversationState) -> usize {
    assert_eq!(a.tokens, b.tokens);
    let count = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let gdp = a.gdp.iter().zip(&b.gdp);
    let rows = a.attn.iter().zip(&b.attn).chain(a.mtp.iter().zip(&b.mtp));
    gdp.map(|(x, y)| count(&x.z, &y.z) + count(&x.window, &y.window))
        .chain(rows.map(|(x, y)| count(&x.k, &y.k) + count(&x.v, &y.v) + count(&x.ki, &y.ki)))
        .sum::<usize>()
        + count(&a.last_hidden, &b.last_hidden)
}

/// A prompt goes on from a beginning it shares with a held conversation. While its first chunk
/// runs, the held one is closed or goes back and a third one writes into the page it left.
#[test]
fn a_shared_page_that_changes_hands_leaves_the_bits() {
    let Some(mut vk) = open("a_shared_page_that_changes_hands") else {
        return;
    };
    let prompt = tokens(21, 700);
    vk.open(1).unwrap();
    read(&mut vk, 1, &prompt, &[]);
    let cold = vk.export_state(1).unwrap();
    vk.close(1).unwrap();
    for closed in [true, false] {
        vk.open(1).unwrap();
        let points = read(&mut vk, 1, &prompt[..300], &[256]);
        vk.open(3).unwrap();
        read(&mut vk, 3, &tokens(22, 255), &[]);
        vk.fork(1, 2, None).unwrap();
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: 2,
                tokens: prompt[300..].to_vec(),
                checkpoints_at: Vec::new(),
                outputs: Vec::new(),
                options: MTP,
                chunk: 1024,
            })
            .unwrap();
        assert!(!vk.prefill_step(&mut task).unwrap().done && task.is_native());
        if closed {
            vk.close(1).unwrap();
        } else {
            vk.rollback(1, &points[0]).unwrap();
        }
        for (i, &token) in tokens(23, 40).iter().enumerate() {
            let row = Row {
                conversation: 3,
                position: 255 + i as u64,
                parent: None,
            };
            let request = RowRequest {
                row,
                token,
                logits: false,
            };
            vk.forward(&[request], &MTP).unwrap();
            vk.commit(&[0]).unwrap();
        }
        while !vk.prefill_step(&mut task).unwrap().done {}
        let d = differ(&vk.export_state(2).unwrap(), &cold);
        println!("the held one closed: {closed}, {d} values differ");
        assert_eq!(d, 0, "closed: {closed}");
        for c in [1, 2, 3] {
            let _ = vk.close(c);
        }
    }
}

/// A block of which a commit keeps the first rows leaves the state of plain writing: the state
/// inside the block in front of them, and the few rows behind it once more. The prompt path
/// computes exactly here, so the bits are the same.
#[test]
fn a_block_cut_anywhere_leaves_the_state_of_writing() {
    let Some(mut vk) = open_with("a_block_cut_anywhere_leaves_the_state_of_writing", true) else {
        return;
    };
    let (prompt, copied) = (tokens(3, 300), tokens(4, 64));
    vk.open(1).unwrap();
    read(&mut vk, 1, &prompt, &[]);
    let chain = |c: u64, at: usize, tokens: &[u32]| -> Vec<RowRequest> {
        (0u32..)
            .zip(tokens)
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: c,
                    position: (at + i as usize) as u64,
                    parent: i.checked_sub(1),
                },
                token,
                logits: false,
            })
            .collect()
    };
    let all = |n: usize| (0..n as u32).collect::<Vec<_>>();
    for keep in [1usize, 7, 8, 13, 40, 47, 56, 63, 64] {
        vk.fork(1, 2, None).unwrap();
        vk.forward(&chain(2, 300, &copied), &MTP).unwrap();
        vk.commit(&all(keep)).unwrap();
        assert_eq!(vk.committed_len(2), Some(300 + keep as u64));
        assert_eq!(vk.last.prefill_recomputed_rows as usize, keep % 8, "{keep}");
        let block = vk.export_state(2).unwrap();
        vk.close(2).unwrap();
        vk.fork(1, 2, None).unwrap();
        for (k, part) in copied[..keep].chunks(8).enumerate() {
            vk.forward(&chain(2, 300 + 8 * k, part), &MTP).unwrap();
            vk.commit(&all(part.len())).unwrap();
        }
        assert_eq!(differ(&block, &vk.export_state(2).unwrap()), 0, "{keep}");
        vk.close(2).unwrap();
    }
}
