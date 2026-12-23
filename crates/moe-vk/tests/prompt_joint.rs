//! Prompts of several conversations in one chunk leave every one of them with the bits it gets
//! alone: state, keys, values, MTP rows, last hidden state and checkpoints. Short and long
//! rests, shared pages, contexts on both sides of the selection, and somebody who writes
//! between the submissions.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise. What needs no device is in
//! `prompt_pages.rs`.

use moe_core::prefill::{PrefillRequest, PrefillStep};
use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkCheckpoint, VkOptions};

const MTP: PassOptions = PassOptions { mtp_context: true };

fn open(test: &str) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let options = VkOptions {
        max_context: 4096,
        max_conversations: 12,
        max_checkpoints: 32,
        prefill_chunk: 4096,
        // As `moe serve` runs it: also a short rest after a held beginning is read as a prompt.
        reuse: true,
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

fn request(c: u64, tokens: Vec<u32>, checkpoints_at: Vec<u64>) -> PrefillRequest {
    PrefillRequest {
        conversation: c,
        tokens,
        checkpoints_at,
        outputs: Vec::new(),
        options: MTP,
        chunk: 4096,
    }
}

fn write(vk: &mut VkBackend, c: u64, token: u32) {
    let row = Row {
        conversation: c,
        position: vk.committed_len(c).unwrap(),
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

#[test]
fn prompts_read_together_have_the_bits_of_each_alone() {
    let Some(mut vk) = open("prompts_read_together") else {
        return;
    };
    // What the prompts go on from: nothing, a begun page, and a context that selects.
    let (short, long) = (tokens(31, 300), tokens(32, 2100));
    vk.open(100).unwrap();
    read(&mut vk, 100, &short, &[]);
    vk.open(101).unwrap();
    read(&mut vk, 101, &long, &[]);
    // Beginning, tokens to read, checkpoint after that many of them.
    let rounds: [&[(Option<u64>, usize, usize)]; 3] = [
        &[
            (None, 270, 256),
            (None, 33, 32),
            (None, 515, 4),
            (None, 64, 64),
            (None, 257, 200),
        ],
        &[
            (Some(100), 40, 36),
            (None, 300, 296),
            (Some(100), 1, 1),
            (Some(101), 90, 88),
        ],
        &[
            (Some(101), 31, 28),
            (Some(101), 260, 256),
            (Some(100), 700, 512),
        ],
    ];
    for (round, cases) in rounds.iter().enumerate() {
        let mut requests = Vec::new();
        for (i, &(from, n, at)) in cases.iter().enumerate() {
            let text = tokens(40 + 10 * round as u64 + i as u64, n);
            for c in [i as u64, 50 + i as u64] {
                match from {
                    Some(from) => vk.fork(from, c, None).unwrap(),
                    None => vk.open(c).unwrap(),
                }
            }
            let at = vk.committed_len(i as u64).unwrap() + at as u64;
            requests.push(request(i as u64, text, vec![at]));
        }
        // Each alone.
        let alone: Vec<_> = requests
            .iter()
            .map(|r| {
                let c = 50 + r.conversation;
                let points = read(&mut vk, c, &r.tokens, &r.checkpoints_at);
                let end = vk.export_state(c).unwrap();
                vk.rollback(c, &points[0]).unwrap();
                let point = vk.export_state(c).unwrap();
                vk.close(c).unwrap();
                (end, point)
            })
            .collect();
        vk.open(200).unwrap();
        read(&mut vk, 200, &tokens(77, 255), &[]);
        let mut tasks = vk
            .prefill_begin_joint(&requests)
            .unwrap()
            .expect("one chunk");
        let mut steps: Vec<PrefillStep<VkCheckpoint>>;
        let mut n = 0;
        loop {
            steps = vk.prefill_step_joint(&mut tasks).unwrap();
            n += 1;
            if steps[0].done {
                break;
            }
            // Others write meanwhile.
            write(&mut vk, 200, 5000 + n);
        }
        for ((r, step), (end, point)) in requests.iter().zip(steps).zip(&alone) {
            let c = r.conversation;
            let d = differ(&vk.export_state(c).unwrap(), end);
            let (at, cp) = &step.checkpoints[0];
            assert_eq!(*at, r.checkpoints_at[0]);
            vk.rollback(c, cp).unwrap();
            let p = differ(&vk.export_state(c).unwrap(), point);
            println!(
                "round {round}, {} tokens: {d} and {p} values differ",
                r.tokens.len()
            );
            assert_eq!((d, p), (0, 0), "round {round}, conversation {c}");
            // It goes on like any other.
            write(&mut vk, c, 6000);
            vk.close(c).unwrap();
        }
        vk.close(200).unwrap();
    }
}
