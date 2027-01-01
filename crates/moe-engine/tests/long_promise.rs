//! What a backend with growing memory promises a prompt it keeps: whoever is let in can be read to
//! the end, with the buffers for reading that grow with the context and the window of the draft
//! block. With the driver that computes nothing: tokens mean nothing here, memory and its use do.
//!
//! Needs `MOE_TINY_MODEL_DIR` and no device; skips otherwise.

use std::path::PathBuf;

use moe_core::Backend as _;
use moe_core::prefill::PrefillRequest;
use moe_engine::{
    Engine, EngineConfig, ExactReuse, Finish, HOLD_ALL, Policy, Request, SamplerParams,
};
use moe_vk::backend::memory::{GrowOptions, Machine};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

const RESERVE: u64 = 16 << 30;
const CONTEXT: u32 = 16_384;
const CLASS: u32 = 4096;

fn model(test: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

fn open(dir: &std::path::Path, machine: Machine, draft_window: Option<u32>) -> VkBackend {
    try_open(dir, machine, draft_window).expect("backend")
}

/// An error where the machine has not even room for the start.
fn try_open(
    dir: &std::path::Path,
    machine: Machine,
    draft_window: Option<u32>,
) -> Result<VkBackend, moe_vk::Error> {
    let walk = moe_vk::device::WALK_DEVICES[0];
    moe_vk::null_driver::enable(walk);
    let mut options = VkOptions {
        max_context: CONTEXT,
        max_pass_rows: 32,
        prefill_chunk: 1024,
        record_sources: true,
        blocks: true,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        prefill: moe_vk::prefill::run::PrefillOptions {
            attn_union: Some(UnionOptions {
                tile: 4,
                batch: 64,
                products: Products::Twin { tm: 64, tn: 64 },
            }),
            ..Default::default()
        },
        grow: Some(GrowOptions {
            tokens: 57_344,
            host_reserve: RESERVE,
            host_floor: RESERVE,
            classes: vec![CLASS, CONTEXT],
            segment_pages: 4,
            idle_release: None,
            draft_window,
            machine: Some(machine),
        }),
        ..VkOptions::default()
    };
    options.device.sparse_buffers = true;
    options.device.cache_walk =
        Some(moe_vk::device::WalkDevice::from_name(walk.name).expect("device"));
    options.hold(2, 1);
    options.max_conversations = 64;
    VkBackend::open(dir, options)
}

fn words(c: u32, len: u32) -> Vec<u32> {
    (0..len)
        .map(|i| 1000 + (i * 7 + c * 1013) % 90_000)
        .collect()
}

/// Reads `len` tokens into conversation `c`.
fn read(vk: &mut VkBackend, c: u64, len: u32) -> Result<(), String> {
    let mut task = vk
        .prefill_begin(PrefillRequest {
            conversation: c,
            tokens: words(c as u32, len),
            options: moe_core::PassOptions { mtp_context: true },
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            chunk: 1024,
        })
        .map_err(|e| format!("not begun: {e}"))?;
    while !vk
        .prefill_step(&mut task)
        .map_err(|e| format!("not finished: {e}"))?
        .done
    {}
    Ok(())
}

/// Bytes of a segment of 1024 tokens, and those the buffers for reading grow by.
fn sizes(dir: &std::path::Path) -> (u64, u64) {
    let machine = Machine::from(RESERVE + (64 << 30)).with_reading();
    let mut vk = open(dir, machine.clone(), None);
    vk.open(1).unwrap();
    let state = vk.memory_state().expect("growing memory");
    let segment = state.segment_bytes / (state.tokens / 1024).max(1);
    read(&mut vk, 1, CLASS + 1).unwrap();
    vk.memory_urgent();
    let state = vk.memory_state().unwrap();
    assert_eq!(state.prefill_context, CONTEXT);
    (segment, machine.taken() - state.segment_bytes)
}

/// Every prompt that is let in by the number of tokens that are left is read to the end, on
/// machines with a little more memory each.
fn promises_hold(test: &str, draft_window: Option<u32>) {
    let Some(dir) = model(test) else { return };
    let (segment, grows) = sizes(&dir);
    println!("a segment has {segment} bytes, the buffers grow by {grows}");
    let (mut kept, mut refused, mut broken) = (0, 0, Vec::new());
    for quarter in (8..200u64).step_by(3) {
        let room = quarter * segment / 4;
        for len in [3000, 5000, 9000, 16_000] {
            // Beside conversations that write, which take pages of the draft block too.
            for others in [0, 3] {
                let machine = Machine::from(RESERVE + room).with_reading();
                let Ok(mut vk) = try_open(&dir, machine, draft_window) else {
                    refused += 1;
                    continue;
                };
                let others = 1..=others;
                if others.clone().any(|c| {
                    vk.open(c).unwrap();
                    vk.tokens_left_to_read(300) < 300 || read(&mut vk, c, 300).is_err()
                }) {
                    continue;
                }
                vk.open(9).unwrap();
                if vk.tokens_left_to_read(len.into()) < len.into() {
                    refused += 1;
                    continue;
                }
                match read(&mut vk, 9, len) {
                    Ok(()) => kept += 1,
                    Err(e) => broken.push(format!("{quarter}/4, {len} beside {others:?}: {e}")),
                }
            }
        }
    }
    println!("{kept} kept, {refused} refused, {} broken", broken.len());
    assert!(kept > 0 && refused > 0);
    assert!(broken.is_empty(), "{} broken: {broken:#?}", broken.len());
}

#[test]
fn a_long_prompt_that_is_let_in_is_read_to_the_end() {
    promises_hold("a_long_prompt_that_is_let_in_is_read_to_the_end", None);
}

#[test]
fn also_with_a_window_of_the_draft_block() {
    promises_hold("also_with_a_window_of_the_draft_block", Some(CLASS));
}

/// A prompt whose buffers do not fit beside a conversation that writes waits for it.
#[test]
fn a_long_prompt_waits_for_the_memory_of_its_buffers() {
    let Some(dir) = model("a_long_prompt_waits_for_the_memory_of_its_buffers") else {
        return;
    };
    let (segment, grows) = sizes(&dir);
    // Either of them alone, and the tokens of both, but not the buffers besides.
    let room = grows + 7 * segment;
    let vk = open(&dir, Machine::from(RESERVE + room).with_reading(), None);
    let engine = Engine::start(
        vk,
        EngineConfig {
            draft: Policy::Off,
            max_rows_per_pass: 8,
            max_active: 2,
            max_held: HOLD_ALL,
            serial_prompts: true,
            context_length: CONTEXT,
            exact_reuse: Some(ExactReuse {
                step: 4,
                min: 32,
                native: true,
                parts: vec![3],
                grid: 512,
                slack: 0,
            }),
            ..EngineConfig::default()
        },
    )
    .expect("engine");
    let ask = |c: u32, len: u32, max: u32| {
        engine
            .generate(Request {
                seed: Some(3),
                sampler: SamplerParams::greedy(),
                ..Request::new(words(c, len), max)
            })
            .unwrap()
    };
    let first = ask(1, 3000, 1000);
    first.recv();
    let second = ask(2, 5000, 20);
    let (tokens, summary) = first.collect().unwrap();
    assert_eq!(summary.finish, Finish::Length);
    assert!(tokens.len() >= 999, "{}", tokens.len());
    let (tokens, summary) = second.collect().unwrap();
    assert_eq!((tokens.len(), summary.finish), (20, Finish::Length));
    let stats = engine.stats();
    println!("{} times begun once more", stats.room_restarts);
    // It waits in front, and is not read for nothing.
    assert_eq!(
        (stats.failed, stats.room_stops, stats.room_restarts),
        (0, 0, 0),
        "{stats:?}"
    );
}

/// A long chain on the prompt path that is taken can be computed, also where it is the first to
/// end beyond the buffers there are.
#[test]
fn a_long_chain_that_is_taken_has_its_buffers() {
    let Some(dir) = model("a_long_chain_that_is_taken_has_its_buffers") else {
        return;
    };
    let (segment, grows) = sizes(&dir);
    let (mut taken, mut left, mut broken) = (0, 0, Vec::new());
    for room in (6..40).map(|n| n * segment).chain([grows + 8 * segment]) {
        let machine = Machine::from(RESERVE + room).with_reading();
        let mut vk = open(&dir, machine, None);
        vk.open(1).unwrap();
        let start = CLASS - 40;
        read(&mut vk, 1, start).unwrap();
        if !vk.takes_chain(64).unwrap() {
            left += 1;
            continue;
        }
        taken += 1;
        let rows: Vec<_> = (0..64u32)
            .map(|k| moe_core::RowRequest {
                row: moe_core::Row {
                    conversation: 1,
                    position: u64::from(start + k),
                    parent: k.checked_sub(1),
                },
                token: 1000 + k,
                logits: false,
            })
            .collect();
        let options = moe_core::PassOptions { mtp_context: true };
        if let Err(e) = vk.forward(&rows, &options) {
            broken.push(format!("{} segments: {e}", room / segment));
        }
    }
    println!("{taken} taken, {left} left alone, {} broken", broken.len());
    assert!(broken.is_empty(), "{broken:#?}");
    assert!(taken > 0 && left > 0);
}
