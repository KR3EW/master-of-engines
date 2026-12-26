//! Growing conversation memory under the engine on the Vulkan backend: a summary request
//! beside a long conversation, and several users in random order while memory is scarce. What
//! gives way may cost time but never a token: every answer is that of an engine with room for
//! everything that reads each prompt cold.
//!
//! Needs a Vulkan device with sparse buffers and `MOE_TINY_MODEL_DIR`; skips otherwise.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use moe_core::Backend;
use moe_engine::{
    Engine, EngineConfig, Event, ExactReuse, Finish, HOLD_ALL, Policy, Request, SamplerParams,
};
use moe_vk::backend::memory::GrowOptions;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

/// One device user at a time.
static DEVICE: Mutex<()> = Mutex::new(());
const RESERVE: u64 = 16 << 30;
const TURN: u32 = 3;

/// What the machine has beside the reserve, in segments, and how many of the reserve may be
/// used. `None`: enough of everything.
type Scarce = Option<(u64, u64)>;

fn open(test: &str, scarce: Scarce) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let make = |machine: Option<u64>, floor: u64| {
        let mut options = VkOptions {
            max_context: 16_384,
            max_pass_rows: 32,
            max_conversations: 64,
            prefill_chunk: 1024,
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
                host_reserve: if machine.is_some() { RESERVE } else { 0 },
                host_floor: floor,
                classes: vec![4096, 16_384],
                segment_pages: 4,
                idle_release: Some(Duration::from_secs(1)),
                draft_window: None,
                machine: machine.map(Into::into),
            }),
            ..VkOptions::default()
        };
        options.device.sparse_buffers = true;
        options.hold(2, 1);
        options.max_conversations = 64;
        match VkBackend::open(std::path::Path::new(&dir), options) {
            Ok(vk) => Some(vk),
            Err(e) => {
                eprintln!("SKIP {test}: no usable Vulkan backend ({e})");
                None
            }
        }
    };
    let Some((room, extra)) = scarce else {
        return make(None, 0);
    };
    // The size of a segment, from a backend that has just begun.
    let mut vk = make(None, 0)?;
    vk.open(1).unwrap();
    let state = vk.memory_state().expect("growing memory");
    assert!(state.grown > 0 || state.tokens > 0);
    let segment = state.segment_bytes / (state.tokens / 1024).max(1);
    drop(vk);
    make(Some(RESERVE + room * segment), RESERVE - extra * segment)
}

fn start(test: &str, scarce: Scarce, users: usize, held: usize) -> Option<Engine> {
    Engine::start(
        open(test, scarce)?,
        EngineConfig {
            draft: Policy::Off,
            max_rows_per_pass: 8,
            max_active: users,
            max_held: held,
            serial_prompts: true,
            conversations_per_pass: 4,
            costly_tokens: 2500,
            context_length: 16_384,
            exact_reuse: Some(ExactReuse {
                step: 4,
                min: 32,
                native: true,
                parts: vec![TURN],
                grid: 512,
                slack: 0,
            }),
            ..EngineConfig::default()
        },
    )
    .map_err(|e| eprintln!("SKIP {test}: {e:?}"))
    .ok()
}

fn mix(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn text(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| 1000 + (mix(&mut s) % 100_000) as u32)
        .collect()
}

fn request(prompt: &[u32], max: u32) -> Request {
    Request {
        seed: Some(3),
        sampler: SamplerParams::default(),
        ..Request::new(prompt.to_vec(), max)
    }
}

fn ask(e: &Engine, prompt: &[u32], max: u32) -> (Vec<u32>, usize) {
    let (tokens, summary) = e.generate(request(prompt, max)).unwrap().collect().unwrap();
    assert_eq!(summary.finish, Finish::Length, "{} tokens", prompt.len());
    (tokens, summary.cached_tokens as usize)
}

fn turn(prompt: &[u32], answer: &[u32], seed: u64, n: usize) -> Vec<u32> {
    [prompt, answer, &[TURN], &text(seed, n)].concat()
}

#[test]
fn a_summary_leaves_the_long_conversation_and_its_tokens() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "a_summary_leaves_the_long_conversation_and_its_tokens";
    let Some(cold) = start(test, None, 1, 0) else {
        return;
    };
    let long = turn(&text(1, 3000), &[], 2, 600);
    let brief = turn(&text(3, 1900), &[], 4, 100);
    let (first, _) = ask(&cold, &long, 8);
    let (summary, _) = ask(&cold, &brief, 40);
    let next = turn(&long, &first, 5, 30);
    let (second, _) = ask(&cold, &next, 8);
    let last = turn(&next, &second, 6, 30);
    let (third, _) = ask(&cold, &last, 8);
    drop(cold);
    // The long conversation takes four segments of 1024 tokens, the summary two. Room for
    // five, and three more in the reserve.
    let Some(warm) = start(test, Some((5, 3)), 1, HOLD_ALL) else {
        return;
    };
    assert_eq!(ask(&warm, &long, 8).0, first);
    let cut = warm.generate(request(&brief, 40)).unwrap();
    for _ in 0..3 {
        cut.recv();
    }
    drop(cut);
    let (got, cached) = ask(&warm, &next, 8);
    println!(
        "after a summary that was cut off: {cached} of {}",
        next.len()
    );
    assert_eq!(got, second);
    assert!(cached >= long.len() - 8, "{cached}");
    assert_eq!(ask(&warm, &brief, 40).0, summary);
    // Longer than the buffers for reading stay without work.
    std::thread::sleep(Duration::from_millis(2500));
    let (got, cached) = ask(&warm, &last, 8);
    println!("after a summary: {cached} of {}", last.len());
    let stats = warm.stats();
    println!(
        "reserve opened {}, closed for room {}",
        stats.reserve_opened, stats.room_evictions
    );
    assert!(stats.reserve_opened > 0, "memory was never short");
    assert_eq!(got, third);
    assert!(cached >= next.len() - 8, "{cached}");
}

#[test]
fn users_at_random_get_the_tokens_they_get_alone() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "users_at_random_get_the_tokens_they_get_alone";
    let Some(cold) = start(test, None, 1, 0) else {
        return;
    };
    // Six chats of three turns, two of them long.
    let mut chats = Vec::new();
    for c in 0..6u64 {
        let mut prompt = turn(&text(7, 400), &[], 20 + c, if c < 2 { 2600 } else { 300 });
        let mut turns = Vec::new();
        for t in 0..3 {
            let (answer, _) = ask(&cold, &prompt, 24);
            turns.push((prompt.clone(), answer.clone()));
            prompt = turn(&prompt, &answer, 100 + 10 * c + t, 60);
        }
        chats.push(turns);
    }
    drop(cold);
    for users in [2usize, 4, 8] {
        let Some(e) = start(test, Some((9, 2)), users, HOLD_ALL) else {
            return;
        };
        // Another order of the same chats: `MOE_TEST_SEED`.
        let start: u64 =
            std::env::var("MOE_TEST_SEED").map_or(77, |s| s.parse().expect("a number"));
        let mut seed = start + users as u64;
        let mut at = [0usize; 6];
        let mut reused = 0;
        let begun = Instant::now();
        while at.iter().any(|t| *t < 3) {
            // A wave of chats at once, one of them sometimes cut off and asked again.
            let mut wave = Vec::new();
            for (c, turns) in chats.iter().enumerate() {
                if at[c] < 3 && wave.len() < users + 1 && !mix(&mut seed).is_multiple_of(4) {
                    let run = e.generate(request(&turns[at[c]].0, 24)).unwrap();
                    wave.push((c, run, mix(&mut seed).is_multiple_of(5)));
                }
            }
            for (c, run, cut) in wave {
                if cut {
                    while !matches!(run.recv(), Some(Event::Token { .. }) | None) {}
                    drop(run);
                    continue;
                }
                let (got, summary) = run.collect().unwrap();
                assert_eq!(summary.finish, Finish::Length, "{users} users, chat {c}");
                assert_eq!(
                    got, chats[c][at[c]].1,
                    "{users} users, chat {c}, turn {}",
                    at[c]
                );
                reused += summary.cached_tokens;
                at[c] += 1;
            }
            assert!(begun.elapsed() < Duration::from_secs(900), "{at:?}");
        }
        let stats = e.stats();
        println!(
            "{users} users: {reused} tokens used again, {} closed for room, reserve opened {}",
            stats.room_evictions, stats.reserve_opened
        );
        assert!(stats.room_evictions > 0, "memory was never short");
        assert!(reused > 0);
    }
}

#[test]
fn a_wait_that_runs_out_is_an_error_and_no_crash() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP a_wait_that_runs_out: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    // With the usual limit the device must open: only without one is there nothing to test.
    let options = VkOptions {
        max_context: 4096,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    if let Err(e) = VkBackend::open(std::path::Path::new(&dir), options) {
        eprintln!("SKIP a_wait_that_runs_out: no usable Vulkan backend ({e})");
        return;
    }
    // As after a pause of the whole machine: the limit is over while the device still works.
    // What it works with must stay when everything is tidied up.
    let mut lost = 0;
    for i in 0..30 {
        let mut options = VkOptions {
            max_context: 4096,
            device: moe_vk::DeviceConfig::for_test(64 << 20),
            ..VkOptions::default()
        };
        options.device.fence_timeout_s = 0.001 + f64::from(i % 5) * 0.002;
        match VkBackend::open(std::path::Path::new(&dir), options) {
            Ok(mut vk) => {
                vk.open(1).unwrap();
                let rows: Vec<_> = (0..32u32)
                    .map(|k| moe_core::RowRequest {
                        row: moe_core::Row {
                            conversation: 1,
                            position: u64::from(k),
                            parent: k.checked_sub(1),
                        },
                        token: 1000 + k,
                        logits: k == 31,
                    })
                    .collect();
                lost += u32::from(vk.forward(&rows, &Default::default()).is_err());
            }
            Err(e) => {
                assert!(e.is_device_lost(), "{e}");
                lost += 1;
            }
        }
    }
    println!("{lost} of 30 waits ran out");
    assert!(lost > 0, "the limit was never too short");
}
