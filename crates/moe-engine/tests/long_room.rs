//! Eight conversations that are longer together than `f32` stores have addresses for, kept as
//! `fp8`: all of them stay, and a next turn reads only what is new. With the driver that
//! computes nothing: tokens mean nothing here, memory and its use do.
//!
//! Needs `MOE_TINY_MODEL_DIR` and no device; skips otherwise.

use moe_core::Backend as _;
use moe_engine::{Engine, EngineConfig, ExactReuse, HOLD_ALL, Policy, Request, SamplerParams};
use moe_vk::backend::memory::{GrowOptions, most_tokens};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kvstore::StorePrecision;
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

const CONTEXT: u32 = 262_144;
const RESERVE: u64 = 16 << 30;
const TURN: u32 = 3;
const LONG: usize = 200_000;

fn open(tokens: u32, room: u64) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP long_room: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let walk = moe_vk::device::WALK_DEVICES[0];
    moe_vk::null_driver::enable(walk);
    let mut options = VkOptions {
        max_context: CONTEXT,
        max_pass_rows: 32,
        prefill_chunk: 8192,
        record_sources: true,
        store_precision: StorePrecision::Fp8,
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
            tokens,
            host_reserve: RESERVE,
            host_floor: RESERVE,
            classes: vec![24_576, CONTEXT],
            segment_pages: 64,
            idle_release: None,
            draft_window: None,
            machine: Some((RESERVE + room).into()),
        }),
        ..VkOptions::default()
    };
    options.device.sparse_buffers = true;
    options.device.cache_walk =
        Some(moe_vk::device::WalkDevice::from_name(walk.name).expect("device"));
    options.hold(2, 1);
    options.max_conversations = 64;
    Some(VkBackend::open(std::path::Path::new(&dir), options).expect("backend"))
}

/// Tokens the next turns read, after eight long conversations.
fn read_again(vk: VkBackend) -> Vec<usize> {
    let engine = Engine::start(
        vk,
        EngineConfig {
            draft: Policy::Off,
            max_rows_per_pass: 8,
            max_active: 1,
            max_held: HOLD_ALL,
            serial_prompts: true,
            context_length: CONTEXT,
            exact_reuse: Some(ExactReuse {
                step: 4,
                min: 32,
                native: true,
                parts: vec![TURN],
                grid: 4096,
                slack: 8,
            }),
            ..EngineConfig::default()
        },
    )
    .expect("engine");
    let ask = |prompt: &[u32]| {
        let request = Request {
            seed: Some(3),
            sampler: SamplerParams::greedy(),
            ..Request::new(prompt.to_vec(), 4)
        };
        let (answer, summary) = engine.generate(request).unwrap().collect().unwrap();
        (answer, prompt.len() - summary.cached_tokens as usize)
    };
    let text = |c: u32| (0..LONG as u32).map(move |i| 1000 + (i * 7 + c * 1013) % 90_000);
    let mut chats: Vec<Vec<u32>> = (0..8).map(|c| text(c).collect()).collect();
    for chat in &mut chats {
        let (answer, read) = ask(chat);
        assert_eq!(read, LONG);
        chat.extend(answer);
        chat.push(TURN);
        chat.extend(5000..5040);
    }
    chats.iter().map(|chat| ask(chat).1).collect()
}

#[test]
fn eight_long_conversations_stay() {
    let most = most_tokens(StorePrecision::Fp8, 256);
    let f32_most = most_tokens(StorePrecision::F32, 256);
    assert!(
        8 * LONG as u32 > f32_most,
        "the test asks for more than f32 has"
    );
    // What eight need, asked of the backend itself.
    let Some(vk) = open(most, 64 << 30) else {
        return;
    };
    let room = vk.conversation_room(8, CONTEXT).expect("room");
    assert!(
        room.conversations >= 8 && room.tokens_each == u64::from(CONTEXT),
        "{room:?}"
    );
    let read = read_again(vk);
    println!("read again: {read:?}");
    assert!(read.iter().all(|n| *n < 100), "{read:?}");
    // With the addresses of f32 the conversations push each other out.
    let read = read_again(open(f32_most, 64 << 30).expect("backend"));
    println!("with the addresses of f32: {read:?}");
    assert!(read.iter().any(|n| *n > LONG / 2), "{read:?}");
}

#[test]
fn the_room_follows_the_memory() {
    let most = most_tokens(StorePrecision::Fp8, 256);
    let mut before = None;
    for gigabytes in [2u64, 4, 8, 16] {
        let Some(vk) = open(most, gigabytes << 30) else {
            return;
        };
        let room = vk.conversation_room(8, CONTEXT).expect("room");
        println!("{gigabytes} GiB: {room:?}");
        if let Some((n, each)) = before {
            assert!(room.conversations >= n && room.tokens_each >= each);
        }
        // 660 bytes per token and store: the attention layers and the block that proposes.
        let layers = vk.desc().count(moe_core::desc::SublayerKind::Attention) as u64;
        let stores = layers + u64::from(vk.desc().mtp.is_some());
        let most = (gigabytes << 30) / (u64::from(CONTEXT) * 660 * stores);
        assert!(room.conversations <= most, "{room:?}");
        assert_eq!(
            room.conversations >= 8,
            room.tokens_each == u64::from(CONTEXT)
        );
        before = Some((room.conversations, room.tokens_each));
    }
    assert!(before.is_some_and(|b| b.0 >= 8));
}
