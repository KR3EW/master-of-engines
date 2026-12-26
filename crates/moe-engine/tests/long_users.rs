//! Several users on the Vulkan backend whose conversations need far more memory together than
//! the machine has: every answer comes whole, whoever has to wait. With the driver that computes
//! nothing: tokens mean nothing here (`memory_room.rs` and `room_vk.rs` compare them), memory
//! and its use do.
//!
//! Needs `MOE_TINY_MODEL_DIR` and no device; skips otherwise.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use moe_core::Backend as _;
use moe_engine::shelf::{Keep, ShelfConfig};
use moe_engine::{
    DiskOptions, Engine, EngineConfig, EngineStats, ExactReuse, Finish, HOLD_ALL, PassRule, Policy,
    Request, SamplerParams,
};
use moe_vk::backend::memory::GrowOptions;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kvstore::StorePrecision;
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

const RESERVE: u64 = 16 << 30;
const CONTEXT: u32 = 16_384;

fn open(dir: &std::path::Path, format: StorePrecision, machine: u64) -> VkBackend {
    let walk = moe_vk::device::WALK_DEVICES[0];
    moe_vk::null_driver::enable(walk);
    let mut options = VkOptions {
        max_context: CONTEXT,
        max_pass_rows: 32,
        prefill_chunk: 1024,
        record_sources: true,
        store_precision: format,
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
            classes: vec![4096, CONTEXT],
            segment_pages: 4,
            idle_release: None,
            draft_window: None,
            machine: Some(machine),
        }),
        ..VkOptions::default()
    };
    options.device.sparse_buffers = true;
    options.device.cache_walk =
        Some(moe_vk::device::WalkDevice::from_name(walk.name).expect("device"));
    options.hold(2, 1);
    options.max_conversations = 64;
    VkBackend::open(dir, options).expect("backend")
}

/// Thirteen requests of `users` users with room for about `segments` times 1024 tokens.
fn crowd(users: usize, format: StorePrecision, segments: u64, disk: bool) -> Option<EngineStats> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP long_users: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let dir = PathBuf::from(dir);
    let mut vk = open(&dir, format, RESERVE + (64 << 30));
    vk.open(1).unwrap();
    let state = vk.memory_state().expect("growing memory");
    let segment = state.segment_bytes / (state.tokens / 1024).max(1);
    drop(vk);
    let name = format!("moe-long-users-{users}-{disk}-{}", std::process::id());
    let shelf = std::env::temp_dir().join(name);
    let _ = std::fs::remove_dir_all(&shelf);
    let engine = Engine::start(
        open(&dir, format, RESERVE + segments * segment),
        EngineConfig {
            draft: Policy::OneOrTwo,
            pass_rule: PassRule::Cost,
            max_rows_per_pass: 8,
            max_active: users,
            max_held: HOLD_ALL,
            serial_prompts: true,
            context_length: CONTEXT,
            disk: disk.then(|| DiskOptions {
                shelf: ShelfConfig {
                    dir: shelf.clone(),
                    keep: Keep::Run,
                    max_bytes: 8 << 30,
                    max_bytes_per_day: 1 << 40,
                    page: 256,
                    origin: "test".into(),
                },
                min_tokens: 512,
            }),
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
    let ask = |c: u32| {
        let (len, max) = (900 + (c * 937) % 2600, 700 + (c * 611) % 2300);
        let prompt = (0..len).map(|i| 1000 + (i * 7 + c * 1013) % 90_000);
        let request = Request {
            seed: Some(3),
            sampler: SamplerParams::greedy(),
            ..Request::new(prompt.collect(), max)
        };
        (max, engine.generate(request).unwrap())
    };
    let begun = Instant::now();
    // The first ones once more at the end: they have made room for others since.
    for wave in [0..10u32, 0..3] {
        for (max, run) in wave.map(ask).collect::<Vec<_>>() {
            let (tokens, summary) = run.collect().unwrap();
            assert_eq!(summary.finish, Finish::Length, "{users} users");
            assert_eq!(tokens.len(), max as usize, "{users} users");
            assert!(begun.elapsed() < Duration::from_secs(600));
        }
    }
    let stats = engine.stats();
    drop(engine);
    let _ = std::fs::remove_dir_all(&shelf);
    println!(
        "{users} users, disk {disk}: {} pauses, {} restarts, {} saved, {} fetched, {} errors",
        stats.room_pauses,
        stats.room_restarts,
        stats.disk_saved,
        stats.disk_fetched,
        stats.disk_errors
    );
    assert_eq!(
        (stats.failed, stats.room_stops, stats.disk_errors),
        (0, 0, 0)
    );
    assert_eq!(stats.completed, 13);
    Some(stats)
}

#[test]
fn every_answer_comes_whole_when_the_memory_is_short() {
    let mut restarts = 0;
    for (users, format) in [
        (2, StorePrecision::F32),
        (4, StorePrecision::F32),
        (4, StorePrecision::Fp8),
        (8, StorePrecision::F32),
    ] {
        let Some(stats) = crowd(users, format, 9, false) else {
            return;
        };
        restarts += stats.room_restarts + stats.room_pauses;
    }
    assert!(restarts > 0, "memory was never short");
}

#[test]
fn what_gives_way_goes_to_disk_and_comes_back() {
    let (mut saved, mut fetched) = (0, 0);
    for users in [1, 2, 4, 8] {
        let Some(stats) = crowd(users, StorePrecision::F32, 9, true) else {
            return;
        };
        saved += stats.disk_saved;
        fetched += stats.disk_fetched;
    }
    assert!(saved > 0 && fetched > 0, "{saved} saved, {fetched} fetched");
}
