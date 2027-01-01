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
use moe_vk::backend::memory::{GrowOptions, Machine};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kvstore::StorePrecision;
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

const RESERVE: u64 = 16 << 30;
const CONTEXT: u32 = 16_384;

fn open(dir: &std::path::Path, format: StorePrecision, machine: impl Into<Machine>) -> VkBackend {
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
            machine: Some(machine.into()),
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

/// The size of a segment of 1024 tokens; `None`: no model.
fn segment(format: StorePrecision) -> Option<(PathBuf, u64)> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP long_users: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let dir = PathBuf::from(dir);
    let mut vk = open(&dir, format, RESERVE + (64 << 30));
    vk.open(1).unwrap();
    let state = vk.memory_state().expect("growing memory");
    let segment = state.segment_bytes / (state.tokens / 1024).max(1);
    Some((dir, segment))
}

/// A directory for conversations that goes away with the value.
struct Shelf(PathBuf);

impl Shelf {
    fn new(name: &str) -> Shelf {
        let dir = std::env::temp_dir().join(format!("moe-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Shelf(dir)
    }
}

impl Drop for Shelf {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn start(vk: VkBackend, users: usize, shelf: Option<(&Shelf, Keep)>) -> Engine {
    start_with(vk, users, shelf, Policy::OneOrTwo, true)
}

fn start_with(
    vk: VkBackend,
    users: usize,
    shelf: Option<(&Shelf, Keep)>,
    draft: Policy,
    mtp: bool,
) -> Engine {
    Engine::start(
        vk,
        EngineConfig {
            draft,
            mtp,
            pass_rule: PassRule::Cost,
            max_rows_per_pass: 8,
            max_active: users,
            max_held: HOLD_ALL,
            serial_prompts: true,
            read_in_turns: true,
            context_length: CONTEXT,
            disk: shelf.map(|(shelf, keep)| DiskOptions {
                shelf: ShelfConfig {
                    dir: shelf.0.clone(),
                    keep,
                    max_bytes: 8 << 30,
                    max_bytes_per_day: 1 << 40,
                    keep_free: 0,
                    page: 256,
                    origin: "test".into(),
                },
                min_tokens: 512,
                rest: Duration::ZERO,
                under_way: moe_engine::UnderWay::default(),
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
    .expect("engine")
}

/// Thirteen requests of `users` users with room for about `segments` times 1024 tokens.
fn crowd(users: usize, format: StorePrecision, segments: u64, disk: bool) -> Option<EngineStats> {
    let (dir, segment) = segment(format)?;
    let shelf = Shelf::new(&format!("long-users-{users}-{disk}"));
    let engine = start(
        open(&dir, format, RESERVE + segments * segment),
        users,
        disk.then_some((&shelf, Keep::Run)),
    );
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

fn words(c: u32, len: u32) -> Vec<u32> {
    (0..len)
        .map(|i| 1000 + (i * 7 + c * 1013) % 90_000)
        .collect()
}

/// Asks `prompt`, makes it the beginning of the next turn and returns the tokens that were read.
fn turn(engine: &Engine, prompt: &mut Vec<u32>) -> usize {
    let request = Request {
        seed: Some(3),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt.clone(), 4)
    };
    let (answer, summary) = engine.generate(request).unwrap().collect().unwrap();
    let read = prompt.len() - summary.cached_tokens as usize;
    prompt.extend(answer);
    prompt.push(3);
    prompt.extend(5000..5020);
    read
}

fn wait(what: &str, done: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < end, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Without the block that proposes drafts (`--draft off`, `--draft-sources lookup`) its rows are
/// never computed. The conversations go to disk and come back all the same.
#[test]
fn conversations_without_draft_rows_go_to_disk_and_come_back() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    for (name, draft) in [("off", Policy::Off), ("lookup", Policy::OneOrTwo)] {
        let shelf = Shelf::new(&format!("no-drafts-{name}"));
        let run = || {
            let vk = open(&dir, StorePrecision::F32, RESERVE + 30 * segment);
            start_with(vk, 1, Some((&shelf, Keep::Restarts)), draft, false)
        };
        let mut chat = words(7, 4000);
        let engine = run();
        assert_eq!(turn(&engine, &mut chat), 4000);
        let done = || engine.stats().disk_saved + engine.stats().disk_errors > 0;
        wait("it is written, or not", done);
        assert_eq!(engine.stats().disk_errors, 0, "{name}");
        drop(engine);
        let engine = run();
        let read = turn(&engine, &mut chat);
        let stats = engine.stats();
        assert!(read < 600, "{name}: {read} read again");
        assert_eq!((stats.disk_fetched, stats.disk_errors), (1, 0), "{name}");
        // It goes on, and to disk once more.
        wait("the next turn is written", || engine.stats().disk_saved > 0);
        assert!(turn(&engine, &mut chat) < 600, "{name}");
        assert_eq!(engine.stats().failed, 0, "{name}");
    }
}

/// A restart switches drafts on or off. What was saved the other way is read again from its text;
/// whoever switches back finds what was saved before.
#[test]
fn drafts_switched_over_a_restart_read_again_and_never_go_on_with_missing_rows() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    for first in [true, false] {
        let shelf = Shelf::new(&format!("switched-{first}"));
        let mut chat = words(8, 4000);
        for (n, mtp) in [first, !first, first].into_iter().enumerate() {
            let vk = open(&dir, StorePrecision::F32, RESERVE + 30 * segment);
            let shelved = Some((&shelf, Keep::Restarts));
            let engine = start_with(vk, 1, shelved, Policy::OneOrTwo, mtp);
            let len = chat.len();
            // The last start asks for the text the first one saved, and a little more.
            let read = turn(&engine, &mut chat);
            match n {
                2 => assert!(read < 600, "{first}: {read} read again"),
                _ => assert_eq!(read, len, "{first}, start {n}"),
            }
            let done = || engine.stats().disk_saved + engine.stats().disk_errors > 0;
            wait("it is written, or not", done);
            let stats = engine.stats();
            assert_eq!((stats.failed, stats.disk_errors), (0, 0), "{first}");
        }
    }
}

/// Another program takes memory while the server has nothing to do: conversations go to disk
/// and their memory back to the machine, before what is kept free for others is gone. When the
/// program ends they are there again.
#[test]
fn other_programs_get_the_memory_of_idle_conversations() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    let machine = Machine::from(RESERVE + 30 * segment);
    let shelf = Shelf::new("others");
    let vk = open(&dir, StorePrecision::F32, machine.clone());
    let engine = start(vk, 1, Some((&shelf, Keep::Run)));
    let mut chats: Vec<Vec<u32>> = (0..5).map(|c| words(c, 4000)).collect();
    for chat in &mut chats {
        assert_eq!(turn(&engine, chat), 4000);
    }
    let before = machine.taken();
    assert!(before >= 20 * segment, "{before}");
    // What is on disk goes at once, and no more of it than is needed.
    wait("all are written", || engine.stats().disk_saved >= 5);
    machine.set(RESERVE + 16 * segment);
    let begun = Instant::now();
    wait("the memory goes back", || machine.taken() <= 16 * segment);
    println!("after {:?}", begun.elapsed());
    // It looks again and again, and gives no more than was asked for: a conversation has four
    // segments.
    let looks_again = || {
        let looks = machine.looks();
        wait("it has looked", || machine.looks() >= looks + 4);
    };
    looks_again();
    let held = engine.stats().held;
    println!("{held} kept of 5");
    assert_eq!(held, 4);
    machine.set(RESERVE + 8 * segment);
    wait("more goes back", || machine.taken() <= 8 * segment);
    looks_again();
    let stats = engine.stats();
    println!(
        "{} kept, {} saved, {} errors",
        stats.held, stats.disk_saved, stats.disk_errors
    );
    assert!(stats.held == 2 && stats.disk_saved >= 3, "{stats:?}");
    // Not even the part that may be used for a while was touched.
    assert_eq!(stats.reserve_opened, 0);
    machine.set(RESERVE + 30 * segment);
    let read: Vec<usize> = chats.iter_mut().map(|chat| turn(&engine, chat)).collect();
    println!("read again {read:?}");
    assert!(read.iter().all(|n| *n < 600), "{read:?}");
}

/// Memory cannot go back while a prompt is read; the backend says so, and gives it back after.
#[test]
fn a_prompt_under_way_does_not_keep_memory_from_others() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    let machine = Machine::from(RESERVE + 30 * segment);
    let mut vk = open(&dir, StorePrecision::F32, machine.clone());
    let request = |conversation, c| moe_core::prefill::PrefillRequest {
        conversation,
        tokens: words(c, 16_000),
        options: moe_core::PassOptions { mtp_context: true },
        checkpoints_at: Vec::new(),
        outputs: Vec::new(),
        chunk: 1024,
    };
    vk.open(1).unwrap();
    let mut task = vk.prefill_begin(request(1, 1)).unwrap();
    while !vk.prefill_step(&mut task).unwrap().done {}
    vk.open(2).unwrap();
    let mut task = vk.prefill_begin(request(2, 2)).unwrap();
    while vk.prefill_step(&mut task).unwrap().read < 2000 {}
    vk.close(1).unwrap();
    assert!(!vk.memory_stuck(), "nobody needs it yet");
    machine.set(RESERVE + 4 * segment);
    assert!(vk.tend_memory(false).unwrap());
    assert!(vk.memory_stuck() && !vk.memory_urgent());
    let before = machine.taken();
    vk.prefill_abort(task).unwrap();
    assert!(!vk.memory_stuck());
    vk.return_memory().unwrap();
    assert!(!vk.memory_stuck());
    println!(
        "{} of {} segments",
        machine.taken() / segment,
        before / segment
    );
    assert!(machine.taken() + 3 * segment < before);
    machine.set(RESERVE / 8);
    assert!(vk.memory_urgent());
}

/// What a restart leaves of eight conversations.
#[test]
fn conversations_outlive_a_restart_if_asked_to() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    for keep in [Keep::Restarts, Keep::Run] {
        let shelf = Shelf::new(&format!("restart-{keep:?}"));
        let machine = RESERVE + 12 * segment;
        let mut chats: Vec<Vec<u32>> = (0..8).map(|c| words(c, 4000)).collect();
        let vk = open(&dir, StorePrecision::F32, machine);
        let engine = start(vk, 1, Some((&shelf, keep)));
        for chat in &mut chats {
            turn(&engine, chat);
        }
        // Idle: what is held is written.
        wait("all are on disk", || engine.stats().disk_saved >= 8);
        drop(engine);
        let vk = open(&dir, StorePrecision::F32, machine);
        let engine = start(vk, 1, Some((&shelf, keep)));
        let read: Vec<usize> = chats.iter_mut().map(|chat| turn(&engine, chat)).collect();
        println!("{keep:?}: read again {read:?}");
        match keep {
            Keep::Restarts => assert!(read.iter().all(|n| *n < 600), "{read:?}"),
            Keep::Run => assert!(read.iter().all(|n| *n > 4000), "{read:?}"),
        }
    }
}

/// A long prompt is read while others ask with little memory: it stops for them, what was read
/// may go to disk meanwhile and comes back, and a conversation is fetched while it is read.
#[test]
fn a_prompt_that_stopped_may_go_to_disk() {
    let Some((dir, segment)) = segment(StorePrecision::F32) else {
        return;
    };
    // 22 of them are what the buffers for reading grow by with the long prompt.
    for room in [82, 60, 52, 48] {
        let shelf = Shelf::new(&format!("turns-{room}"));
        let machine = Machine::from(RESERVE + room * segment).with_reading();
        let vk = open(&dir, StorePrecision::F32, machine);
        let engine = start(vk, 4, Some((&shelf, Keep::Run)));
        let mut chats: Vec<Vec<u32>> = (0..4).map(|c| words(c, 4000)).collect();
        for chat in &mut chats {
            turn(&engine, chat);
        }
        wait("all are on disk", || engine.stats().disk_saved >= 4);
        // It may be read before this thread gets to ask the others; then once more.
        let (mut read, mut end, mut stats);
        let mut tries = 0;
        loop {
            let long = Request {
                seed: Some(3),
                sampler: SamplerParams::greedy(),
                ..Request::new(words(50 + tries, 14_000), 4)
            };
            let answer = engine.generate(long).unwrap();
            read = chats
                .iter_mut()
                .map(|chat| turn(&engine, chat))
                .collect::<Vec<_>>();
            (_, end) = answer.collect().unwrap();
            stats = engine.stats();
            tries += 1;
            if stats.read_pauses > 0 || room < 82 || tries == 50 {
                break;
            }
        }
        println!(
            "room {room}, {tries} tries: {} stops, {} saved, {} fetched, read again {read:?}",
            stats.read_pauses, stats.disk_saved, stats.disk_fetched
        );
        assert_eq!((end.finish, end.cached_tokens), (Finish::Length, 0));
        assert_eq!((stats.failed, stats.room_stops), (0, 0));
        assert!(read.iter().all(|n| *n < 600), "{read:?}");
        assert!(stats.read_pauses > 0 || room < 82, "{stats:?}");
    }
}
