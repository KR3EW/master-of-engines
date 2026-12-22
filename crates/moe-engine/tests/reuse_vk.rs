//! Exact reuse on the Vulkan backend: a prompt continued from a checkpoint leaves the bits of a
//! cold read, on a prompt path whose attention rounds four rows together (the union attention;
//! its plain product kernels run on every device). Conversations in host memory come back with
//! the same bits.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise.

use std::sync::Mutex;

use moe_core::prefill::PrefillRequest;
use moe_core::{Backend, ConversationState, PassOptions, StateImage};
use moe_engine::{Engine, EngineConfig, ExactReuse, Finish, Policy, Request, SamplerParams};
use moe_vk::backend::{VkBackend, VkCheckpoint, VkOptions};
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

/// One device user at a time.
static DEVICE: Mutex<()> = Mutex::new(());

fn open(test: &str, reuse: bool) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let mut options = VkOptions {
        max_context: 4096,
        max_pass_rows: 32,
        max_conversations: 3,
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
        ..VkOptions::default()
    };
    if reuse {
        options.hold(2, 1);
    }
    match VkBackend::open(std::path::Path::new(&dir), options) {
        Ok(vk) => Some(vk),
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan backend ({e})");
            None
        }
    }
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

/// Reads `tokens` after what the conversation holds; the checkpoints asked for, and whether
/// the prompt path read them.
fn read(vk: &mut VkBackend, c: u64, tokens: &[u32], at: &[usize]) -> (Vec<VkCheckpoint>, bool) {
    let mut task = vk
        .prefill_begin(PrefillRequest {
            conversation: c,
            tokens: tokens.to_vec(),
            checkpoints_at: at.iter().map(|&p| p as u64).collect(),
            outputs: Vec::new(),
            options: PassOptions { mtp_context: true },
            chunk: 1024,
        })
        .unwrap();
    let mut points = Vec::new();
    loop {
        let step = vk.prefill_step(&mut task).unwrap();
        points.extend(step.checkpoints.into_iter().map(|(_, p)| p));
        if step.done {
            return (points, task.is_native());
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

#[test]
fn a_rest_after_a_whole_group_has_the_bits_of_a_cold_read() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut vk) = open("a_rest_after_a_whole_group", true) else {
        return;
    };
    // The plain product kernels add in the order of the context, whatever the group, so only
    // whole groups are tried here: that others round differently shows on the matrix
    // instructions of a device alone.
    let mut colds = Vec::new();
    for n in [700usize, 2503] {
        let prompt = tokens(1, n);
        vk.open(1).unwrap();
        assert!(read(&mut vk, 1, &prompt, &[]).1);
        let cold = vk.export_state(1).unwrap();
        vk.close(1).unwrap();
        for base in [n - n % 4, n - n % 4 - 4, 512, 500] {
            if base == n {
                continue;
            }
            let (d, native) = continued(&mut vk, &prompt, base, &cold);
            assert!(native, "{} rows left the prompt path", n - base);
            println!("{n} tokens, continued at {base}: {d} values differ");
            assert_eq!(d, 0, "{n} tokens from {base}");
        }
        colds.push((prompt, cold));
    }
    drop(vk);
    // Without exact reuse a short rest is read as written tokens are: the comparison sees it.
    let Some(mut vk) = open("a_rest_after_a_whole_group", false) else {
        return;
    };
    for (prompt, cold) in &colds {
        let base = prompt.len() - prompt.len() % 4 - 4;
        let (d, native) = continued(&mut vk, prompt, base, cold);
        println!(
            "{} tokens, rest on the write path: {d} values differ",
            prompt.len()
        );
        assert!(!native && d > 0, "the comparison is blind");
    }
}

/// Values that differ from `cold` after `prompt` is continued at a checkpoint another prompt
/// left at `base`, and whether the prompt path read the rest.
fn continued(
    vk: &mut VkBackend,
    prompt: &[u32],
    base: usize,
    cold: &ConversationState,
) -> (usize, bool) {
    let mut other = prompt[..base].to_vec();
    other.extend(tokens(2, 90));
    vk.open(2).unwrap();
    let (points, _) = read(vk, 2, &other, &[base]);
    vk.rollback(2, &points[0]).unwrap();
    let (_, native) = read(vk, 2, &prompt[base..], &[]);
    let d = differ(&vk.export_state(2).unwrap(), cold);
    vk.close(2).unwrap();
    (d, native)
}

#[test]
fn a_conversation_comes_back_from_host_memory_with_its_bits() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut vk) = open("a_conversation_comes_back", true) else {
        return;
    };
    let prompt = tokens(3, 1303);
    vk.open(1).unwrap();
    let (points, _) = read(&mut vk, 1, &prompt, &[400, 512, 1300]);
    let refs: Vec<&VkCheckpoint> = points.iter().collect();
    let image = vk.save_image(1, &refs, &[]).unwrap().unwrap();
    let mut states = Vec::new();
    for p in points.iter().rev() {
        vk.rollback(1, p).unwrap();
        states.push(vk.export_state(1).unwrap());
    }
    states.reverse();
    // Another prompt with the same beginning shares its full pages and its first state.
    let mut other = prompt[..600].to_vec();
    other.extend(tokens(4, 200));
    vk.open(2).unwrap();
    let (more, _) = read(&mut vk, 2, &other, &[400, 796]);
    let refs: Vec<&VkCheckpoint> = more.iter().collect();
    let shared = vk.save_image(2, &refs, &[&image]).unwrap().unwrap();
    let both = StateImage::bytes([&image, &shared]);
    let alone = StateImage::bytes([&image]) + StateImage::bytes([&shared]);
    println!("two images {alone} bytes alone, {both} together");
    assert!(both < alone);
    let copied = vk.save_image(2, &refs, &[]).unwrap().unwrap();
    assert!(
        shared.blocks == copied.blocks,
        "shared blocks hold other bits"
    );
    let expected = {
        vk.rollback(2, &more[1]).unwrap();
        vk.export_state(2).unwrap()
    };
    vk.close(1).unwrap();
    vk.close(2).unwrap();
    for (i, want) in states.iter().enumerate() {
        assert!(vk.load_image(3, &image, i).unwrap());
        assert_eq!(differ(&vk.export_state(3).unwrap(), want), 0, "point {i}");
        // It goes on as if it had never left.
        let at = image.points[i].len;
        read(&mut vk, 3, &prompt[at..], &[]);
        vk.open(4).unwrap();
        read(&mut vk, 4, &prompt, &[]);
        let (a, b) = (vk.export_state(3).unwrap(), vk.export_state(4).unwrap());
        assert_eq!(differ(&a, &b), 0, "rest after point {i}");
        vk.close(3).unwrap();
        vk.close(4).unwrap();
    }
    assert!(vk.load_image(3, &shared, 1).unwrap());
    assert_eq!(differ(&vk.export_state(3).unwrap(), &expected), 0);
    assert!(vk.load_image(3, &image, 0).is_err(), "3 is open");
    assert!(vk.load_image(5, &image, 9).is_err());
    assert!(vk.committed_len(5).is_none());
}

#[test]
fn a_conversation_comes_back_page_by_page_with_its_bits() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut vk) = open("a_conversation_comes_back_page_by_page", true) else {
        return;
    };
    let page = vk.page_size().unwrap();
    for n in [2 * page + 4, 3 * page, 3 * page + 8, 1000] {
        // Something else first, so that the pages lie elsewhere the second time.
        let prompt = tokens(40 + n as u64, n);
        vk.open(1).unwrap();
        let points = read(&mut vk, 1, &prompt, &[n]).0;
        let expected = vk.export_state(1).unwrap();
        let whole = n / page;
        let pages: Vec<_> = (0..whole)
            .map(|p| vk.read_page(1, p).unwrap().unwrap())
            .collect();
        let state = vk.read_state(1, &points[0]).unwrap().unwrap();
        drop(points);
        vk.close(1).unwrap();
        vk.open(2).unwrap();
        read(&mut vk, 2, &tokens(41, 700), &[]);
        assert!(vk.fill_begin(3, &prompt).unwrap());
        for (p, words) in pages.iter().enumerate() {
            vk.fill_page(3, p, words).unwrap();
        }
        vk.fill_end(3, &state).unwrap();
        assert_eq!(
            differ(&vk.export_state(3).unwrap(), &expected),
            0,
            "{n} tokens"
        );
        // A longer conversation with the same beginning has the same pages.
        let mut longer = prompt[..whole * page].to_vec();
        longer.extend(tokens(99, 300));
        vk.open(4).unwrap();
        read(&mut vk, 4, &longer, &[]);
        for (p, words) in pages.iter().enumerate() {
            assert!(
                vk.read_page(4, p).unwrap().unwrap() == *words,
                "{n}, page {p}"
            );
        }
        assert!(vk.fill_page(3, 0, &pages[0][1..]).is_err());
        for c in 2..=4 {
            vk.close(c).unwrap();
        }
    }
}

fn ask(engine: &Engine, prompt: &[u32]) -> (Vec<u32>, usize) {
    let (tokens, summary) = engine
        .generate(Request {
            seed: Some(3),
            sampler: SamplerParams::default(),
            ..Request::new(prompt.to_vec(), 12)
        })
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(summary.finish, Finish::Length);
    (tokens, summary.cached_tokens as usize)
}

#[test]
fn the_engine_answers_like_after_a_cold_read() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "the_engine_answers_like_after_a_cold_read";
    let start = |held: usize, parked: u64| {
        let backend = open(test, true)?;
        Engine::start(
            backend,
            EngineConfig {
                draft: Policy::FixedDepth(1),
                max_rows_per_pass: 8,
                max_active: 1,
                max_held: held,
                max_parked_bytes: parked,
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
        .ok()
    };
    // Nothing is held: every read is cold.
    let start_cold = || start(0, 0);
    let Some(cold) = start_cold() else { return };
    let system = tokens(7, 1001);
    let chat = |seed: u64, n: usize| {
        let mut p = system.clone();
        p.push(3);
        p.extend(tokens(seed, n));
        p
    };
    let (a, b, c) = (chat(8, 402), chat(9, 303), chat(10, 5));
    let next = |p: &[u32], seed: u64| {
        let mut n = p.to_vec();
        n.extend(ask(&cold, p).0);
        n.push(3);
        n.extend(tokens(seed, 21));
        n
    };
    let (a2, b2) = (next(&a, 11), next(&b, 12));
    let mut edited = a2.clone();
    edited[1200] += 1;
    let prompts = [&a, &b, &c, &a2, &b2, &a2, &edited, &a];
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            let (tokens, cached) = ask(&cold, p);
            assert_eq!(cached, 0);
            tokens
        })
        .collect();
    drop(cold);
    for (held, parked) in [(2, 0), (1, 1 << 30)] {
        let Some(warm) = start(held, parked) else {
            return;
        };
        for (i, (p, want)) in prompts.iter().zip(&want).enumerate() {
            let (tokens, cached) = ask(&warm, p);
            println!(
                "hold {held}, {parked} bytes, prompt {i}: {cached} of {}",
                p.len()
            );
            assert_eq!(&tokens, want, "prompt {i}, {cached} reused");
            assert!(i == 0 || cached >= 1000, "prompt {i}: {cached} reused");
        }
        let stats = warm.stats();
        assert_eq!(stats.fork_errors, 0);
        assert!(parked == 0 || stats.loads > 0);
        println!("{}", stats.to_json()["prompt_rates"]);
        if parked > 0 {
            continue;
        }
        // The next turn starts behind the answer once that was read as a prompt.
        let long = |engine: &Engine, prompt: &[u32]| {
            let r = Request {
                seed: Some(4),
                ..Request::new(prompt.to_vec(), 80)
            };
            engine.generate(r).unwrap().collect().unwrap()
        };
        let (answer, _) = long(&warm, &a);
        let start = std::time::Instant::now();
        while warm.stats().settled_tokens == 0 {
            assert!(start.elapsed().as_secs() < 120, "the answer was not read");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let mut next = [&a[..], &answer].concat();
        next.extend(tokens(20, 20));
        let (got, summary) = long(&warm, &next);
        let Some(cold) = start_cold() else { return };
        assert_eq!(got, long(&cold, &next).0, "after the answer");
        println!("next turn: {} of {}", summary.cached_tokens, next.len());
        assert!(next.len() - summary.cached_tokens as usize <= 24);
    }
}
