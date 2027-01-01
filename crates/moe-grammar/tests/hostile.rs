//! Schemas made to cost time or memory. The limits are far above what a quiet
//! machine needs, and far below what an unlimited implementation would take.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{Random, has, large_vocabulary};
use moe_grammar::{Grammar, GrammarMask, TokenMask, Vocabulary};

/// Counts the bytes in use and their peak.
struct Counting;

static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator unchanged; the counters do
// not touch the memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let used = USED.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(used, Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the memory came from `alloc` above with the same layout.
        unsafe { System.dealloc(memory, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The tests share the counters and take turns.
static TURN: Mutex<()> = Mutex::new(());

const COMPILE_LIMIT: Duration = Duration::from_secs(5);
const MEMORY_LIMIT: usize = 200 << 20;

struct Report {
    /// Memory beyond that of the vocabulary, at most.
    memory: usize,
    tokens: usize,
    slowest: Duration,
}

/// Compiles, then generates `tokens` tokens after `start`.
fn run(vocabulary: &Arc<Vocabulary>, schema: &str, start: &str, tokens: usize) -> Report {
    let before = USED.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let time = Instant::now();
    let grammar = Grammar::json_schema(schema).unwrap();
    let compiled = time.elapsed();
    assert!(compiled < COMPILE_LIMIT, "{compiled:?} to compile");
    let mut mask = GrammarMask::new(Arc::new(grammar), vocabulary.clone());
    let mut allowed = vec![0; vocabulary.words()];
    let mut slowest = Duration::ZERO;
    let mut random = Random(4242);
    let mut done = 0;
    let mut step = |mask: &mut GrammarMask, token: Option<u32>| {
        let time = Instant::now();
        mask.fill(&mut allowed);
        slowest = slowest.max(time.elapsed());
        let token = token.or_else(|| {
            let possible: Vec<u32> = (0..vocabulary.len())
                .filter(|&token| has(&allowed, token))
                .map(|token| token as u32)
                .collect();
            assert!(mask.may_end() || !possible.is_empty(), "stuck");
            (!possible.is_empty()).then(|| possible[random.below(possible.len())])
        });
        let Some(token) = token else {
            return false;
        };
        assert!(has(&allowed, token as usize));
        mask.accept(token).unwrap();
        done += 1;
        true
    };
    for byte in start.bytes() {
        step(&mut mask, Some(2 + u32::from(byte)));
    }
    for _ in 0..tokens {
        if !step(&mut mask, None) {
            break;
        }
    }
    let memory = PEAK.load(Ordering::Relaxed) - before;
    println!(
        "compiled in {compiled:?}, {done} tokens, slowest mask {slowest:?}, {} KiB",
        memory >> 10
    );
    assert!(memory < MEMORY_LIMIT, "{memory} bytes");
    assert!(slowest < Duration::from_secs(2), "{slowest:?} for a mask");
    Report {
        memory,
        tokens: done,
        slowest,
    }
}

fn join(count: usize, item: impl Fn(usize) -> String) -> String {
    (0..count).map(item).collect::<Vec<_>>().join(",")
}

#[test]
fn ambiguous_nesting_does_not_explode() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    // Each level can be read in 100 ways: 100^90 readings.
    let choices = join(100, |_| {
        r##"{"type":"array","items":{"$ref":"#"}}"##.to_owned()
    });
    let schema = format!(r#"{{"anyOf":[{choices},{{"type":"integer"}}]}}"#);
    run(&vocabulary, &schema, &"[".repeat(90), 60);
    let choices = join(100, |i| {
        format!(
            r##"{{"type":"object","properties":{{"a":{{"$ref":"#"}},"b":{{"maxLength":{i}}}}}}}"##
        )
    });
    let schema = format!(r#"{{"anyOf":[{choices}]}}"#);
    run(&vocabulary, &schema, &r#"{"a":"#.repeat(60), 60);
}

/// Two brackets can be read in 8,192 ways that all differ.
#[test]
fn readings_followed_at_once_are_limited() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let schema = array_of_choices(128, |i| {
        array_of_choices(64, |j| {
            format!(r#"{{"items":{{"minimum":{}}}}}"#, i * 64 + j)
        })
    });
    run(&vocabulary, &schema, "[[[", 60);
}

fn array_of_choices(count: usize, item: impl Fn(usize) -> String) -> String {
    format!(r#"{{"items":{{"anyOf":[{}]}}}}"#, join(count, item))
}

#[test]
fn many_counters_at_once() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let choices = join(128, |i| {
        format!(
            r#"{{"type":"string","minLength":{i},"maxLength":{}}}"#,
            2 * i + 40
        )
    });
    run(
        &vocabulary,
        &format!(r#"{{"anyOf":[{choices}]}}"#),
        "\"",
        100,
    );
    let choices = join(128, |i| {
        format!(
            r#"{{"type":"number","minimum":{i},"maximum":{}}}"#,
            i * i + 1
        )
    });
    run(
        &vocabulary,
        &format!(r#"{{"items":{{"anyOf":[{choices}]}}}}"#),
        "[",
        300,
    );
}

#[test]
fn large_schemas() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let mut random = Random(3);
    let names: Vec<String> = (0..20_000)
        .map(|i| format!("st{:x}{i}", random.below(1 << 30)))
        .collect();
    let schema = format!(
        r#"{{"type":"array","items":{{"enum":[{}]}}}}"#,
        join(20_000, |i| format!("{:?}", names[i]))
    );
    run(&vocabulary, &schema, "[", 300);

    // Optional members, most of which can never come.
    let members = join(20_000, |i| format!("{:?}:{}", names[i], i % 1000 == 0));
    let schema = format!(r#"{{"properties":{{{members}}},"additionalProperties":false}}"#);
    run(&vocabulary, &schema, "{", 300);

    // One name of 240,000 bytes.
    let name = "st".repeat(120_000);
    let schema = format!(r#"{{"properties":{{"{name}":true}},"required":["{name}"]}}"#);
    run(&vocabulary, &schema, "{", 50);
}

#[test]
fn long_chains_of_references() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let chain = |count: usize, choices: &dyn Fn(usize) -> String| {
        let defs = join(count, |i| format!(r#""d{i}":{}"#, choices(i + 1)));
        format!(r##"{{"$ref":"#/$defs/d0","$defs":{{{defs},"d{count}":{{"type":"integer"}}}}}}"##)
    };
    run(
        &vocabulary,
        &chain(1000, &|i| format!(r##"{{"$ref":"#/$defs/d{i}"}}"##)),
        "",
        20,
    );
    // Too much to search for alternatives, at every schema on the way.
    let time = Instant::now();
    let schema = chain(9000, &|i| {
        format!(r##"{{"anyOf":[{{"$ref":"#/$defs/d{i}"}},{{"$ref":"#/$defs/d0"}}]}}"##)
    });
    assert!(Grammar::json_schema(&schema).is_err());
    assert!(time.elapsed() < COMPILE_LIMIT, "{:?}", time.elapsed());
}

#[test]
fn huge_counts_and_deep_texts() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let schema = r#"{"type":"array","minItems":4000000000,"items":{"type":"string","maxLength":4000000000}}"#;
    run(&vocabulary, schema, "[", 1000);
    for text in [
        "[".repeat(500_000),
        r#"{"items":"#.repeat(50_000),
        " ".repeat(600_000),
        "\"".repeat(600_000),
    ] {
        let time = Instant::now();
        assert!(Grammar::json_schema(&text).is_err());
        assert!(time.elapsed() < COMPILE_LIMIT);
    }
}

/// Every item of a counted array is a new state; memory must not follow.
#[test]
fn memory_does_not_grow_with_the_output() {
    let _turn = TURN.lock();
    let vocabulary = large_vocabulary();
    let schema = r#"{"type":"array","maxItems":1000000,"items":{"type":"array","maxItems":1000000,"items":{"enum":[1,[2]]}}}"#;
    let text = |n: usize| "[".to_owned() + &"[1,[2],1,1],".repeat(n);
    let short = run(&vocabulary, schema, &text(2_000), 0);
    let long = run(&vocabulary, schema, &text(20_000), 0);
    assert!(long.tokens > 9 * short.tokens);
    assert!(
        long.memory < short.memory + (2 << 20),
        "{} and {} bytes, slowest {:?}",
        short.memory,
        long.memory,
        long.slowest
    );
}
