//! The whole start of `moe serve` with the device profile, on a driver that computes nothing:
//! for the preset, every switch and every pair of switches, for 1, 2, 4 and 8 users. Finds what
//! would end a real start before the first token: a kernel that is not in the list, one that
//! asks for something the list check refuses, a memory plan that does not fit, a barrier that is
//! missing in the order a server records. Needs no GPU, no weights and no shader compiler.
//!
//! Nothing here takes memory, so every start runs on a machine that says it has 1 MB free: a
//! place that asks the machine nevertheless fails here, not on the first small computer.
//!
//! Every start is a process of its own: some things happen once per process, and what the
//! prompt path and the pacing remember for a whole process must not pass from one start to the
//! next. Without `MOE_REHEARSE_PAIRS=1` the pairs are left out; CI has jobs for them.
//! `MOE_REHEARSE_USERS` keeps to one number of users, and `MOE_REHEARSE_PART=K/N` to one of N
//! parts of that. A part prints what it went through; `.github/scripts/join-start-parts.sh` says
//! whether every start was gone through by exactly one part.

use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use serde_json::{Value, json};

/// Processes at the same time, by all tests of this file together.
fn at_once() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

/// Calls `work` with every number below `count`, several at a time.
fn side_by_side(count: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..at_once() {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    work(i);
                }
            });
        }
    });
}

/// `MOE_REHEARSE_PART`: this part and how many there are.
fn part() -> (usize, usize) {
    let Ok(text) = std::env::var("MOE_REHEARSE_PART") else {
        return (1, 1);
    };
    let numbers = text.split_once('/');
    let numbers = numbers.and_then(|(k, n)| Some((k.parse().ok()?, n.parse().ok()?)));
    let (k, n): (usize, usize) = numbers.expect("MOE_REHEARSE_PART: expected K/N");
    assert!(
        (1..=n).contains(&k),
        "MOE_REHEARSE_PART: no part {k} of {n}"
    );
    // The parts are those of one number of users.
    assert!(std::env::var_os("MOE_REHEARSE_USERS").is_some());
    (k, n)
}

/// Ends a test that went through `all`: without parts through each of it, else through what it
/// prints, one digit each.
fn account(what: &str, all: &[String], done: &[AtomicBool]) {
    let (k, n) = part();
    assert_eq!(all.len(), done.len());
    let digit = |d: &AtomicBool| if d.load(Ordering::Relaxed) { '1' } else { '0' };
    let digits: String = done.iter().map(digit).collect();
    if n == 1 {
        assert!(!digits.contains('0'), "{what}: {digits}");
        return;
    }
    let users = std::env::var("MOE_REHEARSE_USERS").unwrap();
    let list = moe_pack::Digest::of(all.join("\n").as_bytes());
    println!("rehearsed {k}/{n}, users {users}, {what} {list}: {digits}");
}

fn moe(args: &[&str]) -> Output {
    static RUNNING: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());
    static NUMBER: AtomicUsize = AtomicUsize::new(0);
    // A released program does not look at the variable below.
    const { assert!(cfg!(debug_assertions)) };
    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    let small = format!("moe-1mb-{}-{number}", std::process::id());
    let small = std::env::temp_dir().join(small);
    std::fs::write(&small, "MemTotal: 1024 kB\nMemAvailable: 1024 kB\n").unwrap();
    let (running, ended) = &RUNNING;
    let mut count = ended
        .wait_while(running.lock().unwrap(), |n| *n >= at_once())
        .unwrap();
    *count += 1;
    drop(count);
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .arg("rehearse")
        .args(args)
        .env("GLSLC", "/nonexistent/glslc")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan")
        .env("MOE_VK_CHECK_BARRIERS", "1")
        .env("MallocLargeCache", "0")
        .env("MOE_TEST_MEMINFO", &small)
        .output();
    *running.lock().unwrap() -= 1;
    ended.notify_one();
    std::fs::remove_file(&small).unwrap();
    done.unwrap()
}

/// What is wrong with a start, if anything.
fn fault(users: &str, with: &str, refused: &str, tekken: &str) -> Option<String> {
    let done = moe(&["--users", users, "--with", with, "--tekken", tekken]);
    let log = String::from_utf8_lossy(&done.stderr);
    // The log of a start is long; its end says why it ended.
    let end = || {
        let lines: Vec<&str> = log.lines().collect();
        let from = lines.len().saturating_sub(3);
        let end = lines[from..].join("\n    ");
        format!(
            "{}: {}",
            done.status,
            end.chars().take(900).collect::<String>()
        )
    };
    if !refused.is_empty() {
        let right = !done.status.success() && log.contains(refused);
        return (!right).then(|| format!("should be refused with `{refused}`; {}", end()));
    }
    if !done.status.success() {
        return Some(end());
    }
    let said: Value = serde_json::from_slice(&done.stdout).unwrap();
    // `near` beside the copy blocks needs both of the switches that take less memory, and nothing
    // that takes more.
    let near = ["accuracy=near", "copy_blocks"]
        .iter()
        .all(|s| with.contains(s))
        && !with.contains("head_screen=off")
        && !(with.contains("half_gdp")
            && with.contains("half_streams")
            && !with.contains("draft_group=together"));
    // The contexts whose memory plan fits. Growing memory has one of its own.
    let mut contexts = vec![8192, 16384, 20480, 24576, 32768, 49152, 65536];
    if with.contains("grow=") {
        contexts.clear();
    } else if users == "8" && near {
        contexts.pop();
    } else if users == "8"
        && ["accuracy=close", "copy_blocks"]
            .iter()
            .any(|s| with.contains(s))
        && !with.contains("head_screen=off")
        // The first two take less memory, the third too little beside what takes more;
        // `half_experts` takes as much as without.
        && !with.contains("half_gdp")
        && !with.contains("compact_experts")
        && (!with.contains("half_streams")
            || with.contains("accuracy=fast")
            || with.contains("draft_group=together"))
    {
        // Documented in docs/several-users.md.
        contexts.pop();
    }
    (said["contexts"] != json!(contexts)).then(|| format!("contexts that fit: {said}"))
}

#[test]
fn every_start_gets_as_far_as_its_first_request() {
    let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let tekken = Path::new(&model).join("tekken.json");
    let tekken = tekken.to_str().unwrap();
    let list = String::from_utf8(moe(&["--list"]).stdout).unwrap();
    let pairs = std::env::var("MOE_REHEARSE_PAIRS").is_ok_and(|v| v == "1");
    let only = std::env::var("MOE_REHEARSE_USERS").ok();
    let starts: Vec<Vec<&str>> = list
        .lines()
        // The last line may have lost its empty end.
        .map(|l| l.split('\t').chain([""]).take(3).collect())
        .filter(|s: &Vec<&str>| pairs || s[1].matches('+').count() != 1)
        .filter(|s| only.as_ref().is_none_or(|u| u == s[0]))
        .collect();
    assert!(starts.len() > 30, "{list}");
    // A start that must fail because a kernel is not listed: the proof that this is noticed.
    assert!(
        starts
            .iter()
            .any(|s| s[2].contains("unplanned replay module"))
    );

    let (k, n) = part();
    let mine: Vec<usize> = (0..starts.len()).filter(|i| i % n == k - 1).collect();
    let done: Vec<AtomicBool> = starts.iter().map(|_| AtomicBool::new(false)).collect();
    let faults = Mutex::new(Vec::new());
    side_by_side(mine.len(), |i| {
        let s = &starts[mine[i]];
        if let Some(what) = fault(s[0], s[1], s[2], tekken) {
            let start = format!("users {}, `{}`: {what}", s[0], s[1]);
            // At once: a run takes long, and what ends it must not hide this.
            println!("{start}");
            faults.lock().unwrap().push(start);
        }
        let twice = done[mine[i]].swap(true, Ordering::Relaxed);
        assert!(!twice, "{s:?} twice");
    });
    let mut faults = faults.into_inner().unwrap();
    faults.sort();
    println!("{} of {} starts", mine.len(), starts.len());
    assert!(
        faults.is_empty(),
        "{} of {} starts:\n{}",
        faults.len(),
        mine.len(),
        faults.join("\n")
    );
    let all: Vec<String> = starts.iter().map(|s| s.join("\t")).collect();
    account("starts", &all, &done);
}

/// What `moe tune` does between its measurements: after every change of the switches the running
/// process has to use exactly the kernels of a fresh start with them, each proven alone twice, and
/// after the change back those from before. Then measuring, stopping, going on and the file.
/// A process goes through a few of these in their order, and several run side by side: with one
/// user there are many. Takes minutes, so without `MOE_REHEARSE_PAIRS=1` only for two users, who have few switches.
#[test]
fn switching_gives_the_kernels_of_a_fresh_start() {
    let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let tekken = Path::new(&model).join("tekken.json");
    let tekken = tekken.to_str().unwrap();
    let pairs = std::env::var("MOE_REHEARSE_PAIRS").is_ok_and(|v| v == "1");
    let only = std::env::var("MOE_REHEARSE_USERS").ok();
    let users: Vec<&str> = match &only {
        Some(one) => vec![one],
        None if pairs => vec!["1", "2", "4", "8"],
        None => vec!["2"],
    };
    // With original weights for prompts too: every switch, `dense_blocks` among them.
    let mut calls: Vec<(&str, &str)> = users.iter().map(|u| (*u, "packed")).collect();
    if users.contains(&"1") {
        calls.push(("1", "original"));
    }
    // What there is to go through, and the pieces: the call, `K/N`, and where its numbers begin.
    let mut all: Vec<String> = Vec::new();
    let mut pieces = Vec::new();
    for (users, weights) in calls {
        let list = moe(&["--list", "--tune", "--users", users]);
        let list = String::from_utf8(list.stdout).unwrap();
        let names: Vec<&str> = list.lines().collect();
        assert!(names.len() >= 4, "{list}");
        let of = names.len().div_ceil(3);
        pieces.extend(
            (1..=of).map(|k| (users, weights, format!("{k}/{of}"), all.len(), names.len())),
        );
        all.extend(names.iter().map(|name| format!("{users} {weights} {name}")));
    }
    let (k, n) = part();
    let mine: Vec<_> = pieces.iter().skip(k - 1).step_by(n).collect();
    let done: Vec<AtomicBool> = all.iter().map(|_| AtomicBool::new(false)).collect();
    side_by_side(mine.len(), |i| {
        let (users, weights, piece, first, count) = mine[i];
        let out = moe(&[
            "--tune",
            "--users",
            users,
            "--prompt-weights",
            weights,
            "--part",
            piece,
            "--tekken",
            tekken,
        ]);
        let log = String::from_utf8_lossy(&out.stderr);
        let end: Vec<&str> = log.lines().rev().take(4).collect();
        let what = format!("{users} users, {weights}, piece {piece}");
        assert!(out.status.success(), "{what}: {end:#?}");
        let said: Value = serde_json::from_slice(&out.stdout).unwrap();
        println!("{said}");
        assert_eq!(said["in_all"], *count, "{what}");
        // What the process says it did, not what it was asked for.
        for at in said["done"].as_array().unwrap() {
            let at = first + at.as_u64().unwrap() as usize;
            assert!(!done[at].swap(true, Ordering::Relaxed), "{what}: twice");
        }
    });
    account("switching", &all, &done);
}

/// One place asks the system for its memory, because that place knows whether anything computes.
/// `moe-bench` describes the machine and never opens a device.
#[test]
fn only_one_place_asks_for_the_memory_of_the_machine() {
    fn files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            match e.path() {
                p if p.is_dir() => files(&p, out),
                p if p.extension().is_some_and(|e| e == "rs") => out.push(p),
                _ => {}
            }
        }
    }
    // Ways to ask, and the one file that may.
    let ways = [
        ("\"/proc/meminfo\"", "moe-vk/src/headroom.rs"),
        ("mem_info_", "moe-vk/src/headroom.rs"),
        ("\"/proc/buddyinfo\"", "moe-vk/src/device.rs"),
        ("\"vm_stat\"", "moe-cli/src/model.rs"),
        ("libc::statvfs(", "moe-engine/src/shelf.rs"),
        ("libc::sysinfo", ""),
        ("hw.memsize", ""),
    ];
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut all = Vec::new();
    for e in std::fs::read_dir(crates).unwrap().flatten() {
        if e.file_name() != "moe-bench" && e.path().join("src").is_dir() {
            files(&e.path().join("src"), &mut all);
        }
    }
    assert!(all.len() > 100, "{} files", all.len());
    let mut seen = [0; 7];
    for file in &all {
        let text = std::fs::read_to_string(file).unwrap();
        let name = file.strip_prefix(crates).unwrap().to_str().unwrap();
        for (i, (way, place)) in ways.iter().enumerate() {
            if text.contains(way) {
                assert_eq!(name, *place, "{way}: use moe_vk::headroom::meminfo");
                seen[i] += 1;
            }
        }
    }
    assert_eq!(seen, [1, 1, 1, 1, 1, 0, 0]);
}

/// A start asks the device for no more than its memory plan says, in the shape of the real model:
/// weights, copies, states, stores, work buffers and what the warm-up needs beside them. The same
/// for what it waits for on the way: a plan that fits must not be refused after the load.
#[test]
fn a_start_takes_no_more_than_its_memory_plan() {
    let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let tekken = Path::new(&model).join("tekken.json");
    let tekken = tekken.to_str().unwrap();
    let list = String::from_utf8(moe(&["--list"]).stdout).unwrap();
    let whole = |users: &str, last: &str| -> String {
        let sets = list.lines().map(|l| l.split('\t').collect::<Vec<_>>());
        let mut sets = sets.filter(|s| s[0] == users && s[1].matches('+').count() > 10);
        let found = sets.find(|s| s[1].split('+').next_back() == Some(last));
        // Growing memory for several users does not go with these.
        found.expect(last)[1].replace("+copy_blocks+grow", "+grow")
    };
    let mut starts: Vec<(&str, String, &str)> = Vec::new();
    for users in ["1", "8"] {
        starts.push((users, String::new(), "24576"));
        starts.push((users, String::new(), "65536"));
        starts.push((users, whole(users, "accuracy=near"), "24576"));
        starts.push((users, "prompt_weights=original".into(), "24576"));
        starts.push((users, whole(users, "grow=f32"), "131072"));
        starts.push((users, "grow=fp8".into(), "1048576"));
    }
    let faults = Mutex::new(Vec::new());
    side_by_side(starts.len(), |i| {
        let (users, with, context) = &starts[i];
        let done = moe(&[
            "--memory",
            "--users",
            users,
            "--with",
            with,
            "--context",
            context,
            "--tekken",
            tekken,
        ]);
        let log = String::from_utf8_lossy(&done.stderr);
        assert!(done.status.success(), "{users} `{with}` {context}: {log}");
        let said = |event: &str| -> Value {
            let lines = log.lines().filter_map(|l| serde_json::from_str(l).ok());
            let mut lines = lines.filter(|v: &Value| v["event"] == event);
            lines.next().expect(event)
        };
        let plan = said("memory_plan")["plan"]["device_bytes_needed"].as_u64();
        let counted = said("counted_memory");
        let (plan, peak) = (plan.unwrap(), counted["peak"].as_u64().unwrap());
        let expected = counted["expected"].as_u64().unwrap();
        let start = format!("{users} users, {context} tokens, `{with}`");
        println!("{start}: plan {plan}, taken {peak}, waited for {expected}");
        assert!(peak > 50_000_000_000, "{start}: not the real model");
        if peak > plan || expected > plan {
            faults.lock().unwrap().push(start);
        }
        // Nor much less: a start that fits must not be refused.
        assert!(plan - peak.min(plan) < 1_500_000_000, "{plan} {peak}");
    });
    let faults = faults.into_inner().unwrap();
    assert!(faults.is_empty(), "{faults:#?}");
}

/// `moe logits` goes the way of a server, so with the preset, with everything that goes together, and
/// with memory that grows it needs no kernel the list does not have.
#[test]
fn logits_need_no_other_kernels() {
    let Some(model) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let tekken = Path::new(&model).join("tekken.json");
    let list = String::from_utf8(moe(&["--list"]).stdout).unwrap();
    let whole = list.lines().filter(|l| l.starts_with("1\t"));
    let whole = whole.map(|l| l.split('\t').nth(1).unwrap_or_default());
    let mut sets: Vec<&str> = whole.filter(|s| s.matches('+').count() > 10).collect();
    assert!(sets.len() > 10);
    sets.extend([
        "",
        "accuracy=plain",
        "accuracy=near",
        "accuracy=close",
        "prompt_weights=original",
    ]);
    side_by_side(sets.len(), |i| {
        let tekken = tekken.to_str().unwrap();
        let done = moe(&["--logits", "--with", sets[i], "--tekken", tekken]);
        let log = String::from_utf8_lossy(&done.stderr);
        let end: Vec<&str> = log.lines().rev().take(3).collect();
        assert!(done.status.success(), "`{}`: {end:#?}", sets[i]);
    });
}
