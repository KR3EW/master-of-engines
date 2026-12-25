//! The whole start of `moe serve` with the device profile, on a driver that computes nothing:
//! for the preset, every switch and every pair of switches, for 1, 2, 4 and 8 users. Finds what
//! would end a real start before the first token: a kernel that is not in the list, one that
//! asks for something the list check refuses, a memory plan that does not fit, a barrier that is
//! missing in the order a server records. Needs no GPU, no weights and no shader compiler.
//!
//! Nothing here takes memory, so every start runs on a machine that says it has 1 MB free: a
//! place that asks the machine nevertheless fails here, not on the first small computer.
//!
//! Every start is a process of its own. Without `MOE_REHEARSE_PAIRS=1` the pairs are left out;
//! CI has a job for them. `MOE_REHEARSE_USERS` keeps to one number of users.

use std::path::Path;
use std::process::{Command, Output};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

fn moe(args: &[&str]) -> Output {
    static NUMBER: AtomicUsize = AtomicUsize::new(0);
    // A released program does not look at the variable below.
    const { assert!(cfg!(debug_assertions)) };
    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    let small = format!("moe-1mb-{}-{number}", std::process::id());
    let small = std::env::temp_dir().join(small);
    std::fs::write(&small, "MemTotal: 1024 kB\nMemAvailable: 1024 kB\n").unwrap();
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .arg("rehearse")
        .args(args)
        .env("GLSLC", "/nonexistent/glslc")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan")
        .env("MOE_VK_CHECK_BARRIERS", "1")
        .env("MallocLargeCache", "0")
        .env("MOE_TEST_MEMINFO", &small)
        .output()
        .unwrap();
    std::fs::remove_file(&small).unwrap();
    done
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
    // The contexts whose memory plan fits. Growing memory has one of its own.
    let mut contexts = vec![8192, 16384, 20480, 24576, 32768, 49152, 65536];
    if with.contains("grow=") {
        contexts.clear();
    } else if users == "8"
        && ["accuracy=close", "copy_blocks"]
            .iter()
            .any(|s| with.contains(s))
        && !with.contains("head_screen=off")
        // These two take less memory, the second too little beside what takes more;
        // `half_experts` takes as much as without.
        && !with.contains("half_gdp")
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

    let next = AtomicUsize::new(0);
    let faults = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(s) = starts.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Some(what) = fault(s[0], s[1], s[2], tekken) {
                        let start = format!("users {}, `{}`: {what}", s[0], s[1]);
                        // At once: a run takes long, and what ends it must not hide this.
                        println!("{start}");
                        faults.lock().unwrap().push(start);
                    }
                }
            });
        }
    });
    let mut faults = faults.into_inner().unwrap();
    faults.sort();
    println!("{} starts", starts.len());
    assert!(
        faults.is_empty(),
        "{} of {} starts:\n{}",
        faults.len(),
        starts.len(),
        faults.join("\n")
    );
}

/// What `moe tune` does between its measurements: after every change of the switches the running
/// process has to use exactly the kernels of a fresh start with them, each proven alone twice, and
/// after the change back those from before. Then measuring, stopping, going on and the file.
/// Takes minutes, so without `MOE_REHEARSE_PAIRS=1` only for two users, who have few switches.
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
    for (users, weights) in calls {
        let done = moe(&[
            "--tune",
            "--users",
            users,
            "--prompt-weights",
            weights,
            "--tekken",
            tekken,
        ]);
        let log = String::from_utf8_lossy(&done.stderr);
        let end: Vec<&str> = log.lines().rev().take(4).collect();
        assert!(done.status.success(), "{users} users, {weights}: {end:#?}");
        let said: Value = serde_json::from_slice(&done.stdout).unwrap();
        assert!(said["sets"].as_array().unwrap().len() >= 3, "{said}");
        println!("{said}");
    }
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
        ("libc::statvfs(", "moe-cli/src/prepare.rs"),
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
