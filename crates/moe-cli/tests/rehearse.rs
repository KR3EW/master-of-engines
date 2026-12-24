//! The whole start of `moe serve` with the device profile, on a driver that computes nothing:
//! for the preset, every switch and every pair of switches, for 1, 2, 4 and 8 users. Finds what
//! would end a real start before the first token: a kernel that is not in the list, one that
//! asks for something the list check refuses, a memory plan that does not fit, a barrier that is
//! missing in the order a server records. Needs no GPU, no weights and no shader compiler.
//!
//! Every start is a process of its own. Without `MOE_REHEARSE_PAIRS=1` the pairs are left out;
//! CI has a job for them. `MOE_REHEARSE_USERS` keeps to one number of users.

use std::path::Path;
use std::process::{Command, Output};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

fn moe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_moe"))
        .arg("rehearse")
        .args(args)
        .env("GLSLC", "/nonexistent/glslc")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan")
        .env("MOE_VK_CHECK_BARRIERS", "1")
        .env("MallocLargeCache", "0")
        .output()
        .unwrap()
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
        .map(|l| l.split('\t').collect())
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
    for users in users {
        let done = moe(&["--tune", "--users", users, "--tekken", tekken]);
        let log = String::from_utf8_lossy(&done.stderr);
        let end: Vec<&str> = log.lines().rev().take(4).collect();
        assert!(done.status.success(), "{users} users: {end:#?}");
        let said: Value = serde_json::from_slice(&done.stdout).unwrap();
        assert!(said["sets"].as_array().unwrap().len() >= 3, "{said}");
        println!("{said}");
    }
}
