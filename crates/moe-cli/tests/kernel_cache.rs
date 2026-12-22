//! The commands with a device profile and a kernel cache that is absent or does
//! not match: a clear message and exit code 2, before a device is opened.

use std::path::Path;
use std::process::{Command, Output};

use moe_format::testing::TempDir;

fn check(dir: &Path, cache: Option<&Path>) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_moe"));
    c.args(["batch", "--device-profile", "radeon-8060s"])
        .args(["--verify-cache-only", "--runs", "none.json"])
        .args(["--out", "none.jsonl", "--model"])
        .arg(dir)
        .env_remove("MOE_VK_CACHE_DIR")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan");
    if let Some(cache) = cache {
        c.arg("--kernel-cache").arg(cache);
    }
    c.output().unwrap()
}

#[test]
fn an_absent_or_wrong_cache_is_explained() {
    let dir = TempDir::new("kernel-cache").unwrap();
    let empty = dir.path().join("empty");
    let other = dir.path().join("other");
    for d in [&empty, &other] {
        std::fs::create_dir(d).unwrap();
    }
    std::fs::write(other.join("0123456789abcdef.spv"), "x").unwrap();
    let nowhere = dir.path().join("nowhere");
    for (cache, what) in [
        (None, "no directory given"),
        (Some(nowhere.as_path()), "nowhere"),
        (Some(empty.as_path()), "missing"),
        (
            Some(other.as_path()),
            "1 not on the list (0123456789abcdef.spv)",
        ),
    ] {
        let out = check(dir.path(), cache);
        let text = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{text}");
        assert!(text.starts_with("moe: kernel cache: "), "{text}");
        for part in [
            what,
            "--kernel-cache",
            "/releases",
            "docs/device-profile.md",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }
}
