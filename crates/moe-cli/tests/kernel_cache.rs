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

/// The script that packs the cache of a release: the same input gives the same
/// bytes, and modules that do not match the list are refused.
#[test]
fn the_archive_is_reproducible_and_exact() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("SKIPPED: python3 is not available, the script did not run");
        return;
    }
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/kernel_cache.py");
    let run = |args: &[&Path]| {
        Command::new("python3")
            .arg(&script)
            .args(args)
            .env_remove("MOE_KERNEL_SOURCES")
            .output()
            .unwrap()
    };
    let dir = TempDir::new("kernel-archive").unwrap();
    let at = |name: &str| dir.path().join(name);
    let (modules, list) = (at("modules"), at("list"));
    let (a, b) = ("00000000000000aa.spv", "00000000000000bb.coop.spv");
    std::fs::create_dir(&modules).unwrap();
    std::fs::write(modules.join(a), "first").unwrap();
    std::fs::write(modules.join(b), "second").unwrap();
    let out = run(&[Path::new("list"), &modules]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.lines().next(), Some(moe_vk::cache_list::HEADER));
    assert_eq!(text.lines().count(), 3);
    std::fs::write(&list, text).unwrap();
    let pack = |to: &str| {
        run(&[
            Path::new("pack"),
            Path::new("--trial"),
            Path::new("--allow-without-source"),
            Path::new("--modules"),
            &modules,
            Path::new("--list"),
            &list,
            Path::new("--out"),
            &at(to),
        ])
    };
    let name = "moe-kernel-cache-radeon-8060s-trial.tar.xz";
    for to in ["one", "two"] {
        let out = pack(to);
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}");
    }
    assert_eq!(
        std::fs::read(at("one").join(name)).unwrap(),
        std::fs::read(at("two").join(name)).unwrap()
    );
    let refused = |what: &str| {
        let out = pack("bad");
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{text}");
        assert!(text.contains(what), "{text}");
        assert!(!at("bad").exists());
    };
    std::fs::write(modules.join(a), "First").unwrap();
    refused("changed: 1 (00000000000000aa.spv)");
    std::fs::remove_file(modules.join(a)).unwrap();
    refused("missing: 1 (00000000000000aa.spv)");
    std::fs::write(modules.join(a), "first").unwrap();
    std::fs::write(modules.join("00000000000000cc.spv"), "third").unwrap();
    refused("not on the list: 1 (00000000000000cc.spv)");
}
