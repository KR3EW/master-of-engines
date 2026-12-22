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

/// The script that builds the cache of a release: the same input gives the same
/// bytes, and nothing without an origin gets into the archive.
#[cfg(unix)]
#[test]
fn the_archive_is_reproducible_and_has_origins() {
    use std::os::unix::fs::PermissionsExt as _;
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("SKIPPED: python3 is not available, the script did not run");
        return;
    }
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/kernel_cache.py");
    let dir = TempDir::new("kernel-archive").unwrap();
    let at = |name: &str| dir.path().join(name);
    let run = |command: &str, args: &[(&str, &Path)], more: &[&str]| {
        let mut c = Command::new("python3");
        c.arg(&script).arg(command);
        for (name, value) in args {
            c.arg(name).arg(value);
        }
        c.args(more).output().unwrap()
    };
    let ok = |out: Output| {
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}");
    };
    // Two stand-ins for glslc with different versions and different bytes.
    let compiler = |name: &str, release: u32| {
        let text = format!(
            "#!/bin/sh\n[ \"$1\" = --version ] && {{ echo shaderc v2026.{release}; exit; }}\necho {name}; cat\n"
        );
        std::fs::write(at(name), text).unwrap();
        std::fs::set_permissions(at(name), std::fs::Permissions::from_mode(0o755)).unwrap();
        at(name)
    };
    let (one, two) = (compiler("one", 1), compiler("two", 5));
    let (sources, modules) = (at("sources"), at("modules"));
    std::fs::create_dir(&sources).unwrap();
    // The names are the hashes of the sources.
    let (a, b) = ("b732523f34adf3d6.spv", "ed5ff11a4c7aa576.coop.spv");
    std::fs::write(sources.join(format!("{a}.glsl")), "first").unwrap();
    std::fs::write(sources.join(format!("{b}.glsl")), "second").unwrap();
    let kernels = format!(
        r#"{{"kernels":[{{"module":"{a}","generator_keys":["k/1"]}},{{"module":"{b}","generator_keys":["k/2"]}}]}}"#
    );
    std::fs::write(sources.join("kernels.json"), kernels).unwrap();
    let (list, origin) = (at("list"), at("origin"));
    ok(run(
        "build",
        &[
            ("--sources", &sources),
            ("--glslc", &one),
            ("--out", &modules),
        ],
        &[],
    ));
    let files: [(&str, &Path); 4] = [
        ("--sources", &sources),
        ("--modules", &modules),
        ("--list", &list),
        ("--origin", &origin),
    ];
    // One module comes from the other compiler.
    std::fs::write(modules.join(b), "two\nsecond").unwrap();
    let path = |p: &Path| p.to_str().unwrap().to_owned();
    let out = run("record", &files, &["--glslc", &path(&one)]);
    assert!(!out.status.success() && !list.exists() && !origin.exists());
    let both = ["--glslc", &path(&one), &path(&two)];
    ok(run("record", &files, &both));
    // With both compilers `build` gives exactly the recorded modules.
    let again = at("again");
    let args: [(&str, &Path); 3] = [
        ("--sources", &sources),
        ("--origin", &origin),
        ("--out", &again),
    ];
    ok(run("build", &args, &both));
    for name in [a, b] {
        let read = |d: &Path| std::fs::read(d.join(name)).unwrap();
        assert_eq!(read(&again), read(&modules), "{name}");
    }
    let text = std::fs::read_to_string(&list).unwrap();
    assert_eq!(text.lines().next(), Some(moe_vk::cache_list::HEADER));
    assert_eq!(text.lines().count(), 3);

    // The whole way, with the two stand-ins and the sources given.
    let verify = |work: &Path| {
        run(
            "verify",
            &[
                ("--sources", &sources),
                ("--list", &list),
                ("--origin", &origin),
                ("--work", work),
            ],
            &both,
        )
    };
    let out = verify(&at("work"));
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    ok(out);
    assert!(
        text.contains("2 of 2 modules have the listed bytes"),
        "{text}"
    );
    let good = std::fs::read_to_string(&list).unwrap();
    let digest = good.lines().nth(1).unwrap().rsplit(' ').next().unwrap();
    std::fs::write(&list, good.replace(digest, &"0".repeat(64))).unwrap();
    let out = verify(&at("work2"));
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 of 2 modules"));
    std::fs::write(&list, good).unwrap();

    let pack = |to: &str, more: &[&str]| {
        let to = at(to);
        let mut all = vec!["--trial", "--out", to.to_str().unwrap()];
        all.extend(more);
        run("pack", &files, &all)
    };
    ok(pack("x", &both));
    ok(pack("y", &both));
    let name = "moe-kernel-cache-radeon-8060s-trial.tar.xz";
    let read = |d: &str| std::fs::read(at(d).join(name)).unwrap();
    assert!(read("x") == read("y"), "the archives differ");
    // A compiler that is not at hand must be named.
    ok(pack("z", &["--glslc", &path(&one), "--unchecked", b]));

    let refused = |more: &[&str], what: &str| {
        let out = pack("bad", more);
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{text}");
        assert!(text.contains(what), "{what}: {text}");
        assert!(!at("bad").exists());
    };
    refused(&["--glslc", &path(&one)], "not translated again");
    std::fs::write(modules.join(a), "One\nfirst").unwrap();
    refused(&both, &format!("changed modules: 1 ({a})"));
    std::fs::remove_file(modules.join(a)).unwrap();
    refused(&both, &format!("missing: 1 ({a})"));
    std::fs::write(modules.join(a), "one\nfirst").unwrap();
    std::fs::write(modules.join("00000000000000cc.spv"), "third").unwrap();
    refused(&both, "not expected: 1 (00000000000000cc.spv)");
    std::fs::remove_file(modules.join("00000000000000cc.spv")).unwrap();
    // A listed module without an origin, and one whose source is another.
    let good = std::fs::read_to_string(&origin).unwrap();
    std::fs::write(&origin, good.replace(a, "00000000000000aa.spv")).unwrap();
    refused(&both, "not every module has an origin");
    std::fs::write(&origin, good.replace("k/1", "k/3")).unwrap();
    refused(&both, "the source is not the one of the origin");
    std::fs::write(&origin, good).unwrap();
    ok(pack("x2", &both));
}
