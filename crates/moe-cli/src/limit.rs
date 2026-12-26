//! The memory limit of the container or service this process runs in. Only read and reported:
//! nothing follows it.
//!
//! The limit counts the memory of the process. The memory of the GPU, where the model and the
//! conversations are, is not in it up to Linux 7.4, so a limit that looks far too small may be
//! enough, and one that looks generous does not keep the server from taking the machine.

use std::path::{Component, Path, PathBuf};

use serde_json::{Value, json};

/// Version 1 has no word for "no limit" and shows the largest number of whole pages.
const NO_LIMIT: u64 = 1 << 62;
/// The last version of Linux whose sources were read: it does not count the memory of the GPU.
const COUNTED_NOWHERE_UP_TO: (u32, u32) = (7, 4);

/// What the system says about the memory of the groups this process is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Limit {
    /// The smallest one, its group, what all in that group use now, and the version of cgroups.
    Of {
        bytes: u64,
        used: Option<u64>,
        group: PathBuf,
        version: u8,
    },
    /// No group that can be seen from here has one.
    None,
    /// The system does not say: not Linux, or without the files.
    Unknown,
}

/// The names of the files, limit and use.
fn files(version: u8) -> (&'static str, &'static str) {
    match version {
        2 => ("memory.max", "memory.current"),
        _ => ("memory.limit_in_bytes", "memory.usage_in_bytes"),
    }
}

/// The group of this process and the directory where its hierarchy begins, for one version.
/// `root` stands before every path, `/` outside of tests.
fn group(root: &Path, version: u8) -> Option<(PathBuf, PathBuf)> {
    let has = |list: &str| list.split(',').any(|c| c == "memory");
    let groups = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    // `0::/a/b`, and for version 1 `5:cpu,memory:/a/b`. A path may have colons.
    let path = groups.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let (id, list, path) = (parts.next()?, parts.next()?, parts.next()?);
        let here = match version {
            2 => id == "0" && list.is_empty(),
            _ => has(list),
        };
        here.then(|| PathBuf::from(path))
    })?;
    let mounts = std::fs::read_to_string(root.join("proc/self/mountinfo")).ok()?;
    // `36 35 98:0 /root /mount/point rw - cgroup2 source options`.
    let (top, at) = mounts.lines().find_map(|line| {
        let (mount, system) = line.split_once(" - ")?;
        let mut mount = mount.split(' ').skip(3);
        let (top, at) = (mount.next()?, mount.next()?);
        let mut system = system.split(' ');
        let kind = system.next()?;
        let here = match version {
            2 => kind == "cgroup2",
            _ => kind == "cgroup" && has(system.nth(1)?),
        };
        here.then(|| (PathBuf::from(plain(top)), plain(at)))
    })?;
    let at = root.join(at.trim_start_matches('/'));
    // In a container the mount may begin at its own group while the path is that of the host, or
    // lie outside of what can be seen. Then the group is where the mount begins.
    let below = path.strip_prefix(&top).ok().filter(|below| {
        let mut parts = below.components();
        parts.all(|c| matches!(c, Component::Normal(_)))
    });
    Some((below.map_or_else(|| at.clone(), |below| at.join(below)), at))
}

/// A path as `mountinfo` writes it: a space is `\040`.
fn plain(path: &str) -> String {
    let marks = [("\\040", " "), ("\\011", "\t"), ("\\134", "\\")];
    marks
        .iter()
        .fold(path.to_owned(), |p, (mark, c)| p.replace(mark, c))
}

/// Reads the limits from the group of this process up to where its hierarchy begins. A group
/// cannot use more than any above it, so the smallest one counts.
pub fn read(root: &Path) -> Limit {
    let mut seen = false;
    // With both versions in use only one of them has the memory.
    for version in [2, 1] {
        let Some((group, at)) = group(root, version) else {
            continue;
        };
        let (limit, use_) = files(version);
        let number = |file: PathBuf| -> Option<String> {
            Some(std::fs::read_to_string(file).ok()?.trim().to_owned())
        };
        let mut least: Option<(u64, &Path)> = None;
        for dir in group.ancestors().take_while(|dir| dir.starts_with(&at)) {
            let Some(text) = number(dir.join(limit)) else {
                continue;
            };
            seen = true;
            // `max` is none.
            let Ok(bytes) = text.parse::<u64>() else {
                continue;
            };
            if bytes < NO_LIMIT && least.is_none_or(|(b, _)| bytes < b) {
                least = Some((bytes, dir));
            }
        }
        if let Some((bytes, dir)) = least {
            let used = number(dir.join(use_)).and_then(|t| t.parse().ok());
            return Limit::Of {
                bytes,
                used,
                group: Path::new("/").join(dir.strip_prefix(root).unwrap_or(dir)),
                version,
            };
        }
    }
    // The topmost group has no such file, and without a container the process may be in it.
    let groups = std::fs::read_to_string(root.join("proc/self/cgroup"));
    if seen || groups.is_ok_and(|g| g.lines().any(|l| l.ends_with(":/"))) {
        Limit::None
    } else {
        Limit::Unknown
    }
}

/// What the process holds itself: without files, which the system can drop, and without the
/// memory of the GPU.
pub fn own_bytes(root: &Path) -> Option<u64> {
    let status = std::fs::read_to_string(root.join("proc/self/status")).ok()?;
    let kib = |name: &str| -> Option<u64> {
        let line = status.lines().find_map(|l| l.strip_prefix(name))?;
        line.trim().strip_suffix("kB")?.trim().parse().ok()
    };
    Some((kib("RssAnon:")? + kib("RssShmem:").unwrap_or(0)) * 1024)
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// What the limit is about, for a version of Linux.
fn scope(linux: Option<(u32, u32)>) -> &'static str {
    match linux {
        Some(v) if v <= COUNTED_NOWHERE_UP_TO => {
            "It covers the memory of the process, not what the GPU takes for the model and the \
             conversations: Linux up to 7.4 does not count that there. So it does not keep memory \
             free for others; --keep-free and --total-context do."
        }
        _ => {
            "It covers the memory of the process. Linux up to 7.4 does not count what the GPU takes \
             for the model and the conversations; whether this version does is not known here. If it \
             does, the limit has to be large enough for them as well."
        }
    }
}

/// The line for the start log. `now` is what the process holds, `planned` what it may take
/// besides, with a name for each part.
pub fn line(
    limit: &Limit,
    now: Option<u64>,
    planned: &[(&str, u64)],
    linux: Option<(u32, u32)>,
) -> Value {
    let (bytes, used, group, version) = match limit {
        Limit::Of {
            bytes,
            used,
            group,
            version,
        } => (*bytes, used, group, version),
        Limit::None => {
            return json!({"event": "memory_limit", "state": "none", "message":
                "No memory limit of a container or service was found. One further up cannot be \
                 seen from inside a container."});
        }
        Limit::Unknown => {
            return json!({"event": "memory_limit", "state": "unknown", "message":
                "This system does not say whether a container or service limits the memory."});
        }
    };
    let more: u64 = planned.iter().map(|p| p.1).sum();
    let need = now.unwrap_or(0) + more;
    let small = need > bytes;
    let parts: Vec<String> = planned
        .iter()
        .filter(|p| p.1 > 0)
        .map(|(name, bytes)| format!("{} for {name}", gb(*bytes)))
        .collect();
    let holds = now.map_or_else(
        || "What the process holds now could not be read".to_owned(),
        |now| format!("The process holds {} now", gb(now)),
    );
    let may = if parts.is_empty() {
        String::new()
    } else {
        format!(" and may take up to {}", parts.join(", "))
    };
    let verdict = if small {
        " THAT IS MORE THAN THE LIMIT: the system ends the server when it gets there, also in the \
         middle of an answer. Raise the limit or lower what the process may take."
    } else {
        ""
    };
    let mut line = json!({
        "event": "memory_limit",
        "state": if small { "too small" } else { "enough" },
        "limit_bytes": bytes,
        "group": group.display().to_string(),
        "group_uses_bytes": used,
        "cgroup": version,
        "process_bytes": now,
        "planned_bytes": more,
        "message": format!(
            "The memory limit of this container or service is {}. {} {holds}{may}.{verdict}",
            gb(bytes),
            scope(linux)
        ),
    });
    if small {
        line["level"] = "warn".into();
    }
    line
}

/// For `moe doctor`, which does not know what a server would take.
pub fn report(limit: &Limit, linux: Option<(u32, u32)>) -> String {
    match limit {
        Limit::Of {
            bytes, used, group, ..
        } => {
            let used = used.map_or_else(String::new, |u| format!(", {} in use", gb(u)));
            format!(
                "NOTE: the memory limit of this container or service is {}{used} ({}). {} What the \
                 process of a server needs, moe serve says at its start.",
                gb(*bytes),
                group.display(),
                scope(linux)
            )
        }
        Limit::None => {
            "No memory limit of a container or service was found. One further up cannot \
                        be seen from inside a container."
                .into()
        }
        Limit::Unknown => {
            "Whether a container or service limits the memory cannot be read here.".into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files of a machine, made up. Goes away with the value.
    struct Made(PathBuf);

    impl Made {
        fn new(name: &str, files: &[(&str, &str)]) -> Made {
            let root =
                std::env::temp_dir().join(format!("moe-limit-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            for (file, text) in files {
                let file = root.join(file);
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(file, text).unwrap();
            }
            Made(root)
        }
        /// Limit in bytes, its group and its version; 0: none.
        fn found(&self) -> (u64, String, u8) {
            match read(&self.0) {
                Limit::Of {
                    bytes,
                    group,
                    version,
                    ..
                } => (bytes, group.display().to_string(), version),
                Limit::None => (0, "none".into(), 0),
                Limit::Unknown => (0, "unknown".into(), 0),
            }
        }
    }

    impl Drop for Made {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const V2: &str = "25 30 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n";
    const GIB: u64 = 1 << 30;

    #[test]
    fn a_container_of_version_2_sees_its_own_limit_at_the_top() {
        let m = Made::new(
            "v2",
            &[
                ("proc/self/cgroup", "0::/\n"),
                ("proc/self/mountinfo", V2),
                ("sys/fs/cgroup/memory.max", "8589934592\n"),
                ("sys/fs/cgroup/memory.current", "1073741824\n"),
            ],
        );
        let limit = read(&m.0);
        assert_eq!(
            limit,
            Limit::Of {
                bytes: 8 * GIB,
                used: Some(GIB),
                group: "/sys/fs/cgroup".into(),
                version: 2
            }
        );
    }

    /// The one above is smaller than the own one, and one in between has none.
    #[test]
    fn of_nested_groups_the_smallest_counts() {
        let service = "sys/fs/cgroup/system.slice/moe.service";
        let at = |file: &str| format!("{service}/{file}");
        let m = Made::new(
            "nested",
            &[
                ("proc/self/cgroup", "0::/system.slice/moe.service/inner\n"),
                ("proc/self/mountinfo", V2),
                (&at("inner/memory.max"), "max\n"),
                (&at("memory.max"), "17179869184\n"),
                ("sys/fs/cgroup/system.slice/memory.max", "4294967296\n"),
                ("sys/fs/cgroup/system.slice/memory.current", "5\n"),
            ],
        );
        let above = "/sys/fs/cgroup/system.slice".to_owned();
        assert_eq!(m.found(), (4 * GIB, above, 2));
        std::fs::write(m.0.join(at("inner/memory.max")), "1073741824\n").unwrap();
        assert_eq!(m.found(), (GIB, format!("/{service}/inner"), 2));
    }

    #[test]
    fn version_1_has_its_own_files_and_a_number_for_none() {
        let mounts = "31 25 0:27 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu\n\
                      32 25 0:28 / /sys/fs/cgroup/memory rw,nosuid shared:9 - cgroup cgroup rw,memory\n";
        let own = "sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes";
        let m = Made::new(
            "v1",
            &[
                (
                    "proc/self/cgroup",
                    "5:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n1:name=systemd:/x\n",
                ),
                ("proc/self/mountinfo", mounts),
                (own, "2147483648\n"),
                (
                    "sys/fs/cgroup/memory/memory.limit_in_bytes",
                    "9223372036854771712\n",
                ),
            ],
        );
        let group = "/sys/fs/cgroup/memory/docker/abc".to_owned();
        assert_eq!(m.found(), (2 * GIB, group, 1));
        std::fs::write(m.0.join(own), "9223372036854771712\n").unwrap();
        assert_eq!(m.found(), (0, "none".into(), 0));
    }

    /// The path is that of the host, but the container sees only its own group, where the mount
    /// begins.
    #[test]
    fn a_container_that_knows_its_path_on_the_host() {
        let mounts = "32 25 0:28 /docker/abc /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory\n";
        let m = Made::new(
            "host-path",
            &[
                ("proc/self/cgroup", "4:memory:/docker/abc\n"),
                ("proc/self/mountinfo", mounts),
                ("sys/fs/cgroup/memory/memory.limit_in_bytes", "3221225472\n"),
            ],
        );
        let group = "/sys/fs/cgroup/memory".to_owned();
        assert_eq!(m.found(), (3 * GIB, group.clone(), 1));
        // Another name than the mount has, or outside of what is seen.
        for path in ["4:memory:/other\n", "4:memory:/../sibling\n"] {
            std::fs::write(m.0.join("proc/self/cgroup"), path).unwrap();
            assert_eq!(m.found(), (3 * GIB, group.clone(), 1), "{path}");
        }
    }

    /// Both versions at the same time: the memory is with version 1.
    #[test]
    fn with_both_versions_the_one_that_has_the_memory_counts() {
        let mounts = "40 25 0:29 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n\
                      32 25 0:28 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n";
        let m = Made::new(
            "hybrid",
            &[
                ("proc/self/cgroup", "4:memory:/a\n0::/a\n"),
                ("proc/self/mountinfo", mounts),
                ("sys/fs/cgroup/unified/a/cgroup.procs", "1\n"),
                (
                    "sys/fs/cgroup/memory/a/memory.limit_in_bytes",
                    "1073741824\n",
                ),
            ],
        );
        assert_eq!(m.found(), (GIB, "/sys/fs/cgroup/memory/a".into(), 1));
    }

    #[test]
    fn no_limit_and_nothing_known_are_two_things() {
        let m = Made::new(
            "none",
            &[
                ("proc/self/cgroup", "0::/user.slice\n"),
                ("proc/self/mountinfo", V2),
                ("sys/fs/cgroup/user.slice/memory.max", "max\n"),
            ],
        );
        assert_eq!(read(&m.0), Limit::None);
        // The topmost group has no such file.
        let top = Made::new(
            "top",
            &[("proc/self/cgroup", "0::/\n"), ("proc/self/mountinfo", V2)],
        );
        assert_eq!(read(&top.0), Limit::None);
        // Not Linux; and a group whose files cannot be read.
        assert_eq!(read(&Made::new("empty", &[("x", "")]).0), Limit::Unknown);
        let shut = [
            ("proc/self/cgroup", "0::/shut\n"),
            ("proc/self/mountinfo", V2),
        ];
        assert_eq!(read(&Made::new("shut", &shut).0), Limit::Unknown);
    }

    #[test]
    fn a_mount_point_may_have_a_space() {
        let mounts = "25 30 0:26 / /my\\040groups rw - cgroup2 cgroup2 rw\n";
        let m = Made::new(
            "space",
            &[
                ("proc/self/cgroup", "0::/a\n"),
                ("proc/self/mountinfo", mounts),
                ("my groups/a/memory.max", "1073741824\n"),
            ],
        );
        assert_eq!(m.found().0, GIB);
    }

    #[test]
    fn what_the_process_holds_is_without_files() {
        let status = "Name:\tmoe\nVmRSS:\t 9000 kB\nRssAnon:\t 2000 kB\nRssFile:\t 6976 kB\nRssShmem:\t 24 kB\n";
        let m = Made::new("own", &[("proc/self/status", status)]);
        assert_eq!(own_bytes(&m.0), Some(2024 * 1024));
        assert_eq!(own_bytes(Path::new("/nowhere")), None);
    }

    fn of(bytes: u64) -> Limit {
        Limit::Of {
            bytes,
            used: None,
            group: "/sys/fs/cgroup".into(),
            version: 2,
        }
    }

    #[test]
    fn a_limit_below_what_the_process_may_take_is_a_warning() {
        let planned = [("parked conversations", 6_000_000_000), ("the disk", 0)];
        let line = |limit| super::line(&of(limit), Some(2_000_000_000), &planned, Some((7, 3)));
        let enough = line(8_000_000_000);
        assert_eq!(
            (&enough["state"], &enough["level"]),
            (&"enough".into(), &Value::Null)
        );
        let small = line(7_999_999_999);
        assert_eq!(
            (&small["state"], &small["level"]),
            (&"too small".into(), &"warn".into())
        );
        let said = small["message"].as_str().unwrap();
        for part in [
            "is 8.0 GB",
            "holds 2.0 GB now",
            "6.0 GB for parked conversations",
            "not what the GPU takes",
            "in the middle of an answer",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
        assert!(!said.contains("the disk"), "{said}");
    }

    /// It is known for the versions whose sources were read, and for no other.
    #[test]
    fn what_a_newer_linux_counts_is_not_claimed() {
        for (linux, known) in [
            (Some((6, 12)), true),
            (Some((7, 4)), true),
            (Some((7, 5)), false),
            (Some((8, 0)), false),
            (None, false),
        ] {
            for said in [
                line(&of(1 << 40), Some(1), &[], linux)["message"].to_string(),
                report(&of(1 << 40), linux),
            ] {
                assert_eq!(said.contains("not what the GPU takes"), known, "{said}");
                assert_eq!(said.contains("is not known here"), !known, "{said}");
            }
        }
    }

    /// On Linux the real files can be read, whatever they say.
    #[cfg(target_os = "linux")]
    #[test]
    fn this_machine_says_something() {
        let limit = read(Path::new("/"));
        println!("{limit:?}");
        assert_ne!(limit, Limit::Unknown);
        assert!(own_bytes(Path::new("/")).is_some_and(|b| b > 0));
    }
}
