//! The memory limit of the container or service this process runs in. Only read and reported:
//! nothing follows it.
//!
//! The limit counts the memory of the process. The memory of the GPU, where the model and the
//! conversations are, is not in it up to Linux 7.4, so a limit that looks far too small may be
//! enough, and one that looks generous does not keep the server from taking the machine.
//!
//! The file cache counts as well, also for files that are mapped, but it gives way when the group
//! needs memory. So the files of the weights, far larger than any limit, are no reason for a
//! warning; what the process holds itself is.

use std::path::{Component, Path, PathBuf};

use serde_json::{Value, json};

/// Version 1 has no word for "no limit" and shows the largest number of whole pages.
const NO_LIMIT: u64 = 1 << 62;
/// The last version of Linux whose sources were read: it does not count the memory of the GPU.
const COUNTED_NOWHERE_UP_TO: (u32, u32) = (7, 4);

/// Where the files of the system are: `/`.
pub fn root() -> PathBuf {
    // Tests put a made-up system here; a released program does not look.
    #[cfg(debug_assertions)]
    if let Some(root) = std::env::var_os("MOE_TEST_SYSTEM") {
        return root.into();
    }
    "/".into()
}

/// The group with the smallest limit of those this process is in, and what all in it use now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub bytes: u64,
    /// Everything that counts, with the file cache.
    pub used: Option<u64>,
    /// The part of it that does not give way: memory of processes, without files.
    pub held: Option<u64>,
    /// What may go to swap besides, as far as is known. `u64::MAX`: nothing is known.
    pub swap: u64,
    pub path: PathBuf,
    /// The version of cgroups.
    pub version: u8,
}

/// What the system says about the memory of the groups this process is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Limit {
    Of(Group),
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

/// A line `name number` of `memory.stat`.
fn stat(text: &str, name: &str) -> Option<u64> {
    let mut lines = text.lines().filter_map(|l| l.split_once(' '));
    lines.find(|l| l.0 == name)?.1.trim().parse().ok()
}

/// What a group may put into swap at most: the least of its own limit, those above it, and what
/// the machine has left.
fn swap(root: &Path, group: &Path, at: &Path, version: u8) -> u64 {
    let number = |dir: &Path, file: &str| -> Option<u64> {
        let text = std::fs::read_to_string(dir.join(file)).ok()?;
        text.trim().parse().ok()
    };
    let of_groups = group
        .ancestors()
        .take_while(|dir| dir.starts_with(at))
        .filter_map(|dir| match version {
            2 => number(dir, "memory.swap.max"),
            _ => {
                let both = number(dir, "memory.memsw.limit_in_bytes")?;
                Some(both.saturating_sub(number(dir, "memory.limit_in_bytes")?))
            }
        });
    let machine = std::fs::read_to_string(root.join("proc/meminfo")).ok();
    let machine = machine.and_then(|text| kib(&text, "SwapFree:"));
    of_groups.chain(machine).min().unwrap_or(u64::MAX)
}

/// The bytes of a line `name 12 kB`.
fn kib(text: &str, name: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix(name))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib * 1024)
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
            let text = number(dir.join("memory.stat")).unwrap_or_default();
            let (own, shared) = match version {
                2 => ("anon", "shmem"),
                _ => ("total_rss", "total_shmem"),
            };
            let held = stat(&text, own).map(|own| own + stat(&text, shared).unwrap_or(0));
            return Limit::Of(Group {
                bytes,
                used,
                held,
                swap: swap(root, &group, &at, version),
                path: Path::new("/").join(dir.strip_prefix(root).unwrap_or(dir)),
                version,
            });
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
    Some(kib(&status, "RssAnon:")? + kib(&status, "RssShmem:").unwrap_or(0))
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

/// What a load needs, in bytes, without the memory of the GPU.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    /// What the process has at once in any case.
    pub least: u64,
    /// What it may have at once.
    pub most: u64,
    /// The files that are read through the file cache.
    pub files: u64,
    /// What the process may take when the load is over.
    pub later: u64,
}

fn no_limit(limit: &Limit) -> Option<Value> {
    let (state, message) = match limit {
        Limit::Of(_) => return None,
        Limit::None => (
            "none",
            "No memory limit of a container or service was found. One further up cannot be seen \
             from inside a container.",
        ),
        Limit::Unknown => (
            "unknown",
            "This system does not say whether a container or service limits the memory.",
        ),
    };
    Some(json!({"event": "memory_limit", "state": state, "message": message}))
}

/// The line before the load. `now` is what the process holds already. "too small" is only said if
/// the least that is needed goes neither into the limit nor into swap; "tight" if it may be too
/// little. Both are warnings, and nothing is refused.
pub fn before(limit: &Limit, now: Option<u64>, load: &Load, linux: Option<(u32, u32)>) -> Value {
    let group = match limit {
        Limit::Of(group) => group,
        other => return no_limit(other).unwrap_or_default(),
    };
    let now = now.unwrap_or(0);
    // Others in the group may end meanwhile, so only what this process holds is certain.
    let certain = now + load.least;
    let most = group.held.unwrap_or(0).max(now) + load.most.max(load.later);
    let (state, verdict) = if certain > group.bytes.saturating_add(group.swap) {
        let swap = match group.swap {
            0 => String::new(),
            swap => format!(" and {} of swap", gb(swap)),
        };
        let verdict = format!(
            "THE LOAD DOES NOT FIT: it has at least {} in the process at once, more than the limit{swap}. \
             The system will most likely end this process in the middle of the load, without a \
             message. It goes on all the same. Raise the limit to {} or more.",
            gb(certain),
            gb_up(most)
        );
        ("too small", verdict)
    } else if most > group.bytes {
        let verdict = format!(
            "It may be too small: up to {} may be needed at once, now or when the server runs. If it \
             is reached, the system ends this process, unless swap makes room. {} are enough.",
            gb(most),
            gb_up(most)
        );
        ("tight", verdict)
    } else {
        let verdict = format!(
            "By this estimate it is enough: up to {} may be needed at once.",
            gb(most)
        );
        ("enough", verdict)
    };
    let mut line = json!({
        "event": "memory_limit",
        "when": "before the load",
        "state": state,
        "limit_bytes": group.bytes,
        "swap_bytes": (group.swap != u64::MAX).then_some(group.swap),
        "group": group.path.display().to_string(),
        "group_uses_bytes": group.used,
        "group_holds_bytes": group.held,
        "cgroup": group.version,
        "process_bytes": now,
        "load_least_bytes": load.least,
        "load_most_bytes": load.most,
        "file_bytes": load.files,
        "planned_bytes": load.later,
        "message": format!(
            "The memory limit of this container or service is {}. {verdict} The {} of weight files \
             are not in these numbers: they go through the file cache, which counts but gives way. {}",
            gb(group.bytes),
            gb(load.files),
            scope(linux)
        ),
    });
    if state != "enough" {
        line["level"] = "warn".into();
    }
    line
}

/// Whole GB that are enough.
fn gb_up(bytes: u64) -> String {
    format!("{} GB", bytes.div_ceil(1_000_000_000))
}

/// The line when the model is there. `now` is what the process holds, `planned` what it may take
/// besides, with a name for each part.
pub fn line(
    limit: &Limit,
    now: Option<u64>,
    planned: &[(&str, u64)],
    linux: Option<(u32, u32)>,
) -> Value {
    let group = match limit {
        Limit::Of(group) => group,
        other => return no_limit(other).unwrap_or_default(),
    };
    let bytes = group.bytes;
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
        "when": "loaded",
        "state": if small { "too small" } else { "enough" },
        "limit_bytes": bytes,
        "group": group.path.display().to_string(),
        "group_uses_bytes": group.used,
        "group_holds_bytes": group.held,
        "cgroup": group.version,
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
        Limit::Of(group) => {
            let used = group
                .used
                .map_or_else(String::new, |u| format!(", {} in use", gb(u)));
            format!(
                "NOTE: the memory limit of this container or service is {}{used} ({}). {} What the \
                 process of a server needs, moe serve says at its start.",
                gb(group.bytes),
                group.path.display(),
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
                Limit::Of(g) => (g.bytes, g.path.display().to_string(), g.version),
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
                ("sys/fs/cgroup/memory.current", "5368709120\n"),
                (
                    "sys/fs/cgroup/memory.stat",
                    "anon 1000\nfile 5368700000\nshmem 24\nanon_thp 7\n",
                ),
                ("sys/fs/cgroup/memory.swap.max", "2147483648\n"),
                (
                    "proc/meminfo",
                    "SwapTotal: 9000000 kB\nSwapFree: 1048576 kB\n",
                ),
            ],
        );
        // Of the 5 GiB in use nearly all is file cache.
        let group = Group {
            bytes: 8 * GIB,
            used: Some(5 * GIB),
            held: Some(1024),
            swap: GIB,
            path: "/sys/fs/cgroup".into(),
            version: 2,
        };
        assert_eq!(read(&m.0), Limit::Of(group));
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

    fn group(bytes: u64, held: u64, swap: u64) -> Limit {
        Limit::Of(Group {
            bytes,
            used: None,
            held: Some(held),
            swap,
            path: "/sys/fs/cgroup".into(),
            version: 2,
        })
    }

    fn of(bytes: u64) -> Limit {
        group(bytes, 0, 0)
    }

    /// Swap is limited by the group, those above it and the machine; version 1 has one number for
    /// both together. What nobody says is not taken for none.
    #[test]
    fn swap_is_the_least_of_what_all_allow() {
        let swap_of = |files: &[(&str, &str)]| match read(&Made::new("swap", files).0) {
            Limit::Of(g) => g.swap,
            other => panic!("{other:?}"),
        };
        let v2 = [
            ("proc/self/cgroup", "0::/a/b\n"),
            ("proc/self/mountinfo", V2),
            ("sys/fs/cgroup/a/b/memory.max", "1000\n"),
        ];
        assert_eq!(swap_of(&v2), u64::MAX);
        let with = |more: &[(&'static str, &'static str)]| swap_of(&[&v2[..], more].concat());
        let own = ("sys/fs/cgroup/a/b/memory.swap.max", "max\n");
        assert_eq!(with(&[own]), u64::MAX);
        let above = ("sys/fs/cgroup/a/memory.swap.max", "4096\n");
        assert_eq!(with(&[own, above]), 4096);
        assert_eq!(with(&[above, ("proc/meminfo", "SwapFree: 0 kB\n")]), 0);
        let mounts = "32 25 0:28 / /m rw - cgroup cgroup rw,memory\n";
        let v1 = [
            ("proc/self/cgroup", "4:memory:/\n"),
            ("proc/self/mountinfo", mounts),
            ("m/memory.limit_in_bytes", "1000\n"),
            ("m/memory.memsw.limit_in_bytes", "1500\n"),
            ("m/memory.stat", "rss 1\ntotal_rss 40\ntotal_shmem 2\n"),
        ];
        assert_eq!(swap_of(&v1), 500);
        let Limit::Of(g) = read(&Made::new("swap-v1", &v1).0) else {
            panic!("no limit");
        };
        assert_eq!(g.held, Some(42));
    }

    const LOAD: Load = Load {
        least: 2_000_000_000,
        most: 5_000_000_000,
        files: 78_000_000_000,
        later: 1_000_000_000,
    };

    /// Only what is certain is called so; the files never count.
    #[test]
    fn the_load_is_judged_by_what_it_needs_for_sure_and_at_most() {
        let state = |limit: &Limit, now: u64| {
            let line = before(limit, Some(now), &LOAD, Some((7, 3)));
            assert_eq!(line["level"] == "warn", line["state"] != "enough");
            line["state"].as_str().unwrap().to_owned()
        };
        let g = 1_000_000_000;
        assert_eq!(state(&of(6 * g), g), "enough");
        assert_eq!(state(&of(6 * g - 1), g), "tight");
        assert_eq!(state(&of(3 * g), g), "tight");
        assert_eq!(state(&of(3 * g - 1), g), "too small");
        // With swap, or without knowing of it, it is not certain any more.
        for swap in [1, u64::MAX] {
            assert_eq!(state(&group(3 * g - 1, 0, swap), g), "tight", "{swap}");
        }
        // Another process of the group makes it tight, but it may end.
        assert_eq!(state(&group(6 * g, 2 * g, 0), g), "tight");
        assert_eq!(state(&group(3 * g, 3 * g, 0), g), "tight");
    }

    #[test]
    fn what_does_not_fit_says_what_would() {
        let line = before(&of(1_500_000_000), Some(100_000_000), &LOAD, Some((7, 3)));
        let said = line["message"].as_str().unwrap();
        for part in [
            "is 1.5 GB",
            "at least 2.1 GB in the process at once, more than the limit.",
            "Raise the limit to 6 GB",
            "78.0 GB of weight files are not in these numbers",
            "not what the GPU takes",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
        // What comes after the load counts too.
        let later = Load {
            later: 9_000_000_000,
            ..LOAD
        };
        let line = before(&of(8_000_000_000), Some(0), &later, None);
        assert_eq!(line["state"], "tight");
        assert!(
            line["message"]
                .as_str()
                .unwrap()
                .contains("9 GB are enough")
        );
        for other in [Limit::None, Limit::Unknown] {
            assert!(before(&other, None, &LOAD, None)["level"].is_null());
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
