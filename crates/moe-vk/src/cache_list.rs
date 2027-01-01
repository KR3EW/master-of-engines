//! The list of the modules a device profile may run, and the check of a kernel
//! cache against it. The check happens before a device is opened; afterwards
//! only the words read here are used, never the files.

use crate::device::BINDINGS;
use crate::error::{Error, Result};
use crate::hazard::Access;
use moe_pack::Digest;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// First line of a list. A list in another format (an earlier one had 64-bit
/// stamps and no such line) is refused, never read as a weaker check.
pub const HEADER: &str = "moe-kernel-list sha256 v1";

/// How many names of each kind an error message shows.
const SHOWN: usize = 5;

#[derive(Debug)]
struct Entry<'a> {
    name: &'a str,
    size: usize,
    digest: Digest,
}

/// `<16 hex digits>.spv` or `<16 hex digits>.coop.spv`: never a path.
fn module_name(name: &str) -> bool {
    name.strip_suffix(".spv")
        .map(|n| n.strip_suffix(".coop").unwrap_or(n))
        .is_some_and(|n| {
            n.len() == 16
                && n.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
}

fn parse(list: &str) -> Result<Vec<Entry<'_>>> {
    let bad = |what: String| Error::KernelCache(format!("module list: {what}"));
    let mut lines = list.lines();
    if lines.next() != Some(HEADER) {
        return Err(bad(format!(
            "unsupported format, the first line must be `{HEADER}`"
        )));
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (i, line) in lines.enumerate() {
        let fields: Vec<_> = line.split(' ').collect();
        let entry = match fields.as_slice() {
            [name, size, digest] if module_name(name) => size
                .parse()
                .ok()
                .zip(Digest::from_hex(digest))
                .map(|(size, digest)| Entry { name, size, digest }),
            _ => None,
        }
        .ok_or_else(|| bad(format!("line {} is invalid", i + 2)))?;
        if !seen.insert(entry.name) {
            return Err(bad(format!("{} is listed twice", entry.name)));
        }
        out.push(entry);
    }
    if out.is_empty() {
        return Err(bad("no modules".into()));
    }
    Ok(out)
}

/// First line of a table of accesses.
const ACCESS_HEADER: &str = "moe-kernel-access v2";

/// What each module of a verified directory reads and writes: a line per module with two
/// hexadecimal masks of its bindings ([`crate::hazard::spirv_access`]).
pub fn access_table(dir: &Path, list: &str) -> Result<String> {
    let mut lines: Vec<String> = verify(dir, list)?
        .iter()
        .map(|(name, words)| {
            let access = crate::hazard::spirv_access(words);
            let mask = |f: fn(&Access) -> bool| -> u32 {
                (0..).zip(&access).map(|(i, a)| u32::from(f(a)) << i).sum()
            };
            let (caps, model) = crate::audit::capabilities(words);
            let caps: Vec<String> = caps.iter().map(u32::to_string).collect();
            format!(
                "{name} {:x} {:x} {} {model}",
                mask(|a| a.read),
                mask(|a| a.write),
                caps.join(",")
            )
        })
        .collect();
    lines.sort();
    Ok(format!("{ACCESS_HEADER}\n{}\n", lines.join("\n")))
}

/// Reads an [`access_table`].
pub fn parse_access(table: &str) -> Result<HashMap<String, [Access; BINDINGS]>> {
    let bad =
        |i: usize| Error::KernelCache(format!("table of accesses: line {} is invalid", i + 1));
    let mut lines = table.lines().enumerate();
    if lines.next().map(|l| l.1) != Some(ACCESS_HEADER) {
        return Err(bad(0));
    }
    let mask = |text: &str| {
        let m = u32::from_str_radix(text, 16).ok()?;
        (m >> BINDINGS == 0).then_some(m)
    };
    let mut out = HashMap::new();
    for (i, line) in lines {
        let fields: Vec<_> = line.split(' ').collect();
        let entry = match fields.as_slice() {
            [name, r, w, _, _] if module_name(name) => mask(r).zip(mask(w)).map(|m| (*name, m)),
            _ => None,
        };
        let (name, (r, w)) = entry.ok_or_else(|| bad(i))?;
        let access = std::array::from_fn(|b| Access {
            read: r >> b & 1 == 1,
            write: w >> b & 1 == 1,
        });
        if out.insert(name.to_owned(), access).is_some() {
            return Err(bad(i));
        }
    }
    Ok(out)
}

/// First line of a table of row distances.
const ROWS_HEADER: &str = "moe-kernel-rows v1";

/// What the matrix loads and stores of each module of a verified directory ask for
/// ([`crate::matrix_rows`]): a line per module that has any, with `odd` or `even` and the push
/// constants that have to be multiples of four as a hexadecimal mask.
pub fn row_table(dir: &Path, list: &str) -> Result<String> {
    let modules = verify(dir, list)?;
    let mut lines: Vec<String> = modules
        .iter()
        .filter_map(|(name, words)| {
            let r = crate::matrix_rows::rows(words)?;
            let kind = if r.odd { "odd" } else { "even" };
            Some(format!("{name} {kind} {:x}", r.words))
        })
        .collect();
    lines.sort();
    Ok(format!("{ROWS_HEADER}\n{}\n", lines.join("\n")))
}

/// Reads a [`row_table`].
pub fn parse_rows(table: &str) -> Result<HashMap<String, crate::matrix_rows::Rows>> {
    let bad =
        |i: usize| Error::KernelCache(format!("table of row distances: line {} is invalid", i + 1));
    let mut lines = table.lines().enumerate();
    if lines.next().map(|l| l.1) != Some(ROWS_HEADER) {
        return Err(bad(0));
    }
    let mut out = HashMap::new();
    for (i, line) in lines {
        let fields: Vec<_> = line.split(' ').collect();
        let entry = match fields.as_slice() {
            [name, kind @ ("odd" | "even"), words] if module_name(name) => {
                let words = u16::from_str_radix(words, 16).ok();
                words.map(|words| (*name, *kind == "odd", words))
            }
            _ => None,
        };
        let (name, odd, words) = entry.ok_or_else(|| bad(i))?;
        let rows = crate::matrix_rows::Rows { odd, words };
        if out.insert(name.to_owned(), rows).is_some() {
            return Err(bad(i));
        }
    }
    Ok(out)
}

/// The names of the modules of `list`.
pub(crate) fn names(list: &str) -> Result<std::collections::HashSet<String>> {
    let entries = parse(list)?;
    Ok(entries.iter().map(|e| e.name.to_owned()).collect())
}

/// In place of the modules of `list`, for a start with the driver that computes nothing: modules
/// that do nothing, but read, write and ask for what the `table` ([`access_table`]) says. What a
/// start checks about the real ones is checked about these.
pub(crate) fn stand_ins(list: &str, table: &str) -> Result<HashMap<String, Vec<u32>>> {
    let bad = |name: &str, what: &str| Error::KernelCache(format!("{name}: {what}"));
    let access = parse_access(table)?;
    let rows: HashMap<&str, Vec<&str>> = table
        .lines()
        .skip(1)
        .filter_map(|l| {
            let mut fields = l.split(' ');
            Some((fields.next()?, fields.collect()))
        })
        .collect();
    let mut modules = HashMap::new();
    for (i, e) in parse(list)?.iter().enumerate() {
        let (Some(a), Some(row)) = (access.get(e.name), rows.get(e.name)) else {
            return Err(bad(e.name, "listed, but not in the table of accesses"));
        };
        let numbers =
            |text: &str| -> Option<Vec<u32>> { text.split(',').map(|n| n.parse().ok()).collect() };
        let (Some(caps), Ok(model)) = (numbers(row[2]), row[3].parse()) else {
            return Err(bad(e.name, "invalid capabilities"));
        };
        let mut words = crate::device::empty_kernel(i as u32 + 1, &caps, model);
        crate::hazard::declare(&mut words, a);
        if !(crate::audit::supported_module(&words, true, true)
            || crate::audit::supported_dot_module(&words))
        {
            return Err(bad(e.name, "unsupported capabilities"));
        }
        modules.insert(e.name.to_owned(), words);
    }
    Ok(modules)
}

/// Reads the modules of `dir`, which must be exactly those of `list`: every
/// listed file with its size and SHA-256 and with capabilities the device path
/// supports, and no other `.spv` file.
pub(crate) fn verify(dir: &Path, list: &str) -> Result<HashMap<String, Vec<u32>>> {
    let entries = parse(list)?;
    let io = |e: std::io::Error| Error::KernelCache(format!("{}: {e}", dir.display()));
    let known: HashSet<&str> = entries.iter().map(|e| e.name).collect();
    let mut extra = Vec::new();
    for file in std::fs::read_dir(dir).map_err(io)? {
        let name = file.map_err(io)?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".spv") && !known.contains(name.as_str()) {
            extra.push(name);
        }
    }
    extra.sort();
    let (mut missing, mut changed, mut unsupported) = (Vec::new(), Vec::new(), Vec::new());
    let mut modules = HashMap::with_capacity(entries.len());
    for e in &entries {
        let bytes = match std::fs::read(dir.join(e.name)) {
            Ok(b) => b,
            Err(x) if x.kind() == std::io::ErrorKind::NotFound => {
                missing.push(e.name.to_owned());
                continue;
            }
            Err(x) => return Err(io(x)),
        };
        if bytes.len() != e.size || Digest::of(&bytes) != e.digest {
            changed.push(e.name.to_owned());
            continue;
        }
        // The modules of the screened head are part of every cache; a device opened without
        // `integer_dot` refuses them once more.
        match crate::compile::words(&bytes).filter(|w| {
            crate::audit::supported_module(w, true, true) || crate::audit::supported_dot_module(w)
        }) {
            Some(w) => {
                modules.insert(e.name.to_owned(), w);
            }
            None => unsupported.push(e.name.to_owned()),
        }
    }
    let found: Vec<String> = [
        (&missing, "missing"),
        (&changed, "changed"),
        (&unsupported, "unsupported"),
        (&extra, "not on the list"),
    ]
    .iter()
    .filter(|(names, _)| !names.is_empty())
    .map(|(names, what)| {
        let more = if names.len() > SHOWN { ", ..." } else { "" };
        let shown = names[..names.len().min(SHOWN)].join(", ");
        format!("{} {what} ({shown}{more})", names.len())
    })
    .collect();
    if found.is_empty() {
        Ok(modules)
    } else {
        Err(Error::KernelCache(format!(
            "{}: of {} listed modules: {}",
            dir.display(),
            entries.len(),
            found.join("; ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const A: &str = "00000000000000aa.spv";
    const B: &str = "00000000000000bb.coop.spv";

    struct Cache(PathBuf);
    impl Drop for Cache {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    /// Two different valid modules and their list.
    fn cache(test: &str) -> (Cache, String) {
        let dir =
            std::env::temp_dir().join(format!("moe-cache-list-{}-{test}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut list = format!("{HEADER}\n");
        for (name, generator) in [(A, 0u32), (B, 1)] {
            let mut words = crate::device::EMPTY_KERNEL;
            words[2] = generator;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(dir.join(name), &bytes).unwrap();
            list += &format!("{name} {} {}\n", bytes.len(), Digest::of(&bytes));
        }
        (Cache(dir), list)
    }
    /// Stand-ins keep what the start checks: a kernel without a line in the table and one that
    /// asks for an unknown capability are refused as the real ones would be.
    #[test]
    fn stand_ins_are_refused_like_the_modules() {
        let (c, list) = cache("stand-ins");
        let table = access_table(&c.0, &list).unwrap();
        let made = stand_ins(&list, &table).unwrap();
        assert_eq!(made.len(), 2);
        let real = verify(&c.0, &list).unwrap();
        for (name, words) in &made {
            let of = crate::audit::capabilities;
            assert_eq!(of(words), of(&real[name]));
        }
        let unknown = table.replace(" 1 1\n", " 1,5 1\n");
        assert_ne!(unknown, table);
        let e = stand_ins(&list, &unknown).unwrap_err().to_string();
        assert!(e.contains("unsupported capabilities"), "{e}");
        let short: Vec<&str> = table.lines().take(2).collect();
        let e = stand_ins(&list, &short.join("\n")).unwrap_err().to_string();
        assert!(e.contains("not in the table"), "{e}");
    }

    fn refused(dir: &Path, list: &str) -> String {
        match verify(dir, list) {
            Err(Error::KernelCache(m)) => m,
            other => panic!("not refused: {other:?}"),
        }
    }

    #[test]
    fn the_exact_cache_is_accepted() {
        let (c, list) = cache("exact");
        std::fs::write(c.0.join("README"), "not a module").unwrap();
        let m = verify(&c.0, &list).unwrap();
        assert_eq!(m.len(), 2);
        assert_ne!(m[A], m[B]);
    }

    #[test]
    fn any_wrong_byte_is_refused() {
        let (c, list) = cache("byte");
        let good = std::fs::read(c.0.join(A)).unwrap();
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 1;
            std::fs::write(c.0.join(A), &bad).unwrap();
            assert!(refused(&c.0, &list).contains(&format!("1 changed ({A})")));
        }
        std::fs::write(c.0.join(A), &good[..good.len() - 4]).unwrap();
        assert!(refused(&c.0, &list).contains("1 changed"));
        std::fs::write(c.0.join(A), &good).unwrap();
        assert!(verify(&c.0, &list).is_ok());
    }

    #[test]
    fn a_missing_module_is_refused() {
        let (c, list) = cache("missing");
        std::fs::remove_file(c.0.join(B)).unwrap();
        assert!(refused(&c.0, &list).contains(&format!("1 missing ({B})")));
        assert!(!refused(&c.0.join("nowhere"), &list).is_empty());
    }

    #[test]
    fn a_module_that_is_not_listed_is_refused() {
        let (c, list) = cache("extra");
        let extra = "00000000000000cc.spv";
        std::fs::copy(c.0.join(A), c.0.join(extra)).unwrap();
        assert!(refused(&c.0, &list).contains(&format!("1 not on the list ({extra})")));
    }

    #[test]
    fn a_listed_module_with_unknown_capabilities_is_refused() {
        let (c, list) = cache("capability");
        let mut words = crate::device::EMPTY_KERNEL;
        assert_eq!(words[5], 2 << 16 | 17, "OpCapability");
        words[6] = 5345;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let old = Digest::of(&std::fs::read(c.0.join(A)).unwrap()).to_string();
        std::fs::write(c.0.join(A), &bytes).unwrap();
        let list = list.replace(&old, &Digest::of(&bytes).to_string());
        assert!(refused(&c.0, &list).contains(&format!("1 unsupported ({A})")));
    }

    #[test]
    fn lists_of_another_format_are_refused() {
        let (c, list) = cache("format");
        // The earlier format: no first line, 64-bit stamps.
        let stamps: String = list
            .lines()
            .skip(1)
            .map(|l| format!("{}\n", &l[..l.len() - 48]))
            .collect();
        for old in [stamps.clone(), format!("{HEADER}\n{stamps}")] {
            assert!(refused(&c.0, &old).contains("module list"), "{old}");
        }
        let body = list.strip_prefix(HEADER).unwrap();
        let first = list.lines().nth(1).unwrap();
        for bad in [
            String::new(),
            format!("{HEADER}\n"),
            body.trim_start().to_owned(),
            format!("moe-kernel-list sha256 v2{body}"),
            format!("{list}{first}\n"),
            format!("{list}\n"),
            list.replace(A, "../00000000000000aa.spv"),
            list.replace(A, "00000000000000AA.spv"),
        ] {
            assert!(refused(&c.0, &bad).starts_with("module list"), "{bad}");
        }
    }

    /// The check comes first: with a bad cache a machine without Vulkan
    /// reports the cache, not the missing device.
    #[test]
    fn the_cache_is_checked_before_a_device_is_opened() {
        let (c, list) = cache("order");
        std::fs::remove_file(c.0.join(A)).unwrap();
        for cache_dir in [Some(c.0.clone()), None] {
            let opts = crate::backend::VkOptions {
                cache_dir,
                ..Default::default()
            };
            let e = crate::backend::VkBackend::open_replay(&c.0, opts, Some(&list));
            assert!(matches!(e, Err(Error::KernelCache(_))));
        }
    }
}
