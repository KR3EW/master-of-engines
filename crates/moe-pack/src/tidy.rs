//! Keeps a directory of caches small and its contents right.
//!
//! A cache is made for one checkpoint, recipe and codec. After an update of any of them its
//! file is never opened again, so whoever opens a cache also clears up behind the others.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::cache::PackCache;
use crate::error::Result;
use crate::sources;

/// Bytes all caches of a directory may take together: room for those of `fast-v1` (2.8 GB),
/// `near-v0` (3.1 GB) and `close-v0` (3.7 GB), so that going back and forth packs nothing anew.
pub const KEEP_BYTES: u64 = 11_000_000_000;

/// Age from which a file under a temporary name belongs to a writer that was interrupted.
const ABANDONED: Duration = Duration::from_secs(3600);

/// `<recipe>-<16 hex digits>` of the file name of a cache part; `None` for any other name.
pub(crate) fn stem(name: &str) -> Option<&str> {
    let (stem, part) = name.strip_suffix(".moepack")?.rsplit_once(".p")?;
    let (recipe, id) = stem.rsplit_once('-')?;
    let known = !recipe.is_empty()
        && part.len() >= 2
        && part.bytes().all(|b| b.is_ascii_digit())
        && id.len() == 16
        && id.bytes().all(|b| b.is_ascii_hexdigit());
    known.then_some(stem)
}

/// Another cache in the directory.
struct Other {
    used: SystemTime,
    parts: Vec<(PathBuf, u64)>,
}

/// Removes what interrupted writers left in a directory: files under a temporary name that
/// nobody has touched for an hour, and records of sources without their cache. What cannot be removed stays.
pub fn remove_abandoned(dir: &Path) {
    let now = SystemTime::now();
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let file_name = entry.file_name();
        let (Some(name), Ok(meta)) = (file_name.to_str(), entry.metadata()) else {
            continue;
        };
        let part = name
            .strip_prefix('.')
            .and_then(|n| n.split_once(".tmp-"))
            .is_some_and(|(name, _)| stem(name).or_else(|| sources::stem_of(name)).is_some());
        let used = meta.modified().unwrap_or(now);
        if meta.is_file() && now.duration_since(used).is_ok_and(|d| d > ABANDONED) {
            if part {
                let _ = fs::remove_file(entry.path());
            } else {
                sources::remove_left_over(&entry.path(), name);
            }
        }
    }
}

impl PackCache {
    /// [`PackCache::verify`] after reading the files once from front to back, so that a disk
    /// reads in order when they are not in memory yet.
    pub fn read_and_verify(&self) -> Result<()> {
        let mut piece = vec![0u8; 16 << 20];
        for path in self.paths() {
            // This only saves time: the checksums are taken from the mapping.
            if let Ok(mut file) = File::open(path) {
                while file.read(&mut piece).is_ok_and(|n| n > 0) {}
            }
        }
        self.verify()
    }

    /// Removes other caches from the directory of this one, the one used longest ago first,
    /// until all of them together take at most `keep_bytes`; and what an interrupted writer
    /// left behind. Touches only files with the names of cache parts, with the record of their
    /// sources, and never this cache.
    /// What cannot be removed stays. Returns the parts of caches it removed, with their sizes:
    /// making one again can take an hour, so whoever calls this says so.
    pub fn tidy_others(&self, keep_bytes: u64) -> Vec<(PathBuf, u64)> {
        let mut removed = Vec::new();
        let Some(first) = self.paths().next() else {
            return removed;
        };
        let dir = match first.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        let now = SystemTime::now();
        // The time of a file is the time of its last use, for every part: others that clear up
        // here look at each file by itself.
        for path in self.paths() {
            if let Ok(file) = File::options().append(true).open(path) {
                let _ = file.set_modified(now);
            }
        }
        let own: Vec<&OsStr> = self.paths().filter_map(Path::file_name).collect();
        remove_abandoned(dir);
        let mut others: BTreeMap<String, Other> = BTreeMap::new();
        let mut total = self.file_bytes();
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let file_name = entry.file_name();
            let (Some(name), Ok(meta)) = (file_name.to_str(), entry.metadata()) else {
                continue;
            };
            if !meta.is_file() || own.contains(&file_name.as_os_str()) {
                continue;
            }
            let used = meta.modified().unwrap_or(now);
            if let Some(stem) = stem(name).filter(|_| !name.starts_with('.')) {
                let other = others.entry(stem.to_string()).or_insert(Other {
                    used,
                    parts: Vec::new(),
                });
                other.used = other.used.max(used);
                other.parts.push((entry.path(), meta.len()));
                total += meta.len();
            }
        }
        let mut others: Vec<Other> = others.into_values().collect();
        others.sort_by_key(|o| o.used);
        for mut other in others {
            if total <= keep_bytes {
                break;
            }
            // The first part first: without it the rest is no cache any more.
            other.parts.sort();
            for (part, bytes) in other.parts {
                if fs::remove_file(&part).is_ok() {
                    sources::forget(&part);
                    total -= bytes;
                    removed.push((part, bytes));
                }
            }
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_names_of_parts_are_known() {
        let id = "aab0fcb713ad90d7";
        assert_eq!(
            stem(&format!("fast-v0-{id}.p00.moepack")),
            Some(&*format!("fast-v0-{id}"))
        );
        for name in [
            "model.safetensors".to_string(),
            format!("fast-v0-{id}.moepack"),
            format!("fast-v0-{id}.p0x.moepack"),
            format!("fast-v0-{id}.p00.moepack.old"),
            format!("-{id}.p00.moepack"),
            "fast-v0-notes.p00.moepack".to_string(),
        ] {
            assert_eq!(stem(&name), None, "{name}");
        }
    }
}
