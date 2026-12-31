//! What the packed tensors of a cache were made from, remembered in a small file beside it.
//!
//! The key of a cache knows every weight file by its header and a few samples. A model of which
//! only some layers were trained further can have the same key. So a file beside the cache,
//! `<recipe>-<16 hex digits>.sources.json`, holds the times of the weight files and one checksum
//! over all tensors that were packed ([`tensor_digest`]). While the times are the same nothing is
//! read. If they are not, those tensors are read again and compared: a copy of the model keeps
//! its cache, another model does not get it ([`PackCache::check_sources`]).
//!
//! A cache of an earlier version has no such file. It is used only if it was made after the last
//! change of every weight file.

use std::fs::{self, Metadata, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use moe_format::catalog::TensorView;
use moe_format::{MistralCheckpoint, WeightView};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::cache::PackCache;
use crate::digest::Digest;
use crate::error::{CacheError, Error, Result};
use crate::pack::nonce;

/// End of the name of the file.
const SUFFIX: &str = ".sources.json";
const VERSION: u32 = 1;
/// Bytes that get a checksum of their own, so that all cores can work on a tensor.
const PIECE: usize = 4 << 20;
/// Bytes read at a time.
const READ: usize = 8 * PIECE;

/// A weight file as it was: one that was written, replaced or copied since has another one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    file: String,
    bytes: u64,
    /// Last change of the content, in nanoseconds since 1970. A copy can keep it.
    modified_ns: i64,
    /// Last change of the file itself (ctime), which nothing keeps. Unix only.
    changed_ns: Option<i64>,
}

fn since_1970(time: std::io::Result<std::time::SystemTime>) -> Option<i64> {
    let since = time.ok()?.duration_since(UNIX_EPOCH).ok()?;
    i64::try_from(since.as_nanos()).ok()
}

impl Stamp {
    fn new(path: &Path, meta: &Metadata) -> Self {
        #[cfg(unix)]
        let changed_ns = {
            use std::os::unix::fs::MetadataExt as _;
            let seconds = meta.ctime().saturating_mul(1_000_000_000);
            Some(seconds.saturating_add(meta.ctime_nsec()))
        };
        #[cfg(not(unix))]
        let changed_ns = None;
        Stamp {
            file: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            bytes: meta.len(),
            modified_ns: since_1970(meta.modified()).unwrap_or(0),
            changed_ns,
        }
    }
}

/// The weight files `checkpoint` has open. An error if one of them is not what its path leads to
/// any more: what is read from it says nothing about the files of the next start.
fn stamps(checkpoint: &MistralCheckpoint) -> Result<Vec<Stamp>> {
    let files = checkpoint.catalog().files().iter();
    files
        .map(|file| {
            let path = file.path();
            let now = fs::metadata(path).map_err(|e| Error::io(path, e))?;
            let opened = Stamp::new(path, file.opened());
            if opened != Stamp::new(path, &now) {
                let why = "the file was changed or replaced while it was in use";
                return Err(Error::io(path, std::io::Error::other(why)));
            }
            Ok(opened)
        })
        .collect()
}

/// The content of the file.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    version: u32,
    /// The cache it belongs to, see [`identity`].
    cache: Digest,
    /// Over the [`tensor_digest`] of every packed tensor, in the order of their names.
    tensors: Digest,
    files: Vec<Stamp>,
}

/// Tells a cache from another one of the same key: over the checksums of the headers of its
/// parts, which hold those of all tensors.
fn identity(headers: &[Digest]) -> Digest {
    joined(b"moe-pack cache v1", headers)
}

fn joined(name: &[u8], digests: &[Digest]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update(name);
    for digest in digests {
        hasher.update(digest.0);
    }
    Digest(hasher.finalize().into())
}

/// The stored bytes of a weight, then those of its scales.
fn planes<'a>(weight: &WeightView<'a>) -> impl Iterator<Item = TensorView<'a>> {
    let scales = weight.scales().map(|s| s.tensor());
    [Some(weight.tensor()), scales].into_iter().flatten()
}

fn hash_pieces(bytes: &[u8]) -> Vec<Digest> {
    bytes.par_chunks(PIECE).map(Digest::of).collect()
}

fn of_pieces(weight: &WeightView<'_>, pieces: &[Digest]) -> Digest {
    let mut name = format!("moe-pack source v1\n{}\n", weight.name());
    for plane in planes(weight) {
        name.push_str(&format!("{}\n", plane.data().len()));
    }
    joined(name.as_bytes(), pieces)
}

/// Checksum of what a tensor is packed from: its stored bytes and its scales. Take it where the
/// bytes are read anyway.
pub fn tensor_digest(weight: &WeightView<'_>) -> Digest {
    let pieces: Vec<Digest> = planes(weight).flat_map(|p| hash_pieces(p.data())).collect();
    of_pieces(weight, &pieces)
}

/// The file that belongs to the cache with this part.
fn beside(part: &Path) -> Option<PathBuf> {
    let stem = crate::tidy::stem(part.file_name()?.to_str()?)?;
    Some(part.with_file_name(format!("{stem}{SUFFIX}")))
}

/// `<recipe>-<16 hex digits>` of the name of such a file.
pub(crate) fn stem_of(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(SUFFIX)?;
    crate::tidy::stem(&format!("{stem}.p00.moepack")).map(|_| stem)
}

/// Removes the file beside a part of a cache that was removed.
pub fn forget(part: &Path) {
    if let Some(file) = beside(part) {
        let _ = fs::remove_file(file);
    }
}

fn write_new(path: &Path, record: &Record) -> Result<()> {
    let json = serde_json::to_vec_pretty(record)
        .map_err(|e| Error::Codec(format!("cannot serialise the record of the sources: {e}")))?;
    let io = |e| Error::io(path, e);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io)?;
    file.write_all(&json).map_err(io)?;
    file.sync_all().map_err(io)
}

/// Writes the record of a cache under a temporary name. `headers` and `tensors` as for the
/// parts. Fails if a weight file changed since `checkpoint` was opened: then nobody knows what
/// was packed.
pub(crate) fn write_for(
    checkpoint: &MistralCheckpoint,
    temp: &Path,
    headers: &[Digest],
    tensors: &[Digest],
) -> Result<()> {
    let record = Record {
        version: VERSION,
        cache: identity(headers),
        tensors: joined(b"moe-pack sources v1", tensors),
        files: stamps(checkpoint)?,
    };
    write_new(temp, &record)
}

/// Name of the file beside part 0 with the name `first`.
pub(crate) fn name_beside(first: &str) -> String {
    let stem = first.strip_suffix(".p00.moepack").unwrap_or(first);
    format!("{stem}{SUFFIX}")
}

/// How a cache was found to belong to the weight files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sources {
    /// By its record.
    Recorded,
    /// It has none, and is younger than every weight file. [`PackCache::record_sources`] gives it
    /// one.
    Younger,
}

/// Hears the reason and the number of bytes before weight files are read again.
pub type Reading<'a> = &'a mut dyn FnMut(&str, u64);

impl PackCache {
    fn record_path(&self) -> Option<PathBuf> {
        self.paths().next().and_then(beside)
    }

    /// The record of this very cache. One that cannot be read, or belongs to an earlier cache of
    /// the same name, is none.
    fn record(&self) -> Option<Record> {
        let json = fs::read(self.record_path()?).ok()?;
        let record: Record = serde_json::from_slice(&json).ok()?;
        let own = record.version == VERSION && record.cache == identity(&self.header_digests());
        own.then_some(record)
    }

    /// Whether the cache has a record of its sources.
    pub fn has_record(&self) -> bool {
        self.record().is_some()
    }

    fn foreign(&self, why: String) -> Error {
        let path = self.paths().next().unwrap_or(Path::new(""));
        Error::cache(path, CacheError::Sources(why))
    }

    /// Whether the cache was made after the last change of every weight file. The time of its last
    /// change says nothing, that is the time of its last use: what counts is when the files came
    /// into being. Where the system does not tell, the answer is no.
    fn is_younger(&self, files: &[Stamp]) -> bool {
        let made = self.paths().map(|path| {
            let meta = fs::metadata(path).ok()?;
            Some(since_1970(meta.created())?.min(since_1970(meta.modified())?))
        });
        // `None` is the least of all.
        let Some(made) = made.min().flatten() else {
            return false;
        };
        let older = |s: &Stamp| s.modified_ns < made && s.changed_ns.is_some_and(|c| c < made);
        files.iter().all(older)
    }

    /// Reads the tensors of this cache from the weight files, in the order they have there.
    fn read_sources(&self, checkpoint: &MistralCheckpoint) -> Result<Digest> {
        let files = checkpoint.catalog().files();
        let mut weights = self
            .tensors()
            .map(|t| Ok(checkpoint.weight_by_name(t.name())?))
            .collect::<Result<Vec<_>>>()?;
        weights.sort_by_key(|w| (w.tensor().file_index(), w.tensor().info().begin));
        let mut buffer = vec![0; READ];
        let mut digests = Vec::with_capacity(weights.len());
        for weight in &weights {
            let mut pieces = Vec::new();
            for plane in planes(weight) {
                let file = &files[plane.file_index()];
                let mut at = file.file_len() - file.data_len() + plane.info().begin;
                let mut left = plane.data().len();
                while left > 0 {
                    // Beside a server: not while it computes.
                    crate::lanes::turn();
                    let bytes = &mut buffer[..left.min(READ)];
                    file.read_at(at, bytes)
                        .map_err(|e| Error::io(file.path(), e))?;
                    pieces.extend(hash_pieces(bytes));
                    at += bytes.len() as u64;
                    left -= bytes.len();
                }
            }
            digests.push((weight.name(), of_pieces(weight, &pieces)));
        }
        digests.sort();
        let digests: Vec<Digest> = digests.into_iter().map(|(_, digest)| digest).collect();
        Ok(joined(b"moe-pack sources v1", &digests))
    }

    fn source_bytes(&self, checkpoint: &MistralCheckpoint) -> Result<u64> {
        self.tensors()
            .map(|t| {
                let weight = checkpoint.weight_by_name(t.name())?;
                Ok(planes(&weight).map(|p| p.data().len() as u64).sum::<u64>())
            })
            .sum()
    }

    fn write_record(&self, tensors: Digest, files: Vec<Stamp>) -> Result<()> {
        let Some(path) = self.record_path() else {
            return Err(self.foreign("its file has another name".to_string()));
        };
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let temp = path.with_file_name(format!(".{name}.tmp-{}", nonce()));
        let record = Record {
            version: VERSION,
            cache: identity(&self.header_digests()),
            tensors,
            files,
        };
        let written = write_new(&temp, &record)
            .and_then(|()| fs::rename(&temp, &path).map_err(|e| Error::io(&path, e)));
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written
    }

    /// Whether the packed tensors were made from the weight files `checkpoint` has open. Reads
    /// nothing while their times are those of the record; otherwise calls `reading`, reads the
    /// packed tensors there and compares them. An error with [`CacheError::Sources`]: the cache was made
    /// from other weights, or nobody can tell.
    pub fn check_sources(
        &self,
        checkpoint: &MistralCheckpoint,
        reading: Reading<'_>,
    ) -> Result<Sources> {
        let files = stamps(checkpoint)?;
        let Some(record) = self.record() else {
            if self.is_younger(&files) {
                return Ok(Sources::Younger);
            }
            return Err(self.foreign(
                "it has no usable record of the weights it was made from, and a weight file may be \
                 younger"
                    .to_string(),
            ));
        };
        if record.files == files {
            return Ok(Sources::Recorded);
        }
        let changed = files.iter().find(|f| !record.files.contains(f));
        let name = changed.map_or("a weight file", |f| f.file.as_str());
        reading(
            &format!("{name} was changed, replaced or copied since the weights were packed"),
            self.source_bytes(checkpoint)?,
        );
        let found = self.read_sources(checkpoint)?;
        if found != record.tensors {
            return Err(self.foreign(
                "it was made from other weights: the files of the model have changed".to_string(),
            ));
        }
        // Changed under the reading: an error.
        stamps(checkpoint)?;
        // Where nothing can be written the next start reads once more, and says so.
        let _ = self.write_record(found, files);
        Ok(Sources::Recorded)
    }

    /// Gives a cache of an earlier version its record, if it has none. Reads all tensors it was
    /// made from, after a call of `reading`.
    pub fn record_sources(
        &self,
        checkpoint: &MistralCheckpoint,
        reading: Reading<'_>,
    ) -> Result<()> {
        if self.check_sources(checkpoint, reading)? == Sources::Recorded {
            return Ok(());
        }
        let files = stamps(checkpoint)?;
        reading(
            "the packed weights of an earlier version have no record of what they were made from",
            self.source_bytes(checkpoint)?,
        );
        let tensors = self.read_sources(checkpoint)?;
        if stamps(checkpoint)? != files || !self.is_younger(&files) {
            return Err(self.foreign("a weight file changed meanwhile".to_string()));
        }
        self.write_record(tensors, files)
    }
}

/// Removes records without a cache. One that is being written comes before its cache, so only old
/// ones go.
pub(crate) fn remove_left_over(file: &Path, name: &str) {
    if stem_of(name)
        .is_some_and(|stem| !file.with_file_name(format!("{stem}.p00.moepack")).exists())
    {
        let _ = fs::remove_file(file);
    }
}
