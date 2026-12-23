//! Damaged weight files, noticed while they are read.
//!
//! A flipped bit in a weight file changes answers without a word. Here every piece of
//! [`PIECE`] bytes gets a SHA-256 while the model is loaded. The first time also the whole
//! files get theirs, and are compared with the checksum they were published with, if it can be
//! found next to them ([`published`]). The sums of the pieces are kept in a small file; every
//! later load compares each piece it reads with them, before anything is computed.
//!
//! Without a published checksum the first load can only remember what it saw: damage from
//! before stays unnoticed, later damage does not.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use moe_format::SafetensorsFile;
use moe_format::readahead::{Inspect, PIECE};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::digest::Digest;
use crate::error::{Error, Result};

/// Where the checksum of a file came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Origin {
    /// The file had the checksum it was published with.
    Published,
    /// Nobody told; the sums are those of the first load.
    FirstLoad,
}

/// What is remembered of one file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Known {
    file: String,
    size: u64,
    /// Nanoseconds since 1970. A file that was written since is another file.
    modified: u128,
    sha256: Digest,
    origin: Origin,
    pieces: Vec<Digest>,
}

#[derive(Serialize, Deserialize)]
struct Remembered {
    format: u32,
    files: Vec<Known>,
}

const FORMAT: u32 = 1;

/// The checksum a file was published with: from `SHA256SUMS` beside it, or from what the
/// Hugging Face client leaves behind (`.cache/huggingface/download/<name>.metadata` in a local
/// directory; the name of the blob a link of its cache points to).
pub fn published(path: &Path) -> Option<Digest> {
    let (dir, name) = (path.parent()?, path.file_name()?.to_str()?);
    let sums = std::fs::read_to_string(dir.join("SHA256SUMS")).unwrap_or_default();
    let listed = sums.lines().find_map(|line| {
        let (sum, file) = line.split_once(char::is_whitespace)?;
        let file = file.trim_start().trim_start_matches('*');
        (file.trim_start_matches("./") == name).then(|| Digest::from_hex(sum))?
    });
    // The second line is the tag of the server; for large files that is the SHA-256.
    let metadata = || {
        let at = dir.join(".cache/huggingface/download");
        let text = std::fs::read_to_string(at.join(format!("{name}.metadata"))).ok()?;
        Digest::from_hex(text.lines().nth(1)?.trim().trim_matches('"'))
    };
    let blob = || {
        let target = std::fs::read_link(path).ok()?;
        let blobs = target.parent()?.file_name()? == "blobs";
        blobs.then(|| Digest::from_hex(target.file_name()?.to_str()?))?
    };
    listed.or_else(metadata).or_else(blob)
}

struct Whole {
    hasher: Sha256,
    /// Pieces hashed so far, from the start of the file.
    next: usize,
}

struct FileCheck<'f> {
    file: &'f SafetensorsFile,
    name: String,
    modified: u128,
    expected: Option<Digest>,
    known: Option<Known>,
    seen: Mutex<Vec<Option<Digest>>>,
    whole: Mutex<Whole>,
}

impl FileCheck<'_> {
    fn bytes(&self, piece: usize) -> &[u8] {
        let all = self.file.file_bytes();
        &all[piece * PIECE..((piece + 1) * PIECE).min(all.len())]
    }

    /// Goes on with the checksum of the file over all pieces that are there. Whoever finds
    /// another thread at it leaves the rest to that one, or to the end.
    fn advance(&self) {
        let Ok(mut whole) = self.whole.try_lock() else {
            return;
        };
        while lock(&self.seen)
            .get(whole.next)
            .is_some_and(Option::is_some)
        {
            let next = whole.next;
            whole.hasher.update(self.bytes(next));
            whole.next += 1;
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a check found and what it took.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    /// Bytes compared with a published or remembered checksum.
    pub compared_bytes: u64,
    /// Files whose sums were taken now for the first time.
    pub new_files: usize,
    /// Files known to be as published, and all files.
    pub published: usize,
    /// See [`Checked::published`].
    pub files: usize,
    /// Seconds all threads together spent on checksums.
    pub hash_seconds: f64,
    /// Seconds after the load for what the load had not read.
    pub rest_seconds: f64,
    /// Why the sums could not be kept.
    pub not_kept: Option<String>,
}

/// The inspector of a load. [`WeightCheck::finish`] gives the verdict.
pub struct WeightCheck<'f> {
    files: Vec<FileCheck<'f>>,
    sums: PathBuf,
    fault: Mutex<Option<String>>,
    hash_ns: AtomicU64,
    compared: AtomicU64,
}

impl<'f> WeightCheck<'f> {
    /// A check of `files`, which lie in one directory. The sums are kept in `keep`.
    pub fn new(files: &'f [SafetensorsFile], keep: &Path) -> Result<Self> {
        let of = |f: &SafetensorsFile| f.path().parent().map(Path::to_path_buf);
        let dir = files.first().and_then(of).unwrap_or_default();
        let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
        let id = Digest::of(dir.as_os_str().as_encoded_bytes()).short();
        let sums = keep.join(format!("weights-{id}.json"));
        // A damaged or foreign file is as good as none.
        let known: Vec<Known> = std::fs::read(&sums)
            .ok()
            .and_then(|b| open(&b))
            .unwrap_or_default();
        let files = files
            .iter()
            .map(|file| {
                let path = file.path();
                let io = |e| Error::io(path, e);
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                let name = name.into_owned();
                let meta = std::fs::metadata(path).map_err(io)?;
                let modified = meta.modified().ok();
                let modified = modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
                let modified = modified.map_or(0, |d| d.as_nanos());
                let size = file.file_bytes().len();
                let n = size.div_ceil(PIECE);
                let expected = published(path);
                let known = known.iter().find(|k| {
                    k.file == name
                        && k.size == size as u64
                        && k.modified == modified
                        && k.pieces.len() == n
                        && expected.is_none_or(|e| e == k.sha256)
                });
                Ok(FileCheck {
                    file,
                    name,
                    modified,
                    expected,
                    known: known.cloned(),
                    seen: Mutex::new(vec![None; n]),
                    whole: Mutex::new(Whole {
                        hasher: Sha256::new(),
                        next: 0,
                    }),
                })
            })
            .collect::<Result<_>>()?;
        Ok(WeightCheck {
            files,
            sums,
            fault: Mutex::new(None),
            hash_ns: AtomicU64::new(0),
            compared: AtomicU64::new(0),
        })
    }

    /// The sentence about the first damage found so far.
    pub fn fault(&self) -> Option<String> {
        lock(&self.fault).clone()
    }

    fn timed<T>(&self, work: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = work();
        let ns = start.elapsed().as_nanos() as u64;
        self.hash_ns.fetch_add(ns, Ordering::Relaxed);
        out
    }

    fn damaged(&self, f: &FileCheck<'_>, what: &str) {
        lock(&self.fault).get_or_insert_with(|| {
            format!(
                "damaged weight file {}: {what}. Nothing was computed with it. Get this file again and check the disk; if you changed it on purpose, remove {}",
                f.file.path().display(),
                self.sums.display()
            )
        });
    }

    fn look(&self, f: &FileCheck<'_>, index: usize, bytes: &[u8]) -> bool {
        let sum = self.timed(|| Digest::of(bytes));
        if let Some(known) = &f.known {
            if known.pieces[index] != sum {
                let start = index * PIECE;
                self.damaged(f, &describe(f.file, start..start + bytes.len()));
                return false;
            }
            self.compared
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        lock(&f.seen)[index] = Some(sum);
        if f.known.is_none() {
            self.timed(|| f.advance());
        }
        true
    }

    /// After the load: takes the sums that are missing of new files, compares them with the
    /// published ones and keeps them. An error names the damaged file.
    pub fn finish(self) -> Result<Checked> {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for f in self.files.iter().filter(|f| f.known.is_none()) {
                let check = &self;
                scope.spawn(move || {
                    let n = lock(&f.seen).len();
                    for i in 0..n {
                        if lock(&f.seen)[i].is_none() {
                            check.look(f, i, f.bytes(i));
                        }
                    }
                    check.timed(|| f.advance());
                });
            }
        });
        let mut files = Vec::new();
        for f in &self.files {
            if let Some(known) = &f.known {
                files.push(known.clone());
                continue;
            }
            let whole = std::mem::take(&mut lock(&f.whole).hasher);
            let sha256 = Digest(whole.finalize().into());
            let size = f.file.file_bytes().len() as u64;
            if let Some(expected) = f.expected {
                if expected != sha256 {
                    self.damaged(f, "its SHA-256 is not the published one");
                    continue;
                }
                self.compared.fetch_add(size, Ordering::Relaxed);
            }
            files.push(Known {
                file: f.name.clone(),
                size,
                modified: f.modified,
                sha256,
                origin: f.expected.map_or(Origin::FirstLoad, |_| Origin::Published),
                pieces: lock(&f.seen).iter().flatten().copied().collect(),
            });
        }
        if let Some(fault) = self.fault() {
            return Err(Error::Damaged(fault));
        }
        let new_files = self.files.iter().filter(|f| f.known.is_none()).count();
        let published = files.iter().filter(|k| k.origin == Origin::Published);
        let published = published.count();
        let not_kept = (new_files > 0)
            .then(|| keep(&self.sums, files).err())
            .flatten()
            .map(|e| format!("{}: {e}", self.sums.display()));
        Ok(Checked {
            compared_bytes: self.compared.load(Ordering::Relaxed),
            new_files,
            published,
            files: self.files.len(),
            hash_seconds: self.hash_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            rest_seconds: start.elapsed().as_secs_f64(),
            not_kept,
        })
    }
}

impl Inspect for WeightCheck<'_> {
    fn piece(&self, file: usize, index: usize, bytes: &[u8]) -> bool {
        self.look(&self.files[file], index, bytes)
    }
}

/// The range and the first tensors in it, in words.
fn describe(file: &SafetensorsFile, range: std::ops::Range<usize>) -> String {
    let base = file.file_bytes().as_ptr() as usize;
    let inside = |t: &&moe_format::TensorInfo| {
        let data = file.data(t);
        let start = (data.as_ptr() as usize).wrapping_sub(base);
        start < range.end && start.wrapping_add(data.len()) > range.start
    };
    let names: Vec<&str> = file
        .tensors()
        .iter()
        .filter(inside)
        .map(|t| t.name.as_str())
        .collect();
    let more = match names.len() {
        0 => "the header".to_string(),
        1 | 2 => names.join(", "),
        n => format!("{}, {} and {} more", names[0], names[1], n - 2),
    };
    format!(
        "bytes {} to {} are not what they were ({more})",
        range.start, range.end
    )
}

/// First line: the SHA-256 of the rest.
fn open(bytes: &[u8]) -> Option<Vec<Known>> {
    let (sum, rest) = bytes.split_at_checked(65)?;
    let sum = Digest::from_hex(std::str::from_utf8(&sum[..64]).ok()?)?;
    (sum == Digest::of(rest)).then_some(())?;
    let kept: Remembered = serde_json::from_slice(rest).ok()?;
    (kept.format == FORMAT).then_some(kept.files)
}

fn keep(path: &Path, files: Vec<Known>) -> std::io::Result<()> {
    let format = FORMAT;
    let body = serde_json::to_vec(&Remembered { format, files })?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Under another name first: nobody finds half a file.
    let part = path.with_extension(format!("{}.part", std::process::id()));
    let mut all = format!("{}\n", Digest::of(&body)).into_bytes();
    all.extend(body);
    std::fs::write(&part, all)?;
    std::fs::rename(&part, path)
}
