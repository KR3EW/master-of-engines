//! Conversations on disk. A shelf keeps what a device read or wrote so that it need not be
//! computed again: the rows of whole pages of tokens, and the states a conversation can be
//! continued from. It is off unless a directory is given.
//!
//! * **A page is written once.** Its name follows from all tokens up to its end, so a longer
//!   conversation adds only its new pages, and conversations with a common beginning share it.
//! * **A state is written last** and lists the pages it needs. It counts only if all of them
//!   are there, which is known before anything is read.
//! * **Every record is sealed** with AES-256-GCM. A record that was damaged, cut short or put
//!   under another name does not open; the prompt is then read instead. Names are keyed too:
//!   the directory shows sizes and times, nothing of the text.
//! * **The key** lives in memory only ([`Keep::Run`]: the files are useless after the process
//!   ends, and the next start removes them) or in a file only its owner can read
//!   ([`Keep::Restarts`]).
//! * **Records of another origin** (another model, version or driver) are not used. They stay, for
//!   whoever goes back to it, until their space is needed: then they go before all others.
//! * **Limits**: bytes on disk (after those of another origin the state used longest ago goes
//!   first, with the pages nobody else needs) and bytes written per day. At the daily limit
//!   nothing more is written.
//!
//! This module knows files. When to write and what to read is up to the worker.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use aes_gcm::aead::{AeadInOut, KeyInit};
use aes_gcm::{Aes256Gcm, Key, Nonce, Tag};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"moeshlf1";
const NONCE: usize = 12;
const TAG: usize = 16;
/// Bytes behind the words of a state that say its origin ([`Shelf::mark`]).
const MARK: usize = 32;
/// Plain bytes in front of the sealed part: magic, nonce.
const HEAD: usize = MAGIC.len() + NONCE;
const KEY_FILE: &str = "shelf.key";
const DAY_FILE: &str = "written-today";

/// How long the files are of use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Keep {
    /// Until the process ends. The key is never written.
    #[default]
    Run,
    /// Over restarts. The key is in the directory, readable by its owner only.
    Restarts,
}

/// Settings of a [`Shelf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShelfConfig {
    /// The directory. It is created if it is not there, and belongs to one process at a time.
    pub dir: PathBuf,
    /// How long the files are of use.
    pub keep: Keep,
    /// Most bytes on disk.
    pub max_bytes: u64,
    /// Most bytes written in one day (UTC).
    pub max_bytes_per_day: u64,
    /// Tokens of a page.
    pub page: usize,
    /// What the rows depend on besides the tokens: model, number formats, kernels. Files made
    /// under another one are not used, and are the first to go when space is needed.
    pub origin: String,
}

/// Name of a record.
pub type Name = [u8; 32];

/// Why something is not on the shelf.
#[derive(Debug)]
pub enum ShelfError {
    /// The file system said no (full, gone, not permitted).
    Io(io::Error),
    /// The record is not what was written. It has been removed.
    Damaged,
    /// The daily limit, or a record larger than the shelf.
    Limit,
    /// The directory cannot be used.
    Setup(String),
}

impl std::fmt::Display for ShelfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShelfError::Io(e) => write!(f, "shelf: {e}"),
            ShelfError::Damaged => write!(f, "shelf: a record was damaged"),
            ShelfError::Limit => write!(f, "shelf: limit reached"),
            ShelfError::Setup(why) => write!(f, "shelf: {why}"),
        }
    }
}

impl std::error::Error for ShelfError {}

impl From<io::Error> for ShelfError {
    fn from(e: io::Error) -> Self {
        ShelfError::Io(e)
    }
}

type Result<T> = std::result::Result<T, ShelfError>;

/// A state a conversation can be continued from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point {
    /// Its name.
    pub name: Name,
    /// Tokens before it.
    pub len: usize,
    /// The whole pages before it, in order.
    pub pages: Vec<Name>,
}

struct Entry {
    point: Point,
    bytes: u64,
    last_used: u64,
    /// Made under another origin, or before states said theirs.
    foreign: bool,
}

/// The index of a directory of records. All calls block on the disk; see [`crate::shelf`].
pub struct Shelf {
    config: ShelfConfig,
    cipher: Aes256Gcm,
    /// Key of the names.
    names: [u8; 32],
    points: HashMap<Name, Entry>,
    /// Bytes of each page.
    pages: HashMap<Name, u64>,
    bytes: u64,
    clock: u64,
    day: (u64, u64),
    /// Being written or read: these and their pages stay.
    held: Vec<Point>,
    _lock: fs::File,
}

fn today() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() / 86_400)
}

fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|e| ShelfError::Setup(format!("no random bytes: {e}")))?;
    Ok(bytes)
}

fn hex(name: &Name) -> String {
    name.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<Name> {
    if text.len() != 64 || !text.is_ascii() {
        return None;
    }
    let mut name = [0; 32];
    for (i, b) in name.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(name)
}

/// A new file only its owner can read.
fn private_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path)
}

#[cfg(unix)]
fn only_owner(path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::PermissionsExt as _;
    Ok(fs::metadata(path)?.permissions().mode() & 0o077 == 0)
}

#[cfg(not(unix))]
fn only_owner(_: &Path) -> io::Result<bool> {
    Ok(true)
}

fn make_dir(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(dir)
}

impl Shelf {
    /// Opens the directory. Records of another key and what an interrupted write left are
    /// removed. Those of another origin stay until their space is needed. Other files are not
    /// touched.
    pub fn open(config: ShelfConfig) -> Result<Shelf> {
        if config.page == 0 {
            return Err(ShelfError::Setup("pages without tokens".into()));
        }
        make_dir(&config.dir)?;
        if !only_owner(&config.dir)? {
            return Err(ShelfError::Setup(format!(
                "{} is open to other users; make it private (chmod 700)",
                config.dir.display()
            )));
        }
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(config.dir.join("shelf.lock"))?;
        if lock.try_lock().is_err() {
            return Err(ShelfError::Setup(format!(
                "{} is used by another process",
                config.dir.display()
            )));
        }
        let key_path = config.dir.join(KEY_FILE);
        let secret: [u8; 32] = match config.keep {
            Keep::Run => {
                // An old key would keep old files readable.
                match fs::remove_file(&key_path) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
                    _ => random()?,
                }
            }
            Keep::Restarts => match fs::read(&key_path) {
                Ok(bytes) => {
                    if !only_owner(&key_path)? {
                        return Err(ShelfError::Setup(format!(
                            "{} is open to other users",
                            key_path.display()
                        )));
                    }
                    bytes
                        .try_into()
                        .map_err(|_| ShelfError::Setup("the key file is damaged".into()))?
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    let key = random()?;
                    let mut f = private_file(&key_path)?;
                    f.write_all(&key)?;
                    f.sync_all()?;
                    key
                }
                Err(e) => return Err(e.into()),
            },
        };
        // One secret, two keys.
        let derive = |what: &[u8]| -> [u8; 32] {
            let mut h = Sha256::new();
            h.update(secret);
            h.update(what);
            h.finalize().into()
        };
        let mut shelf = Shelf {
            cipher: Aes256Gcm::new(&Key::<Aes256Gcm>::from(derive(b"records"))),
            names: derive(b"names"),
            points: HashMap::new(),
            pages: HashMap::new(),
            bytes: 0,
            clock: 0,
            day: (today(), 0),
            held: Vec::new(),
            _lock: lock,
            config,
        };
        shelf.read_day();
        shelf.look_around()?;
        Ok(shelf)
    }

    /// Whether the directory can be used, without touching what is in it: it exists or can be
    /// made, belongs to its owner alone, and files can be written there.
    pub fn check_dir(config: &ShelfConfig) -> Result<()> {
        make_dir(&config.dir)?;
        if !only_owner(&config.dir)? {
            return Err(ShelfError::Setup(format!(
                "{} is open to other users; make it private (chmod 700)",
                config.dir.display()
            )));
        }
        let probe = config.dir.join(format!("probe-{}", std::process::id()));
        private_file(&probe)?;
        fs::remove_file(&probe)?;
        Ok(())
    }

    fn path(&self, kind: char, name: &Name) -> PathBuf {
        self.config.dir.join(format!("{kind}-{}", hex(name)))
    }

    /// Finds the records of an earlier run.
    fn look_around(&mut self) -> Result<()> {
        let mut points = Vec::new();
        for file in fs::read_dir(&self.config.dir)? {
            let file = file?;
            let text = file.file_name().to_string_lossy().into_owned();
            let ours = |t: &str| {
                (t.starts_with("p-") || t.starts_with("s-"))
                    && unhex(t.get(2..).unwrap_or("")).is_some()
            };
            if text.strip_suffix(".tmp").is_some_and(ours) {
                fs::remove_file(file.path())?;
                continue;
            }
            if !ours(&text) {
                continue;
            }
            if self.config.keep == Keep::Run {
                fs::remove_file(file.path())?;
                continue;
            }
            let name = unhex(&text[2..]).expect("checked above");
            let meta = file.metadata()?;
            if text.starts_with("p-") {
                self.pages.insert(name, meta.len());
                self.bytes += meta.len();
            } else {
                points.push((meta.modified().unwrap_or(UNIX_EPOCH), name, meta.len()));
            }
        }
        points.sort_unstable();
        for (_, name, bytes) in points {
            self.bytes += bytes;
            // Of another key, or damaged: `get` removes it.
            let Ok(body) = self.get('s', &name, bytes) else {
                continue;
            };
            let Some((point, _)) = split_state(name, &body) else {
                self.remove('s', &name, bytes);
                continue;
            };
            let foreign = !body.ends_with(&self.mark());
            self.clock += 1;
            self.points.insert(
                name,
                Entry {
                    point,
                    bytes,
                    last_used: self.clock,
                    foreign,
                },
            );
        }
        self.drop_loose_pages();
        self.shrink_to(self.config.max_bytes);
        Ok(())
    }

    fn read_day(&mut self) {
        let text = fs::read_to_string(self.config.dir.join(DAY_FILE)).unwrap_or_default();
        let mut parts = text.split_whitespace().map(str::parse::<u64>);
        if let (Some(Ok(day)), Some(Ok(bytes))) = (parts.next(), parts.next())
            && day == self.day.0
        {
            self.day.1 = bytes;
        }
    }

    /// Bytes on disk.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Bytes written today.
    pub fn written_today(&self) -> u64 {
        if self.day.0 == today() { self.day.1 } else { 0 }
    }

    /// States on the shelf.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether nothing is there.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// What a state ends with: which origin it was made under, to be told with the key only. The
    /// names depend on the origin too, but on the tokens as well, and those are not in the files.
    /// Earlier versions wrote no mark; to them this one is a part of the words, so they keep the
    /// file.
    fn mark(&self) -> [u8; MARK] {
        let mut h = Sha256::new();
        h.update(self.names);
        h.update(b"origin");
        h.update((self.config.page as u64).to_le_bytes());
        h.update(self.config.origin.as_bytes());
        h.finalize().into()
    }

    fn chain(&self, before: Option<&Name>, tokens: &[u32]) -> Name {
        let mut h = Sha256::new();
        h.update(self.names);
        match before {
            Some(name) => h.update(name),
            None => {
                h.update([0; 32]);
                h.update((self.config.page as u64).to_le_bytes());
                h.update(self.config.origin.as_bytes());
            }
        }
        h.update((tokens.len() as u64).to_le_bytes());
        for t in tokens {
            h.update(t.to_le_bytes());
        }
        h.finalize().into()
    }

    /// The names of the whole pages of `tokens`.
    pub fn page_names(&self, tokens: &[u32]) -> Vec<Name> {
        let mut out: Vec<Name> = Vec::with_capacity(tokens.len() / self.config.page);
        for page in tokens.chunks_exact(self.config.page) {
            out.push(self.chain(out.last(), page));
        }
        out
    }

    /// The state after all of `tokens`.
    pub fn point(&self, tokens: &[u32]) -> Point {
        let pages = self.page_names(tokens);
        let mut name = self.chain(pages.last(), &tokens[pages.len() * self.config.page..]);
        // A state after a whole page is not that page.
        name[0] ^= 0x80;
        Point {
            name,
            len: tokens.len(),
            pages,
        }
    }

    /// Keeps a state and its pages while it is written or read, whatever else is put away.
    pub fn hold(&mut self, point: &Point) {
        self.held.push(point.clone());
    }

    /// Ends one [`Shelf::hold`].
    pub fn release(&mut self, name: &Name) {
        if let Some(i) = self.held.iter().position(|p| p.name == *name) {
            self.held.swap_remove(i);
        }
    }

    /// Pages that must stay: of held states and of those that are there.
    fn needed(&self) -> HashSet<Name> {
        let there = self.points.values().map(|e| &e.point);
        there
            .chain(&self.held)
            .flat_map(|p| p.pages.iter().copied())
            .collect()
    }

    /// Whether the page is there.
    pub fn has_page(&self, name: &Name) -> bool {
        self.pages.contains_key(name)
    }

    /// Whether the state is there with all its pages.
    pub fn has_point(&self, name: &Name) -> bool {
        self.points
            .get(name)
            .filter(|e| !e.foreign)
            .is_some_and(|e| e.point.pages.iter().all(|p| self.pages.contains_key(p)))
    }

    /// The longest state inside `prompt[..limit]` that is complete.
    pub fn best(&self, prompt: &[u32], limit: usize) -> Option<Point> {
        let limit = limit.min(prompt.len());
        let pages = self.page_names(&prompt[..limit]);
        let mut found: Vec<&Entry> = self
            .points
            .values()
            .filter(|e| {
                // Cheap first: the last page must be the one the prompt has there.
                let n = e.point.pages.len();
                e.point.len <= limit && (n == 0 || pages.get(n - 1) == e.point.pages.last())
            })
            .collect();
        found.sort_unstable_by_key(|e| std::cmp::Reverse(e.point.len));
        found
            .into_iter()
            .find(|e| {
                self.point(&prompt[..e.point.len]).name == e.point.name
                    && self.has_point(&e.point.name)
            })
            .map(|e| e.point.clone())
    }

    /// Puts the rows of a page away. `false`: it was there.
    pub fn put_page(&mut self, name: &Name, words: &[u32]) -> Result<bool> {
        if self.pages.contains_key(name) {
            return Ok(false);
        }
        let mut body = Vec::with_capacity(words.len() * 4 + TAG);
        body.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        let bytes = self.put('p', name, body)?;
        self.pages.insert(*name, bytes);
        Ok(true)
    }

    /// Puts a state away: `words` is whatever the backend needs besides the whole pages.
    /// `false`: it was there.
    pub fn put_point(&mut self, point: &Point, words: &[u32]) -> Result<bool> {
        self.clock += 1;
        match self.points.get_mut(&point.name) {
            Some(e) if !e.foreign => {
                e.last_used = self.clock;
                return Ok(false);
            }
            // The same name without the mark.
            Some(e) => {
                let bytes = e.bytes;
                self.remove('s', &point.name, bytes);
            }
            None => {}
        }
        if !point.pages.iter().all(|p| self.pages.contains_key(p)) {
            return Err(ShelfError::Setup("a page of the state is missing".into()));
        }
        let mut body =
            Vec::with_capacity(16 + point.pages.len() * 32 + words.len() * 4 + MARK + TAG);
        body.extend((point.len as u64).to_le_bytes());
        body.extend((point.pages.len() as u64).to_le_bytes());
        for p in &point.pages {
            body.extend(p);
        }
        body.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        body.extend(self.mark());
        self.hold(point);
        let written = self.put('s', &point.name, body);
        self.release(&point.name);
        let bytes = written?;
        self.points.insert(
            point.name,
            Entry {
                point: point.clone(),
                bytes,
                last_used: self.clock,
                foreign: false,
            },
        );
        Ok(true)
    }

    /// The rows of a page.
    pub fn page(&mut self, name: &Name) -> Result<Vec<u32>> {
        let bytes = *self.pages.get(name).ok_or(ShelfError::Damaged)?;
        words(&self.get('p', name, bytes)?).ok_or(ShelfError::Damaged)
    }

    /// The words of a state; it counts as used.
    pub fn state(&mut self, name: &Name) -> Result<Vec<u32>> {
        self.clock += 1;
        let e = self.points.get_mut(name).ok_or(ShelfError::Damaged)?;
        e.last_used = self.clock;
        let bytes = e.bytes;
        let body = self.get('s', name, bytes)?;
        let (_, rest) = split_state(*name, &body).ok_or(ShelfError::Damaged)?;
        let rest = rest.strip_suffix(&self.mark());
        rest.and_then(words).ok_or(ShelfError::Damaged)
    }

    fn put(&mut self, kind: char, name: &Name, mut body: Vec<u8>) -> Result<u64> {
        let bytes = (HEAD + body.len() + TAG) as u64;
        let day = today();
        if self.day.0 != day {
            self.day = (day, 0);
        }
        if self.day.1 + bytes > self.config.max_bytes_per_day || bytes > self.config.max_bytes {
            return Err(ShelfError::Limit);
        }
        self.shrink_to(self.config.max_bytes - bytes);
        if self.bytes + bytes > self.config.max_bytes {
            return Err(ShelfError::Limit);
        }
        let nonce: [u8; NONCE] = random()?;
        let tag = self
            .cipher
            .encrypt_inout_detached(
                &Nonce::from(nonce),
                &seal_data(kind, name),
                body.as_mut_slice().into(),
            )
            .map_err(|_| ShelfError::Limit)?;
        let path = self.path(kind, name);
        let temporary = path.with_extension("tmp");
        let written = (|| {
            let mut f = match private_file(&temporary) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    fs::remove_file(&temporary)?;
                    private_file(&temporary)?
                }
                other => other?,
            };
            f.write_all(MAGIC)?;
            f.write_all(&nonce)?;
            f.write_all(&body)?;
            f.write_all(&tag)?;
            drop(f);
            // A record has its name only once it is whole. Power loss may still leave a
            // damaged one; it does not open.
            fs::rename(&temporary, &path)
        })();
        // What was tried counts: it wore the disk.
        self.day.1 += bytes;
        let _ = fs::write(
            self.config.dir.join(DAY_FILE),
            format!("{} {}\n", self.day.0, self.day.1),
        );
        if let Err(e) = written {
            let _ = fs::remove_file(&temporary);
            return Err(e.into());
        }
        self.bytes += bytes;
        Ok(bytes)
    }

    /// Reads and opens a record; one that does not open is removed.
    fn get(&mut self, kind: char, name: &Name, bytes: u64) -> Result<Vec<u8>> {
        let read = (|| {
            let mut f = fs::File::open(self.path(kind, name))?;
            let mut all = Vec::with_capacity(bytes as usize);
            f.read_to_end(&mut all)?;
            Ok::<_, io::Error>(all)
        })();
        let opened = read.map_err(ShelfError::Io).and_then(|mut all| {
            if all.len() < HEAD + TAG || &all[..MAGIC.len()] != MAGIC {
                return Err(ShelfError::Damaged);
            }
            let nonce: [u8; NONCE] = all[MAGIC.len()..HEAD].try_into().expect("length");
            let end = all.len() - TAG;
            let tag: [u8; TAG] = all[end..].try_into().expect("length");
            all.truncate(end);
            let mut body = all.split_off(HEAD);
            self.cipher
                .decrypt_inout_detached(
                    &Nonce::from(nonce),
                    &seal_data(kind, name),
                    body.as_mut_slice().into(),
                    &Tag::from(tag),
                )
                .map_err(|_| ShelfError::Damaged)?;
            Ok(body)
        });
        if opened.is_err() {
            self.remove(kind, name, bytes);
        }
        opened
    }

    fn remove(&mut self, kind: char, name: &Name, bytes: u64) {
        let _ = fs::remove_file(self.path(kind, name));
        self.bytes = self.bytes.saturating_sub(bytes);
        if kind == 'p' {
            self.pages.remove(name);
        } else {
            self.points.remove(name);
        }
    }

    /// Removes pages no state needs.
    pub fn drop_loose_pages(&mut self) {
        let needed = self.needed();
        let loose: Vec<(Name, u64)> = self
            .pages
            .iter()
            .filter(|(n, _)| !needed.contains(*n))
            .map(|(n, b)| (*n, *b))
            .collect();
        for (name, bytes) in loose {
            self.remove('p', &name, bytes);
        }
    }

    /// Removes pages without a state, then the states of another origin, then the others, each
    /// from the one used longest ago, until at most `bytes` are left. What is held stays.
    fn shrink_to(&mut self, bytes: u64) {
        if self.bytes > bytes {
            self.drop_loose_pages();
        }
        while self.bytes > bytes {
            let oldest = self
                .points
                .iter()
                .filter(|(n, _)| self.held.iter().all(|h| h.name != **n))
                .min_by_key(|(_, e)| (!e.foreign, e.last_used))
                .map(|(n, e)| (*n, e.bytes));
            let Some((name, size)) = oldest else {
                return;
            };
            self.remove('s', &name, size);
            self.drop_loose_pages();
        }
    }
}

/// What a record is bound to besides its content.
fn seal_data(kind: char, name: &Name) -> [u8; 33] {
    let mut data = [0; 33];
    data[0] = kind as u8;
    data[1..].copy_from_slice(name);
    data
}

fn split_state(name: Name, body: &[u8]) -> Option<(Point, &[u8])> {
    let number = |at: usize| Some(u64::from_le_bytes(body.get(at..at + 8)?.try_into().ok()?));
    let (len, n) = (number(0)? as usize, number(8)? as usize);
    let end = n.checked_mul(32)?.checked_add(16)?;
    let pages = body.get(16..end)?.as_chunks::<32>().0.to_vec();
    Some((Point { name, len, pages }, &body[end..]))
}

fn words(body: &[u8]) -> Option<Vec<u32>> {
    let (words, rest) = body.as_chunks::<4>();
    rest.is_empty()
        .then(|| words.iter().map(|w| u32::from_le_bytes(*w)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// States of 0.2.2 have no mark. They are of another origin at best: kept, not used, and
    /// replaced where a new one has the same name.
    #[test]
    fn a_state_without_a_mark_is_foreign() {
        let dir = std::env::temp_dir().join(format!("moe-shelf-mark-{}", std::process::id()));
        let open = || {
            Shelf::open(ShelfConfig {
                dir: dir.clone(),
                keep: Keep::Restarts,
                max_bytes: 1 << 20,
                max_bytes_per_day: 1 << 20,
                page: 2,
                origin: "here".into(),
            })
            .unwrap()
        };
        let tokens = [1, 2, 3];
        let mut s = open();
        let point = s.point(&tokens);
        s.put_page(&point.pages[0], &[7, 8]).unwrap();
        let mut body = Vec::new();
        body.extend(3u64.to_le_bytes());
        body.extend(1u64.to_le_bytes());
        body.extend(point.pages[0]);
        body.extend([9u8; 40]);
        s.put('s', &point.name, body).unwrap();
        drop(s);
        let mut s = open();
        assert!(!s.is_empty() && s.best(&tokens, 3).is_none() && !s.has_point(&point.name));
        assert!(s.put_point(&point, &[5, 6]).unwrap());
        assert_eq!(s.best(&tokens, 3), Some(point.clone()));
        assert_eq!(s.state(&point.name).unwrap(), [5, 6]);
        let files = fs::read_dir(&dir).unwrap().flatten();
        let records = files.filter(|f| {
            let name = f.file_name().to_string_lossy().into_owned();
            name.starts_with("p-") || name.starts_with("s-")
        });
        let on_disk: u64 = records.map(|f| f.metadata().unwrap().len()).sum();
        assert_eq!(s.bytes(), on_disk);
        drop(s);
        fs::remove_dir_all(&dir).unwrap();
    }
}
