//! Conversations on disk. A shelf keeps what a device read or wrote so that it need not be
//! computed again: the rows of whole pages of tokens, and the states a conversation can be
//! continued from. It is off unless a directory is given.
//!
//! * **A page is written once.** Its name follows from all tokens up to its end, so a longer
//!   conversation adds only its new pages, and conversations with a common beginning share it.
//! * **A state is written after its pages, and its head last.** The head is a small file that lists
//!   the pages and says which state file belongs to it. A state counts only if its head, the file
//!   the head means and all pages are there, which is known without reading the state.
//! * **States that a longer one of the same conversation replaces go**
//!   ([`Shelf::drop_superseded`]).
//! * **Every record is sealed** with AES-256-GCM. A record that was damaged, cut short or put
//!   under another name does not open; the prompt is then read instead. Names are keyed too:
//!   the directory shows sizes and times, nothing of the text.
//! * **The key** lives in memory only ([`Keep::Run`]: the files are useless after the process
//!   ends, and the next start removes them) or in a file only its owner can read
//!   ([`Keep::Restarts`]).
//! * **What cannot be read when the shelf is opened** stays for the next time, unless it is gone or
//!   was damaged. It is not used meanwhile, and its space counts.
//! * **Records of another origin** (another model, version or driver) are not used. They stay, for
//!   whoever goes back to it, until their space is needed: then they go before all others.
//! * **Limits**: bytes on disk (after those of another origin and those that could not be read the
//!   state used longest ago goes first, with the pages nobody else needs), bytes written per day,
//!   and bytes of the file system that stay free. At the last two nothing more is written.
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

use crate::stage::Instant;

const MAGIC: &[u8; 8] = b"moeshlf1";
/// A state whose pages are listed in its head. Before 0.2.4 they were in front of the state, and
/// the file began with [`MAGIC`].
const MAGIC_STATE: &[u8; 8] = b"moeshlf2";
const NONCE: usize = 12;
const TAG: usize = 16;
/// Bytes behind the words of a state that say its origin ([`Shelf::mark`]).
const MARK: usize = 32;
/// Plain bytes in front of the sealed part: magic, nonce.
const HEAD: usize = MAGIC.len() + NONCE;
const KEY_FILE: &str = "shelf.key";
const DAY_FILE: &str = "written-today";
/// How long a directory that is in use is waited for.
const LOCK_PATIENCE: std::time::Duration = std::time::Duration::from_secs(2);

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
    /// Bytes of the file system that stay free, whoever fills it: a record that would take from
    /// them is not written. 0: not looked at.
    pub keep_free: u64,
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
    /// Less than [`ShelfConfig::keep_free`] would stay free.
    Full,
    /// The directory cannot be used.
    Setup(String),
}

impl std::fmt::Display for ShelfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShelfError::Io(e) => write!(f, "shelf: {e}"),
            ShelfError::Damaged => write!(f, "shelf: a record was damaged"),
            ShelfError::Limit => write!(f, "shelf: limit reached"),
            ShelfError::Full => write!(f, "shelf: too little space would stay free on the disk"),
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
    /// Of the state and its head.
    bytes: u64,
    /// The end of the state file: another file under this name does not have it.
    seal: [u8; TAG],
    /// The state file has the pages and the mark in it ([`MAGIC_STATE`]).
    old: bool,
    last_used: u64,
    /// Made under another origin, or before states said theirs.
    foreign: bool,
}

/// What a head says about a state.
struct Head {
    point: Point,
    seal: [u8; TAG],
    /// Of the state file.
    bytes: u64,
    old: bool,
    mark: [u8; MARK],
}

impl Head {
    fn body(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(64 + self.point.pages.len() * 32 + MARK + TAG);
        body.extend((self.point.len as u64).to_le_bytes());
        body.extend((self.point.pages.len() as u64).to_le_bytes());
        for p in &self.point.pages {
            body.extend(p);
        }
        body.extend(self.seal);
        body.extend(self.bytes.to_le_bytes());
        body.extend(u64::from(self.old).to_le_bytes());
        body.extend(self.mark);
        body
    }

    fn parse(name: Name, body: &[u8]) -> Option<Head> {
        let (point, rest) = split_state(name, body)?;
        let (seal, rest) = rest.split_first_chunk::<TAG>()?;
        let (bytes, rest) = rest.split_first_chunk::<8>()?;
        let (old, rest) = rest.split_first_chunk::<8>()?;
        Some(Head {
            point,
            seal: *seal,
            bytes: u64::from_le_bytes(*bytes),
            old: u64::from_le_bytes(*old) != 0,
            mark: rest.try_into().ok()?,
        })
    }
}

/// Bytes and seconds since the shelf was opened.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Traffic {
    /// Bytes written, whatever became of them.
    pub written: u64,
    /// Seconds spent on that.
    pub write_s: f64,
    /// Bytes read.
    pub read: u64,
    /// Seconds spent reading files.
    pub read_s: f64,
    /// Seconds spent checking and decrypting what was read.
    pub open_s: f64,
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
    /// How many states, there or held, need a page, whether or not it is there.
    needed: HashMap<Name, u32>,
    /// Pages that are there and that nobody needs.
    loose: HashSet<Name>,
    /// States that are there and could not be read when the shelf was opened: when they were
    /// written, and the bytes of their files. They are not used and stay for the next time, until
    /// their space is needed.
    unread: HashMap<Name, (SystemTime, u64)>,
    /// Why the first of them could not.
    unread_because: String,
    /// Pages these may need, which only their heads say. Empty without them.
    unsure: HashSet<Name>,
    /// Bytes of files that could not be removed. Nobody uses them, but they are there.
    stuck: HashMap<(char, Name), u64>,
    traffic: Traffic,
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

/// The same in place of one that an interrupted write left.
fn fresh_file(path: &Path) -> io::Result<fs::File> {
    match private_file(path) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            fs::remove_file(path)?;
            private_file(path)
        }
        other => other,
    }
}

/// Makes a small file. Whatever happens on the way, it is not there or it is whole.
fn whole_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    let written = (|| {
        let mut f = fresh_file(&temporary)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&temporary, path)?;
        // The new name has to outlast a power cut as well. Not every file system can say so.
        if let Some(dir) = path.parent() {
            let _ = fs::File::open(dir).and_then(|d| d.sync_all());
        }
        Ok(())
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    written
}

/// Whether what could not be read is lost: the file is gone, or the disk has a bad place there.
/// Everything else, too many open files, say, may be over the next time.
fn is_lost(e: &io::Error) -> bool {
    /// `EIO` on every Unix.
    const BAD_PLACE: i32 = 5;
    e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(BAD_PLACE)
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

/// Free bytes for this user on the file system of a directory that exists. `None`: not known.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        // SAFETY: a zeroed `statvfs` is valid, and the call only writes to it.
        let mut fs: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: a terminated path and a valid place for the answer.
        let ok = unsafe { libc::statvfs(path.as_ptr(), &raw mut fs) } == 0;
        #[allow(clippy::unnecessary_cast)]
        ok.then(|| fs.f_bavail as u64 * fs.f_frsize as u64)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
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
    /// Opens the directory. Records of another key, damaged ones and what an interrupted write left
    /// are removed. Those of another origin and those that cannot be read now
    /// ([`Shelf::unread`]) stay until their space is needed. Other files are not touched.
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
        // The server before this one may be about to end, and a program that is just being started
        // holds what its parent had open for a moment.
        let begun = std::time::Instant::now();
        let mut locked = lock.try_lock().is_ok();
        while !locked && begun.elapsed() < LOCK_PATIENCE {
            std::thread::sleep(std::time::Duration::from_millis(10));
            locked = lock.try_lock().is_ok();
        }
        if !locked {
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
                // An empty one is what a kill left before the key was in it: it opened nothing.
                Ok(bytes) if !bytes.is_empty() => {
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
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
                _ => {
                    let key = random()?;
                    whole_file(&key_path, &key)?;
                    key
                }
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
            needed: HashMap::new(),
            loose: HashSet::new(),
            unread: HashMap::new(),
            unread_because: String::new(),
            unsure: HashSet::new(),
            stuck: HashMap::new(),
            traffic: Traffic::default(),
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
        fresh_file(&probe)?;
        fs::remove_file(&probe)?;
        Ok(())
    }

    fn path(&self, kind: char, name: &Name) -> PathBuf {
        self.config.dir.join(format!("{kind}-{}", hex(name)))
    }

    /// Finds the records of an earlier run. Reads the heads, and a whole state only where an
    /// earlier version wrote no head; it gets one.
    fn look_around(&mut self) -> Result<()> {
        let mut heads = Vec::new();
        let mut states = HashMap::new();
        for file in fs::read_dir(&self.config.dir)? {
            let file = file?;
            let text = file.file_name().to_string_lossy().into_owned();
            let ours = |t: &str| {
                ["p-", "s-", "h-"].iter().any(|kind| t.starts_with(kind))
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
            let time = meta.modified().unwrap_or(UNIX_EPOCH);
            match text.as_bytes()[0] {
                b'p' => {
                    self.pages.insert(name, meta.len());
                    self.loose.insert(name);
                    self.bytes += meta.len();
                }
                b's' => {
                    states.insert(name, (time, meta.len()));
                }
                _ => heads.push((name, meta.len())),
            }
        }
        let mut found = Vec::new();
        for (name, bytes) in heads {
            let Some(&(time, size)) = states.get(&name) else {
                // The state is gone.
                self.erase('h', &name);
                continue;
            };
            let read = self.read('h', &name, bytes);
            match read.map(|(body, _)| Head::parse(name, &body)) {
                Ok(Some(head)) if head.bytes == size => {
                    states.remove(&name);
                    found.push((time, head, bytes));
                }
                // The state is not the one that is meant.
                Ok(Some(_)) => self.erase('h', &name),
                // Sealed with this key, so somebody can read it.
                Ok(None) => {
                    states.remove(&name);
                    self.set_aside(name, time, bytes + size, &"written in another form");
                }
                // Also for a bad place ([`is_lost`]): a disk that drops out says that of every file.
                Err(ShelfError::Io(e)) if e.kind() != io::ErrorKind::NotFound => {
                    states.remove(&name);
                    self.set_aside(name, time, bytes + size, &e);
                }
                // Of another key, or damaged.
                Err(_) => self.erase('h', &name),
            }
        }
        let mut headless = Vec::new();
        for (name, (time, bytes)) in states {
            let read = match starts_with(&self.path('s', &name), MAGIC) {
                Ok(true) => self.read('s', &name, bytes),
                // The process ended between the state and its head, or it is damaged.
                Ok(false) => Err(ShelfError::Damaged),
                Err(e) => Err(e.into()),
            };
            let (body, seal) = match read {
                Ok(read) => read,
                Err(ShelfError::Io(e)) if e.kind() != io::ErrorKind::NotFound => {
                    self.set_aside(name, time, bytes, &e);
                    continue;
                }
                Err(_) => {
                    self.erase('s', &name);
                    continue;
                }
            };
            let Some((point, rest)) = split_state(name, &body) else {
                self.set_aside(name, time, bytes, &"written in another form");
                continue;
            };
            let head = Head {
                point,
                seal,
                bytes,
                old: true,
                mark: *rest.last_chunk().unwrap_or(&[0; MARK]),
            };
            headless.push((name, head.mark));
            found.push((time, head, 0));
        }
        found.sort_unstable_by_key(|(time, head, _)| (*time, head.point.name));
        for (_, head, _) in &found {
            self.drop_cut_pages(&head.point.pages);
        }
        for (_, head, bytes) in found {
            let foreign = head.mark != self.mark();
            self.add_state(head, bytes, foreign);
        }
        if !self.unread.is_empty() {
            self.unsure = self.pages.keys().copied().collect();
        }
        self.drop_loose_pages();
        self.shrink_to(self.config.max_bytes);
        // The next start need not read them. Without a head they are read again.
        for (name, mark) in headless {
            let Some(e) = self.points.get(&name) else {
                continue;
            };
            let point = e.point.clone();
            let head = Head {
                point: point.clone(),
                seal: e.seal,
                bytes: e.bytes,
                old: true,
                mark,
            };
            self.hold(&point);
            let written = self.put('h', &name, head.body());
            self.release(&name);
            if let (Ok((more, _)), Some(e)) = (written, self.points.get_mut(&name)) {
                e.bytes += more;
            }
        }
        Ok(())
    }

    /// Keeps a state that is there and cannot be read now.
    fn set_aside(&mut self, name: Name, time: SystemTime, bytes: u64, why: &dyn std::fmt::Display) {
        if self.unread.is_empty() {
            self.unread_because = why.to_string();
        }
        self.unread.insert(name, (time, bytes));
        self.bytes += bytes;
    }

    /// Removes a file that no longer counts. If it stays after all it counts again.
    fn erase(&mut self, kind: char, name: &Name) {
        let path = self.path(kind, name);
        if fs::remove_file(&path).is_err()
            && let Ok(meta) = fs::symlink_metadata(&path)
        {
            let before = self.stuck.insert((kind, *name), meta.len());
            self.bytes = self.bytes.saturating_sub(before.unwrap_or(0)) + meta.len();
        }
    }

    /// Removes those of a state's `pages` that lost their end. After a power cut the files written
    /// last may have their names and not all of their bytes. Known now, the state before is gone on
    /// from; found out while reading, all would be read again. All pages behind the first one have
    /// the same size, the one most of them have, and the first one may be a little smaller.
    fn drop_cut_pages(&mut self, pages: &[Name]) {
        let size = |name: &Name| self.pages.get(name).copied();
        let mut sizes: HashMap<u64, usize> = HashMap::new();
        for bytes in pages.iter().skip(1).filter_map(size) {
            *sizes.entry(bytes).or_insert(0) += 1;
        }
        let most = sizes.into_iter().max_by_key(|(bytes, n)| (*n, *bytes));
        let whole = most.map_or(0, |(bytes, _)| bytes);
        let cut = |(i, name): &(usize, &Name)| {
            size(name).is_some_and(|n| n <= (HEAD + TAG) as u64 || *i > 0 && n != whole)
        };
        let cut: Vec<Name> = (pages.iter().enumerate().filter(cut))
            .map(|(_, name)| *name)
            .collect();
        for name in &cut {
            self.remove_page(name);
        }
    }

    /// Counts a state in; `more`: bytes of its head.
    fn add_state(&mut self, head: Head, more: u64, foreign: bool) {
        self.clock += 1;
        self.bytes += head.bytes + more;
        self.need(&head.point.pages);
        let entry = Entry {
            bytes: head.bytes + more,
            seal: head.seal,
            old: head.old,
            last_used: self.clock,
            foreign,
            point: head.point,
        };
        self.points.insert(entry.point.name, entry);
    }

    /// One more state needs these pages.
    fn need(&mut self, pages: &[Name]) {
        for p in pages {
            *self.needed.entry(*p).or_insert(0) += 1;
            self.loose.remove(p);
        }
    }

    /// One state less needs them.
    fn need_no_more(&mut self, pages: &[Name]) {
        for p in pages {
            if let Some(n) = self.needed.get_mut(p) {
                *n -= 1;
                if *n == 0 {
                    self.needed.remove(p);
                    if self.pages.contains_key(p) {
                        self.loose.insert(*p);
                    }
                }
            }
        }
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

    /// Writes the count over the one before, which has the same length: never an empty file first,
    /// which is all that a full disk or a kill would leave, and with it a new day's worth of bytes.
    fn write_day(&self) -> io::Result<()> {
        let mut options = fs::OpenOptions::new();
        let options = options.write(true).create(true).truncate(false);
        let mut file = options.open(self.config.dir.join(DAY_FILE))?;
        file.write_all(format!("{:020} {:020}\n", self.day.0, self.day.1).as_bytes())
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

    /// States that are there and could not be read when the shelf was opened. They are not used;
    /// the next start tries again.
    pub fn unread(&self) -> usize {
        self.unread.len()
    }

    /// Why the first of [`Shelf::unread`] could not be read.
    pub fn unread_because(&self) -> &str {
        &self.unread_because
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

    /// `owner` counts where a chain begins, and so for every name in it.
    fn chain(&self, owner: Option<u64>, before: Option<&Name>, tokens: &[u32]) -> Name {
        let mut h = Sha256::new();
        h.update(self.names);
        match before {
            Some(name) => h.update(name),
            None => {
                h.update([0; 32]);
                h.update((self.config.page as u64).to_le_bytes());
                h.update(self.config.origin.as_bytes());
                if let Some(owner) = owner {
                    h.update(b"owner");
                    h.update(owner.to_le_bytes());
                }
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
        self.page_names_of(None, tokens)
    }

    fn page_names_of(&self, owner: Option<u64>, tokens: &[u32]) -> Vec<Name> {
        let mut out: Vec<Name> = Vec::with_capacity(tokens.len() / self.config.page);
        for page in tokens.chunks_exact(self.config.page) {
            out.push(self.chain(owner, out.last(), page));
        }
        out
    }

    /// The state after all of `tokens`.
    pub fn point(&self, tokens: &[u32]) -> Point {
        self.point_of(None, tokens)
    }

    /// The same for an owner: the names of one are never those of another, nor those without.
    pub fn point_of(&self, owner: Option<u64>, tokens: &[u32]) -> Point {
        let pages = self.page_names_of(owner, tokens);
        let rest = &tokens[pages.len() * self.config.page..];
        Point {
            name: self.state_name(owner, pages.last(), rest),
            len: tokens.len(),
            pages,
        }
    }

    /// The name of the state after the pages up to `last` and the tokens behind them.
    fn state_name(&self, owner: Option<u64>, last: Option<&Name>, rest: &[u32]) -> Name {
        let mut name = self.chain(owner, last, rest);
        // A state after a whole page is not that page.
        name[0] ^= 0x80;
        name
    }

    /// Bytes and seconds so far.
    pub fn traffic(&self) -> Traffic {
        self.traffic
    }

    /// Keeps a state and its pages while it is written or read, whatever else is put away.
    pub fn hold(&mut self, point: &Point) {
        self.need(&point.pages);
        self.held.push(point.clone());
    }

    /// How many are held.
    pub(crate) fn held(&self) -> usize {
        self.held.len()
    }

    /// Ends one [`Shelf::hold`].
    pub fn release(&mut self, name: &Name) {
        if let Some(i) = self.held.iter().position(|p| p.name == *name) {
            let point = self.held.swap_remove(i);
            self.need_no_more(&point.pages);
        }
    }

    /// Removes states of the beginning of `tokens` that the one after all of them, `point`,
    /// replaces: its conversation goes on from there. The one before it stays, for a client that
    /// takes its last turn back, and further ones each about half as long as the next, for one
    /// that goes back farther. What went costs reading more again, never a wrong token. Returns
    /// how many went.
    pub fn drop_superseded(&mut self, point: &Point, tokens: &[u32]) -> usize {
        self.drop_superseded_of(None, point, tokens)
    }

    /// The same for the states of an owner.
    pub fn drop_superseded_of(
        &mut self,
        owner: Option<u64>,
        point: &Point,
        tokens: &[u32],
    ) -> usize {
        let before = |p: &Point| {
            let n = p.pages.len();
            p.len < point.len.min(tokens.len())
                && n <= point.pages.len()
                && p.pages.last() == point.pages[..n].last()
                && self.state_name(owner, p.pages.last(), &tokens[n * self.config.page..p.len])
                    == p.name
        };
        let mut line: Vec<(usize, Name)> = self
            .points
            .values()
            .filter(|e| !e.foreign && before(&e.point))
            .map(|e| (e.point.len, e.point.name))
            .collect();
        line.sort_unstable_by_key(|(len, _)| std::cmp::Reverse(*len));
        // Pages of one that was interrupted wait for the next time.
        let waiting = self.loose.clone();
        let mut gone = 0;
        let mut kept = line.first().map_or(0, |(len, _)| *len);
        for i in 1..line.len() {
            let (len, name) = line[i];
            let next = line.get(i + 1).map_or(0, |(len, _)| *len);
            if 2 * next < kept || self.held.iter().any(|h| h.name == name) {
                kept = len;
            } else {
                self.remove_state(&name);
                gone += 1;
            }
        }
        let useless: Vec<Name> = self.loose.difference(&waiting).copied().collect();
        for name in &useless {
            self.remove_page(name);
        }
        gone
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
        self.best_of(None, prompt, limit)
    }

    /// The same among the states of an owner.
    pub fn best_of(&self, owner: Option<u64>, prompt: &[u32], limit: usize) -> Option<Point> {
        let limit = limit.min(prompt.len());
        let pages = self.page_names_of(owner, &prompt[..limit]);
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
                self.point_of(owner, &prompt[..e.point.len]).name == e.point.name
                    && self.has_point(&e.point.name)
            })
            .map(|e| e.point.clone())
    }

    /// Puts the rows of a page away. `false`: it was there.
    pub fn put_page(&mut self, name: &Name, words: &[u32]) -> Result<bool> {
        if self.pages.contains_key(name) {
            return Ok(false);
        }
        if !self.whole_fits(name, (HEAD + words.len() * 4 + TAG) as u64) {
            return Err(ShelfError::Limit);
        }
        let mut body = Vec::with_capacity(words.len() * 4 + TAG);
        body.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        let (bytes, _) = self.put('p', name, body)?;
        self.pages.insert(*name, bytes);
        if !self.needed.contains_key(name) {
            self.loose.insert(*name);
        }
        Ok(true)
    }

    /// Whether the state that is being written, with the page `name` of `bytes`, can be whole within
    /// the limits. One that cannot is not begun: others would go for it, and the bytes of the day.
    fn whole_fits(&self, name: &Name, bytes: u64) -> bool {
        // As large as the largest there is.
        let own = self.points.values().filter(|e| !e.foreign);
        let state = own.map(|e| e.bytes).max().unwrap_or(0);
        let today = (self.config.max_bytes_per_day).saturating_sub(self.written_today());
        let mut held = self.held.iter().filter(|p| p.pages.contains(name));
        held.all(|p| {
            let need = |pages: usize| (pages as u64).saturating_mul(bytes).saturating_add(state);
            let missing = || p.pages.iter().filter(|p| !self.pages.contains_key(*p));
            let all = need(p.pages.len());
            all <= self.config.max_bytes && (all <= today || need(missing().count()) <= today)
        })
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
            Some(_) => self.remove_state(&point.name),
            // One that could not be read stays until this one is there.
            None => {}
        }
        if !point.pages.iter().all(|p| self.pages.contains_key(p)) {
            return Err(ShelfError::Setup("a page of the state is missing".into()));
        }
        let mut body = Vec::with_capacity(words.len() * 4 + TAG);
        body.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        self.hold(point);
        let written = self.put_state(point, body);
        self.release(&point.name);
        let (head, more) = written?;
        // `put` has counted both files already.
        self.bytes -= head.bytes + more;
        self.add_state(head, more, false);
        Ok(true)
    }

    /// The state, then its head: a state without one does not count.
    fn put_state(&mut self, point: &Point, body: Vec<u8>) -> Result<(Head, u64)> {
        let (bytes, seal) = self.put('s', &point.name, body)?;
        // In the place of one that could not be read, whose head goes with it.
        if let Some((_, before)) = self.unread.remove(&point.name) {
            self.bytes = self.bytes.saturating_sub(before);
            self.erase('h', &point.name);
            if self.unread.is_empty() {
                self.unsure.clear();
            }
        }
        let head = Head {
            point: point.clone(),
            seal,
            bytes,
            old: false,
            mark: self.mark(),
        };
        match self.put('h', &point.name, head.body()) {
            Ok((more, _)) => Ok((head, more)),
            Err(e) => {
                self.bytes = self.bytes.saturating_sub(bytes);
                self.erase('s', &point.name);
                Err(e)
            }
        }
    }

    /// The rows of a page.
    pub fn page(&mut self, name: &Name) -> Result<Vec<u32>> {
        let bytes = *self.pages.get(name).ok_or(ShelfError::Damaged)?;
        let (body, _) = self.get('p', name, bytes)?;
        words(&body).ok_or(ShelfError::Damaged)
    }

    /// The words of a state; it counts as used.
    pub fn state(&mut self, name: &Name) -> Result<Vec<u32>> {
        self.clock += 1;
        let e = self.points.get_mut(name).ok_or(ShelfError::Damaged)?;
        e.last_used = self.clock;
        if e.foreign {
            return Err(ShelfError::Damaged);
        }
        let (bytes, seal, old) = (e.bytes, e.seal, e.old);
        let (body, found) = self.get('s', name, bytes)?;
        let rest = if found != seal {
            // Whole, but not the one the head was written for.
            None
        } else if old {
            let rest = split_state(*name, &body).map(|(_, rest)| rest);
            rest.and_then(|r| r.strip_suffix(&self.mark()))
        } else {
            Some(&body[..])
        };
        match rest.and_then(words) {
            Some(words) => Ok(words),
            None => {
                self.remove_state(name);
                Err(ShelfError::Damaged)
            }
        }
    }

    /// Bytes of the file and its last ones.
    fn put(&mut self, kind: char, name: &Name, body: Vec<u8>) -> Result<(u64, [u8; TAG])> {
        let magic = if kind == 's' { MAGIC_STATE } else { MAGIC };
        self.put_as(magic, kind, name, body)
    }

    fn put_as(
        &mut self,
        magic: &[u8; 8],
        kind: char,
        name: &Name,
        mut body: Vec<u8>,
    ) -> Result<(u64, [u8; TAG])> {
        let bytes = (HEAD + body.len() + TAG) as u64;
        let day = today();
        if self.day.0 != day {
            self.day = (day, 0);
        }
        if self.day.1.saturating_add(bytes) > self.config.max_bytes_per_day
            || bytes > self.config.max_bytes
        {
            return Err(ShelfError::Limit);
        }
        self.shrink_to(self.config.max_bytes - bytes);
        if self.bytes + bytes > self.config.max_bytes {
            return Err(ShelfError::Limit);
        }
        // Nothing goes for it: a file system may give the space of a deleted file back late or, with
        // snapshots, never, and one record after the other would empty the shelf for nothing.
        let floor = self.config.keep_free;
        if floor > 0
            && free_bytes(&self.config.dir).is_some_and(|n| n < floor.saturating_add(bytes))
        {
            return Err(ShelfError::Full);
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
        let begun = Instant::now();
        let written = (|| {
            let mut f = fresh_file(&temporary)?;
            f.write_all(magic)?;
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
        self.traffic.written += bytes;
        let _ = self.write_day();
        self.traffic.write_s += begun.elapsed().as_secs_f64();
        if let Err(e) = written {
            let _ = fs::remove_file(&temporary);
            return Err(e.into());
        }
        // In the place of one that could not be removed.
        let before = self.stuck.remove(&(kind, *name)).unwrap_or(0);
        self.bytes = self.bytes.saturating_sub(before) + bytes;
        Ok((bytes, tag.into()))
    }

    /// [`Shelf::read`]. A record that does not open is removed; one that cannot be read now stays
    /// ([`is_lost`]).
    fn get(&mut self, kind: char, name: &Name, bytes: u64) -> Result<(Vec<u8>, [u8; TAG])> {
        let opened = self.read(kind, name, bytes);
        let useless = match &opened {
            Ok(_) => false,
            Err(ShelfError::Io(e)) => is_lost(e),
            Err(_) => true,
        };
        if useless {
            match kind {
                'p' => self.remove_page(name),
                _ => self.remove_state(name),
            }
        }
        opened
    }

    /// Reads and opens a record: what is in it, and its last bytes.
    fn read(&mut self, kind: char, name: &Name, bytes: u64) -> Result<(Vec<u8>, [u8; TAG])> {
        let begun = Instant::now();
        let read = (|| {
            let mut f = fs::File::open(self.path(kind, name))?;
            let mut all = Vec::with_capacity(usize::try_from(bytes).unwrap_or(0));
            f.read_to_end(&mut all)?;
            Ok::<_, io::Error>(all)
        })();
        self.traffic.read_s += begun.elapsed().as_secs_f64();
        let begun = Instant::now();
        let opened = read.map_err(ShelfError::Io).and_then(|mut all| {
            self.traffic.read += all.len() as u64;
            let known = all.starts_with(MAGIC) || kind == 's' && all.starts_with(MAGIC_STATE);
            if all.len() < HEAD + TAG || !known {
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
            Ok((body, tag))
        });
        self.traffic.open_s += begun.elapsed().as_secs_f64();
        opened
    }

    fn remove_page(&mut self, name: &Name) {
        self.loose.remove(name);
        self.unsure.remove(name);
        let bytes = self.pages.remove(name).unwrap_or(0);
        self.bytes = self.bytes.saturating_sub(bytes);
        self.erase('p', name);
    }

    /// The head goes first: what is left of a state does not count.
    fn remove_state(&mut self, name: &Name) {
        if let Some(e) = self.points.remove(name) {
            self.bytes = self.bytes.saturating_sub(e.bytes);
            self.need_no_more(&e.point.pages);
        }
        self.erase('h', name);
        self.erase('s', name);
    }

    /// The same for one that could not be read, if it is one. With the last of them the pages that
    /// were kept for them are loose.
    fn remove_unread(&mut self, name: &Name) {
        if let Some((_, bytes)) = self.unread.remove(name) {
            self.bytes = self.bytes.saturating_sub(bytes);
            self.erase('h', name);
            self.erase('s', name);
            if self.unread.is_empty() {
                self.unsure.clear();
            }
        }
    }

    /// Removes pages no state needs, as far as that is known.
    pub fn drop_loose_pages(&mut self) {
        let unsure = &self.unsure;
        let useless: Vec<Name> = self.loose.extract_if(|p| !unsure.contains(p)).collect();
        for name in &useless {
            self.remove_page(name);
        }
    }

    /// Removes pages without a state, then the states of another origin, then those that could not
    /// be read, then the others, each from the one used longest ago, until at most `bytes` are
    /// left. What is held stays. Where files cannot be removed the others stay as well.
    fn shrink_to(&mut self, bytes: u64) {
        if self.bytes > bytes {
            self.drop_loose_pages();
        }
        let stuck = self.stuck.len();
        while self.bytes > bytes && self.stuck.len() == stuck {
            let oldest = self
                .points
                .iter()
                .filter(|(n, _)| self.held.iter().all(|h| h.name != **n))
                .min_by_key(|(_, e)| (!e.foreign, e.last_used))
                .map(|(n, e)| (*n, e.foreign));
            let unread = self.unread.iter().min_by_key(|(n, (time, _))| (*time, **n));
            match (oldest, unread.map(|(n, _)| *n)) {
                (Some((name, true)), _) | (Some((name, _)), None) => self.remove_state(&name),
                (_, Some(name)) => self.remove_unread(&name),
                (None, None) => return,
            }
            self.drop_loose_pages();
        }
    }
}

/// Whether a file begins like this.
fn starts_with(path: &Path, magic: &[u8; 8]) -> io::Result<bool> {
    let mut begin = [0; 8];
    match fs::File::open(path).and_then(|mut f| f.read_exact(&mut begin)) {
        Ok(()) => Ok(begin == *magic),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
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
                keep_free: 0,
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
        s.put_as(MAGIC, 's', &point.name, body).unwrap();
        drop(s);
        let mut s = open();
        assert!(!s.is_empty() && s.best(&tokens, 3).is_none() && !s.has_point(&point.name));
        assert!(s.put_point(&point, &[5, 6]).unwrap());
        assert_eq!(s.best(&tokens, 3), Some(point.clone()));
        assert_eq!(s.state(&point.name).unwrap(), [5, 6]);
        let files = fs::read_dir(&dir).unwrap().flatten();
        let records = files.filter(|f| {
            let name = f.file_name().to_string_lossy().into_owned();
            ["p-", "s-", "h-"].iter().any(|k| name.starts_with(k))
        });
        let on_disk: u64 = records.map(|f| f.metadata().unwrap().len()).sum();
        assert_eq!(s.bytes(), on_disk);
        drop(s);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A state of 0.2.3 of the same origin goes on, and gets a head, so that the next start does
    /// not read it whole. The file itself stays as it was, for whoever goes back.
    #[test]
    fn a_state_with_its_pages_in_front_gets_a_head() {
        let dir = std::env::temp_dir().join(format!("moe-shelf-old-{}", std::process::id()));
        let open = || {
            Shelf::open(ShelfConfig {
                dir: dir.clone(),
                keep: Keep::Restarts,
                max_bytes: 1 << 24,
                max_bytes_per_day: 1 << 24,
                keep_free: 0,
                page: 2,
                origin: "here".into(),
            })
            .unwrap()
        };
        let mut s = open();
        let point = s.point(&[1, 2, 3]);
        s.put_page(&point.pages[0], &[7, 8]).unwrap();
        let mut body = Vec::new();
        body.extend(3u64.to_le_bytes());
        body.extend(1u64.to_le_bytes());
        body.extend(point.pages[0]);
        body.extend(vec![9u8; 40_000]);
        body.extend(s.mark());
        s.put_as(MAGIC, 's', &point.name, body).unwrap();
        let file = s.path('s', &point.name);
        let before = fs::read(&file).unwrap();
        drop(s);
        for read in [40_000..50_000, 0..1_000] {
            let mut s = open();
            assert!(read.contains(&s.traffic().read), "{}", s.traffic().read);
            assert_eq!(s.best(&[1, 2, 3], 3), Some(point.clone()));
            assert_eq!(s.state(&point.name).unwrap(), vec![0x0909_0909; 10_000]);
        }
        assert_eq!(fs::read(&file).unwrap(), before);
        // Without its head again, and it cannot be read: it stays.
        #[cfg(unix)]
        {
            let (head, away) = (
                dir.join(format!("h-{}", hex(&point.name))),
                dir.join("away"),
            );
            fs::remove_file(head).unwrap();
            fs::rename(&file, &away).unwrap();
            std::os::unix::fs::symlink(&file, &file).unwrap();
            let s = open();
            assert!(fs::symlink_metadata(&file).is_ok(), "it was thrown away");
            assert_eq!((s.len(), s.unread()), (0, 1));
            assert!(s.has_page(&point.pages[0]) && !s.unread_because().is_empty());
            drop(s);
            fs::rename(&away, &file).unwrap();
            let mut s = open();
            assert_eq!((s.len(), s.unread()), (1, 0));
            assert_eq!(s.state(&point.name).unwrap(), vec![0x0909_0909; 10_000]);
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
