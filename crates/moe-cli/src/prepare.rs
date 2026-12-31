//! What a server prepares for its next start: files made on this machine from the checkpoint
//! alone. So far the file of `--head-screen`.
//!
//! The screen needs a rotation, and a good rotation needs final states of the model. A server
//! without the file starts at once and works without it. While nobody asks for anything it reads
//! the texts below, one writing pass at a time, computes the file on a few cores and stores it
//! for the next start. A request interrupts all of that. The texts are part of the evaluation
//! corpus of this project and those of `--calibrate` (all CC0); nothing a user wrote is ever used.
//!
//! Nothing here ends a server: what cannot be done is a line in the log.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use moe_core::{Backend as _, PassOptions, Row, RowRequest};
use moe_tokenizer::{ChatRequest, Message, PromptFormat};
use moe_vk::backend::VkBackend;
use moe_vk::head::SampleSpec;
use moe_vk::head::screen::{ScreenBasis, ScreenData};
use moe_vk::spare::SpareWork;
use serde_json::json;

use crate::calibrate::Calibration;
use crate::model::{self, BackendArgs};

macro_rules! corpus {
    ($($file:literal),* $(,)?) => {
        &[$(include_str!(concat!("../../../eval/corpus/", $file))),*]
    };
}

/// German and English alike, prose as well as code, numbers and tables.
pub(crate) const TEXTS: &[&str] = corpus![
    "prose-de/01-faehre.txt",
    "prose-en/02-market.txt",
    "technical/01-waermepumpe.txt",
    "technical/04-caching.txt",
    "prose-de/04-stadtrat.txt",
    "prose-en/04-report-flood.txt",
    "numbers/01-alltagsrechnen.txt",
    "numbers/02-conversions.txt",
    "code/01-ring-buffer.rs",
    "code/03-inventory.py",
    "technical/03-messunsicherheit.txt",
    "technical/06-bicycle-gears.txt",
    "tables/01-lastenraeder.md",
    "tables/02-release-notes.md",
    "mixed/01-kickoff-mail.txt",
    "structured/02-tool-calls.json",
];
/// Prose of one language, for measurements of each alone.
pub(crate) const ENGLISH: &[&str] = corpus![
    "prose-en/01-lighthouse.txt",
    "prose-en/03-essay-maps.txt",
    "technical/05-sourdough.txt",
    "prose-en/05-kitchen.txt",
];
/// As [`ENGLISH`].
pub(crate) const GERMAN: &[&str] = corpus![
    "prose-de/02-werkstatt.txt",
    "prose-de/03-brief.txt",
    "technical/02-datensicherung.txt",
    "prose-de/05-gedanken.txt",
];
/// Tokens read of each of [`TEXTS`], in passes of eight rows.
const TOKENS: usize = 256;
const ROWS: usize = 8;

/// The tokens of the texts; every second one of those above stands as an answer in a conversation.
/// Behind them the texts of `--calibrate`, whole conversations and tool calls among them: a
/// rotation from one kind of text alone is a bad one for the others.
fn sequences(tokenizer: &moe_tokenizer::Tekken) -> Result<Vec<Vec<u32>>, String> {
    let format = PromptFormat::new(tokenizer).map_err(|e| format!("prompt format: {e}"))?;
    let more = crate::calibrate::sequences(tokenizer)?;
    let more = more.into_iter().map(|mut tokens| {
        tokens.truncate(tokens.len() / ROWS * ROWS);
        Ok(tokens)
    });
    TEXTS
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let mut tokens = if i % 2 == 1 {
                format
                    .encode_chat(&ChatRequest {
                        messages: vec![Message::user("Please write a text of your choice.")],
                        ..ChatRequest::default()
                    })
                    .map_err(|e| e.to_string())?
                    .tokens
            } else {
                Vec::new()
            };
            tokens.extend(tokenizer.encode(text).map_err(|e| e.to_string())?);
            tokens.truncate(TOKENS);
            if tokens.len() < TOKENS {
                return Err("a built-in text is too short".into());
            }
            Ok(tokens)
        })
        .chain(more)
        .filter(|tokens| !matches!(tokens, Ok(t) if t.is_empty()))
        .collect()
}

/// The conversation of the steps; the engine counts from 1.
const CONVERSATION: u64 = 1 << 41;

/// One pass of `ROWS` tokens from `at` on, as the warm-up has admitted it.
fn pass(
    vk: &mut VkBackend,
    at: usize,
    tokens: &[u32],
    states: &mut Vec<f32>,
) -> Result<(), moe_vk::Error> {
    let options = PassOptions { mtp_context: true };
    let rows: Vec<RowRequest> = (0u32..)
        .zip(tokens)
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: CONVERSATION,
                position: at as u64 + u64::from(i),
                parent: i.checked_sub(1),
            },
            token,
            logits: true,
        })
        .collect();
    let draws: Vec<_> = (0..tokens.len())
        .map(|i| {
            Some(SampleSpec {
                position: (at + i + 1) as u64,
                ..SampleSpec::greedy()
            })
        })
        .collect();
    let (output, _) = vk.forward_draw(&rows, &options, &draws)?;
    for i in 0..tokens.len() {
        states.extend_from_slice(output.hidden(i));
    }
    vk.commit(&(0..tokens.len() as u32).collect::<Vec<_>>())
}

/// Writes the file so that it is complete or absent.
pub(crate) fn store(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut name = file.as_os_str().to_owned();
    // The time as well: in containers every program has the same process number.
    let since = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    let nanos = since.unwrap_or_default().as_nanos();
    name.push(format!(".tmp{}{nanos}", std::process::id()));
    let part = PathBuf::from(name);
    let written = std::fs::File::create_new(&part)
        .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
        .and_then(|()| std::fs::rename(&part, file));
    if written.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    written
}

/// Rows of the output matrix.
pub fn vocab(dir: &Path) -> Result<u32, String> {
    let checkpoint = open_checkpoint(dir)?;
    let view = checkpoint
        .weight(&moe_format::TensorKey::OutputHead)
        .map_err(|e| e.to_string())?;
    view.shape()
        .first()
        .and_then(|n| u32::try_from(*n).ok())
        .ok_or_else(|| "output matrix: unexpected shape".into())
}

fn open_checkpoint(dir: &Path) -> Result<moe_format::MistralCheckpoint, String> {
    moe_format::MistralCheckpoint::open(dir).map_err(|e| format!("model directory: {e}"))
}

/// The directory for `auto`.
pub fn default_dir(xdg: Option<PathBuf>, home: Option<PathBuf>) -> Result<PathBuf, String> {
    // Relative values are to be ignored (XDG Base Directory Specification).
    xdg.filter(|d| d.is_absolute())
        .or_else(|| home.filter(|d| d.is_absolute()).map(|d| d.join(".cache")))
        .map(|d| d.join("moe"))
        .ok_or_else(|| "no home directory; name a directory".into())
}

/// The file of a checkpoint and a recipe.
pub struct Screen {
    file: PathBuf,
    /// What a version before 0.2.2 called it, with its key. It is only used after
    /// [`ScreenData::from_earlier`].
    earlier: (PathBuf, moe_pack::Digest),
    key: moe_pack::Digest,
    recipe: moe_pack::Recipe,
}

/// Reads the bytes of a file.
type Parse = fn(&[u8]) -> moe_vk::Result<ScreenData>;

impl Screen {
    /// Names the file. Reads the headers and samples of the weight files.
    pub fn of(dir: &Path, args: &BackendArgs) -> Result<Screen, String> {
        let place = args.head_screen.as_deref().ok_or("--head-screen is off")?;
        let env = |name| std::env::var_os(name).map(PathBuf::from);
        let place = if place == Path::new("auto") {
            default_dir(env("XDG_CACHE_HOME"), env("HOME"))?
        } else {
            place.to_owned()
        };
        if place.exists() && !place.is_dir() {
            return Err(format!(
                "--head-screen: {} is not a directory",
                place.display()
            ));
        }
        let recipe = model::recipe(&args.tier)?.ok_or("--head-screen needs a packed tier")?;
        let source = moe_pack::CacheKey::for_checkpoint(
            &open_checkpoint(dir)?,
            &recipe,
            moe_pack::FingerprintMode::Quick,
        )
        .map_err(|e| e.to_string())?;
        let key = |version: u32| {
            let text = format!("moe head-screen v{version}\n{}", source.canonical_text());
            moe_pack::Digest::of(text.as_bytes())
        };
        let file = |key: &moe_pack::Digest| place.join(format!("head-screen-{}.bin", key.short()));
        let earlier = (file(&key(1)), key(1));
        let key = key(2);
        Ok(Screen {
            file: file(&key),
            earlier,
            key,
            recipe,
        })
    }

    /// The file of this version.
    pub fn file(&self) -> &Path {
        &self.file
    }

    /// Whether the file lies in `dir`.
    pub fn is_beside(&self, dir: &Path) -> bool {
        self.file.parent() == Some(dir)
    }

    /// Whether the file can be written, beside `more` bytes that will be there by then.
    pub fn has_room(&self, more: u64) -> Result<(), String> {
        self.writable(FILE_BYTES + more)
    }

    /// Whether there is a file; it is complete then.
    pub fn is_there(&self) -> bool {
        self.file.exists()
    }

    /// Reads and checks the file: size, SHA-256, checkpoint and recipe. The matrix on the device
    /// is compared once more when it is loaded.
    pub fn open(&self) -> Result<Arc<ScreenData>, String> {
        let read = |file: &Path, key: &moe_pack::Digest, parse: Parse| {
            let named = |e: String| format!("{}: {e}", file.display());
            let bytes = std::fs::read(file).map_err(|e| named(e.to_string()))?;
            let screen = parse(&bytes).map_err(|e| named(e.to_string()))?;
            if screen.key != key.0 {
                return Err(named("made from another checkpoint or recipe".into()));
            }
            Ok(screen)
        };
        if self.is_earlier() {
            let (file, key) = &self.earlier;
            let mut screen = read(file, key, ScreenData::from_earlier)?;
            screen.key = self.key.0;
            return Ok(Arc::new(screen));
        }
        read(&self.file, &self.key, ScreenData::from_bytes).map(Arc::new)
    }

    /// Whether there is only the file of an earlier version. [`Screen::open`] then gives that
    /// one, made fit for this version.
    pub fn is_earlier(&self) -> bool {
        !self.file.exists() && self.earlier.0.exists()
    }

    /// The file if it can be used now. `Err`: why not; the server goes on without it.
    pub fn open_and_tidy(&self) -> Result<Arc<ScreenData>, String> {
        let clock = Instant::now();
        let earlier = self.is_earlier();
        let used = if earlier { &self.earlier.0 } else { &self.file };
        if !used.exists() {
            return Err("there is none yet for this checkpoint and recipe".into());
        }
        let screen = self.open()?;
        // The time of the file is the time of its last use.
        if let Ok(file) = std::fs::File::options().append(true).open(used) {
            let _ = file.set_modified(SystemTime::now());
        }
        tidy(used, KEEP_BYTES);
        log(
            &json!({"event": "head_screen", "file": used, "earlier_version": earlier,
            "seconds": clock.elapsed().as_secs_f64()}),
        );
        Ok(screen)
    }

    /// Computes the file from the final `states` of the texts and stores it. Takes minutes on a
    /// few cores.
    pub fn make(&self, dir: &Path, states: &[f32]) -> Result<u64, String> {
        let checkpoint = open_checkpoint(dir)?;
        let view = checkpoint
            .weight(&moe_format::TensorKey::OutputHead)
            .map_err(|e| e.to_string())?;
        let format = moe_pack::recipe_format(&checkpoint, &self.recipe, &view);
        let matrix = moe_vk::model::pack_recipe(&view, format, self.recipe.scale_search)
            .map_err(|e| e.to_string())?;
        progress(40, "computing");
        let basis = ScreenBasis::fit(&matrix, states).map_err(|e| e.to_string())?;
        progress(60, "computing");
        let mut screen = ScreenData::build(&matrix, &basis).map_err(|e| e.to_string())?;
        screen.key = self.key.0;
        progress(90, "checking");
        let wrong = screen.count_wrong_bounds(&matrix, &basis, states, 3);
        if wrong > 0 {
            return Err(format!("{wrong} bounds do not hold; nothing was written"));
        }
        let bytes = screen.to_bytes();
        self.writable(bytes.len() as u64)?;
        store(&self.file, &bytes).map_err(|e| self.named(e))?;
        tidy(&self.file, KEEP_BYTES);
        Ok(bytes.len() as u64)
    }

    /// [`Screen::make`], with a line in the log about how it went. Whether the file is there.
    pub fn make_and_tell(&self, dir: &Path, states: &[f32]) -> bool {
        let clock = Instant::now();
        match self.make(dir, states) {
            Ok(bytes) => log(&json!({"event": "preparation", "state": "done",
                "percent": 100, "file": self.file, "bytes": bytes,
                "seconds": clock.elapsed().as_secs_f64(),
                "message": "The next start of the server uses it."})),
            Err(e) => {
                skipped(&e);
                return false;
            }
        }
        true
    }

    fn named(&self, e: impl std::fmt::Display) -> String {
        format!("{}: {e}", self.file.display())
    }

    /// Whether `bytes` more can be written, found out before anything is computed for them.
    fn writable(&self, bytes: u64) -> Result<(), String> {
        let probe = self.file.with_extension("probe");
        store(&probe, b"")
            .and_then(|()| std::fs::remove_file(&probe))
            .map_err(|e| self.named(e))?;
        let dir = self.file.parent().unwrap_or(Path::new("."));
        match free_bytes(dir) {
            Some(free) if free < bytes + SPARE_BYTES => {
                Err(self.named(format!("only {} MB are free on the disk", free / 1_000_000)))
            }
            _ => Ok(()),
        }
    }

    /// The work for idle time that makes the file and after it that of `weights`, if they are
    /// missing too: this one takes minutes, the other tens of them, and whoever restarts between
    /// the two has the first already. `None` if there is nothing to do; says so.
    pub fn later(
        self,
        dir: &Path,
        tokenizer: &moe_tokenizer::Tekken,
        why: &str,
        weights: Option<Box<Calibration>>,
    ) -> Option<Box<dyn SpareWork>> {
        let ready = self
            .writable(FILE_BYTES)
            .and_then(|()| sequences(tokenizer));
        match ready {
            Ok(texts) => {
                log(
                    &json!({"event": "preparation", "state": "waiting", "file": self.file,
                    "reason": why,
                    "message": "The server is ready. When it is idle it prepares a file with which \
                        it writes faster (--head-screen): about three minutes of idle time, once for \
                        this model, 0.5 GB on the disk. It is used from the next start on; the \
                        answers are the same with and without it."}),
                );
                Some(Box::new(Reading {
                    screen: Some(self),
                    dir: dir.to_owned(),
                    texts,
                    text: 0,
                    at: 0,
                    states: Vec::new(),
                    told: 0,
                    weights,
                }))
            }
            Err(e) => {
                skipped(&e);
                weights.map(|w| w.work())
            }
        }
    }
}

/// Bytes everything the server keeps in the directory may take together: the packed weights of
/// [`moe_pack::tidy::KEEP_BYTES`], this file and that of an earlier version.
pub(crate) const KEEP_BYTES: u64 = 12_500_000_000;
/// Bytes of the file, to know in time whether there is room.
pub(crate) const FILE_BYTES: u64 = 540_000_000;
/// Bytes left free on the disk.
pub(crate) const SPARE_BYTES: u64 = 1_000_000_000;
/// Files used within this time belong to a server that may still run.
const IN_USE: Duration = Duration::from_secs(24 * 3600);
/// Age from which a file under a temporary name belongs to a writer that was interrupted.
const ABANDONED: Duration = Duration::from_secs(3600);
/// Cores for the part on the processor.
pub const CORES: usize = 4;

fn log(event: &serde_json::Value) {
    eprintln!("{event}");
}

fn progress(percent: u32, state: &str) {
    log(&json!({"event": "preparation", "state": state, "percent": percent}));
}

fn skipped(why: &str) {
    log(
        &json!({"event": "preparation", "state": "skipped", "reason": why,
        "message": "The server goes on without the file; the next start tries again."}),
    );
}

/// Free bytes for this user on the file system of a directory that exists. A driver that computes
/// nothing writes no files either, so the disk of this machine does not matter then.
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    if moe_vk::null_driver::enabled() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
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

/// Lowers the priority of this thread and of those it starts.
pub fn step_back() {
    #[cfg(target_os = "linux")]
    // SAFETY: changes the priority of the calling thread only.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
}

/// Whether a file name is one this program gives: `head-screen-<16 hex digits>.bin`, or a part of
/// a cache of packed weights, `<recipe>-<16 hex digits>.p<number>.moepack`.
fn made_here(name: &str) -> bool {
    let id = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if let Some(rest) = name.strip_prefix("head-screen-") {
        return rest.strip_suffix(".bin").is_some_and(id);
    }
    name.strip_suffix(".moepack")
        .and_then(|s| s.rsplit_once(".p"))
        .filter(|(_, part)| part.len() >= 2 && part.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|(stem, _)| stem.rsplit_once('-'))
        .is_some_and(|(recipe, key)| !recipe.is_empty() && id(key))
}

/// Whether it is the unfinished `head-screen` file of a writer.
fn unfinished(name: &str) -> bool {
    name.split_once(".bin.tmp").is_some_and(|(stem, pid)| {
        made_here(&format!("{stem}.bin")) && pid.bytes().all(|b| b.is_ascii_digit())
    })
}

/// Removes files this program made in the directory of `own` until they take at most `keep`
/// bytes together, the one used longest ago first, and what an interrupted writer left. Touches
/// only names it gives itself, never `own` and nothing used within a day.
fn tidy(own: &Path, keep: u64) {
    let Some(dir) = own.parent() else { return };
    let age = |t: SystemTime| t.elapsed().unwrap_or_default();
    let mut files = Vec::new();
    let mut total = 0;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let (name, Ok(meta)) = (entry.file_name(), entry.metadata()) else {
            continue;
        };
        let (Some(name), Ok(used)) = (name.to_str(), meta.modified()) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if unfinished(name) && age(used) > ABANDONED {
            let _ = std::fs::remove_file(entry.path());
        }
        if !made_here(name) {
            continue;
        }
        total += meta.len();
        if entry.path() != own && age(used) > IN_USE {
            files.push((used, meta.len(), entry.path()));
        }
    }
    files.sort();
    for (_, bytes, path) in files {
        if total <= keep {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= bytes;
            moe_pack::sources::forget(&path);
            removed(&path, bytes);
        }
    }
}

/// Says that a file had to go: what needs it later has to make it again.
pub(crate) fn removed(file: &Path, bytes: u64) {
    log(&json!({"event": "cache_removed", "file": file, "bytes": bytes}));
}

/// Reads the texts, one pass per step, then hands the states to a thread that makes the file.
struct Reading {
    screen: Option<Screen>,
    dir: PathBuf,
    texts: Vec<Vec<u32>>,
    text: usize,
    /// Tokens of this text that are read.
    at: usize,
    states: Vec<f32>,
    told: u32,
    /// Made after the file.
    weights: Option<Box<Calibration>>,
}

impl Reading {
    fn next(&mut self, vk: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        if self.at == 0 {
            vk.open(CONVERSATION)?;
        }
        let tokens = &self.texts[self.text];
        let end = self.at + ROWS;
        pass(vk, self.at, &tokens[self.at..end], &mut self.states)?;
        self.at = end;
        if self.at < tokens.len() {
            return Ok(false);
        }
        vk.close(CONVERSATION)?;
        self.at = 0;
        self.text += 1;
        let percent = (self.text * 30 / self.texts.len()) as u32;
        if percent >= self.told + 10 {
            self.told = percent;
            progress(percent, "reading");
        }
        Ok(self.text == self.texts.len())
    }

    fn compute(&mut self) {
        let (Some(screen), states) = (self.screen.take(), std::mem::take(&mut self.states)) else {
            return;
        };
        let dir = std::mem::take(&mut self.dir);
        let weights = self.weights.take();
        crate::calibrate::beside_a_server();
        let started = std::thread::Builder::new()
            .name("moe-prepare".into())
            .spawn(move || {
                step_back();
                let made = screen.make_and_tell(&dir, &states);
                drop(states);
                if let Some(weights) = weights {
                    weights.run_and_tell(made);
                }
            });
        if let Err(e) = started {
            skipped(&e.to_string());
        }
    }
}

impl SpareWork for Reading {
    fn step(&mut self, vk: &mut VkBackend) -> Result<bool, moe_vk::Error> {
        use moe_vk::Error as E;
        match self.next(vk) {
            Ok(false) => Ok(false),
            Ok(true) => {
                self.compute();
                Ok(true)
            }
            // No room, or something this backend does not do: not worth a server.
            Err(e @ (E::NoRoom(_) | E::Memory(_) | E::Plan(_) | E::Range(_) | E::Missing(_))) => {
                let _ = vk.close(CONVERSATION);
                // The weights read the same kind of texts on the processor: their pass can give
                // the file as well.
                if let (Some(weights), Some(screen)) = (self.weights.take(), self.screen.take()) {
                    return weights.with(screen).work().step(vk);
                }
                skipped(&e.to_string());
                Ok(true)
            }
            Err(e) => Err(e),
        }
    }

    fn stop(&mut self, vk: &mut VkBackend) -> Result<(), moe_vk::Error> {
        if self.at == 0 {
            return Ok(());
        }
        // The text begins anew later; that is a second or two.
        let whole: usize = self.texts[..self.text].iter().map(Vec::len).sum();
        let width = self.states.len() / (whole + self.at);
        self.states.truncate(whole * width);
        self.at = 0;
        vk.close(CONVERSATION)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_complete_or_absent() {
        let dir = std::env::temp_dir().join(format!("moe-prepare-{}", std::process::id()));
        let file = dir.join("new/screen.bin");
        store(&file, b"one").unwrap();
        store(&file, b"two").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"two");
        // The target is a directory: nothing stays behind.
        assert!(store(&dir.join("new"), b"three").is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(std::fs::read_dir(dir.join("new")).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// In a container every program has the same process number.
    #[test]
    fn the_part_of_another_writer_is_left_alone() {
        let dir = moe_format::testing::TempDir::new("moe-store").unwrap();
        let file = dir.path().join("screen.bin");
        let theirs = dir
            .path()
            .join(format!("screen.bin.tmp{}", std::process::id()));
        std::fs::write(&theirs, b"theirs").unwrap();
        store(&file, b"ours").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"ours");
        assert_eq!(std::fs::read(&theirs).unwrap(), b"theirs");
    }

    #[test]
    fn a_damaged_or_foreign_file_is_not_used() {
        let dir = std::env::temp_dir().join(format!("moe-screen-{}", std::process::id()));
        let screen = Screen {
            file: dir.join("head-screen-x.bin"),
            earlier: (dir.join("head-screen-w.bin"), moe_pack::Digest([4; 32])),
            key: moe_pack::Digest([5; 32]),
            recipe: moe_pack::Recipe::fast_v0(),
        };
        assert!(screen.open().is_err());
        let mut data = ScreenData::blank(4096);
        // Another checkpoint or recipe.
        store(&screen.file, &data.to_bytes()).unwrap();
        assert!(screen.open().unwrap_err().contains("another checkpoint"));
        data.key = [5; 32];
        let mut bytes = data.to_bytes();
        store(&screen.file, &bytes).unwrap();
        assert_eq!(*screen.open().unwrap(), data);
        // One bit, cut off, empty.
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        store(&screen.file, &bytes).unwrap();
        assert!(screen.open().unwrap_err().contains("damaged"));
        bytes[middle] ^= 1;
        for len in [bytes.len() - 1, 40, 0] {
            store(&screen.file, &bytes[..len]).unwrap();
            assert!(screen.open().is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn old_files_go_first_and_only_own_ones() {
        let dir = std::env::temp_dir().join(format!("moe-tidy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let days = |n: u64| SystemTime::now() - Duration::from_secs(n * 24 * 3600);
        for (name, age) in [
            ("head-screen-0000000000000001.bin", 90),
            ("head-screen-0000000000000002.bin", 30),
            ("fast-0123456789abcdef.p00.moepack", 20),
            ("head-screen-0000000000000003.bin", 0),
            ("head-screen-0000000000000004.bin.tmp7", 1),
            ("notes.txt", 400),
            ("my-own.moepack", 400),
            ("head-screen-mine.bin", 400),
        ] {
            let path = dir.join(name);
            std::fs::write(&path, [0u8; 100]).unwrap();
            let file = std::fs::File::options().append(true).open(path).unwrap();
            file.set_modified(days(age)).unwrap();
        }
        let left = || {
            let mut names: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };
        let screen = |n: u32| format!("head-screen-{n:016}.bin");
        let own = dir.join(screen(1));
        tidy(&own, 300);
        let packed = "fast-0123456789abcdef.p00.moepack";
        let others = ["head-screen-mine.bin", "my-own.moepack", "notes.txt"];
        let mut want = vec![screen(1), screen(3), packed.to_owned()];
        want.extend(others.map(str::to_owned));
        want.sort();
        assert_eq!(left(), want);
        // The one in use and the one of today stay, whatever the limit, and so does all that
        // has another name.
        tidy(&own, 0);
        want.retain(|n| n != packed);
        assert_eq!(left(), want);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_directory_that_cannot_be_used_is_only_a_reason() {
        let dir = std::env::temp_dir().join(format!("moe-place-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(free_bytes(&dir).is_some_and(|n| n > 0));
        let screen = |file: PathBuf| Screen {
            earlier: (
                file.with_file_name("head-screen-w.bin"),
                moe_pack::Digest([4; 32]),
            ),
            file,
            key: moe_pack::Digest([5; 32]),
            recipe: moe_pack::Recipe::fast_v0(),
        };
        let good = screen(dir.join("new/head-screen-x.bin"));
        assert!(good.open_and_tidy().unwrap_err().contains("none yet"));
        // The file of an earlier version is read as such, and left alone.
        store(&good.earlier.0, b"MOESCRD4").unwrap();
        let why = good.open_and_tidy().unwrap_err();
        assert!(
            why.contains("head-screen-w.bin: ") && why.contains("damaged"),
            "{why}"
        );
        assert!(good.is_earlier() && good.earlier.0.exists());
        store(&good.file, b"MOESCRD5").unwrap();
        assert!(!good.is_earlier());
        std::fs::remove_file(&good.file).unwrap();
        good.writable(1).unwrap();
        assert!(good.writable(u64::MAX / 2).unwrap_err().contains("free"));
        // A file where the directory should be.
        std::fs::write(dir.join("file"), b"x").unwrap();
        assert!(
            screen(dir.join("file/head-screen-x.bin"))
                .writable(1)
                .is_err()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_default_directory_is_the_cache_of_the_user() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(default_dir(p("/c"), p("/h")).unwrap(), Path::new("/c/moe"));
        for xdg in [p("c"), None] {
            let dir = default_dir(xdg, p("/h")).unwrap();
            assert_eq!(dir, Path::new("/h/.cache/moe"));
        }
        assert!(default_dir(None, None).is_err());
    }

    #[test]
    fn the_texts_are_there() {
        assert_eq!(TEXTS.len(), 16);
        assert!(TEXTS.iter().all(|t| t.len() > 2000));
    }
}
