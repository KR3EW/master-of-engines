//! The file of `--head-screen`: found, checked, and made on this machine from the checkpoint
//! alone if it is missing or damaged.
//!
//! The screen needs a rotation, and a good rotation needs final states of the model. The server
//! starts itself once more as a process of its own, which loads the model as usual without the
//! screen, reads the texts below in ordinary write passes, frees the device, computes the file
//! and ends. A second process keeps the admission of the device as it is: one load, one warm-up,
//! one admission per process. The texts are part of the evaluation corpus of this project (CC0).

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use moe_core::{Backend as _, PassOptions, Row, RowRequest};
use moe_tokenizer::{ChatRequest, Message, PromptFormat};
use moe_vk::head::SampleSpec;
use moe_vk::head::screen::{ScreenBasis, ScreenData};
use serde_json::json;

use crate::model::{self, AnyBackend, BackendArgs};

/// The hidden option of the second process.
pub const OPTION: &str = "--prepare-head-screen";

macro_rules! corpus {
    ($($file:literal),* $(,)?) => {
        &[$(include_str!(concat!("../../../eval/corpus/", $file))),*]
    };
}

/// German and English alike, prose as well as code, numbers and tables.
const TEXTS: &[&str] = corpus![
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
/// Tokens read of each text, in passes of eight rows.
const TOKENS: usize = 256;
const ROWS: usize = 8;

/// The tokens of the texts; every second one stands as an answer in a conversation.
fn sequences(tokenizer: &moe_tokenizer::Tekken) -> Result<Vec<Vec<u32>>, String> {
    let format = PromptFormat::new(tokenizer).map_err(|e| format!("prompt format: {e}"))?;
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
        .collect()
}

/// Final states of the model along `tokens`, in the passes the warm-up has admitted.
fn read(
    vk: &mut moe_vk::backend::VkBackend,
    conversation: u64,
    tokens: &[u32],
    states: &mut Vec<f32>,
) -> Result<(), String> {
    let options = PassOptions { mtp_context: true };
    vk.open(conversation).map_err(|e| e.to_string())?;
    for (pass, part) in tokens.as_chunks::<ROWS>().0.iter().enumerate() {
        let at = pass * ROWS;
        let rows: Vec<RowRequest> = part
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation,
                    position: (at + i) as u64,
                    parent: i.checked_sub(1).map(|p| p as u32),
                },
                token,
                logits: true,
            })
            .collect();
        let draws: Vec<_> = (0..ROWS)
            .map(|i| {
                Some(SampleSpec {
                    position: (at + i + 1) as u64,
                    ..SampleSpec::greedy()
                })
            })
            .collect();
        let (output, _) = vk
            .forward_draw(&rows, &options, &draws)
            .map_err(|e| e.to_string())?;
        for i in 0..ROWS {
            states.extend_from_slice(output.hidden(i));
        }
        vk.commit(&(0..ROWS as u32).collect::<Vec<_>>())
            .map_err(|e| e.to_string())?;
    }
    vk.close(conversation).map_err(|e| e.to_string())
}

/// Writes the file so that it is complete or absent.
fn store(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut name = file.as_os_str().to_owned();
    name.push(format!(".tmp{}", std::process::id()));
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
fn default_dir(xdg: Option<PathBuf>, home: Option<PathBuf>) -> Result<PathBuf, String> {
    // Relative values are to be ignored (XDG Base Directory Specification).
    xdg.filter(|d| d.is_absolute())
        .or_else(|| home.filter(|d| d.is_absolute()).map(|d| d.join(".cache")))
        .map(|d| d.join("moe"))
        .ok_or_else(|| "--head-screen: no home directory; name a directory".into())
}

/// The file of a checkpoint and a recipe.
pub struct Screen {
    file: PathBuf,
    key: moe_pack::Digest,
    recipe: moe_pack::Recipe,
}

/// Bytes of the file for the first supported model, a little more than it takes.
const FILE_BYTES: usize = 540_000_000;

/// Says that the program goes on without the screen, and why.
pub fn without(why: &str) {
    eprintln!(
        "{}",
        json!({"event": "head_screen_off", "reason": why,
            "message": "Going on without the file: the answers are the same, writing is slower."})
    );
}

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
        let key = moe_pack::Digest::of(
            format!("moe head-screen v1\n{}", source.canonical_text()).as_bytes(),
        );
        Ok(Screen {
            file: place.join(format!("head-screen-{}.bin", key.short())),
            key,
            recipe,
        })
    }

    /// Reads and checks the file: size, SHA-256, checkpoint and recipe. The matrix on the device
    /// is compared once more when it is loaded.
    pub fn open(&self) -> Result<Arc<ScreenData>, String> {
        let named = |e: String| format!("{}: {e}", self.file.display());
        let bytes = std::fs::read(&self.file).map_err(|e| named(e.to_string()))?;
        let screen = ScreenData::from_bytes(&bytes).map_err(|e| named(e.to_string()))?;
        if screen.key != self.key.0 {
            return Err(named("made from another checkpoint or recipe".into()));
        }
        Ok(Arc::new(screen))
    }

    /// The file, made in a second process if it is missing or does not pass the check.
    pub fn open_or_make(&self) -> Result<Arc<ScreenData>, String> {
        let clock = Instant::now();
        let why = if self.file.exists() {
            match self.open() {
                Ok(screen) => {
                    eprintln!(
                        "{}",
                        json!({"event": "head_screen", "file": self.file,
                            "seconds": clock.elapsed().as_secs_f64()})
                    );
                    return Ok(screen);
                }
                Err(e) => e,
            }
        } else {
            "first start with this checkpoint and recipe".into()
        };
        eprintln!(
            "{}",
            json!({"event": "head_screen_missing", "file": self.file,
                "key": self.key.to_string(), "reason": why,
                "message": "Making a file with which the server writes faster; the answers are the \
                    same without it. This start takes about four minutes longer, later ones do \
                    not. --head-screen off does without."})
        );
        self.writable()?;
        self.start()?;
        // A file that fails right after it was made is not made a second time.
        self.open()
    }

    /// Whether the directory takes a file of this size, found out before minutes go into it: a
    /// disk that stays full must not cost them at every start.
    fn writable(&self) -> Result<(), String> {
        let probe = self.file.with_extension("probe");
        store(&probe, &vec![0u8; FILE_BYTES])
            .and_then(|()| std::fs::remove_file(&probe))
            .map_err(|e| format!("{}: {e}", self.file.display()))
    }

    /// Starts the second process with the arguments of this one and waits for it. A stop of the
    /// device ends this one too: nothing may open it again. After any other failure the server
    /// goes on without the file.
    fn start(&self) -> Result<(), String> {
        let failed = |why: String| format!("{why}; {} was not made", self.file.display());
        let program = std::env::current_exe().map_err(|e| failed(e.to_string()))?;
        let mut child = std::process::Command::new(program)
            .args(std::env::args_os().skip(1))
            .arg(OPTION)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| failed(e.to_string()))?;
        // `wait` would close the standard input, which means the end of the server to the child.
        let hold = child.stdin.take();
        let status = child.wait().map_err(|e| failed(e.to_string()))?;
        drop(hold);
        if status.success() {
            Ok(())
        } else if let Some(code @ (2 | 3)) = status.code() {
            // A stop of the device or missing kernels: the caller tells them apart by the code.
            eprintln!(
                "moe: {}",
                failed(format!("the second process ended with {code}"))
            );
            std::process::exit(code)
        } else {
            Err(failed(format!("the second process ended with {status}")))
        }
    }

    /// The second process: `args` without the screen.
    pub fn make(&self, dir: &Path, args: &BackendArgs) -> Result<String, String> {
        // The server holds the other end of the standard input. When it is gone, nobody waits.
        let left = Arc::new(AtomicBool::new(false));
        let flag = left.clone();
        std::thread::spawn(move || {
            let _ = std::io::stdin().read(&mut [0u8]);
            flag.store(true, Ordering::Relaxed);
        });
        let wanted = || {
            if left.load(Ordering::Relaxed) {
                Err("the server has ended; nothing was made".to_owned())
            } else {
                Ok(())
            }
        };
        let clock = Instant::now();
        let loaded = model::load(dir, None, args)?;
        let AnyBackend::Vulkan(mut vk) = loaded.backend else {
            return Err("--head-screen needs the Vulkan backend".into());
        };
        let load_s = clock.elapsed().as_secs_f64();
        let mut states = Vec::new();
        for (i, tokens) in sequences(&loaded.tokenizer)?.iter().enumerate() {
            wanted()?;
            read(&mut vk, i as u64 + 1, tokens, &mut states)?;
        }
        // From here on the device is free for the server.
        drop(vk);
        let states_s = clock.elapsed().as_secs_f64() - load_s;
        wanted()?;
        let checkpoint = open_checkpoint(dir)?;
        let view = checkpoint
            .weight(&moe_format::TensorKey::OutputHead)
            .map_err(|e| e.to_string())?;
        let format = moe_pack::recipe_format(&checkpoint, &self.recipe, &view);
        let matrix = moe_vk::model::pack_recipe(&view, format, self.recipe.scale_search)
            .map_err(|e| e.to_string())?;
        let basis = ScreenBasis::fit(&matrix, &states).map_err(|e| e.to_string())?;
        let rotation_s = clock.elapsed().as_secs_f64() - load_s - states_s;
        wanted()?;
        let mut screen = ScreenData::build(&matrix, &basis).map_err(|e| e.to_string())?;
        screen.key = self.key.0;
        let wrong = screen.count_wrong_bounds(&matrix, &basis, &states, 3);
        if wrong > 0 {
            return Err(format!("{wrong} bounds do not hold; nothing was written"));
        }
        store(&self.file, &screen.to_bytes())
            .map_err(|e| format!("{}: {e}", self.file.display()))?;
        let seconds = clock.elapsed().as_secs_f64();
        eprintln!(
            "{}",
            json!({"event": "head_screen_made", "file": self.file,
                "states": states.len() / 3072, "load_s": load_s, "states_s": states_s,
                "rotation_s": rotation_s, "file_s": seconds - load_s - states_s - rotation_s,
                "seconds": seconds})
        );
        Ok(String::new())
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

    #[test]
    fn a_damaged_or_foreign_file_is_not_used() {
        let dir = std::env::temp_dir().join(format!("moe-screen-{}", std::process::id()));
        let screen = Screen {
            file: dir.join("head-screen-x.bin"),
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
    fn a_place_that_cannot_be_written_is_only_a_reason() {
        let dir = std::env::temp_dir().join(format!("moe-place-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("file"), b"x").unwrap();
        let screen = |file: PathBuf| Screen {
            file,
            key: moe_pack::Digest([5; 32]),
            recipe: moe_pack::Recipe::fast_v0(),
        };
        // A file where the directory should be: refused before a second process is started.
        let why = screen(dir.join("file/head-screen-x.bin")).open_or_make();
        assert!(why.unwrap_err().contains("head-screen-x.bin"));
        // The probe leaves nothing behind.
        screen(dir.join("new/head-screen-x.bin"))
            .writable()
            .unwrap();
        assert_eq!(std::fs::read_dir(dir.join("new")).unwrap().count(), 0);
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
