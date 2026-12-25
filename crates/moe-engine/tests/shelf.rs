//! The shelf on a real directory: what comes back is what was put there, a page is written
//! once, and nothing that went wrong on the disk is ever handed out.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use moe_engine::shelf::{Keep, Shelf, ShelfConfig, ShelfError};

const PAGE: usize = 16;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("moe-shelf-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn config(dir: &Path, keep: Keep) -> ShelfConfig {
    ShelfConfig {
        dir: dir.to_path_buf(),
        keep,
        max_bytes: 1 << 30,
        max_bytes_per_day: 1 << 40,
        page: PAGE,
        origin: "test".into(),
    }
}

fn mix(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn text(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n).map(|_| (mix(&mut s) % 1000) as u32).collect()
}

/// The rows a backend would have for a page: they depend on everything before.
fn rows(tokens: &[u32], page: usize) -> Vec<u32> {
    let mut s = tokens[..(page + 1) * PAGE]
        .iter()
        .fold(0x1234_5678_9ABC_DEF1u64, |s, t| {
            (s ^ u64::from(*t)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
        });
    (0..64).map(|_| mix(&mut s) as u32).collect()
}

fn state(tokens: &[u32]) -> Vec<u32> {
    let mut s = tokens.iter().fold(0x0F0F_1234_5678_9ABDu64, |s, t| {
        (s ^ u64::from(*t)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
    });
    (0..100).map(|_| mix(&mut s) as u32).collect()
}

/// Puts a conversation away; pages written.
fn put(shelf: &mut Shelf, tokens: &[u32]) -> Result<usize, ShelfError> {
    let point = shelf.point(tokens);
    shelf.hold(&point);
    let mut run = || {
        let mut new = 0;
        for (i, name) in point.pages.iter().enumerate() {
            new += usize::from(shelf.put_page(name, &rows(tokens, i))?);
        }
        shelf.put_point(&point, &state(tokens))?;
        Ok(new)
    };
    let result = run();
    shelf.release(&point.name);
    result
}

/// Takes the longest beginning back and checks every word; its length.
fn take(shelf: &mut Shelf, prompt: &[u32]) -> Option<Result<usize, ShelfError>> {
    let point = shelf.best(prompt, prompt.len())?;
    let run = |shelf: &mut Shelf| {
        for (i, name) in point.pages.iter().enumerate() {
            assert_eq!(shelf.page(name)?, rows(prompt, i));
        }
        assert_eq!(shelf.state(&point.name)?, state(&prompt[..point.len]));
        Ok(point.len)
    };
    Some(run(shelf))
}

fn records(dir: &Path) -> Vec<PathBuf> {
    let mut list: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy().into_owned();
            n.starts_with("p-") || n.starts_with("s-")
        })
        .collect();
    list.sort();
    list
}

#[test]
fn a_longer_conversation_writes_only_its_new_pages() {
    let dir = Dir::new("new-pages");
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    let long = text(1, 200);
    assert_eq!(put(&mut s, &long[..100]).unwrap(), 6);
    assert_eq!(put(&mut s, &long[..100]).unwrap(), 0);
    assert_eq!(put(&mut s, &long).unwrap(), 6);
    let mut other = long[..64].to_vec();
    other.extend(text(2, 40));
    assert_eq!(put(&mut s, &other).unwrap(), 2);
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 200);
    assert_eq!(take(&mut s, &long[..150]).unwrap().unwrap(), 100);
    assert_eq!(take(&mut s, &other).unwrap().unwrap(), 104);
    assert!(take(&mut s, &text(3, 300)).is_none());
    assert!(take(&mut s, &long[..99]).is_none());
}

#[test]
fn files_outlive_the_process_only_if_asked_to() {
    let dir = Dir::new("restart");
    let long = text(1, 200);
    for keep in [Keep::Run, Keep::Restarts] {
        let mut s = Shelf::open(config(&dir.0, keep)).unwrap();
        put(&mut s, &long).unwrap();
        assert!(Shelf::open(config(&dir.0, keep)).is_err(), "in use");
        let bytes = s.bytes();
        drop(s);
        let mut s = Shelf::open(config(&dir.0, keep)).unwrap();
        if keep == Keep::Run {
            assert!(s.is_empty() && s.bytes() == 0 && records(&dir.0).is_empty());
        } else {
            assert_eq!(s.bytes(), bytes);
            assert_eq!(take(&mut s, &long).unwrap().unwrap(), 200);
        }
    }
    // Other kernels or another model: not used.
    let other = ShelfConfig {
        origin: "other".into(),
        ..config(&dir.0, Keep::Restarts)
    };
    let s = Shelf::open(other).unwrap();
    assert!(s.best(&long, 200).is_none());
    drop(s);
    // Back to files for one run: the key must not stay.
    assert!(dir.0.join("shelf.key").exists());
    drop(Shelf::open(config(&dir.0, Keep::Run)).unwrap());
    assert!(!dir.0.join("shelf.key").exists());
}

#[cfg(unix)]
#[test]
fn nobody_else_can_read_and_the_text_is_not_in_the_files() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = Dir::new("private");
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let tokens = vec![0x4142_4344u32; 64];
    let point = s.point(&tokens);
    for name in &point.pages {
        s.put_page(name, &tokens).unwrap();
    }
    s.put_point(&point, &tokens).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir.0), 0o700);
    assert_eq!(mode(&dir.0.join("shelf.key")), 0o600);
    for file in records(&dir.0) {
        assert_eq!(mode(&file), 0o600);
        let bytes = fs::read(&file).unwrap();
        assert!(!bytes.windows(4).any(|w| w == b"DCBA"), "plain text");
    }
    drop(s);
    assert!(Shelf::check_dir(&config(&dir.0, Keep::Run)).is_ok());
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Shelf::open(config(&dir.0, Keep::Restarts)).is_err());
    assert!(Shelf::check_dir(&config(&dir.0, Keep::Run)).is_err());
}

#[test]
fn a_damaged_record_is_never_handed_out() {
    let dir = Dir::new("damage");
    let long = text(1, 100);
    let mut seed = 5;
    for round in 0..60 {
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        s.drop_loose_pages();
        put(&mut s, &long).unwrap();
        let files = records(&dir.0);
        assert_eq!(files.len(), 7);
        let file = &files[(mix(&mut seed) % 7) as usize];
        let mut bytes = fs::read(file).unwrap();
        match round % 4 {
            0 => {
                let at = (mix(&mut seed) % bytes.len() as u64) as usize;
                bytes[at] ^= 1 << (mix(&mut seed) % 8);
                fs::write(file, &bytes).unwrap();
            }
            1 => {
                bytes.truncate((mix(&mut seed) % bytes.len() as u64) as usize);
                fs::write(file, &bytes).unwrap();
            }
            2 => fs::remove_file(file).unwrap(),
            _ => {
                // The content of another record under this name.
                let other = files.iter().find(|f| *f != file).unwrap();
                fs::copy(other, file).unwrap();
            }
        }
        // Now, or after a restart.
        if round % 8 >= 4 {
            drop(s);
            s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        }
        match take(&mut s, &long) {
            None => {}
            Some(result) => assert!(result.is_err(), "round {round}"),
        }
        // It is gone, and can be written again.
        assert!(s.best(&long, 100).is_none(), "round {round}");
        put(&mut s, &long).unwrap();
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
    }
}

#[test]
fn a_write_that_was_cut_off_leaves_nothing_to_trust() {
    let dir = Dir::new("cut");
    let long = text(1, 100);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let point = s.point(&long);
    // The process ended after some pages and in the middle of the next.
    for (i, page) in point.pages.iter().take(3).enumerate() {
        s.put_page(page, &rows(&long, i)).unwrap();
    }
    drop(s);
    let whole = records(&dir.0);
    assert_eq!(whole.len(), 3);
    let half = whole[0].with_file_name(format!("p-{}.tmp", "ab".repeat(32)));
    fs::write(&half, b"moeshlf1 and then nothing").unwrap();
    let foreign = dir.0.join("letter.txt");
    fs::write(&foreign, b"not ours").unwrap();
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert!(!half.exists() && foreign.exists());
    assert!(s.is_empty() && s.best(&long, 100).is_none());
    assert_eq!(s.bytes(), 0, "pages without a state go");
    assert!(s.put_point(&point, &state(&long)).is_err(), "pages missing");
    assert_eq!(put(&mut s, &long).unwrap(), 6);
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

#[cfg(unix)]
#[test]
fn a_disk_that_refuses_is_an_answer() {
    let dir = Dir::new("refuse");
    let long = text(1, 100);
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    put(&mut s, &long[..50]).unwrap();
    // A directory in the place of the temporary file: neither created nor removed.
    let point = s.point(&long);
    let hex: String = point.pages[4].iter().map(|b| format!("{b:02x}")).collect();
    let blocked = dir.0.join(format!("p-{hex}.tmp"));
    fs::create_dir(&blocked).unwrap();
    let before = s.bytes();
    s.put_page(&point.pages[3], &rows(&long, 3)).unwrap();
    assert!(matches!(
        s.put_page(&point.pages[4], &rows(&long, 4)),
        Err(ShelfError::Io(_))
    ));
    assert!(!s.has_page(&point.pages[4]) && s.bytes() > before);
    // What was there still is, and it goes on when the disk does.
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 50);
    fs::remove_dir(&blocked).unwrap();
    put(&mut s, &long).unwrap();
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

#[test]
fn the_limits_hold_and_the_oldest_goes_first() {
    let dir = Dir::new("limits");
    let mut limits = config(&dir.0, Keep::Run);
    limits.max_bytes = 20_000;
    let mut s = Shelf::open(limits.clone()).unwrap();
    let chats: Vec<Vec<u32>> = (0..12).map(|i| text(10 + i, 100)).collect();
    for c in &chats {
        put(&mut s, c).unwrap();
        assert!(s.bytes() <= 20_000);
        // The first one is used all the time.
        assert_eq!(take(&mut s, &chats[0]).unwrap().unwrap(), 100);
        let disk: u64 = records(&dir.0)
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum();
        assert_eq!(disk, s.bytes());
    }
    assert!(s.best(&chats[1], 100).is_none());
    assert_eq!(take(&mut s, &chats[11]).unwrap().unwrap(), 100);
    drop(s);
    limits.max_bytes_per_day = 5_000;
    fs::remove_file(dir.0.join("written-today")).unwrap();
    let mut s = Shelf::open(limits.clone()).unwrap();
    let mut refused = 0;
    for c in &chats {
        refused += usize::from(matches!(put(&mut s, c), Err(ShelfError::Limit)));
    }
    assert!(refused >= 8 && s.written_today() <= 5_000);
    let written = s.written_today();
    drop(s);
    // A restart does not begin a new day.
    let s = Shelf::open(limits).unwrap();
    assert_eq!(s.written_today(), written);
}

/// After a change of the driver, say. What cannot be used makes room first, whatever its age, but
/// not before room is needed: somebody may go back.
#[test]
fn records_of_another_origin_stay_until_room_is_needed_and_go_first() {
    let dir = Dir::new("origin");
    let (ours, theirs) = (text(1, 100), text(2, 100));
    let of = |origin: &str, max_bytes: u64| ShelfConfig {
        origin: origin.into(),
        max_bytes,
        ..config(&dir.0, Keep::Restarts)
    };
    let plenty = 1 << 30;
    let mut s = Shelf::open(of("old driver", plenty)).unwrap();
    put(&mut s, &ours).unwrap();
    let one = s.bytes();
    drop(s);
    // Those of the other origin are younger.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut s = Shelf::open(of("new driver", plenty)).unwrap();
    assert!(s.best(&ours, 100).is_none());
    put(&mut s, &theirs).unwrap();
    // The same text again, under its own name.
    assert_eq!(put(&mut s, &ours).unwrap(), 6);
    drop(s);
    // Back again: nothing was lost.
    let mut s = Shelf::open(of("old driver", plenty)).unwrap();
    assert_eq!(s.bytes(), 3 * one);
    assert_eq!(take(&mut s, &ours).unwrap().unwrap(), 100);
    assert!(s.best(&theirs, 100).is_none());
    drop(s);
    // Room for two: a new one takes the place of theirs, not of the oldest, which is ours.
    let mut s = Shelf::open(of("old driver", 2 * one)).unwrap();
    assert_eq!(s.bytes(), 2 * one, "one of theirs went at the start");
    let new = text(3, 100);
    put(&mut s, &new).unwrap();
    for tokens in [&ours, &new] {
        assert_eq!(take(&mut s, tokens).unwrap().unwrap(), 100);
    }
    // None of theirs is left; now the oldest goes.
    put(&mut s, &text(4, 100)).unwrap();
    assert!(s.best(&ours, 100).is_none());
    assert_eq!(take(&mut s, &new).unwrap().unwrap(), 100);
}

/// What the documentation says about getting rid of the files.
#[test]
fn an_emptied_directory_is_a_new_one() {
    let dir = Dir::new("emptied");
    let long = text(1, 100);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    put(&mut s, &long).unwrap();
    drop(s);
    let key = fs::read(dir.0.join("shelf.key")).unwrap();
    for file in fs::read_dir(&dir.0).unwrap() {
        fs::remove_file(file.unwrap().path()).unwrap();
    }
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert!(s.is_empty() && s.bytes() == 0 && s.best(&long, 100).is_none());
    assert_ne!(fs::read(dir.0.join("shelf.key")).unwrap(), key);
    put(&mut s, &long).unwrap();
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

#[test]
fn what_is_being_read_stays_while_others_are_written() {
    let dir = Dir::new("held");
    let mut limits = config(&dir.0, Keep::Run);
    limits.max_bytes = 8_000;
    let mut s = Shelf::open(limits).unwrap();
    let first = text(1, 100);
    put(&mut s, &first).unwrap();
    let point = s.best(&first, 100).unwrap();
    s.hold(&point);
    for i in 0..5 {
        put(&mut s, &text(20 + i, 100)).unwrap();
    }
    assert_eq!(take(&mut s, &first).unwrap().unwrap(), 100);
    s.release(&point.name);
    for i in 0..5 {
        put(&mut s, &text(30 + i, 100)).unwrap();
    }
    assert!(s.best(&first, 100).is_none());
}

#[test]
fn random_use_gives_back_what_was_put() {
    for seed in 1..=20u64 {
        let dir = Dir::new(&format!("random-{seed}"));
        let mut limits = config(&dir.0, Keep::Restarts);
        limits.max_bytes = 40_000 + seed * 3_000;
        let mut s = Shelf::open(limits.clone()).unwrap();
        let mut rng = seed * 77;
        let mut chats: Vec<Vec<u32>> = vec![text(seed, 40)];
        let mut longest: HashMap<usize, usize> = HashMap::new();
        for _ in 0..200 {
            let c = (mix(&mut rng) % chats.len() as u64) as usize;
            match mix(&mut rng) % 10 {
                0 => {
                    // A new chat, often with a common beginning.
                    let cut = (mix(&mut rng) % (chats[c].len() as u64 + 1)) as usize;
                    let mut new = chats[c][..cut].to_vec();
                    new.extend(text(mix(&mut rng), 20));
                    chats.push(new);
                }
                1..=4 => {
                    let n = (mix(&mut rng) % 40) as usize;
                    let more = text(mix(&mut rng), n);
                    chats[c].extend(more);
                    put(&mut s, &chats[c]).unwrap();
                    longest.insert(c, chats[c].len());
                    assert_eq!(take(&mut s, &chats[c]).unwrap().unwrap(), chats[c].len());
                }
                5 => {
                    drop(s);
                    s = Shelf::open(limits.clone()).unwrap();
                }
                _ => {
                    if let Some(got) = take(&mut s, &chats[c]) {
                        assert!(got.unwrap() <= chats[c].len());
                    }
                }
            }
            assert!(s.bytes() <= limits.max_bytes);
        }
        assert!(!longest.is_empty());
    }
}
