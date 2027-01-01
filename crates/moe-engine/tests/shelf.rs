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
        keep_free: 0,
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
            ["p-", "s-", "h-"].iter().any(|kind| n.starts_with(kind))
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
        assert_eq!(files.len(), 8, "six pages, the state and its head");
        let file = &files[(mix(&mut seed) % 8) as usize];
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
        // While the shelf is open nothing is read from a head.
        let head = file.file_name().unwrap().to_string_lossy();
        let head = head.starts_with("h-");
        if head && round % 8 < 4 {
            assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
            continue;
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

/// The file system belongs to others too. What is there stays, and nothing is counted as written.
#[cfg(unix)]
#[test]
fn a_disk_that_others_filled_is_not_filled_further() {
    let dir = Dir::new("free");
    let mut limits = config(&dir.0, Keep::Restarts);
    // More than nothing is free here, and no disk has so much.
    limits.keep_free = 1;
    let (one, two) = (text(1, 100), text(2, 100));
    let mut s = Shelf::open(limits.clone()).unwrap();
    put(&mut s, &one).unwrap();
    let (there, day) = (s.bytes(), s.written_today());
    drop(s);
    limits.keep_free = 1 << 62;
    let mut s = Shelf::open(limits.clone()).unwrap();
    assert!(matches!(put(&mut s, &two), Err(ShelfError::Full)));
    s.drop_loose_pages();
    assert_eq!((s.bytes(), s.written_today()), (there, day));
    assert_eq!(take(&mut s, &one).unwrap().unwrap(), 100);
    drop(s);
    // There is room again.
    limits.keep_free = 1;
    let mut s = Shelf::open(limits).unwrap();
    put(&mut s, &two).unwrap();
    assert_eq!(take(&mut s, &two).unwrap().unwrap(), 100);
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
                    if mix(&mut rng).is_multiple_of(2) {
                        let point = s.point(&chats[c]);
                        s.drop_superseded(&point, &chats[c]);
                    }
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

/// The same with heads that cannot be read at one start and can at the next: whatever goes for
/// whatever reason, what is there is counted, and what comes back is right.
#[cfg(unix)]
#[test]
fn random_use_with_heads_that_cannot_be_read_for_a_while() {
    let (mut unread, mut came_back) = (0, 0);
    for seed in 1..=20u64 {
        let dir = Dir::new(&format!("random-unread-{seed}"));
        let mut limits = config(&dir.0, Keep::Restarts);
        limits.max_bytes = 30_000 + seed * 3_000;
        let mut s = Shelf::open(limits.clone()).unwrap();
        let mut rng = seed * 79;
        let mut chats: Vec<Vec<u32>> = (0..8).map(|i| text(seed * 100 + i, 60)).collect();
        let mut away: Vec<Unreadable> = Vec::new();
        for _ in 0..200 {
            let c = (mix(&mut rng) % 8) as usize;
            match mix(&mut rng) % 8 {
                0 => {
                    drop(s);
                    for head in away.drain(..) {
                        // Its space was needed, or it was written again.
                        let link = fs::symlink_metadata(&head.0).is_ok_and(|m| m.is_symlink());
                        came_back += usize::from(link);
                        match link {
                            true => head.readable_again(),
                            false => fs::remove_file(head.0.with_extension("away")).unwrap(),
                        }
                    }
                    for file in records(&dir.0) {
                        let name = file.file_name().unwrap().to_string_lossy();
                        if name.starts_with("h-") && mix(&mut rng).is_multiple_of(4) {
                            away.push(Unreadable::new(&file));
                        }
                    }
                    s = Shelf::open(limits.clone()).unwrap();
                    assert!(s.unread() <= away.len());
                    unread += s.unread();
                }
                1..=3 => {
                    let n = (mix(&mut rng) % 40) as usize;
                    let more = text(mix(&mut rng), n);
                    chats[c].extend(more);
                    put(&mut s, &chats[c]).unwrap();
                    let point = s.point(&chats[c]);
                    s.drop_superseded(&point, &chats[c]);
                    assert_eq!(take(&mut s, &chats[c]).unwrap().unwrap(), chats[c].len());
                }
                4 => s.drop_loose_pages(),
                _ => {
                    if let Some(got) = take(&mut s, &chats[c]) {
                        assert!(got.unwrap() <= chats[c].len());
                    }
                }
            }
            assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
            assert!(s.bytes() <= limits.max_bytes);
        }
    }
    assert!(unread > 50 && came_back > 20, "{unread} {came_back}");
}

/// A conversation leaves one state per turn. Those a client can hardly go back to make room.
#[test]
fn a_growing_conversation_keeps_few_states_and_can_still_go_back() {
    let dir = Dir::new("superseded");
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let long = text(1, 4000);
    let turn = |n: usize| 100 + 39 * n;
    for n in 0..100 {
        let now = &long[..turn(n)];
        put(&mut s, now).unwrap();
        let point = s.point(now);
        s.drop_superseded(&point, now);
        assert!(s.len() <= 9, "{} states after {n} turns", s.len());
        assert_eq!(take(&mut s, now).unwrap().unwrap(), turn(n));
        if n > 0 {
            // The last turn taken back.
            let before = turn(n - 1);
            assert_eq!(take(&mut s, &long[..before + 5]).unwrap().unwrap(), before);
        }
        // Farther back at least about half of what was read is found.
        for at in (400..turn(n)).step_by(500) {
            let found = take(&mut s, &long[..at]).map_or(0, |r| r.unwrap());
            assert!(3 * found + 200 >= at, "{found} of {at} after {n} turns");
        }
    }
    let files = records(&dir.0).len();
    assert_eq!(files, turn(99) / PAGE + 2 * s.len());
    // Nothing but the count of the files changes over a restart.
    let states = s.len();
    drop(s);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!((s.len(), records(&dir.0).len()), (states, files));
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), turn(99));
}

/// Two conversations that differ only behind their last whole page have the same pages. Neither
/// is the beginning of the other.
#[test]
fn a_state_of_another_conversation_is_not_superseded() {
    let dir = Dir::new("siblings");
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    let mine = text(1, 300);
    let mut others = Vec::new();
    for (i, len) in [100, 104, 108].into_iter().enumerate() {
        let mut other = mine[..96].to_vec();
        other.extend(text(50 + i as u64, len - 96));
        put(&mut s, &other).unwrap();
        others.push(other);
    }
    for len in [98, 150, 200, 250, 300] {
        put(&mut s, &mine[..len]).unwrap();
        let point = s.point(&mine[..len]);
        s.drop_superseded(&point, &mine[..len]);
    }
    for other in &others {
        assert_eq!(take(&mut s, other).unwrap().unwrap(), other.len());
    }
    assert_eq!(take(&mut s, &mine).unwrap().unwrap(), 300);
    // What is being read or written stays, however old it is.
    let old = s.best(&mine, 250).unwrap();
    s.hold(&old);
    let more: Vec<u32> = [mine.clone(), text(9, 200)].concat();
    for len in [400, 450, 500] {
        put(&mut s, &more[..len]).unwrap();
        let point = s.point(&more[..len]);
        s.drop_superseded(&point, &more[..len]);
    }
    assert_eq!(take(&mut s, &more[..old.len]).unwrap().unwrap(), old.len);
    s.release(&old.name);
}

/// The process ended between a state and its head, or a file is not the one its head means.
#[test]
fn a_state_counts_only_with_the_head_that_was_written_for_it() {
    let dir = Dir::new("heads");
    let long = text(1, 100);
    let of = |kind: &str| {
        let files = records(&dir.0);
        let is = |p: &&PathBuf| {
            let name = p.file_name().unwrap().to_string_lossy();
            name.starts_with(kind)
        };
        files.iter().find(is).cloned()
    };
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    put(&mut s, &long).unwrap();
    let (state_file, head_file) = (of("s-").unwrap(), of("h-").unwrap());
    drop(s);
    for lost in [&head_file, &state_file] {
        fs::remove_file(lost).unwrap();
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        assert!(s.is_empty() && s.bytes() == 0 && records(&dir.0).is_empty());
        put(&mut s, &long).unwrap();
    }
    // The same state written twice: the first file opens under this name and has the right
    // length, but the head was written for the second.
    let first = fs::read(&state_file).unwrap();
    fs::remove_file(&head_file).unwrap();
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    put(&mut s, &long).unwrap();
    fs::write(&state_file, &first).unwrap();
    assert!(take(&mut s, &long).unwrap().is_err());
    assert!(s.best(&long, 100).is_none());
    put(&mut s, &long).unwrap();
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

/// Opening reads heads, not states: those of a large model have more than 30 MB each.
#[test]
fn opening_does_not_read_the_states() {
    let dir = Dir::new("opening");
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let long = text(1, 200);
    for len in (50..200).step_by(25) {
        let point = s.point(&long[..len]);
        for (i, name) in point.pages.iter().enumerate() {
            s.put_page(name, &rows(&long, i)).unwrap();
        }
        s.put_point(&point, &vec![7; 50_000]).unwrap();
    }
    let bytes = s.bytes();
    drop(s);
    let s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!((s.len(), s.bytes()), (6, bytes));
    assert!(s.traffic().read < 10_000, "{} bytes read", s.traffic().read);
}

/// The one before may still be ending: its directory is waited for a moment, not for ever.
#[test]
fn a_directory_that_is_just_being_left_is_waited_for() {
    let dir = Dir::new("lock");
    let first = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let begun = std::time::Instant::now();
    let Err(e) = Shelf::open(config(&dir.0, Keep::Restarts)) else {
        panic!("two at a time");
    };
    assert!(e.to_string().contains("used by another process"), "{e}");
    assert!(begun.elapsed().as_secs() < 20);
    let leaves = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        drop(first);
    });
    Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    leaves.join().unwrap();
}

/// What was written today is known whatever happens while the count is written: it is written over
/// the one before and the file is never emptied first, so a full disk or a kill leaves a count.
#[test]
fn the_count_of_the_day_is_never_gone() {
    let dir = Dir::new("count");
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    put(&mut s, &text(1, 100)).unwrap();
    let before = s.written_today();
    drop(s);
    // What stands behind the count goes with it if the file is emptied.
    let count = dir.0.join("written-today");
    let behind = "x".repeat(100);
    let line = fs::read_to_string(&count).unwrap();
    fs::write(&count, format!("{line}{behind}")).unwrap();
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    assert_eq!(s.written_today(), before);
    put(&mut s, &text(2, 100)).unwrap();
    let written = s.written_today();
    assert!(written > before);
    drop(s);
    assert!(fs::read_to_string(&count).unwrap().ends_with(&behind));
    let s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    assert_eq!(s.written_today(), written);
}

/// A conversation that never fits is not begun: before, all others went for it, and then it went
/// itself.
#[test]
fn one_that_does_not_fit_takes_nothing_from_the_others() {
    let dir = Dir::new("too-large");
    let mut limits = config(&dir.0, Keep::Run);
    limits.max_bytes = 20_000;
    let mut s = Shelf::open(limits).unwrap();
    let small: Vec<Vec<u32>> = (0..4).map(|i| text(10 + i, 100)).collect();
    for c in &small {
        put(&mut s, c).unwrap();
    }
    let written = s.written_today();
    // Its pages alone are more than there may be.
    let huge = text(1, 100 * PAGE);
    assert!(matches!(put(&mut s, &huge), Err(ShelfError::Limit)));
    for c in &small {
        assert_eq!(take(&mut s, c).unwrap().unwrap(), 100);
    }
    assert_eq!(s.written_today(), written, "bytes for nothing");
}

/// The same for what is left of the day: it is kept for one that will be whole.
#[test]
fn what_is_left_of_the_day_is_not_spent_on_half_a_conversation() {
    let dir = Dir::new("day-left");
    let mut limits = config(&dir.0, Keep::Run);
    limits.max_bytes_per_day = 15_000;
    let mut s = Shelf::open(limits).unwrap();
    let small = text(2, 100);
    put(&mut s, &small[..50]).unwrap();
    let written = s.written_today();
    let long = text(1, 100 * PAGE);
    assert!(matches!(put(&mut s, &long), Err(ShelfError::Limit)));
    assert_eq!(s.written_today(), written, "bytes for nothing");
    put(&mut s, &small).unwrap();
    assert_eq!(take(&mut s, &small).unwrap().unwrap(), 100);
    // Only what is missing counts.
    let begun: Vec<u32> = [&small[..], &text(3, 20 * PAGE)[..]].concat();
    put(&mut s, &begun).unwrap();
}

/// The process ended while the key was made: there is no key yet, and nothing it could open.
#[test]
fn a_key_that_was_never_written_is_made_again() {
    let dir = Dir::new("no-key");
    drop(Shelf::open(config(&dir.0, Keep::Restarts)).unwrap());
    let key = dir.0.join("shelf.key");
    fs::write(&key, b"").unwrap();
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!(fs::read(&key).unwrap().len(), 32);
    let long = text(1, 100);
    put(&mut s, &long).unwrap();
    drop(s);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
    drop(s);
    // One that was changed is somebody's to look at.
    fs::write(&key, b"short").unwrap();
    assert!(Shelf::open(config(&dir.0, Keep::Restarts)).is_err());
}

/// What the documentation says about a directory that is used with the other setting: whichever
/// way, what was there is gone, and no key opens it later.
#[test]
fn the_other_setting_removes_what_was_there_either_way() {
    for (before, after) in [(Keep::Restarts, Keep::Run), (Keep::Run, Keep::Restarts)] {
        let dir = Dir::new(&format!("other-{before:?}"));
        let key = dir.0.join("shelf.key");
        let long = text(1, 200);
        let mut s = Shelf::open(config(&dir.0, before)).unwrap();
        put(&mut s, &long).unwrap();
        drop(s);
        assert!(!records(&dir.0).is_empty(), "{before:?} left nothing");
        let old = fs::read(&key).ok();
        assert_eq!(old.is_some(), before == Keep::Restarts);

        let s = Shelf::open(config(&dir.0, after)).unwrap();
        assert!(s.is_empty() && s.bytes() == 0 && s.best(&long, 200).is_none());
        assert!(records(&dir.0).is_empty(), "{before:?} to {after:?}");
        assert_eq!(key.exists(), after == Keep::Restarts);
        drop(s);

        // Going back does not bring it back.
        let s = Shelf::open(config(&dir.0, before)).unwrap();
        assert!(s.is_empty() && s.best(&long, 200).is_none());
        assert!(old.is_none() || fs::read(&key).ok() != old);
    }
}

/// In a container the server has the same number at every start.
#[test]
fn a_probe_left_behind_does_not_stop_the_next_start() {
    let dir = Dir::new("probe");
    let config = config(&dir.0, Keep::Run);
    Shelf::check_dir(&config).unwrap();
    let probe = dir.0.join(format!("probe-{}", std::process::id()));
    fs::write(&probe, b"").unwrap();
    Shelf::check_dir(&config).unwrap();
    assert!(!probe.exists());
}

/// After a power cut the files written last have their names and not all of their bytes. The state
/// before them is whole and is what the conversation goes on from.
#[test]
fn pages_cut_short_by_a_power_cut_leave_the_state_before() {
    for left in [0, 100] {
        let dir = Dir::new(&format!("power-{left}"));
        let long = text(1, 200);
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        put(&mut s, &long[..100]).unwrap();
        put(&mut s, &long).unwrap();
        let last = s.point(&long).pages[11];
        drop(s);
        let hex: String = last.iter().map(|b| format!("{b:02x}")).collect();
        let file = fs::OpenOptions::new()
            .write(true)
            .open(dir.0.join(format!("p-{hex}")))
            .unwrap();
        file.set_len(left).unwrap();
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100, "{left}");
        // Only the lost one is written again.
        assert_eq!(put(&mut s, &long).unwrap(), 1, "{left}");
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 200);
    }
}

/// A file that cannot be read now, because the process has too many open, say, is not a damaged
/// one: it stays for the next time.
#[test]
fn what_cannot_be_read_now_is_not_thrown_away() {
    let dir = Dir::new("not-now");
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    let long = text(1, 100);
    put(&mut s, &long).unwrap();
    for file in records(&dir.0) {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("h-") {
            continue;
        }
        // Something that opens and does not read.
        let away = dir.0.join("away");
        fs::rename(&file, &away).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(take(&mut s, &long).unwrap().is_err(), "{name}");
        fs::remove_dir(&file).unwrap();
        fs::rename(&away, &file).unwrap();
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100, "{name}");
    }
}

/// Something in the place of a file that is there and cannot be read: a link to itself. Gives the
/// file back at the end.
#[cfg(unix)]
struct Unreadable(PathBuf);

#[cfg(unix)]
impl Unreadable {
    fn new(file: &Path) -> Unreadable {
        fs::rename(file, file.with_extension("away")).unwrap();
        std::os::unix::fs::symlink(file, file).unwrap();
        assert!(fs::read(file).is_err() && fs::symlink_metadata(file).is_ok());
        Unreadable(file.to_path_buf())
    }
    fn there(&self) -> bool {
        fs::symlink_metadata(&self.0).is_ok()
    }
    fn readable_again(self) {
        fs::rename(self.0.with_extension("away"), &self.0).unwrap();
    }
}

#[cfg(unix)]
fn bytes_on_disk(dir: &Path) -> u64 {
    let there = records(dir).into_iter().filter(|p| p.extension().is_none());
    there.map(|p| fs::symlink_metadata(p).unwrap().len()).sum()
}

#[cfg(unix)]
fn head_of(shelf: &Shelf, dir: &Path, tokens: &[u32]) -> PathBuf {
    let name = shelf.point(tokens).name;
    let hex: String = name.iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("h-{hex}"))
}

/// The same while the shelf is opened. What belongs to a head is not known then, so all pages stay
/// with it, and all of it counts.
#[cfg(unix)]
#[test]
fn what_cannot_be_read_at_the_start_is_there_the_next_time() {
    let dir = Dir::new("not-at-start");
    let open = || Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    let (long, other, new) = (text(1, 100), text(2, 100), text(3, 100));
    let mut s = open();
    put(&mut s, &long).unwrap();
    put(&mut s, &other).unwrap();
    let head = head_of(&s, &dir.0, &long);
    drop(s);
    let files = records(&dir.0).len();
    let head = Unreadable::new(&head);
    // More than one start.
    for _ in 0..2 {
        let mut s = open();
        assert!(head.there(), "it was thrown away");
        assert!(s.best(&long, 100).is_none(), "it is not used");
        assert_eq!((s.len(), s.unread()), (1, 1));
        assert_eq!(take(&mut s, &other).unwrap().unwrap(), 100);
        assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
        // What a failed write calls for.
        s.drop_loose_pages();
        assert!(head.there());
        assert_eq!(records(&dir.0).len(), files + 1, "and what was put away");
    }
    let mut s = open();
    put(&mut s, &new).unwrap();
    assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
    drop(s);
    head.readable_again();
    let mut s = open();
    assert_eq!((s.len(), s.unread()), (3, 0));
    for tokens in [&long, &other, &new] {
        assert_eq!(take(&mut s, tokens).unwrap().unwrap(), 100);
    }
    assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
}

/// What could not be read takes no space from what can be used: when space is needed it goes first,
/// and nothing of it is left.
#[cfg(unix)]
#[test]
fn what_could_not_be_read_makes_room_before_what_is_used() {
    let dir = Dir::new("unread-room");
    let mut limits = config(&dir.0, Keep::Restarts);
    let mut s = Shelf::open(limits.clone()).unwrap();
    let chats: Vec<Vec<u32>> = (1..4).map(|i| text(i, 100)).collect();
    put(&mut s, &chats[0]).unwrap();
    let one = s.bytes();
    put(&mut s, &chats[1]).unwrap();
    // The younger one.
    let head = Unreadable::new(&head_of(&s, &dir.0, &chats[1]));
    drop(s);
    limits.max_bytes = 2 * one;
    let mut s = Shelf::open(limits).unwrap();
    assert!(head.there() && s.unread() == 1);
    put(&mut s, &chats[2]).unwrap();
    for i in [0, 2] {
        assert_eq!(take(&mut s, &chats[i]).unwrap().unwrap(), 100, "{i}");
    }
    assert!(!head.there() && s.unread() == 0);
    assert_eq!((s.bytes(), bytes_on_disk(&dir.0)), (2 * one, 2 * one));
}

/// The conversation was read again from its text and is written again.
#[cfg(unix)]
#[test]
fn what_could_not_be_read_can_be_written_again() {
    let dir = Dir::new("unread-again");
    let long = text(1, 100);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    put(&mut s, &long).unwrap();
    let _head = Unreadable::new(&head_of(&s, &dir.0, &long));
    drop(s);
    for _ in 0..2 {
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        assert_eq!(put(&mut s, &long).unwrap(), 0, "the pages are there");
        assert_eq!(s.unread(), 0);
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
        assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
    }
}

/// A head whose state is gone is of no use, whether or not it can be read. And what cannot be
/// removed still takes its space.
#[cfg(unix)]
#[test]
fn what_cannot_be_removed_is_counted() {
    let dir = Dir::new("stuck");
    let long = text(1, 100);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    put(&mut s, &long).unwrap();
    drop(s);
    // A directory can be neither read nor removed like a file.
    let stuck = dir.0.join(format!("h-{}", "ab".repeat(32)));
    fs::create_dir(&stuck).unwrap();
    fs::write(stuck.join("x"), b"x").unwrap();
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert!(stuck.exists() && s.unread() == 0);
    assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

/// Its user went on while a conversation was written. The pages that are there already stay for the
/// next time, also when another conversation is written in between.
#[test]
fn what_is_left_of_an_interrupted_conversation_is_not_written_again() {
    let dir = Dir::new("interrupted");
    let mut s = Shelf::open(config(&dir.0, Keep::Run)).unwrap();
    let long = text(1, 100);
    let point = s.point(&long);
    s.hold(&point);
    for (i, page) in point.pages.iter().take(4).enumerate() {
        s.put_page(page, &rows(&long, i)).unwrap();
    }
    s.release(&point.name);
    let other = text(2, 200);
    for len in [50, 100, 150, 200] {
        put(&mut s, &other[..len]).unwrap();
        let point = s.point(&other[..len]);
        s.drop_superseded(&point, &other[..len]);
    }
    assert_eq!(put(&mut s, &long).unwrap(), 2);
    assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
}

/// Written again, but the disk takes nothing more today. What could not be read is then
/// all there is of the conversation, and the next start could read it.
#[cfg(unix)]
#[test]
fn what_could_not_be_read_survives_a_refused_write() {
    for how in ["day", "free"] {
        let dir = Dir::new(&format!("refused-{how}"));
        let long = text(1, 100);
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        put(&mut s, &long).unwrap();
        let head = Unreadable::new(&head_of(&s, &dir.0, &long));
        drop(s);
        let mut limits = config(&dir.0, Keep::Restarts);
        match how {
            "day" => limits.max_bytes_per_day = 1,
            _ => limits.keep_free = u64::MAX / 2,
        }
        let mut s = Shelf::open(limits).unwrap();
        assert_eq!(s.unread(), 1);
        assert!(put(&mut s, &long).is_err(), "{how}: it was written");
        println!(
            "{how}: after the refused write unread {} head there {}",
            s.unread(),
            head.there()
        );
        drop(s);
        assert!(
            head.there(),
            "{how}: thrown away for a write that did not happen"
        );
        head.readable_again();
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        assert_eq!(take(&mut s, &long).unwrap().unwrap(), 100);
    }
}

/// Nobody with another key sees it, counts it or removes it.
#[cfg(unix)]
#[test]
fn what_could_not_be_read_belongs_to_its_owner() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = Dir::new("owner");
    let long = text(1, 100);
    let store = |s: &mut Shelf, owner: Option<u64>| {
        let point = s.point_of(owner, &long);
        for (i, name) in point.pages.iter().enumerate() {
            s.put_page(name, &rows(&long, i)).unwrap();
        }
        s.put_point(&point, &state(&long)).unwrap();
    };
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    store(&mut s, Some(1));
    drop(s);
    let heads: Vec<_> = records(&dir.0)
        .into_iter()
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("h-"))
        .collect();
    assert_eq!(heads.len(), 1);
    let mode = |m| fs::set_permissions(&heads[0], fs::Permissions::from_mode(m)).unwrap();
    // A real refusal of the system, not a link.
    mode(0o000);
    let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!((s.len(), s.unread()), (0, 1));
    for owner in [None, Some(1), Some(2)] {
        assert!(s.best_of(owner, &long, 100).is_none());
    }
    for owner in [None, Some(2)] {
        store(&mut s, owner);
        assert_eq!(s.unread(), 1, "{owner:?} took it away");
        assert_eq!(s.best_of(owner, &long, 100).map(|p| p.len), Some(100));
    }
    assert!(s.best_of(Some(1), &long, 100).is_none());
    drop(s);
    mode(0o600);
    let s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    assert_eq!((s.len(), s.unread()), (3, 0));
    for owner in [None, Some(1), Some(2)] {
        assert_eq!(s.best_of(owner, &long, 100).map(|p| p.len), Some(100));
    }
    assert!(s.best_of(Some(3), &long, 100).is_none());
}

/// Nothing can be read for good, and others write: in the end all of it is free again.
#[cfg(unix)]
#[test]
fn what_can_never_be_read_makes_room_in_the_end() {
    let dir = Dir::new("freed");
    let mut limits = config(&dir.0, Keep::Restarts);
    let mut s = Shelf::open(limits.clone()).unwrap();
    let old: Vec<_> = (1..7).map(|i| text(i, 100)).collect();
    old.iter().for_each(|t| _ = put(&mut s, t).unwrap());
    let all = s.bytes();
    let heads: Vec<_> = old
        .iter()
        .map(|t| Unreadable::new(&head_of(&s, &dir.0, t)))
        .collect();
    drop(s);
    limits.max_bytes = all;
    let mut s = Shelf::open(limits.clone()).unwrap();
    assert_eq!(s.unread(), 6);
    for i in 20..32 {
        put(&mut s, &text(i, 100)).unwrap();
        assert_eq!(s.bytes(), bytes_on_disk(&dir.0));
        assert!(s.bytes() <= all);
        assert_eq!(take(&mut s, &text(i, 100)).unwrap().unwrap(), 100);
    }
    assert_eq!((s.unread(), s.len()), (0, 6));
    assert!(heads.iter().all(|h| !h.there()));
    let mut s2 = {
        drop(s);
        Shelf::open(limits).unwrap()
    };
    assert_eq!((s2.len(), s2.unread()), (6, 0));
    assert_eq!(take(&mut s2, &text(31, 100)).unwrap().unwrap(), 100);
}

/// The process ends at once in the middle of writing, as a safety stop does now.
#[cfg(unix)]
#[test]
fn an_end_at_once_while_writing_loses_nothing_whole() {
    const DIR: &str = "MOE_TEST_SHELF_END_DIR";
    if let Some(dir) = std::env::var_os(DIR) {
        let n: u64 = std::env::var("MOE_TEST_SHELF_END_US")
            .unwrap()
            .parse()
            .unwrap();
        let mut s = Shelf::open(config(Path::new(&dir), Keep::Restarts)).unwrap();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_micros(n));
            // SAFETY: takes a number and does not return.
            unsafe { libc::_exit(3) }
        });
        for i in s.len() as u64..u64::MAX {
            put(&mut s, &text(i, 400)).unwrap();
            // What was whole before the end has to be there after it.
            fs::write(Path::new(&dir).join("whole"), i.to_string()).unwrap();
        }
    }
    let dir = Dir::new("exit");
    fs::create_dir(&dir.0).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o700)).unwrap();
    let (mut cut, mut before) = (0, 0);
    for round in 0..60u64 {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "an_end_at_once_while_writing_loses_nothing_whole",
            ])
            .env(DIR, &dir.0)
            .env(
                "MOE_TEST_SHELF_END_US",
                (3000 + round * 137 % 5000).to_string(),
            )
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(3),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let names = fs::read_dir(&dir.0)
            .unwrap()
            .map(|f| f.unwrap().file_name());
        cut += names
            .filter(|n| n.to_string_lossy().ends_with(".tmp"))
            .count();
        let whole = fs::read_to_string(dir.0.join("whole"))
            .ok()
            .and_then(|t| t.parse().ok());
        let mut s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
        assert_eq!((s.unread(), s.bytes()), (0, bytes_on_disk(&dir.0)));
        assert!(s.written_today() >= before && s.written_today() + 2 * 400 * 8 >= s.bytes());
        before = s.written_today();
        let Some(whole) = whole else { continue };
        let whole: u64 = whole;
        for i in 0..=whole {
            assert_eq!(
                take(&mut s, &text(i, 400)).unwrap().unwrap(),
                400,
                "{round} {i}"
            );
        }
    }
    let s = Shelf::open(config(&dir.0, Keep::Restarts)).unwrap();
    println!(
        "60 ends at once: {} conversations whole, {cut} files cut short",
        s.len()
    );
    assert!(s.len() > 20);
}
