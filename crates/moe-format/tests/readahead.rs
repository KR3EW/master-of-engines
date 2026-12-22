//! The readers in front of the mapping: whatever the order, the size and the state of the files,
//! the bytes are those of the file, and nobody waits for ever.

use std::sync::mpsc;
use std::time::Duration;

use moe_format::SafetensorsFile;
use moe_format::readahead::{PIECE, READERS, WINDOW, read_ahead};
use moe_format::testing::{SafetensorsBuilder, TempDir};

fn pattern(seed: usize, n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((i * 31 + i / 4096 + seed * 97) % 251) as u8)
        .collect()
}

/// Files with tensors of the given sizes.
fn files(dir: &TempDir, sizes: &[&[usize]]) -> Vec<SafetensorsFile> {
    sizes
        .iter()
        .enumerate()
        .map(|(f, list)| {
            let mut b = SafetensorsBuilder::new();
            for (t, &n) in list.iter().enumerate() {
                b.u8(format!("t{t}"), &[n], &pattern(f * 100 + t, n));
            }
            let path = dir.join(&format!("{f}.safetensors"));
            b.write(&path).unwrap();
            SafetensorsFile::open(path).unwrap()
        })
        .collect()
}

/// Fails instead of hanging.
fn in_time<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || drop(tx.send(work())));
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(r) => r,
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(thread.join().unwrap_err())
        }
        Err(e) => panic!("the readers hang: {e}"),
    }
}

/// Tensors of two files in an order that jumps, more than the readers may be ahead.
#[test]
fn every_byte_is_that_of_the_file_in_any_order() {
    in_time(|| {
        let dir = TempDir::new("readahead").unwrap();
        let big = WINDOW / 8 + 12_345;
        let files = files(
            &dir,
            &[&[big, 7, 3 * PIECE, big, 1], &[100, big, big, PIECE]],
        );
        for readers in [0, 1, 2, READERS] {
            let mut list: Vec<(usize, usize)> = Vec::new();
            for (f, file) in files.iter().enumerate() {
                list.extend((0..file.tensors().len()).map(|t| (f, t)));
            }
            // A fixed shuffle.
            list.sort_by_key(|(f, t)| (f * 7 + t * 5 + readers) % 11);
            let span = |&(f, t): &(usize, usize)| {
                files[f]
                    .tensor(&format!("t{t}"))
                    .map(|(_, bytes)| bytes)
                    .unwrap()
            };
            let spans: Vec<&[u8]> = list.iter().map(span).collect();
            read_ahead(&files, &spans, readers, |gate| {
                for (at, bytes) in list.iter().zip(&spans) {
                    gate.wait([*bytes]);
                    assert!(**bytes == pattern(at.0 * 100 + at.1, bytes.len()), "{at:?}");
                }
            });
        }
    });
}

/// Waiting out of the announced order, for something never announced, for foreign memory and
/// for nothing.
#[test]
fn an_unexpected_use_does_not_hang() {
    in_time(|| {
        let dir = TempDir::new("readahead").unwrap();
        let big = WINDOW + PIECE;
        let files = files(&dir, &[&[big, 50, 4 * PIECE], &[9000]]);
        let of = |f: usize, t: &str| files[f].tensor(t).unwrap().1;
        read_ahead(&files, &[of(0, "t0"), of(0, "t2")], READERS, |gate| {
            gate.wait([of(0, "t2")]);
            gate.wait([of(1, "t0"), b"elsewhere"]);
            gate.wait([]);
            gate.wait([of(0, "t0"), of(0, "t1")]);
        });
        read_ahead(&files, &[], READERS, |gate| gate.wait([of(0, "t0")]));
    });
}

/// A load that ends early leaves no reader behind, and its result comes through.
#[test]
fn the_readers_stop_with_the_work() {
    let out = in_time(|| {
        let dir = TempDir::new("readahead").unwrap();
        let files = files(&dir, &[&[WINDOW + 3 * PIECE]]);
        let all = files[0].tensor("t0").unwrap().1;
        read_ahead(&files, &[all], READERS, |_| Err::<(), _>("stopped"))
    });
    assert_eq!(out, Err("stopped"));
    let panicked = std::panic::catch_unwind(|| {
        in_time(|| {
            let dir = TempDir::new("readahead").unwrap();
            let files = files(&dir, &[&[WINDOW + 3 * PIECE]]);
            let all = files[0].tensor("t0").unwrap().1;
            read_ahead(&files, &[all], READERS, |_| panic!("work"));
        })
    });
    assert!(panicked.is_err());
}

/// A file that can no longer be read (here: cut off behind the first piece) ends the reading
/// ahead, not the load: what the mapping still has is used as before.
#[test]
fn a_failed_read_leaves_the_mapping_in_charge() {
    in_time(|| {
        let dir = TempDir::new("readahead").unwrap();
        let files = files(&dir, &[&[PIECE / 2, 4 * PIECE]]);
        let path = files[0].path().to_path_buf();
        let cut = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        cut.set_len(PIECE as u64).unwrap();
        let (first, second) = (
            files[0].tensor("t0").unwrap().1,
            files[0].tensor("t1").unwrap().1,
        );
        read_ahead(&files, &[first, second], READERS, |gate| {
            gate.wait([second]);
            gate.wait([first]);
            assert!(*first == pattern(0, first.len()));
        });
    });
}
