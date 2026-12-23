//! Damaged weight files are noticed before anybody uses a byte of them.

use std::path::{Path, PathBuf};

use moe_format::SafetensorsFile;
use moe_format::readahead::{Inspect, PIECE, READERS, WINDOW, read_ahead_inspected};
use moe_format::testing::{SafetensorsBuilder, TempDir};
use moe_pack::Digest;
use moe_pack::check::{Checked, WeightCheck};

/// Two files: tensors over several pieces, a small one, and one that shares a piece.
fn model(dir: &Path) -> Vec<PathBuf> {
    let pattern = |seed: usize, n: usize| -> Vec<u8> {
        (0..n)
            .map(|i| (i * 31 + i / 4096 + seed * 97) as u8)
            .collect()
    };
    [
        vec![2 * PIECE + 77, 5, PIECE / 3],
        vec![100, PIECE + 1, 3 * PIECE],
    ]
    .into_iter()
    .enumerate()
    .map(|(f, sizes)| {
        let mut b = SafetensorsBuilder::new();
        for (t, n) in sizes.into_iter().enumerate() {
            b.u8(format!("t{t}"), &[n], &pattern(f * 10 + t, n));
        }
        let path = dir.join(format!("{f}.safetensors"));
        b.write(&path).unwrap();
        path
    })
    .collect()
}

/// A load that uses the named tensors in this order; every byte it uses was seen.
fn load(paths: &[PathBuf], keep: &Path, used: &[(usize, &str)]) -> Result<Checked, String> {
    let files: Vec<_> = paths
        .iter()
        .map(|p| SafetensorsFile::open(p).unwrap())
        .collect();
    let check = WeightCheck::new(&files, keep).unwrap();
    let spans: Vec<&[u8]> = used
        .iter()
        .map(|(f, t)| files[*f].tensor(t).unwrap().1)
        .collect();
    let inspect: &dyn Inspect = &check;
    let stopped = read_ahead_inspected(&files, &spans, READERS, WINDOW, Some(inspect), |gate| {
        spans.iter().any(|s| {
            gate.wait([*s]);
            gate.refused()
        })
    });
    if stopped {
        return Err(check.fault().unwrap());
    }
    check.finish().map_err(|e| e.to_string())
}

const ALL: [(usize, &str); 6] = [
    (1, "t2"),
    (0, "t0"),
    (1, "t0"),
    (0, "t2"),
    (0, "t1"),
    (1, "t1"),
];

/// Turns one bit without a trace in the times of the file, as a failing disk does.
fn flip(path: &Path, at: usize) {
    let modified = std::fs::metadata(path).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at] ^= 0x10;
    std::fs::write(path, bytes).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(modified).unwrap();
}

fn size(paths: &[PathBuf]) -> u64 {
    let len = |p: &PathBuf| std::fs::metadata(p).unwrap().len();
    paths.iter().map(len).sum()
}

#[test]
fn a_flipped_bit_is_noticed_at_the_next_load() {
    let dir = TempDir::new("check").unwrap();
    let (paths, keep) = (model(dir.path()), dir.join("keep"));
    let first = load(&paths, &keep, &ALL).unwrap();
    assert_eq!((first.new_files, first.published, first.files), (2, 0, 2));
    assert_eq!((first.compared_bytes, &first.not_kept), (0, &None));
    let again = load(&paths, &keep, &ALL).unwrap();
    assert_eq!(
        (again.new_files, again.compared_bytes),
        (0, size(&paths)),
        "every byte was compared"
    );
    // First and last byte of a file, and both sides of a border between pieces.
    let end = size(&paths[..1]) as usize;
    for at in [end - 1, PIECE - 1, PIECE, 2 * PIECE + 5] {
        flip(&paths[0], at);
        let fault = load(&paths, &keep, &ALL).unwrap_err();
        assert!(fault.contains("0.safetensors"), "{fault}");
        assert!(fault.contains("are not what they were"), "{fault}");
        flip(&paths[0], at);
        load(&paths, &keep, &ALL).unwrap();
    }
}

/// Only what is used is read again; damage elsewhere waits for the load that uses it.
#[test]
fn a_load_compares_what_it_uses() {
    let dir = TempDir::new("check").unwrap();
    let (paths, keep) = (model(dir.path()), dir.join("keep"));
    // The first load also takes the sums of what it does not use.
    load(&paths, &keep, &[(0, "t1")]).unwrap();
    flip(&paths[1], size(&paths[1..]) as usize - 9);
    let some = load(&paths, &keep, &[(0, "t0"), (1, "t0")]).unwrap();
    assert!(some.compared_bytes < size(&paths));
    let fault = load(&paths, &keep, &[(0, "t0"), (1, "t2")]).unwrap_err();
    assert!(fault.contains("(t2)"), "{fault}");
}

/// The published checksum decides from the first load on, wherever it is found.
#[test]
fn a_damaged_download_is_noticed_at_the_first_load() {
    let sum = |p: &PathBuf| Digest::of(&std::fs::read(p).unwrap()).to_string();
    for source in ["SHA256SUMS", "metadata"] {
        let dir = TempDir::new("check").unwrap();
        let (paths, keep) = (model(dir.path()), dir.join("keep"));
        if source == "SHA256SUMS" {
            let line = |p: &PathBuf| {
                let name = p.file_name().unwrap().to_str().unwrap();
                format!("{}  {name}\n", sum(p))
            };
            let text: String = paths.iter().map(line).collect();
            std::fs::write(dir.join(source), text).unwrap();
        } else {
            let at = dir.join(".cache/huggingface/download");
            std::fs::create_dir_all(&at).unwrap();
            for (i, p) in paths.iter().enumerate() {
                let text = format!("0123abcd\n{}\n1700000000.5\n", sum(p));
                std::fs::write(at.join(format!("{i}.safetensors.metadata")), text).unwrap();
            }
        }
        flip(&paths[1], 3 * PIECE);
        let fault = load(&paths, &keep, &ALL).unwrap_err();
        assert!(fault.contains("1.safetensors"), "{fault}");
        assert!(fault.contains("not the published one"), "{fault}");
        // Nothing of it is remembered.
        assert!(std::fs::read_dir(&keep).is_err());
        flip(&paths[1], 3 * PIECE);
        let fine = load(&paths, &keep, &ALL).unwrap();
        assert_eq!((fine.published, fine.compared_bytes), (2, size(&paths)));
    }
}

/// A file that was written again is another file; damaged sums are as good as none; sums that
/// cannot be kept do not stop a load.
#[test]
fn new_files_and_lost_sums_start_over() {
    let dir = TempDir::new("check").unwrap();
    let (paths, keep) = (model(dir.path()), dir.join("keep"));
    load(&paths, &keep, &ALL).unwrap();
    let mut bytes = std::fs::read(&paths[0]).unwrap();
    let end = bytes.len();
    bytes[end - 1] ^= 1;
    std::fs::write(&paths[0], bytes).unwrap();
    let file = std::fs::File::options()
        .write(true)
        .open(&paths[0])
        .unwrap();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    file.set_modified(later).unwrap();
    assert_eq!(load(&paths, &keep, &ALL).unwrap().new_files, 1);
    let sums = std::fs::read_dir(&keep).unwrap().next().unwrap().unwrap();
    let mut text = std::fs::read(sums.path()).unwrap();
    text[200] ^= 1;
    std::fs::write(sums.path(), text).unwrap();
    assert_eq!(load(&paths, &keep, &ALL).unwrap().new_files, 2);
    assert_eq!(load(&paths, &keep, &ALL).unwrap().new_files, 0);
    // A file where the directory should be.
    let blocked = dir.join("0.safetensors");
    let unkept = load(&paths, &blocked, &ALL).unwrap();
    assert!(unkept.not_kept.is_some());
}

/// `cargo test --release -p moe-pack --test check -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn speed_of_the_sums() {
    let dir = TempDir::new("check").unwrap();
    let paths: Vec<PathBuf> = (0..4)
        .map(|f| {
            let mut b = SafetensorsBuilder::new();
            let bytes: Vec<u8> = (0..512usize << 20)
                .map(|i| (i * 7 + i / 977) as u8)
                .collect();
            b.u8("t0", &[bytes.len()], &bytes);
            let path = dir.join(&format!("{f}.safetensors"));
            b.write(&path).unwrap();
            path
        })
        .collect();
    let used = [(0, "t0"), (1, "t0"), (2, "t0"), (3, "t0")];
    let gb = size(&paths) as f64 / 1e9;
    let timed = |keep: &Path| {
        let start = std::time::Instant::now();
        let c = load(&paths, keep, &used).unwrap();
        (start.elapsed().as_secs_f64(), c.hash_seconds)
    };
    // Once without checksums, for the time that reading alone takes.
    let plain = || {
        let files: Vec<_> = paths
            .iter()
            .map(|p| SafetensorsFile::open(p).unwrap())
            .collect();
        let spans: Vec<&[u8]> = files.iter().map(|f| f.tensor("t0").unwrap().1).collect();
        let start = std::time::Instant::now();
        read_ahead_inspected(&files, &spans, READERS, WINDOW, None, |gate| {
            spans.iter().for_each(|s| gate.wait([*s]));
        });
        start.elapsed().as_secs_f64()
    };
    plain();
    for round in 0..3 {
        let keep = dir.join(&format!("keep{round}"));
        let (read, first, again) = (plain(), timed(&keep), timed(&keep));
        println!(
            "{gb:.2} GB: reading {read:.2} s, first load {:.2} s ({:.2} GB/s per thread), later {:.2} s ({:.2} GB/s per thread)",
            first.0,
            2.0 * gb / first.1,
            again.0,
            gb / again.1
        );
    }
}
