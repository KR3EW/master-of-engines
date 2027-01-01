//! Files made to do harm: whatever stands in them, decoding ends with an error or a picture. The
//! release build ends the program on a panic, so one here would end the server.

use std::panic::catch_unwind;
use std::path::PathBuf;

use moe_image::{Limits, decode};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// Makes the checksums of a PNG file fit again, so that the damage gets past them.
fn mend(png: &mut [u8]) {
    let mut at = 8;
    while let Some(length) = png.get(at..at + 4) {
        let length = u32::from_be_bytes(length.try_into().unwrap()) as usize;
        let Some(end) = at.checked_add(8 + length).filter(|&e| e + 4 <= png.len()) else {
            return;
        };
        let sum = crc32(&png[at + 4..end]);
        png[end..end + 4].copy_from_slice(&sum.to_be_bytes());
        at = end + 4;
    }
}

fn damage(file: &[u8], others: &[Vec<u8>], random: &mut Random) -> Vec<u8> {
    let mut out = file.to_vec();
    for _ in 0..1 + random.below(6) {
        // Most of the structure is at the beginning.
        let reach = if random.below(2) == 0 {
            out.len().min(700)
        } else {
            out.len()
        };
        let at = random.below(reach);
        match random.below(8) {
            0 | 1 => out[at] = random.next() as u8,
            2 => out[at] ^= 1 << random.below(8),
            3 => out[at] = [0, 1, 0x7f, 0x80, 0xff][random.below(5)],
            4 => {
                for byte in out.iter_mut().skip(at).take(1 + random.below(4)) {
                    *byte = [0, 0xff][random.below(2)];
                }
            }
            5 => {
                let end = (at + random.below(64)).min(out.len());
                out.drain(at..end);
            }
            6 => {
                let end = (at + random.below(64)).min(out.len());
                let piece = out[at..end].to_vec();
                out.splice(at..at, piece);
            }
            _ => {
                let other = &others[random.below(others.len())];
                let from = random.below(other.len());
                let piece = &other[from..(from + random.below(200)).min(other.len())];
                let end = (at + piece.len()).min(out.len());
                out.splice(at..end, piece.iter().copied());
            }
        }
        if out.is_empty() {
            return file.to_vec();
        }
    }
    if random.below(4) > 0 {
        mend(&mut out);
    }
    out
}

/// `MOE_FUZZ_ROUNDS` and `MOE_FUZZ_SEED` make a longer or another run.
#[test]
fn no_file_ends_the_program() {
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let rounds = number("MOE_FUZZ_ROUNDS").unwrap_or(150);
    let mut random = Random(number("MOE_FUZZ_SEED").unwrap_or(0x2026_1231));
    let limits = Limits {
        max_pixels: 1 << 20,
        ..Limits::default()
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/files");
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e == "png" || e == "jpg" || e == "webp")
        })
        .collect();
    names.sort();
    let files: Vec<Vec<u8>> = names.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let mut pictures = 0u64;
    let mut slowest = std::time::Duration::ZERO;
    let mut failed = Vec::new();
    for _ in 0..rounds {
        for (name, file) in names.iter().zip(&files) {
            let broken = damage(file, &files, &mut random);
            let started = std::time::Instant::now();
            match catch_unwind(|| decode(&broken, &limits).is_ok()) {
                Ok(picture) => pictures += u64::from(picture),
                Err(_) => {
                    if let Ok(dir) = std::env::var("MOE_FUZZ_KEEP") {
                        let place = format!("{dir}/{:08x}.bin", crc32(&broken));
                        std::fs::write(place, &broken).unwrap();
                    }
                    failed.push(name.file_name().unwrap().to_owned());
                }
            }
            slowest = slowest.max(started.elapsed());
        }
    }
    println!("{pictures} damaged files still gave a picture; slowest {slowest:?}");
    assert!(failed.is_empty(), "{} panics: {failed:?}", failed.len());
    assert!(slowest.as_secs() < 5, "{slowest:?}");
}
