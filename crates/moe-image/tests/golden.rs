//! Decoding, grid, resize and normalisation against the vendor's preprocessing library.

use std::path::{Path, PathBuf};

use moe_image::testing::picture;
use moe_image::{Error, Geometry, Limits, decode, preprocess};

const NANO: Geometry = Geometry {
    patch: 14,
    merge: 2,
    max_side: 1540,
};

fn golden() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/mistral5-nano/vision")
}

fn files() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/files")
}

fn words<T>(name: &str, read: impl Fn([u8; 4]) -> T) -> Vec<T> {
    let bytes = std::fs::read(golden().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    bytes.as_chunks::<4>().0.iter().map(|b| read(*b)).collect()
}

#[test]
fn every_grid_is_the_reference_grid() {
    let grid = words("grid.i32", u32::from_le_bytes);
    assert!(grid.len() > 1600);
    for row in grid.as_chunks::<4>().0 {
        let mine = NANO.grid(row[0], row[1]).unwrap();
        assert_eq!([mine.cols, mine.rows], row[2..], "{} x {}", row[0], row[1]);
    }
}

#[test]
fn pixels_are_the_reference_pixels() {
    let sizes = [
        (640, 480),
        (1024, 768),
        (1920, 1080),
        (3000, 2000),
        (57, 30),
        (1541, 20),
        (20, 1700),
        (1, 1),
        (100, 28),
        (1540, 1540),
    ];
    let mut worst = 0f32;
    for (width, height) in sizes {
        let mine = preprocess(&picture(width, height), NANO).unwrap();
        let (w, h) = (mine.width as usize, mine.height as usize);
        let name = format!("pixels.{width}x{height}");
        let row = words(&format!("{name}.row.f32"), f32::from_le_bytes);
        let col = words(&format!("{name}.col.f32"), f32::from_le_bytes);
        let mean = words(&format!("{name}.mean.f32"), f32::from_le_bytes);
        assert_eq!((row.len(), col.len()), (3 * w, 3 * h), "{name}");
        for c in 0..3 {
            let plane = &mine.data[c * w * h..][..w * h];
            let middle = &plane[h / 2 * w..][..w];
            let down = plane.iter().skip(w / 2).step_by(w);
            let pairs = middle
                .iter()
                .zip(&row[c * w..])
                .chain(down.zip(&col[c * h..]));
            for (a, b) in pairs {
                worst = worst.max((a - b).abs());
            }
            let sum: f64 = plane.iter().map(|&v| f64::from(v)).sum();
            assert!(
                (sum / (w * h) as f64 - f64::from(mean[c])).abs() < 1e-5,
                "{name}"
            );
        }
        // Normalised values reach about 2.7; a step of the 8-bit source is about 0.015.
        assert!(worst < 3e-6, "{name}: {worst}");
    }
    println!("largest difference {worst:.2e}");
}

/// Lossy files too: the decoders round like the libraries behind the vendor's preprocessing.
#[test]
fn every_file_decodes_to_the_reference_bytes() {
    for name in [
        "rgb.png",
        "rgba.png",
        "gray.png",
        "gray_alpha.png",
        "bits1.png",
        "palette.png",
        "palette_clear.png",
        "rgb_key.png",
        "gray_key.png",
        "rgb16.png",
        "q90_444.jpg",
        "q75_420.jpg",
        "noisy_420.jpg",
        "noisy_444.jpg",
        "progressive.jpg",
        "gray.jpg",
        "lossless.webp",
        "lossless_alpha.webp",
        "lossy.webp",
        "lossy_smooth.webp",
        "lossy_alpha.webp",
    ] {
        let file = std::fs::read(files().join(name)).unwrap();
        let expected = std::fs::read(files().join(format!("{name}.rgb"))).unwrap();
        let mine = decode(&file, &Limits::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((mine.width(), mine.height()), (37, 29), "{name}");
        assert!(mine.data() == expected, "{name}");
    }
}

/// The mark of the camera is applied. The reference is the picture turned by the imaging
/// library, since the vendor's preprocessing does not do it.
#[test]
fn photos_are_turned_upright() {
    let plain = std::fs::read(files().join("noisy_444.jpg")).unwrap();
    let plain = decode(&plain, &Limits::default()).unwrap();
    for mark in 1..=8 {
        for kind in ["jpg", "png", "webp"] {
            let name = format!("turned{mark}.{kind}");
            let file = std::fs::read(files().join(&name)).unwrap();
            let expected = std::fs::read(files().join(format!("{name}.rgb"))).unwrap();
            let mine = decode(&file, &Limits::default()).unwrap();
            let size = if mark >= 5 { (29, 37) } else { (37, 29) };
            assert_eq!((mine.width(), mine.height()), size, "{name}");
            assert!(mine.data() == expected, "{name}");
            if kind == "jpg" {
                assert_eq!(mine == plain, mark == 1, "{name}");
            }
        }
    }
}

#[test]
fn limits_hold_before_anything_is_decoded() {
    let file = std::fs::read(files().join("rgb.png")).unwrap();
    let small = |limits: Limits| decode(&file, &limits).unwrap_err();
    let all = Limits::default();
    let few = Limits {
        max_pixels: 37 * 29 - 1,
        ..all
    };
    assert_eq!(
        small(few),
        Error::TooManyPixels {
            width: 37,
            height: 29
        }
    );
    let narrow = Limits {
        max_side: 36,
        ..all
    };
    assert_eq!(
        small(narrow),
        Error::TooManyPixels {
            width: 37,
            height: 29
        }
    );
    let short = Limits {
        max_file_bytes: 10,
        ..all
    };
    assert!(matches!(
        small(short),
        Error::FileTooLarge { limit: 10, .. }
    ));
    assert_eq!(decode(b"GIF89a", &all), Err(Error::UnknownFormat));
    assert_eq!(decode(b"", &all), Err(Error::UnknownFormat));
    for (name, what) in [("animated.webp", "animated"), ("cmyk.jpg", "CMYK")] {
        let file = std::fs::read(files().join(name)).unwrap();
        let error = decode(&file, &all).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)) && error.to_string().contains(what));
    }
}

#[test]
fn a_header_that_promises_a_huge_picture_is_refused() {
    let all = Limits::default();
    // PNG: the size stands at byte 16, then the checksum of the header chunk.
    let mut png = std::fs::read(files().join("rgb.png")).unwrap();
    png[16..24].copy_from_slice(&[0, 0, 0x40, 0, 0, 0, 0x40, 0]);
    let crc = crc32(&png[12..29]);
    png[29..33].copy_from_slice(&crc.to_be_bytes());
    assert_eq!(
        decode(&png, &all),
        Err(Error::TooManyPixels {
            width: 16384,
            height: 16384
        })
    );
    // JPEG: height and width follow the frame marker.
    let mut jpeg = std::fs::read(files().join("noisy_444.jpg")).unwrap();
    let at = jpeg.windows(2).position(|w| w == [0xff, 0xc0]).unwrap() + 5;
    jpeg[at..at + 4].copy_from_slice(&[0xff, 0xff, 0xff, 0xff]);
    assert!(decode(&jpeg, &all).is_err());
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// Cut and changed files end in an error or a picture of the promised size, never in a panic.
#[test]
fn damaged_files_do_not_panic() {
    let limits = Limits {
        max_pixels: 1 << 20,
        ..Limits::default()
    };
    let mut state = 1u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize
    };
    let mut decoded = 0;
    let mut names: Vec<PathBuf> = std::fs::read_dir(files())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e == "png" || e == "jpg" || e == "webp")
        })
        .collect();
    names.sort();
    assert_eq!(names.len(), 47);
    for path in names {
        let file = std::fs::read(&path).unwrap();
        for cut in (0..file.len()).step_by(file.len() / 40 + 1) {
            decoded += usize::from(decode(&file[..cut], &limits).is_ok());
        }
        for _ in 0..400 {
            let mut broken = file.clone();
            for _ in 0..1 + next() % 4 {
                let at = next() % broken.len();
                broken[at] = next() as u8;
            }
            decoded += usize::from(decode(&broken, &limits).is_ok());
        }
    }
    println!("{decoded} damaged files still gave a picture");
}
