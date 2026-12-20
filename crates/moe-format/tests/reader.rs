//! File-level tests of the safetensors reader and the catalog. All files are created on the fly.

use moe_format::catalog::{Catalog, find_weight_files};
use moe_format::error::{Error, HeaderError};
use moe_format::safetensors::{Dtype, ReadOptions, SafetensorsFile};
use moe_format::testing::{SafetensorsBuilder, TempDir, raw_file};

fn header_error(result: moe_format::Result<SafetensorsFile>) -> HeaderError {
    match result {
        Err(Error::Safetensors { error, .. }) => error,
        Err(other) => panic!("expected a safetensors error, got {other}"),
        Ok(_) => panic!("expected an error, file was accepted"),
    }
}

#[test]
fn reads_back_what_was_written() {
    let dir = TempDir::new("moe-format-rw").unwrap();
    let path = dir.join("model.safetensors");
    let mut builder = SafetensorsBuilder::new();
    builder
        .f32("a.weight", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .bf16_bits("b.weight", &[2], &[0x3F80, 0xC000])
        .u8("c", &[5], &[1, 2, 3, 4, 5])
        .tensor("scalar", Dtype::I64, &[], 7i64.to_le_bytes())
        .tensor("empty", Dtype::F64, &[0, 4], Vec::new())
        .metadata("format", "pt")
        .metadata("note", "üñí");
    builder.write(&path).unwrap();

    let file = SafetensorsFile::open(&path).unwrap();
    assert_eq!(file.tensors().len(), 5);
    assert_eq!(file.path(), path);
    let metadata = file.metadata().unwrap();
    assert_eq!(metadata["format"], "pt");
    assert_eq!(metadata["note"], "üñí");
    assert_eq!(metadata.len(), 2);
    assert_eq!(file.file_len(), 8 + file.header_len() + file.data_len());
    assert_eq!(file.data_len(), 24 + 4 + 5 + 8);
    assert_eq!((8 + file.header_len()) % 8, 0);

    let (info, data) = file.tensor("a.weight").unwrap();
    assert_eq!(
        (info.dtype, info.shape.as_slice()),
        (Dtype::F32, &[2, 3][..])
    );
    assert_eq!(data.len(), 24);
    assert_eq!(&data[4..8], 2.0f32.to_le_bytes());
    let (info, data) = file.tensor("b.weight").unwrap();
    assert_eq!(info.dtype, Dtype::Bf16);
    assert_eq!(data, [0x80, 0x3F, 0x00, 0xC0]);
    assert_eq!(file.tensor("c").unwrap().1, [1, 2, 3, 4, 5]);
    assert_eq!(file.tensor("scalar").unwrap().1, 7i64.to_le_bytes());
    let (info, data) = file.tensor("empty").unwrap();
    assert_eq!((info.num_elements(), data.len()), (0, 0));
    assert!(file.tensor("missing").is_none());

    // The data is served from the mapping: the slice lies inside the mapped file.
    let whole = file.tensor("a.weight").unwrap().1.as_ptr() as usize;
    let other = file.tensor("c").unwrap().1.as_ptr() as usize;
    assert_eq!(other - whole, 24 + 4);
}

#[test]
fn rejects_broken_files_without_panicking() {
    let dir = TempDir::new("moe-format-broken").unwrap();
    let entry = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
    let write = |name: &str, bytes: &[u8]| {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    };

    // Empty and too short files.
    for len in 0..8usize {
        let path = write("short.safetensors", &vec![0u8; len]);
        assert_eq!(
            header_error(SafetensorsFile::open(&path)),
            HeaderError::FileTooSmall {
                file_len: len as u64
            }
        );
    }

    // Header length beyond the file, beyond the limit, and absurd.
    let mut bytes = raw_file(entry.as_bytes(), &[0; 4]);
    bytes[..8].copy_from_slice(&1_000u64.to_le_bytes());
    let path = write("long-header.safetensors", &bytes);
    assert_eq!(
        header_error(SafetensorsFile::open(&path)),
        HeaderError::HeaderExceedsFile {
            header_len: 1_000,
            file_len: bytes.len() as u64
        }
    );
    bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    let path = write("absurd-header.safetensors", &bytes);
    assert!(matches!(
        header_error(SafetensorsFile::open(&path)),
        HeaderError::HeaderTooLarge {
            header_len: u64::MAX,
            ..
        }
    ));
    let path = write("limit.safetensors", &raw_file(entry.as_bytes(), &[0; 4]));
    let tight = ReadOptions {
        max_header_len: 10,
        ..ReadOptions::default()
    };
    assert!(matches!(
        header_error(SafetensorsFile::open_with(&path, &tight)),
        HeaderError::HeaderTooLarge { max: 10, .. }
    ));
    assert!(SafetensorsFile::open(&path).is_ok());

    // Only a length prefix of zero: an empty header is not an object.
    let path = write("zero-header.safetensors", &0u64.to_le_bytes());
    assert_eq!(
        header_error(SafetensorsFile::open(&path)),
        HeaderError::NotAnObject
    );

    // Truncated data (a download that stopped).
    let path = write(
        "truncated.safetensors",
        &raw_file(entry.as_bytes(), &[0; 3]),
    );
    let error = SafetensorsFile::open(&path).unwrap_err();
    assert!(matches!(
        &error,
        Error::Safetensors {
            error: HeaderError::OutOfBounds {
                end: 4,
                data_len: 3,
                ..
            },
            ..
        }
    ));
    let message = error.to_string();
    assert!(
        message.contains("truncated.safetensors") && message.contains("\"a\""),
        "{message}"
    );

    // Trailing bytes after the last tensor.
    let path = write("trailing.safetensors", &raw_file(entry.as_bytes(), &[0; 9]));
    assert_eq!(
        header_error(SafetensorsFile::open(&path)),
        HeaderError::Gap { begin: 4, end: 9 }
    );
    let lenient = ReadOptions {
        allow_gaps: true,
        ..ReadOptions::default()
    };
    assert!(SafetensorsFile::open_with(&path, &lenient).is_ok());

    // Assorted broken headers.
    let cases: [(&str, &str); 9] = [
        ("garbage", "this is not json"),
        ("array", "[1,2,3]"),
        (
            "unterminated",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}"#,
        ),
        (
            "dtype",
            r#"{"a":{"dtype":"U7","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "size",
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "inverted",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[4,0]}}"#,
        ),
        (
            "duplicate",
            r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"a":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#,
        ),
        (
            "overlap",
            r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#,
        ),
        (
            "nul-padding",
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}\0\0\0",
        ),
    ];
    for (name, header) in cases {
        let path = write(
            &format!("{name}.safetensors"),
            &raw_file(header.as_bytes(), &[0; 4]),
        );
        let error = SafetensorsFile::open(&path).unwrap_err();
        assert!(
            matches!(error, Error::Safetensors { .. }),
            "{name}: {error}"
        );
        assert!(error.to_string().contains(name), "{name}: {error}");
    }

    // A missing file is an I/O error that names the path.
    let error = SafetensorsFile::open(dir.join("nope.safetensors")).unwrap_err();
    assert!(matches!(error, Error::Io { .. }));
    assert!(error.to_string().contains("nope.safetensors"));
    // A directory is not a file.
    assert!(SafetensorsFile::open(dir.path()).is_err());
}

/// Small deterministic generator, so the test needs no dependency and is reproducible.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

#[test]
fn mutated_and_truncated_files_never_panic() {
    let dir = TempDir::new("moe-format-fuzz").unwrap();
    let mut builder = SafetensorsBuilder::new();
    builder
        .f32("layers.0.w.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0])
        .u8("layers.0.w.weight_scale", &[3], &[1, 2, 3])
        .bf16_bits("norm", &[4], &[1, 2, 3, 4])
        .metadata("format", "pt");
    let good = builder.to_bytes();
    let path = dir.join("fuzz.safetensors");

    // Every truncation.
    for len in 0..good.len() {
        std::fs::write(&path, &good[..len]).unwrap();
        assert!(
            SafetensorsFile::open(&path).is_err(),
            "truncated to {len} bytes"
        );
    }
    std::fs::write(&path, &good).unwrap();
    assert!(SafetensorsFile::open(&path).is_ok());

    // Random single-byte and multi-byte mutations in prefix and header.
    let header_end = 8 + u64::from_le_bytes(good[..8].try_into().unwrap()) as usize;
    let mut random = Lcg(0x5EED);
    let mut accepted = 0;
    for round in 0..4000 {
        let mut bytes = good.clone();
        let edits = 1 + (round % 3);
        for _ in 0..edits {
            let position = (random.next() as usize) % header_end;
            bytes[position] = random.next() as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        // Must return, with either outcome. Accepted files must be internally consistent.
        if let Ok(file) = SafetensorsFile::open(&path) {
            accepted += 1;
            for info in file.tensors() {
                let data = file.data(info);
                assert_eq!(data.len() as u64, info.byte_len());
                assert_eq!(info.byte_len() % info.dtype.size() as u64, 0);
            }
        }
    }
    // Mutations that only change a name or a metadata character are legitimately accepted.
    assert!(accepted < 4000);
}

#[test]
fn catalog_merges_files_and_finds_duplicates() {
    let dir = TempDir::new("moe-format-catalog").unwrap();
    let first = dir.join("consolidated-00001-of-00002.safetensors");
    let second = dir.join("consolidated-00002-of-00002.safetensors");
    SafetensorsBuilder::new()
        .u8("a", &[2], &[1, 2])
        .u8("b", &[1], &[3])
        .write(&first)
        .unwrap();
    SafetensorsBuilder::new()
        .f32("c", &[1], &[1.5])
        .metadata("k", "v")
        .write(&second)
        .unwrap();

    let catalog = Catalog::open_dir(dir.path()).unwrap();
    assert_eq!(catalog.len(), 3);
    assert!(!catalog.is_empty());
    assert_eq!(catalog.files().len(), 2);
    assert_eq!(catalog.data_bytes(), 3 + 4);
    assert_eq!(
        catalog.file_bytes(),
        std::fs::metadata(&first).unwrap().len() + std::fs::metadata(&second).unwrap().len()
    );
    assert_eq!(catalog.get("a").unwrap().data(), [1, 2]);
    assert_eq!(catalog.get("a").unwrap().file_index(), 0);
    let c = catalog.tensor("c").unwrap();
    assert_eq!(
        (c.file_index(), c.dtype(), c.shape(), c.num_elements()),
        (1, Dtype::F32, &[1][..], 1)
    );
    assert_eq!(c.data(), 1.5f32.to_le_bytes());
    assert!(catalog.contains("b") && !catalog.contains("d"));
    assert!(matches!(catalog.tensor("d"), Err(Error::TensorNotFound { name }) if name == "d"));
    let names: Vec<&str> = catalog.iter().map(|t| t.name()).collect();
    assert_eq!(names, ["a", "b", "c"]);
    assert_eq!(catalog.files()[1].metadata().unwrap()["k"], "v");
    assert!(catalog.files()[0].metadata().is_none());

    // The same name in two files.
    let third = dir.join("extra.safetensors");
    SafetensorsBuilder::new()
        .u8("b", &[1], &[9])
        .write(&third)
        .unwrap();
    let error = Catalog::open(&[&first, &second, &third]).unwrap_err();
    match &error {
        Error::DuplicateTensor {
            name,
            first: f,
            second: s,
        } => {
            assert_eq!(name, "b");
            assert_eq!(f, &first);
            assert_eq!(s, &third);
        }
        other => panic!("unexpected error {other}"),
    }
    assert!(error.to_string().contains("extra.safetensors"));
    // `open_dir` prefers the consolidated files and therefore ignores the extra one.
    assert_eq!(Catalog::open_dir(dir.path()).unwrap().len(), 3);
}

#[test]
fn directory_scan_rules() {
    let dir = TempDir::new("moe-format-scan").unwrap();
    // Empty directory.
    assert!(matches!(
        find_weight_files(dir.path()),
        Err(Error::Layout { .. })
    ));
    // Missing directory.
    assert!(matches!(
        find_weight_files(dir.join("nope")),
        Err(Error::Io { .. })
    ));

    let touch = |name: &str| SafetensorsBuilder::new().write(dir.join(name)).unwrap();
    touch("model.safetensors");
    std::fs::write(dir.join("params.json"), "{}").unwrap();
    std::fs::create_dir(dir.join("consolidated-dir.safetensors")).unwrap();
    let files = find_weight_files(dir.path()).unwrap();
    assert_eq!(files, [dir.join("model.safetensors")]);

    // Incomplete shard set.
    touch("consolidated-00001-of-00003.safetensors");
    touch("consolidated-00003-of-00003.safetensors");
    let error = find_weight_files(dir.path()).unwrap_err();
    assert!(error.to_string().contains("shard(s) 2 of 3"), "{error}");
    touch("consolidated-00002-of-00003.safetensors");
    let files = find_weight_files(dir.path()).unwrap();
    assert_eq!(files.len(), 3);
    assert!(files.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(files.iter().all(|f| {
        f.file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("consolidated-0000")
    }));
}

/// A header of the size class of the real checkpoint: 60,000 tensors, about 5 MB of JSON.
#[test]
fn large_header_loads_and_looks_up_every_tensor() {
    const COUNT: usize = 60_000;
    let dir = TempDir::new("moe-format-large").unwrap();
    let path = dir.join("large.safetensors");
    let mut builder = SafetensorsBuilder::new();
    for i in 0..COUNT {
        let name = format!("layers.{}.experts.{}.w1.weight", i / 512, i % 512);
        builder.u8(name, &[1, 2], &[(i % 251) as u8, (i % 7) as u8]);
    }
    let bytes = builder.to_bytes();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    assert!(header_len > 2_500_000, "header has {header_len} bytes");
    std::fs::write(&path, &bytes).unwrap();

    let start = std::time::Instant::now();
    let catalog = Catalog::open(&[&path]).unwrap();
    let opened = start.elapsed();
    assert_eq!(catalog.len(), COUNT);

    let start = std::time::Instant::now();
    for i in 0..COUNT {
        let name = format!("layers.{}.experts.{}.w1.weight", i / 512, i % 512);
        let tensor = catalog.get(&name).unwrap();
        assert_eq!(tensor.data(), [(i % 251) as u8, (i % 7) as u8]);
    }
    let looked_up = start.elapsed();
    // Printed with `cargo test -- --nocapture`; timing is informative, not asserted.
    eprintln!(
        "large header: {header_len} bytes, {COUNT} tensors, open {opened:?}, {COUNT} lookups {looked_up:?}"
    );
}
