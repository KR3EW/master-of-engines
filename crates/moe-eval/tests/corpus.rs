//! The corpus in the repository must match its manifest and meet the size rules.

use std::path::PathBuf;

use moe_eval::corpus::{ByteTokenizer, CorpusManifest, MAX_FILE_BYTES, load_corpus};

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus")
}

#[test]
fn every_file_matches_the_manifest() {
    let dir = corpus_dir();
    let manifest = CorpusManifest::read(&dir).unwrap();
    let full = manifest.load_set(&dir, "full").unwrap();
    let small = manifest.load_set(&dir, "small").unwrap();
    assert_eq!(full.texts.len(), manifest.files.len());
    assert!(full.texts.len() >= 43, "{}", full.texts.len());
    assert!(small.texts.len() >= 8 && small.texts.len() < full.texts.len());
    assert_ne!(full.sha256, small.sha256);
    // Every text of the small set is part of the full set.
    for text in &small.texts {
        assert!(full.texts.iter().any(|t| t.id == text.id), "{}", text.id);
    }
}

#[test]
fn nothing_on_disk_is_missing_from_the_manifest() {
    fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, out);
            } else if path.parent() != Some(root) {
                let relative = path.strip_prefix(root).unwrap();
                out.push(relative.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    let dir = corpus_dir();
    let manifest = CorpusManifest::read(&dir).unwrap();
    let mut on_disk = Vec::new();
    walk(&dir, &dir, &mut on_disk);
    on_disk.sort();
    let listed: Vec<String> = manifest.files.iter().map(|f| f.path.clone()).collect();
    assert_eq!(on_disk, listed);
}

#[test]
fn size_and_coverage_rules() {
    let dir = corpus_dir();
    let manifest = CorpusManifest::read(&dir).unwrap();
    let total: u64 = manifest.files.iter().map(|f| f.bytes).sum();
    assert!(total < 2_000_000, "corpus has {total} bytes");
    assert!(manifest.files.iter().all(|f| f.bytes < MAX_FILE_BYTES));
    assert_eq!(manifest.license, "CC0-1.0");

    let count = |category: &str| {
        manifest
            .files
            .iter()
            .filter(|f| f.category == category)
            .count()
    };
    for category in [
        "prose-de",
        "prose-en",
        "technical",
        "chat",
        "code",
        "structured",
        "tables",
        "numbers",
        "mixed",
    ] {
        assert!(count(category) >= 4, "{category}");
    }
    assert_eq!(count("long"), 3);
    for format in ["rust", "python", "c", "typescript"] {
        assert!(
            manifest.files.iter().any(|f| f.format == format),
            "{format}"
        );
    }

    // Regular texts have roughly 300 to 800 words (a line of JSON counts as few "words", so
    // structured data is exempt); long texts are clearly longer.
    let regular: Vec<_> = manifest
        .files
        .iter()
        .filter(|f| f.category != "long")
        .collect();
    assert!(regular.len() >= 40);
    for file in &regular {
        if file.category != "structured" {
            assert!(
                (300..=800).contains(&file.words),
                "{}: {}",
                file.path,
                file.words
            );
        }
    }
    for file in manifest.files.iter().filter(|f| f.category == "long") {
        assert!(file.words >= 1400, "{}: {}", file.path, file.words);
    }
    // Every chat starts with a system message.
    let full = manifest.load_set(&dir, "full").unwrap();
    for text in full.texts.iter().filter(|t| t.format == "chat") {
        assert!(
            text.plain_text().unwrap().starts_with("<system>\n"),
            "{}",
            text.id
        );
    }
}

#[test]
fn tokenizes_with_a_cut() {
    let small = load_corpus(&corpus_dir(), "small").unwrap();
    let all = small.tokenize(&ByteTokenizer, None).unwrap();
    let cut = small.tokenize(&ByteTokenizer, Some(100)).unwrap();
    assert_eq!(all.len(), small.texts.len());
    assert!(all.iter().all(|t| t.tokens.len() > 1000));
    assert!(cut.iter().all(|t| t.tokens.len() == 100));
    assert_eq!(cut[0].tokens[..], all[0].tokens[..100]);
    assert!(small.tokenize(&ByteTokenizer, Some(1)).is_err());
}

#[test]
fn a_changed_file_is_detected() {
    let dir = corpus_dir();
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("corpus-tamper");
    let _ = std::fs::remove_dir_all(&scratch);
    let manifest = CorpusManifest::read(&dir).unwrap();
    for file in &manifest.files {
        let target = scratch.join(&file.path);
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::copy(dir.join(&file.path), &target).unwrap();
    }
    std::fs::copy(dir.join("manifest.json"), scratch.join("manifest.json")).unwrap();
    assert!(load_corpus(&scratch, "small").is_ok());

    let victim = scratch.join(
        &manifest
            .files
            .iter()
            .find(|f| f.sets.len() == 2)
            .unwrap()
            .path,
    );
    let mut bytes = std::fs::read(&victim).unwrap();
    let last = bytes.len() - 2;
    bytes[last] ^= 1;
    std::fs::write(&victim, &bytes).unwrap();
    let error = load_corpus(&scratch, "small").unwrap_err().to_string();
    assert!(error.contains("differs from the manifest"), "{error}");

    // The maintenance path recomputes the hashes; afterwards the set digest is another one.
    let mut refreshed = CorpusManifest::read(&scratch).unwrap();
    refreshed.refresh(&scratch).unwrap();
    assert_ne!(
        refreshed.sets["small"].sha256,
        manifest.sets["small"].sha256
    );
    refreshed.write(&scratch).unwrap();
    assert!(load_corpus(&scratch, "small").is_ok());
}
