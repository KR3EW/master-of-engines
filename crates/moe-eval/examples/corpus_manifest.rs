//! Verifies the corpus against its manifest, or rewrites the hashes after a deliberate change.
//!
//! ```sh
//! cargo run -p moe-eval --example corpus_manifest -- eval/corpus            # verify
//! cargo run -p moe-eval --example corpus_manifest -- eval/corpus --refresh  # rewrite hashes
//! ```

use std::path::Path;
use std::process::ExitCode;

use moe_eval::corpus::CorpusManifest;

fn run(dir: &Path, refresh: bool) -> moe_eval::Result<()> {
    let mut manifest = CorpusManifest::read(dir)?;
    if refresh {
        manifest.refresh(dir)?;
        manifest.write(dir)?;
    }
    for (name, info) in &manifest.sets {
        manifest.load_set(dir, name)?;
        println!(
            "{name}: {} files, {} bytes, {} words, digest {}",
            info.files, info.bytes, info.words, info.sha256
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, refresh) = match args.as_slice() {
        [dir] => (dir, false),
        [dir, flag] if flag == "--refresh" => (dir, true),
        _ => {
            eprintln!("usage: corpus_manifest <corpus-directory> [--refresh]");
            return ExitCode::from(2);
        }
    };
    match run(Path::new(dir), refresh) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
