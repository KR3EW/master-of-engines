//! Counts the tokens of the corpus with a tekken tokenizer file (feature `tekken`).
//!
//! ```sh
//! cargo run --release -p moe-eval --features tekken --example corpus_tokens -- \
//!     eval/corpus /path/to/model/tekken.json
//! ```

use std::path::Path;
use std::process::ExitCode;

use moe_eval::corpus::{CorpusManifest, Tokenizer};
use moe_eval::describe::tokens_digest;
use moe_eval::tekken::TekkenTokenizer;

fn run(corpus: &Path, tokenizer: &Path) -> moe_eval::Result<()> {
    let tokenizer = TekkenTokenizer::from_file(tokenizer, true)?;
    println!(
        "tokenizer {} (vocabulary {})",
        tokenizer.id(),
        tokenizer.vocab()
    );
    let manifest = CorpusManifest::read(corpus)?;
    for name in manifest.sets.keys() {
        let set = manifest.load_set(corpus, name)?;
        let texts = set.tokenize(&tokenizer, None)?;
        let total: usize = texts.iter().map(|t| t.tokens.len()).sum();
        let longest = texts.iter().map(|t| t.tokens.len()).max().unwrap_or(0);
        println!(
            "{name}: {} texts, {total} tokens (longest text {longest}), tokens digest {}",
            texts.len(),
            tokens_digest(&texts)
        );
        if name == "full" {
            for text in &texts {
                println!("  {:<40} {:>6}", text.id, text.tokens.len());
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [corpus, tokenizer] = args.as_slice() else {
        eprintln!("usage: corpus_tokens <corpus-directory> <tekken.json>");
        return ExitCode::from(2);
    };
    match run(Path::new(corpus), Path::new(tokenizer)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
