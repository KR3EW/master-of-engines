//! Ranks the tail of the draft panel: the rows of the output head a draft can name in every text.
//!
//! ```text
//! python3 crates/moe-engine/scripts/draft_words_sources.py SOURCES
//! cargo run --release -p moe-engine --example draft_words -- /path/to/tekken.json SOURCES \\
//!     crates/moe-vk/src/draft_frequency.txt [--held-out NAME:FILE ...]
//! ```
//!
//! The first [`STEM`] rows stay as they are (`frequent_tokens`, sources of this project, mostly
//! code). The rest are the most frequent other tokens of the fetched texts. The score of a token
//! is the sum of its shares in the groups, German and English with the same weight, chat twice
//! that of the other kinds. Ties go to the smaller token. The file is rewritten in place;
//! running it again gives the same bytes.
//!
//! `--held-out` files are not counted: for each the tool reports the share of tokens that are
//! neither in the panel nor earlier in the text, so that no draft could name them.

use std::collections::{BTreeMap, HashSet};

use moe_tokenizer::Tekken;

const STEM: usize = 19_872;
const PANEL: usize = 32_768;
/// Below are the control and byte tokens; the stem has those that matter.
const FIRST: u32 = 1000;
const GROUPS: [(&str, f64); 6] = [
    ("de-chat", 2.0),
    ("en-chat", 2.0),
    ("de-eu", 1.0),
    ("en-eu", 1.0),
    ("de-own", 1.0),
    ("en-own", 1.0),
];

type AnyError = Box<dyn std::error::Error>;

fn main() -> Result<(), AnyError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tekken, dir, list, rest @ ..] = args.as_slice() else {
        return Err("usage: draft_words TEKKEN SOURCES LIST [--held-out NAME:FILE ...]".into());
    };
    let tekken = Tekken::from_file(tekken)?;
    let old = std::fs::read_to_string(list)?;
    let mut ids: Vec<u32> = old
        .split_ascii_whitespace()
        .take(STEM)
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if ids.len() != STEM {
        return Err("the list lacks its stem".into());
    }
    let mut score = BTreeMap::<u32, f64>::new();
    for (group, weight) in GROUPS {
        let mut count = BTreeMap::<u32, u64>::new();
        let text = std::fs::read_to_string(format!("{dir}/{group}.txt"))?;
        for part in text.split("\n\n") {
            for token in tekken.encode(part)? {
                *count.entry(token).or_default() += 1;
            }
        }
        let all: u64 = count.values().sum();
        println!("{group}: {all} tokens, {} different", count.len());
        for (token, n) in count {
            *score.entry(token).or_default() += weight * n as f64 / all as f64;
        }
    }
    let mut listed: HashSet<u32> = ids.iter().copied().collect();
    let mut ranked: Vec<(u32, f64)> = score.into_iter().filter(|(t, _)| *t >= FIRST).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for (token, _) in ranked {
        if ids.len() == PANEL {
            break;
        }
        if listed.insert(token) {
            ids.push(token);
        }
    }
    if ids.len() != PANEL {
        return Err("too few different tokens in the sources".into());
    }
    let lines: Vec<String> = ids
        .chunks(16)
        .map(|c| c.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))
        .collect();
    std::fs::write(list, lines.join("\n") + "\n")?;

    for pair in rest.chunks(2) {
        let [flag, spec] = pair else {
            return Err("--held-out needs NAME:FILE".into());
        };
        let (name, file) = spec
            .split_once(':')
            .filter(|_| flag == "--held-out")
            .ok_or("expected --held-out NAME:FILE")?;
        let tokens = tekken.encode(&std::fs::read_to_string(file)?)?;
        let mut seen = HashSet::new();
        let missing = tokens
            .iter()
            .filter(|t| seen.insert(**t) && !listed.contains(t))
            .count();
        let share = 100.0 * missing as f64 / tokens.len().max(1) as f64;
        println!(
            "{name}: {share:.1} % of {} tokens cannot be named",
            tokens.len()
        );
    }
    Ok(())
}
