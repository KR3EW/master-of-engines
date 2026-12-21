//! Builds the list of frequent tokens that a cheap draft head reads (the draft short list).
//!
//! ```text
//! cargo run --release -p moe-engine --example frequent_tokens -- /path/to/tekken.json \
//!     --source en:CC0-1.0:eval/corpus/technical/04-caching.txt \
//!     --source de:Apache-2.0:bench/system/agent-system.de.md ... \
//!     [--held-out en-prose:eval/corpus/prose-en/01-lighthouse.txt ...] \
//!     [--keep 4096] --out crates/moe-engine/data/mistral5-nano-frequent-tokens.json
//! ```
//!
//! Every `--source` is `<category>:<licence>:<path>` with category `en`, `de`, `code` or
//! `mixed`. A file ending in `.chat.json` contributes the text of its messages. The tokens of
//! every source are counted per category; the output holds
//!
//! - `always`: tokens a draft must be able to name in any text, taken from the vocabulary
//!   itself: the control tokens of the prompt format, whitespace-only tokens, punctuation-only
//!   tokens up to three characters, digits, and the most frequent word starts of the sources;
//! - `lists.en`, `lists.de`, `lists.code`: tokens by descending count in that category;
//! - `lists.mixed`: tokens by descending sum of their shares in the three categories, so that
//!   each category weighs the same however much text it has;
//! - `fill`: where a longer list continues once the counts run out (ascending token ids after
//!   the special and byte tokens: byte-pair merges are numbered in the order they were learnt).
//!
//! The draft short list of a conversation is `always`, then `mixed` up to the wanted size, plus
//! the tokens of the conversation itself (see the engine's short list).
//!
//! `--held-out <name>:<path>` files are not counted. For each of them the tool reports how many
//! of the text's tokens a list of 256, 1,024, 2,048 and 4,096 frequent tokens plus the last
//! 2,048 distinct tokens of the text before them would have contained (the coverage).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::process::ExitCode;

use moe_tokenizer::{PromptFormat, Tekken};
use serde_json::{Value, json};

type AnyError = Box<dyn std::error::Error>;

const CATEGORIES: [&str; 3] = ["en", "de", "code"];

struct Source {
    category: String,
    licence: String,
    path: String,
}

struct Args {
    tekken: String,
    sources: Vec<Source>,
    held_out: Vec<(String, String)>,
    keep: usize,
    keep_filled: usize,
    out: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut tekken = None;
    let mut sources = Vec::new();
    let mut held_out = Vec::new();
    let mut keep = 4096;
    let mut keep_filled = 16384;
    let mut out = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--source" => {
                let spec = args
                    .next()
                    .ok_or("--source needs <category>:<licence>:<path>")?;
                let mut parts = spec.splitn(3, ':');
                let (Some(category), Some(licence), Some(path)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    return Err(format!("--source {spec}: want <category>:<licence>:<path>"));
                };
                if !CATEGORIES.contains(&category) && category != "mixed" {
                    return Err(format!("--source {spec}: unknown category {category}"));
                }
                sources.push(Source {
                    category: category.to_string(),
                    licence: licence.to_string(),
                    path: path.to_string(),
                });
            }
            "--held-out" => {
                let spec = args.next().ok_or("--held-out needs <name>:<path>")?;
                let (name, path) = spec
                    .split_once(':')
                    .ok_or(format!("--held-out {spec}: want <name>:<path>"))?;
                held_out.push((name.to_string(), path.to_string()));
            }
            "--keep" => {
                keep = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--keep needs a number")?;
            }
            "--keep-filled" => {
                keep_filled = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--keep-filled needs a number")?;
            }
            "--out" => out = Some(args.next().ok_or("--out needs a path")?),
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ if tekken.is_none() => tekken = Some(arg),
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    Ok(Args {
        tekken: tekken.ok_or("usage: frequent_tokens <tekken.json> --source ... --out <file>")?,
        sources,
        held_out,
        keep,
        keep_filled,
        out,
    })
}

/// The text of a file; for a `.chat.json` file the contents of its messages, one per line.
fn read_text(path: &str) -> Result<String, AnyError> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    if !path.ends_with(".chat.json") {
        return Ok(raw);
    }
    let value: Value = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    for message in value["messages"].as_array().into_iter().flatten() {
        if let Some(content) = message["content"].as_str() {
            text.push_str(content);
            text.push('\n');
        }
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            text.push_str(call["function"]["arguments"].as_str().unwrap_or_default());
            text.push('\n');
        }
    }
    Ok(text)
}

fn sha256_of_file(path: &str) -> Result<String, AnyError> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(sha256_hex(&bytes))
}

/// SHA-256 (FIPS 180-4), small and dependency-free; used only to name the tokenizer.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *state = state.wrapping_add(value);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

/// First id of the vocabulary fill: after the special tokens and the 256 byte tokens.
fn fill_from(tekken: &Tekken) -> u32 {
    tekken.num_special_tokens() + 256
}

/// Tokens by descending score, ties by ascending id.
fn ranked(scores: &HashMap<u32, f64>) -> Vec<u32> {
    let mut all: Vec<(u32, f64)> = scores.iter().map(|(&t, &s)| (t, s)).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all.into_iter().map(|(t, _)| t).collect()
}

/// The vocabulary-derived part of the list.
fn always_tokens(
    tekken: &Tekken,
    word_starts: &[u32],
    seen: &HashMap<u32, u64>,
) -> Result<(Vec<u32>, Value), AnyError> {
    let format = PromptFormat::new(tekken)?;
    let c = format.control_tokens();
    let mut control: Vec<u32> = vec![
        c.bos,
        c.eos,
        c.begin_inst,
        c.end_inst,
        c.begin_system,
        c.end_system,
        c.begin_tools,
        c.end_tools,
        c.begin_tool_results,
        c.end_tool_results,
        c.tool_calls,
        c.args,
        c.begin_model_settings,
        c.end_model_settings,
    ];
    control.extend(c.begin_think);
    control.extend(c.end_think);
    control.extend(c.call_id);
    let (mut whitespace, mut punctuation, mut digits) = (Vec::new(), Vec::new(), Vec::new());
    for id in 0..tekken.vocab_size() {
        if tekken.is_special(id) {
            continue;
        }
        let Some(bytes) = tekken.token_bytes(id) else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(bytes) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let chars = text.chars().count();
        let count = seen.get(&id).copied().unwrap_or(0);
        if text
            .chars()
            .all(|ch| ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r')
        {
            // Runs of spaces and line breaks up to eight characters, and longer ones that the
            // texts use.
            if chars <= 4 || count >= 2 {
                whitespace.push(id);
            }
        } else if text.chars().all(|ch| ch.is_ascii_digit()) {
            // Single digits always, longer numbers if the texts use them.
            if chars == 1 || count >= 4 {
                digits.push(id);
            }
        } else if text
            .chars()
            .all(|ch| ch.is_ascii_punctuation() || ch == ' ' || ch == '\n')
            && text.chars().any(|ch| ch.is_ascii_punctuation())
        {
            // Single punctuation marks (with or without a space) always, short combinations
            // if the texts use them.
            let marks = text.chars().filter(|ch| ch.is_ascii_punctuation()).count();
            if (marks == 1 && chars <= 2) || (chars <= 3 && count >= 3) {
                punctuation.push(id);
            }
        }
    }
    let mut all: Vec<u32> = Vec::new();
    let mut seen = HashSet::new();
    for id in control
        .iter()
        .chain(&whitespace)
        .chain(&digits)
        .chain(&punctuation)
        .chain(word_starts)
    {
        if seen.insert(*id) {
            all.push(*id);
        }
    }
    let parts = json!({
        "control": control.len(),
        "whitespace": whitespace.len(),
        "digits": digits.len(),
        "punctuation": punctuation.len(),
        "word_starts": word_starts.len(),
    });
    Ok((all, parts))
}

/// Share of the tokens of `text` that a list of `frequent` plus the last `context` distinct
/// tokens before them contains.
fn coverage(tokens: &[u32], frequent: &HashSet<u32>, context: usize) -> f64 {
    let mut recent: VecDeque<u32> = VecDeque::new();
    let mut in_recent: HashMap<u32, usize> = HashMap::new();
    let mut hits = 0usize;
    for &t in tokens {
        if frequent.contains(&t) || in_recent.contains_key(&t) {
            hits += 1;
        }
        if !frequent.contains(&t) {
            *in_recent.entry(t).or_default() += 1;
            recent.push_back(t);
            while in_recent.len() > context {
                let Some(old) = recent.pop_front() else {
                    break;
                };
                if let Some(n) = in_recent.get_mut(&old) {
                    *n -= 1;
                    if *n == 0 {
                        in_recent.remove(&old);
                    }
                }
            }
        }
    }
    if tokens.is_empty() {
        0.0
    } else {
        hits as f64 / tokens.len() as f64
    }
}

fn run() -> Result<(), AnyError> {
    let args = parse_args()?;
    let tekken = Tekken::from_file(&args.tekken)?;
    let tekken_sha = sha256_of_file(&args.tekken)?;
    let mut counts: BTreeMap<String, HashMap<u32, u64>> = BTreeMap::new();
    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    let mut word_start_counts: HashMap<u32, u64> = HashMap::new();
    let mut sources = Vec::new();
    for source in &args.sources {
        let text = read_text(&source.path)?;
        let tokens = tekken.encode(&text)?;
        let entry = counts.entry(source.category.clone()).or_default();
        for &t in &tokens {
            *entry.entry(t).or_default() += 1;
        }
        // A word start is a token that begins with a space or follows a line break.
        let mut previous_newline = true;
        for &t in &tokens {
            let bytes = tekken.token_bytes(t).unwrap_or_default();
            let starts_word = bytes.first().is_some_and(|b| *b == b' ')
                && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
                || previous_newline && bytes.first().is_some_and(u8::is_ascii_alphabetic);
            if starts_word && source.category != "code" {
                *word_start_counts.entry(t).or_default() += 1;
            }
            previous_newline = bytes.last() == Some(&b'\n');
        }
        *totals.entry(source.category.clone()).or_default() += tokens.len() as u64;
        sources.push(json!({
            "path": source.path,
            "category": source.category,
            "licence": source.licence,
            "tokens": tokens.len(),
            "sha256": sha256_hex(text.as_bytes()),
        }));
        eprintln!(
            "{:6} tokens  {}  {}",
            tokens.len(),
            source.category,
            source.path
        );
    }
    // Mixed sources count half for English and half for German.
    if let Some(mixed) = counts.remove("mixed") {
        let n = totals.remove("mixed").unwrap_or(0);
        for category in ["en", "de"] {
            let entry = counts.entry(category.to_string()).or_default();
            for (&t, &c) in &mixed {
                *entry.entry(t).or_default() += c;
            }
            *totals.entry(category.to_string()).or_default() += n;
        }
    }
    let mut lists = serde_json::Map::new();
    let mut mixed_score: HashMap<u32, f64> = HashMap::new();
    for category in CATEGORIES {
        let entry = counts.get(category).cloned().unwrap_or_default();
        let total = totals.get(category).copied().unwrap_or(0).max(1) as f64;
        let scores: HashMap<u32, f64> = entry
            .iter()
            .filter(|(_, c)| **c >= 2)
            .map(|(&t, &c)| (t, c as f64))
            .collect();
        for (&t, &c) in &entry {
            *mixed_score.entry(t).or_default() += c as f64 / total;
        }
        let list: Vec<u32> = ranked(&scores).into_iter().take(args.keep / 2).collect();
        lists.insert(category.to_string(), json!(list));
    }
    let mixed: Vec<u32> = ranked(&mixed_score).into_iter().take(args.keep).collect();
    lists.insert("mixed".to_string(), json!(mixed.clone()));
    // The tokenizer's own order: byte-pair merges are numbered in the order they were learnt,
    // which follows their frequency in the tokenizer's training text. The counted list first,
    // then the vocabulary in that order, fills a long list where the counts run out.
    let mut filled: Vec<u32> = mixed.clone();
    let mut in_filled: HashSet<u32> = filled.iter().copied().collect();
    for id in 0..tekken.vocab_size() {
        if filled.len() >= args.keep_filled {
            break;
        }
        if id < fill_from(&tekken) {
            continue;
        }
        if in_filled.insert(id) {
            filled.push(id);
        }
    }

    let word_start_scores: HashMap<u32, f64> = word_start_counts
        .iter()
        .filter(|(_, c)| **c >= 3)
        .map(|(&t, &c)| (t, c as f64))
        .collect();
    let word_starts: Vec<u32> = ranked(&word_start_scores).into_iter().take(128).collect();
    // Counts of the prose categories only: code uses numbers and symbol runs that prose
    // never needs.
    let mut seen: HashMap<u32, u64> = HashMap::new();
    for entry in ["en", "de"].iter().filter_map(|c| counts.get(*c)) {
        for (&t, &c) in entry {
            *seen.entry(t).or_default() += c;
        }
    }
    let (always, always_parts) = always_tokens(&tekken, &word_starts, &seen)?;

    // Coverage of held-out texts.
    let mut held_out = Vec::new();
    for (name, path) in &args.held_out {
        let tokens = tekken.encode(&read_text(path)?)?;
        let mut row = serde_json::Map::new();
        row.insert("name".into(), json!(name));
        row.insert("path".into(), json!(path));
        row.insert("tokens".into(), json!(tokens.len()));
        row.insert(
            "context_2048_only".into(),
            json!(coverage(&tokens, &HashSet::new(), 2048)),
        );
        for n in [0usize, 256, 1024, 2048, 4096, 8192, 16384, 32768] {
            let list: HashSet<u32> = always
                .iter()
                .chain(filled.iter().take(n))
                .copied()
                .collect();
            row.insert(
                format!("always_and_mixed_{n}_plus_context_2048"),
                json!(coverage(&tokens, &list, 2048)),
            );
            row.insert(format!("list_size_{n}"), json!(list.len()));
        }
        held_out.push(Value::Object(row));
    }
    let out = json!({
        "format": "moe-frequent-tokens/1",
        "about": "Frequent tokens of the Mistral 5 Nano tokenizer for the draft short list. \
                  Counted by crates/moe-engine/examples/frequent_tokens.rs over texts of this \
                  repository only; see sources.",
        "vocabulary_file_sha256": tekken_sha,
        "vocab_size": tekken.vocab_size(),
        "licence": "Apache-2.0 (the token counts; the counted texts keep their own licences)",
        "sources": sources,
        "tokens_counted": totals,
        "always_parts": always_parts,
        "always": always,
        "fill": {
            "rule": "after `always` and `lists.mixed`, ascending token ids from `from` on that \
                     are not listed yet (the order in which the tokenizer learnt its merges)",
            "from": fill_from(&tekken),
        },
        "lists": lists,
        "held_out_coverage": held_out,
    });
    let text = serde_json::to_string(&out)? + "\n";
    match &args.out {
        Some(path) => {
            std::fs::write(path, &text).map_err(|e| format!("{path}: {e}"))?;
            eprintln!("wrote {path} ({} bytes)", text.len());
        }
        None => print!("{text}"),
    }
    for row in &held_out {
        eprintln!("{row}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("frequent_tokens: {error}");
            ExitCode::FAILURE
        }
    }
}
