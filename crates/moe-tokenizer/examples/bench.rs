//! Measures loading, encoding and decoding speed on one core.
//!
//! Usage: `cargo run --release -p moe-tokenizer --example bench -- [--no-regex] <tekken.json> [text-file]...`
//!
//! Every text file is repeated or cut to one megabyte. Without text files a
//! built-in sample (prose, code, JSON, digits) is used. Each number is the
//! best of several runs. `--no-regex` skips the comparison with the regex
//! engine, which needs minutes on inputs such as a megabyte of digits.

use std::hint::black_box;
use std::time::{Duration, Instant};

use moe_tokenizer::{SpecialTokenPolicy, Tekken};

const SAMPLE: &str = r#"Der Tokenizer zerlegt den Text zuerst in Wörter, Zahlen und Satzzeichen. Danach werden die Bytes
jedes Stücks so lange zusammengefasst, bis kein Paar mehr im Vokabular steht; das dauert bei 1234567 Zeichen
ungefähr 0,25 Sekunden. Größere Eingaben, etwa ein Protokoll mit 48.000 Zeilen, laufen genauso durch.
The quick check compares every id with the reference output. If a single token differs, the run fails and
prints the first ten cases, which keeps the feedback loop short even for inputs of 20,000 strings.

fn encode_piece(piece: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
    if let Some(rank) = lookup(piece) {
        out.push(rank + OFFSET);
        return Ok(());
    }
    for (index, window) in piece.windows(2).enumerate() {
        println!("{index}: {:02x}{:02x}", window[0], window[1]);
    }
    Err(Error::NotFound)
}

{"name": "get_weather", "arguments": {"city": "Köln", "days": 3, "units": "metric"}, "id": 1048576}
| Stufe | Bits | GB je Token | tok/s |
|-------|------|-------------|-------|
| exact | 16   | 9.3         | 25    |
| fast  | 4    | 3.0         | 66    |
"#;

fn megabyte(text: &str) -> String {
    let mut out = String::with_capacity(1 << 20);
    while out.len() < 1 << 20 {
        out.push_str(text);
    }
    let mut end = 1 << 20;
    while !out.is_char_boundary(end) {
        end -= 1;
    }
    out.truncate(end);
    out
}

fn best<T>(runs: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut result = None;
    let mut fastest = Duration::MAX;
    for _ in 0..runs {
        let start = Instant::now();
        let value = black_box(f());
        fastest = fastest.min(start.elapsed());
        result = Some(value);
    }
    match result {
        Some(value) => (fastest, value),
        None => unreachable!("runs is never zero"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let with_regex = !args.iter().any(|arg| arg == "--no-regex");
    args.retain(|arg| arg != "--no-regex");
    let Some(path) = args.first() else {
        eprintln!("usage: bench [--no-regex] <tekken.json> [text-file]...");
        std::process::exit(2);
    };

    let data = std::fs::read(path)?;
    let (read, _) = best(5, || std::fs::read(path).map(|d| d.len()));
    let (parse, tokenizer) = best(7, || Tekken::from_slice(&data));
    let tokenizer = tokenizer?;
    println!(
        "file: {:.1} MB, read {:.1} ms, parse and build {:.1} ms",
        data.len() as f64 / 1e6,
        ms(read),
        ms(parse)
    );
    println!("{tokenizer:?}");

    let mut inputs: Vec<(String, String)> = Vec::new();
    if args.len() == 1 {
        inputs.push(("built-in sample".to_owned(), megabyte(SAMPLE)));
    }
    for file in &args[1..] {
        inputs.push((
            file.clone(),
            megabyte(&String::from_utf8_lossy(&std::fs::read(file)?)),
        ));
    }

    let regex = if with_regex {
        Tekken::from_slice(&data)?.with_regex_pretokenizer().ok()
    } else {
        None
    };
    for (name, text) in &inputs {
        let (time, ids) = best(15, || tokenizer.encode(text));
        let ids = ids?;
        let seconds = time.as_secs_f64();
        println!(
            "{name}\n  encode: {:.2} ms, {:.1} MB/s, {:.2} M tokens/s ({} tokens, {:.2} bytes/token)",
            ms(time),
            text.len() as f64 / 1e6 / seconds,
            ids.len() as f64 / 1e6 / seconds,
            ids.len(),
            text.len() as f64 / ids.len() as f64,
        );
        let (time, pieces) = best(15, || tokenizer.count_pieces(text));
        let pieces = pieces?;
        println!(
            "  pre-tokenizer alone: {:.2} ms, {:.0} MB/s ({} pieces, {:.2} tokens/piece)",
            ms(time),
            text.len() as f64 / 1e6 / time.as_secs_f64(),
            pieces,
            ids.len() as f64 / pieces as f64,
        );
        if let Some(regex) = &regex {
            let (time, _) = best(3, || regex.count_pieces(text));
            println!("  pre-tokenizer alone, regex engine: {:.2} ms", ms(time));
            let (time, regex_ids) = best(3, || regex.encode(text));
            match regex_ids {
                Ok(regex_ids) => println!(
                    "  encode with regex engine: {:.2} ms, {:.2} M tokens/s, same ids: {}",
                    ms(time),
                    regex_ids.len() as f64 / 1e6 / time.as_secs_f64(),
                    regex_ids == ids
                ),
                Err(error) => println!("  encode with regex engine failed: {error}"),
            }
        }
        let (time, decoded) = best(15, || tokenizer.decode(&ids, SpecialTokenPolicy::Ignore));
        println!(
            "  decode: {:.2} ms, {:.1} M tokens/s, round trip ok: {}",
            ms(time),
            ids.len() as f64 / 1e6 / time.as_secs_f64(),
            decoded? == *text
        );
        let (time, streamed) = best(5, || {
            let mut decoder = tokenizer.stream_decoder(SpecialTokenPolicy::Ignore);
            let mut out = String::with_capacity(text.len());
            for &id in &ids {
                if decoder.push_into(id, &mut out).is_err() {
                    break;
                }
            }
            out.push_str(&decoder.finish());
            out
        });
        println!(
            "  stream decode: {:.2} ms, {:.1} M tokens/s, same text: {}",
            ms(time),
            ids.len() as f64 / 1e6 / time.as_secs_f64(),
            streamed == *text
        );
    }
    Ok(())
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}
