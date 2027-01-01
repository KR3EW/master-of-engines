//! Times masks over the vocabulary of a model.
//!
//! Usage: `mask_times <tekken.json> [rounds]`

use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};

use moe_grammar::{Grammar, GrammarMask, TokenMask, Vocabulary};
use moe_tokenizer::Tekken;

const PERSON: &str = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,"maximum":130},
    "email":{"type":"string","maxLength":60},"role":{"enum":["admin","editor","viewer"]},"tags":{"type":"array","items":{"type":"string"}},
    "address":{"type":"object","properties":{"street":{"type":"string"},"city":{"type":"string"},"zip":{"type":"string","minLength":5,"maxLength":5}},
    "required":["street","city"],"additionalProperties":false},"score":{"type":"number","minimum":0,"maximum":1}},
    "required":["name","age","role","tags"],"additionalProperties":false}"#;

const TREE: &str = r##"{"type":"object","properties":{"kind":{"const":"node"},"text":{"type":"string"},"children":{"type":"array","items":
    {"anyOf":[{"$ref":"#"},{"type":"object","properties":{"kind":{"const":"leaf"},"value":{"type":["number","string","null"]}},
    "required":["kind","value"],"additionalProperties":false}]}}},"required":["kind","children"],"additionalProperties":false}"##;

const PERSON_TEXT: &str = r#"{"name": "Ada Lovelace", "age": 36, "email": "ada@example.org", "role": "editor", "tags": ["mathematics", "poetry", "analytical engine"], "address": {"street": "12 St James's Square", "city": "London", "zip": "12345"}, "score": 0.875}"#;

const TREE_TEXT: &str = r#"{
  "kind": "node",
  "text": "The first paragraph explains, in a few words, why the second one is needed.",
  "children": [
    {"kind": "leaf", "value": 12.5},
    {"kind": "leaf", "value": "a longer piece of text with \"quotes\" and an umlaut: ü"},
    {"kind": "node", "children": [{"kind": "leaf", "value": null}, {"kind": "node", "text": "", "children": []}]}
  ]
}"#;

const FREE_TEXT: &str = r#"{"path": "src/main.rs", "edits": [{"line": 10, "old": "let x = 1;", "new": "let x: u32 = 1;\nlet y = x + 2;"}, {"line": 24, "old": "", "new": "// done"}], "options": {"dry_run": false, "retries": 3, "ratio": -1.25e-3}}"#;

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let path = arguments
        .next()
        .ok_or("usage: mask_times <tekken.json> [rounds]")?;
    let rounds: usize = arguments.next().map_or(Ok(20), |n| n.parse())?;
    let tokenizer = Tekken::from_file(path)?;
    let time = Instant::now();
    let texts = (0..tokenizer.vocab_size()).map(|token| tokenizer.token_bytes(token));
    let vocabulary = Arc::new(Vocabulary::new(texts)?);
    println!(
        "vocabulary: {} tokens in {:?}",
        vocabulary.len(),
        time.elapsed()
    );

    let cases = [
        ("person", Some(PERSON), PERSON_TEXT),
        ("tree", Some(TREE), TREE_TEXT),
        ("json_object", None, FREE_TEXT),
    ];
    let mut all_cold = Vec::new();
    let mut all_warm = Vec::new();
    for (name, schema, text) in cases {
        let tokens = tokenizer.encode(text)?;
        let mut cold = Vec::new();
        let mut warm = Vec::new();
        let mut accept = Vec::new();
        for _ in 0..rounds {
            let grammar = Arc::new(match schema {
                Some(schema) => Grammar::json_schema(schema)?,
                None => Grammar::json_object(),
            });
            // Nothing remembered at first, everything the second time.
            let fresh = GrammarMask::new(grammar, vocabulary.clone());
            for times in [&mut cold, &mut warm] {
                let mut mask = fresh.clone();
                let mut allowed = vec![0; vocabulary.words()];
                for &token in &tokens {
                    let time = Instant::now();
                    mask.fill(&mut allowed);
                    times.push(time.elapsed());
                    let time = Instant::now();
                    mask.accept(token)?;
                    accept.push(time.elapsed());
                }
                assert!(mask.may_end());
            }
        }
        println!("{name}: {} tokens", tokens.len());
        report("  first use ", &mut cold);
        report("  again     ", &mut warm);
        report("  accept    ", &mut accept);
        all_cold.extend(cold);
        all_warm.extend(warm);
    }
    println!("all");
    report("  first use ", &mut all_cold);
    report("  again     ", &mut all_warm);
    Ok(())
}

fn report(name: &str, times: &mut [Duration]) {
    times.sort_unstable();
    let micros = |time: Duration| time.as_secs_f64() * 1e6;
    let at = |share: f64| micros(times[((times.len() - 1) as f64 * share) as usize]);
    let mean = micros(times.iter().sum()) / times.len() as f64;
    println!(
        "{name} mean {mean:7.1} us, median {:7.1}, p90 {:7.1}, p99 {:7.1}, max {:7.1}",
        at(0.5),
        at(0.9),
        at(0.99),
        at(1.0)
    );
}
