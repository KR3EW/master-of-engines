//! The vocabulary of the model. Needs the folder of a model with a
//! `tekken.json` in `MOE_TINY_MODEL_DIR`.

mod common;
#[path = "common/slow.rs"]
mod slow;

use std::path::Path;
use std::sync::Arc;

use common::{Random, has, schema_mask};
use moe_grammar::{TokenMask, Vocabulary};
use moe_tokenizer::Tekken;

const SCHEMAS: [&str; 4] = [
    "true",
    r#"{"type":"string","minLength":3,"maxLength":40}"#,
    r#"{"type":"object","properties":{"age":{"type":"integer","minimum":0,"maximum":130},"color":{"enum":["red","green","light blue"]},
        "name":{"type":"string","maxLength":20},"scores":{"type":"array","items":{"type":"number"},"maxItems":3}},
        "required":["age","name"],"additionalProperties":false}"#,
    r##"{"type":"object","properties":{"children":{"type":"array","items":{"$ref":"#"}},"name":{"type":"string"}},"required":["children"]}"##,
];

fn load() -> Option<(Tekken, Arc<Vocabulary>)> {
    let Some(folder) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        println!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let tokenizer = Tekken::from_file(Path::new(&folder).join("tekken.json")).unwrap();
    let texts = (0..tokenizer.vocab_size()).map(|token| tokenizer.token_bytes(token));
    let vocabulary = Arc::new(Vocabulary::new(texts).unwrap());
    Some((tokenizer, vocabulary))
}

#[test]
fn masks_match_the_slow_reader() {
    let Some((_, vocabulary)) = load() else {
        return;
    };
    let mut random = Random(2024);
    for schema in SCHEMAS {
        let mut mask = schema_mask(schema, &vocabulary);
        let schema: serde_json::Value = serde_json::from_str(schema).unwrap();
        let mut allowed = vec![0; vocabulary.words()];
        let mut text = Vec::new();
        for step in 0..60 {
            mask.fill(&mut allowed);
            let possible: Vec<u32> = (0..vocabulary.len())
                .filter(|&token| has(&allowed, token))
                .map(|token| token as u32)
                .collect();
            assert_eq!(mask.may_end(), slow::read(&schema, &text).1);
            if possible.is_empty() {
                break;
            }
            let shown = String::from_utf8_lossy(&text).into_owned();
            // All tokens once, and always a sample.
            let stride = if step == 8 { 1 } else { 997 };
            let mut longer = text.clone();
            for token in (step % stride..vocabulary.len()).step_by(stride) {
                let bytes = vocabulary.text(token as u32);
                let expected = bytes.is_some_and(|bytes| {
                    longer.truncate(text.len());
                    longer.extend_from_slice(bytes);
                    slow::read(&schema, &longer).0
                });
                assert_eq!(
                    has(&allowed, token),
                    expected,
                    "token {token} after {shown:?} in {schema}"
                );
            }
            let token = possible[random.below(possible.len())];
            mask.accept(token).unwrap();
            text.extend_from_slice(vocabulary.text(token).unwrap());
        }
    }
}

/// Text as the tokenizer splits it must pass token by token.
#[test]
fn tokenized_documents_pass() {
    let Some((tokenizer, vocabulary)) = load() else {
        return;
    };
    let documents = [
        r#"{"children": [{"children": [], "name": "Zoë \"Z\" \ud83d\ude00 \\n"}, {"children":[]}], "name": "東京 – 🙂", "more": [1.5e-7, -0, null]}"#,
        "{\n  \"children\": [\n    {\n      \"children\": [],\n      \"name\": \"line\\nbreak\"\n    }\n  ],\n  \"zip\": {\"a\": true}\n}",
    ];
    for schema in [SCHEMAS[0], SCHEMAS[3]] {
        for document in documents {
            let mut mask = schema_mask(schema, &vocabulary);
            let mut allowed = vec![0; vocabulary.words()];
            for token in tokenizer.encode(document).unwrap() {
                mask.fill(&mut allowed);
                assert!(has(&allowed, token as usize), "token {token} in {document}");
                mask.accept(token).unwrap();
            }
            assert!(mask.may_end());
        }
    }
}
