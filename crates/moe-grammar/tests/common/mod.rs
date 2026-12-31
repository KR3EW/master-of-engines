//! Helpers shared by the tests.
#![allow(dead_code)]

use std::sync::Arc;

use moe_grammar::{Grammar, GrammarMask, TokenMask, Vocabulary};

/// A small deterministic generator (xorshift).
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % limit
    }
}

/// All bytes and a choice of longer tokens that cross every kind of border.
pub fn small_vocabulary() -> Vec<Option<Vec<u8>>> {
    let words = r#"{" {"a {"a": "a" "a": "b": "b":1 "ab "ab": ": ": " ": [ ":" ", ", " "," ","b ","b": "} "}] "]
        ", "z": }, }} }] ]} ]] ], [[ [{ [{" [" [] {} [1 [1, 1,2 ,1 , ,, "" """ "a", "x" "xy" "x"] x" ab ab" abc abcd a" b" b":
        true tr ue false fal null nul ll} true, true} 0 00 0. 0.5 .5 .0 1. 10 12 100 123 1e5 e1 E+1 e- -1 -0 - -1. -12 5} 5, 5]
        \ \\ \" \" \n \nx \u \u0 \u00 \u0041 0041 \ud \ud8 \ud83d \ud83d\ude00 \ude00 \u00e4" 41" \x \/ \u0061 \u0061"
        value red green" "red" "red", blue" redgreen next "next": {"next": "next":{"next": "kind": {"kind":"x" "y""#;
    let mut tokens: Vec<Option<Vec<u8>>> = vec![None, None];
    tokens.extend((0..=255).map(|byte| Some(vec![byte])));
    tokens.extend(
        words
            .split_whitespace()
            .map(|w| Some(w.as_bytes().to_vec())),
    );
    let more: [&[u8]; 26] = [
        b" ",
        b"  ",
        b"\n  ",
        b"\n\t",
        b" \"",
        b": ",
        b": \"",
        b"\": \"",
        b"\", \"",
        b", \"b\": ",
        b" 1",
        b" true",
        b"\n}",
        b", ",
        b"x y",
        "\u{e4}".as_bytes(),
        "\u{e4}\"".as_bytes(),
        "\u{20ac}".as_bytes(),
        "\u{1f600}".as_bytes(),
        b"\xe2\x82",
        b"\x82\xac",
        b"\xf0\x9f",
        b"\x98\x80\"",
        b"\xed\xa0",
        b"\xc3",
        b"\xa4\"}",
    ];
    tokens.extend(more.iter().map(|text| Some(text.to_vec())));
    // Copies of earlier tokens, and one more control token.
    tokens.extend([Some(b"a".to_vec()), Some(b"\"}".to_vec()), None]);
    tokens
}

pub fn vocabulary(tokens: &[Option<Vec<u8>>]) -> Arc<Vocabulary> {
    Arc::new(Vocabulary::new(tokens.iter().map(Option::as_deref)).unwrap())
}

pub fn schema_mask(schema: &str, vocabulary: &Arc<Vocabulary>) -> GrammarMask {
    let grammar = Grammar::json_schema(schema).unwrap_or_else(|e| panic!("{e}\n{schema}"));
    GrammarMask::new(Arc::new(grammar), vocabulary.clone())
}

pub fn has(allowed: &[u64], token: usize) -> bool {
    allowed[token / 64] >> (token % 64) & 1 == 1
}

/// Whether `mask` takes `text` byte by byte and may end there. The first 256
/// single bytes start at token `offset`.
pub fn takes(mask: &GrammarMask, offset: u32, text: &str) -> bool {
    let mut mask = mask.clone();
    text.bytes()
        .all(|byte| mask.accept(offset + u32::from(byte)).is_ok())
        && mask.may_end()
}

/// About 60,000 tokens like those of a real model: words, numbers, spaces and
/// punctuation.
pub fn large_vocabulary() -> Arc<Vocabulary> {
    let mut tokens: Vec<Option<Vec<u8>>> = small_vocabulary();
    let mut random = Random(99);
    let parts = [
        "a", "e", "i", "o", "u", "st", "r", "n", "l", "th", "ing", "er", "p", "m", "ch", "\u{e4}",
        "\u{4e2d}", "\u{438}",
    ];
    for i in 0..60_000 {
        let mut word = String::new();
        if i % 2 == 0 {
            word.push(' ');
        }
        for _ in 0..1 + random.below(5) {
            word.push_str(parts[random.below(parts.len())]);
        }
        match i % 60 {
            0 => word.push('"'),
            1 => word.insert(0, '"'),
            2 => word.push_str("\":"),
            3 => word.push_str("\",\""),
            _ => {}
        }
        tokens.push(Some(word.into_bytes()));
    }
    tokens.extend((0..1000).map(|n| Some(format!("{n}").into_bytes())));
    tokens.extend((1..200).map(|n| Some(" ".repeat(n).into_bytes())));
    vocabulary(&tokens)
}
