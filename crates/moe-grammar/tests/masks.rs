//! Masks against a slow second implementation, token by token.

mod common;
#[path = "common/slow.rs"]
mod slow;

use std::sync::Arc;

use common::{Random, has, schema_mask, small_vocabulary, vocabulary};
use moe_grammar::{Grammar, GrammarMask, MaskError, ROLLBACK_TOKENS, TokenMask, Vocabulary};
use serde_json::Value;

const SCHEMAS: [&str; 37] = [
    "true",
    r#"{"type":"object"}"#,
    r#"{"type":"string"}"#,
    r#"{"type":"string","minLength":2,"maxLength":3}"#,
    r#"{"type":"string","maxLength":0}"#,
    r#"{"type":"string","minLength":1}"#,
    r#"{"type":"integer"}"#,
    r#"{"type":"number"}"#,
    r#"{"type":"integer","minimum":-3,"maximum":120}"#,
    r#"{"type":"integer","exclusiveMinimum":9,"exclusiveMaximum":13}"#,
    r#"{"type":"number","minimum":0,"maximum":1}"#,
    r#"{"type":"number","exclusiveMinimum":-1.5,"maximum":10.25}"#,
    r#"{"type":"array","items":{"type":"number","minimum":5}}"#,
    r#"{"type":["string","null","integer"],"maxLength":2,"maximum":10}"#,
    r#"{"enum":["red","redgreen","green",1,12,1.5,null,true,"a\"b","\u00e4\n",[1,"a"],{"a":[],"b":{"a":1}}]}"#,
    r#"{"const":{"a":"x","b":[null,{}]}}"#,
    r#"{"type":"string","enum":["a",1,"ab"]}"#,
    r#"{"type":"array","items":{"type":"integer"}}"#,
    r#"{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":3}"#,
    r#"{"type":"array","maxItems":0}"#,
    r#"{"type":"array","items":false}"#,
    r#"{"type":"array","minItems":1,"items":{"type":"array","maxItems":1,"items":{"enum":[1,12]}}}"#,
    r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"],"additionalProperties":false}"#,
    r#"{"type":"object","properties":{"a":{"type":"integer"},"ab":{"type":"string"},"b":{"type":"null"}},"required":["ab"],"additionalProperties":false}"#,
    r#"{"type":"object","properties":{"a":{"type":"integer"},"ab":{"type":"boolean"}}}"#,
    r#"{"type":"object","properties":{"a":{"type":"integer"},"b":false},"additionalProperties":{"type":"string"}}"#,
    r#"{"type":"object","properties":{"b":{"type":"integer"}},"required":["b","x"],"additionalProperties":{"type":"boolean"}}"#,
    r#"{"type":"object","properties":{"a\"b":{"type":"integer"},"\u00e4":{"const":1}},"additionalProperties":{"type":"null"}}"#,
    r#"{"type":"object","additionalProperties":{"type":"integer"}}"#,
    r#"{"type":"object","additionalProperties":false}"#,
    r##"{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]},"value":{"type":"integer"}},"required":["next"],"additionalProperties":false}"##,
    r##"{"anyOf":[{"type":"integer"},{"type":"array","items":{"$ref":"#"}}]}"##,
    r#"{"anyOf":[{"type":"object","properties":{"kind":{"const":"x"},"value":{"type":"integer"}},"required":["kind","value"],"additionalProperties":false},
        {"type":"object","properties":{"kind":{"const":"xy"},"value":{"type":"string"}},"required":["kind","value"],"additionalProperties":false},
        {"type":"string","maxLength":1},{"type":"string","minLength":3}]}"#,
    r#"{"anyOf":[{"type":"array","items":{"type":"array","items":{"type":"integer"}}},{"type":"array","items":{"type":"array","items":{"type":"string"}}},{"const":1},{"const":12}]}"#,
    r##"{"$defs":{"a/b":{"type":"array","items":{"$ref":"#/$defs/%25c"}},"%c":{"anyOf":[{"$ref":"#/$defs/a~1b"},{"enum":["x"]}]}},"$ref":"#/$defs/a~1b"}"##,
    r#"{"type":"object","properties":{"a":{"type":"object","properties":{"a":{"type":"string","maxLength":3}},"required":["a"]},"b":{"type":"array","items":{"type":"object","properties":{"a":{"type":"boolean"}},"additionalProperties":false}}},"additionalProperties":false}"#,
    r##"{"anyOf":[{"type":"array","maxItems":1,"items":{"$ref":"#/$defs/x"}},{"type":"array","minItems":3,"items":{"$ref":"#/$defs/x"}}],
        "$defs":{"x":{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false}}}"##,
];

/// Texts that lead into places random tokens rarely reach.
const STARTS: [&str; 13] = [
    "",
    "{\"a\"",
    "{\"a\": 1, \"",
    "{\"ab\": \"x",
    "\"\\ud83d",
    "\"\\ud83d\\u",
    "\"a\u{1f600}",
    "[[1",
    "[[\"a",
    "{\"kind\":\"x",
    "{\"b\":1,\"x\":true,",
    "{\"next\":{\"next\":",
    "[{\"a\":1},{}",
];

fn check(
    tokens: &[Option<Vec<u8>>],
    mask: &mut GrammarMask,
    schema: &Value,
    text: &[u8],
) -> Vec<u32> {
    let mut allowed = vec![u64::MAX; tokens.len().div_ceil(64)];
    mask.fill(&mut allowed);
    let shown = String::from_utf8_lossy(text);
    assert_eq!(
        mask.may_end(),
        slow::read(schema, text).1,
        "end of {shown:?} in {schema}"
    );
    let mut possible = Vec::new();
    let mut longer = text.to_vec();
    for (token, bytes) in tokens.iter().enumerate() {
        let expected = bytes.as_ref().is_some_and(|bytes| {
            longer.truncate(text.len());
            longer.extend_from_slice(bytes);
            slow::read(schema, &longer).0
        });
        assert_eq!(
            has(&allowed, token),
            expected,
            "token {:?} after {shown:?} in {schema}",
            String::from_utf8_lossy(bytes.as_deref().unwrap_or(b"(control)")),
        );
        if expected {
            possible.push(token as u32);
        }
    }
    for token in tokens.len()..allowed.len() * 64 {
        assert!(!has(&allowed, token), "bit {token} beyond the vocabulary");
    }
    assert!(
        mask.may_end() || !possible.is_empty(),
        "stuck after {shown:?} in {schema}"
    );
    possible
}

#[test]
fn masks_match_the_slow_reader() {
    let tokens = small_vocabulary();
    let vocabulary = vocabulary(&tokens);
    let mut random = Random(0x1234_5678_9abc_def1);
    let mut checked = 0;
    for schema in SCHEMAS {
        let fresh = schema_mask(schema, &vocabulary);
        let schema: Value = serde_json::from_str(schema).unwrap();
        for start in STARTS.into_iter().chain(STARTS) {
            let mut mask = fresh.clone();
            let mut text = Vec::new();
            for &byte in start.as_bytes() {
                let mut longer = text.clone();
                longer.push(byte);
                let expected = slow::read(&schema, &longer).0;
                assert_eq!(
                    mask.accept(2 + u32::from(byte)).is_ok(),
                    expected,
                    "{start:?} {schema}"
                );
                if !expected {
                    break;
                }
                text = longer;
            }
            if text.len() < start.len() {
                continue;
            }
            for _ in 0..14 {
                let possible = check(&tokens, &mut mask, &schema, &text);
                checked += 1;
                if possible.is_empty() {
                    break;
                }
                // Prefer longer tokens, single bytes are most of the list.
                let long: Vec<u32> = possible.iter().copied().filter(|&t| t >= 258).collect();
                let from = if long.is_empty() || random.below(4) == 0 {
                    &possible
                } else {
                    &long
                };
                let token = from[random.below(from.len())];
                mask.accept(token).unwrap();
                text.extend_from_slice(tokens[token as usize].as_deref().unwrap());
            }
        }
    }
    println!("{checked} states, {} tokens each", tokens.len());
    assert!(checked > 1500);
}

#[test]
fn refused_tokens_and_rollback_leave_no_trace() {
    let tokens = small_vocabulary();
    let vocabulary = vocabulary(&tokens);
    let mut random = Random(77);
    for schema in SCHEMAS {
        let mut mask: Box<dyn TokenMask> = Box::new(schema_mask(schema, &vocabulary));
        // Mask and end of every state on the way.
        let mut states: Vec<(Vec<u64>, bool)> = Vec::new();
        for _ in 0..200 {
            let mut allowed = vec![0; vocabulary.words()];
            mask.fill(&mut allowed);
            for _ in 0..5 {
                let token = random.below(tokens.len());
                if !has(&allowed, token) {
                    let error = match tokens[token] {
                        Some(_) => MaskError::Rejected {
                            token: token as u32,
                        },
                        None => MaskError::NoText {
                            token: token as u32,
                        },
                    };
                    assert_eq!(mask.accept(token as u32), Err(error));
                }
            }
            let mut again = vec![0; vocabulary.words()];
            mask.fill(&mut again);
            assert_eq!(allowed, again);
            states.push((allowed.clone(), mask.may_end()));

            let possible: Vec<usize> = (0..tokens.len()).filter(|&t| has(&allowed, t)).collect();
            let back = if possible.is_empty() {
                1 + random.below(9)
            } else {
                random.below(12)
            };
            if back > 8 || possible.is_empty() {
                let back = (back % 9).min(states.len() - 1);
                // A copy goes its own way.
                let mut copy = mask.clone();
                mask.rollback(back).unwrap();
                if let Some(&token) = possible.first() {
                    copy.accept(token as u32).unwrap();
                    copy.rollback(1).unwrap();
                }
                copy.fill(&mut again);
                assert_eq!(allowed, again);
                states.truncate(states.len() - back);
                mask.fill(&mut again);
                assert_eq!((again, mask.may_end()), states.pop().unwrap());
            } else {
                mask.accept(possible[random.below(possible.len())] as u32)
                    .unwrap();
            }
        }
    }
}

#[test]
fn rollback_reaches_back_as_far_as_promised() {
    let tokens = small_vocabulary();
    let vocabulary = vocabulary(&tokens);
    let mut mask = schema_mask(r#"{"type":"string"}"#, &vocabulary);
    let letter = 2 + u32::from(b'a');
    assert_eq!(
        mask.rollback(1),
        Err(MaskError::Rollback {
            asked: 1,
            available: 0
        })
    );
    mask.accept(2 + u32::from(b'"')).unwrap();
    for _ in 1..ROLLBACK_TOKENS {
        mask.accept(letter).unwrap();
    }
    let mut full = mask.clone();
    mask.rollback(ROLLBACK_TOKENS).unwrap();
    assert_eq!(
        mask.accept(letter),
        Err(MaskError::Rejected { token: letter })
    );
    full.accept(letter).unwrap();
    let error = MaskError::Rollback {
        asked: ROLLBACK_TOKENS + 1,
        available: ROLLBACK_TOKENS,
    };
    assert_eq!(full.rollback(ROLLBACK_TOKENS + 1), Err(error));
    full.accept(letter).unwrap();
    full.rollback(0).unwrap();
}

#[test]
fn slices_of_other_lengths_are_filled_as_far_as_they_go() {
    let tokens = small_vocabulary();
    let vocabulary = vocabulary(&tokens);
    let mut mask = schema_mask("true", &vocabulary);
    let mut exact = vec![0; vocabulary.words()];
    mask.fill(&mut exact);
    let mut long = vec![u64::MAX; exact.len() + 3];
    mask.fill(&mut long);
    assert_eq!(long[..exact.len()], exact);
    assert_eq!(long[exact.len()..], [0; 3]);
    let mut short = vec![u64::MAX; exact.len() - 1];
    mask.fill(&mut short);
    assert_eq!(short, exact[..short.len()]);
    mask.fill(&mut []);
}

fn built_in(grammar: Grammar, vocabulary: &Arc<Vocabulary>) -> GrammarMask {
    GrammarMask::new(Arc::new(grammar), vocabulary.clone())
}

#[test]
fn built_in_grammars_match_their_schemas() {
    let tokens = small_vocabulary();
    let vocabulary = vocabulary(&tokens);
    for (grammar, schema) in [
        (Grammar::json_object(), r#"{"type":"object"}"#),
        (Grammar::json_value(), "true"),
    ] {
        let mut mask = built_in(grammar, &vocabulary);
        let schema = serde_json::from_str(schema).unwrap();
        let mut random = Random(5);
        let mut text = Vec::new();
        for _ in 0..25 {
            let possible = check(&tokens, &mut mask, &schema, &text);
            if possible.is_empty() {
                break;
            }
            let token = possible[random.below(possible.len())];
            mask.accept(token).unwrap();
            text.extend_from_slice(tokens[token as usize].as_deref().unwrap());
        }
    }
}
