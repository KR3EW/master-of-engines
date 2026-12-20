//! Golden tests against data produced by the vendor library.
//!
//! These tests need the real tokenizer file. Set `MOE_TINY_MODEL_DIR` to a
//! directory that contains the `tekken.json` of Mistral 5 Nano (the tiny
//! test model ships the same file); without it every test here passes
//! with a note that it was skipped.

mod common;

use std::path::PathBuf;
use std::sync::OnceLock;

use common::{chat_request, fixture, ids};
use moe_tokenizer::{PromptFormat, ReasoningEffort, SpecialTokenPolicy, Tekken};

fn tokenizer() -> Option<&'static Tekken> {
    static TOKENIZER: OnceLock<Option<Tekken>> = OnceLock::new();
    TOKENIZER
        .get_or_init(|| {
            let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
                eprintln!(
                    "skipped: MOE_TINY_MODEL_DIR is not set, golden tests need its tekken.json"
                );
                return None;
            };
            let path = PathBuf::from(dir).join("tekken.json");
            Some(
                Tekken::from_file(&path)
                    .unwrap_or_else(|error| panic!("{}: {error}", path.display())),
            )
        })
        .as_ref()
}

fn stream(tokenizer: &Tekken, ids: &[u32], policy: SpecialTokenPolicy) -> String {
    let mut decoder = tokenizer.stream_decoder(policy);
    let mut text = String::new();
    for &id in ids {
        decoder
            .push_into(id, &mut text)
            .expect("stream decoder accepts the id");
        assert!(decoder.pending_bytes() <= 3);
    }
    text.push_str(&decoder.finish());
    text
}

#[test]
fn file_facts() {
    let Some(tokenizer) = tokenizer() else { return };
    assert_eq!(tokenizer.version(), "v15");
    assert_eq!(tokenizer.vocab_size(), 262_144);
    assert_eq!(tokenizer.num_special_tokens(), 1000);
    assert!(tokenizer.uses_builtin_pretokenizer());
    let expected = [
        ("<unk>", 0),
        ("<s>", 1),
        ("</s>", 2),
        ("[INST]", 3),
        ("[/INST]", 4),
        ("[AVAILABLE_TOOLS]", 5),
        ("[/AVAILABLE_TOOLS]", 6),
        ("[TOOL_RESULTS]", 7),
        ("[/TOOL_RESULTS]", 8),
        ("[TOOL_CALLS]", 9),
        ("[IMG]", 10),
        ("<pad>", 11),
        ("[IMG_BREAK]", 12),
        ("[IMG_END]", 13),
        ("[SYSTEM_PROMPT]", 17),
        ("[/SYSTEM_PROMPT]", 18),
        ("[ARGS]", 32),
        ("[CALL_ID]", 33),
        ("[THINK]", 34),
        ("[/THINK]", 35),
        ("[MODEL_SETTINGS]", 36),
        ("[/MODEL_SETTINGS]", 37),
        ("<SPECIAL_999>", 999),
    ];
    for (name, id) in expected {
        assert_eq!(tokenizer.special_id(name), Some(id), "{name}");
    }
    assert!(!tokenizer.is_control(34) && !tokenizer.is_control(35) && tokenizer.is_control(36));
    assert_eq!(tokenizer.token_bytes(1000), Some(&[0u8][..]));
    assert_eq!(tokenizer.token_bytes(262_144), None);

    let format = PromptFormat::new(tokenizer).expect("v15 tokenizer");
    assert_eq!(
        format.default_reasoning_effort(),
        Some(ReasoningEffort::High)
    );
    assert_eq!(
        format.reasoning_efforts(),
        [
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max
        ]
    );
    let image = tokenizer.image_config().expect("image section");
    assert_eq!(
        (
            image.image_patch_size,
            image.max_image_size,
            image.spatial_merge_size
        ),
        (14, 1540, 2)
    );
}

#[test]
fn texts_encode_and_decode_like_the_reference() {
    let Some(tokenizer) = tokenizer() else { return };
    let data = fixture("texts.json");
    let cases = data["cases"].as_array().expect("cases");
    assert!(cases.len() >= 300, "only {} text cases", cases.len());
    #[cfg(feature = "regex-fallback")]
    let regex = {
        let dir = std::env::var_os("MOE_TINY_MODEL_DIR").expect("checked above");
        Tekken::from_file(PathBuf::from(dir).join("tekken.json"))
            .and_then(Tekken::with_regex_pretokenizer)
            .expect("the pattern compiles with the regex engine")
    };
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let text = case["text"].as_str().expect("text");
        let expected = ids(&case["ids"]);
        let encoded = tokenizer.encode(text).expect("encode");
        if encoded != expected {
            failures.push(format!(
                "{name}: encode gave {encoded:?}, expected {expected:?}"
            ));
            continue;
        }
        if tokenizer
            .decode(&expected, SpecialTokenPolicy::Raise)
            .expect("decode")
            != text
        {
            failures.push(format!("{name}: decode differs"));
        }
        if stream(tokenizer, &expected, SpecialTokenPolicy::Raise) != text {
            failures.push(format!("{name}: stream decode differs"));
        }
        if tokenizer
            .encode_bytes_lossy(text.as_bytes())
            .expect("encode bytes")
            != expected
        {
            failures.push(format!("{name}: encode_bytes_lossy differs"));
        }
        #[cfg(feature = "regex-fallback")]
        if regex.encode(text).expect("encode with regex") != expected {
            failures.push(format!("{name}: the regex engine splits differently"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn ids_decode_like_the_reference() {
    let Some(tokenizer) = tokenizer() else { return };
    let data = fixture("decode.json");
    let cases = data["cases"].as_array().expect("cases");
    assert!(cases.len() >= 60);
    for (index, case) in cases.iter().enumerate() {
        let sequence = ids(&case["ids"]);
        if case["error"].as_bool() == Some(true) {
            assert!(
                tokenizer
                    .decode(&sequence, SpecialTokenPolicy::Ignore)
                    .is_err(),
                "case {index}"
            );
            assert!(
                tokenizer
                    .decode_bytes(&sequence, SpecialTokenPolicy::Keep)
                    .is_err(),
                "case {index}"
            );
            continue;
        }
        for (key, policy) in [
            ("ignore", SpecialTokenPolicy::Ignore),
            ("keep", SpecialTokenPolicy::Keep),
        ] {
            let expected = case[key].as_str().expect("decoded text");
            assert_eq!(
                tokenizer.decode(&sequence, policy).expect("decode"),
                expected,
                "case {index} ({key})"
            );
            assert_eq!(
                stream(tokenizer, &sequence, policy),
                expected,
                "case {index} ({key}, stream)"
            );
        }
        let has_special = sequence.iter().any(|&id| tokenizer.is_special(id));
        assert_eq!(
            tokenizer
                .decode(&sequence, SpecialTokenPolicy::Raise)
                .is_err(),
            has_special,
            "case {index}"
        );
    }
}

#[test]
fn chats_encode_like_the_reference() {
    let Some(tokenizer) = tokenizer() else { return };
    let format = PromptFormat::new(tokenizer).expect("v15 tokenizer");
    let data = fixture("chats.json");
    let cases = data["cases"].as_array().expect("cases");
    assert!(cases.len() >= 40, "only {} chat cases", cases.len());
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let expected = ids(&case["ids"]);
        match format.encode_chat(&chat_request(&case["request"])) {
            Ok(prompt) if prompt.tokens == expected => {
                let rendered = tokenizer
                    .decode(&prompt.tokens, SpecialTokenPolicy::Keep)
                    .expect("decode");
                assert_eq!(
                    rendered,
                    case["rendered"].as_str().expect("rendered"),
                    "{name}"
                );
            }
            Ok(prompt) => failures.push(format!(
                "{name}:\n  got      {}\n  expected {}",
                tokenizer
                    .decode(&prompt.tokens, SpecialTokenPolicy::Keep)
                    .unwrap_or_default(),
                case["rendered"].as_str().unwrap_or_default()
            )),
            Err(error) => failures.push(format!("{name}: rejected: {error}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} chats differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn chats_rejected_by_the_reference_are_rejected() {
    let Some(tokenizer) = tokenizer() else { return };
    let format = PromptFormat::new(tokenizer).expect("v15 tokenizer");
    let data = fixture("chats.json");
    let cases = data["rejected"].as_array().expect("rejected");
    assert!(cases.len() >= 20);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let result = format.encode_chat(&chat_request(&case["request"]));
        assert!(
            matches!(result, Err(moe_tokenizer::Error::InvalidRequest(_))),
            "{name} must be rejected as invalid request, got {result:?}"
        );
    }
}

#[test]
fn assistant_output_parses_into_its_parts() {
    let Some(tokenizer) = tokenizer() else { return };
    let format = PromptFormat::new(tokenizer).expect("v15 tokenizer");
    let data = fixture("outputs.json");
    let cases = data["cases"].as_array().expect("cases");
    assert!(cases.len() >= 10);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let sequence = ids(&case["ids"]);
        let output = format.output_parser().parse(&sequence).expect("parse");
        assert_eq!(
            output.thinking,
            case["thinking"].as_str().expect("thinking"),
            "{name}"
        );
        assert_eq!(output.text, case["text"].as_str().expect("text"), "{name}");
        assert!(output.finished, "{name}");
        let expected_calls = case["tool_calls"].as_array().expect("tool_calls");
        assert_eq!(output.tool_calls.len(), expected_calls.len(), "{name}");
        for (call, expected) in output.tool_calls.iter().zip(expected_calls) {
            assert_eq!(
                call.name,
                expected["name"].as_str().expect("name"),
                "{name}"
            );
            assert_eq!(
                call.arguments,
                expected["arguments"].as_str().expect("arguments"),
                "{name}"
            );
        }

        // Without the final `</s>` the content is the same but unfinished.
        let cut = format
            .output_parser()
            .parse(&sequence[..sequence.len() - 1])
            .expect("parse");
        assert!(!cut.finished, "{name}");
        assert_eq!(
            (cut.thinking, cut.text, cut.tool_calls),
            (output.thinking, output.text, output.tool_calls),
            "{name}"
        );
    }
}

#[test]
fn the_reasoning_effort_default_is_high() {
    let Some(tokenizer) = tokenizer() else { return };
    let format = PromptFormat::new(tokenizer).expect("v15 tokenizer");
    let request = |effort| moe_tokenizer::ChatRequest {
        messages: vec![moe_tokenizer::Message::user("Hallo")],
        reasoning_effort: effort,
        ..Default::default()
    };
    let default = format.encode_chat(&request(None)).expect("encode");
    let high = format
        .encode_chat(&request(Some(ReasoningEffort::High)))
        .expect("encode");
    let low = format
        .encode_chat(&request(Some(ReasoningEffort::Low)))
        .expect("encode");
    assert_eq!(default, high);
    assert_ne!(default, low);
    assert_eq!(
        tokenizer
            .decode(&default.tokens, SpecialTokenPolicy::Keep)
            .expect("decode"),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hallo[/INST]"
    );
}
