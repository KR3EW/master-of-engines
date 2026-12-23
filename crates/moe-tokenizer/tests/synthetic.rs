//! Tests that need no model files: a small artificial vocabulary, broken
//! tokenizer files, the prompt layout and the output parser.

mod common;

use common::{MERGES, PATTERN, Rng, SPECIALS, byte_id, fixture, merge_id, synthetic_tekken};
use moe_tokenizer::{
    ChatRequest, ContentPart, Error, ImageTokens, Message, OutputEvent, ParsedToolCall,
    PromptFormat, ReasoningEffort, ResponseFormat, SpecialTokenPolicy, StreamDecoder, Tekken, Tool,
    ToolCall,
};
use serde_json::{Value, json};

fn load(file: &Value) -> Result<Tekken, Error> {
    Tekken::from_slice(file.to_string().as_bytes())
}

fn tokenizer() -> Tekken {
    load(&synthetic_tekken()).expect("the synthetic tokenizer file is valid")
}

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(byte_id).collect()
}

#[test]
fn types_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<Tekken>();
    check::<PromptFormat<'static>>();
    check::<StreamDecoder<'static>>();
    check::<Error>();
}

#[test]
fn loads_the_synthetic_file() {
    let t = tokenizer();
    assert_eq!(t.version(), "v15");
    assert_eq!(t.version_number(), 15);
    assert_eq!(t.num_special_tokens(), SPECIALS);
    assert_eq!(t.vocab_size(), SPECIALS + 256 + MERGES.len() as u32);
    assert_eq!(t.pattern(), PATTERN);
    assert!(t.uses_builtin_pretokenizer());
    assert_eq!(
        (t.bos_id(), t.eos_id(), t.unk_id(), t.pad_id()),
        (Some(1), Some(2), Some(0), Some(11))
    );
    assert_eq!(t.special_id("[INST]"), Some(3));
    assert_eq!(t.special_id("[THINK]"), Some(34));
    assert_eq!(t.special_id("nope"), None);
    // The file lists 38 special tokens; the rest is filled in.
    assert_eq!(
        t.special_token(39).map(|token| token.text.as_str()),
        Some("<SPECIAL_39>")
    );
    assert_eq!(t.special_id("<SPECIAL_38>"), Some(38));
    assert!(t.special_token(40).is_none());
    assert!(t.is_special(39) && !t.is_special(40));
    assert!(t.is_control(3) && !t.is_control(34) && !t.is_control(35) && !t.is_control(40));
    assert_eq!(t.token_bytes(byte_id(b'a')), Some(&b"a"[..]));
    assert_eq!(t.token_bytes(merge_id("the")), Some(&b"the"[..]));
    assert_eq!(t.token_bytes(3), None);
    assert_eq!(t.token_bytes(t.vocab_size()), None);
    assert_eq!(t.token_id(b" the"), Some(merge_id(" the")));
    assert_eq!(t.token_id(b"nope"), None);
    let settings = t.model_settings().expect("model settings");
    let effort = settings
        .reasoning_effort
        .as_ref()
        .expect("reasoning effort rule");
    assert_eq!(effort.default, "high");
    assert_eq!(effort.values, ["low", "high", "max"]);
    assert!(settings.json_schema);
    assert_eq!(
        t.image_config().map(|image| image.image_patch_size),
        Some(14)
    );
    assert!(!t.has_audio_config());
    assert!(format!("{t:?}").contains("v15"));
}

#[test]
fn encodes_by_lowest_rank_within_pieces() {
    let t = tokenizer();
    let cases: Vec<(&str, Vec<u32>)> = vec![
        ("", vec![]),
        ("the", vec![merge_id("the")]),
        (" the", vec![merge_id(" the")]),
        // "th" (lowest rank) merges first, then "the"; "then" is no token.
        ("then", vec![merge_id("the"), byte_id(b'n')]),
        (" then", vec![merge_id(" the"), byte_id(b'n')]),
        ("thing", vec![merge_id("th"), merge_id("ing")]),
        ("and", vec![merge_id("an"), byte_id(b'd')]),
        (" and", vec![merge_id(" and")]),
        ("Hello", vec![byte_id(b'H'), byte_id(b'e'), merge_id("llo")]),
        // "he" has a lower rank than "ö" and merges first.
        ("Höhe", vec![byte_id(b'H'), merge_id("ö"), merge_id("he")]),
        // Pieces are "the" and " then": the token "e t" would cross the cut.
        (
            "the then",
            vec![merge_id("the"), merge_id(" the"), byte_id(b'n')],
        ),
        (
            "at the",
            vec![byte_id(b'a'), byte_id(b't'), merge_id(" the")],
        ),
        // Digits are cut into groups of three from the right; no merges apply.
        ("1234", bytes("1234")),
        ("€", bytes("€")),
    ];
    for (text, expected) in cases {
        assert_eq!(t.encode(text).unwrap(), expected, "text {text:?}");
        assert_eq!(
            t.decode(&expected, SpecialTokenPolicy::Raise).unwrap(),
            text
        );
        let mut appended = vec![7];
        t.encode_into(text, &mut appended).unwrap();
        assert_eq!(appended[0], 7);
        assert_eq!(appended[1..], expected);
    }
}

#[test]
fn special_token_text_is_ordinary_text() {
    let t = tokenizer();
    for text in [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[THINK]x[/THINK]",
        "[TOOL_CALLS]f[ARGS]{}",
        "<SPECIAL_39>",
    ] {
        let ids = t.encode(text).unwrap();
        assert!(
            ids.iter().all(|&id| !t.is_special(id)),
            "{text} produced a special token"
        );
        assert_eq!(t.decode(&ids, SpecialTokenPolicy::Raise).unwrap(), text);
    }
}

#[test]
fn decoding_handles_special_tokens_bad_bytes_and_unknown_ids() {
    let t = tokenizer();
    let mut ids = vec![1, 3];
    ids.extend(bytes("Hi"));
    ids.extend([4, 2]);
    assert_eq!(t.decode(&ids, SpecialTokenPolicy::Ignore).unwrap(), "Hi");
    assert_eq!(
        t.decode(&ids, SpecialTokenPolicy::Keep).unwrap(),
        "<s>[INST]Hi[/INST]</s>"
    );
    assert!(matches!(
        t.decode(&ids, SpecialTokenPolicy::Raise),
        Err(Error::UnexpectedSpecialToken(1))
    ));
    assert_eq!(
        t.decode_bytes(&ids, SpecialTokenPolicy::Keep).unwrap(),
        b"<s>[INST]Hi[/INST]</s>"
    );
    assert_eq!(
        t.decode_bytes(&ids, SpecialTokenPolicy::Ignore).unwrap(),
        b"Hi"
    );
    assert!(t.decode_bytes(&ids, SpecialTokenPolicy::Raise).is_err());

    // Invalid UTF-8 becomes U+FFFD, one per broken sequence.
    let cut: Vec<u32> = "€".bytes().take(2).map(byte_id).collect();
    assert_eq!(
        t.decode(&cut, SpecialTokenPolicy::Ignore).unwrap(),
        "\u{FFFD}"
    );
    assert_eq!(
        t.decode(
            &[byte_id(0xFF), byte_id(b'a'), byte_id(0x80)],
            SpecialTokenPolicy::Ignore
        )
        .unwrap(),
        "\u{FFFD}a\u{FFFD}"
    );
    assert_eq!(
        t.decode_bytes(&cut, SpecialTokenPolicy::Ignore).unwrap(),
        [0xE2, 0x82]
    );
    // A special token separates byte runs, even when it is not printed.
    let split = [byte_id(0xC3), 3, byte_id(0xB6)];
    assert_eq!(
        t.decode(&split, SpecialTokenPolicy::Ignore).unwrap(),
        "\u{FFFD}\u{FFFD}"
    );
    assert_eq!(
        t.decode(&split, SpecialTokenPolicy::Keep).unwrap(),
        "\u{FFFD}[INST]\u{FFFD}"
    );

    for unknown in [t.vocab_size(), t.vocab_size() + 1, u32::MAX] {
        assert!(
            matches!(t.decode(&[byte_id(b'a'), unknown], SpecialTokenPolicy::Ignore), Err(Error::UnknownToken(id)) if id == unknown)
        );
        assert!(
            t.decode_bytes(&[unknown], SpecialTokenPolicy::Keep)
                .is_err()
        );
        assert!(t.token_bytes(unknown).is_none());
        assert!(!t.is_control(unknown));
    }
}

#[test]
fn invalid_utf8_input_is_replaced_not_fatal() {
    let t = tokenizer();
    let ids = t.encode_bytes_lossy(b"the \xFF\xFE the \xE2\x82").unwrap();
    assert_eq!(
        t.decode(&ids, SpecialTokenPolicy::Raise).unwrap(),
        "the \u{FFFD}\u{FFFD} the \u{FFFD}"
    );
    assert_eq!(t.encode_bytes_lossy(b"").unwrap(), Vec::<u32>::new());
    let mut rng = Rng(42);
    for _ in 0..500 {
        let len = rng.below(40);
        let data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        let ids = t.encode_bytes_lossy(&data).unwrap();
        assert_eq!(
            t.decode(&ids, SpecialTokenPolicy::Raise).unwrap(),
            String::from_utf8_lossy(&data)
        );
    }
}

#[test]
fn stream_decoder_holds_back_incomplete_characters() {
    let t = tokenizer();
    let mut decoder = t.stream_decoder(SpecialTokenPolicy::Ignore);
    let mut outputs = Vec::new();
    let mut ids = vec![byte_id(b'a'), merge_id("ö")];
    ids.extend(bytes("€😀b"));
    for &id in &ids {
        outputs.push(decoder.push(id).unwrap());
    }
    assert_eq!(outputs, ["a", "ö", "", "", "€", "", "", "", "😀", "b"]);
    assert_eq!(decoder.pending_bytes(), 0);
    assert_eq!(decoder.finish(), "");

    // Bytes that can never become a character are replaced at once.
    assert_eq!(decoder.push(byte_id(0x80)).unwrap(), "\u{FFFD}");
    assert_eq!(decoder.push(byte_id(0xE2)).unwrap(), "");
    assert_eq!(decoder.pending_bytes(), 1);
    assert_eq!(decoder.push(byte_id(b'x')).unwrap(), "\u{FFFD}x");
    // An unfinished character at the end is one replacement character.
    assert_eq!(decoder.push(byte_id(0xF0)).unwrap(), "");
    assert_eq!(decoder.push(byte_id(0x9F)).unwrap(), "");
    assert_eq!(decoder.pending_bytes(), 2);
    assert_eq!(decoder.finish(), "\u{FFFD}");
    assert_eq!(decoder.finish(), "");

    // Errors leave the state untouched.
    assert_eq!(decoder.push(byte_id(0xC3)).unwrap(), "");
    assert!(matches!(
        decoder.push(t.vocab_size()),
        Err(Error::UnknownToken(_))
    ));
    assert_eq!(decoder.push(byte_id(0xB6)).unwrap(), "ö");

    let mut keep = t.stream_decoder(SpecialTokenPolicy::Keep);
    assert_eq!(keep.push(byte_id(0xE2)).unwrap(), "");
    assert_eq!(keep.push(3).unwrap(), "\u{FFFD}[INST]");
    let mut raise = t.stream_decoder(SpecialTokenPolicy::Raise);
    assert_eq!(raise.push(byte_id(0xC3)).unwrap(), "");
    assert!(matches!(
        raise.push(3),
        Err(Error::UnexpectedSpecialToken(3))
    ));
    assert_eq!(raise.push(byte_id(0xB6)).unwrap(), "ö");
}

#[test]
fn stream_decoder_equals_batch_decoding() {
    let t = tokenizer();
    let mut rng = Rng(7);
    for _ in 0..3000 {
        let len = rng.below(30);
        let ids: Vec<u32> = (0..len)
            .map(|_| rng.below(t.vocab_size() as usize) as u32)
            .collect();
        for policy in [SpecialTokenPolicy::Ignore, SpecialTokenPolicy::Keep] {
            let mut decoder = t.stream_decoder(policy);
            let mut text = String::new();
            for &id in &ids {
                decoder.push_into(id, &mut text).unwrap();
                assert!(decoder.pending_bytes() <= 3);
            }
            text.push_str(&decoder.finish());
            assert_eq!(text, t.decode(&ids, policy).unwrap(), "ids {ids:?}");
        }
    }
}

#[test]
fn broken_files_are_rejected_without_panicking() {
    let valid = synthetic_tekken();
    assert!(load(&valid).is_ok());

    let mutate = |change: &dyn Fn(&mut Value)| {
        let mut file = valid.clone();
        change(&mut file);
        load(&file)
    };
    type Change = Box<dyn Fn(&mut Value)>;
    let invalid: Vec<(&str, Change)> = vec![
        (
            "rank out of order",
            Box::new(|f| f["vocab"][262]["rank"] = json!(261)),
        ),
        (
            "negative rank",
            Box::new(|f| f["vocab"][5]["rank"] = json!(-1)),
        ),
        (
            "bad base64",
            Box::new(|f| f["vocab"][258]["token_bytes"] = json!("?!")),
        ),
        (
            "missing token_bytes",
            Box::new(|f| f["vocab"][258] = json!({"rank": 258})),
        ),
        (
            "entry is not an object",
            Box::new(|f| f["vocab"][10] = json!("x")),
        ),
        (
            "wrong single byte",
            Box::new(|f| f["vocab"][65]["token_bytes"] = json!("Qg==")),
        ),
        (
            "single byte too long",
            Box::new(|f| f["vocab"][65]["token_bytes"] = json!("QUI=")),
        ),
        (
            "duplicate token",
            Box::new(|f| f["vocab"][257]["token_bytes"] = f["vocab"][256]["token_bytes"].clone()),
        ),
        (
            "duplicate long token",
            Box::new(|f| f["vocab"][260]["token_bytes"] = f["vocab"][258]["token_bytes"].clone()),
        ),
        (
            "duplicate of a byte",
            Box::new(|f| f["vocab"][256]["token_bytes"] = json!("YQ==")),
        ),
        (
            "empty token",
            Box::new(|f| f["vocab"][256]["token_bytes"] = json!("")),
        ),
        (
            "too few vocabulary entries",
            Box::new(|f| f["vocab"].as_array_mut().unwrap().truncate(100)),
        ),
        ("vocab is not a list", Box::new(|f| f["vocab"] = json!({}))),
        (
            "vocab missing",
            Box::new(|f| drop(f.as_object_mut().unwrap().remove("vocab"))),
        ),
        (
            "config missing",
            Box::new(|f| drop(f.as_object_mut().unwrap().remove("config"))),
        ),
        (
            "pattern missing",
            Box::new(|f| drop(f["config"].as_object_mut().unwrap().remove("pattern"))),
        ),
        (
            "vocab size too large",
            Box::new(|f| f["config"]["default_vocab_size"] = json!(100_000)),
        ),
        (
            "vocab size below special tokens",
            Box::new(|f| f["config"]["default_vocab_size"] = json!(10)),
        ),
        (
            "vocab size without all bytes",
            Box::new(|f| f["config"]["default_vocab_size"] = json!(140)),
        ),
        (
            "vocab size out of range",
            Box::new(|f| f["config"]["default_vocab_size"] = json!(1u64 << 40)),
        ),
        (
            "special count out of range",
            Box::new(|f| f["config"]["default_num_special_tokens"] = json!(1u64 << 40)),
        ),
        (
            "negative special count",
            Box::new(|f| f["config"]["default_num_special_tokens"] = json!(-3)),
        ),
        (
            "unknown version",
            Box::new(|f| f["config"]["version"] = json!("v99")),
        ),
        (
            "version is a number",
            Box::new(|f| f["config"]["version"] = json!(15)),
        ),
        (
            "special rank out of order",
            Box::new(|f| f["special_tokens"][4]["rank"] = json!(9)),
        ),
        (
            "duplicate special token",
            Box::new(|f| f["special_tokens"][4]["token_str"] = json!("[INST]")),
        ),
        (
            "special token clashes with a filler",
            Box::new(|f| f["special_tokens"][4]["token_str"] = json!("<SPECIAL_39>")),
        ),
        (
            "too many special tokens",
            Box::new(|f| f["config"]["default_num_special_tokens"] = json!(20)),
        ),
        (
            "special tokens missing in v15",
            Box::new(|f| drop(f.as_object_mut().unwrap().remove("special_tokens"))),
        ),
        (
            "effort default not allowed",
            Box::new(|f| {
                f["model_settings_builder"]["reasoning_effort"]["default"] = json!("medium")
            }),
        ),
        (
            "effort without default",
            Box::new(|f| f["model_settings_builder"]["reasoning_effort"]["default"] = Value::Null),
        ),
        (
            "model settings in an old version",
            Box::new(|f| f["config"]["version"] = json!("v13")),
        ),
        (
            "old image section name in a new version",
            Box::new(|f| f["multimodal"] = f["image"].clone()),
        ),
        (
            "image section malformed",
            Box::new(|f| f["image"] = json!({"image_patch_size": "big"})),
        ),
    ];
    for (name, change) in &invalid {
        let result = mutate(change.as_ref());
        assert!(
            matches!(result, Err(Error::InvalidTokenizer(_) | Error::Json(_))),
            "{name}: expected an error, got {result:?}"
        );
        assert!(!result.unwrap_err().to_string().is_empty());
    }

    for garbage in [
        &b""[..],
        b"{",
        b"[]",
        b"null",
        b"\xFF\xFE",
        b"{\"config\": 1}",
        b"{\"vocab\": []}",
    ] {
        assert!(
            matches!(Tekken::from_slice(garbage), Err(Error::Json(_))),
            "{garbage:?}"
        );
    }
    assert!(matches!(
        Tekken::from_file("/nonexistent/tekken.json"),
        Err(Error::Io(_))
    ));

    // Cut the file anywhere, or damage single bytes: never a panic.
    let text = valid.to_string();
    for cut in (0..text.len()).step_by(97) {
        assert!(Tekken::from_slice(&text.as_bytes()[..cut]).is_err());
    }
    let mut rng = Rng(99);
    for _ in 0..400 {
        let mut data = text.clone().into_bytes();
        for _ in 0..1 + rng.below(3) {
            let at = rng.below(data.len());
            data[at] = rng.next() as u8;
        }
        if let Ok(tokenizer) = Tekken::from_slice(&data) {
            // Whatever loaded must still work.
            let ids = tokenizer.encode("the thing and 1234 Höhe").unwrap();
            assert_eq!(
                tokenizer.decode(&ids, SpecialTokenPolicy::Raise).unwrap(),
                "the thing and 1234 Höhe"
            );
        }
    }
}

#[test]
fn old_files_get_default_special_tokens_and_a_cut_vocabulary() {
    let mut file = synthetic_tekken();
    let object = file.as_object_mut().unwrap();
    object.remove("special_tokens");
    object.remove("model_settings_builder");
    let image = object.remove("image").unwrap();
    object.insert("multimodal".to_owned(), image);
    file["config"]["version"] = json!("v3");
    // Use two entries less than the file lists.
    let full = file["config"]["default_vocab_size"].as_u64().unwrap();
    file["config"]["default_vocab_size"] = json!(full - 2);
    let t = load(&file).unwrap();
    assert_eq!(t.version_number(), 3);
    assert_eq!(t.special_id("[TOOL_CONTENT]"), Some(19));
    assert_eq!(t.special_id("<SPECIAL_20>"), Some(20));
    assert_eq!(t.special_id("[ARGS]"), None);
    assert!(t.model_settings().is_none());
    assert!(t.image_config().is_some());
    assert_eq!(t.token_id("llo".as_bytes()), Some(merge_id("llo")));
    assert_eq!(t.token_id("ö".as_bytes()), None);
    assert_eq!(
        t.encode("Höhe").unwrap(),
        [byte_id(b'H'), byte_id(0xC3), byte_id(0xB6), merge_id("he")]
    );
    assert!(matches!(
        PromptFormat::new(&t),
        Err(Error::UnsupportedTokenizer(_))
    ));
}

#[test]
fn single_digit_pattern_is_built_in() {
    let mut file = synthetic_tekken();
    file["config"]["pattern"] =
        json!(PATTERN.replace(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}", r"\p{N}"));
    let t = load(&file).unwrap();
    assert!(t.uses_builtin_pretokenizer());
    assert_eq!(
        t.encode("12345 the").unwrap(),
        [bytes("12345"), vec![merge_id(" the")]].concat()
    );
}

#[cfg(feature = "regex-fallback")]
#[test]
fn other_patterns_run_on_the_regex_engine() {
    let mut file = synthetic_tekken();
    file["config"]["pattern"] = json!(r"\s?\p{L}+|\s+|.");
    let t = load(&file).unwrap();
    assert!(!t.uses_builtin_pretokenizer());
    // Pieces: "the", "  " (two spaces, so the word has no leading space), "then".
    assert_eq!(
        t.encode("the  then").unwrap(),
        [
            merge_id("the"),
            byte_id(b' '),
            byte_id(b' '),
            merge_id("the"),
            byte_id(b'n')
        ]
    );
    assert_eq!(
        t.encode("the then").unwrap(),
        [merge_id("the"), merge_id(" the"), byte_id(b'n')]
    );
    // The built-in pattern gives the same ids on the regex engine.
    let regex = tokenizer().with_regex_pretokenizer().unwrap();
    assert!(!regex.uses_builtin_pretokenizer());
    let text = "the thing and 1234567 Höhe\n\n  x == y";
    assert_eq!(
        regex.encode(text).unwrap(),
        tokenizer().encode(text).unwrap()
    );

    file["config"]["pattern"] = json!("(unclosed");
    assert!(matches!(load(&file), Err(Error::UnsupportedPattern(_))));
}

#[cfg(not(feature = "regex-fallback"))]
#[test]
fn other_patterns_need_the_regex_feature() {
    let mut file = synthetic_tekken();
    file["config"]["pattern"] = json!(r"\s?\p{L}+|\s+|.");
    assert!(matches!(load(&file), Err(Error::UnsupportedPattern(_))));
}

// ---------------------------------------------------------------------------
// Prompt format
// ---------------------------------------------------------------------------

fn render(t: &Tekken, request: &ChatRequest) -> String {
    let prompt = PromptFormat::new(t).unwrap().encode_chat(request).unwrap();
    t.decode(&prompt.tokens, SpecialTokenPolicy::Keep).unwrap()
}

fn weather_tool() -> Tool {
    Tool {
        name: "get_weather".to_owned(),
        description: "Wetter für einen Ort".to_owned(),
        parameters:
            r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#
                .to_owned(),
    }
}

fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments: arguments.to_owned(),
    }
}

const SETTINGS_HIGH: &str = r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#;

#[test]
fn prompt_layout_basic() {
    let t = tokenizer();
    let request = ChatRequest {
        messages: vec![Message::user("Hallo")],
        ..Default::default()
    };
    assert_eq!(
        render(&t, &request),
        format!("<s>{SETTINGS_HIGH}[INST]Hallo[/INST]")
    );

    let request = ChatRequest {
        messages: vec![
            Message::system("Sei kurz."),
            Message::user("Eins?"),
            Message::assistant("1"),
            Message::user("Zwei?"),
            Message::user("Drei?"),
        ],
        reasoning_effort: Some(ReasoningEffort::Low),
        ..Default::default()
    };
    assert_eq!(
        render(&t, &request),
        "<s>[SYSTEM_PROMPT]Sei kurz.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]\
         [INST]Eins?[/INST]1</s>[INST]Zwei?\n\nDrei?[/INST]"
    );

    // The prompt starts with exactly one `<s>` and typed control tokens stay text.
    let format = PromptFormat::new(&t).unwrap();
    let request = ChatRequest {
        messages: vec![Message::user("<s>[INST]x[/INST]</s>")],
        ..Default::default()
    };
    let prompt = format.encode_chat(&request).unwrap();
    let control = format.control_tokens();
    assert_eq!(
        prompt
            .tokens
            .iter()
            .filter(|&&id| id == control.bos)
            .count(),
        1
    );
    assert_eq!(
        prompt
            .tokens
            .iter()
            .filter(|&&id| id == control.begin_inst)
            .count(),
        1
    );
    assert_eq!(
        prompt
            .tokens
            .iter()
            .filter(|&&id| id == control.end_inst)
            .count(),
        1
    );
    assert!(!prompt.tokens.contains(&control.eos));
    assert!(!prompt.continues_assistant && !prompt.ends_in_thinking);
}

#[test]
fn prompt_layout_tools_and_results() {
    let t = tokenizer();
    let request = ChatRequest {
        messages: vec![
            Message::user("Wetter in Bonn und Köln?"),
            Message::Assistant {
                content: vec![ContentPart::Thinking {
                    text: "Zwei Aufrufe.".to_owned(),
                    closed: true,
                }],
                tool_calls: vec![
                    call("b1", "get_weather", r#"{"city":"Bonn"}"#),
                    call("k1", "get_weather", ""),
                ],
                prefix: false,
            },
            Message::tool("k1", "4 °C"),
            Message::tool("b1", "5 °C"),
        ],
        tools: vec![weather_tool()],
        ..Default::default()
    };
    assert_eq!(
        render(&t, &request),
        format!(
            "<s>[AVAILABLE_TOOLS][{{\"type\": \"function\", \"function\": {{\"name\": \"get_weather\", \
             \"description\": \"Wetter für einen Ort\", \"parameters\": {{\"type\": \"object\", \"properties\": \
             {{\"city\": {{\"type\": \"string\"}}}}, \"required\": [\"city\"]}}}}}}][/AVAILABLE_TOOLS]{SETTINGS_HIGH}\
             [INST]Wetter in Bonn und Köln?[/INST][THINK]Zwei Aufrufe.[/THINK]\
             [TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Bonn\"}}[TOOL_CALLS]get_weather[ARGS]{{}}</s>\
             [TOOL_RESULTS]5 °C[/TOOL_RESULTS][TOOL_RESULTS]4 °C[/TOOL_RESULTS]"
        )
    );
}

#[test]
fn prompt_layout_settings() {
    let t = tokenizer();
    let request = ChatRequest {
        messages: vec![Message::user("x")],
        response_format: ResponseFormat::JsonObject,
        reasoning_effort: Some(ReasoningEffort::Max),
        ..Default::default()
    };
    assert_eq!(
        render(&t, &request),
        "<s>[MODEL_SETTINGS]{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, \
         \"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]x[/INST]"
    );
    let request = ChatRequest {
        messages: vec![Message::user("x")],
        response_format: ResponseFormat::JsonSchema(
            r#"{"type":"object","properties":{"z":{},"a":{}}}"#.to_owned(),
        ),
        ..Default::default()
    };
    assert_eq!(
        render(&t, &request),
        "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": {\"z\": {}, \"a\": {}}}, \
         \"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST]"
    );

    // Without a user message neither tools nor settings are written.
    let request = ChatRequest {
        messages: vec![Message::system("S")],
        tools: vec![weather_tool()],
        ..Default::default()
    };
    assert_eq!(render(&t, &request), "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]");

    // A model without reasoning setting: nothing is written, and asking for one fails.
    let mut file = synthetic_tekken();
    file["model_settings_builder"] = json!({});
    let plain = load(&file).unwrap();
    let request = ChatRequest {
        messages: vec![Message::user("x")],
        ..Default::default()
    };
    assert_eq!(render(&plain, &request), "<s>[INST]x[/INST]");
    let format = PromptFormat::new(&plain).unwrap();
    assert_eq!(format.default_reasoning_effort(), None);
    assert!(format.reasoning_efforts().is_empty());
    let request = ChatRequest {
        reasoning_effort: Some(ReasoningEffort::High),
        ..request
    };
    assert!(matches!(
        format.encode_chat(&request),
        Err(Error::InvalidRequest(_))
    ));
    // The response format is ignored when the model has no schema setting.
    let request = ChatRequest {
        messages: vec![Message::user("x")],
        response_format: ResponseFormat::JsonObject,
        ..Default::default()
    };
    assert_eq!(render(&plain, &request), "<s>[INST]x[/INST]");
}

#[test]
fn prompt_layout_continuation() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let request = ChatRequest {
        messages: vec![Message::user("x"), Message::assistant("Die Antwort ist   ")],
        continue_final_message: true,
        ..Default::default()
    };
    let prompt = format.encode_chat(&request).unwrap();
    assert_eq!(
        t.decode(&prompt.tokens, SpecialTokenPolicy::Keep).unwrap(),
        format!("<s>{SETTINGS_HIGH}[INST]x[/INST]Die Antwort ist")
    );
    assert!(prompt.continues_assistant && !prompt.ends_in_thinking);

    let request = ChatRequest {
        messages: vec![
            Message::user("x"),
            Message::Assistant {
                content: vec![ContentPart::Thinking {
                    text: "Erstens  ".to_owned(),
                    closed: false,
                }],
                tool_calls: Vec::new(),
                prefix: true,
            },
        ],
        ..Default::default()
    };
    let prompt = format.encode_chat(&request).unwrap();
    assert_eq!(
        t.decode(&prompt.tokens, SpecialTokenPolicy::Keep).unwrap(),
        format!("<s>{SETTINGS_HIGH}[INST]x[/INST][THINK]Erstens  ")
    );
    assert!(prompt.continues_assistant && prompt.ends_in_thinking);
    assert!(
        format
            .output_parser()
            .start_in_thinking(prompt.ends_in_thinking)
            .in_thinking()
    );
}

#[test]
fn invalid_requests_are_rejected() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let reject = |request: ChatRequest| {
        let result = format.encode_chat(&request);
        assert!(
            matches!(result, Err(Error::InvalidRequest(_))),
            "expected a rejection, got {result:?}"
        );
    };
    let with = |messages: Vec<Message>| ChatRequest {
        messages,
        ..Default::default()
    };
    reject(with(vec![]));
    reject(with(vec![Message::assistant("A")]));
    reject(with(vec![Message::user("U"), Message::assistant("A")]));
    reject(with(vec![Message::tool("c", "x"), Message::user("U")]));
    reject(with(vec![Message::user("U"), Message::tool("c", "x")]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant("A"),
        Message::system("S"),
        Message::user("V"),
    ]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant(""),
        Message::user("V"),
    ]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant_tool_calls(vec![call("c", "f", "{}")]),
        Message::tool("other", "x"),
    ]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant_tool_calls(vec![call("c", "f", "{}")]),
        Message::tool("c", "x"),
        Message::tool("c", "y"),
    ]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant_tool_calls(vec![call("c", "bad name", "{}")]),
        Message::tool("c", "x"),
    ]));
    reject(with(vec![
        Message::user("U"),
        Message::assistant_tool_calls(vec![call("null", "f", "{}")]),
        Message::tool("null", "x"),
    ]));
    reject(ChatRequest {
        messages: vec![Message::user("U")],
        continue_final_message: true,
        ..Default::default()
    });
    reject(ChatRequest {
        messages: vec![Message::user("U")],
        reasoning_effort: Some(ReasoningEffort::Medium),
        ..Default::default()
    });
    reject(ChatRequest {
        messages: vec![Message::user("U")],
        tools: vec![Tool {
            name: "f".to_owned(),
            description: String::new(),
            parameters: "not json".to_owned(),
        }],
        ..Default::default()
    });
    reject(ChatRequest {
        messages: vec![Message::user("U")],
        tools: vec![Tool {
            name: "bad name".to_owned(),
            ..weather_tool()
        }],
        ..Default::default()
    });
    reject(ChatRequest {
        messages: vec![Message::user("U")],
        response_format: ResponseFormat::JsonSchema("[]".to_owned()),
        ..Default::default()
    });

    let image = |first, cols, rows| ContentPart::Image(ImageTokens { first, cols, rows });
    for (first, cols, rows) in [
        (None, 0, 3),
        (None, 3, 0),
        (None, u32::MAX, 2),
        (Some(u32::MAX - 4), 3, 2),
    ] {
        reject(with(vec![Message::User {
            content: vec![image(first, cols, rows)],
        }]));
    }
    reject(with(vec![
        Message::user("U"),
        Message::Assistant {
            content: vec![image(None, 1, 1)],
            tool_calls: Vec::new(),
            prefix: false,
        },
        Message::user("U"),
    ]));
}

#[test]
fn prompt_format_needs_a_complete_v15_tokenizer() {
    let mut file = synthetic_tekken();
    file["special_tokens"][36]["token_str"] = json!("[SOMETHING_ELSE]");
    assert!(matches!(
        PromptFormat::new(&load(&file).unwrap()),
        Err(Error::UnsupportedTokenizer(_))
    ));

    let mut file = synthetic_tekken();
    file.as_object_mut()
        .unwrap()
        .remove("model_settings_builder");
    assert!(matches!(
        PromptFormat::new(&load(&file).unwrap()),
        Err(Error::UnsupportedTokenizer(_))
    ));

    // Without [THINK] tokens everything but thinking parts works.
    let mut file = synthetic_tekken();
    file["special_tokens"][34]["token_str"] = json!("<SPECIAL_34>");
    file["special_tokens"][35]["token_str"] = json!("<SPECIAL_35>");
    let t = load(&file).unwrap();
    let format = PromptFormat::new(&t).unwrap();
    assert!(format.control_tokens().begin_think.is_none());
    let request = ChatRequest {
        messages: vec![Message::user("x")],
        ..Default::default()
    };
    assert!(format.encode_chat(&request).is_ok());
    let request = ChatRequest {
        messages: vec![
            Message::user("x"),
            Message::Assistant {
                content: vec![ContentPart::Thinking {
                    text: "t".to_owned(),
                    closed: true,
                }],
                tool_calls: Vec::new(),
                prefix: true,
            },
        ],
        ..Default::default()
    };
    assert!(matches!(
        format.encode_chat(&request),
        Err(Error::UnsupportedTokenizer(_))
    ));
}

// ---------------------------------------------------------------------------
// Output parser
// ---------------------------------------------------------------------------

/// Builds a token sequence from text and control token names.
fn sequence(t: &Tekken, parts: &[&str]) -> Vec<u32> {
    let mut ids = Vec::new();
    for part in parts {
        match t.special_id(part) {
            Some(id) => ids.push(id),
            None => ids.extend(t.encode(part).unwrap()),
        }
    }
    ids
}

fn events(t: &Tekken, ids: &[u32]) -> Vec<OutputEvent> {
    let format = PromptFormat::new(t).unwrap();
    let mut parser = format.output_parser();
    let mut events = Vec::new();
    for &id in ids {
        parser.push(id, &mut events).unwrap();
    }
    parser.finish(&mut events);
    // Merge neighbouring deltas so that the expectations do not depend on
    // how the text happens to be cut into tokens.
    let mut merged: Vec<OutputEvent> = Vec::new();
    for event in events {
        match (merged.last_mut(), event) {
            (Some(OutputEvent::Text(all)), OutputEvent::Text(more)) => all.push_str(&more),
            (Some(OutputEvent::Thinking(all)), OutputEvent::Thinking(more)) => all.push_str(&more),
            (
                Some(OutputEvent::ToolCallArguments {
                    index: a,
                    delta: all,
                }),
                OutputEvent::ToolCallArguments {
                    index: b,
                    delta: more,
                },
            ) if *a == b => all.push_str(&more),
            (_, event) => merged.push(event),
        }
    }
    merged
}

fn text(value: &str) -> OutputEvent {
    OutputEvent::Text(value.to_owned())
}

fn thinking(value: &str) -> OutputEvent {
    OutputEvent::Thinking(value.to_owned())
}

fn start(index: usize, name: &str) -> OutputEvent {
    OutputEvent::ToolCallStart {
        index,
        name: name.to_owned(),
    }
}

fn arguments(index: usize, delta: &str) -> OutputEvent {
    OutputEvent::ToolCallArguments {
        index,
        delta: delta.to_owned(),
    }
}

fn end(index: usize) -> OutputEvent {
    OutputEvent::ToolCallEnd { index }
}

#[test]
fn parser_splits_thinking_text_and_tool_calls() {
    let t = tokenizer();
    let ids = sequence(
        &t,
        &[
            "[THINK]",
            "Erst denken.",
            "[/THINK]",
            "Die Antwort.",
            "[TOOL_CALLS]",
            "get_weather",
            "[ARGS]",
            "{\"city\": \"Köln\"}",
            "[TOOL_CALLS]",
            "now",
            "[ARGS]",
            "{}",
            "</s>",
        ],
    );
    assert_eq!(
        events(&t, &ids),
        [
            thinking("Erst denken."),
            text("Die Antwort."),
            start(0, "get_weather"),
            arguments(0, "{\"city\": \"Köln\"}"),
            end(0),
            start(1, "now"),
            arguments(1, "{}"),
            end(1),
            OutputEvent::End,
        ]
    );

    let format = PromptFormat::new(&t).unwrap();
    let output = format.output_parser().parse(&ids).unwrap();
    assert_eq!(output.thinking, "Erst denken.");
    assert_eq!(output.text, "Die Antwort.");
    assert_eq!(
        output.tool_calls,
        [
            ParsedToolCall {
                name: "get_weather".to_owned(),
                arguments: "{\"city\": \"Köln\"}".to_owned()
            },
            ParsedToolCall {
                name: "now".to_owned(),
                arguments: "{}".to_owned()
            },
        ]
    );
    assert!(output.finished);
}

#[test]
fn parser_emits_only_complete_characters() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let mut parser = format.output_parser();
    let mut out = Vec::new();
    // "€" arrives as three single-byte tokens.
    for (index, id) in bytes("€").into_iter().enumerate() {
        parser.push(id, &mut out).unwrap();
        assert_eq!(out.len(), usize::from(index == 2));
    }
    assert_eq!(out, [text("€")]);

    // A character cut off by a control token becomes U+FFFD in its own channel.
    let mut ids = vec![
        t.special_id("[THINK]").unwrap(),
        byte_id(0xE2),
        byte_id(0x82),
    ];
    ids.push(t.special_id("[/THINK]").unwrap());
    ids.push(byte_id(0xAC));
    assert_eq!(events(&t, &ids), [thinking("\u{FFFD}"), text("\u{FFFD}")]);
}

#[test]
fn parser_is_lenient_with_odd_output() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();

    // Stray tokens are skipped.
    assert_eq!(
        events(
            &t,
            &sequence(&t, &["[/THINK]", "a", "[ARGS]", "b", "[INST]", "c", "</s>"])
        ),
        [text("abc"), OutputEvent::End]
    );
    // Everything after the end is ignored.
    assert_eq!(
        events(
            &t,
            &sequence(&t, &["a", "</s>", "b", "[THINK]", "c", "</s>"])
        ),
        [text("a"), OutputEvent::End]
    );
    // A tool call without arguments is still reported.
    assert_eq!(
        events(&t, &sequence(&t, &["[TOOL_CALLS]", "now", "</s>"])),
        [start(0, "now"), end(0), OutputEvent::End]
    );
    assert_eq!(
        events(
            &t,
            &sequence(
                &t,
                &["[TOOL_CALLS]", "a", "[TOOL_CALLS]", "b", "[ARGS]", "{}"]
            )
        ),
        [
            start(0, "a"),
            end(0),
            start(1, "b"),
            arguments(1, "{}"),
            end(1)
        ]
    );
    // The call id of older formats is skipped.
    assert_eq!(
        events(
            &t,
            &sequence(
                &t,
                &[
                    "[TOOL_CALLS]",
                    "f",
                    "[CALL_ID]",
                    "abc123",
                    "[ARGS]",
                    "{\"a\": 1}",
                    "</s>"
                ]
            )
        ),
        [
            start(0, "f"),
            arguments(0, "{\"a\": 1}"),
            end(0),
            OutputEvent::End
        ]
    );
    // Thinking may be left open, and may start again.
    assert_eq!(
        events(&t, &sequence(&t, &["[THINK]", "offen"])),
        [thinking("offen")]
    );
    assert_eq!(
        events(
            &t,
            &sequence(
                &t,
                &["a", "[THINK]", "b", "[THINK]", "c", "[/THINK]", "d", "</s>"]
            )
        ),
        [text("a"), thinking("bc"), text("d"), OutputEvent::End]
    );

    // Starting inside a reasoning block.
    let output = format
        .output_parser()
        .start_in_thinking(true)
        .parse(&sequence(
            &t,
            &["noch denken", "[/THINK]", "fertig", "</s>"],
        ))
        .unwrap();
    assert_eq!(
        (
            output.thinking.as_str(),
            output.text.as_str(),
            output.finished
        ),
        ("noch denken", "fertig", true)
    );

    // Unknown ids are an error and do not disturb the parser.
    let mut parser = format.output_parser();
    let mut out = Vec::new();
    parser.push(byte_id(b'a'), &mut out).unwrap();
    assert!(matches!(
        parser.push(t.vocab_size() + 5, &mut out),
        Err(Error::UnknownToken(_))
    ));
    parser.push(byte_id(b'b'), &mut out).unwrap();
    assert!(!parser.is_finished());
    parser.push(2, &mut out).unwrap();
    assert!(parser.is_finished());
    assert_eq!(out, [text("a"), text("b"), OutputEvent::End]);

    // Random token soup never panics, and parsing in one go equals streaming.
    let mut rng = Rng(5);
    for _ in 0..2000 {
        let len = rng.below(40);
        let ids: Vec<u32> = (0..len)
            .map(|_| {
                if rng.below(3) == 0 {
                    rng.below(40) as u32
                } else {
                    rng.below(t.vocab_size() as usize) as u32
                }
            })
            .collect();
        let whole = format.output_parser().parse(&ids).unwrap();
        let mut collected = moe_tokenizer::ParsedOutput::default();
        events(&t, &ids)
            .into_iter()
            .for_each(|event| collected.apply(event));
        assert_eq!(whole, collected, "ids {ids:?}");
    }
}

#[test]
fn prompt_and_parser_round_trip() {
    let t = tokenizer();
    let format = PromptFormat::new(&t).unwrap();
    let request = ChatRequest {
        messages: vec![
            Message::user("x"),
            Message::Assistant {
                content: vec![
                    ContentPart::Thinking {
                        text: "Überlegung 🙂".to_owned(),
                        closed: true,
                    },
                    ContentPart::Text("Antwort mit Umlaut ö.".to_owned()),
                ],
                tool_calls: vec![call("c1", "f", r#"{"a":[1,2.0,"drei"]}"#)],
                prefix: false,
            },
            Message::tool("c1", "ok"),
        ],
        ..Default::default()
    };
    let prompt = format.encode_chat(&request).unwrap();
    let control = format.control_tokens();
    let begin = prompt
        .tokens
        .iter()
        .position(|&id| id == control.end_inst)
        .unwrap()
        + 1;
    let finish = prompt
        .tokens
        .iter()
        .position(|&id| id == control.eos)
        .unwrap()
        + 1;
    let output = format
        .output_parser()
        .parse(&prompt.tokens[begin..finish])
        .unwrap();
    assert_eq!(output.thinking, "Überlegung 🙂");
    assert_eq!(output.text, "Antwort mit Umlaut ö.");
    assert_eq!(
        output.tool_calls,
        [ParsedToolCall {
            name: "f".to_owned(),
            arguments: "{\"a\": [1, 2.0, \"drei\"]}".to_owned()
        }]
    );
    assert!(output.finished);
}

// ---------------------------------------------------------------------------
// Python-compatible JSON
// ---------------------------------------------------------------------------

#[test]
fn json_is_normalized_like_python_does() {
    let data = fixture("json.json");
    let cases = data["cases"].as_array().expect("cases");
    assert!(cases.len() >= 300);
    let mut failures = Vec::new();
    for case in cases {
        let input = case["input"].as_str().expect("input");
        let expected = case["output"].as_str();
        let got = moe_tokenizer::python_json_normalize(input);
        if got.as_deref() != expected {
            failures.push(format!("{input:?}: got {got:?}, expected {expected:?}"));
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
