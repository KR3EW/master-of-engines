//! Files with line numbers in the messages of a user or a tool, without the numbers.
//!
//! An answer that writes such a file again leaves the numbers out, so its text stands nowhere in
//! the prompt. The engine gets it as a text to copy from
//! ([`crate::GenerateRequest::copy_texts`]): as it is, and as it stands within a JSON string, the
//! way the arguments of a tool call are written. The prompt itself is not touched.

use moe_tokenizer::{ChatRequest, ContentPart, Message};
use serde_json::Value;

use crate::codec::ChatCodec;

/// Most text of a request that is looked through, the newest first.
const MAX_SEARCHED: usize = 1 << 20;
/// Longest text that is read as JSON.
const MAX_JSON: usize = 512 << 10;
/// Most text taken from a request.
const MAX_TAKEN: usize = 256 << 10;
/// Most files taken from a request.
const MAX_FILES: usize = 64;
/// Fewer numbered lines than this are no file.
const MIN_LINES: usize = 4;

#[cfg(test)]
thread_local! {
    /// Requests looked through on this thread.
    pub(crate) static SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The numbered files of a request without their numbers, the newest last.
pub(crate) fn files(chat: &ChatRequest) -> Vec<String> {
    #[cfg(test)]
    SEARCHES.set(SEARCHES.get() + 1);
    let (mut search, mut room) = (MAX_SEARCHED, MAX_TAKEN);
    let mut taken: Vec<String> = Vec::new();
    let parts = chat
        .messages
        .iter()
        .rev()
        .flat_map(|message| match message {
            Message::User { content } | Message::Tool { content, .. } => content.iter().rev(),
            Message::System { .. } | Message::Assistant { .. } => [].iter().rev(),
        });
    for part in parts {
        let ContentPart::Text(text) = part else {
            continue;
        };
        let Some(left) = search.checked_sub(text.len()) else {
            continue;
        };
        search = left;
        let mut found = Vec::new();
        // A tool often answers with an object that has the file in one of its strings.
        let json = text.trim_start().starts_with(['{', '[']) && text.len() <= MAX_JSON;
        match json.then(|| serde_json::from_str(text)) {
            Some(Ok(value)) => strings(&value, &mut found),
            _ => listings(text, &mut found),
        }
        for file in found.into_iter().rev() {
            if taken.len() < MAX_FILES && file.len() <= room && !taken.contains(&file) {
                room -= file.len();
                taken.push(file);
            }
        }
    }
    taken.reverse();
    taken
}

/// The files in the strings of `value`. How deep it goes is limited by the parser.
fn strings(value: &Value, found: &mut Vec<String>) {
    match value {
        Value::String(text) => listings(text, found),
        Value::Array(list) => list.iter().for_each(|v| strings(v, found)),
        Value::Object(map) => map.values().for_each(|v| strings(v, found)),
        _ => {}
    }
}

/// The files in `text`: lines whose numbers count up one by one.
fn listings(text: &str, found: &mut Vec<String>) {
    let mut run: Vec<&str> = Vec::new();
    let mut last = None;
    for line in text.split_inclusive('\n') {
        let this = numbered(line);
        let goes_on = match (last, this) {
            (Some((n, bar)), Some((m, b, _))) => m == n + 1 && b == bar,
            _ => false,
        };
        if !goes_on {
            take(&mut run, found);
        }
        run.extend(this.map(|(.., body)| body));
        last = this.map(|(n, bar, _)| (n, bar));
    }
    take(&mut run, found);
}

/// What stands behind the number of a line.
const BARS: [char; 4] = ['|', '\t', '\u{2192}', ':'];

/// Number, bar and the rest of a line of a listing: `12| text`, `12|text`, `12: text`,
/// `12<tab>text` or `12\u{2192}text`.
fn numbered(line: &str) -> Option<(u32, char, &str)> {
    let line = line.trim_start_matches(' ');
    let (number, body) = line.split_at(line.find(|c: char| !c.is_ascii_digit())?);
    let bar = body.chars().next().filter(|c| BARS.contains(c))?;
    if number.len() > 9 {
        return None;
    }
    Some((number.parse().ok()?, bar, &body[bar.len_utf8()..]))
}

/// Ends a run of lines. A space behind the bar belongs to the listing if every line has one more
/// than an even number: of an excerpt every line can be indented, and hardly ever by one space.
fn take(run: &mut Vec<&str>, found: &mut Vec<String>) {
    if run.len() >= MIN_LINES {
        let text = run.iter().filter(|l| !l.trim().is_empty());
        let indented = text.map(|l| l.len() - l.trim_start_matches(' ').len());
        let spaced = indented.min().is_none_or(|least| least % 2 == 1);
        let cut = |line: &&str| match line.strip_prefix(' ') {
            Some(rest) if spaced => rest.to_owned(),
            _ => (*line).to_owned(),
        };
        found.push(run.iter().map(cut).collect());
    }
    run.clear();
}

/// What the engine may copy from: every file within a JSON string and as it is. One that cannot
/// be encoded is left out.
pub(crate) fn encode(files: &[String], codec: &dyn ChatCodec) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for file in files {
        let quoted = serde_json::to_string(file).unwrap_or_default();
        let inner = quoted.strip_prefix('"').and_then(|q| q.strip_suffix('"'));
        for text in [inner.unwrap_or_default(), file] {
            out.extend(codec.encode_text(text).ok().flatten());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_tokenizer::ImageTokens;

    fn user(text: &str) -> ChatRequest {
        ChatRequest {
            messages: vec![Message::user(text)],
            ..ChatRequest::default()
        }
    }

    /// `body` with the numbers of a listing that begins at `first`.
    fn number(body: &str, first: u32, bar: &str) -> String {
        let lines = body.split_inclusive('\n').enumerate();
        lines
            .map(|(i, l)| format!("{:>5}{bar}{l}", first + i as u32))
            .collect()
    }

    const CODE: &str = "fn main() {\n    let a = \"\u{e4}\";\n\n\tdrop(a);\n}\n";

    #[test]
    fn numbers_go_and_everything_else_stays() {
        for bar in ["| ", "|", "\t", "\u{2192}", ": ", ":"] {
            for first in [1, 98, 99_997] {
                assert_eq!(files(&user(&number(CODE, first, bar))), [CODE], "{bar:?}");
            }
        }
        let zeros = "0008| a\r\n0009|   b\r\n0010| \r\n0011| c";
        assert_eq!(files(&user(zeros)), ["a\r\n  b\r\n\r\nc"]);
        // Editors cut the space behind the bar of an empty line.
        assert_eq!(files(&user("1| a\n2|\n3|  b\n4| c")), ["a\n\n b\nc"]);
    }

    /// Every line of an excerpt can be indented: its indentation stays, whatever stands behind the
    /// number, and what the listing adds goes.
    #[test]
    fn an_indented_excerpt_keeps_its_indentation() {
        for excerpt in [
            "    let a = 1;\n    if a > 0 {\n        drop(a);\n\n    }\n",
            "  a\n    b\n  c\n  d\n",
            "\ta();\n\t\tb();\n\n\tc();\n",
        ] {
            for bar in ["| ", "|", "\t", "\u{2192}", ": ", ":"] {
                let listing = number(excerpt, 120, bar);
                assert_eq!(files(&user(&listing)), [excerpt], "{bar:?}");
            }
        }
    }

    /// Blank lines of a listing, a line that was cut, and lines that were left out.
    #[test]
    fn what_a_tool_cut_or_left_out_ends_no_more_than_it_has_to() {
        let blank = "1: a\r\n2:\r\n3: \r\n4:   b\r\n";
        assert_eq!(files(&user(blank)), ["a\r\n\r\n\r\n  b\r\n"]);
        let cut = "1\u{2192}a\n2\u{2192}bbbb... [truncated]\n3\u{2192}c\n4\u{2192}d\n";
        assert_eq!(files(&user(cut)), ["a\nbbbb... [truncated]\nc\nd\n"]);
        let gap = "1: a\n2: b\n3: c\n4: d\n...\n8: e\n9: f\n10: g\n11: h\n";
        assert_eq!(files(&user(gap)), ["a\nb\nc\nd\n", "e\nf\ng\nh\n"]);
    }

    /// Of two versions of a file the newer one comes last: among equal places the last one wins.
    #[test]
    fn the_newest_version_of_a_file_comes_last() {
        let [old, new] = ["a\nb\nc\nd\n", "a\nb\nx\nd\n"];
        let show = |text: &str| Message::user(number(text, 1, "| "));
        let of = |texts: &[&str]| {
            files(&ChatRequest {
                messages: texts.iter().map(|t| show(t)).collect(),
                ..ChatRequest::default()
            })
        };
        assert_eq!(of(&[old, new]), [old, new]);
        assert_eq!(of(&[old, new, old]), [new, old], "it was changed back");
    }

    #[test]
    fn a_file_is_found_within_its_envelope() {
        let listing = number(CODE, 1, "| ");
        for text in [
            format!("<file path=\"a.rs\">\n{listing}</file>\nWhat is wrong?"),
            format!("Here it is:\n```rust\n{listing}```\n"),
            serde_json::json!({"content": listing, "lines": 5}).to_string(),
            serde_json::json!([{"files": [{"text": listing}]}, 1, null]).to_string(),
        ] {
            assert_eq!(files(&user(&text)), [CODE], "{text}");
        }
        // Parts of a file are not put together: what is missing between them is not known.
        let parts = format!("{listing}...\n{}", number(CODE, 200, "| "));
        assert_eq!(files(&user(&parts)).len(), 1, "the same text once");
        let gap = "1| a\n2| b\n3| c\n4| d\n9| e\n10| f\n11| g\n12| h\n";
        assert_eq!(files(&user(gap)), ["a\nb\nc\nd\n", "e\nf\ng\nh\n"]);
    }

    #[test]
    fn other_texts_are_left_alone() {
        for text in [
            "",
            "Today is a good day.\n",
            "1| a\n2| b\n3| c\n",
            "1. a\n2. b\n3. c\n4. d\n5. e\n",
            "1| a\n3| b\n5| c\n7| d\n9| e\n",
            "| 1 | a |\n| 2 | b |\n| 3 | c |\n| 4 | d |\n",
            "1| a\n2\tb\n3| c\n4\td\n",
            "1| a\n2: b\n3\u{2192}c\n4| d\n",
            "12:30 a\n12:31 b\n12:32 c\n12:33 d\n",
            "1, a\n2, b\n3, c\n4, d\n",
            "9999999999| a\n10000000000| b\n10000000001| c\n10000000002| d\n",
            "{\"a\": [1, 2",
        ] {
            assert!(files(&user(text)).is_empty(), "{text:?}");
        }
        // JSON is read only where the text is nothing else (docs/device-profile.md).
        let json = serde_json::json!({"content": number(CODE, 1, "| ")}).to_string();
        for text in [format!("Result: {json}"), format!("{json}\nWhat is wrong?")] {
            assert!(files(&user(&text)).is_empty(), "{text:?}");
        }
    }

    /// Only what a user or a tool sent, each part for itself.
    #[test]
    fn roles_and_parts_are_kept_apart() {
        let of = |name: &str| number(&format!("{name}1\n{name}2\n{name}3\n{name}4\n"), 1, "| ");
        let text = |name: &str| ContentPart::Text(of(name));
        let split = |a: &str, b: &str| {
            let image = ContentPart::Image(ImageTokens {
                first: None,
                cols: 2,
                rows: 2,
            });
            let part = |t: &str| ContentPart::Text(t.to_owned());
            vec![part(a), image, part(b)]
        };
        let chat = ChatRequest {
            messages: vec![
                Message::system(of("system")),
                Message::User {
                    content: vec![text("user"), text("second")],
                },
                Message::Assistant {
                    content: vec![
                        ContentPart::Thinking {
                            text: of("thought"),
                            closed: true,
                        },
                        text("answer"),
                    ],
                    tool_calls: Vec::new(),
                    prefix: false,
                },
                Message::tool("abc123def", of("tool")),
                // Two halves around a picture are no file, nor are they over two messages.
                Message::User {
                    content: split("1| a\n2| b\n", "3| c\n4| d\n"),
                },
                Message::user("5| e\n6| f\n"),
            ],
            ..ChatRequest::default()
        };
        let found = files(&chat);
        let first: Vec<&str> = found.iter().filter_map(|f| f.lines().next()).collect();
        assert_eq!(first, ["user1", "second1", "tool1"]);
    }

    /// The newest files that fit, and no more than a fixed amount of work.
    #[test]
    fn work_and_memory_are_bounded() {
        let long = |name: &str, bytes: usize| {
            let line = format!("{name} {}\n", "x".repeat(90));
            number(&line.repeat(bytes / line.len()), 1, "| ")
        };
        let chat = |texts: &[&str]| ChatRequest {
            messages: texts.iter().map(|t| Message::user(*t)).collect(),
            ..ChatRequest::default()
        };
        let size = |c: &ChatRequest| files(c).iter().map(String::len).sum::<usize>();
        let half = long("half", MAX_TAKEN / 2);
        assert!(size(&chat(&[&half])) > MAX_TAKEN / 3);
        let (a, b) = (long("a", MAX_TAKEN / 2), long("b", MAX_TAKEN / 2));
        let found = files(&chat(&[&half, &a, &b]));
        assert_eq!(found.len(), 2);
        assert!(found[0].starts_with('a') && found[1].starts_with('b'));
        assert_eq!(size(&chat(&[&long("large", MAX_TAKEN + 4096)])), 0);
        // Not looked at: too long, or behind too much other text.
        let words = "word ".repeat(MAX_SEARCHED / 5 - 10);
        let small = number(CODE, 1, "| ");
        assert_eq!(files(&chat(&[&small, &words])).len(), 0);
        assert_eq!(files(&chat(&[&words, &small])).len(), 1);
        let huge = "word ".repeat(MAX_SEARCHED);
        assert_eq!(files(&chat(&[&small, &huge])).len(), 1);
        let json = serde_json::json!([small, "x".repeat(MAX_JSON)]).to_string();
        assert_eq!(files(&chat(&[&json])).len(), 0);
        let deep = "[".repeat(100_000);
        assert_eq!(files(&chat(&[&deep])).len(), 0);
        let many: String = (0..5000)
            .map(|i| format!("1|{i}\n2|b\n3|c\n4|d\n"))
            .collect();
        let found = files(&chat(&[&many]));
        assert_eq!(found.len(), MAX_FILES);
        assert!(found[MAX_FILES - 1].starts_with("4999\n"));
    }

    #[test]
    fn a_file_is_given_as_text_and_within_json() {
        let codec = crate::ToyCodec;
        let given = encode(&[CODE.to_owned()], &codec);
        let text = |t: &Vec<u32>| crate::ToyCodec::render(t);
        let quoted = serde_json::to_string(CODE).unwrap();
        assert_eq!(given.len(), 2);
        assert_eq!(text(&given[0]), quoted[1..quoted.len() - 1]);
        assert_eq!(text(&given[1]), CODE);
    }
}
