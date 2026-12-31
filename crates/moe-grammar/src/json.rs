//! A small JSON reader for schemas. It keeps the order of members and the
//! text of numbers, and refuses duplicate names.

use std::collections::HashSet;

/// Nesting a schema text may have.
const MAX_NESTING: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, name: &str) -> Option<&Json> {
        match self {
            Self::Object(members) => members.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// Position in bytes and what is wrong there.
pub(crate) type ReadError = (usize, &'static str);

pub(crate) fn read(text: &str) -> Result<Json, ReadError> {
    let mut reader = Reader { text, at: 0 };
    let value = reader.value(0)?;
    reader.space();
    if reader.at < text.len() {
        return Err((reader.at, "text after the end of the value"));
    }
    Ok(value)
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        self.at += usize::from(found);
        found
    }

    fn value(&mut self, depth: usize) -> Result<Json, ReadError> {
        self.space();
        let rest = &self.text[self.at..];
        for (word, value) in [
            ("null", Json::Null),
            ("true", Json::Bool(true)),
            ("false", Json::Bool(false)),
        ] {
            if rest.starts_with(word) {
                self.at += word.len();
                return Ok(value);
            }
        }
        match self.peek() {
            Some(b'"') => self.string().map(Json::String),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[' | b'{') if depth == MAX_NESTING => Err((self.at, "nested too deeply")),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.object(depth),
            Some(_) => Err((self.at, "expected a value")),
            None => Err((self.at, "unexpected end")),
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, ReadError> {
        self.at += 1;
        let mut items = Vec::new();
        self.space();
        if self.take(b']') {
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.take(b']') {
                return Ok(Json::Array(items));
            }
            if !self.take(b',') {
                return Err((self.at, "expected ',' or ']'"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, ReadError> {
        self.at += 1;
        let mut members = Vec::new();
        let mut names = HashSet::new();
        self.space();
        if self.take(b'}') {
            return Ok(Json::Object(members));
        }
        loop {
            self.space();
            let start = self.at;
            if self.peek() != Some(b'"') {
                return Err((start, "expected a member name"));
            }
            let name = self.string()?;
            if !names.insert(name.clone()) {
                return Err((start, "duplicate member name"));
            }
            self.space();
            if !self.take(b':') {
                return Err((self.at, "expected ':'"));
            }
            let value = self.value(depth + 1)?;
            members.push((name, value));
            self.space();
            if self.take(b'}') {
                return Ok(Json::Object(members));
            }
            if !self.take(b',') {
                return Err((self.at, "expected ',' or '}'"));
            }
        }
    }

    fn digits(&mut self) -> Result<(), ReadError> {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        if self.at == start {
            return Err((start, "expected a digit"));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Json, ReadError> {
        let start = self.at;
        self.take(b'-');
        if !self.take(b'0') {
            self.digits()?;
        }
        if self.take(b'.') {
            self.digits()?;
        }
        if self.take(b'e') || self.take(b'E') {
            if !self.take(b'+') {
                self.take(b'-');
            }
            self.digits()?;
        }
        Ok(Json::Number(self.text[start..self.at].to_owned()))
    }

    fn hex(&mut self) -> Result<u32, ReadError> {
        let error = (self.at, "expected four hexadecimal digits");
        let digits = self.text.get(self.at..self.at + 4).ok_or(error)?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(error);
        }
        self.at += 4;
        u32::from_str_radix(digits, 16).map_err(|_| error)
    }

    fn string(&mut self) -> Result<String, ReadError> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while !matches!(self.peek(), None | Some(b'"' | b'\\' | 0..=0x1f)) {
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            let at = self.at;
            if self.take(b'"') {
                return Ok(out);
            }
            if !self.take(b'\\') {
                return Err((at, "unterminated string or raw control character"));
            }
            let escape = self.peek();
            self.at += 1;
            out.push(match escape {
                Some(b'"') => '"',
                Some(b'\\') => '\\',
                Some(b'/') => '/',
                Some(b'b') => '\u{8}',
                Some(b'f') => '\u{c}',
                Some(b'n') => '\n',
                Some(b'r') => '\r',
                Some(b't') => '\t',
                Some(b'u') => {
                    let mut code = self.hex()?;
                    if (0xd800..0xdc00).contains(&code) && self.take(b'\\') && self.take(b'u') {
                        let low = self.hex()?;
                        if (0xdc00..0xe000).contains(&low) {
                            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                        }
                    }
                    char::from_u32(code).ok_or((at, "unpaired surrogate"))?
                }
                _ => return Err((at, "unknown escape")),
            });
        }
    }
}

/// The JSON string for `text`, quotes included, with only the escapes that
/// JSON requires.
pub(crate) fn quote(text: &str) -> Vec<u8> {
    let mut out = vec![b'"'];
    for byte in text.bytes() {
        match byte {
            b'"' => out.extend(b"\\\""),
            b'\\' => out.extend(b"\\\\"),
            b'\n' => out.extend(b"\\n"),
            b'\r' => out.extend(b"\\r"),
            b'\t' => out.extend(b"\\t"),
            0x08 => out.extend(b"\\b"),
            0x0c => out.extend(b"\\f"),
            0..=0x1f => out.extend(format!("\\u{byte:04x}").bytes()),
            _ => out.push(byte),
        }
    }
    out.push(b'"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same value as the general reader sees it.
    fn plain(json: &Json) -> serde_json::Value {
        match json {
            Json::Null => serde_json::Value::Null,
            Json::Bool(b) => (*b).into(),
            Json::Number(text) => serde_json::from_str(text).unwrap(),
            Json::String(text) => text.as_str().into(),
            Json::Array(items) => items.iter().map(plain).collect(),
            Json::Object(members) => serde_json::Value::Object(
                members
                    .iter()
                    .map(|(name, value)| (name.clone(), plain(value)))
                    .collect(),
            ),
        }
    }

    #[test]
    fn agrees_with_a_general_reader() {
        for text in [
            r#" {"b" : [1, -2.5e+3, 0, 0.10, true, false, null], "a": {}, "": []} "#,
            r#""\u0041\ud83d\ude00\n\t\/\\\" \u00e4 \b\f\r""#,
            "[\"\u{e4}\u{20ac}\u{1f600}\", \"\"]",
            "-0",
        ] {
            let expected: serde_json::Value = serde_json::from_str(text).unwrap();
            assert_eq!(plain(&read(text).unwrap()), expected, "{text}");
        }
    }

    #[test]
    fn refuses_what_a_general_reader_refuses() {
        for text in [
            "",
            " ",
            "{",
            "[1,]",
            "[1 2]",
            "{\"a\"}",
            "{\"a\":1,}",
            "{a:1}",
            "01",
            "1.",
            "-",
            "1e",
            "\"",
            "\"\\",
            "\"\\x\"",
            "\"\\u12",
            "\"\\u12\u{e4}4\"",
            "\"\\ud800\"",
            "\"\\ud800\\u0041\"",
            "\"\\udc00\"",
            "\"\n\"",
            "nul",
            "true false",
            "+1",
            ".5",
            "]",
        ] {
            assert!(
                serde_json::from_str::<serde_json::Value>(text).is_err(),
                "{text}"
            );
            assert!(read(text).is_err(), "{text}");
        }
    }

    #[test]
    fn keeps_order_and_number_text() {
        let json = read(r#"{"z": 1.50, "a": 123456789012345678901234567890}"#).unwrap();
        let Json::Object(members) = json else {
            panic!()
        };
        assert_eq!(
            members[0],
            ("z".to_owned(), Json::Number("1.50".to_owned()))
        );
        assert_eq!(
            members[1].1,
            Json::Number("123456789012345678901234567890".to_owned())
        );
    }

    #[test]
    fn refuses_duplicates_and_deep_nesting() {
        assert_eq!(
            read(r#"{"a":1,"\u0061":2}"#).unwrap_err().1,
            "duplicate member name"
        );
        assert_eq!(
            read(&"[".repeat(1_000_000)).unwrap_err().1,
            "nested too deeply"
        );
        let deepest = "[".repeat(MAX_NESTING) + &"]".repeat(MAX_NESTING);
        assert!(read(&deepest).is_ok());
    }

    #[test]
    fn quotes_with_the_shortest_escapes() {
        let text: String = (0u8..=0x7f)
            .map(char::from)
            .chain("\u{e4}\u{1f600}".chars())
            .collect();
        assert_eq!(
            quote(&text),
            serde_json::to_string(&text).unwrap().into_bytes()
        );
    }
}
