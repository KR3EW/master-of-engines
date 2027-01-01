//! JSON the way Python's `json` module reads and writes it.
//!
//! The reference library passes tool definitions, tool call arguments and
//! model settings through `json.loads` and `json.dumps(..., ensure_ascii=False)`
//! before they are tokenized. To produce the same tokens, this module
//! reproduces those two functions: key order is kept, numbers are printed
//! like Python prints them (`1.0`, `1e+16`, `NaN`), and separators are `", "`
//! and `": "`.
//!
//! Known differences, all far away from normal use: Python keeps a lone
//! surrogate escape (`"\ud800"`) as such, here it becomes U+FFFD (which is
//! also what the reference tokenizer finally encodes); the nesting limit is
//! fixed at [`MAX_DEPTH`] levels instead of Python's recursion limit.

use std::collections::HashMap;

/// Deepest nesting of arrays and objects that [`parse`] accepts.
pub(crate) const MAX_DEPTH: usize = 512;

/// Members of an object from which on a repeated key is found by its hash. Smaller objects are
/// searched, which is faster there.
const HASHED_FROM: usize = 16;

/// Python refuses to convert integer literals with more digits than this.
const MAX_INT_DIGITS: usize = 4300;

/// A JSON value with Python's distinction between `int` and `float`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    /// Integer literal as decimal digits with an optional leading `-`.
    Int(String),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    /// Members in first-insertion order; a repeated key keeps its position
    /// and takes the last value, like a Python `dict`.
    Object(Vec<(String, Value)>),
}

/// Parses a JSON document like `json.loads`; `None` if Python would raise.
pub(crate) fn parse(text: &str) -> Option<Value> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        text,
        pos: 0,
    };
    parser.skip_whitespace();
    let value = parser.value(0)?;
    parser.skip_whitespace();
    (parser.pos == parser.bytes.len()).then_some(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    text: &'a str,
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn literal(&mut self, word: &str) -> Option<()> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Some(())
        } else {
            None
        }
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        match self.peek()? {
            b'"' => self.string().map(Value::Str),
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'n' => self.literal("null").map(|()| Value::Null),
            b't' => self.literal("true").map(|()| Value::Bool(true)),
            b'f' => self.literal("false").map(|()| Value::Bool(false)),
            b'N' => self.literal("NaN").map(|()| Value::Float(f64::NAN)),
            b'I' => self
                .literal("Infinity")
                .map(|()| Value::Float(f64::INFINITY)),
            b'-' if self.bytes[self.pos..].starts_with(b"-Infinity") => {
                self.pos += "-Infinity".len();
                Some(Value::Float(f64::NEG_INFINITY))
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        self.pos - start
    }

    fn number(&mut self) -> Option<Value> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        // Integer part: a single zero, or digits that do not start with zero.
        let int_start = self.pos;
        match self.peek()? {
            b'0' => self.pos += 1,
            b'1'..=b'9' => {
                self.digits();
            }
            _ => return None,
        }
        let int_digits = self.pos - int_start;
        let mut is_float = false;
        if self.peek() == Some(b'.') && matches!(self.bytes.get(self.pos + 1), Some(b'0'..=b'9')) {
            self.pos += 1;
            self.digits();
            is_float = true;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let mark = self.pos;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.digits() > 0 {
                is_float = true;
            } else {
                // Not an exponent; Python stops the number in front of it.
                self.pos = mark;
            }
        }
        let literal = &self.text[start..self.pos];
        if is_float {
            return literal.parse::<f64>().ok().map(Value::Float);
        }
        if int_digits > MAX_INT_DIGITS {
            return None;
        }
        // Python has no negative zero for integers.
        Some(Value::Int(if literal == "-0" {
            "0".to_owned()
        } else {
            literal.to_owned()
        }))
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.bytes.get(self.pos..self.pos + 4)?;
        let mut value = 0;
        for &digit in digits {
            value = value * 16 + (digit as char).to_digit(16)?;
        }
        self.pos += 4;
        Some(value)
    }

    fn string(&mut self) -> Option<String> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(byte) = self.peek() {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            // The scan stops only at ASCII bytes, so this is a char boundary.
            out.push_str(&self.text[start..self.pos]);
            match self.peek()? {
                b'"' => {
                    self.pos += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let escape = self.peek()?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code)
                                && self.bytes[self.pos..].starts_with(b"\\u")
                            {
                                let mark = self.pos;
                                self.pos += 2;
                                match self.hex4() {
                                    Some(low) if (0xDC00..0xE000).contains(&low) => {
                                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    }
                                    // Not a low surrogate: leave it for the next round.
                                    _ => self.pos = mark,
                                }
                            }
                            out.push(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
                        }
                        _ => return None,
                    }
                }
                // Raw control characters are not allowed inside strings.
                _ => return None,
            }
        }
    }

    fn array(&mut self, depth: usize) -> Option<Value> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b']' {
            self.pos += 1;
            return Some(Value::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(Value::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn object(&mut self, depth: usize) -> Option<Value> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.pos += 1; // '{'
        let mut members: Vec<(String, Value)> = Vec::new();
        // Places of the keys; empty while the object is small.
        let mut places: HashMap<String, usize> = HashMap::new();
        self.skip_whitespace();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Some(Value::Object(members));
        }
        loop {
            self.skip_whitespace();
            if self.peek()? != b'"' {
                return None;
            }
            let key = self.string()?;
            self.skip_whitespace();
            if self.peek()? != b':' {
                return None;
            }
            self.pos += 1;
            self.skip_whitespace();
            let value = self.value(depth + 1)?;
            let known = if places.is_empty() {
                members.iter().position(|(existing, _)| *existing == key)
            } else {
                places.get(&key).copied()
            };
            match known {
                Some(at) => members[at].1 = value,
                None => {
                    if !places.is_empty() {
                        places.insert(key.clone(), members.len());
                    }
                    members.push((key, value));
                    if members.len() == HASHED_FROM {
                        let keys = members.iter().enumerate();
                        places = keys.map(|(at, (key, _))| (key.clone(), at)).collect();
                    }
                }
            }
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(Value::Object(members));
                }
                _ => return None,
            }
        }
    }
}

/// Appends `value` like `json.dumps(value, ensure_ascii=False)`.
pub(crate) fn dump(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(digits) => out.push_str(digits),
        Value::Float(number) => dump_float(*number, out),
        Value::Str(text) => dump_str(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                dump(item, out);
            }
            out.push(']');
        }
        Value::Object(members) => {
            out.push('{');
            for (index, (key, item)) in members.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                dump_str(key, out);
                out.push_str(": ");
                dump(item, out);
            }
            out.push('}');
        }
    }
}

/// Appends a JSON string literal like `json.dumps(text, ensure_ascii=False)`.
pub(crate) fn dump_str(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(HEX[(c as usize) >> 4] as char);
                out.push(HEX[(c as usize) & 0xF] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends a float like Python's `repr`: shortest digits that round-trip,
/// plain notation for exponents from -4 to 15, otherwise `1.5e+20` style.
fn dump_float(number: f64, out: &mut String) {
    if number.is_nan() {
        out.push_str("NaN");
        return;
    }
    if number.is_infinite() {
        out.push_str(if number > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        });
        return;
    }
    // Rust's `{:e}` prints the shortest round-trip digits as `d.ddde±x`.
    let scientific = format!("{number:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    out.push_str(sign);
    if (-4..16).contains(&exponent) {
        if exponent < 0 {
            out.push_str("0.");
            for _ in 0..(-exponent - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let int_len = exponent as usize + 1;
            if digits.len() > int_len {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            } else {
                out.push_str(&digits);
                for _ in digits.len()..int_len {
                    out.push('0');
                }
                out.push_str(".0");
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        let magnitude = exponent.unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    }
}

/// `json.dumps(json.loads(text), ensure_ascii=False)`, or `None` if `text`
/// is not JSON for Python.
pub(crate) fn normalize(text: &str) -> Option<String> {
    let value = parse(text)?;
    let mut out = String::with_capacity(text.len() + 8);
    dump(&value, &mut out);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(text: &str) -> Option<String> {
        normalize(text)
    }

    #[test]
    fn keeps_order_and_uses_python_separators() {
        assert_eq!(
            norm(r#"{"b":1,"a":[true,false,null],"c":{}}"#).unwrap(),
            r#"{"b": 1, "a": [true, false, null], "c": {}}"#
        );
        assert_eq!(norm(" [ ] ").unwrap(), "[]");
        assert_eq!(
            norm(r#"{"a":1,"b":2,"a":3}"#).unwrap(),
            r#"{"a": 3, "b": 2}"#
        );
        assert_eq!(norm("\"x\"").unwrap(), "\"x\"");
    }

    #[test]
    fn numbers_print_like_python() {
        let cases = [
            ("0", "0"),
            ("-0", "0"),
            ("-0.0", "-0.0"),
            ("1.0", "1.0"),
            ("1.50", "1.5"),
            ("1e2", "100.0"),
            ("1E+2", "100.0"),
            ("0.1", "0.1"),
            ("1e-4", "0.0001"),
            ("1e-5", "1e-05"),
            ("1.5e-7", "1.5e-07"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
            ("123456789012345678", "123456789012345678"),
            ("1.2345678901234567e+30", "1.2345678901234567e+30"),
            ("1e400", "Infinity"),
            ("-1e400", "-Infinity"),
            ("NaN", "NaN"),
            ("Infinity", "Infinity"),
            ("-Infinity", "-Infinity"),
            ("5e-324", "5e-324"),
            ("1.7976931348623157e308", "1.7976931348623157e+308"),
            ("123.456", "123.456"),
            ("0.000123", "0.000123"),
            ("9007199254740993", "9007199254740993"),
            ("9007199254740993.0", "9007199254740992.0"),
        ];
        for (input, expected) in cases {
            assert_eq!(norm(input).as_deref(), Some(expected), "input {input}");
        }
    }

    #[test]
    fn strings_escape_like_python() {
        assert_eq!(
            norm(r#""a\u00e4\n\t\"\\\/\u0001\u007f""#).unwrap(),
            "\"aä\\n\\t\\\"\\\\/\\u0001\u{7f}\""
        );
        assert_eq!(norm(r#""\ud83d\ude00""#).unwrap(), "\"😀\"");
        assert_eq!(norm(r#""\ud83d""#).unwrap(), "\"\u{FFFD}\"");
        assert_eq!(norm(r#""\ud83dx""#).unwrap(), "\"\u{FFFD}x\"");
        assert_eq!(norm(r#""\ud83d\u0041""#).unwrap(), "\"\u{FFFD}A\"");
        assert_eq!(norm("\"\u{2028}ü中\"").unwrap(), "\"\u{2028}ü中\"");
    }

    #[test]
    fn rejects_what_python_rejects() {
        let bad = [
            "",
            " ",
            "{",
            "[1,]",
            "{\"a\":1,}",
            "{a:1}",
            "{'a':1}",
            "01",
            "1.",
            ".5",
            "+1",
            "-",
            "1e",
            "tru",
            "nul",
            "\"abc",
            "\"a\nb\"",
            "\"\\x\"",
            "\"\\u12\"",
            "[1 2]",
            "{\"a\" 1}",
            "1 2",
            "\u{feff}1",
            "[\"a\":1]",
            "nan",
            "inf",
            "-NaN",
            "--1",
            "0x10",
            "1_000",
        ];
        for text in bad {
            assert_eq!(norm(text), None, "input {text:?}");
        }
        assert!(norm(&"9".repeat(4300)).is_some());
        assert!(norm(&"9".repeat(4301)).is_none());
        assert!(
            norm(&format!(
                "{}{}",
                "[".repeat(MAX_DEPTH),
                "]".repeat(MAX_DEPTH)
            ))
            .is_some()
        );
        assert!(
            norm(&format!(
                "{}{}",
                "[".repeat(MAX_DEPTH + 1),
                "]".repeat(MAX_DEPTH + 1)
            ))
            .is_none()
        );
    }
}
