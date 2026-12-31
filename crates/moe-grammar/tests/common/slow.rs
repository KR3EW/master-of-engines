//! A slow second implementation, written from the documentation alone: it
//! reads the whole text from the start, tries every way to read it, and works
//! on the schema itself.
//!
//! Members are expected in alphabetical order, the order in which the general
//! JSON reader returns them; the schemas of the tests are written that way.

use serde_json::Value;

pub struct Slow<'a> {
    root: &'a Value,
    text: &'a [u8],
    /// The text ended where more could have followed.
    open: bool,
}

/// Whether `text` can be continued or is complete, and whether it is complete.
pub fn read(schema: &Value, text: &[u8]) -> (bool, bool) {
    let mut slow = Slow {
        root: schema,
        text,
        open: false,
    };
    let ends = slow.value(schema, 0);
    let complete = ends.contains(&text.len());
    (complete || slow.open, complete)
}

type Ends = Vec<usize>;

impl Slow<'_> {
    fn literal(&mut self, literal: &[u8], at: usize) -> Ends {
        let rest = &self.text[at..];
        if rest.starts_with(literal) {
            return vec![at + literal.len()];
        }
        self.open |= literal.starts_with(rest);
        Vec::new()
    }

    /// Everywhere whitespace from `at` on may stop, after 64 bytes at most.
    fn space(&self, at: usize) -> Ends {
        let count = self.text[at..]
            .iter()
            .take_while(|b| b" \t\r\n".contains(b))
            .count();
        (at..=at + count.min(64)).collect()
    }

    fn after_space(&mut self, at: usize, mut read: impl FnMut(&mut Self, usize) -> Ends) -> Ends {
        let mut ends = Vec::new();
        for at in self.space(at) {
            ends.extend(read(self, at));
        }
        ends
    }

    fn value(&mut self, schema: &Value, at: usize) -> Ends {
        let any =
            serde_json::json!({"type": ["object", "array", "string", "number", "boolean", "null"]});
        let schema = match schema {
            Value::Bool(true) => &any,
            Value::Bool(false) => return Vec::new(),
            schema => schema,
        };
        if let Some(target) = schema["$ref"].as_str() {
            let target = self.root.pointer(&target[1..].replace("%25", "%")).unwrap();
            return self.value(target, at);
        }
        if let Some(choices) = schema["anyOf"].as_array() {
            return choices.iter().flat_map(|c| self.value(c, at)).collect();
        }
        if let Some(value) = schema.get("const") {
            return self.constant(value, at);
        }
        if let Some(values) = schema["enum"].as_array() {
            let strings_only = schema["type"] == "string";
            return values
                .iter()
                .filter(|v| v.is_string() || !strings_only)
                .flat_map(|v| self.constant(v, at))
                .collect();
        }
        let types: Vec<&str> = match &schema["type"] {
            Value::String(name) => vec![name],
            Value::Array(names) => names.iter().filter_map(Value::as_str).collect(),
            _ => return self.value(&Value::Bool(true), at),
        };
        types
            .into_iter()
            .flat_map(|kind| match kind {
                "null" => self.literal(b"null", at),
                "boolean" => {
                    let mut ends = self.literal(b"true", at);
                    ends.extend(self.literal(b"false", at));
                    ends
                }
                "string" => {
                    let limit = |name: &str| schema[name].as_u64().map(|n| n as usize);
                    let min = limit("minLength").unwrap_or(0);
                    let max = limit("maxLength").unwrap_or(usize::MAX);
                    self.string(at, min, max, true)
                        .into_iter()
                        .map(|(end, _)| end)
                        .collect()
                }
                "number" | "integer" => self.number(schema, kind == "integer", at),
                "array" => {
                    let limit = |name: &str| schema[name].as_u64().map(|n| n as usize);
                    let item = schema.get("items").unwrap_or(&Value::Bool(true));
                    let min = limit("minItems").unwrap_or(0);
                    let max = limit("maxItems").unwrap_or(usize::MAX);
                    self.array(&|_| item, min, max, at)
                }
                "object" => {
                    let empty = serde_json::Map::new();
                    let properties = schema["properties"].as_object().unwrap_or(&empty);
                    let required: Vec<&str> = schema["required"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .collect();
                    let extra = schema
                        .get("additionalProperties")
                        .unwrap_or(&Value::Bool(true));
                    let mut members: Vec<(&str, &Value, bool)> = properties
                        .iter()
                        .map(|(name, s)| (name.as_str(), s, required.contains(&name.as_str())))
                        .collect();
                    for name in &required {
                        if !properties.contains_key(*name) {
                            members.push((*name, extra, true));
                        }
                    }
                    self.object(&members, extra, at)
                }
                other => panic!("{other}"),
            })
            .collect()
    }

    fn constant(&mut self, value: &Value, at: usize) -> Ends {
        match value {
            Value::Array(items) => {
                let items: Vec<Value> = items
                    .iter()
                    .map(|i| serde_json::json!({"const": i}))
                    .collect();
                self.array(&|i| &items[i], items.len(), items.len(), at)
            }
            Value::Object(members) => {
                let schemas: Vec<(&str, Value)> = members
                    .iter()
                    .map(|(name, v)| (name.as_str(), serde_json::json!({"const": v})))
                    .collect();
                let members: Vec<(&str, &Value, bool)> =
                    schemas.iter().map(|(name, v)| (*name, v, true)).collect();
                self.object(&members, &Value::Bool(false), at)
            }
            scalar => self.literal(scalar.to_string().as_bytes(), at),
        }
    }

    fn array<'s>(
        &mut self,
        item: &dyn Fn(usize) -> &'s Value,
        min: usize,
        max: usize,
        at: usize,
    ) -> Ends {
        let mut ends = Vec::new();
        // Positions before the item with number `count`.
        let mut starts = self.literal(b"[", at);
        if min == 0 {
            for &at in &starts {
                ends.extend(self.after_space(at, |s, at| s.literal(b"]", at)));
            }
        }
        let mut count = 0;
        while !starts.is_empty() && count < max {
            let mut next = Vec::new();
            for at in starts {
                for at in self.after_space(at, |s, at| s.value(item(count), at)) {
                    if count + 1 >= min {
                        ends.extend(self.after_space(at, |s, at| s.literal(b"]", at)));
                    }
                    if count + 1 < max {
                        next.extend(self.after_space(at, |s, at| s.literal(b",", at)));
                    }
                }
            }
            starts = next;
            count += 1;
        }
        ends
    }

    fn object(&mut self, members: &[(&str, &Value, bool)], extra: &Value, at: usize) -> Ends {
        let mut ends = Vec::new();
        for at in self.literal(b"{", at) {
            if members.iter().all(|(_, _, required)| !required) {
                ends.extend(self.after_space(at, |s, at| s.literal(b"}", at)));
            }
            ends.extend(self.after_space(at, |s, at| s.member(members, members, extra, at)));
        }
        ends
    }

    /// The next member, one of `left` or an extra one, and all after it.
    fn member(
        &mut self,
        left: &[(&str, &Value, bool)],
        all: &[(&str, &Value, bool)],
        extra: &Value,
        at: usize,
    ) -> Ends {
        let mut ends = Vec::new();
        for (i, (name, schema, required)) in left.iter().enumerate() {
            // A member that nothing fits is never begun.
            if **schema != Value::Bool(false) {
                let name = Value::from(*name).to_string();
                for at in self.literal(name.as_bytes(), at) {
                    ends.extend(self.rest(&left[i + 1..], all, extra, schema, at));
                }
            }
            if *required {
                return ends;
            }
        }
        if *extra != Value::Bool(false) {
            for (at, name) in self.string(at, 0, usize::MAX, all.is_empty()) {
                if all.iter().all(|(declared, _, _)| *declared != name) {
                    ends.extend(self.rest(&[], all, extra, extra, at));
                }
            }
        }
        ends
    }

    /// The colon and the value of a member, and all after it.
    fn rest(
        &mut self,
        left: &[(&str, &Value, bool)],
        all: &[(&str, &Value, bool)],
        extra: &Value,
        schema: &Value,
        at: usize,
    ) -> Ends {
        let mut ends = Vec::new();
        for at in self.after_space(at, |s, at| s.literal(b":", at)) {
            for at in self.after_space(at, |s, at| s.value(schema, at)) {
                if left.iter().all(|(_, _, required)| !required) {
                    ends.extend(self.after_space(at, |s, at| s.literal(b"}", at)));
                }
                let more = left
                    .iter()
                    .any(|(_, schema, _)| **schema != Value::Bool(false))
                    || *extra != Value::Bool(false);
                if more {
                    for at in self.after_space(at, |s, at| s.literal(b",", at)) {
                        ends.extend(self.after_space(at, |s, at| s.member(left, all, extra, at)));
                    }
                }
            }
        }
        ends
    }

    /// The end of the string at `at` and its text.
    fn string(&mut self, at: usize, min: usize, max: usize, escapes: bool) -> Vec<(usize, String)> {
        let Some(&start) = self.literal(b"\"", at).first() else {
            return Vec::new();
        };
        let mut at = start;
        let mut count = 0;
        loop {
            let rest = &self.text[at..];
            match rest.first() {
                None => {
                    self.open = true;
                    return Vec::new();
                }
                Some(b'"') => {
                    if count < min {
                        return Vec::new();
                    }
                    let quoted = &self.text[start - 1..=at];
                    return vec![(at + 1, serde_json::from_slice(quoted).unwrap())];
                }
                Some(0..=0x1f) => return Vec::new(),
                Some(b'\\') if !escapes => return Vec::new(),
                Some(_) => {}
            }
            count += 1;
            if count > max {
                return Vec::new();
            }
            let length = if rest[0] == b'\\' {
                escape(rest)
            } else {
                character(rest)
            };
            match length {
                Length::Bytes(n) => at += n,
                Length::Unfinished => {
                    self.open = true;
                    return Vec::new();
                }
                Length::Wrong => return Vec::new(),
            }
        }
    }

    fn number(&mut self, schema: &Value, integer: bool, at: usize) -> Ends {
        let bounds: Vec<(&str, f64)> =
            ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]
                .into_iter()
                .filter_map(|name| Some((name, schema[name].as_f64()?)))
                .collect();
        let fits = |text: &str| {
            let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, ""));
            let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
            if whole.trim_start_matches('-').len() > 20
                || fraction.len() > if bounds.is_empty() { 30 } else { 15 }
                || exponent.trim_start_matches(['+', '-']).len() > 2
            {
                return false;
            }
            let plain = !text.contains(['e', 'E']);
            serde_json::from_str::<Value>(text).is_ok()
                && text.trim() == text
                && (!integer || (plain && !text.contains('.') && text != "-0"))
                && (bounds.is_empty() || plain)
                && bounds.iter().all(|&(name, bound)| {
                    let value: f64 = text.parse().unwrap();
                    match name {
                        "minimum" => value >= bound,
                        "maximum" => value <= bound,
                        "exclusiveMinimum" => value > bound,
                        _ => value < bound,
                    }
                })
        };
        let count = self.text[at..]
            .iter()
            .take_while(|b| b"+-.eE0123456789".contains(b))
            .count();
        let text = std::str::from_utf8(&self.text[at..at + count]).unwrap();
        let ends = (1..=count)
            .filter(|&n| fits(&text[..n]))
            .map(|n| at + n)
            .collect();
        if at + count == self.text.len() {
            // Try all short continuations.
            let mut tails = vec![String::new()];
            for n in 0..1000 {
                for width in 1..=3 {
                    tails.push(format!("{n:0width$}"));
                    tails.push(format!(".{n:0width$}"));
                    tails.push(format!("{}.{:02}", n / 100, n % 100));
                    tails.push(format!("-{}.{:02}", n / 100, n % 100));
                    tails.push(format!("-{n}"));
                }
            }
            if bounds.is_empty() {
                tails.truncate(20);
                tails.extend(["1", "-1"].map(String::from));
            }
            self.open |= tails.iter().any(|tail| fits(&format!("{text}{tail}")));
        }
        ends
    }
}

enum Length {
    Bytes(usize),
    Unfinished,
    Wrong,
}

fn character(rest: &[u8]) -> Length {
    for n in 1..=rest.len().min(4) {
        match std::str::from_utf8(&rest[..n]) {
            Ok(_) => return Length::Bytes(n),
            Err(e) if e.error_len().is_some() => return Length::Wrong,
            Err(_) => {}
        }
    }
    Length::Unfinished
}

/// All escapes of one character are texts of at most twelve bytes.
fn escape(rest: &[u8]) -> Length {
    let Some(kind) = rest.get(1) else {
        return Length::Unfinished;
    };
    if b"\"\\/bfnrt".contains(kind) {
        return Length::Bytes(2);
    }
    if *kind != b'u' {
        return Length::Wrong;
    }
    // The unit begun by the digits, as a range.
    let unit = |digits: &[u8]| {
        let digits = &digits[..digits.len().min(4)];
        let mut range = (0u32, 0x10000u32);
        for &digit in digits {
            let value = char::from(digit).to_digit(16)?;
            let part = (range.1 - range.0) / 16;
            range = (range.0 + value * part, range.0 + (value + 1) * part);
        }
        Some((range, digits.len() == 4))
    };
    let Some(((from, to), complete)) = unit(&rest[2..]) else {
        return Length::Wrong;
    };
    if from >= 0xdc00 && to <= 0xe000 {
        return Length::Wrong;
    }
    if !complete {
        return Length::Unfinished;
    }
    if !(0xd800..0xdc00).contains(&from) {
        return Length::Bytes(6);
    }
    match (rest.get(6), rest.get(7)) {
        (None, _) | (Some(b'\\'), None) => return Length::Unfinished,
        (Some(b'\\'), Some(b'u')) => {}
        _ => return Length::Wrong,
    }
    match unit(&rest[8..]) {
        Some(((from, to), complete)) if from < 0xe000 && to > 0xdc00 => {
            if complete {
                Length::Bytes(12)
            } else {
                Length::Unfinished
            }
        }
        _ => Length::Wrong,
    }
}
