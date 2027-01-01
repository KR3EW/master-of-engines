//! Turns a JSON Schema into nodes of a [`Grammar`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use crate::grammar::{Array, Grammar, MAX_ALTERNATIVES, MAX_DEPTH, Node, NodeId, Object, Property};
use crate::json::{self, Json};
use crate::number::{Bounds, Limit, is_whole};
use crate::trie::ByteTrie;

/// Longest schema text in bytes.
const MAX_SCHEMA_BYTES: usize = 512 * 1024;

/// Why a schema was refused: where, and what is wrong or not supported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError {
    /// JSON pointer into the schema, empty for its root.
    pub path: String,
    /// The reason, for the author of the schema.
    pub message: String,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            f.write_str(&self.message)
        } else {
            write!(f, "{}: {}", self.path, self.message)
        }
    }
}

impl std::error::Error for SchemaError {}

/// Position in the schema; shares the positions above it.
struct Path<'a> {
    parent: Option<Rc<Path<'a>>>,
    name: Cow<'a, str>,
}

type At<'a> = Option<Rc<Path<'a>>>;

fn below<'a>(at: &At<'a>, name: impl Into<Cow<'a, str>>) -> At<'a> {
    Some(Rc::new(Path {
        parent: at.clone(),
        name: name.into(),
    }))
}

fn error(at: &At<'_>, message: impl Into<String>) -> SchemaError {
    let mut names = Vec::new();
    let mut next = at;
    while let Some(path) = next {
        names.push(shorten(&path.name).replace('~', "~0").replace('/', "~1"));
        next = &path.parent;
    }
    names.push(String::new());
    names.reverse();
    SchemaError {
        path: names.join("/"),
        message: message.into(),
    }
}

/// Text from the schema for a message.
fn shorten(text: &str) -> String {
    match text.char_indices().nth(60) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}

const TYPES: [&str; 7] = [
    "object", "array", "string", "integer", "number", "boolean", "null",
];

/// Keywords without effect on what is valid.
const NOTES: [&str; 12] = [
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$comment",
    "$schema",
    "$defs",
    "definitions",
    "$id",
];

/// Supported keywords, with the type they belong to.
const LIMITS: [(&str, &str); 13] = [
    ("properties", "object"),
    ("required", "object"),
    ("additionalProperties", "object"),
    ("items", "array"),
    ("minItems", "array"),
    ("maxItems", "array"),
    ("minLength", "string"),
    ("maxLength", "string"),
    ("minimum", "number"),
    ("maximum", "number"),
    ("exclusiveMinimum", "number"),
    ("exclusiveMaximum", "number"),
    ("uniqueItems", "array"),
];

pub(crate) fn compile(text: &str) -> Result<Grammar, SchemaError> {
    if text.len() > MAX_SCHEMA_BYTES {
        let message = format!("the schema is longer than {MAX_SCHEMA_BYTES} bytes");
        return Err(error(&None, message));
    }
    let root = json::read(text).map_err(|(at, what)| {
        error(
            &None,
            format!("the schema is not valid JSON at byte {at}: {what}"),
        )
    })?;
    let mut compiler = Compiler {
        root: &root,
        nodes: Vec::new(),
        ids: HashMap::new(),
        waiting: Vec::new(),
        any: None,
    };
    let id = compiler.schema(&root, &None);
    let mut places = HashMap::new();
    while let Some((schema, id, at)) = compiler.waiting.pop() {
        compiler.nodes[id as usize] = compiler.compile(schema, &at)?;
        places.insert(id, at);
    }
    let grammar = Grammar::new(compiler.nodes, id).map_err(|node| {
        let at = places.get(&node).unwrap_or(&None);
        error(
            at,
            format!("too many alternatives in one place, at most {MAX_ALTERNATIVES} are supported"),
        )
    })?;
    match grammar.height(id) {
        Some(height) if height <= MAX_DEPTH => Ok(grammar),
        Some(_) => Err(error(
            &None,
            format!("every value that fits is nested deeper than {MAX_DEPTH} levels"),
        )),
        None => Err(error(&None, "no finite value fits this schema")),
    }
}

struct Compiler<'a> {
    root: &'a Json,
    nodes: Vec<Node>,
    /// Nodes of the schemas seen, by address.
    ids: HashMap<*const Json, NodeId>,
    waiting: Vec<(&'a Json, NodeId, At<'a>)>,
    any: Option<NodeId>,
}

impl<'a> Compiler<'a> {
    fn add(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() as NodeId - 1
    }

    /// The node of a schema, compiled later.
    fn schema(&mut self, schema: &'a Json, at: &At<'a>) -> NodeId {
        if let Some(&id) = self.ids.get(&std::ptr::from_ref(schema)) {
            return id;
        }
        let id = self.add(Node::Union(Vec::new()));
        self.ids.insert(schema, id);
        self.waiting.push((schema, id, at.clone()));
        id
    }

    fn any(&mut self) -> NodeId {
        if let Some(id) = self.any {
            return id;
        }
        let id = Grammar::add_any(&mut self.nodes);
        self.any = Some(id);
        id
    }

    fn compile(&mut self, schema: &'a Json, at: &At<'a>) -> Result<Node, SchemaError> {
        let members = match schema {
            Json::Bool(true) => return Ok(Node::Union(vec![self.any()])),
            Json::Bool(false) => return Ok(Node::Union(Vec::new())),
            Json::Object(members) => members,
            _ => return Err(error(at, "a schema must be an object or a boolean")),
        };

        // The one keyword that decides alone, and the others beside it.
        let mut alone: Option<(&str, &'a Json)> = None;
        let mut limits: Vec<&str> = Vec::new();
        for (name, value) in members {
            let name = name.as_str();
            match name {
                "$id" if at.is_some() => {
                    return Err(error(at, "\"$id\" is only supported at the root"));
                }
                "$ref" | "enum" | "const" | "anyOf" => {
                    if let Some((other, _)) = alone {
                        let message = format!("{name:?} cannot be combined with {other:?}");
                        return Err(error(at, message));
                    }
                    alone = Some((name, value));
                }
                "type" => {}
                "uniqueItems" if *value == Json::Bool(false) => {}
                "uniqueItems" => {
                    return Err(error(at, "the keyword \"uniqueItems\" is not supported"));
                }
                _ if LIMITS.iter().any(|(limit, _)| *limit == name) => limits.push(name),
                _ if NOTES.contains(&name) || name.starts_with("x-") => {}
                _ => {
                    let message = format!("the keyword {:?} is not supported", shorten(name));
                    return Err(error(at, message));
                }
            }
        }
        let types = match schema.get("type") {
            None => None,
            Some(value) => Some(types(value, &below(at, "type"))?),
        };

        if let Some((name, value)) = alone {
            let combined = if let Some(limit) = limits.first() {
                Some(*limit)
            } else {
                (types.is_some() && matches!(name, "$ref" | "anyOf")).then_some("type")
            };
            if let Some(other) = combined {
                let message = format!("{name:?} cannot be combined with {other:?}");
                return Err(error(at, message));
            }
            let at = &below(at, name);
            return match name {
                "$ref" => self.reference(value, at),
                "anyOf" => self.any_of(value, at),
                _ => {
                    let values = match (name, value) {
                        ("const", value) => std::slice::from_ref(value),
                        (_, Json::Array(values)) if !values.is_empty() => values.as_slice(),
                        _ => return Err(error(at, "expected an array with at least one value")),
                    };
                    let fitting: Vec<&'a Json> = values
                        .iter()
                        .filter(|value| types.as_ref().is_none_or(|types| has_type(value, types)))
                        .collect();
                    if fitting.is_empty() {
                        return Err(error(at, "no value here has the given type"));
                    }
                    Ok(self.values(&fitting))
                }
            };
        }

        let types = types.unwrap_or_else(|| {
            // Keywords without a type are meant for the type they belong to.
            LIMITS
                .iter()
                .filter(|(limit, _)| limits.contains(limit))
                .map(|&(_, kind)| kind)
                .collect()
        });
        if types.is_empty() {
            return Ok(Node::Union(vec![self.any()]));
        }
        let mut choices = Vec::new();
        for kind in TYPES {
            // Every integer is a number too.
            if !types.contains(&kind) || (kind == "integer" && types.contains(&"number")) {
                continue;
            }
            let node = match kind {
                "object" => self.object(schema, at)?,
                "array" => self.array(schema, at)?,
                "string" => {
                    let (min, max) = counts(schema, "minLength", "maxLength", at)?;
                    Node::String { min, max }
                }
                "boolean" => Node::literals(vec![b"true".to_vec(), b"false".to_vec()]),
                "null" => Node::literals(vec![b"null".to_vec()]),
                _ => number(schema, kind == "integer", at)?,
            };
            choices.push(node);
        }
        if choices.len() == 1 {
            return Ok(choices.remove(0));
        }
        Ok(Node::Union(
            choices.into_iter().map(|node| self.add(node)).collect(),
        ))
    }

    fn reference(&mut self, value: &'a Json, at: &At<'a>) -> Result<Node, SchemaError> {
        let Json::String(target) = value else {
            return Err(error(at, "expected a string"));
        };
        let missing = || error(at, format!("{:?} does not exist", shorten(target)));
        let Some(pointer) = target.strip_prefix('#') else {
            return Err(error(
                at,
                "only references inside the schema (\"#...\") are supported",
            ));
        };
        let pointer = percent_decode(pointer).ok_or_else(missing)?;
        let mut schema = self.root;
        let mut place = None;
        if !pointer.is_empty() {
            let Some(names) = pointer.strip_prefix('/') else {
                return Err(error(at, "references to an \"$anchor\" are not supported"));
            };
            for name in names.split('/') {
                let name = name.replace("~1", "/").replace("~0", "~");
                match schema {
                    Json::Object(members) => {
                        let member = members.iter().find(|(n, _)| *n == name);
                        let (name, value) = member.ok_or_else(missing)?;
                        place = below(&place, name);
                        schema = value;
                    }
                    Json::Array(items) => {
                        let index: usize = name.parse().map_err(|_| missing())?;
                        schema = items.get(index).ok_or_else(missing)?;
                        place = below(&place, name);
                    }
                    _ => return Err(missing()),
                }
            }
        }
        Ok(Node::Union(vec![self.schema(schema, &place)]))
    }

    fn any_of(&mut self, value: &'a Json, at: &At<'a>) -> Result<Node, SchemaError> {
        let schemas = match value {
            Json::Array(schemas) if !schemas.is_empty() => schemas,
            _ => return Err(error(at, "expected an array with at least one schema")),
        };
        // Single constants are read together, as in an enum.
        let mut constants = Vec::new();
        let mut choices = Vec::new();
        for (index, schema) in schemas.iter().enumerate() {
            match schema {
                Json::Object(members)
                    if members.iter().all(|(name, _)| {
                        name == "const" || NOTES[..8].contains(&name.as_str())
                    }) && schema.get("const").is_some() =>
                {
                    constants.extend(schema.get("const"));
                }
                _ => choices.push(self.schema(schema, &below(at, index.to_string()))),
            }
        }
        if !constants.is_empty() {
            let node = self.values(&constants);
            choices.push(self.add(node));
        }
        Ok(Node::Union(choices))
    }

    /// The node for exactly these values.
    fn values(&mut self, values: &[&'a Json]) -> Node {
        let mut literals = Vec::new();
        let mut choices = Vec::new();
        for value in values {
            match value {
                Json::Null => literals.push(b"null".to_vec()),
                Json::Bool(value) => literals.push(value.to_string().into_bytes()),
                Json::Number(text) => literals.push(text.clone().into_bytes()),
                Json::String(text) => literals.push(json::quote(text)),
                Json::Array(items) => {
                    let first = items.iter().map(|item| self.value(item)).collect();
                    let count = items.len() as u32;
                    let node = Node::Array(Array {
                        first,
                        rest: None,
                        min: count,
                        max: count,
                    });
                    choices.push(self.add(node));
                }
                Json::Object(members) => {
                    let properties = members
                        .iter()
                        .map(|(name, value)| Property {
                            name: json::quote(name),
                            node: self.value(value),
                            required: true,
                        })
                        .collect();
                    let node = Node::Object(Object::new(properties, None));
                    choices.push(self.add(node));
                }
            }
        }
        if choices.is_empty() {
            return Node::literals(literals);
        }
        if !literals.is_empty() {
            choices.push(self.add(Node::literals(literals)));
        }
        Node::Union(choices)
    }

    fn value(&mut self, value: &'a Json) -> NodeId {
        let node = self.values(&[value]);
        self.add(node)
    }

    fn object(&mut self, schema: &'a Json, at: &At<'a>) -> Result<Node, SchemaError> {
        let extra = match schema.get("additionalProperties") {
            None => Some(self.any()),
            Some(Json::Bool(false)) => None,
            Some(extra) => Some(self.schema(extra, &below(at, "additionalProperties"))),
        };
        let mut required: HashMap<&str, bool> = HashMap::new();
        let mut names: Vec<&str> = Vec::new();
        match schema.get("required") {
            None => {}
            Some(Json::Array(items)) => {
                for item in items {
                    let Json::String(name) = item else {
                        return Err(error(&below(at, "required"), "expected strings"));
                    };
                    if required.insert(name, false).is_none() {
                        names.push(name);
                    }
                }
            }
            Some(_) => return Err(error(&below(at, "required"), "expected an array")),
        }
        let mut properties = Vec::new();
        match schema.get("properties") {
            None => {}
            Some(Json::Object(members)) => {
                let at = below(at, "properties");
                for (name, schema) in members {
                    let declared = required.get_mut(name.as_str());
                    properties.push(Property {
                        name: json::quote(name),
                        required: declared.is_some(),
                        node: self.schema(schema, &below(&at, name)),
                    });
                    if let Some(declared) = declared {
                        *declared = true;
                    }
                }
            }
            Some(_) => return Err(error(&below(at, "properties"), "expected an object")),
        }
        for name in names.into_iter().filter(|name| !required[name]) {
            let Some(node) = extra else {
                let message = format!(
                    "{:?} is neither in \"properties\" nor allowed by \"additionalProperties\"",
                    shorten(name)
                );
                return Err(error(&below(at, "required"), message));
            };
            properties.push(Property {
                name: json::quote(name),
                node,
                required: true,
            });
        }
        Ok(Node::Object(Object::new(properties, extra)))
    }

    fn array(&mut self, schema: &'a Json, at: &At<'a>) -> Result<Node, SchemaError> {
        let (min, max) = counts(schema, "minItems", "maxItems", at)?;
        let rest = match schema.get("items") {
            None => self.any(),
            Some(Json::Array(_)) => {
                return Err(error(
                    &below(at, "items"),
                    "a list of schemas is not supported",
                ));
            }
            Some(items) => self.schema(items, &below(at, "items")),
        };
        Ok(Node::Array(Array {
            first: Vec::new(),
            rest: Some(rest),
            min,
            max,
        }))
    }
}

fn types<'a>(value: &'a Json, at: &At<'_>) -> Result<Vec<&'a str>, SchemaError> {
    let names = match value {
        Json::Array(names) if !names.is_empty() => names.as_slice(),
        value => std::slice::from_ref(value),
    };
    names
        .iter()
        .map(|name| match name {
            Json::String(name) if TYPES.contains(&name.as_str()) => Ok(name.as_str()),
            Json::String(name) => Err(error(at, format!("unknown type {:?}", shorten(name)))),
            _ => Err(error(
                at,
                "expected the name of a type or an array of names",
            )),
        })
        .collect()
}

fn has_type(value: &Json, types: &[&str]) -> bool {
    types.iter().any(|&kind| match value {
        Json::Null => kind == "null",
        Json::Bool(_) => kind == "boolean",
        Json::Number(text) => kind == "number" || (kind == "integer" && is_whole(text)),
        Json::String(_) => kind == "string",
        Json::Array(_) => kind == "array",
        Json::Object(_) => kind == "object",
    })
}

/// Two limits on a count; `u32::MAX` stands for no upper limit.
fn counts<'a>(
    schema: &Json,
    min: &'a str,
    max: &'a str,
    at: &At<'a>,
) -> Result<(u32, u32), SchemaError> {
    let read = |name: &'a str| match schema.get(name) {
        None => Ok(None),
        // Whole numbers may be written as "2.0" or "2e1".
        Some(Json::Number(text)) if is_whole(text) && !text.starts_with('-') => {
            let value: f64 = text.parse().unwrap_or(f64::MAX);
            Ok(Some(value.min(f64::from(u32::MAX)) as u32))
        }
        Some(_) => Err(error(
            &below(at, name),
            "expected a whole number, at least 0",
        )),
    };
    let low = read(min)?.unwrap_or(0);
    let high = read(max)?.unwrap_or(u32::MAX);
    if low == u32::MAX {
        return Err(error(&below(at, min), "the limit is too large"));
    }
    if low > high {
        return Err(error(at, format!("{min:?} is larger than {max:?}")));
    }
    Ok((low, high))
}

fn number<'a>(schema: &Json, integer: bool, at: &At<'a>) -> Result<Node, SchemaError> {
    let mut limits = [Vec::new(), Vec::new()];
    for (name, side, exclusive) in [
        ("minimum", 0, false),
        ("exclusiveMinimum", 0, true),
        ("maximum", 1, false),
        ("exclusiveMaximum", 1, true),
    ] {
        match schema.get(name) {
            None => {}
            Some(Json::Number(text)) => limits[side].push(Limit { text, exclusive }),
            Some(_) => return Err(error(&below(at, name), "expected a number")),
        }
    }
    let [low, high] = &limits;
    if low.is_empty() && high.is_empty() {
        return Ok(Node::FreeNumber { integer });
    }
    match Bounds::new(integer, low, high) {
        Some(bounds) => Ok(Node::Number(bounds)),
        None => Err(error(
            at,
            "no number of up to 20 digits before and 15 after the decimal point lies within the limits",
        )),
    }
}

fn percent_decode(text: &str) -> Option<String> {
    let mut bytes = text.bytes();
    let mut out = Vec::with_capacity(text.len());
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let high = char::from(bytes.next()?).to_digit(16)?;
            let low = char::from(bytes.next()?).to_digit(16)?;
            out.push((high * 16 + low) as u8);
        } else {
            out.push(byte);
        }
    }
    String::from_utf8(out).ok()
}

impl Node {
    /// Exactly one of these texts.
    pub(crate) fn literals(mut texts: Vec<Vec<u8>>) -> Self {
        texts.sort_unstable();
        let entries = texts.iter().map(|text| (text.as_slice(), 0));
        Self::Literals(ByteTrie::from_sorted(entries))
    }
}
