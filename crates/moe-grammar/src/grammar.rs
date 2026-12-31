//! The compiled form of a schema.

use crate::number::Bounds;
use crate::schema::{self, SchemaError};
use crate::trie::{ByteTrie, NONE};

/// Deepest nesting of arrays and objects in the output. Common readers stop
/// at 128.
pub(crate) const MAX_DEPTH: u32 = 100;
/// Most alternatives in one place of a schema.
pub(crate) const MAX_ALTERNATIVES: usize = 128;
/// Most schemas looked at to find the alternatives of one place.
const MAX_VISITS: usize = 1024;
/// Height of a node that no finite value fits.
const ENDLESS: u32 = u32::MAX;

pub(crate) type NodeId = u32;

#[derive(Debug)]
pub(crate) enum Node {
    /// Any of these; none fits nothing.
    Union(Vec<NodeId>),
    Object(Object),
    Array(Array),
    /// Limits in characters; `u32::MAX` is no upper limit.
    String {
        min: u32,
        max: u32,
    },
    /// Exactly one of these texts.
    Literals(ByteTrie),
    FreeNumber {
        integer: bool,
    },
    Number(Bounds),
}

#[derive(Debug)]
pub(crate) struct Property {
    /// The name as a JSON string, quotes included.
    pub name: Vec<u8>,
    pub node: NodeId,
    pub required: bool,
}

/// Members come in the order of `properties`, then any others.
#[derive(Debug)]
pub(crate) struct Object {
    pub properties: Vec<Property>,
    /// Schema of members that are not in `properties`.
    pub extra: Option<NodeId>,
    /// The names after their opening quote; values index `properties`.
    pub names: ByteTrie,
    /// For each node of `names` the properties at or below it, ascending.
    under: Vec<Vec<u32>>,
    /// For each property the next required one from there on, or [`NONE`].
    next_required: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct Array {
    /// Schemas of the first items.
    pub first: Vec<NodeId>,
    /// Schema of all others.
    pub rest: Option<NodeId>,
    pub min: u32,
    /// `u32::MAX` is no upper limit.
    pub max: u32,
}

impl Object {
    pub fn new(properties: Vec<Property>, extra: Option<NodeId>) -> Self {
        let mut order: Vec<(&[u8], u32)> = (0..)
            .zip(&properties)
            .map(|(i, property)| (&property.name[1..], i))
            .collect();
        order.sort_unstable();
        let names = ByteTrie::from_sorted(order);
        let mut under = vec![Vec::new(); names.nodes.len()];
        for (i, property) in (0..).zip(&properties) {
            let mut node = 0;
            under[0].push(i);
            for &byte in &property.name[1..] {
                node = names.child(node, byte).unwrap_or(node);
                under[node as usize].push(i);
            }
        }
        let mut next_required = vec![NONE; properties.len() + 1];
        for (i, property) in properties.iter().enumerate().rev() {
            next_required[i] = if property.required {
                i as u32
            } else {
                next_required[i + 1]
            };
        }
        Self {
            properties,
            extra,
            names,
            under,
            next_required,
        }
    }

    /// Whether all required members from `next` on are there.
    pub fn complete(&self, next: u32) -> bool {
        self.next_required[next as usize] == NONE
    }

    /// The properties at or below a node of `names` that may come once those
    /// before `next` are written or skipped.
    pub fn open(&self, node: u32, next: u32) -> impl Iterator<Item = &Property> {
        let under = &self.under[node as usize];
        let last = self.next_required[next as usize];
        under[under.partition_point(|&i| i < next)..]
            .iter()
            .take_while(move |&&i| i <= last)
            .map(|&i| &self.properties[i as usize])
    }
}

impl Array {
    pub fn item(&self, index: u32) -> Option<NodeId> {
        self.first.get(index as usize).copied().or(self.rest)
    }

    /// The count after one more item. It stops where counting on makes no
    /// difference, so that long arrays return to the same state.
    pub fn counted(&self, count: u32) -> u32 {
        if self.max == u32::MAX && count >= self.min && count as usize >= self.first.len() {
            count
        } else {
            count + 1
        }
    }
}

/// What the output has to look like: JSON, or JSON that follows a schema.
///
/// It does not depend on a vocabulary; see [`GrammarMask`](crate::GrammarMask)
/// for its use.
#[derive(Debug)]
pub struct Grammar {
    pub(crate) nodes: Vec<Node>,
    pub(crate) root: NodeId,
    /// Levels of nesting that the flattest fitting value needs.
    heights: Vec<u32>,
    /// For each node the nodes other than unions that it stands for.
    alternatives: Vec<Vec<NodeId>>,
}

impl Grammar {
    /// Any JSON object.
    pub fn json_object() -> Self {
        let mut nodes = Vec::new();
        let any = Self::add_any(&mut nodes);
        nodes.push(Node::Object(Object::new(Vec::new(), Some(any))));
        Self::fixed(nodes)
    }

    /// Any JSON value.
    pub fn json_value() -> Self {
        let mut nodes = Vec::new();
        let any = Self::add_any(&mut nodes);
        nodes.push(Node::Union(vec![any]));
        Self::fixed(nodes)
    }

    /// JSON that follows `schema`, the text of a JSON Schema.
    ///
    /// See the [crate documentation](crate) for the supported keywords. Any
    /// other is an error, never ignored.
    pub fn json_schema(schema: &str) -> Result<Self, SchemaError> {
        schema::compile(schema)
    }

    /// Adds nodes for any value and returns the last.
    pub(crate) fn add_any(nodes: &mut Vec<Node>) -> NodeId {
        let first = nodes.len() as NodeId;
        let any = first + 5;
        nodes.push(Node::Object(Object::new(Vec::new(), Some(any))));
        nodes.push(Node::Array(Array {
            first: Vec::new(),
            rest: Some(any),
            min: 0,
            max: u32::MAX,
        }));
        nodes.push(Node::String {
            min: 0,
            max: u32::MAX,
        });
        nodes.push(Node::FreeNumber { integer: false });
        nodes.push(Node::literals(
            ["true", "false", "null"].map(|text| text.into()).to_vec(),
        ));
        nodes.push(Node::Union((first..any).collect()));
        any
    }

    /// A built-in grammar whose root is the last node.
    fn fixed(nodes: Vec<Node>) -> Self {
        let root = nodes.len() as NodeId - 1;
        Self::new(nodes, root).expect("built-in grammars have few alternatives")
    }

    /// Fails with the node that has too many alternatives.
    pub(crate) fn new(nodes: Vec<Node>, root: NodeId) -> Result<Self, NodeId> {
        let heights = heights(&nodes);
        let mut seen = vec![NONE; nodes.len()];
        let alternatives = (0..nodes.len() as NodeId)
            .map(|node| alternatives(&nodes, &heights, &mut seen, node).ok_or(node))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            nodes,
            root,
            heights,
            alternatives,
        })
    }

    /// Levels of nesting needed at least; `None` if no finite value fits.
    pub(crate) fn height(&self, node: NodeId) -> Option<u32> {
        Some(self.heights[node as usize]).filter(|&height| height != ENDLESS)
    }

    /// Whether some value of the node fits into `room` more levels.
    pub(crate) fn fits(&self, node: NodeId, room: u32) -> bool {
        self.heights[node as usize] <= room
    }

    pub(crate) fn alternatives(&self, node: NodeId) -> &[NodeId] {
        &self.alternatives[node as usize]
    }

    pub(crate) fn object(&self, node: NodeId) -> &Object {
        match &self.nodes[node as usize] {
            Node::Object(object) => object,
            other => unreachable!("not an object: {other:?}"),
        }
    }

    pub(crate) fn array(&self, node: NodeId) -> &Array {
        match &self.nodes[node as usize] {
            Node::Array(array) => array,
            other => unreachable!("not an array: {other:?}"),
        }
    }
}

/// The nodes a value of the given one needs.
fn needs(node: &Node) -> Vec<NodeId> {
    match node {
        Node::Union(choices) => choices.clone(),
        Node::Object(object) => object
            .properties
            .iter()
            .filter(|property| property.required)
            .map(|property| property.node)
            .collect(),
        Node::Array(array) => {
            let mut items: Vec<NodeId> = array.first.clone();
            items.truncate(array.min as usize);
            if array.min as usize > array.first.len() {
                items.extend(array.rest);
            }
            items
        }
        Node::String { .. } | Node::Literals(_) | Node::FreeNumber { .. } | Node::Number(_) => {
            Vec::new()
        }
    }
}

fn heights(nodes: &[Node]) -> Vec<u32> {
    let needs: Vec<Vec<NodeId>> = nodes.iter().map(needs).collect();
    let mut users: Vec<Vec<NodeId>> = vec![Vec::new(); nodes.len()];
    for (user, needed) in (0..).zip(&needs) {
        for &node in needed {
            users[node as usize].push(user);
        }
    }
    // Heights are settled in ascending order: a union has that of its first
    // settled choice, a container one more than the last of what it needs.
    let mut heights = vec![ENDLESS; nodes.len()];
    let mut open: Vec<usize> = needs.iter().map(Vec::len).collect();
    let mut level: Vec<NodeId> = Vec::new();
    let mut above: Vec<NodeId> = Vec::new();
    for (id, node) in (0..).zip(nodes) {
        match node {
            Node::Union(_) => {}
            Node::Object(_) | Node::Array(_) => {
                if open[id as usize] == 0 {
                    above.push(id);
                }
            }
            _ => level.push(id),
        }
    }
    let mut height = 0;
    while !(level.is_empty() && above.is_empty()) {
        while let Some(node) = level.pop() {
            if heights[node as usize] != ENDLESS {
                continue;
            }
            heights[node as usize] = height;
            for &user in &users[node as usize] {
                if matches!(nodes[user as usize], Node::Union(_)) {
                    level.push(user);
                } else {
                    open[user as usize] -= 1;
                    if open[user as usize] == 0 {
                        above.push(user);
                    }
                }
            }
        }
        std::mem::swap(&mut level, &mut above);
        height += 1;
    }
    heights
}

/// `None` if there are too many. `seen` holds for each node the last one whose
/// alternatives were looked for there.
fn alternatives(
    nodes: &[Node],
    heights: &[u32],
    seen: &mut [NodeId],
    start: NodeId,
) -> Option<Vec<NodeId>> {
    let mut found = Vec::new();
    let mut waiting = vec![start];
    let mut visits = 0;
    while let Some(node) = waiting.pop() {
        let index = node as usize;
        if heights[index] == ENDLESS || std::mem::replace(&mut seen[index], start) == start {
            continue;
        }
        visits += 1;
        if visits > MAX_VISITS {
            return None;
        }
        if let Node::Union(choices) = &nodes[index] {
            waiting.extend(choices.iter().rev());
        } else {
            found.push(node);
        }
    }
    (found.len() <= MAX_ALTERNATIVES).then_some(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn height(schema: &str) -> Option<u32> {
        let grammar = Grammar::json_schema(schema).unwrap();
        grammar.height(grammar.root)
    }

    #[test]
    fn heights_count_what_is_needed() {
        assert_eq!(height(r#"{"type":"string"}"#), Some(0));
        assert_eq!(height("true"), Some(0));
        assert_eq!(height(r#"{"type":"array"}"#), Some(1));
        assert_eq!(
            height(r#"{"type":"array","minItems":1,"items":{"type":"object"}}"#),
            Some(2)
        );
        assert_eq!(
            height(
                r##"{"$ref":"#/$defs/a","$defs":{"a":{"type":"object","required":["n"],
                "properties":{"n":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"array"}]}}}}}"##
            ),
            Some(2)
        );
    }

    #[test]
    fn long_arrays_return_to_the_same_count() {
        let array = |min, max| Array {
            first: Vec::new(),
            rest: Some(0),
            min,
            max,
        };
        let count = |array: &Array| (0..10).fold(0, |count, _| array.counted(count));
        assert_eq!(count(&array(0, u32::MAX)), 0);
        assert_eq!(count(&array(3, u32::MAX)), 3);
        assert_eq!(count(&array(3, 20)), 10);
    }
}
