//! Reads output byte by byte against a [`Grammar`].
//!
//! Alternatives are followed side by side, each as a [`Thread`]. Every thread
//! that is kept can be completed, so output never gets stuck. All threads
//! have read the same bytes and therefore are inside the same number of
//! arrays and objects; what they have open is shared between them.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use crate::grammar::{Grammar, MAX_DEPTH, Node, NodeId, Object};
use crate::number::{Bounded, Free};
use crate::string::{self, Inside};
use crate::trie::NONE;

/// Most whitespace bytes in a row. Unlimited, a model could go on forever.
const MAX_SPACE: u8 = 64;
/// Most threads followed. Beyond, the later alternatives are dropped: less is
/// possible then, but nothing wrong.
const MAX_THREADS: usize = 128;
/// Most stacks remembered to recognize them again.
const MAX_STACKS: usize = 4096;

/// What a thread reads next. The `u8` is the whitespace still allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Place {
    /// The output is complete.
    End,
    Value(NodeId, u8),
    /// In a string with this many characters at least and at most to come;
    /// `u32::MAX` is no upper limit.
    String(Inside, u32, u32),
    /// In a node of the trie of [`Node::Literals`].
    Literal(NodeId, u32),
    FreeNumber(Free, bool),
    Number(NodeId, Bounded),
    /// After the opening bracket or brace.
    First(u8),
    /// After an item or member.
    After(u8),
    /// Before a member name.
    Name(u8),
    /// In a name of [`Object::names`].
    Declared(u32),
    /// In any other name. With declared names, the node in their trie as long
    /// as the name agrees with one of them, else [`NONE`].
    Other(Inside, u32),
    /// Before the colon of a member with this value.
    Colon(NodeId, u8),
}

/// The array or object a thread is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Container {
    Root,
    /// Items before the current one.
    Array(NodeId, u32),
    /// The first property that may still come.
    Object(NodeId, u32),
}

/// The containers around the innermost one, for each way to have got there.
#[derive(Clone, Debug)]
pub(crate) struct Stack(Arc<Level>);

#[derive(Debug)]
struct Level {
    /// Equal for equal stacks as long as the stack is remembered.
    id: u64,
    depth: u32,
    outer: Vec<(Container, Stack)>,
}

impl PartialEq for Stack {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}

impl Eq for Stack {}

impl Hash for Stack {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.id.hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Thread {
    pub place: Place,
    pub container: Container,
    pub stack: Stack,
}

/// Gives equal stacks the same id, so that states can be compared quickly.
#[derive(Debug, Default)]
struct Stacks {
    known: HashMap<Vec<(Container, u64)>, Stack>,
    next_id: u64,
}

#[derive(Debug)]
pub(crate) struct Machine {
    pub grammar: Arc<Grammar>,
    stacks: Mutex<Stacks>,
}

impl Machine {
    pub fn new(grammar: Arc<Grammar>) -> Self {
        Self {
            grammar,
            stacks: Mutex::default(),
        }
    }

    pub fn start(&self) -> Vec<Thread> {
        vec![Thread {
            place: Place::Value(self.grammar.root, 0),
            container: Container::Root,
            stack: self.stack(Vec::new()),
        }]
    }

    fn stack(&self, outer: Vec<(Container, Stack)>) -> Stack {
        let key: Vec<(Container, u64)> = outer.iter().map(|(c, s)| (*c, s.0.id)).collect();
        // The table is consistent after every single operation.
        let mut stacks = self.stacks.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(stack) = stacks.known.get(&key) {
            return stack.clone();
        }
        if stacks.known.len() >= MAX_STACKS {
            // Stacks in use live on; at worst equal ones are not recognized.
            stacks.known.clear();
        }
        let stack = Stack(Arc::new(Level {
            id: stacks.next_id,
            depth: outer.first().map_or(0, |(_, stack)| stack.0.depth + 1),
            outer,
        }));
        stacks.next_id += 1;
        stacks.known.insert(key, stack.clone());
        stack
    }

    /// Adds a thread, or joins it with one that differs only in its stack.
    fn push(&self, threads: &mut Vec<Thread>, place: Place, container: Container, stack: &Stack) {
        let same = threads
            .iter_mut()
            .find(|thread| thread.place == place && thread.container == container);
        if let Some(thread) = same {
            if thread.stack != *stack {
                let mut outer = thread.stack.0.outer.clone();
                for entry in &stack.0.outer {
                    if outer.len() < MAX_THREADS && !outer.contains(entry) {
                        outer.push(entry.clone());
                    }
                }
                thread.stack = self.stack(outer);
            }
        } else if threads.len() < MAX_THREADS {
            threads.push(Thread {
                place,
                container,
                stack: stack.clone(),
            });
        }
    }

    /// Reads one byte; `next` receives the threads that go on.
    pub fn step(&self, threads: &[Thread], byte: u8, next: &mut Vec<Thread>) {
        next.clear();
        for thread in threads {
            self.step_thread(thread, byte, next);
        }
    }

    fn step_thread(&self, thread: &Thread, byte: u8, next: &mut Vec<Thread>) {
        let Thread {
            place,
            container,
            ref stack,
        } = *thread;
        let grammar = &*self.grammar;
        let space = matches!(byte, b' ' | b'\t' | b'\n' | b'\r');
        match place {
            Place::End => {}
            Place::Value(node, left) => {
                if !space {
                    self.value(node, container, stack, byte, next);
                } else if left > 0 {
                    self.push(next, Place::Value(node, left - 1), container, stack);
                }
            }
            Place::String(inside, min, max) => match string::step(inside, byte, true) {
                string::Step::No => {}
                string::Step::Close => {
                    if min == 0 {
                        self.done(container, stack, next);
                    }
                }
                string::Step::Stay(inside, false) => {
                    self.push(next, Place::String(inside, min, max), container, stack);
                }
                string::Step::Stay(inside, true) => {
                    if max > 0 {
                        let max = if max == u32::MAX { max } else { max - 1 };
                        let place = Place::String(inside, min.saturating_sub(1), max);
                        self.push(next, place, container, stack);
                    }
                }
            },
            Place::Literal(node, at) => self.literal(node, at, container, stack, byte, next),
            Place::FreeNumber(number, integer) => {
                if let Some(number) = number.step(byte, integer) {
                    self.free_number(number, integer, container, stack, next);
                }
            }
            Place::Number(node, number) => {
                if let Node::Number(bounds) = &grammar.nodes[node as usize]
                    && let Some(number) = bounds.step(number, byte)
                {
                    self.push(next, Place::Number(node, number), container, stack);
                    if bounds.complete(number) {
                        self.done(container, stack, next);
                    }
                }
            }
            Place::First(left) => match container {
                Container::Root => {}
                _ if space => {
                    if left > 0 {
                        self.push(next, Place::First(left - 1), container, stack);
                    }
                }
                Container::Array(node, _) => {
                    let array = grammar.array(node);
                    if byte != b']' {
                        if let Some(item) = array.item(0).filter(|_| array.max > 0) {
                            self.value(item, container, stack, byte, next);
                        }
                    } else if array.min == 0 {
                        self.close(stack, next);
                    }
                }
                Container::Object(node, _) => match byte {
                    b'"' => self.name(container, stack, next),
                    b'}' if grammar.object(node).complete(0) => self.close(stack, next),
                    _ => {}
                },
            },
            Place::After(left) => match container {
                Container::Root => {}
                _ if space => {
                    if left > 0 {
                        self.push(next, Place::After(left - 1), container, stack);
                    }
                }
                Container::Array(node, count) => {
                    let array = grammar.array(node);
                    match byte {
                        b',' if count < array.max => {
                            let room = MAX_DEPTH - stack.0.depth;
                            let item = array.item(count);
                            if let Some(item) = item.filter(|&item| grammar.fits(item, room)) {
                                self.push(next, Place::Value(item, MAX_SPACE), container, stack);
                            }
                        }
                        b']' if count >= array.min => self.close(stack, next),
                        _ => {}
                    }
                }
                Container::Object(node, member) => {
                    let object = grammar.object(node);
                    match byte {
                        b',' if self.more(object, member, stack) => {
                            self.push(next, Place::Name(MAX_SPACE), container, stack);
                        }
                        b'}' if object.complete(member) => self.close(stack, next),
                        _ => {}
                    }
                }
            },
            Place::Name(left) => {
                if byte == b'"' {
                    self.name(container, stack, next);
                } else if space && left > 0 {
                    self.push(next, Place::Name(left - 1), container, stack);
                }
            }
            Place::Declared(at) => {
                let Container::Object(node, member) = container else {
                    return;
                };
                let object = grammar.object(node);
                let Some(at) = object.names.child(at, byte) else {
                    return;
                };
                if !self.any_open(object, at, member, stack) {
                    return;
                }
                let index = object.names.value(at);
                if index == NONE {
                    self.push(next, Place::Declared(at), container, stack);
                } else {
                    let value = object.properties[index as usize].node;
                    let container = Container::Object(node, index + 1);
                    self.push(next, Place::Colon(value, MAX_SPACE), container, stack);
                }
            }
            Place::Other(inside, at) => {
                let Container::Object(node, _) = container else {
                    return;
                };
                let object = grammar.object(node);
                match string::step(inside, byte, object.properties.is_empty()) {
                    string::Step::No => {}
                    string::Step::Close => {
                        if let Some(place) = self.after_other(object, at) {
                            let last = object.properties.len() as u32;
                            self.push(next, place, Container::Object(node, last), stack);
                        }
                    }
                    string::Step::Stay(inside, _) => {
                        let at = follow(object, at, byte);
                        self.push(next, Place::Other(inside, at), container, stack);
                    }
                }
            }
            Place::Colon(value, left) => {
                if byte == b':' {
                    self.push(next, Place::Value(value, MAX_SPACE), container, stack);
                } else if space && left > 0 {
                    self.push(next, Place::Colon(value, left - 1), container, stack);
                }
            }
        }
    }

    /// The first byte of a value.
    fn value(
        &self,
        node: NodeId,
        container: Container,
        stack: &Stack,
        byte: u8,
        next: &mut Vec<Thread>,
    ) {
        let grammar = &*self.grammar;
        let room = MAX_DEPTH - stack.0.depth;
        for &node in grammar.alternatives(node) {
            if !grammar.fits(node, room) {
                continue;
            }
            match &grammar.nodes[node as usize] {
                Node::Union(_) => {}
                Node::Object(_) if byte == b'{' => {
                    let stack = self.stack(vec![(container, stack.clone())]);
                    let container = Container::Object(node, 0);
                    self.push(next, Place::First(MAX_SPACE), container, &stack);
                }
                Node::Array(_) if byte == b'[' => {
                    let stack = self.stack(vec![(container, stack.clone())]);
                    let container = Container::Array(node, 0);
                    self.push(next, Place::First(MAX_SPACE), container, &stack);
                }
                &Node::String { min, max } if byte == b'"' => {
                    let place = Place::String(Inside::Plain, min, max);
                    self.push(next, place, container, stack);
                }
                Node::Object(_) | Node::Array(_) | Node::String { .. } => {}
                Node::Literals(_) => self.literal(node, 0, container, stack, byte, next),
                &Node::FreeNumber { integer } => {
                    if let Some(number) = Free::start(byte) {
                        self.free_number(number, integer, container, stack, next);
                    }
                }
                Node::Number(bounds) => {
                    if let Some(number) = bounds.start(byte) {
                        self.push(next, Place::Number(node, number), container, stack);
                        if bounds.complete(number) {
                            self.done(container, stack, next);
                        }
                    }
                }
            }
        }
    }

    fn literal(
        &self,
        node: NodeId,
        at: u32,
        container: Container,
        stack: &Stack,
        byte: u8,
        next: &mut Vec<Thread>,
    ) {
        let Node::Literals(trie) = &self.grammar.nodes[node as usize] else {
            return;
        };
        if let Some(at) = trie.child(at, byte) {
            if !trie.is_leaf(at) {
                self.push(next, Place::Literal(node, at), container, stack);
            }
            if trie.value(at) != NONE {
                self.done(container, stack, next);
            }
        }
    }

    fn free_number(
        &self,
        number: Free,
        integer: bool,
        container: Container,
        stack: &Stack,
        next: &mut Vec<Thread>,
    ) {
        self.push(next, Place::FreeNumber(number, integer), container, stack);
        if number.complete() {
            self.done(container, stack, next);
        }
    }

    /// A value in `container` is complete.
    fn done(&self, container: Container, stack: &Stack, next: &mut Vec<Thread>) {
        match container {
            Container::Root => self.push(next, Place::End, container, stack),
            Container::Array(node, count) => {
                let count = self.grammar.array(node).counted(count);
                let container = Container::Array(node, count);
                self.push(next, Place::After(MAX_SPACE), container, stack);
            }
            Container::Object(..) => {
                self.push(next, Place::After(MAX_SPACE), container, stack);
            }
        }
    }

    /// The innermost container is complete.
    fn close(&self, stack: &Stack, next: &mut Vec<Thread>) {
        for (container, stack) in &stack.0.outer {
            self.done(*container, stack, next);
        }
    }

    /// The opening quote of a member name was read.
    fn name(&self, container: Container, stack: &Stack, next: &mut Vec<Thread>) {
        let Container::Object(node, member) = container else {
            return;
        };
        let object = self.grammar.object(node);
        if self.any_open(object, 0, member, stack) {
            self.push(next, Place::Declared(0), container, stack);
        }
        if self.other_open(object, member, stack) {
            let at = if object.properties.is_empty() {
                NONE
            } else {
                0
            };
            self.push(next, Place::Other(Inside::Plain, at), container, stack);
        }
    }

    /// Whether another member may follow.
    fn more(&self, object: &Object, member: u32, stack: &Stack) -> bool {
        self.any_open(object, 0, member, stack) || self.other_open(object, member, stack)
    }

    /// Whether a declared member may follow whose name begins as `at` says.
    fn any_open(&self, object: &Object, at: u32, member: u32, stack: &Stack) -> bool {
        let room = MAX_DEPTH - stack.0.depth;
        object
            .open(at, member)
            .any(|property| self.grammar.fits(property.node, room))
    }

    fn other_open(&self, object: &Object, member: u32, stack: &Stack) -> bool {
        let room = MAX_DEPTH - stack.0.depth;
        object.complete(member)
            && object
                .extra
                .is_some_and(|node| self.grammar.fits(node, room))
    }

    /// What follows the closing quote of another name; `None` if the name is
    /// a declared one.
    fn after_other(&self, object: &Object, at: u32) -> Option<Place> {
        if at != NONE && object.names.child(at, b'"').is_some() {
            return None;
        }
        Some(Place::Colon(object.extra?, MAX_SPACE))
    }

    /// The threads after the closing quote of the string or name `thread` is
    /// in, whatever its length and text.
    pub fn after_quote(&self, thread: &Thread) -> Vec<Thread> {
        let mut next = Vec::new();
        match (thread.place, thread.container) {
            (Place::String(..), container) => self.done(container, &thread.stack, &mut next),
            (Place::Other(..), Container::Object(node, _)) => {
                let object = self.grammar.object(node);
                if let Some(place) = self.after_other(object, NONE) {
                    let container = Container::Object(node, object.properties.len() as u32);
                    self.push(&mut next, place, container, &thread.stack);
                }
            }
            _ => {}
        }
        next
    }

    /// Whether `text`, read inside another name, completes a declared one.
    pub fn is_declared(&self, thread: &Thread, text: &[u8]) -> bool {
        let (Place::Other(_, at), Container::Object(node, _)) = (thread.place, thread.container)
        else {
            return false;
        };
        let object = self.grammar.object(node);
        let at = text.iter().fold(at, |at, &byte| follow(object, at, byte));
        self.after_other(object, at).is_none()
    }

    /// Whether member names in the object of `thread` may contain escapes.
    /// With declared names they may not: these could be spelled that way.
    pub fn names_escape(&self, thread: &Thread) -> bool {
        match thread.container {
            Container::Object(node, _) => self.grammar.object(node).properties.is_empty(),
            _ => true,
        }
    }
}

/// One byte of another name in the trie of the declared ones.
fn follow(object: &Object, at: u32, byte: u8) -> u32 {
    if at == NONE {
        return NONE;
    }
    object.names.child(at, byte).unwrap_or(NONE)
}
