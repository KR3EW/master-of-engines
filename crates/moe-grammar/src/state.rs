//! The [`TokenMask`] of a [`Grammar`].

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use crate::grammar::Grammar;
use crate::machine::{Machine, Place, Thread};
use crate::mask::{MaskError, TokenMask};
use crate::trie::{ByteTrie, NONE};
use crate::vocabulary::{Vocabulary, set};

/// Number of tokens [`TokenMask::rollback`] can take back at least, if that
/// many were accepted.
pub const ROLLBACK_TOKENS: usize = 1024;

/// Memory for remembered masks, per grammar and vocabulary.
const CACHE_BYTES: usize = 4 << 20;
/// Most remembered masks.
const CACHE_ENTRIES: usize = 1024;

/// Follows one generation through a [`Grammar`].
///
/// Clones start with the same state and share remembered masks, also across
/// threads. For several generations with the same schema, keep one unused
/// mask and clone it.
#[derive(Clone, Debug)]
pub struct GrammarMask {
    shared: Arc<Shared>,
    threads: Arc<Vec<Thread>>,
    /// The states before the last tokens, the latest at the back.
    history: VecDeque<Arc<Vec<Thread>>>,
}

#[derive(Debug)]
struct Shared {
    machine: Machine,
    vocabulary: Arc<Vocabulary>,
    cache: Mutex<Cache>,
}

/// Masks of states, without the tokens that stay inside a string.
#[derive(Debug, Default)]
struct Cache {
    masks: HashMap<Arc<Vec<Thread>>, Entry>,
    bytes: usize,
    clock: u64,
}

#[derive(Debug)]
struct Entry {
    tokens: Arc<Tokens>,
    bytes: usize,
    used: u64,
}

#[derive(Debug)]
enum Tokens {
    List(Vec<u32>),
    Mask(Vec<u64>),
}

impl Cache {
    fn get(&mut self, threads: &Arc<Vec<Thread>>) -> Option<Arc<Tokens>> {
        self.clock += 1;
        let entry = self.masks.get_mut(threads)?;
        entry.used = self.clock;
        Some(entry.tokens.clone())
    }

    fn insert(&mut self, threads: Arc<Vec<Thread>>, tokens: Tokens) {
        let tokens_bytes = match &tokens {
            Tokens::List(tokens) => tokens.len() * 4,
            Tokens::Mask(words) => words.len() * 8,
        };
        let bytes = 256 + threads.len() * size_of::<Thread>() + tokens_bytes;
        if bytes > CACHE_BYTES {
            return;
        }
        while self.bytes + bytes > CACHE_BYTES || self.masks.len() >= CACHE_ENTRIES {
            let oldest = self.masks.iter().min_by_key(|(_, entry)| entry.used);
            let Some(oldest) = oldest.map(|(threads, _)| threads.clone()) else {
                break;
            };
            if let Some(entry) = self.masks.remove(&oldest) {
                self.bytes -= entry.bytes;
            }
        }
        let entry = Entry {
            tokens: Arc::new(tokens),
            bytes,
            used: self.clock,
        };
        self.bytes += bytes;
        if let Some(old) = self.masks.insert(threads, entry) {
            self.bytes -= old.bytes;
        }
    }
}

impl GrammarMask {
    /// The state before the first token.
    pub fn new(grammar: Arc<Grammar>, vocabulary: Arc<Vocabulary>) -> Self {
        let machine = Machine::new(grammar);
        Self {
            threads: Arc::new(machine.start()),
            shared: Arc::new(Shared {
                machine,
                vocabulary,
                cache: Mutex::default(),
            }),
            history: VecDeque::new(),
        }
    }

    /// Writes the mask into exactly as many words as it has.
    fn write(&self, allowed: &mut [u64]) {
        let Shared {
            machine,
            vocabulary,
            cache,
        } = &*self.shared;
        allowed.fill(0);

        // Counters make states that hardly ever return.
        let returns = self.threads.iter().all(|thread| match thread.place {
            Place::String(_, min, max) => min == 0 && max == u32::MAX,
            Place::Number(..) => false,
            _ => true,
        });
        let known = returns.then(|| lock(cache).get(&self.threads)).flatten();
        match known.as_deref() {
            Some(Tokens::List(tokens)) => tokens.iter().for_each(|&token| set(allowed, token)),
            Some(Tokens::Mask(words)) => allowed.copy_from_slice(words),
            None => {
                let mut tokens = Vec::new();
                self.search(&mut tokens);
                for &token in &tokens {
                    set(allowed, token);
                }
                if returns {
                    let tokens = if tokens.len() > allowed.len() * 2 {
                        Tokens::Mask(allowed.to_vec())
                    } else {
                        tokens.shrink_to_fit();
                        Tokens::List(tokens)
                    };
                    lock(cache).insert(self.threads.clone(), tokens);
                }
            }
        }

        for thread in self.threads.iter() {
            match thread.place {
                Place::String(inside, _, max) => {
                    vocabulary.inside(inside, true).add_staying(max, allowed);
                }
                Place::Other(inside, _) => vocabulary
                    .inside(inside, machine.names_escape(thread))
                    .add_staying(u32::MAX, allowed),
                _ => {}
            }
        }
        vocabulary.set_copies(allowed);
    }

    /// Finds the allowed tokens, except those that stay inside a string.
    fn search(&self, tokens: &mut Vec<u32>) {
        let Shared {
            machine,
            vocabulary,
            ..
        } = &*self.shared;
        let mut others = Vec::new();
        for thread in self.threads.iter() {
            let (strings, min, max) = match thread.place {
                Place::String(inside, min, max) => (vocabulary.inside(inside, true), min, max),
                Place::Other(inside, _) => {
                    let escapes = machine.names_escape(thread);
                    (vocabulary.inside(inside, escapes), 0, u32::MAX)
                }
                _ => {
                    others.push(thread.clone());
                    continue;
                }
            };
            walk(
                machine,
                &strings.tails,
                machine.after_quote(thread),
                |tail| {
                    for closing in strings.closing(tail) {
                        if (min..=max).contains(&closing.chars) {
                            let text = vocabulary.text(closing.token).unwrap_or_default();
                            if !machine.is_declared(thread, &text[..closing.before as usize]) {
                                tokens.push(closing.token);
                            }
                        }
                    }
                },
            );
        }
        walk(machine, &vocabulary.trie, others, |token| {
            tokens.push(token)
        });
    }
}

/// Calls `found` with the value of every entry of `trie` that `start` accepts.
fn walk(machine: &Machine, trie: &ByteTrie, start: Vec<Thread>, mut found: impl FnMut(u32)) {
    if start.is_empty() {
        return;
    }
    if trie.value(0) != NONE {
        found(trie.value(0));
    }
    // The state and the end of each node on the path; states above `depth`
    // are kept for their memory.
    let mut path = vec![(start, trie.nodes[0].end)];
    let mut depth = 0;
    let mut at = 1;
    while at < trie.nodes[0].end {
        while path[depth].1 <= at {
            depth -= 1;
        }
        if path.len() == depth + 1 {
            path.push((Vec::new(), 0));
        }
        let node = trie.nodes[at as usize];
        let (above, below) = path.split_at_mut(depth + 1);
        let (next, end) = &mut below[0];
        machine.step(&above[depth].0, node.byte, next);
        if next.is_empty() {
            at = node.end;
            continue;
        }
        *end = node.end;
        depth += 1;
        at += 1;
        if node.value != NONE {
            found(node.value);
        }
    }
}

fn lock(cache: &Mutex<Cache>) -> std::sync::MutexGuard<'_, Cache> {
    // At worst a mask is missing after a panic elsewhere.
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

impl TokenMask for GrammarMask {
    fn fill(&mut self, allowed: &mut [u64]) {
        let words = self.shared.vocabulary.words();
        if allowed.len() >= words {
            let (mask, rest) = allowed.split_at_mut(words);
            self.write(mask);
            rest.fill(0);
        } else {
            let mut mask = vec![0; words];
            self.write(&mut mask);
            allowed.copy_from_slice(&mask[..allowed.len()]);
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        let Shared {
            machine,
            vocabulary,
            ..
        } = &*self.shared;
        let text = vocabulary.text(token).ok_or(MaskError::NoText { token })?;
        let mut threads = Vec::new();
        let mut next = Vec::new();
        machine.step(&self.threads, text[0], &mut threads);
        for &byte in &text[1..] {
            machine.step(&threads, byte, &mut next);
            std::mem::swap(&mut threads, &mut next);
        }
        if threads.is_empty() {
            return Err(MaskError::Rejected { token });
        }
        if self.history.len() == ROLLBACK_TOKENS {
            self.history.pop_front();
        }
        let threads = if threads == *self.threads {
            self.threads.clone()
        } else {
            Arc::new(threads)
        };
        self.history
            .push_back(std::mem::replace(&mut self.threads, threads));
        Ok(())
    }

    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        let available = self.history.len();
        let Some(keep) = available.checked_sub(tokens) else {
            return Err(MaskError::Rollback {
                asked: tokens,
                available,
            });
        };
        if let Some(threads) = self.history.drain(keep..).next() {
            self.threads = threads;
        }
        Ok(())
    }

    fn may_end(&self) -> bool {
        self.threads.iter().any(|thread| thread.place == Place::End)
    }

    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}
