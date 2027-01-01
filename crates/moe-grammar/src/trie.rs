//! Byte tries stored in depth-first order.

/// No value, no node.
pub(crate) const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    /// Index just past the last descendant.
    pub end: u32,
    /// Value of the entry that ends here, or [`NONE`].
    pub value: u32,
    pub byte: u8,
}

/// A trie whose children follow their parent directly; the next sibling of a
/// node is at its `end`. Node 0 is the root.
#[derive(Debug)]
pub(crate) struct ByteTrie {
    pub nodes: Vec<Node>,
}

impl ByteTrie {
    /// Builds a trie from entries sorted by bytes. Of equal entries the first
    /// one counts.
    pub fn from_sorted<'a>(entries: impl IntoIterator<Item = (&'a [u8], u32)>) -> Self {
        let mut nodes = vec![Node {
            end: 1,
            value: NONE,
            byte: 0,
        }];
        // Nodes on the path to the previous entry, without the root.
        let mut path: Vec<usize> = Vec::new();
        for (bytes, value) in entries {
            let shared = path
                .iter()
                .zip(bytes)
                .take_while(|&(&node, &byte)| nodes[node].byte == byte)
                .count();
            let end = nodes.len() as u32;
            for node in path.drain(shared..) {
                nodes[node].end = end;
            }
            for &byte in &bytes[shared..] {
                path.push(nodes.len());
                nodes.push(Node {
                    end: 0,
                    value: NONE,
                    byte,
                });
            }
            let last = path.last().copied().unwrap_or(0);
            if nodes[last].value == NONE {
                nodes[last].value = value;
            }
        }
        let end = nodes.len() as u32;
        for node in path {
            nodes[node].end = end;
        }
        nodes[0].end = end;
        Self { nodes }
    }

    pub fn value(&self, node: u32) -> u32 {
        self.nodes[node as usize].value
    }

    pub fn is_leaf(&self, node: u32) -> bool {
        self.nodes[node as usize].end == node + 1
    }

    pub fn child(&self, node: u32, byte: u8) -> Option<u32> {
        let end = self.nodes[node as usize].end;
        let mut child = node + 1;
        while child < end {
            let entry = &self.nodes[child as usize];
            if entry.byte >= byte {
                return (entry.byte == byte).then_some(child);
            }
            child = entry.end;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_exactly_the_entries() {
        let entries: [&[u8]; 6] = [b"", b"a", b"ab", b"abc", b"b", b"bcd"];
        let trie = ByteTrie::from_sorted(entries.iter().zip(0..).map(|(e, i)| (*e, i)));
        let find = |bytes: &[u8]| {
            bytes
                .iter()
                .try_fold(0, |node, &byte| trie.child(node, byte))
                .map(|node| trie.value(node))
        };
        for (entry, i) in entries.iter().zip(0..) {
            assert_eq!(find(entry), Some(i));
        }
        assert_eq!(find(b"bc"), Some(NONE));
        assert_eq!(find(b"ac"), None);
        assert_eq!(find(b"abcd"), None);
    }

    #[test]
    fn first_of_equal_entries_counts() {
        let trie = ByteTrie::from_sorted([(&b"x"[..], 7), (&b"x"[..], 8)]);
        assert_eq!(trie.value(1), 7);
        assert_eq!(trie.nodes.len(), 2);
    }
}
