//! Measures the lookup index: build time for one million tokens and time
//! per query, against a suffix automaton as the alternative design.
//!
//! Run with `cargo run --release -p moe-draft --example lookup_bench`.

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use moe_draft::toy::TestRng;
use moe_draft::{DraftSource, LookupConfig, LookupIndex, LookupSource, Proposal};

const NONE: u32 = u32::MAX;

/// Transitions of one automaton state: a short list, or a map once the
/// state has many (the root has one per distinct token).
#[derive(Clone)]
enum Trans {
    Small(Vec<(u32, u32)>),
    Big(HashMap<u32, u32>),
}

impl Trans {
    fn get(&self, t: u32) -> Option<u32> {
        match self {
            Self::Small(v) => v.iter().find(|e| e.0 == t).map(|e| e.1),
            Self::Big(m) => m.get(&t).copied(),
        }
    }

    fn set(&mut self, t: u32, to: u32) {
        match self {
            Self::Small(v) => {
                if let Some(e) = v.iter_mut().find(|e| e.0 == t) {
                    e.1 = to;
                } else if v.len() < 16 {
                    v.push((t, to));
                } else {
                    let mut m: HashMap<u32, u32> = v.iter().copied().collect();
                    m.insert(t, to);
                    *self = Self::Big(m);
                }
            }
            Self::Big(m) => {
                m.insert(t, to);
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Small(v) => 32 + 8 * v.capacity(),
            Self::Big(m) => 32 + 48 + 9 * m.capacity(),
        }
    }
}

/// Textbook suffix automaton over token ids, for comparison only.
struct SuffixAutomaton {
    len: Vec<u32>,
    link: Vec<u32>,
    first_end: Vec<u32>,
    next: Vec<Trans>,
    last: u32,
}

impl SuffixAutomaton {
    fn new() -> Self {
        Self {
            len: vec![0],
            link: vec![NONE],
            first_end: vec![0],
            next: vec![Trans::Small(Vec::new())],
            last: 0,
        }
    }

    fn state(&mut self, len: u32, link: u32, first_end: u32, next: Trans) -> u32 {
        self.len.push(len);
        self.link.push(link);
        self.first_end.push(first_end);
        self.next.push(next);
        (self.len.len() - 1) as u32
    }

    fn push(&mut self, t: u32, position: u32) {
        let cur = self.state(
            self.len[self.last as usize] + 1,
            0,
            position,
            Trans::Small(Vec::new()),
        );
        let mut p = self.last;
        while p != NONE && self.next[p as usize].get(t).is_none() {
            self.next[p as usize].set(t, cur);
            p = self.link[p as usize];
        }
        if p != NONE {
            let q = self.next[p as usize].get(t).unwrap_or(0);
            if self.len[p as usize] + 1 == self.len[q as usize] {
                self.link[cur as usize] = q;
            } else {
                let next = self.next[q as usize].clone();
                let clone = self.state(
                    self.len[p as usize] + 1,
                    self.link[q as usize],
                    self.first_end[q as usize],
                    next,
                );
                while p != NONE && self.next[p as usize].get(t) == Some(q) {
                    self.next[p as usize].set(t, clone);
                    p = self.link[p as usize];
                }
                self.link[q as usize] = clone;
                self.link[cur as usize] = clone;
            }
        }
        self.last = cur;
    }

    /// Longest suffix of the text that occurred before: (end, length).
    fn longest_match(&self) -> Option<(u32, u32)> {
        let l = self.link[self.last as usize];
        (l != 0 && l != NONE).then(|| (self.first_end[l as usize], self.len[l as usize]))
    }

    fn bytes(&self) -> usize {
        12 * self.len.capacity() + self.next.iter().map(Trans::bytes).sum::<usize>()
    }
}

/// Text-like tokens: log-uniform ids over the vocabulary, and every now and
/// then a copy of an earlier span (quotes, code, tool output).
fn text_like(n: usize, vocab: u32, copy_rate: f64, seed: u64) -> Vec<u32> {
    let mut rng = TestRng(seed);
    let mut out: Vec<u32> = Vec::with_capacity(n);
    while out.len() < n {
        if out.len() > 500 && rng.unit() < copy_rate {
            let len = 20 + rng.below(180) as usize;
            let from = rng.below((out.len() - len) as u64) as usize;
            for i in 0..len {
                out.push(out[from + i]);
            }
        } else {
            out.push(((rng.unit() * f64::from(vocab).ln()).exp() as u32).min(vocab - 1));
        }
    }
    out.truncate(n);
    out
}

fn bench(name: &str, tokens: &[u32], min_match: usize) {
    let n = tokens.len();
    let warm = n - n / 5;
    println!("## {name}: {n} tokens, min_match {min_match}");

    let t = Instant::now();
    let mut index = LookupIndex::new(min_match);
    index.extend(tokens);
    let build = t.elapsed();
    println!(
        "hash index:        build {:7.1} ms ({:5.1} ns/token), {:5.1} MB",
        build.as_secs_f64() * 1e3,
        build.as_nanos() as f64 / n as f64,
        index.memory_bytes() as f64 / 1e6
    );

    // Query after every appended token over the last fifth; the appends
    // alone are timed separately and subtracted.
    let mut base = LookupIndex::new(min_match);
    base.extend(&tokens[..warm]);
    let mut only_push = base.clone();
    let t = Instant::now();
    for &tok in &tokens[warm..] {
        only_push.push(tok);
    }
    let push = t.elapsed();
    let mut hits = 0usize;
    let mut total_len = 0usize;
    let mut worst = 0u128;
    let mut buffer = Vec::new();
    let t = Instant::now();
    for (i, &tok) in tokens[warm..].iter().enumerate() {
        base.push(tok);
        let q = (i % 64 == 0).then(Instant::now);
        if let Some(m) = base.longest_match(32, 8) {
            hits += 1;
            total_len += m.len;
            buffer.clear();
            base.continuation(m, 16, &mut buffer);
            black_box(&buffer);
        }
        if let Some(q) = q {
            worst = worst.max(q.elapsed().as_nanos());
        }
    }
    let both = t.elapsed();
    let queries = n - warm;
    println!(
        "hash index:        query {:6.1} ns mean, {} ns worst sampled; append {:5.1} ns; {} of {} queries hit, mean match {:.1}",
        (both.as_nanos() as f64 - push.as_nanos() as f64) / queries as f64,
        worst,
        push.as_nanos() as f64 / queries as f64,
        hits,
        queries,
        total_len as f64 / hits.max(1) as f64
    );

    let mut source = LookupSource::new(LookupConfig {
        min_match,
        ..LookupConfig::default()
    });
    source.observe(1, &tokens[..warm]);
    let mut proposal = Proposal::default();
    let t = Instant::now();
    for tok in &tokens[warm..] {
        source.observe(1, std::slice::from_ref(tok));
        proposal.clear();
        source.propose(1, &[], 16, &mut proposal);
        black_box(&proposal);
    }
    println!(
        "lookup source:     observe + propose {:6.1} ns per step",
        t.elapsed().as_nanos() as f64 / queries as f64
    );

    let t = Instant::now();
    let mut sam = SuffixAutomaton::new();
    let mut agree = 0usize;
    let mut sam_hits = 0usize;
    let mut check = LookupIndex::new(min_match);
    for (i, &tok) in tokens.iter().enumerate() {
        sam.push(tok, i as u32);
        black_box(sam.longest_match());
    }
    let sam_build = t.elapsed();
    println!(
        "suffix automaton:  build {:7.1} ms ({:5.1} ns/token incl. query), {:5.1} MB, {} states",
        sam_build.as_secs_f64() * 1e3,
        sam_build.as_nanos() as f64 / n as f64,
        sam.bytes() as f64 / 1e6,
        sam.len.len()
    );
    // Cross-check on a prefix: both must report the same match length.
    let mut sam = SuffixAutomaton::new();
    for (i, &tok) in tokens.iter().take(100_000).enumerate() {
        sam.push(tok, i as u32);
        check.push(tok);
        let a = sam
            .longest_match()
            .map(|m| m.1 as usize)
            .filter(|&l| l >= min_match);
        let b = check
            .longest_match(usize::MAX, usize::MAX / 8)
            .map(|m| m.len);
        sam_hits += usize::from(a.is_some());
        agree += usize::from(a == b);
    }
    println!("cross-check:       same match length in {agree} of 100000 steps ({sam_hits} hits)\n");
}

fn main() {
    let n = 1_000_000;
    bench(
        "text-like, 2 % copies",
        &text_like(n, 262_144, 0.0002, 1),
        3,
    );
    bench(
        "text-like, 2 % copies, min_match 8",
        &text_like(n, 262_144, 0.0002, 1),
        8,
    );
    bench(
        "copy-heavy (agent context)",
        &text_like(n, 262_144, 0.004, 2),
        3,
    );
    let mut rng = TestRng(3);
    let tiny: Vec<u32> = (0..n).map(|_| rng.below(4) as u32).collect();
    bench("worst case for hash chains: 4 distinct tokens", &tiny, 3);
}
