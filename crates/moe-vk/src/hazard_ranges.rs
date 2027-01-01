//! The words of a buffer a dispatch reads and writes, for the kernels that share a buffer with
//! others and have no barrier between them.
//!
//! A write next to an earlier access of the same buffer is only wrong if the two meet. The check of
//! the recorded lists ([`crate::hazard`]) therefore needs the ranges. They follow from the push
//! constants and from the shape in the name of the kernel, as in its source; rows always count up
//! to the largest pass, except where a kernel of a longer list says its number of rows in a push
//! constant it does not read. A kernel that is not listed here has no ranges: the check then names
//! the pair instead of calling it harmless.

use crate::device::{BINDINGS, PC_WORDS};

/// Rows of the largest pass.
const ROWS: u64 = crate::trunk::MAX_STAGE as u64;

/// `rows` runs of `words` words, `step` apart, the first at `first`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// First word.
    pub first: u64,
    /// Words from one run to the next.
    pub step: u64,
    /// Number of runs.
    pub rows: u64,
    /// Words of a run.
    pub words: u64,
}

impl Span {
    fn new(first: u64, step: u64, words: u64) -> Span {
        Span {
            first,
            step,
            rows: ROWS,
            words,
        }
    }

    fn one(first: u64, words: u64) -> Span {
        Span {
            first,
            step: 0,
            rows: 1,
            words,
        }
    }

    /// A range in bytes, with every word it touches.
    pub fn bytes(lo: u64, hi: u64) -> Span {
        Span::one(lo / 4, hi.div_ceil(4) - lo / 4)
    }

    fn end(&self) -> u64 {
        self.first + (self.rows - 1) * self.step + self.words
    }

    /// Whether the two have a word in common.
    pub fn meets(&self, o: &Span) -> bool {
        if self.end() <= o.first || o.end() <= self.first {
            return false;
        }
        if self.words == 0 || o.words == 0 {
            return false;
        }
        (0..self.rows).any(|i| {
            let a = self.first + i * self.step;
            // The first run of the other one that ends behind the start of this run.
            let j = match (a + 1).saturating_sub(o.first + o.words) {
                0 => 0,
                _ if o.step == 0 => return false,
                behind => behind.div_ceil(o.step),
            };
            j < o.rows && o.first + j * o.step < a + self.words
        })
    }
}

/// What a dispatch reads and writes through one binding; `None` is the whole buffer.
#[derive(Debug, Clone, Default)]
pub struct Use {
    /// Read.
    pub read: Option<Vec<Span>>,
    /// Written.
    pub written: Option<Vec<Span>>,
}

/// The number behind `prefix` in a part of the name between slashes.
fn number(name: &str, prefix: &str) -> Option<u64> {
    name.split('/')
        .find_map(|p| p.strip_prefix(prefix).and_then(|n| n.parse().ok()))
}

/// The numbers of a shape such as `h24-k128-v64-j3`, one for each letter.
fn shape<const N: usize>(part: &str, letters: [&str; N]) -> Option<[u64; N]> {
    let mut out = [0; N];
    for (slot, l) in out.iter_mut().zip(letters) {
        *slot = part
            .split('-')
            .find_map(|p| p.strip_prefix(l).and_then(|n| n.parse().ok()))?;
    }
    Some(out)
}

/// Channels of the projections of a recurrent mixer and values of its state, per row.
fn gdp_words([heads, key, value, joint]: [u64; 4]) -> (u64, u64) {
    ((1 + joint) * heads * (key + value + 1), heads * value)
}

/// The ranges of every binding, or `None` for a kernel that is not listed.
pub fn of(name: &str, pc: &[u32; PC_WORDS]) -> Option<[Use; BINDINGS]> {
    let p = |i: usize| u64::from(pc[i]);
    let rows = |base: usize, step: usize, words: u64| vec![Span::new(p(base), p(step), words)];
    let mut out: [Use; BINDINGS] = Default::default();
    let mut set = |binding: usize, read: Vec<Span>, written: Vec<Span>| {
        out[binding] = Use {
            read: Some(read),
            written: Some(written),
        };
    };
    let parts: Vec<&str> = name.split('/').collect();
    let part = |i: usize| parts.get(i).copied().unwrap_or("");
    // The output rows of a product: a segment of the matrix begins at word 8.
    let out_rows = || vec![Span::new(p(6) + p(8), p(7), p(1))];
    match part(0) {
        "trunk-prod" => {
            set(2, rows(4, 5, number(name, "c")?), vec![]);
            let end = parts.iter().find(|e| {
                ["store", "act-", "conv-", "write-"]
                    .iter()
                    .any(|s| e.starts_with(s))
            })?;
            if let Some(w) = end.strip_prefix("write-") {
                let (w, add) = w.strip_prefix("add-").map_or((w, false), |w| (w, true));
                let [streams, d] = shape(w, ["s", "d"])?;
                let both: Vec<Span> = (0..streams)
                    .map(|s| Span::new(p(10) + p(8) + s * d, p(11), p(1)))
                    .collect();
                let (mut read, mut written) = (both.clone(), both);
                if add {
                    read.push(Span::new(p(12) + p(8), p(13), p(1)));
                }
                if w.ends_with("-upd") {
                    written.extend(out_rows());
                }
                set(3, read, written);
            } else {
                // The window of a convolution is in the state pool, binding 5: the whole buffer.
                set(3, vec![], out_rows());
            }
        }
        "dense" if !name.contains("/items") => {
            set(2, rows(4, 5, number(name, "c")?), vec![]);
            set(3, vec![], out_rows());
        }
        "attn-prep" | "attn-post" => {
            let l = crate::attn::AttnLayout::from_name(part(1))?;
            if part(0) == "attn-prep" {
                set(1, rows(1, 2, u64::from(l.shape.dim)), vec![]);
                set(2, vec![], vec![Span::one(0, l.query_words())]);
            } else {
                let [kv, idx, omega] = l.post_words();
                for (binding, (first, words)) in [(2, kv), (3, idx), (5, omega)] {
                    set(binding, vec![], vec![Span::one(first, words)]);
                }
            }
        }
        "variant5" if part(1) == "router" && name.contains("/rows-group") => {
            let [experts] = shape(part(2), ["e"])?;
            set(1, rows(1, 2, experts), vec![]);
        }
        "gdp-quad" => {
            let (channels, values) = gdp_words([24, 128, 64, 3]);
            set(3, rows(1, 2, channels), rows(6, 7, values));
        }
        "variant3" if part(1) == "gdp-state" => {
            let (channels, values) = gdp_words(shape(part(2), ["h", "k", "v", "j"])?);
            set(2, rows(1, 2, channels), vec![]);
            set(3, rows(1, 2, channels), rows(6, 7, values));
        }
        "variant3" if part(1) == "read" => {
            let [d, streams] = shape(part(2), ["d", "s"])?;
            set(3, rows(1, 2, streams * d), rows(3, 4, d));
        }
        "mix-wide" => {
            let latent = 768;
            let sums = Span::new(p(3), latent, latent);
            set(3, vec![], vec![sums, Span::new(p(4), p(5), latent)]);
        }
        "variant" if part(1) == "expert-mix-slices" => {
            let [latent] = shape(part(2), ["l"])?;
            set(3, vec![], vec![Span::new(p(3), latent, latent)]);
        }
        // One more run per row of the pass; the prompt path says how many rows it has in word 7.
        "expert-mix" => {
            let [latent] = shape(part(1), ["l"])?;
            let sums = Span {
                rows: p(7).max(ROWS),
                ..Span::new(p(3), latent, latent)
            };
            set(3, vec![], vec![sums]);
        }
        "expert-up" => {
            let [latent] = shape(part(1), ["l"])?;
            set(2, rows(4, 5, latent), vec![]);
        }
        "router" => {
            let [experts] = shape(part(1), ["e"])?;
            set(1, rows(1, 2, experts), vec![]);
        }
        // Word 8 has the number of patches, for this check only.
        "vision" if part(1).starts_with("product-") && pc[8] > 0 => {
            let [cols] = shape(part(1), ["c"])?;
            let patches = |first: u64, step: u64, words: u64| Span {
                rows: p(8),
                ..Span::new(first, step, words)
            };
            set(2, vec![patches(p(4), p(7), cols / 2)], vec![]);
            set(4, vec![], vec![patches(p(5), p(6), p(1))]);
        }
        "expert-pair" => set(2, rows(4, 5, 768), vec![]),
        "head-screen-confirm" => {
            let [vocab, cap] = shape(part(1), ["v", "c"])?;
            let stage = shape(part(1), ["r"])?[0];
            let results = stage * (vocab / 4096 * 8 + vocab / 64 + 4 + 2 * cap);
            let all = vec![Span::one(results, 8 * stage)];
            set(4, all.clone(), all);
        }
        // Counts, candidates, their logits and the results, which lie in this order.
        "head-screen-rank-place" => {
            let [vocab, cap, stage] = shape(part(1), ["v", "c", "r"])?;
            let counts = stage * (vocab / 4096 * 8 + vocab / 64 + 2);
            let results = counts + stage * (2 + 2 * cap);
            let end = results + 8 * stage;
            set(
                4,
                vec![Span::one(counts, end - counts)],
                vec![Span::one(results, 8 * stage)],
            );
        }
        // Rows of a page into the mirror; word 7 has their number, for this check only.
        load if load.starts_with("pf-attn-load-") && pc[7] > 0 => {
            let [key, value] = [
                part(1).split('-').nth(1).and_then(|h| h.split_once('x')),
                part(1).split('-').nth(2).and_then(|h| h.split_once('x')),
            ];
            let (kv, idx): (u64, u64) = (key?.1.parse().ok()?, value?.1.parse().ok()?);
            let (base, words) = if pc[2] == 0 { (0, idx) } else { (p(6), 2 * kv) };
            let to = Span::one(base + p(5) * words, p(7) * words);
            set(3, vec![], vec![to]);
        }
        // Records of a run, from words of a page or of the mirror to FP16 pairs.
        "pf16" if part(1) == "attn-pack-run" => {
            let words = number(name, "kv")?;
            let half = words / 2;
            set(3, vec![Span::one(p(6), p(7) * words)], vec![]);
            set(4, vec![], vec![Span::one(p(5) * half, p(7) * half)]);
        }
        _ => return None,
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_side_by_side_do_not_meet() {
        // Gate and latent input of one block: 512 and 768 of 1280 words.
        let (gate, down) = (Span::new(100, 1280, 512), Span::new(612, 1280, 768));
        assert!(!gate.meets(&down) && !down.meets(&gate));
        assert!(Span::new(100, 1280, 513).meets(&down));
        assert!(gate.meets(&Span::new(611, 1280, 768)));
        // The last row counts, and the word behind it does not.
        assert!(gate.meets(&Span::one(100 + 7 * 1280 + 511, 1)));
        assert!(!gate.meets(&Span::one(100 + 7 * 1280 + 512, 1)));
        assert_eq!(Span::bytes(197_120, 197_136), Span::one(49_280, 4));
    }

    #[test]
    fn meeting_is_having_a_word_in_common() {
        let mut spans = Vec::new();
        for first in [0, 3, 7, 12] {
            for (step, rows) in [(0, 1), (2, 3), (5, 2), (5, 4), (9, 3)] {
                for words in [0, 1, 4, 6] {
                    spans.push(Span {
                        first,
                        step,
                        rows,
                        words,
                    });
                }
            }
        }
        let all = |s: &Span| -> std::collections::BTreeSet<u64> {
            let s = *s;
            (0..s.rows)
                .flat_map(|i| (0..s.words).map(move |w| s.first + i * s.step + w))
                .collect()
        };
        for a in &spans {
            for b in &spans {
                assert_eq!(a.meets(b), !all(a).is_disjoint(&all(b)), "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn kernels_side_by_side_in_an_ordered_pass() {
        let mut pc = [0u32; PC_WORDS];
        for (i, w) in pc.iter_mut().enumerate() {
            *w = 1000 * i as u32;
        }
        let one = |name: &str, pc: &[u32; PC_WORDS], binding: usize| {
            of(name, pc).unwrap()[binding].clone()
        };
        let up = "expert-up/l768-h4096-k10/r1/ls64-gr64-st0-ah1/strict";
        let x = one(up, &pc, 2);
        assert_eq!(x.read, Some(vec![Span::new(4000, 5000, 768)]));
        assert_eq!(x.written, Some(vec![]));
        // Where its outputs lie is in the tables: the whole buffer.
        assert!(one(up, &pc, 3).written.is_none());
        let gate = one("router/e512-k10/ls64/z32", &pc, 1);
        assert_eq!(gate.read, Some(vec![Span::new(1000, 2000, 512)]));
        let mix = "expert-mix/l768-h4096-k10/ls64/strict";
        pc[7] = 0;
        let sums = one(mix, &pc, 3).written.unwrap();
        assert_eq!(sums, [Span::new(3000, 768, 768)]);
        // Word 7: the rows of a chunk of a prompt. The last one counts.
        pc[7] = 1024;
        let sums = one(mix, &pc, 3).written.unwrap()[0];
        assert!(sums.meets(&Span::one(3000 + 1024 * 768 - 1, 1)));
        assert!(!sums.meets(&Span::one(3000 + 1024 * 768, 1)));
        // Queries and keys of the image encoder: 2048 of 6144 words each, side by side.
        let product = "vision/product-c2048-w2048";
        (pc[1], pc[5], pc[6], pc[8]) = (2048, 0, 6144, 4096);
        let queries = one(product, &pc, 4).written.unwrap()[0];
        pc[5] = 2048;
        let keys = one(product, &pc, 4).written.unwrap()[0];
        assert!(!queries.meets(&keys) && !keys.meets(&queries));
        pc[5] = 2047;
        assert!(queries.meets(&one(product, &pc, 4).written.unwrap()[0]));
        assert!(queries.meets(&Span::one(4095 * 6144 + 2047, 1)));
        // Without the number of patches nothing is known.
        pc[8] = 0;
        assert!(of(product, &pc).is_none());
    }

    #[test]
    fn ranges_are_those_of_the_sources() {
        let mut pc = [0u32; PC_WORDS];
        for (i, w) in pc.iter_mut().enumerate() {
            *w = 1000 * i as u32;
        }
        let one = |name: &str, binding: usize| of(name, &pc).unwrap()[binding].clone();
        let end = "ls64-gr1-gw16-st0-ah1/strict";
        let u = one(&format!("trunk-prod/i5-e4m4/c3072/r8/{end}/store/tile"), 3);
        assert_eq!(u.read, Some(vec![]));
        assert_eq!(u.written, Some(vec![Span::new(14_000, 7000, 1000)]));
        let u = one(
            &format!("trunk-prod/i5-e4m4/c1536/r8/{end}/write-s3-d3072/x"),
            3,
        );
        let streams = [18_000, 21_072, 24_144].map(|a| Span::new(a, 11_000, 1000));
        assert_eq!(u.read, Some(streams.to_vec()));
        assert_eq!(u.written, u.read);
        let add = one(
            &format!("trunk-prod/i5-e4m4/c1536/r8/{end}/write-add-s3-d3072-upd"),
            3,
        );
        assert_eq!(add.read.unwrap()[3], Span::new(20_000, 13_000, 1000));
        assert_eq!(add.written.unwrap()[3], Span::new(14_000, 7000, 1000));
        let u = one("gdp-quad/r8/e3727c5ac", 3);
        assert_eq!(u.read, Some(vec![Span::new(1000, 2000, 18_528)]));
        assert_eq!(u.written, Some(vec![Span::new(6000, 7000, 1536)]));
        let same = one("variant3/gdp-state/h24-k128-v64-j3-e3727c5ac/r4/lds", 3);
        assert_eq!((same.read, same.written), (u.read, u.written));
        let shape = "d3072-a16x256-i4x128-k2048-e358637bd-p256x96/strict";
        let u = one(&format!("attn-prep/{shape}"), 2);
        assert_eq!(u.written, Some(vec![Span::one(0, 24_576)]));
        let u = one(&format!("attn-post/{shape}"), 5);
        assert_eq!(u.written, Some(vec![Span::one(49_216, 64)]));
        let u = one("head-screen-confirm/v262144-d3072-c4096-r1/strict", 4);
        assert_eq!(u.written, Some(vec![Span::one(12_804, 8)]));
        // The rank of a token needs the count a new list starts with zero.
        let place = one("head-screen-rank-place/v262144-d3072-c4096-r1/strict", 4);
        assert_eq!(place.written, u.written);
        let clear = Span::bytes(18_432, 18_432 + 16);
        assert!(place.read.unwrap()[0].meets(&clear));
        assert!(!u.read.unwrap()[0].meets(&clear));
        let run = "pf16/attn-pack-run/kv512";
        let page = one(run, 3);
        assert_eq!(page.read, Some(vec![Span::one(6000, 7000 * 512)]));
        assert_eq!(page.written, Some(vec![]));
        let packed = one(run, 4);
        assert_eq!(packed.read, Some(vec![]));
        assert_eq!(
            packed.written,
            Some(vec![Span::one(5000 * 256, 7000 * 256)])
        );
        // The buffers nothing is known of count as a whole; other kernels are not known at all.
        assert!(one("gdp-quad/r8/e3727c5ac", 1).written.is_none());
        assert!(of("attn-chunk/x", &pc).is_none());
        assert!(of("trunk-prod/i5-e4m4/c3072/r8/x/strict/other", &pc).is_none());
    }
}
