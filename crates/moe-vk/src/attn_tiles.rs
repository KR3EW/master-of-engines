//! The page tables of a pass: which pages the rows read, written by the host in front of every pass
//! for every attention layer while the device waits.
//!
//! A tile is a page at a place of a conversation, with the rows that read it there. The kernels
//! get the tiles of a pool buffer in ascending order of their place in it, each once. Pages of a
//! conversation mostly ascend already, so the tiles go into a list that is sorted only if it has
//! to be; a sorted map took twenty times as long at a million tokens.

use super::*;

/// Words of the table buffer and counts of a pass.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PageTables {
    /// First word and words, for every part that is written.
    pub(super) parts: Vec<(u32, Vec<u32>)>,
    pub(super) prepared: AttnPrepared,
}

/// Place in the pool buffer, first position, positions (none: a coarse copy).
type Place = (u32, u32, u32);

/// The tiles of a pool buffer.
#[derive(Debug, Clone, Default)]
pub(super) struct Tiles {
    list: Vec<(Place, u32)>,
    /// An earlier tile came after a later one.
    mixed: bool,
}

impl Tiles {
    /// The rows of `mask` read this place.
    pub(super) fn add(&mut self, place: Place, mask: u32) {
        match self.list.last_mut() {
            Some((last, rows)) if *last == place => *rows |= mask,
            last => {
                self.mixed |= last.is_some_and(|(last, _)| *last > place);
                self.list.push((place, mask));
            }
        }
    }

    /// Puts the tiles in order and joins those of the same place. Comes before anything below.
    pub(super) fn settle(&mut self) {
        if std::mem::take(&mut self.mixed) {
            // Keeps runs that ascend, as those of several conversations do.
            self.list.sort_by_key(|(place, _)| *place);
            self.list.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 |= next.1;
                }
                same
            });
        }
    }

    pub(super) fn len(&self) -> usize {
        debug_assert!(!self.mixed);
        self.list.len()
    }

    /// Positions of all tiles.
    pub(super) fn positions(&self) -> u64 {
        self.list.iter().map(|((_, _, n), _)| u64::from(*n)).sum()
    }

    /// Four words per tile; a place counts `unit` words.
    pub(super) fn words(&self, unit: u32) -> Vec<u32> {
        debug_assert!(!self.mixed);
        let mut out = Vec::with_capacity(self.list.len() * 4);
        for ((slot, first, count), rows) in &self.list {
            out.extend([slot * unit, *count, *first, *rows]);
        }
        out
    }
}

/// The tables of `pass`, which `store` has just planned.
pub(super) fn page_tables(
    l: &AttnLayout,
    gpu: &Gpu,
    store: &mut KvStore,
    pass: &PassLayout,
    src: &AttnSources,
) -> Result<PageTables> {
    // Also without the sieve: a pass that failed must not leave its copies as made.
    let from = store.coarse_begin();
    tables_from(l, Some(gpu), store, pass, src, from)
}

/// [`page_tables`] with the length `from` which rows use the sieve. As long as no conversation of
/// the pass is that long, the tables depend on nothing but `l`, `pass`, `src` and the shape of the
/// store, nothing is changed, and `gpu` is not needed.
pub(super) fn tables_from(
    l: &AttnLayout,
    gpu: Option<&Gpu>,
    store: &mut KvStore,
    pass: &PassLayout,
    src: &AttnSources,
    from: Option<u32>,
) -> Result<PageTables> {
    let s = l.shape;
    let ppb = src.tile_cap;
    let live = pass.rows.len() as u32;
    if pass.groups.len() > GMAX as usize {
        return Err(Error::Range(
            "attention: too many conversations in a pass".into(),
        ));
    }
    // Row records, page tables and tiles; only what this pass uses is
    // written (the capacity of a long context is far larger).
    let mut table = vec![0u32; l.pg() as usize];
    let mut parts: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut selecting = 0u32;
    let mut chunks = 0u32;
    let mut gather_bytes = 0u64;
    let mut select_mask = vec![0u32; pass.groups.len()];
    for (r, row) in pass.rows.iter().enumerate() {
        let n = row.context();
        if n > l.scs() {
            return Err(Error::Range(format!(
                "attention: context of {n} tokens exceeds the capacity {}",
                l.scs()
            )));
        }
        if row.path.len() > RMAX as usize {
            return Err(Error::Range(format!(
                "attention: row {r} has {} pending ancestors, at most {RMAX}",
                row.path.len()
            )));
        }
        let select = n > s.topk;
        let at = r * 16;
        table[at] = row.group;
        table[at + 1] = row.committed;
        table[at + 2] = row.path.len() as u32;
        table[at + 3] = u32::from(select);
        table[at + 4] = n.min(s.topk);
        table[at + 5] = n;
        table[at + 6] = r as u32;
        for (i, slot) in row.path.iter().enumerate() {
            table[at + 8 + i] = *slot;
        }
        if select {
            selecting += 1;
            chunks = chunks.max(n.div_ceil(l.page));
            select_mask[row.group as usize] |= 1 << r;
        }
        gather_bytes += u64::from(n.min(s.topk)) * u64::from(l.krec()) * 4;
    }
    // Page tables and tiles. A page that several conversations share at
    // the same place becomes one tile for all their rows.
    let mut tiles = vec![Tiles::default(); src.buffers];
    let mut sieved = sieve::Sieved::new(src.sieve.is_some(), from, src.buffers);
    for (g, group) in pass.groups.iter().enumerate() {
        let mut list = Vec::with_capacity(group.pages.len() * 2);
        let through =
            select_mask[g] != 0 && sieved.takes(store, &group.pages, group.committed, s.topk);
        for (p, page) in group.pages.iter().enumerate() {
            let first = p as u32 * l.page;
            if first >= group.committed {
                break;
            }
            let (buf, slot) = store.locate(*page);
            list.extend([buf, slot * store.shape().kv_page_words()]);
            if select_mask[g] != 0 {
                let count = l.page.min(group.committed - first);
                if count == l.page {
                    if through && sieved.tile(store, *page, first, select_mask[g]) {
                        if let Some(gpu) = gpu {
                            store.check_copied(gpu, *page)?;
                        }
                        continue;
                    }
                    sieved.want(store, *page, group.committed);
                }
                tiles[buf as usize].add((slot, first, count), select_mask[g]);
            }
        }
        parts.push((l.pg() + g as u32 * l.max_pages * 2, list));
    }
    let mut counts = vec![0u32; src.sources];
    counts[src.src_rows] = live;
    counts[src.src_chunks] = src.block_pages.map_or(0, |b| chunks.div_ceil(b));
    counts[src.src_pending] = if selecting > 0 { live } else { 0 };
    for (source, units) in &src.dense {
        counts[*source] = *units;
    }
    for (source, units) in &src.dense_qi {
        counts[*source] = if selecting > 0 { *units } else { 0 };
    }
    tiles.iter_mut().for_each(Tiles::settle);
    sieved.settle();
    let most = tiles.iter().map(Tiles::len).max().unwrap_or(0);
    if chunks > src.chunk_cap || most.max(sieved.most_tiles()) > src.tile_cap as usize {
        return Err(Error::Plan(
            "attention: the stages were built for a shorter context".into(),
        ));
    }
    let mut expected = 0u64;
    for (b, list) in tiles.iter().enumerate() {
        expected += list.positions();
        let words = list.words(store.shape().idx_page_words());
        parts.push((l.tl() + b as u32 * ppb * 4, words));
        counts[src.src_tiles[b]] = list.len() as u32;
    }
    let mut pending = vec![0u32; (RMAX * 4) as usize];
    for (r, row) in pass.rows.iter().enumerate() {
        if row.context() > s.topk {
            pending[r * 4 + 1] = row.path.len() as u32;
            pending[r * 4 + 2] = row.committed;
            pending[r * 4 + 3] = 1 << r;
            expected += row.path.len() as u64;
        }
    }
    parts.push((l.tl() + src.buffers as u32 * ppb * 4, pending));
    let coarse_keys = sieved.keys(l.page);
    if let Some(v) = &src.sieve {
        parts.extend(sieved.finish(v, ppb, live, &mut counts));
    }
    parts.push((0, table));
    let key_bytes = u64::from(l.irec()) * 4;
    Ok(PageTables {
        parts,
        prepared: AttnPrepared {
            counts,
            selecting,
            indexer_bytes_expected: expected * key_bytes,
            coarse_keys,
            gather_bytes,
        },
    })
}

#[cfg(test)]
#[path = "attn_tiles_test.rs"]
mod tests;
