//! Key/value and indexer-key store of one sparse-attention layer, kept on
//! the device as pages.
//!
//! * A **page** holds a fixed number of tokens. It exists twice with the same
//!   id: in the *indexer pool* (`page_tokens` indexer keys, read sequentially
//!   by the indexer) and in the *KV pool* (`page_tokens` records of key
//!   followed by value, gathered by the attention).
//! * A conversation is a **page table** plus its committed length. Full pages
//!   are never written again, so conversations with a common prefix share
//!   them by reference count ([`KvStore::fork`]). Appending to a shared,
//!   partly filled last page copies that one page first.
//! * Rows of a pass are **pending**: every row writes its key, value and
//!   indexer key into a private slot (one per row of the pass). Kernels see a
//!   row's ancestors through its path of slots. [`KvStore::commit`] moves the
//!   accepted rows into the pages with device-side copies of one record each
//!   (2.5 KiB per token at the real shape); nothing large is ever copied and
//!   nothing goes through the host.
//! * Pools grow by whole buffers; nothing is preallocated for a maximal
//!   context.
//!
//! The storage precision is a parameter ([`StorePrecision`], [`crate::store_format`]): `F32`,
//! or packed records of `F16` or `Fp8` values. A pending slot then holds the rounded values as
//! `f32` followed by the record; committing copies the record as it is, and what reads the
//! rows of a pass reads the same records as after the commit.

use crate::device::sparse::SegmentPart;
use crate::device::{BufferId, Cmd, Gpu};
use crate::error::{Error, Result};
use std::collections::HashMap;
#[path = "kvstore_coarse.rs"]
pub mod coarse;
#[path = "prefill_kv.rs"]
pub(crate) mod prefill_kv;

/// Number format of the stored rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorePrecision {
    /// IEEE binary32, as the exact tier specifies.
    F32,
    /// IEEE binary16 (half the size).
    F16,
    /// E4M3 codes with a power-of-two scale per 128 values, as the vendor's reference keeps
    /// them (3.9 times smaller).
    Fp8,
}

impl StorePrecision {
    /// Names for settings.
    pub const NAMES: [&'static str; 3] = ["f32", "f16", "fp8"];

    /// The precision of a name of [`StorePrecision::NAMES`].
    pub fn from_name(name: &str) -> Option<StorePrecision> {
        match name {
            "f32" => Some(StorePrecision::F32),
            "f16" => Some(StorePrecision::F16),
            "fp8" => Some(StorePrecision::Fp8),
            _ => None,
        }
    }

    /// Whether records differ from the values.
    pub fn packed(self) -> bool {
        self != StorePrecision::F32
    }
}

/// Shape of a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreShape {
    /// Width of a key and of a value (`Da`).
    pub key_dim: u32,
    /// Width of an indexer key (`Di`).
    pub idx_dim: u32,
    /// Tokens per page (a power of two, at least 64).
    pub page_tokens: u32,
    /// Pages per pool buffer (the growth step).
    pub pages_per_buffer: u32,
    /// Pending slots, the largest number of rows in a pass.
    pub max_rows: u32,
    /// Storage precision.
    pub precision: StorePrecision,
}

impl StoreShape {
    /// Whether the records are packed.
    pub fn packed(&self) -> bool {
        self.precision.packed()
    }
    /// Words of one KV record in a page (key followed by value).
    pub fn kv_row_words(&self) -> u32 {
        crate::store_format::record_words(self.precision, 2 * self.key_dim)
    }
    /// Words of one indexer-key record in a page.
    pub fn idx_row_words(&self) -> u32 {
        crate::store_format::record_words(self.precision, self.idx_dim)
    }
    /// Words of one pending KV slot: the values as `f32`, if packed followed
    /// by the record (at [`StoreShape::pending_kv_record`]).
    pub fn pending_kv_words(&self) -> u32 {
        if self.packed() {
            2 * self.key_dim + self.kv_row_words()
        } else {
            2 * self.key_dim
        }
    }
    /// Word offset of the record inside a pending KV slot.
    pub fn pending_kv_record(&self) -> u32 {
        if self.packed() { 2 * self.key_dim } else { 0 }
    }
    /// Words of one pending indexer slot.
    pub fn pending_idx_words(&self) -> u32 {
        if self.packed() {
            self.idx_dim + self.idx_row_words()
        } else {
            self.idx_dim
        }
    }
    /// Word offset of the record inside a pending indexer slot.
    pub fn pending_idx_record(&self) -> u32 {
        if self.packed() { self.idx_dim } else { 0 }
    }
    /// Words of one KV page.
    pub fn kv_page_words(&self) -> u32 {
        self.page_tokens * self.kv_row_words()
    }
    /// Words of one indexer page.
    pub fn idx_page_words(&self) -> u32 {
        self.page_tokens * self.idx_row_words()
    }
    /// Bytes one token occupies in both pools.
    pub fn bytes_per_token(&self) -> u64 {
        u64::from(self.kv_row_words() + self.idx_row_words()) * 4
    }
    fn check(&self) -> Result<()> {
        let ok = self.page_tokens.is_power_of_two()
            && self.page_tokens >= 64
            && self.key_dim > 0
            && self.key_dim.is_multiple_of(4)
            && self.idx_dim > 0
            && self.idx_dim.is_multiple_of(4)
            && self.pages_per_buffer > 0
            && (self.precision != StorePrecision::Fp8
                || (2 * self.key_dim).is_multiple_of(crate::store_format::GROUP)
                    && self.idx_dim.is_multiple_of(crate::store_format::GROUP))
            && (1..=8).contains(&self.max_rows);
        if !ok {
            return Err(Error::Plan(
                "store: page_tokens must be a power of two >= 64, widths multiples of 4, 1..=8 rows".into(),
            ));
        }
        let bytes = u64::from(self.pages_per_buffer) * u64::from(self.kv_page_words()) * 4;
        if bytes >= 1 << 32 {
            return Err(Error::Plan(
                "store: a pool buffer must stay below 4 GiB".into(),
            ));
        }
        Ok(())
    }
}

/// Identity of a page: buffer index times `pages_per_buffer` plus slot.
pub type PageId = u32;

/// One row of a pass as the store sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreRow {
    /// Conversation the row belongs to.
    pub conversation: u64,
    /// Index of the parent row in the same pass, or `None` if the row
    /// continues the committed state.
    pub parent: Option<u32>,
}

/// Where a row of a pass finds its context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowLayout {
    /// Index into [`PassLayout::groups`].
    pub group: u32,
    /// Committed tokens the row sees.
    pub committed: u32,
    /// Pending slots on the path from the first uncommitted token to this
    /// row; the last entry is the row's own slot.
    pub path: Vec<u32>,
}

impl RowLayout {
    /// Tokens the row attends over, itself included.
    pub fn context(&self) -> u32 {
        self.committed + self.path.len() as u32
    }
}

/// The committed part of a conversation as seen by a pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupLayout {
    /// Conversation id.
    pub conversation: u64,
    /// Committed tokens.
    pub committed: u32,
    /// Its pages in order.
    pub pages: Vec<PageId>,
}

/// Layout of one pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PassLayout {
    /// One entry per row.
    pub rows: Vec<RowLayout>,
    /// One entry per conversation of the pass.
    pub groups: Vec<GroupLayout>,
}

/// The rows of a conversation in host memory (checkpoints, moving state
/// between backends). Same layout as the conversation state of `moe-core`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StoreExport {
    /// Committed tokens.
    pub len: u64,
    /// Keys, `len * key_dim`.
    pub k: Vec<f32>,
    /// Values, `len * key_dim`.
    pub v: Vec<f32>,
    /// Indexer keys, `len * idx_dim`.
    pub ki: Vec<f32>,
}

/// One row copy of a commit: from pending slot `slot` to its page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitCopy {
    /// Pending slot (row of the pass).
    pub slot: u32,
    /// Pool buffer of the page.
    pub buffer: u32,
    /// Word offset of the indexer key in the indexer pool buffer.
    pub idx_word: u32,
    /// Word offset of the record in the KV pool buffer.
    pub kv_word: u32,
    /// Conversation of the row.
    pub conversation: u64,
    /// Its position in the conversation.
    pub position: u64,
}

/// Counters of a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StoreStats {
    /// Pages handed out so far.
    pub pages_allocated: u64,
    /// Pages copied because a shared last page was appended to.
    pub pages_copied: u64,
    /// Rows moved from pending slots into pages.
    pub rows_committed: u64,
    /// Bytes those row copies moved.
    pub commit_bytes: u64,
}

#[derive(Debug, Clone, Default)]
struct Conv {
    /// Tokens, with those whose rows were dropped.
    len: u64,
    /// Tokens at the beginning whose rows were dropped ([`KvStore::set_window`]); the first
    /// page begins with the row after them.
    first: u64,
    pages: Vec<PageId>,
}

impl Conv {
    /// Rows the store holds.
    fn rows(&self) -> u64 {
        self.len - self.first
    }
}

/// The store of one attention layer.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub struct KvStore {
    shape: StoreShape,
    idx_bufs: Vec<BufferId>,
    kv_bufs: Vec<BufferId>,
    refs: Vec<u32>,
    /// Pages with memory and no owner, lowest id first.
    free: std::collections::BTreeSet<PageId>,
    /// The pools have their full size from the start and get memory in
    /// segments from outside ([`KvStore::new_virtual`]).
    virtual_pools: bool,
    /// Pages a conversation keeps at most ([`KvStore::set_window`]).
    window: Option<usize>,
    pend_kv: BufferId,
    pend_idx: BufferId,
    stage_kv: BufferId,
    stage_idx: BufferId,
    convs: HashMap<u64, Conv>,
    pass: PassLayout,
    /// Coarse copies of the indexer keys ([`coarse`]).
    coarse: Option<coarse::Coarse>,
    /// Page tables made ahead for passes that may come.
    pub(crate) early: crate::attn::early::Early,
    /// Counters.
    pub stats: StoreStats,
}

impl KvStore {
    /// Creates an empty store. Pool buffers are created on demand.
    pub fn new(gpu: &mut Gpu, shape: StoreShape) -> Result<KvStore> {
        shape.check()?;
        let rows = u64::from(shape.max_rows);
        let pend_kv = gpu.create_buffer(rows * u64::from(shape.pending_kv_words()) * 4)?;
        let pend_idx = gpu.create_buffer(rows * u64::from(shape.pending_idx_words()) * 4)?;
        let stage_kv = gpu.create_buffer(u64::from(shape.kv_page_words()) * 4)?;
        let stage_idx = gpu.create_buffer(u64::from(shape.idx_page_words()) * 4)?;
        Ok(KvStore {
            shape,
            idx_bufs: Vec::new(),
            kv_bufs: Vec::new(),
            refs: Vec::new(),
            free: Default::default(),
            virtual_pools: false,
            window: None,
            pend_kv,
            pend_idx,
            stage_kv,
            stage_idx,
            convs: HashMap::new(),
            pass: PassLayout::default(),
            coarse: None,
            early: Default::default(),
            stats: StoreStats::default(),
        })
    }

    /// Creates an empty store with one pool buffer pair of
    /// `shape.pages_per_buffer` pages that has addresses but no memory.
    /// Pages exist from [`KvStore::add_pages`] on; the number of buffers
    /// never changes, so recorded programs stay valid while the store grows.
    pub fn new_virtual(gpu: &mut Gpu, shape: StoreShape) -> Result<KvStore> {
        let mut s = Self::new(gpu, shape)?;
        s.virtual_pools = true;
        let pages = u64::from(shape.pages_per_buffer);
        for (words, idx) in [
            (shape.idx_page_words(), true),
            (shape.kv_page_words(), false),
        ] {
            match gpu.create_sparse_buffer(pages * u64::from(words) * 4) {
                Ok((b, _)) if idx => s.idx_bufs.push(b),
                Ok((b, _)) => s.kv_bufs.push(b),
                Err(e) => {
                    s.free(gpu);
                    return Err(e);
                }
            }
        }
        s.refs = vec![0; shape.pages_per_buffer as usize];
        Ok(s)
    }

    /// The ranges of the pool buffers that hold `count` pages from `first`.
    pub fn page_parts(&self, first: PageId, count: u32) -> Vec<SegmentPart> {
        let part = |buffer, words: u32| SegmentPart {
            buffer,
            offset: u64::from(first) * u64::from(words) * 4,
            bytes: u64::from(count) * u64::from(words) * 4,
        };
        let mut parts = vec![
            part(self.idx_bufs[0], self.shape.idx_page_words()),
            part(self.kv_bufs[0], self.shape.kv_page_words()),
        ];
        let coarse = self.shape.page_tokens * coarse::COARSE_WORDS;
        parts.extend(self.coarse_buffer(0).map(|b| part(b, coarse)));
        parts
    }

    /// Hands out `count` pages from `first`, which have memory now.
    pub fn add_pages(&mut self, first: PageId, count: u32) {
        self.free.extend(first..first + count);
    }

    /// Takes pages without owner back before their memory goes; `false`
    /// (and nothing changes) if one of them is in use.
    pub fn remove_pages(&mut self, first: PageId, count: u32) -> bool {
        let range = first..first + count;
        if range.clone().any(|p| !self.free.contains(&p)) {
            return false;
        }
        for p in range {
            self.free.remove(&p);
        }
        true
    }

    /// Gives every used page of `first..first + count` a free page below
    /// `first` and changes the page tables; the caller copies the content
    /// (old page, new page) before anything reads or writes the store.
    pub fn plan_moves(&mut self, first: PageId, count: u32) -> Result<Vec<(PageId, PageId)>> {
        let used: Vec<PageId> = (first..first + count)
            .filter(|p| self.page_refs(*p) > 0)
            .collect();
        let target: Vec<PageId> = self.free.range(..first).take(used.len()).copied().collect();
        if target.len() < used.len() {
            return Err(Error::NoRoom("no free pages to move to".into()));
        }
        let moves: Vec<(PageId, PageId)> = used.into_iter().zip(target).collect();
        let to: HashMap<PageId, PageId> = moves.iter().copied().collect();
        for (from, to) in &moves {
            self.free.remove(to);
            self.refs[*to as usize] = std::mem::take(&mut self.refs[*from as usize]);
            self.free.insert(*from);
            self.touch(*to);
        }
        for c in self.convs.values_mut() {
            for p in &mut c.pages {
                if let Some(n) = to.get(p) {
                    *p = *n;
                }
            }
        }
        self.pass = PassLayout::default();
        Ok(moves)
    }

    /// Keeps only the last rows of every conversation from now on: at least `tokens`, and less
    /// than a page more. The attention has no positions, so the kernels see a shorter context
    /// and nothing else. Only for the block that proposes drafts: every draft is checked, so
    /// what it no longer sees changes how many are accepted and never a token.
    pub fn set_window(&mut self, tokens: Option<u32>) {
        let pt = self.shape.page_tokens;
        self.window = tokens.map(|t| t.div_ceil(pt).max(1) as usize + 1);
    }

    /// Pages a conversation keeps at most, if only its last rows are kept.
    pub fn window_pages(&self) -> Option<usize> {
        self.window
    }

    /// Rows held of a conversation: its length without what was dropped.
    pub fn rows(&self, conversation: u64) -> Option<u64> {
        self.convs.get(&conversation).map(Conv::rows)
    }

    /// The first position whose row is held.
    pub fn first(&self, conversation: u64) -> Option<u64> {
        self.convs.get(&conversation).map(|c| c.first)
    }

    /// Drops pages at the beginning until `more` new ones fit into the window.
    fn slide(&mut self, conversation: u64, more: usize) -> Result<()> {
        let Some(window) = self.window else {
            return Ok(());
        };
        let pt = u64::from(self.shape.page_tokens);
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        let drop = (c.pages.len() + more)
            .saturating_sub(window)
            .min((c.rows() / pt) as usize);
        c.first += drop as u64 * pt;
        let dropped: Vec<PageId> = c.pages.drain(..drop).collect();
        for p in dropped {
            self.release(p);
        }
        Ok(())
    }

    /// Pages that can be handed out without new memory.
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// The shape.
    pub fn shape(&self) -> &StoreShape {
        &self.shape
    }

    /// Number of pool buffers (per pool). Recorded programs that bind pool
    /// buffers must be rebuilt when this number changes.
    pub fn buffers(&self) -> usize {
        self.idx_bufs.len()
    }

    /// Indexer pool buffer `i`.
    pub fn idx_buffer(&self, i: usize) -> BufferId {
        self.idx_bufs[i]
    }

    /// KV pool buffer `i`.
    pub fn kv_buffer(&self, i: usize) -> BufferId {
        self.kv_bufs[i]
    }

    /// Pending KV slots (`max_rows` records).
    pub fn pending_kv(&self) -> BufferId {
        self.pend_kv
    }

    /// Pending indexer-key slots.
    pub fn pending_idx(&self) -> BufferId {
        self.pend_idx
    }

    /// Buffer index and slot of a page.
    pub fn locate(&self, page: PageId) -> (u32, u32) {
        (
            page / self.shape.pages_per_buffer,
            page % self.shape.pages_per_buffer,
        )
    }

    /// Pages in use.
    pub fn pages_in_use(&self) -> usize {
        self.refs.iter().filter(|r| **r > 0).count()
    }

    /// Number of conversations referencing `page`.
    pub fn page_refs(&self, page: PageId) -> u32 {
        self.refs.get(page as usize).copied().unwrap_or(0)
    }

    /// The page table of a conversation.
    pub fn pages(&self, conversation: u64) -> Option<&[PageId]> {
        self.convs.get(&conversation).map(|c| c.pages.as_slice())
    }

    /// Committed length of a conversation.
    pub fn len(&self, conversation: u64) -> Option<u64> {
        self.convs.get(&conversation).map(|c| c.len)
    }

    /// Whether no conversation is open.
    pub fn is_empty(&self) -> bool {
        self.convs.is_empty()
    }

    /// Opens an empty conversation.
    pub fn open(&mut self, conversation: u64) -> Result<()> {
        if self.convs.contains_key(&conversation) {
            return Err(Error::Range(format!(
                "store: conversation {conversation} exists"
            )));
        }
        self.convs.insert(conversation, Conv::default());
        Ok(())
    }

    /// Drops a conversation; pages no one else references become free.
    pub fn close(&mut self, conversation: u64) -> Result<()> {
        let conv = self
            .convs
            .remove(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        for p in conv.pages {
            self.release(p);
        }
        Ok(())
    }

    /// Makes `to` a copy of `from` that shares every page (also the last,
    /// partly filled one; whoever appends first copies it).
    pub fn fork(&mut self, from: u64, to: u64) -> Result<()> {
        if self.convs.contains_key(&to) {
            return Err(Error::Range(format!("store: conversation {to} exists")));
        }
        let conv = self.convs.get(&from).ok_or_else(|| no_conv(from))?.clone();
        for p in &conv.pages {
            self.refs[*p as usize] += 1;
        }
        self.convs.insert(to, conv);
        Ok(())
    }

    /// Shortens a conversation to `len` tokens (rejected drafts, rollback).
    pub fn truncate(&mut self, conversation: u64, len: u64) -> Result<()> {
        let pt = u64::from(self.shape.page_tokens);
        let conv = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        if len > conv.len {
            return Err(Error::Range(format!(
                "store: cannot truncate {} tokens to {len}",
                conv.len
            )));
        }
        conv.len = len;
        // Before what is held: nothing is left, and the next row begins a page.
        conv.first = conv.first.min(len);
        let keep = conv.rows().div_ceil(pt) as usize;
        let dropped: Vec<PageId> = conv.pages.drain(keep..).collect();
        for p in dropped {
            self.release(p);
        }
        Ok(())
    }

    fn release(&mut self, page: PageId) {
        let r = &mut self.refs[page as usize];
        *r -= 1;
        if *r == 0 {
            self.free.insert(page);
        }
    }

    /// Creates pool buffers until the store has at least `pages` pages, so that programs
    /// recorded afterwards stay valid while conversations grow.
    pub fn reserve(&mut self, gpu: &mut Gpu, pages: usize) -> Result<()> {
        while self.refs.len() < pages {
            self.grow(gpu)?;
        }
        Ok(())
    }

    /// Gives a conversation its own copy of every page it shares.
    pub fn separate(&mut self, gpu: &mut Gpu, conversation: u64) -> Result<()> {
        let pages = self
            .pages(conversation)
            .ok_or_else(|| no_conv(conversation))?
            .to_vec();
        let mut moved = Vec::new();
        let mut copies = Vec::new();
        let mut result = Ok(());
        for (i, old) in pages.into_iter().enumerate() {
            if self.page_refs(old) < 2 {
                continue;
            }
            match self.alloc_page(gpu) {
                Ok(new) => {
                    let all = u64::from(self.shape.page_tokens);
                    copies.extend(self.page_copies(old, new, all));
                    moved.push((i, old, new));
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        // One pass over all pages; the conversation changes only when they are there.
        if result.is_ok() && !copies.is_empty() {
            result = gpu.run_once(&copy_steps(copies)).map(|_| ());
        }
        if let Err(e) = result {
            for (_, _, new) in moved {
                self.release(new);
            }
            return Err(e);
        }
        let conv = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        for (i, _, new) in &moved {
            conv.pages[*i] = *new;
        }
        for (_, old, _) in moved {
            self.release(old);
            self.stats.pages_copied += 1;
        }
        Ok(())
    }

    /// Copies the first `tokens` rows of a page.
    fn copy_page(&self, gpu: &mut Gpu, old: PageId, new: PageId, tokens: u64) -> Result<()> {
        gpu.run_once(&[self.page_copies(old, new, tokens).to_vec()])?;
        Ok(())
    }

    /// The same as commands. Two pages never overlap, also inside one buffer.
    fn page_copies(&self, old: PageId, new: PageId, tokens: u64) -> [Cmd; 2] {
        let s = self.shape;
        let (src_i, off_i) = self.idx_at(old, 0);
        let (dst_i, new_i) = self.idx_at(new, 0);
        let (src_k, off_k) = self.kv_at(old, 0);
        let (dst_k, new_k) = self.kv_at(new, 0);
        let ib = tokens * u64::from(s.idx_row_words()) * 4;
        let kb = tokens * u64::from(s.kv_row_words()) * 4;
        [
            copy(src_i, off_i, dst_i, new_i, ib),
            copy(src_k, off_k, dst_k, new_k, kb),
        ]
    }

    fn grow(&mut self, gpu: &mut Gpu) -> Result<()> {
        let ppb = self.shape.pages_per_buffer;
        // The device writes these pages (commit copies) before anything
        // reads them; the host never touches them.
        let idx =
            gpu.create_buffer_uninit(u64::from(ppb) * u64::from(self.shape.idx_page_words()) * 4)?;
        let kv = match gpu
            .create_buffer_uninit(u64::from(ppb) * u64::from(self.shape.kv_page_words()) * 4)
        {
            Ok(b) => b,
            Err(e) => {
                gpu.destroy_buffer(idx);
                return Err(e);
            }
        };
        let first = self.idx_bufs.len() as u32 * ppb;
        self.idx_bufs.push(idx);
        self.kv_bufs.push(kv);
        self.refs.resize(self.refs.len() + ppb as usize, 0);
        self.free.extend(first..first + ppb);
        self.add_coarse_pool(gpu)
    }

    fn alloc_page(&mut self, gpu: &mut Gpu) -> Result<PageId> {
        if self.free.is_empty() && self.virtual_pools {
            return Err(Error::NoRoom(
                "the conversation memory has no free page".into(),
            ));
        }
        if self.free.is_empty() {
            self.grow(gpu)?;
        }
        let page = self
            .free
            .pop_first()
            .ok_or_else(|| Error::Plan("store: no page".into()))?;
        self.refs[page as usize] = 1;
        self.touch(page);
        self.stats.pages_allocated += 1;
        Ok(page)
    }

    fn idx_at(&self, page: PageId, token: u64) -> (BufferId, u64) {
        let (b, slot) = self.locate(page);
        let words = u64::from(slot) * u64::from(self.shape.idx_page_words())
            + token * u64::from(self.shape.idx_row_words());
        (self.idx_bufs[b as usize], words)
    }

    fn kv_at(&self, page: PageId, token: u64) -> (BufferId, u64) {
        let (b, slot) = self.locate(page);
        let words = u64::from(slot) * u64::from(self.shape.kv_page_words())
            + token * u64::from(self.shape.kv_row_words());
        (self.kv_bufs[b as usize], words)
    }

    /// Validates the rows of a pass and lays them out: every row gets the
    /// pending slot with its own index.
    pub fn plan_pass(&mut self, rows: &[StoreRow]) -> Result<&PassLayout> {
        if rows.is_empty() || rows.len() > self.shape.max_rows as usize {
            return Err(Error::Range(format!(
                "store: a pass has 1..={} rows, got {}",
                self.shape.max_rows,
                rows.len()
            )));
        }
        let mut layout = PassLayout::default();
        for (i, row) in rows.iter().enumerate() {
            let conv = self
                .convs
                .get(&row.conversation)
                .ok_or_else(|| no_conv(row.conversation))?;
            let committed = u32::try_from(conv.rows())
                .map_err(|_| Error::Range("store: conversation too long".into()))?;
            let group = match layout
                .groups
                .iter()
                .position(|g| g.conversation == row.conversation)
            {
                Some(g) => g as u32,
                None => {
                    layout.groups.push(GroupLayout {
                        conversation: row.conversation,
                        committed,
                        pages: conv.pages.clone(),
                    });
                    layout.groups.len() as u32 - 1
                }
            };
            let mut path = match row.parent {
                None => Vec::new(),
                Some(p) => {
                    let parent = layout.rows.get(p as usize).ok_or_else(|| {
                        Error::Range(format!(
                            "store: row {i} names parent {p}, which is not an earlier row"
                        ))
                    })?;
                    if parent.group != group {
                        return Err(Error::Range(format!(
                            "store: row {i} and its parent {p} are in different conversations"
                        )));
                    }
                    parent.path.clone()
                }
            };
            path.push(i as u32);
            layout.rows.push(RowLayout {
                group,
                committed,
                path,
            });
        }
        self.pass = layout;
        Ok(&self.pass)
    }

    /// The copy that brings pending slot `slot` to row `row` of a conversation, in the pages it
    /// has.
    pub(crate) fn copy_to(&self, id: u64, row: u64, slot: u32) -> Option<CommitCopy> {
        let conv = self.convs.get(&id)?;
        let pt = u64::from(self.shape.page_tokens);
        let page = *conv.pages.get(usize::try_from(row / pt).ok()?)?;
        Some(CommitCopy {
            slot,
            buffer: self.locate(page).0,
            idx_word: self.idx_at(page, row % pt).1 as u32,
            kv_word: self.kv_at(page, row % pt).1 as u32,
            conversation: id,
            position: conv.first + row,
        })
    }

    /// What [`KvStore::plan_pass`] will lay out for a chain of `rows` rows once the conversation
    /// holds `committed`, if it goes on in the pages it has. Nothing is planned.
    pub(crate) fn chain_layout(&self, id: u64, committed: u32, rows: u32) -> Option<PassLayout> {
        let conv = self.convs.get(&id)?;
        let pages = committed.div_ceil(self.shape.page_tokens) as usize;
        if rows == 0 || rows > self.shape.max_rows || pages != conv.pages.len() {
            return None;
        }
        Some(PassLayout {
            rows: (0..rows)
                .map(|i| RowLayout {
                    group: 0,
                    committed,
                    path: (0..=i).collect(),
                })
                .collect(),
            groups: vec![GroupLayout {
                conversation: id,
                committed,
                pages: conv.pages.clone(),
            }],
        })
    }

    /// The layout of the last planned pass.
    pub fn pass(&self) -> &PassLayout {
        &self.pass
    }

    /// Appends the accepted rows of the last pass to their conversations.
    /// Per conversation the rows must form a chain that starts at a row
    /// without parent. An empty list discards the pass. The pass is consumed.
    pub fn commit(&mut self, gpu: &mut Gpu, accepted: &[u32]) -> Result<()> {
        let copies = self.commit_deferred(gpu, accepted)?;
        let cmds = self.copy_commands(&copies);
        if !cmds.is_empty() {
            gpu.run_once(&[cmds])?;
        }
        Ok(())
    }

    /// The copies of [`KvStore::commit_deferred`] as commands.
    pub fn copy_commands(&self, copies: &[CommitCopy]) -> Vec<Cmd> {
        let s = self.shape;
        let mut cmds = Vec::with_capacity(copies.len() * 2);
        for c in copies {
            cmds.push(copy(
                self.pend_idx,
                u64::from(c.slot) * u64::from(s.pending_idx_words())
                    + u64::from(s.pending_idx_record()),
                self.idx_bufs[c.buffer as usize],
                u64::from(c.idx_word),
                u64::from(s.idx_row_words()) * 4,
            ));
            cmds.push(copy(
                self.pend_kv,
                u64::from(c.slot) * u64::from(s.pending_kv_words())
                    + u64::from(s.pending_kv_record()),
                self.kv_bufs[c.buffer as usize],
                u64::from(c.kv_word),
                u64::from(s.kv_row_words()) * 4,
            ));
        }
        cmds
    }

    /// Like [`KvStore::commit`], but the copies from the pending slots into
    /// the pages are returned instead of run: the caller runs them (for
    /// example as the first stage of its next pass) before the pending slots
    /// are written again and before anything reads the pages. The
    /// bookkeeping (lengths, pages) is done here.
    pub fn commit_deferred(&mut self, gpu: &mut Gpu, accepted: &[u32]) -> Result<Vec<CommitCopy>> {
        let pass = std::mem::take(&mut self.pass);
        let mut last: HashMap<u32, u32> = HashMap::new();
        for a in accepted {
            let row = pass
                .rows
                .get(*a as usize)
                .ok_or_else(|| Error::Range(format!("store: no row {a} in the pass")))?;
            let chain_ok = match last.get(&row.group) {
                None => row.path.len() == 1,
                Some(l) => row.path.len() >= 2 && row.path[row.path.len() - 2] == *l,
            };
            if !chain_ok {
                return Err(Error::Range(format!(
                    "store: accepted row {a} does not continue the chain of its conversation"
                )));
            }
            last.insert(row.group, *a);
        }
        let s = self.shape;
        let pt = u64::from(s.page_tokens);
        let mut out: Vec<CommitCopy> = Vec::new();
        for a in accepted {
            let row = &pass.rows[*a as usize];
            let id = pass.groups[row.group as usize].conversation;
            let (len, rows, tail) = {
                let c = self.convs.get(&id).ok_or_else(|| no_conv(id))?;
                (c.len, c.rows(), c.pages.last().copied())
            };
            let within = rows % pt;
            let page = if within == 0 {
                self.slide(id, 1)?;
                let p = self.alloc_page(gpu)?;
                self.convs
                    .get_mut(&id)
                    .ok_or_else(|| no_conv(id))?
                    .pages
                    .push(p);
                p
            } else {
                let old = tail.ok_or_else(|| Error::Plan("store: page table is short".into()))?;
                if self.refs[old as usize] > 1 {
                    // Shared, partly filled page: this conversation gets its own copy.
                    let new = self.alloc_page(gpu)?;
                    // Earlier row copies of this commit never target this
                    // page: it is the conversation's first append here.
                    self.copy_page(gpu, old, new, within)?;
                    self.release(old);
                    let c = self.convs.get_mut(&id).ok_or_else(|| no_conv(id))?;
                    let end = c.pages.len() - 1;
                    c.pages[end] = new;
                    self.stats.pages_copied += 1;
                    new
                } else {
                    self.touch(old);
                    old
                }
            };
            let (_, iw) = self.idx_at(page, within);
            let (_, kw) = self.kv_at(page, within);
            out.push(CommitCopy {
                slot: *a,
                buffer: self.locate(page).0,
                idx_word: iw as u32,
                kv_word: kw as u32,
                conversation: id,
                position: len,
            });
            self.convs.get_mut(&id).ok_or_else(|| no_conv(id))?.len += 1;
            self.stats.rows_committed += 1;
            self.stats.commit_bytes += s.bytes_per_token();
        }
        Ok(out)
    }

    /// Reads the rows of a conversation into host memory.
    pub fn export(&self, gpu: &Gpu, conversation: u64) -> Result<StoreExport> {
        let conv = self
            .convs
            .get(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        let s = self.shape;
        let (da, di) = (s.key_dim as usize, s.idx_dim as usize);
        let mut out = StoreExport {
            len: conv.len,
            ..StoreExport::default()
        };
        if conv.first > 0 {
            return Err(Error::Range(
                "store: only the last rows of the conversation are held".into(),
            ));
        }
        let mut left = conv.len;
        for page in &conv.pages {
            let n = left.min(u64::from(s.page_tokens)) as usize;
            let (ib, iw) = self.idx_at(*page, 0);
            let (kb, kw) = self.kv_at(*page, 0);
            if s.packed() {
                use crate::store_format::unpack;
                let iw_n = s.idx_row_words() as usize;
                let kw_n = s.kv_row_words() as usize;
                let ix = gpu.read_u32(ib, iw, n * iw_n)?;
                for rec in ix.chunks_exact(iw_n) {
                    out.ki.extend(unpack(s.precision, rec, di));
                }
                let kv = gpu.read_u32(kb, kw, n * kw_n)?;
                for rec in kv.chunks_exact(kw_n) {
                    let both = unpack(s.precision, rec, 2 * da);
                    out.k.extend_from_slice(&both[..da]);
                    out.v.extend_from_slice(&both[da..]);
                }
            } else {
                out.ki.extend(gpu.read_f32(ib, iw, n * di)?);
                let kv = gpu.read_f32(kb, kw, n * 2 * da)?;
                for rec in kv.chunks_exact(2 * da) {
                    out.k.extend_from_slice(&rec[..da]);
                    out.v.extend_from_slice(&rec[da..]);
                }
            }
            left -= n as u64;
        }
        Ok(out)
    }

    /// Fills an open, empty conversation from host memory.
    pub fn import(&mut self, gpu: &mut Gpu, conversation: u64, data: &StoreExport) -> Result<()> {
        let s = self.shape;
        let (da, di) = (s.key_dim as usize, s.idx_dim as usize);
        let n = data.len as usize;
        if data.k.len() != n * da || data.v.len() != n * da || data.ki.len() != n * di {
            return Err(Error::Range(
                "store: export arrays do not match its length".into(),
            ));
        }
        match self.convs.get(&conversation) {
            None => return Err(no_conv(conversation)),
            Some(c) if c.len != 0 => {
                return Err(Error::Range(
                    "store: import needs an empty conversation".into(),
                ));
            }
            _ => {}
        }
        let pt = s.page_tokens as usize;
        let mut pages = Vec::new();
        for first in (0..n).step_by(pt) {
            let count = pt.min(n - first);
            let page = self.alloc_page(gpu)?;
            pages.push(page);
            let (ib, iw) = self.idx_at(page, 0);
            let (kb, kw) = self.kv_at(page, 0);
            if s.packed() {
                use crate::store_format::pack;
                let mut ix = Vec::new();
                let mut kv = Vec::new();
                for t in first..first + count {
                    ix.extend(pack(s.precision, &data.ki[t * di..(t + 1) * di]));
                    let row = t * da..(t + 1) * da;
                    let both = [&data.k[row.clone()], &data.v[row]].concat();
                    kv.extend(pack(s.precision, &both));
                }
                gpu.write_u32(ib, iw, &ix)?;
                gpu.write_u32(kb, kw, &kv)?;
            } else {
                gpu.write_f32(ib, iw, &data.ki[first * di..(first + count) * di])?;
                let mut kv = Vec::with_capacity(count * 2 * da);
                for t in first..first + count {
                    kv.extend_from_slice(&data.k[t * da..(t + 1) * da]);
                    kv.extend_from_slice(&data.v[t * da..(t + 1) * da]);
                }
                gpu.write_f32(kb, kw, &kv)?;
            }
        }
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        c.pages = pages;
        c.len = data.len;
        Ok(())
    }

    /// Reads the pending rows of slot `slot`: key, value, indexer key.
    pub fn read_pending(&self, gpu: &Gpu, slot: u32) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let s = self.shape;
        let da = s.key_dim as usize;
        let kv = gpu.read_f32(
            self.pend_kv,
            u64::from(slot) * u64::from(s.pending_kv_words()),
            2 * da,
        )?;
        let ki = gpu.read_f32(
            self.pend_idx,
            u64::from(slot) * u64::from(s.pending_idx_words()),
            s.idx_dim as usize,
        )?;
        Ok((kv[..da].to_vec(), kv[da..].to_vec(), ki))
    }

    /// Releases every buffer.
    pub fn free(self, gpu: &mut Gpu) {
        let coarse: Vec<BufferId> = self.coarse.iter().flat_map(|c| c.buffers()).collect();
        for b in self
            .idx_bufs
            .into_iter()
            .chain(self.kv_bufs)
            .chain(coarse)
            .chain([self.pend_kv, self.pend_idx, self.stage_kv, self.stage_idx])
        {
            gpu.destroy_buffer(b);
        }
    }
}

fn no_conv(id: u64) -> Error {
    Error::Range(format!("store: no conversation {id}"))
}

/// Copies in submissions of at most [`crate::audit::COPIES`] bytes each.
fn copy_steps(copies: Vec<Cmd>) -> Vec<Vec<Cmd>> {
    let mut steps: Vec<Vec<Cmd>> = Vec::new();
    let mut together = 0;
    for c in copies {
        let Cmd::Copy { bytes, .. } = &c else {
            continue;
        };
        together += bytes;
        match steps.last_mut() {
            Some(step) if together <= crate::audit::COPIES => step.push(c),
            _ => {
                together = *bytes;
                steps.push(vec![c]);
            }
        }
    }
    steps
}

fn copy(src: BufferId, src_word: u64, dst: BufferId, dst_word: u64, bytes: u64) -> Cmd {
    Cmd::Copy {
        src,
        src_offset: src_word * 4,
        dst,
        dst_offset: dst_word * 4,
        bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_checked() {
        let mut s = StoreShape {
            key_dim: 256,
            idx_dim: 128,
            page_tokens: 256,
            pages_per_buffer: 512,
            max_rows: 8,
            precision: StorePrecision::F32,
        };
        assert!(s.check().is_ok());
        assert_eq!(s.bytes_per_token(), 2560);
        assert_eq!(s.idx_page_words() * 4, 128 << 10);
        s.page_tokens = 100;
        assert!(s.check().is_err());
        s.page_tokens = 256;
        s.pages_per_buffer = 1 << 14;
        assert!(s.check().is_err());
    }
}
