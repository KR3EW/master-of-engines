//! Appending the rows of a prefill chunk to the page store of an attention
//! layer. A child module of the store (it reaches the page table), declared
//! there with one line.
//!
//! The prefill writes keys, values and indexer keys of a chunk into a
//! contiguous scratch copy of the context (the mirror, see
//! [`crate::prefill::attn`]) and moves them into the pages with copy
//! commands, one per contiguous run of tokens inside a page. Full pages are
//! never written again; a shared, partly filled last page is copied first
//! (as [`KvStore::commit`] does).

use super::{KvStore, PageId, no_conv};
use crate::device::{BufferId, Gpu};
use crate::error::{Error, Result};

/// Tokens of a run over several pages: one copy stays far inside a submission.
const MAX_RUN: u64 = 8192;

/// A run of consecutive tokens of a conversation at consecutive places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageRun {
    /// Position of the first token of the run.
    pub first: u64,
    /// Tokens in the run.
    pub count: u64,
    /// KV pool buffer and word offset of the first token's record.
    pub kv: (BufferId, u64),
    /// Indexer pool buffer and word offset of the first token's key.
    pub idx: (BufferId, u64),
}

impl KvStore {
    /// The runs that hold the positions `from..to` of a conversation.
    pub fn page_runs(&self, conversation: u64, from: u64, to: u64) -> Result<Vec<PageRun>> {
        let conv = self
            .convs
            .get(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        if to > conv.len || from > to || from < conv.first {
            return Err(Error::Range(format!(
                "store: positions {from}..{to} of a conversation with {} tokens, {} without rows",
                conv.len, conv.first
            )));
        }
        let pt = u64::from(self.shape.page_tokens);
        let mut out = Vec::new();
        let mut pos = from;
        while pos < to {
            let at = pos - conv.first;
            let page = conv.pages[(at / pt) as usize];
            let within = at % pt;
            let mut count = (pt - within).min(to - pos);
            // In one buffer with addresses for everything, pages that follow
            // each other are one run.
            let mut last = page;
            while self.virtual_pools
                && pos + count < to
                && count < MAX_RUN
                && conv.pages[((at + count) / pt) as usize] == last + 1
            {
                last += 1;
                count += pt.min(to - pos - count);
            }
            out.push(PageRun {
                first: pos,
                count,
                kv: self.kv_at(page, within),
                idx: self.idx_at(page, within),
            });
            pos += count;
        }
        Ok(out)
    }

    /// Appends `rows` tokens to a conversation without writing them: pages
    /// are allocated (a shared, partly filled last page is copied first) and
    /// the length grows. Returns the runs of the new positions; the caller
    /// fills them before anything reads them. [`KvStore::truncate`] takes
    /// them back. On an error the conversation has the tokens it had. With a window
    /// ([`KvStore::set_window`]) old rows go first, and of more rows than it holds only the
    /// last ones get a place and a run.
    pub fn append_rows(
        &mut self,
        gpu: &mut Gpu,
        conversation: u64,
        rows: u64,
    ) -> Result<Vec<PageRun>> {
        let s = self.shape;
        let pt = u64::from(s.page_tokens);
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.slide_for(conversation, rows)?;
        let (len, first, tail) = {
            let c = self
                .convs
                .get(&conversation)
                .ok_or_else(|| no_conv(conversation))?;
            (c.len, c.first, c.pages.last().copied())
        };
        let end = len + rows;
        if first >= len {
            // Nothing held: the rows begin a page.
            return self.append_after(gpu, conversation, end);
        }
        let within = (len - first) % pt;
        if within != 0 {
            let old: PageId =
                tail.ok_or_else(|| Error::Plan("store: page table is short".into()))?;
            if self.refs[old as usize] > 1 {
                let new = self.alloc_page(gpu)?;
                let (src_i, off_i) = self.idx_at(old, 0);
                let (dst_i, new_i) = self.idx_at(new, 0);
                let (src_k, off_k) = self.kv_at(old, 0);
                let (dst_k, new_k) = self.kv_at(new, 0);
                let ib = within * u64::from(s.idx_row_words()) * 4;
                let kb = within * u64::from(s.kv_row_words()) * 4;
                gpu.run_once(&[
                    vec![
                        super::copy(src_i, off_i, self.stage_idx, 0, ib),
                        super::copy(src_k, off_k, self.stage_kv, 0, kb),
                    ],
                    vec![
                        super::copy(self.stage_idx, 0, dst_i, new_i, ib),
                        super::copy(self.stage_kv, 0, dst_k, new_k, kb),
                    ],
                ])?;
                self.release(old);
                let c = self
                    .convs
                    .get_mut(&conversation)
                    .ok_or_else(|| no_conv(conversation))?;
                let last = c.pages.len() - 1;
                c.pages[last] = new;
                self.stats.pages_copied += 1;
            } else {
                self.touch(old);
            }
        }
        self.append_after(gpu, conversation, end)
    }

    /// Makes room in the window for `rows` more. If they are more than it holds, the
    /// conversation is left without rows, and its first one will be the first that is kept.
    fn slide_for(&mut self, conversation: u64, rows: u64) -> Result<()> {
        let Some(window) = self.window_pages() else {
            return Ok(());
        };
        let pt = u64::from(self.shape.page_tokens);
        let c = self
            .convs
            .get(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        let (held, pages, len) = (c.rows(), c.pages.len(), c.len);
        let more = (held + rows).div_ceil(pt) as usize - pages;
        if more < window {
            return self.slide(conversation, more);
        }
        self.truncate(conversation, len)?;
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        let gone = std::mem::take(&mut c.pages);
        // Whole pages of positions, as when the rows had come one by one.
        c.first = ((len + rows).div_ceil(pt) - window as u64) * pt;
        c.first = c.first.max(len);
        for p in gone {
            self.release(p);
        }
        Ok(())
    }

    /// Pages up to the length `end`; the runs of the new rows that have a place.
    fn append_after(&mut self, gpu: &mut Gpu, conversation: u64, end: u64) -> Result<Vec<PageRun>> {
        let s = self.shape;
        let pt = u64::from(s.page_tokens);
        let c = self
            .convs
            .get(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        let (len, first) = (c.len, c.first);
        let need = (end - first).div_ceil(pt) as usize;
        while self.pages(conversation).map_or(0, <[PageId]>::len) < need {
            let p = match self.alloc_page(gpu) {
                Ok(p) => p,
                Err(e) => {
                    // As before the call: the last page is the one with the last row.
                    self.truncate(conversation, len)?;
                    return Err(e);
                }
            };
            self.convs
                .get_mut(&conversation)
                .ok_or_else(|| no_conv(conversation))?
                .pages
                .push(p);
        }
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| no_conv(conversation))?;
        c.len = end;
        let new = len.max(first);
        self.stats.rows_committed += end - new;
        self.stats.commit_bytes += (end - new) * s.bytes_per_token();
        self.page_runs(conversation, new, end)
    }
}
