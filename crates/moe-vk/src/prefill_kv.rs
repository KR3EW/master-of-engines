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
        if to > conv.len || from > to {
            return Err(Error::Range(format!(
                "store: positions {from}..{to} of a conversation with {} tokens",
                conv.len
            )));
        }
        let pt = u64::from(self.shape.page_tokens);
        let mut out = Vec::new();
        let mut pos = from;
        while pos < to {
            let page = conv.pages[(pos / pt) as usize];
            let within = pos % pt;
            let mut count = (pt - within).min(to - pos);
            // In one buffer with addresses for everything, pages that follow
            // each other are one run.
            let mut last = page;
            while self.virtual_pools
                && pos + count < to
                && count < MAX_RUN
                && conv.pages[((pos + count) / pt) as usize] == last + 1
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
    /// them back. On an error the conversation has the tokens and pages it had.
    pub fn append_rows(
        &mut self,
        gpu: &mut Gpu,
        conversation: u64,
        rows: u64,
    ) -> Result<Vec<PageRun>> {
        let s = self.shape;
        let pt = u64::from(s.page_tokens);
        let (len, tail) = {
            let c = self
                .convs
                .get(&conversation)
                .ok_or_else(|| no_conv(conversation))?;
            (c.len, c.pages.last().copied())
        };
        if rows == 0 {
            return Ok(Vec::new());
        }
        let within = len % pt;
        if within != 0 {
            let old: PageId =
                tail.ok_or_else(|| Error::Plan("store: page table is short".into()))?;
            if self.refs[old as usize] > 1 {
                let new = self.alloc_page(gpu)?;
                let (src_i, off_i) = self.idx_at(old, 0);
                let (dst_i, new_i) = self.idx_at(new, 0);
                let (src_k, off_k) = self.kv_at(old, 0);
                let (dst_k, new_k) = self.kv_at(new, 0);
                let ib = within * u64::from(s.idx_dim) * 4;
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
                let end = c.pages.len() - 1;
                c.pages[end] = new;
                self.stats.pages_copied += 1;
            }
        }
        let need = (len + rows).div_ceil(pt) as usize;
        loop {
            let have = self
                .convs
                .get(&conversation)
                .ok_or_else(|| no_conv(conversation))?
                .pages
                .len();
            if have >= need {
                break;
            }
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
        c.len = len + rows;
        self.stats.rows_committed += rows;
        self.stats.commit_bytes += rows * s.bytes_per_token();
        self.page_runs(conversation, len, len + rows)
    }
}
