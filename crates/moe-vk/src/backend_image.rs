//! Conversations in host memory: their pages and recurrent states as raw words, copied by the
//! device through one staging buffer the host reads fast. Every submission copies at most
//! [`STAGE_BYTES`], far below any time limit.

use super::*;
use crate::device::Cmd;
use moe_core::{ImagePoint, StateImage};

/// Size of the staging buffer: one recurrent state of the full model (31.7 MB) fits.
pub(super) const STAGE_BYTES: u64 = 32 << 20;

/// Rate the copies are planned with: a full stage in 34 ms.
const PLANNED_BYTES_PER_S: f64 = 1e9;

/// A piece of a device buffer in bytes.
#[derive(Clone, Copy)]
struct Span {
    buffer: BufferId,
    offset: u64,
    bytes: u64,
    /// Rows a store no longer holds ([`KvStore::set_window`]): read as zeros, never written.
    gone: bool,
}

/// A copy between a span's piece and the stage: (span, offset in the span, offset in the
/// stage, bytes).
type Piece = (usize, u64, u64, u64);

/// Cuts spans into rounds that fill the stage once each.
fn rounds(sizes: &[u64], stage: u64) -> Vec<Vec<Piece>> {
    let mut out = Vec::new();
    let mut round: Vec<Piece> = Vec::new();
    let mut used = 0;
    for (i, &size) in sizes.iter().enumerate() {
        let mut at = 0;
        while at < size {
            if used == stage {
                out.push(std::mem::take(&mut round));
                used = 0;
            }
            let n = (size - at).min(stage - used);
            round.push((i, at, used, n));
            at += n;
            used += n;
        }
    }
    if !round.is_empty() {
        out.push(round);
    }
    out
}

fn as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: an initialised u32 is four initialised bytes, and u8 needs no alignment.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

fn as_bytes_mut(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: as in `as_bytes`; every byte pattern is a valid u32.
    unsafe {
        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), std::mem::size_of_val(words))
    }
}

impl VkBackend {
    fn stage(&mut self) -> Result<BufferId> {
        if let Some(stage) = self.image_stage {
            return Ok(stage);
        }
        let stage = self.gpu.create_io_buffer(STAGE_BYTES)?;
        self.image_stage = Some(stage);
        Ok(stage)
    }

    /// Runs copies as one submission. Its estimate is far above what any device needs, and
    /// keeps an audited server from sending every page alone.
    fn copy_round(&mut self, cmds: Vec<Cmd>) -> Result<()> {
        let bytes: u64 = cmds
            .iter()
            .map(|c| match c {
                Cmd::Copy { bytes, .. } => *bytes,
                _ => 0,
            })
            .sum();
        let recorded = self
            .gpu
            .timed_record(&[cmds], &[bytes as f64 / PLANNED_BYTES_PER_S])?;
        let result = self.gpu.run(&recorded, RunMode::Measured);
        self.gpu.free_recorded(recorded);
        result.map(|_| ())
    }

    fn fetch(&mut self, spans: &[Span]) -> Result<Vec<Arc<[u32]>>> {
        let stage = self.stage()?;
        let sizes: Vec<u64> = spans.iter().map(|s| s.bytes).collect();
        let mut out: Vec<Vec<u32>> = sizes.iter().map(|n| vec![0; *n as usize / 4]).collect();
        for round in rounds(&sizes, STAGE_BYTES) {
            let cmds = round
                .iter()
                .filter(|p| !spans[p.0].gone)
                .map(|&(i, at, staged, bytes)| Cmd::Copy {
                    src: spans[i].buffer,
                    src_offset: spans[i].offset + at,
                    dst: stage,
                    dst_offset: staged,
                    bytes,
                })
                .collect();
            self.copy_round(cmds)?;
            for (i, at, staged, bytes) in round {
                if spans[i].gone {
                    continue;
                }
                let to = &mut as_bytes_mut(&mut out[i])[at as usize..(at + bytes) as usize];
                self.gpu.read_bytes(stage, staged, to)?;
            }
        }
        Ok(out.into_iter().map(Arc::from).collect())
    }

    fn put(&mut self, parts: &[(Span, &[u32])]) -> Result<()> {
        let stage = self.stage()?;
        if parts.iter().any(|(s, w)| s.bytes != w.len() as u64 * 4) {
            return Err(Error::Range("image: block of another size".into()));
        }
        let sizes: Vec<u64> = parts.iter().map(|(s, _)| s.bytes).collect();
        for round in rounds(&sizes, STAGE_BYTES) {
            let mut cmds = Vec::with_capacity(round.len());
            for (i, at, staged, bytes) in round {
                if parts[i].0.gone {
                    continue;
                }
                let from = &as_bytes(parts[i].1)[at as usize..(at + bytes) as usize];
                self.gpu.write_bytes(stage, staged, from)?;
                cmds.push(Cmd::Copy {
                    src: stage,
                    src_offset: staged,
                    dst: parts[i].0.buffer,
                    dst_offset: parts[i].0.offset + at,
                    bytes,
                });
            }
            self.copy_round(cmds)?;
        }
        Ok(())
    }

    fn slot_span(&self, slot: u32) -> Span {
        Span {
            buffer: self.pool.buffer,
            offset: u64::from(self.pool.slot_base(slot)) * 4,
            bytes: self.pool.slot_bytes(),
            gone: false,
        }
    }

    /// The trunk's stores in order, then the one of the MTP block.
    fn image_stores(&self) -> impl Iterator<Item = &KvStore> {
        self.attn
            .iter()
            .map(|a| &a.store)
            .chain(self.mtp.iter().map(|m| &m.store))
    }

    /// Per store and page the key/value and the indexer span of the first rows: `len` in the
    /// trunk's stores, `mtp_len` in the block's.
    fn page_spans(
        &self,
        c: ConversationId,
        len: usize,
        mtp_len: usize,
    ) -> Result<Vec<Vec<[Span; 2]>>> {
        let trunk = self.attn.len();
        self.image_stores()
            .enumerate()
            .map(|(s, store)| {
                let rows = if s < trunk { len } else { mtp_len };
                let shape = store.shape();
                let span = |(buffer, word): (BufferId, u64), count: u64, words: u32| Span {
                    buffer,
                    offset: word * 4,
                    bytes: count * u64::from(words) * 4,
                    gone: false,
                };
                // Page by page: a store may join pages that lie next to each other into one run,
                // and blocks are shared by the page.
                let (rows, page) = (rows as u64, u64::from(shape.page_tokens));
                let mut pages = Vec::new();
                for first in (0..rows).step_by(page as usize) {
                    for r in store.page_runs(c, first, (first + page).min(rows))? {
                        pages.push([
                            span(r.kv, r.count, shape.kv_row_words()),
                            span(r.idx, r.count, shape.idx_row_words()),
                        ]);
                    }
                }
                Ok(pages)
            })
            .collect()
    }

    pub(super) fn save_image_impl(
        &mut self,
        conversation: ConversationId,
        points: &[&VkCheckpoint],
        known: &[&StateImage],
    ) -> Result<Option<StateImage>> {
        let _prompt = crate::audit::Prompt::enter();
        self.check_idle(conversation)?;
        self.discard()?;
        self.flush_commits()?;
        let Some(last) = points.last() else {
            return Ok(None);
        };
        if self
            .image_stores()
            .any(|s| s.first(conversation).is_some_and(|n| n > 0))
        {
            // An image has all rows of every store.
            return Ok(None);
        }
        let c = self.conv(conversation)?;
        if last.len > c.tokens.len() || points.windows(2).any(|w| w[0].len >= w[1].len) {
            return Err(Error::Range("image: points out of order".into()));
        }
        let tokens = c.tokens[..last.len].to_vec();
        let spans = self.page_spans(conversation, last.len, last.mtp_len)?;
        let page = self.opts.page_tokens as usize;
        let trunk = self.attn.len();
        // The image that shares the longest beginning.
        let twin = known
            .iter()
            .map(|k| (k.common(&tokens), *k))
            .max_by_key(|(n, _)| *n);
        let mut blocks: Vec<Vec<Option<Arc<[u32]>>>> = Vec::new();
        let mut want = Vec::new();
        for (s, pages) in spans.iter().enumerate() {
            let mut row = Vec::new();
            for (p, [kv, idx]) in pages.iter().enumerate() {
                let words = (kv.bytes + idx.bytes) as usize / 4;
                // Row i of the MTP block belongs to token i + 1.
                let needed = (p + 1) * page + usize::from(s >= trunk);
                let shared = twin
                    .filter(|(n, _)| *n >= needed)
                    .and_then(|(_, k)| k.blocks.get(s)?.get(p))
                    .filter(|b| b.len() == words)
                    .cloned();
                if shared.is_none() {
                    want.push((s, p));
                }
                row.push(shared);
            }
            blocks.push(row);
        }
        let mut fetch = Vec::new();
        let mut states = Vec::new();
        for cp in points {
            let shared = twin.filter(|(n, _)| *n >= cp.len).and_then(|(_, k)| {
                let point = k.points.iter().find(|p| p.len == cp.len)?;
                Some(point.state.clone())
            });
            if shared.is_none() {
                fetch.push(self.slot_span(cp.slot.slot));
            }
            states.push(shared);
        }
        let new_states = fetch.len();
        fetch.extend(want.iter().flat_map(|&(s, p)| spans[s][p]));
        let mut got = self.fetch(&fetch)?;
        let rows = got.split_off(new_states);
        let mut got = got.into_iter();
        for (&(s, p), [kv, idx]) in want.iter().zip(rows.as_chunks::<2>().0) {
            blocks[s][p] = Some([&kv[..], &idx[..]].concat().into());
        }
        let points: Option<Vec<ImagePoint>> = points
            .iter()
            .zip(states)
            .map(|(cp, state)| {
                Some(ImagePoint {
                    len: cp.len,
                    mtp_len: cp.mtp_len,
                    hidden: cp.last_hidden.as_slice().into(),
                    state: state.or_else(|| got.next())?,
                })
            })
            .collect();
        let blocks: Option<Vec<Vec<_>>> = blocks
            .into_iter()
            .map(|row| row.into_iter().collect())
            .collect();
        match (points, blocks) {
            (Some(points), Some(blocks)) => Ok(Some(StateImage {
                tokens,
                points,
                blocks,
            })),
            _ => Err(Error::Plan("image: block missing".into())),
        }
    }

    pub(super) fn load_image_impl(
        &mut self,
        conversation: ConversationId,
        image: &StateImage,
        point: usize,
    ) -> Result<bool> {
        let _prompt = crate::audit::Prompt::enter();
        let at = image
            .points
            .get(point)
            .ok_or_else(|| Error::Range(format!("image: no point {point}")))?;
        if at.len > image.tokens.len() || image.blocks.len() != self.image_stores().count() {
            return Err(Error::Range("image: of another model".into()));
        }
        self.flush_commits()?;
        if !self.have_pages(self.pages_for(at.len as u64))? {
            // The machine is short: the prompt is read instead.
            return Ok(false);
        }
        self.open(conversation)?;
        let result = self.fill_from_image(conversation, image, at);
        if result.is_err() {
            let _ = self.close(conversation);
        }
        result.map(|()| true)
    }

    fn fill_from_image(
        &mut self,
        conversation: ConversationId,
        image: &StateImage,
        at: &ImagePoint,
    ) -> Result<()> {
        for a in &mut self.attn {
            a.store
                .append_rows(&mut self.gpu, conversation, at.len as u64)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store
                .append_rows(&mut self.gpu, conversation, at.mtp_len as u64)?;
        }
        let spans = self.page_spans(conversation, at.len, at.mtp_len)?;
        let slot = self.slot_span(self.conv(conversation)?.slot);
        let mut parts: Vec<(Span, &[u32])> = vec![(slot, &at.state[..])];
        for ((store, pages), blocks) in self.image_stores().zip(&spans).zip(&image.blocks) {
            let kv_row = store.shape().kv_row_words() as usize;
            let row = kv_row + store.shape().idx_row_words() as usize;
            if blocks.len() < pages.len() {
                return Err(Error::Range("image: block missing".into()));
            }
            for ([kv, idx], block) in pages.iter().zip(blocks) {
                // A block holds the key/value rows, then the indexer rows. Of the last one
                // only the first rows may be needed.
                let split = block.len() / row * kv_row;
                let k = block.get(..kv.bytes as usize / 4);
                let i = block.get(split..split + idx.bytes as usize / 4);
                let (Some(k), Some(i)) = (k, i) else {
                    return Err(Error::Range("image: block too short".into()));
                };
                parts.push((*kv, k));
                parts.push((*idx, i));
            }
        }
        self.put(&parts)?;
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| Error::Range("conversation".into()))?;
        c.tokens = image.tokens[..at.len].to_vec();
        c.mtp_len = at.mtp_len;
        c.last_hidden = at.hidden.to_vec();
        Ok(())
    }
}

/// Rows of the block's store that page `page` of a conversation holds. Its row `i` belongs to
/// token `i + 1`, so the page takes the rows of its own tokens: one row less at the start.
fn block_rows(page: usize, size: usize) -> std::ops::Range<usize> {
    (page * size).saturating_sub(1)..(page + 1) * size - 1
}

/// Whole pages and states one by one ([`moe_core::Backend::read_page`]).
impl VkBackend {
    /// The key/value and indexer spans of rows of one store. Without drafts the rows of the block
    /// are never computed: then they are zeros, as those a window dropped.
    fn row_spans(
        &self,
        c: ConversationId,
        store: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<Span>> {
        let block = store >= self.attn.len();
        let store = self
            .image_stores()
            .nth(store)
            .ok_or_else(|| Error::Range("no such store".into()))?;
        let shape = store.shape();
        let none = block && store.len(c) == Some(0);
        let mut out = Vec::new();
        if rows.is_empty() {
            return Ok(out);
        }
        // Page by page: neighbours may be joined to one run, and the order of the words must not
        // depend on where the pages lie.
        let page = self.opts.page_tokens as usize;
        let first = match store.first(c) {
            _ if none => rows.end,
            first => first.unwrap_or(0) as usize,
        };
        let mut from = rows.start;
        while from < rows.end {
            let to = ((from / page + 1) * page).min(rows.end);
            // Rows the store dropped keep their place among the words.
            let held = first.clamp(from, to);
            let runs = if held < to {
                store.page_runs(c, held as u64, to as u64)?
            } else {
                Vec::new()
            };
            for (idx, words) in [(false, shape.kv_row_words()), (true, shape.idx_row_words())] {
                let words = u64::from(words);
                if held > from {
                    out.push(Span {
                        buffer: self.pool.buffer,
                        offset: 0,
                        bytes: (held - from) as u64 * words * 4,
                        gone: true,
                    });
                }
                out.extend(runs.iter().map(|r| {
                    let (buffer, word) = if idx { r.idx } else { r.kv };
                    Span {
                        buffer,
                        offset: word * 4,
                        bytes: r.count * words * 4,
                        gone: false,
                    }
                }));
            }
            from = to;
        }
        Ok(out)
    }

    /// Spans of the trunk's rows and the block's rows, store by store.
    fn part_spans(
        &self,
        c: ConversationId,
        trunk_rows: std::ops::Range<usize>,
        block_rows: std::ops::Range<usize>,
    ) -> Result<Vec<Span>> {
        let trunk = self.attn.len();
        let mut out = Vec::new();
        for s in 0..self.image_stores().count() {
            let rows = if s < trunk { &trunk_rows } else { &block_rows };
            out.extend(self.row_spans(c, s, rows.clone())?);
        }
        Ok(out)
    }

    pub(super) fn read_page_impl(&mut self, c: ConversationId, page: usize) -> Result<Vec<u32>> {
        let _prompt = crate::audit::Prompt::enter();
        self.check_idle(c)?;
        self.flush_commits()?;
        let size = self.opts.page_tokens as usize;
        let spans = self.part_spans(c, page * size..(page + 1) * size, block_rows(page, size))?;
        Ok(self.fetch(&spans)?.concat())
    }

    pub(super) fn read_state_impl(
        &mut self,
        c: ConversationId,
        point: &VkCheckpoint,
    ) -> Result<Vec<u32>> {
        let _prompt = crate::audit::Prompt::enter();
        self.check_idle(c)?;
        self.flush_commits()?;
        let whole = point.len / self.opts.page_tokens as usize * self.opts.page_tokens as usize;
        let mut spans = vec![self.slot_span(point.slot.slot)];
        spans.extend(self.part_spans(
            c,
            whole..point.len,
            whole.saturating_sub(1).min(point.mtp_len)..point.mtp_len,
        )?);
        let mut out = vec![point.mtp_len as u32, point.last_hidden.len() as u32];
        out.extend(point.last_hidden.iter().map(|v| v.to_bits()));
        for part in self.fetch(&spans)? {
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    pub(super) fn fill_begin_impl(
        &mut self,
        c: ConversationId,
        tokens: &[moe_core::TokenId],
    ) -> Result<bool> {
        self.flush_commits()?;
        if !self.have_room(tokens.len() as u64)? {
            return Ok(false);
        }
        self.open(c)?;
        let result = (|| -> Result<()> {
            for a in &mut self.attn {
                a.store.append_rows(&mut self.gpu, c, tokens.len() as u64)?;
            }
            if let Some(m) = &mut self.mtp {
                let rows = tokens.len().saturating_sub(1) as u64;
                m.store.append_rows(&mut self.gpu, c, rows)?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            let _ = self.close(c);
            return Err(e);
        }
        let cv = self
            .convs
            .get_mut(&c)
            .ok_or_else(|| Error::Range("conversation".into()))?;
        cv.tokens = tokens.to_vec();
        Ok(true)
    }

    fn put_all(&mut self, spans: &[Span], words: &[u32]) -> Result<()> {
        let total: u64 = spans.iter().map(|s| s.bytes / 4).sum();
        if total != words.len() as u64 {
            return Err(Error::Range("page of another size".into()));
        }
        let mut parts = Vec::with_capacity(spans.len());
        let mut at = 0;
        for s in spans {
            let n = s.bytes as usize / 4;
            parts.push((*s, &words[at..at + n]));
            at += n;
        }
        self.put(&parts)
    }

    pub(super) fn fill_page_impl(
        &mut self,
        c: ConversationId,
        page: usize,
        words: &[u32],
    ) -> Result<()> {
        let _prompt = crate::audit::Prompt::enter();
        let size = self.opts.page_tokens as usize;
        let spans = self.part_spans(c, page * size..(page + 1) * size, block_rows(page, size))?;
        self.put_all(&spans, words)
    }

    pub(super) fn fill_end_impl(&mut self, c: ConversationId, words: &[u32]) -> Result<()> {
        let _prompt = crate::audit::Prompt::enter();
        let short = || Error::Range("state of another size".into());
        let (&[mtp_len, hidden], rest) = words.split_first_chunk::<2>().ok_or_else(short)?;
        let (mtp_len, hidden) = (mtp_len as usize, hidden as usize);
        let state = rest.get(hidden..).ok_or_else(short)?;
        let last_hidden = rest[..hidden].iter().map(|w| f32::from_bits(*w)).collect();
        let cv = self.conv(c)?;
        let (len, slot) = (cv.tokens.len(), cv.slot);
        // None at all: it was written without drafts.
        if mtp_len + 1 != len && mtp_len != 0 && self.mtp.is_some() {
            return Err(short());
        }
        let whole = len / self.opts.page_tokens as usize * self.opts.page_tokens as usize;
        let mut spans = vec![self.slot_span(slot)];
        spans.extend(self.part_spans(
            c,
            whole..len,
            whole.saturating_sub(1).min(mtp_len)..mtp_len,
        )?);
        self.put_all(&spans, state)?;
        if mtp_len == 0
            && let Some(m) = &mut self.mtp
        {
            m.store.truncate(c, 0)?;
        }
        let cv = self
            .convs
            .get_mut(&c)
            .ok_or_else(|| Error::Range("conversation".into()))?;
        cv.mtp_len = mtp_len;
        cv.last_hidden = last_hidden;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_cover_every_byte_once_and_fit_the_stage() {
        let sizes = [10, 0, 7, 64, 3];
        let plan = rounds(&sizes, 16);
        let mut seen = [0u64; 5];
        for round in &plan {
            let mut used = 0;
            for &(i, at, staged, n) in round {
                assert_eq!((at, staged), (seen[i], used));
                seen[i] += n;
                used += n;
            }
            assert!(used <= 16);
        }
        assert_eq!(seen, sizes);
        assert_eq!(plan.len(), 84usize.div_ceil(16));
        assert!(rounds(&[], 16).is_empty());
    }
}
