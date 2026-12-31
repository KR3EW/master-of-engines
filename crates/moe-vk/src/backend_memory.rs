//! Conversation memory that follows the conversations. With
//! [`VkOptions::grow`] the key/value and indexer stores have the addresses
//! of the whole limit from the start and get memory in segments, shared by
//! all conversations; the work buffers of the prefill path that depend on
//! the context follow in classes. Nothing is reserved for a context nobody
//! uses.
//!
//! * A segment backs the same page range of every store (one allocation).
//!   The next one is taken before the last page is handed out, between two
//!   passes: a pause of its own instead of a submission that looks slow.
//! * Before a segment is taken the rest of the machine is looked at: a
//!   given number of bytes stays available to it. Without room the caller
//!   gets an answer ([`Error::NoRoom`]), never a fault.
//! * Pages are handed out lowest first. Memory goes back from the end; on
//!   request pages are moved down to free the end.
//! * Recorded programs allow for a **reach** (pages of one pass), not for
//!   the limit; crossing a class records them again.

use super::{KvStore, VkBackend, VkOptions};
use crate::device::sparse::{SegmentId, SegmentJob, SegmentPart};
use crate::device::{Cmd, Gpu};
use crate::error::{Error, Result};
use crate::headroom::{DEVICE_MARGIN, Room, TABLES_AT_LEAST};
use std::time::{Duration, Instant};

/// Recurrent states a conversation keeps: its own and those at places where it may go on.
const STATES_EACH: u64 = 5;

/// Bytes one pool buffer of the stores spans at most. Kernels address it with 32 bits; address
/// space alone takes no memory.
const POOL_SPAN: u64 = 3 << 30;

/// The most tokens the stores have addresses for with keys and values of `key_dim` numbers:
/// fewer bytes per token, more tokens. Whether they have memory is asked when it is needed.
pub fn most_tokens(precision: crate::kvstore::StorePrecision, key_dim: u32) -> u32 {
    let row = u64::from(crate::store_format::record_words(precision, 2 * key_dim)) * 4;
    let tokens = u32::try_from(POOL_SPAN / row.max(1)).unwrap_or(u32::MAX);
    tokens / 16_384 * 16_384
}

/// What the memory of a growing backend is enough for ([`VkBackend::conversation_room`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConversationRoom {
    /// Conversations of the length asked for that fit at the same time.
    pub conversations: u64,
    /// The longest that fits as often as was asked for, in whole thousands; 0: not even that.
    pub tokens_each: u64,
}

/// How conversation memory grows.
#[derive(Debug, Clone, PartialEq)]
pub struct GrowOptions {
    /// Most tokens of all conversations together (address space of the stores).
    pub tokens: u32,
    /// Bytes of the machine that stay available to everything else.
    pub host_reserve: u64,
    /// What stays available when closing a long conversation is the only other way
    /// ([`moe_core::Backend::dip_into_reserve`]).
    pub host_floor: u64,
    /// Ascending context lengths the context-dependent work buffers and the
    /// recorded programs are sized for; the largest is the longest context.
    pub classes: Vec<u32>,
    /// Pages of a segment (per store).
    pub segment_pages: u32,
    /// Give all buffers for reading prompts back after this time without
    /// work; the next prompt builds them again. `None`: they stay.
    pub idle_release: Option<Duration>,
    /// The block that proposes drafts keeps the rows of about this many last tokens of a
    /// conversation ([`KvStore::set_window`]) and has segments of its own. `None`: all.
    pub draft_window: Option<u32>,
    /// For tests, and where nothing is allocated ([`UNLIMITED`]): bytes the machine has for
    /// segments and the reserve, instead of asking it. Recurrent states do not count.
    pub machine: Option<Machine>,
}

/// The memory of a machine that is made up ([`GrowOptions::machine`]). Whoever holds a copy can
/// change it, like other programs do.
#[derive(Debug, Clone)]
pub struct Machine {
    has: std::sync::Arc<std::sync::atomic::AtomicU64>,
    taken: std::sync::Arc<std::sync::atomic::AtomicU64>,
    looks: std::sync::Arc<std::sync::atomic::AtomicU64>,
    reading: bool,
}

impl Machine {
    /// The buffers for reading prompts take from it too, as they do on a real one: what grows
    /// with the context, and all of them where they go and come back.
    pub fn with_reading(self) -> Machine {
        Machine {
            reading: true,
            ..self
        }
    }
    /// Bytes it has for segments and the reserve.
    pub fn bytes(&self) -> u64 {
        self.has.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// Bytes of them that segments held when the backend last looked.
    pub fn taken(&self) -> u64 {
        self.taken.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// How often the backend has looked whether others need memory.
    pub fn looks(&self) -> u64 {
        self.looks.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// From now on it has so many.
    pub fn set(&self, bytes: u64) {
        self.has.store(bytes, std::sync::atomic::Ordering::SeqCst);
    }
}

impl From<u64> for Machine {
    fn from(bytes: u64) -> Machine {
        Machine {
            has: std::sync::Arc::new(bytes.into()),
            taken: std::sync::Arc::default(),
            looks: std::sync::Arc::default(),
            reading: false,
        }
    }
}

impl PartialEq for Machine {
    fn eq(&self, other: &Machine) -> bool {
        self.bytes() == other.bytes()
    }
}

impl GrowOptions {
    /// Pages of address space per store, whole segments.
    pub fn pages(&self, page_tokens: u32) -> u32 {
        (self.tokens.div_ceil(page_tokens.max(1)) + 1).next_multiple_of(self.segment_pages.max(1))
    }
    /// The smallest class that holds `tokens`.
    pub fn class(&self, tokens: u64) -> Option<u32> {
        self.classes
            .iter()
            .copied()
            .find(|c| u64::from(*c) >= tokens)
    }
    /// The context the write programs are recorded for: the first class,
    /// doubled until it holds `tokens`. Other lengths need no other kernels.
    pub fn reach(&self, tokens: u64) -> u32 {
        let mut c = self.classes[0];
        while u64::from(c) < tokens && c < self.tokens {
            c = c.saturating_mul(2).min(self.tokens);
        }
        c
    }
    /// Checks the numbers.
    pub fn check(&self) -> Result<()> {
        let ok = self.segment_pages > 0
            && !self.classes.is_empty()
            && self.classes.windows(2).all(|w| w[0] < w[1])
            && self.classes[0] > 0
            && self.draft_window.is_none_or(|w| w > 0)
            && self.classes.last().is_some_and(|c| *c <= self.tokens);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(
                "conversation memory: ascending classes within the limit".into(),
            ))
        }
    }
}

/// What the conversation memory holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryState {
    /// Bytes of segments taken from the machine.
    pub segment_bytes: u64,
    /// Recurrent states with memory (one per conversation and checkpoint).
    pub states: u32,
    /// Tokens those segments have pages for.
    pub tokens: u64,
    /// Tokens of free pages among them (least over the stores).
    pub free_tokens: u64,
    /// Longest context the prefill buffers are sized for now.
    pub prefill_context: u32,
    /// Segments taken and given back since the start.
    pub grown: u64,
    /// Segments given back.
    pub returned: u64,
    /// Longest wait of a caller for a segment, in microseconds.
    pub longest_wait_us: u64,
}

pub(super) struct Memory {
    pub(super) opts: GrowOptions,
    segments: Vec<SegmentId>,
    /// Conversations may use the reserve down to the floor.
    dipped: bool,
    /// Memory of the recurrent states, one per group of slots.
    states: Vec<SegmentId>,
    /// Memory of the store of the block that proposes drafts, if it keeps a window.
    draft: Vec<SegmentId>,
    job: Option<SegmentJob>,
    /// Context class of the programs of the write path.
    pub(super) reach: u32,
    /// Context class of the prefill buffers.
    pub(super) prefill: u32,
    segment_bytes: u64,
    looked: Option<Instant>,
    idle_since: Option<Instant>,
    /// What the prefill planner had learned when its buffers went.
    learned: Option<crate::prefill::run::Learned>,
    state: MemoryState,
}

impl Memory {
    /// Bytes that must stay available to the rest of the machine now.
    fn reserve(&self) -> u64 {
        if self.dipped {
            self.opts.host_floor.min(self.opts.host_reserve)
        } else {
            self.opts.host_reserve
        }
    }

    pub(super) fn new(opts: GrowOptions) -> Result<Memory> {
        opts.check()?;
        let first = opts.classes[0];
        Ok(Memory {
            opts,
            segments: Vec::new(),
            dipped: false,
            states: Vec::new(),
            draft: Vec::new(),
            job: None,
            reach: first,
            prefill: first,
            segment_bytes: 0,
            looked: None,
            idle_since: None,
            learned: None,
            state: MemoryState::default(),
        })
    }
}

/// [`GrowOptions::machine`] of a device that computes and holds nothing: what it is asked for
/// must not depend on the memory of the machine it happens to run on.
pub const UNLIMITED: u64 = 1 << 60;

/// Bytes the machine can still give without swapping (Linux); `None` where
/// the system does not say.
pub fn host_available() -> Option<u64> {
    crate::headroom::for_buffers(&crate::headroom::meminfo()?)
}

/// Whether `bytes` more can be mapped by the device. A mapping its driver
/// has no room for is only logged; the next submission then fails and the
/// device is lost. So this is asked before, and with a wide margin.
fn takes(room: &Room, bytes: u64) -> bool {
    let at_least = |have: Option<u64>, least: u64| have.is_none_or(|h| h >= least);
    at_least(room.mapped, bytes.saturating_add(DEVICE_MARGIN))
        && at_least(room.fixed, TABLES_AT_LEAST + bytes / 512)
}

/// Copies of a move stay well inside a submission.
const MOVE_BYTES: u64 = 256 << 20;
/// How often the memory of the machine is looked at: a program that takes 10 GB in a second must
/// not use up what is kept free between two looks.
const LOOK_EVERY: Duration = Duration::from_millis(250);
/// Free pages below which the next segment is started ahead.
const AHEAD_PAGES: usize = 40;

impl VkBackend {
    /// The stores that share segments: one page of each for the same tokens. The store of the
    /// block that proposes drafts is apart when it keeps a window.
    fn stores(&self) -> impl Iterator<Item = &KvStore> {
        let mtp = self.mtp.as_ref().map(|m| &m.store);
        self.attn
            .iter()
            .map(|a| &a.store)
            .chain(mtp.filter(|s| s.window_pages().is_none()))
    }

    /// The store that keeps a window, and its pages per conversation.
    fn draft_store(&self) -> Option<(&KvStore, usize)> {
        let s = &self.mtp.as_ref()?.store;
        Some((s, s.window_pages()?))
    }

    /// Bytes of a segment of the store that keeps a window.
    fn draft_segment_bytes(&self) -> u64 {
        self.draft_store().map_or(0, |(s, _)| {
            let parts = s.page_parts(0, self.segment_pages() as u32);
            parts.iter().map(|p| p.bytes).sum()
        })
    }

    /// Makes sure the store that keeps a window has `pages` free pages, or what one
    /// conversation can use of them.
    fn have_draft_pages(&mut self, pages: usize) -> Result<bool> {
        let n = self.segment_pages() as u32;
        loop {
            let (Some((store, window)), Some(m)) = (self.draft_store(), &self.memory) else {
                return Ok(true);
            };
            // Rows of a pass go to several conversations, each with a page begun.
            if store.free_pages() >= pages.min(window + self.spare_pages(0)) {
                return Ok(true);
            }
            let first = m.draft.len() as u32 * n;
            if first + n > m.opts.pages(self.opts.page_tokens) {
                return Ok(false);
            }
            let parts = store.page_parts(first, n);
            let bytes = parts.iter().map(|p| p.bytes).sum();
            if !self.machine_has(bytes) {
                return Ok(false);
            }
            // One segment at a time.
            self.take_growth(true)?;
            let t = self.gpu.growth_memory_type(bytes);
            self.gpu.set_segment_memory_type(t);
            let job = self.gpu.start_segment(&parts)?;
            let id = match self.gpu.finish_segment(job) {
                Ok((id, _)) => id,
                Err(e) if e.is_memory_refused() => return Ok(false),
                Err(e) => return Err(e),
            };
            if let Some(m) = &mut self.memory {
                m.draft.push(id);
            }
            if let Some(m) = &mut self.mtp {
                m.store.add_pages(first, n);
            }
        }
    }

    /// Gives segments of the store that keeps a window back while more than two are free.
    fn give_back_draft(&mut self, keep: usize) -> Result<()> {
        let n = self.segment_pages();
        while self
            .draft_store()
            .is_some_and(|(s, _)| s.free_pages() >= keep.min(n) + n)
        {
            self.discard()?;
            let VkBackend {
                gpu, mtp, memory, ..
            } = self;
            let (Some(m), Some(memory)) = (mtp, memory) else {
                return Ok(());
            };
            let Some(last) = memory.draft.len().checked_sub(1) else {
                return Ok(());
            };
            empty_end(gpu, &mut m.store, (last * n) as u32, n as u32)?;
            if let Some(id) = memory.draft.pop() {
                gpu.drop_segment(id)?;
            }
        }
        Ok(())
    }

    fn free_pages(&self) -> usize {
        self.stores().map(KvStore::free_pages).min().unwrap_or(0)
    }

    /// The state of the growing conversation memory, if it is on.
    pub fn memory_state(&self) -> Option<MemoryState> {
        let m = self.memory.as_ref()?;
        let page = u64::from(self.opts.page_tokens);
        Some(MemoryState {
            segment_bytes: m.segments.len() as u64 * m.segment_bytes
                + m.draft.len() as u64 * self.draft_segment_bytes(),
            states: m.states.len() as u32 * self.pool.group(),
            tokens: m.segments.len() as u64 * u64::from(m.opts.segment_pages) * page,
            free_tokens: self.free_pages() as u64 * page,
            prefill_context: m.prefill,
            ..m.state
        })
    }

    /// One line per change, for the operator: what the conversations hold
    /// and what the machine has left.
    fn report(&self, what: &str) {
        let Some(s) = self.memory_state() else { return };
        let room = self.gpu.room_source().map(|s| s.room());
        let line = serde_json::json!({
            "event": "conversation_memory", "what": what,
            "segment_bytes": s.segment_bytes, "tokens": s.tokens,
            "free_tokens": s.free_tokens, "prefill_context": s.prefill_context,
            "longest_wait_us": s.longest_wait_us,
            "host_available": self.available(),
            "host_reserve": self.memory.as_ref().map(Memory::reserve),
            "device_set_aside_free": room.and_then(|r| r.fixed),
            "device_shared_free": room.and_then(|r| r.mapped),
        });
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), "{line}");
    }

    /// Whether the machine can give `bytes` and keep its reserve.
    fn machine_has(&self, bytes: u64) -> bool {
        let reserve = self.memory.as_ref().map_or(0, Memory::reserve) + self.kept_for_proof();
        self.available()
            .is_none_or(|a| a >= bytes.saturating_add(reserve))
            && (bytes == 0
                || self
                    .gpu
                    .room_source()
                    .is_none_or(|s| takes(&s.room(), bytes)))
    }

    /// Bytes a prompt that ends at `end` takes before its tokens: the buffers that went back and
    /// come again, what others grow by with the context, and pages of the draft block's window.
    fn bytes_to_read(&self, end: u64) -> u64 {
        self.released_bytes() + self.class_growth(end) + self.window_bytes(Some(end))
    }

    /// Bytes the buffers for reading grow by for a context that ends at `end`.
    fn class_growth(&self, end: u64) -> u64 {
        let Some(m) = &self.memory else { return 0 };
        let last = m.opts.classes[m.opts.classes.len() - 1];
        let class = m.opts.class(end).unwrap_or(last);
        let bytes = |c| crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, c);
        bytes(class.max(m.prefill)).saturating_sub(bytes(m.prefill))
    }

    /// Bytes of the segments the store that keeps a window still needs for one more
    /// conversation, or for a prompt that ends at `end`: what it holds, and beside that what
    /// [`VkBackend::have_draft_pages`] wants free for the last chunk.
    fn window_bytes(&self, end: Option<u64>) -> u64 {
        let Some((store, window)) = self.draft_store() else {
            return 0;
        };
        let page = u64::from(self.opts.page_tokens);
        let pages = |tokens: u64| (tokens.div_ceil(page) as usize).min(window);
        let held = end.map_or(window, pages);
        let chunk = end.map_or(0, |end| pages(end.min(self.opts.prefill_chunk.into())));
        let need = (held + chunk + self.spare_pages(1)).saturating_sub(store.free_pages());
        need.div_ceil(self.segment_pages()) as u64 * self.draft_segment_bytes()
    }

    /// Whether the buffers for a chain that ends `rows` tokens behind the longest conversation
    /// are there, or the machine has them.
    pub(super) fn chain_has_buffers(&self, rows: usize) -> bool {
        let longest = self.convs.values().map(|c| c.tokens.len()).max();
        let more = self.class_growth((longest.unwrap_or(0) + rows) as u64);
        more == 0 || self.machine_has(more)
    }

    /// Free pages go back to the machine if what a prompt that ends at `end` takes besides its
    /// tokens does not fit beside them. Nothing may be read or wait for a commit.
    pub(super) fn clear_for_reading(&mut self, end: u64) -> Result<()> {
        if self.memory.is_some() && !self.machine_has(self.bytes_to_read(end)) {
            self.give_back(0)?;
        }
        Ok(())
    }

    /// The largest number of tokens that could still be stored if the
    /// machine gave everything above its reserve; with `reading` those of a prompt that ends
    /// there, whose buffers come first.
    pub(super) fn tokens_left(&self, reading: Option<u64>) -> u64 {
        let Some(m) = &self.memory else {
            return u64::MAX;
        };
        let page = u64::from(self.opts.page_tokens);
        let total = m.opts.pages(self.opts.page_tokens) / m.opts.segment_pages;
        let more = u64::from(total).saturating_sub(m.segments.len() as u64);
        // A prompt beyond the proven length is read after the proof, whose memory it then uses.
        let kept = match (reading, self.proven()) {
            (Some(end), Some(proven)) if end > proven => 0,
            _ => self.kept_for_proof(),
        };
        let spare = self
            .available()
            .map_or(u64::MAX, |a| a.saturating_sub(m.reserve() + kept));
        let first = reading.map_or_else(|| self.window_bytes(None), |end| self.bytes_to_read(end));
        let more = more.min(
            (spare.saturating_sub(first))
                .checked_div(m.segment_bytes)
                .unwrap_or(more),
        );
        // Where the machine has too little, segments without a conversation go back first
        // ([`VkBackend::clear_for_reading`]).
        let back = (first.saturating_sub(spare)).div_ceil(m.segment_bytes.max(1));
        let n = u64::from(m.opts.segment_pages);
        // What a pass asks for besides its tokens ([`VkBackend::pages_for`]) is no room for
        // them: a request that is let in must be able to finish reading.
        let pages = (self.free_pages() as u64).saturating_sub(back.saturating_mul(n)) + more * n;
        pages.saturating_sub(self.spare_pages(1) as u64) * page
    }

    /// Starts the next segment if none is under way. `false`: the limit or
    /// the reserve of the machine forbids it.
    fn start_growth(&mut self) -> Result<bool> {
        let Some(m) = &self.memory else {
            return Ok(true);
        };
        if m.job.is_some() {
            return Ok(true);
        }
        let n = m.opts.segment_pages;
        let first = m.segments.len() as u32 * n;
        if first + n > m.opts.pages(self.opts.page_tokens) {
            return Ok(false);
        }
        let parts: Vec<SegmentPart> = self.stores().flat_map(|s| s.page_parts(first, n)).collect();
        let bytes = parts.iter().map(|p| p.bytes).sum();
        if !self.machine_has(bytes) {
            return Ok(false);
        }
        let t = self.gpu.growth_memory_type(bytes);
        self.gpu.set_segment_memory_type(t);
        let job = self.gpu.start_segment(&parts)?;
        if let Some(m) = &mut self.memory {
            m.segment_bytes = bytes;
            m.job = Some(job);
        }
        Ok(true)
    }

    /// Takes over a finished segment; with `wait` also one still under way.
    fn take_growth(&mut self, wait: bool) -> Result<bool> {
        let Some(m) = &mut self.memory else {
            return Ok(false);
        };
        if !m.job.as_ref().is_some_and(|j| wait || j.is_done()) {
            return Ok(false);
        }
        let Some(job) = m.job.take() else {
            return Ok(false);
        };
        let started = Instant::now();
        let id = match self.gpu.finish_segment(job) {
            Ok((id, _)) => id,
            // The driver refuses more memory: an answer, not a fault.
            Err(e) if e.is_memory_refused() => return Ok(false),
            Err(e) => return Err(e),
        };
        let us = started.elapsed().as_micros() as u64;
        let n = m.opts.segment_pages;
        let first = m.segments.len() as u32 * n;
        m.segments.push(id);
        m.state.grown += 1;
        m.state.longest_wait_us = m.state.longest_wait_us.max(us);
        for a in &mut self.attn {
            a.store.add_pages(first, n);
        }
        if let Some(m) = &mut self.mtp
            && m.store.window_pages().is_none()
        {
            m.store.add_pages(first, n);
        }
        self.report("grown");
        Ok(true)
    }

    /// Makes sure `pages` free pages exist in every store.
    pub(super) fn have_pages(&mut self, pages: usize) -> Result<bool> {
        if self.memory.is_none() {
            return Ok(true);
        }
        self.take_growth(false)?;
        while self.free_pages() < pages {
            if !self.start_growth()? || !self.take_growth(true)? {
                return Ok(false);
            }
        }
        self.have_draft_pages(pages)
    }

    /// See [`moe_core::Backend::dip_into_reserve`].
    pub(super) fn dip(&mut self, on: bool) -> bool {
        let changes = self.memory.as_mut().is_some_and(|m| {
            let changes = m.dipped != on && m.opts.host_floor < m.opts.host_reserve;
            m.dipped = on;
            changes
        });
        if changes && on {
            self.report("reserve opened");
        } else if changes {
            self.report("reserve closed");
        }
        changes
    }

    /// Whether conversations hold part of the reserve now.
    pub(super) fn below_reserve(&self) -> bool {
        self.memory
            .as_ref()
            .is_some_and(|m| m.dipped && self.available().is_some_and(|a| a < m.opts.host_reserve))
    }

    /// A quarter of what stays free for others is left ([`moe_core::Backend::memory_urgent`]).
    pub(super) fn is_urgent(&self) -> bool {
        let Some(m) = &self.memory else {
            return false;
        };
        self.available()
            .is_some_and(|a| a < m.opts.host_reserve / 4)
    }

    /// See [`moe_core::Backend::memory_stuck`]: from about 65,000 tokens on, because the prompt
    /// loses the chunk that is under way.
    pub(super) fn is_stuck(&self) -> bool {
        const SEGMENTS: usize = 4;
        self.memory.is_some()
            && self.reads_prompt()
            && !self.machine_has(0)
            && self.free_pages() >= SEGMENTS * self.segment_pages() + AHEAD_PAGES
    }

    /// See [`moe_core::Backend::return_memory`].
    pub(super) fn give_back_now(&mut self) -> Result<()> {
        if self.memory.is_none() || self.machine_has(0) {
            return Ok(());
        }
        self.give_back(AHEAD_PAGES)
    }

    /// Bytes the machine could give now.
    fn available(&self) -> Option<u64> {
        let Some(m) = &self.memory else {
            return host_available();
        };
        let Some(machine) = &m.opts.machine else {
            return host_available();
        };
        let draft = m.draft.len() as u64 * self.draft_segment_bytes();
        let reading = if machine.reading {
            self.reading_bytes()
        } else {
            0
        };
        let taken = m.segments.len() as u64 * m.segment_bytes + draft + reading;
        (machine.taken).store(taken, std::sync::atomic::Ordering::SeqCst);
        Some(machine.bytes().saturating_sub(taken))
    }

    /// Makes sure `n` recurrent states are free. `false`: the addresses are
    /// used up, or the machine has no memory for more.
    pub(super) fn have_states(&mut self, n: u32) -> Result<bool> {
        if self.memory.is_none() {
            return Ok(true);
        }
        while self.pool.free_slots() < n {
            let group = self.pool.group();
            let have = self.memory.as_ref().map_or(0, |m| m.states.len() as u32) * group;
            let part = self.pool.part(have, group);
            if have + group > self.pool.slots() || !self.machine_has(part.bytes) {
                return Ok(false);
            }
            // One segment at a time.
            self.take_growth(true)?;
            let t = self.gpu.growth_memory_type(part.bytes);
            self.gpu.set_segment_memory_type(t);
            let job = self.gpu.start_segment(&[part])?;
            let id = match self.gpu.finish_segment(job) {
                Ok((id, _)) => id,
                Err(e) if e.is_memory_refused() => return Ok(false),
                Err(e) => return Err(e),
            };
            if let Some(m) = &mut self.memory {
                m.states.push(id);
            }
            self.pool.add_slots(have, group);
        }
        Ok(true)
    }

    /// A free recurrent state, with memory taken for it if needed.
    pub(super) fn take_state(&mut self) -> Result<u32> {
        if self.pool.free_slots() == 0 && !self.have_states(1)? {
            return Err(Error::NoRoom("no recurrent state is free".into()));
        }
        self.pool.alloc()
    }

    /// Recurrent states that are free or could get memory by address.
    pub(super) fn states_left(&self) -> u32 {
        match &self.memory {
            Some(m) => {
                let have = m.states.len() as u32 * self.pool.group();
                self.pool.free_slots() + self.pool.slots() - have
            }
            None => self.pool.free_slots(),
        }
    }

    fn working_states(&self) -> u32 {
        working_states(&self.opts)
    }

    /// Checkpoints that fit beside the open conversations.
    pub(super) fn checkpoints_by_address(&self) -> usize {
        self.pool
            .slots()
            .saturating_sub(self.working_states() + self.convs.len() as u32) as usize
    }

    /// Room for one pass or chunk that adds `tokens`: pages and states.
    pub(super) fn have_room(&mut self, tokens: u64) -> Result<bool> {
        if self.memory.is_none() {
            return Ok(true);
        }
        self.reclaim();
        // A pass that ran ahead has its states already: it is the next one, or makes way for it.
        let states = self.working_states().saturating_sub(self.states_ahead());
        Ok(self.have_pages(self.pages_for(tokens))? && self.have_states(states)?)
    }

    /// Gives the buffers for reading prompts back if nothing is being read.
    /// `true`: there were some. Never touches a conversation.
    pub(super) fn spare_prefill(&mut self) -> Result<bool> {
        if self.reads_prompt() || self.pending.is_some() || self.memory.is_none() {
            return Ok(false);
        }
        let held = self.prefill.is_some() || self.resident.is_some();
        self.release_prefill()?;
        Ok(held)
    }

    /// Pages `tokens` more tokens may need, spread over the open
    /// conversations (each may begin a page and copy a shared one).
    pub(super) fn pages_for(&self, tokens: u64) -> usize {
        tokens.div_ceil(u64::from(self.opts.page_tokens)) as usize + self.spare_pages(0)
    }

    /// Pages beyond those of its tokens a pass may need: a begun page and the copy of a shared
    /// one for every conversation in it. `more`: conversations about to be opened.
    fn spare_pages(&self, more: usize) -> usize {
        2 * (self.convs.len() + more).clamp(1, super::MAX_STAGE as usize)
    }

    /// Bytes of the buffers for reading prompts that [`Machine::with_reading`] counts.
    fn reading_bytes(&self) -> u64 {
        let Some(m) = &self.memory else { return 0 };
        let bytes = |c| crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, c);
        // The class says it also while a step has the path in its hands.
        let grown = bytes(m.prefill).saturating_sub(bytes(m.opts.classes[0]));
        let resident = if self.resident.is_some() {
            super::prefill_glue::prefill_bytes(&self.model.desc, &self.opts, m.opts.classes[0])
        } else {
            0
        };
        grown + resident
    }

    /// Bytes the next prompt takes to build its buffers again.
    fn released_bytes(&self) -> u64 {
        if !self.opts.prefill.pdense_resident || self.resident.is_some() {
            return 0;
        }
        // Without growing memory too: other switches drop the copies ([`VkBackend::drop_prompt_path`]),
        // and [`VkBackend::restore_prefill`] makes them again only if this says so.
        let first = |m: &Memory| m.opts.classes[0];
        let context = self.memory.as_ref().map_or(self.opts.max_context, first);
        super::prefill_glue::prefill_bytes(&self.model.desc, &self.opts, context)
    }

    /// Whether idle time gives the buffers for reading prompts back
    /// ([`GrowOptions::idle_release`]).
    pub fn releases_prefill(&self) -> bool {
        self.memory
            .as_ref()
            .is_some_and(|m| m.opts.idle_release.is_some())
    }

    /// Gives all buffers for reading prompts back to the machine. They are
    /// computed from the weights again when the next prompt comes
    /// ([`VkBackend::restore_prefill`]). Does nothing while a pass or a
    /// prompt is under way.
    pub fn release_prefill(&mut self) -> Result<()> {
        if self.pending.is_some() || self.reads_prompt() || self.memory.is_none() {
            return Ok(());
        }
        self.flush_commits()?;
        let held = self.prefill.is_some() || self.resident.is_some();
        if let Some(pf) = self.prefill.take() {
            if let Some(m) = &mut self.memory {
                m.learned = Some(pf.learned());
                m.prefill = m.opts.classes[0];
            }
            pf.free(&mut self.gpu);
        }
        if let Some(r) = self.resident.take() {
            r.free(&mut self.gpu);
        }
        if held {
            self.report("prefill released");
        }
        Ok(())
    }

    /// The copies of the weights a released prefill path needs, if the
    /// machine has room for them and the work buffers.
    pub(super) fn restore_prefill(&mut self) -> Result<()> {
        let bytes = self.released_bytes();
        if bytes == 0 {
            return Ok(());
        }
        if !self.machine_has(bytes) {
            return Err(Error::NoRoom(format!(
                "reading a prompt needs {} MiB of work memory, more than this machine can spare now",
                bytes >> 20
            )));
        }
        if self.opts.prompt_original {
            return Err(Error::Plan(
                "the original weights for prompts were given back".into(),
            ));
        }
        self.resident = Some(crate::prefill::f16::resident::Cache::build(
            &mut self.gpu,
            &self.model,
            &mut self.kernels,
            self.opts.prefill.pdense_blocks,
        )?);
        self.report("prefill restored");
        Ok(())
    }

    /// What was learned before the buffers went, once.
    pub(super) fn take_learned(&mut self) -> Option<crate::prefill::run::Learned> {
        self.memory.as_mut().and_then(|m| m.learned.take())
    }

    /// Upkeep between passes. Returns whether the machine is short: then
    /// idle conversations should go.
    pub(super) fn tend(&mut self, idle: bool) -> Result<bool> {
        if self.memory.is_none() {
            return Ok(false);
        }
        self.take_growth(false)?;
        if let Some(m) = &mut self.memory {
            if idle {
                let since = *m.idle_since.get_or_insert_with(Instant::now);
                if m.opts.idle_release.is_some_and(|t| since.elapsed() >= t) {
                    self.release_prefill()?;
                }
            } else {
                m.idle_since = None;
            }
        }
        let free = self.free_pages();
        if free < AHEAD_PAGES && !idle && self.start_growth()? {
            // Between two passes: taking memory can hold up the driver, and
            // that must not count against the limit of a submission.
            self.take_growth(true)?;
        }
        let Some(m) = &mut self.memory else {
            return Ok(false);
        };
        if m.looked.is_some_and(|t| t.elapsed() < LOOK_EVERY) {
            return Ok(false);
        }
        m.looked = Some(Instant::now());
        if let Some(machine) = &m.opts.machine {
            let one = std::sync::atomic::Ordering::SeqCst;
            machine.looks.fetch_add(1, one);
        }
        if self.memory.as_ref().is_some_and(|m| m.dipped) && !self.below_reserve() {
            self.dip(false);
        }
        let short = !self.machine_has(0);
        if short || (idle && free >= 2 * self.segment_pages()) {
            // Writing goes on with a few pages; an idle server keeps none
            // when the machine is short.
            let keep = match (short, idle) {
                (true, true) => 0,
                (true, false) => AHEAD_PAGES,
                _ => self.segment_pages(),
            };
            self.give_back(keep)?;
        }
        // What went back just now may have been enough.
        Ok(short && !self.machine_has(0))
    }

    fn segment_pages(&self) -> usize {
        self.memory
            .as_ref()
            .map_or(1, |m| m.opts.segment_pages as usize)
    }

    /// Gives segments back until at most `keep` free pages plus less than a
    /// segment are left, moving pages down where the end is in use.
    pub fn give_back(&mut self, keep: usize) -> Result<()> {
        if self.pending.is_some() || self.reads_prompt() {
            return Ok(());
        }
        self.flush_commits()?;
        while self.take_growth(true)? {}
        let n = self.segment_pages();
        while self.free_pages() >= keep + n {
            let Some(m) = &self.memory else { return Ok(()) };
            let Some(last) = m.segments.len().checked_sub(1) else {
                return Ok(());
            };
            let first = last as u32 * n as u32;
            // The rows of a pass that ran ahead are laid out for the pages as they are.
            self.discard()?;
            let VkBackend { gpu, attn, mtp, .. } = self;
            let stores = attn
                .iter_mut()
                .map(|a| &mut a.store)
                .chain(mtp.as_mut().map(|m| &mut m.store))
                .filter(|s| s.window_pages().is_none());
            for s in stores {
                empty_end(gpu, s, first, n as u32)?;
            }
            if let Some(m) = &mut self.memory
                && let Some(id) = m.segments.pop()
            {
                m.state.returned += 1;
                self.gpu.drop_segment(id)?;
                self.report("returned");
            }
        }
        self.give_back_draft(keep)?;
        // Recurrent states at the end, but for one group.
        let group = self.pool.group();
        while let Some(m) = &self.memory
            && m.states.len() > 1
            && group > 0
            && self.pool.free_slots() >= group + self.working_states()
        {
            let last = m.states.len() as u32 - 1;
            if !self.pool.remove_slots(last * group, group) {
                break;
            }
            if let Some(id) = self.memory.as_mut().and_then(|m| m.states.pop()) {
                self.gpu.drop_segment(id)?;
            }
        }
        // The buffers of a long prefill go with the memory of the long
        // conversation.
        let longest = self
            .convs
            .values()
            .map(|c| c.tokens.len())
            .max()
            .unwrap_or(0);
        if let Some(c) = self
            .memory
            .as_ref()
            .and_then(|m| m.opts.class(longest as u64))
            && self.memory.as_ref().is_some_and(|m| c < m.prefill)
        {
            self.set_prefill_class(c)?;
        }
        Ok(())
    }

    /// How many conversations of `tokens` tokens fit at the same time into the memory that is
    /// free now, above the reserve, and how long `users` of them can be. `None`: the memory
    /// does not grow, or the machine does not say what is free.
    pub fn conversation_room(&self, users: u32, tokens: u32) -> Option<ConversationRoom> {
        let m = self.memory.as_ref()?;
        // Free memory, and what the stores hold without a conversation.
        let page = u64::from(self.opts.page_tokens);
        let page_bytes = m.segment_bytes / u64::from(m.opts.segment_pages);
        let spare =
            self.available()?.saturating_sub(m.reserve()) + self.free_pages() as u64 * page_bytes;
        let addresses = u64::from(m.opts.pages(self.opts.page_tokens));
        let bytes = |c| crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, c);
        let fit = |tokens: u64| {
            // The buffers for reading are there once, whoever reads.
            let class = m.opts.class(tokens).unwrap_or(tokens as u32);
            let once = bytes(class).saturating_sub(bytes(m.prefill));
            // A page that is begun, and one to copy it to.
            let pages = tokens.div_ceil(page) + 2;
            let window = self.draft_store().map_or(0, |(_, window)| {
                pages.min(window as u64) * self.draft_segment_bytes()
                    / u64::from(m.opts.segment_pages)
            });
            let each = pages * page_bytes + window + STATES_EACH * self.pool.slot_bytes();
            (spare.saturating_sub(once) / each.max(1)).min(addresses / pages)
        };
        let users = u64::from(users.max(1));
        let longest = u64::from(tokens);
        let tokens_each = if fit(longest) >= users {
            longest
        } else {
            // The longest whole thousand that fits; more tokens never fit more often.
            let (mut yes, mut no) = (0, longest.div_ceil(1000));
            while yes + 1 < no {
                let middle = (yes + no) / 2;
                if fit(middle * 1000) >= users {
                    yes = middle;
                } else {
                    no = middle;
                }
            }
            yes * 1000
        };
        Some(ConversationRoom {
            conversations: fit(longest),
            tokens_each,
        })
    }

    /// Bytes of one more token of a conversation in all stores. `None`: the memory does not grow.
    pub fn conversation_bytes_per_token(&self) -> Option<u64> {
        let m = self.memory.as_ref()?;
        let tokens = u64::from(m.opts.segment_pages) * u64::from(self.opts.page_tokens);
        Some(m.segment_bytes.div_ceil(tokens))
    }

    /// An answer instead of buffers the machine has no room for.
    fn class_has_room(&self, class: u32) -> Result<()> {
        let bytes = |c| crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, c);
        let now = self.memory.as_ref().map_or(class, |m| m.prefill);
        let more = bytes(class).saturating_sub(bytes(now));
        if more > 0 && !self.machine_has(more) {
            return Err(Error::NoRoom(format!(
                "a context of {class} tokens needs {} MiB more work memory than this machine can spare",
                more >> 20
            )));
        }
        Ok(())
    }

    /// Sizes the prefill buffers for a prompt that ends at `end` tokens.
    pub(super) fn prefill_reach(&mut self, end: u64) -> Result<()> {
        let Some(m) = &self.memory else {
            return Ok(());
        };
        let class = m
            .opts
            .class(end)
            .ok_or_else(|| Error::Range(format!("{end} tokens exceed the longest context")))?;
        if class <= m.prefill {
            return Ok(());
        }
        if self.class_has_room(class).is_err() {
            // Pages of closed conversations are kept for the next ones; here they are needed.
            self.give_back(0)?;
        }
        self.class_has_room(class)?;
        self.set_prefill_class(class)
    }

    /// The context classes after the first, whose prefill kernels a warm-up
    /// must use once ([`VkBackend::warm_prefill_class`]).
    pub fn further_classes(&self) -> Vec<u32> {
        self.memory
            .as_ref()
            .map_or(Vec::new(), |m| m.opts.classes[1..].to_vec())
    }

    /// Sizes the prefill buffers for `class` whatever the next prompt needs.
    pub fn warm_prefill_class(&mut self, class: u32) -> Result<()> {
        self.ensure_prefill()?;
        self.class_has_room(class)?;
        self.set_prefill_class(class)?;
        if let Some(pf) = &mut self.prefill {
            pf.rehearse_long(true);
        }
        Ok(())
    }

    /// Back to the class the open conversations need.
    pub fn end_warm_classes(&mut self) -> Result<()> {
        if let Some(pf) = &mut self.prefill {
            pf.rehearse_long(false);
        }
        self.give_back(self.segment_pages())?;
        // A long conversation may be here already, back from disk. The kernels of its class
        // wait for the end of their proof all the same, and short prompts are read meanwhile.
        if self.proves_later()
            && let Some(first) = self.memory.as_ref().map(|m| m.opts.classes[0])
        {
            self.set_prefill_class(first)?;
        }
        Ok(())
    }

    /// Memory the prompts of [`VkBackend::warm_prefill_class`] take at most: the buffers of the
    /// longest class, and a conversation of one chunk and a short prompt.
    pub(super) fn proof_bytes(&self) -> u64 {
        let Some(m) = &self.memory else {
            return 0;
        };
        let bytes = |c| crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, c);
        let classes = &m.opts.classes;
        let buffers = bytes(classes[classes.len() - 1]).saturating_sub(bytes(classes[0]));
        let tokens = u64::from(self.opts.prefill_chunk) + 1024;
        let pages = self.pages_for(tokens) as u64;
        // Its states may begin a group.
        let states = u64::from(self.pool.group()) * self.pool.slot_bytes();
        let segments = pages.div_ceil(u64::from(m.opts.segment_pages));
        buffers + segments * (m.segment_bytes + self.draft_segment_bytes()) + states
    }

    /// The memory this backend was told the machine has ([`GrowOptions::machine`]).
    pub fn machine(&self) -> Option<Machine> {
        self.memory.as_ref()?.opts.machine.clone()
    }

    /// Whether the machine has the memory a later proof takes ([`VkBackend::prove_later`]).
    ///
    /// # Errors
    /// [`Error::NoRoom`] with what is missing.
    pub fn room_for_proof(&self) -> Result<()> {
        let need = self.proof_bytes() + self.released_bytes();
        // What is kept for it already is part of the need.
        if self.memory.is_none() || self.machine_has(need.saturating_sub(self.kept_for_proof())) {
            return Ok(());
        }
        Err(Error::NoRoom(format!(
            "proving longer conversations needs {} MiB, more than this machine can spare now",
            need >> 20
        )))
    }

    fn set_prefill_class(&mut self, class: u32) -> Result<()> {
        if let Some(pf) = &mut self.prefill {
            let class = class.max(pf.options().max_rows);
            let extra = crate::prefill::run::context_bytes(&self.model, &self.opts.prefill, class);
            let before = self
                .gpu
                .growth_memory_type(extra)
                .map(|t| self.gpu.set_memory_type(t));
            let r = pf.set_context(&mut self.gpu, class);
            if let Some(t) = before {
                self.gpu.set_memory_type(t);
            }
            if let Err(e) = r {
                // Some buffers are gone: the next prompt builds the path anew.
                if let Some(pf) = self.prefill.take() {
                    pf.free(&mut self.gpu);
                }
                return Err(e);
            }
        }
        if let Some(m) = &mut self.memory {
            m.prefill = class;
        }
        Ok(())
    }

    /// Records the write path for passes over these conversations: up at
    /// once, down only when half of the lower class suffices.
    pub(super) fn set_write_reach(&mut self, conversations: &[u64], rows: usize) {
        let Some(m) = &self.memory else {
            return;
        };
        let page = u64::from(self.opts.page_tokens);
        let mut seen: Vec<u64> = conversations.to_vec();
        seen.sort_unstable();
        seen.dedup();
        let pages: u64 = seen
            .iter()
            .filter_map(|c| self.convs.get(c))
            .map(|c| (c.tokens.len() + rows).div_ceil(page as usize) as u64)
            .sum();
        let up = m.opts.reach(pages * page);
        let down = m.opts.reach(2 * pages * page);
        let class = if up > m.reach { up } else { m.reach.min(down) };
        if class != m.reach {
            self.apply_reach(class);
        }
    }

    /// Pages and programs for `rows` draft rows of a conversation.
    pub(super) fn room_for_draft(&mut self, conversation: u64, rows: usize) -> Result<()> {
        self.room_for_drafts(&[conversation], rows)
    }

    /// The same for `rows` draft rows of each of these conversations in one step.
    pub(super) fn room_for_drafts(&mut self, conversations: &[u64], rows: usize) -> Result<()> {
        if self.memory.is_none() {
            return Ok(());
        }
        // A draft follows a pass over perhaps more conversations: only up.
        let page = self.opts.page_tokens as usize;
        let len = |c| self.convs.get(c).map_or(0, |c| c.tokens.len());
        let pages = conversations.iter().map(|c| (len(c) + rows).div_ceil(page));
        let need = pages.sum::<usize>() * page;
        if let Some(c) = self
            .memory
            .as_ref()
            .map(|m| m.opts.reach(need as u64).max(m.reach))
            && self.memory.as_ref().is_some_and(|m| c > m.reach)
        {
            self.apply_reach(c);
        }
        if self.have_pages(self.pages_for((rows * conversations.len()) as u64))? {
            Ok(())
        } else {
            Err(Error::NoRoom("a draft needs a new page".into()))
        }
    }

    pub(super) fn apply_reach(&mut self, class: u32) {
        let pages = class.div_ceil(self.opts.page_tokens) + 2 * super::MAX_STAGE;
        if let Some(m) = &mut self.memory {
            m.reach = class;
        }
        for a in &mut self.attn {
            a.op.set_reach(Some(pages));
        }
        if let Some(m) = &mut self.mtp {
            m.op.attention_mut().set_reach(Some(pages));
        }
    }
}

/// Moves every used page of `first..first + n` down and takes the range out
/// of the store. The caller made sure that enough pages are free.
fn empty_end(gpu: &mut Gpu, store: &mut KvStore, first: u32, n: u32) -> Result<()> {
    let mut cmds: Vec<Cmd> = Vec::new();
    let mut bytes = 0;
    for (from, to) in store.plan_moves(first, n)? {
        for (a, b) in store
            .page_parts(from, 1)
            .into_iter()
            .zip(store.page_parts(to, 1))
        {
            bytes += a.bytes;
            cmds.push(Cmd::Copy {
                src: a.buffer,
                src_offset: a.offset,
                dst: b.buffer,
                dst_offset: b.offset,
                bytes: a.bytes,
            });
        }
        if bytes >= MOVE_BYTES {
            gpu.run_once(&[std::mem::take(&mut cmds)])?;
            bytes = 0;
        }
    }
    if !cmds.is_empty() {
        gpu.run_once(&[cmds])?;
    }
    if store.remove_pages(first, n) {
        Ok(())
    } else {
        Err(Error::Plan("store: the end is still in use".into()))
    }
}

/// Bytes a backend with growing memory takes for its stores until the warm-up is over: a
/// conversation of the first class stays open beside a prompt of a chunk, or beside a copy for
/// every user that shares no page with it; and every conversation of a pass may begin a page and
/// copy one.
pub(super) fn first_bytes(opts: &VkOptions, per_page: u64, stores: u64) -> Option<u64> {
    let g = opts.grow.as_ref()?;
    let pages = |tokens: u32| u64::from(tokens.div_ceil(opts.page_tokens.max(1)));
    let long = pages(g.classes.first().copied().unwrap_or(0));
    let prompt = pages(super::prefill_rows(opts));
    let begun = 3 * u64::from(super::MAX_STAGE);
    let copies = match opts.users {
        0 | 1 => 0,
        users => u64::from(users) * long,
    };
    let all =
        (long + prompt.max(copies) + begun).next_multiple_of(u64::from(g.segment_pages.max(1)));
    // Two pages of every store are for copies.
    Some(stores * per_page * (all + 2))
}

/// Recurrent states with memory when the warm-up is over: those a pass has to find free, those
/// of a prompt with its checkpoints, and one for every conversation of a pass.
pub(super) fn first_states(opts: &VkOptions) -> u32 {
    (working_states(opts) + STATES_EACH as u32 + super::MAX_STAGE).next_multiple_of(8)
}

/// States a write pass and a prompt take besides those of conversations
/// and checkpoints.
fn working_states(opts: &VkOptions) -> u32 {
    opts.max_pass_rows.max(super::MAX_STAGE) + 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_and_limits() {
        let g = GrowOptions {
            tokens: 1 << 20,
            host_reserve: 0,
            host_floor: 0,
            classes: vec![24_576, 65_536, 1 << 20],
            segment_pages: 64,
            idle_release: None,
            draft_window: None,
            machine: None,
        };
        assert!(g.check().is_ok());
        assert_eq!(g.class(0), Some(24_576));
        assert_eq!(g.class(24_577), Some(65_536));
        assert_eq!(
            [0, 24_577, 100_000, 1 << 20].map(|n| g.reach(n)),
            [24_576, 49_152, 196_608, 1 << 20]
        );
        assert_eq!(g.class((1 << 20) + 1), None);
        assert_eq!(g.pages(256) % 64, 0);
        assert!(u64::from(g.pages(256)) * 256 > 1 << 20);
        for classes in [vec![], vec![5, 5], vec![2 << 20]] {
            assert!(
                GrowOptions {
                    classes,
                    ..g.clone()
                }
                .check()
                .is_err()
            );
        }
    }

    #[test]
    fn growth_stops_before_the_driver_runs_out() {
        let gib = 1u64 << 30;
        let room = |fixed, mapped| Room {
            host: None,
            mapped: Some(mapped),
            fixed: Some(fixed),
        };
        assert!(takes(&room(gib / 2, 38 * gib), gib / 2));
        assert!(!takes(&room(gib / 2, 4 * gib), gib / 2), "shared memory");
        assert!(!takes(&room(32 << 20, 38 * gib), gib / 2), "page tables");
        assert!(takes(&Room::default(), gib), "nothing reported");
    }

    #[test]
    fn fewer_bytes_per_token_are_more_tokens() {
        use crate::kvstore::StorePrecision;
        let most =
            StorePrecision::NAMES.map(|n| most_tokens(StorePrecision::from_name(n).unwrap(), 256));
        assert_eq!(most, [1_572_864, 3_145_728, 6_094_848]);
        // Eight conversations of half a million tokens have addresses with `fp8`.
        assert!(most[2] > 8 * 524_288);
    }

    #[test]
    fn available_memory_is_read() {
        let t = "MemTotal: 5 kB\nMemAvailable:   105541464 kB\n";
        assert_eq!(crate::headroom::for_buffers(t), Some(105_541_464 * 1024));
        let kept = "MemAvailable: 100 kB\nGPUActive: 7 kB\nGPUReclaim:   28 kB\n";
        assert_eq!(crate::headroom::for_buffers(kept), Some(128 * 1024));
        assert_eq!(crate::headroom::for_buffers("MemFree: 1 kB\n"), None);
        assert_eq!(crate::headroom::for_buffers("MemAvailable: x kB\n"), None);
    }
}
