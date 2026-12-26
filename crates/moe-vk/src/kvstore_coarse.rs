//! Coarse copies of the indexer keys of full pages, for the sieve of the write path
//! ([`crate::attn::sieve`]). A child module of the store (it reaches the page table).
//!
//! * A page has its copy at the same place of a third pool. Only **full** pages get one: they
//!   are never written again, so nothing has to be done when a token is appended.
//! * Every page has a stamp that changes whenever its content may ([`KvStore::touch`]): when it
//!   is handed out, appended to or moved to. A copy counts only with the stamp it was made from,
//!   and only after the pass that made it has succeeded.
//!
//! **Whoever writes keys into a page calls [`KvStore::touch`] for it, before the next pass is
//! planned.** Pages from the free list are touched when they are handed out. A write that forgets
//! it is found where debug assertions are on, as in every test: the keys of a page are compared
//! with those its copy was made from ([`KvStore::check_copied`]), and the pass fails.

use super::{KvStore, PageId, StorePrecision};
use crate::device::{BufferId, Gpu};
use crate::error::{Error, Result};

/// Words of the copy of one key: 128 codes of 8 bits, the scale and the bound of the error.
pub const COARSE_WORDS: u32 = 34;

/// Passes without the sieve after one in which it read more than it saved.
const PAUSE: u32 = 256;

/// The copies of a store.
#[derive(Debug, Clone)]
pub(super) struct Coarse {
    pub(super) bufs: Vec<BufferId>,
    /// One word: the largest norm of a key seen so far. It only chooses the width of the bins.
    pub(super) state: BufferId,
    stamp: Vec<u32>,
    made: Vec<u32>,
    under_way: Vec<(PageId, u32)>,
    /// Only with debug assertions: the keys a copy was made from, as a number.
    keys: std::collections::HashMap<PageId, u64>,
    from: u32,
    pause: u32,
    /// Whether passes read them ([`KvStore::use_coarse`]).
    used: bool,
}

impl Coarse {
    pub(super) fn buffers(&self) -> impl Iterator<Item = BufferId> + '_ {
        self.bufs.iter().copied().chain([self.state])
    }
}

impl KvStore {
    /// Bytes of the coarse copy of a page.
    pub fn coarse_page_bytes(page_tokens: u32) -> u64 {
        u64::from(page_tokens) * u64::from(COARSE_WORDS) * 4
    }

    /// Keeps coarse copies from now on, for rows with at least `from` tokens. Only for a store
    /// without pages, of keys the sieve is made for.
    pub fn keep_coarse(&mut self, gpu: &mut Gpu, from: u32) -> Result<()> {
        let s = self.shape;
        if s.precision != StorePrecision::F32 || s.idx_dim != 128 || s.page_tokens != 256 {
            return Err(Error::Plan("store: no coarse copies of such keys".into()));
        }
        if !self.convs.is_empty() || !self.kv_bufs.is_empty() && !self.virtual_pools {
            return Err(Error::Plan("store: coarse copies come first".into()));
        }
        let state = gpu.create_buffer(16)?;
        self.coarse = Some(Coarse {
            bufs: Vec::new(),
            state,
            stamp: vec![1; self.refs.len()],
            made: vec![0; self.refs.len()],
            under_way: Vec::new(),
            keys: Default::default(),
            from,
            pause: 0,
            used: true,
        });
        if self.virtual_pools {
            self.add_coarse_pool(gpu)?;
        }
        Ok(())
    }

    /// The pool buffer of the copies for the pool buffer that came last.
    pub(super) fn add_coarse_pool(&mut self, gpu: &mut Gpu) -> Result<()> {
        let bytes = u64::from(self.shape.pages_per_buffer)
            * Self::coarse_page_bytes(self.shape.page_tokens);
        let pages = self.refs.len();
        let Some(c) = &mut self.coarse else {
            return Ok(());
        };
        c.bufs.push(if self.virtual_pools {
            gpu.create_sparse_buffer(bytes)?.0
        } else {
            gpu.create_buffer_uninit(bytes)?
        });
        c.stamp.resize(pages, 1);
        c.made.resize(pages, 0);
        Ok(())
    }

    /// The content of a page changes: its copy is worth nothing any more.
    pub(super) fn touch(&mut self, page: PageId) {
        if let Some(c) = &mut self.coarse {
            let s = &mut c.stamp[page as usize];
            // Zero is no stamp.
            *s = s.wrapping_add(1).max(1);
            if *s == 1 {
                c.made[page as usize] = 0;
            }
        }
    }

    /// Whether passes may read coarse copies.
    pub fn has_coarse(&self) -> bool {
        self.coarse.as_ref().is_some_and(|c| c.used)
    }

    /// Passes recorded from now on read the copies, or none of them. The copies stay, and what
    /// is written meanwhile makes them old as always. `false`: the store keeps none.
    pub fn use_coarse(&mut self, on: bool) -> bool {
        if let Some(c) = &mut self.coarse {
            c.used = on;
            c.pause = 0;
        }
        self.coarse.is_some()
    }

    /// Pool buffer `i` of the copies.
    pub fn coarse_buffer(&self, i: usize) -> Option<BufferId> {
        self.coarse.as_ref()?.bufs.get(i).copied()
    }

    /// The buffer with the largest norm.
    pub fn coarse_state(&self) -> Option<BufferId> {
        self.coarse.as_ref().map(|c| c.state)
    }

    /// Whether the copy of a page is that of its content.
    pub fn coarse_ready(&self, page: PageId) -> bool {
        self.coarse
            .as_ref()
            .is_some_and(|c| c.made[page as usize] == c.stamp[page as usize])
    }

    /// Begins to plan a pass: what an earlier one was to make and did not confirm is forgotten.
    /// Returns the length from which rows use the sieve, or nothing while it pauses.
    pub fn coarse_begin(&mut self) -> Option<u32> {
        let c = self.coarse.as_mut()?;
        c.under_way.clear();
        if !c.used {
            return None;
        }
        if c.pause > 0 {
            c.pause -= 1;
            return None;
        }
        Some(if crate::audit::in_warmup() {
            // The warm-up goes through every kernel, first alone, also with short prompts.
            0
        } else {
            c.from
        })
    }

    /// The pass that is planned makes the copy of `page`, which is full.
    pub fn coarse_making(&mut self, page: PageId) {
        if let Some(c) = &mut self.coarse {
            c.under_way.push((page, c.stamp[page as usize]));
        }
    }

    /// The pass has succeeded: its copies count. `coarse` keys were read as copies and `fine`
    /// of them once more, for all rows together; if that was hardly less than reading every key
    /// once, the sieve pauses.
    pub fn coarse_ran(&mut self, gpu: &Gpu, coarse: u64, fine: u64) -> Result<()> {
        let key = u64::from(self.shape.idx_row_words());
        if checks(gpu) {
            let made: Vec<PageId> = self
                .coarse
                .iter()
                .flat_map(|c| c.under_way.iter().map(|p| p.0))
                .collect();
            for page in made {
                let keys = self.keys_of(gpu, page)?;
                self.coarse.iter_mut().for_each(|c| {
                    c.keys.insert(page, keys);
                });
            }
        }
        let Some(c) = &mut self.coarse else {
            return Ok(());
        };
        for (page, stamp) in c.under_way.drain(..) {
            c.made[page as usize] = stamp;
        }
        let read = coarse * u64::from(COARSE_WORDS) + fine * key;
        if coarse > 0 && read * 10 >= coarse * key * 8 && !crate::audit::in_warmup() {
            c.pause = PAUSE;
        }
        Ok(())
    }

    /// The keys of a page as one number.
    fn keys_of(&self, gpu: &Gpu, page: PageId) -> Result<u64> {
        let (buffer, word) = self.idx_at(page, 0);
        let words = gpu.read_u32(buffer, word, self.shape.idx_page_words() as usize)?;
        let mix = |h: u64, w: &u32| (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3);
        Ok(words.iter().fold(0xcbf2_9ce4_8422_2325, mix))
    }

    /// With debug assertions: fails if the keys of a page are no longer those its copy was made
    /// from, although the copy still counts.
    pub fn check_copied(&self, gpu: &Gpu, page: PageId) -> Result<()> {
        let made = self.coarse.as_ref().and_then(|c| c.keys.get(&page));
        if checks(gpu) && made != Some(&self.keys_of(gpu, page)?) {
            return Err(Error::Plan(format!(
                "store: page {page} was written without `touch`, its coarse copy is old"
            )));
        }
        Ok(())
    }
}

fn checks(gpu: &Gpu) -> bool {
    cfg!(debug_assertions) && gpu.cache_walk().is_none() && !crate::null_driver::enabled()
}
