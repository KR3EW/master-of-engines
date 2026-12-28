//! Page tables made while the device computes (`write.fast.ahead` = `tables`).
//!
//! The host writes the tables of every attention layer in front of a pass, and the device waits
//! for it. Most of them are known earlier: a pass of three rows ends with one, two or three of
//! them accepted, and either way the next step reads the same pages. So the tables of these steps
//! are made while the thread would wait for the fence.
//!
//! Nothing here is a guess that has to come true. Tables are kept with everything they depend on:
//! the layout of the pass with all its pages, and the sources of the recorded stages. A pass takes
//! them only if both are equal to its own, else it makes them as ever. Only making them moves;
//! the words go to the device where they always did, behind the fence.

use super::tiles::{PageTables, page_tables, tables_from};
use super::{AttnLayout, AttnSources};
use crate::device::Gpu;
use crate::error::Result;
use crate::kvstore::{KvStore, PassLayout};
use std::time::Instant;

/// A step that may come next: one conversation with `committed` rows and a chain of `rows`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Next {
    pub(crate) conversation: u64,
    pub(crate) committed: u32,
    pub(crate) rows: u32,
}

/// The tables made ahead for one store.
#[derive(Debug, Clone, Default)]
pub(crate) struct Early {
    made: Vec<(PassLayout, AttnSources, PageTables)>,
    /// Passes that found their tables here, and those that did not, since the switch is on.
    pub(crate) used: u64,
    pub(crate) late: u64,
    pub(crate) on: bool,
}

impl Early {
    pub(crate) fn clear(&mut self) {
        self.made.clear();
    }

    /// Puts the tables of one step under the name of another, for the test of the check.
    #[cfg(test)]
    pub(super) fn swap(&mut self, a: usize, b: usize) {
        let (x, y) = (self.made[a].2.clone(), self.made[b].2.clone());
        (self.made[a].2, self.made[b].2) = (y, x);
    }

    #[cfg(test)]
    pub(super) fn tables(&self) -> Vec<(&PassLayout, &PageTables)> {
        self.made.iter().map(|(p, _, t)| (p, t)).collect()
    }
}

/// The tables of `next`, for a store without coarse copies.
pub(super) fn tables(
    l: &AttnLayout,
    store: &mut KvStore,
    next: Next,
    src: &AttnSources,
) -> Option<PageTables> {
    if src.buffers != store.buffers() || store.has_coarse() {
        return None;
    }
    let pass = store.chain_layout(next.conversation, next.committed, next.rows)?;
    tables_from(l, None, store, &pass, src, None).ok()
}

/// Makes the tables of `next` for stages with the sources `src`, unless they are there.
pub(super) fn make(l: &AttnLayout, store: &mut KvStore, next: Next, src: &AttnSources) {
    let Some(pass) = store.chain_layout(next.conversation, next.committed, next.rows) else {
        return;
    };
    let there = |(p, s, _): &(PassLayout, AttnSources, PageTables)| *p == pass && s == src;
    if store.early.made.iter().any(there) {
        return;
    }
    // A step that cannot be says so when it is asked for.
    if let Ok(tables) = tables_from(l, None, store, &pass, src, None) {
        store.early.made.push((pass, src.clone(), tables));
    }
}

/// The tables of `pass`: those made ahead if they are for exactly this pass, else new ones.
pub(super) fn take(
    l: &AttnLayout,
    gpu: &Gpu,
    store: &mut KvStore,
    pass: &PassLayout,
    src: &AttnSources,
) -> Result<PageTables> {
    if !store.early.on {
        return page_tables(l, gpu, store, pass, src);
    }
    let from = store.coarse_begin();
    let sieved = from.is_some_and(|from| pass.groups.iter().any(|g| g.committed >= from));
    let at = (store.early.made.iter()).position(|(p, s, _)| p == pass && s == src);
    if let Some(at) = at.filter(|_| !sieved) {
        let (_, _, tables) = store.early.made.swap_remove(at);
        store.early.used += 1;
        #[cfg(debug_assertions)]
        assert_eq!(
            tables,
            tables_from(l, Some(gpu), store, pass, src, from)?,
            "tables made ahead"
        );
        return Ok(tables);
    }
    store.early.late += 1;
    tables_from(l, Some(gpu), store, pass, src, from)
}

/// The end of the time for work ahead.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Until(Instant);

impl Until {
    /// Shorter than the shortest draft, so the thread waits before the device is done.
    const TIME: std::time::Duration = std::time::Duration::from_micros(300);

    pub(crate) fn soon() -> Until {
        Until(Instant::now() + Self::TIME)
    }

    pub(crate) fn over(self) -> bool {
        Instant::now() >= self.0
    }
}
