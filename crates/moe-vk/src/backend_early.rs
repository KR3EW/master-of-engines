//! Which steps may follow the one the device computes, and the page tables for them
//! ([`crate::attn::early`]).
//!
//! For one conversation only: with several, most steps begin with other rows than the last.

use super::*;
use crate::attn::early::{Next, Until};
use crate::pace::Mark;

/// Rows of a pass for which the steps behind it are looked at.
const ROWS: u32 = 4;

/// What the last calls say about the next one.
#[derive(Debug, Default)]
pub(super) struct Outlook {
    /// Steps of the last draft.
    pub(super) depth: usize,
    /// The last call before this one drafted.
    pub(super) drafted: bool,
    /// A draft came before the last pass, and the one behind it had as many steps.
    pub(super) steady: bool,
    /// A draft came before the last pass.
    after_draft: bool,
    /// The rows of the call are one pass.
    pub(super) whole: bool,
}

impl Outlook {
    /// The caller asks for a draft of `steps`.
    pub(super) fn draft_of(&mut self, steps: usize) {
        self.steady = self.after_draft && self.depth == steps;
        self.depth = steps;
    }
}

/// What a step reads while it makes tables: everything but the device.
pub(super) struct Ahead<'a> {
    pub(super) attn: &'a mut [AttnLayer],
    pub(super) mtp: Option<(&'a MtpOp, &'a mut KvStore)>,
    pub(super) programs: &'a HashMap<(u32, bool), PassProgram>,
}

impl Ahead<'_> {
    fn clear(&mut self) {
        for a in self.attn.iter_mut() {
            a.store.early.clear();
        }
        if let Some((_, store)) = &mut self.mtp {
            store.early.clear();
        }
    }

    /// The tables of a pass of `rows` rows after `more` more rows than the stores hold; the
    /// store of the draft block holds `spare` rows of a draft that will be dropped.
    fn pass(&mut self, conversation: u64, more: u32, rows: u32, spare: u32, until: Until) {
        let Some(prog) = (stage_for(rows).ok()).and_then(|s| self.programs.get(&(s, false))) else {
            return;
        };
        let next = |store: &KvStore, spare: u32| {
            let held = u32::try_from(store.rows(conversation)?).ok()?;
            Some(Next {
                conversation,
                committed: held.checked_sub(spare)? + more,
                rows,
            })
        };
        for (a, (src, _, _)) in self.attn.iter_mut().zip(&prog.attn) {
            if until.over() {
                return;
            }
            if let Some(next) = next(&a.store, 0) {
                a.op.foresee(&mut a.store, next, src);
            }
        }
        if let (Some((op, store)), Some(sec)) = (&mut self.mtp, &prog.mtp)
            && let Some(next) = next(store, spare)
        {
            op.attention().foresee(store, next, &sec.src);
        }
    }

    /// Behind a draft of `steps`: the pass that takes some of its tokens, most likely all.
    pub(super) fn behind_draft(&mut self, conversation: u64, steps: u32) {
        let until = Until::soon();
        self.clear();
        for rows in (1..=steps + 1).rev() {
            self.pass(conversation, 0, rows, steps, until);
        }
    }

    /// Behind a pass of `rows` rows, of which the first ones will be accepted: the draft with
    /// the steps `chain`, and passes of `then` rows.
    pub(super) fn behind_pass(
        &mut self,
        conversation: u64,
        rows: u32,
        chain: &[&AttnSources],
        then: &[u32],
    ) {
        let until = Until::soon();
        self.clear();
        for accepted in (1..=rows).rev() {
            if let Some((op, store)) = &mut self.mtp
                && let Some(held) = store.rows(conversation)
            {
                for (step, src) in (0u32..).zip(chain) {
                    let next = Next {
                        conversation,
                        committed: held as u32 + accepted + step,
                        rows: 1,
                    };
                    op.attention().foresee(store, next, src);
                }
            }
            for &rows in then {
                self.pass(conversation, accepted, rows, 0, until);
            }
        }
    }
}

/// The conversation of rows that are one chain.
pub(super) fn one_chain(rows: &[SubRow]) -> Option<(u64, u32)> {
    let first = rows.first()?;
    let chained = (0u32..)
        .zip(rows)
        .all(|(i, r)| r.conversation == first.conversation && r.parent == i.checked_sub(1));
    (chained && rows.len() <= ROWS as usize).then_some((first.conversation, rows.len() as u32))
}

impl VkBackend {
    /// The caller asks for a pass or a draft.
    pub(super) fn asked(&mut self, draft: bool) {
        self.gpu.pace.mark(Mark::Asked { draft });
    }

    /// It has what it asked for.
    pub(super) fn answered(&mut self, draft: bool) {
        if !draft {
            self.outlook.after_draft = self.outlook.drafted;
        }
        self.outlook.drafted = draft;
        self.gpu.pace.mark(Mark::Read);
    }

    /// Switches the tables made ahead on or off in every store.
    pub(super) fn select_tables_ahead(&mut self) {
        let on = self.kernels.fast.tables_ahead;
        let trunk = self.attn.iter_mut().map(|a| &mut a.store);
        for store in trunk.chain(self.mtp.as_mut().map(|m| &mut m.store)) {
            store.early.on = on;
            store.early.clear();
        }
    }

    pub(super) fn times(&self) -> moe_core::WriteTimes {
        let trunk = self.attn.iter().map(|a| &a.store);
        let mut times = self.gpu.pace.times();
        for store in trunk.chain(self.mtp.as_ref().map(|m| &m.store)) {
            times.tables_ahead += store.early.used;
            times.tables_late += store.early.late;
        }
        (times.drafts_ready, times.drafts_unused) = self.drafts_behind();
        times
    }
}
