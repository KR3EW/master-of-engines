//! Passes with rows of requests that have a token mask ([`crate::Request::mask`]).
//!
//! A masked row takes the way of a row whose sampler the device cannot draw with: it asks for its
//! logits and the host draws. In a free stretch of the output (see [`moe_sample::mask`]) it is
//! drawn like every other row, and only if that hits a forbidden token the pass is computed once
//! more with the logits of that conversation; a pass changes no committed state, so the second
//! one has the same bits.
//!
//! Drafts: only the rows on the accepted path are drawn. The mask runs ahead along that path and
//! goes back to the committed end afterwards; it moves on for good when the rows are committed.
//! A draft token the mask forbids is never on the path, because no draw can give it.
//!
//! A pass without a masked conversation never comes here.

use std::cell::RefCell;
use std::collections::HashMap;

use moe_core::backend::{DraftPick, HeadMethod, PickSpec};
use moe_core::{Backend, Row, RowRequest};
use moe_draft::next_accepted;
use moe_sample::{LogprobSpace, MaskedOutput, OutputMask};

use crate::types::TokenLogprob;
use crate::worker::{Core, ModelError, PickEntry, backend_error, model_logprob};

struct Running {
    output: MaskedOutput,
    /// Position of the first token that is not kept.
    next: u64,
    /// Stands for a token that could not be drawn: it ends the conversation.
    end: u32,
}

/// The masks of the writing conversations.
#[derive(Default)]
pub(crate) struct Masks {
    running: RefCell<HashMap<u64, Running>>,
    /// Conversations that cannot go on, and why. The others in the pass can.
    failed: RefCell<HashMap<u64, String>>,
}

impl Masks {
    /// Follows the output of a conversation whose first token has the position `next`.
    pub(crate) fn start(&self, conv: u64, mask: &OutputMask, vocab: usize, eos: &[u32], next: u64) {
        let running = Running {
            output: mask.follow(vocab, eos),
            next,
            end: eos.first().copied().unwrap_or(0),
        };
        self.running.borrow_mut().insert(conv, running);
    }

    pub(crate) fn forget(&self, conv: u64) {
        self.running.borrow_mut().remove(&conv);
        self.failed.borrow_mut().remove(&conv);
    }

    /// Whether one of `rows` belongs to a masked conversation.
    pub(crate) fn any_in(&self, rows: &[moe_draft::Row]) -> bool {
        let running = self.running.borrow();
        !running.is_empty() && rows.iter().any(|r| running.contains_key(&r.conversation))
    }

    /// Whether the next token of the conversation is drawn from its logits on the host.
    pub(crate) fn holds(&self, conv: u64) -> bool {
        let running = self.running.borrow();
        running.get(&conv).is_some_and(|r| !r.output.is_free())
    }

    /// The conversations that failed since the last call.
    pub(crate) fn take_failed(&self) -> HashMap<u64, String> {
        std::mem::take(&mut *self.failed.borrow_mut())
    }

    pub(crate) fn has_failed(&self, conv: u64) -> bool {
        self.failed.borrow().contains_key(&conv)
    }

    /// The conversation goes on with `token` at `position` for good.
    pub(crate) fn commit(&self, conv: u64, position: u64, token: u32) {
        let mut running = self.running.borrow_mut();
        let Some(r) = running.get_mut(&conv) else {
            return;
        };
        if r.output.is_end(token) {
            return;
        }
        let why = match r.output.accept(token) {
            Ok(()) if position == r.next => {
                r.output.keep();
                r.next += 1;
                return;
            }
            Ok(()) => format!("position {position}, expected {}", r.next),
            Err(error) => error.to_string(),
        };
        self.fail(conv, &why);
    }

    fn fail(&self, conv: u64, why: &str) {
        let message = format!("the output format cannot be kept: {why}");
        self.failed.borrow_mut().entry(conv).or_insert(message);
    }

    /// Draws a draft token under the mask. Outer `None`: the conversation has no mask, or
    /// stands in a free stretch, and drafts as without one.
    pub(crate) fn draft(
        &self,
        conv: u64,
        position: u64,
        logits: &[f32],
        entry: &PickEntry,
    ) -> Option<Option<DraftPick>> {
        let mut running = self.running.borrow_mut();
        let r = running.get_mut(&conv)?;
        if r.output.ahead() == 0 && r.output.is_free() {
            return None;
        }
        Some(self.draft_masked(r, position, logits, entry))
    }

    fn draft_masked(
        &self,
        r: &mut Running,
        position: u64,
        logits: &[f32],
        entry: &PickEntry,
    ) -> Option<DraftPick> {
        // The tokens drafted before this one, and no others.
        let before = usize::try_from(position.checked_sub(r.next)?).ok()?;
        r.output.rollback(before).ok()?;
        if r.output.ahead() != before {
            return None;
        }
        let logits = r.output.mask(logits).ok()?;
        let pick = entry.draft(&logits, position)?;
        if !r.output.is_end(pick.token) {
            r.output.accept(pick.token).ok()?;
        }
        Some(pick)
    }
}

impl PickEntry {
    /// The token of a draft step and how sure it is.
    pub(crate) fn draft(&self, logits: &[f32], position: u64) -> Option<DraftPick> {
        // Greedy decoding draws from a point mass; the softmax of the draft logits says more
        // about how sure the draft head is.
        let space = if self.params.temperature == 0.0 {
            LogprobSpace::Model
        } else {
            LogprobSpace::Sampling
        };
        let (choice, logprobs) =
            moe_sample::sample_with_logprobs(logits, &self.params, self.seed, position, 0, space)
                .ok()?;
        let probability = logprobs.chosen.logprob.exp();
        Some(DraftPick {
            token: choice.token,
            probability: if probability.is_finite() {
                probability as f32
            } else {
                0.0
            },
        })
    }
}

/// How a walk along the accepted path of a conversation ended.
enum Walk {
    Done,
    /// A free row drew a forbidden token: its logits are needed.
    NeedsLogits,
}

/// Rows of a pass as the backend computed them.
struct Computed<'a> {
    pass: &'a moe_core::backend::PickedPass,
    /// Rows whose logits are here to be drawn from.
    host: &'a [bool],
    vocab: u32,
}

impl Computed<'_> {
    fn logits(&self, row: usize) -> Result<&[f32], ModelError> {
        let logits = self.pass.output.logits(row).ok_or_else(|| {
            ModelError::Backend(format!("the pass returned no logits for row {row}"))
        })?;
        if logits.len() != self.vocab as usize {
            return Err(ModelError::Backend(format!(
                "row {row} has {} logits, the vocabulary {}",
                logits.len(),
                self.vocab
            )));
        }
        Ok(logits)
    }

    /// The token the backend drew.
    fn drawn(&self, row: usize) -> Result<u32, ModelError> {
        match self.pass.picks.get(row) {
            Some(Some(Ok(pick))) if pick.token < self.vocab => Ok(pick.token),
            Some(Some(Ok(pick))) => Err(ModelError::Backend(format!(
                "the backend drew token {} outside the vocabulary",
                pick.token
            ))),
            Some(Some(Err(error))) => Err(ModelError::Sample(format!("sampling failed: {error}"))),
            _ => Err(ModelError::Backend(format!(
                "the pass drew no token for row {row}"
            ))),
        }
    }
}

/// One pass with at least one masked conversation. Fills `picked` with a token per row: the drawn
/// one where the row can be accepted, any other where it cannot. `on_path` says which.
fn walk(
    masks: &Masks,
    r: &mut Running,
    rows: &[moe_draft::Row],
    root: usize,
    entry: &PickEntry,
    computed: &Computed<'_>,
    (picked, on_path): (&mut [u32], &mut [bool]),
) -> Result<Walk, ModelError> {
    let conv = rows[root].conversation;
    let mut failed = r.output.rollback(0).err().map(|e| e.to_string());
    let mut row = root;
    while failed.is_none() {
        let position = rows[row].position + 1;
        let drawn = if computed.host[row] {
            let logits = computed.logits(row)?;
            r.output
                .draw(logits, &entry.params, entry.seed, position)
                .map(|choice| choice.token)
        } else {
            let token = computed.drawn(row)?;
            if !r.output.allows(token) {
                // Nothing of this walk counts.
                if let Err(error) = r.output.rollback(0) {
                    failed = Some(error.to_string());
                    break;
                }
                return Ok(Walk::NeedsLogits);
            }
            Ok(token)
        };
        let token = match drawn {
            Ok(token) => token,
            Err(error) => {
                failed = Some(error.to_string());
                break;
            }
        };
        picked[row] = token;
        on_path[row] = true;
        if r.output.is_end(token) {
            break;
        }
        let Some(next) = next_accepted(rows, picked, row as u32) else {
            break;
        };
        // The row that fed this token is drawn from the state behind it.
        if let Err(error) = r.output.accept(token) {
            failed = Some(error.to_string());
            break;
        }
        row = next as usize;
    }
    if let Err(error) = r.output.rollback(0) {
        failed.get_or_insert(error.to_string());
    }
    if let Some(why) = failed {
        picked[row] = r.end;
        on_path[row] = false;
        masks.fail(conv, &why);
    }
    Ok(Walk::Done)
}

/// Computes a pass in which at least one conversation has a mask and draws its tokens.
pub(crate) fn run_pass<B: Backend>(
    core: &mut Core<B>,
    masks: &Masks,
    picks: &HashMap<u64, PickEntry>,
    rows: &[moe_draft::Row],
    vocab: u32,
    backend_picks: bool,
    picked: &mut Vec<u32>,
) -> Result<Vec<Option<TokenLogprob>>, ModelError> {
    let mut running = masks.running.borrow_mut();
    let entries: Vec<&PickEntry> = rows
        .iter()
        .map(|r| {
            picks.get(&r.conversation).ok_or_else(|| {
                ModelError::State(format!("conversation {} has no sampler", r.conversation))
            })
        })
        .collect::<Result<_, _>>()?;
    // Free or not is known before the pass: it follows from the tokens on the way to a row.
    let mut free = Vec::with_capacity(rows.len());
    for r in rows {
        free.push(match (running.get(&r.conversation), r.parent) {
            (None, _) => true,
            (Some(m), None) => m.output.is_free(),
            (Some(m), Some(parent)) => m.output.free_after(free[parent as usize], r.token),
        });
    }
    let mut host: Vec<bool> = free.iter().map(|free| !backend_picks || !free).collect();
    loop {
        let mut requests = Vec::with_capacity(rows.len());
        let mut specs = Vec::with_capacity(rows.len());
        for ((r, entry), &host) in rows.iter().zip(&entries).zip(&host) {
            requests.push(RowRequest {
                row: Row {
                    conversation: r.conversation,
                    position: r.position,
                    parent: r.parent,
                },
                token: r.token,
                logits: host || entry.logprobs.is_some(),
            });
            specs.push((!host).then_some(PickSpec {
                params: &entry.params,
                seed: entry.seed,
                position: r.position + 1,
            }));
        }
        let pass = core
            .backend
            .forward_picked(&requests, &specs, &core.options)
            .map_err(backend_error)?;
        let computed = Computed {
            pass: &pass,
            host: &host,
            vocab,
        };
        picked.clear();
        picked.resize(rows.len(), 0);
        let mut on_path = vec![false; rows.len()];
        let mut again = Vec::new();
        for (index, r) in rows.iter().enumerate() {
            let Some(mask) = running.get_mut(&r.conversation) else {
                picked[index] = if host[index] {
                    let logits = computed.logits(index)?;
                    let entry = entries[index];
                    moe_sample::sample(logits, &entry.params, entry.seed, r.position + 1)
                        .map_err(|e| ModelError::Sample(format!("sampling failed: {e}")))?
                        .token
                } else {
                    computed.drawn(index)?
                };
                on_path[index] = true;
                continue;
            };
            if r.parent.is_some() {
                continue;
            }
            let out = (&mut picked[..], &mut on_path[..]);
            let entry = entries[index];
            if let Walk::NeedsLogits = walk(masks, mask, rows, index, entry, &computed, out)? {
                again.push(r.conversation);
            }
        }
        if !again.is_empty() {
            // Every conversation is at most once in here: then all its rows have logits.
            for (host, r) in host.iter_mut().zip(rows) {
                *host |= again.contains(&r.conversation);
            }
            continue;
        }
        let mut logprobs = Vec::with_capacity(rows.len());
        for (index, entry) in entries.iter().enumerate() {
            core.counters.logit_rows_read += u64::from(requests[index].logits);
            if !host[index] {
                core.counters.picked_rows += 1;
                if let Some(Some(Ok(pick))) = pass.picks.get(index)
                    && !matches!(pick.method, HeadMethod::FullLogits)
                {
                    core.counters.head_shortcuts += 1;
                }
            }
            logprobs.push(match entry.logprobs {
                Some(top) if on_path[index] => {
                    let logits = computed.logits(index)?;
                    Some(model_logprob(logits, entry, picked[index], top)?)
                }
                _ => None,
            });
        }
        return Ok(logprobs);
    }
}
