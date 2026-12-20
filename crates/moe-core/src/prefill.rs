//! Reading a prompt step by step ([`crate::Backend::prefill_begin`]).
//!
//! A long prompt is read in large chunks: every chunk reads the routed experts its rows choose
//! once, so the larger the chunk, the less each token costs. A large chunk is also long work,
//! and a writing conversation must not wait for it. The interface therefore cuts the reading
//! of one prompt into **steps**: the caller begins a prefill ([`PrefillRequest`]) and calls
//! [`crate::Backend::prefill_step`] until it reports [`PrefillStep::done`]. Between two steps
//! the caller may run passes of other conversations; the conversation being read is not
//! available to anything else until the prefill is done or aborted
//! ([`crate::Backend::prefill_abort`]).
//!
//! How much one step does is up to the backend. The default implementation
//! ([`prefill_step_default`]) computes and commits one chunk per step with
//! [`crate::Backend::forward`] and [`crate::Backend::commit`], exactly the way a caller would
//! read a prompt in chunks itself. A backend with its own prefill path runs one short device
//! submission per step instead, and commits the prompt at its end.
//!
//! **Resuming points.** A prefill hands out checkpoints at the committed lengths the request
//! names ([`PrefillRequest::checkpoints_at`]), as soon as the state at that length exists.
//! If a prefill is aborted, the conversation keeps the state of the last such point that was
//! reached (or of its start), and a later prefill can continue from there; the result is the
//! same as if it had never been interrupted.

use crate::backend::{Backend, PassOptions, PickSpec, RowPick, RowRequest};
use crate::row::{ConversationId, Position, Row, TokenId};

/// Rows per step of the default implementation when neither the request nor the backend
/// names a chunk size: the chunk size readers used before backends could name their own.
pub const DEFAULT_PREFILL_CHUNK: usize = 64;

/// The logits or the drawn token wanted for one row of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillOutput {
    /// Index of the row in [`PrefillRequest::tokens`].
    pub row: usize,
    /// Return the row's logits.
    pub logits: bool,
    /// Draw the token after the row: sampler settings and seed. The position of the draw is
    /// the row's position plus one, as in [`PickSpec`].
    pub pick: Option<(moe_sample::SamplerParams, u64)>,
}

/// What [`crate::Backend::prefill_begin`] reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrefillRequest {
    /// The conversation; it must be open. The tokens are appended after its committed end.
    pub conversation: ConversationId,
    /// The tokens to read (at least one).
    pub tokens: Vec<TokenId>,
    /// Committed lengths `L` (`base < L ≤ base + tokens.len()`, ascending, `base` being the
    /// committed length at the start) at which a checkpoint is wanted. They are also the
    /// points a prefill can be aborted to.
    pub checkpoints_at: Vec<Position>,
    /// Rows whose logits or drawn token are wanted (none: only the state is wanted).
    pub outputs: Vec<PrefillOutput>,
    /// Options of the passes ([`PassOptions::mtp_context`]).
    pub options: PassOptions,
    /// Rows per chunk; `0`: the backend's [`crate::Backend::prefill_chunk`], else
    /// [`DEFAULT_PREFILL_CHUNK`].
    pub chunk: usize,
}

impl PrefillRequest {
    /// Checks the request against the committed length `base` of its conversation.
    ///
    /// # Errors
    /// A message if there are no tokens, a checkpoint lies outside the prompt or is out of
    /// order, or an output names a row outside the prompt.
    pub fn check(&self, base: Position) -> Result<(), String> {
        if self.tokens.is_empty() {
            return Err("a prefill needs at least one token".to_owned());
        }
        let end = base + self.tokens.len() as Position;
        let mut previous = base;
        for &at in &self.checkpoints_at {
            if at <= previous || at > end {
                return Err(format!(
                    "checkpoint at {at} is not inside the prompt {}..={end} in ascending order",
                    base + 1
                ));
            }
            previous = at;
        }
        if let Some(output) = self.outputs.iter().find(|o| o.row >= self.tokens.len()) {
            return Err(format!(
                "output row {} is outside the prompt of {} tokens",
                output.row,
                self.tokens.len()
            ));
        }
        Ok(())
    }
}

/// A prefill in progress. The caller keeps it and hands it to every step; it carries the
/// request and how far the default implementation got. A backend that reads prompts itself
/// keeps its own state and marks the prefill as [`PrefillTask::native`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillTask {
    request: PrefillRequest,
    base: Position,
    chunk: usize,
    done: usize,
    native: bool,
    finished: bool,
}

impl PrefillTask {
    /// A prefill the default implementation runs: `chunk` rows per step from the committed
    /// length `base`.
    pub fn new(request: PrefillRequest, base: Position, chunk: usize) -> Self {
        PrefillTask {
            request,
            base,
            chunk: chunk.max(1),
            done: 0,
            native: false,
            finished: false,
        }
    }

    /// A prefill the backend runs with state of its own.
    pub fn native(request: PrefillRequest, base: Position, chunk: usize) -> Self {
        PrefillTask {
            native: true,
            ..PrefillTask::new(request, base, chunk)
        }
    }

    /// The request.
    pub fn request(&self) -> &PrefillRequest {
        &self.request
    }

    /// The conversation being read.
    pub fn conversation(&self) -> ConversationId {
        self.request.conversation
    }

    /// Committed length of the conversation when the prefill began.
    pub fn base(&self) -> Position {
        self.base
    }

    /// Rows per chunk.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Whether the backend runs it with state of its own.
    pub fn is_native(&self) -> bool {
        self.native
    }

    /// Whether the last step reported the prefill as done.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Marks the prefill as done (backends that run it themselves call this).
    pub fn set_finished(&mut self) {
        self.finished = true;
    }

    /// Tokens the default implementation has committed so far.
    pub fn done(&self) -> usize {
        self.done
    }
}

/// What one row of [`PrefillRequest::outputs`] produced.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillRowOutput {
    /// Index of the row in [`PrefillRequest::tokens`].
    pub row: usize,
    /// The row's logits, if asked for.
    pub logits: Option<Vec<f32>>,
    /// The drawn token, if asked for.
    pub pick: Option<Result<RowPick, moe_sample::Error>>,
}

/// What one step of a prefill did.
#[derive(Clone, Debug)]
pub struct PrefillStep<C> {
    /// The whole prompt is read and committed; the conversation is available again.
    pub done: bool,
    /// Committed length of the conversation after the step.
    pub committed: Position,
    /// Tokens of the conversation whose state is computed (committed or not yet): the
    /// progress of the prefill.
    pub read: Position,
    /// Checkpoints that became available in this step: (committed length, checkpoint), in
    /// ascending order.
    pub checkpoints: Vec<(Position, C)>,
    /// Outputs of rows computed in this step (or, on backends that read natively, at its end).
    pub outputs: Vec<PrefillRowOutput>,
    /// Device submissions of the step, if the backend counts them.
    pub submissions: u32,
}

impl<C> PrefillStep<C> {
    /// A step that did nothing at the given lengths.
    pub fn empty(committed: Position, read: Position, done: bool) -> Self {
        PrefillStep {
            done,
            committed,
            read,
            checkpoints: Vec::new(),
            outputs: Vec::new(),
            submissions: 0,
        }
    }
}

/// The default [`crate::Backend::prefill_begin`]: a task for [`prefill_step_default`] with the
/// request's chunk size, else the backend's ([`crate::Backend::prefill_chunk`]), else
/// [`DEFAULT_PREFILL_CHUNK`]. Nothing is checked here: a conversation that is not open fails
/// in the first step with the backend's own error, checkpoints outside the prompt are never
/// reached and outputs outside it are never computed.
pub fn prefill_begin_default<B: Backend + ?Sized>(
    backend: &mut B,
    request: PrefillRequest,
) -> PrefillTask {
    let base = backend.committed_len(request.conversation).unwrap_or(0);
    let chunk = match request.chunk {
        0 => backend.prefill_chunk().unwrap_or(DEFAULT_PREFILL_CHUNK),
        n => n,
    };
    PrefillTask::new(request, base, chunk)
}

/// The default [`crate::Backend::prefill_step`]: computes the next chunk (at most
/// [`PrefillTask::chunk`] rows, ending at the next wanted checkpoint) with
/// [`crate::Backend::forward_picked`], commits it and takes the checkpoint if one is wanted at
/// the new committed length.
///
/// # Errors
/// As the backend's `forward_picked`, `commit` and `checkpoint`. After an error the
/// conversation is at the end of the last step that succeeded.
pub fn prefill_step_default<B: Backend + ?Sized>(
    backend: &mut B,
    task: &mut PrefillTask,
) -> Result<PrefillStep<B::Checkpoint>, B::Error> {
    let total = task.request.tokens.len();
    let base = task.base;
    if task.done >= total {
        task.finished = true;
        let end = base + total as Position;
        return Ok(PrefillStep::empty(end, end, true));
    }
    let start = task.done;
    let mut end = (start + task.chunk).min(total);
    // A wanted checkpoint inside the chunk ends it there.
    if let Some(&at) = task
        .request
        .checkpoints_at
        .iter()
        .find(|&&at| at > base + start as Position && at < base + end as Position)
    {
        end = (at - base) as usize;
    }
    let conversation = task.request.conversation;
    let outputs: Vec<&PrefillOutput> = task
        .request
        .outputs
        .iter()
        .filter(|o| o.row >= start && o.row < end)
        .collect();
    let rows: Vec<RowRequest> = (start..end)
        .enumerate()
        .map(|(i, row)| RowRequest {
            row: Row {
                conversation,
                position: base + row as Position,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token: task.request.tokens[row],
            logits: outputs.iter().any(|o| o.row == row && o.logits),
        })
        .collect();
    let mut row_outputs = Vec::new();
    if outputs.iter().any(|o| o.pick.is_some()) {
        let specs: Vec<Option<PickSpec<'_>>> = (start..end)
            .map(|row| {
                outputs
                    .iter()
                    .find(|o| o.row == row)
                    .and_then(|o| o.pick.as_ref())
                    .map(|(params, seed)| PickSpec {
                        params,
                        seed: *seed,
                        position: base + row as Position + 1,
                    })
            })
            .collect();
        let pass = backend.forward_picked(&rows, &specs, &task.request.options)?;
        for output in &outputs {
            let i = output.row - start;
            row_outputs.push(PrefillRowOutput {
                row: output.row,
                logits: pass.output.logits(i).map(<[f32]>::to_vec),
                pick: pass.picks.get(i).cloned().flatten(),
            });
        }
    } else {
        let pass = backend.forward(&rows, &task.request.options)?;
        for output in &outputs {
            row_outputs.push(PrefillRowOutput {
                row: output.row,
                logits: pass.logits(output.row - start).map(<[f32]>::to_vec),
                pick: None,
            });
        }
    }
    let all: Vec<u32> = (0..rows.len() as u32).collect();
    backend.commit(&all)?;
    task.done = end;
    let committed = base + end as Position;
    let mut checkpoints = Vec::new();
    if task.request.checkpoints_at.contains(&committed) {
        checkpoints.push((committed, backend.checkpoint(conversation)?));
    }
    let done = end >= total;
    task.finished = done;
    Ok(PrefillStep {
        done,
        committed,
        read: committed,
        checkpoints,
        outputs: row_outputs,
        submissions: 0,
    })
}
