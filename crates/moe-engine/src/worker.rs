//! The worker thread: queue, conversations, reading in chunks, writing with the draft driver.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use moe_core::{
    Backend, DraftAsk, DraftPick, DraftPicker, HeadMethod, PassOptions, PickSpec, PrefillRequest,
    PrefillStep, PrefillTask, Row, RowRequest,
};
use moe_draft::{
    CostTable, DraftRequest, DraftSource, DraftToken, Driver, DriverConfig, FinishReason,
    LookupConfig, LookupSource, ModelDraft, Policy, Proposal, RowModel, StopRules, TokenPicker,
};
use moe_sample::{LogprobSpace, SamplerParams};

use crate::again::Again;
use crate::disk::{Answer, Disk, DiskCounters, Fetching, OnDisk, Order, Patience, Saving, note};
use crate::pictures::PictureShelf;
use crate::reuse::{Lot, Parked, worth_parking};
use crate::stage::{self, Instant};
use crate::stats::{EngineStats, SourceCounters};
use crate::types::{
    EngineConfig, Event, FIRST_TOKENS, Finish, LONG_PROMPT, PassRule, Priority, Request, Summary,
    TokenLogprob,
};

/// Where the events of one generation go.
pub(crate) trait Sink: Send {
    /// Hands an event over; `false` if nobody listens any more.
    fn send(&mut self, event: Event) -> bool;
    /// `true` once the receiver asked to stop or went away.
    fn cancelled(&self) -> bool;
    /// A sign of life: the request waits for others and goes on by itself.
    fn waiting(&mut self) {}
    /// Tokens the receiver has of an answer that is computed once more ([`Again`]).
    fn written(&self) -> u32 {
        0
    }
    /// The answer begins once more after `written`; `false`: this sink cannot hold them back.
    fn rewind(&mut self, _written: &[u32]) -> bool {
        false
    }
}

/// What the handle sends to the worker.
pub(crate) enum Command {
    /// A request, its event sink and when it was submitted.
    Generate(Box<Request>, Box<dyn Sink>, Instant),
    /// The end is near: until then conversations are written that are not on disk.
    SaveUntil(Instant),
    Shutdown,
}

/// Checkpoints kept per conversation.
pub(crate) const MAX_CHECKPOINTS: usize = 8;
/// [`EngineConfig::max_held`] from here on: every finished conversation stays until its memory
/// is needed.
pub const HOLD_ALL: usize = 1 << 32;

/// Written tokens from which on reading them again after the answer is worth a pass.
const SETTLE_MIN: usize = 64;

/// Tokens per page of the stores the pinned checkpoints round down to ([`ConvRec::pinned`]).
const PIN_PAGE: usize = 256;

/// Acceptance the MTP block claims for each of its tokens when the backend drafts greedily
/// and reports no probabilities; the gate corrects this claim from what it observes.
const MTP_CONFIDENCE: f32 = 0.5;

/// Lower bound of the confidence of a picked MTP token. A token the picker drew from a flat
/// distribution is still often right (the draft sees the same noise as the verification), and
/// the gate corrects the level from what it observes.
const MTP_MIN_CONFIDENCE: f32 = 0.05;

/// A conversation the backend holds.
pub(crate) struct ConvRec<C> {
    /// The committed tokens; always as long as the backend's committed length.
    pub(crate) tokens: Vec<u32>,
    /// Counts how often tokens were taken back ([`ConvRec::cut`]). As long as it is the same, what
    /// was at a length is still there: tokens are only added. A length alone does not tell, for
    /// another text may have grown as long since.
    pub(crate) edition: u64,
    /// Checkpoints by committed length, ascending.
    pub(crate) checkpoints: Vec<(usize, C)>,
    /// A request is reading or writing it.
    pub(crate) busy: bool,
    /// Logical time of the last use.
    pub(crate) last_used: u64,
    /// When its last request ended.
    pub(crate) ended: Instant,
    /// The cache key of the request that used it last (`prompt_cache_key` or `user`).
    pub(crate) key: Option<u64>,
    /// Checkpoints a running prefill handed out beyond the committed length (a backend that
    /// commits the prompt at its end); they join `checkpoints` once the length is committed.
    pub(crate) ahead: Vec<(usize, C)>,
    /// Committed lengths whose checkpoints thinning never drops: where a request that
    /// shared a longer prefix with another conversation than any checkpoint covered had to
    /// read again (the end of a common system text) and the last whole page before it.
    pub(crate) pinned: Vec<usize>,
    /// Tokens of the last prompt read into it.
    pub(crate) asked: usize,
    /// Its prompt is read in part and will be gone on with: the last checkpoint is all there is
    /// of it, so it stays as long as the conversation.
    pub(crate) begun: bool,
}

/// Whether a request under `key` may know of what was read under `owner`. With `separate`
/// ([`EngineConfig::separate_keys`]) every request from outside has a key, a random one if it came
/// without ([`Worker::enqueue`]); what has none is a beginning of the operator, for everybody.
pub(crate) fn visible(separate: bool, owner: Option<u64>, key: Option<u64>) -> bool {
    !separate || owner.is_none() || owner == key
}

impl<C> ConvRec<C> {
    /// An empty record, busy.
    pub(crate) fn new(key: Option<u64>, clock: u64) -> Self {
        ConvRec {
            tokens: Vec::new(),
            edition: 0,
            checkpoints: Vec::new(),
            busy: true,
            last_used: clock,
            key,
            ahead: Vec::new(),
            pinned: Vec::new(),
            asked: 0,
            begun: false,
            ended: Instant::now(),
        }
    }

    /// Takes the tokens from `len` on back, and with them what is known to be on disk of them.
    /// The only way to make a conversation shorter.
    fn cut(&mut self, conv: u64, len: usize, on_disk: &mut Option<OnDisk>) {
        if len < self.tokens.len() {
            self.tokens.truncate(len);
            self.edition += 1;
        }
        if let Some(on_disk) = on_disk {
            on_disk.cut(conv, len);
        }
    }
}

#[derive(Default)]
pub(crate) struct Counters {
    prefill_passes: u64,
    pub(crate) prefill_rows: u64,
    pub(crate) prefill_steps: u64,
    prefill_submissions: u64,
    prefill_longest_step_s: f64,
    prefill_interleaved_passes: u64,
    prefill_aborts: u64,
    joint_reads: u64,
    joint_prompts: u64,
    background_stops: u64,
    priority_passes: u64,
    first_token_passes: u64,
    read_pauses: u64,
    first_tokens: u64,
    first_token_sum_s: f64,
    first_token_max_s: f64,
    first_token_last_s: f64,
    mtp_calls: u64,
    mtp_steps: u64,
    mtp_picked_steps: u64,
    mtp_confidence_sum: f64,
    mtp_errors: u64,
    mtp_groups: u64,
    prefill_seconds: f64,
    pass_seconds: f64,
    mtp_seconds: f64,
    cache_hits: u64,
    keyed_hits: u64,
    forks: u64,
    fork_errors: u64,
    pub(crate) rollbacks: u64,
    evictions: u64,
    byte_evictions: u64,
    /// Conversations closed because the machine had no memory for more tokens.
    room_evictions: u64,
    /// Times the buffers for reading prompts went back to make room.
    buffers_spared: u64,
    reserve_opened: u64,
    /// Answers ended early because even alone they had no more room.
    room_stops: u64,
    /// Times an answer paused until others had ended.
    room_pauses: u64,
    /// Requests that gave their memory to older ones and began once more.
    room_restarts: u64,
    pub(crate) logit_rows_read: u64,
    pub(crate) picked_rows: u64,
    pub(crate) head_shortcuts: u64,
    shortlists_sent: u64,
    shortlists_off: u64,
    /// Writing passes by row count (index `rows - 1`): passes and seconds.
    passes_by_rows: Vec<(u64, f64)>,
    /// Checkpoints dropped to stay within what the backend can hold.
    checkpoints_dropped: u64,
    parks: u64,
    park_seconds: f64,
    park_longest_s: f64,
    loads: u64,
    /// Seconds spent finding, copying and loading what prompts reuse.
    reuse_seconds: f64,
    settled_tokens: u64,
    settle_seconds: f64,
    /// Prompts that continued a conversation whose memory was given away, and the tokens of it
    /// that were read once more.
    read_again: u64,
    read_again_tokens: u64,
}

/// Conversations that were closed: their length and a keyed hash of their tokens, to tell what is
/// read once more. Nothing of the text is kept.
#[derive(Default)]
struct Gone {
    list: VecDeque<(usize, u64)>,
    key: std::hash::RandomState,
}

impl Gone {
    const MOST: usize = 256;

    /// The hashes of the beginnings of `tokens` with these ascending lengths.
    fn hashes(&self, tokens: &[u32], lengths: &[usize]) -> Vec<u64> {
        use std::hash::{BuildHasher as _, Hasher as _};
        let mut hasher = self.key.build_hasher();
        let mut at = 0;
        let mut out = Vec::with_capacity(lengths.len());
        for &len in lengths {
            for t in &tokens[at..len] {
                hasher.write_u32(*t);
            }
            at = len;
            out.push(hasher.finish());
        }
        out
    }

    fn add(&mut self, tokens: &[u32]) {
        let new = (tokens.len(), self.hashes(tokens, &[tokens.len()])[0]);
        if !self.list.contains(&new) {
            self.list.push_back(new);
            if self.list.len() > Self::MOST {
                self.list.pop_front();
            }
        }
    }

    /// The length of the longest one `prompt` continues. All it continues are here again.
    fn take(&mut self, prompt: &[u32]) -> usize {
        let mut lengths: Vec<usize> = self.list.iter().map(|(len, _)| *len).collect();
        lengths.retain(|&len| len <= prompt.len());
        lengths.sort_unstable();
        lengths.dedup();
        if lengths.is_empty() {
            return 0;
        }
        let hashes = self.hashes(prompt, &lengths);
        let mut longest = 0;
        for known in lengths.into_iter().zip(hashes) {
            if let Some(i) = self.list.iter().position(|gone| *gone == known) {
                self.list.remove(i);
                longest = known.0;
            }
        }
        longest
    }
}

/// The backend and everything that mirrors its state.
pub(crate) struct Core<B: Backend> {
    pub(crate) backend: B,
    /// What the backend had counted before this engine.
    write_times_before: moe_core::WriteTimes,
    pub(crate) convs: HashMap<u64, ConvRec<B::Checkpoint>>,
    pub(crate) options: PassOptions,
    /// Rows and chosen tokens of the most recent writing pass.
    pub(crate) rows: Vec<moe_draft::Row>,
    pub(crate) picked: Vec<u32>,
    pub(crate) counters: Counters,
    /// (steps, seconds) of MTP draft calls the gate has not seen yet.
    pub(crate) mtp_observed: Vec<(usize, f64)>,
    /// Keep the logits of the rows of writing passes and hand those of the accepted rows out
    /// ([`Core::accepted`]); only when the host reads every row's logits.
    pub(crate) keep_logits: bool,
    /// Logits of the rows of the most recent writing pass (with `keep_logits`).
    pub(crate) pass_logits: Vec<f32>,
    /// Accepted rows since they were last taken: (position of the chosen token, chosen token,
    /// logits it was chosen from).
    pub(crate) accepted: Vec<(u64, u32, Vec<f32>)>,
    /// Conversations are continued from checkpoints only ([`crate::ExactReuse`]): the last one
    /// of a conversation is worth most.
    pub(crate) exact: bool,
    /// Checkpoints a conversation may keep. Those of conversations in use cannot be dropped
    /// for others, so with several users each has its share.
    pub(crate) share: usize,
    /// Idle conversations stay until their memory is needed ([`HOLD_ALL`]).
    pub(crate) hold_all: bool,
    /// [`EngineConfig::costly_tokens`].
    pub(crate) costly: usize,
    /// What of the conversations is on disk ([`EngineConfig::disk`]).
    pub(crate) on_disk: Option<OnDisk>,
    /// The machine was about to run out of memory when it was last looked at.
    urgent: bool,
    gone: Gone,
}

impl<B: Backend> Core<B> {
    /// Books a draft of `tokens` that took `seconds` and makes it one for the driver.
    fn drafted(
        &mut self,
        row: u32,
        probabilities: Option<Vec<f32>>,
        tokens: &[u32],
        seconds: f64,
    ) -> ModelDraft {
        self.counters.mtp_calls += 1;
        self.counters.mtp_steps += tokens.len() as u64;
        self.counters.mtp_seconds += seconds;
        self.mtp_observed.push((tokens.len(), seconds));
        let confidence = |index: usize| match &probabilities {
            Some(p) => p[index].clamp(MTP_MIN_CONFIDENCE, 1.0),
            None => MTP_CONFIDENCE,
        };
        if probabilities.is_some() {
            self.counters.mtp_picked_steps += tokens.len() as u64;
        }
        let tokens: Vec<DraftToken> = tokens
            .iter()
            .enumerate()
            .map(|(index, &token)| DraftToken {
                token,
                confidence: confidence(index),
            })
            .collect();
        self.counters.mtp_confidence_sum +=
            tokens.iter().map(|t| f64::from(t.confidence)).sum::<f64>();
        ModelDraft { row, tokens }
    }

    /// Drops one inner checkpoint of the idle conversation that has most; the last one, where
    /// the conversation is continued, stays. `false`: none has two.
    fn thin_idle(&mut self) -> bool {
        let most = self
            .convs
            .values_mut()
            .filter(|r| !r.busy && r.checkpoints.len() > 1)
            .max_by_key(|r| r.checkpoints.len());
        let Some(rec) = most else {
            return false;
        };
        let inner = rec.checkpoints.len() - 1;
        let at = (0..inner)
            .find(|&i| !rec.pinned.contains(&rec.checkpoints[i].0))
            .unwrap_or(inner - 1);
        rec.checkpoints.remove(at);
        self.counters.checkpoints_dropped += 1;
        true
    }

    /// Keeps the checkpoints of all conversations within what the backend can hold
    /// ([`Backend::checkpoint_capacity`]) with `reserve` more to come for `keep`: drops
    /// checkpoints of other idle conversations first (inner ones before the last, the
    /// conversation with the most first), then inner ones of `keep`. A checkpoint is only a
    /// point to return to; dropping one costs recomputation, never correctness. Pinned
    /// checkpoints (where cached prompts part) go last. Returns how many more fit now.
    pub(crate) fn make_checkpoint_room(&mut self, keep: u64, reserve: usize) -> usize {
        let Some(capacity) = self.backend.checkpoint_capacity() else {
            return usize::MAX;
        };
        let held = |c: &HashMap<u64, ConvRec<B::Checkpoint>>| -> usize {
            c.values()
                .map(|r| r.checkpoints.len() + r.ahead.len())
                .sum()
        };
        while held(&self.convs) + reserve > capacity {
            if self.hold_all {
                // The last checkpoint of a held conversation is what it is held for.
                if self.thin_idle() {
                    continue;
                }
                if let Some(rec) = self.convs.get_mut(&keep)
                    && rec.checkpoints.len() > 1
                {
                    rec.checkpoints.remove(0);
                    self.counters.checkpoints_dropped += 1;
                    continue;
                }
                break;
            }
            // The victim: an idle other conversation with the most checkpoints, else `keep`.
            let victim = self
                .convs
                .iter()
                .filter(|(id, r)| {
                    let least = usize::from(r.begun);
                    **id != keep && !r.busy && r.checkpoints.len() > least
                })
                .max_by_key(|(_, r)| r.checkpoints.len())
                .map(|(id, _)| *id)
                .or_else(|| {
                    self.convs
                        .get(&keep)
                        .filter(|r| r.checkpoints.len() > 1)
                        .map(|_| keep)
                });
            let Some(id) = victim else { break };
            let Some(rec) = self.convs.get_mut(&id) else {
                break;
            };
            let n = rec.checkpoints.len();
            // Inner unpinned first (the last one is where the conversation stands), then the
            // last one of an idle conversation, then pinned ones.
            let pick = (0..n.saturating_sub(1))
                .find(|&i| !rec.pinned.contains(&rec.checkpoints[i].0))
                .or_else(|| (id != keep && (!self.exact || n == 1)).then(|| n - 1))
                .or_else(|| (n > 1).then_some(0));
            match pick {
                Some(i) => {
                    rec.checkpoints.remove(i);
                    self.counters.checkpoints_dropped += 1;
                }
                None => break,
            }
        }
        capacity.saturating_sub(held(&self.convs))
    }

    /// A core without conversations.
    pub(crate) fn new(backend: B, options: PassOptions) -> Self {
        Core {
            write_times_before: backend.write_times(),
            backend,
            convs: HashMap::new(),
            options,
            rows: Vec::new(),
            picked: Vec::new(),
            counters: Counters::default(),
            mtp_observed: Vec::new(),
            keep_logits: false,
            pass_logits: Vec::new(),
            accepted: Vec::new(),
            exact: false,
            share: MAX_CHECKPOINTS,
            hold_all: false,
            costly: usize::MAX,
            on_disk: None,
            urgent: false,
            gone: Gone::default(),
        }
    }
}

/// Sampler settings of one conversation.
pub(crate) struct PickEntry {
    pub(crate) params: SamplerParams,
    pub(crate) seed: u64,
    pub(crate) logprobs: Option<u32>,
}

/// State shared between the picker, the adapter and the worker (one thread).
pub(crate) struct Shared {
    picks: RefCell<HashMap<u64, PickEntry>>,
    /// Token masks of the conversations that have one.
    masks: crate::masked::Masks,
    /// Log probabilities of the rows of the running pass, in the order of the picker calls.
    pub(crate) row_logprobs: RefCell<Vec<Option<TokenLogprob>>>,
    /// Log probabilities of committed tokens by (conversation, position of the token).
    logprobs: RefCell<HashMap<(u64, u64), TokenLogprob>>,
    /// First failure of the picker in the running pass.
    pub(crate) error: RefCell<Option<String>>,
    /// Predicted outputs by conversation.
    predictions: RefCell<HashMap<u64, Prediction>>,
    /// Token list of a cheap draft head per conversation.
    shortlist: RefCell<crate::shortlist::DraftShortlist>,
}

impl Shared {
    /// Empty shared state with a draft short list of the given frequent tokens.
    pub(crate) fn new(frequent: &[u32]) -> Self {
        Self::with_shortlist(crate::shortlist::DraftShortlist::new(
            frequent,
            crate::shortlist::DEFAULT_FREQUENT,
            crate::shortlist::DEFAULT_CONTEXT,
        ))
    }

    /// Empty shared state with the given draft short list.
    pub(crate) fn with_shortlist(shortlist: crate::shortlist::DraftShortlist) -> Self {
        Shared {
            picks: RefCell::default(),
            masks: crate::masked::Masks::default(),
            row_logprobs: RefCell::default(),
            logprobs: RefCell::default(),
            error: RefCell::default(),
            predictions: RefCell::default(),
            shortlist: RefCell::new(shortlist),
        }
    }
}

/// The output a request predicted, and where the real output stands in it.
struct Prediction {
    /// Prompt length of the conversation; the output starts there.
    prompt_len: usize,
    /// The predicted tokens.
    tokens: Vec<u32>,
    /// Index into `tokens` where the output continued at the last proposal.
    cursor: usize,
    /// Number of generated tokens at the last proposal.
    cursor_done: usize,
}

impl Prediction {
    fn new(prompt_len: usize, tokens: Vec<u32>) -> Self {
        Prediction {
            prompt_len,
            tokens,
            cursor: 0,
            cursor_done: 0,
        }
    }

    /// Where in `tokens` the output `generated` continues, if anywhere: first where the
    /// previous proposal expected it, else at a place whose preceding tokens equal the end of
    /// the output (at least [`PREDICTION_MIN_ANCHOR`] of them). A prediction that is
    /// right except for a few tokens, or that starts after a reasoning block, is picked up
    /// again this way.
    fn locate(&self, generated: &[u32]) -> Option<usize> {
        let done = generated.len();
        let anchor = done.min(PREDICTION_ANCHOR);
        let tail = &generated[done - anchor..];
        let follows = |at: usize| {
            at >= anchor && at <= self.tokens.len() && self.tokens[at - anchor..at] == *tail
        };
        let expected = self.cursor + done.saturating_sub(self.cursor_done);
        if done >= self.cursor_done && follows(expected) {
            return Some(expected);
        }
        if done < PREDICTION_ANCHOR && follows(done) {
            return Some(done);
        }
        // Prefer the first match after the last known place, then the first one before it.
        for length in (PREDICTION_MIN_ANCHOR..=anchor).rev() {
            let tail = &generated[done - length..];
            let matches = |at: &usize| self.tokens[*at - length..*at] == *tail;
            let after = (self.cursor.max(length)..=self.tokens.len()).find(matches);
            let found = after.or_else(|| (length..self.cursor.max(length)).find(matches));
            if found.is_some() {
                return found;
            }
        }
        None
    }
}

/// Acceptance the prediction source claims for its tokens; the gate corrects it.
const PREDICTION_CONFIDENCE: f32 = 0.9;

/// Tokens compared to find where the output stands in the prediction.
const PREDICTION_ANCHOR: usize = 8;

/// Fewest tokens that must agree to pick the prediction up again elsewhere.
const PREDICTION_MIN_ANCHOR: usize = 3;

/// Draft source: the output the caller predicted, wherever the real output follows it.
struct PredictionSource(Rc<Shared>);

impl DraftSource for PredictionSource {
    fn name(&self) -> &str {
        "prediction"
    }

    fn propose(&mut self, conversation: u64, history: &[u32], max_len: usize, out: &mut Proposal) {
        let mut predictions = self.0.predictions.borrow_mut();
        let Some(prediction) = predictions.get_mut(&conversation) else {
            return;
        };
        let Some(generated) = history.get(prediction.prompt_len..) else {
            return;
        };
        let Some(at) = prediction.locate(generated) else {
            return;
        };
        prediction.cursor = at;
        prediction.cursor_done = generated.len();
        for &token in prediction.tokens[at..].iter().take(max_len) {
            out.push_chain(token, PREDICTION_CONFIDENCE);
        }
    }
}

/// Picks the tokens of MTP draft steps with the sampler of the conversation: the same keyed
/// noise as the verification at that position, so draft and target are coupled.
struct MtpPicker<'a>(&'a Shared);

impl DraftPicker for MtpPicker<'_> {
    fn pick(&mut self, conversation: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        let picks = self.0.picks.borrow();
        let entry = picks.get(&conversation)?;
        let masked = (self.0.masks).draft(conversation, position, logits, entry);
        masked.unwrap_or_else(|| entry.draft(logits, position))
    }

    fn sampling(&self, conversation: u64) -> Option<(moe_sample::SamplerParams, u64)> {
        // The device knows no masks: then every step is drawn here.
        if self.0.masks.holds(conversation) {
            return None;
        }
        let picks = self.0.picks.borrow();
        let entry = picks.get(&conversation)?;
        Some((entry.params.clone(), entry.seed))
    }
}

/// Log probability of `token` and of the `top` most likely tokens under the model distribution.
pub(crate) fn model_logprob(
    logits: &[f32],
    entry: &PickEntry,
    token: u32,
    top: u32,
) -> Result<TokenLogprob, ModelError> {
    let l = moe_sample::logprobs(
        logits,
        &entry.params,
        token,
        top as usize,
        LogprobSpace::Model,
    )
    .map_err(|error| ModelError::Sample(format!("log probabilities failed: {error}")))?;
    Ok(TokenLogprob {
        logprob: l.chosen.logprob as f32,
        top: l.top.iter().map(|t| (t.token, t.logprob as f32)).collect(),
    })
}

/// The sampler of `moe-sample` with seed and filters per conversation.
struct Picker(Rc<Shared>);

impl Picker {
    fn fail(&self, message: String) -> u32 {
        self.0.error.borrow_mut().get_or_insert(message);
        self.0.row_logprobs.borrow_mut().push(None);
        0
    }
}

impl TokenPicker for Picker {
    fn pick(&self, conversation: u64, position: u64, logits: &[f32]) -> u32 {
        let picks = self.0.picks.borrow();
        let Some(entry) = picks.get(&conversation) else {
            return self.fail(format!("conversation {conversation} has no sampler"));
        };
        let choice = match moe_sample::sample(logits, &entry.params, entry.seed, position) {
            Ok(choice) => choice,
            Err(error) => return self.fail(format!("sampling failed: {error}")),
        };
        let logprob = match entry.logprobs {
            None => None,
            Some(top) => {
                match moe_sample::logprobs(
                    logits,
                    &entry.params,
                    choice.token,
                    top as usize,
                    LogprobSpace::Model,
                ) {
                    Ok(l) => Some(TokenLogprob {
                        logprob: l.chosen.logprob as f32,
                        top: l.top.iter().map(|t| (t.token, t.logprob as f32)).collect(),
                    }),
                    Err(error) => return self.fail(format!("log probabilities failed: {error}")),
                }
            }
        };
        self.0.row_logprobs.borrow_mut().push(logprob);
        choice.token
    }
}

/// What the adapter can fail with.
#[derive(Debug)]
pub(crate) enum ModelError {
    Backend(String),
    Sample(String),
    State(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Backend(m) => write!(f, "backend: {m}"),
            ModelError::Sample(m) => write!(f, "{m}"),
            ModelError::State(m) => write!(f, "engine state: {m}"),
        }
    }
}

static AUDIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Fail closed on the first worker error for a single audited server.
pub fn enable_audit() {
    AUDIT.store(true, std::sync::atomic::Ordering::SeqCst);
}
fn auditing() -> bool {
    AUDIT.load(std::sync::atomic::Ordering::SeqCst)
}
fn audit_failure(e: impl std::fmt::Display) {
    if auditing() && !no_room(&e.to_string()) {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "safety stop: backend: {e}");
        // Not in an orderly way: the driver would clean up what its threads may still use.
        #[cfg(unix)]
        // SAFETY: takes a number and does not return.
        unsafe {
            libc::_exit(3)
        }
        #[cfg(not(unix))]
        std::process::exit(3);
    }
}
/// How every message about missing conversation memory begins: the machine has no room for
/// more tokens. An answer to the caller, not a fault of the backend.
pub const NO_ROOM: &str = "out of conversation memory";

/// How long an idle engine waits before it looks again whether there is memory for the proof of
/// longer conversations ([`Backend::prove_longer`]).
const PROVE_AGAIN: Duration = Duration::from_secs(2);

/// Whether a message says so, also from inside another one.
fn no_room(message: &str) -> bool {
    message.contains(NO_ROOM)
}

fn checked<E: std::fmt::Display>(e: E) -> String {
    let message = e.to_string();
    audit_failure(&message);
    message
}
pub(crate) fn backend_error(error: impl std::fmt::Display) -> ModelError {
    ModelError::Backend(checked(error))
}

/// [`RowModel`] of `moe-draft` on a [`Backend`] of `moe-core`. The row of `moe-draft` carries
/// its input token, the row of `moe-core` does not; this is the place where they meet.
pub(crate) struct Adapter<B: Backend> {
    pub(crate) core: Rc<RefCell<Core<B>>>,
    pub(crate) shared: Rc<Shared>,
    pub(crate) vocab: u32,
    pub(crate) mtp_depth: u32,
    /// Draw MTP draft tokens with the sampler of the conversation (else greedily).
    pub(crate) mtp_coupled: bool,
    /// Let the backend draw the tokens of writing rows (else read the logits and draw here).
    pub(crate) backend_picks: bool,
    /// The clock passes and draft steps are timed with (the driver's clock).
    pub(crate) clock: moe_draft::SharedClock,
    /// Seconds of the last draft that belong to the pass behind it.
    pub(crate) ahead_s: f64,
}

impl<B: Backend> RowModel for Adapter<B> {
    type Error = ModelError;

    fn vocab_size(&self) -> u32 {
        self.vocab
    }

    fn prefill(&mut self, conversation: u64, tokens: &[u32]) -> Result<(), ModelError> {
        // The worker has read the prompt in chunks already; only check that it did.
        let core = self.core.borrow();
        match core.convs.get(&conversation) {
            Some(rec) if rec.tokens == tokens => Ok(()),
            Some(rec) => Err(ModelError::State(format!(
                "conversation {conversation} holds {} tokens, the prompt needs {}",
                rec.tokens.len(),
                tokens.len()
            ))),
            None => Err(ModelError::State(format!(
                "conversation {conversation} is not open"
            ))),
        }
    }

    fn run_pass(
        &mut self,
        rows: &[moe_draft::Row],
        picker: &dyn TokenPicker,
        picked: &mut Vec<u32>,
    ) -> Result<(), ModelError> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let started = self.clock.seconds();
        self.shared.row_logprobs.borrow_mut().clear();
        self.shared.error.borrow_mut().take();
        picked.clear();
        let as_request = |r: &moe_draft::Row, logits: bool| RowRequest {
            row: Row {
                conversation: r.conversation,
                position: r.position,
                parent: r.parent,
            },
            token: r.token,
            logits,
        };
        if self.shared.masks.any_in(rows) {
            let logprobs = crate::masked::run_pass(
                core,
                &self.shared.masks,
                &self.shared.picks.borrow(),
                rows,
                self.vocab,
                self.backend_picks,
                picked,
            )?;
            *self.shared.row_logprobs.borrow_mut() = logprobs;
        } else if self.backend_picks {
            // The backend draws every token itself; full logits only for log probabilities.
            let picks = self.shared.picks.borrow();
            let mut requests = Vec::with_capacity(rows.len());
            let mut specs = Vec::with_capacity(rows.len());
            for r in rows {
                let entry = picks.get(&r.conversation).ok_or_else(|| {
                    ModelError::State(format!("conversation {} has no sampler", r.conversation))
                })?;
                requests.push(as_request(r, entry.logprobs.is_some()));
                specs.push(Some(PickSpec {
                    params: &entry.params,
                    seed: entry.seed,
                    position: r.position + 1,
                }));
            }
            let pass = core
                .backend
                .forward_picked(&requests, &specs, &core.options)
                .map_err(backend_error)?;
            let mut row_logprobs = self.shared.row_logprobs.borrow_mut();
            for (index, r) in rows.iter().enumerate() {
                let pick = match pass.picks.get(index) {
                    Some(Some(Ok(pick))) => *pick,
                    Some(Some(Err(error))) => {
                        return Err(ModelError::Sample(format!("sampling failed: {error}")));
                    }
                    _ => {
                        return Err(ModelError::Backend(format!(
                            "the pass drew no token for row {index}"
                        )));
                    }
                };
                if pick.token >= self.vocab {
                    return Err(ModelError::Backend(format!(
                        "the backend drew token {} outside the vocabulary",
                        pick.token
                    )));
                }
                core.counters.picked_rows += 1;
                if !matches!(pick.method, HeadMethod::FullLogits) {
                    core.counters.head_shortcuts += 1;
                }
                let entry = &picks[&r.conversation];
                let logprob = match entry.logprobs {
                    None => None,
                    Some(top) => {
                        let logits = pass.output.logits(index).ok_or_else(|| {
                            ModelError::Backend(format!(
                                "the pass returned no logits for row {index}"
                            ))
                        })?;
                        core.counters.logit_rows_read += 1;
                        Some(model_logprob(logits, entry, pick.token, top)?)
                    }
                };
                row_logprobs.push(logprob);
                picked.push(pick.token);
            }
        } else {
            // The logits of every row come to the host and the picker draws from them.
            let requests: Vec<RowRequest> = rows.iter().map(|r| as_request(r, true)).collect();
            let output = core
                .backend
                .forward(&requests, &core.options)
                .map_err(backend_error)?;
            core.pass_logits.clear();
            for (index, row) in rows.iter().enumerate() {
                let logits = output.logits(index).ok_or_else(|| {
                    ModelError::Backend(format!("the pass returned no logits for row {index}"))
                })?;
                if logits.len() != self.vocab as usize {
                    return Err(ModelError::Backend(format!(
                        "row {index} has {} logits, the vocabulary {}",
                        logits.len(),
                        self.vocab
                    )));
                }
                core.counters.logit_rows_read += 1;
                if core.keep_logits {
                    core.pass_logits.extend_from_slice(logits);
                }
                picked.push(picker.pick(row.conversation, row.position + 1, logits));
            }
            if let Some(message) = self.shared.error.borrow_mut().take() {
                return Err(ModelError::Sample(message));
            }
        }
        // With what was computed together with the draft before, without the draft behind it.
        self.ahead_s -= core.backend.behind_seconds();
        let seconds = self.clock.seconds() - started + self.ahead_s;
        core.counters.pass_seconds += seconds;
        let n = rows.len().clamp(1, 64);
        if core.counters.passes_by_rows.len() < n {
            core.counters.passes_by_rows.resize(n, (0, 0.0));
        }
        core.counters.passes_by_rows[n - 1].0 += 1;
        core.counters.passes_by_rows[n - 1].1 += seconds;
        core.rows.clear();
        core.rows.extend_from_slice(rows);
        core.picked.clone_from(picked);
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), ModelError> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        core.backend.commit(accepted).map_err(backend_error)?;
        let mut row_logprobs = self.shared.row_logprobs.borrow_mut();
        for &index in accepted {
            let row = core
                .rows
                .get(index as usize)
                .ok_or_else(|| ModelError::State(format!("row {index} is not in the pass")))?;
            let rec = core.convs.get_mut(&row.conversation).ok_or_else(|| {
                ModelError::State(format!("conversation {} is not open", row.conversation))
            })?;
            rec.tokens.push(row.token);
            if let Some(&token) = core.picked.get(index as usize) {
                let masks = &self.shared.masks;
                masks.commit(row.conversation, row.position + 1, token);
            }
            if core.keep_logits {
                let vocab = self.vocab as usize;
                let at = index as usize * vocab;
                let logits = core.pass_logits.get(at..at + vocab).ok_or_else(|| {
                    ModelError::State(format!("accepted row {index} has no logits"))
                })?;
                let token = core.picked.get(index as usize).copied().unwrap_or(0);
                core.accepted
                    .push((row.position + 1, token, logits.to_vec()));
            }
            if let Some(logprob) = row_logprobs.get_mut(index as usize).and_then(Option::take) {
                self.shared
                    .logprobs
                    .borrow_mut()
                    .insert((row.conversation, row.position + 1), logprob);
            }
        }
        let mut asks = Vec::new();
        for request in requests {
            if self.mtp_depth == 0 || request.depth == 0 {
                continue;
            }
            let (Some(row), Some(&first)) = (
                core.rows.get(request.row as usize).copied(),
                core.picked.get(request.row as usize),
            ) else {
                continue;
            };
            // The MTP block drafts from the committed end of the conversation.
            let at_end = core
                .convs
                .get(&row.conversation)
                .is_some_and(|rec| rec.tokens.len() as u64 == row.position + 1);
            if !at_end || self.shared.masks.has_failed(row.conversation) {
                continue;
            }
            let ask = DraftAsk {
                conversation: row.conversation,
                first_token: first,
                steps: request.depth.min(self.mtp_depth) as usize,
            };
            asks.push((request.row, request.pair, ask));
        }
        let together = if self.mtp_coupled {
            core.backend.drafts_together().max(1)
        } else {
            1
        };
        let mut single = Vec::new();
        for group in asks.chunks(together) {
            if group.len() < 2 {
                single.extend_from_slice(group);
                continue;
            }
            let started = self.clock.seconds();
            core.backend.expect_pair(false);
            self.ahead_s = 0.0;
            let wanted: Vec<DraftAsk> = group.iter().map(|(_, _, ask)| *ask).collect();
            let mut picker = MtpPicker(&self.shared);
            match core.backend.mtp_draft_group(&wanted, &mut picker) {
                Ok(all) => {
                    let steps = all.iter().map(|d| d.tokens.len()).sum::<usize>();
                    let per_step = (self.clock.seconds() - started) / steps.max(1) as f64;
                    core.counters.mtp_groups += 1;
                    for ((row, _, _), draft) in group.iter().zip(all) {
                        let seconds = per_step * draft.tokens.len() as f64;
                        let picked = draft.picked().then_some(draft.probabilities);
                        drafts.push(core.drafted(*row, picked, &draft.tokens, seconds));
                    }
                }
                // As below, for all of them.
                Err(e) => {
                    audit_failure(&e);
                    core.counters.mtp_errors += 1;
                }
            }
        }
        for (row, pair, ask) in single {
            let started = self.clock.seconds();
            // The pass will ask for logits where the engine draws or reports probabilities; one
            // computed ahead without them would be computed for nothing.
            let drawn = self.backend_picks && {
                let picks = self.shared.picks.borrow();
                (picks.get(&ask.conversation)).is_some_and(|p| p.logprobs.is_none())
            };
            core.backend.expect_pair(pair && drawn);
            let result = if self.mtp_coupled {
                let mut picker = MtpPicker(&self.shared);
                core.backend
                    .mtp_draft_with(ask.conversation, ask.first_token, ask.steps, &mut picker)
                    .map(|draft| (draft.picked().then_some(draft.probabilities), draft.tokens))
            } else {
                core.backend
                    .mtp_draft(ask.conversation, ask.first_token, ask.steps)
                    .map(|draft| (None, draft.tokens))
            };
            match result {
                Ok((probabilities, tokens)) => {
                    self.ahead_s = core.backend.ahead_seconds();
                    let behind = core.backend.behind_seconds();
                    let seconds = (self.clock.seconds() - started - self.ahead_s + behind).max(0.0);
                    drafts.push(core.drafted(row, probabilities, &tokens, seconds));
                }
                // A failed draft costs speed, not correctness: write on without it.
                Err(e) => {
                    audit_failure(&e);
                    core.counters.mtp_errors += 1;
                }
            }
        }
        Ok(())
    }

    fn max_draft_depth(&self) -> u32 {
        self.mtp_depth
    }

    fn ahead_seconds(&mut self) -> f64 {
        std::mem::take(&mut self.ahead_s)
    }

    fn draft_step_cost_s(&self) -> f64 {
        if self.mtp_depth > 0 {
            CostTable::PLANNING_MODEL_DRAFT_STEP_S
        } else {
            0.0
        }
    }

    fn release(&mut self, _conversation: u64) {
        // The worker decides when a conversation leaves the backend: finished conversations
        // are held for prefix reuse.
    }
}

/// Conversations in a pass while a long answer has a row in every one
/// ([`EngineConfig::long_answer_after`]): a pass of four rows takes little more than half the
/// time of one with eight.
pub const LONG_PLACES: usize = 4;

/// A request that was admitted.
/// How [`Worker::prefill_step`] takes part in reading a prompt.
enum Turn<'a, C> {
    /// Begins and steps it alone.
    Alone,
    /// Only says what is to be read; `reserved` checkpoints are asked for by others already.
    Ask {
        request: &'a mut Option<PrefillRequest>,
        reserved: usize,
    },
    /// A step over several prompts was run; this is what it did for this one.
    Given { step: PrefillStep<C>, seconds: f64 },
}

/// Passes for answers that go first ([`EngineConfig::priority`]) for each one for all. Two give
/// them most of what there is to gain; the others wait for less than a fifth of a second.
const PASSES_AHEAD: u32 = 2;
/// The others are left out for no longer than this, however long the passes take.
const LEFT_OUT_FOR: Duration = Duration::from_millis(250);
/// A request that has waited this long is not overtaken any more.
const OVERTAKEN_FOR: Duration = Duration::from_secs(10);
/// A prompt passes one that is being read, or was before it, if it has at most this part of its
/// tokens left ([`EngineConfig::read_in_turns`]).
const MUCH_SHORTER: usize = 4;
/// So long a prompt lets others pass, and half as long as it was read itself.
const LETS_PASS_FOR: Duration = Duration::from_secs(10);
/// Reading stops where it can go on without loss: at the end of a chunk, or this long after,
/// which is a few submissions.
const CHUNK_JUST_ENDED: Duration = Duration::from_millis(300);
/// Tokens from which on a conversation slows a short one beside it down enough to matter
/// ([`Priority::Auto`]).
const LONG: usize = 100_000;

/// Tokens an answer that runs is left room for beyond its promise before the conversation of the
/// next request is fetched ([`EngineConfig::fetch_ahead`]): it should not pause for that.
const AHEAD_SPARE: u32 = 16_384;

/// How old a number may be that is only for the statistics or for work ahead of time.
const LOOK_EVERY: Duration = Duration::from_millis(250);

/// Most rows of a pass under [`PassRule::Cost`]: the widest the kernels compute at once.
const COST_ROWS: usize = 8;

/// Tokens left to read up to which a prompt is read together with others, and of all of them.
/// A chunk costs about as much as 700 more rows before its first one, so longer prompts gain
/// little and would keep the short ones waiting.
const JOIN_PROMPT: usize = 1024;
const JOIN_ROWS: usize = 4096;
/// Tokens two prompts may both begin with and still be read together, each for itself.
const JOIN_SHARED: usize = 512;

/// A request whose prompt was read in part before others were let pass or its memory was needed.
struct Begun {
    /// These two say which request it is.
    submitted: Instant,
    seed: u64,
    /// The conversation with what was read. It is idle meanwhile, so it may go to disk or be
    /// closed, but no other request goes on in it.
    conv: u64,
    /// What was held of the prompt when it came, and when it was let in first.
    cached: u32,
    admitted: Instant,
    read_for: Duration,
}

struct Job {
    /// Since when its prompt is read, and how long it was before others were let pass.
    reading_since: Instant,
    read_before: Duration,
    /// Gives way to every other request ([`EngineConfig::background`]).
    background: bool,
    conv: u64,
    request: Request,
    sink: Box<dyn Sink>,
    seed: u64,
    cached: u32,
    admitted: Instant,
    /// When the request was submitted; the time to the first token counts from here.
    submitted: Instant,
    prompt_time: Duration,
    /// Set once the prompt is read and the driver has the conversation.
    writing_since: Option<Instant>,
    sent: u32,
    /// Answer tokens the machine has promised room for; extended in pieces of
    /// [`ANSWER_ROOM`] while there is room.
    promised: u32,
    /// Writes no tokens until there is room for more ([`Worker::keep_promises`]).
    halted: bool,
    /// Pictures still to compute before the prompt can be read; `None`: not looked at yet.
    due: Option<VecDeque<usize>>,
    /// The prefill of the prompt, while it runs.
    prefill: Option<PrefillTask>,
    /// Ends of chunks where a long prompt can be resumed if it is broken off. Only the latest
    /// is kept, and none once the prompt is read.
    resume: Vec<usize>,
    /// Prompt tokens whose state is computed (committed or inside a running prefill).
    read: usize,
    /// Time from submission to the first token.
    first_token: Option<Duration>,
}

impl Job {
    /// Its prompt is not read together with others.
    fn alone(&self) -> bool {
        self.background || self.prefill.is_some() || !self.request.pictures.is_empty()
    }
}

#[derive(Default)]
struct Totals {
    requests: u64,
    completed: u64,
    cancelled: u64,
    failed: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    seeds_chosen: u64,
    last_seed: Option<u64>,
}

/// An answer being read as a prompt after it was written ([`Worker::settle_step`]).
struct Settling {
    conv: u64,
    task: PrefillTask,
    /// The conversation up to the point the reading ends at.
    tokens: Vec<u32>,
    /// Where it began.
    from: usize,
}

/// A conversation was written, or cannot be. Whoever waited for its memory can have it.
fn note_saved<B: Backend>(
    core: &mut Core<B>,
    blocked: &mut Option<usize>,
    (conv, len, edition): (u64, usize, u64),
    good: bool,
    counters: &mut DiskCounters,
) {
    let Some(on_disk) = &mut core.on_disk else {
        return;
    };
    // What was written is whole and has its own name. But it says nothing about a conversation
    // that has another text at this length by now.
    let same = core
        .convs
        .get(&conv)
        .is_some_and(|rec| rec.edition == edition);
    if good {
        counters.saved += 1;
        if same {
            on_disk.saved.insert(conv, len);
            on_disk.gone.remove(&conv);
        }
    } else {
        counters.save_errors += 1;
        if same {
            on_disk.refuse(conv, len);
        }
    }
    if on_disk.urgent == Some(conv) {
        on_disk.urgent = None;
        *blocked = None;
    }
    let convs = &core.convs;
    on_disk.saved.retain(|id, _| convs.contains_key(id));
    on_disk.refused.retain(|id, _| convs.contains_key(id));
    on_disk.gone.retain(|id, _| convs.contains_key(id));
}

/// The request whose conversation was looked for on disk is placed next.
fn release_fetched(
    disk: &mut Disk<Waiting>,
    waiting: &mut VecDeque<Waiting>,
    looked_up: &mut Vec<Instant>,
    blocked: &mut Option<usize>,
) {
    if let Some(f) = disk.fetching.take() {
        let waited = f.since.elapsed().as_secs_f64();
        disk.counters.fetch_seconds += waited;
        disk.counters.fetch_longest_s = disk.counters.fetch_longest_s.max(waited);
        done_looking(f.request, waiting, looked_up, blocked);
    }
}

/// Puts a request the disk has nothing more for back to its place: by the time it came, those
/// somebody waits for first.
fn done_looking(
    request: Waiting,
    waiting: &mut VecDeque<Waiting>,
    looked_up: &mut Vec<Instant>,
    blocked: &mut Option<usize>,
) {
    let order = |w: &Waiting| (!w.0.urgent, w.2);
    let place = (waiting.iter()).position(|w| order(w) > order(&request));
    looked_up.retain(|t| waiting.iter().any(|w| w.2 == *t));
    looked_up.push(request.2);
    waiting.insert(place.unwrap_or(waiting.len()), request);
    *blocked = None;
}

/// A request that waits, who gets its answer, and since when.
type Waiting = (Request, Box<dyn Sink>, Instant);

struct Worker<B: Backend> {
    config: EngineConfig,
    /// Rows per prefill chunk: the configuration's, else the backend's preference.
    prefill_chunk: usize,
    core: Rc<RefCell<Core<B>>>,
    shared: Rc<Shared>,
    driver: Driver<Adapter<B>, Picker>,
    /// Conversations whose prompts are being read together ([`EngineConfig::join_prompts`]).
    joint: Vec<u64>,
    waiting: VecDeque<Waiting>,
    /// Requests nobody waits for ([`EngineConfig::background`]). One of them moves to
    /// `waiting` when nothing else is there.
    background: VecDeque<Waiting>,
    /// If the reading of the first one of them was broken off: the conversation with what it
    /// has read.
    broken_off: Option<u64>,
    /// When the request that was broken off had come, and the tokens it found held when it was
    /// first let in. [`Worker::broken_off`] is of this one and no other.
    background_cached: Option<(Instant, u32)>,
    /// When the request in the background had its last pass.
    background_pass: Instant,
    /// Requests that wait with a part of their prompt read.
    begun: Vec<Begun>,
    /// When a chunk of the prompt being read ended ([`Worker::make_way`]).
    chunk_ended: Option<Instant>,
    /// A request came that was not looked for on disk yet.
    arrived: bool,
    /// The free memory when it was last asked for ([`Worker::tokens_left_lately`]).
    left_seen: std::cell::Cell<Option<(Instant, u64)>>,
    /// The bytes of idle conversations when they were last counted, and of how many conversations,
    /// tokens and checkpoints ([`Worker::held_bytes_lately`]).
    held_seen: std::cell::Cell<Option<(Instant, [u64; 3], u64)>>,
    /// The engine stops soon; conversations are written until then ([`Worker::save_before`]).
    save_until: Option<Instant>,
    /// Passes since the last one for all, and when that was ([`Worker::set_aside`]).
    ahead: u32,
    shared_pass: Instant,
    /// Conversations on disk ([`EngineConfig::disk`]).
    disk: Option<Disk<Waiting>>,
    /// The first waiting request has been looked for there.
    looked_up: Vec<Instant>,
    /// The request whose conversation was looked for before there was a place for it, and that
    /// conversation once it is here ([`EngineConfig::fetch_ahead`]).
    next_up: Option<(Instant, Option<u64>)>,
    /// When [`Worker::look_ahead`] last looked. It compares whole prompts.
    looked_ahead: Option<Instant>,
    /// The first waiting request found no room beside this many running ones; it is looked at
    /// again when one of them has ended.
    blocked: Option<usize>,
    /// The machine as a whole is short of memory: nothing is parked in it.
    short: bool,
    jobs: Vec<Job>,
    next_conv: u64,
    clock: u64,
    /// Conversations in host memory ([`EngineConfig::max_parked_bytes`]).
    lot: Lot,
    /// The conversation that finished last, while its answer may still be read again.
    to_settle: Option<u64>,
    settling: Option<Settling>,
    pictures: PictureShelf,
    /// Keys given to requests that came without one ([`EngineConfig::separate_keys`]).
    nameless: std::collections::HashSet<u64>,
    totals: Totals,
    stats: Arc<Mutex<EngineStats>>,
    queued: Arc<AtomicUsize>,
    /// Name of the device profile the gate started from (empty without one).
    cost_profile_name: String,
    /// Share of generated tokens missing from a short list above which the list is switched
    /// off for its conversation.
    shortlist_max_miss: f64,
    /// Most rows of a pass with drafts, unless they are weighed by their cost.
    max_draft_rows: usize,
    /// Passes still due before reading goes on, so that every writing conversation gets a row.
    owed_passes: usize,
    /// When those who wait were last told so.
    told: Instant,
}

/// A seed for a request that brought none. 53 bits, so that it survives JSON clients that
/// keep numbers as doubles and can be sent back to reproduce the output.
fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.write_u128(nanos);
    hasher.finish() >> 11
}

/// Saves a checkpoint at the committed length `position`, keeping at most
/// [`MAX_CHECKPOINTS`] spread over the conversation.
pub(crate) fn save_checkpoint<B: Backend>(
    backend: &mut B,
    conversation: u64,
    rec: &mut ConvRec<B::Checkpoint>,
    position: usize,
) -> Result<(), String> {
    if position == 0 || rec.checkpoints.last().is_some_and(|(p, _)| *p == position) {
        return Ok(());
    }
    let checkpoint = backend.checkpoint(conversation).map_err(checked)?;
    keep_checkpoint(rec, position, checkpoint);
    Ok(())
}

/// Adds a checkpoint at the committed length `position` (a prefill handed it out), keeping
/// at most [`MAX_CHECKPOINTS`] spread over the conversation.
pub(crate) fn keep_checkpoint<C>(rec: &mut ConvRec<C>, position: usize, checkpoint: C) {
    if position == 0 || rec.checkpoints.last().is_some_and(|(p, _)| *p >= position) {
        return;
    }
    if position > rec.tokens.len() {
        if rec.ahead.last().is_none_or(|(p, _)| *p < position) {
            rec.ahead.push((position, checkpoint));
            thin(&mut rec.ahead, &rec.pinned, MAX_CHECKPOINTS);
        }
        return;
    }
    rec.checkpoints.push((position, checkpoint));
    thin(&mut rec.checkpoints, &rec.pinned, MAX_CHECKPOINTS);
}

/// Moves the checkpoints a prefill handed out ahead of the committed length into the list
/// once that length is committed; drops those beyond it with `drop_rest`.
pub(crate) fn settle_checkpoints<C>(rec: &mut ConvRec<C>, drop_rest: bool) {
    let committed = rec.tokens.len();
    let ahead = std::mem::take(&mut rec.ahead);
    for (position, checkpoint) in ahead {
        if position <= committed {
            keep_checkpoint(rec, position, checkpoint);
        } else if !drop_rest {
            rec.ahead.push((position, checkpoint));
        }
    }
}

/// The reading of a prompt was broken off: these are the tokens that are committed.
fn broken_at<C>(rec: &mut ConvRec<C>, committed: &[u32]) {
    rec.tokens.clear();
    rec.tokens.extend_from_slice(committed);
    rec.checkpoints.retain(|(p, _)| *p <= committed.len());
    settle_checkpoints(rec, true);
}

/// Keeps at most `most`, spread over the conversation: drops the inner checkpoint whose
/// neighbours are closest together, never a pinned one.
fn thin<C>(checkpoints: &mut Vec<(usize, C)>, pinned: &[usize], most: usize) {
    while checkpoints.len() > most.max(2)
        && let Some(drop) = (1..checkpoints.len() - 1)
            .filter(|&i| !pinned.contains(&checkpoints[i].0))
            .min_by_key(|&i| checkpoints[i + 1].0 - checkpoints[i - 1].0)
    {
        checkpoints.remove(drop);
    }
}

/// Keeps at most `most` of the ascending lengths a prompt wants checkpoints at, spread like
/// [`thin`] does; the end of the prompt goes last.
fn spread(wanted: &mut Vec<usize>, most: usize, pinned: &[usize]) {
    while wanted.len() > most {
        let gap = |i: &usize| match *i {
            0 => wanted[1],
            i => wanted[i + 1] - wanted[i - 1],
        };
        let inner = 0..wanted.len() - 1;
        let drop = inner
            .clone()
            .filter(|&i| !pinned.contains(&wanted[i]))
            .min_by_key(gap)
            .or_else(|| inner.min_by_key(gap))
            .unwrap_or(0);
        wanted.remove(drop);
    }
}

/// How much keeping an idle conversation is worth: the tokens it saves when reused, divided
/// by how long ago it was used (in requests). The least valuable one is closed first, so a
/// long conversation survives a few short ones, but not forever.
fn keep_value<C>(rec: &ConvRec<C>, clock: u64) -> f64 {
    (rec.tokens.len() as f64 + 1.0) / (clock.saturating_sub(rec.last_used) as f64 + 1.0)
}

/// Bytes the backend holds for a conversation and its checkpoints, as far as it can tell.
fn conv_bytes<B: Backend>(backend: &B, id: u64, rec: &ConvRec<B::Checkpoint>) -> u64 {
    let state = backend.state_size(id).map_or(0, |s| s.total());
    let checkpoints: u64 = rec
        .checkpoints
        .iter()
        .chain(&rec.ahead)
        .map(|(_, c)| backend.checkpoint_bytes(c).unwrap_or(0))
        .sum();
    state + checkpoints
}

/// Bytes of the idle conversations.
fn held_bytes<B: Backend>(core: &Core<B>) -> u64 {
    core.convs
        .iter()
        .filter(|(_, rec)| !rec.busy)
        .map(|(&id, rec)| conv_bytes(&core.backend, id, rec))
        .sum()
}

/// Closes idle conversations, least valuable first ([`keep_value`]; with exact reuse the one
/// that was used longest ago), until at most `keep` are
/// left and, with `max_bytes` > 0, they hold at most `max_bytes` (as far as the backend can
/// tell, [`Backend::state_size`]). Called only when a conversation becomes idle; nothing is
/// closed for being idle, and a conversation that is read or written is never closed. With
/// room for several, the one that ended just now (used at `clock`) stays as long as another
/// can go: its next turn is the likeliest request, and by value alone a much longer one of
/// before would win for many turns.
fn evict<B: Backend>(core: &mut Core<B>, keep: usize, max_bytes: u64, clock: u64) {
    evict_to(core, keep, max_bytes, clock, |_, _| {});
}

/// [`evict`] with a last look at every conversation before it is closed.
fn evict_to<B: Backend>(
    core: &mut Core<B>,
    keep: usize,
    max_bytes: u64,
    clock: u64,
    mut before: impl FnMut(&mut Core<B>, u64),
) {
    loop {
        let idle = core.convs.values().filter(|rec| !rec.busy).count();
        let over_count = idle > keep;
        let spare_last = keep > 1 && idle > 1;
        let over_bytes = max_bytes > 0 && idle > 0 && held_bytes(core) > max_bytes;
        if !over_count && !over_bytes {
            return;
        }
        if !over_count {
            core.counters.byte_evictions += 1;
        }
        let exact = core.exact;
        let Some(victim) = core
            .convs
            .iter()
            .filter(|(_, rec)| !rec.busy && !(spare_last && rec.last_used == clock))
            .min_by(|(a_id, a), (b_id, b)| {
                // Few places, one per chat: the last chats stay, however short they are.
                let value = |rec| if exact { 0.0 } else { keep_value(rec, clock) };
                value(a)
                    .total_cmp(&value(b))
                    .then(a.last_used.cmp(&b.last_used))
                    .then(a_id.cmp(b_id))
            })
            .map(|(&id, _)| id)
        else {
            return;
        };
        close_idle(core, victim, &mut before);
    }
}

/// Closes an idle conversation after a last look at it.
fn close_idle<B: Backend>(
    core: &mut Core<B>,
    victim: u64,
    before: &mut impl FnMut(&mut Core<B>, u64),
) {
    before(core, victim);
    if let Some(rec) = core.convs.remove(&victim) {
        // What can be gone on from; the rest is read anyway.
        let end = rec.checkpoints.last().map_or(rec.tokens.len(), |c| c.0);
        core.gone.add(&rec.tokens[..end.min(rec.tokens.len())]);
    }
    let _ = core.backend.close(victim).inspect_err(|e| audit_failure(e));
    core.counters.evictions += 1;
}

/// Closes a conversation whose state is unknown after `error`: nobody may go on from it.
fn lost<B: Backend>(core: &mut Core<B>, conv: u64, error: impl std::fmt::Display) -> String {
    let message = checked(error);
    core.convs.remove(&conv);
    let _ = core.backend.close(conv).inspect_err(|e| audit_failure(e));
    message
}

/// Requests a long conversation ([`EngineConfig::costly_tokens`]) is held for without a turn of its own. A client that
/// condenses its conversation sends other requests in between, and goes on with the long one
/// if they fail.
const COSTLY_REQUESTS: u64 = 8;

/// Whether an idle conversation is to outlast all others: it has `from` tokens or
/// more and was used lately.
fn costly<C>(rec: &ConvRec<C>, clock: u64, from: usize) -> bool {
    // The clock ticks at the start and at the end of a request.
    rec.tokens.len() >= from && clock.saturating_sub(rec.last_used) <= 2 * COSTLY_REQUESTS
}

/// How much longer reading a long conversation again takes than getting it from a hard disk: about
/// six minutes against forty seconds with 500,000 tokens. One the disk did not take, because of
/// its daily limit, stays that much longer.
const READ_AGAIN: f64 = 8.0;

/// The least valuable idle conversation ([`keep_value`]), a [`costly`] one last. With `spare_last` the one that ended
/// last stays while another can go: its next turn is the likeliest request.
fn least_idle<B: Backend>(core: &Core<B>, clock: u64, spare_last: bool) -> Option<u64> {
    let idle = || core.convs.iter().filter(|(_, rec)| !rec.busy);
    let last = idle()
        .max_by_key(|(id, rec)| (rec.last_used, **id))
        .map(|(&id, _)| id)
        .filter(|id| {
            spare_last && idle().any(|(other, rec)| other != id && !costly(rec, clock, core.costly))
        });
    let value = |id: &u64, rec: &ConvRec<B::Checkpoint>| {
        let end = rec.checkpoints.last().map_or(0, |c| c.0);
        let lost = (core.on_disk.as_ref()).is_some_and(|d| d.refused.get(id) == Some(&end));
        keep_value(rec, clock) * if lost { READ_AGAIN } else { 1.0 }
    };
    idle()
        .filter(|(id, _)| Some(**id) != last)
        .min_by(|(a_id, a), (b_id, b)| {
            costly(a, clock, core.costly)
                .cmp(&costly(b, clock, core.costly))
                .then((value(a_id, a)).total_cmp(&value(b_id, b)))
                .then(a.last_used.cmp(&b.last_used))
                .then(a_id.cmp(b_id))
        })
        .map(|(&id, _)| id)
}

/// The least valuable idle conversation that is on disk as it is: its memory is there at once and
/// it comes back. `None`: there is none but the one that ended last.
fn saved_idle<B: Backend>(core: &Core<B>, clock: u64) -> Option<u64> {
    let on_disk = core.on_disk.as_ref()?;
    let idle = || core.convs.iter().filter(|(_, rec)| !rec.busy);
    let last = idle().max_by_key(|(id, rec)| (rec.last_used, **id))?.0;
    idle()
        .filter(|(id, rec)| {
            let end = rec.checkpoints.last().map(|c| c.0);
            *id != last && end.is_some() && on_disk.saved.get(id).copied() == end
        })
        .min_by(|(_, a), (_, b)| keep_value(a, clock).total_cmp(&keep_value(b, clock)))
        .map(|(&id, _)| id)
}

/// The conversation somebody waits for until it is written ([`OnDisk::urgent`]), if it is still
/// there and idle.
fn waits_to_be_saved<B: Backend>(core: &Core<B>) -> Option<u64> {
    let id = core.on_disk.as_ref()?.urgent?;
    core.convs.get(&id).filter(|rec| !rec.busy).map(|_| id)
}

/// Ends a request that was not let in.
fn end_unread(request: &Request, mut sink: Box<dyn Sink>, message: &str) {
    sink.send(Event::End(Summary {
        finish: Finish::Error(message.to_owned()),
        prompt_tokens: u32::try_from(request.prompt.len()).unwrap_or(u32::MAX),
        cached_tokens: 0,
        completion_tokens: 0,
        prompt_time: Duration::ZERO,
        generation_time: Duration::ZERO,
        first_token_time: None,
        seed: request.seed.unwrap_or(0),
    }));
}

/// Gives memory back because it is needed, one step: what is parked goes first (it lies in the
/// same memory), then the buffers for reading prompts unless a prompt is read or about to be
/// (`reading`), then the least valuable idle conversation, which is not parked. `false`: only
/// conversations in use are left; or, if the caller `can_wait`, that conversation has to be
/// written to disk first ([`OnDisk::urgent`]).
fn free_one<B: Backend>(
    core: &mut Core<B>,
    lot: &mut Lot,
    clock: u64,
    reading: bool,
    can_wait: bool,
) -> bool {
    if lot.drop_oldest() {
        return true;
    }
    if !reading {
        match core.backend.spare_buffers() {
            Ok(true) => {
                core.counters.buffers_spared += 1;
                return true;
            }
            Ok(false) => {}
            Err(e) => audit_failure(e),
        }
    }
    let Some(victim) = least_idle(core, clock, true) else {
        return false;
    };
    let end = core.convs[&victim].checkpoints.last().map_or(0, |c| c.0);
    // One that comes back from disk is no reason to take memory from the rest of the machine.
    let kept = core.on_disk.as_ref().is_some_and(|d| {
        end >= d.min_tokens
            && d.refused.get(&victim) != Some(&end)
            && !crate::pictures::any(&core.convs[&victim].tokens)
    });
    if !kept
        && costly(&core.convs[&victim], clock, core.costly)
        && core.backend.dip_into_reserve(true)
    {
        core.counters.reserve_opened += 1;
        return true;
    }
    if can_wait
        && let Some(disk) = &mut core.on_disk
        && disk.wants(victim, end)
        && !crate::pictures::any(&core.convs[&victim].tokens)
    {
        disk.urgent = Some(victim);
        return false;
    }
    close_idle(core, victim, &mut |_, _| {});
    core.counters.room_evictions += 1;
    true
}

/// One step back above the reserve ([`Backend::below_reserve`]): what is parked, buffers for
/// reading, then an idle conversation that is neither [`costly`] nor the one that ended last.
fn refill_reserve<B: Backend>(core: &mut Core<B>, lot: &mut Lot, clock: u64, reading: bool) {
    if lot.drop_oldest() {
        return;
    }
    if !reading {
        match core.backend.spare_buffers() {
            Ok(true) => {
                core.counters.buffers_spared += 1;
                return;
            }
            Ok(false) => {}
            Err(e) => audit_failure(e),
        }
    }
    let idle = || core.convs.iter().filter(|(_, rec)| !rec.busy);
    let last = idle()
        .max_by_key(|(id, rec)| (rec.last_used, **id))
        .map(|(&id, _)| id);
    let victim = idle()
        .filter(|(id, rec)| Some(**id) != last && !costly(rec, clock, core.costly))
        .min_by(|(_, a), (_, b)| keep_value(a, clock).total_cmp(&keep_value(b, clock)))
        .map(|(&id, _)| id);
    if let Some(victim) = victim {
        close_idle(core, victim, &mut |_, _| {});
        core.counters.room_evictions += 1;
    }
}

/// Room for `tokens` more tokens, giving back what is idle where the machine has no more
/// memory. `false`: only conversations in use are left.
fn make_room<B: Backend>(
    core: &mut Core<B>,
    lot: &mut Lot,
    tokens: u64,
    clock: u64,
    reading: bool,
    can_wait: bool,
) -> Result<bool, String> {
    loop {
        if core.backend.make_room(tokens).map_err(checked)? {
            return Ok(true);
        }
        if !free_one(core, lot, clock, reading, can_wait) {
            return Ok(false);
        }
    }
}

/// Places for one more conversation with checkpoints of its own: with everything held
/// ([`HOLD_ALL`]) the number of recurrent states is the limit. Checkpoints inside idle
/// conversations go first, one each stays; then whole conversations.
fn make_place<B: Backend>(core: &mut Core<B>, clock: u64) {
    const NEW: usize = 3;
    while let Some(capacity) = core.backend.checkpoint_capacity() {
        let held: usize = core
            .convs
            .values()
            .map(|r| r.checkpoints.len() + r.ahead.len())
            .sum();
        if held + NEW <= capacity {
            return;
        }
        if core.thin_idle() {
            continue;
        }
        let Some(victim) = least_idle(core, clock, true) else {
            return;
        };
        close_idle(core, victim, &mut |_, _| {});
    }
}

/// Tokens the running requests hold, and those they were promised and have not taken yet.
fn promises<B: Backend>(jobs: &[Job], core: &Core<B>) -> (u64, u64) {
    let (mut held, mut open) = (0u64, 0u64);
    for j in jobs {
        let has = core.backend.committed_len(j.conv).unwrap_or(0);
        let has = has.max(j.read as u64);
        let all = j.request.prompt.len() as u64 + u64::from(j.promised);
        held += has;
        open += all.saturating_sub(has);
    }
    (held, open)
}

/// What the machine has for a request.
enum Room {
    Now,
    Later,
    Never(String),
}

/// Tokens of an answer a request must have room for when it begins, and by which its room is
/// extended.
const ANSWER_ROOM: u32 = 1024;
/// Tokens the answer to a request must have room for when it begins; `written` of them are
/// computed once more.
fn answer_room(request: &Request, written: u32) -> u32 {
    request.max_tokens.min(written.saturating_add(ANSWER_ROOM))
}

/// Tokens a pass may add to a conversation, drafts included.
const PASS_ROOM: u32 = 16;

/// A held conversation and what a new prompt could reuse of it.
struct Candidate {
    id: u64,
    /// Prompt tokens that can be kept.
    reuse: usize,
    /// Index of the checkpoint to return to; `None` if the whole conversation is a prefix of
    /// the prompt.
    checkpoint: Option<usize>,
    /// The conversation was last used under the key of the new request.
    same_key: bool,
    last_used: u64,
}

/// The candidate with the longest reuse (only those under the request's key with `keyed`); on
/// a tie the one used most recently, then the lowest id. Returns (id, reuse, checkpoint).
fn best_candidate(candidates: &[Candidate], keyed: bool) -> Option<(u64, usize, Option<usize>)> {
    candidates
        .iter()
        .filter(|c| !keyed || c.same_key)
        .max_by(|a, b| {
            a.reuse
                .cmp(&b.reuse)
                .then(a.last_used.cmp(&b.last_used))
                .then(b.id.cmp(&a.id))
        })
        .map(|c| (c.id, c.reuse, c.checkpoint))
}

impl<B: Backend> Worker<B> {
    fn new(
        backend: B,
        config: EngineConfig,
        stats: Arc<Mutex<EngineStats>>,
        queued: Arc<AtomicUsize>,
        clock: moe_draft::SharedClock,
    ) -> Self {
        let prefill_chunk = effective_prefill_chunk(&config, &backend);
        let desc = backend.desc();
        let vocab = u32::try_from(desc.vocab).unwrap_or(u32::MAX);
        // A given frequency list is on every short list as a whole. Of the built-in one the
        // first `shortlist_builtin` tokens are; the following ones fill the places a
        // conversation leaves free, up to `shortlist_fill`.
        let shortlist = if config.shortlist_frequent.is_empty() {
            let ranked = crate::frequent::builtin_frequent(
                desc.family(),
                desc.vocab,
                config.shortlist_builtin.max(config.shortlist_fill),
            );
            crate::shortlist::DraftShortlist::with_fill(
                &ranked,
                config.shortlist_builtin,
                crate::shortlist::DEFAULT_CONTEXT,
                config.shortlist_fill,
            )
        } else {
            crate::shortlist::DraftShortlist::new(
                &config.shortlist_frequent,
                crate::shortlist::DEFAULT_FREQUENT,
                crate::shortlist::DEFAULT_CONTEXT,
            )
        };
        let drafting = config.draft != Policy::Off;
        let mtp_depth = match (&desc.mtp, drafting && config.mtp) {
            (Some(mtp), true) => u32::try_from(mtp.depth).unwrap_or(u32::MAX),
            _ => 0,
        };
        let core = Rc::new(RefCell::new(Core::new(
            backend,
            PassOptions {
                mtp_context: mtp_depth > 0,
            },
        )));
        core.borrow_mut().hold_all = config.max_held >= HOLD_ALL;
        core.borrow_mut().costly = config.costly_tokens.max(1);
        if config.exact_reuse.is_some() {
            let mut core = core.borrow_mut();
            core.exact = true;
            if let Some(capacity) = core.backend.checkpoint_capacity()
                && config.max_active > 1
            {
                let share = if config.max_held >= HOLD_ALL {
                    4
                } else {
                    capacity / (config.max_active + config.max_held)
                };
                core.share = share.clamp(2, MAX_CHECKPOINTS);
            }
        }
        let mut disk = None;
        if let Some(options) = &config.disk
            && config.exact_reuse.is_some()
            && let Some(page) = core.borrow().backend.page_size()
        {
            let mut shelf = options.shelf.clone();
            // A conversation without the rows of the block that proposes drafts cannot go on with
            // it, nor the other way round: each kind is read again from its text by the other.
            if mtp_depth == 0 && core.borrow().backend.desc().mtp.is_some() {
                shelf.origin.push_str("\ndrafts: without the block");
            }
            match Disk::start(shelf, page, options.under_way) {
                Ok(started) => disk = Some(started),
                Err(e) => {
                    use std::io::Write as _;
                    let _ = writeln!(std::io::stderr(), "conversations stay in memory only: {e}");
                }
            }
        }
        core.borrow_mut().on_disk = disk.as_ref().map(|_| OnDisk {
            min_tokens: config.disk.as_ref().map_or(0, |o| o.min_tokens.max(1)),
            saved: HashMap::new(),
            refused: HashMap::new(),
            refused_since: None,
            gone: HashMap::new(),
            urgent: None,
            page_bytes: 0,
            state_bytes: 0,
            pace: (200e6, 1.0),
        });
        let lot = Lot {
            max_bytes: config.max_parked_bytes,
            separate: config.separate_keys,
            ..Lot::default()
        };
        let shared = Rc::new(Shared::with_shortlist(shortlist));
        let adapter = Adapter {
            core: Rc::clone(&core),
            shared: Rc::clone(&shared),
            vocab,
            mtp_depth,
            mtp_coupled: config.mtp_coupled,
            backend_picks: config.backend_picks,
            clock: Arc::clone(&clock),
            ahead_s: 0.0,
        };
        let device_cost = crate::cost::resolve(&config.cost, &config.backend_name);
        // The profile's limit of rows per pass with drafts (passes of more
        // rows cost far more per row on that device).
        let max_rows = config
            .max_draft_rows
            .or_else(|| device_cost.as_ref().and_then(|c| c.max_rows))
            .map_or(config.max_rows_per_pass, |m| {
                m.min(config.max_rows_per_pass)
            })
            .max(1);
        let mut driver = Driver::new(
            adapter,
            Picker(Rc::clone(&shared)),
            DriverConfig {
                policy: config.draft,
                max_rows_per_pass: max_rows,
                conversations_per_pass: config.conversations_per_pass,
                draft_conversations: config.draft_conversations,
                measure_pass_time: true,
                // Not the profile's limit: that one weighs guesses, a copied chain is
                // confirmed. The limit of the engine holds, it keeps the bits.
                copy: moe_draft::CopyConfig {
                    max_rows: config.copy.max_rows.min(config.max_rows_per_pass),
                    wide_rows: config.copy.wide_rows.min(config.max_rows_per_pass),
                    ..config.copy
                },
                sure_source: config.sure_source,
                ..DriverConfig::default()
            },
        );
        driver.set_clock(clock);
        // Source 0 of the gate is the model's own draft head.
        driver.gate_mut().set_claim_reading(0, config.mtp_claims);
        if let Some(cost) = &device_cost {
            driver
                .gate_mut()
                .set_cost_profile(Some(cost.profile.clone()));
            if mtp_depth > 0 {
                driver.gate_mut().set_step_cost(0, cost.draft_step_s);
                if let Some(times) = config.mtp_chain_s {
                    driver.gate_mut().set_chain_times(times);
                }
            }
        }
        driver.gate_mut().set_width_probes(config.probe_widths);
        driver.gate_mut().set_draft_probes(config.probe_drafts);
        if drafting {
            // Cannot fail: the driver takes far more sources than these.
            if config.lookup {
                let _ = driver.add_source(Box::new(LookupSource::new(LookupConfig::default())));
            }
            let _ = driver.add_source(Box::new(PredictionSource(Rc::clone(&shared))));
        }
        // Above this share of generated tokens missing from a short list, drafting from the
        // whole vocabulary is faster: from the device's profile if it names both draft steps.
        let shortlist_max_miss = device_cost
            .as_ref()
            .and_then(crate::cost::DeviceCost::shortlist_max_miss)
            .unwrap_or(config.shortlist_max_miss);
        // No share is above 1.
        let shortlist_max_miss = if config.shortlist_keep {
            1.0
        } else {
            shortlist_max_miss
        };
        Worker {
            shortlist_max_miss,
            max_draft_rows: max_rows,
            owed_passes: 0,
            told: Instant::now(),
            cost_profile_name: device_cost.map(|c| c.name).unwrap_or_default(),
            config,
            prefill_chunk,
            core,
            shared,
            driver,
            waiting: VecDeque::new(),
            background: VecDeque::new(),
            broken_off: None,
            background_cached: None,
            background_pass: Instant::now(),
            begun: Vec::new(),
            chunk_ended: None,
            arrived: false,
            left_seen: std::cell::Cell::new(None),
            held_seen: std::cell::Cell::new(None),
            save_until: None,
            ahead: 0,
            shared_pass: Instant::now(),
            blocked: None,
            disk,
            looked_up: Vec::new(),
            next_up: None,
            looked_ahead: None,
            short: false,
            jobs: Vec::new(),
            next_conv: 1,
            clock: 0,
            lot,
            nameless: std::collections::HashSet::new(),
            to_settle: None,
            settling: None,
            pictures: PictureShelf::default(),
            joint: Vec::new(),
            totals: Totals::default(),
            stats,
            queued,
        }
    }

    fn idle(&self) -> bool {
        self.jobs.is_empty() && self.waiting.is_empty() && self.background.is_empty()
    }

    fn enqueue(&mut self, mut request: Request, sink: Box<dyn Sink>, at: Instant) {
        request.urgent &= self.config.priority != Priority::Off;
        self.arrived = true;
        if self.config.separate_keys {
            if self.idle() && !self.asks_the_disk() {
                self.nameless.clear();
            }
            if request.common {
                request.cache_key = None;
            } else if request.cache_key.is_none() {
                // One of its own: it has to find what was read of it if it is broken off.
                let key = fresh_seed();
                self.nameless.insert(key);
                request.cache_key = Some(key);
            }
        }
        if self.config.background && request.background {
            self.background.push_back((request, sink, at));
        } else if self.is_urgent(&request) {
            // Before those that nobody marked, but not before one that has waited long, nor
            // before the first one if it was looked at already.
            let begun = usize::from(self.first_looked_up() || self.blocked.is_some());
            let stays = |w: &Waiting| self.is_urgent(&w.0) || w.2.elapsed() > OVERTAKEN_FOR;
            let after = self.waiting.iter().rposition(stays).map_or(0, |i| i + 1);
            let place = after.max(begun).min(self.waiting.len());
            self.waiting.insert(place, (request, sink, at));
        } else {
            self.waiting.push_back((request, sink, at));
        }
    }

    /// Whether the first one that waits was looked for on disk: what came is not to go again
    /// before it is used.
    fn first_looked_up(&self) -> bool {
        (self.waiting.front()).is_some_and(|w| self.looked_up.contains(&w.2))
    }

    /// Whether the request asks to go first and that counts here.
    fn is_urgent(&self, request: &Request) -> bool {
        self.config.priority != Priority::Off && request.urgent
    }

    /// Leaves everybody out of the next pass but the answers that go first
    /// ([`EngineConfig::priority`]); returns who was left out. After [`PASSES_AHEAD`] such
    /// passes, or when the others have waited for [`LEFT_OUT_FOR`], there is one for all.
    /// `long` has a row in every pass ([`EngineConfig::long_answer_after`]), and the request in
    /// the background is not concerned: it stops while others write.
    fn set_aside(&mut self, long: Option<u64>) -> Vec<u64> {
        if self.config.priority == Priority::Off {
            return Vec::new();
        }
        let writing: Vec<&Job> = self
            .jobs
            .iter()
            .filter(|j| j.writing_since.is_some() && !self.driver.is_paused(j.conv))
            .collect();
        let len = |j: &Job| j.request.prompt.len() + j.sent as usize;
        let longest = writing.iter().map(|j| len(j)).max().unwrap_or(0);
        let short = |j: &Job| {
            self.config.priority == Priority::Auto && longest >= LONG && len(j) <= longest / 4
        };
        let first = |j: &Job| j.sent < FIRST_TOKENS && (self.is_urgent(&j.request) || short(j));
        let others: Vec<u64> = writing
            .iter()
            .filter(|j| !first(j) && Some(j.conv) != long)
            .map(|j| j.conv)
            .collect();
        let none = others.is_empty() || !writing.iter().any(|j| first(j));
        if none || self.ahead >= PASSES_AHEAD || self.shared_pass.elapsed() > LEFT_OUT_FOR {
            self.ahead = 0;
            self.shared_pass = Instant::now();
            return Vec::new();
        }
        self.ahead += 1;
        self.core.borrow_mut().counters.priority_passes += 1;
        for &conv in &others {
            self.driver.set_paused(conv, true);
        }
        others
    }

    /// The longest a conversation may be before a pass while longer ones are still to be
    /// proven ([`Backend::proven_len`]): no prompt is longer than the one that was proven, and
    /// the pass and a draft behind it stay within what was written there.
    fn proven_limit(&self) -> Option<usize> {
        let proven = self.core.borrow().backend.proven_len()?;
        let copy = &self.config.copy;
        let rows = (self.config.max_rows_per_pass)
            .max(copy.max_rows)
            .max(copy.wide_rows)
            .max(copy.blocks);
        Some(usize::try_from(proven).map_or(usize::MAX, |n| n.saturating_sub(rows + 32)))
    }

    /// Whether a request needs a length that is not proven yet. It has to stay in the queue, where
    /// [`Worker::wants_longer`] finds it: its conversation would come from the disk before the
    /// proof and take the memory that needs.
    fn too_long_yet(&self, request: &Request) -> bool {
        self.proven_limit()
            .is_some_and(|limit| request.prompt.len() > limit)
    }

    /// Whether the next request, or an answer being written, needs a length not yet proven.
    fn wants_longer(&self) -> bool {
        let Some(limit) = self.proven_limit() else {
            return false;
        };
        let core = self.core.borrow();
        self.waiting
            .front()
            .is_some_and(|w| w.0.prompt.len() > limit)
            || self.jobs.iter().any(|j| {
                core.backend
                    .committed_len(j.conv)
                    .is_some_and(|n| n > limit as u64)
            })
    }

    /// One round of the proof of longer conversations. Prompts under way must be read.
    /// Idle conversations make room for it; whoever `can_wait` has them written to disk first.
    /// `false`: there is no memory for it now, and nothing was proven.
    fn prove_round(&mut self, can_wait: bool) -> Result<bool, String> {
        // Finished conversations beyond the places that are left go first.
        self.park_rest();
        let proven = loop {
            let mut guard = self.core.borrow_mut();
            let core = &mut *guard;
            let message = match core.backend.prove_longer() {
                Ok(()) => break Ok(true),
                Err(e) => e.to_string(),
            };
            if !message.starts_with(NO_ROOM) {
                break Err(format!("proof of longer conversations: {message}"));
            }
            if !free_one(core, &mut self.lot, self.clock, false, can_wait) {
                break Ok(false);
            }
        };
        self.publish();
        proven
    }

    /// Proves longer conversations as soon as one is wanted. Everybody waits meanwhile, which
    /// is bounded; behind others the one that needs it would have no such bound.
    fn prove_wanted(&mut self) -> Result<(), String> {
        if !self.wants_longer() {
            return Ok(());
        }
        self.settle_for(None);
        // These are short enough. Nothing new is let in.
        while self.jobs.iter().any(|j| j.writing_since.is_none()) {
            self.prefill_one();
            // It may need memory of a conversation that is written first. Nobody else looks after
            // the disk here.
            if waits_to_be_saved(&self.core.borrow()).is_some() {
                self.tend_disk();
            }
        }
        while self.proven_limit().is_some() {
            if !self.prove_round(false)? {
                self.refuse_longer();
                break;
            }
        }
        Ok(())
    }

    /// Ends what needs a length that cannot be proven, because other programs or the
    /// conversations in use have the memory for it. The others go on.
    fn refuse_longer(&mut self) {
        let message = format!(
            "{NO_ROOM}: longer conversations are not proven on this device yet, and the proof has no room now; free memory or ask again later"
        );
        let Some(limit) = self.proven_limit() else {
            return;
        };
        for index in (0..self.jobs.len()).rev() {
            let written = self
                .core
                .borrow()
                .backend
                .committed_len(self.jobs[index].conv);
            if written.is_some_and(|n| n > limit as u64) {
                self.finish(index, Finish::Error(message.clone()), true);
            }
        }
        while self
            .waiting
            .front()
            .is_some_and(|w| w.0.prompt.len() > limit)
        {
            let Some((request, sink, submitted)) = self.waiting.pop_front() else {
                break;
            };
            self.begun.retain(|b| b.submitted != submitted);
            self.queued.fetch_sub(1, Ordering::Relaxed);
            self.totals.failed += 1;
            end_unread(&request, sink, &message);
        }
        self.publish();
    }

    /// [`Backend::rest`].
    fn rest(&mut self, idle: bool) -> Result<(), String> {
        let told = self.core.borrow_mut().backend.rest(idle);
        told.map_err(|e| format!("work in idle time: {e}"))
    }

    /// The device refused a longer conversation: everything ends, as with any other fault.
    fn proof_failed(&mut self, message: &str) {
        self.abort_all(message);
        self.publish();
        audit_failure(message);
    }

    /// The request in the background, if one is let in.
    fn background_job(&self) -> Option<usize> {
        self.jobs.iter().position(|j| j.background)
    }

    /// Finished conversations that may stay: a request in the background takes a place of theirs.
    fn held_limit(&self) -> usize {
        let open = self.background_job().is_some() || self.broken_off.is_some();
        let proof = self.core.borrow().backend.proof_places();
        self.config
            .max_held
            .saturating_sub(usize::from(open) + proof)
    }

    /// Lets the request in the background stop for others, and go on or begin without them.
    /// It never shares a pass, so the others are computed as if it were not there.
    fn give_way(&mut self) {
        if !self.config.background {
            return;
        }
        let looked_for = self
            .disk
            .as_ref()
            .is_some_and(|d| d.fetching.is_some() || !d.queue.is_empty());
        let others =
            looked_for || !self.waiting.is_empty() || self.jobs.iter().any(|j| !j.background);
        match self.background_job() {
            Some(index) if self.jobs[index].writing_since.is_some() => {
                let job = &self.jobs[index];
                self.driver.set_paused(job.conv, others || job.halted);
            }
            Some(index) if others => self.break_off(index),
            None if !others => self.waiting.extend(self.background.pop_front()),
            _ => {}
        }
    }

    /// Stops reading the prompt of the job at `index`, which goes back to the queue. Its
    /// conversation keeps what is read up to the last point it can be resumed at.
    fn break_off(&mut self, index: usize) {
        let mut job = self.jobs.remove(index);
        let kept = self.stop_reading(&mut job);
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        core.counters.background_stops += 1;
        let before = self.background_cached;
        let before = before.filter(|(of, _)| *of == job.submitted);
        let first = before.map_or(job.cached, |(_, n)| n);
        if kept {
            // It stays busy, so that the others do not push it out.
            self.broken_off = Some(job.conv);
        } else {
            core.convs.remove(&job.conv);
            let _ = core
                .backend
                .close(job.conv)
                .inspect_err(|e| audit_failure(e));
        }
        self.background_cached = Some((job.submitted, first));
        drop(guard);
        // As if it had not been let in yet, but for its seed.
        self.totals.requests -= 1;
        self.totals.prompt_tokens -= job.request.prompt.len() as u64;
        self.totals.cached_tokens -= u64::from(job.cached);
        job.request.seed = Some(job.seed);
        self.queued.fetch_add(1, Ordering::Relaxed);
        self.background
            .push_front((job.request, job.sink, job.submitted));
    }

    /// Without memory for the others the request in the background ends first.
    fn drop_background(&mut self) -> bool {
        if self.broken_off.is_none() && self.jobs.len() == 1 && self.waiting.is_empty() {
            return false;
        }
        self.put_background_back()
    }

    /// The same for somebody who does not stand in the queue.
    fn put_background_back(&mut self) -> bool {
        if let Some(conv) = self.broken_off.take() {
            // It reads from the start later.
            let mut core = self.core.borrow_mut();
            core.convs.remove(&conv);
            let _ = core.backend.close(conv).inspect_err(|e| audit_failure(e));
            return true;
        }
        let Some(index) = self.background_job() else {
            return false;
        };
        if self.joint.contains(&self.jobs[index].conv) {
            return false;
        }
        self.put_back(index);
        true
    }

    /// Takes a request out as if it had not been let in: its conversation is idle, so that its
    /// memory can go, and it is computed once more when there is room. The same seed gives the
    /// same tokens; those that were sent are not sent again ([`Again`]).
    fn put_back(&mut self, index: usize) {
        self.core.borrow_mut().counters.room_restarts += 1;
        let background = self.jobs[index].background;
        self.set_back(index);
        if !background {
            // Not before one of the others has ended.
            self.blocked = Some(self.jobs.len());
        }
    }

    /// The request goes back to the front of the queue. What was read of its prompt stays in its
    /// conversation, which is idle from now on.
    fn set_back(&mut self, index: usize) {
        let mut job = self.jobs.remove(index);
        if job.writing_since.is_none() && !job.background {
            self.begun.push(Begun {
                submitted: job.submitted,
                seed: job.seed,
                conv: job.conv,
                cached: job.cached,
                admitted: job.admitted,
                read_for: job.read_before + job.reading_since.elapsed(),
            });
        }
        let written = self.driver.remove(job.conv).unwrap_or_default();
        self.shared.picks.borrow_mut().remove(&job.conv);
        self.shared.masks.forget(job.conv);
        self.shared.predictions.borrow_mut().remove(&job.conv);
        self.shared.shortlist.borrow_mut().forget(job.conv);
        self.clock += 1;
        let known = self.stop_reading(&mut job);
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        if known {
            if let Some(rec) = core.convs.get_mut(&job.conv) {
                rec.busy = false;
                rec.last_used = self.clock;
                rec.ended = Instant::now();
                rec.begun = job.writing_since.is_none() && !job.background;
            }
        } else {
            core.convs.remove(&job.conv);
            let _ = core
                .backend
                .close(job.conv)
                .inspect_err(|e| audit_failure(e));
        }
        drop(guard);
        self.totals.requests -= 1;
        self.totals.prompt_tokens -= job.request.prompt.len() as u64;
        self.totals.cached_tokens -= u64::from(job.cached);
        job.request.seed = Some(job.seed);
        if !job.sink.rewind(&written) && !written.is_empty() {
            job.sink = Box::new(Again::new(job.sink, written, job.first_token, job.cached));
        }
        self.queued.fetch_add(1, Ordering::Relaxed);
        let waiting = (job.request, job.sink, job.submitted);
        if job.background {
            self.background_cached = None;
            self.background.push_front(waiting);
        } else {
            self.waiting.push_front(waiting);
        }
    }

    /// Whether long prompts let others pass. What was read must stay where it is, and there must
    /// be a place for it.
    fn reads_in_turns(&self) -> bool {
        self.config.read_in_turns
            && self.config.exact_reuse.is_some()
            && self.config.max_active > 1
            && self.config.max_held >= 2
    }

    /// What `waiting` has read already, if that is still here.
    fn begun_for(&self, waiting: &Waiting) -> Option<&Begun> {
        let core = self.core.borrow();
        self.begun.iter().find(|b| {
            b.submitted == waiting.2
                && waiting.0.seed == Some(b.seed)
                && core.convs.contains_key(&b.conv)
        })
    }

    /// Tokens of the prompt that would have to be read now.
    fn unread(&self, waiting: &Waiting) -> usize {
        let prompt = &waiting.0.prompt;
        (prompt.len() - 1).saturating_sub(self.held_reuse(prompt, waiting.0.cache_key))
    }

    /// The waiting request that may pass one with `left` tokens to read, which came at
    /// `submitted` and was read for `read_for`: one with much fewer tokens left, as long as the
    /// other one has not waited too long for its own size. The first `skip` are not looked at.
    fn passes(
        &self,
        left: usize,
        submitted: Instant,
        read_for: Duration,
        skip: usize,
    ) -> Option<usize> {
        let waited = submitted.elapsed().saturating_sub(read_for);
        if left <= self.prefill_chunk || waited > read_for / 2 + LETS_PASS_FOR {
            return None;
        }
        let others = self.waiting.iter().enumerate().skip(skip);
        others
            .filter(|(_, w)| !w.1.cancelled())
            .map(|(i, w)| (self.unread(w), i))
            .min()
            .filter(|(tokens, _)| tokens * MUCH_SHORTER <= left)
            .map(|(_, i)| i)
    }

    /// At the end of a chunk a long prompt stops being read for a request that is read much
    /// sooner, or that somebody waits for ([`EngineConfig::priority`]), and goes on after it.
    /// At least one chunk is read between two stops, so it always comes to its end. Meanwhile
    /// the conversations of those that wait are fetched from disk.
    fn make_way(&mut self) {
        if !self.reads_in_turns() || !self.joint.is_empty() {
            return;
        }
        let reads = |j: &Job| j.prefill.is_some() && !j.background;
        let Some(index) = self.jobs.iter().position(reads) else {
            return;
        };
        if std::mem::take(&mut self.arrived) {
            self.look_on_disk();
        }
        let open = self.places_taken();
        let ended = |t: Instant| t.elapsed() < CHUNK_JUST_ENDED;
        if !self.chunk_ended.is_some_and(ended)
            || self.waiting.is_empty()
            || self.blocked.is_some()
            || open >= self.config.max_active
        {
            return;
        }
        let job = &self.jobs[index];
        if self.is_urgent(&job.request) {
            return;
        }
        let waited_for = |w: &Waiting| self.is_urgent(&w.0) && !w.1.cancelled();
        let left = (job.request.prompt.len() - 1).saturating_sub(job.read);
        let read_for = job.read_before + job.reading_since.elapsed();
        let next = (self.waiting.iter().position(waited_for))
            .or_else(|| self.passes(left, job.submitted, read_for, 0))
            .filter(|&i| self.has_room_beside(&self.waiting[i]));
        let Some(next) = next else {
            return;
        };
        let first = self.waiting.remove(next);
        self.set_back(index);
        if let Some(first) = first {
            self.waiting.push_front(first);
        }
        self.chunk_ended = None;
        self.core.borrow_mut().counters.read_pauses += 1;
    }

    /// Sends those that wait behind a prompt being read to the disk, if their conversations may
    /// be there: they come back to the front of the queue.
    fn look_on_disk(&mut self) {
        let mut at = 0;
        while at < self.waiting.len() {
            let waiting = &self.waiting[at];
            let fetch = !waiting.1.cancelled()
                && !self.looked_up.contains(&waiting.2)
                && self.begun_for(waiting).is_none()
                && !self.too_long_yet(&waiting.0)
                && self.may_be_on_disk(&waiting.0);
            match (fetch, &mut self.disk) {
                (true, Some(disk)) => disk.queue.extend(self.waiting.remove(at)),
                _ => at += 1,
            }
        }
    }

    /// Whether there is memory for a request beside all that the running ones were promised,
    /// idle conversations counted as free: else the prompt that stops could not go on.
    fn has_room_beside(&self, waiting: &Waiting) -> bool {
        self.has_room_for(waiting, 0)
    }

    /// The same with `spare` tokens left.
    fn has_room_for(&self, waiting: &Waiting, spare: u64) -> bool {
        let core = self.core.borrow();
        let (_, promised) = promises(&self.jobs, &core);
        let idle = core.convs.values().filter(|rec| !rec.busy);
        let idle: usize = idle.map(|rec| rec.tokens.len()).sum();
        let answer = answer_room(&waiting.0, waiting.1.written());
        let need = waiting.0.prompt.len() as u64 + u64::from(answer) + spare;
        let there = core
            .backend
            .tokens_left_to_read(waiting.0.prompt.len() as u64);
        there.saturating_add(idle as u64) >= promised.saturating_add(need)
    }

    /// Requests other than those in the background that have a place. With
    /// [`EngineConfig::fetch_ahead`] one that waits for the disk counts: it was next, and nobody is
    /// to take its place while its conversation comes.
    fn places_taken(&self) -> usize {
        let front = |r: &Request| !(self.config.background && r.background);
        let jobs = self.jobs.iter().filter(|j| !j.background).count();
        let at_disk = self.disk.iter().filter(|_| self.config.fetch_ahead);
        let at_disk = at_disk.flat_map(|d| d.fetching.iter().map(|f| &f.request).chain(&d.queue));
        jobs + at_disk.filter(|w| front(&w.0)).count()
    }

    /// Looks on disk for the conversation of the request that is next, while all places are taken
    /// ([`EngineConfig::fetch_ahead`]). Only one at a time, and only if it fits beside what the
    /// running requests hold and may still write: they do not pause for it, and what was fetched
    /// does not have to go again before it is used.
    fn look_ahead(&mut self) {
        if !self.config.fetch_ahead
            || self.blocked.is_some()
            || self.asks_the_disk()
            || self.places_taken() < self.config.max_active.max(1)
        {
            return;
        }
        let Some(next) = self.waiting.front() else {
            return;
        };
        if (self.looked_ahead).is_some_and(|at| at.elapsed() < LOOK_EVERY) {
            return;
        }
        self.looked_ahead = Some(Instant::now());
        if next.1.cancelled()
            || self.looked_up.contains(&next.2)
            || self.begun_for(next).is_some()
            // It stays in front until the proof of its length ([`Worker::prove_wanted`]).
            || self.too_long_yet(&next.0)
            || !self.may_be_on_disk(&next.0)
            || !self.has_room_ahead(next)
        {
            return;
        }
        self.next_up = Some((next.2, None));
        if let Some(disk) = &mut self.disk {
            disk.queue.extend(self.waiting.pop_front());
        }
    }

    /// [`Worker::has_room_beside`], and for what the answers that run may write beyond their
    /// promise.
    fn has_room_ahead(&self, waiting: &Waiting) -> bool {
        let more = |j: &Job| {
            j.request
                .max_tokens
                .saturating_sub(j.promised)
                .min(AHEAD_SPARE)
        };
        let spare = self.jobs.iter().map(|j| u64::from(more(j))).sum();
        self.has_room_for(waiting, spare)
    }

    /// Whether what was fetched for this request had to go again before there was a place for it:
    /// then it is worth another look. Forgets it.
    fn lost_ahead(&mut self, submitted: Instant) -> bool {
        let Some((_, conv)) = self.next_up.take_if(|a| a.0 == submitted) else {
            return false;
        };
        conv.is_some_and(|conv| !self.core.borrow().convs.contains_key(&conv))
    }

    /// Of those that wait, one that is read much sooner than the first goes before it.
    fn choose_next(&mut self) {
        if !self.reads_in_turns() || self.waiting.len() < 2 || self.first_looked_up() {
            return;
        }
        let first = &self.waiting[0];
        if self.is_urgent(&first.0) {
            return;
        }
        let read_for = self.begun_for(first).map_or(Duration::ZERO, |b| b.read_for);
        if let Some(next) = self.passes(self.unread(first), first.2, read_for, 1)
            && let Some(next) = self.waiting.remove(next)
        {
            self.waiting.push_front(next);
        }
    }

    /// The request that came last gives its memory to the others and begins once more later, one
    /// somebody waits for ([`EngineConfig::priority`]) only if there is no other. The
    /// oldest one never does, so that there is always one that ends. `false`: there is no other.
    fn give_up_room(&mut self) -> bool {
        let others = || {
            let jobs = self.jobs.iter().enumerate();
            jobs.filter(|(_, j)| !j.background)
        };
        let Some((oldest, _)) = others().min_by_key(|(i, j)| (j.submitted, *i)) else {
            return false;
        };
        let last = others()
            .filter(|(i, j)| *i != oldest && !self.joint.contains(&j.conv))
            .max_by_key(|(i, j)| (!self.is_urgent(&j.request), j.submitted, *i))
            .map(|(i, _)| i);
        if let Some(index) = last {
            self.put_back(index);
        }
        last.is_some()
    }

    /// A writing pass; while others take long, now and then one for the background alone, so
    /// that its client sees that the answer goes on. With `first` ([`Worker::first_token_due`])
    /// the others have their pass before that one, which is not put off either: with many short
    /// answers there is a first token in every round. The prompt that waits is behind both, so
    /// neither takes a long chain.
    fn write(&mut self, first: bool) {
        if first {
            self.write_one(true, true);
        }
        let shared = |worker: &mut Self| {
            if !first {
                worker.write_one(false, false);
            }
        };
        let due = self
            .background_job()
            .map(|i| &self.jobs[i])
            .filter(|j| j.writing_since.is_some() && !j.halted)
            .map(|j| j.conv);
        let Some(conv) = due else {
            return shared(self);
        };
        let paused = self.driver.is_paused(conv);
        if paused && self.background_pass.elapsed() < self.config.background_pass_after {
            return shared(self);
        }
        self.background_pass = Instant::now();
        if !paused {
            return shared(self);
        }
        let others: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| !j.background && !j.halted && j.writing_since.is_some())
            .map(|j| j.conv)
            .collect();
        for &other in &others {
            self.driver.set_paused(other, true);
        }
        self.driver.set_paused(conv, false);
        self.write_one(false, first);
        self.driver.set_paused(conv, true);
        for other in others {
            // One may have reached the end of its room meanwhile ([`Worker::keep_promises`]).
            let halted = |j: &Job| j.conv == other && j.halted;
            if !self.jobs.iter().any(halted) {
                self.driver.set_paused(other, false);
            }
        }
    }

    /// Finds the conversation a prompt is read into and returns it with the number of prompt
    /// tokens that are already committed.
    ///
    /// 1. The source is the held conversation with the longest reusable prefix among those
    ///    last used under the same cache key (`prompt_cache_key` or `user`), else among all.
    /// 2. If all of the source is a prefix of the prompt and it belongs to no other key, it is
    ///    continued (this is its next turn).
    /// 3. Otherwise the source is forked: the new conversation starts from a copy of the common
    ///    part and the source keeps its state. Two chats that share only a system prompt, or
    ///    several chats under one `user`, never take each other's cache away. Only if the
    ///    backend cannot fork, a source under the same key is rolled back in place.
    /// 4. Without a source a new conversation is opened.
    fn place(&mut self, prompt: &[u32], key: Option<u64>) -> Result<(u64, usize), String> {
        let started = Instant::now();
        let (conv, reuse) = self.place_inner(prompt, key)?;
        self.core.borrow_mut().counters.reuse_seconds += started.elapsed().as_secs_f64();
        Ok((conv, reuse))
    }

    /// The longest prefix `prompt` shares with any conversation `key` may know of (at most
    /// all but its last token), whether or not a checkpoint covers it.
    fn longest_common(&self, prompt: &[u32], key: Option<u64>) -> usize {
        let separate = self.config.separate_keys;
        let core = self.core.borrow();
        let limit = prompt.len().saturating_sub(1);
        let parked = self.lot.parked.iter();
        core.convs
            .values()
            .filter(|rec| visible(separate, rec.key, key))
            .map(|rec| {
                rec.tokens
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .chain(
                parked
                    .filter(|p| visible(separate, p.key, key))
                    .map(|p| p.image.common(prompt)),
            )
            .max()
            .unwrap_or(0)
            .min(limit)
    }

    fn place_inner(&mut self, prompt: &[u32], key: Option<u64>) -> Result<(u64, usize), String> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        self.clock += 1;
        let clock = self.clock;
        // The last prompt token is the input of the first writing row.
        let limit = prompt.len() - 1;
        let min_reuse = self.config.min_reuse.max(1);
        let separate = self.config.separate_keys;
        let mut candidates: Vec<Candidate> = Vec::new();
        for (&id, rec) in &core.convs {
            if !visible(separate, rec.key, key) {
                continue;
            }
            // With exact reuse also one that writes: its prompt is read and does not change
            // any more. None is being read when a request is placed ([`Worker::admit`]).
            if rec.busy && !core.exact {
                continue;
            }
            let common = rec
                .tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
                .min(limit);
            let (reuse, checkpoint) = if common == rec.tokens.len() && !core.exact {
                (common, None)
            } else {
                match rec.checkpoints.iter().rposition(|(p, _)| *p <= common) {
                    Some(i) => (rec.checkpoints[i].0, Some(i)),
                    None => continue,
                }
            };
            if reuse < min_reuse {
                continue;
            }
            candidates.push(Candidate {
                id,
                reuse,
                checkpoint,
                same_key: key.is_some() && rec.key == key,
                last_used: rec.last_used,
            });
        }
        // A copy is cheap next to reading: with exact reuse the longest one counts, whoever's.
        let keyed = best_candidate(&candidates, true).filter(|_| !core.exact);
        let id = self.next_conv;
        self.next_conv += 1;
        let held = best_candidate(&candidates, false).map_or(0, |(_, reuse, _)| reuse);
        if let Some((at, point, reuse)) = self.lot.best(prompt, limit, key)
            && reuse > held.max(min_reuse - 1)
        {
            let parked = &mut self.lot.parked[at];
            match core.backend.load_image(id, &parked.image, point) {
                Ok(true) => {
                    parked.last_used = clock;
                    let mut rec = ConvRec::new(key, clock);
                    rec.tokens = prompt[..reuse].to_vec();
                    if let Err(e) = save_checkpoint(&mut core.backend, id, &mut rec, reuse) {
                        return Err(lost(core, id, e));
                    }
                    core.convs.insert(id, rec);
                    core.counters.loads += 1;
                    core.counters.cache_hits += 1;
                    return Ok((id, reuse));
                }
                Ok(false) => {}
                // The prompt is read instead.
                Err(e) => audit_failure(&e),
            }
        }
        if let Some((source, reuse, checkpoint)) =
            keyed.or_else(|| best_candidate(&candidates, false))
        {
            let by_key = keyed.is_some();
            let owned_by_other = core
                .convs
                .get(&source)
                .is_some_and(|rec| (separate || rec.key.is_some()) && rec.key != key);
            if checkpoint.is_none()
                && !owned_by_other
                && let Some(rec) = core.convs.get_mut(&source)
            {
                // The whole conversation is a prefix of the prompt: this is its next turn.
                rec.busy = true;
                rec.last_used = clock;
                rec.key = key.or(rec.key);
                core.counters.cache_hits += 1;
                core.counters.keyed_hits += u64::from(by_key);
                return Ok((source, reuse));
            }
            // Up to its last checkpoint the prompt repeats the held conversation, and what the
            // model wrote after it is not continued from with exact reuse: nothing is lost by
            // going on in place, and the turns of one chat do not fill the places of others.
            // The same holds for a prompt that goes on from the end of the last one but not
            // with the answer as it was read again: a copy would keep only that answer, and
            // take the place of another chat.
            let near = self
                .config
                .exact_reuse
                .as_ref()
                .map_or(0, |e| e.slack + e.step);
            if core.exact
                && !owned_by_other
                && let Some(i) = checkpoint
                && let Some(rec) = core.convs.get_mut(&source)
                && !rec.busy
                && !self.begun.iter().any(|b| b.conv == source)
                && (i + 1 == rec.checkpoints.len() || rec.asked > 0 && reuse + near >= rec.asked)
            {
                if let Err(e) = core.backend.rollback(source, &rec.checkpoints[i].1) {
                    return Err(lost(core, source, e));
                }
                rec.cut(source, reuse, &mut core.on_disk);
                rec.checkpoints.truncate(i + 1);
                rec.busy = true;
                rec.last_used = clock;
                rec.key = key.or(rec.key);
                core.counters.rollbacks += 1;
                core.counters.cache_hits += 1;
                return Ok((source, reuse));
            }
            // Copy the common part; the held conversation keeps its state (its owner, or
            // another chat under the same key, may still continue it).
            let forked = match core.convs.get(&source) {
                Some(rec) => {
                    let at = checkpoint.map(|i| &rec.checkpoints[i].1);
                    core.backend
                        .fork(source, id, at)
                        .inspect_err(|e| audit_failure(e))
                        .is_ok()
                }
                None => false,
            };
            if forked && let Some(rec) = core.convs.get_mut(&source) {
                rec.last_used = clock;
                let mut copy = ConvRec {
                    tokens: rec.tokens[..reuse].to_vec(),
                    edition: 0,
                    checkpoints: Vec::new(),
                    busy: true,
                    last_used: clock,
                    key,
                    ahead: Vec::new(),
                    pinned: Vec::new(),
                    asked: 0,
                    begun: false,
                    ended: Instant::now(),
                };
                if let Err(e) = save_checkpoint(&mut core.backend, id, &mut copy, reuse) {
                    return Err(lost(core, id, e));
                }
                core.convs.insert(id, copy);
                core.counters.forks += 1;
                core.counters.cache_hits += 1;
                core.counters.keyed_hits += u64::from(by_key);
                return Ok((id, reuse));
            }
            core.counters.fork_errors += 1;
            if core.backend.committed_len(id).is_some() {
                let _ = core.backend.close(id).inspect_err(|e| audit_failure(e));
            }
            // The backend cannot copy. Under the same key, going back in place is better than
            // reading everything again; a conversation of another key is never taken.
            if by_key
                && let Some(i) = checkpoint
                && let Some(rec) = core.convs.get_mut(&source)
            {
                if core
                    .backend
                    .rollback(source, &rec.checkpoints[i].1)
                    .inspect_err(|e| audit_failure(e))
                    .is_ok()
                {
                    rec.cut(source, reuse, &mut core.on_disk);
                    rec.checkpoints.truncate(i + 1);
                    rec.busy = true;
                    rec.last_used = clock;
                    core.counters.rollbacks += 1;
                    core.counters.cache_hits += 1;
                    core.counters.keyed_hits += 1;
                    return Ok((source, reuse));
                }
                // Its state is unknown now: drop it.
                core.convs.remove(&source);
                let _ = core.backend.close(source).inspect_err(|e| audit_failure(e));
            }
        }
        core.backend.open(id).map_err(checked)?;
        core.convs.insert(
            id,
            ConvRec {
                tokens: Vec::new(),
                edition: 0,
                checkpoints: Vec::new(),
                busy: true,
                last_used: clock,
                key,
                ahead: Vec::new(),
                pinned: Vec::new(),
                asked: 0,
                begun: false,
                ended: Instant::now(),
            },
        );
        Ok((id, 0))
    }

    /// Whether the machine can take this prompt and the beginning of its answer. Closes idle
    /// conversations first. While other requests hold room that would be enough, this one
    /// waits; only what does not fit alone is refused.
    fn room_for(&mut self, request: &Request, reuse: usize, written: u32) -> Room {
        // A conversation that comes from disk holds room until it is there and may go again.
        let fetching = self.disk.as_ref().and_then(|d| d.fetching.as_ref());
        let fetching = fetching.is_some_and(|f| f.conv.is_some());
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let need = (request.prompt.len() - reuse) as u64 + u64::from(answer_room(request, written));
        // The full reserve again, unless it is still needed.
        core.backend.dip_into_reserve(false);
        let (held, promised) = promises(&self.jobs, core);
        let end = request.prompt.len() as u64;
        while core.backend.tokens_left_to_read(end) < need.saturating_add(promised) {
            if free_one(core, &mut self.lot, self.clock, true, true) {
                continue;
            }
            if fetching || waits_to_be_saved(core).is_some() {
                return Room::Later;
            }
            let left = core.backend.tokens_left_to_read(end);
            // The request in the background gives way ([`Worker::drop_background`]), also one that
            // was broken off while it was read. Then this is asked again.
            let gives_way = !request.background
                && (self.broken_off.is_some() || self.jobs.iter().any(|j| j.background));
            if gives_way || left.saturating_add(held) >= need {
                return Room::Later;
            }
            return Room::Never(format!(
                "{NO_ROOM}: the prompt and the beginning of its answer need {need} more tokens, this machine has room for {left} now; send a shorter prompt or free memory"
            ));
        }
        Room::Now
    }

    /// Whoever waits for memory waits for somebody who gives it: a running request that ends, or
    /// the disk, which has a time limit ([`Worker::give_up_on_disk`]). The conversation that was
    /// to be written first may be gone meanwhile, or in use again. Nobody would tell the ones
    /// that wait for it, so this looks before every pass.
    fn stop_waiting_for_nobody(&mut self) {
        let mut core = self.core.borrow_mut();
        let waits = waits_to_be_saved(&core).is_some();
        let left = match &mut core.on_disk {
            Some(d) if !waits => d.urgent.take().is_some(),
            _ => false,
        };
        drop(core);
        if left || (self.jobs.is_empty() && !self.disk_makes_room()) {
            self.blocked = None;
        }
    }

    /// Puts a request back to the front of the queue and leaves its conversation as it was.
    ///
    /// One that was `made` for the request, empty or as a copy of another one, is closed: it would
    /// lie there as an idle conversation, be the next to go, and be made again at the next try.
    fn wait_for_room(&mut self, conv: u64, made: bool, waiting: (Request, Box<dyn Sink>, Instant)) {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let empty = core.convs.get_mut(&conv).is_some_and(|rec| {
            rec.busy = false;
            rec.tokens.is_empty()
        });
        if made || empty {
            core.convs.remove(&conv);
            let _ = core.backend.close(conv).inspect_err(|e| audit_failure(e));
        }
        drop(guard);
        self.waiting.push_front(waiting);
        self.queued.fetch_add(1, Ordering::Relaxed);
        self.blocked = Some(self.jobs.len());
    }

    /// Tokens of `prompt` a conversation here that `key` may know of can be continued from.
    fn held_reuse(&self, prompt: &[u32], key: Option<u64>) -> usize {
        let core = self.core.borrow();
        core.convs
            .values()
            .filter(|rec| visible(self.config.separate_keys, rec.key, key))
            .map(|rec| {
                let common = rec
                    .tokens
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                let points = rec.checkpoints.iter().rev();
                points
                    .map(|c| c.0)
                    .find(|&at| at <= common && at < prompt.len())
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    /// Whether looking on the disk for the beginning of the prompt could save a longer read.
    fn may_be_on_disk(&self, request: &Request) -> bool {
        let prompt = &request.prompt;
        if self
            .disk
            .as_ref()
            .is_some_and(|d| d.skipping && !d.left || d.hangs(self.config.disk_silence))
        {
            return false;
        }
        let core = self.core.borrow();
        let Some(min) = core.on_disk.as_ref().map(|d| d.min_tokens) else {
            return false;
        };
        prompt.len() > min && prompt.len() > self.held_reuse(prompt, request.cache_key) + min
    }

    /// Whether a request waits until it is known what of its conversation is on disk, or until
    /// that is here.
    fn asks_the_disk(&self) -> bool {
        let asks = |d: &Disk<Waiting>| d.fetching.is_some() || !d.queue.is_empty();
        self.disk.as_ref().is_some_and(asks)
    }

    /// Whether nothing can be done before the disk answers, although requests wait: the place that
    /// is free belongs to one whose conversation comes ([`EngineConfig::fetch_ahead`]).
    fn only_the_disk_works(&self) -> bool {
        self.config.fetch_ahead && self.jobs.is_empty() && self.asks_the_disk()
    }

    /// Whether the disk needs the worker again soon.
    fn disk_active(&self) -> bool {
        // Whoever asks next should not find the disk busy with one that left.
        let ends = |d: &Disk<Waiting>| d.skipping && d.left && self.save_until.is_none();
        self.disk.as_ref().is_some_and(|d| d.busy() || ends(d)) || self.next_to_save().is_some()
    }

    /// The engine will stop: from now on conversations are written that are not on disk, also
    /// while the last answers are, and none any more from `until` on.
    fn save_before(&mut self, until: Instant) {
        let lasts = |d: &crate::DiskOptions| d.shelf.keep == crate::shelf::Keep::Restarts;
        if self.disk.is_none() || !self.config.disk.as_ref().is_some_and(lasts) {
            return;
        }
        self.save_until = Some(until);
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let Some(on_disk) = core.on_disk.as_mut().filter(|d| d.page_bytes == 0) else {
            return;
        };
        // How much there is to write is not known before something was written.
        let page = core.backend.page_size().unwrap_or(1).max(1);
        let bytes = |words: Option<Vec<u32>>| words.map_or(0, |w| std::mem::size_of_val(&w[..]));
        for (id, rec) in core.convs.iter().filter(|(_, rec)| !rec.busy) {
            if let Some((len, checkpoint)) = rec.checkpoints.last()
                && *len >= page
                && let Ok(words) = core.backend.read_page(*id, 0)
                && let Ok(state) = core.backend.read_state(*id, checkpoint)
            {
                on_disk.page_bytes = bytes(words) as u64;
                on_disk.state_bytes = bytes(state) as u64;
                break;
            }
        }
    }

    /// The conversation to write next before the engine stops ([`OnDisk::best_before`]).
    fn worth_saving(&self, core: &Core<B>, until: Instant) -> Option<(u64, usize)> {
        let left = until.checked_duration_since(Instant::now())?.as_secs_f64();
        let on_disk = core.on_disk.as_ref()?;
        let page = core.backend.page_size().unwrap_or(1).max(1);
        let open = core
            .convs
            .iter()
            .filter(|(_, rec)| !rec.busy && !crate::pictures::any(&rec.tokens))
            .map(|(id, rec)| (*id, rec.checkpoints.last().map_or(0, |c| c.0)));
        on_disk.best_before(open, page, left)
    }

    /// All answers have ended: writes on until the time is up or nothing more fits.
    fn save_the_rest(&mut self, rx: &Receiver<Command>) {
        let Some(mut until) = self.save_until else {
            return;
        };
        self.settle_for(None);
        let begun = Instant::now();
        while Instant::now() < until && self.disk_active() {
            self.tend_disk();
            match stage::recv_timeout(rx, Duration::from_micros(500)) {
                // A second signal: now.
                Ok(Command::SaveUntil(sooner)) => {
                    until = sooner;
                    self.save_until = Some(until);
                }
                Ok(Command::Shutdown) | Err(RecvTimeoutError::Timeout) => {}
                Ok(Command::Generate(..)) => {
                    self.queued.fetch_sub(1, Ordering::Relaxed);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    std::thread::sleep(Duration::from_micros(500));
                }
            }
        }
        let core = self.core.borrow();
        if let (Some(on_disk), Some(disk)) = (&core.on_disk, &self.disk) {
            let ends = |rec: &ConvRec<B::Checkpoint>| rec.checkpoints.last().map_or(0, |c| c.0);
            let open = (core.convs.iter()).filter(|(id, rec)| on_disk.wants(**id, ends(rec)));
            let left: Vec<usize> = open
                .map(|(id, rec)| {
                    ends(rec) - on_disk.saved.get(id).map_or(0, |l| *l.min(&ends(rec)))
                })
                .collect();
            note(&serde_json::json!({"event": "saved_before_stop",
                "conversations_saved": disk.counters.saved, "not_saved": left.len(),
                "tokens_to_read_again": left.iter().sum::<usize>(),
                "seconds": begun.elapsed().as_secs_f64()}));
        }
    }

    /// The finished conversation to write next: the one whose memory is needed; else, when memory
    /// is about to run short, the one that would go next, so that nobody waits for it; else, while
    /// nothing is asked of the engine, the one used longest ago that has rested for a while
    /// ([`crate::DiskOptions::rest`]).
    fn next_to_save(&self) -> Option<(u64, usize)> {
        let core = self.core.borrow();
        let on_disk = core.on_disk.as_ref()?;
        let end = |rec: &ConvRec<B::Checkpoint>| rec.checkpoints.last().map_or(0, |c| c.0);
        if let Some(id) = on_disk.urgent {
            let rec = core.convs.get(&id).filter(|rec| !rec.busy)?;
            return Some((id, end(rec)));
        }
        if self.settling.is_some() {
            return None;
        }
        if let Some(until) = self.save_until {
            return self.worth_saving(&core, until);
        }
        let longest = core.convs.values().map(|rec| rec.tokens.len()).max()?;
        if self.tokens_left_lately(&core) <= longest as u64
            && let Some(id) = least_idle(&core, self.clock, true)
            && let Some(rec) = core.convs.get(&id)
            && on_disk.wants(id, end(rec))
            && !crate::pictures::any(&rec.tokens)
        {
            return Some((id, end(rec)));
        }
        if !self.jobs.is_empty() || !self.waiting.is_empty() || self.to_settle.is_some() {
            return None;
        }
        let rest = self.config.disk.as_ref().map_or(Duration::ZERO, |d| d.rest);
        core.convs
            .iter()
            .filter(|(id, rec)| !rec.busy && on_disk.wants_early(**id, end(rec)))
            .filter(|(_, rec)| rec.ended.elapsed() >= rest)
            .filter(|(_, rec)| !crate::pictures::any(&rec.tokens))
            .min_by_key(|(id, rec)| (rec.last_used, **id))
            .map(|(&id, rec)| (id, end(rec)))
    }

    /// Moves what is on its way to or from the disk a little further: at most a few pages, so
    /// that the conversations that write do not notice.
    fn tend_disk(&mut self) {
        /// Longest time taken between two passes. One page more may be begun.
        const SLICE: Duration = Duration::from_millis(4);
        let Some(mut disk) = self.disk.take() else {
            return;
        };
        stage::at_disk(stage::AtDisk::Looks);
        if let Some(on_disk) = &mut self.core.borrow_mut().on_disk {
            on_disk.forgive();
        }
        let begun = Instant::now();
        let others = self.driver.active() > 0;
        while let Some(answer) = disk.answer() {
            self.disk_answer(&mut disk, answer);
            if others && begun.elapsed() > SLICE {
                break;
            }
        }
        self.give_up_on_disk(&mut disk);
        self.fetch_for_nobody(&mut disk);
        if disk.skipping && disk.left && disk.hangs(self.config.disk_silence) {
            disk.left = false;
            if !disk.queue.is_empty() {
                disk.counters.fetch_slow += 1;
                note(
                    &serde_json::json!({"event": "conversation_not_fetched", "level": "warn",
                    "requests": disk.queue.len(), "reason": "the disk does not answer"}),
                );
            }
        }
        if disk.skipping && !disk.left {
            // The thread is busy with what nobody wants any more: those behind it read.
            while let Some(request) = disk.queue.pop_front() {
                disk.fetching = Some(Fetching::new(request));
                release_fetched(
                    &mut disk,
                    &mut self.waiting,
                    &mut self.looked_up,
                    &mut self.blocked,
                );
            }
        }
        if disk.fetching.is_none()
            && !disk.skipping
            && let Some(request) = disk.queue.pop_front()
        {
            let prompt = &request.0.prompt;
            let min = self
                .core
                .borrow()
                .on_disk
                .as_ref()
                .map_or(0, |d| d.min_tokens);
            disk.send(Order::Find {
                owner: request.0.cache_key.filter(|_| self.config.separate_keys),
                prompt: prompt.clone(),
                // The last prompt token is the input of the first writing row.
                limit: prompt.len() - 1,
                above: self.held_reuse(prompt, request.0.cache_key) + min,
            });
            disk.fetching = Some(Fetching::new(request));
        }
        self.begin_fetch(&mut disk);
        while !(others && begun.elapsed() > SLICE) && self.save_step(&mut disk) {}
        self.disk = Some(disk);
    }

    /// Nothing is fetched for a client that left, unless another request waits for the same
    /// conversation. What the disk was asked before is answered first: the next question would get
    /// that answer. Those behind wait until the thread has noticed, which is at its next page.
    fn fetch_for_nobody(&mut self, disk: &mut Disk<Waiting>) {
        for _ in 0..disk.queue.len() {
            match disk.queue.pop_front() {
                Some(w) if w.1.cancelled() => {
                    let looked_up = &mut self.looked_up;
                    done_looking(w, &mut self.waiting, looked_up, &mut self.blocked);
                }
                w => disk.queue.extend(w),
            }
        }
        let Some(f) = disk.fetching.as_ref().filter(|f| f.len > 0) else {
            return;
        };
        if !f.request.1.cancelled() || self.another_waits_for(disk, &f.request.0, f.len) {
            return;
        }
        if let Some(conv) = f.conv {
            let _ = (self.core.borrow_mut().backend.close(conv)).inspect_err(|e| audit_failure(e));
        }
        if f.begun {
            disk.skip(true);
        } else {
            disk.send(Order::Forget);
        }
        disk.counters.fetch_left += 1;
        let looked_up = &mut self.looked_up;
        release_fetched(disk, &mut self.waiting, looked_up, &mut self.blocked);
    }

    /// Whether a request that is still to be looked for on the disk goes on from the first `len`
    /// tokens of the one that `left` and has not nearly as much in memory.
    fn another_waits_for(&self, disk: &Disk<Waiting>, left: &Request, len: usize) -> bool {
        let tokens = &left.prompt[..len];
        let separate = self.config.separate_keys;
        let min = (self.core.borrow().on_disk.as_ref()).map_or(0, |d| d.min_tokens);
        let looks = |w: &&Waiting| !self.looked_up.contains(&w.2) && self.begun_for(w).is_none();
        (disk.queue.iter())
            .chain(self.waiting.iter().filter(looks))
            .chain(&self.background)
            .filter(|w| !w.1.cancelled())
            .map(|w| &w.0)
            .filter(|r| !separate || r.cache_key == left.cache_key)
            .any(|r| {
                r.prompt.len() > tokens.len()
                    && r.prompt.starts_with(tokens)
                    && self.held_reuse(&r.prompt, r.cache_key) + min < tokens.len()
            })
    }

    /// Ends the wait for a disk that hangs or is slower than reading: what was to come from there
    /// is read, and what was to be written for its memory goes without.
    fn give_up_on_disk(&mut self, disk: &mut Disk<Waiting>) {
        let quiet = disk.silent_for();
        let Worker {
            core,
            config,
            waiting,
            looked_up,
            blocked,
            ..
        } = self;
        let mut guard = core.borrow_mut();
        let core = &mut *guard;
        let rows = core.counters.prefill_rows;
        let patience = Patience {
            silence: config.disk_silence,
            // Until this engine has read something itself: a guess on the slow side.
            per_token: if rows >= 4096 {
                core.counters.prefill_seconds / rows as f64
            } else {
                1e-3
            },
        };
        let page = core.backend.page_size().unwrap_or(1).max(1);
        if let Some(f) = &disk.fetching
            // One that waits for memory does not wait for the disk.
            && (f.begun || f.len == 0)
            && patience.ends(
                f.pages * page,
                f.len,
                f.asked.map_or(Duration::ZERO, |at| at.elapsed()),
                quiet,
            )
        {
            note(
                &serde_json::json!({"event": "conversation_not_fetched", "level": "warn",
                "tokens": f.len, "after_s": f.since.elapsed().as_secs_f64(),
                "reason": "the disk is slower than reading the prompt again"}),
            );
            if let Some(conv) = f.conv {
                let _ = core.backend.close(conv).inspect_err(|e| audit_failure(e));
            }
            disk.counters.fetch_slow += 1;
            disk.skip(false);
            release_fetched(disk, waiting, looked_up, blocked);
        }
        let urgent = core.on_disk.as_ref().and_then(|d| d.urgent);
        if let Some(s) = &disk.saving
            && s.state_sent
            && urgent.is_some_and(|u| u != s.conv)
            && quiet > config.disk_silence
        {
            // The disk hangs on the last file of another one. Left alone, that would never end;
            // the one that is needed goes without next ([`Worker::save_step`]).
            disk.leave();
        }
        if let Some(s) = &disk.saving
            && urgent == Some(s.conv)
            && patience.ends(
                s.pages as usize * page,
                (s.pages as usize
                    + s.under_way.len()
                    + s.missing.as_ref().map_or(0, VecDeque::len))
                    * page,
                s.begun.elapsed(),
                quiet,
            )
        {
            let (what, len) = (s.what(), s.len);
            note(
                &serde_json::json!({"event": "conversation_not_saved", "level": "warn",
                "tokens": len, "after_s": s.begun.elapsed().as_secs_f64(),
                "reason": "the disk is slower than reading the prompt again"}),
            );
            disk.leave();
            note_saved(core, blocked, what, false, &mut disk.counters);
        }
    }

    /// Makes room for what was found on disk and asks for it. A conversation that has to go for
    /// it is written first; until then this is called again.
    fn begin_fetch(&mut self, disk: &mut Disk<Waiting>) {
        let Some(f) = disk.fetching.as_mut().filter(|f| f.len > 0 && !f.begun) else {
            return;
        };
        let Worker {
            core,
            lot,
            clock,
            next_conv,
            waiting,
            looked_up,
            blocked,
            jobs,
            broken_off,
            ..
        } = self;
        let mut guard = core.borrow_mut();
        let core = &mut *guard;
        // Beside what running requests were promised.
        let (_, promised) = promises(jobs, core);
        let need = f.len as u64 + promised;
        let room = make_room(core, lot, need, *clock, true, true);
        if waits_to_be_saved(core).is_some() {
            return;
        }
        if matches!(room, Ok(false)) && !(jobs.is_empty() && broken_off.is_none()) {
            // One of them ends and leaves its memory. The one in the background does not: it
            // pauses as long as this request waits. So it gives way.
            drop(guard);
            self.put_background_back();
            return;
        }
        if matches!(room, Ok(true)) {
            let conv = *next_conv;
            *next_conv += 1;
            match core.backend.fill_begin(conv, &f.request.0.prompt[..f.len]) {
                Ok(true) => {
                    // Before it is marked as begun: the disk owed nothing while this waited for
                    // memory, so its silence counts from here.
                    disk.fetch(conv);
                    if let Some(f) = &mut disk.fetching {
                        f.conv = Some(conv);
                        f.begun = true;
                        f.asked = Some(Instant::now());
                    }
                    return;
                }
                Ok(false) => {}
                Err(e) => audit_failure(&e),
            }
        }
        disk.send(Order::Forget);
        release_fetched(disk, waiting, looked_up, blocked);
    }

    /// Hands one page to the disk, or begins with a conversation. `false`: nothing to do now.
    fn save_step(&mut self, disk: &mut Disk<Waiting>) -> bool {
        let next = self.next_to_save();
        let separate = self.config.separate_keys;
        let Worker { core, blocked, .. } = self;
        let mut guard = core.borrow_mut();
        let core = &mut *guard;
        let Some(saving) = &mut disk.saving else {
            let Some((conv, len)) = next else {
                return false;
            };
            if disk.hangs(self.config.disk_silence) {
                if core
                    .on_disk
                    .as_ref()
                    .is_some_and(|d| d.urgent == Some(conv))
                {
                    let edition = core.convs.get(&conv).map_or(0, |rec| rec.edition);
                    note_saved(
                        core,
                        blocked,
                        (conv, len, edition),
                        false,
                        &mut disk.counters,
                    );
                }
                return false;
            }
            let Some(rec) = core.convs.get(&conv) else {
                return false;
            };
            disk.send(Order::Plan {
                conv,
                owner: rec.key.filter(|_| separate),
                alive: core.convs.keys().copied().collect(),
                tokens: rec.tokens[..len].to_vec(),
            });
            disk.saving = Some(Saving::new(conv, len, rec.edition));
            return false;
        };
        let conv = saving.conv;
        let urgent = core.on_disk.as_ref().and_then(|d| d.urgent);
        let same = core.convs.get(&conv).is_some_and(|rec| {
            !rec.busy
                && rec.edition == saving.edition
                && rec.checkpoints.last().is_some_and(|c| c.0 == saving.len)
        });
        if !saving.state_sent && (!same || urgent.is_some_and(|u| u != conv)) {
            // It is in use again, or another one is waited for.
            disk.leave();
            if !same && urgent == Some(conv) {
                if let Some(on_disk) = &mut core.on_disk {
                    on_disk.urgent = None;
                }
                *blocked = None;
            }
            return true;
        }
        let full = saving.full(disk.away);
        let Some(missing) = &mut saving.missing else {
            return false;
        };
        if saving.state_sent || full || (urgent.is_none() && next.is_none()) {
            return false;
        }
        let read = match missing.front() {
            Some(&page) => core.backend.read_page(conv, page),
            None => match core.convs.get(&conv).and_then(|rec| rec.checkpoints.last()) {
                Some((_, checkpoint)) => core.backend.read_state(conv, checkpoint),
                None => Ok(None),
            },
        };
        match read.inspect_err(|e| audit_failure(e)) {
            Ok(Some(words)) => {
                match missing.pop_front() {
                    Some(index) => {
                        let bytes = std::mem::size_of_val(&words[..]) as u64;
                        if let Some(on_disk) = &mut core.on_disk {
                            on_disk.page_bytes = bytes;
                        }
                        disk.send(Order::Page { index, words });
                        if let Some(saving) = &mut disk.saving {
                            saving.under_way.push_back(bytes);
                        }
                    }
                    None => {
                        if let Some(on_disk) = &mut core.on_disk {
                            on_disk.state_bytes = std::mem::size_of_val(&words[..]) as u64;
                        }
                        disk.send(Order::State { words });
                        if let Some(saving) = &mut disk.saving {
                            saving.state_sent = true;
                        }
                    }
                }
                true
            }
            _ => {
                let what = saving.what();
                disk.leave();
                note_saved(core, blocked, what, false, &mut disk.counters);
                false
            }
        }
    }

    fn disk_answer(&mut self, disk: &mut Disk<Waiting>, answer: Answer) {
        if let Answer::Wrote { work, .. } | Answer::Kept { work, .. } = &answer {
            disk.counters.bytes_written += work.written;
            if let Some(on_disk) = &mut self.core.borrow_mut().on_disk {
                on_disk.wrote(work);
            }
        }
        if let Answer::Gone(convs) = &answer {
            if let Some(on_disk) = &mut self.core.borrow_mut().on_disk {
                for conv in convs {
                    if let Some(len) = on_disk.saved.remove(conv) {
                        on_disk.gone.insert(*conv, len);
                    }
                }
            }
            return;
        }
        if disk.stale > 0
            && matches!(
                answer,
                Answer::Plan { .. } | Answer::Wrote { .. } | Answer::Kept { .. }
            )
        {
            disk.stale -= 1;
            return;
        }
        if disk.skipping {
            match answer {
                Answer::Page(..) => return,
                Answer::Found(_) => {
                    disk.skipping = false;
                    disk.send(Order::Forget);
                    return;
                }
                Answer::State(..) | Answer::Failed => {
                    disk.skipping = false;
                    return;
                }
                _ => {}
            }
        }
        let Worker {
            core,
            clock,
            waiting,
            looked_up,
            blocked,
            jobs,
            next_up,
            ..
        } = self;
        let mut guard = core.borrow_mut();
        let core = &mut *guard;
        match answer {
            Answer::Plan { missing, there } => {
                if let Some(s) = &mut disk.saving {
                    s.missing = Some(missing.into());
                    if there {
                        let what = s.what();
                        disk.leave();
                        note_saved(core, blocked, what, true, &mut disk.counters);
                    }
                }
            }
            Answer::Wrote { good, work } => {
                if let Some(s) = &mut disk.saving {
                    s.under_way.pop_front();
                    s.bytes += work.written;
                    if good {
                        s.pages += 1;
                        disk.counters.pages_written += 1;
                    } else {
                        let what = s.what();
                        disk.leave();
                        note_saved(core, blocked, what, false, &mut disk.counters);
                    }
                }
            }
            Answer::Kept { good, work } => {
                if let Some(s) = disk.saving.take() {
                    if good {
                        note(
                            &serde_json::json!({"event": "conversation_saved", "tokens": s.len,
                            "new_pages": s.pages, "bytes": s.bytes + work.written,
                            "seconds": s.begun.elapsed().as_secs_f64()}),
                        );
                    }
                    note_saved(core, blocked, s.what(), good, &mut disk.counters);
                }
            }
            Answer::Found(len) => {
                if len == 0 {
                    release_fetched(disk, waiting, looked_up, blocked);
                } else if let Some(f) = &mut disk.fetching {
                    // Next: [`Worker::begin_fetch`].
                    f.len = len;
                }
            }
            Answer::Page(index, words) => {
                if let Some(f) = &mut disk.fetching
                    && let Some(conv) = f.conv
                {
                    f.pages += 1;
                    f.bytes += std::mem::size_of_val(&words[..]) as u64;
                    if let Err(e) = core.backend.fill_page(conv, index, &words) {
                        audit_failure(&e);
                        let _ = core.backend.close(conv);
                        f.conv = None;
                    }
                } else {
                    stage::at_disk(stage::AtDisk::Strays);
                }
            }
            Answer::State(words, work) => {
                disk.counters.bytes_read += work.read;
                disk.counters.read_seconds += work.read_s;
                disk.counters.open_seconds += work.open_s;
                if let Some(Fetching {
                    request,
                    conv: Some(conv),
                    len,
                    since,
                    ..
                }) = &disk.fetching
                {
                    note(
                        &serde_json::json!({"event": "conversation_fetched", "tokens": len,
                        "bytes": work.read, "waited_s": since.elapsed().as_secs_f64(),
                        "read_s": work.read_s, "open_s": work.open_s}),
                    );
                    let (conv, len) = (*conv, *len);
                    let filled = core
                        .backend
                        .fill_end(conv, &words)
                        .and_then(|()| core.backend.checkpoint(conv));
                    match filled {
                        Ok(checkpoint) => {
                            let mut rec = ConvRec::new(request.0.cache_key, *clock);
                            rec.busy = false;
                            rec.tokens = request.0.prompt[..len].to_vec();
                            rec.checkpoints.push((len, checkpoint));
                            core.convs.insert(conv, rec);
                            if let Some(on_disk) = &mut core.on_disk {
                                on_disk.saved.insert(conv, len);
                            }
                            stage::at_disk(stage::AtDisk::Places);
                            disk.counters.fetched += 1;
                            if let Some((_, there)) = next_up
                                .as_mut()
                                .filter(|a| a.0 == request.2 && !jobs.is_empty())
                            {
                                *there = Some(conv);
                                disk.counters.fetched_ahead += 1;
                            }
                            disk.counters.fetched_tokens += len as u64;
                        }
                        Err(e) => {
                            audit_failure(&e);
                            disk.counters.fetch_errors += 1;
                            let _ = core.backend.close(conv);
                        }
                    }
                } else {
                    stage::at_disk(stage::AtDisk::Strays);
                }
                release_fetched(disk, waiting, looked_up, blocked);
            }
            Answer::Gone(_) => {}
            Answer::Failed => {
                stage::at_disk(stage::AtDisk::Strays);
                disk.counters.fetch_errors += 1;
                if let Some(conv) = disk.fetching.as_ref().and_then(|f| f.conv) {
                    let _ = core.backend.close(conv).inspect_err(|e| audit_failure(e));
                }
                release_fetched(disk, waiting, looked_up, blocked);
            }
        }
    }

    /// Moves waiting requests into free places.
    fn admit(&mut self) {
        self.stop_waiting_for_nobody();
        while self.places_taken() < self.config.max_active.max(1) {
            if self.blocked.is_some_and(|n| self.jobs.len() >= n) {
                break;
            }
            self.blocked = None;
            // With exact reuse one prompt after the other: the backend's prompt path holds
            // one, and the next request may begin with what this one is reading.
            if self.config.exact_reuse.is_some()
                && self.jobs.iter().any(|j| j.writing_since.is_none())
                && !self.may_join()
            {
                break;
            }
            self.choose_next();
            // Behind the first one the next may need a length that is not proven yet, and so may
            // one that was let past others because most of it is read.
            if self.wants_longer() {
                break;
            }
            let Some(waiting) = self.waiting.pop_front() else {
                break;
            };
            // What ended since the last pass and is still to be moved out holds places the new
            // conversation may need.
            self.park_rest();
            let looked_up = self.looked_up.iter().position(|t| *t == waiting.2);
            let looked_up = looked_up.map(|i| self.looked_up.swap_remove(i)).is_some();
            let lost = self.lost_ahead(waiting.2);
            if (!looked_up || lost)
                && !waiting.1.cancelled()
                && self.begun_for(&waiting).is_none()
                && self.may_be_on_disk(&waiting.0)
            {
                if let Some(disk) = &mut self.disk {
                    disk.queue.push_back(waiting);
                }
                continue;
            }
            let (request, mut sink, submitted) = waiting;
            if self.config.background
                && request.background
                && let Some(conv) = self.broken_off.take()
                && let Some(rec) = self.core.borrow_mut().convs.get_mut(&conv)
            {
                rec.busy = false;
                rec.last_used = self.clock;
            }
            self.queued.fetch_sub(1, Ordering::Relaxed);
            self.totals.requests += 1;
            let same = |b: &Begun| b.submitted == submitted && request.seed == Some(b.seed);
            let begun = self.begun.iter().position(same);
            let begun = begun.map(|i| self.begun.swap_remove(i));
            if let Some(b) = &begun
                && let Some(rec) = self.core.borrow_mut().convs.get_mut(&b.conv)
            {
                rec.begun = false;
            }
            if sink.cancelled() {
                self.totals.cancelled += 1;
                self.close_nameless(request.cache_key);
                continue;
            }
            let seed = match request.seed {
                Some(seed) => seed,
                None => {
                    self.totals.seeds_chosen += 1;
                    fresh_seed()
                }
            };
            self.totals.last_seed = Some(seed);
            let total = u32::try_from(request.prompt.len()).unwrap_or(u32::MAX);
            self.totals.prompt_tokens += u64::from(total);
            if self.config.max_held >= HOLD_ALL {
                make_place(&mut self.core.borrow_mut(), self.clock);
            }
            if self.lot.max_bytes == 0
                && self.config.max_held < HOLD_ALL
                && self.held_limit() < self.config.max_held
            {
                let (held, bytes) = (self.held_limit(), self.config.max_held_bytes);
                evict(&mut self.core.borrow_mut(), held, bytes, self.clock);
            }
            let common = self.longest_common(&request.prompt, request.cache_key);
            let first_new = self.next_conv;
            let mut placed = self.place(&request.prompt, request.cache_key);
            let full = |placed: &Result<_, String>| placed.as_ref().is_err_and(|m| no_room(m));
            // No memory for one more state: it takes that of an idle conversation.
            while full(&placed)
                && free_one(
                    &mut self.core.borrow_mut(),
                    &mut self.lot,
                    self.clock,
                    true,
                    true,
                )
            {
                placed = self.place(&request.prompt, request.cache_key);
            }
            if full(&placed) && (!self.jobs.is_empty() || self.disk_makes_room()) {
                // Or that of a running one when it has ended, as if it had not been looked at yet.
                self.totals.requests -= 1;
                self.totals.prompt_tokens -= u64::from(total);
                if request.seed.is_none() {
                    self.totals.seeds_chosen -= 1;
                }
                self.begun.extend(begun);
                self.waiting.push_front((request, sink, submitted));
                self.queued.fetch_add(1, Ordering::Relaxed);
                self.blocked = Some(self.jobs.len());
                if self.drop_background() {
                    self.blocked = None;
                    continue;
                }
                break;
            }
            match placed {
                Ok((conv, reuse)) => {
                    let made = conv >= first_new;
                    if let Some(rec) = self.core.borrow_mut().convs.get_mut(&conv) {
                        rec.asked = request.prompt.len();
                    }
                    // Another request shared more of this prompt than any checkpoint covered
                    // (two tasks on one long system text): keep a checkpoint where they part,
                    // so that the next one on the same text starts there.
                    // Pinned at the common length and at the last whole page before it
                    // (a third task may part a few tokens earlier).
                    if common > reuse
                        && common >= self.config.min_reuse.max(1)
                        && let Some(rec) = self.core.borrow_mut().convs.get_mut(&conv)
                    {
                        let page = common / PIN_PAGE * PIN_PAGE;
                        let common = match &self.config.exact_reuse {
                            Some(exact) => exact.floor(common),
                            None => common,
                        };
                        rec.pinned = [page, common].into_iter().filter(|&p| p > reuse).collect();
                        rec.pinned.dedup();
                    }
                    let background = self.config.background && request.background;
                    let cached = u32::try_from(reuse).unwrap_or(u32::MAX);
                    // What it read itself before it was broken off was not held for it.
                    let itself = |(of, _): &(Instant, u32)| background && *of == submitted;
                    let cached = match self.background_cached.filter(itself) {
                        Some((_, first)) => first.min(cached),
                        None => cached,
                    };
                    let cached = begun.as_ref().map_or(cached, |b| b.cached.min(cached));
                    self.totals.cached_tokens += u64::from(cached);
                    let refused = match self.room_for(&request, reuse, sink.written()) {
                        Room::Now => None,
                        Room::Never(message) => Some(message),
                        Room::Later => {
                            // As if it had not been looked at yet.
                            self.totals.requests -= 1;
                            self.totals.prompt_tokens -= u64::from(total);
                            self.totals.cached_tokens -= u64::from(cached);
                            if request.seed.is_none() {
                                self.totals.seeds_chosen -= 1;
                            }
                            self.begun.extend(begun.map(|b| Begun { conv, ..b }));
                            self.wait_for_room(conv, made, (request, sink, submitted));
                            if self.drop_background() {
                                self.blocked = None;
                                continue;
                            }
                            break;
                        }
                    };
                    if refused.is_none() {
                        self.count_read_again(&request.prompt, reuse);
                        sink.send(Event::Prompt {
                            processed: match begun {
                                Some(_) => u32::try_from(reuse).unwrap_or(u32::MAX),
                                None => cached,
                            },
                            total,
                            cached,
                        });
                    }
                    let promised = answer_room(&request, sink.written());
                    self.jobs.push(Job {
                        halted: false,
                        background,
                        conv,
                        promised,
                        request,
                        sink,
                        seed,
                        cached,
                        admitted: begun.as_ref().map_or_else(Instant::now, |b| b.admitted),
                        reading_since: Instant::now(),
                        read_before: begun.as_ref().map_or(Duration::ZERO, |b| b.read_for),
                        submitted,
                        prompt_time: Duration::ZERO,
                        writing_since: None,
                        sent: 0,
                        due: None,
                        prefill: None,
                        resume: Vec::new(),
                        read: reuse,
                        first_token: None,
                    });
                    if let Some(message) = refused {
                        // Nothing was read: what the conversation held stays valid.
                        self.finish_job(self.jobs.len() - 1, Finish::Error(message), true);
                        self.publish();
                    }
                }
                Err(message) => {
                    audit_failure(&message);
                    self.totals.failed += 1;
                    self.publish();
                    sink.send(Event::End(Summary {
                        finish: Finish::Error(message),
                        prompt_tokens: total,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        prompt_time: Duration::ZERO,
                        generation_time: Duration::ZERO,
                        first_token_time: None,
                        seed,
                    }));
                }
            }
        }
    }

    /// A prompt is read from `reuse` on: what of it was here before its memory was given away?
    fn count_read_again(&mut self, prompt: &[u32], reuse: usize) {
        let mut core = self.core.borrow_mut();
        let known = core.gone.take(prompt);
        if known > reuse {
            let tokens = (known - reuse) as u64;
            core.counters.read_again += 1;
            core.counters.read_again_tokens += tokens;
            if tokens >= LONG_PROMPT as u64 {
                note(&serde_json::json!({"event": "conversation_read_again", "tokens": tokens}));
            }
        }
    }

    /// Ends the job at `index`. With `keep_state` the conversation stays in the backend for
    /// prefix reuse; without, it is closed (after a failure its state is unknown).
    fn finish(&mut self, index: usize, finish: Finish, keep_state: bool) {
        if let Finish::Error(ref e) = finish {
            audit_failure(e);
        }
        self.finish_job(index, finish, keep_state);
    }

    /// Ends the reading of a job's prompt, if one runs: the conversation keeps the state of the
    /// last resuming point the prefill reached. `false`: its state is unknown.
    fn stop_reading(&mut self, job: &mut Job) -> bool {
        let Some(task) = job.prefill.take() else {
            return true;
        };
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        core.counters.prefill_aborts += 1;
        match core.backend.prefill_abort(task) {
            Ok(committed) => {
                let Some(rec) = core.convs.get_mut(&job.conv) else {
                    return true;
                };
                let committed = usize::try_from(committed).unwrap_or(usize::MAX);
                if committed > job.request.prompt.len() {
                    return false;
                }
                broken_at(rec, &job.request.prompt[..committed]);
                true
            }
            Err(e) => {
                audit_failure(e);
                false
            }
        }
    }

    fn finish_job(&mut self, index: usize, finish: Finish, keep_state: bool) {
        let mut job = self.jobs.remove(index);
        if job.background {
            self.background_cached = None;
        }
        self.driver.remove(job.conv);
        self.shared.picks.borrow_mut().remove(&job.conv);
        self.shared.masks.forget(job.conv);
        self.shared.predictions.borrow_mut().remove(&job.conv);
        self.shared.shortlist.borrow_mut().forget(job.conv);
        let held = self.held_limit();
        self.clock += 1;
        // Nobody can go on with a conversation that has no key.
        let nameless = self.close_nameless(job.request.cache_key);
        let keep_state = self.stop_reading(&mut job) && keep_state && !nameless;
        {
            let mut guard = self.core.borrow_mut();
            let core = &mut *guard;
            if keep_state {
                if let Some(rec) = core.convs.get_mut(&job.conv) {
                    rec.busy = false;
                    rec.last_used = self.clock;
                    rec.ended = Instant::now();
                    if job.background {
                        // Nobody goes on with it; the chat before it is the one to read again.
                        rec.last_used = 0;
                    } else if core.exact {
                        self.to_settle = Some(job.conv);
                    }
                }
                // With a place in host memory the rest waits until the request has ended.
                if self.lot.max_bytes == 0 {
                    evict(core, held, self.config.max_held_bytes, self.clock);
                }
            } else {
                core.convs.remove(&job.conv);
                let _ = core
                    .backend
                    .close(job.conv)
                    .inspect_err(|e| audit_failure(e));
            }
        }
        match finish {
            Finish::Cancelled => self.totals.cancelled += 1,
            Finish::Error(_) => self.totals.failed += 1,
            _ => self.totals.completed += 1,
        }
        self.totals.completion_tokens += u64::from(job.sent);
        let (prompt_time, generation_time) = match job.writing_since {
            Some(since) => (job.prompt_time, since.elapsed()),
            None => (job.admitted.elapsed(), Duration::ZERO),
        };
        let first_token_time = job.first_token;
        // Whoever sees the end of a generation also sees it in the counters.
        self.publish();
        job.sink.send(Event::End(Summary {
            finish,
            prompt_tokens: u32::try_from(job.request.prompt.len()).unwrap_or(u32::MAX),
            cached_tokens: job.cached,
            completion_tokens: job.sent,
            prompt_time,
            generation_time,
            first_token_time,
            seed: job.seed,
        }));
    }

    /// With exact reuse: reads the answer of the conversation that finished last as a prompt,
    /// so that its next turn starts behind it with the bits of a cold read. Only while no
    /// request is there; one device submission per call. `false`: nothing (more) to do.
    fn settle_step(&mut self) -> bool {
        if self.settling.is_none() {
            match self.settle_begin() {
                Ok(Some(settling)) => self.settling = Some(settling),
                Ok(None) => return false,
                Err(message) => {
                    audit_failure(message);
                    return false;
                }
            }
        }
        let Some(settling) = self.settling.as_mut() else {
            return false;
        };
        let started = Instant::now();
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let step = core.backend.prefill_step(&mut settling.task);
        core.counters.settle_seconds += started.elapsed().as_secs_f64();
        let done = match step {
            Ok(step) => {
                if step.done
                    && let Some(rec) = core.convs.get_mut(&settling.conv)
                {
                    rec.tokens.clone_from(&settling.tokens);
                    rec.busy = false;
                    let native = settling.task.is_native();
                    let exact = self.config.exact_reuse.as_ref();
                    if exact.is_some_and(|e| native || !e.native) {
                        for (position, checkpoint) in step.checkpoints {
                            keep_checkpoint(rec, position as usize, checkpoint);
                        }
                    }
                    core.counters.settled_tokens += (settling.tokens.len() - settling.from) as u64;
                }
                step.done
            }
            Err(e) if no_room(&e.to_string()) => {
                // The conversation stays as far as it was read before.
                drop(guard);
                self.settle_for(None);
                self.publish();
                return false;
            }
            Err(e) => {
                audit_failure(&e);
                core.convs.remove(&settling.conv);
                let _ = core.backend.close(settling.conv);
                true
            }
        };
        drop(guard);
        if done {
            self.settling = None;
            self.publish();
        }
        !done
    }

    fn settle_begin(&mut self) -> Result<Option<Settling>, String> {
        let (Some(conv), Some(exact)) = (self.to_settle.take(), &self.config.exact_reuse) else {
            return Ok(None);
        };
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let ends = |rec: &ConvRec<B::Checkpoint>| {
            let from = rec.checkpoints.last()?.0;
            let end = exact.floor(rec.tokens.len());
            let text = || !crate::pictures::any(&rec.tokens[from..end]);
            (!rec.busy && end >= from + SETTLE_MIN && text()).then_some((from, end))
        };
        let Some((from, end)) = core.convs.get(&conv).and_then(ends) else {
            return Ok(None);
        };
        if core.make_checkpoint_room(conv, 1) == 0 {
            return Ok(None);
        }
        let Some(rec) = core.convs.get_mut(&conv) else {
            return Ok(None);
        };
        let Some((_, last)) = rec.checkpoints.last() else {
            return Ok(None);
        };
        if let Err(e) = core.backend.rollback(conv, last) {
            return Err(lost(core, conv, e));
        }
        let tokens = rec.tokens[..end].to_vec();
        rec.cut(conv, from, &mut core.on_disk);
        rec.busy = true;
        let request = PrefillRequest {
            conversation: conv,
            tokens: tokens[from..].to_vec(),
            checkpoints_at: vec![end as u64],
            outputs: Vec::new(),
            options: core.options,
            chunk: self.prefill_chunk.next_multiple_of(exact.step.max(1)),
        };
        let task = match core.backend.prefill_begin(request) {
            Ok(task) => task,
            Err(e) => {
                // Without memory for it the conversation stays as far as it was read before.
                if let Some(rec) = core.convs.get_mut(&conv) {
                    rec.busy = false;
                }
                return Err(checked(e));
            }
        };
        Ok(Some(Settling {
            conv,
            task,
            tokens,
            from,
        }))
    }

    /// A request is there: goes on with an answer being read if the request continues it (it
    /// would read the same rows itself), else gives up at once.
    fn settle_for(&mut self, request: Option<&Request>) {
        let Some(settling) = &self.settling else {
            return;
        };
        let owner = (self.core.borrow().convs.get(&settling.conv)).and_then(|rec| rec.key);
        let goes_on = |r: &Request| {
            visible(self.config.separate_keys, owner, r.cache_key)
                && r.prompt.starts_with(&settling.tokens)
        };
        if request.is_some_and(goes_on) {
            while self.settle_step() {}
            return;
        }
        let Some(settling) = self.settling.take() else {
            return;
        };
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        match core.backend.prefill_abort(settling.task) {
            Ok(committed) => {
                if let Some(rec) = core.convs.get_mut(&settling.conv) {
                    let committed = (committed as usize).min(settling.tokens.len());
                    rec.cut(settling.conv, committed, &mut core.on_disk);
                    let there = rec.tokens.len();
                    rec.tokens.extend(&settling.tokens[there..committed]);
                    rec.busy = false;
                }
            }
            Err(e) => {
                audit_failure(&e);
                core.convs.remove(&settling.conv);
                let _ = core.backend.close(settling.conv);
            }
        }
    }

    /// Moves idle conversations beyond [`EngineConfig::max_held`] to host memory. Runs after
    /// the last event of a request is out, so nobody waits for the copy but the next request.
    fn park_rest(&mut self) {
        let held = self.held_limit();
        let Worker {
            core,
            lot,
            config,
            clock,
            short,
            ..
        } = self;
        if lot.max_bytes == 0 {
            return;
        }
        let (bytes, clock) = (config.max_held_bytes, *clock);
        let short = *short;
        evict_to(&mut core.borrow_mut(), held, bytes, clock, |core, id| {
            if short {
                return;
            }
            let Some(rec) = core.convs.get(&id) else {
                return;
            };
            let Some(&(end, _)) = rec.checkpoints.last() else {
                return;
            };
            if lot.covers(&rec.tokens[..end], rec.key, clock) {
                return;
            }
            let started = Instant::now();
            let known = lot.parked.iter();
            let known = known.filter(|p| visible(lot.separate, p.key, rec.key));
            let known: Vec<_> = known.map(|p| &p.image).collect();
            let points = worth_parking(&rec.checkpoints);
            match core.backend.save_image(id, &points, &known) {
                Ok(Some(image)) => {
                    let parked = Parked {
                        image,
                        key: rec.key,
                        last_used: rec.last_used,
                    };
                    lot.add(parked, clock);
                    core.counters.parks += 1;
                }
                Ok(None) => {}
                // It is gone then, as without host memory.
                Err(e) => audit_failure(&e),
            }
            let seconds = started.elapsed().as_secs_f64();
            core.counters.park_seconds += seconds;
            core.counters.park_longest_s = core.counters.park_longest_s.max(seconds);
        });
    }

    /// Takes those out of the queues who left them: nobody waits behind them, and they take no
    /// place of [`EngineConfig::max_queue`].
    fn drop_left(&mut self) {
        let mut at = 0;
        while at < self.waiting.len() {
            if !self.waiting[at].1.cancelled() {
                at += 1;
            } else if let Some((request, _, submitted)) = self.waiting.remove(at) {
                if at == 0 {
                    self.blocked = None;
                }
                self.forget(submitted, request.cache_key);
            }
        }
        let mut at = 0;
        while at < self.background.len() {
            if !self.background[at].1.cancelled() {
                at += 1;
            } else if let Some((request, _, submitted)) = self.background.remove(at) {
                self.forget(submitted, request.cache_key);
            }
        }
    }

    /// Books a request that left before it was let in. What was read for it is idle from now on,
    /// also what [`Worker::break_off`] kept.
    fn forget(&mut self, submitted: Instant, key: Option<u64>) {
        self.queued.fetch_sub(1, Ordering::Relaxed);
        self.totals.requests += 1;
        self.totals.cancelled += 1;
        self.looked_up.retain(|t| *t != submitted);
        let mut core = self.core.borrow_mut();
        self.begun.retain(|b| {
            if b.submitted == submitted
                && let Some(rec) = core.convs.get_mut(&b.conv)
            {
                rec.begun = false;
            }
            b.submitted != submitted
        });
        // The one that was broken off may be at the disk now, in neither queue.
        let itself = self.background_cached.take_if(|(of, _)| *of == submitted);
        if itself.is_some()
            && let Some(conv) = self.broken_off.take()
            && let Some(rec) = core.convs.get_mut(&conv)
        {
            rec.busy = false;
            rec.last_used = self.clock;
        }
        drop(core);
        self.close_nameless(key);
    }

    /// The request with this key has ended. If it came without one, nobody can go on with what was
    /// read for it before it was set back ([`EngineConfig::separate_keys`]).
    fn close_nameless(&mut self, key: Option<u64>) -> bool {
        let Some(key) = key.filter(|key| self.nameless.remove(key)) else {
            return false;
        };
        let mut core = self.core.borrow_mut();
        let left = core.convs.iter();
        let left = left.filter(|(_, rec)| !rec.busy && rec.key == Some(key));
        let left: Vec<u64> = left.map(|(&id, _)| id).collect();
        for id in left {
            core.convs.remove(&id);
            let _ = core.backend.close(id).inspect_err(|e| audit_failure(e));
        }
        true
    }

    /// Ends every job whose receiver asked to stop or went away.
    fn drop_cancelled(&mut self) {
        self.drop_left();
        for index in (0..self.jobs.len()).rev() {
            // While its rows are read together with others its pages are still being written: it
            // ends with them.
            if self.jobs[index].sink.cancelled() && !self.joint.contains(&self.jobs[index].conv) {
                self.finish(index, Finish::Cancelled, true);
            }
        }
    }

    /// Runs one step of reading a prompt; hands the conversation to the driver once its
    /// prompt is in. Of the prompts still to read, the one with the fewest tokens left goes
    /// first (the oldest on a tie): a short prompt that arrives while a long one is read gets
    /// its first token without waiting for the long one. With
    /// [`EngineConfig::serial_prompts`] the oldest goes first. Between two steps the worker
    /// runs a writing pass of the conversations that write.
    fn prefill_one(&mut self) {
        if !self.joint.is_empty() || (self.config.join_prompts > 1 && self.begin_joint()) {
            self.joint_step();
            return;
        }
        let left = |job: &Job| (job.request.prompt.len() - 1).saturating_sub(job.read);
        let Some(index) = self
            .jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| j.writing_since.is_none())
            .min_by_key(|(i, j)| {
                if self.config.serial_prompts {
                    (0, *i)
                } else {
                    (left(j), *i)
                }
            })
            .map(|(i, _)| i)
        else {
            return;
        };
        let conv = self.jobs[index].conv;
        let before = self.resumes_at(conv);
        let step = self.prefill_step(index, Turn::Alone);
        if self.resumes_at(conv) > before {
            self.chunk_ended = Some(Instant::now());
        }
        self.after_step(index, step);
    }

    /// The furthest point a conversation can be gone on with from.
    fn resumes_at(&self, conv: u64) -> usize {
        let core = self.core.borrow();
        core.convs.get(&conv).map_or(0, |rec| {
            let points = rec.checkpoints.iter().chain(&rec.ahead);
            points.map(|c| c.0).max().unwrap_or(0)
        })
    }

    fn after_step(&mut self, index: usize, step: Result<Option<FinishReason>, String>) {
        match step {
            Ok(None) => {}
            Ok(Some(reason)) => self.finish(index, finish_of(reason), true),
            // Nothing was read: with the memory of a request that came later it goes on.
            Err(message)
                if message.starts_with(NO_ROOM) && self.joint.is_empty() && self.give_up_room() => {
            }
            Err(message) => self.finish(index, Finish::Error(message), false),
        }
    }

    /// Nothing ran when a request came: a moment for others that were sent with it, so that
    /// their prompts are read together. `false`: the engine is to stop.
    fn gather(&mut self, rx: &Receiver<Command>) -> bool {
        let until = Instant::now() + self.config.join_wait;
        while self.config.join_prompts > 1 && self.waiting.len() < self.config.max_active {
            match stage::recv_timeout(rx, until.saturating_duration_since(Instant::now())) {
                Ok(Command::Generate(request, sink, at)) => self.enqueue(*request, sink, at),
                Err(RecvTimeoutError::Timeout) => break,
                Ok(Command::SaveUntil(until)) => self.save_before(until),
                Ok(Command::Shutdown) | Err(RecvTimeoutError::Disconnected) => return false,
            }
        }
        true
    }

    /// Whether the next request may be let in although prompts wait to be read: all of them
    /// are short, none has begun, and they share less with each other than reading them
    /// together costs. Else it waits until they are read, and may find its beginning there.
    fn may_join(&self) -> bool {
        let unread: Vec<&Job> = self
            .jobs
            .iter()
            .filter(|j| j.writing_since.is_none())
            .collect();
        let Some((request, ..)) = self.waiting.front() else {
            return false;
        };
        if unread.len() >= self.config.join_prompts
            || request.background
            || !request.pictures.is_empty()
            || unread.iter().any(|j| j.alone())
        {
            return false;
        }
        let left = |prompt: &[u32], read: usize| (prompt.len() - 1).saturating_sub(read);
        let known = self.longest_common(&request.prompt, request.cache_key);
        let own = left(&request.prompt, known);
        let others = unread.iter().map(|j| left(&j.request.prompt, j.read));
        let small = own <= JOIN_PROMPT && others.clone().all(|n| n <= JOIN_PROMPT);
        let shared = |j: &&Job| {
            let separate = self.config.separate_keys;
            if !visible(separate, j.request.cache_key, request.cache_key) {
                return 0;
            }
            let common = j.request.prompt.iter().zip(&request.prompt);
            common.take_while(|(a, b)| a == b).count()
        };
        small
            && own + others.sum::<usize>() <= JOIN_ROWS
            && unread
                .iter()
                .all(|j| shared(j).saturating_sub(known) <= JOIN_SHARED)
    }

    /// Begins reading the waiting prompts together if there are several and the backend can.
    fn begin_joint(&mut self) -> bool {
        let unread: Vec<usize> = (0..self.jobs.len())
            .filter(|&i| self.jobs[i].writing_since.is_none())
            .take(self.config.join_prompts)
            .collect();
        if unread.len() < 2 || unread.iter().any(|&i| self.jobs[i].alone()) {
            return false;
        }
        let mut requests = Vec::with_capacity(unread.len());
        let mut members = Vec::with_capacity(unread.len());
        let mut reserved = 0;
        for index in unread {
            let mut request = None;
            let turn = Turn::Ask {
                request: &mut request,
                reserved,
            };
            // Nothing left to read, or an error: the way of a single prompt takes care of it.
            if let (Ok(None), Some(request)) = (self.prefill_step(index, turn), request) {
                reserved += request.checkpoints_at.len();
                requests.push(request);
                members.push(index);
            }
        }
        if requests.len() < 2 {
            return false;
        }
        // Memory for all of it before anything is read. What does not fit is read one after the
        // other, and that way waits for the disk or says what is missing.
        let need = requests.iter().map(|r| r.tokens.len() as u64).sum();
        if !matches!(self.joint_room(need), Ok(true)) {
            return false;
        }
        let begun = self
            .core
            .borrow_mut()
            .backend
            .prefill_begin_joint(&requests);
        // An error means that nothing has begun: whose prompt it was shows when it is read alone.
        let Ok(Some(tasks)) = begun else {
            return false;
        };
        self.joint.clear();
        for (index, task) in members.into_iter().zip(tasks) {
            self.jobs[index].prefill = Some(task);
            self.joint.push(self.jobs[index].conv);
        }
        let counters = &mut self.core.borrow_mut().counters;
        counters.joint_reads += 1;
        counters.joint_prompts += self.joint.len() as u64;
        true
    }

    /// Makes memory for `tokens` more of the prompts that are read together.
    fn joint_room(&mut self, tokens: u64) -> Result<bool, String> {
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        let can_wait = !core.urgent;
        make_room(core, &mut self.lot, tokens, self.clock, true, can_wait)
    }

    /// One step of the prompts read together.
    fn joint_step(&mut self) {
        let place = |jobs: &[Job], conv: u64| jobs.iter().position(|j| j.conv == conv);
        // An answer may have taken what was free at the beginning. It is made again before the
        // step: what the step has read is there, and nothing may ask for memory after it.
        let left = |j: &Job| (j.request.prompt.len() - 1).saturating_sub(j.read) as u64;
        let members = self.jobs.iter().filter(|j| self.joint.contains(&j.conv));
        let need = members.map(left).sum();
        if !matches!(self.joint_room(need), Ok(true))
            && waits_to_be_saved(&self.core.borrow()).is_some()
        {
            // An idle conversation goes to disk first; then the reading goes on.
            return;
        }
        let mut tasks = Vec::with_capacity(self.joint.len());
        for &conv in &self.joint {
            if let Some(index) = place(&self.jobs, conv) {
                tasks.extend(self.jobs[index].prefill.take());
            }
        }
        let started = Instant::now();
        let steps = self
            .core
            .borrow_mut()
            .backend
            .prefill_step_joint(&mut tasks)
            .map_err(checked);
        let mut seconds = started.elapsed().as_secs_f64();
        let steps = match steps {
            Ok(steps) => steps,
            Err(message) => {
                for conv in std::mem::take(&mut self.joint) {
                    if let Some(index) = place(&self.jobs, conv) {
                        self.finish(index, Finish::Error(message.clone()), false);
                    }
                }
                return;
            }
        };
        let mut open = Vec::new();
        for (task, step) in tasks.into_iter().zip(steps) {
            let Some(index) = place(&self.jobs, task.conversation()) else {
                continue;
            };
            if !step.done {
                open.push(task.conversation());
            }
            self.jobs[index].prefill = Some(task);
            let turn = Turn::Given {
                step,
                // The time of the step counts once.
                seconds: std::mem::take(&mut seconds),
            };
            let step = self.prefill_step(index, turn);
            self.after_step(index, step);
        }
        self.joint = open;
    }

    /// Computes a part of a picture the prompt at `index` needs before it can be read on.
    /// `false`: nothing is missing. A picture whose places a held conversation has read is
    /// not needed.
    fn picture_step(&mut self, index: usize) -> Result<bool, String> {
        let job = &self.jobs[index];
        if job.request.pictures.is_empty() || job.prefill.is_some() {
            return Ok(false);
        }
        let mut core = self.core.borrow_mut();
        let mut due = match job.due.clone() {
            Some(due) => due,
            None => {
                let read = core.convs.get(&job.conv).map_or(0, |rec| rec.tokens.len());
                let rest = job.request.prompt.get(read..).unwrap_or_default();
                PictureShelf::due(rest, &job.request.pictures)
            }
        };
        let jobs = &self.jobs;
        let in_use = |first| {
            let mut all = jobs.iter().flat_map(|j| &j.request.pictures);
            all.any(|p| p.first == first)
        };
        let worked = self.pictures.step(
            &mut core.backend,
            &job.request.pictures,
            &mut due,
            self.config.max_picture_bytes,
            in_use,
        );
        drop(core);
        let worked = worked.map_err(checked)?;
        // Looked at afresh when reading begins again: it may do so further ahead.
        self.jobs[index].due = worked.then_some(due);
        Ok(worked)
    }

    /// One step of the prompt of a job alone ([`Turn::Alone`]), or its part of reading several
    /// together: what it would ask the backend for, and what a common step did for it.
    fn prefill_step(
        &mut self,
        index: usize,
        mut turn: Turn<'_, B::Checkpoint>,
    ) -> Result<Option<FinishReason>, String> {
        if matches!(turn, Turn::Alone) && self.picture_step(index)? {
            return Ok(None);
        }
        let Worker {
            jobs,
            core,
            shared,
            driver,
            config,
            prefill_chunk,
            clock,
            lot,
            ..
        } = self;
        let job = &mut jobs[index];
        let prompt = &job.request.prompt;
        let target = prompt.len() - 1;
        let total = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
        {
            let mut guard = core.borrow_mut();
            let core = &mut *guard;
            let exact = config.exact_reuse.as_ref();
            let chunk = match exact {
                // Chunks end where rows are rounded together, too.
                Some(e) => prefill_chunk.next_multiple_of(e.step.max(1)),
                None => *prefill_chunk,
            }
            .max(1);
            let mut wanted = match (&job.prefill, core.convs.get(&job.conv)) {
                (None, Some(rec)) if rec.tokens.len() < target => {
                    let done = rec.tokens.len();
                    match exact {
                        Some(e) => e.points(prompt, done, &rec.pinned),
                        // Resuming points at every chunk end and at the end of the prompt.
                        None => (done + chunk..target)
                            .step_by(chunk)
                            .chain(
                                rec.pinned
                                    .iter()
                                    .copied()
                                    .filter(|&p| p > done && p < target),
                            )
                            .chain(std::iter::once(target))
                            .collect(),
                    }
                }
                _ => Vec::new(),
            };
            // Room for all checkpoints of the prompt before it begins: a backend may take
            // those of a chunk at once, and what is dropped while it reads comes back to it
            // only afterwards.
            if exact.is_some() {
                wanted.truncate(core.share);
            } else {
                wanted.sort_unstable();
                wanted.dedup();
            }
            let pending = job.prefill.as_ref().map_or(0, |task| {
                let at = &task.request().checkpoints_at;
                // Of the ends of chunks only the latest is kept ([`Job::resume`]).
                let kept =
                    |p: &&u64| **p > job.read as u64 && !job.resume.contains(&(**p as usize));
                at.iter().filter(kept).count()
            });
            // A long prompt can be resumed at the latest end of a chunk; the one before it stays
            // until that is there.
            let long = exact.is_some()
                && core
                    .convs
                    .get(&job.conv)
                    .is_some_and(|rec| target.saturating_sub(rec.tokens.len()) > 2 * chunk);
            let resume = if long { 2 } else { 0 };
            let others = match &turn {
                Turn::Ask { reserved, .. } => *reserved,
                _ => 0,
            };
            let most = (wanted.len() + pending).max(2) + resume + others;
            let room = core
                .make_checkpoint_room(job.conv, most)
                .saturating_sub(resume + others);
            if exact.is_some() {
                // The most useful ones come first.
                wanted.truncate(room);
            } else if let Some(rec) = core.convs.get(&job.conv) {
                spread(&mut wanted, room, &rec.pinned);
            }
            wanted.sort_unstable();
            wanted.dedup();
            let rec = core
                .convs
                .get_mut(&job.conv)
                .ok_or_else(|| format!("conversation {} is not open", job.conv))?;
            let done = rec.tokens.len();
            if job.prefill.is_none() && done < target {
                job.resume.clear();
                if long {
                    let ends = (done + chunk..target).step_by(chunk);
                    job.resume.extend(ends.filter(|p| !wanted.contains(p)));
                    wanted.extend(&job.resume);
                    wanted.sort_unstable();
                }
                let checkpoints_at = wanted.into_iter().map(|p| p as u64).collect();
                let request = PrefillRequest {
                    conversation: job.conv,
                    tokens: prompt[done..target].to_vec(),
                    checkpoints_at,
                    outputs: Vec::new(),
                    options: core.options,
                    chunk,
                };
                if let Turn::Ask { request: asked, .. } = &mut turn {
                    **asked = Some(request);
                    return Ok(None);
                }
                // A longer prompt than any before needs more memory to be read with, too. Idle
                // conversations make room for it, to disk first if they can.
                let task = loop {
                    let message = match core.backend.prefill_begin(request.clone()) {
                        Ok(task) => break task,
                        Err(e) => checked(e),
                    };
                    let can_wait = !core.urgent;
                    if message.starts_with(NO_ROOM) && free_one(core, lot, *clock, true, can_wait) {
                        continue;
                    }
                    if waits_to_be_saved(core).is_some() {
                        return Ok(None);
                    }
                    return Err(message);
                };
                job.prefill = Some(task);
            }
            if matches!(turn, Turn::Ask { .. }) {
                return Ok(None);
            }
            // A step that is given has its memory already ([`Worker::joint_step`]). To wait here
            // would lose what it has read.
            if job.prefill.is_some() && !matches!(turn, Turn::Given { .. }) {
                let next = (target - job.read.min(target)).min(chunk) as u64;
                let can_wait = !core.urgent;
                if !make_room(core, lot, next, *clock, true, can_wait)? {
                    // An idle conversation goes to disk first; then the reading goes on.
                    if waits_to_be_saved(core).is_some() {
                        return Ok(None);
                    }
                    return Err(format!(
                        "{NO_ROOM}: after {} of {target} tokens of the prompt",
                        job.read
                    ));
                }
            }
            let rec = core
                .convs
                .get_mut(&job.conv)
                .ok_or_else(|| format!("conversation {} is not open", job.conv))?;
            if let Some(task) = job.prefill.as_mut() {
                let (step, seconds) = match turn {
                    Turn::Given { step, seconds } => (step, seconds),
                    _ => {
                        let started = Instant::now();
                        let step = match core.backend.prefill_step(task) {
                            Ok(step) => step,
                            Err(e) => {
                                let message = checked(e);
                                let Some(task) = job.prefill.take_if(|_| no_room(&message)) else {
                                    return Err(message);
                                };
                                // This reading has ended. It begins again from what is there.
                                let there = core.backend.prefill_abort(task).map_err(checked)?;
                                let there = usize::try_from(there).unwrap_or(usize::MAX);
                                let there = prompt.get(..there).ok_or_else(|| message.clone())?;
                                broken_at(rec, there);
                                job.read = there.len();
                                let can_wait = !core.urgent;
                                if free_one(core, lot, *clock, true, can_wait)
                                    || waits_to_be_saved(core).is_some()
                                {
                                    return Ok(None);
                                }
                                return Err(message);
                            }
                        };
                        (step, started.elapsed().as_secs_f64())
                    }
                };
                let counters = &mut core.counters;
                counters.prefill_seconds += seconds;
                counters.prefill_steps += 1;
                counters.prefill_submissions += u64::from(step.submissions);
                counters.prefill_longest_step_s = counters.prefill_longest_step_s.max(seconds);
                let committed = usize::try_from(step.committed).unwrap_or(usize::MAX);
                let read = usize::try_from(step.read).unwrap_or(usize::MAX);
                if committed > target || read > target {
                    return Err(format!(
                        "the prefill reports {committed} tokens committed, the prompt has {target}"
                    ));
                }
                if committed > rec.tokens.len() {
                    counters.prefill_rows += (committed - rec.tokens.len()) as u64;
                    rec.tokens
                        .extend_from_slice(&prompt[rec.tokens.len()..committed]);
                }
                // The checkpoints of earlier chunks first: they lie before those of this one.
                settle_checkpoints(rec, false);
                // Rows read on another path have other bits than those of a cold read.
                let good = exact.is_none_or(|e| !e.native || task.is_native());
                for (position, checkpoint) in step.checkpoints {
                    let position = usize::try_from(position).unwrap_or(usize::MAX);
                    if position <= target && good {
                        keep_checkpoint(rec, position, checkpoint);
                    }
                }
                settle_checkpoints(rec, step.done);
                let latest = job
                    .resume
                    .iter()
                    .rfind(|p| !step.done && **p <= read)
                    .copied();
                let passed = |p: usize| job.resume.contains(&p) && Some(p) != latest && p <= read;
                rec.checkpoints.retain(|(p, _)| !passed(*p));
                rec.ahead.retain(|(p, _)| !passed(*p));
                if step.done {
                    thin(&mut rec.checkpoints, &rec.pinned, core.share);
                }
                if read > job.read {
                    counters.prefill_passes += 1;
                    job.read = read;
                    job.sink.send(Event::Prompt {
                        processed: u32::try_from(read).unwrap_or(u32::MAX),
                        total,
                        cached: job.cached,
                    });
                }
                if !step.done {
                    return Ok(None);
                }
                job.prefill = None;
                if rec.tokens.len() != target {
                    return Err(format!(
                        "the prefill ended at {} tokens, the prompt needs {target}",
                        rec.tokens.len()
                    ));
                }
            }
            // Make sure the start of the answer can be returned to (a fully cached prompt has
            // no checkpoint there yet).
            if exact.is_none() {
                save_checkpoint(&mut core.backend, job.conv, rec, target)?;
            }
        }
        shared.picks.borrow_mut().insert(
            job.conv,
            PickEntry {
                params: job.request.sampler.clone(),
                seed: job.seed,
                logprobs: job.request.logprobs,
            },
        );
        if let Some(mask) = &job.request.mask {
            let vocab = core.borrow().backend.desc().vocab;
            let next = prompt.len() as u64;
            (shared.masks).start(job.conv, mask, vocab, &config.eos, next);
        }
        if !job.request.prediction.is_empty() {
            shared.predictions.borrow_mut().insert(
                job.conv,
                Prediction::new(prompt.len(), job.request.prediction.clone()),
            );
        }
        if job.request.pictures.is_empty() {
            shared.shortlist.borrow_mut().observe(job.conv, prompt);
        } else {
            let mut words = prompt.clone();
            words.retain(|&t| t < moe_core::PICTURE_TOKENS);
            shared.shortlist.borrow_mut().observe(job.conv, &words);
        }
        let rules = StopRules {
            eos: config.eos.clone(),
            max_new_tokens: u64::from(job.request.max_tokens),
            stop_sequences: job.request.stop_sequences.clone(),
            hook: None,
        };
        // Copied here: the request keeps them, it may have to begin once more.
        driver
            .start_with_texts(job.conv, prompt, &job.request.copy_texts, rules)
            .map_err(checked)?;
        driver.set_draft(job.conv, job.request.draft);
        driver.set_opening(job.conv, job.request.opening);
        job.prompt_time = job.admitted.elapsed();
        job.writing_since = Some(Instant::now());
        // Only with `max_tokens` 0: the driver ends the conversation before the first pass.
        Ok(driver.finish_reason(job.conv))
    }

    /// Reads prompts until the writing conversations have waited long enough
    /// ([`EngineConfig::read_pause`]). Afterwards all of them get a row before the next read.
    /// `true`: it stopped for a first token ([`Worker::first_token_due`]).
    fn read(&mut self) -> bool {
        if self.owed_passes > 0 && self.driver.active() > 0 {
            self.owed_passes -= 1;
            return false;
        }
        self.owed_passes = 0;
        let mut first = false;
        let begun = Instant::now();
        // The oldest unread prompt is the one that is read ([`EngineConfig::serial_prompts`]).
        while let Some(next) = self.jobs.iter().find(|j| j.writing_since.is_none()) {
            let pause = if next.request.prompt.len() > LONG_PROMPT {
                self.config.read_pause_long
            } else {
                self.config.read_pause
            };
            let step = Instant::now();
            let before = self.core.borrow().counters.prefill_steps;
            self.prefill_one();
            // Nothing was read, and the disk is only looked after between two rounds.
            let waits = {
                let core = self.core.borrow();
                core.counters.prefill_steps == before && waits_to_be_saved(&core).is_some()
            };
            // Read together the prompts are done so much sooner that the others can write twice
            // as often meanwhile.
            let pause = match self.joint.is_empty() {
                true => pause,
                false => pause.min(self.config.read_pause_long),
            };
            let over = begun.elapsed() + step.elapsed() > pause;
            // Without a writing conversation nobody waits: back to the queue. Where answers begin
            // it is looked at first whether they go before the background and the next prompt.
            if self.driver.active() == 0 || (over && !self.answers_begin()) {
                break;
            }
            self.drop_cancelled();
            // With exact reuse the next prompt is let in only now that this one is read.
            self.admit();
            first = self.first_token_due();
            if first || over || waits {
                break;
            }
        }
        if !self.config.read_pause.is_zero() {
            let limit = self.shares().0.max(1);
            self.owed_passes = self.driver.active().div_ceil(limit).saturating_sub(1);
        }
        first
    }

    /// Whether the prompts that wait are read after the next pass, not before it: answers can
    /// begin, none goes on, and nobody more urgent waits ([`EngineConfig::first_token_first`]).
    /// Only asked after a step of reading, so that every round reads something.
    fn first_token_due(&self) -> bool {
        let ours = || self.jobs.iter().filter(|j| !j.background);
        let ready = || ours().filter(|j| j.writing_since.is_some());
        let mut unread = ours().filter(|j| j.writing_since.is_none()).peekable();
        if !self.answers_begin() || unread.peek().is_none() {
            return false;
        }
        // Without a free place one that has left stays in the queue.
        let mut queued = self.waiting.iter().filter(|w| !w.1.cancelled());
        let urgent_waits =
            unread.any(|j| self.is_urgent(&j.request)) || queued.any(|w| self.is_urgent(&w.0));
        !urgent_waits || ready().any(|j| self.is_urgent(&j.request))
    }

    /// Whether answers can begin and none goes on ([`EngineConfig::first_token_first`]).
    fn answers_begin(&self) -> bool {
        let ready = |j: &&Job| !j.background && j.writing_since.is_some();
        let mut ready = self.jobs.iter().filter(ready).peekable();
        // One that was set back for memory has sent some of its tokens before.
        let begins = |j: &Job| j.sent == 0 && j.sink.written() == 0;
        self.config.first_token_first && ready.peek().is_some() && ready.all(begins)
    }

    /// Conversations per pass, the most writing ones with drafts, and drafts per pass.
    fn shares(&self) -> (usize, usize, usize) {
        match (self.pass_rule(), self.driver.active()) {
            (PassRule::Limits, _) => (
                self.config.conversations_per_pass,
                self.config.draft_conversations,
                usize::MAX,
            ),
            (PassRule::Count, 0..=2) => (2, 2, usize::MAX),
            (PassRule::Count, 3) => (3, 3, 1),
            (PassRule::Count, 4..=6) => (4, 1, usize::MAX),
            (PassRule::Count, _) => (8, 1, usize::MAX),
            (PassRule::Cost, running) => {
                let most = self.config.max_rows_per_pass.min(COST_ROWS);
                let width = self.driver.gate().best_width(running, most);
                (width, usize::MAX, usize::MAX)
            }
        }
    }

    /// The rule all writing requests ask for, or that of the engine.
    fn pass_rule(&self) -> PassRule {
        let mut asked = self
            .jobs
            .iter()
            .filter(|j| j.writing_since.is_some() && !self.driver.is_paused(j.conv))
            .map(|j| j.request.pass_rule);
        asked
            .next()
            .flatten()
            .filter(|rule| asked.all(|other| other == Some(*rule)))
            .unwrap_or(self.config.pass_rule)
    }

    /// Whether a prompt is being read or waits to be.
    fn reading(&self) -> bool {
        !self.waiting.is_empty() || self.jobs.iter().any(|j| j.writing_since.is_none())
    }

    /// Extends the room of answers that reach the end of theirs, the oldest first. One that gets
    /// no more pauses, so that it does not take what others were promised, and goes on when they
    /// have ended. If all of them pause, the last one gives its memory up. Nothing without a
    /// backend that counts.
    fn keep_promises(&mut self) {
        if !self.core.borrow().backend.tends_memory() {
            return;
        }
        let reading = self.reading();
        loop {
            let mut order: Vec<usize> = (0..self.jobs.len()).collect();
            order.sort_by_key(|&i| (self.jobs[i].submitted, i));
            for i in order {
                let j = &self.jobs[i];
                // A pass can add a few tokens; the next piece is asked for before.
                if j.writing_since.is_none()
                    || j.promised >= j.request.max_tokens
                    || j.sent + PASS_ROOM < j.promised
                {
                    continue;
                }
                let mut guard = self.core.borrow_mut();
                let core = &mut *guard;
                let piece = ANSWER_ROOM.min(j.request.max_tokens - j.promised);
                let (_, open) = promises(&self.jobs, core);
                let need = open + u64::from(piece);
                while core.backend.tokens_left() < need
                    && free_one(core, &mut self.lot, self.clock, reading, true)
                {}
                let fits = core.backend.tokens_left() >= need;
                let job = &mut self.jobs[i];
                if fits {
                    job.promised += piece;
                } else if !job.halted {
                    core.counters.room_pauses += 1;
                }
                if job.halted == fits {
                    job.halted = !fits;
                    drop(guard);
                    // The one in the background goes on when nobody else writes either
                    // ([`Worker::give_way`]).
                    if !self.jobs[i].background || !fits {
                        self.driver.set_paused(self.jobs[i].conv, !fits);
                    }
                }
            }
            let goes_on = |j: &Job| !j.background && !j.halted;
            if !self.jobs.iter().any(|j| j.halted)
                || self.jobs.iter().any(goes_on)
                || self.disk_makes_room()
            {
                return;
            }
            if self.drop_background() || self.give_up_room() {
                continue;
            }
            // One answer has all the memory there is: it ends as if its length were reached.
            let Some(index) = self.jobs.iter().position(|j| j.halted) else {
                return;
            };
            self.core.borrow_mut().counters.room_stops += 1;
            self.finish(index, Finish::Length, true);
        }
    }

    /// Memory comes free by itself in a moment: an idle conversation is being written to disk,
    /// or one that came from there is about to be idle.
    fn disk_makes_room(&self) -> bool {
        let written = waits_to_be_saved(&self.core.borrow()).is_some();
        let fetching = self.disk.as_ref().and_then(|d| d.fetching.as_ref());
        written || fetching.is_some_and(|f| f.conv.is_some())
    }

    /// The answer that has a row in every pass ([`EngineConfig::long_answer_after`]).
    fn long_answer(&self) -> Option<u64> {
        let after = self.config.long_answer_after;
        if after.is_zero() || self.driver.active() < 2 {
            return None;
        }
        self.jobs
            .iter()
            .filter(|j| j.writing_since.is_some() && !j.background && !j.halted)
            .filter(|j| j.admitted.elapsed() >= after)
            .min_by_key(|j| j.admitted)
            .map(|j| j.conv)
    }

    /// One writing pass over the conversations the driver holds; `first`: for a first token before
    /// a prompt that waits ([`Worker::first_token_due`]); `short`: no long chain, which would hold
    /// that prompt up.
    fn write_one(&mut self, mut first: bool, short: bool) {
        self.keep_promises();
        if self.driver.active() == 0 {
            return;
        }
        // Every writing conversation may take a few rows. If the rest of the machine took what
        // they were promised, the request that came last makes room; an answer that is alone
        // ends as if its length had been reached.
        let reading_now = self.reading();
        loop {
            let rows = 16 * self.driver.active() as u64;
            let can_wait = !self.core.borrow().urgent;
            let fits = make_room(
                &mut self.core.borrow_mut(),
                &mut self.lot,
                rows,
                self.clock,
                reading_now,
                can_wait,
            );
            match fits {
                Ok(true) => break,
                Ok(false) if self.drop_background() || self.give_up_room() => {
                    if self.driver.active() == 0 {
                        return;
                    }
                }
                Ok(false) if self.disk_makes_room() => return,
                Ok(false) => {
                    let writes = |j: &Job| j.writing_since.is_some();
                    let Some(index) = self.jobs.iter().position(writes) else {
                        return;
                    };
                    self.core.borrow_mut().counters.room_stops += 1;
                    self.finish(index, Finish::Length, true);
                    return;
                }
                Err(message) => {
                    for index in (0..self.jobs.len()).rev() {
                        self.finish(index, Finish::Error(message.clone()), false);
                    }
                    return;
                }
            }
        }
        let reading = self.jobs.iter().any(|j| j.prefill.is_some());
        let long = self.long_answer();
        let alone = self.driver.active() == 1 && !reading && !short;
        let aside = self.set_aside(long);
        let (mut conversations, drafting, drafts) = self.shares();
        if long.is_some() {
            conversations = conversations.min(LONG_PLACES);
        }
        let by_cost = self.pass_rule() == PassRule::Cost;
        // A width is tried ([`EngineConfig::probe_widths`]) only where nobody waits behind the
        // pass to be read and the rule alone decides who is in it.
        if self.config.probe_widths
            && by_cost
            && !first
            && !short
            && long.is_none()
            && aside.is_empty()
            && !self.reading()
        {
            let most = self.config.max_rows_per_pass.min(COST_ROWS);
            let running = self.driver.active();
            if let Some(all) = self.driver.gate_mut().probe_width(running, most) {
                conversations = all;
                self.driver.probe_next();
            }
        }
        if self.config.probe_drafts {
            let waits = first || short || long.is_some() || !aside.is_empty() || self.reading();
            self.driver.hold_draft_probes(waits);
        }
        // A block only where the backend can take it now: not beside a prompt being read.
        let mut blocks = self.config.copy.blocks;
        if blocks > 0 {
            // Of a masked answer every row would bring its logits to the host.
            let writes = |j: &&Job| j.writing_since.is_some() && !self.driver.is_paused(j.conv);
            let mut writing = self.jobs.iter().filter(writes);
            let masked = writing.any(|j| self.shared.masks.holds(j.conv));
            let takes = alone && !masked && {
                let backend = &mut self.core.borrow_mut().backend;
                matches!(backend.takes_chain(blocks), Ok(true))
            };
            blocks = if takes { blocks } else { 0 };
        }
        self.driver.set_blocks(blocks);
        self.driver.set_first(long);
        self.driver.set_shares(conversations, drafting, drafts);
        let rows = match by_cost {
            true => self.config.max_rows_per_pass.min(COST_ROWS),
            false => self.max_draft_rows,
        };
        self.driver.set_by_cost(by_cost, rows);
        let result = self
            .driver
            .step()
            .map(|report| (report.tokens.clone(), report.finished.clone()))
            .map_err(checked);
        // Whoever was left out has lost nothing if the pass failed.
        let failed_in: Vec<u64> = match &result {
            Ok(_) => Vec::new(),
            Err(_) => {
                let writes = |j: &&Job| j.writing_since.is_some();
                let mut inside: Vec<u64> =
                    self.jobs.iter().filter(writes).map(|j| j.conv).collect();
                inside.retain(|c| !self.driver.is_paused(*c));
                inside
            }
        };
        for conv in aside {
            self.driver.set_paused(conv, false);
        }
        let (tokens, finished) = match result {
            Ok(parts) => parts,
            Err(message) => {
                // The pass is lost for every conversation in it.
                for index in (0..self.jobs.len()).rev() {
                    if failed_in.contains(&self.jobs[index].conv) {
                        self.finish(index, Finish::Error(message.clone()), false);
                    }
                }
                return;
            }
        };
        if reading {
            // A writing pass between two steps of a prefill.
            self.core.borrow_mut().counters.prefill_interleaved_passes += 1;
        }
        // Whose mask leaves no token: the pass holds an end token in its place.
        let mut broken = self.shared.masks.take_failed();
        for (conv, token) in tokens {
            if broken.contains_key(&conv) && self.config.eos.contains(&token) {
                continue;
            }
            let Some(job) = self
                .jobs
                .iter_mut()
                .find(|j| j.conv == conv && j.writing_since.is_some())
            else {
                continue;
            };
            let position = job.request.prompt.len() as u64 + u64::from(job.sent);
            self.shared.shortlist.borrow_mut().record(conv, token);
            let logprob = self.shared.logprobs.borrow_mut().remove(&(conv, position));
            job.sent += 1;
            if job.first_token.is_none() && job.sink.written() == 0 {
                let waited = job.submitted.elapsed();
                job.first_token = Some(waited);
                let counters = &mut self.core.borrow_mut().counters;
                let seconds = waited.as_secs_f64();
                counters.first_tokens += 1;
                counters.first_token_sum_s += seconds;
                counters.first_token_max_s = counters.first_token_max_s.max(seconds);
                counters.first_token_last_s = seconds;
                // The pass counts once, however many begin in it.
                counters.first_token_passes += u64::from(std::mem::take(&mut first));
            }
            job.sink.send(Event::Token { id: token, logprob });
        }
        self.shared.logprobs.borrow_mut().clear();
        for (conv, reason) in finished {
            if let Some(index) = self.jobs.iter().position(|j| j.conv == conv)
                && !broken.contains_key(&conv)
            {
                self.finish(index, finish_of(reason), true);
            }
        }
        for (conv, message) in broken.drain() {
            if let Some(index) = self.jobs.iter().position(|j| j.conv == conv) {
                // What was computed is right; no fault of the backend.
                self.finish_job(index, Finish::Error(message), true);
            }
        }
        self.hand_out_shortlists();
        let observed = std::mem::take(&mut self.core.borrow_mut().mtp_observed);
        // Conversations that draft in one step are booked with an equal share each.
        if observed.iter().all(|o| o.0 == 1) {
            let seconds = observed.iter().map(|o| o.1).sum();
            self.driver
                .gate_mut()
                .observe_draft_step(observed.len(), seconds);
        }
        for (steps, seconds) in observed {
            self.driver.gate_mut().observe_draft(0, steps, seconds);
        }
    }

    /// Gives the backend the draft short list of every writing conversation whose list changed.
    fn hand_out_shortlists(&mut self) {
        let mut shortlist = self.shared.shortlist.borrow_mut();
        let mut core = self.core.borrow_mut();
        for job in &self.jobs {
            if job.writing_since.is_none() {
                continue;
            }
            let (pays, flipped) = shortlist.pays(job.conv, self.shortlist_max_miss);
            let changed = shortlist.take_changed(job.conv);
            if flipped && !pays {
                // An empty list: the backend drafts from the whole vocabulary again.
                core.backend.set_draft_shortlist(job.conv, &[]);
                core.counters.shortlists_off += 1;
            } else if pays && (changed || flipped) {
                let tokens = shortlist.tokens(job.conv);
                core.backend.set_draft_shortlist(job.conv, &tokens);
                core.counters.shortlists_sent += 1;
            }
        }
    }

    /// Upkeep of the conversation memory between passes: idle conversations stay until the
    /// machine as a whole runs short, also because other programs need more. Then they go to disk,
    /// one after the other, until enough is left. If the machine is about to run out, nobody waits
    /// for the disk, and answers give way as well.
    fn tend_memory(&mut self) {
        let reading = self.reading();
        let idle = self.jobs.is_empty();
        let mut guard = self.core.borrow_mut();
        let core = &mut *guard;
        match core.backend.tend_memory(idle).map_err(checked) {
            Ok(short) => {
                self.short = short;
                core.urgent = short && core.backend.memory_urgent();
                if short {
                    let urgent = core.urgent;
                    // The memory of others is not there in time if it has to be written first.
                    let freed = match saved_idle(core, self.clock) {
                        Some(id) => {
                            close_idle(core, id, &mut |_, _| {});
                            core.counters.room_evictions += 1;
                            true
                        }
                        None => free_one(core, &mut self.lot, self.clock, reading, !urgent),
                    };
                    if freed && let Err(e) = core.backend.return_memory() {
                        audit_failure(e);
                    }
                    let stuck = core.backend.memory_stuck();
                    drop(guard);
                    if urgent && !freed {
                        self.give_up_room();
                    }
                    if stuck {
                        self.stop_reading_for_others();
                    }
                } else if core.backend.below_reserve() {
                    refill_reserve(core, &mut self.lot, self.clock, reading);
                }
            }
            Err(message) => {
                use std::io::Write as _;
                let _ = writeln!(std::io::stderr(), "conversation memory: {message}");
            }
        }
    }

    /// Other programs need memory that cannot go back to them while a prompt is read: its reading
    /// stops for a moment and goes on from the last chunk.
    fn stop_reading_for_others(&mut self) {
        let reads = |j: &Job| j.prefill.is_some() && !self.joint.contains(&j.conv);
        let Some(index) = self.jobs.iter().position(reads) else {
            return;
        };
        self.core.borrow_mut().counters.room_restarts += 1;
        self.set_back(index);
        if let Err(message) = self
            .core
            .borrow_mut()
            .backend
            .return_memory()
            .map_err(checked)
        {
            use std::io::Write as _;
            let _ = writeln!(std::io::stderr(), "conversation memory: {message}");
        }
    }

    /// Tells everybody whose request waits that it is not forgotten: clients and proxies end a
    /// stream that is silent for minutes.
    fn tell_waiting(&mut self) {
        if self.told.elapsed() < self.config.waiting_every {
            return;
        }
        self.told = Instant::now();
        let queued = self.waiting.iter_mut().chain(&mut self.background);
        let on_disk = self.disk.iter_mut().flat_map(|d| {
            let fetched = d.fetching.as_mut().map(|f| &mut f.request);
            fetched.into_iter().chain(&mut d.queue)
        });
        for (_, sink, _) in queued.chain(on_disk) {
            sink.waiting();
        }
        for job in &mut self.jobs {
            if job.halted || job.writing_since.is_none() || job.sink.written() > 0 {
                job.sink.waiting();
            }
        }
    }

    /// Ends everything; used when the engine stops.
    fn abort_all(&mut self, message: &str) {
        // Shutdown interrupts the stream, but is not a backend fault. Cleanup
        // still checks every prefill abort and close operation.
        for index in (0..self.jobs.len()).rev() {
            let keep = self.save_until.is_some();
            self.finish_job(index, Finish::Error(message.to_owned()), keep);
        }
        if let Some(disk) = &mut self.disk {
            if disk.fetching.as_ref().is_some_and(|f| f.begun) {
                disk.skip(false);
            }
            self.waiting.extend(disk.fetching.take().map(|f| f.request));
            self.waiting.append(&mut disk.queue);
        }
        self.waiting.append(&mut self.background);
        while let Some((request, sink, _)) = self.waiting.pop_front() {
            self.queued.fetch_sub(1, Ordering::Relaxed);
            end_unread(&request, sink, message);
        }
    }

    /// Copies the counters to where the handle reads them.
    /// The tokens there is memory for, at most [`LOOK_EVERY`] old: asking the system in every
    /// pass costs more than it tells. Only for what is written ahead of time. What gives memory
    /// back ([`Worker::tend_memory`]) and what lets requests in ask for themselves.
    fn tokens_left_lately(&self, core: &Core<B>) -> u64 {
        match self.left_seen.get() {
            Some((at, left)) if at.elapsed() < LOOK_EVERY => left,
            _ => {
                let left = core.backend.tokens_left();
                self.left_seen.set(Some((Instant::now(), left)));
                left
            }
        }
    }

    /// The bytes of idle conversations, for the statistics. Counting goes through all their pages,
    /// so while answers are written it happens when something has changed, or now and then.
    fn held_bytes_lately(&self, core: &Core<B>) -> u64 {
        let mut now = [0; 3];
        for rec in core.convs.values().filter(|rec| !rec.busy) {
            now[0] += 1;
            now[1] += rec.tokens.len() as u64;
            now[2] += (rec.checkpoints.len() + rec.ahead.len()) as u64;
        }
        match self.held_seen.get() {
            Some((at, seen, bytes))
                if seen == now && !self.jobs.is_empty() && at.elapsed() < LOOK_EVERY =>
            {
                bytes
            }
            _ => {
                let bytes = held_bytes(core);
                self.held_seen.set(Some((Instant::now(), now, bytes)));
                bytes
            }
        }
    }

    fn publish(&self) {
        let core = self.core.borrow();
        let driver = self.driver.stats();
        let disk = self
            .disk
            .as_ref()
            .map_or_else(DiskCounters::default, |d| d.counters);
        let snapshot = EngineStats {
            ready_up_to_tokens: core.backend.proven_len(),
            requests: self.totals.requests,
            completed: self.totals.completed,
            cancelled: self.totals.cancelled,
            failed: self.totals.failed,
            active: self.jobs.len() as u64,
            queued: self.waiting.len() as u64,
            held: core.convs.values().filter(|rec| !rec.busy).count() as u64,
            held_tokens: core
                .convs
                .values()
                .filter(|rec| !rec.busy)
                .map(|rec| rec.tokens.len() as u64)
                .sum(),
            held_bytes: self.held_bytes_lately(&core),
            max_held_bytes: self.config.max_held_bytes,
            byte_evictions: core.counters.byte_evictions,
            room_evictions: core.counters.room_evictions,
            room_pauses: core.counters.room_pauses,
            room_restarts: core.counters.room_restarts,
            room_stops: core.counters.room_stops,
            buffers_spared: core.counters.buffers_spared,
            reserve_opened: core.counters.reserve_opened,
            disk_saved: disk.saved,
            disk_pages_written: disk.pages_written,
            disk_fetched: disk.fetched,
            disk_fetched_ahead: disk.fetched_ahead,
            disk_fetched_tokens: disk.fetched_tokens,
            disk_errors: disk.save_errors + disk.fetch_errors,
            disk_bytes_written: disk.bytes_written,
            disk_bytes_read: disk.bytes_read,
            disk_fetch_seconds: disk.fetch_seconds,
            disk_fetch_longest_s: disk.fetch_longest_s,
            disk_read_seconds: disk.read_seconds,
            disk_open_seconds: disk.open_seconds,
            disk_fetch_slow: disk.fetch_slow,
            disk_fetch_left: disk.fetch_left,
            read_again: core.counters.read_again,
            read_again_tokens: core.counters.read_again_tokens,
            cache_hits: core.counters.cache_hits,
            keyed_hits: core.counters.keyed_hits,
            forks: core.counters.forks,
            fork_errors: core.counters.fork_errors,
            rollbacks: core.counters.rollbacks,
            evictions: core.counters.evictions,
            logit_rows_read: core.counters.logit_rows_read,
            picked_rows: core.counters.picked_rows,
            head_shortcuts: core.counters.head_shortcuts,
            checkpoints_dropped: core.counters.checkpoints_dropped,
            parked: self.lot.parked.len() as u64,
            parked_bytes: self.lot.bytes(),
            parked_dropped: self.lot.dropped,
            parks: core.counters.parks,
            park_seconds: core.counters.park_seconds,
            park_longest_s: core.counters.park_longest_s,
            loads: core.counters.loads,
            reuse_seconds: core.counters.reuse_seconds,
            settled_tokens: core.counters.settled_tokens,
            pictures_encoded: self.pictures.encoded,
            picture_seconds: self.pictures.seconds,
            pictures_held: self.pictures.len() as u64,
            settle_seconds: core.counters.settle_seconds,
            shortlist_coverage: self.shared.shortlist.borrow().coverage(),
            shortlists_sent: core.counters.shortlists_sent,
            shortlists_off: core.counters.shortlists_off,
            fruitless_passes: driver.fruitless_passes,
            copied: driver.copy.clone(),
            openings: driver.opening,
            sure_passes: driver.sure_passes,
            prompt_tokens: self.totals.prompt_tokens,
            cached_tokens: self.totals.cached_tokens,
            completion_tokens: self.totals.completion_tokens,
            prefill_passes: core.counters.prefill_passes,
            prefill_rows: core.counters.prefill_rows,
            prefill_chunk: self.prefill_chunk as u64,
            prefill_steps: core.counters.prefill_steps,
            prefill_submissions: core.counters.prefill_submissions,
            prefill_longest_step_s: core.counters.prefill_longest_step_s,
            prefill_interleaved_passes: core.counters.prefill_interleaved_passes,
            prefill_aborts: core.counters.prefill_aborts,
            joint_reads: core.counters.joint_reads,
            joint_prompts: core.counters.joint_prompts,
            background_stops: core.counters.background_stops,
            priority_passes: core.counters.priority_passes,
            first_token_passes: core.counters.first_token_passes,
            read_pauses: core.counters.read_pauses,
            prefills_running: self.jobs.iter().filter(|j| j.prefill.is_some()).count() as u64,
            first_tokens: core.counters.first_tokens,
            first_token_sum_s: core.counters.first_token_sum_s,
            first_token_max_s: core.counters.first_token_max_s,
            first_token_last_s: core.counters.first_token_last_s,
            passes: driver.passes,
            rows: driver.rows,
            mandatory_rows: driver.mandatory_rows,
            draft_rows: driver.draft_rows,
            accepted_draft_rows: driver.accepted_draft_rows,
            discarded_rows: driver.discarded_rows,
            mtp_calls: core.counters.mtp_calls,
            mtp_steps: core.counters.mtp_steps,
            mtp_errors: core.counters.mtp_errors,
            mtp_groups: core.counters.mtp_groups,
            mtp_coupled: self.config.mtp_coupled,
            mtp_picked_steps: core.counters.mtp_picked_steps,
            mtp_confidence_sum: core.counters.mtp_confidence_sum,
            prefill_seconds: core.counters.prefill_seconds,
            pass_seconds: core.counters.pass_seconds,
            write_times: core.backend.write_times().since(&core.write_times_before),
            mtp_seconds: core.counters.mtp_seconds,
            passes_by_rows: core
                .counters
                .passes_by_rows
                .iter()
                .enumerate()
                .filter(|(_, (n, _))| *n > 0)
                .map(|(i, &(passes, seconds))| crate::stats::PassBucket {
                    rows: i as u32 + 1,
                    passes,
                    seconds,
                })
                .collect(),
            width_probes: self
                .config
                .probe_widths
                .then(|| driver.width_probes.clone()),
            draft_probes: self.config.probe_drafts.then_some(driver.draft_probes),
            cost_profile: self
                .driver
                .gate()
                .cost_profile()
                .map(|_| self.cost_profile_name.clone()),
            seeds_chosen: self.totals.seeds_chosen,
            last_seed: self.totals.last_seed,
            sources: driver
                .sources
                .iter()
                .map(|s| SourceCounters {
                    name: s.name.clone(),
                    proposals: s.proposals,
                    proposed_tokens: s.proposed_tokens,
                    proposed_by_depth: s.proposed_by_depth.clone(),
                    rows: s.rows(),
                    accepted: s.accepted(),
                    rows_by_depth: s.rows_by_depth.clone(),
                    accepted_by_depth: s.accepted_by_depth.clone(),
                    scored_by_depth: s.scored_by_depth.clone(),
                    scored_hits_by_depth: s.scored_hits_by_depth.clone(),
                    scored_by_claim: s.scored_by_claim.clone(),
                    scored_hits_by_claim: s.scored_hits_by_claim.clone(),
                })
                .collect(),
        };
        match self.stats.lock() {
            Ok(mut guard) => *guard = snapshot,
            Err(poisoned) => *poisoned.into_inner() = snapshot,
        }
    }
}

/// Rows per prefill chunk: [`EngineConfig::prefill_chunk`] if set, else the backend's
/// preference ([`Backend::prefill_chunk`]), else [`moe_core::DEFAULT_PREFILL_CHUNK`].
pub(crate) fn effective_prefill_chunk<B: Backend>(config: &EngineConfig, backend: &B) -> usize {
    match config.prefill_chunk {
        0 => backend
            .prefill_chunk()
            .unwrap_or(moe_core::DEFAULT_PREFILL_CHUNK)
            .max(1),
        n => n,
    }
}

fn finish_of(reason: FinishReason) -> Finish {
    match reason {
        FinishReason::Eos(_) | FinishReason::Hook => Finish::Eos,
        FinishReason::StopSequence(index) => Finish::StopSequence(index),
        FinishReason::Length => Finish::Length,
    }
}

/// The body of the worker thread.
pub(crate) fn run<B: Backend>(
    backend: B,
    config: EngineConfig,
    rx: Receiver<Command>,
    stats: Arc<Mutex<EngineStats>>,
    queued: Arc<AtomicUsize>,
    clock: moe_draft::SharedClock,
) {
    let mut worker = Worker::new(backend, config, stats, queued, clock);
    worker.publish();
    'serve: loop {
        stage::step();
        if worker.idle() {
            let stopping = worker.save_until.is_some();
            if stopping {
                // Reading the last answer once more is work for the next turn, which is not here.
                worker.settle_for(None);
                worker.to_settle = None;
            }
            if let Err(message) = worker.rest(true) {
                worker.proof_failed(&message);
                break;
            }
            // A request that follows at once finds nothing begun.
            let early = match worker.to_settle {
                Some(_) if !worker.asks_the_disk() => {
                    match stage::recv_timeout(&rx, worker.config.settle_after) {
                        Ok(command) => Some(Some(command)),
                        Err(RecvTimeoutError::Timeout) => None,
                        Err(RecvTimeoutError::Disconnected) => Some(None),
                    }
                }
                _ => None,
            };
            let tends = worker.core.borrow().backend.tends_memory() || worker.disk.is_some();
            // Who waited for the server asks at once and should not meet a round of the proof.
            let mut quiet = worker.config.prove_after;
            let mut spare_after = worker.config.spare_after;
            // Without memory for the proof it comes later, and everything else goes on.
            let mut prove_at = Instant::now();
            let command = loop {
                if let Some(command) = early {
                    break command;
                }
                if !worker.settle_step() {
                    // A request whose conversation comes from the disk is not idleness.
                    let unproven = worker.proven_limit().is_some();
                    if !stopping && unproven && !worker.disk_active() && Instant::now() >= prove_at
                    {
                        match stage::recv_timeout(&rx, quiet) {
                            Ok(command) => break Some(command),
                            Err(RecvTimeoutError::Disconnected) => break None,
                            Err(RecvTimeoutError::Timeout) => {}
                        }
                        quiet = Duration::ZERO;
                        match worker.prove_round(true) {
                            Ok(true) => {}
                            Ok(false) => prove_at = Instant::now() + PROVE_AGAIN,
                            Err(message) => {
                                worker.proof_failed(&message);
                                break 'serve;
                            }
                        }
                        continue;
                    }
                    if !stopping
                        && !unproven
                        && worker.core.borrow().backend.has_spare_work()
                        && !worker.disk_active()
                    {
                        match stage::recv_timeout(&rx, spare_after) {
                            Ok(command) => break Some(command),
                            Err(RecvTimeoutError::Disconnected) => break None,
                            Err(RecvTimeoutError::Timeout) => {}
                        }
                        spare_after = Duration::ZERO;
                        let step = worker.core.borrow_mut().backend.spare_step();
                        if let Err(e) = step {
                            worker.proof_failed(&format!("work in idle time: {e}"));
                            break 'serve;
                        }
                        if tends {
                            worker.tend_disk();
                            if !worker.idle() {
                                continue 'serve;
                            }
                        }
                        continue;
                    }
                    if !tends && !unproven {
                        break rx.recv().ok();
                    }
                    worker.publish();
                    let pause = if worker.disk_active() {
                        Duration::from_micros(500)
                    } else {
                        // Other programs may need memory at any moment.
                        Duration::from_millis(250)
                    };
                    match stage::recv_timeout(&rx, pause) {
                        Ok(command) => break Some(command),
                        Err(RecvTimeoutError::Timeout) => {
                            worker.tend_disk();
                            if !worker.idle() {
                                // A request has its conversation back.
                                continue 'serve;
                            }
                            // Or still waits for it, and nobody else is here.
                            worker.tell_waiting();
                            if pause.as_millis() > 1 {
                                worker.tend_memory();
                            }
                            continue;
                        }
                        Err(RecvTimeoutError::Disconnected) => break None,
                    }
                }
                // Reading an answer again is for when nobody waits. A request whose conversation
                // comes from the disk does, although it stands in another queue.
                if worker.asks_the_disk() {
                    worker.tend_disk();
                    if !worker.idle() {
                        continue 'serve;
                    }
                }
                match rx.try_recv() {
                    Ok(command) => break Some(command),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => break None,
                }
            };
            match command {
                Some(Command::Generate(request, sink, at)) => {
                    let request = *request;
                    worker.settle_for(Some(&request));
                    worker.enqueue(request, sink, at);
                    if !worker.gather(&rx) {
                        break;
                    }
                }
                Some(Command::SaveUntil(until)) => {
                    worker.save_before(until);
                    continue 'serve;
                }
                Some(Command::Shutdown) | None => {
                    worker.settle_for(None);
                    break;
                }
            }
        }
        // A request that came back from disk ends the idle time as well: what was begun in it
        // would keep its conversation in use and its memory taken.
        if worker.settling.is_some() {
            let request = worker.waiting.front().map(|w| w.0.clone());
            worker.settle_for(request.as_ref());
        }
        if let Err(message) = worker.rest(false) {
            worker.proof_failed(&message);
            break;
        }
        if worker.only_the_disk_works() {
            // As in idle time, instead of turning round and round.
            match stage::recv_timeout(&rx, Duration::from_micros(500)) {
                Ok(Command::Generate(request, sink, at)) => worker.enqueue(*request, sink, at),
                Ok(Command::SaveUntil(until)) => worker.save_before(until),
                Ok(Command::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
        loop {
            match rx.try_recv() {
                Ok(Command::Generate(request, sink, at)) => {
                    worker.enqueue(*request, sink, at);
                }
                Ok(Command::SaveUntil(until)) => worker.save_before(until),
                Ok(Command::Shutdown) | Err(TryRecvError::Disconnected) => break 'serve,
                Err(TryRecvError::Empty) => break,
            }
        }
        worker.tend_disk();
        // First those who left: who stops an answer and asks again at once finds the
        // conversation free.
        worker.drop_cancelled();
        worker.give_way();
        if let Err(message) = worker.prove_wanted() {
            worker.proof_failed(&message);
            break 'serve;
        }
        worker.make_way();
        worker.admit();
        worker.look_ahead();
        let first = worker.read();
        worker.write(first);
        worker.tend_memory();
        worker.park_rest();
        worker.tell_waiting();
        worker.publish();
    }
    worker.drop_cancelled();
    worker.abort_all("the engine was shut down");
    worker.save_the_rest(&rx);
    worker.publish();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_safety_stop_runs_nothing_of_the_libraries() {
        // The driver cleans up at the exit of a process, while its threads may still translate
        // kernels. Here that ends the process with another code.
        extern "C" fn library() {
            // SAFETY: ends the process at once.
            unsafe { libc::_exit(99) }
        }
        if std::env::var_os("MOE_TEST_BACKEND_STOP").is_some() {
            // SAFETY: a function without arguments that lives as long as the process.
            assert_eq!(unsafe { libc::atexit(library) }, 0);
            enable_audit();
            audit_failure("because");
            unreachable!("it goes on");
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "worker::tests::a_safety_stop_runs_nothing_of_the_libraries",
                "--nocapture",
            ])
            .env("MOE_TEST_BACKEND_STOP", "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(said.contains("safety stop: backend: because"), "{said}");
        assert_eq!(output.status.code(), Some(3), "{said}");
    }
}
