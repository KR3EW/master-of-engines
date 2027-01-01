//! A backend whose answers depend on everything that was read and written before, and on how it was
//! read: the hidden "bits" of a prompt row depend on the group of four rows it was read in, those
//! of a written row on the write path. A wrong page, a wrong length or a mixed-up conversation
//! changes the answer. The logits of [`ToyBackend`] know the last three tokens only.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use moe_core::prefill::{PrefillRequest, PrefillStep, PrefillTask};
use moe_core::{
    Backend, ConversationState, ImagePoint, ModelDesc, MtpDraft, PassOptions, PassOutput,
    RowRequest, StateImage,
};
use moe_engine::stage::Stage;
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{OutputMask, SamplerParams};
use moe_grammar::{MaskError, TokenMask};

pub const VOCAB: usize = 64;
/// Tokens of a page on disk.
pub const PAGE: usize = 256;
/// Starts a message.
pub const INST: u32 = 3;
/// Shortest prompt on the prompt path.
pub const MIN: usize = 32;

pub fn mix(a: u64, b: u64) -> u64 {
    let mut x = a.rotate_left(23) ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

#[derive(Clone, Default)]
struct Conv {
    tokens: Vec<u32>,
    /// The state after every token.
    state: Vec<u64>,
}

impl Conv {
    fn last(&self) -> u64 {
        self.state.last().copied().unwrap_or(1)
    }
    /// Reads a prompt from the end on: groups of four rows counted from there.
    fn read(&mut self, tokens: &[u32]) {
        for group in tokens.chunks(4) {
            let before = self.last();
            let all = group.iter().fold(before, |h, &t| mix(h, u64::from(t)));
            for &t in group {
                let next = mix(self.last() ^ all, u64::from(t));
                self.tokens.push(t);
                self.state.push(next);
            }
        }
    }
    fn write(&mut self, token: u32) {
        let next = mix(self.last() ^ 0x77, u64::from(token));
        self.tokens.push(token);
        self.state.push(next);
    }
}

fn logits(state: u64) -> Vec<f32> {
    let of = |t| (mix(state, t) >> 44) as f32 / 1e5;
    (0..VOCAB as u64).map(of).collect()
}

fn best(logits: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[b] {
            b = i;
        }
    }
    b as u32
}

/// Ends an answer, where masks are in play.
pub const EOS: u32 = 2;
/// How far back a text that repeats itself looks.
const BACK: usize = 150;

/// The logits of a text that repeats itself: mostly what stood there [`BACK`] tokens before.
fn logits_of(state: u64, back: Option<u32>) -> Vec<f32> {
    let mut l = logits(state);
    if let Some(t) = back.filter(|_| !mix(state, 9).is_multiple_of(40)) {
        l[t as usize] += 100.0;
    }
    l
}

/// Allows a part of the tokens, which depends on all tokens before. In a free stretch nearly all.
#[derive(Clone)]
pub struct HashMask(Vec<(u64, bool)>);

pub const ENTER: [u32; 3] = [5, 6, 7];
pub const LEAVE: [u32; 4] = [8, 9, 10, 11];

pub fn hash_mask(seed: u64, free: bool) -> OutputMask {
    OutputMask::new(Box::new(HashMask(vec![(seed, free)]))).with_free(free, &ENTER, &LEAVE)
}

impl HashMask {
    fn allows(&self, t: u32) -> bool {
        let (h, free) = *self.0.last().unwrap();
        let d = mix(h, u64::from(t)) >> 7;
        if free {
            !d.is_multiple_of(6)
        } else {
            d.is_multiple_of(3) || t == 20 + (h % 30) as u32
        }
    }
}

impl TokenMask for HashMask {
    fn fill(&mut self, allowed: &mut [u64]) {
        allowed.fill(0);
        for t in (0..VOCAB as u32).filter(|t| self.allows(*t)) {
            allowed[t as usize / 64] |= 1 << (t % 64);
        }
    }
    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        if !self.allows(token) {
            return Err(MaskError::Rejected { token });
        }
        let (h, free) = *self.0.last().unwrap();
        let free = if free {
            !LEAVE.contains(&token)
        } else {
            ENTER.contains(&token)
        };
        self.0.push((mix(h ^ 0x55, u64::from(token)), free));
        Ok(())
    }
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        let available = self.0.len() - 1;
        if tokens > available {
            return Err(MaskError::Rollback {
                asked: tokens,
                available,
            });
        }
        self.0.truncate(available + 1 - tokens);
        Ok(())
    }
    fn may_end(&self) -> bool {
        self.0.last().unwrap().0.is_multiple_of(50)
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

/// The answer without any engine, for texts that repeat themselves, with or without a mask; ends
/// with [`EOS`] if `ends`.
pub fn by_hand(
    prompt: &[u32],
    n: usize,
    (params, seed): (&SamplerParams, u64),
    (echo, ends): (bool, bool),
    mask: Option<&OutputMask>,
) -> Vec<u32> {
    let mut output = mask.map(|m| m.follow(VOCAB, &[EOS]));
    let mut conv = Conv::default();
    let (last, read) = prompt.split_last().unwrap();
    if read.len() >= MIN {
        conv.read(read);
    } else {
        read.iter().for_each(|t| conv.write(*t));
    }
    let (mut out, mut t) = (Vec::new(), *last);
    while out.len() < n {
        conv.write(t);
        let at = conv.tokens.len();
        let back = at.checked_sub(BACK).filter(|_| echo);
        let l = logits_of(conv.last(), back.map(|i| conv.tokens[i]));
        t = match &mut output {
            None => {
                moe_sample::sample(&l, params, seed, at as u64)
                    .unwrap()
                    .token
            }
            Some(o) => o.draw(&l, params, seed, at as u64).unwrap().token,
        };
        out.push(t);
        if ends && t == EOS {
            break;
        }
        if let Some(o) = &mut output {
            o.accept(t).unwrap();
            o.keep();
        }
    }
    out
}

/// The answer without any engine: the prompt but its last token is read, the rest written.
pub fn cold(prompt: &[u32], n: usize) -> Vec<u32> {
    alone(prompt, n, |logits, _| best(logits))
}

/// The same with the tokens drawn.
pub fn sampled(prompt: &[u32], n: usize, params: &SamplerParams, seed: u64) -> Vec<u32> {
    let draw = |logits: &[f32], at| moe_sample::sample(logits, params, seed, at).unwrap();
    alone(prompt, n, |logits, at| draw(logits, at).token)
}

fn alone(prompt: &[u32], n: usize, pick: impl Fn(&[f32], u64) -> u32) -> Vec<u32> {
    let mut conv = Conv::default();
    let (last, read) = prompt.split_last().unwrap();
    if read.len() >= MIN {
        conv.read(read);
    } else {
        read.iter().for_each(|t| conv.write(*t));
    }
    let (mut out, mut t) = (Vec::new(), *last);
    while out.len() < n {
        conv.write(t);
        t = pick(&logits(conv.last()), conv.tokens.len() as u64);
        out.push(t);
    }
    out
}

/// What the backend answers instead.
#[derive(Debug)]
pub enum Fault {
    Toy(ToyError),
    /// The machine has no memory for this now. An answer, not a fault of the device.
    NoRoom(&'static str),
    /// So many tokens are not proven yet: the device refuses them.
    Unproven(u64),
}

impl From<ToyError> for Fault {
    fn from(e: ToyError) -> Self {
        Fault::Toy(e)
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fault::Toy(e) => e.fmt(f),
            Fault::NoRoom(what) => write!(f, "out of conversation memory: {what}"),
            Fault::Unproven(end) => write!(f, "{end} tokens are not proven yet"),
        }
    }
}

impl std::error::Error for Fault {}

/// A checkpoint, counted while it lives.
pub struct Point(usize, Arc<AtomicUsize>);

impl Drop for Point {
    fn drop(&mut self) {
        self.1.fetch_sub(1, Relaxed);
    }
}

/// What the backend was asked to compute. A conversation goes by its first token.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    /// A step of a prompt; whether it was the last one.
    Read(u32, bool),
    /// The same for prompts read together.
    Together(Vec<u32>, bool),
    Pass(Vec<u32>),
    /// It was asked whether the next pass may verify a long chain.
    Chain,
    /// A round of the proof of longer conversations.
    Proof,
}

pub type Watch = Box<dyn FnMut(Did) + Send>;

/// What the test changes while the engine runs.
#[derive(Default)]
pub struct Machine {
    /// Hears of every step, in the thread of the worker and in its order.
    pub watch: Mutex<Option<Watch>>,
    /// 1: other programs need memory; 2: urgently.
    pub short: AtomicU64,
    /// Tokens other programs have taken from the room.
    pub taken: AtomicU64,
    /// Microseconds it takes to hear that there is no room, and how often that was so.
    pub full_us: AtomicU64,
    pub full: AtomicU64,
    /// Not 0: memory cannot go back while a prompt is read.
    pub stuck: AtomicU64,
    /// Not 0: the backend is gone, and with it the worker.
    pub gone: AtomicU64,
    /// So many more times there is no memory for the state of a new conversation.
    pub no_state: AtomicU64,
    /// The same for a checkpoint.
    pub no_point: AtomicU64,
    /// And so many times none for the buffers a prompt is read with.
    pub no_buffers: AtomicU64,
    /// The next time a conversation goes back it fails halfway.
    pub bad_rollback: AtomicU64,
    /// And so many times none for the next step of a prompt, whose reading ends with that.
    pub no_step: AtomicU64,
    /// And so many times none for a round of the proof.
    pub no_proof: AtomicU64,
    /// Tokens a conversation may have until the proof is over; 0: it is.
    pub proven: AtomicU64,
    /// Steps left of the work for idle time.
    pub spare: AtomicU64,
    /// Not 0: texts repeat themselves.
    pub echo: AtomicU64,
    /// Requests with a mask, and passes of 32 rows and more.
    pub masked: AtomicU64,
    pub blocks: AtomicU64,
    /// States put in host memory and taken back.
    pub parked: AtomicU64,
    pub unparked: AtomicU64,
    /// Conversations the backend holds.
    pub open: AtomicU64,
    /// How often there was no memory, rounds of the proof, and steps in idle time.
    pub refused: AtomicU64,
    pub proofs: AtomicU64,
    pub spared: AtomicU64,
    live: Arc<AtomicUsize>,
}

impl Machine {
    /// Whether one of the `times` is left; it is gone then.
    fn takes(times: &AtomicU64) -> bool {
        // Only the thread of the worker takes some.
        let left = times.load(Relaxed);
        times.store(left.saturating_sub(1), Relaxed);
        left > 0
    }
    fn state(&self, times: &AtomicU64) -> Result<(), Fault> {
        if Self::takes(times) {
            self.refused.fetch_add(1, Relaxed);
            return Err(Fault::NoRoom("no state is free"));
        }
        Ok(())
    }
    fn within_proof(&self, end: u64) -> Result<(), Fault> {
        match self.proven.load(Relaxed) {
            0 => Ok(()),
            proven if end <= proven => Ok(()),
            _ => Err(Fault::Unproven(end)),
        }
    }
}

/// Memory for all conversations, and the pace.
pub struct Size {
    /// Tokens there is room for.
    pub room: u64,
    /// Tokens of the reserve.
    pub reserve: u64,
    /// Microseconds it takes to read a token.
    pub token_us: u64,
}

/// Most conversations and checkpoints. With growing memory the device has no such limit; whoever
/// gets here has lost count.
const MOST: usize = 1000;

pub struct Model {
    stage: Arc<Stage>,
    size: Size,
    toy: ToyBackend,
    convs: HashMap<u64, Conv>,
    /// Rows of the last pass: conversation, token, state after it.
    pass: Vec<(u64, u32)>,
    machine: Arc<Machine>,
    /// The conversation whose prompt is being read, chunk by chunk.
    running: Option<u64>,
    /// Tokens of the running prompt that are read.
    read: Option<usize>,
    /// The last length of it a checkpoint was handed out for.
    last: Option<usize>,
    /// Whether the reserve may be used.
    dipped: bool,
    /// Conversations that are being filled, and the tokens they will have.
    filling: HashMap<u64, usize>,
    /// Prompts read together: their conversations, and the steps left. Their pages are being
    /// written, so nobody else may touch them.
    together: (Vec<u64>, usize),
    /// Nobody asks for anything ([`Backend::rest`]).
    resting: bool,
}

impl Model {
    pub fn new(size: Size, machine: Arc<Machine>, stage: Arc<Stage>) -> Self {
        Model {
            stage,
            size,
            toy: ToyBackend::new(VOCAB, 3),
            convs: HashMap::new(),
            pass: Vec::new(),
            machine,
            running: None,
            read: None,
            last: None,
            dipped: false,
            filling: HashMap::new(),
            together: (Vec::new(), 0),
            resting: false,
        }
    }
    /// Tokens of all pages. Whole pages with the same content are there once, as on the device
    /// after a copy.
    fn used(&self) -> u64 {
        let mut whole = std::collections::HashSet::new();
        let mut rest = 0;
        for c in self.convs.values() {
            whole.extend(c.state.as_chunks::<PAGE>().0.iter().map(|p| p[PAGE - 1]));
            rest += c.state.len() % PAGE;
        }
        (whole.len() * PAGE + rest) as u64
    }
    fn reads(&self, tokens: usize) {
        let us = 1000 + self.size.token_us * tokens as u64;
        self.stage.advance(Duration::from_micros(us));
    }
    fn did(&self, what: impl FnOnce() -> Did) {
        if let Some(watch) = self.machine.watch.lock().unwrap().as_mut() {
            watch(what());
        }
    }
    /// The first token of the conversation a prompt is read into.
    fn name(&self, r: &PrefillRequest) -> u32 {
        let held = self.convs.get(&r.conversation);
        let first = held.and_then(|c| c.tokens.first());
        *first.unwrap_or(&r.tokens[0])
    }
    fn untouched(&self, c: u64) {
        assert!(
            !self.together.0.contains(&c),
            "{c} is being read with others"
        );
    }
    fn conv(&self, c: u64) -> Result<&Conv, Fault> {
        self.convs
            .get(&c)
            .ok_or(ToyError::UnknownConversation(c).into())
    }
    fn point(&self, len: usize) -> Point {
        let live = self.machine.live.fetch_add(1, Relaxed) + 1;
        assert!(live <= MOST * 4, "{live} checkpoints");
        Point(len, self.machine.live.clone())
    }
    fn insert(&mut self, c: u64, conv: Conv) {
        assert!(self.convs.insert(c, conv).is_none(), "{c} is there already");
        assert!(
            self.convs.len() <= MOST,
            "conversations: {} without tokens",
            self.convs.values().filter(|c| c.tokens.is_empty()).count()
        );
        self.machine.open.store(self.convs.len() as u64, Relaxed);
    }
}

impl Backend for Model {
    type Error = Fault;
    type Checkpoint = Point;

    fn desc(&self) -> &ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), Fault> {
        self.machine.state(&self.machine.no_state)?;
        self.insert(c, Conv::default());
        Ok(())
    }
    fn close(&mut self, c: u64) -> Result<(), Fault> {
        self.filling.remove(&c);
        self.untouched(c);
        let gone = self.convs.remove(&c);
        self.machine.open.store(self.convs.len() as u64, Relaxed);
        gone.map(|_| ())
            .ok_or(ToyError::UnknownConversation(c).into())
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.convs.get(&c).map(|v| v.tokens.len() as u64)
    }
    fn forward(&mut self, rows: &[RowRequest], _: &PassOptions) -> Result<PassOutput, Fault> {
        let mut out = PassOutput::new(self.desc().dim, VOCAB);
        let hidden = vec![0.0; self.desc().dim];
        self.pass.clear();
        // What a pass costs: something, and something for every row.
        let rows_us = 1000 * rows.len() as u64;
        self.stage.advance(Duration::from_micros(7000 + rows_us));
        // The state and the position after every row: drafts are trees.
        let mut after: Vec<(u64, u64)> = Vec::new();
        let echo = self.machine.echo.load(Relaxed) > 0;
        if rows.len() >= 32 {
            self.machine.blocks.fetch_add(1, Relaxed);
        }
        // Written rows wider than the write path and no block: no backend has a way for that. The
        // rows of a prompt ask for no logits, but the last.
        let written = rows.iter().filter(|r| r.logits).count();
        assert!(written <= 8 || written >= 32, "{written} rows");
        // The tokens of this pass up to a row.
        let mut path: Vec<Vec<u32>> = Vec::new();
        for r in rows {
            let c = r.row.conversation;
            self.untouched(c);
            assert!(!self.filling.contains_key(&c), "{c} is being filled");
            let (before, at) = match r.row.parent {
                Some(p) => {
                    assert_eq!(self.pass[p as usize].0, c, "parent of another conversation");
                    after[p as usize]
                }
                None => {
                    let conv = self.conv(c)?;
                    (conv.last(), conv.tokens.len() as u64)
                }
            };
            assert_eq!(r.row.position, at, "position of {c}");
            self.machine.within_proof(at + 1)?;
            let state = mix(before ^ 0x77, u64::from(r.token));
            after.push((state, at + 1));
            let logits = if echo {
                let mut way = r
                    .row
                    .parent
                    .map_or(Vec::new(), |p| path[p as usize].clone());
                way.push(r.token);
                let held = &self.conv(c)?.tokens;
                let back = (held.len() + way.len()).checked_sub(BACK);
                let back =
                    back.map(|i| held.get(i).copied().unwrap_or_else(|| way[i - held.len()]));
                path.push(way);
                logits_of(state, back)
            } else {
                logits(state)
            };
            out.push_row(&hidden, r.logits.then_some(&logits[..]), None);
            self.pass.push((c, r.token));
        }
        self.did(|| {
            let mut who: Vec<u32> = Vec::new();
            for (c, token) in &self.pass {
                let first = *self.convs[c].tokens.first().unwrap_or(token);
                if !who.contains(&first) {
                    who.push(first);
                }
            }
            Did::Pass(who)
        });
        Ok(out)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), Fault> {
        for &r in rows {
            let (c, token) = self.pass[r as usize];
            self.convs.get_mut(&c).unwrap().write(token);
        }
        self.pass.clear();
        Ok(())
    }
    fn checkpoint(&mut self, c: u64) -> Result<Point, Fault> {
        self.untouched(c);
        self.machine.state(&self.machine.no_point)?;
        let len = self.conv(c)?.tokens.len();
        Ok(self.point(len))
    }
    fn rollback(&mut self, c: u64, p: &Point) -> Result<(), Fault> {
        self.untouched(c);
        let conv = self.convs.get_mut(&c).unwrap();
        assert!(p.0 <= conv.tokens.len());
        conv.tokens.truncate(p.0);
        conv.state.truncate(p.0);
        if Machine::takes(&self.machine.bad_rollback) {
            conv.state.iter_mut().for_each(|s| *s ^= 1);
            return Err(ToyError::Injected.into());
        }
        Ok(())
    }
    fn export_state(&self, _: u64) -> Result<ConversationState, Fault> {
        Err(ToyError::Unsupported("state export").into())
    }
    fn import_state(&mut self, _: u64, _: ConversationState) -> Result<(), Fault> {
        Err(ToyError::Unsupported("state import").into())
    }
    fn mtp_draft(&mut self, c: u64, first: u32, steps: usize) -> Result<MtpDraft, Fault> {
        self.untouched(c);
        // Nobody would see the error of a draft.
        let end = self.conv(c)?.tokens.len() + steps;
        assert!(
            self.machine.within_proof(end as u64).is_ok(),
            "a draft of {end}"
        );
        let mut state = mix(self.conv(c)?.last() ^ 0x77, u64::from(first));
        self.stage
            .advance(Duration::from_micros(500 * steps as u64));
        let mut tokens = Vec::new();
        for _ in 0..steps {
            let mut t = best(&logits(state));
            if mix(state, 5).is_multiple_of(4) {
                t = (t + 1) % VOCAB as u32;
            }
            tokens.push(t);
            state = mix(state ^ 0x77, u64::from(t));
        }
        let hidden = vec![0.0; self.desc().dim * tokens.len()];
        Ok(MtpDraft { hidden, tokens })
    }
    fn drafts_together(&self) -> usize {
        4
    }
    fn takes_chain(&mut self, _: usize) -> Result<bool, Fault> {
        self.did(|| Did::Chain);
        Ok(true)
    }
    fn dip_into_reserve(&mut self, on: bool) -> bool {
        let changes = self.dipped != on && self.size.reserve > 0;
        self.dipped = on;
        changes
    }
    fn below_reserve(&self) -> bool {
        self.dipped && self.used() > self.size.room
    }
    fn memory_urgent(&self) -> bool {
        self.machine.short.load(Relaxed) > 1
    }
    fn memory_stuck(&self) -> bool {
        self.read.is_some() && self.machine.stuck.load(Relaxed) > 0
    }
    fn return_memory(&mut self) -> Result<(), Fault> {
        if self.read.is_none() {
            self.machine.stuck.store(0, Relaxed);
        }
        Ok(())
    }
    fn tends_memory(&self) -> bool {
        true
    }
    fn checkpoint_capacity(&self) -> Option<usize> {
        Some(MOST * 4)
    }
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask, Fault> {
        let base = self.conv(request.conversation)?.tokens.len();
        request.check(base as u64).map_err(ToyError::Rows)?;
        self.machine
            .within_proof((base + request.tokens.len()) as u64)?;
        if Machine::takes(&self.machine.no_buffers) {
            self.machine.refused.fetch_add(1, Relaxed);
            return Err(Fault::NoRoom("no buffers to read a prompt with"));
        }
        // A second prompt is read on the write path, with other bits.
        let native = base + request.tokens.len() >= MIN && self.running.is_none();
        let chunk = request.chunk;
        if native {
            self.running = Some(request.conversation);
        }
        Ok(if native {
            PrefillTask::native(request, base as u64, chunk)
        } else {
            PrefillTask::new(request, base as u64, chunk)
        })
    }
    fn prefill_step(&mut self, task: &mut PrefillTask) -> Result<PrefillStep<Point>, Fault> {
        if task.is_finished() {
            // As the device says it.
            return Err(ToyError::Unsupported("second end of a prompt").into());
        }
        if !task.is_native() {
            return moe_core::prefill::prefill_step_default(self, task);
        }
        // The state is there chunk by chunk, the prompt is committed at its end.
        let c = task.conversation();
        if self.running != Some(c) {
            return Err(ToyError::Unsupported("prompt under way").into());
        }
        if Machine::takes(&self.machine.no_step) {
            self.machine.refused.fetch_add(1, Relaxed);
            (self.running, self.read, self.last) = (None, None, None);
            return Err(Fault::NoRoom("no pages for the next part"));
        }
        let (base, chunk) = (task.base() as usize, task.chunk());
        let request = task.request().clone();
        let from = self.read.unwrap_or(0);
        let to = (from + chunk).min(request.tokens.len());
        let reach = base + from..base + to;
        self.reads(to - from);
        if from == 0 {
            self.last = None;
        }
        let checkpoints: Vec<_> = request
            .checkpoints_at
            .iter()
            .filter(|&&at| reach.contains(&(at as usize - 1)))
            .map(|&at| (at, self.point(at as usize)))
            .collect();
        if let Some((at, _)) = checkpoints.last() {
            self.last = Some(*at as usize);
        }
        let read = (base + to) as u64;
        let done = to == request.tokens.len();
        self.read = (!done).then_some(to);
        self.did(|| Did::Read(self.name(&request), done));
        if done {
            self.running = None;
            self.convs.get_mut(&c).unwrap().read(&request.tokens);
            task.set_finished();
        }
        Ok(PrefillStep {
            checkpoints,
            ..PrefillStep::empty(if done { read } else { base as u64 }, read, done)
        })
    }
    fn prefill_begin_joint(
        &mut self,
        requests: &[PrefillRequest],
    ) -> Result<Option<Vec<PrefillTask>>, Fault> {
        assert!(
            self.read.is_none() && self.together.0.is_empty(),
            "one chunk at a time"
        );
        let mut tasks = Vec::new();
        for r in requests {
            let base = self.conv(r.conversation)?.tokens.len();
            r.check(base as u64).map_err(ToyError::Rows)?;
            self.machine.within_proof((base + r.tokens.len()) as u64)?;
            if base + r.tokens.len() < MIN || r.tokens.len() > r.chunk {
                return Ok(None);
            }
            tasks.push(PrefillTask::native(r.clone(), base as u64, r.chunk));
        }
        self.together = (requests.iter().map(|r| r.conversation).collect(), 4);
        Ok(Some(tasks))
    }
    fn prefill_step_joint(
        &mut self,
        tasks: &mut [PrefillTask],
    ) -> Result<Vec<PrefillStep<Point>>, Fault> {
        let members: Vec<u64> = tasks.iter().map(PrefillTask::conversation).collect();
        assert_eq!(members, self.together.0);
        // A quarter in every step.
        let all: usize = tasks.iter().map(|t| t.request().tokens.len()).sum();
        self.reads(all / 4);
        self.together.1 -= 1;
        self.did(|| {
            let who = tasks.iter().map(|t| self.name(t.request())).collect();
            Did::Together(who, self.together.1 == 0)
        });
        if self.together.1 > 0 {
            let open = |t: &PrefillTask| PrefillStep::empty(t.base(), t.base(), false);
            return Ok(tasks.iter().map(open).collect());
        }
        self.together.0.clear();
        let mut steps = Vec::new();
        for task in tasks {
            let r = task.request().clone();
            let conv = self.convs.get_mut(&r.conversation).unwrap();
            conv.read(&r.tokens);
            let end = conv.tokens.len() as u64;
            let point = |&at: &u64| (at, self.point(at as usize));
            steps.push(PrefillStep {
                checkpoints: r.checkpoints_at.iter().map(point).collect(),
                ..PrefillStep::empty(end, end, true)
            });
            task.set_finished();
        }
        Ok(steps)
    }
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<u64, Fault> {
        if self.together.0.contains(&task.conversation()) {
            self.together.0.clear();
        }
        // What was read up to the last checkpoint stays, as on the device.
        let c = task.conversation();
        self.running.take_if(|r| *r == c);
        let running = self.read.take().is_some();
        if let Some(at) = self.last.take().filter(|_| running) {
            let read = &task.request().tokens[..at - task.base() as usize];
            self.convs.get_mut(&c).unwrap().read(read);
        }
        Ok(self.committed_len(c).unwrap_or(0))
    }
    fn fork(&mut self, from: u64, to: u64, at: Option<&Point>) -> Result<(), Fault> {
        self.untouched(from);
        self.machine.state(&self.machine.no_state)?;
        let copy = self.conv(from)?.clone();
        self.insert(to, copy);
        at.map_or(Ok(()), |p| self.rollback(to, p))
    }
    fn state_size(&self, c: u64) -> Option<moe_core::StateSize> {
        self.toy.state_size(c)
    }
    fn tokens_left(&self) -> u64 {
        let used = self.used();
        let more = if self.dipped { self.size.reserve } else { 0 };
        let taken = self.machine.taken.load(Relaxed);
        self.size
            .room
            .saturating_add(more)
            .saturating_sub(used + taken)
    }
    fn make_room(&mut self, tokens: u64) -> Result<bool, Fault> {
        let fits = self.tokens_left() >= tokens;
        if !fits {
            self.machine.full.fetch_add(1, Relaxed);
            let us = self.machine.full_us.load(Relaxed);
            self.stage.advance(Duration::from_micros(us));
        }
        Ok(fits)
    }
    fn tend_memory(&mut self, _: bool) -> Result<bool, Fault> {
        Ok(self.machine.short.load(Relaxed) > 0)
    }
    fn proven_len(&self) -> Option<u64> {
        Some(self.machine.proven.load(Relaxed)).filter(|&n| n > 0)
    }
    fn prove_longer(&mut self) -> Result<(), Fault> {
        assert!(self.read.is_none() && self.together.0.is_empty());
        if Machine::takes(&self.machine.no_proof) {
            self.machine.refused.fetch_add(1, Relaxed);
            return Err(Fault::NoRoom("no room for the proof"));
        }
        self.stage.advance(Duration::from_millis(50));
        self.did(|| Did::Proof);
        self.machine.proven.store(0, Relaxed);
        self.machine.proofs.fetch_add(1, Relaxed);
        Ok(())
    }
    fn has_spare_work(&self) -> bool {
        self.machine.spare.load(Relaxed) > 0
    }
    fn spare_step(&mut self) -> Result<(), Fault> {
        assert!(self.resting, "work for idle time beside a request");
        self.stage.advance(Duration::from_millis(8));
        Machine::takes(&self.machine.spare);
        self.machine.spared.fetch_add(1, Relaxed);
        Ok(())
    }
    fn rest(&mut self, idle: bool) -> Result<(), Fault> {
        self.resting = idle;
        Ok(())
    }
    fn page_size(&self) -> Option<usize> {
        Some(PAGE)
    }
    fn read_page(&mut self, c: u64, page: usize) -> Result<Option<Vec<u32>>, Fault> {
        assert!(!self.filling.contains_key(&c));
        let rows = &self.conv(c)?.state[page * PAGE..(page + 1) * PAGE];
        Ok(Some(
            rows.iter()
                .flat_map(|s| [*s as u32, (*s >> 32) as u32])
                .collect(),
        ))
    }
    fn read_state(&mut self, c: u64, p: &Point) -> Result<Option<Vec<u32>>, Fault> {
        let rows = &self.conv(c)?.state[p.0 / PAGE * PAGE..p.0];
        Ok(Some(
            rows.iter()
                .flat_map(|s| [*s as u32, (*s >> 32) as u32])
                .collect(),
        ))
    }
    fn fill_begin(&mut self, c: u64, tokens: &[u32]) -> Result<bool, Fault> {
        let end = tokens.len() as u64;
        assert!(
            self.machine.within_proof(end).is_ok(),
            "{end} tokens come from the disk before the proof"
        );
        // Now and then the memory is not there after all.
        if mix(c, 7).is_multiple_of(8) {
            return Ok(false);
        }
        self.insert(
            c,
            Conv {
                tokens: tokens.to_vec(),
                state: Vec::new(),
            },
        );
        self.filling.insert(c, tokens.len());
        Ok(true)
    }
    fn fill_page(&mut self, c: u64, page: usize, words: &[u32]) -> Result<(), Fault> {
        assert!(self.filling.contains_key(&c));
        let state = &mut self.convs.get_mut(&c).unwrap().state;
        assert_eq!(state.len(), page * PAGE, "in order");
        state.extend(
            words
                .chunks(2)
                .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32),
        );
        Ok(())
    }
    fn fill_end(&mut self, c: u64, words: &[u32]) -> Result<(), Fault> {
        let len = self.filling.remove(&c).unwrap();
        let state = &mut self.convs.get_mut(&c).unwrap().state;
        state.extend(
            words
                .chunks(2)
                .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32),
        );
        assert_eq!(state.len(), len, "everything came");
        Ok(())
    }
    fn save_image(
        &mut self,
        c: u64,
        points: &[&Point],
        _known: &[&StateImage],
    ) -> Result<Option<StateImage>, Fault> {
        let conv = self.conv(c)?;
        let Some(last) = points.last() else {
            return Ok(None);
        };
        self.machine.parked.fetch_add(1, Relaxed);
        Ok(Some(StateImage {
            tokens: conv.tokens[..last.0].to_vec(),
            points: points
                .iter()
                .map(|p| ImagePoint {
                    len: p.0,
                    mtp_len: 0,
                    hidden: Vec::new().into(),
                    state: conv.state[..p.0]
                        .iter()
                        .flat_map(|s| [*s as u32, (*s >> 32) as u32])
                        .collect(),
                })
                .collect(),
            blocks: Vec::new(),
        }))
    }
    fn load_image(&mut self, c: u64, image: &StateImage, at: usize) -> Result<bool, Fault> {
        self.machine.unparked.fetch_add(1, Relaxed);
        let p = &image.points[at];
        let state = p
            .state
            .chunks(2)
            .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
            .collect();
        let tokens = image.tokens[..p.len].to_vec();
        self.insert(c, Conv { tokens, state });
        Ok(true)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        self.machine.gone.store(1, Relaxed);
    }
}
