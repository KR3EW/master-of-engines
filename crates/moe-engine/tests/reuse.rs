//! Reusing prompts with the tokens of a cold read, on a backend that rounds like a device: the
//! hidden "bits" of a prompt row depend on the group of four rows it was read in, those of a
//! written row on the write path. A reuse from the wrong place changes the answer here.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use moe_core::prefill::{PrefillRequest, PrefillStep, PrefillTask};
use moe_core::{
    Backend, ConversationState, ImagePoint, ModelDesc, MtpDraft, PassOptions, PassOutput,
    RowRequest, StateImage,
};
use moe_engine::stage::{Rounds, Stage};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{
    Engine, EngineConfig, Event, ExactReuse, Finish, Generation, Policy, Priority, Request,
    SamplerParams,
};

const VOCAB: usize = 64;
/// Tokens of a page on disk.
const PAGE: usize = 256;
/// Starts a message.
const INST: u32 = 3;
/// Shortest prompt on the prompt path.
const MIN: usize = 32;
const CAPACITY: usize = 16;
/// Shares of several users: four checkpoints for each conversation.
const EACH: usize = 4;

fn mix(a: u64, b: u64) -> u64 {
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

/// A checkpoint, counted while it lives.
struct Point(usize, Arc<AtomicUsize>);

impl Drop for Point {
    fn drop(&mut self) {
        self.1.fetch_sub(1, Relaxed);
    }
}

#[derive(Default)]
struct Counters {
    /// Not 0: a chunk takes a millisecond.
    slow: AtomicU64,
    /// Not 0: other programs need memory; 2: at once.
    short: AtomicU64,
    /// How often the free memory and the size of a conversation were asked for.
    left: AtomicU64,
    sizes: AtomicU64,
    /// How long the conversation will be after each prompt that was begun, in this order. Who
    /// collects an answer first says nothing: that is up to the scheduler of the system.
    begun: std::sync::Mutex<Vec<usize>>,
    prompt_rows: AtomicU64,
    loads: AtomicU64,
    live: Arc<AtomicUsize>,
}

struct Rounding {
    toy: ToyBackend,
    convs: HashMap<u64, Conv>,
    /// Rows of the last pass: conversation, token, state after it.
    pass: Vec<(u64, u32)>,
    counters: Arc<Counters>,
    max_conversations: usize,
    capacity: usize,
    /// Tokens of the running prompt that are read.
    read: Option<usize>,
    /// The last length of it a checkpoint was handed out for.
    last: Option<usize>,
    /// Tokens all conversations have room for.
    room: u64,
    tends: bool,
    /// Conversations that are being filled, and the tokens they will have.
    filling: HashMap<u64, usize>,
    /// Prompts read together: their conversations, and the steps left. Their pages are being
    /// written, so nobody else may touch them.
    together: (Vec<u64>, usize),
}

impl Rounding {
    fn new(counters: Arc<Counters>, max_conversations: usize, capacity: usize) -> Self {
        Rounding {
            toy: ToyBackend::new(VOCAB, 0),
            convs: HashMap::new(),
            pass: Vec::new(),
            counters,
            max_conversations,
            capacity,
            read: None,
            last: None,
            room: u64::MAX,
            tends: false,
            filling: HashMap::new(),
            together: (Vec::new(), 0),
        }
    }
    fn untouched(&self, c: u64) {
        assert!(
            !self.together.0.contains(&c),
            "{c} is being read with others"
        );
    }
    fn conv(&self, c: u64) -> Result<&Conv, ToyError> {
        self.convs.get(&c).ok_or(ToyError::UnknownConversation(c))
    }
    fn point(&self, len: usize) -> Point {
        let live = self.counters.live.fetch_add(1, Relaxed) + 1;
        assert!(live <= self.capacity + 1, "{live} checkpoints");
        Point(len, self.counters.live.clone())
    }
    fn insert(&mut self, c: u64, conv: Conv) {
        assert!(self.convs.insert(c, conv).is_none());
        assert!(self.convs.len() <= self.max_conversations, "conversations");
    }
}

impl Backend for Rounding {
    type Error = ToyError;
    type Checkpoint = Point;

    fn desc(&self) -> &ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), ToyError> {
        self.insert(c, Conv::default());
        Ok(())
    }
    fn close(&mut self, c: u64) -> Result<(), ToyError> {
        self.filling.remove(&c);
        self.untouched(c);
        self.convs
            .remove(&c)
            .map(|_| ())
            .ok_or(ToyError::UnknownConversation(c))
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.convs.get(&c).map(|v| v.tokens.len() as u64)
    }
    fn forward(&mut self, rows: &[RowRequest], _: &PassOptions) -> Result<PassOutput, ToyError> {
        let mut out = PassOutput::new(self.desc().dim, VOCAB);
        let hidden = vec![0.0; self.desc().dim];
        self.pass.clear();
        let mut convs: HashMap<u64, Conv> = HashMap::new();
        for r in rows {
            let c = r.row.conversation;
            self.untouched(c);
            if let std::collections::hash_map::Entry::Vacant(e) = convs.entry(c) {
                e.insert(self.conv(c)?.clone());
            }
            let conv = convs.get_mut(&c).unwrap();
            assert_eq!(r.row.position, conv.tokens.len() as u64, "chains only");
            conv.write(r.token);
            let state = conv.last();
            let mut logits: Vec<f32> = (0..VOCAB as u64)
                .map(|t| (mix(state, t) >> 44) as f32 / 1e5)
                .collect();
            // Texts that begin with 9 repeat themselves, with a change now and then.
            if conv.tokens[0] == 9 && conv.tokens.len() > 40 && !mix(state, 99).is_multiple_of(50) {
                logits[conv.tokens[conv.tokens.len() - 13] as usize] += 14.0;
            }
            out.push_row(&hidden, r.logits.then_some(&logits[..]), None);
            self.pass.push((c, r.token));
        }
        Ok(out)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        for &r in rows {
            let (c, token) = self.pass[r as usize];
            self.convs.get_mut(&c).unwrap().write(token);
        }
        self.pass.clear();
        Ok(())
    }
    fn checkpoint(&mut self, c: u64) -> Result<Point, ToyError> {
        self.untouched(c);
        let len = self.conv(c)?.tokens.len();
        Ok(self.point(len))
    }
    fn rollback(&mut self, c: u64, p: &Point) -> Result<(), ToyError> {
        self.untouched(c);
        let conv = self.convs.get_mut(&c).unwrap();
        assert!(p.0 <= conv.tokens.len());
        conv.tokens.truncate(p.0);
        conv.state.truncate(p.0);
        Ok(())
    }
    fn export_state(&self, _: u64) -> Result<ConversationState, ToyError> {
        Err(ToyError::Unsupported("state export"))
    }
    fn import_state(&mut self, _: u64, _: ConversationState) -> Result<(), ToyError> {
        Err(ToyError::Unsupported("state import"))
    }
    fn mtp_draft(&mut self, _: u64, _: u32, _: usize) -> Result<MtpDraft, ToyError> {
        Err(ToyError::Unsupported("drafts"))
    }
    fn checkpoint_capacity(&self) -> Option<usize> {
        Some(self.capacity)
    }
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask, ToyError> {
        let base = self.conv(request.conversation)?.tokens.len();
        request.check(base as u64).map_err(ToyError::Rows)?;
        self.counters
            .begun
            .lock()
            .unwrap()
            .push(base + request.tokens.len());
        let native = base + request.tokens.len() >= MIN;
        let chunk = request.chunk;
        Ok(if native {
            PrefillTask::native(request, base as u64, chunk)
        } else {
            PrefillTask::new(request, base as u64, chunk)
        })
    }
    fn prefill_step(&mut self, task: &mut PrefillTask) -> Result<PrefillStep<Point>, ToyError> {
        if !task.is_native() {
            return moe_core::prefill::prefill_step_default(self, task);
        }
        // The state is there chunk by chunk, the prompt is committed at its end.
        let c = task.conversation();
        let (base, chunk) = (task.base() as usize, task.chunk());
        let request = task.request().clone();
        let from = self.read.unwrap_or(0);
        let to = (from + chunk).min(request.tokens.len());
        let reach = base + from..base + to;
        let slow = self.counters.slow.load(Relaxed);
        if slow > 0 {
            std::thread::sleep(std::time::Duration::from_millis(slow));
        }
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
        self.counters
            .prompt_rows
            .fetch_add((to - from) as u64, Relaxed);
        let read = (base + to) as u64;
        let done = to == request.tokens.len();
        self.read = (!done).then_some(to);
        if done {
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
    ) -> Result<Option<Vec<PrefillTask>>, ToyError> {
        assert!(
            self.read.is_none() && self.together.0.is_empty(),
            "one chunk at a time"
        );
        let mut tasks = Vec::new();
        for r in requests {
            let base = self.conv(r.conversation)?.tokens.len();
            r.check(base as u64).map_err(ToyError::Rows)?;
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
    ) -> Result<Vec<PrefillStep<Point>>, ToyError> {
        let members: Vec<u64> = tasks.iter().map(PrefillTask::conversation).collect();
        assert_eq!(members, self.together.0);
        let slow = self.counters.slow.load(Relaxed);
        if slow > 0 {
            std::thread::sleep(std::time::Duration::from_millis(slow));
        }
        self.together.1 -= 1;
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
            self.counters
                .prompt_rows
                .fetch_add(r.tokens.len() as u64, Relaxed);
            let point = |&at: &u64| (at, self.point(at as usize));
            steps.push(PrefillStep {
                checkpoints: r.checkpoints_at.iter().map(point).collect(),
                ..PrefillStep::empty(end, end, true)
            });
            task.set_finished();
        }
        Ok(steps)
    }
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<u64, ToyError> {
        if self.together.0.contains(&task.conversation()) {
            self.together.0.clear();
        }
        // What was read up to the last checkpoint stays, as on the device.
        let c = task.conversation();
        let running = self.read.take().is_some();
        if let Some(at) = self.last.take().filter(|_| running) {
            let read = &task.request().tokens[..at - task.base() as usize];
            self.convs.get_mut(&c).unwrap().read(read);
        }
        Ok(self.committed_len(c).unwrap_or(0))
    }
    fn fork(&mut self, from: u64, to: u64, at: Option<&Point>) -> Result<(), ToyError> {
        self.untouched(from);
        let copy = self.conv(from)?.clone();
        self.insert(to, copy);
        at.map_or(Ok(()), |p| self.rollback(to, p))
    }
    fn state_size(&self, c: u64) -> Option<moe_core::StateSize> {
        self.counters.sizes.fetch_add(1, Relaxed);
        self.toy.state_size(c)
    }
    fn tokens_left(&self) -> u64 {
        self.counters.left.fetch_add(1, Relaxed);
        let used: usize = self.convs.values().map(|c| c.tokens.len()).sum();
        self.room.saturating_sub(used as u64)
    }
    fn make_room(&mut self, tokens: u64) -> Result<bool, ToyError> {
        Ok(self.tokens_left() >= tokens)
    }
    fn tends_memory(&self) -> bool {
        self.tends
    }
    fn memory_urgent(&self) -> bool {
        self.counters.short.load(Relaxed) > 1
    }
    fn tend_memory(&mut self, _: bool) -> Result<bool, ToyError> {
        Ok(self.counters.short.load(Relaxed) > 0)
    }
    fn page_size(&self) -> Option<usize> {
        Some(PAGE)
    }
    fn read_page(&mut self, c: u64, page: usize) -> Result<Option<Vec<u32>>, ToyError> {
        assert!(!self.filling.contains_key(&c));
        let rows = &self.conv(c)?.state[page * PAGE..(page + 1) * PAGE];
        Ok(Some(
            rows.iter()
                .flat_map(|s| [*s as u32, (*s >> 32) as u32])
                .collect(),
        ))
    }
    fn read_state(&mut self, c: u64, p: &Point) -> Result<Option<Vec<u32>>, ToyError> {
        let rows = &self.conv(c)?.state[p.0 / PAGE * PAGE..p.0];
        Ok(Some(
            rows.iter()
                .flat_map(|s| [*s as u32, (*s >> 32) as u32])
                .collect(),
        ))
    }
    fn fill_begin(&mut self, c: u64, tokens: &[u32]) -> Result<bool, ToyError> {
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
    fn fill_page(&mut self, c: u64, page: usize, words: &[u32]) -> Result<(), ToyError> {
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
    fn fill_end(&mut self, c: u64, words: &[u32]) -> Result<(), ToyError> {
        let len = self.filling.remove(&c).unwrap();
        let state = &mut self.convs.get_mut(&c).unwrap().state;
        state.extend(
            words
                .chunks(2)
                .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32),
        );
        assert_eq!(state.len(), len, "everything came");
        self.counters.loads.fetch_add(1, Relaxed);
        Ok(())
    }
    fn save_image(
        &mut self,
        c: u64,
        points: &[&Point],
        _known: &[&StateImage],
    ) -> Result<Option<StateImage>, ToyError> {
        let conv = self.conv(c)?;
        let Some(last) = points.last() else {
            return Ok(None);
        };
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
    fn load_image(&mut self, c: u64, image: &StateImage, at: usize) -> Result<bool, ToyError> {
        let p = &image.points[at];
        let state = p
            .state
            .chunks(2)
            .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
            .collect();
        let tokens = image.tokens[..p.len].to_vec();
        self.insert(c, Conv { tokens, state });
        self.counters.loads.fetch_add(1, Relaxed);
        Ok(true)
    }
}

fn exact() -> ExactReuse {
    ExactReuse {
        step: 4,
        min: MIN,
        native: true,
        parts: vec![INST],
        grid: 4096,
        slack: 0,
    }
}

struct Setup {
    engine: Engine,
    counters: Arc<Counters>,
}

fn setup(held: usize, exact_reuse: Option<ExactReuse>, max_parked_bytes: u64) -> Setup {
    setup_for(1, held, exact_reuse, max_parked_bytes, 10_240)
}

fn setup_for(
    users: usize,
    held: usize,
    exact_reuse: Option<ExactReuse>,
    max_parked_bytes: u64,
    prefill_chunk: usize,
) -> Setup {
    setup_quiet(
        users,
        held,
        exact_reuse,
        max_parked_bytes,
        prefill_chunk,
        std::time::Duration::ZERO,
    )
}

fn setup_quiet(
    users: usize,
    held: usize,
    exact_reuse: Option<ExactReuse>,
    max_parked_bytes: u64,
    prefill_chunk: usize,
    settle_after: std::time::Duration,
) -> Setup {
    let counters = Arc::new(Counters::default());
    let conversations = (held + users).max(3);
    let capacity = if users > 1 {
        EACH * (held + users)
    } else {
        CAPACITY
    };
    let engine = Engine::start(
        Rounding::new(counters.clone(), conversations, capacity),
        EngineConfig {
            draft: Policy::Off,
            prefill_chunk,
            context_length: 49_152,
            max_active: users,
            max_held: held,
            max_rows_per_pass: 8,
            // As `moe serve --users` sets it.
            serial_prompts: true,
            conversations_per_pass: 4,
            read_pause: std::time::Duration::from_micros(300),
            read_pause_long: std::time::Duration::from_micros(150),
            exact_reuse,
            max_parked_bytes,
            settle_after,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    Setup { engine, counters }
}

/// One user, reading in small chunks, and requests in the background that give way.
fn setup_background(held: usize, chunk: usize) -> Setup {
    let counters = Arc::new(Counters::default());
    counters.slow.store(1, Relaxed);
    let engine = Engine::start(
        Rounding::new(counters.clone(), (held + 1).max(3), CAPACITY),
        EngineConfig {
            draft: Policy::Off,
            prefill_chunk: chunk,
            context_length: 49_152,
            max_active: 1,
            max_held: held,
            exact_reuse: Some(exact()),
            background: true,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    Setup { engine, counters }
}

impl Setup {
    /// In which order the engine began to read these prompts, which have different lengths. The
    /// last token of a prompt is the input of the first written one.
    fn order_of(&self, prompts: &[&[u32]]) -> Vec<usize> {
        let mut order = Vec::new();
        for end in self.counters.begun.lock().unwrap().iter() {
            if let Some(i) = prompts.iter().position(|p| p.len() - 1 == *end)
                && !order.contains(&i)
            {
                order.push(i);
            }
        }
        order
    }

    /// The answer, the reused and the computed prompt tokens.
    fn ask(&self, prompt: &[u32]) -> (Vec<u32>, usize, u64) {
        self.ask_for(prompt, 24)
    }

    fn ask_for(&self, prompt: &[u32], max_tokens: u32) -> (Vec<u32>, usize, u64) {
        let before = self.counters.prompt_rows.load(Relaxed);
        let (tokens, summary) = self
            .engine
            .generate(Request {
                seed: Some(5),
                sampler: SamplerParams::greedy(),
                ..Request::new(prompt.to_vec(), max_tokens)
            })
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(summary.finish, Finish::Length);
        let rows = self.counters.prompt_rows.load(Relaxed) - before;
        (tokens, summary.cached_tokens as usize, rows)
    }

    /// Goes away after `tokens` tokens of the answer, as a client that stops it.
    fn stop_after(&self, prompt: &[u32], tokens: usize) {
        let answer = self
            .engine
            .generate(Request {
                seed: Some(5),
                sampler: SamplerParams::greedy(),
                ..Request::new(prompt.to_vec(), 30_000)
            })
            .unwrap();
        let mut seen = 0;
        while seen < tokens {
            match answer.recv() {
                Some(Event::Token { .. }) => seen += 1,
                Some(Event::End(e)) => panic!("ended by itself: {:?}", e.finish),
                Some(_) => {}
                None => panic!("the worker is gone"),
            }
        }
        drop(answer);
        let start = std::time::Instant::now();
        while self.engine.stats().active > 0 {
            assert!(start.elapsed().as_secs() < 20, "the answer went on");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

fn text(seed: u64, n: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|i| 4 + (mix(seed, i) % (VOCAB as u64 - 4)) as u32)
        .collect()
}

fn cold(prompt: &[u32]) -> Vec<u32> {
    let (tokens, cached, _) = setup(0, Some(exact()), 0).ask(prompt);
    assert_eq!(cached, 0);
    tokens
}

/// A system text and a first message.
fn chat(system: &[u32], message: u64, n: usize) -> Vec<u32> {
    let mut p = system.to_vec();
    p.push(INST);
    p.extend(text(message, n));
    p
}

fn turn(prompt: &[u32], answer: &[u32], message: u64, n: usize) -> Vec<u32> {
    let mut p = prompt.to_vec();
    p.extend_from_slice(answer);
    p.push(INST);
    p.extend(text(message, n));
    p
}

/// The prompts of the five cases, in the order they are sent.
fn cases() -> Vec<(&'static str, Vec<u32>)> {
    let system = text(1, 6001);
    let a1 = chat(&system, 10, 2002);
    let b1 = chat(&system, 11, 1503);
    let c1 = chat(&system, 12, 903);
    let a2 = turn(&a1, &cold(&a1), 13, 301);
    let b2 = turn(&b1, &cold(&b1), 14, 202);
    let a3 = turn(&a2, &cold(&a2), 15, 103);
    let b3 = turn(&b2, &cold(&b2), 16, 57);
    let mut edited = a3.clone();
    edited[7000] = if edited[7000] == 9 { 10 } else { 9 };
    vec![
        ("a, cold", a1),
        ("b, same system text", b1),
        ("c, same system text", c1),
        ("a, next turn", a2),
        ("b, next turn", b2),
        ("a, alternating", a3),
        ("b, alternating", b3),
        ("a, edited in the middle", edited),
    ]
}

#[test]
fn every_kind_of_reuse_gives_the_tokens_of_a_cold_read() {
    let cases = cases();
    for (held, parked) in [
        (1, 0),
        (2, 0),
        (3, 0),
        (1, 1 << 30),
        (2, 1 << 30),
        (2, 900_000),
    ] {
        let s = setup(held, Some(exact()), parked);
        for (name, prompt) in &cases {
            let (tokens, cached, rows) = s.ask(prompt);
            println!(
                "hold {held} parked {parked:>10} {name:<26} {:>6} tokens, reused {cached:>6}, computed {rows:>6}",
                prompt.len()
            );
            assert_eq!(tokens, cold(prompt), "{name}, {held} held, {parked} bytes");
            assert_eq!(cached % 4, 0);
            assert_eq!(cached as u64 + rows, prompt.len() as u64 - 1);
            if parked > 1 << 20 || held == 3 {
                // Everything but the odd rows of a group, the new text and the old answer.
                let new = match *name {
                    "a, cold" => prompt.len(),
                    "b, same system text" => 1503 + 4,
                    "c, same system text" => 903 + 4,
                    "a, edited in the middle" => prompt.len() - 6000,
                    _ => 24 + 302 + 4,
                };
                assert!(rows as usize <= new, "{name}: {rows} rows for {new}");
            }
        }
        let stats = s.engine.stats();
        assert!(stats.parked_bytes <= parked);
        assert_eq!(stats.loads, s.counters.loads.load(Relaxed));
        if parked > 1 << 20 {
            assert!(stats.loads > 0 && stats.parks > 0);
        }
        assert_eq!(stats.fork_errors, 0);
    }
}

/// The same prompts as today: some answers differ from a cold read. Prints what is reused.
#[test]
fn reuse_wherever_tokens_agree_does_not_keep_the_tokens() {
    let s = setup(1, None, 0);
    let mut differ = 0;
    for (name, prompt) in &cases() {
        let (tokens, cached, rows) = s.ask(prompt);
        let same = tokens == cold(prompt);
        differ += usize::from(!same);
        println!(
            "today {name:<26} {:>6} tokens, reused {cached:>6}, computed {rows:>6}, same {same}",
            prompt.len()
        );
    }
    assert!(differ > 0);
}

#[test]
fn rests_of_every_length_and_short_prompts_stay_exact() {
    let s = setup(2, Some(exact()), 1 << 30);
    let long = text(40, 700);
    for n in (20..60).chain(396..410).chain([699, 700]) {
        let (tokens, cached, _) = s.ask(&long[..n]);
        assert_eq!(tokens, cold(&long[..n]), "{n} tokens, {cached} reused");
    }
    // The same prompt again reads at most the odd rows of the last group.
    let (_, cached, rows) = s.ask(&long);
    assert_eq!((cached, rows), (696, 3));
}

#[test]
fn many_chats_stay_within_the_checkpoints_and_the_host_bytes() {
    let s = setup(2, Some(exact()), 400_000);
    let system = text(50, 20_001);
    let mut chats: Vec<Vec<u32>> = (0..6).map(|i| chat(&system, 60 + i, 100)).collect();
    for round in 0..3 {
        for (i, prompt) in chats.iter_mut().enumerate() {
            let (tokens, _, _) = s.ask(prompt);
            assert_eq!(tokens, cold(prompt), "round {round}, chat {i}");
            *prompt = turn(prompt, &tokens, round * 10 + i as u64, 30);
        }
    }
    assert!(s.engine.stats().parked_bytes <= 400_000);
}

/// Waits until the engine has read `tokens` written ones again.
fn settled(s: &Setup, tokens: u64) {
    let start = std::time::Instant::now();
    while s.engine.stats().settled_tokens < tokens {
        assert!(start.elapsed().as_secs() < 20, "the answer was not read");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Three chats on one system text of 18,000 tokens: from the second on only the question is
/// read, also when the texts part inside a message and nothing marks the place beforehand.
#[test]
fn chats_on_a_long_system_text_read_only_their_question() {
    let system = text(70, 18_003);
    for marked in [true, false] {
        let s = setup(1, Some(exact()), 0);
        for i in 0..4u32 {
            let mut prompt = system.clone();
            prompt.push(if marked { INST } else { 5 });
            prompt.push(10 + i);
            prompt.extend(text(80 + u64::from(i), 50));
            let (tokens, cached, rows) = s.ask(&prompt);
            println!("18k, marked {marked}, chat {i}: reused {cached}, computed {rows}");
            assert_eq!(tokens, cold(&prompt));
            if i >= if marked { 1 } else { 2 } {
                assert_eq!(cached, 18_004);
                assert_eq!(rows as usize, prompt.len() - 1 - 18_004);
            }
        }
    }
}

/// 35,000 prompt tokens, 1,000 written ones, 20 new ones: the next turn reads the new ones.
#[test]
fn the_next_turn_starts_behind_the_answer() {
    let prompt = text(90, 35_000);
    let s = setup(1, Some(exact()), 0);
    let (answer, _, _) = s.ask_for(&prompt, 1000);
    settled(&s, 900);
    let mut next = [&prompt[..], &answer].concat();
    next.extend(text(91, 20));
    let (tokens, cached, rows) = s.ask(&next);
    println!("35k + 1k + 20: reused {cached}, computed {rows}");
    assert_eq!(tokens, cold(&next));
    assert_eq!((cached, rows), (35_996, 23));
    // The answer changed on its way back: the turn starts behind the prompt.
    next[35_500] ^= 1;
    let (tokens, cached, _) = s.ask(&next);
    assert_eq!((tokens, cached), (cold(&next), 35_000 - 4));
}

/// A request right after an answer, whether it goes on with it or not, finds a good state.
#[test]
fn a_request_may_come_while_an_answer_is_read() {
    let s = setup(2, Some(exact()), 1 << 30);
    let mut chats = [chat(&text(95, 600), 96, 90), chat(&text(97, 700), 98, 80)];
    for round in 0..12u64 {
        for (i, prompt) in chats.iter_mut().enumerate() {
            let (tokens, _, _) = s.ask_for(prompt, 90);
            assert_eq!(tokens[..24], cold(prompt), "round {round}, chat {i}");
            // Often at once, sometimes in the middle.
            std::thread::sleep(std::time::Duration::from_micros(round * 40));
            *prompt = turn(prompt, &tokens, 200 + round, 9);
        }
    }
    assert_eq!(s.engine.stats().failed, 0);
}

/// The next turn finds the end of its last prompt wherever that lies in a group of rows, with
/// a short answer, one that is just worth reading again, and a long one; when the answer comes
/// back it finds its end.
#[test]
fn the_next_turn_finds_the_end_of_the_last_one() {
    for (held, parked) in [(2, 0u64), (1, 1 << 30), (2, 1 << 30)] {
        for n in 8997..9005 {
            for answer in [2u32, 63, 64, 65, 66, 200] {
                for with_answer in [false, true] {
                    let s = setup(held, Some(exact()), parked);
                    let prompt = text(300, n);
                    let (tokens, _, _) = s.ask_for(&prompt, answer);
                    // More than one place: the first one leaves the backend if it holds one.
                    s.ask(&text(301, 9100));
                    let mut next = prompt.clone();
                    if with_answer {
                        next.extend(tokens);
                    }
                    next.extend([1, 2, 1, 2, 1]);
                    let (tokens, cached, _) = s.ask(&next);
                    assert_eq!(tokens, cold(&next));
                    assert!(
                        cached >= (n - 1) / 4 * 4,
                        "hold {held}, {parked} bytes, {n} tokens, answer {answer} {with_answer}: {cached}"
                    );
                }
            }
        }
    }
}

/// Checkpoints on both sides of a chunk end, on it, and at message starts right there, for the
/// chunk sizes of the device profile; also a prompt that ends exactly with its chunk.
#[test]
fn points_around_chunk_ends_stay_exact() {
    for chunk in [4096, 8192, 10_240, 12_288] {
        for at in [chunk - 5, chunk - 4, chunk - 1, chunk, chunk + 1, chunk + 4] {
            let s = setup_for(1, 2, Some(exact()), 1 << 30, chunk);
            let system = text(400, at - 1);
            for i in 0..3 {
                let prompt = chat(&system, 410 + i, 30 + chunk * (i as usize % 2));
                let (tokens, cached, _) = s.ask(&prompt);
                assert_eq!(
                    tokens,
                    cold(&prompt),
                    "chunk {chunk}, message at {at}, chat {i}"
                );
                assert!(
                    i == 0 || cached == at / 4 * 4,
                    "chunk {chunk}, {at}: {cached}"
                );
            }
            let whole = text(420, chunk + 1);
            s.ask(&whole);
            let next = [&whole[..], &text(421, 9)].concat();
            let (tokens, cached, _) = s.ask(&next);
            assert_eq!((tokens, cached), (cold(&next), chunk));
        }
    }
}

/// Several users at once, each with chats of its own on one system text: every answer is that
/// of a cold read, one prompt is read at a time, and only the first user reads the text.
#[test]
fn users_at_the_same_time_share_what_was_read() {
    let system = text(500, 6000);
    for users in [2usize, 4, 8] {
        for (held, parked) in [(1, 0u64), (2, 1 << 30)] {
            let s = setup_for(users, held, Some(exact()), parked, 10_240);
            let begin = std::sync::Barrier::new(users);
            let first: Vec<usize> = std::thread::scope(|scope| {
                let threads: Vec<_> = (0..users as u64)
                    .map(|u| {
                        let (s, begin, system) = (&s, &begin, &system);
                        scope.spawn(move || {
                            begin.wait();
                            let mut prompt = chat(system, 510 + u, 200 + 10 * u as usize);
                            let mut first = 0;
                            for turn_no in 0..4u64 {
                                let (tokens, cached, _) = s.ask_for(&prompt, 90);
                                assert_eq!(tokens[..24], cold(&prompt), "user {u}, turn {turn_no}");
                                assert!(turn_no == 0 || cached >= 6000, "user {u}: {cached}");
                                if turn_no == 0 {
                                    first = cached;
                                }
                                prompt = turn(&prompt, &tokens, 520 + 10 * u + turn_no, 40);
                            }
                            first
                        })
                    })
                    .collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            println!("{users} users, hold {held}, {parked} bytes: first prompts reused {first:?}");
            assert_eq!(first.iter().filter(|&&c| c == 0).count(), 1);
            assert!(first.iter().all(|&c| c == 0 || c == 6000));
            let stats = s.engine.stats();
            assert_eq!((stats.fork_errors, stats.failed), (0, 0));
        }
    }
}

/// The same with requests that are given up, long prompts and texts that differ.
#[test]
fn users_that_come_and_go_stay_exact() {
    for users in [2usize, 4, 8] {
        let s = setup_for(users, 2, Some(exact()), 3_000_000, 10_240);
        std::thread::scope(|scope| {
            for u in 0..users as u64 {
                let s = &s;
                scope.spawn(move || {
                    let mut prompt = chat(&text(600 + u % 3, 3001), 610 + u, 50);
                    for k in 0..12u64 {
                        let h = mix(u, k);
                        if h.is_multiple_of(4) {
                            let given_up = Request::new(prompt.clone(), 40);
                            drop(s.engine.generate(given_up).unwrap());
                        }
                        if h.is_multiple_of(5) {
                            prompt.extend(text(h, 11_000));
                        }
                        if prompt.len() > 30_000 {
                            prompt.truncate(2000 + h as usize % 900);
                        }
                        let (tokens, _, _) = s.ask(&prompt);
                        assert_eq!(tokens, cold(&prompt), "user {u}, request {k}");
                        prompt = turn(&prompt, &tokens, h, 1 + h as usize % 70);
                    }
                });
            }
        });
        let stats = s.engine.stats();
        assert_eq!((stats.fork_errors, stats.failed), (0, 0));
        assert!(stats.parked_bytes <= 3_000_000);
    }
}

/// A turn that follows at once reads the answer and what is new in one piece; the answer is
/// read by itself only when nobody asks for a while.
#[test]
fn a_turn_that_follows_at_once_finds_nothing_begun() {
    let quiet = |ms| {
        let after = std::time::Duration::from_millis(ms);
        setup_quiet(1, 1, Some(exact()), 0, 10_240, after)
    };
    let prompt = text(400, 9_001);
    let next = |s: &Setup| {
        let (answer, _, _) = s.ask_for(&prompt, 200);
        [&prompt[..], &answer, &text(401, 21)].concat()
    };
    let s = quiet(60_000);
    let turn = next(&s);
    let (tokens, cached, rows) = s.ask(&turn);
    assert_eq!(tokens, cold(&turn));
    assert_eq!((cached, rows), (9_000, 221));
    assert_eq!(s.engine.stats().settled_tokens, 0);
    let s = quiet(20);
    let turn = next(&s);
    settled(&s, 100);
    let (tokens, cached, _) = s.ask(&turn);
    assert_eq!((tokens, cached), (cold(&turn), 9_200));
}

/// A client stops the answer, or takes all of it, and sends the next turn without what the
/// model thought: only what is new is read, for one user and for four at the same time.
#[test]
fn a_stopped_answer_leaves_its_prompt() {
    for (users, held) in [(1, 1), (4, 4)] {
        for n in [3_001usize, 15_003] {
            for after_ms in [0, 60_000] {
                let after = std::time::Duration::from_millis(after_ms);
                let s = setup_quiet(users, held, Some(exact()), 0, 10_240, after);
                let prompts: Vec<_> = (0..users).map(|u| text(500 + u as u64, n)).collect();
                std::thread::scope(|scope| {
                    for (u, prompt) in prompts.iter().enumerate() {
                        let s = &s;
                        scope.spawn(move || {
                            if u % 4 == 2 {
                                s.ask_for(prompt, 90);
                            } else {
                                s.stop_after(prompt, 5 + 30 * u);
                            }
                        });
                    }
                });
                for (u, prompt) in prompts.iter().enumerate() {
                    let next = [&prompt[..], &text(600 + u as u64, 30)].concat();
                    let (tokens, cached, _) = s.ask(&next);
                    assert_eq!(tokens, cold(&next), "{users} users, {n} tokens");
                    assert_eq!(cached, (n - 1) / 4 * 4, "{users} users, user {u}");
                }
            }
        }
    }
}

/// The four next turns come at the same time, after longer chats of others: every one goes on
/// from the end of its own prompt.
#[test]
fn next_turns_at_the_same_time_all_find_their_prompt() {
    let after = std::time::Duration::from_secs(60);
    for (n, others) in [(2_950usize, 6_000), (14_500, 6_000), (14_500, 500)] {
        for order in 0..3u64 {
            let s = setup_quiet(8, 4, Some(exact()), 0, 10_240, after);
            let together = |prompts: &[Vec<u32>], stop: bool| -> Vec<(Vec<u32>, usize)> {
                std::thread::scope(|scope| {
                    let run = |(u, p): (usize, &Vec<u32>)| {
                        let (s, p) = (&s, p.clone());
                        scope.spawn(move || {
                            if stop && u != 2 {
                                s.stop_after(&p, 20 + u);
                                return (Vec::new(), 0);
                            }
                            let (tokens, cached, _) = s.ask_for(&p, 24);
                            (tokens, cached)
                        })
                    };
                    let all: Vec<_> = prompts.iter().enumerate().map(run).collect();
                    all.into_iter().map(|t| t.join().unwrap()).collect()
                })
            };
            let many = |seed: u64, n: usize| -> Vec<Vec<u32>> {
                (0..4)
                    .map(|u| text(seed + 10 * order + u, n + 37 * u as usize))
                    .collect()
            };
            together(&many(700, others), false);
            let first = many(800, n);
            together(&first, true);
            let next: Vec<_> = (0u64..)
                .zip(&first)
                .map(|(u, p)| [&p[..], &text(900 + u, 20 + 7 * u as usize)].concat())
                .collect();
            for (u, (tokens, cached)) in together(&next, false).into_iter().enumerate() {
                assert_eq!(tokens, cold(&next[u]));
                assert_eq!(
                    cached,
                    (first[u].len() - 1) / 4 * 4,
                    "{n} tokens after {others}, chat {u}: {:?}",
                    s.engine.stats().checkpoints_dropped
                );
            }
        }
    }
}

/// A stopped answer comes back empty, so the next message is joined to the last one and the
/// tokens at its end change: the turn goes on from just before them, wherever the end lies in
/// a group of rows. Short chats that are fresh stay although longer ones are held.
#[test]
fn a_changed_end_costs_a_few_rows() {
    let reuse = ExactReuse {
        slack: 8,
        ..exact()
    };
    let after = std::time::Duration::from_secs(60);
    for n in 3_000..3_008usize {
        let s = setup_quiet(4, 4, Some(reuse.clone()), 0, 10_240, after);
        for u in 0..4 {
            s.ask(&text(1000 + u, 7_000));
        }
        let prompts: Vec<_> = (0..4).map(|u| text(1010 + u, n)).collect();
        for prompt in &prompts {
            s.stop_after(prompt, 9);
        }
        for (u, prompt) in (0u64..).zip(&prompts) {
            let next = [&prompt[..n - 2], &text(1020 + u, 25)].concat();
            let (tokens, cached, _) = s.ask(&next);
            assert_eq!(tokens, cold(&next));
            assert_eq!(cached, (n - 1 - 8) / 4 * 4, "{n} tokens, chat {u}");
        }
    }
}

/// Conversations stay until their place is needed: every one of as many chats as there are
/// places goes on from its last prompt, whatever its age, and one more takes the place of the
/// one used longest ago only.
#[test]
fn chats_stay_until_their_place_is_needed() {
    let places = 14usize;
    // Two users: four checkpoints for every conversation.
    let s = setup_for(2, places, Some(exact()), 0, 10_240);
    let mut chats: Vec<_> = (0..places)
        .map(|i| text(1100 + i as u64, if i == 0 { 9_000 } else { 300 + 50 * i }))
        .collect();
    let next = |chats: &mut Vec<Vec<u32>>, i: usize, round: u64| {
        let read = chats[i].len();
        chats[i].extend(text(1200 + 100 * round + i as u64, 12));
        let (tokens, cached, _) = s.ask(&chats[i]);
        assert_eq!(tokens, cold(&chats[i]), "chat {i}");
        (cached, read)
    };
    for chat in &chats {
        s.ask(chat);
    }
    for round in 0..3 {
        for i in 0..places {
            let (cached, read) = next(&mut chats, i, round);
            assert_eq!(cached, (read - 1) / 4 * 4, "round {round}, chat {i}");
        }
    }
    s.ask(&text(1199, 400));
    assert_eq!(next(&mut chats, 0, 3).0, 0, "the oldest one went");
    // Its return took the place of the next oldest; all others are still there.
    for i in 2..places {
        let (cached, read) = next(&mut chats, i, 3);
        assert_eq!(cached, (read - 1) / 4 * 4, "chat {i}");
    }
}

#[test]
fn a_prompt_that_was_broken_off_goes_on_where_it_was() {
    let prompt = chat(&text(300, 9_000), 301, 6_000);
    let want = cold(&prompt);
    for cut in [1usize, 5, 12, 23, 28] {
        for parked in [0, 1 << 30] {
            let s = setup_for(1, 2, Some(exact()), parked, 512);
            s.counters.slow.store(1, Relaxed);
            let run = s.engine.generate(Request::new(prompt.clone(), 24)).unwrap();
            let mut seen = 0;
            while seen < cut * 512 {
                match run.recv() {
                    Some(moe_engine::Event::Prompt { processed, .. }) => seen = processed as usize,
                    other => panic!("{other:?}"),
                }
            }
            drop(run);
            // Another request does not wait for the rest of it.
            let short = chat(&text(310, 40), 311, 5);
            assert_eq!(s.ask(&short).0, cold(&short));
            let (tokens, cached, rows) = s.ask(&prompt);
            println!("cut after {seen}: {cached} used again, {rows} read");
            assert_eq!(s.engine.stats().prefill_aborts, 1);
            assert!(cached >= seen, "{cached} of {seen}");
            assert_eq!(tokens, want, "cut after {seen}");
            // The next turn is as good as after an unbroken read.
            let next = turn(&prompt, &tokens, 302, 30);
            let (tokens, cached, _) = s.ask(&next);
            assert!(cached + 64 > prompt.len(), "{cached}");
            assert_eq!(tokens, cold(&next));
        }
    }
}

/// Eight users under the audit, as `moe serve` runs them: one system text for most, answers that
/// repeat themselves (copied chains) at several temperatures, requests given up while they are
/// read and while they write, and clients that stop reading. Every answer is that of a cold read
/// alone, nobody waits for a client that does not read, and at the end nothing is left over.
#[test]
fn busy_users_stay_exact() {
    moe_engine::enable_audit();
    let runs = std::env::var("RUNS").map_or(3, |v| v.parse().unwrap());
    let mut copied = 0;
    let mut together = 0;
    for run in 0..runs {
        let users = [8usize, 3, 4, 2, 5][run as usize % 5];
        let held = 1 + run as usize % 3;
        let counters = Arc::new(Counters::default());
        let chunk = [10_240, 512][run as usize % 2];
        let engine = Engine::start(
            Rounding::new(
                counters.clone(),
                (held + users).max(3),
                EACH * (held + users),
            ),
            EngineConfig {
                draft: Policy::FixedDepth(1),
                mtp: false,
                prefill_chunk: chunk,
                context_length: 49_152,
                max_active: users,
                max_held: held,
                max_rows_per_pass: 8,
                max_draft_rows: Some([4, 8][run as usize % 2]),
                serial_prompts: true,
                join_prompts: [8, 1, 8, 3][run as usize % 4],
                join_wait: std::time::Duration::from_micros(500),
                conversations_per_pass: [4, 8][run as usize / 2 % 2],
                draft_conversations: 4,
                pass_rule: [
                    moe_engine::PassRule::Count,
                    moe_engine::PassRule::Limits,
                    moe_engine::PassRule::Cost,
                ][run as usize % 3],
                copy: moe_engine::CopyConfig::rows([4, 8, 6][run as usize % 3]),
                read_pause: std::time::Duration::from_micros(300),
                read_pause_long: std::time::Duration::from_micros(150),
                exact_reuse: Some(exact()),
                max_parked_bytes: [0, 3_000_000][run as usize % 2],
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let alone = |r: &Request| {
            let s = setup(0, Some(exact()), 0);
            let r = Request {
                draft: None,
                ..r.clone()
            };
            s.engine.generate(r).unwrap().collect().unwrap().0
        };
        let mut system = text(700 + run, 3001);
        system[0] = 9;
        std::thread::scope(|scope| {
            for u in 0..users as u64 {
                let (engine, system, alone) = (&engine, &system, &alone);
                scope.spawn(move || {
                    let mut unread = Vec::new();
                    let mut prompt = chat(system, 710 + u, 50);
                    for k in 0..14u64 {
                        let h = mix(mix(run, u), k);
                        let request = Request {
                            seed: Some(h),
                            sampler: SamplerParams {
                                temperature: [0.0, 0.3, 1.0, 1.5][h as usize % 4],
                                top_p: [1.0, 0.9][h as usize / 4 % 2],
                                ..SamplerParams::greedy()
                            },
                            draft: [None, None, None, Some(false), Some(true)][h as usize / 8 % 5],
                            cache_key: [None, Some(1), Some(u)][h as usize / 64 % 3],
                            ..Request::new(prompt.clone(), 20 + (h / 128 % 100) as u32)
                        };
                        match h / 1024 % 8 {
                            0 => drop(engine.generate(request.clone()).unwrap()),
                            1 | 2 => {
                                // Given up while it writes; the chat goes on behind what was said.
                                let long = Request {
                                    max_tokens: 3000,
                                    ..request.clone()
                                };
                                let running = engine.generate(long).unwrap();
                                let mut said = Vec::new();
                                while said.len() < (h / 9000 % 30) as usize {
                                    match running.recv() {
                                        Some(moe_engine::Event::Token { id, .. }) => said.push(id),
                                        Some(moe_engine::Event::End(e)) => panic!("{:?}", e.finish),
                                        Some(_) => {}
                                        None => panic!("no end"),
                                    }
                                }
                                drop(running);
                                prompt = turn(&prompt, &said, h ^ 5, 3);
                                continue;
                            }
                            3 if unread.is_empty() => {
                                unread.push(engine.generate(request.clone()).unwrap())
                            }
                            _ => {}
                        }
                        let (tokens, _) =
                            engine.generate(request.clone()).unwrap().collect().unwrap();
                        assert_eq!(tokens, alone(&request), "run {run}, user {u}, request {k}");
                        prompt = turn(&prompt, &tokens, h, 1 + h as usize % 70);
                        if h.is_multiple_of(11) {
                            prompt.extend(text(h, 11_000));
                        }
                        if prompt.len() > 30_000 {
                            prompt.truncate(2000 + h as usize % 900);
                        }
                    }
                });
            }
        });
        let stats = engine.stats();
        assert_eq!((stats.fork_errors, stats.failed), (0, 0));
        copied += stats.copied.accepted;
        together += stats.joint_prompts;
        drop(engine);
        assert_eq!(counters.live.load(Relaxed), 0, "checkpoints left over");
    }
    assert!(copied > 100, "{copied} copied rows");
    assert!(together > 20, "{together} prompts read together");
}

/// The request [`cold`] answers.
fn plain(prompt: &[u32]) -> Request {
    Request {
        seed: Some(5),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt.to_vec(), 24)
    }
}

fn joining(users: usize, counters: &Arc<Counters>) -> Engine {
    Engine::start(
        Rounding::new(counters.clone(), 2 * users, EACH * 2 * users),
        EngineConfig {
            draft: Policy::FixedDepth(1),
            mtp: false,
            prefill_chunk: 10_240,
            context_length: 49_152,
            max_active: users,
            max_held: users,
            serial_prompts: true,
            join_prompts: 8,
            // Ends as soon as everybody is there.
            join_wait: std::time::Duration::from_secs(2),
            exact_reuse: Some(exact()),
            ..EngineConfig::default()
        },
    )
    .unwrap()
}

/// Prompts that wait at the same time are read in one go, each with the tokens it gets alone.
/// A long one does not join, and a long common beginning is read once, by the first.
#[test]
fn short_prompts_are_read_together() {
    let counters = Arc::new(Counters::default());
    let engine = joining(8, &counters);
    let ask = |prompts: &[Vec<u32>]| {
        let running: Vec<_> = prompts
            .iter()
            .map(|p| engine.generate(plain(p)).unwrap())
            .collect();
        for (p, r) in prompts.iter().zip(running) {
            assert_eq!(r.collect().unwrap().0, cold(p), "{} tokens", p.len());
        }
        let s = engine.stats();
        (
            s.joint_reads,
            s.joint_prompts,
            counters.prompt_rows.load(Relaxed),
        )
    };
    let short: Vec<_> = (0..8)
        .map(|u| text(900 + u, 200 + 37 * u as usize))
        .collect();
    let rows: usize = short.iter().map(|p| p.len() - 1).sum();
    assert_eq!(ask(&short), (1, 8, rows as u64));
    // The second waits for the first, and the others follow together.
    let system = text(920, 3000);
    let chats: Vec<_> = (0..8).map(|u| chat(&system, 930 + u, 60)).collect();
    let (reads, prompts, after) = ask(&chats);
    assert_eq!((reads, prompts), (2, 15));
    assert!(after - (rows as u64) < 3000 + 8 * 80, "{after} rows");
    // Too long to join: read alone, one after the other.
    let long: Vec<_> = (0..3).map(|u| text(940 + u, 1500)).collect();
    assert_eq!(ask(&long).0, 2);
}

/// Who gives up while the prompts are read together leaves when they are read; the others get
/// their answers, and an engine that stops in between leaves nothing behind.
#[test]
fn a_prompt_read_with_others_can_be_given_up() {
    let counters = Arc::new(Counters::default());
    counters.slow.store(1, Relaxed);
    for leaving in 0..4 {
        let engine = joining(4, &counters);
        let prompts: Vec<_> = (0..4).map(|u| text(960 + u, 300)).collect();
        let mut running: Vec<_> = prompts
            .iter()
            .map(|p| Some(engine.generate(plain(p)).unwrap()))
            .collect();
        while engine.stats().joint_reads == 0 {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        running[leaving] = None;
        if leaving == 3 {
            drop(engine);
            continue;
        }
        for (p, r) in prompts.iter().zip(running) {
            if let Some(r) = r {
                assert_eq!(r.collect().unwrap().0, cold(p));
            }
        }
        // The one that left can ask again.
        let again = engine.generate(plain(&prompts[leaving])).unwrap();
        assert_eq!(again.collect().unwrap().0, cold(&prompts[leaving]));
    }
    assert_eq!(counters.live.load(Relaxed), 0, "checkpoints left over");
}

/// The everyday stop: an answer is stopped while the model thinks, and the client sends the chat
/// on without the thoughts. The next prompt parts right behind the last one; what was read of
/// that is not read again, with and without exact reuse, for short and long prompts.
#[test]
fn a_stop_in_the_thoughts_keeps_the_prompt() {
    let mut lost = Vec::new();
    for (name, reuse) in [("plain", None), ("hold", Some(exact()))] {
        for n in [90usize, 700, 3271, 12_000] {
            for (users, said) in [(1usize, 1usize), (1, 12), (4, 12)] {
                let s = setup_for(users, 1, reuse.clone(), 0, 10_240);
                let prompt = chat(&text(800, 40), 801, n);
                let running = s
                    .engine
                    .generate(Request::new(prompt.clone(), 5000))
                    .unwrap();
                let mut count = 0;
                while count < said {
                    if let Some(moe_engine::Event::Token { .. }) = running.recv() {
                        count += 1;
                    }
                }
                drop(running);
                let next = turn(&prompt, &text(802, 5), 803, 9);
                let (_, cached, _) = s.ask(&next);
                if cached + 4 < prompt.len() - 1 {
                    lost.push((name, prompt.len(), users, said, cached));
                }
            }
        }
    }
    assert!(
        lost.is_empty(),
        "(mode, prompt, users, tokens said, reused): {lost:?}"
    );
}

/// A client that condenses its history sends the same system text and tools, then something
/// new. What came before the first message is not read again, however long the chat was.
#[test]
fn a_condensed_history_reuses_everything_before_the_first_message() {
    let system = text(77, 3000);
    for (held, parked) in [(1, 0), (3, 0), (1, 1 << 30)] {
        let s = setup(held, Some(exact()), parked);
        let mut prompt = chat(&system, 1, 700);
        for n in 0..14 {
            let (answer, _, _) = s.ask(&prompt);
            prompt = turn(&prompt, &answer, 100 + n, 900);
        }
        s.ask(&prompt);
        let condensed = chat(&system, 9000, 4000);
        let (answer, cached, _) = s.ask(&condensed);
        assert!(
            cached + 8 >= system.len(),
            "{held}, {parked}: reused {cached}"
        );
        assert_eq!(answer, cold(&condensed));
    }
}

/// Questions beside a summary whose prompt is read in chunks, with few finished chats held:
/// everybody gets the tokens of a cold read, and what the summary had read is not lost.
#[test]
fn a_summary_broken_off_while_read_goes_on_at_a_checkpoint() {
    let mut stops = 0;
    for (held, moments) in [(2, 1), (2, 4), (3, 6)] {
        let chunk = 512;
        let s = setup_background(held, chunk);
        let long = chat(&text(500, 400), 501, 40_000);
        let summary = s
            .engine
            .generate(Request {
                seed: Some(5),
                sampler: SamplerParams::greedy(),
                background: true,
                ..Request::new(long.clone(), 24)
            })
            .unwrap();
        let mut asked = chat(&text(77, 300), 78, 200);
        for n in 0..moments {
            // Until it has read some more.
            while let Some(Event::Prompt { processed, .. }) = summary.recv() {
                if processed as usize > (n + 1) * 2 * chunk {
                    break;
                }
            }
            let (answer, _, _) = s.ask(&asked);
            assert_eq!(answer, cold(&asked), "{held}, question {n}");
            asked = turn(&asked, &answer, 90 + n as u64, 60);
        }
        let (answer, end) = summary.collect().unwrap();
        assert_eq!(end.finish, Finish::Length);
        assert_eq!(end.cached_tokens, 0);
        assert_eq!(answer, cold(&long), "{held}");
        stops += s.engine.stats().background_stops;
        let rows = s.counters.prompt_rows.load(Relaxed);
        let most = long.len() + moments * 4 * chunk + 2 * asked.len();
        assert!(
            (rows as usize) < most,
            "{held}: {rows} rows read, {most} at most"
        );
        s.engine.shutdown();
    }
    assert!(stops >= 8, "hardly ever broken off: {stops}");
}

/// Four users, reading in small chunks; long prompts let others pass, or not.
fn setup_turns(on: bool, more: impl FnOnce(&mut EngineConfig)) -> Setup {
    setup_turns_on(on, more, None)
}

fn setup_turns_on(
    on: bool,
    more: impl FnOnce(&mut EngineConfig),
    stage: Option<Arc<Stage>>,
) -> Setup {
    let counters = Arc::new(Counters::default());
    if stage.is_none() {
        counters.slow.store(8, Relaxed);
    }
    let mut config = EngineConfig {
        draft: Policy::Off,
        prefill_chunk: 512,
        context_length: 49_152,
        max_active: 4,
        max_held: 6,
        serial_prompts: true,
        conversations_per_pass: 4,
        exact_reuse: Some(exact()),
        read_in_turns: on,
        ..EngineConfig::default()
    };
    more(&mut config);
    let backend = Rounding::new(counters.clone(), 10, 40);
    let engine = match stage {
        Some(stage) => Engine::start_on_stage(backend, config, stage),
        None => Engine::start(backend, config),
    };
    let engine = engine.unwrap();
    Setup { engine, counters }
}

fn begin(s: &Setup, prompt: &[u32], more: impl FnOnce(&mut Request)) -> Generation {
    let mut request = Request {
        seed: Some(5),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt.to_vec(), 24)
    };
    more(&mut request);
    s.engine.generate(request).unwrap()
}

/// Waits until `tokens` of its prompt are read; `false`: it writes already.
fn read_up_to(answer: &Generation, tokens: usize) -> bool {
    loop {
        match answer.recv() {
            Some(Event::Prompt { processed, .. }) if processed as usize >= tokens => return true,
            Some(Event::Prompt { .. }) => {}
            _ => return false,
        }
    }
}

/// Questions beside a prompt that is read for long are answered in between, one after the other,
/// everybody gets the tokens of a cold read, and nothing is read twice.
#[test]
fn a_long_prompt_lets_short_ones_pass() {
    let long = text(900, 40_000);
    let want = cold(&long);
    let questions: Vec<_> = (0..5u64)
        .map(|n| text(910 + n, 300 + 100 * n as usize))
        .map(|question| (cold(&question), question))
        .collect();
    for on in [false, true] {
        let s = setup_turns(on, |_| {});
        let answer = begin(&s, &long, |_| {});
        let mut asked = 0;
        for (n, (want, question)) in questions.iter().enumerate() {
            assert!(read_up_to(&answer, 1000 + n * 6000) || !on, "{n}");
            asked += question.len();
            let (got, ..) = s.ask_for(question, 2);
            assert_eq!(got, want[..2], "question {n}");
        }
        let (got, end) = answer.collect().unwrap();
        assert_eq!(got, want);
        assert_eq!((end.finish, end.cached_tokens), (Finish::Length, 0));
        let stats = s.engine.stats();
        assert_eq!(stats.read_pauses >= 5, on, "{}", stats.read_pauses);
        assert_eq!(stats.failed, 0);
        assert_eq!(stats.prompt_tokens as usize, long.len() + asked);
        let rows = s.counters.prompt_rows.load(Relaxed) as usize;
        println!("{on}: {} stops, {rows} rows", stats.read_pauses);
        assert!(rows <= long.len() + asked + 512, "{rows} rows");
    }
}

/// A request that begins like the prompt that stopped goes on in a copy and leaves it alone.
#[test]
fn a_prompt_that_stopped_is_not_taken_over() {
    let s = setup_turns(true, |_| {});
    let long = text(920, 40_000);
    let answer = begin(&s, &long, |_| {});
    assert!(read_up_to(&answer, 6000));
    let mut like_it = long[..6500].to_vec();
    like_it.extend(text(921, 200));
    assert_eq!(s.ask(&like_it).0, cold(&like_it));
    assert_eq!(answer.collect().unwrap().0, cold(&long));
    assert!(s.engine.stats().read_pauses > 0);
    let rows = s.counters.prompt_rows.load(Relaxed) as usize;
    assert!(rows < long.len() + like_it.len() + 512, "{rows} rows");
}

/// Of two long prompts the one with much less left goes first, and one of the same size waits.
#[test]
fn the_shorter_of_two_long_prompts_goes_first() {
    for (len, first) in [(6_000, true), (30_000, false)] {
        let s = setup_turns(true, |_| {});
        let (long, other) = (text(930, 40_000), text(931, len));
        let answer = begin(&s, &long, |_| {});
        assert!(read_up_to(&answer, 2000));
        let (got, _) = begin(&s, &other, |_| {}).collect().unwrap();
        assert_eq!(got, cold(&other));
        assert_eq!(s.engine.stats().read_pauses > 0, first, "{len}");
        assert_eq!(answer.collect().unwrap().0, cold(&long));
    }
}

/// Clients go away: the one whose prompt stopped, the one it stopped for, and the server ends.
#[test]
fn clients_may_leave_while_a_prompt_waits() {
    let (long, other) = (text(940, 40_000), text(941, 8_000));
    let (want, want_other) = (cold(&long), cold(&other));
    for case in 0..3 {
        let stage = Arc::new(Stage::default());
        let rounds = stage.rounds();
        let s = setup_turns_on(true, |_| {}, Some(stage.clone()));
        let mut p = Played { rounds, stage, s };
        let answer = begin(&p.s, &long, |_| {});
        let rows = |p: &Played| p.s.counters.prompt_rows.load(Relaxed) as usize;
        p.until("it is read", |p| rows(p) >= 2000);
        let passes = begin(&p.s, &other, |_| {});
        p.until("it stops", |p| p.stats().read_pauses == 1);
        // One is being read and the other one waits.
        let read = rows(&p);
        assert!(read < 40_000, "{read}");
        assert_eq!((p.stats().active, p.stats().queued), (1, 1));
        match case {
            0 => {
                drop(answer);
                assert_eq!(p.rest_of(&passes, "the one that passes"), want_other);
                // What was read of it helps whoever asks the same again.
                assert_eq!(p.answer(&long, 24), want);
                assert!(rows(&p) < 48_000, "{}", rows(&p));
            }
            1 => {
                drop(passes);
                assert_eq!(p.rest_of(&answer, "the long one"), want);
                assert!(rows(&p) < 48_000, "{}", rows(&p));
            }
            _ => {
                p.s.engine.ask_to_stop();
                drop(p.rounds);
                p.s.engine.shutdown();
                for left in [answer, passes] {
                    let end = left.collect();
                    let failed = |f: &Finish| matches!(f, Finish::Error(_) | Finish::Cancelled);
                    assert!(end.is_none_or(|(_, e)| failed(&e.finish)));
                }
                continue;
            }
        }
        assert_eq!((p.stats().failed, p.stats().cancelled), (0, 1));
    }
}

/// Together with a request in the background, one somebody waits for, and an answer with a row in
/// every pass.
#[test]
fn turns_go_together_with_the_other_rules() {
    let s = setup_turns(true, |c| {
        c.background = true;
        c.priority = Priority::Asked;
        c.long_answer_after = std::time::Duration::from_nanos(1);
    });
    let (long, summary) = (text(950, 40_000), text(951, 9_000));
    let (question, urgent) = (text(952, 700), text(953, 15_000));
    let last = begin(&s, &summary, |r| r.background = true);
    let answer = begin(&s, &long, |_| {});
    assert!(read_up_to(&answer, 2000));
    let asked = begin(&s, &question, |r| r.max_tokens = 400);
    // More than a quarter of the long one: it passes only because somebody waits for it.
    let waited_for = begin(&s, &urgent, |r| r.urgent = true);
    assert_eq!(waited_for.collect().unwrap().0, cold(&urgent));
    assert_eq!(asked.collect().unwrap().0[..24], cold(&question));
    assert_eq!(answer.collect().unwrap().0, cold(&long));
    assert_eq!(last.collect().unwrap().0, cold(&summary));
    let stats = s.engine.stats();
    assert!(stats.read_pauses >= 1 && stats.failed == 0, "{stats:?}");
}

/// Other programs need memory while a prompt waits half read: what was read goes to disk and
/// comes back, or its client leaves meanwhile, or the disk is full at once or in the middle. If the
/// disk takes longer than the one that passes, the half read one is read on, and the other one,
/// which has ended, gives its memory.
#[test]
fn a_prompt_that_stopped_goes_to_disk_and_comes_back() {
    let (long, urgent) = (text(960, 40_000), text(961, 20_000));
    let (want, want_urgent) = (cold(&long), cold(&urgent));
    for (case, max_bytes) in [
        ("comes back", 1u64 << 30),
        ("client leaves", 1 << 30),
        ("disk is slow", 1 << 30),
        ("full at once", 100),
        ("full in the middle", 20_000),
    ] {
        let dir = Shelved::new(&format!("turns-{}", case.replace(' ', "-")));
        let stage = Arc::new(Stage::default());
        let rounds = stage.rounds();
        let more = |c: &mut EngineConfig| {
            c.priority = Priority::Asked;
            c.disk = Some(moe_engine::DiskOptions {
                shelf: moe_engine::shelf::ShelfConfig {
                    dir: dir.0.clone(),
                    keep: moe_engine::shelf::Keep::Run,
                    max_bytes,
                    max_bytes_per_day: 1 << 40,
                    keep_free: 0,
                    page: PAGE,
                    origin: "test".into(),
                },
                min_tokens: 512,
                rest: std::time::Duration::ZERO,
                under_way: moe_engine::UnderWay::default(),
            });
        };
        let s = setup_turns_on(true, more, Some(stage.clone()));
        let mut p = Played { rounds, stage, s };
        let answer = begin(&p.s, &long, |_| {});
        p.until("it is half read", |p| {
            p.s.counters.prompt_rows.load(Relaxed) >= 8000
        });
        let passes = begin(&p.s, &urgent, |r| r.urgent = true);
        p.until("it stops", |p| p.stats().read_pauses == 1);
        let slow = case == "disk is slow";
        if slow {
            // It says what it has of the one that passes, and stops in the middle of the other.
            p.stage.let_disk(5);
        }
        p.s.counters.short.store(1, Relaxed);
        if slow {
            assert_eq!(p.rest_of(&passes, case), want_urgent);
            assert_eq!((p.stats().disk_saved, p.stats().room_evictions), (0, 0));
            p.until("the long one is read on", |p| p.stats().active == 1);
            p.stage.let_disk(u64::MAX);
        }
        p.until("one goes", |p| p.stats().room_evictions == 1);
        p.s.counters.short.store(0, Relaxed);
        // Which one: the half read one waits and is not in memory any more, or it is read on.
        let full = max_bytes < 1 << 30;
        let e = p.stats();
        let now = (e.active, e.queued, e.held);
        assert_eq!(now, (1, u64::from(!slow), 0), "{case}");
        assert_eq!(
            (e.disk_saved > 0, e.disk_errors > 0),
            (!full, full),
            "{case}"
        );
        if case == "client leaves" {
            drop(answer);
            assert_eq!(p.rest_of(&passes, case), want_urgent);
            p.until("nothing is left", |p| {
                p.stats().active + p.stats().queued == 0
            });
            // Whoever asks the same again has what was read.
            assert_eq!(p.answer(&long, 24), want);
        } else {
            if !slow {
                assert_eq!(p.rest_of(&passes, case), want_urgent, "{case}");
            }
            assert_eq!(p.rest_of(&answer, case), want, "{case}");
        }
        let e = p.stats();
        let rows = p.s.counters.prompt_rows.load(Relaxed) as usize;
        println!(
            "{case}: {} tokens fetched, {rows} rows",
            e.disk_fetched_tokens
        );
        assert_eq!(
            (e.failed, e.cancelled),
            (0, u64::from(case == "client leaves"))
        );
        let back = !full && !slow;
        assert_eq!(e.disk_fetched, u64::from(back), "{case}");
        assert!(!back || e.disk_fetched_tokens >= 8000 - 512, "{case}");
        // What is on disk or in memory is not read again, and nothing twice but that.
        let once = long.len() + urgent.len() - 2;
        assert!(
            if full { rows > once } else { rows == once },
            "{case}: {rows}"
        );
        assert!(rows <= once + 16_000, "{case}: {rows}");
    }
}

/// Reading a long prompt leaves finished conversations where they can be gone on with, however
/// many chunks it has.
#[test]
fn a_long_prompt_leaves_finished_conversations_alone() {
    let s = setup_turns(true, |c| c.max_active = 2);
    let chats: Vec<Vec<u32>> = (0..3).map(|c| text(970 + c, 3000)).collect();
    let answers: Vec<Vec<u32>> = chats.iter().map(|chat| s.ask(chat).0).collect();
    s.ask(&text(980, 40_000));
    for (chat, answer) in chats.iter().zip(&answers) {
        let next = turn(chat, answer, 990, 20);
        let (got, cached, _) = s.ask(&next);
        assert_eq!(got, cold(&next));
        assert!(cached + 8 >= chat.len(), "{cached} of {}", chat.len());
    }
}

/// A directory for conversations, moved out of the way by its own name.
struct Shelved(std::path::PathBuf);

impl Shelved {
    fn new(name: &str) -> Self {
        let name = format!("moe-reuse-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        Shelved(dir)
    }
    fn records(&self, kind: &str) -> Vec<std::path::PathBuf> {
        let files = std::fs::read_dir(&self.0).unwrap().map(|f| f.unwrap());
        files
            .filter(|f| f.file_name().to_string_lossy().starts_with(kind))
            .map(|f| f.path())
            .collect()
    }
}

impl Drop for Shelved {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Limits {
    keep: moe_engine::shelf::Keep,
    bytes: u64,
    per_day: u64,
    origin: &'static str,
    /// Milliseconds without an answer after which the disk hangs.
    silence: u64,
    /// Milliseconds a conversation rests before it is written.
    rest: u64,
    users: usize,
    /// Tokens read at a time (0: as the engine chooses).
    chunk: usize,
    /// Prompts read in one go (0: one after the other).
    join: usize,
    background: bool,
    /// Answers get their memory piece by piece.
    pieces: bool,
    /// Milliseconds between two signs of life for those who wait.
    tell: u64,
    /// Nothing is shared between cache keys.
    separate: bool,
    /// The next conversation comes from disk while all places are taken.
    ahead: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            keep: moe_engine::shelf::Keep::Run,
            bytes: 1 << 30,
            per_day: 1 << 40,
            origin: "test",
            silence: 30_000,
            rest: 0,
            users: 1,
            chunk: 0,
            join: 0,
            background: false,
            pieces: false,
            tell: 10_000,
            separate: false,
            ahead: false,
        }
    }
}

/// Users, memory for `room` tokens of all conversations, and a disk.
fn setup_disk(room: u64, dir: Option<&Shelved>, limits: &Limits) -> Setup {
    setup_disk_on(room, dir, limits, None)
}

fn setup_disk_on(
    room: u64,
    dir: Option<&Shelved>,
    limits: &Limits,
    stage: Option<Arc<Stage>>,
) -> Setup {
    let counters = Arc::new(Counters::default());
    let mut backend = Rounding::new(counters.clone(), 32, CAPACITY * limits.users);
    backend.room = room;
    backend.tends = limits.pieces;
    let disk = dir.map(|dir| moe_engine::DiskOptions {
        shelf: moe_engine::shelf::ShelfConfig {
            dir: dir.0.clone(),
            keep: limits.keep,
            max_bytes: limits.bytes,
            max_bytes_per_day: limits.per_day,
            keep_free: 0,
            page: PAGE,
            origin: limits.origin.into(),
        },
        min_tokens: 512,
        rest: std::time::Duration::from_millis(limits.rest),
        under_way: moe_engine::UnderWay::default(),
    });
    let config = EngineConfig {
        draft: Policy::Off,
        context_length: 49_152,
        max_active: limits.users,
        prefill_chunk: limits.chunk,
        join_prompts: limits.join,
        // Ends as soon as everybody is there.
        join_wait: std::time::Duration::from_secs(2),
        background: limits.background,
        waiting_every: std::time::Duration::from_millis(limits.tell),
        serial_prompts: limits.users > 1,
        read_in_turns: true,
        max_held: moe_engine::HOLD_ALL,
        exact_reuse: Some(exact()),
        disk,
        fetch_ahead: limits.ahead,
        disk_silence: std::time::Duration::from_millis(limits.silence),
        separate_keys: limits.separate,
        ..EngineConfig::default()
    };
    let engine = match stage {
        Some(stage) => Engine::start_on_stage(backend, config, stage),
        None => Engine::start(backend, config),
    };
    let engine = engine.unwrap();
    Setup { engine, counters }
}

/// The same on a stage: the worker does one round when it is told to, and the disk what it may.
struct Played {
    // Goes before the engine does.
    rounds: Rounds,
    stage: Arc<Stage>,
    s: Setup,
}

fn play_disk(room: u64, dir: &Shelved, limits: &Limits) -> Played {
    let stage = Arc::new(Stage::default());
    Played {
        rounds: stage.rounds(),
        s: setup_disk_on(room, Some(dir), limits, Some(stage.clone())),
        stage,
    }
}

impl Played {
    fn stats(&self) -> moe_engine::EngineStats {
        self.s.engine.stats()
    }

    fn round(&mut self) {
        self.rounds.go(std::time::Duration::from_millis(1));
    }

    /// Rounds until it is so. After ten minutes of the stage it never will be.
    fn until(&mut self, what: &str, done: impl Fn(&Played) -> bool) {
        for _ in 0..10_000 {
            if done(self) {
                return;
            }
            self.round();
        }
        panic!("{what}: {:?}", self.stats());
    }

    fn answer(&mut self, prompt: &[u32], max: u32) -> Vec<u32> {
        let answer = begin(&self.s, prompt, |r| r.max_tokens = max);
        self.rest_of(&answer, "an answer")
    }

    /// All tokens of it.
    fn rest_of(&mut self, answer: &Generation, what: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        for _ in 0..10_000 {
            while let Ok(event) = answer.try_recv() {
                match event {
                    Event::Token { id, .. } => tokens.push(id),
                    Event::Prompt { .. } => {}
                    Event::End(end) => {
                        assert_eq!(end.finish, Finish::Length, "{what}");
                        return tokens;
                    }
                }
            }
            self.round();
        }
        panic!("{what} never ends: {:?}", self.stats());
    }
}

/// Three chats in turn with memory for one and a half: every answer is that of a cold read. `each`
/// runs before a turn, when nothing is asked of the engine.
fn three_chats(s: &Setup, turns: u64, each: impl FnMut(u64)) {
    go_on(s, &mut three_begun(), 0..turns, each);
}

fn three_begun() -> Vec<Vec<u32>> {
    (0..3).map(|c| chat(&text(70 + c, 3000), c, 40)).collect()
}

/// These turns of [`three_chats`].
fn go_on(
    s: &Setup,
    chats: &mut [Vec<u32>],
    turns: std::ops::Range<u64>,
    mut each: impl FnMut(u64),
) {
    for n in turns {
        for (c, prompt) in chats.iter_mut().enumerate() {
            each(n);
            let (answer, ..) = s.ask(prompt);
            assert_eq!(answer, cold(prompt), "chat {c}, turn {n}");
            *prompt = turn(prompt, &answer, 10 * n + c as u64, 300);
        }
    }
}

#[test]
fn what_was_given_away_comes_back_from_disk_and_is_counted() {
    let dir = Shelved::new("back");
    let s = setup_disk(6000, Some(&dir), &Limits::default());
    three_chats(&s, 4, |_| {});
    let with = s.engine.stats();
    assert!(with.disk_fetched >= 6, "{} fetched", with.disk_fetched);
    assert_eq!((with.disk_errors, with.disk_fetch_slow), (0, 0));
    assert_eq!(with.read_again_tokens, 0);
    assert!(with.disk_bytes_written > 0 && with.disk_bytes_read > 0);
    // Whole files: the rows of what came back are among them.
    assert!(with.disk_bytes_read >= 8 * with.disk_fetched_tokens);
    assert!(
        with.disk_fetch_seconds >= with.disk_fetch_longest_s && with.disk_fetch_longest_s > 0.0
    );
    assert!(with.disk_read_seconds + with.disk_open_seconds <= with.disk_fetch_seconds);
    // The same without a disk: all of it is read once more, and the counter says so.
    let s = setup_disk(6000, None, &Limits::default());
    three_chats(&s, 4, |_| {});
    let without = s.engine.stats();
    assert_eq!((without.disk_fetched, without.disk_bytes_written), (0, 0));
    assert!(without.read_again >= 6, "{} read again", without.read_again);
    assert!(without.read_again_tokens >= 3000 * without.read_again);
    let json = without.to_json();
    assert_eq!(
        json["cache"]["read_again_tokens"],
        without.read_again_tokens
    );
}

/// The daily limit is reached, or there is no space: what is not on disk is read again.
#[test]
fn a_disk_that_takes_no_more_costs_reading_again_and_nothing_else() {
    for (name, bytes, per_day) in [("day", 1 << 30, 60_000), ("space", 40_000, 1 << 40)] {
        let dir = Shelved::new(name);
        let limits = Limits {
            bytes,
            per_day,
            ..Limits::default()
        };
        let s = setup_disk(6000, Some(&dir), &limits);
        three_chats(&s, 4, |_| {});
        let stats = s.engine.stats();
        assert!(stats.read_again_tokens > 0, "{name}");
        assert!(name != "day" || stats.disk_errors > 0, "{name}");
        assert!(stats.disk_bytes_written <= per_day, "{name}");
        assert_eq!(stats.failed, 0);
        let used: u64 = ["p-", "s-", "h-"]
            .iter()
            .flat_map(|kind| dir.records(kind))
            // The shelf may still be tidying up.
            .filter_map(|f| std::fs::metadata(f).ok())
            .map(|f| f.len())
            .sum();
        assert!(used <= bytes, "{name}: {used}");
    }
}

/// Files are damaged, lost or exchanged for one another while the engine runs.
#[test]
fn damaged_files_never_change_an_answer() {
    for kind in ["p-", "s-", "h-"] {
        let dir = Shelved::new(&format!("damaged-{kind}"));
        let s = setup_disk(6000, Some(&dir), &Limits::default());
        let mut n = 0;
        three_chats(&s, 5, |turn| {
            if turn < 2 {
                return;
            }
            let files = dir.records(kind);
            for (i, file) in files.iter().enumerate() {
                let mut bytes = std::fs::read(file).unwrap_or_default();
                n += 1;
                match n % 3 {
                    0 if !bytes.is_empty() => {
                        let at = n * 7919 % bytes.len();
                        bytes[at] ^= 1;
                    }
                    1 => bytes.truncate(bytes.len() / 2),
                    _ => bytes = std::fs::read(&files[(i + 1) % files.len()]).unwrap_or_default(),
                }
                let _ = std::fs::write(file, bytes);
            }
        });
        let stats = s.engine.stats();
        // Heads are not read while the shelf is open.
        assert!(kind == "h-" || stats.read_again_tokens > 0, "{kind}");
        assert_eq!(stats.failed, 0);
    }
}

/// Files that another driver, say, made are never gone on from; those of the same origin are.
#[test]
fn conversations_outlive_a_restart_only_with_the_same_origin() {
    let dir = Shelved::new("origin");
    let prompt = chat(&text(3, 3000), 1, 40);
    let run = |origin| {
        let limits = Limits {
            keep: moe_engine::shelf::Keep::Restarts,
            origin,
            ..Limits::default()
        };
        let s = setup_disk(u64::MAX, Some(&dir), &limits);
        let (answer, cached, _) = s.ask(&prompt);
        assert_eq!(answer, cold(&prompt), "{origin}");
        let begun = std::time::Instant::now();
        while s.engine.stats().disk_saved == 0 && cached == 0 {
            assert!(begun.elapsed().as_secs() < 20, "not saved");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        cached
    };
    assert_eq!(run("one"), 0);
    assert_eq!(run("two"), 0);
    assert!(run("one") >= 2900);
}

/// A disk that does not answer: files are pipes nobody writes to, so opening them blocks. It
/// answers while the first turns are written, however slowly: only then is there something to wait
/// for, so the silence that counts as hanging is short for the later ones alone.
#[cfg(unix)]
#[test]
fn a_disk_that_hangs_is_not_waited_for() {
    let dir = Shelved::new("hangs");
    let limits = |silence| Limits {
        keep: moe_engine::shelf::Keep::Restarts,
        silence,
        ..Limits::default()
    };
    let mut chats = three_begun();
    let s = setup_disk(6000, Some(&dir), &limits(30_000));
    go_on(&s, &mut chats, 0..2, |_| {});
    assert_eq!(s.engine.stats().disk_errors, 0);
    drop(s);
    let s = setup_disk(6000, Some(&dir), &limits(300));
    let pipes = Pipes::instead_of(dir.records("p-"));
    assert!(!pipes.0.is_empty());
    let begun = std::time::Instant::now();
    go_on(&s, &mut chats, 2..4, |_| {});
    assert!(begun.elapsed().as_secs() < 60);
    let stats = s.engine.stats();
    assert!(
        stats.disk_fetch_slow >= 1 && stats.read_again_tokens > 0,
        "{stats:?}"
    );
    assert_eq!(stats.failed, 0);
    // The disk is back: the thread finds nothing usable and goes on.
    drop(pipes);
}

/// Files that nobody writes to or reads from: whoever opens one waits.
#[cfg(unix)]
struct Pipes(Vec<std::path::PathBuf>);

#[cfg(unix)]
impl Pipes {
    fn instead_of(files: Vec<std::path::PathBuf>) -> Self {
        for file in &files {
            // In one step: the engine may be writing the same file.
            let pipe = file.with_extension("pipe");
            let made = std::process::Command::new("mkfifo").arg(&pipe).status();
            assert!(made.unwrap().success());
            std::fs::rename(&pipe, file).unwrap();
        }
        Pipes(files)
    }
}

#[cfg(unix)]
impl Drop for Pipes {
    /// The disk is back: whoever waits goes on.
    fn drop(&mut self) {
        self.0.iter().for_each(|pipe| let_through(pipe));
    }
}

/// Takes a pipe away and lets those through that wait at it. They need a moment to notice: one
/// that is opened and closed at once can be missed, and then they would wait for ever.
#[cfg(unix)]
fn let_through(pipe: &std::path::Path) {
    let mut both = std::fs::OpenOptions::new();
    let open = both.read(true).write(true).open(pipe);
    let _ = std::fs::remove_file(pipe);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(1));
        drop(open);
    });
}

fn until(s: &Setup, what: &str, done: impl Fn(&moe_engine::EngineStats) -> bool) {
    let begun = std::time::Instant::now();
    while !done(&s.engine.stats()) {
        assert!(
            begun.elapsed().as_secs() < 30,
            "{what}: {:?}",
            s.engine.stats()
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Four users with eight chats and memory for three; in the middle the disk stops answering,
/// whether it is asked to read or to write. Nobody waits for ever, and nobody gets a wrong token.
#[cfg(unix)]
#[test]
fn a_disk_that_hangs_holds_up_none_of_several_users() {
    for (name, reads, writes) in [
        ("reads", true, false),
        ("writes", false, true),
        ("both", true, true),
    ] {
        let dir = Shelved::new(&format!("hangs-{name}"));
        let limits = Limits {
            silence: 300,
            users: 4,
            ..Limits::default()
        };
        let s = setup_disk(10_000, Some(&dir), &limits);
        let mut pipes = Vec::new();
        let mut chats: Vec<Vec<u32>> = (0..8).map(|c| chat(&text(700 + c, 2500), c, 40)).collect();
        for n in 0..4 {
            if n == 2 {
                let mut files = if reads { dir.records("p-") } else { Vec::new() };
                files.extend(writes.then(|| dir.0.join("written-today")));
                assert!(!files.is_empty(), "{name}");
                pipes.push(Pipes::instead_of(files));
            }
            let begun = std::time::Instant::now();
            std::thread::scope(|scope| {
                for (c, prompt) in chats.iter_mut().enumerate() {
                    let s = &s;
                    scope.spawn(move || {
                        let (answer, ..) = s.ask(prompt);
                        assert_eq!(answer, cold(prompt), "{name}, chat {c}, turn {n}");
                        *prompt = turn(prompt, &answer, 10 * n + c as u64, 300);
                    });
                }
            });
            assert!(begun.elapsed().as_secs() < 40, "{name}, turn {n}");
        }
        let stats = s.engine.stats();
        println!(
            "{name}: {} given up, {} errors, {} read again",
            stats.disk_fetch_slow, stats.disk_errors, stats.read_again
        );
        assert_eq!(
            (stats.failed, stats.active, stats.queued),
            (0, 0, 0),
            "{name}"
        );
        assert!(stats.disk_fetch_slow + stats.disk_errors > 0, "{name}");
        drop(pipes);
    }
}

/// The disk hangs on the last file of one conversation, and then the memory of another one is
/// needed that is not written either.
#[cfg(unix)]
#[test]
fn a_disk_that_hangs_on_another_conversation_is_not_waited_for() {
    let dir = Shelved::new("hangs-another");
    let limits = Limits {
        silence: 300,
        ..Limits::default()
    };
    let s = setup_disk(10_500, Some(&dir), &limits);
    let large = text(720, 6000);
    let (answer, ..) = s.ask(&large);
    until(&s, "it is written", |e| e.disk_saved == 1);
    let pipes = Pipes::instead_of(vec![dir.0.join("written-today")]);
    // No whole page more: all that is new is the state, and there it hangs.
    let next = turn(&large, &answer, 1, 10);
    let states = dir.records("s-").len();
    assert_eq!(s.ask(&next).0, cold(&next));
    // It has its name, and then the disk hangs.
    until(&s, "the state is written", |_| {
        dir.records("s-").len() > states
    });
    for (seed, len) in [(721, 1500), (722, 700), (723, 2500)] {
        let prompt = text(seed, len);
        assert_eq!(s.ask(&prompt).0, cold(&prompt), "{seed}");
    }
    let stats = s.engine.stats();
    assert!(
        stats.room_evictions > 0 && stats.disk_errors > 0,
        "{stats:?}"
    );
    assert_eq!((stats.failed, stats.disk_saved), (0, 1));
    drop(pipes);
}

/// Three requests wait for the disk when it hangs, before it has said what is there or while the
/// first one is on its way: they are served in the order they came. How long the disk takes to
/// write what they go on from is not left to the machine: one that is slower than the silence that
/// counts as hanging would rightly be given up before the test begins.
#[test]
fn those_that_waited_for_the_disk_keep_their_order() {
    for (case, orders) in [("asked", 0), ("on its way", 1)] {
        let dir = Shelved::new(&format!("order-{orders}"));
        let limits = Limits {
            silence: 300,
            ..Limits::default()
        };
        let mut p = play_disk(3900, &dir, &limits);
        let chats: Vec<Vec<u32>> = (0..4).map(|c| text(740 + c, 3000)).collect();
        let next: Vec<Vec<u32>> = (chats.iter().enumerate())
            .map(|(c, chat)| turn(chat, &p.answer(chat, 24), c as u64, 300 + 100 * c))
            .collect();
        p.until("they are written", |p| {
            p.stats().disk_saved == 4 && p.stats().room_evictions == 3
        });
        // Orders the disk still takes: the question, and not the pages.
        p.stage.let_disk(orders);
        p.s.counters.begun.lock().unwrap().clear();
        let from = p.stage.time();
        let answers: Vec<_> = (next.iter().take(3))
            .map(|prompt| begin(&p.s, prompt, |_| {}))
            .collect();
        p.until("the disk is given up", |p| p.stats().disk_fetch_slow > 0);
        let waited = p.stage.time() - from;
        assert!(waited.as_millis() >= 300, "{case}: {waited:?}");
        assert_eq!(p.stage.fetches_asked(), orders, "{case}");
        for (answer, prompt) in answers.iter().zip(&next) {
            assert_eq!(p.rest_of(answer, case), cold(prompt), "{case}");
        }
        let order = p.s.order_of(&[&next[0], &next[1], &next[2]]);
        assert_eq!(order, [0, 1, 2], "{case}");
        let stats = p.stats();
        assert_eq!((stats.failed, stats.disk_fetched), (0, 0), "{case}");
    }
}

/// Room on disk for one of two conversations: what had to go there is not taken for saved when
/// its memory is needed, and the two do not push each other out while nothing happens.
#[test]
fn what_the_disk_dropped_is_written_again_only_when_it_has_to_go() {
    let dir = Shelved::new("dropped");
    let limits = Limits {
        bytes: 40_000,
        ..Limits::default()
    };
    let mut p = play_disk(u64::MAX, &dir, &limits);
    let (one, two) = (text(760, 3000), text(761, 3000));
    let answer = p.answer(&one, 24);
    p.until("the first is written", |p| p.stats().disk_saved == 1);
    p.answer(&two, 24);
    p.until("the second is written", |p| p.stats().disk_saved == 2);
    let written = p.stats().disk_bytes_written;
    let from = p.stage.time();
    while p.stage.time() - from < std::time::Duration::from_secs(3600) {
        p.rounds.go(std::time::Duration::from_secs(1));
    }
    assert_eq!(
        (p.stats().disk_bytes_written, p.stage.disk_owes()),
        (written, 0),
        "nothing happens in an hour"
    );
    p.s.counters.short.store(1, Relaxed);
    p.until("the first goes", |p| p.stats().room_evictions == 1);
    p.s.counters.short.store(0, Relaxed);
    assert_eq!(p.stats().disk_saved, 3, "written once more before");
    let next = turn(&one, &answer, 1, 20);
    let got = p.answer(&next, 24);
    assert_eq!(got, cold(&next));
    assert!(p.stats().disk_fetched_tokens >= 2900, "{:?}", p.stats());
}

/// The disk took nothing for a while: it was full, or the limit of the day was reached. A
/// conversation that stayed in memory meanwhile is written when an hour has passed.
#[test]
fn what_the_disk_refused_is_tried_again_later() {
    let dir = Shelved::new("refused");
    let mut p = play_disk(u64::MAX, &dir, &Limits::default());
    // The shelf is open once the worker does its first round.
    p.round();
    // Nothing can be written to a directory that is not there.
    let away = Shelved::new("refused-away");
    std::fs::rename(&dir.0, &away.0).unwrap();
    p.answer(&text(765, 3000), 24);
    p.until("it is refused", |p| p.stats().disk_errors == 1);
    std::fs::rename(&away.0, &dir.0).unwrap();
    for _ in 0..1000 {
        p.round();
    }
    assert_eq!(
        (p.stats().disk_errors, p.stats().disk_saved),
        (1, 0),
        "not at once"
    );
    for _ in 0..61 {
        p.rounds.go(std::time::Duration::from_secs(60));
    }
    p.until("it is written", |p| p.stats().disk_saved == 1);
    assert_eq!(p.stats().disk_errors, 1);
}

/// A conversation rests before it is written, unless its memory is needed.
#[test]
fn a_conversation_is_written_after_a_rest_or_when_it_has_to_go() {
    let (one, two) = (text(770, 3000), text(771, 3000));
    let dir = Shelved::new("rests");
    let limits = Limits {
        rest: 1500,
        ..Limits::default()
    };
    let s = setup_disk(u64::MAX, Some(&dir), &limits);
    // Asked before, so that a pause of this thread makes it longer and never shorter.
    let asked = std::time::Instant::now();
    s.ask(&one);
    until(&s, "it is written", |e| e.disk_saved == 1);
    let rested = asked.elapsed().as_millis();
    assert!(rested >= 1500, "{rested} ms");
    drop(s);
    let dir = Shelved::new("goes");
    let limits = Limits {
        rest: 3_600_000,
        ..Limits::default()
    };
    let mut p = play_disk(u64::MAX, &dir, &limits);
    let answer = p.answer(&one, 24);
    p.answer(&two, 24);
    p.s.counters.short.store(1, Relaxed);
    p.until("the first goes", |p| p.stats().room_evictions == 1);
    p.s.counters.short.store(0, Relaxed);
    assert_eq!((p.stats().disk_saved, p.stats().held), (1, 1));
    let next = turn(&one, &answer, 1, 20);
    assert_eq!(p.answer(&next, 24), cold(&next));
    assert!(p.stats().disk_fetched_tokens >= 2900, "{:?}", p.stats());
}

/// A disk that takes `each` milliseconds for every file.
#[cfg(unix)]
struct SlowDisk(
    std::path::PathBuf,
    Arc<AtomicU64>,
    Option<std::thread::JoinHandle<()>>,
);

#[cfg(unix)]
impl SlowDisk {
    fn new(dir: &std::path::Path, each: u64) -> Self {
        let file = dir.join("written-today");
        let Pipes(files) = &mut Pipes::instead_of(vec![file.clone()]);
        files.clear();
        let goes = Arc::new(AtomicU64::new(1));
        let (pipe, on) = (file.clone(), goes.clone());
        let reader = std::thread::spawn(move || {
            while on.load(Relaxed) > 0 {
                std::thread::sleep(std::time::Duration::from_millis(each));
                let mut both = std::fs::OpenOptions::new();
                drop(both.read(true).write(true).open(&pipe));
            }
        });
        SlowDisk(file, goes, Some(reader))
    }
}

#[cfg(unix)]
impl Drop for SlowDisk {
    fn drop(&mut self) {
        self.1.store(0, Relaxed);
        let _ = self.2.take().map(std::thread::JoinHandle::join);
        let_through(&self.0);
    }
}

/// A disk that finishes `passes` files and then stops in the middle of the next one: that one has
/// its name already, and its writer hears nothing more. So what is there does not depend on how
/// fast anything runs.
#[cfg(unix)]
struct HeldDisk {
    dir: std::path::PathBuf,
    before: Vec<std::ffi::OsString>,
    /// Files that were finished, once the passes are used up.
    finished: std::sync::Mutex<std::sync::mpsc::Receiver<usize>>,
}

/// Names of whole files of the shelf.
fn records(dir: &std::path::Path) -> Vec<std::ffi::OsString> {
    let names = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut names: Vec<_> = names
        .map(|f| f.file_name())
        .filter(|n| {
            let n = n.to_string_lossy();
            ["p-", "s-", "h-"].iter().any(|k| n.starts_with(k)) && !n.ends_with(".tmp")
        })
        .collect();
    names.sort();
    names
}

#[cfg(unix)]
fn files_since(dir: &std::path::Path, before: &[std::ffi::OsString]) -> usize {
    let there = records(dir);
    there.iter().filter(|n| !before.contains(n)).count()
}

#[cfg(unix)]
impl HeldDisk {
    fn new(dir: &std::path::Path, passes: usize) -> Self {
        use std::io::Read as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        /// `O_NONBLOCK`: whoever writes must not have to meet a reader.
        const AT_ONCE: i32 = if cfg!(target_os = "linux") { 0o4000 } else { 4 };
        let file = dir.join("written-today");
        let before = records(dir);
        // The writer opens the file after every record, and waits until somebody reads the pipe.
        // Spare ones are for a writer that was not there yet.
        let pipes: Vec<_> = (0..passes + 20)
            .map(|n| dir.join(format!("held-{n}")))
            .collect();
        let made = std::process::Command::new("mkfifo").args(&pipes).status();
        assert!(made.unwrap().success());
        let put = {
            let (file, link) = (file.clone(), dir.join("held"));
            move |pipe: &std::path::Path| {
                std::fs::hard_link(pipe, &link).and_then(|()| std::fs::rename(&link, &file))
            }
        };
        put(&pipes[0]).unwrap();
        let (tx, finished) = std::sync::mpsc::channel();
        let held = HeldDisk {
            dir: dir.to_owned(),
            before: before.clone(),
            finished: std::sync::Mutex::new(finished),
        };
        let dir = dir.to_owned();
        std::thread::spawn(move || {
            let begun = std::time::Instant::now();
            let pause = || std::thread::sleep(std::time::Duration::from_micros(200));
            let (mut open, mut said) = (Vec::new(), String::new());
            let mut spare = pipes.windows(2);
            while said.lines().count() < passes {
                // The next file has its name: now its writer comes to the pipe that lies there.
                // Another one takes its place before this one is opened, so nobody else gets by.
                while dir.exists() && files_since(&dir, &before) <= said.lines().count() {
                    pause();
                    if begun.elapsed().as_secs() > 120 {
                        return;
                    }
                }
                let Some([pipe, next]) = spare.next() else {
                    return;
                };
                if put(next).is_err() {
                    return;
                }
                let mut nonblocking = std::fs::OpenOptions::new();
                let nonblocking = nonblocking.read(true).custom_flags(AT_ONCE);
                let Ok(pipe) = nonblocking.open(pipe) else {
                    return;
                };
                open.push(pipe);
                let (lines, since) = (said.lines().count(), std::time::Instant::now());
                while said.lines().count() == lines && since.elapsed().as_millis() < 500 {
                    for pipe in &mut open {
                        let _ = pipe.read_to_string(&mut said);
                    }
                    pause();
                }
            }
            let _ = tx.send(said.lines().count());
        });
        held
    }

    /// Files that came since.
    fn new_files(&self) -> Vec<String> {
        let there = records(&self.dir).into_iter();
        let new = there.filter(|n| !self.before.contains(n));
        new.map(|n| n.to_string_lossy().into_owned()).collect()
    }

    /// Waits until the disk stands still: one file more than were finished. Returns how many.
    fn stands_still(&self) -> usize {
        let limit = std::time::Duration::from_secs(120);
        let finished = self.finished.lock().unwrap().recv_timeout(limit);
        let finished = finished.expect("nothing is written");
        let begun = std::time::Instant::now();
        while files_since(&self.dir, &self.before) <= finished {
            assert!(begun.elapsed() < limit, "nothing more is written");
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
        finished + 1
    }

    /// What a process that ends now leaves behind.
    fn copy(&self, name: &str) -> Shelved {
        let copy = Shelved::new(name);
        copy_shelf(&self.dir, &copy.0);
        copy
    }

    /// The disk goes on for good.
    fn release(&self) {
        let file = self.dir.join("written-today");
        let plain = self.dir.join("plain");
        // Whoever comes later finds a file, and who waits is let through.
        let mut both = std::fs::OpenOptions::new();
        let pipe = both.read(true).write(true).open(&file).unwrap();
        std::fs::write(&plain, "").unwrap();
        std::fs::rename(&plain, &file).unwrap();
        // It stays open for whoever is about to open it.
        std::mem::forget(pipe);
    }
}

#[cfg(unix)]
fn copy_shelf(from: &std::path::Path, to: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::create_dir(to).unwrap();
    std::fs::set_permissions(to, std::fs::Permissions::from_mode(0o700)).unwrap();
    for file in std::fs::read_dir(from).unwrap().map(|f| f.unwrap()) {
        if file.file_type().unwrap().is_file() {
            std::fs::copy(file.path(), to.join(file.file_name())).unwrap();
        }
    }
}

/// Conversations outlive a restart and rest for an hour before they are written.
fn outliving() -> Limits {
    Limits {
        keep: moe_engine::shelf::Keep::Restarts,
        rest: 3_600_000,
        ..Limits::default()
    }
}

/// Stops the engine with so many milliseconds to save, and returns how long that took.
fn stop_within(s: &Setup, save: u64) -> u128 {
    let begun = std::time::Instant::now();
    s.engine
        .save_until(begun + std::time::Duration::from_millis(save));
    s.engine.shutdown();
    begun.elapsed().as_millis()
}

/// Asks after a restart; the tokens are those of a cold read. Returns what was there.
fn after_restart(dir: &Shelved, prompt: &[u32]) -> usize {
    let s = setup_disk(u64::MAX, Some(dir), &outliving());
    let (got, cached, _) = s.ask(prompt);
    assert_eq!(got, cold(prompt));
    println!("{cached} of {} were there", prompt.len());
    cached
}

/// There is time enough: all that was not on disk yet is there after the restart.
#[test]
fn what_was_not_written_yet_is_before_the_end() {
    let dir = Shelved::new("stop-all");
    let s = setup_disk(u64::MAX, Some(&dir), &outliving());
    let chats: Vec<Vec<u32>> = (0..3).map(|c| text(800 + c, 3000)).collect();
    let next: Vec<Vec<u32>> = (chats.iter().enumerate())
        .map(|(c, chat)| turn(chat, &s.ask(chat).0, c as u64, 20))
        .collect();
    assert_eq!(s.engine.stats().disk_saved, 0, "they rest");
    let took = stop_within(&s, 600_000);
    assert!(took < 60_000, "it ends when all is written: {took} ms");
    assert_eq!(s.engine.stats().disk_saved, 3);
    for prompt in &next {
        assert!(after_restart(&dir, prompt) >= 2900);
    }
    // Files that end with the process are not worth it.
    let dir = Shelved::new("stop-run");
    let limits = Limits {
        keep: moe_engine::shelf::Keep::Run,
        ..outliving()
    };
    let s = setup_disk(u64::MAX, Some(&dir), &limits);
    s.ask(&chats[0]);
    stop_within(&s, 8000);
    assert_eq!(s.engine.stats().disk_saved, 0);
}

/// What ends the writing of the longer turn.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cut {
    /// There was no time from the start.
    NoTime,
    /// The time is over while the disk stands still.
    TimeOver,
    /// A second signal comes while the disk stands still.
    SecondSignal,
    /// The same, and then the disk goes on.
    GoesOn,
}

/// One turn is on disk and a longer one is being written when the disk stops after `passes` more
/// files and the engine has to end. Returns how many files there were of the longer one.
#[cfg(unix)]
fn cut_off(cut: Cut, passes: usize, first: &[u32], answer: &[u32], second: &[u32]) -> usize {
    let what = format!("{cut:?} after {passes}");
    let dir = Shelved::new(&format!("cut-{cut:?}-{passes}"));
    let s = setup_disk(
        u64::MAX,
        Some(&dir),
        &Limits {
            // The first turn is written at once, the longer one when the engine ends.
            rest: 0,
            ..outliving()
        },
    );
    assert_eq!(s.ask(first).0, answer);
    until(&s, "the first turn is written", |e| e.disk_saved == 1);
    let held = HeldDisk::new(&dir.0, passes);
    let (said, ..) = s.ask(second);
    let engine = std::sync::Arc::new(s);
    let soon = |ms| std::time::Instant::now() + std::time::Duration::from_millis(ms);
    engine.engine.save_until(match cut {
        Cut::NoTime => soon(0),
        _ => soon(600_000),
    });
    let (tx, ended) = std::sync::mpsc::channel();
    let ends = engine.clone();
    std::thread::spawn(move || {
        ends.engine.shutdown();
        let _ = tx.send(());
    });
    let mut files = 0;
    if cut != Cut::NoTime {
        files = held.stands_still();
        // Nobody has allowed it to end, and it is not whole.
        assert!(ended.try_recv().is_err(), "{what}: it ended by itself");
        let left = if cut == Cut::TimeOver { 30 } else { 0 };
        engine.engine.save_until(soon(left));
    }
    if cut == Cut::GoesOn {
        held.release();
    }
    // The disk still hangs. It is waited for a moment, not for ever.
    let in_time = ended.recv_timeout(std::time::Duration::from_secs(60));
    assert!(in_time.is_ok(), "{what}: it does not end");
    let saved = engine.engine.stats().disk_saved;
    let left = if cut == Cut::GoesOn {
        // The thread of the disk may still be at the last file; it has the lock until it ends.
        let lock = std::fs::File::open(dir.0.join("shelf.lock")).unwrap();
        lock.lock().unwrap();
        held.copy(&format!("left-{cut:?}-{passes}"))
    } else {
        assert_eq!(saved, 1, "{what}: only what the disk has said is saved");
        held.copy(&format!("left-{cut:?}-{passes}"))
    };
    let new = records(&left.0);
    let new: Vec<_> = new.iter().filter(|n| !held.before.contains(n)).collect();
    // The head is the last file of a conversation: with it all of it is there, without it nothing.
    let whole = new.iter().any(|n| n.to_string_lossy().starts_with("h-"));
    let next = turn(second, &said, 2, 20);
    let there = after_restart(&left, &next);
    // A short answer is not read again: what is there ends with the prompt, at a group of four.
    let end = if whole { second } else { first }.len();
    println!("{what}: {} files, whole {whole}, {there} there", new.len());
    assert!((end - 4..=end).contains(&there), "{what}: {there} of {end}");
    if cut != Cut::GoesOn {
        // Without time the first file may have got its name before the engine heard of the end.
        let most = files.max(1);
        assert!(new.len() <= most, "{what}: more was written");
        assert!(new.len() >= files, "{what}: something is gone");
        held.release();
    }
    files
}

/// One turn is on disk and a longer one is not: whatever ends the writing of it, and at whatever
/// file, the next start finds the first one, or the second one if its last file was there, never
/// anything in between, and gives the tokens of a cold read.
#[cfg(unix)]
#[test]
fn a_save_that_is_cut_off_leaves_the_state_before_it() {
    let first = text(810, 3000);
    let answer = cold(&first);
    let second = turn(&first, &answer, 1, 1200);
    // How many files the second turn takes: with a disk that does not stop it is whole.
    let dir = Shelved::new("cut-whole");
    let s = setup_disk(u64::MAX, Some(&dir), &outliving());
    s.ask(&first);
    stop_within(&s, 600_000);
    drop(s);
    let before = records(&dir.0);
    let s = setup_disk(u64::MAX, Some(&dir), &outliving());
    let (said, ..) = s.ask(&second);
    stop_within(&s, 600_000);
    assert_eq!(s.engine.stats().disk_saved, 1);
    drop(s);
    let all = records(&dir.0);
    let all = all.iter().filter(|n| !before.contains(n)).count();
    assert!(all > 4, "{all} files");
    assert!(after_restart(&dir, &turn(&second, &said, 2, 20)) >= second.len() - 4);
    let mut cases = vec![(Cut::NoTime, 0)];
    for passes in 0..all {
        cases.extend([Cut::TimeOver, Cut::SecondSignal, Cut::GoesOn].map(|c| (c, passes)));
    }
    let cases = std::sync::Mutex::new(cases);
    let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
    std::thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                loop {
                    let Some((cut, passes)) = cases.lock().unwrap().pop() else {
                        break;
                    };
                    let files = cut_off(cut, passes, &first, &answer, &second);
                    seen.lock().unwrap().insert(files);
                }
            });
        }
    });
    let seen = seen.into_inner().unwrap();
    println!("cut off after {seen:?} of {all} files");
    assert!(seen.contains(&0) && seen.contains(&1) && seen.contains(&all));
}

/// The process is killed while a longer turn is written, at every one of its files: the next start
/// finds the turn before, or the longer one if its last file was there.
#[cfg(unix)]
#[test]
fn a_kill_while_saving_leaves_what_was_whole() {
    let (first, name) = (text(820, 3000), "a_kill_while_saving_leaves_what_was_whole");
    let second = turn(&first, &cold(&first), 1, 1200);
    if let Some(dir) = std::env::var_os("MOE_TEST_KILLED") {
        let dir = std::mem::ManuallyDrop::new(Shelved(dir.into()));
        let passes = std::env::var("MOE_TEST_KILLED_AFTER").unwrap();
        let limits = Limits {
            rest: 0,
            ..outliving()
        };
        let s = setup_disk(u64::MAX, Some(&dir), &limits);
        s.ask(&first);
        until(&s, "the first turn is written", |e| e.disk_saved == 1);
        let held = HeldDisk::new(&dir.0, passes.parse().unwrap());
        s.ask(&second);
        s.engine
            .save_until(std::time::Instant::now() + std::time::Duration::from_secs(600));
        held.stands_still();
        let files = held.new_files().join(" ");
        let said = dir.0.with_extension("said");
        std::fs::write(&said, files).unwrap();
        std::fs::rename(&said, dir.0.with_extension("stands")).unwrap();
        // Until it is killed.
        s.engine.shutdown();
        return;
    }
    let mut whole = 0;
    for passes in 0..7 {
        let dir = Shelved::new(&format!("killed-{passes}"));
        let stands = dir.0.with_extension("stands");
        let _ = std::fs::remove_file(&stands);
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture"])
            .env("MOE_TEST_KILLED", &dir.0)
            .env("MOE_TEST_KILLED_AFTER", passes.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let begun = std::time::Instant::now();
        while !stands.exists() {
            assert!(begun.elapsed().as_secs() < 120, "the child does not begin");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        child.kill().unwrap();
        child.wait().unwrap();
        let files = std::fs::read_to_string(&stands).unwrap();
        let _ = std::fs::remove_file(&stands);
        let _ = std::fs::remove_file(dir.0.join("written-today"));
        let is_whole = files.contains("h-");
        let there = after_restart(&dir, &turn(&second, &cold(&second), 2, 20));
        let end = if is_whole { &second } else { &first }.len();
        assert!(
            (end - 4..=end).contains(&there),
            "{there} of {end} after {files}"
        );
        whole += u32::from(is_whole);
    }
    println!("{whole} of 7 were whole");
    assert!((1..7).contains(&whole), "{whole}");
}

/// Answers go on after the signal as before; conversations beside them are written meanwhile, and
/// that of an answer that is cut off as far as it can be gone on with.
#[test]
fn conversations_are_written_beside_the_last_answers() {
    let dir = Shelved::new("stop-beside");
    let limits = Limits {
        users: 2,
        ..outliving()
    };
    // On a stage: a slow disk would not be done before the answer is.
    let mut p = play_disk(u64::MAX, &dir, &limits);
    let (idle, busy) = (text(830, 3000), text(831, 3000));
    let answer = p.answer(&idle, 24);
    let long = begin(&p.s, &busy, |r| r.max_tokens = 40_000);
    p.until("it writes", |_| {
        matches!(long.try_recv(), Ok(Event::Token { .. }))
    });
    let end = p.stage.now() + std::time::Duration::from_secs(600);
    p.s.engine.save_until(end);
    p.until("the idle one is written", |p| p.stats().disk_saved == 1);
    let stats = p.stats();
    assert_eq!((stats.active, stats.failed), (1, 0), "the answer goes on");
    p.s.engine.ask_to_stop();
    // From here on it runs freely.
    drop(p);
    let (_, summary) = long.collect().unwrap();
    assert!(matches!(summary.finish, Finish::Error(_)));
    assert!(after_restart(&dir, &turn(&idle, &answer, 1, 20)) >= 2900);
    let mut again = busy;
    again.extend(text(832, 20));
    assert!(after_restart(&dir, &again) >= 2900);
}

/// While one is served, the request somebody waits for passes the one that came before it.
#[test]
fn an_urgent_request_passes_others_that_wait() {
    for (priority, order) in [(Priority::Off, [0, 1]), (Priority::Asked, [1, 0])] {
        let s = setup_turns(true, |c| {
            c.max_active = 1;
            c.priority = priority;
        });
        let served = begin(&s, &text(850, 600), |r| r.max_tokens = 40_000);
        while !matches!(served.recv(), Some(Event::Token { .. })) {}
        let (first, urgent) = (text(851, 700), text(852, 800));
        let answers = [
            begin(&s, &first, |_| {}),
            begin(&s, &urgent, |r| r.urgent = true),
        ];
        until(&s, "both wait", |e| e.queued == 2);
        drop(served);
        for (answer, prompt) in answers.into_iter().zip([&first, &urgent]) {
            assert_eq!(answer.collect().unwrap().0, cold(prompt));
        }
        assert_eq!(s.order_of(&[&first, &urgent]), order, "{priority:?}");
    }
}

/// Beside an answer the free memory and the bytes of idle conversations are looked at now and
/// then, not in every pass, with a disk as without one.
#[test]
fn passes_do_not_count_what_has_not_changed() {
    let mut asked = Vec::new();
    for disk in [false, true] {
        let dir = Shelved::new(&format!("counts-{disk}"));
        let s = setup_disk(u64::MAX, disk.then_some(&dir), &outliving());
        for c in 0..3 {
            s.ask(&text(860 + c, 2000));
        }
        // From the beginning: when this thread hears of the first token, many more may be written.
        let count = |c: &AtomicU64| c.swap(0, Relaxed);
        count(&s.counters.left);
        count(&s.counters.sizes);
        let begun = std::time::Instant::now();
        let answer = begin(&s, &text(870, 600), |r| r.max_tokens = 6000);
        assert_eq!(answer.collect().unwrap().1.completion_tokens, 6000);
        let looks = begun.elapsed().as_millis() as u64 / 250 + 2;
        let (left, sizes) = (count(&s.counters.left), count(&s.counters.sizes));
        println!("disk {disk}: free memory {left}, sizes {sizes}, {looks} looks");
        // Three idle ones each time, and all four when the answer ends.
        assert!(sizes <= 3 * looks + 40, "{sizes}");
        asked.push((left, looks));
    }
    let [(without, _), (with, looks)] = asked[..] else {
        unreachable!()
    };
    assert!(
        with <= without + looks + 40,
        "{with} with a disk, {without} without"
    );
}

/// The answer was read again and is to be written, and before the disk has said what it lacks
/// another text takes its place and ends at the same length. What is on disk under the name of the
/// first text has to be the first text, also for the next start.
#[test]
fn a_text_that_was_replaced_is_not_written_under_the_old_name() {
    // With four lengths one after the other, one ends where the first text did.
    for n in 97..101 {
        let dir = Shelved::new(&format!("replaced-{n}"));
        let limits = Limits {
            rest: 0,
            chunk: 4096,
            ..outliving()
        };
        let mut p = play_disk(u64::MAX, &dir, &limits);
        let first = text(901, 500);
        p.stage.let_disk(0);
        let answer = p.answer(&first, 100);
        p.until("it is read again, and the disk is asked", |p| {
            p.stats().settled_tokens > 50 && p.stage.disk_owes() > 0
        });
        let mut second = first.clone();
        second.extend(text(902, n));
        let before = p.stats();
        let other = begin(&p.s, &second, |r| r.max_tokens = 1);
        // Read, answered and done between two looks at the disk, which still owes its answer.
        p.round();
        let after = p.stats();
        assert_eq!(after.completed, before.completed + 1);
        assert_eq!(after.rollbacks, before.rollbacks + 1);
        assert!(p.stage.disk_owes() > 0 && after.disk_saved == 0);
        assert_eq!(p.rest_of(&other, "the second one"), cold(&second)[..1]);
        p.stage.let_disk(u64::MAX);
        p.until("the second one is written", |p| {
            p.stats().disk_saved > 0 && p.stage.disk_owes() == 0
        });
        for _ in 0..1000 {
            p.round();
        }
        drop(p);
        let mut whole = first.clone();
        whole.extend(&answer);
        whole.push(INST);
        whole.extend(text(903, 20));
        after_restart(&dir, &whole);
        second.extend(cold(&second)[..1].iter());
        second.extend(text(904, 20));
        after_restart(&dir, &second);
    }
}

/// The tokens of an answer that has to come within `seconds`. An engine that never answers would
/// not end either, so it is left behind before the test fails.
fn answered(s: Setup, answer: Generation, seconds: u64, what: &str) -> (Setup, Vec<u32>) {
    let (s, (tokens, _)) = whole(s, answer, seconds, what);
    (s, tokens)
}

fn ended(s: Setup, answer: Generation, seconds: u64, what: &str) -> (Setup, moe_engine::Summary) {
    let (s, (_, end)) = whole(s, answer, seconds, what);
    (s, end)
}

fn whole(
    s: Setup,
    answer: Generation,
    seconds: u64,
    what: &str,
) -> (Setup, (Vec<u32>, moe_engine::Summary)) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(answer.collect()));
    match rx.recv_timeout(std::time::Duration::from_secs(seconds)) {
        Ok(all) => (s, all.unwrap()),
        Err(_) => {
            let e = s.engine.stats();
            std::mem::forget(s);
            panic!(
                "{what}: waits for ever, {} active, {} queued, {} held, {} copies",
                e.active, e.queued, e.held, e.forks
            );
        }
    }
}

/// A request waits until an idle conversation is written, and in the same round the machine needs
/// memory at once, so that conversation is closed without being written. The request goes on.
#[test]
fn whoever_waits_for_a_conversation_goes_on_when_it_is_closed() {
    let dir = Shelved::new("closed");
    let limits = Limits {
        chunk: 4096,
        ..outliving()
    };
    let mut p = play_disk(6250, &dir, &limits);
    for seed in 1..=5 {
        p.answer(&text(910 + seed, 1000), 10);
    }
    p.stage.let_disk(0);
    // Too short to be looked for on the disk; its answer needs the memory of one of them.
    let short = text(920, 250);
    let answer = begin(&p.s, &short, |r| r.max_tokens = 1500);
    let before = p.stats();
    p.s.counters.short.store(2, Relaxed);
    p.round();
    p.s.counters.short.store(0, Relaxed);
    let after = p.stats();
    assert_eq!((after.active, after.queued), (0, 1), "it waits");
    assert_eq!(after.room_evictions, before.room_evictions + 1);
    assert_eq!(after.disk_saved, before.disk_saved);
    let tokens = p.rest_of(&answer, "the one that waits");
    assert_eq!(tokens[..24], cold(&short));
}

/// Requests with a common beginning get a copy of it. One that then has to wait for memory leaves
/// no copy behind: it would hold memory, be the next to go, and be made again for ever.
#[test]
fn a_copy_does_not_stay_when_its_request_waits() {
    let dir = Shelved::new("copies");
    let limits = Limits {
        chunk: 2048,
        ..outliving()
    };
    let mut s = setup_disk(9000, Some(&dir), &limits);
    let system = text(930, 1500);
    for (seed, n) in [
        (931, 2000),
        (932, 2000),
        (933, 2000),
        (934, 2500),
        (935, 3000),
    ] {
        let prompt = chat(&system, seed, n);
        let answer = begin(&s, &prompt, |_| {});
        let tokens;
        (s, tokens) = answered(s, answer, 20, &format!("chat {seed}"));
        assert_eq!(tokens, cold(&prompt));
    }
    let e = s.engine.stats();
    assert!(e.forks < 20, "{} copies", e.forks);
    assert!(e.held <= 5, "{} conversations", e.held);
}

/// Two prompts read in one go with an idle conversation that has to be written first: memory for
/// all of them is made before the reading, and what was read is kept.
#[cfg(unix)]
#[test]
fn prompts_read_together_wait_for_memory_before_and_not_after() {
    let mut fresh = 0;
    for n in 0..8 {
        let dir = Shelved::new(&format!("together-{n}"));
        let limits = Limits {
            users: 2,
            chunk: 4096,
            join: 2,
            ..outliving()
        };
        // Enough for both and their answers, and less than another part of the same length. Too
        // short to be looked for on the disk, which would let them come one after the other.
        let mut s = setup_disk(3580 + 40 * n, Some(&dir), &limits);
        let slow = SlowDisk::new(&dir.0, 60);
        s.ask(&text(940, 2500));
        let prompts = [text(941, 500), text(942, 510)];
        let before = s.engine.stats();
        let running = [0, 1].map(|i| begin(&s, &prompts[i], |_| {}));
        for (answer, prompt) in running.into_iter().zip(&prompts) {
            let tokens;
            (s, tokens) = answered(s, answer, 20, &format!("room {n}"));
            assert_eq!(tokens, cold(prompt), "room {n}");
        }
        let after = s.engine.stats();
        assert_eq!(after.failed, 0);
        assert_eq!(
            after.prefill_rows - before.prefill_rows,
            499 + 509,
            "room {n}"
        );
        fresh += u32::from(after.joint_reads > before.joint_reads);
        drop(slow);
    }
    println!("{fresh} of 8 read together");
    assert!(fresh > 2);
}

/// A request in the background was broken off while it was read and holds memory. One that does
/// not fit beside it is not refused: the background gives way and begins again later.
#[test]
fn the_background_gives_its_memory_to_a_request_that_needs_it() {
    let limits = Limits {
        chunk: 256,
        background: true,
        ..Limits::default()
    };
    let s = setup_disk(8000, None, &limits);
    s.counters.slow.store(3, Relaxed);
    let (long, other) = (text(950, 6000), text(951, 5000));
    let behind = begin(&s, &long, |r| r.background = true);
    while s.counters.prompt_rows.load(Relaxed) < 4500 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let first = begin(&s, &other, |_| {});
    let (s, tokens) = answered(s, first, 20, "the request");
    assert_eq!(tokens, cold(&other));
    let (_s, tokens) = answered(s, behind, 20, "the background");
    assert_eq!(tokens, cold(&long));
}

/// An answer in the background needs the memory of an idle conversation, which is written to disk
/// first. It waits for that like any other answer, and is then written to its end.
#[cfg(unix)]
#[test]
fn an_answer_in_the_background_is_not_cut_off_when_there_is_memory() {
    for n in 0..6 {
        let dir = Shelved::new(&format!("background-{n}"));
        let limits = Limits {
            background: true,
            pieces: true,
            ..outliving()
        };
        let s = setup_disk(3300, Some(&dir), &limits);
        let slow = SlowDisk::new(&dir.0, 100 + 60 * n);
        s.ask(&text(960, 800));
        let long = text(961 + n, 500);
        let behind = begin(&s, &long, |r| {
            r.background = true;
            r.max_tokens = 2600;
        });
        let (s, end) = ended(s, behind, 20, &format!("round {n}"));
        assert_eq!(end.finish, Finish::Length, "round {n}");
        assert_eq!(end.completion_tokens, 2600, "round {n}");
        assert_eq!(s.engine.stats().room_stops, 0);
        drop(slow);
    }
}

/// The conversation of a request is on disk and needs the memory of an answer in the background,
/// which pauses because of that request. They do not wait for each other: the answer gives way
/// and is computed again later.
#[test]
fn the_background_gives_its_memory_to_a_conversation_from_disk() {
    for n in 0..4 {
        let dir = Shelved::new(&format!("from-disk-{n}"));
        let limits = Limits {
            background: true,
            pieces: true,
            ..Limits::default()
        };
        let s = setup_disk(3300, Some(&dir), &limits);
        let first = text(980 + n, 800);
        let (said, ..) = s.ask(&first);
        until(&s, "it is written", |e| e.disk_saved == 1);
        let long = text(985 + n, 600);
        let behind = begin(&s, &long, |r| {
            r.background = true;
            r.max_tokens = 2500;
        });
        let mut written = 0;
        while written < 1800 + 100 * n {
            written += u64::from(matches!(behind.recv(), Some(Event::Token { .. })));
        }
        let next = turn(&first, &said, n, 20);
        let answer = begin(&s, &next, |_| {});
        let (s, tokens) = answered(s, answer, 10, &format!("round {n}"));
        assert_eq!(tokens, cold(&next));
        let (s, end) = ended(s, behind, 20, "the background");
        assert_eq!(end.completion_tokens, 2500, "round {n}");
        assert!(s.engine.stats().disk_fetched >= 1, "round {n}");
    }
}

/// Whoever waits for the disk hears that it is not forgotten, like everybody who waits: also the
/// one whose conversation is being fetched, and also if it is the only one.
#[cfg(unix)]
#[test]
fn who_waits_for_the_disk_gets_a_sign_of_life() {
    let dir = Shelved::new("sign");
    let limits = Limits {
        tell: 50,
        ..Limits::default()
    };
    let s = setup_disk(u64::MAX, Some(&dir), &limits);
    let first = text(990, 3000);
    let (said, ..) = s.ask(&first);
    s.ask(&text(991, 600));
    until(&s, "both are written", |e| e.disk_saved == 2);
    s.counters.short.store(1, Relaxed);
    // The other one may go too before this thread says that it is enough.
    until(&s, "the first one goes", |e| e.room_evictions >= 1);
    s.counters.short.store(0, Relaxed);
    let pipes = Pipes::instead_of(dir.records("p-"));
    let request = moe_server::GenerateRequest {
        model: s.engine.config().model_id.clone(),
        prompt: turn(&first, &said, 1, 20),
        sampling: moe_server::SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(5),
            max_tokens: 24,
            stop: Vec::new(),
        },
        conversation: None,
        logprobs: None,
        grammar: None,
        prediction: Vec::new(),
        copy_texts: Vec::new(),
        opening: None,
        draft: None,
        pass_rule: None,
        background: false,
        urgent: false,
        pictures: Vec::new(),
        mask: None,
    };
    let mut stream = moe_server::Engine::generate(&s.engine, request).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let mut pipes = Some(pipes);
    let (mut signs, mut tokens) = (0, 0);
    runtime.block_on(async {
        loop {
            let next = tokio::time::timeout(std::time::Duration::from_secs(30), stream.next());
            match next.await.expect("silent for 30 seconds") {
                Some(moe_server::Event::Waiting) => signs += 1,
                Some(moe_server::Event::Token { .. }) => tokens += 1,
                Some(_) => {}
                None => break,
            }
            if signs == 5 {
                // The disk goes on; what it gives is damaged, so the prompt is read.
                pipes.take();
            }
        }
    });
    assert!(signs >= 5, "{signs}");
    assert_eq!(tokens, 24);
}

/// Reading an answer again is for when nobody waits. A request whose conversation is on disk does,
/// although it stands in another queue.
#[test]
fn who_waits_for_the_disk_does_not_wait_for_an_answer_to_be_read_again() {
    let dir = Shelved::new("beside-settling");
    let limits = Limits {
        rest: 0,
        chunk: 64,
        ..outliving()
    };
    let first = text(990, 800);
    let mut p = play_disk(u64::MAX, &dir, &limits);
    let said = p.answer(&first, 24);
    p.until("it is written", |p| p.stats().disk_saved == 1);
    drop(p);
    let mut p = play_disk(u64::MAX, &dir, &limits);
    let long = begin(&p.s, &text(991, 600), |r| r.max_tokens = 2000);
    p.until("it is there", |p| p.stats().active == 1);
    // It asks while the other one writes, and that one is read again right after its end.
    let next = turn(&first, &said, 1, 20);
    let answer = begin(&p.s, &next, |_| {});
    p.round();
    assert_eq!((p.stats().active, p.stats().queued), (1, 1));
    assert_eq!(p.rest_of(&long, "the one that writes").len(), 2000);
    assert_eq!(p.rest_of(&answer, "the one from disk"), cold(&next));
    let stats = p.stats();
    assert_eq!((stats.disk_fetched, stats.settled_tokens), (1, 0));
}

/// A request waits for its conversation from disk and its client leaves: nothing is fetched for
/// it, and no idle conversation goes for it. Another request that waits gets what it waits for.
#[test]
fn nothing_is_fetched_for_a_client_that_left() {
    let (one, other) = (text(995, 3000), text(996, 2000));
    let dir = Shelved::new("nobody");
    let saves = Limits {
        rest: 0,
        ..outliving()
    };
    let mut p = play_disk(u64::MAX, &dir, &saves);
    let said = [&one, &other].map(|t| p.answer(t, 24));
    p.until("they are written", |p| p.stats().disk_saved == 2);
    drop(p);
    let next = turn(&one, &said[0], 1, 20);
    let behind = turn(&other, &said[1], 2, 20);
    // Orders the disk still takes: the question, and then the pages. In the little room idle
    // conversations have to be written and go before the pages are asked for.
    let mut seed = 10_000;
    for (case, room, orders, second) in [
        ("asked", 6250, 0, None),
        ("found, no room yet", 6250, 1, None),
        ("on its way", u64::MAX, 1, None),
        ("another asks the same", u64::MAX, 1, Some(&next)),
        ("another one behind", u64::MAX, 1, Some(&behind)),
        (
            "the long one behind, the disk hangs",
            u64::MAX,
            1,
            Some(&next),
        ),
    ] {
        let limits = Limits {
            silence: 5000,
            ..outliving()
        };
        let hangs = case.ends_with("hangs");
        let first = if hangs { &behind } else { &next };
        let mut p = play_disk(room, &dir, &limits);
        for _ in 0..5 {
            // Not those of the case before: they may be on disk.
            seed += 1;
            p.answer(&text(seed, 1000), 10);
        }
        assert_eq!((p.stats().held, p.stats().room_evictions), (5, 0), "{case}");
        let rows = p.s.counters.prompt_rows.load(Relaxed);
        p.stage.let_disk(orders);
        let leaves = begin(&p.s, first, |_| {});
        for _ in 0..10 {
            p.round();
        }
        let e = p.stats();
        assert_eq!(
            (e.active, e.queued, p.stage.disk_owes()),
            (0, 1, 1),
            "{case}"
        );
        let answer = second.map(|prompt| begin(&p.s, prompt, |_| {}));
        p.round();
        drop(leaves);
        // One round may end before the worker looks at the disk.
        p.round();
        p.round();
        if !hangs {
            p.stage.let_disk(u64::MAX);
        }
        let from = p.stage.time();
        if let (Some(prompt), Some(answer)) = (second, &answer) {
            assert_eq!(p.rest_of(answer, case), cold(prompt), "{case}");
        }
        let took = (p.stage.time() - from).as_secs_f64();
        for _ in 0..100 {
            p.round();
        }
        let e = p.stats();
        let rows = p.s.counters.prompt_rows.load(Relaxed) - rows;
        println!("{case}: {rows} rows, {took:.1} s");
        assert_eq!((e.active, e.queued, e.cancelled, e.failed), (0, 0, 1, 0));
        assert_eq!((e.room_evictions, e.disk_errors), (0, 0), "{case}");
        // One conversation came if somebody was there for it, and is not read again.
        let came = second.is_some() && !hangs;
        assert_eq!(e.disk_fetched, u64::from(came), "{case}");
        assert_eq!(rows > 512, hangs, "{case}: {rows}");
        assert_eq!(e.held, 5 + u64::from(second.is_some()), "{case}");
        assert_eq!(
            e.disk_fetch_left,
            u64::from(second != Some(first)),
            "{case}"
        );
        // Whoever waits behind it on a disk that hangs reads after a while.
        assert_eq!(e.disk_fetch_slow, u64::from(hangs), "{case}");
        assert!(
            if hangs {
                (4.0..7.0).contains(&took)
            } else {
                took < 5.0
            },
            "{case}: {took}"
        );
        if hangs {
            // It comes to itself, one answer at a time. Who asks then gets the answer to that.
            p.stage.let_disk(1);
            for _ in 0..3 {
                p.round();
            }
            let answer = begin(&p.s, first, |_| {});
            for _ in 0..3 {
                p.round();
            }
            p.stage.let_disk(1);
            for _ in 0..3 {
                p.round();
            }
            p.stage.let_disk(u64::MAX);
            assert_eq!(p.rest_of(&answer, case), cold(first), "{case}");
            let e = p.stats();
            assert_eq!((e.disk_fetched, e.disk_errors), (1, 0), "{case}");
            assert!(e.disk_fetched_tokens >= 1900, "{case}: {e:?}");
        }
    }
}

/// Nothing is shared between cache keys ([`EngineConfig::separate_keys`]).
fn setup_separate(held: usize, exact_reuse: Option<ExactReuse>, max_parked_bytes: u64) -> Setup {
    let counters = Arc::new(Counters::default());
    let engine = Engine::start(
        Rounding::new(counters.clone(), (held + 1).max(3), CAPACITY.max(8 * held)),
        EngineConfig {
            draft: Policy::Off,
            prefill_chunk: 10_240,
            context_length: 49_152,
            max_active: 1,
            max_held: held,
            exact_reuse,
            max_parked_bytes,
            separate_keys: true,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    Setup { engine, counters }
}

impl Setup {
    /// The answer, the reused and the computed prompt tokens of a request under `key`.
    fn ask_as(&self, key: Option<u64>, prompt: &[u32]) -> (Vec<u32>, usize, u64) {
        self.ask_with(prompt, |r| r.cache_key = key)
    }

    fn ask_with(&self, prompt: &[u32], more: impl FnOnce(&mut Request)) -> (Vec<u32>, usize, u64) {
        let before = self.counters.prompt_rows.load(Relaxed);
        let (tokens, summary) = begin(self, prompt, more).collect().unwrap();
        assert_eq!(summary.finish, Finish::Length);
        let rows = self.counters.prompt_rows.load(Relaxed) - before;
        (tokens, summary.cached_tokens as usize, rows)
    }
}

/// Whoever sends the prompt of another key learns nothing: no token is reused and all of them are
/// computed. Each key goes on with its own.
#[test]
fn separate_keys_find_nothing_of_each_other() {
    let prompt = chat(&text(900, 6000), 901, 200);
    let all = prompt.len() as u64 - 1;
    let right = cold(&prompt);
    for (exact_reuse, parked) in [(Some(exact()), 0), (Some(exact()), 1 << 30), (None, 0)] {
        let rounds = exact_reuse.is_some();
        // Room for all: a turn may be a copy.
        let s = setup_separate(8, exact_reuse, parked);
        for key in [1, 2, 3] {
            let (tokens, cached, rows) = s.ask_as(Some(key), &prompt);
            assert_eq!((cached, rows), (0, all), "key {key} saw another one");
            assert_eq!(tokens, right);
        }
        for key in [2, 1, 3] {
            let (tokens, cached, _) = s.ask_as(Some(key), &prompt);
            assert!(cached >= 6000, "key {key} lost its own: {cached}");
            assert!(!rounds || tokens == right);
        }
        assert_eq!(s.engine.stats().fork_errors, 0);
    }
}

/// Without a key nothing is reused, not even what came without a key before, and nothing stays.
#[test]
fn a_request_without_a_key_reuses_nothing_and_leaves_nothing() {
    let prompt = chat(&text(910, 3000), 911, 100);
    let s = setup_separate(4, Some(exact()), 1 << 30);
    for key in [None, None, Some(1), None] {
        let (tokens, cached, rows) = s.ask_as(key, &prompt);
        assert_eq!((cached, rows), (0, prompt.len() as u64 - 1), "{key:?}");
        assert_eq!(tokens, cold(&prompt));
    }
    assert_eq!(s.engine.stats().held, 1);
}

/// A beginning of the operator is there for every key and is never taken over or changed; what a
/// key adds to it stays its own.
#[test]
fn a_common_beginning_is_shared_and_stays_common() {
    let system = text(920, 6000);
    for parked in [0, 1 << 30] {
        let s = setup_separate(6, Some(exact()), parked);
        s.ask_with(&chat(&system, 921, 1), |r| r.common = true);
        for key in [1, 2, 3] {
            let prompt = chat(&system, 930, 300);
            let (tokens, cached, _) = s.ask_as(Some(key), &prompt);
            assert_eq!(cached, 6000, "key {key}");
            assert_eq!(tokens, cold(&prompt));
            assert!(s.ask_as(Some(key), &prompt).1 > 6200);
        }
        // The operator's own prompts do not see what the keys have added either.
        let (_, cached, _) = s.ask_with(&chat(&system, 930, 300), |r| r.common = true);
        assert_eq!(cached, 6000);
    }
}

/// The same in host memory: one place on the device, so that all but the last one are parked.
#[test]
fn separate_keys_find_nothing_of_each_other_in_host_memory() {
    let prompt = chat(&text(940, 3000), 941, 100);
    let other = chat(&text(942, 3000), 943, 100);
    let s = setup_separate(1, Some(exact()), 1 << 30);
    s.ask_as(Some(1), &prompt);
    s.ask_as(Some(2), &other);
    s.ask_as(Some(2), &chat(&text(944, 3000), 945, 100));
    assert!(s.engine.stats().parks >= 1);
    assert_eq!(s.ask_as(Some(3), &prompt).1, 0);
    // The one of key 3 goes there too and replaces nothing.
    s.ask_as(Some(2), &chat(&text(946, 3000), 947, 100));
    for key in [1, 3] {
        assert!(s.ask_as(Some(key), &prompt).1 >= 3000, "key {key}");
    }
    assert_eq!(s.ask_as(Some(4), &prompt).1, 0);
}

/// And on disk. What another key holds in memory does not keep a request from its own files.
#[test]
fn separate_keys_find_nothing_of_each_other_on_disk() {
    let dir = Shelved::new("separate");
    let limits = Limits {
        separate: true,
        ..Limits::default()
    };
    let s = setup_disk(6000, Some(&dir), &limits);
    let prompt = chat(&text(950, 3000), 951, 100);
    let right = cold(&prompt);
    let away = |seed: u64| {
        for i in 0..2 {
            let filler = chat(&text(seed + i, 3000), i, 100);
            assert_eq!(s.ask_as(Some(9), &filler).1, 0);
        }
    };
    s.ask_as(Some(1), &prompt);
    away(960);
    let (tokens, cached, _) = s.ask_as(Some(2), &prompt);
    assert_eq!((tokens, cached), (right.clone(), 0));
    assert_eq!(s.engine.stats().disk_fetched, 0);
    // Key 2 has it in memory now, key 1 only on disk.
    let (tokens, cached, _) = s.ask_as(Some(1), &prompt);
    assert_eq!(tokens, right);
    assert!(cached >= 3000, "key 1 did not find its own: {cached}");
    assert_eq!(s.engine.stats().disk_fetched, 1);
    away(970);
    assert_eq!(s.ask_as(Some(3), &prompt).1, 0);
    assert_eq!(s.ask_as(None, &prompt).1, 0);
}

/// The numbers of the places of a picture are the same for everybody, and so are its vectors.
#[test]
fn separate_keys_do_not_go_with_pictures() {
    let started = Engine::start(
        Rounding::new(Arc::new(Counters::default()), 3, CAPACITY),
        EngineConfig {
            separate_keys: true,
            pictures: true,
            ..EngineConfig::default()
        },
    );
    assert!(started.is_err());
}

/// Whatever another key asks, a key sees the same as if it were alone: the reused tokens of every
/// request are equal, also of those that part from earlier ones at any place, so that the points
/// a prompt leaves for later do not follow a stranger's text either.
#[test]
fn a_key_sees_the_same_with_and_without_others() {
    let base = text(980, 3000);
    let prompts: Vec<Vec<u32>> = (0..24u64)
        .map(|i| {
            let mut p = base[..500 + (mix(981, i) % 2400) as usize].to_vec();
            p.extend(text(990 + i, 150));
            p
        })
        .collect();
    for (exact_reuse, held) in [(Some(exact()), 100), (None, 100)] {
        let seen = |others: bool| -> Vec<usize> {
            let s = setup_separate(held, exact_reuse.clone(), 0);
            let ask = |i: usize| {
                if others {
                    // What comes next, and something that goes on from it.
                    s.ask_as(Some(1), &prompts[i]);
                    s.ask_as(Some(1), &turn(&prompts[i], &[7; 9], i as u64, 90));
                }
                s.ask_as(Some(2), &prompts[i]).1
            };
            (0..prompts.len()).map(ask).collect()
        };
        let alone = seen(false);
        assert_eq!(seen(true), alone);
        assert!(alone.iter().filter(|c| **c > 0).count() > 8, "{alone:?}");
    }
}

/// Three chats of 8,000 tokens with memory for two and a half. The first one is on disk only, the
/// last one writes a long answer, and the next turn of the first one waits.
struct Ahead {
    p: Played,
    chats: Vec<Vec<u32>>,
    long: Generation,
    next: Generation,
}

/// Tokens of the long answer.
const LONG_ANSWER: u32 = 600;

fn one_waits_for_the_disk(dir: &Shelved, room: u64, limits: &Limits) -> Ahead {
    one_waits_behind(LONG_ANSWER, dir, room, limits)
}

fn one_waits_behind(max: u32, dir: &Shelved, room: u64, limits: &Limits) -> Ahead {
    let mut p = play_disk(room, dir, limits);
    let mut chats: Vec<Vec<u32>> = (0..3).map(|c| text(1200 + c, 8000)).collect();
    for (c, chat) in chats.iter_mut().enumerate() {
        let answer = p.answer(chat, 24);
        *chat = turn(chat, &answer, 1300 + c as u64, 20);
        p.until("it is written", |p| p.stats().disk_saved == c as u64 + 1);
    }
    assert_eq!((p.stats().held, p.stats().disk_fetched), (2, 0));
    let long = begin(&p.s, &chats[2], |r| r.max_tokens = max);
    p.until("the long answer begins", |p| p.stats().active == 1);
    let next = begin(&p.s, &chats[0], |r| r.max_tokens = 24);
    Ahead {
        p,
        chats,
        long,
        next,
    }
}

fn cold_long(prompt: &[u32], max: u32) -> Vec<u32> {
    let s = setup(0, Some(exact()), 0);
    let answer = begin(&s, prompt, |r| r.max_tokens = max);
    answer.collect().unwrap().0
}

/// The conversation of the one that waits is here before the answer that runs has ended, and only
/// with the switch.
#[test]
fn the_next_conversation_is_fetched_while_an_answer_is_written() {
    for ahead in [true, false] {
        let dir = Shelved::new(&format!("ahead-{ahead}"));
        let limits = Limits {
            ahead,
            ..Limits::default()
        };
        let Ahead {
            mut p,
            chats,
            long,
            next,
        } = one_waits_for_the_disk(&dir, 20_000, &limits);
        p.until("it is fetched", |p| p.stats().disk_fetched == 1);
        assert_eq!(p.stats().completed, if ahead { 3 } else { 4 }, "{ahead}");
        let got = p.rest_of(&long, "the long one");
        assert_eq!(got, cold_long(&chats[2], LONG_ANSWER));
        assert_eq!(p.rest_of(&next, "the next one"), cold(&chats[0]));
        let stats = p.stats();
        assert_eq!((stats.disk_fetched, stats.read_again_tokens), (1, 0));
        assert_eq!((stats.failed, stats.disk_errors), (0, 0));
    }
}

/// Other programs take the memory of what was fetched before its turn came: it comes from disk once
/// more and is not read again.
#[test]
fn what_was_fetched_too_early_is_fetched_again() {
    let dir = Shelved::new("ahead-lost");
    let limits = Limits {
        ahead: true,
        ..Limits::default()
    };
    let Ahead {
        mut p,
        chats,
        long,
        next,
    } = one_waits_for_the_disk(&dir, 20_000, &limits);
    p.until("it is fetched", |p| p.stats().disk_fetched_ahead == 1);
    p.s.counters.short.store(1, Relaxed);
    p.until("it goes again", |p| p.stats().held == 0);
    p.s.counters.short.store(0, Relaxed);
    assert_eq!((p.stats().active, p.stats().completed), (1, 3));
    let got = p.rest_of(&long, "the long one");
    assert_eq!(got, cold_long(&chats[2], LONG_ANSWER));
    assert_eq!(p.rest_of(&next, "the next one"), cold(&chats[0]));
    let stats = p.stats();
    assert_eq!((stats.disk_fetched, stats.read_again_tokens), (2, 0));
}

/// Nobody takes the place of the one whose conversation is on its way, however soon the other one
/// could begin.
#[test]
fn the_one_that_is_fetched_keeps_its_turn() {
    let dir = Shelved::new("ahead-order");
    let limits = Limits {
        ahead: true,
        ..Limits::default()
    };
    let Ahead {
        mut p,
        chats,
        long,
        next,
    } = one_waits_for_the_disk(&dir, 20_000, &limits);
    // It is looked for, and the disk takes its time.
    p.stage.let_disk(0);
    p.rest_of(&long, "the long one");
    let short = text(1400, 300);
    let last = begin(&p.s, &short, |r| r.max_tokens = 24);
    for _ in 0..200 {
        p.round();
    }
    assert_eq!((p.stats().active, p.stats().completed), (0, 4));
    assert!(last.try_recv().is_err(), "it has not begun");
    p.stage.let_disk(u64::MAX);
    assert_eq!(p.rest_of(&next, "the next one"), cold(&chats[0]));
    assert_eq!(p.stats().completed, 5, "the last one is not done yet");
    assert_eq!(p.rest_of(&last, "the last one"), cold(&short));
    assert_eq!(p.stats().read_again_tokens, 0);
}

/// There is room for both as far as the running answer was promised some, but not for all it may
/// still write: nothing is fetched that would have to go again.
#[test]
fn nothing_is_fetched_ahead_without_room_for_it() {
    let dir = Shelved::new("ahead-room");
    let limits = Limits {
        ahead: true,
        pieces: true,
        ..Limits::default()
    };
    let Ahead {
        mut p,
        chats,
        long,
        next,
    } = one_waits_behind(3000, &dir, 18_000, &limits);
    let got = p.rest_of(&long, "the long one");
    assert_eq!(got, cold_long(&chats[2], 3000));
    let stats = p.stats();
    assert_eq!((stats.disk_fetched_ahead, stats.room_pauses), (0, 0));
    assert_eq!(p.rest_of(&next, "the next one"), cold(&chats[0]));
    assert_eq!(
        (p.stats().disk_fetched, p.stats().read_again_tokens),
        (1, 0)
    );
}

/// A conversation was found on disk and waits for memory longer than a disk may be silent. That is
/// not the fault of the disk: it is asked then and waited for. The answer before is too short to be
/// written, so the disk has nothing to say meanwhile.
#[test]
fn waiting_for_memory_is_not_the_silence_of_the_disk() {
    let dir = Shelved::new("silence");
    let limits = Limits {
        users: 2,
        ..Limits::default()
    };
    let mut p = play_disk(8300, &dir, &limits);
    let first = text(1500, 8000);
    let answer = p.answer(&first, 24);
    p.until("it is written", |p| p.stats().disk_saved == 1);
    let short = text(1501, 100);
    let runs = begin(&p.s, &short, |r| r.max_tokens = 380);
    p.until("the short one begins", |p| p.stats().active == 1);
    assert_eq!(p.stats().held, 0, "the first one had to go");
    let turn = turn(&first, &answer, 1502, 20);
    let next = begin(&p.s, &turn, |_| {});
    for _ in 0..300 {
        p.rounds.go(std::time::Duration::from_millis(150));
    }
    assert_eq!((p.stats().active, p.stats().disk_fetched), (1, 0));
    // From now on the disk takes a moment for its first page.
    p.stage.let_disk(0);
    assert_eq!(p.rest_of(&runs, "the short one"), cold_long(&short, 380));
    p.until("it is asked", |p| p.stage.fetches_asked() == 1);
    for _ in 0..5 {
        p.round();
    }
    p.stage.let_disk(u64::MAX);
    assert_eq!(p.rest_of(&next, "the next one"), cold(&turn));
    let stats = p.stats();
    assert_eq!((stats.disk_fetched, stats.disk_fetch_slow), (1, 0));
    assert_eq!(stats.read_again_tokens, 0);
}
