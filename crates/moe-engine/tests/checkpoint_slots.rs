//! The engine on a backend that hands out recurrent-state slots exactly as the Vulkan backend
//! does: one pool for the open conversations, a prompt being read, the rows of a write pass
//! and the checkpoints. A prompt takes the slots of all its checkpoints in a chunk when the
//! chunk begins, and one that finds no room is an error, which ends an audited server.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use moe_core::prefill::{PrefillRequest, PrefillStep, PrefillTask};
use moe_core::{
    Backend, ConversationState, ModelDesc, MtpDraft, PassOptions, PassOutput, RowRequest,
};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{Engine, EngineConfig, Finish, Policy, Request, SamplerParams};

const VOCAB: usize = 50;
const CHUNK: usize = 8192;
const PASS_ROWS: usize = 32;
const CONVERSATIONS: usize = 3;

/// Slots given back by dropped checkpoints; the backend takes them in at its next clean-up.
#[derive(Clone, Default)]
struct Released(Arc<Mutex<usize>>);

struct Point {
    len: usize,
    released: Released,
}

impl Drop for Point {
    fn drop(&mut self) {
        *self.released.0.lock().unwrap() += 1;
    }
}

/// A prompt being read.
struct Reading {
    done: usize,
    recorded: bool,
    /// Checkpoints with a slot that were not handed out yet.
    taken: Vec<usize>,
}

struct Pool {
    toy: ToyBackend,
    lens: HashMap<u64, usize>,
    free: usize,
    released: Released,
    capacity: usize,
    pending: usize,
    reading: Option<Reading>,
}

impl Pool {
    fn new(capacity: usize) -> Self {
        Pool {
            toy: ToyBackend::new(VOCAB, 0),
            lens: HashMap::new(),
            // One more for the prompt being read.
            free: CONVERSATIONS + PASS_ROWS + capacity + 1,
            released: Released::default(),
            capacity,
            pending: 0,
            reading: None,
        }
    }
    fn reclaim(&mut self) {
        self.free += std::mem::take(&mut *self.released.0.lock().unwrap());
    }
    fn discard(&mut self) {
        self.reclaim();
        self.free += std::mem::take(&mut self.pending);
    }
    fn take(&mut self) -> Result<(), ToyError> {
        self.free = self
            .free
            .checked_sub(1)
            .ok_or_else(|| ToyError::Rows("state pool: all slots are in use".into()))?;
        Ok(())
    }
    fn point(&self, len: usize) -> Point {
        Point {
            len,
            released: self.released.clone(),
        }
    }
    fn commit_tokens(&mut self, c: u64, tokens: &[u32]) -> Result<(), ToyError> {
        for &token in tokens {
            let position = self.toy.committed_len(c).unwrap();
            let row = moe_core::Row {
                conversation: c,
                position,
                parent: None,
            };
            let request = RowRequest {
                row,
                token,
                logits: false,
            };
            self.toy.forward(&[request], &PassOptions::default())?;
            self.toy.commit(&[0])?;
        }
        Ok(())
    }
}

impl Backend for Pool {
    type Error = ToyError;
    type Checkpoint = Point;

    fn desc(&self) -> &ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), ToyError> {
        self.discard();
        assert!(self.lens.len() < CONVERSATIONS);
        self.take()?;
        self.lens.insert(c, 0);
        self.toy.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), ToyError> {
        self.discard();
        self.lens.remove(&c);
        self.free += 1;
        self.toy.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.toy.committed_len(c)
    }
    fn forward(&mut self, rows: &[RowRequest], o: &PassOptions) -> Result<PassOutput, ToyError> {
        self.discard();
        for _ in rows {
            self.take()?;
            self.pending += 1;
        }
        self.toy.forward(rows, o)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        // The last row's slot takes the place of the committed one.
        self.free += std::mem::take(&mut self.pending);
        self.toy.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<Point, ToyError> {
        self.reclaim();
        self.take()?;
        let len = self.toy.checkpoint(c)?;
        Ok(self.point(len))
    }
    fn rollback(&mut self, c: u64, p: &Point) -> Result<(), ToyError> {
        self.discard();
        self.toy.rollback(c, &p.len)
    }
    fn fork(&mut self, from: u64, to: u64, p: Option<&Point>) -> Result<(), ToyError> {
        self.discard();
        assert!(self.lens.len() < CONVERSATIONS);
        self.take()?;
        self.lens.insert(to, 0);
        self.toy.fork(from, to, p.map(|p| &p.len))
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, ToyError> {
        self.toy.export_state(c)
    }
    fn import_state(&mut self, c: u64, s: ConversationState) -> Result<(), ToyError> {
        self.toy.import_state(c, s)
    }
    fn mtp_draft(&mut self, c: u64, first: u32, steps: usize) -> Result<MtpDraft, ToyError> {
        self.toy.mtp_draft(c, first, steps)
    }
    fn checkpoint_capacity(&self) -> Option<usize> {
        Some(self.capacity)
    }
    fn prefill_chunk(&self) -> Option<usize> {
        Some(CHUNK)
    }
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask, ToyError> {
        let base = self.toy.committed_len(request.conversation).unwrap();
        request.check(base).map_err(ToyError::Rows)?;
        if request.tokens.len() < 32 {
            return Ok(PrefillTask::new(request, base, PASS_ROWS));
        }
        self.discard();
        self.take()?;
        self.reading = Some(Reading {
            done: 0,
            recorded: false,
            taken: Vec::new(),
        });
        let chunk = if request.tokens.len() < 4096 {
            4096
        } else {
            request.chunk
        };
        Ok(PrefillTask::native(request, base, chunk))
    }
    fn prefill_step(&mut self, task: &mut PrefillTask) -> Result<PrefillStep<Point>, ToyError> {
        if !task.is_native() {
            return moe_core::prefill::prefill_step_default(self, task);
        }
        let base = task.base() as usize;
        let total = task.request().tokens.len();
        let mut r = self.reading.take().unwrap();
        let end = (r.done + task.chunk()).min(total);
        if !r.recorded {
            for &at in &task.request().checkpoints_at {
                let at = at as usize;
                if at > base + r.done && at <= base + end {
                    if self.free <= PASS_ROWS {
                        return Err(ToyError::Rows("no slot for a checkpoint".into()));
                    }
                    self.take()?;
                    r.taken.push(at);
                }
            }
            r.recorded = true;
            let read = (base + r.done) as u64;
            self.reading = Some(r);
            return Ok(PrefillStep::empty(base as u64, read, false));
        }
        let checkpoints = r
            .taken
            .drain(..)
            .map(|at| (at as u64, self.point(at)))
            .collect();
        r.done = end;
        r.recorded = false;
        let done = end == total;
        if done {
            self.free += 1;
            let request = task.request().clone();
            self.commit_tokens(request.conversation, &request.tokens)?;
            task.set_finished();
        } else {
            self.reading = Some(r);
        }
        let read = (base + end) as u64;
        Ok(PrefillStep {
            checkpoints,
            ..PrefillStep::empty(if done { read } else { base as u64 }, read, done)
        })
    }
    /// As an audited server: nothing of the prompt is kept.
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<u64, ToyError> {
        if let Some(r) = self.reading.take() {
            self.free += 1 + r.taken.len();
        }
        Ok(self.toy.committed_len(task.conversation()).unwrap())
    }
}

/// The engine as `moe serve --device-profile radeon-8060s` sets it, with room for `capacity`
/// checkpoints (8 at a context of 24,576 tokens, 10 at 65,536).
fn engine(capacity: usize) -> Engine {
    Engine::start(
        Pool::new(capacity),
        EngineConfig {
            context_length: 65_536,
            draft: Policy::Off,
            max_active: 1,
            max_held: 2,
            max_rows_per_pass: 8,
            ..EngineConfig::default()
        },
    )
    .unwrap()
}

fn text(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 7_919) >> 9) % VOCAB as u32)
        .collect()
}

/// Sends a prompt; the answer or the error.
fn ask(engine: &Engine, prompt: &[u32]) -> Result<Vec<u32>, String> {
    let (tokens, summary) = engine
        .generate(Request {
            seed: Some(1),
            sampler: SamplerParams::greedy(),
            ..Request::new(prompt.to_vec(), 4)
        })
        .unwrap()
        .collect()
        .unwrap();
    match summary.finish {
        Finish::Error(message) => Err(message),
        _ => Ok(tokens),
    }
}

/// `turns` turns of one chat; its last prompt with the answer.
fn chat(engine: &Engine, system: &[u32], turns: u32, message: usize) -> Vec<u32> {
    let mut all = system.to_vec();
    for turn in 0..turns {
        all.extend(text(100 + turn, message));
        let answer = ask(engine, &all).unwrap_or_else(|e| panic!("turn {turn}: {e}"));
        all.extend(answer);
    }
    all
}

/// A long chat, then a new one on the same system text: it wants checkpoints at the end of
/// its prompt, where the two part and at the last page before, all in one chunk.
#[test]
fn a_new_chat_on_the_same_system_text_after_a_long_one() {
    for capacity in [8, 10] {
        for turns in 1..=12 {
            let e = engine(capacity);
            let system = text(1, 600);
            chat(&e, &system, turns, 60);
            let new = [&system[..], &text(50, 60)].concat();
            let result = ask(&e, &new);
            assert!(
                result.is_ok(),
                "{capacity} checkpoints, {turns} turns: {result:?}"
            );
        }
    }
}

/// A turn that brings several chunks at once (a large tool result) into a long chat.
#[test]
fn a_turn_of_several_chunks_in_a_long_chat() {
    for (capacity, large) in [(8, 17_000), (8, 23_000), (10, 26_000), (10, 50_000)] {
        for turns in 1..=12 {
            let e = engine(capacity);
            let mut all = chat(&e, &text(1, 300), turns, 60);
            all.extend(text(60, large));
            let result = ask(&e, &all);
            assert!(
                result.is_ok(),
                "{capacity} checkpoints, {turns} turns, {large} tokens: {result:?}"
            );
        }
    }
}

/// Another long prompt while a long chat is held.
#[test]
fn an_unrelated_long_prompt_after_a_long_chat() {
    for (capacity, large) in [(8, 17_000), (8, 24_000), (10, 26_000), (10, 60_000)] {
        for turns in 1..=12 {
            let e = engine(capacity);
            chat(&e, &text(1, 300), turns, 60);
            let result = ask(&e, &text(70, large));
            assert!(
                result.is_ok(),
                "{capacity} checkpoints, {turns} turns, {large} tokens: {result:?}"
            );
        }
    }
}

/// A prompt of three chunks leaves a resuming point at every chunk end, not only at its end.
#[test]
fn a_prompt_of_several_chunks_keeps_its_resuming_points() {
    let e = engine(8);
    let first = text(1, 20_000);
    ask(&e, &first).unwrap();
    let mut other = first[..17_000].to_vec();
    other.extend(text(2, 3000));
    let (_, summary) = e
        .generate(Request::new(other, 4))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(summary.cached_tokens as usize, 2 * CHUNK);
}

/// Chats that are stopped again and again, while a prompt is read and while an answer is
/// written, never use up the slots; and every answer that is not stopped is that of a fresh
/// engine.
#[test]
fn stopped_requests_give_their_slots_back() {
    let runs = std::env::var("RUNS").map_or(6, |v| v.parse().unwrap());
    for run in 0..runs {
        let mut state = 0x9E37_79B9u32.wrapping_mul(run + 1);
        let mut pick = |n: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % n
        };
        let e = engine(if run % 2 == 0 { 8 } else { 10 });
        let mut talk = text(1, 300);
        for step in 0..60 {
            let more = [40, 90, 700, 9000, 18_000][pick(5) as usize];
            talk.extend(text(1000 + 60 * run + step, more));
            if talk.len() > 50_000 || pick(9) == 0 {
                talk.truncate(200 + pick(400) as usize);
            }
            if pick(2) == 0 {
                let running = e.generate(Request::new(talk.clone(), 400)).unwrap();
                let events = pick(12);
                for _ in 0..events {
                    match running.recv() {
                        Some(moe_engine::Event::End(s)) => {
                            assert!(!matches!(s.finish, Finish::Error(_)), "{:?}", s.finish);
                            break;
                        }
                        Some(moe_engine::Event::Token { id, .. }) => talk.push(id),
                        _ => {}
                    }
                }
                drop(running);
            } else {
                let answer =
                    ask(&e, &talk).unwrap_or_else(|m| panic!("run {run}, step {step}: {m}"));
                if step % 10 == 0 {
                    assert_eq!(
                        answer,
                        ask(&engine(8), &talk).unwrap(),
                        "run {run}, step {step}"
                    );
                }
                talk.extend(answer);
            }
        }
    }
}

/// How the client goes on after an answer.
#[derive(Clone, Copy, Debug)]
enum Next {
    /// With all the model wrote, its reasoning too.
    Returned,
    /// Without the reasoning, as most clients do: the prompt differs from the first token of
    /// the answer on.
    Without,
}

/// The next turn of a short chat reads only what is new, also after conversations that are
/// much longer: whether its answer ended by itself or was stopped by the client early (in the
/// reasoning) or late, and whether the client returns the reasoning or not. The answer is that
/// of a cold read.
#[test]
fn the_next_turn_of_a_short_chat_is_not_read_again_after_long_ones() {
    for (length, before) in [(3000, 2), (7000, 1), (15_000, 2)] {
        for stop in [None, Some(3), Some(40)] {
            for next in [Next::Returned, Next::Without] {
                let what = format!("{length} tokens after {before}, stop {stop:?}, {next:?}");
                let e = engine(8);
                for seed in 0..before {
                    ask(&e, &text(70 + seed, 18_000)).unwrap();
                }
                let prompt = text(1, length);
                let limit = if stop.is_some() { 5000 } else { 60 };
                let running = e.generate(Request::new(prompt.clone(), limit)).unwrap();
                let mut answer = Vec::new();
                let end = loop {
                    match running.recv().unwrap() {
                        moe_engine::Event::Token { id, .. } => {
                            answer.push(id);
                            if Some(answer.len()) == stop {
                                running.cancel();
                            }
                        }
                        moe_engine::Event::End(s) => break s.finish,
                        moe_engine::Event::Prompt { .. } => {}
                    }
                };
                assert_eq!(end == Finish::Cancelled, stop.is_some(), "{what}: {end:?}");
                let mut turn = prompt.clone();
                let least = match next {
                    Next::Returned => {
                        turn.extend(&answer);
                        prompt.len() + answer.len() - 1
                    }
                    Next::Without => {
                        turn.push((answer[0] + 1) % VOCAB as u32);
                        prompt.len() - 1
                    }
                };
                turn.extend(text(9, 30));
                let request = Request {
                    seed: Some(1),
                    sampler: SamplerParams::greedy(),
                    ..Request::new(turn.clone(), 4)
                };
                let (tokens, summary) = e.generate(request).unwrap().collect().unwrap();
                assert!(
                    summary.cached_tokens as usize >= least,
                    "{what}: {} of {least} tokens reused",
                    summary.cached_tokens
                );
                assert_eq!(tokens, ask(&engine(8), &turn).unwrap(), "{what}");
            }
        }
    }
}

/// Short requests of a client between two turns (a title, a summary) do not cost the long chat
/// its state.
#[test]
fn a_long_chat_survives_short_requests_in_between() {
    let e = engine(8);
    let mut talk = text(1, 12_000);
    for turn in 0..6 {
        let request = Request::new(talk.clone(), 4);
        let (answer, summary) = e.generate(request).unwrap().collect().unwrap();
        if turn > 0 {
            assert!(summary.cached_tokens >= 11_999, "turn {turn}: {summary:?}");
        }
        // The reasoning does not come back.
        talk.push((answer[0] + 1) % VOCAB as u32);
        talk.extend(text(200 + turn, 50));
        for aside in 0..3 {
            ask(&e, &text(300 + 10 * turn + aside, 500)).unwrap();
        }
    }
}
