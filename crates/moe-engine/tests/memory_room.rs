//! What the engine does when the machine has no memory for more tokens: idle
//! conversations go first, a prompt that cannot fit is refused with a
//! message, an answer waits for others to end or gives its memory to them and
//! is computed once more. Only one that is alone and has all the memory ends
//! as if its length were reached. Unread memory is never touched.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use moe_core::{
    Backend, ConversationState, ModelDesc, MtpDraft, PassOptions, PassOutput, RowRequest,
};
use moe_engine::stage::{Rounds, Stage};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{Engine, EngineConfig, Finish, Policy, Request, SamplerParams};

/// The toy with room for a fixed number of tokens.
struct Small {
    toy: ToyBackend,
    ids: Vec<u64>,
    room: u64,
    /// Tokens of the reserve, and whether they may be used.
    reserve: u64,
    dipped: bool,
    /// The machine is short of memory.
    short: Arc<AtomicBool>,
    /// So short that programs may be ended.
    urgent: Arc<AtomicBool>,
    held: Arc<AtomicU64>,
}

impl Small {
    fn used(&self) -> u64 {
        self.ids
            .iter()
            .filter_map(|c| self.toy.committed_len(*c))
            .sum()
    }
}

impl Backend for Small {
    type Error = ToyError;
    type Checkpoint = <ToyBackend as Backend>::Checkpoint;
    fn desc(&self) -> &ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), ToyError> {
        self.ids.push(c);
        self.toy.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), ToyError> {
        self.ids.retain(|i| *i != c);
        self.held.store(self.ids.len() as u64, Ordering::SeqCst);
        self.toy.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.toy.committed_len(c)
    }
    fn forward(&mut self, rows: &[RowRequest], o: &PassOptions) -> Result<PassOutput, ToyError> {
        self.toy.forward(rows, o)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        self.toy.commit(rows)?;
        assert!(
            self.used() <= self.room + self.reserve,
            "{} of {}",
            self.used(),
            self.room
        );
        Ok(())
    }
    fn checkpoint(&mut self, c: u64) -> Result<Self::Checkpoint, ToyError> {
        self.toy.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, p: &Self::Checkpoint) -> Result<(), ToyError> {
        self.toy.rollback(c, p)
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
    fn tokens_left(&self) -> u64 {
        (self.room + if self.dipped { self.reserve } else { 0 }).saturating_sub(self.used())
    }
    fn dip_into_reserve(&mut self, on: bool) -> bool {
        let changes = self.dipped != on && self.reserve > 0;
        self.dipped = on;
        changes
    }
    fn below_reserve(&self) -> bool {
        self.dipped && self.used() > self.room
    }
    fn make_room(&mut self, tokens: u64) -> Result<bool, ToyError> {
        Ok(self.tokens_left() >= tokens)
    }
    fn tend_memory(&mut self, idle: bool) -> Result<bool, ToyError> {
        self.held.store(self.ids.len() as u64, Ordering::SeqCst);
        let urgent = self.urgent.load(Ordering::SeqCst);
        Ok(urgent || idle && self.short.load(Ordering::SeqCst))
    }
    fn memory_urgent(&self) -> bool {
        self.urgent.load(Ordering::SeqCst)
    }
    fn tends_memory(&self) -> bool {
        true
    }
}

fn engine(room: u64) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    engine_for(room, 1)
}

fn engine_for(room: u64, users: usize) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    engine_with(room, users, EngineConfig::default().prefill_chunk)
}

fn engine_with(
    room: u64,
    users: usize,
    prefill_chunk: usize,
) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    engine_full(room, 0, 65_536, users, prefill_chunk)
}

/// The same on a machine that can run out of memory.
fn engine_urgent(room: u64, users: usize) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    let urgent = Arc::new(AtomicBool::new(false));
    let (engine, _, held) = engine_made(room, 0, 65_536, users, 64, urgent.clone(), None);
    (engine, urgent, held)
}

fn engine_full(
    room: u64,
    reserve: u64,
    context_length: usize,
    users: usize,
    prefill_chunk: usize,
) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    let never = Arc::default();
    engine_made(
        room,
        reserve,
        context_length,
        users,
        prefill_chunk,
        never,
        None,
    )
}

fn engine_made(
    room: u64,
    reserve: u64,
    context_length: usize,
    users: usize,
    prefill_chunk: usize,
    urgent: Arc<AtomicBool>,
    stage: Option<Arc<Stage>>,
) -> (Engine, Arc<AtomicBool>, Arc<AtomicU64>) {
    let (short, held) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicU64::new(0)),
    );
    let backend = Small {
        toy: ToyBackend::new(50, 0),
        ids: Vec::new(),
        room,
        reserve,
        dipped: false,
        short: short.clone(),
        urgent,
        held: held.clone(),
    };
    let config = EngineConfig {
        context_length: context_length as _,
        draft: Policy::Off,
        max_active: users,
        prefill_chunk,
        max_held: 4,
        ..EngineConfig::default()
    };
    let engine = match stage {
        Some(stage) => Engine::start_on_stage(backend, config, stage),
        None => Engine::start(backend, config),
    };
    (engine.unwrap(), short, held)
}

fn text(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 7_919) >> 9) % 50)
        .collect()
}

fn ask(e: &Engine, prompt: Vec<u32>, max: u32) -> (usize, Finish) {
    let request = Request {
        seed: Some(1),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt, max)
    };
    let (tokens, summary) = e.generate(request).unwrap().collect().unwrap();
    (tokens.len(), summary.finish)
}

#[test]
fn idle_conversations_make_room() {
    let (e, _, _) = engine(2000);
    for seed in 0..6 {
        let (_, finish) = ask(&e, text(seed, 900), 20);
        assert!(!matches!(finish, Finish::Error(_)), "{seed}: {finish:?}");
    }
}

#[test]
fn a_prompt_too_long_for_the_machine_is_refused_and_nothing_else_breaks() {
    let (e, _, _) = engine(2000);
    let (_, finish) = ask(&e, text(1, 3000), 10);
    let Finish::Error(message) = finish else {
        panic!("{finish:?}");
    };
    assert!(
        message.starts_with("out of conversation memory"),
        "{message}"
    );
    assert!(
        message.contains("3010") && message.contains("2000"),
        "{message}"
    );
    let (n, finish) = ask(&e, text(2, 500), 10);
    assert!(n > 0 && !matches!(finish, Finish::Error(_)), "{finish:?}");
}

#[test]
fn an_answer_ends_where_the_memory_does() {
    let (e, _, _) = engine(3000);
    let (n, finish) = ask(&e, text(3, 1500), 30_000);
    assert!(!matches!(finish, Finish::Error(_)), "{finish:?}");
    assert!(n <= 1500, "{n}");
    let (n, finish) = ask(&e, text(4, 900), 10);
    assert!(n > 0 && !matches!(finish, Finish::Error(_)), "{finish:?}");
}

/// On a stage: an hour without a request passes in a moment, and the round in which the memory goes
/// is known.
#[test]
fn conversations_stay_while_idle_and_go_when_the_machine_is_short() {
    let stage = Arc::new(Stage::default());
    let paused = stage.rounds();
    let (never, on) = (Arc::default(), Some(stage.clone()));
    let (e, short, held) = engine_made(100_000, 0, 65_536, 1, 64, never, on);
    // Goes before the engine does, also if something fails here.
    let mut rounds = paused;
    let ask = |rounds: &mut Rounds, seed| {
        let request = Request {
            seed: Some(1),
            sampler: SamplerParams::greedy(),
            ..Request::new(text(seed, 300), 5)
        };
        let done = e.stats().completed + 1;
        let answer = e.generate(request).unwrap();
        for _ in 0..1000 {
            if e.stats().completed == done {
                return answer.collect().unwrap().0.len();
            }
            rounds.go(Duration::from_millis(1));
        }
        panic!("no answer: {:?}", e.stats());
    };
    for seed in 0..3 {
        ask(&mut rounds, seed);
    }
    let from = stage.time();
    while stage.time() - from < Duration::from_secs(3600) {
        rounds.go(Duration::from_secs(1));
    }
    assert_eq!(held.load(Ordering::SeqCst), 3, "kept while idle");
    short.store(true, Ordering::SeqCst);
    for _ in 0..10 {
        rounds.go(Duration::from_millis(1));
    }
    assert_eq!(held.load(Ordering::SeqCst), 0);
    short.store(false, Ordering::SeqCst);
    assert!(ask(&mut rounds, 9) > 0);
}

fn start(e: &Engine, prompt: Vec<u32>, max: u32) -> moe_engine::Generation {
    let request = Request {
        seed: Some(1),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt, max)
    };
    e.generate(request).unwrap()
}

#[test]
fn a_prompt_waits_while_another_request_holds_the_room() {
    let (e, _, _) = engine_for(3000, 2);
    let first = start(&e, text(1, 1500), 800);
    let second = start(&e, text(2, 2000), 100);
    let never = start(&e, text(3, 3500), 100);
    let (a, one) = first.collect().unwrap();
    let (b, two) = second.collect().unwrap();
    let (_, three) = never.collect().unwrap();
    assert!(!matches!(one.finish, Finish::Error(_)), "{:?}", one.finish);
    assert!(!matches!(two.finish, Finish::Error(_)), "{:?}", two.finish);
    assert!(matches!(&three.finish, Finish::Error(m) if m.contains("3600")));
    // The same tokens as alone.
    for (seed, len, max, got) in [(1, 1500, 800, a), (2, 2000, 100, b)] {
        let (alone, _, _) = engine(100_000);
        let (want, _) = start(&alone, text(seed, len), max).collect().unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn the_answer_beyond_its_room_pauses_and_goes_on() {
    let (e, _, _) = engine_for(3700, 2);
    let long = start(&e, text(1, 100), 30_000);
    let mut seen = 0;
    while seen < 800 {
        match long.recv() {
            Some(moe_engine::Event::Token { .. }) => seen += 1,
            Some(moe_engine::Event::Prompt { .. }) => {}
            other => panic!("{other:?}"),
        }
    }
    let (tokens, short) = start(&e, text(2, 1500), 1000).collect().unwrap();
    assert_eq!(tokens.len(), 1000, "{:?}", short.finish);
    let (rest, summary) = long.collect().unwrap();
    assert!(
        !matches!(summary.finish, Finish::Error(_)),
        "{:?}",
        summary.finish
    );
    assert!(seen + rest.len() > 1024, "{}", rest.len());
    let stats = e.stats();
    assert!(stats.room_pauses > 0, "{stats:?}");
}

/// Several users with prompts and answers of any length, far more together than there is room
/// for: everybody gets the whole answer, and the one written alone.
#[test]
fn nobody_loses_an_answer_when_the_room_runs_out() {
    let mut mixed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: u64| {
        mixed ^= mixed << 13;
        mixed ^= mixed >> 7;
        mixed ^= mixed << 17;
        (mixed % n) as usize
    };
    let (alone, _, _) = engine(1_000_000);
    let (mut pauses, mut restarts) = (0, 0);
    for round in 0..40u32 {
        let users = [2, 4, 8][round as usize % 3];
        // Every request fits alone.
        let room = 5200 + next(3000) as u64;
        let (e, _, _) = engine_with(room, users, 64);
        let asked: Vec<(u32, usize, u32)> = (0..users as u32 + 3)
            .map(|i| (100 * round + i, 50 + next(2000), 1 + next(3000) as u32))
            .collect();
        let runs: Vec<_> = asked
            .iter()
            .map(|&(seed, len, max)| start(&e, text(seed, len), max))
            .collect();
        for (run, &(seed, len, max)) in runs.into_iter().zip(&asked) {
            let (got, summary) = run.collect().unwrap();
            let (want, whole) = start(&alone, text(seed, len), max).collect().unwrap();
            assert!(
                got == want && summary.finish == whole.finish,
                "round {round}, {users} users, room {room}, {len} + {max}: {} of {} {:?}",
                got.len(),
                want.len(),
                summary.finish
            );
            assert_eq!(summary.completion_tokens as usize, want.len());
            assert_eq!(summary.prompt_tokens as usize, len);
        }
        let stats = e.stats();
        assert_eq!((stats.room_stops, stats.failed, stats.queued), (0, 0, 0));
        assert_eq!(stats.completed, asked.len() as u64);
        (pauses, restarts) = (pauses + stats.room_pauses, restarts + stats.room_restarts);
    }
    println!("{pauses} pauses, {restarts} restarts");
    assert!(pauses > 5 && restarts > 2, "{pauses}, {restarts}");
}

/// Other programs take the memory while answers are written: all but the oldest give theirs up,
/// and nobody loses a token.
#[test]
fn answers_give_way_before_the_machine_runs_out() {
    let (e, urgent, held) = engine_urgent(1_000_000, 4);
    let asked = [(1u32, 800usize), (2, 900), (3, 700), (4, 600)];
    let runs: Vec<_> = asked
        .iter()
        .map(|&(seed, len)| start(&e, text(seed, len), 4000))
        .collect();
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        let end = Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    wait("all four write", &|| {
        e.stats().completion_tokens > 0 || e.stats().active == 4
    });
    urgent.store(true, Ordering::SeqCst);
    wait("three give way", &|| {
        e.stats().room_restarts >= 3 && held.load(Ordering::SeqCst) <= 1
    });
    urgent.store(false, Ordering::SeqCst);
    let (alone, _, _) = engine(1_000_000);
    for (run, (seed, len)) in runs.into_iter().zip(asked) {
        let (got, summary) = run.collect().unwrap();
        let (want, _) = start(&alone, text(seed, len), 4000).collect().unwrap();
        assert!(got == want, "{seed}: {} {:?}", got.len(), summary.finish);
    }
    assert_eq!((e.stats().room_stops, e.stats().failed), (0, 0));
}

/// Who leaves while the answer waits to be computed once more takes nothing along.
#[test]
fn a_client_may_leave_while_its_answer_waits() {
    let stage = Arc::new(Stage::default());
    let paused = stage.rounds();
    let chunk = EngineConfig::default().prefill_chunk;
    let (e, _, _) = engine_made(4200, 0, 65_536, 2, chunk, Arc::default(), Some(stage));
    // Goes before the engine does, also if something fails here.
    let mut rounds = paused;
    let mut until = |what: &str, done: &dyn Fn(&moe_engine::EngineStats) -> bool| {
        for _ in 0..20_000 {
            if done(&e.stats()) {
                return;
            }
            rounds.go(Duration::from_millis(1));
        }
        panic!("{what}: {:?}", e.stats());
    };
    let first = start(&e, text(1, 1000), 3000);
    let second = start(&e, text(2, 1000), 3000);
    until("one gives its memory", &|t| t.room_restarts == 1);
    let t = e.stats();
    assert_eq!((t.active, t.queued, t.completed), (1, 1, 0), "it waits");
    drop(second);
    until("the first one ends", &|t| t.completed == 1);
    let (tokens, summary) = first.collect().unwrap();
    assert_eq!((tokens.len(), summary.finish), (3000, Finish::Length));
    let third = start(&e, text(3, 500), 10);
    until("another one ends", &|t| t.completed == 2);
    assert_eq!(third.collect().unwrap().0.len(), 10);
    let t = e.stats();
    assert_eq!((t.active, t.queued, t.cancelled), (0, 0, 1));
}

#[test]
fn a_promise_is_kept_while_another_answer_writes_on() {
    // A prompt is read slowly beside an answer without end, which must not take the room the
    // prompt was let in with. The rooms step over the point where both just fit.
    for room in (3600..4800).step_by(40) {
        let (e, _, _) = engine_with(room, 2, 16);
        let long = start(&e, text(1, 100), 30_000);
        let mut seen = 0;
        while seen < 100 {
            if let Some(moe_engine::Event::Token { .. }) = long.recv() {
                seen += 1;
            }
        }
        let (tokens, summary) = start(&e, text(2, 2400), 1024).collect().unwrap();
        assert_eq!(tokens.len(), 1024, "{room} {:?}", summary.finish);
        let (_, summary) = long.collect().unwrap();
        assert!(
            !matches!(summary.finish, Finish::Error(_)),
            "{:?}",
            summary.finish
        );
    }
}

#[test]
fn an_extended_promise_makes_the_next_request_wait() {
    // The first answer is in its second piece of room when the second request comes. Both do
    // not fit side by side, so the second waits and both get all their tokens.
    let (e, _, _) = engine_with(4372, 2, 16);
    let long = start(&e, text(1, 100), 2048);
    let mut seen = 0;
    while seen < 1100 {
        if let Some(moe_engine::Event::Token { .. }) = long.recv() {
            seen += 1;
        }
    }
    let second = start(&e, text(2, 1500), 1024);
    let (rest, summary) = long.collect().unwrap();
    assert_eq!(seen + rest.len(), 2048, "{:?}", summary.finish);
    let (tokens, summary) = second.collect().unwrap();
    assert_eq!(tokens.len(), 1024, "{:?}", summary.finish);
}

#[test]
fn a_long_answer_is_the_same_with_its_room_in_pieces() {
    let (e, _, _) = engine_for(20_000, 2);
    let (got, summary) = start(&e, text(6, 700), 5000).collect().unwrap();
    assert_eq!(got.len(), 5000, "{:?}", summary.finish);
    let (e, _, _) = engine(1_000_000);
    let (want, _) = start(&e, text(6, 700), 5000).collect().unwrap();
    assert!(got == want);
}

/// A client that condenses its long conversation: the summary is a request of its own, then the
/// short history follows. `fits`: with the reserve everything has room beside the long one.
fn condense(reserve: u64, summaries: &[Option<usize>]) -> (usize, usize) {
    let (e, _, _) = engine_full(131_000, reserve, 262_144, 1, 10_240);
    let mut long = text(1, 120_000);
    let (answer, summary) = start(&e, long.clone(), 4).collect().unwrap();
    assert!(!matches!(summary.finish, Finish::Error(_)), "{summary:?}");
    long.extend(answer);
    for (i, cancel) in summaries.iter().enumerate() {
        let run = start(&e, text(20 + i as u32, 9_000), 1_500);
        if let Some(after) = cancel {
            let mut seen = 0;
            while seen < *after {
                match run.recv() {
                    Some(moe_engine::Event::Token { .. }) => seen += 1,
                    Some(_) => {}
                    None => break,
                }
            }
            drop(run);
        } else {
            let (_, summary) = run.collect().unwrap();
            assert!(!matches!(summary.finish, Finish::Error(_)), "{summary:?}");
        }
    }
    // The next turn in the long conversation.
    long.extend(text(5, 40));
    let len = long.len();
    let (_, summary) = start(&e, long, 4).collect().unwrap();
    assert!(!matches!(summary.finish, Finish::Error(_)), "{summary:?}");
    (summary.cached_tokens as usize, len)
}

#[test]
fn a_summary_request_leaves_the_long_conversation() {
    for summaries in [
        // Without one: what can be used again at all.
        &[][..],
        &[None],
        &[Some(0)],
        &[Some(700)],
        &[Some(3), None],
        &[None, None, None],
    ] {
        let (cached, len) = condense(8_000, summaries);
        assert!(cached + 200 > len, "{summaries:?}: {cached} of {len}");
    }
}

#[test]
fn a_summary_request_never_fails_for_memory() {
    // Not even the reserve is enough: the long conversation goes, the request is answered.
    condense(0, &[None]);
}

#[test]
fn a_condensed_conversation_goes_when_it_is_no_longer_used() {
    let (e, _, held) = engine_full(131_000, 8_000, 262_144, 1, 10_240);
    ask(&e, text(1, 120_000), 4);
    ask(&e, text(2, 9_000), 100);
    let mut short = text(3, 3_000);
    for i in 0..14 {
        short.extend(text(30 + i, 600));
        let (_, finish) = ask(&e, short.clone(), 4);
        assert!(!matches!(finish, Finish::Error(_)), "{i}: {finish:?}");
    }
    let (_, summary) = start(&e, text(1, 120_000), 4).collect().unwrap();
    assert!(!matches!(summary.finish, Finish::Error(_)));
    assert!(held.load(Ordering::SeqCst) >= 1);
}

#[test]
fn the_reserve_is_filled_up_again() {
    // The summary needed the reserve. When the next turn of the long conversation has come,
    // the summary goes, and with it what was taken from the reserve.
    let (e, _, held) = engine_full(131_000, 8_000, 262_144, 1, 10_240);
    let mut long = text(1, 120_000);
    let (answer, _) = start(&e, long.clone(), 4).collect().unwrap();
    long.extend(answer);
    let (got, _) = start(&e, text(2, 9_000), 3_000).collect().unwrap();
    assert_eq!(got.len(), 3_000);
    long.extend(text(3, 40));
    let len = long.len();
    let (_, summary) = start(&e, long, 4).collect().unwrap();
    assert!(summary.cached_tokens as usize + 200 > len);
    let end = Instant::now() + Duration::from_secs(20);
    while held.load(Ordering::SeqCst) > 1 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(held.load(Ordering::SeqCst), 1, "only the long one is left");
}
