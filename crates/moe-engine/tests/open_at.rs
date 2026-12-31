//! An engine that serves short conversations while the device still proves longer ones
//! ([`Backend::prove_longer`]), on the tiny model with a backend that refuses every row beyond
//! the proven length and every conversation beyond its places.
//!
//! Needs `MOE_TINY_MODEL_DIR` like `tiny.rs`; every test skips itself with a note without it.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use moe_core::backend::{DraftPicker, MtpDraft, PickSpec, PickedDraft, PickedPass};
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PassOptions, PassOutput, Position,
    RowRequest, StateSize, TokenId,
};
use moe_engine::{Engine, EngineConfig, Event, Finish, Policy, Request, SamplerParams};
use moe_ref::{RefBackend, RefModel, WeightMode};

const PROVEN: u64 = 128;
const ROUNDS: u32 = 3;
const USERS: usize = 2;
const HELD: usize = 5;
/// Never reached: the proof starts only when a request wants it.
const NEVER: Duration = Duration::from_secs(3600);

#[derive(Debug)]
struct Refused(String);
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Refused {}

type R<T> = Result<T, Refused>;
fn r<T, E: std::fmt::Display>(result: Result<T, E>) -> R<T> {
    result.map_err(|e| Refused(e.to_string()))
}

/// The longest row computed before each round, and after the last one.
type Log = Arc<Mutex<Vec<u64>>>;

struct Staged {
    inner: RefBackend,
    open: usize,
    round: u32,
    fails_in: Option<u32>,
    /// Rounds are refused for want of memory while more conversations than this are open, and
    /// the first `short` times whatever is open.
    room_beside: usize,
    short: u32,
    log: Log,
}

impl Staged {
    fn reach(&mut self, end: u64) -> R<()> {
        if self.round < ROUNDS && end > PROVEN {
            return Err(Refused(format!("row {end} is not proven")));
        }
        let mut log = self.log.lock().unwrap();
        let last = log.last_mut().unwrap();
        *last = end.max(*last);
        Ok(())
    }
    fn place(&mut self) -> R<()> {
        self.open += 1;
        if self.open > USERS + HELD {
            return Err(Refused("no place for a conversation".into()));
        }
        Ok(())
    }
    fn reach_rows(&mut self, rows: &[RowRequest]) -> R<()> {
        self.reach(rows.iter().map(|r| r.row.position + 1).max().unwrap_or(0))
    }
    fn reach_draft(&mut self, c: ConversationId, steps: usize) -> R<()> {
        self.reach(self.inner.committed_len(c).unwrap_or(0) + steps as u64)
    }
}

impl Backend for Staged {
    type Error = Refused;
    type Checkpoint = <RefBackend as Backend>::Checkpoint;

    fn desc(&self) -> &ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: ConversationId) -> R<()> {
        self.place()?;
        r(self.inner.open(c))
    }
    fn close(&mut self, c: ConversationId) -> R<()> {
        self.open -= 1;
        r(self.inner.close(c))
    }
    fn committed_len(&self, c: ConversationId) -> Option<Position> {
        self.inner.committed_len(c)
    }
    fn forward(&mut self, rows: &[RowRequest], options: &PassOptions) -> R<PassOutput> {
        self.reach_rows(rows)?;
        r(self.inner.forward(rows, options))
    }
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> R<PickedPass> {
        self.reach_rows(rows)?;
        r(self.inner.forward_picked(rows, specs, options))
    }
    fn commit(&mut self, rows: &[u32]) -> R<()> {
        r(self.inner.commit(rows))
    }
    fn checkpoint(&mut self, c: ConversationId) -> R<Self::Checkpoint> {
        r(self.inner.checkpoint(c))
    }
    fn rollback(&mut self, c: ConversationId, to: &Self::Checkpoint) -> R<()> {
        r(self.inner.rollback(c, to))
    }
    fn export_state(&self, c: ConversationId) -> R<ConversationState> {
        r(self.inner.export_state(c))
    }
    fn import_state(&mut self, c: ConversationId, state: ConversationState) -> R<()> {
        self.place()?;
        r(self.inner.import_state(c, state))
    }
    fn mtp_draft(&mut self, c: ConversationId, first: TokenId, steps: usize) -> R<MtpDraft> {
        self.reach_draft(c, steps)?;
        r(self.inner.mtp_draft(c, first, steps))
    }
    fn mtp_draft_with(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> R<PickedDraft> {
        self.reach_draft(c, steps)?;
        r(self.inner.mtp_draft_with(c, first, steps, picker))
    }
    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        at: Option<&Self::Checkpoint>,
    ) -> R<()> {
        self.place()?;
        r(self.inner.fork(from, to, at))
    }
    fn prefill_chunk(&self) -> Option<usize> {
        self.inner.prefill_chunk()
    }
    fn state_size(&self, c: ConversationId) -> Option<StateSize> {
        self.inner.state_size(c)
    }
    fn checkpoint_bytes(&self, checkpoint: &Self::Checkpoint) -> Option<u64> {
        self.inner.checkpoint_bytes(checkpoint)
    }
    fn proven_len(&self) -> Option<u64> {
        (self.round < ROUNDS).then_some(PROVEN)
    }
    fn proof_places(&self) -> usize {
        if self.round < ROUNDS { USERS + 1 } else { 0 }
    }
    fn prove_longer(&mut self) -> R<()> {
        self.round += 1;
        if self.fails_in == Some(self.round) {
            return Err(Refused("a submission took too long".into()));
        }
        if self.open > self.room_beside || self.short > 0 {
            self.round -= 1;
            self.short = self.short.saturating_sub(1);
            return Err(Refused("out of conversation memory: for a proof".into()));
        }
        // The rounds find their places whatever the requests hold.
        for k in 0..=USERS as u64 {
            self.place()?;
            r(self.inner.open((1 << 40) + k))?;
        }
        for k in 0..=USERS as u64 {
            self.close((1 << 40) + k)?;
        }
        self.log.lock().unwrap().push(0);
        Ok(())
    }
}

fn config() -> EngineConfig {
    EngineConfig {
        draft: Policy::Gate,
        max_active: USERS,
        max_held: HELD,
        max_rows_per_pass: 8,
        prefill_chunk: 16,
        prove_after: NEVER,
        ..EngineConfig::default()
    }
}

fn model() -> Option<RefBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    Some(RefBackend::new(
        RefModel::load(&dir, WeightMode::Fp8).unwrap(),
    ))
}

fn staged(config: EngineConfig, fails_in: Option<u32>) -> Option<(Engine, Log)> {
    staged_beside(config, fails_in, usize::MAX, 0)
}

fn staged_beside(
    config: EngineConfig,
    fails_in: Option<u32>,
    room_beside: usize,
    short: u32,
) -> Option<(Engine, Log)> {
    let log = Log::new(Mutex::new(vec![0]));
    let backend = Staged {
        inner: model()?,
        open: 0,
        round: 0,
        fails_in,
        room_beside,
        short,
        log: Arc::clone(&log),
    };
    Some((Engine::start(backend, config).unwrap(), log))
}

fn request(seed: u32, prompt: u32, max_tokens: u32) -> Request {
    let prompt = (0..prompt)
        .map(|i| 100 + (seed.wrapping_mul(7919).wrapping_add(i * i * 31 + i * 17)) % 400)
        .collect();
    Request {
        seed: Some(11),
        sampler: SamplerParams::default(),
        ..Request::new(prompt, max_tokens)
    }
}

fn answer(engine: &Engine, request: Request) -> Vec<u32> {
    let (tokens, end) = engine.generate(request).unwrap().collect().unwrap();
    assert_eq!(end.finish, Finish::Length);
    tokens
}

fn rounds(log: &Log) -> usize {
    log.lock().unwrap().len() - 1
}

#[test]
fn short_requests_are_served_and_longer_ones_wait() {
    let Some((engine, log)) = staged(config(), None) else {
        return;
    };
    let plain = Engine::start(model().unwrap(), config()).unwrap();
    assert_eq!(engine.stats().ready_up_to_tokens, Some(PROVEN));
    // More finished conversations than places are left beside the proof.
    for seed in 1..=6 {
        let ask = || request(seed, 40, 12);
        assert_eq!(answer(&engine, ask()), answer(&plain, ask()));
    }
    assert_eq!(rounds(&log), 0, "nobody asked for more");
    // One that is short enough and one that is not, together.
    let long = engine.generate(request(7, 200, 12)).unwrap();
    let short = engine.generate(request(8, 40, 12)).unwrap();
    assert_eq!(
        long.collect().unwrap().0,
        answer(&plain, request(7, 200, 12))
    );
    assert_eq!(
        short.collect().unwrap().0,
        answer(&plain, request(8, 40, 12))
    );
    assert_eq!(rounds(&log), ROUNDS as usize);
    assert_eq!(engine.stats().ready_up_to_tokens, None);
    let longest = log.lock().unwrap().clone();
    assert!(longest[0] <= PROVEN && longest[3] > PROVEN, "{longest:?}");
}

/// An answer that grows beyond the proven length pauses for the proof and goes on with the
/// same tokens, also while another one is read and written.
#[test]
fn an_answer_goes_on_beyond_the_proven_length() {
    let Some((engine, log)) = staged(config(), None) else {
        return;
    };
    let plain = Engine::start(model().unwrap(), config()).unwrap();
    let asks = [request(1, 60, 80), request(2, 70, 60)];
    let running: Vec<_> = asks
        .iter()
        .map(|r| engine.generate(r.clone()).unwrap())
        .collect();
    for (ask, got) in asks.into_iter().zip(running) {
        assert_eq!(got.collect().unwrap().0, answer(&plain, ask));
    }
    let longest = log.lock().unwrap().clone();
    assert_eq!(longest.len(), ROUNDS as usize + 1);
    // It went as far as it may, and nothing ran between the rounds.
    assert!((60..=PROVEN).contains(&longest[0]), "{longest:?}");
    assert_eq!(longest[1..3], [0, 0]);
}

#[test]
fn an_idle_engine_proves_the_rest_by_itself() {
    let config = EngineConfig {
        prove_after: Duration::from_millis(20),
        ..config()
    };
    let Some((engine, log)) = staged(config, None) else {
        return;
    };
    let begun = Instant::now();
    while engine.stats().ready_up_to_tokens.is_some() {
        assert!(begun.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(rounds(&log), ROUNDS as usize);
}

/// Without memory for the proof idle conversations go, and the request that waits gets the same
/// tokens.
#[test]
fn idle_conversations_make_room_for_the_proof() {
    let Some((engine, log)) = staged_beside(config(), None, 1, 0) else {
        return;
    };
    let plain = Engine::start(model().unwrap(), config()).unwrap();
    for seed in 1..=3 {
        let ask = || request(seed, 40, 12);
        assert_eq!(answer(&engine, ask()), answer(&plain, ask()));
    }
    let long = || request(7, 200, 12);
    assert_eq!(answer(&engine, long()), answer(&plain, long()));
    assert_eq!(rounds(&log), ROUNDS as usize);
    assert_eq!(engine.stats().ready_up_to_tokens, None);
}

/// If that is not enough, only who needs a longer conversation is refused. The server goes on.
#[test]
fn without_memory_for_the_proof_only_long_requests_end() {
    let Some((engine, log)) = staged_beside(config(), None, 0, 0) else {
        return;
    };
    let plain = Engine::start(model().unwrap(), config()).unwrap();
    // It is written while the long one is refused, and holds what the proof would need.
    let writing = engine.generate(request(1, 20, 60)).unwrap();
    let Some(Event::Prompt { .. } | Event::Token { .. }) = writing.recv() else {
        panic!("no answer");
    };
    let (_, end) = engine
        .generate(request(2, 200, 4))
        .unwrap()
        .collect()
        .unwrap();
    let Finish::Error(refused) = end.finish else {
        panic!("{:?}", end.finish);
    };
    assert!(
        refused.starts_with("out of conversation memory"),
        "{refused}"
    );
    assert_eq!(rounds(&log), 0);
    // The one beside it was not touched, and the next short one is served.
    let (_, end) = writing.collect().unwrap();
    assert_eq!(end.finish, Finish::Length);
    let short = || request(3, 40, 12);
    assert_eq!(answer(&engine, short()), answer(&plain, short()));
    assert_eq!(engine.stats().ready_up_to_tokens, Some(PROVEN));
}

/// An idle server without memory for the proof tries again later and serves meanwhile.
#[test]
fn an_idle_engine_waits_for_memory_to_prove() {
    let config = EngineConfig {
        prove_after: Duration::from_millis(20),
        ..config()
    };
    let Some((engine, log)) = staged_beside(config, None, 0, 2) else {
        return;
    };
    assert_eq!(answer(&engine, request(2, 40, 12)).len(), 12);
    let begun = Instant::now();
    while engine.stats().ready_up_to_tokens.is_some() {
        assert!(begun.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(rounds(&log), ROUNDS as usize);
    assert_eq!(answer(&engine, request(1, 200, 4)).len(), 4);
}

/// The proof fails while an answer is being written: both the answer and the request that
/// waited end with the reason, and nothing is computed any more.
#[test]
fn a_failed_proof_ends_everything_with_its_reason() {
    let Some((engine, log)) = staged(config(), Some(2)) else {
        return;
    };
    let writing = engine.generate(request(1, 20, 60)).unwrap();
    // It has begun to answer.
    while !matches!(writing.recv(), Some(Event::Token { .. })) {}
    let waiting = engine.generate(request(2, 200, 4)).unwrap();
    for generation in [writing, waiting] {
        let finish = loop {
            match generation.recv() {
                Some(Event::End(summary)) => break summary.finish,
                Some(_) => {}
                None => panic!("no end"),
            }
        };
        let Finish::Error(message) = finish else {
            panic!("{finish:?}");
        };
        assert!(
            message.contains("proof of longer conversations"),
            "{message}"
        );
        assert!(message.contains("took too long"), "{message}");
    }
    assert_eq!(rounds(&log), 1);
    let after = engine.generate(request(3, 20, 4));
    assert!(after.is_err() || after.unwrap().collect().is_none());
}
