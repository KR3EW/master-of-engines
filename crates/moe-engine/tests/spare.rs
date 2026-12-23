//! Work of the backend's own in idle time ([`Backend::spare_step`]): it runs only while no
//! request is there, gives way to one at once, and nobody's tokens change.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use moe_core::backend::MtpDraft;
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PassOptions, PassOutput, Position,
    RowRequest, TokenId,
};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{Engine, EngineConfig, Finish, Policy, Request, SamplerParams};

const STEPS: usize = 40;
/// Steps after which the work closes its conversation.
const PART: usize = 8;
const OWN: ConversationId = 1 << 41;

#[derive(Default)]
struct Log {
    steps: usize,
    /// Steps begun although requests had been announced.
    beside: usize,
    /// Times a request found the conversation of the work open.
    stopped: usize,
}

struct Busy {
    inner: ToyBackend,
    idle: bool,
    open: bool,
    fails_at: usize,
    log: Arc<Mutex<Log>>,
}

impl Backend for Busy {
    type Error = ToyError;
    type Checkpoint = <ToyBackend as Backend>::Checkpoint;

    fn desc(&self) -> &ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: ConversationId) -> Result<(), ToyError> {
        assert!(!self.open, "a request beside the work");
        self.inner.open(c)
    }
    fn close(&mut self, c: ConversationId) -> Result<(), ToyError> {
        self.inner.close(c)
    }
    fn committed_len(&self, c: ConversationId) -> Option<Position> {
        self.inner.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<PassOutput, ToyError> {
        assert!(!self.open, "a pass beside the work");
        self.inner.forward(rows, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        self.inner.commit(rows)
    }
    fn checkpoint(&mut self, c: ConversationId) -> Result<Self::Checkpoint, ToyError> {
        self.inner.checkpoint(c)
    }
    fn rollback(&mut self, c: ConversationId, to: &Self::Checkpoint) -> Result<(), ToyError> {
        self.inner.rollback(c, to)
    }
    fn export_state(&self, c: ConversationId) -> Result<ConversationState, ToyError> {
        self.inner.export_state(c)
    }
    fn import_state(&mut self, c: ConversationId, s: ConversationState) -> Result<(), ToyError> {
        self.inner.import_state(c, s)
    }
    fn mtp_draft(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, ToyError> {
        self.inner.mtp_draft(c, first, steps)
    }
    fn has_spare_work(&self) -> bool {
        self.log.lock().unwrap().steps < STEPS
    }
    fn spare_step(&mut self) -> Result<(), ToyError> {
        let mut log = self.log.lock().unwrap();
        log.steps += 1;
        log.beside += usize::from(!self.idle);
        if log.steps == self.fails_at {
            // Any error of the backend will do: this conversation does not exist.
            return self.inner.close(OWN);
        }
        self.open = !log.steps.is_multiple_of(PART);
        // The test looks at the log meanwhile.
        drop(log);
        std::thread::sleep(Duration::from_millis(2));
        Ok(())
    }
    fn rest(&mut self, idle: bool) -> Result<(), ToyError> {
        self.idle = idle;
        if !idle && self.open {
            self.open = false;
            self.log.lock().unwrap().stopped += 1;
        }
        Ok(())
    }
}

fn engine(after: Duration, fails_at: usize) -> (Engine, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let backend = Busy {
        inner: ToyBackend::new(97, 3),
        idle: false,
        open: false,
        fails_at,
        log: log.clone(),
    };
    let config = EngineConfig {
        draft: Policy::Off,
        prefill_chunk: 16,
        spare_after: after,
        ..EngineConfig::default()
    };
    (Engine::start(backend, config).unwrap(), log)
}

fn answer(engine: &Engine, seed: u32) -> Vec<u32> {
    let prompt = (0..40).map(|i| (seed * 31 + i * 7) % 97).collect();
    let request = Request::new(prompt, 30);
    let request = Request {
        sampler: SamplerParams::greedy(),
        ..request
    };
    let (tokens, summary) = engine.generate(request).unwrap().collect().unwrap();
    assert_eq!(summary.finish, Finish::Length);
    tokens
}

fn wait(what: impl Fn() -> bool) {
    let start = Instant::now();
    while !what() {
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn work_in_idle_time_gives_way_and_changes_nothing() {
    let (quiet, never) = engine(Duration::from_secs(3600), 0);
    let alone: Vec<_> = (0..6).map(|seed| answer(&quiet, seed)).collect();
    assert_eq!(
        never.lock().unwrap().steps,
        0,
        "nobody was idle long enough"
    );

    let (engine, log) = engine(Duration::from_millis(1), 0);
    for (seed, want) in (0u32..).zip(&alone) {
        let before = log.lock().unwrap().steps;
        wait(|| log.lock().unwrap().steps >= (before + 3).min(STEPS));
        assert_eq!(&answer(&engine, seed), want, "request {seed}");
    }
    wait(|| log.lock().unwrap().steps == STEPS);
    let log = log.lock().unwrap();
    assert_eq!(log.beside, 0);
    assert!(log.stopped > 0, "no request came in the middle");
}

/// A fault of the device in idle time is a fault like any other.
#[test]
fn a_fault_in_idle_time_ends_the_engine() {
    let (engine, log) = engine(Duration::from_millis(1), 5);
    wait(|| log.lock().unwrap().steps == 5);
    std::thread::sleep(Duration::from_millis(50));
    let request = Request::new(vec![1, 2, 3], 5);
    let ended = engine.generate(request).map(|g| g.collect());
    assert!(!matches!(ended, Ok(Some((_, s))) if s.finish == Finish::Length));
}
