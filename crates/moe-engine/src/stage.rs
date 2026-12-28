//! Time as the worker sees it, and a stage for tests on which every run can be repeated.
//!
//! The worker is one thread, but when it does something depends on the clock, on when requests
//! come and on how fast the disk thread is. On a [`Stage`] a test decides all three: the clock
//! moves only when it is told to, the test is called once in every round of the worker, in the
//! worker's own thread, and the disk thread works only on what it was given. The same decisions
//! then give the same run. Without a stage, which is always so outside of tests, everything here
//! is the clock and the channel of the standard library.

use std::cell::RefCell;
use std::ops::{Add, AddAssign};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

thread_local! {
    static STAGE: RefCell<Option<Arc<Stage>>> = const { RefCell::new(None) };
}

/// [`std::time::Instant`], or the time on the stage of this thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Instant(std::time::Instant);

impl Instant {
    pub(crate) fn now() -> Self {
        Instant(current().map_or_else(std::time::Instant::now, |s| s.now()))
    }
    pub(crate) fn elapsed(&self) -> Duration {
        Instant::now().saturating_duration_since(*self)
    }
    pub(crate) fn saturating_duration_since(&self, earlier: Instant) -> Duration {
        self.0.saturating_duration_since(earlier.0)
    }
    pub(crate) fn checked_duration_since(&self, earlier: Instant) -> Option<Duration> {
        self.0.checked_duration_since(earlier.0)
    }
}

impl From<std::time::Instant> for Instant {
    fn from(at: std::time::Instant) -> Self {
        Instant(at)
    }
}

impl Add<Duration> for Instant {
    type Output = Instant;
    fn add(self, by: Duration) -> Instant {
        Instant(self.0 + by)
    }
}

impl AddAssign<Duration> for Instant {
    fn add_assign(&mut self, by: Duration) {
        self.0 += by;
    }
}

type Director = Box<dyn FnMut() + Send>;

/// What a test holds in its hands instead of time and chance; see the module.
pub struct Stage {
    begun: std::time::Instant,
    nanos: AtomicU64,
    director: Mutex<Option<Director>>,
    /// Orders the disk thread may still take.
    disk: AtomicU64,
    /// Orders it has not been given yet.
    kept: AtomicU64,
    /// How often the worker looked at the disk.
    looks: AtomicU64,
    /// Conversations it asked the disk for, and the look at which one was last put in its place.
    asked: AtomicU64,
    placed: AtomicU64,
    /// Answers of the disk thread the worker gets in one look, and those left of this look.
    a_look: AtomicU64,
    left: AtomicU64,
    /// The worker got as many as it may in the last look: there can be more.
    short: AtomicBool,
    /// Most states the disk thread ever held that nobody would release.
    strays: AtomicU64,
    stray_answers: AtomicU64,
}

impl std::fmt::Debug for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stage")
            .field("nanos", &self.nanos)
            .field("disk", &self.disk)
            .finish_non_exhaustive()
    }
}

impl Default for Stage {
    fn default() -> Self {
        Stage {
            begun: std::time::Instant::now(),
            nanos: AtomicU64::new(0),
            director: Mutex::new(None),
            disk: AtomicU64::new(u64::MAX),
            kept: AtomicU64::new(0),
            looks: AtomicU64::new(0),
            asked: AtomicU64::new(0),
            placed: AtomicU64::new(0),
            a_look: AtomicU64::new(u64::MAX),
            left: AtomicU64::new(u64::MAX),
            short: AtomicBool::new(false),
            strays: AtomicU64::new(0),
            stray_answers: AtomicU64::new(0),
        }
    }
}

impl Stage {
    /// The time. No two calls see the same, as on a real clock.
    pub fn now(&self) -> std::time::Instant {
        self.begun + Duration::from_nanos(self.nanos.fetch_add(1, Relaxed))
    }
    /// The time since the beginning.
    pub fn time(&self) -> Duration {
        Duration::from_nanos(self.nanos.load(Relaxed))
    }
    /// Moves the clock.
    pub fn advance(&self, by: Duration) {
        let nanos = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        self.nanos.fetch_add(nanos, Relaxed);
    }
    /// Calls `director` once in every round of the worker and whenever it waits, in its thread.
    pub fn direct(&self, director: impl FnMut() + Send + 'static) {
        *self.director.lock().unwrap_or_else(PoisonError::into_inner) = Some(Box::new(director));
    }
    /// How many more orders the disk thread may take: all at the beginning, none if it hangs.
    pub fn let_disk(&self, orders: u64) {
        self.disk.store(orders, Relaxed);
    }
    /// How many answers of the disk thread the worker gets each time it looks at the disk: all at
    /// the beginning. With few of them a conversation comes back over many rounds, as from a real
    /// disk, and anything can happen in between.
    pub fn let_answers(&self, a_look: u64) {
        self.a_look.store(a_look, Relaxed);
    }
    /// Pages and states that came while nobody waited for them, and conversations that could not be
    /// read. With files nobody damages there are none: somebody would get what belongs to another
    /// question, and at best read again what is on disk.
    pub fn stray_answers(&self) -> u64 {
        self.stray_answers.load(Relaxed)
    }
    /// Most states the disk thread ever held at once besides the one it writes and the one it
    /// found last. Their files would be kept until the program ends.
    pub fn held_for_nobody(&self) -> u64 {
        self.strays.load(Relaxed)
    }
    pub(crate) fn holds(&self, strays: usize) {
        self.strays.fetch_max(strays as u64, Relaxed);
    }
    /// Whether the worker gets one more answer in this look.
    pub(crate) fn one_more_answer(&self) -> bool {
        let left = self.left.load(Relaxed);
        self.short.store(left == 0, Relaxed);
        self.left.store(left.saturating_sub(1), Relaxed);
        left > 0
    }
    /// Orders that lie there and that the disk has not done, as of the last look of the worker.
    pub fn disk_owes(&self) -> u64 {
        self.kept.load(Relaxed)
    }
    /// Whether answers of the disk may lie there that the worker has not got yet.
    pub fn answers_wait(&self) -> bool {
        self.short.load(Relaxed)
    }
    /// How often the worker has looked at the disk. Between two looks it may call the director any
    /// number of times.
    pub fn disk_looks(&self) -> u64 {
        self.looks.load(Relaxed)
    }
    /// Conversations the disk was asked for, as of now and not of the last statistics.
    pub fn fetches_asked(&self) -> u64 {
        self.asked.load(Relaxed)
    }
    /// The look, counted from 1, at which a conversation from disk was last put in its place.
    pub fn last_placed(&self) -> u64 {
        self.placed.load(Relaxed)
    }
    /// Stops the worker at the beginning of every round until [`Rounds::go`] lets it on.
    pub fn rounds(self: &Arc<Self>) -> Rounds {
        let (go, may) = sync_channel::<()>(0);
        let (there, came) = sync_channel::<()>(0);
        self.direct(move || {
            // With nobody at the other end it runs freely, so that it can stop.
            if there.send(()).is_ok() {
                let _ = may.recv();
            }
        });
        Rounds {
            stage: Arc::clone(self),
            go,
            came,
            begun: false,
        }
    }
    /// Of `waiting` orders those that may go now.
    pub(crate) fn disk_takes(&self, waiting: usize) -> usize {
        let may = self.disk.load(Relaxed);
        let takes = may.min(waiting as u64);
        if may != u64::MAX {
            self.disk.store(may - takes, Relaxed);
        }
        self.kept.store(waiting as u64 - takes, Relaxed);
        takes as usize
    }
    fn step(&self) {
        // Taken out meanwhile: what the director does must not call it again.
        let taken = self
            .director
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(mut director) = taken {
            director();
            *self.director.lock().unwrap_or_else(PoisonError::into_inner) = Some(director);
        }
    }
}

/// The worker, one round at a time. Between two rounds it stands still: what a test finds then is
/// so, and what it sends is there at the beginning of the next round. Dropped, it lets the worker
/// run, so it has to go before the engine does: declare it after the engine, or a test that fails
/// hangs instead.
#[derive(Debug)]
pub struct Rounds {
    stage: Arc<Stage>,
    go: SyncSender<()>,
    came: Receiver<()>,
    begun: bool,
}

impl Rounds {
    /// Lets the worker do one round, which takes `time`, and waits until the next one begins.
    ///
    /// # Panics
    /// If the worker has ended or does not come back.
    pub fn go(&mut self, time: Duration) {
        /// Far more than a round takes anywhere.
        const STUCK: Duration = Duration::from_secs(120);
        if !self.begun {
            self.came.recv_timeout(STUCK).expect("the worker begins");
            self.begun = true;
        }
        self.stage.advance(time);
        self.go.send(()).expect("the worker is there");
        self.came.recv_timeout(STUCK).expect("the round ends");
    }
}

impl moe_draft::Clock for Stage {
    fn seconds(&self) -> f64 {
        self.time().as_secs_f64()
    }
}

/// The stage of this thread.
pub(crate) fn current() -> Option<Arc<Stage>> {
    STAGE.with(|s| s.borrow().clone())
}

/// From now on this thread is on a stage, if there is one.
pub(crate) fn enter(stage: Option<Arc<Stage>>) {
    STAGE.with(|s| *s.borrow_mut() = stage);
}

/// What the worker does with the disk, for a test that watches it.
#[derive(Clone, Copy)]
pub(crate) enum AtDisk {
    Looks,
    Asks,
    Places,
    /// Something came that fits no question, or could not be read.
    Strays,
}

pub(crate) fn at_disk(what: AtDisk) {
    let Some(stage) = current() else {
        return;
    };
    match what {
        AtDisk::Looks => {
            stage.looks.fetch_add(1, Relaxed);
            stage.left.store(stage.a_look.load(Relaxed), Relaxed);
        }
        AtDisk::Asks => _ = stage.asked.fetch_add(1, Relaxed),
        AtDisk::Strays => _ = stage.stray_answers.fetch_add(1, Relaxed),
        AtDisk::Places => stage.placed.store(stage.disk_looks(), Relaxed),
    }
}

/// A round of the worker begins.
pub(crate) fn step() {
    if let Some(stage) = current() {
        stage.step();
    }
}

/// [`Receiver::recv_timeout`].
pub(crate) fn recv_timeout<T>(rx: &Receiver<T>, wait: Duration) -> Result<T, RecvTimeoutError> {
    let Some(stage) = current() else {
        return rx.recv_timeout(wait);
    };
    let there = |tried| match tried {
        Ok(it) => Some(Ok(it)),
        Err(TryRecvError::Empty) => None,
        Err(TryRecvError::Disconnected) => Some(Err(RecvTimeoutError::Disconnected)),
    };
    if let Some(it) = there(rx.try_recv()) {
        return it;
    }
    stage.advance(wait);
    stage.step();
    there(rx.try_recv()).unwrap_or(Err(RecvTimeoutError::Timeout))
}
