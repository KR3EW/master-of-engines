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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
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
    /// Of `waiting` orders those that may go now.
    pub(crate) fn disk_takes(&self, waiting: usize) -> usize {
        let may = self.disk.load(Relaxed);
        let takes = may.min(waiting as u64);
        if may != u64::MAX {
            self.disk.store(may - takes, Relaxed);
        }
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
