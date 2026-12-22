//! Keeps the processor from falling asleep while the device computes.
//!
//! On a processor and GPU that share memory and one power budget the clocks of memory and
//! fabric can fall when the processor does nothing at all, and long prompts are bound by
//! memory. One core that wakes for a moment every few milliseconds keeps them up; a core that
//! computes all the time takes more from the budget than it brings. A thread of its own does
//! it: cutting the wait for the device into pieces gained less.
//!
//! Nothing here touches what is computed. Without work on the device nobody wakes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How the processor stays awake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stir {
    /// Microseconds awake.
    pub awake_us: u32,
    /// Microseconds from one waking to the next.
    pub every_us: u32,
}

impl Stir {
    /// Refuses what would never sleep or never wake.
    pub fn check(&self) -> Result<(), String> {
        if self.awake_us == 0 || self.every_us > 1_000_000 || self.awake_us * 2 > self.every_us {
            return Err(format!(
                "awake for {} of {} microseconds: at least one and at most half",
                self.awake_us, self.every_us
            ));
        }
        Ok(())
    }

    fn sleep(&self) -> Duration {
        Duration::from_micros(u64::from(self.every_us - self.awake_us))
    }
}

/// Busy for `time`.
fn awake(time: Duration) {
    let start = Instant::now();
    while start.elapsed() < time {
        for _ in 0..200 {
            std::hint::spin_loop();
        }
    }
}

/// After this long without work on the device the thread sleeps until there is some.
const IDLE: Duration = Duration::from_millis(50);

#[derive(Debug)]
struct Shared {
    start: Instant,
    /// Nanoseconds from `start` to the last sign of work.
    last: AtomicU64,
    /// The device has work now.
    busy: AtomicBool,
    parked: AtomicBool,
    stop: AtomicBool,
    /// Times the thread woke, for tests.
    woke: AtomicU64,
}

/// The thread that wakes.
#[derive(Debug)]
pub(crate) struct Stirrer {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Stirrer {
    pub(crate) fn new(stir: Stir) -> std::io::Result<Stirrer> {
        let shared = Arc::new(Shared {
            start: Instant::now(),
            last: AtomicU64::new(0),
            busy: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            woke: AtomicU64::new(0),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("moe-awake".into())
            .spawn(move || {
                let rests = || {
                    let now = s.start.elapsed().as_nanos() as u64;
                    let quiet = now.saturating_sub(s.last.load(Ordering::SeqCst));
                    !s.busy.load(Ordering::SeqCst) && quiet > IDLE.as_nanos() as u64
                };
                while !s.stop.load(Ordering::SeqCst) {
                    if rests() {
                        // Asked again after the note, which whoever brings work reads after
                        // telling: one of the two sees the other.
                        s.parked.store(true, Ordering::SeqCst);
                        if rests() && !s.stop.load(Ordering::SeqCst) {
                            std::thread::park();
                        }
                        s.parked.store(false, Ordering::SeqCst);
                        continue;
                    }
                    s.woke.fetch_add(1, Ordering::Relaxed);
                    awake(Duration::from_micros(u64::from(stir.awake_us)));
                    std::thread::sleep(stir.sleep());
                }
            })?;
        Ok(Stirrer {
            shared,
            thread: Some(thread),
        })
    }

    /// The device gets work (`true`) or has done it.
    pub(crate) fn work(&self, busy: bool) {
        let now = self.shared.start.elapsed().as_nanos() as u64;
        self.shared.last.store(now, Ordering::SeqCst);
        self.shared.busy.store(busy, Ordering::SeqCst);
        if busy
            && self.shared.parked.load(Ordering::SeqCst)
            && let Some(t) = &self.thread
        {
            t.thread().unpark();
        }
    }
}

impl Drop for Stirrer {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STIR: Stir = Stir {
        awake_us: 1000,
        every_us: 4000,
    };

    #[test]
    fn only_a_pattern_that_sleeps_and_wakes_is_taken() {
        assert!(STIR.check().is_ok());
        for (awake_us, every_us) in [(0, 4000), (3000, 4000), (1000, 2_000_000)] {
            let s = Stir { awake_us, every_us };
            assert!(s.check().is_err());
        }
    }

    #[test]
    fn the_thread_ends_in_every_state() {
        for (work, wait) in [(None, 0), (None, 200), (Some(true), 20), (Some(false), 200)] {
            let s = Stirrer::new(STIR).unwrap();
            if let Some(busy) = work {
                s.work(busy);
            }
            std::thread::sleep(Duration::from_millis(wait));
            let shared = Arc::downgrade(&s.shared);
            let start = Instant::now();
            drop(s);
            assert!(start.elapsed() < Duration::from_secs(5));
            assert!(
                shared.upgrade().is_none(),
                "the thread still holds its state"
            );
        }
    }

    #[test]
    fn the_thread_wakes_with_work_and_rests_without() {
        let s = Stirrer::new(STIR).unwrap();
        let woke = || s.shared.woke.load(Ordering::Relaxed);
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(300) {
            s.work(true);
            std::thread::sleep(Duration::from_millis(5));
            s.work(false);
        }
        let busy = woke();
        assert!(busy > 5, "{busy}");
        std::thread::sleep(IDLE * 6);
        let rest = woke();
        std::thread::sleep(IDLE * 6);
        assert_eq!(woke(), rest, "awake without work");
        // One long piece of work, longer than the thread waits before it rests.
        s.work(true);
        std::thread::sleep(IDLE * 3);
        let start = Instant::now();
        let rest = woke();
        while woke() == rest {
            assert!(start.elapsed() < Duration::from_secs(5), "never woke again");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
