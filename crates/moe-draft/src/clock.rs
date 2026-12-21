//! The clock the driver times passes with.
//!
//! The gate learns what a pass and a draft step cost from the time they took. In
//! production that is the time of the machine ([`MonotonicClock`]). A test that
//! checks what the gate does with given costs sets the time itself
//! ([`ManualClock`]): its backend advances the clock by the cost of every pass
//! instead of sleeping, so that the outcome does not depend on how exactly the
//! machine sleeps or how busy it is.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// A source of time for measuring passes.
pub trait Clock: Send + Sync + std::fmt::Debug {
    /// Seconds since a fixed start of the clock's own choice; never decreases.
    fn seconds(&self) -> f64;
}

/// A clock shared between the driver and whoever else times with it.
pub type SharedClock = Arc<dyn Clock>;

/// The monotonic clock of the machine, counted from its creation.
#[derive(Debug, Clone, Copy)]
pub struct MonotonicClock(Instant);

impl MonotonicClock {
    /// A clock that starts now.
    pub fn new() -> Self {
        Self(Instant::now())
    }

    /// The same, shared.
    pub fn shared() -> SharedClock {
        Arc::new(Self::new())
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn seconds(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

/// A clock that only moves when it is told to: for tests with given costs.
#[derive(Debug, Default)]
pub struct ManualClock {
    nanos: AtomicU64,
}

impl ManualClock {
    /// A clock at zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Moves the clock forward.
    pub fn advance(&self, by: Duration) {
        let nanos = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        // Saturating: a clock at its end stays there.
        let mut now = self.nanos.load(Ordering::Relaxed);
        while let Err(seen) = self.nanos.compare_exchange_weak(
            now,
            now.saturating_add(nanos),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            now = seen;
        }
    }

    /// The time the clock shows.
    pub fn now(&self) -> Duration {
        Duration::from_nanos(self.nanos.load(Ordering::Relaxed))
    }
}

impl Clock for ManualClock {
    fn seconds(&self) -> f64 {
        self.now().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manual_clock_moves_only_when_told() {
        let clock = ManualClock::new();
        assert_eq!(clock.seconds(), 0.0);
        clock.advance(Duration::from_millis(3));
        clock.advance(Duration::from_micros(500));
        assert_eq!(clock.now(), Duration::from_micros(3500));
        assert!((clock.seconds() - 0.0035).abs() < 1e-12);
        clock.advance(Duration::MAX);
        assert_eq!(clock.now(), Duration::from_nanos(u64::MAX));
    }

    #[test]
    fn the_monotonic_clock_does_not_run_backwards() {
        let clock = MonotonicClock::new();
        let a = clock.seconds();
        let b = clock.seconds();
        assert!(a >= 0.0 && b >= a);
    }
}
