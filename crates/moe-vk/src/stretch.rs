//! Waiting for the device without falling asleep at the end.
//!
//! A pass takes about as long as the one before. A thread that sleeps until the fence wakes up
//! on a cold core, and everything between two submissions runs on it. This one sleeps until
//! shortly before the expected end and then asks for the rest of the time. Only the waiting
//! changes: the deadline of a submission counts from the same moment and has the same length.

/// How long past the expected end the thread goes on asking before it sleeps again.
const LATE_NS: u64 = 1_000_000;

/// A wait of at most `limit` nanoseconds for something that took `expected` last time (0: not
/// known) and is asked for from `lead` before that on (0: never). `sleep` waits for at most the
/// given time, `ask` does not wait; both tell whether it is done. `false`: the limit is over.
pub(crate) fn wait<E>(
    (expected, lead, limit): (u64, u64, u64),
    now: impl Fn() -> u64,
    mut sleep: impl FnMut(u64) -> Result<bool, E>,
    mut ask: impl FnMut() -> Result<bool, E>,
) -> Result<bool, E> {
    let start = now();
    let spent = || now().saturating_sub(start);
    if expected > 0 && lead > 0 && expected < limit {
        let first = expected.saturating_sub(lead);
        if first > 0 && sleep(first)? {
            return Ok(true);
        }
        let end = (expected + LATE_NS).min(limit);
        while spent() < end {
            if ask()? {
                return Ok(true);
            }
            for _ in 0..50 {
                std::hint::spin_loop();
            }
        }
    }
    sleep(limit.saturating_sub(spent()))
}

/// What to expect next: near the last one, without following a single slow one.
pub(crate) fn expect(before: u64, took: u64) -> u64 {
    if before == 0 {
        took
    } else {
        before - before / 4 + took / 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A clock that moves with every question, and something done at `done`.
    fn run(expected: u64, lead: u64, limit: u64, done: u64) -> (bool, u64, Vec<u64>, u32) {
        let clock = Cell::new(500u64);
        let (sleeps, asked) = (RefCell::new(Vec::new()), Cell::new(0));
        let ended = wait::<()>(
            (expected, lead, limit),
            || clock.get(),
            |ns| {
                sleeps.borrow_mut().push(ns);
                let at = clock.get() - 500;
                clock.set(500 + (at + ns).min(done.max(at)));
                Ok(clock.get() - 500 >= done)
            },
            || {
                asked.set(asked.get() + 1);
                clock.set(clock.get() + 1000);
                Ok(clock.get() - 500 >= done)
            },
        );
        (
            ended.unwrap(),
            clock.get() - 500,
            sleeps.into_inner(),
            asked.get(),
        )
    }

    const MS: u64 = 1_000_000;

    #[test]
    fn asks_near_the_expected_end_only() {
        let (ended, at, sleeps, asked) = run(20 * MS, MS, 300 * MS, 20 * MS + 100_000);
        assert!(ended && at < 20 * MS + 102_000);
        assert_eq!(sleeps, [19 * MS]);
        assert!(asked > 1000);
        // Done before the thread asks at all.
        assert_eq!(run(20 * MS, MS, 300 * MS, 5 * MS).3, 0);
    }

    #[test]
    fn a_late_end_and_the_limit_are_met_asleep() {
        let (ended, at, sleeps, _) = run(20 * MS, MS, 300 * MS, 100 * MS);
        assert!(ended && at == 100 * MS);
        assert_eq!(sleeps.len(), 2);
        let (ended, at, ..) = run(20 * MS, MS, 300 * MS, 900 * MS);
        assert!(!ended && at <= 300 * MS + 1000);
        // Expected beyond the limit, nothing known, or switched off: one plain wait.
        for (expected, lead) in [(400 * MS, MS), (0, MS), (20 * MS, 0)] {
            let (ended, at, sleeps, asked) = run(expected, lead, 300 * MS, 900 * MS);
            assert!(!ended && at == 300 * MS);
            assert_eq!((sleeps, asked), (vec![300 * MS], 0));
        }
    }

    #[test]
    fn errors_come_through() {
        let r = wait((20, 10, 300), || 0, |_| Ok(false), || Err("lost"));
        assert_eq!(r, Err("lost"));
        assert_eq!(expect(0, 7), 7);
        assert_eq!(expect(20 * MS, 40 * MS), 25 * MS);
    }
}
