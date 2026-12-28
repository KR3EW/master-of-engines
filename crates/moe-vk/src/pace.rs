//! Where the time between two submissions of writing goes ([`moe_core::WriteTimes`]).
//!
//! Four moments of every step are noted: the fence is done, the results are read, the tables of
//! the next step are written, it is handed over; and the call in between, which tells the work of
//! the caller from that of the backend. A clock reading each, so this is always on.

use moe_core::WriteTimes;
use std::time::Instant;

/// A longer time without a call is waiting for a request.
const PAUSE_S: f64 = 0.05;

/// A moment of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mark {
    /// The caller asks for a pass, or for a draft.
    Asked { draft: bool },
    /// Everything the submission reads is written.
    Ready,
    /// It is handed over.
    Sent,
    /// Its fence is done.
    Done,
    /// The results are read, the caller goes on.
    Read,
}

#[derive(Debug, Default)]
pub(crate) struct Pace {
    /// The last mark; none after work that is not writing.
    last: Option<Instant>,
    /// Between `Asked` and `Read`.
    writing: bool,
    sum: WriteTimes,
}

impl Pace {
    pub(crate) fn mark(&mut self, mark: Mark) {
        self.mark_at(mark, Instant::now());
    }

    fn mark_at(&mut self, mark: Mark, now: Instant) {
        let asked = matches!(mark, Mark::Asked { .. });
        if asked {
            // The warm-up is no writing.
            self.writing = !crate::audit::in_warmup();
        }
        if !self.writing {
            self.last = None;
            return;
        }
        let spent = self.last.replace(now).map_or(0.0, |last| {
            now.saturating_duration_since(last).as_secs_f64()
        });
        let sum = &mut self.sum;
        match mark {
            Mark::Asked { draft } => {
                if spent > PAUSE_S {
                    sum.pauses += 1;
                } else {
                    sum.engine_s += spent;
                }
                if draft {
                    sum.drafts += 1;
                } else {
                    sum.passes += 1;
                }
            }
            Mark::Ready => sum.tables_s += spent,
            Mark::Sent => {
                sum.submissions += 1;
                sum.submit_s += spent;
            }
            Mark::Done => sum.device_s += spent,
            Mark::Read => {
                sum.read_s += spent;
                self.writing = false;
            }
        }
    }

    /// The call turned out to read a prompt: it is not counted further.
    pub(crate) fn leave(&mut self) {
        self.writing = false;
        self.last = None;
    }

    pub(crate) fn times(&self) -> WriteTimes {
        self.sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_parts_add_up_and_waiting_for_requests_is_none_of_them() {
        let start = Instant::now();
        let mut at = 0;
        let mut p = Pace::default();
        let mut go = |p: &mut Pace, us: u64, mark| {
            at += us;
            p.mark_at(mark, start + Duration::from_micros(at));
        };
        for draft in [true, false] {
            go(&mut p, 5, Mark::Asked { draft });
            go(&mut p, 40, Mark::Ready);
            go(&mut p, 10, Mark::Sent);
            go(&mut p, 1000, Mark::Done);
            go(&mut p, 20, Mark::Read);
        }
        // A pass in two submissions after a request came in.
        go(&mut p, 900_000, Mark::Asked { draft: false });
        for _ in 0..2 {
            go(&mut p, 40, Mark::Ready);
            go(&mut p, 10, Mark::Sent);
            go(&mut p, 1000, Mark::Done);
        }
        go(&mut p, 20, Mark::Read);
        // Other work of the device, then a call.
        go(&mut p, 7, Mark::Ready);
        go(&mut p, 7, Mark::Done);
        go(&mut p, 7, Mark::Asked { draft: false });
        let t = p.times();
        assert_eq!((t.passes, t.drafts, t.submissions, t.pauses), (3, 1, 4, 1));
        let near = |a: f64, us: f64| assert!((a * 1e6 - us).abs() < 0.01, "{a} {us}");
        near(t.device_s, 4000.0);
        near(t.read_s, 60.0);
        near(t.engine_s, 5.0);
        near(t.tables_s, 160.0);
        near(t.submit_s, 40.0);
        near(t.waiting_s(), 265.0);
    }

    /// What the marks of a step cost, printed; the bound is far above any machine's clock.
    #[test]
    fn a_mark_costs_next_to_nothing() {
        let mut p = Pace::default();
        const STEPS: u32 = 100_000;
        let start = Instant::now();
        for _ in 0..STEPS {
            p.mark(Mark::Asked { draft: false });
            p.mark(Mark::Ready);
            p.mark(Mark::Sent);
            p.mark(Mark::Done);
            p.mark(Mark::Read);
        }
        let ns = start.elapsed().as_nanos() as f64 / f64::from(STEPS);
        println!("{ns:.0} ns for the marks of a step");
        assert_eq!(p.times().passes, u64::from(STEPS));
        assert!(ns < 50_000.0);
    }
}
