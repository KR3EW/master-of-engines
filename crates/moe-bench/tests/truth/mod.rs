//! Measured times against what the toy server really did.
//!
//! A machine that stands still for a moment delays a token between the server that sent it and the
//! client that reads it. That can only make an arrival late, never early. So two things are
//! checked:
//!
//! * no repetition, however disturbed, has a token earlier than it was sent;
//! * the best repetition is close to the truth. A measurement that is always wrong has none.
//!
//! The time between two tokens is no such one-way measure: if the first one arrives late, it comes
//! out too short. It is therefore taken together with the delay of the first token, and only a
//! repetition whose first token came in time says something about closeness.
//!
//! [`settle`] repeats until every value was close once. Then it proves on the same numbers that it
//! would have noticed a value that is a tenth too short or always a tenth too long.
#![allow(dead_code)]

/// How far the best repetition may be from the truth, in percent.
pub const CLOSE: f64 = 5.0;
/// Repetitions of a whole measurement before it counts as wrong.
const ROUNDS: usize = 20;
/// Seconds: the clock is read in nanoseconds, and reports round to a thousandth of their unit.
const ROUNDING: f64 = 5e-6;

/// A measured time beside the true one, in seconds.
#[derive(Debug, Clone)]
pub struct Timed {
    name: &'static str,
    measured: f64,
    /// How late the first token was, for a time that starts with it.
    late: f64,
    /// The shortest `measured + late` that is possible.
    least: f64,
    truth: f64,
    close_pct: f64,
}

impl Timed {
    /// From the request to a token.
    pub fn arrival(name: &'static str, measured: f64, sent: f64) -> Timed {
        Timed {
            name,
            measured,
            late: 0.0,
            least: sent,
            truth: sent,
            close_pct: CLOSE,
        }
    }

    /// From the first token to a later one. `late`: how long after it was sent the first one came.
    pub fn since_first(name: &'static str, measured: f64, late: f64, truth: f64) -> Timed {
        Timed {
            late,
            ..Timed::arrival(name, measured, truth)
        }
    }

    pub fn at_least(self, least: f64) -> Timed {
        Timed { least, ..self }
    }

    pub fn within(self, close_pct: f64) -> Timed {
        Timed { close_pct, ..self }
    }

    fn too_early(&self) -> bool {
        self.measured + self.late < self.least - ROUNDING
    }

    fn close(&self) -> bool {
        let most = self.truth * self.close_pct / 100.0;
        (self.measured + self.late - self.truth).abs() <= most && self.late <= most
    }

    fn times(&self, factor: f64) -> Timed {
        Timed {
            measured: self.measured * factor,
            ..self.clone()
        }
    }
}

/// `Err`: a value no delay explains. `Ok`: the names that were not close in any repetition.
pub fn judge(all: &[Timed]) -> Result<Vec<&'static str>, String> {
    if let Some(t) = all.iter().find(|t| t.too_early()) {
        return Err(format!("measured faster than it was sent: {t:?}"));
    }
    let mut open: Vec<&'static str> = all.iter().map(|t| t.name).collect();
    open.sort_unstable();
    open.dedup();
    open.retain(|name| !all.iter().any(|t| t.name == *name && t.close()));
    Ok(open)
}

/// The same values with those of one name off by a factor.
fn distorted(all: &[Timed], name: &str, factor: f64) -> Vec<Timed> {
    let one = |t: &Timed| match t.name == name {
        true => t.times(factor),
        false => t.clone(),
    };
    all.iter().map(one).collect()
}

/// Repeats `measure` until every value was close to the truth once.
///
/// # Panics
/// If a value is impossible, or none of the repetitions was close, or a wrong value would not
/// have been noticed.
pub fn settle(mut measure: impl FnMut() -> Vec<Timed>) {
    let mut all = Vec::new();
    for round in 1..=ROUNDS {
        all.extend(measure());
        assert!(!all.is_empty(), "nothing was measured");
        let open = judge(&all).unwrap_or_else(|why| panic!("{why}"));
        if open.is_empty() {
            break;
        }
        eprintln!("round {round}: {open:?} not close yet, measuring again");
        assert!(
            round < ROUNDS,
            "never close to the truth: {open:?}\n{all:#?}"
        );
    }
    let mut names: Vec<&'static str> = all.iter().map(|t| t.name).collect();
    names.sort_unstable();
    names.dedup();
    for name in names {
        let short = judge(&distorted(&all, name, 0.9));
        assert!(short.is_err(), "{name}: a tenth too short goes unnoticed");
        let long = judge(&distorted(&all, name, 1.1));
        assert_eq!(long, Ok(vec![name]), "a tenth too long goes unnoticed");
    }
}
