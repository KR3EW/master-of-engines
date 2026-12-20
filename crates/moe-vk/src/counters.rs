//! Counters the engine keeps about its own work: bytes of weights read,
//! dispatches, submissions and their durations.

use serde_json::{Value, json};

/// What one replay of a recorded sequence did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PassStats {
    /// Submissions made.
    pub submissions: u32,
    /// Dispatch commands contained in those submissions.
    pub dispatches: u32,
    /// Duration of every submission in seconds (measured mode), or one entry
    /// with the total (batched mode).
    pub seconds: Vec<f64>,
    /// Wall-clock time of the whole pass in seconds.
    pub total_s: f64,
    /// Longest single measurement in `seconds`.
    pub longest_s: f64,
    /// Number of measurements above the soft budget.
    pub over_budget: u32,
    /// Bytes of weights the kernels of this pass read (filled in by the
    /// kernel layer; zero for raw command lists).
    pub weight_bytes: u64,
}

impl PassStats {
    pub(crate) fn finish(&mut self, total_s: f64, budget_s: f64) {
        self.total_s = total_s;
        if self.seconds.is_empty() {
            self.seconds.push(total_s);
        }
        self.longest_s = self.seconds.iter().copied().fold(0.0, f64::max);
        self.over_budget = self.seconds.iter().filter(|s| **s > budget_s).count() as u32;
    }

    /// Weight bytes per second of this pass (0 when nothing was read).
    pub fn bytes_per_second(&self) -> f64 {
        if self.total_s > 0.0 {
            self.weight_bytes as f64 / self.total_s
        } else {
            0.0
        }
    }
}

/// Running totals since the device was opened or the counters were reset.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counters {
    /// Passes (replays of a recorded sequence).
    pub passes: u64,
    /// Submissions.
    pub submissions: u64,
    /// Dispatch commands.
    pub dispatches: u64,
    /// Bytes of weights read by kernels.
    pub weight_bytes: u64,
    /// Sum of all pass durations in seconds.
    pub seconds: f64,
    /// Longest single submission in seconds.
    pub longest_submission_s: f64,
    /// Submissions above the soft budget.
    pub over_budget: u64,
    /// The most recent pass.
    pub last: PassStats,
}

impl Counters {
    pub(crate) fn add_pass(&mut self, p: &PassStats) {
        self.passes += 1;
        self.submissions += u64::from(p.submissions);
        self.dispatches += u64::from(p.dispatches);
        self.seconds += p.total_s;
        self.longest_submission_s = self.longest_submission_s.max(p.longest_s);
        self.over_budget += u64::from(p.over_budget);
        self.last = p.clone();
    }

    /// Adds weight bytes read by the most recent pass.
    pub fn add_weight_bytes(&mut self, bytes: u64) {
        self.weight_bytes += bytes;
        self.last.weight_bytes += bytes;
    }

    /// Sets everything back to zero.
    pub fn reset(&mut self) {
        *self = Counters::default();
    }

    /// The counters as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "passes": self.passes,
            "submissions": self.submissions,
            "dispatches": self.dispatches,
            "weight_bytes": self.weight_bytes,
            "seconds": self.seconds,
            "longest_submission_s": self.longest_submission_s,
            "over_budget": self.over_budget,
        })
    }
}
