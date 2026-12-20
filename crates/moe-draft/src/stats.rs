//! Counters of the driver.

use crate::gate::CostTable;

/// Counters of one draft source. Depth 1 is the first draft token after the
/// mandatory row; index 0 of the `*_by_depth` vectors is depth 1.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceStats {
    /// Name of the source.
    pub name: String,
    /// Proposals received.
    pub proposals: u64,
    /// Tokens in those proposals (draft steps).
    pub proposed_tokens: u64,
    /// Time the source reported for its proposals, in seconds.
    pub draft_cost_s: f64,
    /// Rows computed for this source's tokens, by depth.
    pub rows_by_depth: Vec<u64>,
    /// Of those, rows whose token was accepted, by depth.
    pub accepted_by_depth: Vec<u64>,
    /// Proposed tokens whose predecessor turned out right, whether or not a
    /// row was spent on them, by depth.
    pub scored_by_depth: Vec<u64>,
    /// Of those, tokens that were right, by depth.
    pub scored_hits_by_depth: Vec<u64>,
}

impl SourceStats {
    /// Rows computed for this source.
    pub fn rows(&self) -> u64 {
        self.rows_by_depth.iter().sum()
    }

    /// Accepted tokens of this source.
    pub fn accepted(&self) -> u64 {
        self.accepted_by_depth.iter().sum()
    }
}

/// Counters of a [`Driver`](crate::Driver).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    /// Passes run.
    pub passes: u64,
    /// Rows computed (mandatory plus draft).
    pub rows: u64,
    /// Mandatory rows (one per active conversation and pass).
    pub mandatory_rows: u64,
    /// Draft rows computed.
    pub draft_rows: u64,
    /// Draft rows whose token was accepted.
    pub accepted_draft_rows: u64,
    /// Rows computed and thrown away.
    pub discarded_rows: u64,
    /// Tokens generated.
    pub tokens: u64,
    /// Per source; index 0 is the model's own draft head.
    pub sources: Vec<SourceStats>,
}

impl Stats {
    /// Tokens per pass.
    pub fn tokens_per_pass(&self) -> f64 {
        if self.passes == 0 {
            0.0
        } else {
            self.tokens as f64 / self.passes as f64
        }
    }

    /// Time the counted work takes under `cost`: passes, rows and the draft
    /// costs reported by the sources.
    pub fn modelled_seconds(&self, cost: &CostTable) -> f64 {
        self.passes as f64 * cost.pass_base_s
            + self.rows as f64 * cost.row_s
            + self.sources.iter().map(|s| s.draft_cost_s).sum::<f64>()
    }
}

pub(crate) fn bump(v: &mut Vec<u64>, depth: u32) {
    let i = depth.saturating_sub(1) as usize;
    if v.len() <= i {
        v.resize(i + 1, 0);
    }
    v[i] += 1;
}
