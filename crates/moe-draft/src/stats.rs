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
    /// Valid proposed nodes before row selection, by depth.
    pub proposed_by_depth: Vec<u64>,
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
    /// The same proposed tokens by the confidence their source claimed: depth 1, depth 2 and
    /// all deeper ones, each in [`CLAIM_BINS`](crate::CLAIM_BINS) bins of equal width over
    /// `0..=1` (index `(min(depth, 3) - 1) * CLAIM_BINS + bin`). Together with
    /// `scored_hits_by_claim` this is the calibration of the source: how often a token with a
    /// claim in a bin was right.
    pub scored_by_claim: Vec<u64>,
    /// Of those, tokens that were right.
    pub scored_hits_by_claim: Vec<u64>,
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

/// Passes that tried a width ([`Driver::probe_next`](crate::Driver::probe_next)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WidthProbe {
    /// Rows the passes really had.
    pub rows: usize,
    /// How many such passes ran.
    pub passes: u64,
    /// Of those, passes whose time counted (not the first use of a program, not a hiccup).
    pub measured: u64,
}

/// First tokens that were expected ([`Driver::set_opening`](crate::Driver::set_opening)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpeningStats {
    /// Rows spent on them, one per answer.
    pub rows: u64,
    /// Of those, rows whose token was right: each saved the answer a pass.
    pub accepted: u64,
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
    /// Passes with draft rows of which none was accepted (counted per conversation and pass).
    pub fruitless_passes: u64,
    /// Per source; index 0 is the model's own draft head.
    pub sources: Vec<SourceStats>,
    /// Copied chains ([`CopyConfig`](crate::CopyConfig)); their rows are in no source.
    pub copy: crate::copy::CopyStats,
    /// Expected first tokens ([`Driver::set_opening`](crate::Driver::set_opening)); their rows
    /// are in no source.
    pub opening: OpeningStats,
    /// Passes whose draft step was left out ([`crate::DriverConfig::sure_source`]).
    pub sure_passes: u64,
    /// Passes that tried a width, by their rows.
    pub width_probes: Vec<WidthProbe>,
    /// Passes that computed the drafts at hand to learn what so many rows take
    /// ([`Gate::set_draft_probes`](crate::Gate::set_draft_probes)).
    pub draft_probes: u64,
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

/// Depths the claim statistics tell apart ([`SourceStats::scored_by_claim`]).
pub(crate) const CLAIM_STAT_DEPTHS: usize = 3;

/// Counts a scored token in the claim statistics.
pub(crate) fn bump_claim(stats: &mut SourceStats, depth: u32, bin: usize, hit: bool) {
    let bins = crate::gate::CLAIM_BINS;
    let size = CLAIM_STAT_DEPTHS * bins;
    if stats.scored_by_claim.len() < size {
        stats.scored_by_claim.resize(size, 0);
        stats.scored_hits_by_claim.resize(size, 0);
    }
    let d = (depth.max(1) as usize - 1).min(CLAIM_STAT_DEPTHS - 1);
    let i = d * bins + bin.min(bins - 1);
    stats.scored_by_claim[i] += 1;
    if hit {
        stats.scored_hits_by_claim[i] += 1;
    }
}

/// Counts a pass that tried a width.
pub(crate) fn count_probe(probes: &mut Vec<WidthProbe>, rows: usize, measured: bool) {
    let at = probes.partition_point(|p| p.rows < rows);
    if probes.get(at).is_none_or(|p| p.rows != rows) {
        let new = WidthProbe {
            rows,
            ..WidthProbe::default()
        };
        probes.insert(at, new);
    }
    probes[at].passes += 1;
    probes[at].measured += u64::from(measured);
}

pub(crate) fn bump(v: &mut Vec<u64>, depth: u32) {
    let i = depth.saturating_sub(1) as usize;
    if v.len() <= i {
        v.resize(i + 1, 0);
    }
    v[i] += 1;
}
