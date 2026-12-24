//! The prefill planner: cuts the pieces of a chunk into submissions that
//! stay below the time budget (0.3 s by default), at sublayer boundaries and,
//! where a piece alone is too long, inside it along its tiles or rows; and
//! runs them one after the other with a hook between two submissions, where
//! a caller may run a write round of another conversation (interleaving).
//!
//! Every submission is its own recorded program, so a submission is the
//! unit of interruption. Cutting changes no bit: tiles and rows are
//! independent outputs, and the GDP state kernels continue in place.

use std::time::Instant;

use crate::device::{Gpu, RunMode};
use crate::error::{Error, Result};
use crate::seq::{Program, Stage};

#[path = "prefill_reuse.rs"]
pub(crate) mod reuse;

use super::kern::PC_UNIT_OFFSET;
use super::ops::{Cut, Live, Piece};

/// A group of pieces between two points where interruption is natural (a
/// sublayer). Interruption is also possible between two submissions inside
/// a group.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// Name for reports.
    pub label: String,
    /// The pieces in order.
    pub pieces: Vec<Piece>,
}

/// One planned submission.
#[derive(Debug, Clone, PartialEq)]
pub struct Planned {
    /// Label of the group the submission starts in.
    pub label: String,
    /// Stages; stage `i` takes its live count from `live[i]` (count source `i`).
    pub stages: Vec<Stage>,
    /// Live units per stage (count source).
    pub live: Vec<u32>,
    /// Estimated seconds.
    pub est_s: f64,
}

/// Where the planner stopped between two submissions (handed to the hook).
#[derive(Debug, Clone, PartialEq)]
pub struct Interruption {
    /// Submissions done so far in this chunk.
    pub done: usize,
    /// Submissions in total.
    pub total: usize,
    /// Label of the next submission.
    pub next: String,
    /// Seconds since the chunk started.
    pub elapsed_s: f64,
}

/// What running a planned chunk did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunStats {
    /// Submissions.
    pub submissions: u32,
    /// Dispatches with work.
    pub dispatches: u32,
    /// Duration of every submission (seconds, measured around submit and fence).
    pub seconds: Vec<f64>,
    /// Longest submission.
    pub longest_s: f64,
    /// Calls of the hook.
    pub interruptions: u32,
    /// Wall clock of the chunk, hook calls excluded.
    pub total_s: f64,
    /// Seconds spent in the hook.
    pub hook_s: f64,
    /// Seconds spent recording programs.
    pub record_s: f64,
}

/// End of the label of a stage that is planned in full and mostly finds nothing to do. Such
/// stages share no submission with others: the time of an idle one would teach the planner that
/// the others are fast, and that a busy one is.
pub(crate) const RARE: &str = " (rare)";

/// Whether a stage is marked [`RARE`].
pub(super) fn rare(stage: &Stage) -> bool {
    matches!(stage, Stage::Work(w) | Stage::Indirect { work: w, .. } if w.label.contains(RARE))
}

/// Whether `stage` may join a submission that begins with `first`.
pub(super) fn joins(first: Option<&Stage>, stage: &Stage) -> bool {
    first.is_none_or(|f| rare(f) == rare(stage))
}

fn est_of(stage: &Stage, units: u32, dispatch_s: f64) -> f64 {
    match stage {
        Stage::Work(w) => f64::from(units) * w.seconds_per_unit + dispatch_s,
        Stage::Indirect { work, .. } => {
            f64::from(work.max_units) * work.seconds_per_unit + dispatch_s
        }
        _ => 0.0,
    }
}

/// Cuts a piece into parts that each fit the budget.
fn cut_piece(piece: &Piece, rows: u32, budget: f64, dispatch_s: f64) -> Result<Vec<(Stage, u32)>> {
    let room = budget - dispatch_s;
    match (&piece.stage, piece.cut) {
        (Stage::Work(w), Cut::Units) => {
            let units = match piece.live {
                Live::Fixed(n) => n,
                Live::Rows => rows,
            };
            if units == 0 {
                return Ok(Vec::new());
            }
            let per = if w.seconds_per_unit <= 0.0 {
                units
            } else {
                // A unit above the budget runs alone (see `plan`).
                let c = (room / w.seconds_per_unit).floor().max(1.0);
                (c as u32).min(units)
            };
            let per = per.min(crate::seq::MAX_UNITS_PER_DISPATCH);
            let mut out = Vec::new();
            let mut first = 0;
            while first < units {
                let cap = per.min(units - first);
                let mut part = w.clone();
                part.pc[PC_UNIT_OFFSET] = w.pc[PC_UNIT_OFFSET] + first;
                part.max_units = cap;
                part.barrier_before = w.barrier_before && first == 0;
                part.label = format!("{} [{first}+{cap}]", w.label);
                out.push((Stage::Work(part), cap));
                first += cap;
            }
            Ok(out)
        }
        (Stage::Work(w), Cut::Rows | Cut::Span(..)) => {
            // The rows of the piece: fewer than those of the chunk for a part of it.
            let rows = match w.pc[11] {
                0 => rows,
                n => n.min(rows),
            };
            // A stretch keeps its place in the order; what follows of it waits as ever.
            let (start, rows, waits) = match piece.cut {
                Cut::Span(first, n) => (first, n.min(rows.saturating_sub(first)), w.barrier_before),
                _ => (0, rows, true),
            };
            if rows == 0 {
                return Ok(Vec::new());
            }
            let units = match piece.live {
                Live::Fixed(n) => n,
                Live::Rows => rows,
            };
            let per = if piece.row_seconds <= 0.0 {
                rows
            } else {
                let c = (room / piece.row_seconds).floor().max(1.0);
                (c as u32).min(rows)
            };
            let mut out = Vec::new();
            let mut first = 0;
            while first < rows {
                let n = per.min(rows - first);
                let mut part = w.clone();
                part.pc[10] = start + first;
                part.pc[11] = n;
                part.seconds_per_unit = piece.row_seconds * f64::from(n) / f64::from(units.max(1));
                part.barrier_before = waits || first > 0;
                part.label = format!("{} rows {}+{n}", w.label, start + first);
                out.push((Stage::Work(part), units));
                first += n;
            }
            Ok(out)
        }
        (Stage::Work(w), Cut::Never) => {
            let units = match piece.live {
                Live::Fixed(n) => n,
                Live::Rows => rows,
            };
            if units == 0 {
                return Ok(Vec::new());
            }
            Ok(vec![(Stage::Work(w.clone()), units)])
        }
        (s, _) => Ok(vec![(s.clone(), 0)]),
    }
}

/// Plans a chunk of `rows` rows: every submission is estimated at no more
/// than `budget` seconds (a single part above it is refused).
pub fn plan(groups: &[Group], rows: u32, budget: f64, dispatch_s: f64) -> Result<Vec<Planned>> {
    let mut out: Vec<Planned> = Vec::new();
    let mut cur = Planned {
        label: String::new(),
        stages: Vec::new(),
        live: Vec::new(),
        est_s: 0.0,
    };
    for g in groups {
        for piece in &g.pieces {
            for (stage, live) in cut_piece(piece, rows, budget, dispatch_s)? {
                // A part estimated above the budget (it cannot be cut
                // further) gets a submission of its own; the device's abort
                // limit still guards the run.
                let est = match &stage {
                    // Copies carry their estimate in the piece.
                    Stage::Copy { .. } => piece.row_seconds,
                    _ => est_of(&stage, live, dispatch_s),
                };
                if !cur.stages.is_empty()
                    && (cur.est_s + est > budget || !joins(cur.stages.first(), &stage))
                {
                    out.push(std::mem::replace(
                        &mut cur,
                        Planned {
                            label: String::new(),
                            stages: Vec::new(),
                            live: Vec::new(),
                            est_s: 0.0,
                        },
                    ));
                }
                if cur.stages.is_empty() {
                    cur.label = g.label.clone();
                }
                let mut stage = stage;
                let idx = cur.stages.len();
                if let Stage::Work(w) | Stage::Indirect { work: w, .. } = &mut stage {
                    w.count_source = idx;
                }
                cur.stages.push(stage);
                cur.live.push(live);
                cur.est_s += est;
            }
        }
    }
    if !cur.stages.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// A planned chunk, recorded: one program per submission.
#[derive(Debug)]
pub struct Recorded {
    /// The plan.
    pub planned: Vec<Planned>,
    programs: Vec<Program>,
    /// Seconds spent recording.
    pub record_s: f64,
}

impl Recorded {
    /// Records the planned submissions.
    pub fn record(gpu: &mut Gpu, planned: Vec<Planned>, dispatch_s: f64) -> Result<Recorded> {
        Self::record_with(gpu, planned, |gpu, p| {
            Program::build(gpu, &p.stages, dispatch_s)
        })
    }
    fn record_with(
        gpu: &mut Gpu,
        planned: Vec<Planned>,
        mut build: impl FnMut(&mut Gpu, &Planned) -> Result<Program>,
    ) -> Result<Recorded> {
        let t = Instant::now();
        let mut programs = Vec::with_capacity(planned.len());
        for p in &planned {
            let made = crate::seq::check_counts(&p.stages, &p.live)
                .map_err(|e| Error::Plan(format!("{}: {e}", p.label)));
            match made.and_then(|()| build(gpu, p)) {
                Ok(prog) => programs.push(prog),
                Err(e) => {
                    for prog in programs {
                        prog.free(gpu);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Recorded {
            planned,
            programs,
            record_s: t.elapsed().as_secs_f64(),
        })
    }

    /// Number of submissions (one program each, unless a program's own
    /// planner had to split further).
    pub fn submissions(&self) -> usize {
        self.programs.iter().map(|p| p.plan.submissions.len()).sum()
    }

    /// Recorded dispatch commands.
    pub fn dispatches(&self) -> usize {
        self.programs.iter().map(|p| p.plan.dispatches()).sum()
    }

    /// Runs the chunk with `rows` live rows; `hook` runs between two
    /// submissions.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        rows: u32,
        hook: &mut dyn FnMut(&mut Gpu, &Interruption) -> Result<()>,
    ) -> Result<RunStats> {
        let mut stats = RunStats::default();
        let start = Instant::now();
        let total = self.programs.len();
        for (i, (prog, p)) in self.programs.iter().zip(&self.planned).enumerate() {
            if i > 0 {
                let h = Instant::now();
                hook(
                    gpu,
                    &Interruption {
                        done: i,
                        total,
                        next: p.label.clone(),
                        elapsed_s: start.elapsed().as_secs_f64() - stats.hook_s,
                    },
                )?;
                stats.interruptions += 1;
                stats.hook_s += h.elapsed().as_secs_f64();
            }
            let s = prog.run(gpu, &p.live, rows, RunMode::Measured)?;
            stats.submissions += s.submissions;
            stats.dispatches += s.dispatches;
            stats.seconds.extend_from_slice(&s.seconds);
        }
        stats.longest_s = stats.seconds.iter().copied().fold(0.0, f64::max);
        stats.total_s = start.elapsed().as_secs_f64() - stats.hook_s;
        stats.record_s = self.record_s;
        Ok(stats)
    }

    /// Number of planned submissions (one recorded program each).
    pub fn len(&self) -> usize {
        self.programs.len()
    }

    /// Whether nothing was planned.
    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }

    /// Label of planned submission `i`.
    pub fn label(&self, i: usize) -> &str {
        self.planned.get(i).map_or("", |p| p.label.as_str())
    }

    /// Runs planned submission `i` alone (measured: waits for it).
    pub fn run_one(
        &self,
        gpu: &mut Gpu,
        i: usize,
        rows: u32,
    ) -> Result<crate::counters::PassStats> {
        let (prog, p) = self
            .programs
            .get(i)
            .zip(self.planned.get(i))
            .ok_or_else(|| Error::Range(format!("prefill: no submission {i}")))?;
        prog.run(gpu, &p.live, rows, RunMode::Measured)
    }

    /// Releases the programs.
    pub fn free(self, gpu: &mut Gpu) {
        for p in self.programs {
            p.free(gpu);
        }
    }
}

/// A hook that does nothing.
pub fn no_hook(_: &mut Gpu, _: &Interruption) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{BINDINGS, BufferId, PC_WORDS, PipelineId};
    use crate::seq::Work;

    fn piece(units: u32, spu: f64, cut: Cut, row_s: f64) -> Piece {
        Piece {
            stage: Stage::Work(Work {
                label: "w".into(),
                pipeline: PipelineId(0),
                buffers: [BufferId(0); BINDINGS - 1],
                pc: [0; PC_WORDS],
                x_groups: 1,
                max_units: units,
                seconds_per_unit: spu,
                weight_bytes_per_unit: 0,
                barrier_before: true,
                count_source: 0,
            }),
            cut,
            live: Live::Fixed(units),
            row_seconds: row_s,
            weight_bytes: 0,
            macs_per_row: 0,
        }
    }

    #[test]
    fn long_products_are_cut_along_their_tiles() {
        let g = vec![Group {
            label: "a".into(),
            pieces: vec![
                piece(100, 0.01, Cut::Units, 0.0),
                piece(7, 0.001, Cut::Units, 0.0),
            ],
        }];
        let p = plan(&g, 512, 0.3, 0.0).unwrap();
        assert!(p.iter().all(|s| s.est_s <= 0.3 + 1e-12));
        let units: u32 = p
            .iter()
            .flat_map(|s| s.stages.iter())
            .map(|s| match s {
                Stage::Work(w) => w.max_units,
                _ => 0,
            })
            .sum();
        assert_eq!(units, 107);
        // Offsets of the cut piece cover 0..100 without gaps.
        let mut next = 0;
        for s in p.iter().flat_map(|s| s.stages.iter()) {
            if let Stage::Work(w) = s
                && w.seconds_per_unit > 0.005
            {
                assert_eq!(w.pc[PC_UNIT_OFFSET], next);
                next += w.max_units;
            }
        }
        assert_eq!(next, 100);
    }

    #[test]
    fn stages_that_are_mostly_idle_have_their_own_submissions() {
        let named = |name: &str| {
            let mut p = piece(2, 0.01, Cut::Units, 0.0);
            if let Stage::Work(w) = &mut p.stage {
                w.label = name.into();
            }
            p
        };
        let idle = format!("b{RARE}");
        let g = vec![Group {
            label: "x".into(),
            pieces: vec![
                named("a"),
                named("a"),
                named(&idle),
                named(&idle),
                named("c"),
            ],
        }];
        let p = plan(&g, 64, 0.3, 0.0).unwrap();
        let sizes: Vec<_> = p.iter().map(|s| s.stages.len()).collect();
        assert_eq!(sizes, [2, 2, 1]);
        assert!(
            p.iter()
                .all(|s| s.stages.iter().all(|t| rare(t) == rare(&s.stages[0])))
        );
    }

    #[test]
    fn sequential_kernels_are_cut_along_rows() {
        let g = vec![Group {
            label: "gdp".into(),
            pieces: vec![piece(24, 0.0, Cut::Rows, 1e-3)],
        }];
        let p = plan(&g, 1000, 0.3, 0.0).unwrap();
        assert_eq!(p.len(), 4);
        let rows: u32 = p
            .iter()
            .flat_map(|s| s.stages.iter())
            .map(|s| match s {
                Stage::Work(w) => w.pc[11],
                _ => 0,
            })
            .sum();
        assert_eq!(rows, 1000);
    }

    #[test]
    fn a_part_above_the_budget_runs_alone() {
        let g = vec![Group {
            label: "x".into(),
            pieces: vec![
                piece(4, 0.5, Cut::Units, 0.0),
                piece(2, 0.01, Cut::Units, 0.0),
            ],
        }];
        let p = plan(&g, 64, 0.3, 0.0).unwrap();
        // Four units of 0.5 s: one per submission; the small piece after.
        assert_eq!(p.len(), 5);
        assert!(p[..4].iter().all(|s| s.stages.len() == 1));
    }
}
