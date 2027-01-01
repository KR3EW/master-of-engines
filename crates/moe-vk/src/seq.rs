//! Planning of pre-recorded command sequences.
//!
//! A *program* is a fixed list of stages for one shape (for example "expert
//! block for up to 4 rows"). It is planned and recorded once and replayed for
//! every pass. Everything that changes between passes (how many units are
//! live, how many rows) is written into a small control buffer; dispatches
//! take their workgroup counts from that buffer (indirect dispatch), so a
//! replay always runs against the live count, never against the capacity.
//!
//! The planner splits work so that no dispatch and no submission is estimated
//! above the time budget (0.3 s by default): stages are cut along their unit
//! axis into chunks, and chunks are packed into submissions.

use crate::counters::PassStats;
use crate::device::{
    BINDINGS, BufferId, Cmd, Gpu, GridSrc, PC_WORDS, PipelineId, Recorded, RunMode,
};
use crate::error::{Error, Result};

/// Words per control slot: `x, y, z` workgroup counts, first unit, unit
/// count, live rows, and two spare words.
pub const SLOT_WORDS: u32 = 8;

/// Largest unit count of one dispatch (workgroups along y): the minimum
/// every Vulkan device guarantees for `maxComputeWorkGroupCount`.
pub const MAX_UNITS_PER_DISPATCH: u32 = 65535;

/// A splittable piece of work: one kernel over `max_units` units.
#[derive(Debug, Clone, PartialEq)]
pub struct Work {
    /// Name for reports and error messages.
    pub label: String,
    /// Kernel to run.
    pub pipeline: PipelineId,
    /// Buffers for bindings 1..; binding 0 is always the control buffer.
    pub buffers: [BufferId; BINDINGS - 1],
    /// Push constants; word 0 is replaced by the control slot index.
    pub pc: [u32; PC_WORDS],
    /// Workgroups along x (constant); y is the live unit count of a chunk.
    pub x_groups: u32,
    /// Capacity in units.
    pub max_units: u32,
    /// Estimated seconds per unit.
    pub seconds_per_unit: f64,
    /// Bytes of weights one unit reads.
    pub weight_bytes_per_unit: u64,
    /// Whether this stage reads what earlier stages wrote.
    pub barrier_before: bool,
    /// Which entry of the per-pass count list gives the live unit count.
    pub count_source: usize,
}

/// One stage of a program.
#[derive(Debug, Clone, PartialEq)]
pub enum Stage {
    /// A kernel over a unit range.
    Work(Work),
    /// A kernel whose workgroup counts an earlier stage of the same pass
    /// wrote into `args` (three words at byte `args_offset`): a dispatch
    /// over work the device decided on. Never split; `work.max_units` is the
    /// capacity the planner budgets for.
    Indirect {
        /// The kernel; its control slot still provides the first unit (0)
        /// and the live rows.
        work: Work,
        /// Buffer holding the workgroup counts.
        args: BufferId,
        /// Byte offset of the counts.
        args_offset: u64,
    },
    /// The units of `work` from `first` on, up to `work.max_units`: a part of
    /// a stage whose other units run elsewhere in the pass.
    Piece {
        /// The kernel; its count source counts the units of the whole stage.
        work: Work,
        /// First unit.
        first: u32,
    },
    /// Copies a byte range on the device (trace snapshots of work regions).
    Copy {
        /// Source buffer.
        src: BufferId,
        /// Source byte offset.
        src_offset: u64,
        /// Destination buffer.
        dst: BufferId,
        /// Destination byte offset.
        dst_offset: u64,
        /// Byte count.
        bytes: u64,
    },
    /// Writes the GPU clock into timestamp query `query` once everything
    /// before it has finished (see [`crate::device::Gpu::enable_timestamps`]).
    /// The program resets the queries it uses at its start.
    Timestamp {
        /// Query index.
        query: u32,
    },
    /// Fill a buffer range with a constant (for example clearing a mask).
    Fill {
        /// Target buffer.
        buffer: BufferId,
        /// Byte offset.
        offset: u64,
        /// Byte count.
        bytes: u64,
        /// Word value.
        value: u32,
    },
}

/// A planned command, before the control buffer exists.
#[derive(Debug, Clone, PartialEq)]
pub enum Planned {
    /// Dispatch of `stage` using control slot `slot`.
    Dispatch {
        /// Index into the stage list.
        stage: usize,
        /// Control slot.
        slot: u32,
    },
    /// Barrier.
    Barrier,
    /// Fill, copied from the stage.
    Fill {
        /// Index into the stage list.
        stage: usize,
    },
    /// Copy, copied from the stage (always behind a barrier).
    Copy {
        /// Index into the stage list.
        stage: usize,
    },
    /// Timestamp, copied from the stage.
    Timestamp {
        /// Index into the stage list.
        stage: usize,
    },
}

/// The unit range one control slot covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slot {
    /// First unit of the chunk.
    pub first: u32,
    /// Capacity of the chunk in units.
    pub cap: u32,
    /// Workgroups along x.
    pub x_groups: u32,
    /// Which per-pass count applies.
    pub count_source: usize,
    /// Bytes of weights per unit.
    pub weight_bytes_per_unit: u64,
}

/// The result of planning: submissions, slots and estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Commands per submission.
    pub submissions: Vec<Vec<Planned>>,
    /// Control slots, one per dispatch.
    pub slots: Vec<Slot>,
    /// Estimated seconds per submission at full capacity.
    pub est_seconds: Vec<f64>,
}

/// Splits stages into chunks and packs them into submissions so that the
/// estimate of every submission stays within `budget_s`.
///
/// `seconds_per_dispatch` is the fixed cost added per dispatch. A stage whose
/// single unit is estimated above the budget cannot be planned and is an error.
pub fn plan(stages: &[Stage], budget_s: f64, seconds_per_dispatch: f64) -> Result<Plan> {
    let mut out = Plan {
        submissions: Vec::new(),
        slots: Vec::new(),
        est_seconds: Vec::new(),
    };
    let mut cur: Vec<Planned> = Vec::new();
    let mut cur_est = 0.0f64;
    for (si, stage) in stages.iter().enumerate() {
        match stage {
            Stage::Fill { .. } => cur.push(Planned::Fill { stage: si }),
            Stage::Timestamp { .. } => cur.push(Planned::Timestamp { stage: si }),
            Stage::Copy { .. } => {
                if !(cur.is_empty() && out.submissions.is_empty()) {
                    cur.push(Planned::Barrier);
                }
                cur.push(Planned::Copy { stage: si });
            }
            Stage::Indirect { work: w, .. } => {
                if w.max_units == 0 {
                    continue;
                }
                let est = f64::from(w.max_units) * w.seconds_per_unit + seconds_per_dispatch;
                if est > budget_s || w.max_units > MAX_UNITS_PER_DISPATCH {
                    return Err(Error::Plan(format!(
                        "`{}` is estimated at {est:.4} s for {} units and cannot be split, above the budget of {budget_s:.3} s",
                        w.label, w.max_units
                    )));
                }
                if !cur.is_empty() && cur_est + est > budget_s {
                    out.submissions.push(std::mem::take(&mut cur));
                    out.est_seconds.push(cur_est);
                    cur_est = 0.0;
                }
                if w.barrier_before && !(cur.is_empty() && out.submissions.is_empty()) {
                    cur.push(Planned::Barrier);
                }
                cur.push(Planned::Dispatch {
                    stage: si,
                    slot: out.slots.len() as u32,
                });
                out.slots.push(Slot {
                    first: 0,
                    cap: w.max_units,
                    x_groups: w.x_groups,
                    count_source: w.count_source,
                    weight_bytes_per_unit: w.weight_bytes_per_unit,
                });
                cur_est += est;
            }
            Stage::Work(w) | Stage::Piece { work: w, .. } => {
                let start = match stage {
                    Stage::Piece { first, .. } => *first,
                    _ => 0,
                };
                if w.max_units <= start {
                    continue;
                }
                let room = budget_s - seconds_per_dispatch;
                let cap_units = if w.seconds_per_unit <= 0.0 {
                    w.max_units
                } else {
                    let c = (room / w.seconds_per_unit).floor();
                    if c < 1.0 {
                        return Err(Error::Plan(format!(
                            "one unit of `{}` is estimated at {:.4} s, above the budget of {budget_s:.3} s per submission",
                            w.label, w.seconds_per_unit
                        )));
                    }
                    (c.min(f64::from(w.max_units))) as u32
                };
                // The guaranteed minimum of maxComputeWorkGroupCount.
                let cap_units = cap_units.min(MAX_UNITS_PER_DISPATCH);
                let mut first = start;
                while first < w.max_units {
                    let cap = cap_units.min(w.max_units - first);
                    let est = f64::from(cap) * w.seconds_per_unit + seconds_per_dispatch;
                    if !cur.is_empty() && cur_est + est > budget_s {
                        out.submissions.push(std::mem::take(&mut cur));
                        out.est_seconds.push(cur_est);
                        cur_est = 0.0;
                    }
                    // A barrier also opens a new submission: submissions on
                    // one queue are ordered, but their memory effects are
                    // not visible to each other without one.
                    if w.barrier_before
                        && first == start
                        && !(cur.is_empty() && out.submissions.is_empty())
                    {
                        cur.push(Planned::Barrier);
                    }
                    cur.push(Planned::Dispatch {
                        stage: si,
                        slot: out.slots.len() as u32,
                    });
                    out.slots.push(Slot {
                        first,
                        cap,
                        x_groups: w.x_groups,
                        count_source: w.count_source,
                        weight_bytes_per_unit: w.weight_bytes_per_unit,
                    });
                    cur_est += est;
                    first += cap;
                }
            }
        }
    }
    if !cur.is_empty() {
        out.submissions.push(cur);
        out.est_seconds.push(cur_est);
    }
    Ok(out)
}

/// Control words and static accounting for one pass.
#[derive(Debug, Clone, PartialEq)]
pub struct Control {
    /// Content of the control buffer.
    pub words: Vec<u32>,
    /// Bytes of weights the live units read (static part; kernels that skip
    /// data report their own count).
    pub weight_bytes: u64,
    /// Dispatches that have at least one live unit.
    pub live_dispatches: u32,
}

impl Plan {
    /// Number of dispatch commands (at capacity).
    pub fn dispatches(&self) -> usize {
        self.slots.len()
    }

    /// Largest estimate of any submission.
    pub fn longest_estimate(&self) -> f64 {
        self.est_seconds.iter().copied().fold(0.0, f64::max)
    }

    /// Builds the control buffer content for a pass with `counts[source]`
    /// live units per count source and `rows` live rows.
    pub fn control(&self, counts: &[u32], rows: u32) -> Result<Control> {
        let mut words = Vec::with_capacity(self.slots.len() * SLOT_WORDS as usize);
        let mut weight_bytes = 0u64;
        let mut live_dispatches = 0u32;
        for s in &self.slots {
            let n = *counts.get(s.count_source).ok_or_else(|| {
                Error::Range(format!("no live count for source {}", s.count_source))
            })?;
            let live = n.saturating_sub(s.first).min(s.cap);
            if live > 0 {
                live_dispatches += 1;
            }
            weight_bytes += u64::from(live) * s.weight_bytes_per_unit;
            let x = if live > 0 { s.x_groups } else { 0 };
            words.extend_from_slice(&[x, live, 1, s.first, live, rows, 0, 0]);
        }
        Ok(Control {
            words,
            weight_bytes,
            live_dispatches,
        })
    }
}

/// A planned and recorded program with its control buffer.
#[derive(Debug)]
pub struct Program {
    /// The plan the recording was made from.
    pub plan: Plan,
    /// Control buffer (binding 0 of every kernel).
    pub ctl: BufferId,
    rec: Recorded,
    capacity: Vec<u32>,
}

/// Units per count source that `stages` have room for.
pub(crate) fn capacity(stages: &[Stage]) -> Vec<u32> {
    let mut out = Vec::new();
    for s in stages {
        if let Stage::Work(w) | Stage::Indirect { work: w, .. } | Stage::Piece { work: w, .. } = s {
            if out.len() <= w.count_source {
                out.resize(w.count_source + 1, 0);
            }
            out[w.count_source] = out[w.count_source].max(w.max_units);
        }
    }
    out
}

/// Whether `counts` live units per source stay within what `stages` have room for: what
/// [`Program::run`] asks before anything runs, for the time of the recording.
pub(crate) fn check_counts(stages: &[Stage], counts: &[u32]) -> Result<()> {
    let capacity = capacity(stages);
    for (i, units) in counts.iter().enumerate() {
        let most = capacity.get(i).copied().unwrap_or(0);
        if *units > most {
            return Err(Error::Plan(format!(
                "count source {i} has {units} live units, but the stages take {most}"
            )));
        }
    }
    Ok(())
}

impl Program {
    /// Plans the stages against the device budget, creates the control buffer
    /// and records one command buffer per submission.
    pub fn build(gpu: &mut Gpu, stages: &[Stage], seconds_per_dispatch: f64) -> Result<Program> {
        Self::build_with_budget(
            gpu,
            stages,
            seconds_per_dispatch,
            gpu.config().budget_s,
            false,
            None,
        )
    }

    /// Use the same packing limit for admission and later write recordings.
    pub(crate) fn build_write(
        gpu: &mut Gpu,
        stages: &[Stage],
        seconds_per_dispatch: f64,
    ) -> Result<Program> {
        Self::build_decode(gpu, stages, seconds_per_dispatch, None)
    }

    /// [`Program::build_write`] with the folded plan a rehearsal on this device proved.
    pub(crate) fn build_decode(
        gpu: &mut Gpu,
        stages: &[Stage],
        seconds_per_dispatch: f64,
        measured: Option<(f64, &Plan, &Plan)>,
    ) -> Result<Program> {
        let priced = crate::audit::active();
        let budget = gpu.config().budget_s;
        let budget = if priced { budget.min(0.075) } else { budget };
        Self::build_with_budget(gpu, stages, seconds_per_dispatch, budget, priced, measured)
    }

    fn build_with_budget(
        gpu: &mut Gpu,
        stages: &[Stage],
        seconds_per_dispatch: f64,
        budget: f64,
        priced: bool,
        measured: Option<(f64, &Plan, &Plan)>,
    ) -> Result<Program> {
        let guarded: Vec<Stage>;
        let stages = if gpu.config().all_barriers {
            guarded = stages
                .iter()
                .cloned()
                .map(|mut s| {
                    if let Stage::Work(w)
                    | Stage::Indirect { work: w, .. }
                    | Stage::Piece { work: w, .. } = &mut s
                    {
                        w.barrier_before = true;
                    }
                    s
                })
                .collect();
            &guarded[..]
        } else {
            stages
        };
        let stock = plan(stages, budget, seconds_per_dispatch)?;
        let (plan, packed) = if let Some((_, base, selected)) = measured
            && stock == *base
            && stock.permits_packed(base, selected, gpu.config().budget_s)
        {
            (selected.clone(), true)
        } else {
            (stock, false)
        };
        // A proved plan carries three times its worst rehearsal as reserve. The price of
        // the recording is the rehearsal itself.
        let prices: Vec<f64> = if packed {
            plan.est_seconds.iter().map(|s| s / 3.0).collect()
        } else {
            plan.est_seconds.clone()
        };
        let ctl =
            gpu.create_io_buffer(u64::from(SLOT_WORDS) * 4 * plan.slots.len().max(1) as u64)?;
        let mut subs: Vec<Vec<Cmd>> = Vec::new();
        // The timestamp queries of the program, reset at its start.
        let queries: Vec<u32> = stages
            .iter()
            .filter_map(|s| match s {
                Stage::Timestamp { query } => Some(*query),
                _ => None,
            })
            .collect();
        for sub in &plan.submissions {
            let mut cmds = Vec::new();
            if subs.is_empty()
                && let (Some(lo), Some(hi)) = (queries.iter().min(), queries.iter().max())
            {
                cmds.push(Cmd::ResetTimestamps {
                    first: *lo,
                    count: hi - lo + 1,
                });
            }
            for p in sub {
                match p {
                    Planned::Barrier => cmds.push(Cmd::Barrier),
                    Planned::Timestamp { stage } => {
                        if let Stage::Timestamp { query } = &stages[*stage] {
                            cmds.push(Cmd::Timestamp { query: *query });
                        }
                    }
                    Planned::Fill { stage } => {
                        if let Stage::Fill {
                            buffer,
                            offset,
                            bytes,
                            value,
                        } = &stages[*stage]
                        {
                            cmds.push(Cmd::Fill {
                                buffer: *buffer,
                                offset: *offset,
                                bytes: *bytes,
                                value: *value,
                            });
                        }
                    }
                    Planned::Copy { stage } => {
                        if let Stage::Copy {
                            src,
                            src_offset,
                            dst,
                            dst_offset,
                            bytes,
                        } = &stages[*stage]
                        {
                            cmds.push(Cmd::Copy {
                                src: *src,
                                src_offset: *src_offset,
                                dst: *dst,
                                dst_offset: *dst_offset,
                                bytes: *bytes,
                            });
                        }
                    }
                    Planned::Dispatch { stage, slot } => {
                        let (w, grid) = match &stages[*stage] {
                            Stage::Work(w) | Stage::Piece { work: w, .. } => (
                                w,
                                GridSrc::Indirect {
                                    buffer: ctl,
                                    offset: u64::from(*slot) * u64::from(SLOT_WORDS) * 4,
                                },
                            ),
                            Stage::Indirect {
                                work,
                                args,
                                args_offset,
                            } => (
                                work,
                                GridSrc::Indirect {
                                    buffer: *args,
                                    offset: *args_offset,
                                },
                            ),
                            _ => continue,
                        };
                        let mut buffers = [ctl; BINDINGS];
                        buffers[1..].copy_from_slice(&w.buffers);
                        let mut pc = w.pc;
                        pc[0] = *slot;
                        cmds.push(Cmd::Dispatch {
                            pipeline: w.pipeline,
                            buffers,
                            pc,
                            grid,
                        });
                    }
                }
            }
            subs.push(cmds);
        }
        let capacity = capacity(stages);
        let mut rec = match gpu.timed_record(&subs, &prices) {
            Ok(r) => r,
            Err(e) => {
                gpu.destroy_buffer(ctl);
                return Err(e);
            }
        };
        // Half-budget recordings are retained for requests. A lost estimate
        // must never silently turn a write pass into individual dispatches.
        if priced && !crate::audit::single() && rec.submissions() != subs.len() {
            gpu.free_recorded(rec);
            gpu.destroy_buffer(ctl);
            return Err(Error::Plan("recording differs from priced plan".into()));
        }
        rec.measured_decode = packed;
        Ok(Program {
            plan,
            ctl,
            rec,
            capacity,
        })
    }

    pub(crate) fn measured_decode(&self) -> bool {
        self.rec.measured_decode
    }

    /// Capacity in units per count source.
    pub fn capacity(&self) -> &[u32] {
        &self.capacity
    }

    /// Replays the program for `counts` live units and `rows` live rows.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        counts: &[u32],
        rows: u32,
        mode: RunMode,
    ) -> Result<PassStats> {
        self.run_meanwhile(gpu, counts, rows, mode, &mut || {})
    }

    /// [`Program::run`] with work for the time in which the device computes
    /// ([`Gpu::run_meanwhile`]).
    pub(crate) fn run_meanwhile(
        &self,
        gpu: &mut Gpu,
        counts: &[u32],
        rows: u32,
        mode: RunMode,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<PassStats> {
        gpu.not_begun();
        for (i, c) in counts.iter().enumerate() {
            if *c > self.capacity.get(i).copied().unwrap_or(0) {
                return Err(Error::Range(format!(
                    "{c} live units for source {i}, but the program was recorded for {}",
                    self.capacity.get(i).copied().unwrap_or(0)
                )));
            }
        }
        let control = self.plan.control(counts, rows)?;
        gpu.write_u32(self.ctl, 0, &control.words)?;
        let mut stats = gpu.run_meanwhile(&self.rec, mode, meanwhile)?;
        stats.weight_bytes = control.weight_bytes;
        stats.dispatches = control.live_dispatches;
        gpu.counters.add_weight_bytes(control.weight_bytes);
        // Count the dispatches that had work, not the recorded capacity.
        gpu.counters.dispatches -= u64::from(self.rec.dispatches() - control.live_dispatches);
        gpu.counters.last.dispatches = control.live_dispatches;
        Ok(stats)
    }

    /// Two programs of one submission each and the commands `link` between them, handed over
    /// in one submission, each with its counts and live rows.
    pub(crate) fn run_joined(
        gpu: &mut Gpu,
        (first, first_counts, first_rows): (&Program, &[u32], u32),
        link: &Recorded,
        (second, counts, rows): (&Program, &[u32], u32),
        meanwhile: &mut dyn FnMut(),
    ) -> Result<PassStats> {
        gpu.not_begun();
        let mut weights = 0;
        let mut dispatches = 0;
        for (p, counts, rows) in [(first, first_counts, first_rows), (second, counts, rows)] {
            let most = |i: usize| p.capacity.get(i).copied().unwrap_or(0);
            if counts.iter().enumerate().any(|(i, &c)| c > most(i)) {
                return Err(Error::Range("more live units than recorded".into()));
            }
            let control = p.plan.control(counts, rows)?;
            gpu.write_u32(p.ctl, 0, &control.words)?;
            weights += control.weight_bytes;
            dispatches += control.live_dispatches;
        }
        let mut stats = gpu.run_joined([&first.rec, link, &second.rec], meanwhile)?;
        let recorded = stats.dispatches;
        stats.weight_bytes = weights;
        stats.dispatches = dispatches;
        gpu.counters.add_weight_bytes(weights);
        gpu.counters.dispatches -= u64::from(recorded - dispatches);
        gpu.counters.last.dispatches = dispatches;
        Ok(stats)
    }

    /// Releases the recording and the control buffer.
    pub fn free(self, gpu: &mut Gpu) {
        gpu.free_recorded(self.rec);
        gpu.destroy_buffer(self.ctl);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(units: u32, spu: f64, barrier: bool, source: usize) -> Stage {
        Stage::Work(Work {
            label: "t".into(),
            pipeline: PipelineId(0),
            buffers: [BufferId(0); BINDINGS - 1],
            pc: [0; PC_WORDS],
            x_groups: 3,
            max_units: units,
            seconds_per_unit: spu,
            weight_bytes_per_unit: 100,
            barrier_before: barrier,
            count_source: source,
        })
    }

    #[test]
    fn short_work_is_one_submission() {
        let p = plan(
            &[work(10, 0.001, false, 0), work(10, 0.001, true, 0)],
            0.3,
            0.0,
        )
        .unwrap();
        assert_eq!(p.submissions.len(), 1);
        assert_eq!(p.slots.len(), 2);
        assert_eq!(
            p.submissions[0],
            vec![
                Planned::Dispatch { stage: 0, slot: 0 },
                Planned::Barrier,
                Planned::Dispatch { stage: 1, slot: 1 }
            ]
        );
    }

    #[test]
    fn long_work_is_split_below_budget() {
        // 100 units of 0.019 s: 1.9 s in total, must become chunks of 15 units.
        let p = plan(&[work(100, 0.019, false, 0)], 0.3, 0.0).unwrap();
        assert_eq!(p.submissions.len(), 7);
        assert!(p.longest_estimate() <= 0.3 + 1e-12);
        let covered: u32 = p.slots.iter().map(|s| s.cap).sum();
        assert_eq!(covered, 100);
        for (a, b) in p.slots.iter().zip(p.slots.iter().skip(1)) {
            assert_eq!(a.first + a.cap, b.first);
        }
        // Every submission holds exactly one dispatch and no barrier.
        assert!(p.submissions.iter().all(|s| s.len() == 1));
    }

    #[test]
    fn a_dispatch_never_exceeds_the_guaranteed_group_count() {
        let p = plan(&[work(200_000, 0.0, false, 0)], 0.3, 0.0).unwrap();
        assert_eq!(p.slots.len(), 4);
        assert!(p.slots.iter().all(|s| s.cap <= MAX_UNITS_PER_DISPATCH));
        assert_eq!(p.slots.iter().map(|s| s.cap).sum::<u32>(), 200_000);
    }

    #[test]
    fn unit_above_budget_is_refused() {
        let e = plan(&[work(4, 0.5, false, 0)], 0.3, 0.0).unwrap_err();
        assert!(matches!(e, Error::Plan(_)), "{e}");
    }

    #[test]
    fn control_runs_against_live_counts() {
        let p = plan(
            &[work(100, 0.019, false, 0), work(8, 0.0, true, 1)],
            0.3,
            0.0,
        )
        .unwrap();
        let c = p.control(&[20, 3], 3).unwrap();
        // 15 + 5 live units in the first two chunks, nothing in the others.
        assert_eq!(&c.words[0..6], &[3, 15, 1, 0, 15, 3]);
        assert_eq!(&c.words[8..14], &[3, 5, 1, 15, 5, 3]);
        assert_eq!(&c.words[16..22], &[0, 0, 1, 30, 0, 3]);
        assert_eq!(c.live_dispatches, 3);
        assert_eq!(c.weight_bytes, 2300);
        assert!(p.control(&[20], 1).is_err());
    }
}
