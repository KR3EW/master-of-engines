//! Reuse only fully identical commands. The adaptive planner still runs on
//! every window, and the control buffer and guards are rewritten on replay.
use super::*;
use std::sync::Mutex;

// Keep at most a small fraction of the device descriptor pool. One cached
// program also owns one small host-visible control buffer.
const SLOTS: usize = 512;
const ENTRIES: usize = 48;

#[derive(Default, Debug)]
pub(crate) struct Cache(Mutex<Vec<(Planned, Program)>>);

fn same(a: &Stage, b: &Stage) -> bool {
    if a == b {
        return true;
    }
    // Times can differ on every new window. Ignore only that field here;
    // below we independently compare the fresh split and every slot.
    let mut x = a.clone();
    match (&mut x, b) {
        (Stage::Work(w), Stage::Work(v))
        | (Stage::Indirect { work: w, .. }, Stage::Indirect { work: v, .. }) => {
            w.seconds_per_unit = v.seconds_per_unit
        }
        _ => return false,
    }
    x == *b
}

impl Cache {
    pub(crate) fn clear(&self, gpu: &mut Gpu) {
        for (_, prog) in self.0.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
            prog.free(gpu);
        }
    }
    fn take(&self, gpu: &Gpu, p: &Planned, dispatch_s: f64) -> Result<Option<Program>> {
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = cache.iter().position(|(q, _)| {
            q.label == p.label
                && q.live == p.live
                && q.stages.len() == p.stages.len()
                && q.stages.iter().zip(&p.stages).all(|(a, b)| same(a, b))
        }) else {
            return Ok(None);
        };
        let fresh = crate::seq::plan(&p.stages, gpu.config().budget_s, dispatch_s)?;
        let prev = &cache[i].1.plan;
        if fresh.submissions != prev.submissions || fresh.slots != prev.slots {
            return Ok(None);
        }
        let mut prog = cache.swap_remove(i).1;
        prog.plan = fresh;
        Ok(Some(prog))
    }
}

impl super::super::run::Prefill {
    fn reusable(&self, gpu: &Gpu, rows: u32) -> bool {
        let o = self.options();
        o.reuse_full
            && rows == o.max_rows
            && !o.profile
            && o.audit.is_none()
            && !gpu.config().all_barriers
            && !gpu.half_replay()
    }
    pub(crate) fn record_window(
        &self,
        gpu: &mut Gpu,
        planned: Vec<Planned>,
        rows: u32,
        hits: &mut u32,
    ) -> Result<Recorded> {
        let d = self.options().cost.seconds_per_dispatch;
        if !self.reusable(gpu, rows) {
            return Recorded::record(gpu, planned, d);
        }
        Recorded::record_with(gpu, planned, |gpu, p| match self.cache.take(gpu, p, d)? {
            Some(prog) => {
                *hits += 1;
                Ok(prog)
            }
            None => Program::build(gpu, &p.stages, d),
        })
    }
    pub(crate) fn recycle_window(&self, gpu: &mut Gpu, rec: Recorded, rows: u32) {
        if !self.reusable(gpu, rows) {
            rec.free(gpu);
            return;
        }
        let mut cache = self.cache.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots: usize = cache.iter().map(|(_, p)| p.plan.slots.len()).sum();
        for (p, prog) in rec.planned.into_iter().zip(rec.programs) {
            let n = prog.plan.slots.len();
            if prog.plan.submissions.len() != 1 || n == 0 || n > SLOTS {
                prog.free(gpu);
                continue;
            }
            // Retain a stable prefix instead of cyclically evicting the next chunk's hits.
            if cache.len() >= ENTRIES || slots + n > SLOTS {
                prog.free(gpu);
                continue;
            }
            slots += n;
            cache.push((p, prog));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{BINDINGS, BufferId, PC_WORDS, PipelineId};
    #[test]
    fn only_time_is_ignored() {
        let stage = Stage::Work(crate::seq::Work {
            label: "x".into(),
            pipeline: PipelineId(1),
            buffers: [BufferId(0); BINDINGS - 1],
            pc: [0; PC_WORDS],
            x_groups: 1,
            max_units: 10,
            seconds_per_unit: 0.01,
            weight_bytes_per_unit: 1,
            barrier_before: true,
            count_source: 0,
        });
        let mut b = stage.clone();
        if let Stage::Work(w) = &mut b {
            w.seconds_per_unit = 0.005;
        }
        assert!(same(&stage, &b));
        if let Stage::Work(w) = &mut b {
            w.pc[3] = 16;
        }
        assert!(!same(&stage, &b));
        if let Stage::Work(w) = &mut b {
            w.pc[3] = 0;
            w.barrier_before = false;
        }
        assert!(!same(&stage, &b));
        let a = Stage::Indirect {
            work: match stage {
                Stage::Work(w) => w,
                _ => unreachable!(),
            },
            args: BufferId(3),
            args_offset: 0,
        };
        let mut b = a.clone();
        if let Stage::Indirect { args_offset, .. } = &mut b {
            *args_offset = 4;
        }
        assert!(!same(&a, &b));
    }
}
