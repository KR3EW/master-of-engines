//! A bounded multi-step draft on a private page. All feedback stays on device until
//! the final fence. Target and draft commits use distinct tables per depth. Page
//! allocation, copy-on-write and draws requiring host filtering use the scalar path.
use super::*;

#[derive(Debug)]
struct Step {
    commit: (usize, BufferId),
    src: AttnSources,
    tab: BufferId,
    base: usize,
}
#[derive(Debug)]
pub(super) struct Chain {
    program: Program,
    counts: CountSources,
    buffers: Vec<usize>,
    initial: Vec<(usize, BufferId)>,
    steps: Vec<Step>,
    io: BufferId,
    owned: Vec<BufferId>,
}
impl Chain {
    pub(super) fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        for b in self.owned {
            gpu.destroy_buffer(b);
        }
    }
}
// Separate draw inputs and output snapshots: [all params | all results | all hidden].
const PARAM: u64 = 32;
const RESULT: u64 = 8;

fn fits_chain(page: u64, used: u64, steps: usize, private: bool) -> bool {
    private && used > 0 && used + (steps as u64) < page
}

const TOO_LONG: &str = "chain exceeds one guarded submission";

impl VkBackend {
    /// Allow a chain of device draws over one frozen list.
    pub fn set_draft_chain(&mut self, enabled: bool) {
        if let Some(m) = self.mtp.as_mut() {
            m.chain_enabled = enabled;
        }
    }
    /// Number of successfully chained draft steps, including warm-up.
    pub fn chain_steps(&self) -> u64 {
        self.chain_steps
    }
    pub(super) fn can_chain(&self, id: u64, steps: usize, before: u64) -> bool {
        let Some(m) = self.mtp.as_ref() else {
            return false;
        };
        if !m.chain_enabled
            || !(1..=3).contains(&steps)
            || (steps == 1 && !self.kernels.fast.draft_one)
            || !self.opts.draft_shortlist_in_step
            || !self.draft_lists.contains_key(&id)
        {
            return false;
        }
        let page = u64::from(m.store.shape().page_tokens);
        let used = before % page;
        fits_chain(
            page,
            used,
            steps,
            m.store
                .pages(id)
                .and_then(|p| p.last())
                .is_some_and(|&p| m.store.page_refs(p) == 1),
        )
    }

    /// Gives the draft head the panel of the current tuning, or none.
    pub(super) fn select_draft_panel(&mut self) -> Result<()> {
        let fast = &self.kernels.fast;
        let n = if fast.draft_one { fast.draft_panel } else { 0 };
        if let Some(h) = self.mtp.as_mut().and_then(|m| m.head.as_mut()) {
            h.dlist_init(&mut self.gpu, n as usize)?;
        }
        Ok(())
    }

    /// Records the chain for the reach of the conversation, if one guarded
    /// submission holds it. The scores over a very long context do not
    /// leave room for that; the steps then run one by one.
    pub(super) fn chain_fits(&mut self, id: u64, depth: usize) -> Result<bool> {
        if self.memory.is_none() {
            return Ok(true);
        }
        self.room_for_draft(id, depth)?;
        let now = self.stores_buffers();
        let Some(m) = self.mtp.as_mut() else {
            return Ok(false);
        };
        if m.chains.get(&depth).is_some_and(|p| p.buffers == now) {
            return Ok(true);
        }
        if m.chain_refused.as_ref() == Some(&(depth, now.clone())) {
            return Ok(false);
        }
        if let Some(old) = m.chains.remove(&depth) {
            old.free(&mut self.gpu);
        }
        match self.record_chain(depth) {
            Ok(chain) => {
                if let Some(m) = self.mtp.as_mut() {
                    m.chains.insert(depth, chain);
                }
                Ok(true)
            }
            Err(Error::Plan(why)) if why == TOO_LONG => {
                if let Some(m) = self.mtp.as_mut() {
                    m.chain_refused = Some((depth, now));
                }
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn record_chain(&mut self, depth: usize) -> Result<Chain> {
        self.ensure_mtp_head()?;
        self.select_draft_panel()?;
        let buffers = self.stores_buffers();
        let Self {
            gpu,
            kernels,
            cost,
            model,
            attn,
            eb,
            mtp,
            params,
            mtp_params,
            ..
        } = self;
        let m = mtp
            .as_ref()
            .ok_or_else(|| Error::Plan("no draft block".into()))?;
        let head = m
            .head
            .as_ref()
            .ok_or_else(|| Error::Plan("missing head".into()))?;
        let eb = eb
            .as_ref()
            .ok_or_else(|| Error::Plan("no expert buffers".into()))?;
        let dim = model.desc.dim as u64;
        let n = depth as u64;
        let io = gpu.create_io_buffer(n * (PARAM + RESULT + dim) * 4)?;
        let mut owned = vec![io];
        let result = (|| -> Result<Chain> {
            let mut initial = Vec::new();
            let mut counts = CountSources::new();
            let mut stages = Vec::new();
            let mut steps = Vec::new();
            let ((param, p_off), (result, r_off)) = head.chain_slots();
            let (hidden, h_off) = m.op.head_input();
            for a in attn.iter() {
                let c = commit_stages(gpu, kernels, &a.store, "target", &mut counts, &mut stages)?;
                owned.push(c.1);
                initial.push(c);
            }
            for k in 0..n {
                let first = stages.len();
                let commit =
                    commit_stages(gpu, kernels, &m.store, "draft", &mut counts, &mut stages)?;
                owned.push(commit.1);
                if k > 0
                    && let Some(Stage::Work(w)) = stages.get_mut(first)
                {
                    w.barrier_before = true;
                }
                let tab =
                    gpu.create_io_buffer(u64::from(m.op.attention().table_words(&m.store)) * 4)?;
                owned.push(tab);
                let source = if k == 0 {
                    HiddenSource::Input
                } else {
                    HiddenSource::PreviousOutput
                };
                let rows = counts.fixed(1);
                let (mut body, src, base) = m.op.pass_stages_for_rows(
                    gpu,
                    kernels,
                    &model.arena,
                    &m.store,
                    source,
                    tab,
                    eb,
                    eb.layers() - 1,
                    (params.buffer, mtp_params.0, mtp_params.1),
                    rows,
                    &mut counts,
                    kernels.fast.draft_one,
                )?;
                if k > 0 {
                    m.op.guard_feedback(
                        gpu,
                        kernels,
                        body.first_mut()
                            .ok_or_else(|| Error::Plan("empty draft".into()))?,
                    )?;
                }
                stages.extend(body);
                stages.push(Stage::Copy {
                    src: io,
                    src_offset: k * PARAM * 4,
                    dst: param,
                    dst_offset: p_off,
                    bytes: PARAM * 4,
                });
                let (mut draw, _) = head.short_pass_stages();
                if kernels.fast.draft_one {
                    head.chain_resolver(gpu, kernels, &mut draw)?;
                }
                head.dlist_stages(gpu, kernels, &mut draw)?;
                for st in &mut draw {
                    let Stage::Work(w) = st else {
                        return Err(Error::Plan("unexpected list stage".into()));
                    };
                    if w.count_source != 0 {
                        return Err(Error::Plan("unexpected list source".into()));
                    }
                    w.count_source = rows;
                }
                stages.extend(draw);
                stages.push(Stage::Copy {
                    src: result,
                    src_offset: r_off,
                    dst: io,
                    dst_offset: (n * PARAM + k * RESULT) * 4,
                    bytes: RESULT * 4,
                });
                stages.push(Stage::Copy {
                    src: hidden,
                    src_offset: u64::from(h_off) * 4,
                    dst: io,
                    dst_offset: (n * (PARAM + RESULT) + k * dim) * 4,
                    bytes: dim * 4,
                });
                if k + 1 < n {
                    stages.push(Stage::Copy {
                        src: result,
                        src_offset: r_off,
                        dst: m.op.token_buffer(),
                        dst_offset: 0,
                        bytes: 4,
                    });
                }
                steps.push(Step {
                    commit,
                    src,
                    base,
                    tab,
                });
            }
            if self.opts.gpu_timestamps {
                let base = 5 * TS_PER_PROGRAM;
                gpu.enable_timestamps(6 * TS_PER_PROGRAM)?;
                stages.insert(0, Stage::Timestamp { query: base });
                stages.push(Stage::Timestamp { query: base + 1 });
            }
            let program = Program::build_write(gpu, &stages, cost.seconds_per_dispatch)?;
            if program.plan.submissions.len() != 1 || program.plan.longest_estimate() >= 0.099 {
                program.free(gpu);
                return Err(Error::Plan(TOO_LONG.into()));
            }
            Ok(Chain {
                program,
                counts,
                buffers,
                initial,
                steps,
                io,
                owned: std::mem::take(&mut owned),
            })
        })();
        for b in owned {
            gpu.destroy_buffer(b);
        }
        result
    }

    pub(super) fn run_chain(
        &mut self,
        id: u64,
        token: u32,
        hidden: &[f32],
        draws: &[SampleSpec],
        picked: bool,
    ) -> Result<PickedDraft> {
        let depth = draws.len();
        if token as usize >= self.model.desc.vocab || hidden.len() != self.model.desc.dim {
            return Err(Error::Range("draft input".into()));
        }
        self.room_for_draft(id, depth)?;
        let now = self.stores_buffers();
        let m = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Plan("missing draft".into()))?;
        if m.chains.get(&depth).is_none_or(|p| p.buffers != now) {
            if let Some(old) = m.chains.remove(&depth) {
                old.free(&mut self.gpu);
            }
            let chain = self.record_chain(depth)?;
            self.mtp
                .as_mut()
                .ok_or_else(|| Error::Plan("missing draft".into()))?
                .chains
                .insert(depth, chain);
        }
        let m = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Plan("missing draft".into()))?;
        let p = &m.chains[&depth];
        let gpu = &mut self.gpu;
        let head = m
            .head
            .as_mut()
            .ok_or_else(|| Error::Plan("missing list head".into()))?;
        let list = &self.draft_lists[&id];
        let actual = head.dlist_refresh(gpu, list)?;
        let mut counts = p.counts.resolve(1);
        for (a, &(base, tab)) in self.attn.iter().zip(&p.initial) {
            commit_counts(gpu, &a.store, &a.deferred, base, tab, &mut counts)?;
        }
        let mut words = Vec::with_capacity(depth * PARAM as usize);
        for spec in draws {
            words.extend(head.chain_params(spec, actual)?);
        }
        gpu.write_u32(p.io, 0, &words)?;
        if head.panel.is_none() {
            head.short_pass_counts(gpu, &draws[..1], list)?
                .ok_or_else(|| Error::Plan("unsupported list draw".into()))?;
        }
        gpu.write_u32(m.op.token_buffer(), 0, &[token])?;
        let (wk, hin) = m.op.hidden_input();
        gpu.write_f32(wk, u64::from(hin), hidden)?;
        gpu.write_u32(self.params.buffer, u64::from(self.mtp_params.1), &[1])?;
        let mut copies = m.deferred.clone();
        for step in &p.steps {
            let (base, tab) = step.commit;
            commit_counts(gpu, &m.store, &copies, base, tab, &mut counts)?;
            let prep = m.op.attention().prepare(
                gpu,
                &mut m.store,
                &[StoreRow {
                    conversation: id,
                    parent: None,
                }],
                &step.src,
                step.tab,
            )?;
            counts[step.base..step.base + step.src.sources].copy_from_slice(&prep.counts);
            copies = m.store.commit_deferred(gpu, &[0])?;
        }
        let stats = p.program.run(gpu, &counts, 1, self.opts.mode)?;
        for a in &mut self.attn {
            a.deferred.clear();
        }
        m.deferred.clear();
        self.last.add(&stats);
        self.chain_steps += depth as u64;
        if self.opts.gpu_timestamps {
            let ticks = gpu.read_timestamps(5 * TS_PER_PROGRAM, 2)?;
            let seconds =
                ticks[1].saturating_sub(ticks[0]) as f64 * gpu.timestamp_period_ns() * 1e-9;
            *self
                .last
                .gpu_seconds
                .entry("draft_step".into())
                .or_default() += seconds;
            *self.gpu_totals.entry("draft_step".into()).or_default() += seconds;
            *self
                .gpu_totals
                .entry("passes/draft_step".into())
                .or_default() += depth as f64;
            write_gpu_totals(&self.opts, &self.gpu_totals);
        }
        self.last.draft_head_bytes = depth as u64 * head.dlist_bytes(list.len());
        self.last.head_bytes = self.last.draft_head_bytes;
        self.last.draft_shortlist_steps = depth as u32;
        self.last.draft_steps = depth as u32;
        let raw = gpu.read_u32(
            p.io,
            depth as u64 * PARAM,
            depth * (RESULT as usize + hidden.len()),
        )?;
        let (choices, h) = raw.split_at(depth * RESULT as usize);
        let mut out = PickedDraft::default();
        for w in choices.as_chunks::<{ RESULT as usize }>().0 {
            let q = f32::from_bits(w[4]);
            if w[1] != 0 || !q.is_finite() || !head.dlist_valid(w[0], list) {
                return Err(Error::Check("invalid draft chain draw".into()));
            }
            out.tokens.push(w[0]);
            out.probabilities
                .push(if picked { q.clamp(0., 1.) } else { f32::NAN });
        }
        out.hidden.extend(h.iter().copied().map(f32::from_bits));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_page_only() {
        assert!(fits_chain(256, 1, 1, true));
        assert!(!fits_chain(256, 0, 3, true));
        assert!(!fits_chain(256, 253, 3, true));
        assert!(!fits_chain(256, 254, 3, true));
        assert!(!fits_chain(256, 17, 1, false));
        assert!(fits_chain(256, 252, 3, true));
    }
}
