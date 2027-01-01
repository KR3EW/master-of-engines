//! One draft step for several conversations: one submission with a row for each.
//!
//! The weights of the block and the packed panel are read once, and the kernels between them run
//! once for all rows. Every row has its own token, hidden state, keys and list, and its draw has
//! the noise of its own conversation. Nothing is committed: like every draft, these are verified
//! by the pass behind them. What cannot go together (another depth, a sampler the device does not
//! know, a list too long for its place, more context than one submission may score) is drafted one after the other as ever.
use super::*;
use crate::head::DraftGroup;
use moe_core::DraftAsk;

/// Conversations of a step.
const MOST: usize = 4;
const RESULT: usize = 8;

/// The recorded step for at most `head.layout().stage` rows, with a head of its own.
#[derive(Debug)]
pub(super) struct Group {
    program: Program,
    counts: CountSources,
    buffers: Vec<usize>,
    initial: Vec<(usize, BufferId)>,
    src: AttnSources,
    attn_base: usize,
    tab: BufferId,
    rows: usize,
    /// Results and hidden states, for the host to read.
    io: BufferId,
    owned: Vec<BufferId>,
    head: Head,
}

impl Group {
    pub(super) fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        self.head.free(gpu);
        for b in self.owned {
            gpu.destroy_buffer(b);
        }
    }
}

/// What is in a recorded step, for reports without a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
    /// Submissions.
    pub submissions: usize,
    /// Kernels started.
    pub dispatches: usize,
    /// Barriers between them.
    pub barriers: usize,
}

impl StepPlan {
    fn of(program: &Program) -> StepPlan {
        let barrier = |c: &&crate::seq::Planned| matches!(c, crate::seq::Planned::Barrier);
        let plan = &program.plan;
        StepPlan {
            submissions: plan.submissions.len(),
            dispatches: plan.dispatches(),
            barriers: plan.submissions.iter().flatten().filter(barrier).count(),
        }
    }
}

impl VkBackend {
    /// Drafts computed in steps for several conversations, and those steps, with warm-up.
    pub fn grouped_drafts(&self) -> (u64, u64) {
        self.grouped
    }

    /// The recorded steps: by the conversations they serve at most, a chain of one step first.
    pub fn draft_plans(&self) -> Vec<(u32, StepPlan)> {
        let Some(m) = &self.mtp else {
            return Vec::new();
        };
        let chain = m.chains.get(&1).map(|c| (1, StepPlan::of(c.program())));
        let groups = m.groups.iter();
        let mut out: Vec<_> = groups
            .map(|(rows, g)| (*rows, StepPlan::of(&g.program)))
            .chain(chain)
            .collect();
        out.sort_by_key(|p| p.0);
        out
    }

    /// The recorded write passes: rows, submissions and the longest estimate of one in seconds.
    pub fn write_plans(&self) -> Vec<(u32, usize, f64)> {
        let plans = self.programs.iter().map(|((rows, _), p)| {
            let plan = &p.program.plan;
            (*rows, plan.submissions.len(), plan.longest_estimate())
        });
        let mut out: Vec<_> = plans.collect();
        out.sort_by_key(|p| p.0);
        out
    }

    /// Conversations that can draft in one step with the kernels in use.
    pub(super) fn group_size(&self) -> usize {
        let on = self.kernels.fast.draft_group == DraftGroup::Together
            && self.opts.draft_shortlist_in_step
            && !self.opts.gpu_timestamps
            && self.mtp.as_ref().is_some_and(|m| m.chain_enabled);
        if on { MOST } else { 1 }
    }

    /// Whether these go together, and their draws.
    fn group_draws(
        &self,
        asks: &[DraftAsk],
        picker: &dyn DraftPicker,
    ) -> Result<Option<Vec<SampleSpec>>> {
        if !(2..=self.group_size()).contains(&asks.len()) || self.trace.is_some() {
            return Ok(None);
        }
        let mut draws = Vec::with_capacity(asks.len());
        for (i, a) in asks.iter().enumerate() {
            let c = self.conv(a.conversation)?;
            let len = c.tokens.len();
            let known = picker.sampling(a.conversation).and_then(|(params, seed)| {
                Some((draft_params(&params, self.kernels.fast.draft_free)?, seed))
            });
            let fits = a.steps == 1
                && (a.first_token as usize) < self.model.desc.vocab
                && len > 0
                && c.mtp_len == len - 1
                && c.last_hidden.len() == self.model.desc.dim
                && self.draft_lists.contains_key(&a.conversation)
                && asks[..i].iter().all(|b| b.conversation != a.conversation);
            let (true, Some((params, seed))) = (fits, known) else {
                return Ok(None);
            };
            draws.push(sample_spec(&params, seed, (len + 1) as Position));
        }
        Ok(Some(draws))
    }

    /// The drafts of `asks` in one step; `None`: they have to go one after the other.
    pub(super) fn draft_together(
        &mut self,
        asks: &[DraftAsk],
        picker: &dyn DraftPicker,
    ) -> Result<Option<Vec<PickedDraft>>> {
        let Some(draws) = self.group_draws(asks, picker)? else {
            return Ok(None);
        };
        self.ahead_s = 0.0;
        let mut end = 0;
        for a in asks {
            self.check_idle(a.conversation)?;
            end = end.max(self.conv(a.conversation)?.tokens.len() + 1);
        }
        self.within_proof(end as u64)?;
        self.discard()?;
        self.last = PassCounters::default();
        let stage = if asks.len() == 2 { 2 } else { MOST as u32 };
        // The step reads the keys of all of them.
        let ids: Vec<u64> = asks.iter().map(|a| a.conversation).collect();
        self.room_for_drafts(&ids, 1)?;
        if !self.ensure_group(stage)? {
            return Ok(None);
        }
        let Some(counts) = self.prepare_group(stage, asks, &draws)? else {
            return Ok(None);
        };
        let m = (self.mtp.as_mut()).ok_or_else(|| Error::Plan("no draft block".into()))?;
        let g = &m.groups[&stage];
        let live = asks.len() as u32;
        let stats = g.program.run(&mut self.gpu, &counts, live, self.opts.mode);
        // The commits that waited ran in front. The rows of the drafts are not kept.
        settle_copies(
            &self.gpu,
            stats.is_ok(),
            &mut self.attn,
            Some(&mut m.deferred),
            &mut self.damaged,
        );
        let stats = stats?;
        m.store.commit_deferred(&mut self.gpu, &[])?;
        self.last.add(&stats);
        self.read_group(stage, asks).map(Some)
    }

    /// Records the step for `stage` rows unless it is there. `false`: it does not fit one
    /// submission.
    fn ensure_group(&mut self, stage: u32) -> Result<bool> {
        let now = self.stores_buffers();
        let Some(m) = self.mtp.as_mut() else {
            return Ok(false);
        };
        if m.groups.get(&stage).is_some_and(|g| g.buffers == now) {
            return Ok(true);
        }
        if m.group_refused.get(&stage) == Some(&now) {
            return Ok(false);
        }
        if let Some(old) = m.groups.remove(&stage) {
            old.free(&mut self.gpu);
        }
        let made = self.record_group(stage)?;
        let Some(m) = self.mtp.as_mut() else {
            return Ok(false);
        };
        let fits = made.is_some();
        match made {
            Some(g) => {
                m.groups.insert(stage, g);
            }
            None => {
                m.group_refused.insert(stage, now);
            }
        }
        Ok(fits)
    }

    fn record_group(&mut self, stage: u32) -> Result<Option<Group>> {
        self.ensure_mtp_head()?;
        self.select_draft_panel()?;
        let buffers = self.stores_buffers();
        let strict = self.opts.strict;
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
        let missing = |what: &str| Error::Plan(format!("drafts together: no {what}"));
        let m = mtp.as_ref().ok_or_else(|| missing("block"))?;
        let eb = eb.as_ref().ok_or_else(|| missing("expert buffers"))?;
        let panel = m.head.as_ref().and_then(|h| h.panel.as_ref());
        let (x, x_base) = m.op.head_input();
        let head = Head::new(
            gpu,
            kernels,
            &model.arena,
            HeadSpec {
                exact: model.output,
                lowres: None,
                eps: Vec::new(),
                stage,
                cap: DRAFT_SHORTLIST_CAP as u32,
                strict,
                x,
                x_base,
                screen: None,
                rank: false,
            },
            cost,
        )?;
        let dim = model.desc.dim as u64;
        let rows_of = u64::from(stage);
        let mut owned = Vec::new();
        type Made = (
            Program,
            CountSources,
            Vec<(usize, BufferId)>,
            AttnSources,
            [usize; 2],
            [BufferId; 2],
        );
        let result = (|| -> Result<Option<Made>> {
            let io = gpu.create_io_buffer(rows_of * (RESULT as u64 + dim) * 4)?;
            owned.push(io);
            let mut counts = CountSources::new();
            let mut stages = Vec::new();
            let mut initial = Vec::new();
            for store in attn.iter().map(|a| &a.store).chain([&m.store]) {
                let c = commit_stages(gpu, kernels, store, "group", &mut counts, &mut stages)?;
                owned.push(c.1);
                initial.push(c);
            }
            let tab =
                gpu.create_io_buffer(u64::from(m.op.attention().table_words(&m.store)) * 4)?;
            owned.push(tab);
            let rows = counts.reserve(1);
            let (mut body, src, attn_base) = m.op.pass_stages_for_rows(
                gpu,
                kernels,
                &model.arena,
                &m.store,
                HiddenSource::Input,
                tab,
                eb,
                eb.layers() - 1,
                (params.buffer, mtp_params.0, mtp_params.1),
                rows,
                &mut counts,
                stage,
            )?;
            if kernels.fast.draft_chains {
                kernels.ordered_drafts +=
                    u32::from(crate::decode_order::draft_beside_commits(&mut body));
            }
            stages.extend(body);
            let (mut draw, front) = head.shared_stages(gpu, kernels, panel)?;
            // Without a packed panel no stage runs once for all, and a source nothing is recorded
            // for may not count a unit.
            let once = if front > 0 { counts.fixed(1) } else { rows };
            head.chain_resolver(gpu, kernels, &mut draw)?;
            for (i, st) in draw.iter_mut().enumerate() {
                let Stage::Work(w) = st else {
                    return Err(missing("work in a draw"));
                };
                if w.count_source != 0 {
                    return Err(missing("rows as the source of a draw"));
                }
                w.count_source = if i < front { once } else { rows };
            }
            stages.extend(draw);
            let (_, (result, r_off)) = head.chain_slots();
            let results = rows_of * RESULT as u64 * 4;
            for (src, src_offset, dst_offset, bytes) in [
                (result, r_off, 0, results),
                (x, u64::from(x_base) * 4, results, rows_of * dim * 4),
            ] {
                stages.push(Stage::Copy {
                    src,
                    src_offset,
                    dst: io,
                    dst_offset,
                    bytes,
                });
            }
            counts.check(&stages, stage, &[])?;
            let program = Program::build_write(gpu, &stages, cost.seconds_per_dispatch)?;
            if program.plan.submissions.len() != 1 || program.plan.longest_estimate() >= 0.099 {
                program.free(gpu);
                return Ok(None);
            }
            let at = [attn_base, rows];
            Ok(Some((program, counts, initial, src, at, [tab, io])))
        })();
        if let Ok(Some((program, counts, initial, src, [attn_base, rows], [tab, io]))) = result {
            return Ok(Some(Group {
                program,
                counts,
                buffers,
                initial,
                src,
                attn_base,
                tab,
                rows,
                io,
                owned,
                head,
            }));
        }
        head.free(gpu);
        for b in owned {
            gpu.destroy_buffer(b);
        }
        result.map(|_| None)
    }

    /// Writes the inputs of a step; `None`: the lists or draws do not go together.
    fn prepare_group(
        &mut self,
        stage: u32,
        asks: &[DraftAsk],
        draws: &[SampleSpec],
    ) -> Result<Option<Vec<u32>>> {
        let Self {
            gpu,
            mtp,
            attn,
            convs,
            draft_lists,
            params,
            mtp_params,
            ..
        } = self;
        let m = (mtp.as_mut()).ok_or_else(|| Error::Plan("no draft block".into()))?;
        let g = (m.groups.get_mut(&stage)).ok_or_else(|| Error::Plan("no step".into()))?;
        let lists: Vec<(u64, &[u32])> = (asks.iter())
            .map(|a| (a.conversation, &draft_lists[&a.conversation][..]))
            .collect();
        let panel = m.head.as_mut().and_then(|h| h.panel.as_mut());
        if !g.head.shared_lists(gpu, panel, &lists, draws)? {
            return Ok(None);
        }
        let live = asks.len() as u32;
        let mut counts = g.counts.resolve(live);
        counts[g.rows] = live;
        let stores = attn.iter().map(|a| (&a.store, &a.deferred));
        for ((store, copies), &(base, tab)) in
            stores.chain([(&m.store, &m.deferred)]).zip(&g.initial)
        {
            commit_counts(gpu, store, copies, base, tab, &mut counts)?;
        }
        let tokens: Vec<u32> = asks.iter().map(|a| a.first_token).collect();
        gpu.write_u32(m.op.token_buffer(), 0, &tokens)?;
        let (wk, at) = m.op.hidden_input();
        for (r, a) in (0u64..).zip(asks) {
            let hidden = &convs[&a.conversation].last_hidden;
            gpu.write_f32(wk, u64::from(at) + r * hidden.len() as u64, hidden)?;
        }
        gpu.write_u32(params.buffer, u64::from(mtp_params.1), &[live])?;
        let rows: Vec<StoreRow> = (asks.iter())
            .map(|a| StoreRow {
                conversation: a.conversation,
                parent: None,
            })
            .collect();
        let prep = (m.op.attention()).prepare(gpu, &mut m.store, &rows, &g.src, g.tab)?;
        counts[g.attn_base..g.attn_base + g.src.sources].copy_from_slice(&prep.counts);
        Ok(Some(counts))
    }

    fn read_group(&mut self, stage: u32, asks: &[DraftAsk]) -> Result<Vec<PickedDraft>> {
        let m = (self.mtp.as_ref()).ok_or_else(|| Error::Plan("no draft block".into()))?;
        let g = &m.groups[&stage];
        let panel = m.head.as_ref().and_then(|h| h.panel.as_ref());
        let dim = self.model.desc.dim;
        let (rows, live) = (stage as usize, asks.len());
        let raw = (self.gpu).read_u32(g.io, 0, rows * RESULT + live * dim)?;
        let (choices, hidden) = raw.split_at(rows * RESULT);
        let mut out = Vec::with_capacity(live);
        let mut lengths = Vec::with_capacity(live);
        for (r, a) in asks.iter().enumerate() {
            let list = &self.draft_lists[&a.conversation];
            lengths.push(list.len());
            let w = &choices[r * RESULT..][..RESULT];
            let q = f32::from_bits(w[4]);
            // A row the device could not draw has no draft; the others keep theirs.
            if w[1] != 0 || !q.is_finite() {
                out.push(PickedDraft::default());
                continue;
            }
            if !g.head.shared_valid(panel, w[0], list) {
                return Err(Error::Check("invalid draw in a shared draft".into()));
            }
            let own = &hidden[r * dim..][..dim];
            out.push(PickedDraft {
                hidden: own.iter().copied().map(f32::from_bits).collect(),
                tokens: vec![w[0]],
                probabilities: vec![q.clamp(0.0, 1.0)],
            });
        }
        let bytes = g.head.shared_bytes(panel, &lengths);
        self.last.draft_head_bytes = bytes;
        self.last.head_bytes = bytes;
        self.last.draft_shortlist_steps = live as u32;
        self.last.draft_steps = live as u32;
        self.grouped.0 += live as u64;
        self.grouped.1 += 1;
        Ok(out)
    }
}
