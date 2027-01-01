//! A bounded multi-step draft on a private page. All feedback stays on device until
//! the final fence. Target and draft commits use distinct tables per depth. Page
//! allocation, copy-on-write and draws requiring host filtering use the scalar path.
use super::*;
use crate::device::{Cmd, Recorded};

#[derive(Debug)]
pub(super) struct Step {
    pub(super) commit: (usize, BufferId),
    pub(super) src: AttnSources,
    pub(super) tab: BufferId,
    pub(super) base: usize,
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
    /// Between a chain of one step and the pass behind it ([`VkBackend::run_joined`]).
    link: Option<Recorded>,
    /// What runs between two consecutive timestamps ([`VkOptions::gpu_timestamps`]).
    intervals: Vec<String>,
}

/// Where the phases of a list of stages start, and the kernels of each: a phase is what runs
/// between two barriers. A copy always has a barrier of its own; a fill stays where it is.
fn phases(stages: &[Stage]) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    for (i, s) in stages.iter().enumerate() {
        let (opens, label) = match s {
            Stage::Work(w) | Stage::Indirect { work: w, .. } | Stage::Piece { work: w, .. } => {
                (w.barrier_before, w.label.as_str())
            }
            Stage::Copy { .. } => (true, "copy"),
            Stage::Fill { .. } | Stage::Timestamp { .. } => continue,
        };
        match out.last_mut() {
            Some((_, labels)) if !opens => {
                labels.push_str(" | ");
                labels.push_str(label);
            }
            _ => out.push((i, label.to_owned())),
        }
    }
    out
}

impl Chain {
    pub(super) fn program(&self) -> &Program {
        &self.program
    }
    pub(super) fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        if let Some(link) = self.link {
            gpu.free_recorded(link);
        }
        for b in self.owned {
            gpu.destroy_buffer(b);
        }
    }
}
/// A pass computed together with the draft before it, until it is asked for.
#[derive(Debug)]
pub(super) struct Ahead {
    rows: Vec<RowRequest>,
    specs: Vec<Option<SampleSpec>>,
    options: PassOptions,
    pub(super) pending: Pending,
    pass: (PassOutput, Vec<Option<HeadChoice>>),
    counters: PassCounters,
}

/// Both have run by themselves, and twice their sum stays below the limit every submission in
/// use has to keep.
fn fits_joined(chain: Option<f64>, pass: Option<f64>) -> bool {
    let (Some(c), Some(p)) = (chain, pass) else {
        return false;
    };
    c >= 0.0 && p >= 0.0 && !decode_one::retires(c + p)
}

/// After so many joined passes one draft runs by itself, to know its time.
const JOINED_IN_ROW: u32 = 64;

const LINK_BODY: &str = "
layout(std430, set = 0, binding = 1) readonly buffer Drawn { uint w[]; } IO;
layout(std430, set = 0, binding = 3) buffer Params { uint p[]; } P;
layout(std430, set = 0, binding = 4) buffer Tokens { uint t[]; } TOK;
void main() {
    uint t = min(IO.w[pc.p[1]], pc.p[4]);
    P.p[pc.p[2]] = t;
    TOK.t[1] = t;
    P.p[pc.p[3]] = 2u;
}
";
impl Chain {
    pub(super) fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// Draws and results of its steps.
    pub(super) fn io(&self) -> BufferId {
        self.io
    }

    /// Pool buffers of the stores it was recorded for.
    pub(super) fn buffers(&self) -> &[usize] {
        &self.buffers
    }

    pub(super) fn counts(&self, live: u32) -> Vec<u32> {
        self.counts.resolve(live)
    }

    /// The attention sources of its steps.
    pub(super) fn sources(&self) -> impl Iterator<Item = &AttnSources> {
        self.steps.iter().map(|s| &s.src)
    }

    /// The chain, the link and a pass (its program, counts and rows), in one submission.
    pub(super) fn run_before(
        &self,
        gpu: &mut Gpu,
        first: &[u32],
        pass: (&Program, &[u32], u32),
        meanwhile: &mut dyn FnMut(),
    ) -> Result<PassStats> {
        let link = self
            .link
            .as_ref()
            .ok_or_else(|| Error::Plan("no link behind the chain".into()))?;
        Program::run_joined(gpu, (&self.program, first, 1), link, pass, meanwhile)
    }
}
// Separate draw inputs and output snapshots: [all params | all results | all hidden].
pub(super) const PARAM: u64 = 32;
const RESULT: u64 = 8;

pub(super) fn fits_chain(page: u64, used: u64, steps: usize, private: bool) -> bool {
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
    pub(super) fn can_chain(&self, id: u64, steps: usize) -> bool {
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
        let used = m.store.rows(id).unwrap_or(0) % page;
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
        let group = fast.draft_group;
        if let Some(h) = self.mtp.as_mut().and_then(|m| m.head.as_mut()) {
            h.dlist_init(&mut self.gpu, n as usize, group)?;
        }
        Ok(())
    }

    /// Records the chain for the reach of the conversation, if one guarded
    /// submission holds it. The scores over a very long context do not
    /// leave room for that; the steps then run one by one.
    pub(super) fn chain_fits(&mut self, id: u64, depth: usize) -> Result<bool> {
        self.room_for_draft(id, depth)?;
        let now = self.stores_buffers();
        let Some(m) = self.mtp.as_mut() else {
            return Ok(false);
        };
        if m.chains.get(&depth).is_some_and(|p| p.buffers == now) {
            return Ok(true);
        }
        if m.chain_refused.get(&depth) == Some(&now) {
            return Ok(false);
        }
        if let Some(old) = m.chains.remove(&depth) {
            self.behind.drop_links(&mut self.gpu);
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
                    m.chain_refused.insert(depth, now);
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
            let mut starts = Vec::new();
            let ((param, p_off), (result, r_off)) = head.chain_slots();
            let (hidden, h_off) = m.op.head_input();
            for a in attn.iter() {
                let c = commit_stages(gpu, kernels, &a.store, "target", &mut counts, &mut stages)?;
                owned.push(c.1);
                initial.push(c);
            }
            for k in 0..n {
                let first = stages.len();
                starts.push(first);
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
                    if kernels.fast.draft_one { 1 } else { MAX_STAGE },
                )?;
                if k > 0 {
                    m.op.guard_feedback(
                        gpu,
                        kernels,
                        body.first_mut()
                            .ok_or_else(|| Error::Plan("empty draft".into()))?,
                    )?;
                }
                if kernels.fast.draft_chains {
                    kernels.ordered_drafts +=
                        u32::from(crate::decode_order::draft_beside_commits(&mut body));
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
            let mut intervals = Vec::new();
            if self.opts.gpu_timestamps {
                let base = 5 * TS_PER_PROGRAM;
                gpu.enable_timestamps(6 * TS_PER_PROGRAM)?;
                let mut marks = vec![(0, String::new())];
                if self.opts.gpu_timestamps_fine {
                    marks = phases(&stages);
                    // What comes before the first timestamp would be in no interval.
                    marks[0].0 = 0;
                }
                if marks.len() as u32 + 1 > TS_PER_PROGRAM {
                    return Err(Error::Plan("too many timestamps for one chain".into()));
                }
                let end = base + marks.len() as u32;
                stages.push(Stage::Timestamp { query: end });
                for (query, (at, _)) in (base..end).zip(&marks).rev() {
                    stages.insert(*at, Stage::Timestamp { query });
                }
                intervals = marks
                    .into_iter()
                    .enumerate()
                    .map(|(i, (at, labels))| {
                        let step = starts.iter().filter(|s| **s <= at).count();
                        format!("draft_step/{i:03} step {step}: {labels}")
                    })
                    .collect();
            }
            counts.check(&stages, 1, &[])?;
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
                link: None,
                intervals,
            })
        })();
        for b in owned {
            gpu.destroy_buffer(b);
        }
        result
    }

    /// Lets a draft of one step and the pass behind it run in one submission. The commands of
    /// both stay as they are; between them the drafted token goes into the pass on the device.
    pub fn set_join(&mut self, enabled: bool) {
        self.join = enabled;
    }

    /// Joins however long both take, for the test that compares the bits: a software device is
    /// too slow for the limit. Refused on every other device, where the limit protects it.
    #[doc(hidden)]
    pub fn join_without_time_limit(&mut self) -> Result<()> {
        if self.gpu.caps().device_type != "CPU" {
            return Err(Error::Range("only a software device has no limit".into()));
        }
        self.join_untimed = true;
        Ok(())
    }

    /// The commands between a chain of one step and a pass of two rows: the drafted token
    /// becomes the token of the second row, for the trunk and for the draft block. A draw that
    /// failed left a sentinel; it must not address the embedding table, and the pass is
    /// dropped later ([`VkBackend::draft_and_pass`]).
    fn link_commands(&mut self) -> Result<Vec<Cmd>> {
        let vocab = self.model.desc.vocab as u32;
        let Self {
            gpu,
            kernels,
            mtp,
            params,
            tokens_base,
            mtp_params,
            opts,
            ..
        } = self;
        let m = mtp
            .as_ref()
            .ok_or_else(|| Error::Plan("no draft block".into()))?;
        let io = m
            .chains
            .get(&1)
            .ok_or_else(|| Error::Plan("no chain to join".into()))?
            .io;
        let id = format!("draft-link/{vocab}");
        let mut src = crate::kernelgen::header(1, opts.strict, &id);
        src.push_str(LINK_BODY);
        let pipeline = crate::attn::build(gpu, kernels, &id, &src)?;
        let tok = m.op.token_buffer();
        let mut pc = [0; PC_WORDS];
        pc[1] = PARAM as u32;
        pc[2] = *tokens_base + 1;
        pc[3] = mtp_params.1;
        pc[4] = vocab - 1;
        Ok(vec![
            Cmd::Barrier,
            Cmd::Dispatch {
                pipeline,
                buffers: [io, io, io, params.buffer, tok, tok],
                pc,
                grid: crate::device::GridSrc::Fixed([1, 1, 1]),
            },
            Cmd::Barrier,
        ])
    }

    /// Runs the link by itself, for the evidence every kernel needs before it is used. What it
    /// writes the host writes again before every pass.
    fn probe_link(&mut self) -> Result<()> {
        let cmds = self.link_commands()?;
        let stats = self.gpu.run_once(&[cmds])?;
        self.last.add(&stats);
        Ok(())
    }

    /// Whether the pass of two rows behind a draft of one step can go with it. `end`: the tokens
    /// it reaches.
    fn can_join(&self, options: &PassOptions, end: u64) -> bool {
        self.join
            && self.proven().is_none_or(|proven| end <= proven)
            && self.pair_expected
            && options.mtp_context
            && self.trace.is_none()
            && !self.opts.gpu_timestamps
            && self.pool.free_slots() >= 2
            && (!crate::audit::active() || crate::audit::phase() >= 4)
            && self.joined_in_row < JOINED_IN_ROW
            && if self.join_untimed {
                self.chain_alone_s.is_some() && self.pair_alone_s.is_some()
            } else {
                fits_joined(self.chain_alone_s, self.pair_alone_s)
            }
            && self
                .programs
                .get(&(2, false))
                .is_some_and(|p| p.program.plan.submissions.len() == 1)
    }

    /// Drafts one token and computes the pass that takes it as its second row in the same
    /// submission. The pass waits here until the next call of `forward_picked` asks for exactly
    /// it; for any other request it is dropped, and that one is computed as ever.
    pub(super) fn draft_and_pass(
        &mut self,
        id: u64,
        token: u32,
        hidden: &[f32],
        draws: &[SampleSpec],
        picked: bool,
        before: u64,
    ) -> Result<PickedDraft> {
        let options = PassOptions { mtp_context: true };
        let start = Instant::now();
        self.ensure_program(2, false)?;
        let end = self.conv(id)?.tokens.len() as u64 + 2;
        if draws.len() != 1 || !self.can_join(&options, end) {
            let out = self.run_chain(id, token, hidden, draws, picked);
            self.chain_alone_s = Some(start.elapsed().as_secs_f64());
            self.joined_in_row = 0;
            return out;
        }
        let counts = self.prepare_chain(id, token, hidden, draws)?;
        if let Some(m) = &mut self.mtp {
            // The step's own row is dropped again, as after a chain by itself.
            m.store.truncate(id, before)?;
        }
        if self
            .mtp
            .as_ref()
            .is_some_and(|m| m.chains[&1].link.is_none())
        {
            let link = self
                .link_commands()
                .and_then(|cmds| self.gpu.record_link(cmds));
            let link = match link {
                Ok(link) => link,
                Err(e) => return self.apart(&e, id, token, hidden, draws, picked),
            };
            if let Some(m) = &mut self.mtp {
                m.chains.get_mut(&1).expect("prepared above").link = Some(link);
            }
        }
        // The commits that waited run with the chain.
        let waiting: Vec<_> = self
            .attn
            .iter_mut()
            .map(|a| std::mem::take(&mut a.deferred))
            .collect();
        let waiting_mtp = self.mtp.as_mut().map(|m| std::mem::take(&mut m.deferred));
        let len = self.conv(id)?.tokens.len() as u64;
        let row = |i: u64, token: u32| RowRequest {
            row: Row {
                conversation: id,
                position: len + i,
                parent: (i > 0).then_some(0),
            },
            token,
            logits: false,
        };
        // The second token is on the device only.
        let mut rows = vec![row(0, token), row(1, 0)];
        let next = |at: u64| {
            Some(SampleSpec {
                position: at,
                ..draws[0]
            })
        };
        let specs = vec![next(len + 1), next(len + 2)];
        self.joint = Some(counts);
        let pass = self.forward_impl(&rows, &options, &specs);
        let kept = self.joint.take().is_some();
        if kept {
            self.gpu.not_begun();
        }
        if kept || pass.is_err() {
            // The commits that waited wait on, unless they were handed over.
            for (a, w) in self.attn.iter_mut().zip(waiting) {
                a.deferred = w;
            }
            if let (Some(m), Some(w)) = (&mut self.mtp, waiting_mtp) {
                m.deferred = w;
            }
            let copies = self.mtp.as_mut().map(|m| &mut m.deferred);
            settle_copies(&self.gpu, false, &mut self.attn, copies, &mut self.damaged);
            if self.gpu.front() == crate::device::Front::Kept {
                let e = pass
                    .err()
                    .unwrap_or_else(|| Error::Plan("the joined pass did not run".into()));
                return self.apart(&e, id, token, hidden, draws, picked);
            }
        }
        let pass = pass?;
        let counters = std::mem::take(&mut self.last);
        let out = self.read_chain(id, 1, picked);
        let pending = self.pending.take();
        let total = start.elapsed().as_secs_f64();
        self.joined_in_row += 1;
        let good = out.as_ref().ok().and_then(|d| d.tokens.first().copied());
        match (good, pending) {
            (Some(t), Some(mut pending)) => {
                rows[1].token = t;
                pending.tokens[1] = t;
                self.ahead_s = (total - self.chain_alone_s.unwrap_or(0.0)).max(0.0);
                self.ahead = Some(Ahead {
                    rows,
                    specs,
                    options,
                    pending,
                    pass,
                    counters,
                });
            }
            (_, pending) => {
                self.pending = pending;
                self.discard()?;
            }
        }
        out
    }

    /// Nothing was handed over: from now on drafts run by themselves, this one first.
    fn apart(
        &mut self,
        why: &Error,
        id: u64,
        token: u32,
        hidden: &[f32],
        draws: &[SampleSpec],
        picked: bool,
    ) -> Result<PickedDraft> {
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), "joined drafts are off: {why}");
        self.join = false;
        self.run_chain(id, token, hidden, draws, picked)
    }

    /// The pass that ran ahead, if it is the one asked for; else it is dropped.
    pub(super) fn take_ahead(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
        draws: &[Option<SampleSpec>],
    ) -> Result<Option<(PassOutput, Vec<Option<HeadChoice>>)>> {
        let Some(a) = self.ahead.take() else {
            return Ok(None);
        };
        let same = a.rows == rows && a.options == *options && a.specs == draws;
        self.pending = Some(a.pending);
        if !same {
            self.joined_missed += 1;
            self.discard()?;
            return Ok(None);
        }
        self.joined_passes += 1;
        self.last = a.counters;
        Ok(Some(a.pass))
    }

    /// Recurrent states a pass that ran ahead holds.
    pub(super) fn states_ahead(&self) -> u32 {
        let slots = self.ahead.iter().flat_map(|a| &a.pending.slots);
        slots.filter(|s| **s != NO_SLOT).count() as u32
    }

    /// Passes that ran in one submission with their draft, and those computed for nothing.
    pub fn joined_passes(&self) -> (u64, u64) {
        (self.joined_passes, self.joined_missed)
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
        let counts = self.prepare_chain(id, token, hidden, draws)?;
        let m = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Plan("missing draft".into()))?;
        // The pass that takes these tokens, while the device drafts them.
        let mut look = self.kernels.fast.tables_ahead;
        let mut ahead = early::Ahead {
            attn: &mut self.attn,
            mtp: Some((&m.op, &mut m.store)),
            programs: &self.programs,
        };
        let stats = m.chains[&depth].program.run_meanwhile(
            &mut self.gpu,
            &counts,
            1,
            self.opts.mode,
            &mut || {
                if std::mem::take(&mut look) {
                    ahead.behind_draft(id, depth as u32);
                }
            },
        );
        let waiting = self.mtp.as_mut().map(|m| &mut m.deferred);
        settle_copies(
            &self.gpu,
            stats.is_ok(),
            &mut self.attn,
            waiting,
            &mut self.damaged,
        );
        let stats = stats?;
        self.last.add(&stats);
        self.chain_took(depth, &stats.seconds);
        let out = self.read_chain(id, depth, picked)?;
        // The proof at the start, and the walk that lists the kernels.
        let proving = crate::audit::active() && crate::audit::phase() < 4;
        if self.join && depth == 1 && (proving || self.gpu.config().cache_walk.is_some()) {
            self.probe_link()?;
        }
        if self.kernels.fast.draft_ahead && (proving || self.gpu.config().cache_walk.is_some()) {
            self.probe_behind(depth)?;
        }
        Ok(out)
    }

    fn prepare_chain(
        &mut self,
        id: u64,
        token: u32,
        hidden: &[f32],
        draws: &[SampleSpec],
    ) -> Result<Vec<u32>> {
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
                self.behind.drop_links(&mut self.gpu);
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
        Ok(counts)
    }

    /// What the last chain of `depth` steps left behind.
    pub(super) fn read_chain(
        &mut self,
        id: u64,
        depth: usize,
        picked: bool,
    ) -> Result<PickedDraft> {
        let m = self
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Plan("missing draft".into()))?;
        let p = &m.chains[&depth];
        let head = m
            .head
            .as_ref()
            .ok_or_else(|| Error::Plan("missing list head".into()))?;
        let list = &self.draft_lists[&id];
        let gpu = &self.gpu;
        let dim = self.model.desc.dim;
        self.chain_steps += depth as u64;
        if self.opts.gpu_timestamps {
            let count = p.intervals.len();
            let ticks = gpu.read_timestamps(5 * TS_PER_PROGRAM, count as u32 + 1)?;
            let took = |from: usize, to: usize| {
                ticks[to].saturating_sub(ticks[from]) as f64 * gpu.timestamp_period_ns() * 1e-9
            };
            let seconds = took(0, count);
            // One interval is the whole chain, which has its own key below.
            if count > 1 {
                for (i, name) in p.intervals.iter().enumerate() {
                    self.last.gpu_seconds.insert(name.clone(), took(i, i + 1));
                }
            }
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
        let raw = gpu.read_u32(p.io, depth as u64 * PARAM, depth * (RESULT as usize + dim))?;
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
    fn a_draft_and_its_pass_join_only_once_both_were_timed() {
        assert!(!fits_joined(None, None));
        assert!(!fits_joined(Some(0.002), None));
        assert!(!fits_joined(None, Some(0.021)));
        assert!(fits_joined(Some(0.002), Some(0.021)));
        assert!(fits_joined(Some(0.002), Some(0.047)));
        assert!(!fits_joined(Some(0.003), Some(0.047)));
        assert!(!fits_joined(Some(f64::NAN), Some(0.021)));
    }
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
