//! The prefill path behind [`VkBackend`]: which rows of a pass it reads,
//! running it with the backend's state, the head for the rows that want
//! logits or a draw, reading a prompt step by step with room for other
//! passes in between, and reading part of a chain again after a partial
//! commit.
//!
//! A conversation goes through the prefill path when its rows in a pass
//! form one chain that continues its committed state and has at least
//! [`VkOptions::prefill_threshold`] rows. Its GDP state goes from the
//! committed slot into one new slot (the state after the last row), its
//! keys, values and indexer keys are appended to the stores provisionally,
//! exactly as the write path leaves them; commit and discard treat them like
//! provisional rows of the write path.

use super::*;
use crate::prefill::plan::Interruption;
use crate::prefill::run::{ChunkReport, MAX_SNAPSHOTS, Prefill, PromptRun};
use moe_core::prefill::{PrefillOutput, PrefillRowOutput};

/// What runs between two submissions of a stepwise prefill.
pub type BackendHook<'a> = &'a mut dyn FnMut(&mut VkBackend, &Interruption) -> Result<()>;

/// The backend's state of a stepwise prefill ([`Backend::prefill_begin`]).
#[derive(Debug)]
pub(super) struct Stepping {
    /// The prefill path, taken out of the backend while the prompt is read.
    pf: Prefill,
    run: PromptRun,
    /// The rows of the MTP block are filled.
    mtp: bool,
    /// MTP length of the conversation before the prefill.
    mtp_len_before: usize,
    /// Slots taken for checkpoints: (committed length, slot), ascending.
    snapshots: Vec<(u64, u32)>,
    /// How many of `snapshots` were handed out as checkpoints.
    handed: usize,
    /// The last checkpoint handed out (where an abort returns to).
    last_point: Option<VkCheckpoint>,
    /// A checkpoint without a slot is an error.
    strict: bool,
    /// Recording a chunk is a step of its own (no submission in it).
    split: bool,
    /// Checkpoints skipped for want of a slot.
    skipped_checkpoints: u32,
    /// Seconds inside the steps.
    step_s: f64,
    request: PrefillRequest,
}

impl Stepping {
    /// The conversation being read.
    pub(super) fn conversation(&self) -> ConversationId {
        self.request.conversation
    }
}

/// What [`VkBackend::prefill_conversation`] did.
#[derive(Debug, Clone)]
pub struct PrefillDone {
    /// One report per chunk.
    pub reports: Vec<ChunkReport>,
    /// Checkpoints at the requested positions (committed length, checkpoint).
    pub checkpoints: Vec<(Position, VkCheckpoint)>,
    /// Calls of the hook.
    pub interruptions: u32,
    /// Seconds spent in the hook.
    pub hook_s: f64,
    /// Wall clock without the hook.
    pub total_s: f64,
}

impl PrefillDone {
    /// Submissions of all chunks.
    pub fn submissions(&self) -> u32 {
        self.reports.iter().map(|r| r.run.submissions).sum()
    }
    /// Longest submission.
    pub fn longest_s(&self) -> f64 {
        self.reports
            .iter()
            .map(|r| r.run.longest_s)
            .fold(0.0, f64::max)
    }
}

impl VkBackend {
    /// Refuses operations on a conversation a stepwise prefill is reading, and on one that lost
    /// a row.
    pub(super) fn check_idle(&self, c: ConversationId) -> Result<()> {
        if self.damaged.contains(&c) {
            return Err(Error::Check(format!(
                "a submission failed with a row of conversation {c}: it can only be closed"
            )));
        }
        self.check_unread(c)
    }

    /// Refuses operations on a conversation a stepwise prefill is reading.
    pub(super) fn check_unread(&self, c: ConversationId) -> Result<()> {
        if self.prefill_busy.contains(&c) {
            Err(Error::Range(format!(
                "conversation {c} is being read by the prefill path"
            )))
        } else {
            Ok(())
        }
    }

    /// Whether the prefill path is reading, one prompt or several.
    pub(super) fn reads_prompt(&self) -> bool {
        self.stepping.is_some() || self.shared_chunk.is_some()
    }

    /// Whether the prefill path can serve a pass with these options.
    pub(super) fn prefill_usable(&self, options: &PassOptions) -> bool {
        self.opts.prefill_threshold > 0
            && self.prefill_busy.is_empty()
            && self.trace.is_none()
            && (!options.mtp_context || self.mtp_fillable())
    }

    /// Whether the prefill path can fill the MTP block's rows (its
    /// attention has the trunk's shape).
    pub(super) fn mtp_fillable(&self) -> bool {
        let desc = &self.model.desc;
        match (&self.model.mtp, &desc.mtp, &self.mtp) {
            (Some(_), Some(md), Some(_)) => {
                attn_shape(desc, &md.attn) == attn_shape(desc, &desc.attn)
            }
            _ => false,
        }
    }

    /// The conversations of a pass that go through the prefill path, with
    /// their rows in chain order.
    pub(super) fn prefill_chains(
        &self,
        rows: &[Row],
        options: &PassOptions,
    ) -> Vec<(ConversationId, Vec<usize>)> {
        if !self.prefill_usable(options) {
            return Vec::new();
        }
        let mut order: Vec<ConversationId> = Vec::new();
        let mut of: HashMap<ConversationId, Vec<usize>> = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            let e = of.entry(r.conversation).or_default();
            if e.is_empty() {
                order.push(r.conversation);
            }
            e.push(i);
        }
        let mut out = Vec::new();
        for c in order {
            let idx = &of[&c];
            let chain = rows[idx[0]].parent.is_none()
                && idx
                    .windows(2)
                    .all(|w| rows[w[1]].parent == Some(w[0] as u32));
            let committed = self.convs.get(&c).map_or(0, |v| v.tokens.len()) as u64;
            let fits = committed + idx.len() as u64 <= u64::from(self.opts.max_context);
            if chain && fits && idx.len() >= self.opts.prefill_threshold as usize {
                out.push((c, idx.clone()));
            }
        }
        out
    }

    pub(super) fn ensure_prefill(&mut self) -> Result<()> {
        if self.reads_prompt() {
            return Err(Error::Range(
                "the prefill path is reading a prompt step by step".into(),
            ));
        }
        if self.prefill.is_none() {
            self.restore_prefill()?;
            let context = match &self.memory {
                Some(m) => m.prefill,
                None => self.opts.max_context,
            };
            let mut pf = new_prefill(
                &mut self.gpu,
                &self.model,
                &self.opts,
                context,
                self.resident.as_ref(),
            )?;
            if let Some(l) = self.take_learned() {
                pf.set_learned(l);
            }
            self.prefill = Some(pf);
        }
        Ok(())
    }

    /// Reads `tokens` of a conversation at positions `base..` from GDP slot
    /// `src` into `dst`, start to end. The stores must hold `base` rows of
    /// the conversation; on an error they are back at `base`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_run(
        &mut self,
        conversation: ConversationId,
        base: u64,
        tokens: &[u32],
        src: u32,
        dst: u32,
        snapshots: &[(u64, u32)],
        keep_hidden: bool,
        mtp_before: Option<&[f32]>,
        mut hook: Option<BackendHook<'_>>,
    ) -> Result<(PromptRun, u32, f64)> {
        self.ensure_prefill()?;
        self.flush_commits()?;
        self.prefill_reach(base + tokens.len() as u64)?;
        if !self.have_pages(self.pages_for(tokens.len() as u64))? && !self.in_place {
            return Err(Error::NoRoom("a prompt needs new pages".into()));
        }
        let mut pf = self
            .prefill
            .take()
            .ok_or_else(|| Error::Plan("prefill path".into()))?;
        let chunk = prompt_chunk(&self.opts, self.opts.prefill_chunk, tokens.len());
        let mut run = pf.start_prompt_mtp(
            conversation,
            base,
            tokens,
            src,
            dst,
            snapshots,
            chunk,
            keep_hidden,
            mtp_before,
        );
        let started = Instant::now();
        let mut interruptions = 0u32;
        let mut hook_s = 0.0;
        let result = loop {
            let finished = run.reports.len();
            let step = {
                let VkBackend {
                    gpu,
                    kernels,
                    model,
                    pool,
                    attn,
                    mtp,
                    ..
                } = self;
                let mut stores: Vec<&mut KvStore> = attn.iter_mut().map(|a| &mut a.store).collect();
                let mut ms = mtp.as_mut().map(|m| &mut m.store);
                let r = pf.prompt_step(
                    gpu,
                    kernels,
                    model,
                    pool,
                    &mut stores,
                    ms.as_deref_mut(),
                    &mut run,
                );
                if r.is_err() {
                    pf.abort_prompt(gpu, &mut stores, ms, &mut run);
                }
                r
            };
            match step {
                Ok(done) => {
                    // The rates follow what the device measured.
                    if run.reports.len() > finished
                        && let Some(r) = run.reports.last()
                    {
                        let before = pf.options().cost;
                        let factor = pf.calibrate(r);
                        trace_chunk(
                            &mut self.prefill_trace,
                            r,
                            before,
                            factor,
                            pf.options().cost,
                        );
                    }
                    if done {
                        break Ok(());
                    }
                }
                Err(e) => break Err(e),
            }
            if let Some(h) = hook.as_deref_mut() {
                let (done, total, next) = run.chunk_progress().unwrap_or((0, 0, String::new()));
                let t = Instant::now();
                let r = h(
                    self,
                    &Interruption {
                        done,
                        total,
                        next,
                        elapsed_s: started.elapsed().as_secs_f64() - hook_s,
                    },
                );
                hook_s += t.elapsed().as_secs_f64();
                interruptions += 1;
                if let Err(e) = r {
                    let VkBackend { gpu, attn, mtp, .. } = self;
                    let mut stores: Vec<&mut KvStore> =
                        attn.iter_mut().map(|a| &mut a.store).collect();
                    let ms = mtp.as_mut().map(|m| &mut m.store);
                    pf.abort_prompt(gpu, &mut stores, ms, &mut run);
                    break Err(e);
                }
            }
        };
        self.prefill = Some(pf);
        result.map(|()| (run, interruptions, hook_s))
    }

    /// Adds what a prefill did to the counters of the call.
    fn count_prefill(counters: &mut PassCounters, run: &PromptRun) {
        Self::count_chunks(counters, run.len() as u32, &run.reports);
    }

    pub(super) fn count_chunks(counters: &mut PassCounters, rows: u32, reports: &[ChunkReport]) {
        counters.prefill_rows += rows;
        for r in reports {
            counters.prefill_chunks += 1;
            counters.prefill_submissions += r.run.submissions;
            counters.submissions += r.run.submissions;
            counters.dispatches += r.run.dispatches;
            counters.seconds.extend_from_slice(&r.run.seconds);
            counters.prefill_seconds += r.run.seconds.iter().sum::<f64>();
            counters.prefill_longest_s = counters.prefill_longest_s.max(r.run.longest_s);
            counters.trunk_bytes += r.trunk_bytes;
            counters.expert_bytes += r.expert_bytes;
            counters.expert_items += r.experts_used.iter().map(|e| u64::from(*e)).sum::<u64>();
            *counters
                .prefill_profile
                .entry("recording".into())
                .or_default() += r.run.record_s;
            *counters
                .prefill_profile
                .entry("host_prepare".into())
                .or_default() += r.prepare_s;
            if r.labels.len() == r.run.seconds.len() {
                for ((label, _), s) in r.labels.iter().zip(&r.run.seconds) {
                    *counters
                        .prefill_profile
                        .entry(crate::prefill::run::adapt::category(label).into())
                        .or_default() += s;
                    // The stage without layer, part and row range (keys
                    // `detail/...`; not part of the category sums).
                    *counters
                        .prefill_profile
                        .entry(format!("detail/{}", crate::prefill::f16::label_stem(label)))
                        .or_default() += s;
                }
            }
        }
    }

    /// The rows `idx` of a pass (one chain of `conversation`) through the
    /// prefill path; their logits and draws through the head.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_rows(
        &mut self,
        conversation: ConversationId,
        idx: &[usize],
        requests: &[RowRequest],
        options: &PassOptions,
        draws: &[Option<SampleSpec>],
        pending: &mut Pending,
        logits_out: &mut [Option<Vec<f32>>],
        choices: &mut [Option<HeadChoice>],
        counters: &mut PassCounters,
    ) -> Result<()> {
        let d = self.model.desc.dim;
        let c = self.conv(conversation)?.clone();
        let base = c.tokens.len() as u64;
        let tokens: Vec<u32> = idx.iter().map(|i| requests[*i].token).collect();
        let last = *idx
            .last()
            .ok_or_else(|| Error::Range("prefill: empty chain".into()))?;
        let dst = pending.slots[last];
        let inside: Vec<(u64, u32)> = (0u64..)
            .zip(idx)
            .filter(|(_, i)| **i != last && pending.slots[**i] != super::NO_SLOT)
            .map(|(k, i)| (base + k, pending.slots[*i]))
            .collect();
        pending
            .provisional
            .insert(conversation, (base, c.mtp_len as u64));
        let mtp_before = options.mtp_context.then_some(c.last_hidden.as_slice());
        let (run, _, _) = self.prefill_run(
            conversation,
            base,
            &tokens,
            c.slot,
            dst,
            &inside,
            true,
            mtp_before,
            None,
        )?;
        if run.hidden.len() != idx.len() * d {
            return Err(Error::Check("prefill: hidden states missing".into()));
        }
        for (k, i) in idx.iter().enumerate() {
            pending.hidden[*i] = run.hidden[k * d..(k + 1) * d].to_vec();
            // The MTP rows of the chain are in the block's store (their
            // hidden outputs are not computed: the interface leaves them out).
            pending.has_mtp[*i] = options.mtp_context && base + k as u64 > 0;
        }
        Self::count_prefill(counters, &run);
        // The head for the rows that want logits or a draw.
        let need: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|i| requests[*i].logits || draws.get(*i).is_some_and(Option::is_some))
            .collect();
        let need = self.block_draws(&need, requests, draws, pending, choices, counters)?;
        for batch in need.chunks(MAX_STAGE as usize) {
            self.head_rows(
                batch, requests, draws, pending, logits_out, choices, counters,
            )?;
        }
        Ok(())
    }

    /// Whether long chains are blocks ([`VkOptions::blocks`]).
    pub fn has_blocks(&self) -> bool {
        self.opts.blocks
    }

    /// Whether a chain of `rows` rows on the prefill path is a block ([`VkOptions::blocks`]).
    pub(super) fn keeps_states(&self, rows: usize) -> bool {
        self.opts.blocks && rows <= block_head::ROWS as usize
    }

    /// Draws for the rows of a block from one product; returns the rows left for the head of
    /// the write path: all of them where this way is closed, else those it could not decide.
    fn block_draws(
        &mut self,
        need: &[usize],
        requests: &[RowRequest],
        draws: &[Option<SampleSpec>],
        pending: &Pending,
        choices: &mut [Option<HeadChoice>],
        counters: &mut PassCounters,
    ) -> Result<Vec<usize>> {
        let coop = crate::prefill::f16::PrefillRounding::DeviceF16;
        let specs: Vec<SampleSpec> = need
            .iter()
            .filter(|i| !requests[**i].logits)
            .filter_map(|i| draws.get(*i).copied().flatten())
            .collect();
        if need.is_empty()
            || specs.len() != need.len()
            || !self.keeps_states(need.len())
            || self.opts.prefill.rounding != coop
        {
            return Ok(need.to_vec());
        }
        self.ensure_head(MAX_STAGE)?;
        let matrix = self.model.output;
        if self.block_head.is_none() {
            self.block_head = Some(BlockHead::new(&mut self.gpu, matrix.rows, matrix.cols)?);
        }
        let cost = match &self.prefill {
            Some(p) => p.options().cost,
            None => self.opts.prefill.cost,
        };
        // A quarter, as the first submissions of a prompt: the rate is learned elsewhere.
        let budget = self.gpu.config().budget_s / 4.0;
        let hidden: Vec<&[f32]> = need.iter().map(|i| pending.hidden[*i].as_slice()).collect();
        let VkBackend {
            gpu,
            kernels,
            model,
            heads,
            block_head: Some(block),
            cost: write,
            ..
        } = self
        else {
            return Err(Error::Plan("block head".into()));
        };
        let head = heads
            .get(&MAX_STAGE)
            .ok_or_else(|| Error::Plan("head".into()))?;
        let drawn = block.draw(
            gpu,
            kernels,
            &model.arena,
            matrix,
            head,
            (&cost, write),
            budget,
            &hidden,
            &specs,
        )?;
        let Some((drawn, submissions)) = drawn else {
            return Ok(need.to_vec());
        };
        counters.submissions += submissions;
        counters.head_bytes += head.matrix_bytes();
        let mut left = Vec::new();
        for (i, c) in need.iter().zip(drawn) {
            if c.fallback.is_some() || c.token.is_none() {
                left.push(*i);
            } else {
                choices[*i] = Some(c);
            }
        }
        Ok(left)
    }

    /// Logits and draws of up to eight rows whose hidden states are known.
    #[allow(clippy::too_many_arguments)]
    fn head_rows(
        &mut self,
        batch: &[usize],
        requests: &[RowRequest],
        draws: &[Option<SampleSpec>],
        pending: &Pending,
        logits_out: &mut [Option<Vec<f32>>],
        choices: &mut [Option<HeadChoice>],
        counters: &mut PassCounters,
    ) -> Result<()> {
        let d = self.model.desc.dim;
        let live = batch.len() as u32;
        let stage = stage_for(live)?;
        self.ensure_head(stage)?;
        for (r, i) in batch.iter().enumerate() {
            self.gpu.write_f32(
                self.work,
                u64::from(self.regions.hidden) + (r * d) as u64,
                &pending.hidden[*i],
            )?;
        }
        let want_draw = batch
            .iter()
            .any(|i| draws.get(*i).is_some_and(Option::is_some));
        let mode = self.opts.mode;
        let VkBackend { gpu, heads, .. } = self;
        let head = heads
            .get_mut(&stage)
            .ok_or_else(|| Error::Plan("head".into()))?;
        if want_draw {
            let specs: Vec<SampleSpec> = batch
                .iter()
                .map(|i| draws[*i].unwrap_or_else(SampleSpec::greedy))
                .collect();
            let (ch, pass) = head.sample(gpu, crate::head::HeadMethod::Full, &specs, &[], mode)?;
            counters.submissions += pass.stats.submissions;
            counters.dispatches += pass.stats.dispatches;
            counters.host_read_bytes += u64::from(live) * 32;
            for (r, c) in ch.into_iter().enumerate() {
                if draws[batch[r]].is_some() {
                    choices[batch[r]] = Some(c);
                }
            }
        } else {
            let s = head.logits(gpu, live, mode)?;
            counters.add(&s);
        }
        counters.head_bytes += head.matrix_bytes();
        for (r, i) in batch.iter().enumerate() {
            if requests[*i].logits {
                logits_out[*i] = Some(head.read_logits(gpu, r as u32)?);
                counters.host_read_bytes += self.model.desc.vocab as u64 * 4;
            }
        }
        Ok(())
    }

    /// After a commit that kept only the first rows of a prefill chain:
    /// reads those rows again from the committed state, so that the
    /// conversation's GDP slot holds the state after the last kept row.
    pub(super) fn prefill_recompute(&mut self, r: Recompute) -> Result<()> {
        self.flush_commits()?;
        for a in &mut self.attn {
            a.store.truncate(r.conversation, r.len)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store.truncate(r.conversation, r.mtp_len)?;
        }
        let src = self.conv(r.conversation)?.slot;
        let dst = self.take_state()?;
        let mtp_before = r.mtp.then_some(r.hidden_before.as_slice());
        let run = self.prefill_run(
            r.conversation,
            r.len,
            &r.tokens,
            src,
            dst,
            &[],
            false,
            mtp_before,
            None,
        );
        if let Err(e) = run {
            self.pool.release(dst);
            return Err(e);
        }
        let c = self
            .convs
            .get_mut(&r.conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {}", r.conversation)))?;
        let old = std::mem::replace(&mut c.slot, dst);
        self.pool.release(old);
        self.last.prefill_recomputed_rows += r.tokens.len() as u32;
        Ok(())
    }

    /// Reads a prompt into a conversation and commits it, one submission at
    /// a time: between two submissions `hook` runs with the backend, and may
    /// run write passes (forward and commit) of other conversations. The
    /// conversation itself is not available until this returns.
    ///
    /// `checkpoints_at` names committed lengths (`base < len ≤ base +
    /// tokens.len()`) to return checkpoints for, taken from the state at
    /// that point inside the prompt (no extra pass).
    ///
    /// With `mtp` the rows of the MTP block are filled
    /// too, so that drafting can begin right after (the conversation must
    /// have them from its start, as passes with MTP context leave them).
    ///
    /// This is [`Backend::prefill_step`] in a loop; if the hook fails, the
    /// conversation is left as it was before the call.
    pub fn prefill_conversation(
        &mut self,
        conversation: ConversationId,
        tokens: &[TokenId],
        checkpoints_at: &[Position],
        mtp: bool,
        hook: &mut dyn FnMut(&mut VkBackend, &Interruption) -> Result<()>,
    ) -> Result<PrefillDone> {
        let started = Instant::now();
        let request = PrefillRequest {
            conversation,
            tokens: tokens.to_vec(),
            checkpoints_at: checkpoints_at.to_vec(),
            outputs: Vec::new(),
            options: PassOptions { mtp_context: mtp },
            chunk: self.opts.prefill_chunk as usize,
        };
        let mut task = self.begin_native(request, true)?;
        let mut checkpoints = Vec::new();
        let mut interruptions = 0u32;
        let mut hook_s = 0.0;
        loop {
            let (step, finished) = self.step_native(&mut task)?;
            checkpoints.extend(step.checkpoints);
            if let Some(run) = finished {
                return Ok(PrefillDone {
                    reports: run.reports,
                    checkpoints,
                    interruptions,
                    hook_s,
                    total_s: started.elapsed().as_secs_f64() - hook_s,
                });
            }
            let (done, total, next) = self
                .stepping
                .as_ref()
                .and_then(|s| s.run.chunk_progress())
                .unwrap_or((0, 0, String::new()));
            let t = Instant::now();
            let r = hook(
                self,
                &Interruption {
                    done,
                    total,
                    next,
                    elapsed_s: started.elapsed().as_secs_f64() - hook_s,
                },
            );
            hook_s += t.elapsed().as_secs_f64();
            interruptions += 1;
            if let Err(e) = r {
                drop(checkpoints);
                self.abort_native(false)?;
                return Err(e);
            }
        }
    }

    /// Begins a prefill on the backend's own prefill path. `strict`: a
    /// checkpoint whose slot cannot be had is an error (else it is skipped,
    /// and slots for checkpoints are only taken while the pool keeps room
    /// for a write pass).
    pub(super) fn begin_native(
        &mut self,
        request: PrefillRequest,
        strict: bool,
    ) -> Result<PrefillTask> {
        let conversation = request.conversation;
        self.discard()?;
        self.flush_commits()?;
        self.reclaim();
        self.check_idle(conversation)?;
        if self.reads_prompt() {
            return Err(Error::Range(
                "another prompt is being read by the prefill path".into(),
            ));
        }
        let c = self.conv(conversation)?.clone();
        let tokens = &request.tokens;
        if tokens.is_empty() || !tokens.iter().all(|t| self.takes(*t)) {
            return Err(Error::Range(
                "prefill: tokens empty or outside the vocabulary".into(),
            ));
        }
        let base = c.tokens.len() as u64;
        let end = base + tokens.len() as u64;
        if end > u64::from(self.opts.max_context) {
            return Err(Error::Range(format!(
                "prefill: {end} tokens exceed the context of {}",
                self.opts.max_context
            )));
        }
        request.check(base).map_err(Error::Range)?;
        let mtp = request.options.mtp_context;
        if mtp && (!self.mtp_fillable() || (base > 0 && c.mtp_len + 1 != c.tokens.len())) {
            return Err(Error::Range(
                "prefill: MTP rows wanted, but the conversation lacks them or the path cannot fill them"
                    .into(),
            ));
        }
        self.clear_for_reading(end)?;
        self.ensure_prefill()?;
        self.prefill_reach(end)?;
        let dst = self.take_state()?;
        let Some(pf) = self.prefill.take() else {
            self.pool.release(dst);
            return Err(Error::Plan("prefill path".into()));
        };
        let chunk = match request.chunk {
            0 => self.opts.prefill_chunk,
            n => u32::try_from(n).unwrap_or(u32::MAX),
        };
        let chunk = prompt_chunk(&self.opts, chunk, tokens.len());
        let mtp_before = mtp.then_some(c.last_hidden.as_slice());
        let run = pf.start_prompt_mtp(
            conversation,
            base,
            tokens,
            c.slot,
            dst,
            &[],
            chunk,
            !request.outputs.is_empty()
                && (!pf.options().last_only
                    || request
                        .outputs
                        .iter()
                        .any(|o| o.row + 1 != request.tokens.len())),
            mtp_before,
        );
        let chunk_rows = (chunk as usize).clamp(1, pf.options().max_rows as usize);
        self.prefill_busy = vec![conversation];
        self.stepping = Some(Box::new(Stepping {
            pf,
            run,
            mtp,
            mtp_len_before: c.mtp_len,
            snapshots: Vec::new(),
            handed: 0,
            last_point: None,
            strict,
            split: !strict,
            skipped_checkpoints: 0,
            step_s: 0.0,
            request,
        }));
        Ok(PrefillTask::native(
            self.stepping
                .as_ref()
                .map(|s| s.request.clone())
                .unwrap_or_default(),
            base,
            chunk_rows,
        ))
    }

    /// One step of the prefill in progress: one submission (the first step
    /// of a chunk also records it). Returns the finished run with the last
    /// step. On an error the conversation is left as it was before the
    /// prefill.
    pub(super) fn step_native(
        &mut self,
        task: &mut PrefillTask,
    ) -> Result<(PrefillStep<VkCheckpoint>, Option<PromptRun>)> {
        let started = Instant::now();
        let mut st = match self.stepping.take() {
            Some(st) if st.request.conversation == task.conversation() => st,
            other => {
                self.stepping = other;
                return Err(Error::Range(format!(
                    "no prefill of conversation {} is in progress",
                    task.conversation()
                )));
            }
        };
        let base = st.run.base;
        // Slots for the checkpoints inside the chunk that begins now.
        if let Some((first, n)) = st.run.next_chunk() {
            match self.have_pages(self.pages_for(n as u64)) {
                Ok(true) => {}
                other => {
                    self.stepping = Some(st);
                    let _ = self.abort_native(false);
                    return Err(other.err().unwrap_or_else(|| {
                        Error::NoRoom(format!("a prompt needs new pages after {first} tokens"))
                    }));
                }
            }
            // Checkpoints dropped since the last chunk gave theirs back.
            self.reclaim();
            let mut wanted: Vec<u64> = st
                .request
                .checkpoints_at
                .iter()
                .copied()
                .filter(|at| *at > first && *at <= first + n as u64)
                .collect();
            // A chunk has room for so many; the later ones save more reading.
            if !st.strict {
                let over = wanted.len().saturating_sub(MAX_SNAPSHOTS as usize);
                wanted.drain(..over);
                st.skipped_checkpoints += over as u32;
            }
            for at in wanted {
                let room = st.strict || self.states_left() > self.opts.max_pass_rows.max(MAX_STAGE);
                let slot = if room {
                    self.take_state()
                } else {
                    Err(Error::Range("no slot for a checkpoint".into()))
                };
                match slot {
                    Ok(slot) => {
                        st.run.add_snapshot(at - 1, slot);
                        st.snapshots.push((at, slot));
                    }
                    // Without `strict` the prompt is read all the same: a missing checkpoint
                    // costs reading again, it is no fault of the device.
                    Err(e) if st.strict => {
                        self.stepping = Some(st);
                        let _ = self.abort_native(false);
                        return Err(e);
                    }
                    Err(_) => st.skipped_checkpoints += 1,
                }
            }
        }
        let finished = st.run.reports.len();
        // Recording a chunk is a step of its own where asked for (it takes
        // host time comparable to a submission).
        let record_only = st.split && st.run.next_chunk().is_some();
        let step = {
            let VkBackend {
                gpu,
                kernels,
                model,
                pool,
                attn,
                mtp,
                ..
            } = self;
            let mut stores: Vec<&mut KvStore> = attn.iter_mut().map(|a| &mut a.store).collect();
            let ms = mtp.as_mut().map(|m| &mut m.store);
            if record_only {
                st.pf
                    .prompt_begin(gpu, kernels, model, pool, &mut stores, ms, &mut st.run)
                    .map(|_| false)
            } else {
                st.pf
                    .prompt_step(gpu, kernels, model, pool, &mut stores, ms, &mut st.run)
            }
        };
        let done = match step {
            Ok(done) => done,
            Err(e) => {
                st.step_s += started.elapsed().as_secs_f64();
                self.stepping = Some(st);
                let _ = self.abort_native(false);
                return Err(e);
            }
        };
        if st.run.reports.len() > finished
            && let Some(r) = st.run.reports.last()
        {
            // The rates follow what the device measured.
            let before = st.pf.options().cost;
            let factor = st.pf.calibrate(r);
            trace_chunk(
                &mut self.prefill_trace,
                r,
                before,
                factor,
                st.pf.options().cost,
            );
        }
        // Checkpoints whose chunk has finished.
        let read = base + st.run.done() as u64;
        let mut checkpoints = Vec::new();
        while let Some(&(at, slot)) = st.snapshots.get(st.handed) {
            if at > read {
                break;
            }
            let hidden = st
                .run
                .snapshot_hidden
                .iter()
                .find(|(p, _)| *p == at - 1)
                .map(|(_, h)| h.clone())
                .unwrap_or_default();
            let cp = VkCheckpoint {
                len: at as usize,
                mtp_len: if st.mtp {
                    at as usize - 1
                } else {
                    st.mtp_len_before.min(at as usize)
                },
                last_hidden: hidden,
                slot: Arc::new(SlotGuard {
                    slot,
                    released: self.released.clone(),
                }),
            };
            st.last_point = Some(cp.clone());
            checkpoints.push((at, cp));
            st.handed += 1;
        }
        st.step_s += started.elapsed().as_secs_f64();
        let submissions = u32::from(!record_only);
        if !done {
            self.stepping = Some(st);
            return Ok((
                PrefillStep {
                    done: false,
                    committed: base,
                    read,
                    checkpoints,
                    outputs: Vec::new(),
                    submissions,
                },
                None,
            ));
        }
        // The whole prompt is in: commit tokens, slot and last hidden state.
        let Stepping {
            pf,
            run,
            mtp,
            request,
            step_s,
            ..
        } = *st;
        self.prefill = Some(pf);
        self.prefill_busy.clear();
        let conversation = request.conversation;
        let d = self.model.desc.dim;
        let cv = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        cv.tokens.extend_from_slice(&request.tokens);
        cv.last_hidden = if run.hidden.len() >= d {
            run.hidden[run.hidden.len() - d..].to_vec()
        } else {
            Vec::new()
        };
        if mtp {
            cv.mtp_len = cv.tokens.len() - 1;
        }
        let old = std::mem::replace(&mut cv.slot, run.dst_slot());
        self.pool.release(old);
        let mut counters = PassCounters::default();
        Self::count_prefill(&mut counters, &run);
        counters.rows = request.tokens.len() as u32;
        let outputs = self.prefill_outputs(&request, &run, &mut counters)?;
        counters.total_s = step_s + started.elapsed().as_secs_f64();
        self.last = counters;
        task.set_finished();
        let committed = base + request.tokens.len() as u64;
        Ok((
            PrefillStep {
                done: true,
                committed,
                read: committed,
                checkpoints,
                outputs,
                submissions,
            },
            Some(run),
        ))
    }

    /// Logits and draws of the rows of a finished prefill that ask for
    /// them (the hidden state of every row was kept).
    fn prefill_outputs(
        &mut self,
        request: &PrefillRequest,
        run: &PromptRun,
        counters: &mut PassCounters,
    ) -> Result<Vec<PrefillRowOutput>> {
        if request.outputs.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.model.desc.dim;
        let base = run.base;
        let outputs: &[PrefillOutput] = &request.outputs;
        let last_only = self.opts.prefill.last_only
            && outputs.iter().all(|o| o.row + 1 == request.tokens.len());
        let expected = if last_only {
            d
        } else {
            request.tokens.len() * d
        };
        if run.hidden.len() != expected {
            return Err(Error::Check("prefill: hidden states missing".into()));
        }
        // Rows the device cannot draw for need their logits on the host.
        let host: Vec<bool> = outputs
            .iter()
            .map(|o| o.pick.as_ref().is_some_and(|(p, _)| !device_drawable(p)))
            .collect();
        let requests: Vec<RowRequest> = outputs
            .iter()
            .zip(&host)
            .map(|(o, h)| RowRequest {
                row: Row {
                    conversation: request.conversation,
                    position: base + o.row as u64,
                    parent: None,
                },
                token: request.tokens[o.row],
                logits: o.logits || *h,
            })
            .collect();
        let draws: Vec<Option<SampleSpec>> = outputs
            .iter()
            .zip(&host)
            .map(|(o, h)| match (&o.pick, h) {
                (Some((p, seed)), false) => Some(sample_spec(p, *seed, base + o.row as u64 + 1)),
                _ => None,
            })
            .collect();
        let pending = Pending {
            hidden: outputs
                .iter()
                .map(|o| {
                    let row = if last_only { 0 } else { o.row };
                    run.hidden[row * d..(row + 1) * d].to_vec()
                })
                .collect(),
            ..Pending::default()
        };
        let n = outputs.len();
        let mut logits: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut choices: Vec<Option<HeadChoice>> = vec![None; n];
        let all: Vec<usize> = (0..n).collect();
        for batch in all.chunks(MAX_STAGE as usize) {
            self.head_rows(
                batch,
                &requests,
                &draws,
                &pending,
                &mut logits,
                &mut choices,
                counters,
            )?;
        }
        // Rows the head handed back: their logits, drawn on the host.
        let back: Vec<usize> = (0..n)
            .filter(|i| draws[*i].is_some() && !choices[*i].is_some_and(|c| c.token.is_some()))
            .collect();
        if !back.is_empty() {
            let again: Vec<RowRequest> = requests
                .iter()
                .map(|r| RowRequest { logits: true, ..*r })
                .collect();
            let none: Vec<Option<SampleSpec>> = vec![None; n];
            let mut more: Vec<Option<Vec<f32>>> = vec![None; n];
            let mut unused: Vec<Option<HeadChoice>> = vec![None; n];
            for batch in back.chunks(MAX_STAGE as usize) {
                self.head_rows(
                    batch,
                    &again,
                    &none,
                    &pending,
                    &mut more,
                    &mut unused,
                    counters,
                )?;
            }
            for i in back {
                logits[i] = more[i].take();
            }
        }
        let mut out = Vec::with_capacity(n);
        for (i, o) in outputs.iter().enumerate() {
            let pick = match &o.pick {
                None => None,
                Some((params, seed)) => {
                    let spec = PickSpec {
                        params,
                        seed: *seed,
                        position: base + o.row as u64 + 1,
                    };
                    Some(match (choices[i], &logits[i]) {
                        (
                            Some(HeadChoice {
                                token: Some(token),
                                confidence,
                                method,
                                candidates,
                                ..
                            }),
                            _,
                        ) => Ok(RowPick {
                            token,
                            probability: if params.temperature == 0.0 {
                                1.0
                            } else {
                                confidence
                            },
                            method: match method {
                                crate::head::HeadMethod::Full => HeadMethod::FullLogits,
                                _ => HeadMethod::Candidates {
                                    evaluated: candidates,
                                },
                            },
                        }),
                        (_, Some(l)) => moe_core::pick_from_logits(l, &spec).map(|p| {
                            if host[i] {
                                p
                            } else {
                                RowPick {
                                    method: HeadMethod::Fallback,
                                    ..p
                                }
                            }
                        }),
                        (_, None) => {
                            return Err(Error::Check("prefill: logits missing".into()));
                        }
                    })
                }
            };
            out.push(PrefillRowOutput {
                row: o.row,
                logits: if o.logits { logits[i].clone() } else { None },
                pick,
            });
        }
        Ok(out)
    }

    /// Ends the prefill in progress. With `keep`, the conversation keeps the
    /// state of the last checkpoint the prefill handed out (if any); else it
    /// is left as before the prefill. Returns the committed length.
    pub(super) fn abort_native(&mut self, keep: bool) -> Result<Position> {
        let Some(st) = self.stepping.take() else {
            return Err(Error::Range("no prefill is in progress".into()));
        };
        let Stepping {
            pf,
            mut run,
            mtp,
            mtp_len_before,
            snapshots,
            handed,
            last_point,
            request,
            ..
        } = *st;
        let conversation = request.conversation;
        pf.drop_chunk(&mut self.gpu, &mut run);
        self.prefill = Some(pf);
        self.prefill_busy.clear();
        // Snapshot slots no checkpoint owns yet.
        for (_, slot) in &snapshots[handed..] {
            self.pool.release(*slot);
        }
        let base = run.base;
        let point = if keep { last_point } else { None };
        let (len, mtp_len) = match &point {
            Some(cp) => (cp.len as u64, cp.mtp_len as u64),
            None => (base, mtp_len_before as u64),
        };
        let truncated = (|| -> Result<()> {
            for a in &mut self.attn {
                if a.store.len(conversation).is_some_and(|l| l > len) {
                    a.store.truncate(conversation, len)?;
                }
            }
            if let Some(m) = &mut self.mtp
                && m.store.len(conversation).is_some_and(|l| l > mtp_len)
            {
                m.store.truncate(conversation, mtp_len)?;
            }
            Ok(())
        })();
        let dst = run.dst_slot();
        let Some(cp) = point else {
            self.pool.release(dst);
            truncated?;
            return Ok(base);
        };
        if let Err(e) = truncated.and_then(|()| self.pool.copy(&mut self.gpu, cp.slot.slot, dst)) {
            self.pool.release(dst);
            return Err(e);
        }
        let cv = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        cv.tokens
            .extend_from_slice(&request.tokens[..(len - base) as usize]);
        cv.last_hidden.clone_from(&cp.last_hidden);
        cv.mtp_len = if mtp { cp.mtp_len } else { mtp_len_before };
        let old = std::mem::replace(&mut cv.slot, dst);
        self.pool.release(old);
        Ok(len)
    }

    /// For tests: pages the chunk being read still reads from, but that its conversation does
    /// not own; with the conversations that own them now.
    #[doc(hidden)]
    pub fn prompt_reads_beside_its_own(&self) -> (usize, Vec<ConversationId>) {
        let Some(st) = &self.stepping else {
            return (0, Vec::new());
        };
        let reader = st.request.conversation;
        let mut found = 0;
        let mut owners = std::collections::BTreeSet::new();
        for (a, runs) in self.attn.iter().zip(st.run.reads()) {
            for run in runs {
                let holds = |c: ConversationId| {
                    let len = a.store.len(c).unwrap_or(0);
                    let all = a.store.page_runs(c, 0, len).unwrap_or_default();
                    all.iter().any(|r| r.kv == run.kv)
                };
                if !holds(reader) {
                    found += 1;
                    owners.extend(self.convs.keys().copied().filter(|c| holds(*c)));
                }
            }
        }
        (found, owners.into_iter().collect())
    }

    /// See [`crate::DeviceConfig::final_stretch_us`].
    pub fn set_final_stretch(&mut self, us: u32) {
        self.gpu.set_final_stretch(us);
    }

    /// Changes the threshold of the prefill path (`0`: every pass takes the
    /// write path, as before the prefill path existed).
    pub fn set_prefill_threshold(&mut self, rows: u32) {
        self.opts.prefill_threshold = rows;
    }

    /// The threshold of the prefill path.
    pub fn prefill_threshold(&self) -> u32 {
        self.opts.prefill_threshold
    }

    /// Rows up to which a chunk has expert kernels of its own
    /// ([`crate::prefill::run::PrefillOptions::small_experts_rows`]); 0: every chunk has the same.
    pub fn small_experts_rows(&self) -> u32 {
        self.opts.prefill.small_experts_rows
    }

    /// The largest context of a conversation.
    pub fn max_context(&self) -> u32 {
        self.opts.max_context
    }

    /// The context the warm-up goes to: the first class with growing
    /// memory (longer classes run the same kernels with more groups, cut by
    /// the same planner), else the longest context.
    pub fn warm_context(&self) -> u32 {
        self.opts
            .grow
            .as_ref()
            .and_then(|g| g.classes.first().copied())
            .unwrap_or(self.opts.max_context)
    }

    /// The prefill path's options as the backend uses them (after its
    /// first use: with the rates it calibrated).
    pub fn prefill_options(&self) -> Option<&PrefillOptions> {
        self.prefill.as_ref().map(|p| p.options())
    }
}

/// Device bytes of the prefill path's buffers for these options (`0` when
/// the path is off): work regions for a chunk, the copy of the context, the
/// scores of a query batch, the inner values of the routed experts.
pub(super) fn prefill_bytes(desc: &ModelDesc, opts: &VkOptions) -> u64 {
    if opts.prefill_threshold == 0 {
        return 0;
    }
    let r = u64::from(prefill_rows(opts));
    // With growing memory the buffers start at the first class.
    let context = opts
        .grow
        .as_ref()
        .and_then(|g| g.classes.first().copied())
        .unwrap_or(opts.max_context)
        .max(1);
    let ctx = u64::from(context);
    let d = desc.dim as u64;
    let s = desc.streams as u64;
    let g = &desc.gdp;
    let (heads, kd, vd, j) = (
        g.heads as u64,
        g.key_dim as u64,
        g.value_dim as u64,
        g.householder as u64,
    );
    let channels = heads * kd * (1 + j) + heads * j * vd;
    let proj = channels + heads * vd + heads + heads * j;
    let m = &desc.moe;
    let (experts, latent, hidden, top_k) = (
        m.experts as u64,
        m.latent as u64,
        m.hidden as u64,
        m.top_k as u64,
    );
    let ffn = (desc.dense_hidden as u64).max(m.shared_hidden as u64);
    // Halves take half a word, but decay and beta.
    let proj = if opts.prefill.half_gdp {
        (channels + heads * vd) / 2 + heads + heads * j
    } else {
        proj
    };
    let streams = s * d / if opts.prefill.half_streams { 2 } else { 1 };
    let work = r
        * (streams + 6 * d + proj + heads * vd + ffn + experts + 3 * latent + heads * (j + 1))
        + d;
    let a = &desc.attn;
    let (ah, da, ih, di) = (
        a.heads as u64,
        a.head_dim as u64,
        a.indexer_heads as u64,
        a.indexer_dim as u64,
    );
    let qb = u64::from(opts.prefill.query_batch).min(r);
    let topk = a.topk as u64;
    let attn = r * ((ah + 2) * da + di + ih + d + ih * di + 8 + ah * da)
        + qb * topk
        + qb * (topk / 64) * (ah * da + 2 * ah + 4);
    let mirror = ctx * (di + 2 * da);
    let scores = if opts.prefill.index_coop {
        crate::prefill::index_coop::scores_bytes(qb as u32, context, opts.prefill.index_long_from)
            / 4
    } else {
        qb * ctx
    };
    let experts_buf = opts.prefill.inner_words(r * top_k, hidden) + r * top_k * latent;
    // The rounding class device-f16: the FP16 weight scratch and the copies
    // of the check of its bound.
    let f16 = if opts.prefill.rounding == crate::prefill::f16::PrefillRounding::DeviceF16 {
        let compact = opts.prefill.pdense_x && opts.prefill.pdense_resident;
        let weight = if compact {
            0
        } else {
            crate::prefill::f16::DENSE_SCRATCH_BYTES
        };
        weight
            + r * crate::prefill::f16::activation_bytes(compact)
            + if opts.prefill.pdense_resident {
                crate::prefill::f16::resident::BYTES
            } else {
                0
            }
    } else {
        0
    } + opts.prefill.audit.map_or(0, |a| a.max_bytes.max(4096));
    // The work buffers of the union attention.
    let union = opts.prefill.attn_union.map_or(0, |u| {
        crate::prefill::f16::attn::UnionKey {
            pad: u.products.pad(),
            shape: moe_twin::attn::AttnShape {
                dim: desc.dim as u32,
                heads: a.heads as u32,
                head_dim: a.head_dim as u32,
                idx_heads: a.indexer_heads as u32,
                idx_dim: a.indexer_dim as u32,
                topk: a.topk as u32,
                idx_eps: 0.0,
            },
            tile: u.tile.max(1),
            batch: u.batch.clamp(1, qb as u32),
            context,
        }
        .bytes_for(&u.products)
    });
    // The lists of the non-zero expert columns per route tile.
    let recording_cache = if opts.prefill.reuse_full { 1 << 20 } else { 0 };
    let lists = if opts.prefill.expert_listed
        && opts.prefill.rounding == crate::prefill::f16::PrefillRounding::DeviceF16
    {
        let tn = u64::from(
            crate::prefill::f16::expert_choice(r as u32, true, opts.prefill.expert_tile_rows).tn(),
        );
        ((r * top_k).div_ceil(tn) + experts) * (hidden + 1) * 4
    } else {
        0
    };
    (work + attn + mirror + scores + experts_buf) * 4
        + (8 << 20)
        + f16
        + union
        + if opts.prefill.index_coop {
            let long = if context > opts.prefill.index_long_from {
                let layers = desc.count(moe_core::desc::SublayerKind::Attention) as u32;
                crate::prefill::index_coop::long_bytes(context, layers, a.topk as u32)
                    .iter()
                    .sum()
            } else {
                0
            };
            crate::prefill::index_coop::bytes(context) + long
        } else {
            0
        }
        + lists
        + recording_cache
        + 8 * u64::from(opts.prefill.pair.is_some())
}

impl VkBackend {
    /// Forgets what the prefill planner learned so far (rates and the
    /// slowest measured ratios). For after the first use of the kernels:
    /// their times then (translation, fresh pages) say nothing about later
    /// runs and would make every later chunk needlessly fine.
    pub fn reset_prefill_learning(&mut self) {
        if let Some(pf) = self.prefill.as_mut() {
            pf.reset_learning();
        }
    }

    /// What the prefill planner measured so far ([`crate::prefill::run::adapt::History`]),
    /// if the path exists.
    pub fn prefill_history(&self) -> Option<crate::prefill::run::adapt::History> {
        self.prefill.as_ref().map(Prefill::history)
    }

    /// The check of the rounding class `DeviceF16` over the copied products
    /// of the prefill path ([`crate::prefill::f16::check`]), if any.
    pub fn prefill_f16_check(&self) -> Result<Option<serde_json::Value>> {
        match self.prefill.as_ref() {
            Some(p) => p.audit_report(&self.gpu),
            None => Ok(None),
        }
    }
}

/// Appends one JSON line for a finished chunk to the trace file, if there is one: rows, base,
/// the estimated and measured seconds of every submission, the calibration factor and the
/// rates before and after. A failing write turns the trace off (it never stops a prefill).
pub(super) fn trace_chunk(
    trace: &mut Option<std::fs::File>,
    report: &ChunkReport,
    before: crate::prefill::ops::PfCost,
    factor: f64,
    after: crate::prefill::ops::PfCost,
) {
    use std::io::Write as _;
    let Some(file) = trace.as_mut() else { return };
    let rates = |c: crate::prefill::ops::PfCost| {
        serde_json::json!({
            "tflops": c.flops_per_s / 1e12,
            "gb_per_s": c.bytes_per_s / 1e9,
            "gdp_row_us": c.gdp_row_s * 1e6,
        })
    };
    let micros = |v: &[f64]| -> Vec<u64> { v.iter().map(|s| (s * 1e6).round() as u64).collect() };
    // The five longest submissions with their labels.
    let mut order: Vec<usize> = (0..report.run.seconds.len()).collect();
    order.sort_by(|&a, &b| report.run.seconds[b].total_cmp(&report.run.seconds[a]));
    let longest: Vec<serde_json::Value> = order
        .iter()
        .take(5)
        .map(|&i| {
            serde_json::json!({
                "index": i,
                "seconds": report.run.seconds[i],
                "estimate": report.estimates.get(i),
                "label": report.labels.get(i).map(|(l, _)| l.as_str()),
            })
        })
        .collect();
    let mut line = serde_json::json!({
        "unix_s": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64()),
        "rows": report.rows,
        "base": report.base,
        "submissions": report.run.submissions,
        "longest_s": report.run.longest_s,
        "longest_estimate_s": report.longest_estimate_s,
        "estimates_us": micros(&report.estimates),
        "seconds_us": micros(&report.run.seconds),
        "longest": longest,
        "record_s": report.run.record_s,
        "prepare_s": report.prepare_s,
        "factor": factor,
        "rates_before": rates(before),
        "rates_after": rates(after),
    });
    if let Some(done) = &report.direct_kv {
        line["direct_kv"] = done.to_json();
    }
    if writeln!(file, "{line}").is_err() {
        *trace = None;
    }
}
// The workspace covers the larger case; only the active range changes.
fn prompt_chunk(opts: &VkOptions, requested: u32, rows: usize) -> u32 {
    if opts.prefill.pair.is_some() && requested >= 8192 && rows < 4096 {
        4096
    } else {
        requested
    }
}
#[cfg(test)]
mod adaptive_tests {
    use super::*;
    #[test]
    fn prompt_size_switch() {
        let mut opts = VkOptions::default();
        assert_eq!(prompt_chunk(&opts, 8192, 516), 8192);
        opts.prefill.pair = Some(crate::prefill::f16::pair::Choice::H128x);
        for requested in [8192, 10240, 12288] {
            assert_eq!(prompt_chunk(&opts, requested, 4095), 4096);
            assert_eq!(prompt_chunk(&opts, requested, 4096), requested);
            assert_eq!(prompt_chunk(&opts, requested, 8400), requested);
        }
        for rows in [4095, 4096, 8192] {
            assert_eq!(prompt_chunk(&opts, 4096, rows), 4096);
        }
    }
}
