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
use crate::prefill::run::{ChunkReport, Prefill, PrefillOptions, PromptRun};

/// What runs between two submissions of a stepwise prefill.
pub type BackendHook<'a> = &'a mut dyn FnMut(&mut VkBackend, &Interruption) -> Result<()>;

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
    /// Refuses operations on a conversation a stepwise prefill is reading.
    pub(super) fn check_idle(&self, c: ConversationId) -> Result<()> {
        if self.prefill_busy == Some(c) {
            Err(Error::Range(format!(
                "conversation {c} is being read by the prefill path"
            )))
        } else {
            Ok(())
        }
    }

    /// Whether the prefill path can serve a pass with these options.
    fn prefill_usable(&self, options: &PassOptions) -> bool {
        self.opts.prefill_threshold > 0
            && self.prefill_busy.is_none()
            && self.trace.is_none()
            && self.opts.store_precision == StorePrecision::F32
            && (!options.mtp_context || self.mtp_fillable())
    }

    /// Whether the prefill path can fill the MTP block's rows (its
    /// attention has the trunk's shape).
    fn mtp_fillable(&self) -> bool {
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

    fn ensure_prefill(&mut self) -> Result<()> {
        if self.prefill.is_none() {
            let rows = self
                .opts
                .prefill_chunk
                .clamp(1, self.opts.max_context.max(1));
            let po = PrefillOptions {
                max_rows: rows,
                max_context: self.opts.max_context.max(rows),
                strict: self.opts.strict,
                ..self.opts.prefill.clone()
            };
            self.prefill = Some(Prefill::new(&mut self.gpu, &self.model, po)?);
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
        let mut pf = self
            .prefill
            .take()
            .ok_or_else(|| Error::Plan("prefill path".into()))?;
        let chunk = self.opts.prefill_chunk;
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
                        pf.calibrate(r);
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
        counters.prefill_rows += run.len() as u32;
        for r in &run.reports {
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
            &[],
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
        for batch in need.chunks(MAX_STAGE as usize) {
            self.head_rows(
                batch, requests, draws, pending, logits_out, choices, counters,
            )?;
        }
        Ok(())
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
        let dst = self.pool.alloc()?;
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
    /// Needs F32 stores. With `mtp` the rows of the MTP block are filled
    /// too, so that drafting can begin right after (the conversation must
    /// have them from its start, as passes with MTP context leave them).
    pub fn prefill_conversation(
        &mut self,
        conversation: ConversationId,
        tokens: &[TokenId],
        checkpoints_at: &[Position],
        mtp: bool,
        hook: &mut dyn FnMut(&mut VkBackend, &Interruption) -> Result<()>,
    ) -> Result<PrefillDone> {
        let started = Instant::now();
        self.discard()?;
        self.flush_commits()?;
        self.reclaim();
        self.check_idle(conversation)?;
        let c = self.conv(conversation)?.clone();
        if self.opts.store_precision != StorePrecision::F32 {
            return Err(Error::Range(
                "the prefill path reads and writes F32 stores only".into(),
            ));
        }
        let vocab = self.model.desc.vocab;
        if tokens.is_empty() || tokens.iter().any(|t| *t as usize >= vocab) {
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
        if checkpoints_at.iter().any(|p| *p <= base || *p > end) {
            return Err(Error::Range(
                "prefill: a checkpoint lies outside the prompt".into(),
            ));
        }
        let mut slots = Vec::new();
        let release = |b: &mut VkBackend, slots: &[u32]| {
            for s in slots {
                b.pool.release(*s);
            }
        };
        for _ in 0..=checkpoints_at.len() {
            match self.pool.alloc() {
                Ok(s) => slots.push(s),
                Err(e) => {
                    release(self, &slots);
                    return Err(e);
                }
            }
        }
        let dst = slots[0];
        let snapshots: Vec<(u64, u32)> = checkpoints_at
            .iter()
            .zip(&slots[1..])
            .map(|(p, s)| (*p - 1, *s))
            .collect();
        if mtp && (!self.mtp_fillable() || (base > 0 && c.mtp_len + 1 != c.tokens.len())) {
            release(self, &slots);
            return Err(Error::Range(
                "prefill: MTP rows wanted, but the conversation lacks them or the path cannot fill them"
                    .into(),
            ));
        }
        let mtp_before = mtp.then_some(c.last_hidden.as_slice());
        self.prefill_busy = Some(conversation);
        let result = self.prefill_run(
            conversation,
            base,
            tokens,
            c.slot,
            dst,
            &snapshots,
            false,
            mtp_before,
            Some(hook),
        );
        self.prefill_busy = None;
        let (run, interruptions, hook_s) = match result {
            Ok(r) => r,
            Err(e) => {
                release(self, &slots);
                return Err(e);
            }
        };
        // Commit: tokens, slot, last hidden state.
        let cv = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        cv.tokens.extend_from_slice(tokens);
        cv.last_hidden = run.hidden.clone();
        if mtp {
            cv.mtp_len = cv.tokens.len() - 1;
        }
        let old = std::mem::replace(&mut cv.slot, dst);
        let mtp_len = cv.mtp_len;
        self.pool.release(old);
        let mut checkpoints = Vec::new();
        for ((pos, slot), at) in snapshots.iter().zip(checkpoints_at) {
            let hidden = run
                .snapshot_hidden
                .iter()
                .find(|(p, _)| p == pos)
                .map(|(_, h)| h.clone())
                .unwrap_or_default();
            checkpoints.push((
                *at,
                VkCheckpoint {
                    len: *at as usize,
                    mtp_len: if mtp {
                        (*at as usize) - 1
                    } else {
                        mtp_len.min(*at as usize)
                    },
                    last_hidden: hidden,
                    slot: Arc::new(SlotGuard {
                        slot: *slot,
                        released: self.released.clone(),
                    }),
                },
            ));
        }
        let mut counters = PassCounters::default();
        Self::count_prefill(&mut counters, &run);
        counters.rows = tokens.len() as u32;
        counters.total_s = started.elapsed().as_secs_f64() - hook_s;
        self.last = counters;
        Ok(PrefillDone {
            reports: run.reports,
            checkpoints,
            interruptions,
            hook_s,
            total_s: started.elapsed().as_secs_f64() - hook_s,
        })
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

    /// The largest context of a conversation.
    pub fn max_context(&self) -> u32 {
        self.opts.max_context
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
    let r = u64::from(opts.prefill_chunk.clamp(1, opts.max_context.max(1)));
    let ctx = u64::from(opts.max_context.max(1));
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
    let work =
        r * (s * d + 5 * d + proj + heads * vd + ffn + experts + 3 * latent + heads * (j + 1)) + d;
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
    let scores = qb * ctx;
    let experts_buf = r * top_k * (hidden + latent);
    (work + attn + mirror + scores + experts_buf) * 4 + (8 << 20)
}
