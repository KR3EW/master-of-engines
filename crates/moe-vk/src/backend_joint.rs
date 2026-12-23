//! Several prompts in one chunk of the prefill path ([`moe_core::Backend::prefill_begin_joint`]).
//!
//! A chunk reads nearly all experts once, however few rows it has, so eight short prompts one
//! after the other read them eight times. Here their rows share one chunk
//! ([`crate::prefill::run::Prefill::begin_parts`]); every conversation gets the bits of a chunk
//! of its own. All of them end together, and all of them are committed or none is.

use super::*;
use crate::prefill::run::{ChunkPart, ChunkRun, Prefill};

/// Rows one prompt may add to a shared chunk, and rows of such a chunk. Longer ones gain
/// little: their own rows cost more than the experts they would share.
const PROMPT_ROWS: usize = 1024;
const CHUNK_ROWS: usize = 4096;
/// Positions that must be free behind every prompt (kernels over a tile of rows).
const FREE_BEHIND: u64 = 32;
/// Words for the snapshot tables, one for each prompt and two for each snapshot.
const TABLE_WORDS: usize = 128;

/// The prompts being read together.
#[derive(Debug)]
pub(super) struct Joint {
    pf: Prefill,
    /// The chunk, once it is recorded.
    chunk: Option<ChunkRun>,
    members: Vec<Member>,
    mtp: bool,
    step_s: f64,
}

#[derive(Debug)]
struct Member {
    request: PrefillRequest,
    base: u64,
    src: u32,
    dst: u32,
    mtp_len_before: usize,
    hidden_before: Vec<f32>,
    /// Checkpoints that got a slot: (committed length, slot).
    snapshots: Vec<(u64, u32)>,
}

impl Joint {
    pub(super) fn reads(&self, c: ConversationId) -> bool {
        self.members.iter().any(|m| m.request.conversation == c)
    }
}

impl VkBackend {
    /// Whether these prompts can share a chunk: the path takes several, every one of them would
    /// be read by it alone in a single chunk, and all of them fit one.
    fn can_share_chunk(&self, requests: &[PrefillRequest]) -> Result<bool> {
        let rows: usize = requests.iter().map(|r| r.tokens.len()).sum();
        let options = &requests[0].options;
        if requests.len() < 2
            || requests.len() > MAX_STAGE as usize
            || rows > CHUNK_ROWS.min(self.opts.prefill_chunk as usize)
            || self.reads_prompt()
            || self.prefill_blocked.is_some()
            // Growing memory moves the buffers of the path with the longest prompt.
            || self.memory.is_some()
            // Until longer conversations are proven, prompts are read as the proof read them.
            || self.later.is_some()
            || !self.prefill_usable(options)
        {
            return Ok(false);
        }
        for (i, r) in requests.iter().enumerate() {
            let c = self.conv(r.conversation)?;
            let n = r.tokens.len();
            let base = c.tokens.len();
            let before = if self.opts.reuse { base } else { 0 };
            let fits = (base + n) as u64 + FREE_BEHIND <= u64::from(self.opts.max_context);
            let alone = requests[..i]
                .iter()
                .all(|o| o.conversation != r.conversation);
            let mtp = !options.mtp_context || base == 0 || c.mtp_len + 1 == base;
            if n > PROMPT_ROWS
                || before + n < self.opts.prefill_threshold as usize
                || (r.chunk > 0 && n > r.chunk)
                || r.options != *options
                || !r.outputs.is_empty()
                // Empty, outside the vocabulary, or places of a picture.
                || n == 0
                || r.tokens.iter().any(|t| *t as usize >= self.model.desc.vocab)
                || !(fits && alone && mtp)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// See [`moe_core::Backend::prefill_begin_joint`].
    pub(super) fn begin_joint(
        &mut self,
        requests: &[PrefillRequest],
    ) -> Result<Option<Vec<PrefillTask>>> {
        if requests.is_empty() || !self.can_share_chunk(requests)? {
            return Ok(None);
        }
        let mut end = 0;
        for r in requests {
            let base = self.conv(r.conversation)?.tokens.len() as u64;
            r.check(base).map_err(Error::Range)?;
            end = end.max(base + r.tokens.len() as u64);
        }
        self.discard()?;
        self.flush_commits()?;
        self.reclaim();
        self.ensure_prefill()?;
        if !self.prefill.as_ref().is_some_and(|p| p.takes_parts(end)) {
            return Ok(None);
        }
        let mut members: Vec<Member> = Vec::with_capacity(requests.len());
        for r in requests {
            let Ok(dst) = self.take_state() else {
                for m in &members {
                    self.pool.release(m.dst);
                }
                return Ok(None);
            };
            let c = self.conv(r.conversation)?;
            members.push(Member {
                base: c.tokens.len() as u64,
                src: c.slot,
                dst,
                mtp_len_before: c.mtp_len,
                hidden_before: c.last_hidden.clone(),
                snapshots: Vec::new(),
                request: r.clone(),
            });
        }
        // Checkpoints while the pool keeps room for a write pass, the first of every prompt
        // before the second of any.
        let most = requests.iter().map(|r| r.checkpoints_at.len()).max();
        let mut words = members.len();
        for i in 0..most.unwrap_or(0) {
            for m in &mut members {
                let Some(&at) = m.request.checkpoints_at.iter().rev().nth(i) else {
                    continue;
                };
                if words + 2 > TABLE_WORDS
                    || self.states_left() <= self.opts.max_pass_rows.max(MAX_STAGE)
                {
                    continue;
                }
                if let Ok(slot) = self.take_state() {
                    m.snapshots.push((at, slot));
                    words += 2;
                }
            }
        }
        for m in &mut members {
            m.snapshots.sort_unstable();
        }
        let Some(pf) = self.prefill.take() else {
            return Err(Error::Plan("prefill path".into()));
        };
        self.prefill_busy = requests.iter().map(|r| r.conversation).collect();
        let tasks = members
            .iter()
            .map(|m| PrefillTask::native(m.request.clone(), m.base, PROMPT_ROWS))
            .collect();
        self.shared_chunk = Some(Box::new(Joint {
            pf,
            chunk: None,
            mtp: requests[0].options.mtp_context,
            members,
            step_s: 0.0,
        }));
        Ok(Some(tasks))
    }

    /// One step of the shared chunk: recording it, or one submission. On an error all
    /// conversations are as before.
    pub(super) fn step_joint(
        &mut self,
        tasks: &mut [PrefillTask],
    ) -> Result<Vec<PrefillStep<VkCheckpoint>>> {
        let started = Instant::now();
        let Some(mut joint) = self.shared_chunk.take() else {
            return Err(Error::Range("no prompts are being read together".into()));
        };
        let same = tasks.len() == joint.members.len()
            && tasks
                .iter()
                .zip(&joint.members)
                .all(|(t, m)| t.conversation() == m.request.conversation);
        if !same {
            self.shared_chunk = Some(joint);
            return Err(Error::Range(
                "these are not the prompts being read together".into(),
            ));
        }
        let recording = joint.chunk.is_none();
        let step = if recording {
            self.record_joint(&mut joint).map(|()| false)
        } else {
            let chunk = joint.chunk.as_mut().expect("recorded");
            joint.pf.step_chunk(&mut self.gpu, chunk)
        };
        joint.step_s += started.elapsed().as_secs_f64();
        let submissions = u32::from(!recording);
        match step {
            Err(e) => {
                self.shared_chunk = Some(joint);
                let _ = self.abort_joint();
                Err(e)
            }
            Ok(false) => {
                let steps = joint
                    .members
                    .iter()
                    .enumerate()
                    .map(|(i, m)| PrefillStep {
                        submissions: if i == 0 { submissions } else { 0 },
                        ..PrefillStep::empty(m.base, m.base, false)
                    })
                    .collect();
                self.shared_chunk = Some(joint);
                Ok(steps)
            }
            Ok(true) => {
                let steps = self.finish_joint(joint, submissions)?;
                tasks.iter_mut().for_each(PrefillTask::set_finished);
                Ok(steps)
            }
        }
    }

    fn record_joint(&mut self, joint: &mut Joint) -> Result<()> {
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
        let mtp_store = mtp.as_mut().filter(|_| joint.mtp).map(|m| &mut m.store);
        let snapshots: Vec<Vec<(u32, u32)>> = joint
            .members
            .iter()
            .map(|m| {
                let row = |at: u64| (at - 1 - m.base) as u32;
                m.snapshots.iter().map(|&(at, s)| (row(at), s)).collect()
            })
            .collect();
        let parts: Vec<ChunkPart<'_>> = joint
            .members
            .iter()
            .zip(&snapshots)
            .map(|(m, snapshots)| ChunkPart {
                conversation: m.request.conversation,
                base: m.base,
                tokens: &m.request.tokens,
                src_slot: m.src,
                dst_slot: m.dst,
                snapshots,
                hidden_before: &m.hidden_before,
            })
            .collect();
        let chunk =
            joint
                .pf
                .begin_parts(gpu, kernels, model, pool, &mut stores, mtp_store, &parts)?;
        joint.chunk = Some(chunk);
        Ok(())
    }

    /// All submissions have run: commits every prompt.
    fn finish_joint(
        &mut self,
        mut joint: Box<Joint>,
        submissions: u32,
    ) -> Result<Vec<PrefillStep<VkCheckpoint>>> {
        let started = Instant::now();
        let d = self.model.desc.dim;
        let read = (|| -> Result<_> {
            let chunk = joint
                .chunk
                .take()
                .ok_or_else(|| Error::Check("prefill: no chunk".into()))?;
            let report = joint.pf.finish_chunk(&mut self.gpu, &self.model, chunk)?;
            let (work, out) = (joint.pf.work(), joint.pf.regions().hidden_out);
            let mut first = 0usize;
            let mut hidden = Vec::new();
            for m in &joint.members {
                let row = |n: usize| {
                    let at = u64::from(out) + ((first + n) * d) as u64;
                    self.gpu.read_f32(work, at, d)
                };
                let last = row(m.request.tokens.len() - 1)?;
                let points: Result<Vec<Vec<f32>>> = m
                    .snapshots
                    .iter()
                    .map(|(at, _)| row((at - 1 - m.base) as usize))
                    .collect();
                hidden.push((last, points?));
                first += m.request.tokens.len();
            }
            Ok((report, hidden))
        })();
        let (report, hidden) = match read {
            Ok(r) => r,
            Err(e) => {
                self.shared_chunk = Some(joint);
                let _ = self.abort_joint();
                return Err(e);
            }
        };
        let Joint {
            mut pf,
            members,
            mtp,
            step_s,
            ..
        } = *joint;
        let before = pf.options().cost;
        let factor = pf.calibrate(&report);
        prefill_glue::trace_chunk(
            &mut self.prefill_trace,
            &report,
            before,
            factor,
            pf.options().cost,
        );
        self.prefill = Some(pf);
        self.prefill_busy.clear();
        let mut steps = Vec::with_capacity(members.len());
        for (i, (m, (last, points))) in members.into_iter().zip(hidden).enumerate() {
            let c = m.request.conversation;
            let checkpoints = m
                .snapshots
                .iter()
                .zip(points)
                .map(|(&(at, slot), last_hidden)| {
                    let len = at as usize;
                    let cp = VkCheckpoint {
                        len,
                        mtp_len: if mtp {
                            len - 1
                        } else {
                            m.mtp_len_before.min(len)
                        },
                        last_hidden,
                        slot: Arc::new(SlotGuard {
                            slot,
                            released: self.released.clone(),
                        }),
                    };
                    (at, cp)
                })
                .collect();
            let cv = self
                .convs
                .get_mut(&c)
                .ok_or_else(|| Error::Range(format!("no conversation {c}")))?;
            cv.tokens.extend_from_slice(&m.request.tokens);
            cv.last_hidden = last;
            if mtp {
                cv.mtp_len = cv.tokens.len() - 1;
            }
            let committed = cv.tokens.len() as u64;
            let old = std::mem::replace(&mut cv.slot, m.dst);
            self.pool.release(old);
            steps.push(PrefillStep {
                checkpoints,
                submissions: if i == 0 { submissions } else { 0 },
                ..PrefillStep::empty(committed, committed, true)
            });
        }
        let mut counters = PassCounters::default();
        Self::count_chunks(&mut counters, report.rows, std::slice::from_ref(&report));
        counters.rows = report.rows;
        counters.total_s = step_s + started.elapsed().as_secs_f64();
        self.last = counters;
        Ok(steps)
    }

    /// Ends the shared chunk; every conversation is as before it began.
    pub(super) fn abort_joint(&mut self) -> Result<()> {
        let Some(joint) = self.shared_chunk.take() else {
            return Ok(());
        };
        let Joint {
            pf, chunk, members, ..
        } = *joint;
        if let Some(chunk) = chunk {
            pf.abort_chunk(&mut self.gpu, chunk);
        }
        self.prefill = Some(pf);
        self.prefill_busy.clear();
        let mut result = Ok(());
        for m in members {
            self.pool.release(m.dst);
            for (_, slot) in m.snapshots {
                self.pool.release(slot);
            }
            let c = m.request.conversation;
            let attn = self.attn.iter_mut().map(|a| (&mut a.store, m.base));
            let mtp = self
                .mtp
                .iter_mut()
                .map(|b| (&mut b.store, m.mtp_len_before as u64));
            for (store, len) in attn.chain(mtp) {
                if store.len(c).is_some_and(|l| l > len) {
                    result = result.and(store.truncate(c, len).map(|_| ()));
                }
            }
        }
        result
    }
}
