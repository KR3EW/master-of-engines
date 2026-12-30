//! A pass and the draft behind it in one submission (`write.fast.ahead` = `draft`).
//!
//! The draft begins at the last row of the pass that is accepted, and which one that is depends
//! on what the pass draws. The rule is simple enough for a kernel: a row counts as long as every
//! row before it drew the token of the next one. The host writes everything the draft reads for
//! the case that only the first row counts, and beside it, for every other case, a list of the
//! words that differ. Between the two programs `draft-accept` counts the rows and writes the
//! words of that case, and `draft-accept-state` hands over the token that was drawn there and the
//! hidden state of its row.
//!
//! The rows of the draft block that the pass left in their slots go to their page first, all of
//! them: what is beyond the accepted ones is behind the end of the conversation, where the next
//! step writes. The host then leaves out the copies of those that count ([`Placed`]).
//!
//! The caller asks for the draft as ever. It gets this one only if it is the draft it would have
//! got: the same conversation, state, token, draws and no more steps. A draft for nothing costs
//! its time and nothing else.

use super::draft_chain::{PARAM, fits_chain};
use super::*;
use crate::attn::early::Next;
use crate::device::{Cmd, GridSrc, Recorded};

/// Rows of a pass with a draft behind it.
const ROWS: usize = 4;
/// Steps of such a draft.
const STEPS: usize = 3;
/// Buffers whose words depend on the accepted rows, at most: counts, draws, the row count of the
/// block, a table for each step and one for the commit in front of each but the first.
const TARGETS: usize = 3 + STEPS + (STEPS - 1);
/// Words of the lists: the live rows, then the tokens of the rows, then for each target and each
/// number of accepted rows the first word and the length of a list of (word, value).
const TOKENS: usize = 4;
const INDEX: usize = 16;
const LISTS: usize = INDEX + TARGETS * ROWS * 2;
/// Passes without a draft behind them after one that was not asked for.
const REST: u32 = 8;
/// The first words of the result of a draw that found too many candidates.
const HANDED_BACK: [u32; 2] = [crate::head::NO_TOKEN, 1];
/// After so many together, one of each runs by itself, to know their times.
const TOGETHER_IN_ROW: u32 = 64;

const TOOK: &str = "
layout(std430, set = 0, binding = 1) readonly buffer Drawn { uint w[]; } DR;
layout(std430, set = 0, binding = 2) readonly buffer Lists { uint w[]; } LI;
// Rows that count: the first, and each next one whose token the row before it drew.
uint took() {
    uint live = min(LI.w[0], ROWS);
    uint n = 1u;
    while (n < live && DR.w[pc.p[1] + (n - 1u) * 8u] == LI.w[TOKENS + n]) n++;
    return n;
}
";

const WORDS: &str = "
layout(std430, set = 0, binding = 3) writeonly buffer Target { uint w[]; } T;
void main() {
    uint at = INDEX + (pc.p[2] * ROWS + took() - 1u) * 2u;
    uint first = LI.w[at];
    uint count = LI.w[at + 1u];
    for (uint i = gl_LocalInvocationID.x; i < count; i += LS)
        T.w[LI.w[first + 2u * i]] = LI.w[first + 2u * i + 1u];
}
";

const STATE: &str = "
layout(std430, set = 0, binding = 3) readonly buffer Hidden { uint w[]; } H;
layout(std430, set = 0, binding = 4) writeonly buffer Input { uint w[]; } IN;
layout(std430, set = 0, binding = 5) writeonly buffer Tokens { uint w[]; } TO;
void main() {
    uint row = took() - 1u;
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.p[4]) IN.w[pc.p[3] + i] = H.w[pc.p[2] + row * pc.p[4] + i];
    // A draw that failed left no token; it must not address the embedding table.
    if (i == 0u) TO.w[0] = min(DR.w[pc.p[1] + row * 8u], pc.p[5]);
}
";

/// Names and sources of the two kernels.
pub fn sources(strict: bool) -> [(String, String); 2] {
    [("draft-accept", WORDS), ("draft-accept-state", STATE)].map(|(name, body)| {
        let id = format!("{name}/{ROWS}");
        let mut src = crate::kernelgen::header(64, strict, &id);
        src.push_str(&format!(
            "#define ROWS {ROWS}u\n#define TOKENS {TOKENS}u\n#define INDEX {INDEX}u\n"
        ));
        src.push_str(TOOK);
        src.push_str(body);
        (id, src)
    })
}

/// The commands between a pass of a row stage and a chain of some steps.
#[derive(Debug)]
pub(super) struct Link {
    lists: BufferId,
    words: usize,
    targets: Vec<BufferId>,
    drawn: BufferId,
    /// The row that is handed back in front of the kernels, in tests.
    hand_back: Option<usize>,
    rec: Recorded,
}

/// A draft computed behind its pass, until it is asked for.
#[derive(Debug)]
struct Kept {
    conversation: u64,
    len: usize,
    first: u32,
    specs: Vec<SampleSpec>,
    hidden: Vec<f32>,
    draft: PickedDraft,
    counters: PassCounters,
}

/// The copies of the draft block's rows that a submission has made already.
pub(super) type Placed = Vec<CommitCopy>;

#[derive(Debug, Default)]
pub(super) struct Behind {
    links: HashMap<(u32, usize), Link>,
    kept: Option<Kept>,
    pub(super) placed: Option<Placed>,
    /// Times of the last pass with so many rows, and of the last chain of so many steps, by
    /// themselves.
    pass_s: [Option<f64>; ROWS + 1],
    chain_s: [Option<f64>; STEPS + 1],
    rest: u32,
    in_row: u32,
    /// Seconds of the last pass or draft that belong to the draft behind the pass.
    pub(super) seconds: f64,
    used: u64,
    missed: u64,
    untimed: bool,
    /// For tests ([`VkBackend::hand_back_draw`]): the next pass hands this row back, and whether
    /// the full head draws it.
    hand_back: Option<(usize, bool)>,
    /// The full head draws what the pass that just ran handed back, as behind a screened one.
    pub(super) full_again: bool,
    /// Passes that handed a row back: alone, with a draft behind them, behind their draft.
    handed_back: [u64; 3],
}

/// What [`VkBackend::prepare_behind`] made ready.
#[derive(Debug)]
pub(super) struct Ready {
    pub(super) depth: usize,
    key: (u32, usize),
    counts: Vec<u32>,
    placed: Placed,
    len: usize,
    specs: Vec<SampleSpec>,
}

impl Ready {
    pub(super) fn counts(&self) -> &[u32] {
        &self.counts
    }
}

impl Behind {
    pub(super) fn recorded(&self, ready: &Ready) -> &Recorded {
        &self.links[&ready.key].rec
    }

    pub(super) fn drop_links(&mut self, gpu: &mut Gpu) {
        for (_, l) in self.links.drain() {
            gpu.free_recorded(l.rec);
            gpu.destroy_buffer(l.lists);
        }
    }

    pub(super) fn clear(&mut self, gpu: &mut Gpu) {
        self.drop_links(gpu);
        *self = Behind {
            used: self.used,
            missed: self.missed,
            untimed: self.untimed,
            ..Behind::default()
        };
    }

    /// Nobody asked for the draft that is there.
    fn forget(&mut self) {
        if self.kept.take().is_some() {
            self.missed += 1;
            self.rest = REST;
        }
    }
}

type Words = Vec<(usize, u64, Vec<u32>)>;

/// The words of `other` that `base` does not say, target by target, as (word, value). Each word
/// once: the lanes of a kernel write them in any order.
fn difference(base: &Words, other: &Words) -> Vec<Vec<(u32, u32)>> {
    let all = |words: &Words| {
        let mut all = vec![std::collections::BTreeMap::new(); TARGETS];
        for (target, at, words) in words {
            all[*target].extend((*at as u32..).zip(words.iter().copied()));
        }
        all
    };
    let mut out = all(other);
    for (list, known) in out.iter_mut().zip(all(base)) {
        list.retain(|at, w| known.get(at) != Some(w));
    }
    out.into_iter().map(|l| l.into_iter().collect()).collect()
}

/// The rows of a pass that count, as the kernel finds them.
fn took(drawn: &[u32], tokens: &[u32]) -> usize {
    let mut n = 1;
    while n < tokens.len() && drawn[n - 1] == tokens[n] {
        n += 1;
    }
    n
}

fn behind_specs(specs: Option<&[SampleSpec]>, live: usize) -> bool {
    // The draft uses the first row's parameters. A greedy target may now draw on device
    // even when draft_drawable will keep the caller from taking the prepared draft.
    specs.is_some_and(|s| s.len() == live && s.first().is_some_and(|d| d.top_p >= 1.0))
}

impl VkBackend {
    /// Whether a draft behind the pass of these rows is worth preparing, and of how many steps.
    fn behind_depth(&self, rows: &[SubRow], specs: Option<&[SampleSpec]>) -> Option<usize> {
        let b = &self.behind;
        let (id, live) = early::one_chain(rows)?;
        let (live, depth) = (live as usize, self.outlook.depth);
        let m = self.mtp.as_ref()?;
        let one = |p: &Program| p.plan.submissions.len() == 1;
        let stage = stage_for(live as u32).ok()?;
        let page = u64::from(m.store.shape().page_tokens);
        let used = m.store.rows(id)? % page;
        let private = m
            .store
            .pages(id)?
            .last()
            .is_some_and(|&p| m.store.page_refs(p) == 1);
        let timed = b.pass_s[live].zip(b.chain_s.get(depth).copied().flatten());
        let ok = self.kernels.fast.draft_ahead
            && self.joint.is_none()
            // The last call drafted, as deep as the one before it: only then the next one mostly
            // does the same, and a draft for nothing costs more than several good ones save.
            && self.outlook.drafted
            && self.outlook.steady
            && b.rest == 0
            && b.in_row < TOGETHER_IN_ROW
            && (1..=STEPS).contains(&depth)
            && m.chain_enabled
            && self.opts.draft_shortlist_in_step
            && self.draft_lists.contains_key(&id)
            && behind_specs(specs, live)
            && self.trace.is_none()
            && !self.opts.gpu_timestamps
            && !m.store.has_coarse()
            && (!crate::audit::active() || crate::audit::phase() >= 4)
            && fits_chain(page, used, live + depth, private)
            && self.programs.get(&(stage, false)).is_some_and(|p| one(&p.program))
            // Both have run by themselves, and twice their sum stays below the limit.
            && timed.is_some_and(|(p, c)| b.untimed || !decode_one::retires(p + c));
        ok.then_some(depth)
    }

    /// Writes everything a draft behind the pass of `rows` reads. `None`: the pass goes alone.
    pub(super) fn prepare_behind(
        &mut self,
        rows: &[SubRow],
        specs: Option<&[SampleSpec]>,
    ) -> Result<Option<Ready>> {
        self.behind.rest = self.behind.rest.saturating_sub(1);
        let Some(depth) = self.behind_depth(rows, specs) else {
            return Ok(None);
        };
        let (Some(specs), Some(first)) = (specs, rows.first()) else {
            return Ok(None);
        };
        let (id, live) = (first.conversation, rows.len());
        let len = self.conv(id)?.tokens.len();
        let end = (len + live + depth) as u64;
        if self.within_proof(end).is_err() || !self.chain_fits(id, depth)? {
            return Ok(None);
        }
        let now = self.stores_buffers();
        let ready = (self.mtp.as_ref())
            .and_then(|m| m.chains.get(&depth))
            .is_some_and(|c| c.buffers() == now && c.program().plan.submissions.len() == 1);
        if !ready {
            return Ok(None);
        }
        let key = (stage_for(live as u32)?, depth);
        if !self.link_behind(key)? {
            return Ok(None);
        }
        let Self {
            gpu,
            mtp,
            draft_lists,
            behind,
            mtp_params,
            ..
        } = self;
        let m = (mtp.as_mut()).ok_or_else(|| Error::Plan("missing draft".into()))?;
        let chain = &m.chains[&depth];
        let head = (m.head.as_mut()).ok_or_else(|| Error::Plan("missing list head".into()))?;
        let list = &draft_lists[&id];
        let held = m.store.rows(id).unwrap_or(0);
        let mut placed = Placed::new();
        for slot in 0..live as u32 {
            match m.store.copy_to(id, held + u64::from(slot), slot) {
                Some(copy) => placed.push(copy),
                None => return Ok(None),
            }
        }
        let limit = head.dlist_refresh(gpu, list)?;
        let mut cases: Vec<Words> = Vec::with_capacity(live);
        let mut first_counts = Vec::new();
        for accepted in 1..=live {
            let mut words: Words = vec![(2, u64::from(mtp_params.1), vec![1])];
            let mut counts = chain.counts(1);
            let mut draws = Vec::with_capacity(depth * PARAM as usize);
            for (k, step) in chain.steps().iter().enumerate() {
                let position = (len + accepted + 1 + k) as u64;
                let spec = SampleSpec {
                    position,
                    ..specs[0]
                };
                draws.extend(head.chain_params(&spec, limit)?);
                // In front of the first step the rows of the pass, else that of the step before.
                let copies = if k == 0 {
                    placed.clone()
                } else {
                    match m.store.copy_to(id, held + (accepted + k - 1) as u64, 0) {
                        Some(copy) => vec![copy],
                        None => return Ok(None),
                    }
                };
                let (base, tab) = step.commit;
                let table = commit_table(&m.store, &copies, base, &mut counts)?;
                if k == 0 {
                    // The same for every case.
                    if accepted == 1 {
                        gpu.write_u32(tab, 0, &table)?;
                    }
                } else {
                    words.push((3 + STEPS + k - 1, 0, table));
                }
                let next = Next {
                    conversation: id,
                    committed: (held as usize + accepted + k) as u32,
                    rows: 1,
                };
                let op = m.op.attention();
                let Some((parts, live_units)) = op.tables_for(&mut m.store, next, &step.src) else {
                    return Ok(None);
                };
                for (at, part) in parts {
                    words.push((3 + k, u64::from(at), part));
                }
                counts[step.base..step.base + step.src.sources].copy_from_slice(&live_units);
            }
            words.push((1, 0, draws));
            let most = chain.program().capacity();
            if counts.iter().zip(most).any(|(c, most)| c > most) {
                return Ok(None);
            }
            words.push((0, 0, chain.program().plan.control(&counts, 1)?.words));
            if accepted == 1 {
                first_counts = counts;
            }
            cases.push(words);
        }
        let link = &behind.links[&key];
        let mut lists = vec![0u32; LISTS];
        lists[0] = live as u32;
        for (i, r) in rows.iter().enumerate() {
            lists[TOKENS + i] = r.token;
        }
        for (case, words) in cases.iter().enumerate() {
            let mut more = difference(&cases[0], words);
            // The pass has its own row count there, so this one is never written in front.
            more[2] = vec![(mtp_params.1, 1)];
            for (target, words) in more.into_iter().enumerate() {
                let at = INDEX + (target * ROWS + case) * 2;
                (lists[at], lists[at + 1]) = (lists.len() as u32, words.len() as u32);
                lists.extend(words.into_iter().flat_map(|(at, w)| [at, w]));
            }
        }
        if lists.len() > link.words {
            return Ok(None);
        }
        for (target, at, words) in &cases[0] {
            // The counts are written with those of the pass.
            if !matches!(target, 0 | 2) {
                gpu.write_u32(link.targets[*target], *at, words)?;
            }
        }
        gpu.write_u32(link.lists, 0, &lists)?;
        if head.panel.is_none() {
            head.short_pass_counts(gpu, &specs[..1], list)?
                .ok_or_else(|| Error::Plan("unsupported list draw".into()))?;
        }
        Ok(Some(Ready {
            depth,
            key,
            counts: first_counts,
            placed,
            len,
            specs: specs.to_vec(),
        }))
    }

    /// The commands between the pass of a row stage and the chain of `key`.
    fn behind_commands(&mut self, key: (u32, usize), lists: BufferId) -> Result<Option<Commands>> {
        let Self {
            gpu,
            kernels,
            mtp,
            heads,
            params,
            model,
            opts,
            work,
            regions,
            ..
        } = self;
        let (Some(m), Some(head)) = (mtp.as_ref(), heads.get(&key.0)) else {
            return Ok(None);
        };
        let Some(chain) = m.chains.get(&key.1) else {
            return Ok(None);
        };
        let mut targets = vec![chain.program().ctl, chain.io(), params.buffer];
        targets.extend(chain.steps().iter().map(|s| s.tab));
        targets.resize(3 + STEPS, chain.io());
        targets.extend(chain.steps().iter().skip(1).map(|s| s.commit.1));
        let (_, (drawn, at)) = head.chain_slots();
        let [words, state] = sources(opts.strict);
        let words = crate::attn::build(gpu, kernels, &words.0, &words.1)?;
        let state = crate::attn::build(gpu, kernels, &state.0, &state.1)?;
        let mut cmds = vec![Cmd::Barrier];
        if let Some((row, _)) = self.behind.hand_back {
            for (word, value) in (0u64..).zip(HANDED_BACK) {
                cmds.push(Cmd::Fill {
                    buffer: drawn,
                    offset: at + (row as u64 * 8 + word) * 4,
                    bytes: 4,
                    value,
                });
            }
            cmds.push(Cmd::Barrier);
        }
        for (i, target) in targets.iter().enumerate() {
            if (3 + key.1..3 + STEPS).contains(&i) {
                continue;
            }
            let mut pc = [0; PC_WORDS];
            (pc[1], pc[2]) = ((at / 4) as u32, i as u32);
            cmds.push(Cmd::Dispatch {
                pipeline: words,
                buffers: [lists, drawn, lists, *target, lists, lists],
                pc,
                grid: GridSrc::Fixed([1, 1, 1]),
            });
        }
        let dim = model.desc.dim as u32;
        let (input, input_at) = m.op.hidden_input();
        let mut pc = [0; PC_WORDS];
        pc[1] = (at / 4) as u32;
        pc[2] = regions.hidden;
        pc[3] = input_at;
        pc[4] = dim;
        pc[5] = model.desc.vocab as u32 - 1;
        cmds.push(Cmd::Dispatch {
            pipeline: state,
            buffers: [lists, drawn, lists, *work, input, m.op.token_buffer()],
            pc,
            grid: GridSrc::Fixed([dim.div_ceil(64), 1, 1]),
        });
        cmds.push(Cmd::Barrier);
        Ok(Some((cmds, targets, drawn)))
    }

    /// Records the commands of `key` unless they are there. `false`: something is missing.
    fn link_behind(&mut self, key: (u32, usize)) -> Result<bool> {
        let lists = match self.behind.links.get(&key) {
            Some(l) => l.lists,
            None => BufferId(u32::MAX),
        };
        if let Some(l) = self.behind.links.get(&key) {
            let same = l.hand_back == self.behind.hand_back.map(|h| h.0)
                && (self.mtp.as_ref())
                    .and_then(|m| m.chains.get(&key.1))
                    .is_some_and(|c| c.program().ctl == l.targets[0] && c.io() == l.targets[1])
                && (self.heads.get(&key.0)).is_some_and(|h| h.chain_slots().1.0 == l.drawn);
            if same {
                return Ok(true);
            }
            if let Some(old) = self.behind.links.remove(&key) {
                self.gpu.free_recorded(old.rec);
                self.gpu.destroy_buffer(lists);
            }
        }
        let Some(words) = (self.mtp.as_ref()).and_then(|m| {
            let chain = m.chains.get(&key.1)?;
            let table = m.op.attention().table_words(&m.store) as usize;
            let control = chain
                .program()
                .plan
                .control(&chain.counts(1), 1)
                .ok()?
                .words
                .len();
            Some(LISTS + 2 * ROWS * (control + STEPS * (table + PARAM as usize + 64)))
        }) else {
            return Ok(false);
        };
        let lists = self.gpu.create_io_buffer(words as u64 * 4)?;
        let made = self.behind_commands(key, lists).and_then(|c| match c {
            Some((cmds, targets, drawn)) => {
                let rec = self.gpu.record_link(cmds)?;
                if !self.gpu.proven(&rec) {
                    self.gpu.free_recorded(rec);
                    return Ok(None);
                }
                Ok(Some(Link {
                    lists,
                    words,
                    targets,
                    drawn,
                    hand_back: self.behind.hand_back.map(|h| h.0),
                    rec,
                }))
            }
            None => Ok(None),
        });
        match made {
            Ok(Some(link)) => {
                self.behind.links.insert(key, link);
                Ok(true)
            }
            Ok(None) => {
                self.gpu.destroy_buffer(lists);
                Ok(false)
            }
            Err(e) => {
                self.gpu.destroy_buffer(lists);
                Err(e)
            }
        }
    }

    /// Runs the two kernels by themselves, for the evidence every kernel needs before it is
    /// used, with lists that say nothing.
    pub(super) fn probe_behind(&mut self, depth: usize) -> Result<()> {
        let Some(stage) = self.heads.keys().min().copied() else {
            return Ok(());
        };
        let lists = self.gpu.create_io_buffer(LISTS as u64 * 4)?;
        let ran = self.behind_commands((stage, depth), lists).and_then(|c| {
            let Some((cmds, _, _)) = c else {
                return Ok(());
            };
            let stats = self.gpu.run_once(&[cmds])?;
            self.last.add(&stats);
            Ok(())
        });
        self.gpu.destroy_buffer(lists);
        ran
    }

    /// The pass took `seconds` by itself, or with the draft of `ready` behind it.
    pub(super) fn pass_took(&mut self, rows: usize, seconds: &[f64], ready: Option<&Ready>) {
        let b = &mut self.behind;
        b.seconds = 0.0;
        match (ready, seconds) {
            (None, [one]) if rows <= ROWS => {
                b.pass_s[rows] = Some(*one);
                b.in_row = 0;
            }
            (Some(r), [both]) => {
                let chain = b.chain_s[r.depth].unwrap_or(0.0);
                let pass = b.pass_s[rows].unwrap_or(0.0);
                // What both took, shared as they took by themselves.
                b.seconds = if chain + pass > 0.0 {
                    both * chain / (chain + pass)
                } else {
                    0.0
                };
                b.in_row += 1;
            }
            _ => {}
        }
    }

    /// The chain took `seconds` by itself.
    pub(super) fn chain_took(&mut self, depth: usize, seconds: &[f64]) {
        if let (Some(at), [one]) = (self.behind.chain_s.get_mut(depth), seconds) {
            *at = Some(*one);
        }
    }

    /// Reads the draft behind the pass of `rows` and keeps it for the call that asks for it.
    pub(super) fn keep_behind(
        &mut self,
        ready: Ready,
        rows: &[SubRow],
        hidden: &[Vec<f32>],
    ) -> Result<()> {
        let id = rows[0].conversation;
        let (buffer, at) = self.heads[&ready.key.0].chain_slots().1;
        let raw = self.gpu.read_u32(buffer, at / 4, rows.len() * 8)?;
        let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let drawn: Vec<u32> = raw.iter().step_by(8).copied().collect();
        let accepted = took(&drawn, &tokens);
        // Only these: the draft wrote its own rows behind the ones it counted. The slots of the
        // others are as the pass left them, should the host accept more.
        let mut placed = ready.placed;
        placed.truncate(accepted);
        self.behind.placed = Some(placed);
        // A draw the device handed back: the host draws, and the draft began at no token.
        if (0..accepted).any(|r| raw[r * 8 + 1] != 0) {
            self.behind.missed += 1;
            return Ok(());
        }
        let pass = std::mem::take(&mut self.last);
        let draft = self.read_chain(id, ready.depth, true);
        let counters = std::mem::replace(&mut self.last, pass);
        let len = ready.len + accepted;
        match draft {
            Ok(draft) => {
                let specs = (0..ready.depth)
                    .map(|k| SampleSpec {
                        position: (len + 1 + k) as u64,
                        ..ready.specs[0]
                    })
                    .collect();
                self.behind.kept = Some(Kept {
                    conversation: id,
                    len,
                    first: drawn[accepted - 1],
                    specs,
                    hidden: hidden[accepted - 1].clone(),
                    draft,
                    counters,
                });
            }
            // As good as none; the next one runs by itself and says what is wrong.
            Err(_) => self.behind.missed += 1,
        }
        Ok(())
    }

    /// A new pass begins: a draft that is still there was for nothing.
    pub(super) fn forget_behind(&mut self) {
        self.behind.forget();
        self.behind.full_again = false;
        self.behind.placed = None;
        self.behind.seconds = 0.0;
    }

    /// The draft that is asked for, if it was computed behind the last pass.
    pub(super) fn take_behind(
        &mut self,
        id: u64,
        first: u32,
        draws: &[SampleSpec],
        picked: bool,
    ) -> Option<PickedDraft> {
        self.behind.seconds = 0.0;
        let k = self.behind.kept.take()?;
        let c = self.convs.get(&id)?;
        let same = picked
            && k.conversation == id
            && k.first == first
            && k.len == c.tokens.len()
            && k.specs.get(..draws.len()) == Some(draws)
            && k.hidden == c.last_hidden;
        if !same {
            self.behind.missed += 1;
            self.behind.rest = REST;
            return None;
        }
        self.behind.used += 1;
        let steps = draws.len();
        let mut draft = k.draft;
        draft.hidden.truncate(steps * self.model.desc.dim);
        draft.tokens.truncate(steps);
        draft.probabilities.truncate(steps);
        self.last = k.counters;
        let all = k.specs.len().max(1) as f64;
        self.behind.seconds =
            self.behind.chain_s[k.specs.len()].unwrap_or(0.0) * steps as f64 / all;
        Some(draft)
    }

    /// Drafts that were computed behind a pass and used, and those computed for nothing.
    pub fn drafts_behind(&self) -> (u64, u64) {
        (self.behind.used, self.behind.missed)
    }

    /// For tests: the next pass that has a row `row` hands its draw back, as a head does that
    /// cannot decide, on the device and in front of a draft behind the pass. With `full_head`
    /// the full head draws again from the pass, as behind a screened one; else the pass is
    /// computed again. Refused on every device that is not software.
    #[doc(hidden)]
    pub fn hand_back_draw(&mut self, row: usize, full_head: bool) -> Result<()> {
        if self.gpu.caps().device_type != "CPU" {
            return Err(Error::Range("only for tests on a software device".into()));
        }
        self.behind.hand_back = Some((row, full_head));
        // The pass that is meant is not one of those that go alone.
        (self.behind.rest, self.behind.in_row) = (0, 0);
        Ok(())
    }

    /// Passes that handed a draw back because a test asked: alone, with a draft behind them,
    /// and behind their draft.
    #[doc(hidden)]
    pub fn handed_back(&self) -> [u64; 3] {
        self.behind.handed_back
    }

    /// The pass of `rows` rows has run: what [`VkBackend::hand_back_draw`] asked for.
    pub(super) fn handed(
        &mut self,
        stage: u32,
        rows: usize,
        behind: bool,
        joined: bool,
    ) -> Result<()> {
        let Some((row, full)) = self.behind.hand_back.filter(|h| h.0 < rows) else {
            return Ok(());
        };
        if !behind {
            // With a draft behind the pass the device has written it already.
            let (buffer, at) = self.heads[&stage].chain_slots().1;
            self.gpu
                .write_u32(buffer, at / 4 + row as u64 * 8, &HANDED_BACK)?;
        }
        self.behind.hand_back = None;
        self.behind.full_again = full;
        self.behind.handed_back[if behind { 1 } else { usize::from(joined) * 2 }] += 1;
        Ok(())
    }

    /// Drafts behind passes however long both take, as [`VkBackend::join_without_time_limit`].
    #[doc(hidden)]
    pub fn draft_behind_without_time_limit(&mut self) -> Result<()> {
        if self.gpu.caps().device_type != "CPU" {
            return Err(Error::Range("only a software device has no limit".into()));
        }
        self.behind.untimed = true;
        Ok(())
    }
}

/// Commands, the buffers whose words depend on the case, and the buffer with the draws.
type Commands = (Vec<Cmd>, Vec<BufferId>, BufferId);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_greedy_target_does_not_prepare_an_unusable_draft() {
        let mut s = SampleSpec::greedy();
        assert!(behind_specs(Some(&[s]), 1));
        s.top_p = 0.9;
        assert!(!behind_specs(Some(&[s]), 1));
        assert!(!behind_specs(Some(&[s, s]), 2));
    }

    #[test]
    fn a_row_counts_as_long_as_every_row_before_drew_its_token() {
        assert_eq!(took(&[7, 8, 9], &[5, 7, 8]), 3);
        assert_eq!(took(&[7, 1, 9], &[5, 7, 8]), 2);
        assert_eq!(took(&[1, 8, 9], &[5, 7, 8]), 1);
        assert_eq!(took(&[3], &[5]), 1);
    }

    /// Whatever two cases say: the words of the first and then the list are those of the other.
    #[test]
    fn a_case_is_the_first_one_and_its_list() {
        let mut seed = 77u32;
        let mut dice = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for _ in 0..2000 {
            let mut case = || -> Words {
                // Two parts for a target, one behind the other, as the tables have them.
                (0..2 * TARGETS)
                    .map(|i| {
                        let words = (0..dice(20)).map(|_| dice(3)).collect();
                        (i / 2, u64::from(dice(10)) + 32 * (i as u64 % 2), words)
                    })
                    .collect()
            };
            let (base, other) = (case(), case());
            let write = |words: &Words, all: &mut Vec<[u32; 64]>| {
                for (t, at, words) in words {
                    all[*t][*at as usize..][..words.len()].copy_from_slice(words);
                }
            };
            let mut got = vec![[9; 64]; TARGETS];
            write(&base, &mut got);
            for (t, list) in difference(&base, &other).iter().enumerate() {
                let mut twice = std::collections::HashSet::new();
                for (at, w) in list {
                    // The lanes write in any order.
                    assert!(twice.insert(at));
                    got[t][*at as usize] = *w;
                }
            }
            let mut want = vec![[9; 64]; TARGETS];
            write(&other, &mut want);
            for (t, at, words) in &other {
                let range = *at as usize..*at as usize + words.len();
                assert_eq!(got[*t][range.clone()], want[*t][range]);
            }
        }
    }
}
