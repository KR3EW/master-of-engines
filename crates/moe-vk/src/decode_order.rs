//! Order of the two-row pass: the same kernels over the same units, with
//! independent stages side by side instead of one after the other.
//!
//! A block of the trunk has two chains that meet only in the last product:
//! the mixer with the shared expert, and the routed experts, whose input is
//! read before the mixer writes. The stock order runs one chain after the
//! other with a full barrier between any two stages. Here every phase holds
//! one stage of the longer chain and whatever of the other chain is ready:
//!
//! ```text
//! recurrent block                     attention block
//!   read                                read
//!   gate, down, mixer projections       mixer projections, gate, down
//!   state | router | mask clear         index query | router | mask clear
//!   output | routed experts             pending slot, scores of all buffers
//!   read | statistics | mix             selection, map, attention, sum
//!   shared w1                           output, read
//!   shared w2                           shared w1 | routed experts
//!   up and write                        shared w2 | statistics | mix
//!                                       up and write
//! ```
//!
//! The context rows of the draft block need the final hidden state only; its
//! stages run beside pieces of the head.
//!
//! With [`DecodeOrder::early`] a recurrent block starts its experts beside the projections of the
//! mixer. In passes of five and more rows the arithmetic keeps the projections busy while hardly
//! anything is read, and the experts mostly read. With fewer rows both mostly read; what is left
//! to gain there is the time in which one of them starts or ends and the memory waits:
//!
//! ```text
//!   read
//!   gate, down
//!   router | mask clear
//!   first quarter of the projections | routed experts | the other projections
//!   state
//!   output
//!   read | statistics | mix             from here on as above
//! ```
//!
//! No push constant or buffer changes, and every unit runs once, so the bits stay.
//! A block whose stages are not exactly the expected ones keeps its order.
//! Stages that share a phase touch disjoint regions; the recording check
//! ([`crate::hazard`]) follows every phase.

use crate::seq::{Stage, Work};
use std::ops::Range;

/// Where the parts of a pass start (stage index, name of the part).
pub(crate) type Marks = Vec<(usize, &'static str)>;

/// What changes in the order of a two-row pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct DecodeOrder {
    /// Two chains side by side in recurrent blocks.
    pub gdp: bool,
    /// Two chains side by side in attention blocks.
    pub attn: bool,
    /// Draft context beside the head.
    pub head: bool,
    /// Passes of three to eight rows too.
    pub wide: bool,
    /// The experts of recurrent blocks beside the projections of the mixer. The caller sets it
    /// for the passes it wants so, and records their products apart.
    pub early: bool,
}

impl DecodeOrder {
    /// Names a tuning can give.
    pub const NAMES: [&'static str; 3] = ["std", "chains", "wide"];

    /// The order of a name of [`DecodeOrder::NAMES`].
    pub fn from_name(name: &str) -> DecodeOrder {
        let on = name == "chains" || name == "wide";
        DecodeOrder {
            gdp: on,
            attn: on,
            head: on,
            wide: name == "wide",
            early: false,
        }
    }

    /// Whether passes of a row stage are ordered.
    pub fn at(self, stage: u32) -> bool {
        stage == 2 || (stage > 2 && self.wide)
    }

    /// Whether anything differs from the stock order.
    pub fn any(self) -> bool {
        self.gdp || self.attn || self.head
    }
}

/// Kinds of stages the rules name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    PairedRead,
    Joined,
    Projections,
    Gate,
    Down,
    Router,
    State,
    Output,
    Read,
    Clear,
    Experts,
    W1,
    Stats,
    W2,
    Mix,
    Up,
    UpFirst,
    W2Write,
    AttnPrep,
    Dense,
    AttnPost,
    Score,
    Select,
    Address,
    Chunk,
    Sum,
    Wo,
    Other,
}

fn work_of(s: &Stage) -> Option<&Work> {
    match s {
        Stage::Work(w) | Stage::Indirect { work: w, .. } | Stage::Piece { work: w, .. } => Some(w),
        _ => None,
    }
}

fn set_barrier(s: &mut Stage, on: bool) {
    if let Stage::Work(w) | Stage::Indirect { work: w, .. } | Stage::Piece { work: w, .. } = s {
        w.barrier_before = on;
    }
}

fn kind(s: &Stage) -> Kind {
    if matches!(s, Stage::Fill { .. }) {
        return Kind::Clear;
    }
    let Some(w) = work_of(s) else {
        return Kind::Other;
    };
    let l = w.label.as_str();
    match l {
        "attn-prep" => return Kind::AttnPrep,
        "attn-post" => return Kind::AttnPost,
        "idx-score" | "idx-score pending" => return Kind::Score,
        // Each of these keeps a barrier of its own, those of the sieve too.
        "idx-sieve" | "idx-hist" | "idx-count" | "idx-compact" => return Kind::Select,
        // The selection and the addresses in one kernel stand where the addresses do.
        "attn-address" | "idx-select" => return Kind::Address,
        "attn-chunk" => return Kind::Chunk,
        "attn-sum" => return Kind::Sum,
        _ => {}
    }
    if l.starts_with("dense/") || l.starts_with("trunk-prod/") {
        return Kind::Dense;
    }
    if l.ends_with(" + shortcut products") {
        return Kind::Joined;
    }
    let Some(rest) = l.strip_prefix("layers.").and_then(|r| r.split_once(' ')) else {
        return Kind::Other;
    };
    match rest.1 {
        "paired read" => Kind::PairedRead,
        "router" => Kind::Router,
        "state" => Kind::State,
        "read" => Kind::Read,
        "experts up" => Kind::Experts,
        "experts statistics" => Kind::Stats,
        "experts mix and norm" => Kind::Mix,
        r if r.starts_with("projections rows") => Kind::Projections,
        r if r.starts_with("gate rows") => Kind::Gate,
        r if r.starts_with("down rows") => Kind::Down,
        r if r.starts_with("output rows") => Kind::Output,
        r if r.starts_with("shared w1 rows") => Kind::W1,
        r if r.starts_with("shared w2 rows") => Kind::W2,
        r if r.starts_with("up rows") => Kind::Up,
        r if r.starts_with("up product rows") => Kind::UpFirst,
        r if r.starts_with("shared w2 and write rows") => Kind::W2Write,
        r if r.starts_with("wo rows") => Kind::Wo,
        _ => Kind::Other,
    }
}

/// Runs of one kind from `start` on, through the write of the block.
fn block_at(stages: &[Stage], start: usize) -> Option<Vec<(Kind, Range<usize>)>> {
    let mut runs: Vec<(Kind, Range<usize>)> = Vec::new();
    for (i, s) in stages.iter().enumerate().skip(start) {
        let k = kind(s);
        match runs.last_mut() {
            Some((last, r)) if *last == k => r.end = i + 1,
            Some((Kind::Up | Kind::W2Write, _)) => break,
            _ => runs.push((k, i..i + 1)),
        }
        if k == Kind::Other || runs.len() > 40 {
            return None;
        }
    }
    matches!(runs.last(), Some((Kind::Up | Kind::W2Write, _))).then_some(runs)
}

const GDP_BLOCK: [Kind; 13] = [
    Kind::PairedRead,
    Kind::Joined,
    Kind::Router,
    Kind::State,
    Kind::Output,
    Kind::Read,
    Kind::Clear,
    Kind::Experts,
    Kind::W1,
    Kind::Stats,
    Kind::W2,
    Kind::Mix,
    Kind::Up,
];
/// The recurrent block whose last product is that of the shared expert
/// ([`crate::moe_block::MoeSublayer::post_stages`] with `up_first`).
const GDP_BLOCK_UP_FIRST: [Kind; 13] = [
    Kind::PairedRead,
    Kind::Joined,
    Kind::Router,
    Kind::State,
    Kind::Output,
    Kind::Read,
    Kind::W1,
    Kind::Clear,
    Kind::Experts,
    Kind::Stats,
    Kind::Mix,
    Kind::UpFirst,
    Kind::W2Write,
];
const ATTN_BLOCK: [Kind; 23] = [
    Kind::PairedRead,
    Kind::Gate,
    Kind::Down,
    Kind::Router,
    Kind::AttnPrep,
    Kind::Dense,
    Kind::AttnPost,
    Kind::Clear,
    Kind::Score,
    Kind::Select,
    Kind::Address,
    Kind::Chunk,
    Kind::Sum,
    Kind::Wo,
    Kind::Read,
    Kind::Clear,
    Kind::Experts,
    Kind::W1,
    Kind::Stats,
    Kind::W2,
    Kind::Mix,
    Kind::Up,
    Kind::Other, // Never reached: the write ends a block.
];

/// The attention block with the same ending.
const ATTN_BLOCK_UP_FIRST: [Kind; 22] = [
    Kind::PairedRead,
    Kind::Gate,
    Kind::Down,
    Kind::Router,
    Kind::AttnPrep,
    Kind::Dense,
    Kind::AttnPost,
    Kind::Clear,
    Kind::Score,
    Kind::Select,
    Kind::Address,
    Kind::Chunk,
    Kind::Sum,
    Kind::Wo,
    Kind::Read,
    Kind::W1,
    Kind::Clear,
    Kind::Experts,
    Kind::Stats,
    Kind::Mix,
    Kind::UpFirst,
    Kind::W2Write,
];

/// One phase: the part it is booked under, and its stages.
type Phase = (&'static str, Vec<Range<usize>>);

fn one(part: &'static str, r: &Range<usize>) -> Phase {
    (part, vec![r.clone()])
}

/// The recurrent block without the joined kernel ([`crate::variant3::joined_input`]), which
/// knows one set of formats: its three products as stages of their own, in the places where
/// [`GDP_BLOCK`] has the paired read, the joined products and the router.
const APART: [Kind; 5] = [
    Kind::PairedRead,
    Kind::Gate,
    Kind::Down,
    Kind::Router,
    Kind::Projections,
];

fn gdp_phases(b: &[(Kind, Range<usize>)]) -> Option<Vec<Phase>> {
    if b.len() > APART.len() && b.iter().map(|r| r.0).take(APART.len()).eq(APART) {
        let r = |i: usize| b[i].1.clone();
        let mut whole = vec![
            (Kind::PairedRead, r(0)),
            (Kind::Joined, r(1)),
            (Kind::Router, r(3)),
        ];
        whole.extend_from_slice(&b[APART.len()..]);
        let mut phases = gdp_phases(&whole)?;
        // All three read what the paired read wrote and write their own places, as in the
        // joined kernel.
        phases.get_mut(1)?.1 = vec![r(1), r(2), r(4)];
        return Some(phases);
    }
    if b.iter().map(|r| r.0).eq(GDP_BLOCK_UP_FIRST) {
        let r = |i: usize| b[i].1.clone();
        return Some(vec![
            one("moe_other", &r(0)),
            one("moe_other", &r(1)),
            ("gdp", vec![r(2), r(3), r(7)]),
            ("experts", vec![r(8), r(4)]),
            ("moe_other", vec![r(5), r(9), r(10)]),
            // The routed sum is there since the last phase, so its product shares one with
            // the first product of the shared expert.
            ("moe_other", vec![r(6), r(11)]),
            one("moe_other", &r(12)),
        ]);
    }
    if !b.iter().map(|r| r.0).eq(GDP_BLOCK) {
        return None;
    }
    let r: Vec<Range<usize>> = b.iter().map(|r| r.1.clone()).collect();
    let [
        read,
        joined,
        router,
        state,
        output,
        ffn,
        clear,
        experts,
        w1,
        stats,
        w2,
        mix,
        up,
    ] = r.as_slice()
    else {
        return None;
    };
    Some(vec![
        one("moe_other", read),
        one("moe_other", joined),
        ("gdp", vec![router.clone(), state.clone(), clear.clone()]),
        // The products of the mixer read what the state wrote, the experts
        // what the router wrote.
        ("experts", vec![experts.clone(), output.clone()]),
        ("moe_other", vec![ffn.clone(), stats.clone(), mix.clone()]),
        one("moe_other", w1),
        one("moe_other", w2),
        one("moe_other", up),
    ])
}

/// One part in so many of the projections goes in front of the experts: enough that both are on
/// the device from the start, not so much that it has no room left for the experts.
const FRONT: u32 = 4;

/// Cuts the units of consecutive stages behind the first `front` of them.
fn cut(stages: &[Stage], mut front: u32) -> Option<(Vec<Stage>, Vec<Stage>)> {
    let (mut before, mut behind) = (Vec::new(), Vec::new());
    for s in stages {
        let Stage::Work(w) = s else {
            return None;
        };
        let n = front.min(w.max_units);
        front -= n;
        if n > 0 {
            let mut work = w.clone();
            work.max_units = n;
            before.push(Stage::Piece { work, first: 0 });
        }
        if n < w.max_units {
            let work = w.clone();
            behind.push(Stage::Piece { work, first: n });
        }
    }
    Some((before, behind))
}

/// A recurrent block whose products are apart, with its experts beside the projections
/// ([`DecodeOrder::early`]).
///
/// The experts read the latent input, which `down` wrote, and the tables of the router, and
/// write buffers of their own. The projections read the normed input of the mixer and write their
/// own rows and the window of the convolution. What the two share is the work buffer, in ranges
/// that do not meet; the recording check computes them ([`crate::hazard`]).
fn early_phases(
    stages: &[Stage],
    b: &[(Kind, Range<usize>)],
) -> Option<Vec<(&'static str, Vec<Stage>)>> {
    let (head, tail) = b.split_at_checked(APART.len())?;
    if !head.iter().map(|r| r.0).eq(APART) {
        return None;
    }
    // Behind the router both forms go on as with the joined products.
    let kinds = |list: &[Kind; 13]| tail.iter().map(|r| r.0).eq(list[3..].iter().copied());
    let up_first = kinds(&GDP_BLOCK_UP_FIRST);
    if !up_first && !kinds(&GDP_BLOCK) {
        return None;
    }
    let all = |runs: &[&Range<usize>]| -> Vec<Stage> {
        let runs = runs.iter().map(|r| stages[(*r).clone()].iter());
        runs.flatten().cloned().collect()
    };
    let [read, gate, down, router, projections] = [0, 1, 2, 3, 4].map(|i| &head[i].1);
    let of = |kind: Kind| tail.iter().find(|r| r.0 == kind).map(|r| &r.1);
    let projections = &stages[projections.clone()];
    let units: u32 = projections
        .iter()
        .filter_map(work_of)
        .map(|w| w.max_units)
        .sum();
    let (mut beside, rest) = cut(projections, units / FRONT)?;
    beside.extend(all(&[of(Kind::Experts)?]));
    beside.extend(rest);
    let mut out = vec![
        ("moe_other", all(&[read])),
        ("moe_other", all(&[gate, down])),
        ("moe_other", all(&[router, of(Kind::Clear)?])),
        ("experts", beside),
        ("gdp", all(&[of(Kind::State)?])),
        ("gdp", all(&[of(Kind::Output)?])),
        (
            "moe_other",
            all(&[of(Kind::Read)?, of(Kind::Stats)?, of(Kind::Mix)?]),
        ),
    ];
    if up_first {
        out.push(("moe_other", all(&[of(Kind::W1)?, of(Kind::UpFirst)?])));
        out.push(("moe_other", all(&[of(Kind::W2Write)?])));
    } else {
        for kind in [Kind::W1, Kind::W2, Kind::Up] {
            out.push(("moe_other", all(&[of(kind)?])));
        }
    }
    Some(out)
}

fn attn_phases(stages: &[Stage], b: &[(Kind, Range<usize>)]) -> Option<Vec<Phase>> {
    let mut b = b.to_vec();
    if let Some(i) = b.iter().position(|r| r.0 == Kind::Address)
        && b[i - 1].0 == Kind::Score
    {
        // No selection of its own.
        let at = b[i].1.start;
        b.insert(i, (Kind::Select, at..at));
    }
    let up_first = b.iter().map(|r| r.0).eq(ATTN_BLOCK_UP_FIRST);
    if !up_first
        && !b
            .iter()
            .map(|r| r.0)
            .eq(ATTN_BLOCK[..ATTN_BLOCK.len() - 1].iter().copied())
    {
        return None;
    }
    let mut r: Vec<Range<usize>> = b.iter().map(|r| r.1.clone()).collect();
    if up_first {
        // Into the places of the other list: clear, experts, w1, stats, w2, mix, up, with the
        // routed product as `w2` and the last product as `up`.
        r[15..18].rotate_left(1);
        r[19..21].rotate_right(1);
    }
    let [
        read,
        gate,
        down,
        router,
        prep,
        dense,
        post,
        fills,
        score,
        select,
        address,
        chunk,
        sum,
        wo,
        ffn,
        clear,
        experts,
        w1,
        stats,
        w2,
        mix,
        up,
    ] = r.as_slice()
    else {
        return None;
    };
    // The projections of the input, then the index query from the prepared
    // input: the only stage of the run behind a barrier.
    let cuts: Vec<usize> = dense
        .clone()
        .filter(|i| work_of(&stages[*i]).is_some_and(|w| w.barrier_before))
        .collect();
    let [query] = cuts.as_slice() else {
        return None;
    };
    let mut out = vec![
        one("moe_other", read),
        (
            "attention",
            vec![
                prep.clone(),
                dense.start..*query,
                gate.clone(),
                down.clone(),
            ],
        ),
        (
            "attention",
            vec![router.clone(), *query..dense.end, clear.clone()],
        ),
        ("attention", vec![post.clone(), fills.clone()]),
        // Every buffer of keys and the pending slots: own score positions,
        // atomic counts.
        one("attention", score),
    ];
    out.extend(select.clone().map(|i| one("attention", &(i..i + 1))));
    out.extend([
        one("attention", address),
        one("attention", chunk),
        one("attention", sum),
    ]);
    if up_first {
        // As in a recurrent block: the experts beside the last product of the mixer, the
        // routed product beside the first one of the shared expert.
        out.extend([
            ("experts", vec![experts.clone(), wo.clone()]),
            ("moe_other", vec![ffn.clone(), stats.clone(), mix.clone()]),
            ("moe_other", vec![w1.clone(), w2.clone()]),
            one("moe_other", up),
        ]);
        return Some(out);
    }
    out.extend([
        one("attention", wo),
        one("moe_other", ffn),
        // The experts stay beside the shared expert: beside the attention
        // kernel both take longer.
        ("experts", vec![experts.clone(), w1.clone()]),
        ("experts", vec![stats.clone(), w2.clone(), mix.clone()]),
        one("moe_other", up),
    ]);
    Some(out)
}

/// Appends one phase: a barrier in front of its first kernel, none inside.
fn push_phase(
    part: &'static str,
    phase: impl Iterator<Item = Stage>,
    out: &mut Vec<Stage>,
    marks: &mut Marks,
) {
    marks.push((out.len(), part));
    let mut first = true;
    for mut s in phase {
        set_barrier(&mut s, first);
        first &= matches!(s, Stage::Fill { .. });
        out.push(s);
    }
}

fn push_phases(stages: &[Stage], phases: &[Phase], out: &mut Vec<Stage>, marks: &mut Marks) {
    for (part, runs) in phases {
        let phase = runs.iter().cloned().flatten().map(|i| stages[i].clone());
        push_phase(part, phase, out, marks);
    }
}

/// How many blocks of an ordered list start their experts early.
pub(crate) fn early_blocks(stages: &[Stage]) -> u32 {
    let front = |s: &&Stage| {
        matches!(s, Stage::Piece { work, first: 0 } if work.barrier_before
            && work.label.contains(" projections rows "))
    };
    stages.iter().filter(front).count() as u32
}

/// The draft context beside the head: `[logits, scans.., context..]`
/// becomes pieces of the logits, each with one phase of the context, then
/// the rest of the logits and the scans. `screen` is the first step of a
/// screened head and what follows it, taken from in front of the logits: the
/// step is cut the same way (a pass gives live units to one of the two), the
/// others wait for its last piece.
fn head_beside(stages: &[Stage], at: usize, screen: &[Stage]) -> Option<(Vec<Stage>, usize)> {
    let Stage::Work(logits) = &stages[at] else {
        return None;
    };
    let gather = (at + 1..stages.len())
        .find(|i| work_of(&stages[*i]).is_some_and(|w| w.label == "mtp hidden gather"))?;
    // One product over the whole vocabulary, then the draw; after it only
    // stages with a kernel, the first of them behind a barrier.
    let scans = &stages[at + 1..gather];
    let context = &stages[gather..];
    let mut draw = scans.iter().filter_map(work_of).peekable();
    if draw.peek().is_none_or(|w| !w.barrier_before)
        || draw.any(|w| !w.label.starts_with("head-") || w.label == "head-logits")
        || !scans
            .iter()
            .all(|s| matches!(s, Stage::Work(_) | Stage::Fill { .. }))
        || !matches!(context, [Stage::Work(w), ..] if w.barrier_before)
        || !context
            .iter()
            .all(|s| matches!(s, Stage::Work(_) | Stage::Fill { .. }))
    {
        return None;
    }
    let mut phases: Vec<Vec<Stage>> = Vec::new();
    for s in context {
        let opens = matches!(s, Stage::Work(w) if w.barrier_before);
        if opens {
            phases.push(Vec::new());
        }
        phases.last_mut()?.push(s.clone());
    }
    let first = match screen {
        [] => None,
        [Stage::Work(w), ..] if w.max_units >= 48 => Some(w),
        _ => return None,
    };
    let small = logits.max_units / 48;
    let mut next = 0;
    let mut out = Vec::new();
    let piece = |of: &Work, first: u32, end: u32, barrier: bool| {
        let mut work = of.clone();
        work.barrier_before = barrier;
        work.max_units = end;
        Stage::Piece { work, first }
    };
    let mut seen = 0;
    for mut phase in phases {
        // A product of the block takes about as long as a tenth of the head.
        let heavy = phase
            .iter()
            .any(|s| work_of(s).is_some_and(|w| w.label.starts_with("dense/")));
        let end = next + if heavy { 5 * small } else { small };
        if small == 0 || end >= logits.max_units {
            return None;
        }
        if let Some(w) = first {
            let units = w.max_units / 48 * if heavy { 5 } else { 1 };
            if seen + units >= w.max_units {
                return None;
            }
            out.push(piece(w, seen, seen + units, true));
            seen += units;
        }
        out.push(piece(logits, next, end, first.is_none()));
        next = end;
        for s in &mut phase {
            set_barrier(s, false);
        }
        out.extend(phase);
    }
    if let Some(w) = first {
        out.push(piece(w, seen, w.max_units, true));
        out.extend_from_slice(&screen[1..]);
    }
    out.push(piece(logits, next, logits.max_units, true));
    out.extend_from_slice(scans);
    Some((out, stages.len()))
}

/// Reorders `stages` and moves `marks` along. Returns how many recurrent
/// blocks, attention blocks and heads changed.
pub(crate) fn apply(
    order: DecodeOrder,
    stages: &mut Vec<Stage>,
    marks: &mut Marks,
) -> (usize, usize, usize) {
    let mut done = (0, 0, 0);
    let mut out: Vec<Stage> = Vec::with_capacity(stages.len() + 16);
    let mut new_marks: Marks = Vec::with_capacity(marks.len());
    let mut i = 0;
    while i < stages.len() {
        let mut phases = None;
        if kind(&stages[i]) == Kind::PairedRead
            && let Some(b) = block_at(stages, i)
        {
            let end = b.last().map_or(i, |r| r.1.end);
            if order.gdp
                && order.early
                && let Some(list) = early_phases(stages, &b)
            {
                done.0 += 1;
                for (part, phase) in list {
                    push_phase(part, phase.into_iter(), &mut out, &mut new_marks);
                }
                i = end;
                continue;
            }
            if order.gdp
                && let Some(p) = gdp_phases(&b)
            {
                done.0 += 1;
                phases = Some((p, end));
            } else if order.attn
                && let Some(p) = attn_phases(stages, &b)
            {
                done.1 += 1;
                phases = Some((p, end));
            }
        }
        if let Some((p, end)) = phases {
            push_phases(stages, &p, &mut out, &mut new_marks);
            i = end;
            continue;
        }
        if order.head
            && matches!(&stages[i], Stage::Work(w) if w.label == "head-logits")
            && let cut = out
                .iter()
                .position(|s| work_of(s).is_some_and(|w| w.label == "head-screen first"))
                .unwrap_or(out.len())
            && let Some((list, end)) = head_beside(stages, i, &out[cut..])
        {
            out.truncate(cut);
            done.2 += 1;
            new_marks.push((out.len(), "head"));
            out.extend(list);
            i = end;
            continue;
        }
        new_marks.extend(marks.iter().filter(|m| m.0 == i).map(|m| (out.len(), m.1)));
        out.push(stages[i].clone());
        i += 1;
    }
    *stages = out;
    *marks = new_marks;
    done
}

/// The stages of one draft step with its two chains side by side.
///
/// The routed experts of the draft block read the block's input, like those of the trunk, but
/// the step runs them behind the attention and the shared expert, one kernel after the other:
///
/// ```text
/// chain A   attention .. output projection | sum | shared w1 | activation | shared w2
/// chain B   gate, down | router, clear | experts .. | mix | latent norm | up
/// ```
///
/// Gate, down and router go beside the first two phases of the attention, the rest of chain B
/// beside the last phases of chain A, so that both end together before the final norm. Every
/// chain keeps its own order and its barriers. `stages` is the block alone, without commits
/// and without the head; a list that is not exactly the expected one stays as it is.
pub(crate) fn draft(stages: &mut Vec<Stage>) -> bool {
    match draft_phases(stages) {
        Some((head, phases)) => {
            let mut out: Vec<Stage> = stages[..head].to_vec();
            for runs in phases {
                let mut first = true;
                for i in runs.into_iter().flatten() {
                    let mut s = stages[i].clone();
                    set_barrier(&mut s, first);
                    first &= matches!(s, Stage::Fill { .. });
                    out.push(s);
                }
            }
            out.extend(stages.last().cloned());
            *stages = out;
            true
        }
        None => false,
    }
}

/// [`draft`] for a block recorded behind the commits of the pass before it. They write the
/// pages of the stores, which the block reads from its index scores on: its first kernel, over
/// the token and the hidden state, needs no barrier behind them.
pub(crate) fn draft_beside_commits(stages: &mut Vec<Stage>) -> bool {
    let done = draft(stages);
    if done && let Some(first) = stages.first_mut() {
        set_barrier(first, false);
    }
    done
}

/// How many stages come before the phases, and the phases of [`draft`].
#[allow(clippy::type_complexity)]
fn draft_phases(stages: &[Stage]) -> Option<(usize, Vec<Vec<Range<usize>>>)> {
    let at = |label: &str| {
        let mut found =
            (0..stages.len()).filter(|i| work_of(&stages[*i]).is_some_and(|w| w.label == label));
        found.next().filter(|_| found.next().is_none())
    };
    let vec_at = |mode: u32| at(&format!("mtp-vec mode {mode}"));
    let [v0, v1, v2, v3, v4, v5] = [
        vec_at(0)?,
        vec_at(1)?,
        vec_at(2)?,
        vec_at(3)?,
        vec_at(4)?,
        vec_at(5)?,
    ];
    let router = at("mtp router")?;
    let dense = |i: usize| kind(&stages[i]) == Kind::Dense;
    let fixed = v0 == 0
        && v1 == 2
        && v3 == v2 + 4
        && router == v3 + 2
        && v5 == v4 + 2
        && v5 + 1 == stages.len()
        && [1, v2 + 1, v2 + 2, v2 + 3, v3 + 1, v4 + 1]
            .into_iter()
            .all(dense);
    if !fixed || v2 <= v1 + 1 || v4 <= router + 1 {
        return None;
    }
    // Runs that start at a barrier.
    let runs = |range: Range<usize>| {
        let mut out: Vec<Range<usize>> = Vec::new();
        for i in range {
            let w = work_of(&stages[i]);
            // The pending slots count beside the pages: own scores, atomic counts.
            let opens = w.is_some_and(|w| w.barrier_before && w.label != "idx-score pending");
            match out.last_mut() {
                Some(r) if !opens => r.end = i + 1,
                _ => out.push(i..i + 1),
            }
        }
        out
    };
    let mut a = runs(v1 + 1..v2);
    a.extend([v2..v2 + 1, v2 + 3..v2 + 4, v3..v3 + 1, v3 + 1..v3 + 2]);
    let first = (router + 1..v4).find(|i| !matches!(stages[*i], Stage::Fill { .. }))?;
    let mut b = runs(first..v4);
    b.extend([v4..v4 + 1, v4 + 1..v4 + 2]);
    let from = a.len().checked_sub(b.len()).filter(|n| *n >= 2)?;
    let mut phases: Vec<Vec<Range<usize>>> = a.into_iter().map(|r| vec![r]).collect();
    // Within a phase the reader of the work buffer goes in front of a writer of another part of
    // it: the kernels of chain B before those of chain A, but gate and down, and the mix, which
    // only writes there, behind them.
    phases[0].push(v2 + 1..v2 + 3);
    phases[1].insert(0, router..first);
    for (phase, run) in phases[from..].iter_mut().zip(b) {
        let mix = work_of(&stages[run.start]).is_some_and(|w| w.label == "mtp experts mix");
        phase.insert(if mix { phase.len() } else { 0 }, run);
    }
    Some((v1 + 1, phases))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{BINDINGS, BufferId, PC_WORDS, PipelineId};

    fn work(label: &str, barrier: bool) -> Stage {
        Stage::Work(Work {
            label: label.into(),
            pipeline: PipelineId(0),
            buffers: [BufferId(0); BINDINGS - 1],
            pc: [0; PC_WORDS],
            x_groups: 1,
            max_units: 4096,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: barrier,
            count_source: 0,
        })
    }
    fn fill() -> Stage {
        Stage::Fill {
            buffer: BufferId(0),
            offset: 0,
            bytes: 4,
            value: 0,
        }
    }
    fn tail(l: &str) -> Vec<Stage> {
        vec![
            work(&format!("{l} read"), true),
            fill(),
            work(&format!("{l} experts up"), true),
            work(&format!("{l} shared w1 rows 0.."), false),
            work(&format!("{l} experts statistics"), true),
            work(&format!("{l} shared w2 rows 0.."), false),
            work(&format!("{l} experts mix and norm"), true),
            work(&format!("{l} up rows 0.."), true),
        ]
    }
    fn gdp() -> Vec<Stage> {
        let mut s = vec![
            work("layers.8 paired read", true),
            work("layers.7 projections rows 0.. + shortcut products", true),
            work("layers.8 router", true),
            work("layers.7 state", true),
            work("layers.7 output rows 0..", true),
        ];
        s.extend(tail("layers.8"));
        s
    }
    /// With the selection and the addresses in one kernel.
    fn select_one(list: &[Stage]) -> Vec<Stage> {
        let is = |s: &Stage, l: &str| work_of(s).is_some_and(|w| w.label.starts_with(l));
        list.iter()
            .filter(|s| {
                !["idx-hist", "idx-count", "idx-compact"]
                    .iter()
                    .any(|l| is(s, l))
            })
            .map(|s| {
                if is(s, "attn-address") {
                    work("idx-select", true)
                } else {
                    s.clone()
                }
            })
            .collect()
    }
    #[test]
    fn a_selection_in_one_kernel_keeps_both_orders() {
        let on = DecodeOrder::from_name("wide");
        let (old, new) = (attention(), select_one(&attention()));
        let run = |list: &[Stage]| {
            let mut s = list.to_vec();
            assert_eq!(apply(on, &mut s, &mut vec![]), (0, 1, 0));
            assert_eq!(labels(&s), labels(list));
            barriers(&s)
        };
        assert_eq!(run(&old) - run(&new), 4);
        let (old, new) = (draft_step(true), select_one(&draft_step(true)));
        let run = |list: &[Stage]| {
            let mut s = list.to_vec();
            assert!(draft(&mut s));
            assert_eq!(labels(&s), labels(list));
            barriers(&s)
        };
        assert_eq!(run(&old) - run(&new), 4);
    }
    fn attention() -> Vec<Stage> {
        let mut s: Vec<Stage> = [
            ("layers.6 paired read", true),
            ("layers.6 gate rows 0..", true),
            ("layers.6 down rows 0..", true),
            ("layers.6 router", true),
            ("attn-prep", true),
            ("trunk-prod/i6 rows 0..", false),
            ("dense/i8 rows 0..", false),
            ("dense/i8 rows 0..", true),
            ("attn-post", true),
        ]
        .map(|(l, b)| work(l, b))
        .into();
        s.extend([fill(), fill()]);
        s.extend(
            [
                "idx-score",
                "idx-score",
                "idx-score pending",
                "idx-hist",
                "idx-hist",
                "idx-count",
                "idx-compact",
                "attn-address",
                "attn-chunk",
                "attn-sum",
                "layers.5 wo rows 0..",
            ]
            .map(|l| work(l, true)),
        );
        s.extend(tail("layers.6"));
        s
    }
    fn head() -> Vec<Stage> {
        let mut s: Vec<Stage> = [
            ("head-logits", true),
            ("head-scan", true),
            ("head-resolve", true),
            ("mtp hidden gather", true),
            ("mtp-vec mode 0", true),
            ("dense/i8 rows 0..", true),
            ("attn-prep", true),
            ("dense/i6 rows 0..", false),
            ("attn-post", true),
        ]
        .map(|(l, b)| work(l, b))
        .into();
        s.insert(1, fill());
        s
    }
    fn barriers(s: &[Stage]) -> usize {
        s.iter()
            .filter(|s| work_of(s).is_some_and(|w| w.barrier_before))
            .count()
    }
    fn labels(s: &[Stage]) -> Vec<String> {
        let mut l: Vec<String> = s
            .iter()
            .map(|s| work_of(s).map_or("fill".into(), |w| w.label.clone()))
            .collect();
        l.sort();
        l
    }

    /// A draft step as recorded: experts in one stage or in two.
    fn draft_step(two: bool) -> Vec<Stage> {
        let mut s: Vec<Stage> = [
            ("mtp-vec mode 0", true),
            ("dense/linear", true),
            ("mtp-vec mode 1", true),
            ("attn-prep", true),
            ("trunk-prod/qkv", false),
            ("dense/idx", false),
            ("dense/query", true),
            ("attn-post", true),
        ]
        .map(|(l, b)| work(l, b))
        .into();
        s.extend([fill(), fill()]);
        let rest = [
            "idx-score",
            "idx-score pending",
            "idx-hist",
            "idx-hist",
            "idx-count",
            "idx-compact",
            "attn-address",
            "attn-chunk",
            "attn-sum",
            "dense/wo",
            "mtp-vec mode 2",
            "dense/gate",
            "dense/down",
            "dense/w1",
            "mtp-vec mode 3",
            "dense/w2",
            "mtp router",
        ];
        s.extend(rest.map(|l| work(l, true)));
        s.push(fill());
        s.push(work("mtp experts up", true));
        if two {
            s.push(work("mtp experts down", true));
        }
        s.extend(
            [
                "mtp experts statistics",
                "mtp experts mix",
                "mtp-vec mode 4",
                "dense/up",
                "mtp-vec mode 5",
            ]
            .map(|l| work(l, true)),
        );
        s
    }

    #[test]
    fn a_draft_step_runs_its_experts_beside_the_attention() {
        for two in [false, true] {
            let list = draft_step(two);
            let mut s = list.clone();
            assert!(draft(&mut s));
            assert_eq!(labels(&s), labels(&list));
            // Every phase of the experts found a place: what is left is the longer chain.
            let from = barriers(&list);
            assert_eq!(barriers(&s), from - if two { 10 } else { 9 });
            // Each chain keeps its order, and a barrier between any two of its steps.
            let phase = |l: &str| {
                let at = s
                    .iter()
                    .position(|s| work_of(s).is_some_and(|w| w.label == l));
                barriers(&s[..=at.unwrap()])
            };
            for chain in [
                &["dense/gate", "mtp router", "mtp experts up"][..],
                &["mtp experts up", "mtp experts mix", "mtp-vec mode 4"],
                &["mtp-vec mode 4", "dense/up", "mtp-vec mode 5"],
                &["mtp-vec mode 1", "attn-prep", "dense/query", "attn-post"],
                &["idx-score", "idx-compact", "attn-chunk", "attn-sum"],
                &["attn-sum", "dense/wo", "mtp-vec mode 2", "dense/w1"],
                &["dense/w1", "mtp-vec mode 3", "dense/w2", "mtp-vec mode 5"],
            ] {
                assert!(
                    chain.windows(2).all(|w| phase(w[0]) < phase(w[1])),
                    "{chain:?}"
                );
            }
            assert_eq!(phase("dense/gate"), phase("dense/down"));
            // A second time, or with a stage missing, nothing changes.
            for mut other in [s, list[1..].to_vec()] {
                let before = other.len();
                assert!(!draft(&mut other));
                assert_eq!(other.len(), before);
            }
        }
    }

    #[test]
    fn the_routed_product_runs_beside_the_shared_expert() {
        let l = "layers.8";
        let mut s = gdp()[..5].to_vec();
        s.extend([
            work(&format!("{l} read"), true),
            work(&format!("{l} shared w1 rows 0.."), true),
            fill(),
            work(&format!("{l} experts up"), true),
            work(&format!("{l} experts statistics"), true),
            work(&format!("{l} experts mix and norm"), true),
            work(&format!("{l} up product rows 0.."), true),
            work(&format!("{l} shared w2 and write rows 0.."), true),
        ]);
        let list = s.clone();
        let done = apply(DecodeOrder::from_name("wide"), &mut s, &mut Vec::new());
        assert_eq!(done, (1, 0, 0));
        assert_eq!(labels(&s), labels(&list));
        // One phase less than the order with the routed product at the end.
        assert_eq!(barriers(&s), 7);
        // The attention block ends the same way.
        let mut a = attention();
        a.truncate(a.len() - tail(l).len());
        let end = list[5..].iter().cloned().map(|mut s| {
            if let Stage::Work(w) = &mut s {
                w.label = w.label.replace("layers.8", "layers.6");
            }
            s
        });
        a.extend(end);
        let list = a.clone();
        let done = apply(DecodeOrder::from_name("wide"), &mut a, &mut Vec::new());
        assert_eq!(done, (0, 1, 0));
        assert_eq!(labels(&a), labels(&list));
        assert_eq!(barriers(&a), 16);
        let last: Vec<&str> = a[a.len() - 8..]
            .iter()
            .map(|s| work_of(s).unwrap().label.trim_start_matches("layers.6 "))
            .collect();
        assert_eq!(
            last,
            [
                "layers.5 wo rows 0..",
                "read",
                "experts statistics",
                "experts mix and norm",
                "shared w1 rows 0..",
                "up product rows 0..",
                "shared w2 and write rows 0..",
            ]
            .iter()
            .fold(vec!["experts up"], |mut v, x| {
                v.push(x);
                v
            })
        );
    }

    /// The same block where no kernel joins its input products.
    fn gdp_apart() -> Vec<Stage> {
        let mut s = gdp();
        s.splice(
            1..3,
            [
                work("layers.8 gate rows 0..", true),
                work("layers.8 down rows 0..", true),
                work("layers.8 router", true),
                work("layers.7 projections rows 0..", true),
                work("layers.7 projections rows 9264..", true),
            ],
        );
        s
    }

    #[test]
    fn three_input_products_take_the_place_of_the_joined_one() {
        let on = DecodeOrder::from_name("wide");
        let mut s = gdp_apart();
        let mut joined = gdp();
        assert_eq!(apply(on, &mut s, &mut Vec::new()), (1, 0, 0));
        apply(on, &mut joined, &mut Vec::new());
        assert_eq!(labels(&s), labels(&gdp_apart()));
        assert_eq!(barriers(&s), barriers(&joined));
        // Behind them the block is the same, stage by stage.
        assert_eq!(s[5..], joined[2..]);
        // Without the projections in their place nothing moves.
        let mut other = gdp_apart();
        other.swap(3, 4);
        let before = other.clone();
        assert_eq!(apply(on, &mut other, &mut Vec::new()), (0, 0, 0));
        assert_eq!(other, before);
    }

    /// With `early` the experts share the phase of the projections, every unit runs once, and what
    /// reads a result still waits for it.
    #[test]
    fn experts_start_beside_the_projections() {
        let on = DecodeOrder {
            early: true,
            ..DecodeOrder::from_name("wide")
        };
        let off = DecodeOrder::from_name("wide");
        let mut up_first = gdp_apart();
        up_first.truncate(up_first.len() - tail("").len());
        for label in [
            "read",
            "shared w1 rows 0..",
            "",
            "experts up",
            "experts statistics",
            "experts mix and norm",
            "up product rows 0..",
            "shared w2 and write rows 0..",
        ] {
            up_first.push(match label {
                "" => fill(),
                l => work(&format!("layers.8 {l}"), true),
            });
        }
        let (a, b) = (
            "layers.7 projections rows 0..",
            "layers.7 projections rows 9264..",
        );
        for (list, phases, last) in [
            (
                gdp_apart(),
                10,
                ["shared w1 rows 0..", "shared w2 rows 0..", "8 up rows 0.."],
            ),
            (
                up_first,
                9,
                [
                    "shared w1 rows 0..",
                    "up product rows 0..",
                    "shared w2 and write rows 0..",
                ],
            ),
        ] {
            let mut s = list.clone();
            let mut marks = Vec::new();
            assert_eq!(apply(on, &mut s, &mut marks), (1, 0, 0));
            assert_eq!((barriers(&s), marks.len()), (phases, phases));
            assert_eq!(early_blocks(&s), 1);
            // Two stages of projections with 4096 units each: a quarter in front of the experts.
            let mut pieces = Vec::new();
            for (i, s) in s.iter().enumerate() {
                if let Stage::Piece { work, first } = s {
                    pieces.push((i, work.label.as_str(), *first, work.max_units));
                }
            }
            let at = pieces[0].0;
            let want = [
                (at, a, 0, 2048),
                (at + 2, a, 2048, 4096),
                (at + 3, b, 0, 4096),
            ];
            assert_eq!(pieces, want);
            assert_eq!(work_of(&s[at + 1]).unwrap().label, "layers.8 experts up");
            let others = |s: &[Stage]| -> Vec<String> {
                let mut l = labels(s);
                l.retain(|l| !l.contains("projections"));
                l
            };
            assert_eq!(others(&s), others(&list));
            // The phase of the first and of the last stage with this label.
            let phase = |l: &str| {
                let mut at = (0..s.len())
                    .filter(|i| work_of(&s[*i]).is_some_and(|w| w.label.ends_with(l)))
                    .map(|i| barriers(&s[..=i]));
                let first = at.next().unwrap();
                assert!(at.all(|p| p == first));
                first
            };
            for chain in [
                &["8 paired read", "gate rows 0..", "router", "experts up"][..],
                &["8 paired read", "down rows 0..", "experts up"],
                &["experts up", "experts statistics"],
                &["experts up", "experts mix and norm", last[1], last[2]],
                &["projections rows 0..", "state", "output rows 0.."],
                &["projections rows 9264..", "state"],
                &["output rows 0..", "layers.8 read", last[0], last[2]],
            ] {
                assert!(
                    chain.windows(2).all(|w| phase(w[0]) < phase(w[1])),
                    "{chain:?}"
                );
            }
            // Without the switch no kernel is cut.
            let mut usual = list.clone();
            assert_eq!(apply(off, &mut usual, &mut Vec::new()), (1, 0, 0));
            assert_eq!(early_blocks(&usual), 0);
        }
        // Joined products and attention blocks keep their order.
        for (list, done) in [(gdp(), (1, 0, 0)), (attention(), (0, 1, 0))] {
            let (mut s, mut usual) = (list.clone(), list);
            assert_eq!(apply(on, &mut s, &mut Vec::new()), done);
            apply(off, &mut usual, &mut Vec::new());
            assert_eq!(s, usual);
        }
    }

    #[test]
    fn blocks_keep_their_stages_and_lose_barriers() {
        let on = DecodeOrder::from_name("chains");
        for (list, done, after) in [(gdp(), (1, 0, 0), 8), (attention(), (0, 1, 0), 17)] {
            let mut s = list.clone();
            let mut m = vec![(0, "moe_other")];
            assert_eq!(apply(on, &mut s, &mut m), done);
            assert_eq!(labels(&s), labels(&list));
            assert_eq!(barriers(&s), after);
            assert!(m.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }

    #[test]
    fn a_screened_head_is_cut_the_same_way() {
        let mut first = work("head-screen first", true);
        if let Stage::Work(w) = &mut first {
            w.max_units = 128;
        }
        let mut s = vec![fill(), work("head-screen rotate", true), first];
        s.push(work("head-screen seed", true));
        s.push(work("head-resolve", true));
        let before = s.len();
        s.extend(head());
        let whole = s.clone();
        let mut m = vec![(0, "head"), (before + 4, "mtp")];
        let done = apply(DecodeOrder::from_name("chains"), &mut s, &mut m);
        assert_eq!(done, (0, 0, 1));
        // Every unit of both heads once, in order; the exact head's last piece waits for the
        // draw of the screened one, whose stages follow the last piece of its first step.
        for (label, end) in [("head-screen first", 128), ("head-logits", 4096)] {
            let mut next = 0;
            for p in &s {
                if let Stage::Piece { work, first } = p
                    && work.label == label
                {
                    assert_eq!(*first, next);
                    next = work.max_units;
                }
            }
            assert_eq!(next, end, "{label}");
        }
        let at = |l: &str| {
            s.iter()
                .rposition(|s| work_of(s).is_some_and(|w| w.label == l))
        };
        assert!(at("head-screen first") < at("head-screen seed"));
        assert!(at("head-screen seed") < at("head-logits"));
        assert!(
            matches!(&s[at("head-logits").unwrap()], Stage::Piece { work, .. } if work.barrier_before)
        );
        for l in [
            "head-screen seed",
            "attn-post",
            "head-scan",
            "dense/i8 rows 0..",
        ] {
            let n = |s: &[Stage]| {
                s.iter()
                    .filter(|s| work_of(s).is_some_and(|w| w.label == l))
                    .count()
            };
            assert_eq!(n(&s), n(&whole), "{l}");
        }
    }

    #[test]
    fn the_head_runs_every_unit_once() {
        let mut s = head();
        let mut m = vec![(0, "head"), (4, "mtp")];
        assert_eq!(
            apply(DecodeOrder::from_name("chains"), &mut s, &mut m),
            (0, 0, 1)
        );
        let mut next = 0;
        for p in &s {
            if let Stage::Piece { work, first } = p {
                assert_eq!(*first, next);
                assert!(work.barrier_before && work.max_units > next);
                next = work.max_units;
            }
        }
        assert_eq!(next, 4096);
        assert_eq!(m, vec![(0, "head")]);
        assert!(matches!(&s[s.len() - 1], Stage::Work(w) if w.label == "head-resolve"));
    }

    /// The router rule ([`crate::router_free`]) after the chains: it finds nothing in
    /// a block of the chains and takes the block they leave alone.
    #[test]
    fn every_block_has_one_owner() {
        let tables = BufferId(0);
        for (list, rest) in [(gdp(), 7), (attention(), 9)] {
            let mut s = list.clone();
            apply(DecodeOrder::from_name("chains"), &mut s, &mut Vec::new());
            let mut later = s.clone();
            crate::router_free::release(&mut later, tables);
            assert_eq!(s, later);
            let mut alone = list.clone();
            for w in alone.iter_mut().filter_map(|s| match s {
                Stage::Work(w) if !w.label.ends_with(" router") => Some(w),
                _ => None,
            }) {
                w.buffers = [BufferId(rest); BINDINGS - 1];
            }
            let before = barriers(&alone);
            assert_eq!(crate::router_free::release(&mut alone, tables), 1);
            assert_eq!(barriers(&alone), before - 1);
        }
    }

    #[test]
    fn unknown_lists_stay_as_they_are() {
        for cut in 0..gdp().len() {
            let mut s = gdp();
            s[cut] = work("layers.8 other", true);
            let mut m = vec![(0, "gdp"), (3, "moe_other")];
            let (s0, m0) = (s.clone(), m.clone());
            assert_eq!(
                apply(DecodeOrder::from_name("chains"), &mut s, &mut m),
                (0, 0, 0)
            );
            assert_eq!((s, m), (s0, m0));
        }
        assert!(!DecodeOrder::from_name("std").any());
    }
}
