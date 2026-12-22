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
//! No kernel, unit range, push constant or buffer changes, so the bits stay.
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
        "idx-hist" | "idx-count" | "idx-compact" => return Kind::Select,
        "attn-address" => return Kind::Address,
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
        r if r.starts_with("gate rows") => Kind::Gate,
        r if r.starts_with("down rows") => Kind::Down,
        r if r.starts_with("output rows") => Kind::Output,
        r if r.starts_with("shared w1 rows") => Kind::W1,
        r if r.starts_with("shared w2 rows") => Kind::W2,
        r if r.starts_with("up rows") => Kind::Up,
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
            Some((Kind::Up, _)) => break,
            _ => runs.push((k, i..i + 1)),
        }
        if k == Kind::Other || runs.len() > 40 {
            return None;
        }
    }
    matches!(runs.last(), Some((Kind::Up, _))).then_some(runs)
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

/// One phase: the part it is booked under, and its stages.
type Phase = (&'static str, Vec<Range<usize>>);

fn one(part: &'static str, r: &Range<usize>) -> Phase {
    (part, vec![r.clone()])
}

fn gdp_phases(b: &[(Kind, Range<usize>)]) -> Option<Vec<Phase>> {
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

fn attn_phases(stages: &[Stage], b: &[(Kind, Range<usize>)]) -> Option<Vec<Phase>> {
    if !b
        .iter()
        .map(|r| r.0)
        .eq(ATTN_BLOCK[..ATTN_BLOCK.len() - 1].iter().copied())
    {
        return None;
    }
    let r: Vec<Range<usize>> = b.iter().map(|r| r.1.clone()).collect();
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

fn push_phases(stages: &[Stage], phases: &[Phase], out: &mut Vec<Stage>, marks: &mut Marks) {
    for (part, runs) in phases {
        marks.push((out.len(), part));
        let mut first = true;
        for i in runs.iter().cloned().flatten() {
            let mut s = stages[i].clone();
            set_barrier(&mut s, first);
            first &= matches!(s, Stage::Fill { .. });
            out.push(s);
        }
    }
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
